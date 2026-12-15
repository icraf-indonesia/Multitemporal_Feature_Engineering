"""End-to-End Multitemporal Feature Engineering Example: Timor-Leste.

Demonstrates a complete Python Earth Engine workflow combining ``ccdc_segment``
and ``luma_ge`` (``luma-stack``) for multi-epoch LULC mapping in Timor-Leste.
Seasonal feature stack building lives in
:mod:`ccdc_segment.feature_engineering`; this script only wires the project
configuration, fits or loads the CCDC model, and prepares exports.

Two CCDC paradigms are supported (see ``ccdc_segment.feature_engineering``):

- **Mode B — Trajectory (``segmentation_mode='trajectory'``, default)**:
  segment-invariant bounds, rates, 1st-3rd order harmonics, pre/post-segment
  context, and ``has_break`` masks (Shimizu et al., 2023; Pasquarella et al., 2022).
- **Mode A — Snapshot (``segmentation_mode='snapshot'``)**: synthetic dry/wet
  reflectance, seasonal ``spyndex`` indices, phenological deltas, and harmonics.

Both modes attach SAR (Sentinel-1 / PALSAR) and optional NASADEM terrain via
``luma_ge``.

Run after authenticating Earth Engine (``earthengine authenticate``):

    python examples/timor_leste_feature_engineering.py
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import ee

# Make the sibling package importable when this example is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ccdc_segment.ccdc import CCDCModel, CCDCParams, CCDCProfile  # noqa: E402
from ccdc_segment.config import ProjectConfig  # noqa: E402
from ccdc_segment.export import export_to_asset  # noqa: E402
from ccdc_segment.feature_engineering import (  # noqa: E402
    DEFAULT_INDICES,
    FeatureStackBundle,
    SegmentationMode,
    build_feature_stacks,
)
from ccdc_segment.inputs import composite, landsat, s2  # noqa: E402

SensorChoice = Literal["s2", "landsat"]

# Set to True once you have reviewed the dry-run plan and updated EXPORT_ASSET_PREFIX
START_EXPORTS = False
EXPORT_ASSET_PREFIX = "projects/your-project/assets/TL_FeatureStack"


def build_ccdc_model(
    cfg: ProjectConfig,
    aoi: ee.Geometry,
    *,
    sensor: SensorChoice = "s2",
    fit_on_the_fly: bool = False,
    apply_brdf: bool = True,
    apply_topo_correction: bool = False,
) -> CCDCModel:
    """Load pre-exported Timor-Leste CCDC tiles or fit CCDC on-the-fly via ``luma_ge``."""
    if not fit_on_the_fly:
        profile = (
            CCDCProfile.s2_legacy(tol_years=cfg.tol_years)
            if sensor == "s2"
            else CCDCProfile.standard(tol_years=cfg.tol_years)
        )
        return CCDCModel.from_tiles(
            cfg.ccdc_tiles[sensor],
            aoi=aoi,
            profile=profile,
        )

    if sensor == "s2":
        col = s2.get_collection(
            aoi,
            start_date="2020-01-01",
            end_date="2025-12-31",
            clear_threshold=0.60,
            reflectance_scale=10000.0,
            apply_brdf=apply_brdf,
            apply_topo_correction=apply_topo_correction,
        )
        monthly = composite.to_monthly_median(col, "2020-01-01", "2025-12-31")
        params = CCDCParams.sentinel2()
    else:
        col = landsat.get_collection(
            aoi,
            start_date="2000-01-01",
            end_date="2025-12-31",
            reflectance_scale=10000.0,
            harmonize_landsat=True,
            apply_brdf=apply_brdf,
            apply_topo_correction=apply_topo_correction,
        )
        monthly = composite.to_monthly_median(col, "2000-01-01", "2025-12-31")
        params = CCDCParams.landsat()

    return CCDCModel.fit(
        monthly,
        params=params,
        profile=CCDCProfile.standard(tol_years=cfg.tol_years),
    )


def build_timor_leste_feature_stacks(
    cfg: ProjectConfig,
    aoi: ee.Geometry,
    *,
    years: Sequence[int] = (2020, 2025),
    baseline_year: int = 2025,
    sensor: SensorChoice = "s2",
    segmentation_mode: SegmentationMode = "trajectory",
    fit_on_the_fly: bool = False,
    spectral_indices: Sequence[str] = DEFAULT_INDICES,
    include_context: bool = True,
    include_csnr: bool = False,
    include_terrain: bool = True,
    include_s1: bool = False,
    include_palsar: bool = False,
    distance: Sequence[str] = (),
    distance_options: dict[str, Any] | None = None,
) -> FeatureStackBundle:
    """Build the CCDC model for Timor-Leste and delegate to ``build_feature_stacks``."""
    model = build_ccdc_model(cfg, aoi, sensor=sensor, fit_on_the_fly=fit_on_the_fly)
    return build_feature_stacks(
        model,
        aoi,
        cfg.seasons,
        years=years,
        baseline_year=baseline_year,
        segmentation_mode=segmentation_mode,
        spectral_indices=spectral_indices,
        include_context=include_context,
        include_csnr=include_csnr,
        include_terrain=include_terrain,
        include_s1=include_s1,
        include_palsar=include_palsar,
        distance=distance,
        distance_options=distance_options,
        sensor_label="S2_SR" if sensor == "s2" else "L8_SR",
    )


def main() -> None:
    ee.Initialize()

    cfg = ProjectConfig.from_json(Path(__file__).parent / "timor_leste.json")
    aoi = cfg.resolve_aoi()

    sensor: SensorChoice = "s2"
    segmentation_mode: SegmentationMode = "trajectory"
    years = (2020, 2025)
    scale = cfg.export.scale if sensor == "s2" else 30

    results = build_timor_leste_feature_stacks(
        cfg,
        aoi,
        years=years,
        baseline_year=2025,
        sensor=sensor,
        segmentation_mode=segmentation_mode,
        fit_on_the_fly=False,
        include_context=True,
        include_csnr=False,
        include_s1=False,
    )

    for label, stack in results.feature_stacks.items():
        bands = stack.bandNames().getInfo()
        print(
            f"[{segmentation_mode.upper()}] Epoch {label} feature stack "
            f"({len(bands)} bands): {bands}"
        )

        asset_id = f"{EXPORT_ASSET_PREFIX}_{sensor.upper()}_{segmentation_mode}_{label}"
        task = export_to_asset(
            stack,
            asset_id=asset_id,
            region=aoi,
            scale=scale,
            crs=cfg.export.crs,
            max_pixels=cfg.export.max_pixels,
            start=START_EXPORTS,
        )
        action = "STARTED" if START_EXPORTS else "DRY-RUN"
        print(f"  [{action}] Export task prepared -> {asset_id} ({task})")

    for pair_key, brk_mask in results.break_masks.items():
        brk_asset_id = f"{EXPORT_ASSET_PREFIX}_{sensor.upper()}_has_break_{pair_key}"
        export_to_asset(
            brk_mask,
            asset_id=brk_asset_id,
            region=aoi,
            scale=scale,
            crs=cfg.export.crs,
            max_pixels=cfg.export.max_pixels,
            pyramiding_policy={".default": "mode"},
            start=START_EXPORTS,
        )
        action = "STARTED" if START_EXPORTS else "DRY-RUN"
        print(f"  [{action}] Break mask prepared -> {brk_asset_id}")


if __name__ == "__main__":
    main()
