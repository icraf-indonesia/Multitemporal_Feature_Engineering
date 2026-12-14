"""End-to-End Multitemporal Feature Engineering Example: Timor-Leste.

Demonstrates a complete Python Earth Engine workflow combining ``ccdc_segment``
and ``luma_ge`` (``luma-stack``) for multi-epoch LULC mapping in Timor-Leste,
supporting both temporal segmentation paradigms:

- **Mode B — Trajectory Segment Mode (``segmentation_mode='trajectory'``, default)**
  (Shimizu et al., 2023; Pasquarella et al., 2022):
  Treats the active CCDC segment ``s*(t)`` as the classification unit, emitting
  strictly segment-invariant predictors:
  - De-seasonalized optical & index bounds, magnitudes, annual rates, and
    relative changes (``BLUE..SWIR2`` and ``NBR, NDVI, NDMI, MNDWI, EVI``).
  - Segment duration (``seg_dur``) and total disturbance count (``num_breaks``).
  - Multi-order harmonic phenology (1st, 2nd, 3rd order amplitudes/phases +
    ``*_amp_total``).
  - Pre-segment (``s*-1``) and post-segment (``s*+1``) contextual topology
    (``has_pre_seg``, ``pre_seg_dur``, ``pre_<IDX>_break_mag``, ``pre_<IDX>_rate``,
    and symmetric ``post_*`` bands) zero-filled so single-segment forest pixels
    are never masked out.
  - Binary ``has_break`` masks synchronizing allowed class transitions with
    physical CCDC breakpoints.
- **Mode A — Synthetic Snapshot Mode (``segmentation_mode='snapshot'``)**:
  Reconstructs cloud-free peak dry (``YYYY.65``) and wet (``YYYY.16``)
  surface reflectance, seasonal ``spyndex`` indices, phenological deltas
  (``wet - dry``), and first-order harmonics.

Both modes attach shared NASADEM terrain covariates (``elevation``, ``slope``,
``aspect``, ``landform``) and optional Sentinel-1 / PALSAR SAR backscatter via
``luma_ge.multitemporal.compute_multitemporal_predictors()``.

Run after authenticating Earth Engine (``earthengine authenticate``):

    python examples/timor_leste_feature_engineering.py
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import ee
from luma_ge.multitemporal import (
    compute_multitemporal_predictors,
    compute_single_image_indices,
)

# Make the sibling package importable when this example is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ccdc_segment.ccdc import TRAJECTORY_INDICES, CCDCModel, CCDCParams, CCDCProfile  # noqa: E402
from ccdc_segment.config import ProjectConfig, SeasonFractions  # noqa: E402
from ccdc_segment.constants import OPTICAL_BANDS  # noqa: E402
from ccdc_segment.export import export_to_asset  # noqa: E402
from ccdc_segment.inputs import composite, landsat, s2  # noqa: E402

SensorChoice = Literal["s2", "landsat"]
SegmentationMode = Literal["trajectory", "snapshot"]

DEFAULT_INDICES: tuple[str, ...] = ("NDVI", "EVI", "MNDWI", "NDBI", "NBR", "NDMI")
DEFAULT_HARMONIC_BANDS: tuple[str, ...] = ("NIR", "RED", "SWIR1")

# Set to True once you have reviewed the dry-run plan and updated EXPORT_ASSET_PREFIX
START_EXPORTS = False
EXPORT_ASSET_PREFIX = "projects/your-project/assets/TL_FeatureStack"


def _suffix_bands(image: ee.Image, band_names: Sequence[str], suffix: str) -> ee.Image:
    """Rename ``band_names`` by appending ``_{suffix}``."""
    src = list(band_names)
    dst = [f"{b}_{suffix}" for b in src]
    return image.select(src, dst)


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


def build_seasonal_optical_and_deltas(
    model: CCDCModel,
    year: int,
    seasons: SeasonFractions,
    *,
    spectral_indices: Sequence[str] = DEFAULT_INDICES,
    harmonic_bands: Sequence[str] = DEFAULT_HARMONIC_BANDS,
) -> tuple[ee.Image, ee.Image]:
    """Build Mode A dry-season base stack and wet/delta/harmonic companion bands."""
    dry_optical = model.synthetic(
        seasons.date_for(year, "dry"),
        include_diagnostics=False,
    ).toFloat()
    wet_optical = model.synthetic(
        seasons.date_for(year, "wet"),
        include_diagnostics=False,
    ).toFloat()

    dry_idx = compute_single_image_indices(
        dry_optical,
        index_list=list(spectral_indices),
        available_bands=list(OPTICAL_BANDS),
    )
    wet_idx = compute_single_image_indices(
        wet_optical,
        index_list=list(spectral_indices),
        available_bands=list(OPTICAL_BANDS),
    )

    companion_layers: list[ee.Image] = [_suffix_bands(wet_optical, OPTICAL_BANDS, "wet")]
    if dry_idx is not None and wet_idx is not None:
        companion_layers.append(_suffix_bands(dry_idx, spectral_indices, "dry"))
        companion_layers.append(_suffix_bands(wet_idx, spectral_indices, "wet"))
        deltas = ee.Image.cat(
            [
                wet_idx.select(idx).subtract(dry_idx.select(idx)).rename(f"{idx}_delta")
                for idx in spectral_indices
            ]
        )
        companion_layers.append(deltas)

    harmonics = model.harmonics(
        seasons.date_for(year, "harm"),
        bands=harmonic_bands,
        output_case="upper",
    )
    companion_layers.append(harmonics)

    return dry_optical, ee.Image.cat(companion_layers).toFloat()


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
    include_s1: bool = False,
    include_palsar: bool = False,
) -> dict[str, Any]:
    """Run end-to-end Timor-Leste multitemporal feature engineering.

    Parameters
    ----------
    cfg : ProjectConfig
        Timor-Leste project configuration loaded from ``timor_leste.json``.
    aoi : ee.Geometry
        Study-area geometry.
    years : Sequence[int], default (2020, 2025)
        Mapping epochs (at least 2 years).
    baseline_year : int, default 2025
        Reference year used as the anchor for historical stability masks.
    sensor : {'s2', 'landsat'}, default 's2'
        Optical CCDC pipeline (``'s2'`` at 20 m or ``'landsat'`` at 30 m).
    segmentation_mode : {'trajectory', 'snapshot'}, default 'trajectory'
        - ``'trajectory'`` (Mode B): segment-invariant trajectory bounds, rates,
          1st–3rd order harmonics, and pre/post-segment context. Setting
          ``include_s1=False`` makes the entire stack (trajectory + static
          terrain) bit-for-bit identical across undisturbed years, eliminating
          annual class flutter.
        - ``'snapshot'`` (Mode A): wet/dry synthetic reflectance, seasonal
          ``spyndex`` indices, phenological deltas, and 1st-order harmonics.
    fit_on_the_fly : bool, default False
        Load pre-exported CCDC tiles (``False``) or fit CCDC dynamically (``True``).
    spectral_indices : Sequence[str], default DEFAULT_INDICES
        Spectral indices computed via ``luma_ge`` in ``'snapshot'`` mode.
    include_context : bool, default True
        Include pre-/post-segment topology bands in ``'trajectory'`` mode.
    include_csnr : bool, default False
        Include ``<BAND>_rmse`` and ``<BAND>_csnr`` in ``'trajectory'`` mode
        (enable when ``*_rmse`` is present on the CCDC asset).
    include_s1 : bool, default False
        Include period-matched Sentinel-1 VV/VH SAR predictors via ``luma_ge``.
    include_palsar : bool, default False
        Include period-matched ALOS PALSAR HH/HV SAR predictors via ``luma_ge``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``'feature_stacks'``: ``{year_label: ee.Image}`` final predictor stacks
        - ``'optical_composites'``: ``{year_label: ee.Image}`` dry-season
          ``BLUE..SWIR2`` synthetic composites (useful for RGB display and PIF
          historical validation backdating)
        - ``'stability_masks'``: ``{year_label: ee.Image}`` binary ``uint8`` masks
          for training sample transfer from ``baseline_year``
        - ``'break_masks'``: ``{'y0_y1': ee.Image}`` binary ``has_break`` masks
          between consecutive epochs for breakpoint-gated HMM consistency
        - ``'luma_predictor_metadata'``: raw metadata dict from ``luma_ge``
    """
    if segmentation_mode not in ("trajectory", "snapshot"):
        raise ValueError(
            f"segmentation_mode must be 'trajectory' or 'snapshot', got {segmentation_mode!r}."
        )

    sorted_years = [int(yr) for yr in years]
    model = build_ccdc_model(cfg, aoi, sensor=sensor, fit_on_the_fly=fit_on_the_fly)

    dry_composites: dict[str, ee.Image] = {}
    seasonal_companions: dict[str, ee.Image] = {}
    trajectory_stacks: dict[str, ee.Image] = {}
    period_windows: dict[str, dict[str, str]] = {}

    for yr in sorted_years:
        label = str(yr)
        period_windows[label] = {
            "start_date": f"{yr}-01-01",
            "end_date": f"{yr}-12-31",
            "sensor": "S2_SR" if sensor == "s2" else "L8_SR",
        }
        if segmentation_mode == "trajectory":
            dry_composites[label] = model.synthetic(
                cfg.seasons.date_for(yr, "dry"),
                include_diagnostics=False,
            ).toFloat()
            trajectory_stacks[label] = model.trajectory(
                cfg.seasons.date_for(yr, "harm"),
                indices=TRAJECTORY_INDICES,
                harmonic_bands=DEFAULT_HARMONIC_BANDS,
                harmonic_orders=(1, 2, 3),
                harmonic_output_case="upper",
                include_context=include_context,
                include_csnr=include_csnr,
            )
        else:
            dry_base, companion = build_seasonal_optical_and_deltas(
                model,
                yr,
                cfg.seasons,
                spectral_indices=spectral_indices,
            )
            dry_composites[label] = dry_base
            seasonal_companions[label] = companion

    # Compute shared NASADEM terrain (+ optional period-matched SAR) via luma_ge
    predictor_config: dict[str, Any] = {
        "terrain": True,
        "landform": True,
        "sentinel1": include_s1,
        "palsar": include_palsar,
        "spectral_indices": [],
    }
    luma_preds = compute_multitemporal_predictors(
        composites_by_period=dry_composites,
        aoi=aoi,
        predictor_config=predictor_config,
        collections_by_period=period_windows,
        common_bands=list(OPTICAL_BANDS),
        period_order=[str(yr) for yr in sorted_years],
    )

    non_optical_luma_bands = [
        b for b in luma_preds["common_feature_bands"] if b not in OPTICAL_BANDS
    ]

    feature_stacks: dict[str, ee.Image] = {}
    stability_masks: dict[str, ee.Image] = {}
    break_masks: dict[str, ee.Image] = {}

    for yr in sorted_years:
        label = str(yr)
        luma_stack = luma_preds["predictor_stacks"][label]
        if segmentation_mode == "trajectory":
            full_stack = trajectory_stacks[label]
            if non_optical_luma_bands:
                full_stack = full_stack.addBands(luma_stack.select(non_optical_luma_bands))
        else:
            full_stack = luma_stack.addBands(seasonal_companions[label])

        feature_stacks[label] = full_stack.toFloat().clip(aoi)

        if yr < baseline_year:
            stability_masks[label] = (
                model.stable_in_period(float(yr), float(baseline_year) + 0.99)
                .rename(f"stable_{yr}_{baseline_year}")
                .clip(aoi)
            )

    for y_prev, y_next in zip(sorted_years[:-1], sorted_years[1:], strict=False):
        pair_key = f"{y_prev}_{y_next}"
        break_masks[pair_key] = model.break_mask(float(y_prev), float(y_next) + 0.99).clip(aoi)

    return {
        "segmentation_mode": segmentation_mode,
        "feature_stacks": feature_stacks,
        "optical_composites": dry_composites,
        "stability_masks": stability_masks,
        "break_masks": break_masks,
        "luma_predictor_metadata": luma_preds,
    }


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

    for label, stack in results["feature_stacks"].items():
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

    for pair_key, brk_mask in results["break_masks"].items():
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
