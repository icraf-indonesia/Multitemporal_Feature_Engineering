"""Seasonal feature stack building from CCDC bands plus ``luma_ge`` SAR predictors.

For every mapping epoch this module builds one predictor stack from:

- **CCDC bands** (via :class:`~ccdc_segment.ccdc.CCDCModel`), in one of two modes:

  - ``"trajectory"`` (Mode B): segment-invariant trajectory bounds, rates,
    1st-3rd order harmonics, and pre/post-segment context.
  - ``"snapshot"`` (Mode A): dry-season synthetic reflectance, wet-season
    reflectance, seasonal spectral indices, wet-dry deltas, and harmonics.

- **SAR bands** (Sentinel-1 VV/VH and ALOS PALSAR HH/HV) retrieved per epoch
  through ``luma_ge.multitemporal.compute_multitemporal_predictors``.
- Optional static **terrain** bands (NASADEM elevation, slope, aspect, landform)
  from the same ``luma_ge`` call (``include_terrain=True`` by default).
- Optional static **distance** bands (``dist_roads``, ``dist_coast``,
  ``dist_settlement``) from the same ``luma_ge`` call (``distance=...``).

It also derives the CCDC stability and breakpoint masks consumed by training
sample transfer and post-classification. No terrain, SAR, or spectral-index
logic is re-implemented here; those stay in ``luma_ge``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import ee
from luma_ge.multitemporal import (
    compute_multitemporal_predictors,
    compute_single_image_indices,
)

from ccdc_segment.ccdc import TRAJECTORY_INDICES, CCDCModel
from ccdc_segment.config import SeasonFractions
from ccdc_segment.constants import OPTICAL_BANDS

SegmentationMode = Literal["trajectory", "snapshot"]

DEFAULT_INDICES: tuple[str, ...] = ("NDVI", "EVI", "MNDWI", "NDBI", "NBR", "NDMI")
DEFAULT_HARMONIC_BANDS: tuple[str, ...] = ("NIR", "RED", "SWIR1")


@dataclass(frozen=True)
class FeatureStackBundle:
    """Outputs of :func:`build_feature_stacks`.

    Attributes
    ----------
    segmentation_mode : {'trajectory', 'snapshot'}
        Mode used to build the CCDC bands.
    feature_stacks : dict[str, ee.Image]
        ``{year_label: ee.Image}`` final predictor stacks.
    optical_composites : dict[str, ee.Image]
        ``{year_label: ee.Image}`` dry-season ``BLUE..SWIR2`` synthetic composites.
    stability_masks : dict[str, ee.Image]
        ``{year_label: ee.Image}`` binary masks for sample transfer from the
        baseline year (only for years before ``baseline_year``).
    break_masks : dict[str, ee.Image]
        ``{'y0_y1': ee.Image}`` binary ``has_break`` masks between consecutive epochs.
    luma_metadata : dict[str, Any]
        Raw metadata returned by ``luma_ge`` (empty when no terrain/SAR was requested).
    """

    segmentation_mode: SegmentationMode
    feature_stacks: dict[str, ee.Image]
    optical_composites: dict[str, ee.Image]
    stability_masks: dict[str, ee.Image]
    break_masks: dict[str, ee.Image]
    luma_metadata: dict[str, Any]


def _suffix_bands(image: ee.Image, band_names: Sequence[str], suffix: str) -> ee.Image:
    """Rename ``band_names`` by appending ``_{suffix}``."""
    src = list(band_names)
    dst = [f"{b}_{suffix}" for b in src]
    return image.select(src, dst)


def build_seasonal_optical_and_deltas(
    model: CCDCModel,
    year: int,
    seasons: SeasonFractions,
    *,
    spectral_indices: Sequence[str] = DEFAULT_INDICES,
    harmonic_bands: Sequence[str] = DEFAULT_HARMONIC_BANDS,
) -> tuple[ee.Image, ee.Image]:
    """Build the Mode A dry-season base stack and wet/delta/harmonic companion bands.

    Returns
    -------
    tuple[ee.Image, ee.Image]
        ``(dry_optical, companions)`` where ``companions`` holds wet reflectance
        (``<BAND>_wet``), dry/wet indices, ``<IDX>_delta`` (wet minus dry), and
        first-order harmonics.
    """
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


def build_feature_stacks(
    model: CCDCModel,
    aoi: ee.Geometry,
    seasons: SeasonFractions,
    *,
    years: Sequence[int],
    baseline_year: int | None = None,
    segmentation_mode: SegmentationMode = "trajectory",
    spectral_indices: Sequence[str] = DEFAULT_INDICES,
    harmonic_bands: Sequence[str] = DEFAULT_HARMONIC_BANDS,
    include_context: bool = True,
    include_csnr: bool = False,
    include_terrain: bool = True,
    include_s1: bool = False,
    include_palsar: bool = False,
    distance: Sequence[str] = (),
    distance_options: dict[str, Any] | None = None,
    sensor_label: str = "S2_SR",
) -> FeatureStackBundle:
    """Build per-epoch seasonal feature stacks from CCDC bands and ``luma_ge`` SAR.

    Parameters
    ----------
    model : CCDCModel
        Fitted or tile-loaded CCDC model.
    aoi : ee.Geometry
        Study-area geometry used for clipping and ``luma_ge`` retrieval.
    seasons : SeasonFractions
        Wet/dry/harmonic fractional-year offsets.
    years : Sequence[int]
        Mapping epochs (at least 2 years).
    baseline_year : int, optional
        Reference year for stability masks. Defaults to ``max(years)``.
    segmentation_mode : {'trajectory', 'snapshot'}, default 'trajectory'
        CCDC feature paradigm (see module docstring).
    spectral_indices : Sequence[str], default DEFAULT_INDICES
        Indices computed in ``'snapshot'`` mode via ``luma_ge``.
    harmonic_bands : Sequence[str], default ('NIR', 'RED', 'SWIR1')
        Bands used for harmonic phenology metrics.
    include_context : bool, default True
        Include pre-/post-segment topology bands in ``'trajectory'`` mode.
    include_csnr : bool, default False
        Include ``<BAND>_rmse`` / ``<BAND>_csnr`` in ``'trajectory'`` mode
        (requires ``*_rmse`` on the CCDC image).
    include_terrain : bool, default True
        Attach NASADEM ``elevation``, ``slope``, ``aspect``, ``landform`` via ``luma_ge``.
    include_s1 : bool, default False
        Attach period-matched Sentinel-1 VV/VH via ``luma_ge``.
    include_palsar : bool, default False
        Attach period-matched ALOS PALSAR HH/HV via ``luma_ge``.
    distance : Sequence[str], default ()
        Static distance predictors to attach via ``luma_ge``; any of
        ``'dist_roads'``, ``'dist_coast'``, ``'dist_settlement'`` (aliases
        ``'roads'``, ``'coast'``, ``'settlement'`` also accepted by ``luma_ge``).
    distance_options : dict, optional
        Forwarded to ``luma_ge`` as ``distance_options`` (e.g. max distance, scale).
    sensor_label : str, default 'S2_SR'
        Optical sensor label forwarded to ``luma_ge`` period metadata.

    Returns
    -------
    FeatureStackBundle
        Feature stacks plus optical composites, stability masks, and break masks.
    """
    if segmentation_mode not in ("trajectory", "snapshot"):
        raise ValueError(
            f"segmentation_mode must be 'trajectory' or 'snapshot', got {segmentation_mode!r}."
        )
    sorted_years = sorted(int(yr) for yr in years)
    if len(sorted_years) < 2:
        raise ValueError(f"years must contain at least 2 epochs, got {list(years)!r}.")
    baseline = int(baseline_year) if baseline_year is not None else sorted_years[-1]

    dry_composites: dict[str, ee.Image] = {}
    seasonal_companions: dict[str, ee.Image] = {}
    trajectory_stacks: dict[str, ee.Image] = {}
    period_windows: dict[str, dict[str, str]] = {}

    for yr in sorted_years:
        label = str(yr)
        period_windows[label] = {
            "start_date": f"{yr}-01-01",
            "end_date": f"{yr}-12-31",
            "sensor": sensor_label,
        }
        if segmentation_mode == "trajectory":
            dry_composites[label] = model.synthetic(
                seasons.date_for(yr, "dry"),
                include_diagnostics=False,
            ).toFloat()
            trajectory_stacks[label] = model.trajectory(
                seasons.date_for(yr, "harm"),
                indices=TRAJECTORY_INDICES,
                harmonic_bands=harmonic_bands,
                harmonic_orders=(1, 2, 3),
                harmonic_output_case="upper",
                include_context=include_context,
                include_csnr=include_csnr,
            )
        else:
            dry_base, companion = build_seasonal_optical_and_deltas(
                model,
                yr,
                seasons,
                spectral_indices=spectral_indices,
                harmonic_bands=harmonic_bands,
            )
            dry_composites[label] = dry_base
            seasonal_companions[label] = companion

    # Terrain, SAR and distance layers come from luma_ge; skip the call when none is requested.
    luma_preds: dict[str, Any] = {}
    non_optical_luma_bands: list[str] = []
    if include_terrain or include_s1 or include_palsar or distance:
        luma_preds = compute_multitemporal_predictors(
            composites_by_period=dry_composites,
            aoi=aoi,
            predictor_config={
                "terrain": include_terrain,
                "landform": include_terrain,
                "sentinel1": include_s1,
                "palsar": include_palsar,
                "distance": list(distance),
                "distance_options": dict(distance_options or {}),
                "spectral_indices": [],
            },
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
        base_stack = (
            luma_preds["predictor_stacks"][label] if luma_preds else dry_composites[label]
        )
        if segmentation_mode == "trajectory":
            full_stack = trajectory_stacks[label]
            if non_optical_luma_bands:
                full_stack = full_stack.addBands(base_stack.select(non_optical_luma_bands))
        else:
            full_stack = base_stack.addBands(seasonal_companions[label])

        feature_stacks[label] = full_stack.toFloat().clip(aoi)

        if yr < baseline:
            stability_masks[label] = (
                model.stable_in_period(float(yr), float(baseline) + 0.99)
                .rename(f"stable_{yr}_{baseline}")
                .clip(aoi)
            )

    for y_prev, y_next in zip(sorted_years[:-1], sorted_years[1:], strict=False):
        break_masks[f"{y_prev}_{y_next}"] = model.break_mask(
            float(y_prev), float(y_next) + 0.99
        ).clip(aoi)

    return FeatureStackBundle(
        segmentation_mode=segmentation_mode,
        feature_stacks=feature_stacks,
        optical_composites=dry_composites,
        stability_masks=stability_masks,
        break_masks=break_masks,
        luma_metadata=luma_preds,
    )
