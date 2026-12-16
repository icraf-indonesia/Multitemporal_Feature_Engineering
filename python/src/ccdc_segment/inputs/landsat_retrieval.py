"""Landsat Collection 2 Level-2 preparation.

Delegates satellite dataset definitions, retrieval, and pre-processing.
"""

from __future__ import annotations
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal
import ee
from luma_ge.data_acquisition import Reflectance_Data
from ccdc_segment.constants import DEFAULT_CCDC_REFLECTANCE_SCALE, OPTICAL_BANDS

#supported landsat sensor
LandsatSensor = Literal["L4", "L5", "L7", "L8", "L9"]

# Supported Landsat Collection 2 Level-2 sensor codes backed by
SUPPORTED_LANDSAT_SENSORS: tuple[LandsatSensor, ...] = ("L4", "L5", "L7", "L8", "L9")

def _normalize_sensor_code(sensor: str) -> LandsatSensor:
    """Normalize codes like ``'L8'`` or ``'L8_SR'`` to ``'L8'``."""
    cleaned = sensor.strip().upper()
    if cleaned.endswith("_SR"):
        cleaned = cleaned[:-3]
    if cleaned not in SUPPORTED_LANDSAT_SENSORS:
        raise ValueError(
            f"Unsupported Landsat sensor {sensor!r}. "
            f"Expected subset of {list(SUPPORTED_LANDSAT_SENSORS)}."
        )
    return cleaned  # type: ignore[return-value]

@dataclass(frozen=True)
class LandsatOptions:
    """Configuration for Landsat Collection 2 L2 ingestion from Luma-GE.

    Parameters
    ----------
    reflectance_scale : float, default 10000.0
        Output surface reflectance multiplier. Use ``10000.0`` for CCDC fitting
        (calibrated for ``lambda=20``) or ``1.0`` for direct 0..1 composites.
    sensors : tuple[str, ...], default ('L5', 'L7', 'L8', 'L9')
        Subset of Landsat missions to merge (supports ``'L4'``..``'L9'`` or
        ``'L4_SR'``..``'L9_SR'``).
    cloud_cover : float or None, default None
        Optional scene-level ``CLOUD_COVER_LAND`` upper threshold (0..100).
        Defaults to ``None`` (no scene-level filtering) so partly cloudy
        tropical wet-season scenes still contribute clear pixels to CCDC.
    cloud_conf_thresh : int, default 2
        ``luma_ge`` QA_PIXEL cloud confidence threshold (0=None, 1=Low, 2=Med, 3=High).
    shadow_conf_thresh : int, default 2
        ``luma_ge`` QA_PIXEL cloud-shadow confidence threshold (0..3).
    cirrus_conf_thresh : int, default 2
        ``luma_ge`` QA_PIXEL cirrus confidence threshold (0..3).
    mask_fill : bool, default True
        Additionally mask ``QA_PIXEL`` bit 0 (fill and Landsat 7 SLC-off gaps).
    mask_dilated_cloud : bool, default True
        Additionally mask ``QA_PIXEL`` bit 1 (dilated cloud).
    mask_snow : bool, default True
        Additionally mask ``QA_PIXEL`` bit 5 (snow/ice).
    harmonize_landsat : bool, default True
        Apply ``luma_ge``'s Roy et al. (2016) Table 2 RMA cross-sensor bandpass
        harmonization (TM/ETM+ -> OLI) to L4/L5/L7 scenes.
    apply_brdf : bool, default False
        Apply ``luma_ge.imagery_correction.BRDF_Correction`` (RTLSR c-factor
        normalization) before topographic correction and bandpass harmonization.
    apply_topo_correction : bool, default False
        Apply ``luma_ge.imagery_correction.Topographic_Correction`` (SCSc
        terrain illumination correction at 30 m).
    dem : ee.Image or None, default None
        Optional custom elevation image passed to ``Topographic_Correction``
        (defaults to NASADEM inside ``luma_ge``).
    """

    reflectance_scale: float = DEFAULT_CCDC_REFLECTANCE_SCALE
    sensors: tuple[LandsatSensor, ...] = ("L5", "L7", "L8", "L9")
    cloud_cover: float | None = None
    cloud_conf_thresh: int = 2
    shadow_conf_thresh: int = 2
    cirrus_conf_thresh: int = 2
    mask_fill: bool = True
    mask_dilated_cloud: bool = True
    mask_snow: bool = True
    harmonize_landsat: bool = True
    apply_brdf: bool = False
    apply_topo_correction: bool = False
    dem: ee.Image | None = None

    def __post_init__(self) -> None:
        if self.reflectance_scale <= 0:
            raise ValueError(
                f"LandsatOptions.reflectance_scale must be > 0, got {self.reflectance_scale!r}."
            )
        normalized = tuple(_normalize_sensor_code(s) for s in self.sensors)
        if not normalized:
            raise ValueError("LandsatOptions.sensors must include at least one sensor.")
        object.__setattr__(self, "sensors", normalized)

        if self.cloud_cover is not None and not (0.0 < self.cloud_cover <= 100.0):
            raise ValueError(
                f"LandsatOptions.cloud_cover must lie in (0, 100], got {self.cloud_cover!r}."
            )
        for attr in ("cloud_conf_thresh", "shadow_conf_thresh", "cirrus_conf_thresh"):
            val = getattr(self, attr)
            if not (0 <= val <= 3):
                raise ValueError(f"LandsatOptions.{attr} must be in 0..3, got {val!r}.")

#applied extra pre-processing steps
def _apply_extra_qa_bits(img: ee.Image, opts: LandsatOptions) -> ee.Image:
    """Mask fill/SLC-off (bit 0), dilated cloud (bit 1), and snow (bit 5) via ``QA_PIXEL``."""
    if not (opts.mask_fill or opts.mask_dilated_cloud or opts.mask_snow):
        return img
    qa = img.select("QA_PIXEL")
    extra_mask = ee.Image(1)
    if opts.mask_fill:
        extra_mask = extra_mask.And(qa.bitwiseAnd(1).eq(0))
    if opts.mask_dilated_cloud:
        extra_mask = extra_mask.And(qa.bitwiseAnd(1 << 1).eq(0))
    if opts.mask_snow:
        extra_mask = extra_mask.And(qa.bitwiseAnd(1 << 5).eq(0))
    return img.updateMask(extra_mask).copyProperties(img, img.propertyNames())

#retrieve imagery collection from earth engine
def get_collection(roi: ee.Geometry, start_date: str = "2000-01-01", end_date: str = "2025-12-31", *,
    options: LandsatOptions | None = None,
    reflectance_scale: float | None = None,
    sensors: Sequence[str] | None = None,
    cloud_cover: float | None = None,
    harmonize_landsat: bool | None = None,
    apply_brdf: bool | None = None,
    apply_topo_correction: bool | None = None,
    dem: ee.Image | None = None,
    mask_fill: bool | None = None,
    mask_dilated_cloud: bool | None = None,
    mask_snow: bool | None = None,
) -> ee.ImageCollection:
    """Build a preprocessed Landsat 4/5/7/8/9 time series for CCDC.
     Correction pipeline follows: scaling -> BRDF c-factor -> SCSc topographic correction
    -> Landsat cross-sensor harmonization -> CCDC schema & scaling. Never applies scene limits for
    imagery retrieval

    Parameters
    ----------
    roi : ee.Geometry
        Region of interest used to spatially filter collections.
    start_date : str, default '2000-01-01'
        Inclusive start date (``YYYY-MM-DD``).
    end_date : str, default '2025-12-31'
        Exclusive end date (``YYYY-MM-DD``).
    options : LandsatOptions, optional
        Base option bundle. Individual keyword arguments override fields on
        ``options`` when explicitly provided.
    reflectance_scale : float, optional
        Override for :attr:`LandsatOptions.reflectance_scale`.
    sensors : Sequence[str], optional
        Override for :attr:`LandsatOptions.sensors`.
    cloud_cover : float, optional
        Override for :attr:`LandsatOptions.cloud_cover`.
    harmonize_landsat : bool, optional
        Override for :attr:`LandsatOptions.harmonize_landsat`.
    apply_brdf : bool, optional
        Override for :attr:`LandsatOptions.apply_brdf`.
    apply_topo_correction : bool, optional
        Override for :attr:`LandsatOptions.apply_topo_correction`.
    dem : ee.Image, optional
        Override for :attr:`LandsatOptions.dem`.
    mask_fill, mask_dilated_cloud, mask_snow : bool, optional
        Overrides for additional ``QA_PIXEL`` masking flags.

    Returns
    -------
    ee.ImageCollection
        Merged six-band uppercase collection (``BLUE..SWIR2``) preserving
        ``system:time_start``.
    """
    base = options if options is not None else LandsatOptions()
    overrides: dict[str, object] = {}
    if reflectance_scale is not None:
        overrides["reflectance_scale"] = reflectance_scale
    if sensors is not None:
        overrides["sensors"] = tuple(sensors)
    if cloud_cover is not None:
        overrides["cloud_cover"] = cloud_cover
    if harmonize_landsat is not None:
        overrides["harmonize_landsat"] = harmonize_landsat
    if apply_brdf is not None:
        overrides["apply_brdf"] = apply_brdf
    if apply_topo_correction is not None:
        overrides["apply_topo_correction"] = apply_topo_correction
    if dem is not None:
        overrides["dem"] = dem
    if mask_fill is not None:
        overrides["mask_fill"] = mask_fill
    if mask_dilated_cloud is not None:
        overrides["mask_dilated_cloud"] = mask_dilated_cloud
    if mask_snow is not None:
        overrides["mask_snow"] = mask_snow

    opts = replace(base, **overrides) if overrides else base

    rd = Reflectance_Data(log_level=logging.WARNING)
    brdf_corrector = None
    topo_corrector = None
    topo_dem = opts.dem
    if opts.apply_brdf or opts.apply_topo_correction:
        from luma_ge.imagery_correction import BRDF_Correction, Topographic_Correction

        if opts.apply_brdf:
            brdf_corrector = BRDF_Correction(log_level=logging.WARNING)
        if opts.apply_topo_correction:
            topo_corrector = Topographic_Correction(log_level=logging.WARNING)
            if topo_dem is None:
                topo_dem = ee.Image(topo_corrector.DEFAULT_DEM_ASSET).select(
                    topo_corrector.DEFAULT_DEM_BAND
                )

    target_bands = list(OPTICAL_BANDS)
    scale_factor = float(opts.reflectance_scale)

    collections: list[ee.ImageCollection] = []
    for sensor_code in opts.sensors:
        dataset_key = f"{sensor_code}_SR"
        dataset_cfg = rd.OPTICAL_DATASETS[dataset_key]

        col = (
            ee.ImageCollection(dataset_cfg["collection"])
            .filterBounds(roi)
            .filterDate(start_date, end_date)
        )
        if opts.cloud_cover is not None:
            col = col.filter(ee.Filter.lt(dataset_cfg["cloud_property"], opts.cloud_cover))

        # Fuse masking, scaling, renaming, optional BRDF/SCSc, Roy 2016 RMA harmonization,
        # and CCDC band scaling into a single .map() pass to minimize GEE graph memory.
        def _process_scene(img: ee.Image, sc: str = sensor_code) -> ee.Image:
            masked = rd.mask_landsat_sr(
                img,
                cloud_conf_thresh=opts.cloud_conf_thresh,
                shadow_conf_thresh=opts.shadow_conf_thresh,
                cirrus_conf_thresh=opts.cirrus_conf_thresh,
            )
            masked = _apply_extra_qa_bits(masked, opts)
            scaled = rd.apply_scale_factors(masked)
            out = rd.rename_landsat_bands(scaled, sc).copyProperties(img, img.propertyNames())

            if brdf_corrector is not None:
                out = brdf_corrector.correct_image(
                    out,
                    band_list=brdf_corrector.DEFAULT_OPTICAL_BANDS,
                    verbose=False,
                )
            if topo_corrector is not None:
                out = topo_corrector.correct_image(
                    out,
                    dem=topo_dem,
                    scale=30,
                    band_list=topo_corrector.DEFAULT_OPTICAL_BANDS,
                    verbose=False,
                )
            if opts.harmonize_landsat and sc in ("L4", "L5", "L7"):
                out = rd.apply_landsat_harmonization(out, sc)

            out = out.select(target_bands)
            if scale_factor != 1.0:
                out = out.multiply(scale_factor)
            return out.copyProperties(img, ["system:time_start"])

        collections.append(col.map(_process_scene))

    merged = collections[0]
    for col in collections[1:]:
        merged = merged.merge(col)
    return merged
