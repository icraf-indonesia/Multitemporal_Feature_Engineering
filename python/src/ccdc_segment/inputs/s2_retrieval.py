"""Sentinel-2 L2A Harmonized optical input preparation

Delegates Sentinel-2 dataset definitions, Cloud Score+ masking, standardized
band renaming, BRDF c-factor normalization (10.3 deg half-swath),
and SCSc topographic correction (10 m) to ``luma_ge``
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, replace
from typing import Literal
import ee
from luma_ge.data_acquisition import Reflectance_Data
from ccdc_segment.constants import DEFAULT_CCDC_REFLECTANCE_SCALE, OPTICAL_BANDS

#cloud score+ for sentinel2
CLOUD_SCORE_PLUS_COLLECTION_ID: str = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CloudScoreBand = Literal["cs_cdf", "cs"]

@dataclass(frozen=True)
class Sentinel2Options:
    """Configuration for Luma backed Sentinel-2 L2A + Cloud Score+ ingestion.

    Parameters
    ----------
    clear_threshold : float, default 0.60
        Minimum Cloud Score+ quality value retained as clear sky (typically
        ``0.50`` to ``0.65``).
    qa_band : {'cs_cdf', 'cs'}, default 'cs_cdf'
        Cloud Score+ quality band linked from
        ``GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED``. When ``'cs_cdf'``,
        masking delegates directly to ``Reflectance_Data.mask_s2_clouds()``.
    reflectance_scale : float, default 10000.0
        Output reflectance scale. Native S2 L2A values are stored in
        ``0..10000``; use ``10000.0`` for CCDC fitting (zero rescaling overhead)
        or ``1.0`` for direct 0..1 surface reflectance composites.
    cloud_cover : float or None, default None
        Optional scene-level ``CLOUDY_PIXEL_PERCENTAGE`` upper threshold
        (0..100). Defaults to ``None`` so wet-season scenes still contribute
        clear pixels to CCDC.
    apply_brdf : bool, default False
        Apply ``luma_ge.imagery_correction.BRDF_Correction`` with Sentinel-2's
        10.3-degree half-swath view zenith angle.
    apply_topo_correction : bool, default False
        Apply ``luma_ge.imagery_correction.Topographic_Correction`` (SCSc at 10 m).
    dem : ee.Image or None, default None
        Optional custom elevation image passed to ``Topographic_Correction``
        (defaults to NASADEM inside ``luma_ge``).
    """
    #retrieval parameters
    clear_threshold: float = 0.60
    qa_band: CloudScoreBand = "cs_cdf"
    reflectance_scale: float = DEFAULT_CCDC_REFLECTANCE_SCALE
    cloud_cover: float | None = None
    apply_brdf: bool = False
    apply_topo_correction: bool = False #set to false since ccdc can eliminates effect of terrain
    dem: ee.Image | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.clear_threshold <= 1.0):
            raise ValueError(
                "Sentinel2Options.clear_threshold must lie in [0.0, 1.0], "
                f"got {self.clear_threshold!r}."
            )
        if self.qa_band not in ("cs_cdf", "cs"):
            raise ValueError(
                f"Sentinel2Options.qa_band must be 'cs_cdf' or 'cs', got {self.qa_band!r}."
            )
        if self.reflectance_scale <= 0:
            raise ValueError(
                "Sentinel2Options.reflectance_scale must be > 0, "
                f"got {self.reflectance_scale!r}."
            )
        if self.cloud_cover is not None and not (0.0 < self.cloud_cover <= 100.0):
            raise ValueError(
                f"Sentinel2Options.cloud_cover must lie in (0, 100], got {self.cloud_cover!r}."
            )

#core function to retrieve get collection
def get_collection(
    roi: ee.Geometry,
    start_date: str = "2019-01-01",
    end_date: str = "2025-12-31",
    *,
    options: Sentinel2Options | None = None,
    clear_threshold: float | None = None,
    qa_band: CloudScoreBand | None = None,
    reflectance_scale: float | None = None,
    cloud_cover: float | None = None,
    apply_brdf: bool | None = None,
    apply_topo_correction: bool | None = None,
    dem: ee.Image | None = None,
) -> ee.ImageCollection:
    """Build preprocessed Sentinel-2 L2A time series for CCDC using Luma backend

    Parameters
    ----------
    roi : ee.Geometry
        Region of interest used to spatially filter collections.
    start_date : str, default '2019-01-01'
        Inclusive start date (``YYYY-MM-DD``).
    end_date : str, default '2025-12-31'
        Exclusive end date (``YYYY-MM-DD``).
    options : Sentinel2Options, optional
        Base option bundle. Individual keyword arguments override fields on
        ``options`` when explicitly provided.
    clear_threshold : float, optional
        Override for :attr:`Sentinel2Options.clear_threshold`.
    qa_band : {'cs_cdf', 'cs'}, optional
        Override for :attr:`Sentinel2Options.qa_band`.
    reflectance_scale : float, optional
        Override for :attr:`Sentinel2Options.reflectance_scale`.
    cloud_cover : float, optional
        Override for :attr:`Sentinel2Options.cloud_cover`.
    apply_brdf : bool, optional
        Override for :attr:`Sentinel2Options.apply_brdf`.
    apply_topo_correction : bool, optional
        Override for :attr:`Sentinel2Options.apply_topo_correction`.
    dem : ee.Image, optional
        Override for :attr:`Sentinel2Options.dem`.

    Returns
    -------
    ee.ImageCollection
        Harmonized six-band uppercase collection (``BLUE..SWIR2``) with
        ``system:time_start`` preserved.
    """
    base = options if options is not None else Sentinel2Options()
    overrides: dict[str, object] = {}
    if clear_threshold is not None:
        overrides["clear_threshold"] = clear_threshold
    if qa_band is not None:
        overrides["qa_band"] = qa_band
    if reflectance_scale is not None:
        overrides["reflectance_scale"] = reflectance_scale
    if cloud_cover is not None:
        overrides["cloud_cover"] = cloud_cover
    if apply_brdf is not None:
        overrides["apply_brdf"] = apply_brdf
    if apply_topo_correction is not None:
        overrides["apply_topo_correction"] = apply_topo_correction
    if dem is not None:
        overrides["dem"] = dem

    opts = replace(base, **overrides) if overrides else base

    rd = Reflectance_Data(log_level=logging.WARNING)
    s2_cfg = rd.S2_DATASETS["S2_SR"]

    s2_col = (
        ee.ImageCollection(s2_cfg["collection"])
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    if opts.cloud_cover is not None:
        s2_col = s2_col.filter(ee.Filter.lt(s2_cfg["cloud_property"], opts.cloud_cover))

    cs_plus = (
        ee.ImageCollection(CLOUD_SCORE_PLUS_COLLECTION_ID)
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )

    s2_linked = s2_col.linkCollection(cs_plus, [opts.qa_band])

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

    # Native S2 L2A bands from rename_s2_bands() are 0..10000 DN.
    # Fuse masking, renaming, optional BRDF/SCSc, and band selection into a single .map()
    # pass to keep GEE's expression graph shallow and avoid copying ~80 unused properties.
    target_bands = list(OPTICAL_BANDS)
    multiplier = float(opts.reflectance_scale) / 10000.0

    def _process_scene(img: ee.Image) -> ee.Image:
        if opts.qa_band == "cs_cdf":
            masked = rd.mask_s2_clouds(img, threshold=opts.clear_threshold)
        else:
            masked = img.updateMask(img.select(opts.qa_band).gte(opts.clear_threshold)).copyProperties(
                img, img.propertyNames()
            )
        out = rd.rename_s2_bands(masked)
        if brdf_corrector is not None:
            out = brdf_corrector.correct_image(
                out,
                band_list=brdf_corrector.DEFAULT_OPTICAL_BANDS,
                max_satellite_zenith=brdf_corrector.S2_MAX_SATELLITE_ZENITH,
                verbose=False,
            )
        if topo_corrector is not None:
            out = topo_corrector.correct_image(
                out,
                dem=topo_dem,
                scale=10,
                band_list=topo_corrector.DEFAULT_OPTICAL_BANDS,
                verbose=False,
            )
        out = out.select(target_bands)
        if multiplier != 1.0:
            out = out.multiply(multiplier)
        return out.copyProperties(img, ["system:time_start"])

    return s2_linked.map(_process_scene)
