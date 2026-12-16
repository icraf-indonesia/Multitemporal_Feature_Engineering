"""Core CCDC specifications, fitting, mosaic loading, export prep, and ``CCDCModel``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import ee

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ccdc_segment.ccdc.diagnostics import PixelTrajectory

from ccdc_segment.constants import (
    CCDC_CORE_EXPORT_BANDS,
    DEFAULT_CCDC_REFLECTANCE_SCALE,
    DEFAULT_REFLECTANCE_MAX,
    DEFAULT_REFLECTANCE_MIN,
    DEFAULT_TOL_YEARS,
    OPTICAL_BANDS,
)

BandCase = Literal["lower", "upper"]


@dataclass(frozen=True)
class ReflectanceBounds:
    """Physical surface reflectance validity interval (0..1 scale).

    Parameters
    ----------
    min : float, default -0.05
        Strict lower plausibility bound (accommodates slight atmospheric
        over-correction over dark water and steep terrain shadows).
    max : float, default 1.0
        Strict upper plausibility ceiling for diffuse surface reflectance.
    """

    min: float = DEFAULT_REFLECTANCE_MIN
    max: float = DEFAULT_REFLECTANCE_MAX

    def __post_init__(self) -> None:
        if self.min >= self.max:
            raise ValueError(
                f"ReflectanceBounds.min ({self.min}) must be strictly less than max ({self.max})."
            )

#CCDC parameters definition
@dataclass(frozen=True)
class CCDCParams:
    """Parameters for ``ee.Algorithms.TemporalSegmentation.Ccdc``.

    Notes
    -----
    The LASSO regularization parameter ``lambda_`` uses a trailing underscore
    because ``lambda`` is a Python keyword; :meth:`to_ee_params` translates it
    to ``"lambda"`` when invoking Earth Engine.

    The default ``lambda_=20.0`` is calibrated for input reflectance scaled to
    ``[0, 10000]``. Feeding ``[0, 1]`` reflectance with ``lambda_=20.0`` will
    over-penalize harmonic terms unless ``lambda_`` is rescaled accordingly.
    """
    #define breakpoint bands, as main indicator of change
    breakpoint_bands: tuple[str, ...] = ("GREEN", "RED", "NIR", "SWIR1", "SWIR2")
    tmask_bands: tuple[str, ...] | None = None
    date_format: int = 1
    min_observations: int = 6
    chi_square_probability: float = 0.99
    min_num_of_years_scaler: float = 1.33
    lambda_: float = 20.0
    max_iterations: int = 25000

    def __post_init__(self) -> None:
        bp = tuple(self.breakpoint_bands)
        if not bp:
            raise ValueError("CCDCParams.breakpoint_bands must contain at least one band.")
        object.__setattr__(self, "breakpoint_bands", bp)

        if self.tmask_bands is not None:
            tm = tuple(self.tmask_bands)
            if len(tm) != 2:
                raise ValueError(
                    f"CCDCParams.tmask_bands must have exactly 2 bands when set, got {tm!r}."
                )
            object.__setattr__(self, "tmask_bands", tm)

        if self.date_format not in (0, 1, 2):
            raise ValueError(
                f"CCDCParams.date_format must be 0 (Jdays), 1 (fractional years), "
                f"or 2 (unix ms); got {self.date_format!r}."
            )
        if self.min_observations < 1:
            raise ValueError(
                f"CCDCParams.min_observations must be >= 1, got {self.min_observations!r}."
            )
        if not (0.0 < self.chi_square_probability < 1.0):
            raise ValueError(
                "CCDCParams.chi_square_probability must lie strictly in (0, 1), "
                f"got {self.chi_square_probability!r}."
            )
        if self.min_num_of_years_scaler <= 0:
            raise ValueError(
                "CCDCParams.min_num_of_years_scaler must be > 0, "
                f"got {self.min_num_of_years_scaler!r}."
            )
        if self.lambda_ < 0:
            raise ValueError(f"CCDCParams.lambda_ must be >= 0, got {self.lambda_!r}.")
        if self.max_iterations < 1:
            raise ValueError(
                f"CCDCParams.max_iterations must be >= 1, got {self.max_iterations!r}."
            )
    #choose breakpoint bands for landsat
    #more  band is choosen since landsat have less acquisition in a single month
    @classmethod
    def landsat(cls, **overrides: Any) -> CCDCParams:
        """Preset calibrated for harmonized Landsat 4/5/7/8/9 time series.

        Uses five breakpoint bands (``GREEN``, ``RED``, ``NIR``, ``SWIR1``,
        ``SWIR2``) and Tmask outlier screening on ``('GREEN', 'SWIR1')``.
        """
        base = cls(
            breakpoint_bands=("GREEN", "RED", "NIR", "SWIR1", "SWIR2"),
            tmask_bands=("GREEN", "SWIR1"),
        )
        return replace(base, **overrides) if overrides else base

    #sentinel-2 breakpoint band focus on more several bands containing more information
    @classmethod
    def sentinel2(cls, **overrides: Any) -> CCDCParams:
        """Preset calibrated for Sentinel-2 L2A (Cloud Score+ masked) time series.

        Uses four breakpoint bands (``GREEN``, ``RED``, ``NIR``, ``SWIR1``)
        and disables Tmask (relying on Cloud Score+ masking upstream).
        """
        base = cls(
            breakpoint_bands=("GREEN", "RED", "NIR", "SWIR1"),
            tmask_bands=None,
        )
        return replace(base, **overrides) if overrides else base

    def to_ee_params(self, collection: ee.ImageCollection) -> dict[str, Any]:
        """Build the keyword-argument dictionary for GEE's CCDC algorithm.

        Parameters
        ----------
        collection : ee.ImageCollection
            Harmonized optical collection (typically scaled to ``0..10000``).

        Returns
        -------
        dict[str, Any]
            Parameters ready to unpack into
            ``ee.Algorithms.TemporalSegmentation.Ccdc(**params)``.
        """
        params: dict[str, Any] = {
            "collection": collection,
            "breakpointBands": list(self.breakpoint_bands),
            "dateFormat": self.date_format,
            "minObservations": self.min_observations,
            "chiSquareProbability": self.chi_square_probability,
            "minNumOfYearsScaler": self.min_num_of_years_scaler,
            "lambda": self.lambda_,
            "maxIterations": self.max_iterations,
        }
        if self.tmask_bands is not None:
            params["tmaskBands"] = list(self.tmask_bands)
        return params


@dataclass(frozen=True)
class CCDCProfile:
    """Asset metadata profile describing how a CCDC image encodes coefficients.

    Parameters
    ----------
    bands : tuple[str, ...], default OPTICAL_BANDS
        Canonical uppercase optical band names (``BLUE..SWIR2``, aligned with
        ``luma_ge``) emitted during synthetic reconstruction.
    coef_scale : float, default 10000.0
        Divisor converting stored ``*_coefs`` into ``0..1`` reflectance
        (``10000.0`` for custom pipeline runs; ``1.0`` for ``GOOGLE/GLOBAL_CCDC/V1``).
    coef_case : {'lower', 'upper'}, default 'upper'
        Case of band prefixes inside stored ``*_coefs`` bands (``'upper'`` ->
        ``BLUE_coefs`` for ``luma_ge`` runs, legacy Landsat tiles, and global
        CCDC; ``'lower'`` -> ``blue_coefs`` for GEE JS Sentinel-2 tiles).
    harm_case : {'lower', 'upper'}, default 'upper'
        Case of output band prefixes for harmonic amplitude/phase images
        (``'upper'`` -> ``NIR_amp``; ``'lower'`` -> ``nir_amp``).
    tol_years : float, default 1.0
        Maximum temporal distance (years) allowed when extrapolating from the
        nearest CCDC segment.
    bounds : ReflectanceBounds, optional
        Physical plausibility interval applied across all reconstructed bands.
    """

    bands: tuple[str, ...] = OPTICAL_BANDS
    coef_scale: float = DEFAULT_CCDC_REFLECTANCE_SCALE
    coef_case: BandCase = "upper"
    harm_case: BandCase = "upper"
    tol_years: float = DEFAULT_TOL_YEARS
    bounds: ReflectanceBounds = field(default_factory=ReflectanceBounds)

    def __post_init__(self) -> None:
        normalized_bands = tuple(b.upper() for b in self.bands)
        if not normalized_bands:
            raise ValueError("CCDCProfile.bands must contain at least one band.")
        object.__setattr__(self, "bands", normalized_bands)

        if self.coef_scale <= 0:
            raise ValueError(f"CCDCProfile.coef_scale must be > 0, got {self.coef_scale!r}.")
        if self.coef_case not in ("lower", "upper"):
            raise ValueError(
                f"CCDCProfile.coef_case must be 'lower' or 'upper', got {self.coef_case!r}."
            )
        if self.harm_case not in ("lower", "upper"):
            raise ValueError(
                f"CCDCProfile.harm_case must be 'lower' or 'upper', got {self.harm_case!r}."
            )
        if self.tol_years < 0:
            raise ValueError(f"CCDCProfile.tol_years must be >= 0, got {self.tol_years!r}.")

    def coef_band_name(self, band: str) -> str:
        """Resolve the stored coefficient array band name for a canonical band."""
        prefix = band.upper() if self.coef_case == "upper" else band.lower()
        return f"{prefix}_coefs"

    def rmse_band_name(self, band: str) -> str:
        """Resolve the stored RMSE array band name for a canonical band."""
        prefix = band.upper() if self.coef_case == "upper" else band.lower()
        return f"{prefix}_rmse"

    def harmonic_band_names(
        self,
        band: str,
        output_case: BandCase | None = None,
    ) -> tuple[str, str]:
        """Resolve output ``(amplitude, phase)`` band names for a canonical band."""
        case = self.harm_case if output_case is None else output_case
        if case not in ("lower", "upper"):
            raise ValueError(f"output_case must be 'lower' or 'upper', got {case!r}.")
        prefix = band.upper() if case == "upper" else band.lower()
        return f"{prefix}_amp", f"{prefix}_phase"

    @classmethod
    def standard(cls, **overrides: Any) -> CCDCProfile:
        """Preset for Python ``luma_ge``-backed CCDC outputs (scale=10000, uppercase ``BLUE_coefs``)."""
        base = cls(coef_scale=10000.0, coef_case="upper", harm_case="upper")
        return replace(base, **overrides) if overrides else base

    @classmethod
    def s2_legacy(cls, **overrides: Any) -> CCDCProfile:
        """Preset for pre-exported GEE JS Sentinel-2 CCDC tiles (scale=10000, lowercase ``blue_coefs``).

        Still reconstructs canonical uppercase ``BLUE..SWIR2`` synthetic bands
        for seamless ``luma_ge`` predictor compatibility.
        """
        base = cls(coef_scale=10000.0, coef_case="lower", harm_case="lower")
        return replace(base, **overrides) if overrides else base

    @classmethod
    def landsat_legacy(cls, **overrides: Any) -> CCDCProfile:
        """Preset for legacy Landsat CCDC assets (scale=10000, uppercase ``BLUE_coefs`` and ``NIR_amp``)."""
        base = cls(coef_scale=10000.0, coef_case="upper", harm_case="upper")
        return replace(base, **overrides) if overrides else base

    @classmethod
    def google_global(cls, **overrides: Any) -> CCDCProfile:
        """Preset for ``GOOGLE/GLOBAL_CCDC/V1`` (scale=1.0, uppercase ``BLUE_coefs``)."""
        base = cls(coef_scale=1.0, coef_case="upper", harm_case="upper")
        return replace(base, **overrides) if overrides else base


@dataclass(frozen=True)
class SegmentMatch:
    """Result of per-pixel nearest CCDC segment lookup at a target date.

    Attributes
    ----------
    idx : ee.Image
        Integer band holding the 0-based index of the temporally closest segment.
    gap : ee.Image
        Float band named ``'gap_years'`` giving temporal distance ``d(t, s*)`` in
        years (``0`` whenever ``t`` falls inside ``[tStart, tEnd]``).
    t_start : ee.Image
        1D array band ``'tStart'`` from the input CCDC image.
    t_end : ee.Image
        1D array band ``'tEnd'`` from the input CCDC image.
    """

    idx: ee.Image
    gap: ee.Image
    t_start: ee.Image
    t_end: ee.Image


def run_ccdc(
    collection: ee.ImageCollection,
    params: CCDCParams | None = None,
) -> ee.Image:
    """Execute GEE Continuous Change Detection and Classification (CCDC).

    Parameters
    ----------
    collection : ee.ImageCollection
        Harmonized optical time-series collection (scaled to ``0..10000`` for
        standard ``lambda_=20`` regularization).
    params : CCDCParams, optional
        CCDC hyperparameter configuration. Defaults to :class:`CCDCParams`
        (five breakpoint bands, ``date_format=1``, ``min_observations=6``,
        ``chi_square_probability=0.99``, ``lambda_=20``).

    Returns
    -------
    ee.Image
        Multi-band array image containing segment timing (``tStart``, ``tEnd``,
        ``tBreak``, ``changeProb``) and harmonic regression coefficients
        (``*_coefs``).
    """
    cfg = params if params is not None else CCDCParams()
    return ee.Algorithms.TemporalSegmentation.Ccdc(**cfg.to_ee_params(collection))


def load_ccdc_mosaic(
    source: str | Sequence[str] | ee.ImageCollection,
    aoi: ee.Geometry | None = None,
    *,
    is_collection: bool = False,
) -> ee.Image:
    """Load and mosaic one or more pre-exported CCDC GEE assets.

    Parameters
    ----------
    source : str, Sequence[str], or ee.ImageCollection
        One of:
        - An ``ee.ImageCollection`` of CCDC tiles (e.g. ``GOOGLE/GLOBAL_CCDC/V1``),
        - A sequence of GEE ``ee.Image`` asset IDs to mosaic,
        - A single GEE ``ee.Image`` asset ID (or ``ImageCollection`` ID when
          ``is_collection=True``).
    aoi : ee.Geometry, optional
        If provided, filters ``ImageCollection`` sources by bounds before
        mosaicking and clips the final mosaic to ``aoi``.
    is_collection : bool, default False
        When ``source`` is a single string asset ID, set ``True`` to load it
        as ``ee.ImageCollection(source)`` (e.g. ``'GOOGLE/GLOBAL_CCDC/V1'``)
        instead of ``ee.Image(source)``.

    Returns
    -------
    ee.Image
        Seamless CCDC array image mosaic, optionally clipped to ``aoi``.
    """
    if isinstance(source, str):
        if is_collection:
            col = ee.ImageCollection(source)
            if aoi is not None:
                col = col.filterBounds(aoi)
            mosaic = col.mosaic()
        else:
            mosaic = ee.Image(source)
    elif isinstance(source, ee.ImageCollection):
        col = source.filterBounds(aoi) if aoi is not None else source
        mosaic = col.mosaic()
    elif isinstance(source, Sequence):
        if not source:
            raise ValueError("source must contain at least one CCDC tile asset ID.")
        images = [ee.Image(tile_id) if isinstance(tile_id, str) else tile_id for tile_id in source]
        mosaic = ee.ImageCollection(images).mosaic()
    else:
        raise TypeError(
            "source must be a GEE asset ID string, a sequence of tile IDs, "
            f"or an ee.ImageCollection; got {type(source).__name__}."
        )

    return mosaic.clip(aoi) if aoi is not None else mosaic


def prepare_ccdc_for_export(
    ccdc_image: ee.Image,
    *,
    bands: Sequence[str] | None = None,
    include_rmse: bool = False,
    include_magnitude: bool = False,
    include_num_obs: bool = False,
) -> ee.Image:
    """Trim a raw CCDC output image to the bands required downstream.

    By default retains ``tStart``, ``tEnd``, ``tBreak``, ``changeProb``, and
    ``.*_coefs`` to minimize asset storage. Set ``include_rmse=True`` when
    downstream Mode B trajectory stacks require ``<BAND>_rmse`` and Change
    Signal-to-Noise Ratio (``CSNR``).

    Parameters
    ----------
    ccdc_image : ee.Image
        Raw output image from :func:`run_ccdc`.
    bands : Sequence[str], optional
        Explicit band names or GEE regex selectors to retain. Overrides
        ``include_rmse``, ``include_magnitude``, and ``include_num_obs`` when provided.
    include_rmse : bool, default False
        Also retain ``.*_rmse`` array bands (needed for Mode B CSNR features).
    include_magnitude : bool, default False
        Also retain ``.*_magnitude`` breakpoint jump bands.
    include_num_obs : bool, default False
        Also retain ``numObs`` per-segment observation counts.

    Returns
    -------
    ee.Image
        Band-trimmed CCDC array image ready for asset export with
        ``pyramidingPolicy={'.default': 'sample'}``.
    """
    if bands is not None:
        band_list = list(bands)
    else:
        band_list = list(CCDC_CORE_EXPORT_BANDS)
        if include_num_obs:
            band_list.append("numObs")
        if include_rmse:
            band_list.append(".*_rmse")
        if include_magnitude:
            band_list.append(".*_magnitude")

    if not band_list:
        raise ValueError("bands must contain at least one band name or regex selector.")
    return ccdc_image.select(band_list)


@dataclass(frozen=True)
class CCDCModel:
    """Ergonomic, immutable wrapper pairing a CCDC ``ee.Image`` with its metadata profile.

    Every method delegates directly to the pure stateless functions in
    :mod:`ccdc_segment.ccdc.core` and :mod:`ccdc_segment.ccdc.reconstruct_trajectory`,
    eliminating repeated ``coef_scale``, ``coef_case``, ``tol_years``, and
    reflectance-bound arguments across calls.

    Parameters
    ----------
    image : ee.Image
        CCDC array image (either fitted on-the-fly or loaded from exported tiles).
    profile : CCDCProfile, optional
        Asset metadata profile describing coefficient scaling, band casing, and
        validity thresholds. Defaults to :meth:`CCDCProfile.standard`.
    """

    image: ee.Image
    profile: CCDCProfile = field(default_factory=CCDCProfile.standard)

    @classmethod
    def from_tiles(
        cls,
        source: str | Sequence[str] | ee.ImageCollection,
        aoi: ee.Geometry | None = None,
        *,
        profile: CCDCProfile | None = None,
        is_collection: bool = False,
    ) -> CCDCModel:
        """Load and mosaic pre-exported CCDC tile asset(s) into a :class:`CCDCModel`."""
        mosaic = load_ccdc_mosaic(source, aoi=aoi, is_collection=is_collection)
        return cls(
            image=mosaic,
            profile=profile if profile is not None else CCDCProfile.standard(),
        )

    @classmethod
    def fit(
        cls,
        collection: ee.ImageCollection,
        *,
        params: CCDCParams | None = None,
        profile: CCDCProfile | None = None,
    ) -> CCDCModel:
        """Fit CCDC on a harmonized optical collection and wrap the resulting array image."""
        ccdc_img = run_ccdc(collection, params=params)
        return cls(
            image=ccdc_img,
            profile=profile if profile is not None else CCDCProfile.standard(),
        )

    def nearest_segment(self, target_date: float | ee.Number) -> SegmentMatch:
        """Delegate to :func:`ccdc_segment.ccdc.reconstruct_trajectory.nearest_segment`."""
        from ccdc_segment.ccdc.reconstruct_trajectory import nearest_segment

        return nearest_segment(self.image, target_date)

    def synthetic(
        self,
        target_date: float | ee.Number,
        *,
        bands: Sequence[str] | None = None,
        fill_holes: bool = True,
        min_neighbors: int = 5,
        include_diagnostics: bool = True,
    ) -> ee.Image:
        """Reconstruct a trend-clamped synthetic reflectance stack at ``target_date``."""
        from ccdc_segment.ccdc.reconstruct_trajectory import get_synthetic_stack

        return get_synthetic_stack(
            self.image,
            target_date,
            profile=self.profile,
            bands=bands,
            fill_holes=fill_holes,
            min_neighbors=min_neighbors,
            include_diagnostics=include_diagnostics,
        )

    def synthetic_series(
        self,
        years: Sequence[int],
        season_fraction: float = 0.50,
        **kwargs: Any,
    ) -> dict[int, ee.Image]:
        """Reconstruct synthetic reflectance stacks for multiple calendar years."""
        from ccdc_segment.ccdc.reconstruct_trajectory import get_multi_year_stacks

        return get_multi_year_stacks(
            self.image,
            years,
            season_fraction=season_fraction,
            profile=self.profile,
            **kwargs,
        )

    def harmonics(
        self,
        target_date: float | ee.Number,
        *,
        bands: Sequence[str] = ("NIR", "RED", "SWIR1"),
        orders: Sequence[int] = (1,),
        include_total_amplitude: bool = False,
        output_case: BandCase | None = None,
    ) -> ee.Image:
        """Extract multi-order harmonic amplitude and phase at ``target_date``."""
        from ccdc_segment.ccdc.reconstruct_trajectory import get_harmonics

        return get_harmonics(
            self.image,
            target_date,
            profile=self.profile,
            bands=bands,
            orders=orders,
            include_total_amplitude=include_total_amplitude,
            output_case=output_case,
        )

    def trajectory(
        self,
        target_date: float | ee.Number,
        *,
        bands: Sequence[str] | None = None,
        indices: Sequence[str] = ("NBR", "NDVI", "NDMI", "MNDWI", "EVI"),
        harmonic_bands: Sequence[str] = ("NIR", "RED", "SWIR1"),
        harmonic_orders: Sequence[int] = (1, 2, 3),
        harmonic_output_case: BandCase | None = None,
        include_context: bool = True,
        context_indices: Sequence[str] = ("NBR", "NDVI"),
        include_csnr: bool = False,
    ) -> ee.Image:
        """Extract Mode B segment-invariant trajectory features at ``target_date``."""
        from ccdc_segment.ccdc.reconstruct_trajectory import get_trajectory_features

        return get_trajectory_features(
            self.image,
            target_date,
            profile=self.profile,
            bands=bands,
            indices=indices,
            harmonic_bands=harmonic_bands,
            harmonic_orders=harmonic_orders,
            harmonic_output_case=harmonic_output_case,
            include_context=include_context,
            context_indices=context_indices,
            include_csnr=include_csnr,
        )

    def trajectory_series(
        self,
        years: Sequence[int],
        season_fraction: float = 0.50,
        **kwargs: Any,
    ) -> dict[int, ee.Image]:
        """Slice Mode B segment-invariant trajectory stacks across multiple years."""
        from ccdc_segment.ccdc.reconstruct_trajectory import get_multi_year_trajectories

        return get_multi_year_trajectories(
            self.image,
            years,
            season_fraction=season_fraction,
            profile=self.profile,
            **kwargs,
        )

    def stable_in_period(
        self,
        start_year: float,
        end_year: float,
        *,
        apply_slope_filter: bool = True,
        drift_bands: Sequence[str] = ("NIR", "SWIR1"),
        max_drift: float = 0.12,
        midpoint_offset: float = 0.50,
    ) -> ee.Image:
        """Compute the binary multi-epoch stability mask over ``[start_year, end_year]``."""
        from ccdc_segment.ccdc.reconstruct_trajectory import stable_in_period

        return stable_in_period(
            self.image,
            start_year,
            end_year,
            profile=self.profile,
            apply_slope_filter=apply_slope_filter,
            drift_bands=drift_bands,
            max_drift=max_drift,
            midpoint_offset=midpoint_offset,
        )

    def break_mask(
        self,
        start_year: float,
        end_year: float,
        *,
        apply_slope_filter: bool = False,
        drift_bands: Sequence[str] = ("NIR", "SWIR1"),
        max_drift: float = 0.12,
        midpoint_offset: float = 0.50,
    ) -> ee.Image:
        """Build a binary ``has_break`` mask over ``[start_year, end_year]``."""
        from ccdc_segment.ccdc.reconstruct_trajectory import extract_break_mask

        return extract_break_mask(
            self.image,
            start_year,
            end_year,
            profile=self.profile,
            apply_slope_filter=apply_slope_filter,
            drift_bands=drift_bands,
            max_drift=max_drift,
            midpoint_offset=midpoint_offset,
        )

    def prepare_for_export(
        self,
        *,
        bands: Sequence[str] | None = None,
        include_rmse: bool = False,
        include_magnitude: bool = False,
        include_num_obs: bool = False,
    ) -> ee.Image:
        """Trim the underlying CCDC image to bands required for downstream export."""
        return prepare_ccdc_for_export(
            self.image,
            bands=bands,
            include_rmse=include_rmse,
            include_magnitude=include_magnitude,
            include_num_obs=include_num_obs,
        )

    def sample_trajectory(
        self,
        obs_collection: ee.ImageCollection,
        lon: float,
        lat: float,
        *,
        band: str = "NIR",
        scale: float = 20,
        obs_scale: float = 10000.0,
        fit_collection: ee.ImageCollection | None = None,
    ) -> PixelTrajectory:
        """Sample CCDC segments and real observations at one pixel (data only)."""
        from ccdc_segment.ccdc.diagnostics import sample_pixel_trajectory

        return sample_pixel_trajectory(
            self,
            obs_collection,
            lon,
            lat,
            band=band,
            scale=scale,
            obs_scale=obs_scale,
            fit_collection=fit_collection,
        )

    def plot_trajectory(
        self,
        obs_collection: ee.ImageCollection,
        lon: float,
        lat: float,
        *,
        band: str = "NIR",
        scale: float = 20,
        obs_scale: float = 10000.0,
        fit_collection: ee.ImageCollection | None = None,
        ax: Axes | None = None,
        show_trend: bool = True,
        show_residuals: bool = True,
        title: str | None = None,
    ) -> tuple[Figure, PixelTrajectory]:
        """Sample and plot CCDC fitted segments against real observations at one pixel."""
        from ccdc_segment.ccdc.diagnostics import (
            plot_ccdc_trajectory,
            sample_pixel_trajectory,
        )

        traj = sample_pixel_trajectory(
            self,
            obs_collection,
            lon,
            lat,
            band=band,
            scale=scale,
            obs_scale=obs_scale,
            fit_collection=fit_collection,
        )
        fig = plot_ccdc_trajectory(
            traj,
            ax=ax,
            show_trend=show_trend,
            show_residuals=show_residuals,
            title=title,
        )
        return fig, traj

    def plot_fit_panel(
        self,
        obs_collection: ee.ImageCollection,
        lon: float,
        lat: float,
        *,
        bands: Sequence[str] = ("GREEN", "NIR", "SWIR1"),
        fit_collection: ee.ImageCollection | None = None,
        scale: float = 20,
        obs_scale: float = 10000.0,
        show_trend: bool = True,
    ) -> tuple[Figure, dict[str, PixelTrajectory]]:
        """Plot a stacked multi-band diagnostic panel at one pixel."""
        from ccdc_segment.ccdc.diagnostics import plot_fit_panel

        return plot_fit_panel(
            self,
            obs_collection,
            lon,
            lat,
            bands=bands,
            fit_collection=fit_collection,
            scale=scale,
            obs_scale=obs_scale,
            show_trend=show_trend,
        )

    def summarize_fit_quality(
        self,
        obs_collection: ee.ImageCollection,
        points: Mapping[str, tuple[float, float]],
        *,
        bands: Sequence[str] = ("GREEN", "NIR", "SWIR1"),
        fit_collection: ee.ImageCollection | None = None,
        scale: float = 20,
        obs_scale: float = 10000.0,
        rmse_thresholds: Mapping[str, float] | None = None,
    ) -> pd.DataFrame:
        """Build a multi-point x multi-band fit-quality QA table (data only)."""
        from ccdc_segment.ccdc.diagnostics import summarize_fit_quality

        return summarize_fit_quality(
            self,
            obs_collection,
            points,
            bands=bands,
            fit_collection=fit_collection,
            scale=scale,
            obs_scale=obs_scale,
            rmse_thresholds=rmse_thresholds,
        )
