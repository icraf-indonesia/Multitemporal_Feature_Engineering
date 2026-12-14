"""Lightweight CCDC wrapper"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import ee

from ccdc_segment.ccdc.fit import load_ccdc_mosaic, prepare_ccdc_for_export, run_ccdc
from ccdc_segment.ccdc.reconstruct import (
    get_harmonics,
    get_multi_year_stacks,
    get_synthetic_stack,
    nearest_segment,
)
from ccdc_segment.ccdc.specs import BandCase, CCDCParams, CCDCProfile, SegmentMatch
from ccdc_segment.ccdc.stability import stable_in_period
from python.src.ccdc_segment.ccdc.trajectory_features import (
    TRAJECTORY_INDICES,
    extract_break_mask,
    get_multi_year_trajectories,
    get_trajectory_features,
)


@dataclass(frozen=True)
class CCDCModel:
    """Ergonomic, immutable wrapper pairing a CCDC ``ee.Image`` with its metadata profile.

    Every method delegates directly to the pure stateless functions in
    :mod:`ccdc_segment.ccdc.reconstruct`, :mod:`ccdc_segment.ccdc.stability`,
    and :mod:`ccdc_segment.ccdc.fit`, eliminating repeated ``coef_scale``,
    ``coef_case``, ``tol_years``, and reflectance-bound arguments across calls.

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
        """Delegate to :func:`ccdc_segment.ccdc.reconstruct.nearest_segment`."""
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
        indices: Sequence[str] = TRAJECTORY_INDICES,
        harmonic_bands: Sequence[str] = ("NIR", "RED", "SWIR1"),
        harmonic_orders: Sequence[int] = (1, 2, 3),
        harmonic_output_case: BandCase | None = None,
        include_context: bool = True,
        context_indices: Sequence[str] = ("NBR", "NDVI"),
        include_csnr: bool = False,
    ) -> ee.Image:
        """Extract Mode B segment-invariant trajectory features at ``target_date``."""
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
