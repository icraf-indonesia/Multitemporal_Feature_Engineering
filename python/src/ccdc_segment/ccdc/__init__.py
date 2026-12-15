"""Sensor-agnostic CCDC temporal segmentation subpackage."""

from __future__ import annotations

from ccdc_segment.ccdc.core import (
    BandCase,
    CCDCModel,
    CCDCParams,
    CCDCProfile,
    ReflectanceBounds,
    SegmentMatch,
    load_ccdc_mosaic,
    prepare_ccdc_for_export,
    run_ccdc,
)
from ccdc_segment.ccdc.reconstruct_trajectory import (
    TRAJECTORY_INDICES,
    extract_break_mask,
    fill_isolated,
    get_harmonics,
    get_multi_year_stacks,
    get_multi_year_trajectories,
    get_synthetic_stack,
    get_trajectory_features,
    nearest_segment,
    stable_in_period,
)

__all__ = [
    "BandCase",
    "CCDCModel",
    "CCDCParams",
    "CCDCProfile",
    "ReflectanceBounds",
    "SegmentMatch",
    "TRAJECTORY_INDICES",
    "extract_break_mask",
    "fill_isolated",
    "get_harmonics",
    "get_multi_year_stacks",
    "get_multi_year_trajectories",
    "get_synthetic_stack",
    "get_trajectory_features",
    "load_ccdc_mosaic",
    "nearest_segment",
    "prepare_ccdc_for_export",
    "run_ccdc",
    "stable_in_period",
]
