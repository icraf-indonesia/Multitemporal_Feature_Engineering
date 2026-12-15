"""``ccdc_segment``: Modular Google Earth Engine Python API library for CCDC.

Provides stage-based optical harmonization (Landsat 5/7/8/9 and Sentinel-2 +
Cloud Score+), monthly/seasonal compositing, sensor-agnostic CCDC fitting,
trend-clamped synthetic reflectance reconstruction, harmonic phenology metrics,
multi-epoch stability filtering, and tiled batch export orchestration.
"""

from __future__ import annotations

from ccdc_segment import (
    augmentation,
    ccdc,
    config,
    constants,
    export,
    feature_engineering,
    inputs,
)
from ccdc_segment.augmentation import (
    GOOGLE_EMBEDDING_BANDS,
    GOOGLE_EMBEDDING_COLLECTION,
    IsolationForestDetector,
    OutlierDetector,
    OutlierFilterResult,
    SimilaritySearchResult,
    SOMOutlierDetector,
    dataframe_to_feature_collection,
    extract_samples_to_csv,
    filter_outliers,
    make_outlier_detector,
    search_similar_samples,
)
from ccdc_segment.ccdc import (
    TRAJECTORY_INDICES,
    CCDCModel,
    CCDCParams,
    CCDCProfile,
    ReflectanceBounds,
    SegmentMatch,
    extract_break_mask,
    fill_isolated,
    get_harmonics,
    get_multi_year_stacks,
    get_multi_year_trajectories,
    get_synthetic_stack,
    get_trajectory_features,
    load_ccdc_mosaic,
    nearest_segment,
    prepare_ccdc_for_export,
    run_ccdc,
    stable_in_period,
)
from ccdc_segment.config import ExportDefaults, ProjectConfig, SeasonFractions
from ccdc_segment.export import (
    ExportTaskRecord,
    asset_exists,
    export_ccdc_tiles,
    export_to_asset,
    export_to_drive,
    make_tile_grid,
)
from ccdc_segment.feature_engineering import FeatureStackBundle, build_feature_stacks
from ccdc_segment.inputs import (
    LandsatOptions,
    Sentinel2Options,
    get_optical_collection,
    seasonal_composite,
    to_monthly_median,
)

__version__ = "0.1.0"

__all__ = [
    "CCDCModel",
    "CCDCParams",
    "CCDCProfile",
    "ExportDefaults",
    "ExportTaskRecord",
    "FeatureStackBundle",
    "GOOGLE_EMBEDDING_BANDS",
    "GOOGLE_EMBEDDING_COLLECTION",
    "IsolationForestDetector",
    "LandsatOptions",
    "OutlierDetector",
    "OutlierFilterResult",
    "ProjectConfig",
    "ReflectanceBounds",
    "SOMOutlierDetector",
    "SeasonFractions",
    "SegmentMatch",
    "Sentinel2Options",
    "SimilaritySearchResult",
    "TRAJECTORY_INDICES",
    "__version__",
    "asset_exists",
    "augmentation",
    "build_feature_stacks",
    "ccdc",
    "config",
    "constants",
    "dataframe_to_feature_collection",
    "export",
    "export_ccdc_tiles",
    "export_to_asset",
    "export_to_drive",
    "extract_break_mask",
    "extract_samples_to_csv",
    "feature_engineering",
    "fill_isolated",
    "filter_outliers",
    "get_harmonics",
    "get_multi_year_stacks",
    "get_multi_year_trajectories",
    "get_optical_collection",
    "get_synthetic_stack",
    "get_trajectory_features",
    "inputs",
    "load_ccdc_mosaic",
    "make_outlier_detector",
    "make_tile_grid",
    "nearest_segment",
    "prepare_ccdc_for_export",
    "run_ccdc",
    "search_similar_samples",
    "seasonal_composite",
    "stable_in_period",
    "to_monthly_median",
]
