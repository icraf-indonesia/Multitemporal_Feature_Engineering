"""Unit tests for ``ccdc_segment.augmentation`` (offline NumPy/pandas + ``FakeEE``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ccdc_segment.augmentation import (
    GOOGLE_EMBEDDING_COLLECTION,
    IsolationForestDetector,
    OutlierFilterResult,
    SimilaritySearchResult,
    SOMOutlierDetector,
    dataframe_to_feature_collection,
    extract_samples_to_csv,
    filter_outliers,
    make_outlier_detector,
    search_similar_samples,
)
from conftest import FakeEE


def _synthetic_clustered_df(seed: int = 0) -> tuple[pd.DataFrame, list[int]]:
    """Build a 2-class feature table with 2 extreme outliers injected per class."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    outlier_indices: list[int] = []

    for cls_id, center in [(1, np.array([0.2, 0.7, 0.1])), (2, np.array([0.8, 0.2, 0.6]))]:
        pts = rng.normal(loc=center, scale=0.03, size=(30, 3))
        for p in pts:
            rows.append(
                {
                    "class_id": cls_id,
                    "BLUE": p[0],
                    "NIR": p[1],
                    "SWIR1": p[2],
                    "lon": 125.5,
                    "lat": -8.6,
                }
            )
        # Inject 2 obvious outliers far from the cluster
        for shift in (np.array([5.0, -4.0, 6.0]), np.array([-5.0, 5.0, -4.0])):
            outlier_indices.append(len(rows))
            p = center + shift
            rows.append(
                {
                    "class_id": cls_id,
                    "BLUE": p[0],
                    "NIR": p[1],
                    "SWIR1": p[2],
                    "lon": 125.5,
                    "lat": -8.6,
                }
            )

    return pd.DataFrame(rows), outlier_indices


def test_isolation_forest_rejects_injected_outliers() -> None:
    df, outlier_idx = _synthetic_clustered_df()
    res = filter_outliers(
        df,
        class_column="class_id",
        detector="isolation_forest",
        contamination=0.1,
        random_state=42,
    )
    assert isinstance(res, OutlierFilterResult)
    assert res.feature_columns == ("BLUE", "NIR", "SWIR1")
    # Preserves original columns (including metadata like lon/lat) for downstream RFECV
    assert list(res.cleaned.columns) == list(df.columns)
    for idx in outlier_idx:
        assert not bool(res.inlier_mask.loc[idx]), f"Expected outlier row {idx} to be flagged"
    assert set(res.summary["class_id"]) == {1, 2}
    assert res.summary["removed"].sum() == len(res.removed)


def test_som_detector_rejects_injected_outliers() -> None:
    df, outlier_idx = _synthetic_clustered_df()
    res = filter_outliers(
        df,
        class_column="class_id",
        detector="som",
        contamination=0.1,
        grid_shape=(4, 4),
        num_iterations=150,
        random_state=42,
    )
    assert res.feature_columns == ("BLUE", "NIR", "SWIR1")
    for idx in outlier_idx:
        assert not bool(res.inlier_mask.loc[idx]), f"Expected SOM to flag outlier row {idx}"
    assert len(res.cleaned) + len(res.removed) == len(df)


def test_filter_outliers_csv_roundtrip_and_small_class_skip(tmp_path: Path) -> None:
    df, _ = _synthetic_clustered_df()
    # Add a small class with 3 rows (< min_class_samples=10)
    small = pd.DataFrame(
        {
            "class_id": [99, 99, 99],
            "BLUE": [0.1, 9.9, 0.2],
            "NIR": [0.1, 9.9, 0.2],
            "SWIR1": [0.1, 9.9, 0.2],
            "lon": [125.5, 125.5, 125.5],
            "lat": [-8.6, -8.6, -8.6],
        }
    )
    in_csv = tmp_path / "samples.csv"
    out_csv = tmp_path / "samples_cleaned.csv"
    pd.concat([df, small], ignore_index=True).to_csv(in_csv, index=False)

    res = filter_outliers(
        in_csv,
        class_column="class_id",
        detector=IsolationForestDetector(contamination=0.1, random_state=0),
        min_class_samples=10,
        output_csv=out_csv,
    )
    assert out_csv.exists()
    reloaded = pd.read_csv(out_csv)
    assert len(reloaded) == len(res.cleaned)
    # Small class 99 was kept intact
    assert int((reloaded["class_id"] == 99).sum()) == 3


def test_filter_outliers_handles_nans_and_custom_detector() -> None:
    df, _ = _synthetic_clustered_df()
    df.loc[0, "NIR"] = np.nan

    class _KeepAll:
        def fit_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return np.ones(x.shape[0], dtype=bool), np.zeros(x.shape[0], dtype=float)

    res = filter_outliers(df, detector=_KeepAll(), per_class=False)
    assert not bool(res.inlier_mask.loc[0])
    assert len(res.removed) == 1


def test_make_outlier_detector_and_validation() -> None:
    assert isinstance(make_outlier_detector("isolation_forest"), IsolationForestDetector)
    assert isinstance(make_outlier_detector("som"), SOMOutlierDetector)
    with pytest.raises(ValueError, match="Unsupported"):
        make_outlier_detector("dbscan")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contamination"):
        IsolationForestDetector(contamination=0.8)
    with pytest.raises(ValueError, match="grid_shape"):
        SOMOutlierDetector(grid_shape=(0, 3))


def test_extract_samples_to_csv_delegates_to_luma_ge(
    fake_ee: FakeEE, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import luma_ge.sample_data_quality as sdq_mod

    captured: dict[str, Any] = {}

    class _FakeSampleQuality:
        def __init__(
            self,
            training_data: Any,
            image: Any,
            class_property: str,
            region: Any,
            class_name_property: str | None = None,
        ) -> None:
            captured["init"] = (training_data, image, class_property, region, class_name_property)

        def extract_spectral_values(self, scale: int = 30, max_pixels_per_class: int = 7000) -> pd.DataFrame:
            captured["extract"] = (scale, max_pixels_per_class)
            return pd.DataFrame({"class_id": [1, 2], "BLUE": [0.1, 0.2], "NIR": [0.6, 0.3]})

    monkeypatch.setattr(sdq_mod, "sample_quality", _FakeSampleQuality)

    out_csv = tmp_path / "extracted.csv"
    df = extract_samples_to_csv(
        fake_ee.Image("stack"),
        fake_ee.FeatureCollection("pts"),
        fake_ee.Image("aoi"),
        out_csv,
        scale=20,
        max_pixels_per_class=500,
    )
    assert out_csv.exists()
    assert len(df) == 2
    assert captured["extract"] == (20, 500)


def test_dataframe_to_feature_collection(fake_ee: FakeEE) -> None:
    df = pd.DataFrame({"class_id": [1, 2], "BLUE": [0.1, 0.2], "lon": [125.5, 125.6], "lat": [-8.6, -8.5]})
    fc = dataframe_to_feature_collection(df, lon_column="lon", lat_column="lat")
    assert fc.kind == "FeatureCollection"
    point_calls = [c for c in fake_ee.calls if c[0] == "ee.Geometry.Point"]
    assert len(point_calls) == 2

    with pytest.raises(ValueError, match="lon_column"):
        dataframe_to_feature_collection(df, lon_column="lon")


def test_search_similar_samples_builds_embedding_similarity_graph(fake_ee: FakeEE) -> None:
    seeds = fake_ee.FeatureCollection("SEEDS")
    aoi = fake_ee.Geometry.Rectangle([125.5, -8.7, 125.7, -8.5])
    stab = fake_ee.Image("STABILITY")

    res = search_similar_samples(
        seeds,
        aoi,
        year=2024,
        class_property="class_id",
        class_ids=(1, 2),
        min_similarity=0.88,
        samples_per_class=50,
        scale=10,
        stability_mask=stab,
        embedding_bands=("A00", "A01", "A02"),
    )

    assert isinstance(res, SimilaritySearchResult)
    assert set(res.similarity_images) == {1, 2}
    assert res.candidates.kind == "flatten"

    ic_calls = [args[0] for name, args, _ in fake_ee.calls if name == "ee.ImageCollection"]
    assert GOOGLE_EMBEDDING_COLLECTION in ic_calls

    filter_dates = [args for name, args, _ in fake_ee.calls if name == "filterDate"]
    assert ("2024-01-01", "2025-01-01") in filter_dates

    sample_calls = [kwargs for name, _, kwargs in fake_ee.calls if name == "sample"]
    assert len(sample_calls) == 2
    assert all(k["numPixels"] == 50 and k["scale"] == 10 and k["geometries"] is True for k in sample_calls)

    gte_calls = [args[0] for name, args, _ in fake_ee.calls if name == "gte"]
    assert 0.88 in gte_calls


def test_search_similar_samples_validates_inputs(fake_ee: FakeEE) -> None:
    seeds = fake_ee.FeatureCollection("SEEDS")
    aoi = fake_ee.Geometry.Rectangle([125.5, -8.7, 125.7, -8.5])
    with pytest.raises(ValueError, match="min_similarity"):
        search_similar_samples(seeds, aoi, year=2024, class_ids=(1,), min_similarity=1.5)
    with pytest.raises(ValueError, match="samples_per_class"):
        search_similar_samples(seeds, aoi, year=2024, class_ids=(1,), samples_per_class=0)
