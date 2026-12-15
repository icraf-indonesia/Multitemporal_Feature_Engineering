"""Unit tests for ``ccdc_segment.augmentation`` (offline NumPy/pandas + ``FakeEE``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ccdc_segment.augmentation import (
    GOOGLE_EMBEDDING_COLLECTION,
    Isolation_forest,
    OutlierFilterResult,
    SimilaritySearchResult,
    SOM_outlier_detection,
    compute_outlier_tsne,
    dataframe_to_feature_collection,
    extract_samples_to_csv,
    filter_outliers,
    make_outlier_detector,
    plot_outlier_tsne,
    search_similar_samples,
)
from conftest import FakeEE


def _synthetic_clustered_df(seed: int = 0) -> tuple[pd.DataFrame, list[int]]:
    """Build a 2-class feature table (without point_id) with 2 outliers per class."""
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


def test_isolation_forest_flags_without_dropping_and_assigns_point_id() -> None:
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
    # Strictly non-destructive: every input row is preserved
    assert len(res.flagged) == len(df)
    assert "point_id" in res.flagged.columns
    assert list(res.flagged["point_id"]) == list(range(1, len(df) + 1))
    assert set(["is_outlier", "anomaly_score", "outlier_method"]).issubset(res.flagged.columns)
    assert (res.flagged["outlier_method"] == "isolation_forest").all()

    for idx in outlier_idx:
        assert bool(res.flagged.loc[idx, "is_outlier"]), f"Expected outlier row {idx} to be flagged"
    assert len(res.outliers) == int(res.flagged["is_outlier"].sum())
    assert set(res.summary["class_id"]) == {1, 2}
    assert res.summary["flagged"].sum() == len(res.outliers)


def test_som_sits_global_flags_mislabeled_samples() -> None:
    """SITS-style global SOM flags cross-class mislabeled points as 'remove'."""
    rng = np.random.default_rng(7)
    c1 = rng.normal(loc=[0.1, 0.8, 0.1], scale=0.02, size=(40, 3))
    c2 = rng.normal(loc=[0.9, 0.1, 0.8], scale=0.02, size=(40, 3))
    rows: list[dict[str, Any]] = []
    for p in c1:
        rows.append({"class_id": 1, "BLUE": p[0], "NIR": p[1], "SWIR1": p[2]})
    for p in c2:
        rows.append({"class_id": 2, "BLUE": p[0], "NIR": p[1], "SWIR1": p[2]})

    # Inject 2 mislabeled samples: spectrally class 1 but labeled 2, and vice versa
    mis_1_as_2 = len(rows)
    rows.append({"class_id": 2, "BLUE": 0.1, "NIR": 0.8, "SWIR1": 0.1})
    mis_2_as_1 = len(rows)
    rows.append({"class_id": 1, "BLUE": 0.9, "NIR": 0.1, "SWIR1": 0.8})

    df = pd.DataFrame(rows)
    df["point_id"] = [f"PT_{i:03d}" for i in range(len(df))]

    res = filter_outliers(
        df,
        class_column="class_id",
        detector="som",
        grid_shape=(4, 4),
        num_iterations=300,
        prior_threshold=0.6,
        posterior_threshold=0.6,
        random_state=42,
    )
    # Existing point_id is preserved untouched
    assert list(res.flagged["point_id"]) == list(df["point_id"])
    assert (res.flagged["outlier_method"] == "som").all()
    assert {"som_eval", "prior_prob", "posterior_prob", "neuron_majority_class", "som_neuron"}.issubset(
        res.flagged.columns
    )
    # Both mislabeled samples are caught as 'remove' and point to their true cluster class
    assert res.flagged.loc[mis_1_as_2, "som_eval"] == "remove"
    assert bool(res.flagged.loc[mis_1_as_2, "is_outlier"])
    assert res.flagged.loc[mis_1_as_2, "neuron_majority_class"] == 1
    assert res.flagged.loc[mis_2_as_1, "som_eval"] == "remove"
    assert bool(res.flagged.loc[mis_2_as_1, "is_outlier"])
    assert res.flagged.loc[mis_2_as_1, "neuron_majority_class"] == 2
    # Clean samples should dominate
    assert (res.flagged.iloc[:80]["som_eval"] == "clean").mean() > 0.85

    # t-SNE helper ignores SOM diagnostic columns and preserves point_id
    tsne_df = compute_outlier_tsne(res, n_components=2, random_state=42)
    assert len(tsne_df) == len(df)
    assert set(res.outliers["point_id"]).issubset(set(tsne_df["point_id"]))


def test_filter_outliers_writes_csv_and_geojson_and_skips_small_classes(tmp_path: Path) -> None:
    df, _ = _synthetic_clustered_df()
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
    full_df = pd.concat([df, small], ignore_index=True)
    in_csv = tmp_path / "samples.csv"
    out_csv = tmp_path / "samples_flagged.csv"
    out_geojson = tmp_path / "samples_flagged.geojson"
    full_df.to_csv(in_csv, index=False)

    res = filter_outliers(
        in_csv,
        class_column="class_id",
        detector=Isolation_forest(contamination=0.1, random_state=0),
        min_class_samples=10,
        output_csv=out_csv,
        output_geojson=out_geojson,
    )

    assert out_csv.exists()
    reloaded = pd.read_csv(out_csv)
    # Full table written (human decides removals)
    assert len(reloaded) == len(full_df)
    assert "point_id" in reloaded.columns
    assert "is_outlier" in reloaded.columns
    # Small class 99 was not flagged
    assert not reloaded.loc[reloaded["class_id"] == 99, "is_outlier"].any()

    assert out_geojson.exists()
    gj = json.loads(out_geojson.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == len(res.flagged)
    first = gj["features"][0]
    assert first["geometry"] == {"type": "Point", "coordinates": [125.5, -8.6]}
    assert "point_id" in first["properties"]
    assert "is_outlier" in first["properties"]
    assert "anomaly_score" in first["properties"]


def test_filter_outliers_handles_nans_and_custom_detector() -> None:
    df, _ = _synthetic_clustered_df()
    df.loc[0, "NIR"] = np.nan

    class _KeepAll:
        def fit_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return np.ones(x.shape[0], dtype=bool), np.zeros(x.shape[0], dtype=float)

    res = filter_outliers(df, detector=_KeepAll(), per_class=False)
    assert bool(res.flagged.loc[0, "is_outlier"])
    assert len(res.outliers) == 1
    assert len(res.flagged) == len(df)


def test_tsne_computation_and_plotly_figure() -> None:
    df, _ = _synthetic_clustered_df()
    res = filter_outliers(df, detector="isolation_forest", contamination=0.1, random_state=42)

    coords_2d = compute_outlier_tsne(res, n_components=2, max_samples=20, random_state=42)
    assert len(coords_2d) == 20
    assert {"point_id", "class_id", "is_outlier", "anomaly_score", "TSNE_1", "TSNE_2"}.issubset(
        coords_2d.columns
    )
    # All flagged outliers are preserved when subsampling
    flagged_ids = set(res.outliers["point_id"])
    assert flagged_ids.issubset(set(coords_2d["point_id"]))

    fig = plot_outlier_tsne(res, n_components=2, max_samples=25, random_state=42)
    assert len(fig.data) >= 2
    assert "Outlier Inspection" in fig.layout.title.text


def test_make_outlier_detector_and_validation() -> None:
    assert isinstance(make_outlier_detector("isolation_forest"), Isolation_forest)
    assert isinstance(make_outlier_detector("som"), SOM_outlier_detection)
    with pytest.raises(ValueError, match="Unsupported"):
        make_outlier_detector("dbscan")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contamination"):
        Isolation_forest(contamination=0.8)
    with pytest.raises(ValueError, match="grid_shape"):
        SOM_outlier_detection(grid_shape=(0, 3))
    with pytest.raises(ValueError, match="prior_threshold"):
        SOM_outlier_detection(prior_threshold=1.5)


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

        def extract_spectral_values(
            self, scale: int = 30, max_pixels_per_class: int = 7000
        ) -> pd.DataFrame:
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
    df = pd.DataFrame(
        {"class_id": [1, 2], "BLUE": [0.1, 0.2], "lon": [125.5, 125.6], "lat": [-8.6, -8.5]}
    )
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
    assert all(
        k["numPixels"] == 50 and k["scale"] == 10 and k["geometries"] is True
        for k in sample_calls
    )

    gte_calls = [args[0] for name, args, _ in fake_ee.calls if name == "gte"]
    assert 0.88 in gte_calls


def test_search_similar_samples_validates_inputs(fake_ee: FakeEE) -> None:
    seeds = fake_ee.FeatureCollection("SEEDS")
    aoi = fake_ee.Geometry.Rectangle([125.5, -8.7, 125.7, -8.5])
    with pytest.raises(ValueError, match="min_similarity"):
        search_similar_samples(seeds, aoi, year=2024, class_ids=(1,), min_similarity=1.5)
    with pytest.raises(ValueError, match="samples_per_class"):
        search_similar_samples(seeds, aoi, year=2024, class_ids=(1,), samples_per_class=0)
