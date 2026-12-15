"""Training data augmentation: Google Embedding similarity search & local outlier filtering.

Designed around a CSV-first workflow compatible with ``luma_ge``:

1. **Similarity search (GEE)**: :func:`search_similar_samples` finds new
   candidate training points from ``GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`` using
   per-class cosine similarity, optionally gated by a CCDC ``stability_mask``.
2. **Feature extraction to CSV (GEE -> local)**: :func:`extract_samples_to_csv`
   delegates to ``luma_ge.sample_data_quality.sample_quality`` to sample a
   feature stack and write a tabular CSV usable by local tools (e.g., RFECV).
3. **Outlier detection (local)**: :func:`filter_outliers` runs a swappable
   :class:`OutlierDetector` adapter (:class:`IsolationForestDetector` or
   :class:`SOMOutlierDetector`) on the CSV/DataFrame and preserves the exact
   column schema so the cleaned table feeds directly into ``luma_ge`` RFECV or
   back into GEE via :func:`dataframe_to_feature_collection`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import ee
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

GOOGLE_EMBEDDING_COLLECTION: str = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
GOOGLE_EMBEDDING_BANDS: tuple[str, ...] = tuple(f"A{i:02d}" for i in range(64))

OutlierMethod = Literal["isolation_forest", "som"]

_NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "geometry",
        "system:index",
        "lon",
        "lat",
        "longitude",
        "latitude",
        "x",
        "y",
        "id",
        "fid",
        "class_name",
        "lulc_type",
    }
)


# ---------------------------------------------------------------------------
# Outlier detection seam & adapters (local, NumPy / scikit-learn)
# ---------------------------------------------------------------------------


class OutlierDetector(Protocol):
    """Seam for local tabular outlier-detection adapters."""

    def fit_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit on feature matrix ``x`` of shape ``(n_samples, n_features)``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(inlier_mask, anomaly_scores)`` where ``inlier_mask`` is a 1D
            boolean array (``True`` = keep) and ``anomaly_scores`` is a 1D float
            array where larger values indicate stronger anomalies.
        """
        ...


@dataclass(frozen=True)
class IsolationForestDetector:
    """Outlier-detection adapter backed by ``sklearn.ensemble.IsolationForest``."""

    contamination: float = 0.1
    n_estimators: int = 200
    random_state: int = 42

    def __post_init__(self) -> None:
        if not (0.0 < self.contamination <= 0.5):
            raise ValueError(
                f"contamination must lie in (0.0, 0.5], got {self.contamination!r}."
            )
        if self.n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {self.n_estimators!r}.")

    def fit_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D array, got shape {arr.shape}.")

        clf = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        preds = clf.fit_predict(arr)
        scores = -clf.score_samples(arr)
        return preds == 1, scores


@dataclass(frozen=True)
class SOMOutlierDetector:
    """Pure-NumPy Kohonen Self-Organizing Map (SOM) outlier-detection adapter.

    Trains a 2D lattice of prototype neurons on z-scored features and flags the
    top ``contamination`` fraction of samples with the largest quantization
    error (Euclidean distance to their Best Matching Unit) as outliers.
    """

    grid_shape: tuple[int, int] = (5, 5)
    num_iterations: int = 200
    learning_rate: float = 0.5
    sigma: float | None = None
    contamination: float = 0.1
    random_state: int = 42

    def __post_init__(self) -> None:
        rows, cols = self.grid_shape
        if rows < 1 or cols < 1:
            raise ValueError(f"grid_shape dimensions must be >= 1, got {self.grid_shape!r}.")
        if self.num_iterations < 1:
            raise ValueError(f"num_iterations must be >= 1, got {self.num_iterations!r}.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate!r}.")
        if not (0.0 < self.contamination <= 0.5):
            raise ValueError(
                f"contamination must lie in (0.0, 0.5], got {self.contamination!r}."
            )

    def fit_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D array, got shape {arr.shape}.")

        n_samples, n_features = arr.shape
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        z = (arr - mean) / std

        rows, cols = self.grid_shape
        n_nodes = rows * cols
        rng = np.random.default_rng(self.random_state)

        # Initialize node weights from random input samples (with replacement if small)
        init_idx = rng.choice(n_samples, size=n_nodes, replace=n_nodes > n_samples)
        weights = z[init_idx].copy()

        # Precompute 2D lattice coordinates for Gaussian neighborhood updates
        grid_r, grid_c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        coords = np.stack([grid_r.ravel(), grid_c.ravel()], axis=1).astype(np.float64)
        sigma0 = (
            float(self.sigma)
            if self.sigma is not None
            else max(rows, cols) / 2.0
        )
        sigma0 = max(sigma0, 1e-3)
        time_const = float(self.num_iterations) / max(np.log(sigma0 + 1.0), 1.0)

        for step in range(self.num_iterations):
            sample = z[int(rng.integers(0, n_samples))]
            dists_sq = np.sum((weights - sample) ** 2, axis=1)
            bmu_idx = int(np.argmin(dists_sq))

            decay = np.exp(-step / max(time_const, 1.0))
            lr = self.learning_rate * decay
            rad = max(sigma0 * decay, 0.25)

            node_dist_sq = np.sum((coords - coords[bmu_idx]) ** 2, axis=1)
            influence = np.exp(-node_dist_sq / (2.0 * rad * rad))
            weights += (lr * influence)[:, None] * (sample - weights)

        # Quantization error: distance from each sample to its nearest SOM neuron
        # Shape: (n_samples, n_nodes)
        diff = z[:, None, :] - weights[None, :, :]
        q_errors = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))

        threshold = float(np.quantile(q_errors, 1.0 - self.contamination))
        inlier_mask = q_errors <= threshold
        return inlier_mask, q_errors


def make_outlier_detector(
    method: OutlierMethod = "isolation_forest",
    *,
    contamination: float = 0.1,
    random_state: int = 42,
    **kwargs: Any,
) -> OutlierDetector:
    """Instantiate an :class:`OutlierDetector` adapter by name."""
    normalized = method.strip().lower()
    if normalized == "isolation_forest":
        return IsolationForestDetector(
            contamination=contamination,
            random_state=random_state,
            **kwargs,
        )
    if normalized == "som":
        return SOMOutlierDetector(
            contamination=contamination,
            random_state=random_state,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported outlier detection method {method!r}; "
        "expected 'isolation_forest' or 'som'."
    )


# ---------------------------------------------------------------------------
# Local CSV / DataFrame outlier filtering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OutlierFilterResult:
    """Outputs of :func:`filter_outliers`."""

    cleaned: pd.DataFrame
    removed: pd.DataFrame
    scores: pd.Series
    inlier_mask: pd.Series
    summary: pd.DataFrame
    feature_columns: tuple[str, ...]


def _infer_feature_columns(df: pd.DataFrame, class_column: str) -> list[str]:
    """Select numeric predictor columns excluding class label and metadata columns."""
    exclude = _NON_FEATURE_COLUMNS | {class_column.lower()}
    cols: list[str] = []
    for col in df.columns:
        if str(col).lower() in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def filter_outliers(
    data: pd.DataFrame | str | Path,
    *,
    class_column: str = "class_id",
    feature_columns: Sequence[str] | None = None,
    detector: OutlierDetector | OutlierMethod = "isolation_forest",
    per_class: bool = True,
    min_class_samples: int = 10,
    contamination: float = 0.1,
    random_state: int = 42,
    output_csv: str | Path | None = None,
    **detector_kwargs: Any,
) -> OutlierFilterResult:
    """Filter spectral/feature outliers from a training-sample CSV or DataFrame.

    Runs entirely locally (no GEE calls) and preserves all columns of the input
    table so ``result.cleaned`` feeds directly into ``luma_ge.predictor.RFE_CV``
    or other tabular analyses.

    Parameters
    ----------
    data : pd.DataFrame or path-like
        Input training table or path to a CSV file (one row per sample).
    class_column : str, default 'class_id'
        Column containing class labels.
    feature_columns : Sequence[str], optional
        Columns passed to the outlier detector. When ``None``, all numeric
        columns except ``class_column`` and standard metadata/coordinate columns
        are used.
    detector : OutlierDetector or {'isolation_forest', 'som'}, default 'isolation_forest'
        Either a detector instance satisfying :class:`OutlierDetector` or a
        method name.
    per_class : bool, default True
        If ``True``, fits a separate detector per class in ``class_column``
        (skipping classes with fewer than ``min_class_samples`` rows).
    min_class_samples : int, default 10
        Minimum samples required in a class before outlier pruning is applied.
    contamination : float, default 0.1
        Expected outlier fraction when ``detector`` is given as a string name.
    random_state : int, default 42
        Random seed when ``detector`` is given as a string name.
    output_csv : path-like, optional
        If provided, writes ``result.cleaned`` to this CSV path (``index=False``).
    **detector_kwargs : Any
        Additional keyword arguments forwarded to :func:`make_outlier_detector`.
    """
    df = pd.read_csv(data) if isinstance(data, str | Path) else data.copy()
    if df.empty:
        raise ValueError("Input training table is empty.")

    if per_class and class_column not in df.columns:
        raise ValueError(
            f"class_column {class_column!r} not found in columns {list(df.columns)}."
        )

    feat_cols = (
        list(feature_columns)
        if feature_columns is not None
        else _infer_feature_columns(df, class_column)
    )
    if not feat_cols:
        raise ValueError("No numeric feature columns found for outlier detection.")
    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        raise ValueError(f"feature_columns missing from DataFrame: {missing}.")

    det: OutlierDetector = (
        make_outlier_detector(
            detector,
            contamination=contamination,
            random_state=random_state,
            **detector_kwargs,
        )
        if isinstance(detector, str)
        else detector
    )

    inlier_series = pd.Series(True, index=df.index, dtype=bool)
    score_series = pd.Series(0.0, index=df.index, dtype=float)

    def _run_group(group_idx: pd.Index) -> None:
        sub = df.loc[group_idx, feat_cols]
        valid_rows = sub.notna().all(axis=1)
        valid_idx = sub.index[valid_rows]
        invalid_idx = sub.index[~valid_rows]
        if len(invalid_idx) > 0:
            inlier_series.loc[invalid_idx] = False
            score_series.loc[invalid_idx] = np.nan

        if len(valid_idx) < min_class_samples:
            return

        x = sub.loc[valid_idx].to_numpy(dtype=np.float64)
        mask, scores = det.fit_predict(x)
        inlier_series.loc[valid_idx] = mask
        score_series.loc[valid_idx] = scores

    if per_class:
        for _, grp in df.groupby(class_column, sort=True):
            _run_group(grp.index)
    else:
        _run_group(df.index)

    cleaned = df.loc[inlier_series].copy()
    removed = df.loc[~inlier_series].copy()

    summary_rows: list[dict[str, Any]] = []
    if class_column in df.columns:
        for cls_val, grp in df.groupby(class_column, sort=True):
            total = len(grp)
            kept = int(inlier_series.loc[grp.index].sum())
            rem = total - kept
            summary_rows.append(
                {
                    class_column: cls_val,
                    "total": total,
                    "kept": kept,
                    "removed": rem,
                    "removed_pct": round(100.0 * rem / total, 2) if total else 0.0,
                }
            )
    else:
        total = len(df)
        kept = int(inlier_series.sum())
        rem = total - kept
        summary_rows.append(
            {
                "total": total,
                "kept": kept,
                "removed": rem,
                "removed_pct": round(100.0 * rem / total, 2) if total else 0.0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out_path, index=False)

    return OutlierFilterResult(
        cleaned=cleaned,
        removed=removed,
        scores=score_series,
        inlier_mask=inlier_series,
        summary=summary_df,
        feature_columns=tuple(feat_cols),
    )


# ---------------------------------------------------------------------------
# CSV extraction & GEE FeatureCollection bridge
# ---------------------------------------------------------------------------


def extract_samples_to_csv(
    image: ee.Image,
    training_data: ee.FeatureCollection,
    aoi: ee.Geometry,
    output_csv: str | Path,
    *,
    class_property: str = "class_id",
    class_name_property: str | None = None,
    scale: int = 30,
    max_pixels_per_class: int = 7000,
) -> pd.DataFrame:
    """Sample ``image`` at ``training_data`` via ``luma_ge`` and write a local CSV."""
    from luma_ge.sample_data_quality import sample_quality

    sq = sample_quality(
        training_data=training_data,
        image=image,
        class_property=class_property,
        region=aoi,
        class_name_property=class_name_property,
    )
    df = sq.extract_spectral_values(
        scale=scale,
        max_pixels_per_class=max_pixels_per_class,
    )
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def dataframe_to_feature_collection(
    df: pd.DataFrame,
    *,
    lon_column: str | None = None,
    lat_column: str | None = None,
) -> ee.FeatureCollection:
    """Convert a local sample DataFrame back into an ``ee.FeatureCollection``.

    When ``lon_column`` and ``lat_column`` are provided, each row gets an
    ``ee.Geometry.Point([lon, lat])``; otherwise geometry is ``None`` (valid
    for training ``ee.Classifier`` directly on extracted properties).
    """
    if (lon_column is None) != (lat_column is None):
        raise ValueError("Provide both lon_column and lat_column, or neither.")

    features: list[ee.Feature] = []
    for record in df.to_dict(orient="records"):
        props = {
            k: (None if pd.isna(v) else (v.item() if isinstance(v, np.generic) else v))
            for k, v in record.items()
        }
        geom = None
        if lon_column is not None and lat_column is not None:
            geom = ee.Geometry.Point([float(props[lon_column]), float(props[lat_column])])
        features.append(ee.Feature(geom, props))

    return ee.FeatureCollection(features)


# ---------------------------------------------------------------------------
# Google Satellite Embedding similarity search (GEE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimilaritySearchResult:
    """Outputs of :func:`search_similar_samples`."""

    candidates: ee.FeatureCollection
    similarity_images: dict[int, ee.Image]
    embedding_image: ee.Image


def _unit_normalize_image(image: ee.Image) -> ee.Image:
    """L2-normalize a multi-band embedding image per pixel."""
    norm = image.multiply(image).reduce(ee.Reducer.sum()).sqrt().max(1e-12)
    return image.divide(norm)


def search_similar_samples(
    seed_samples: ee.FeatureCollection,
    aoi: ee.Geometry,
    *,
    year: int,
    class_property: str = "class_id",
    class_ids: Sequence[int] | None = None,
    min_similarity: float = 0.85,
    samples_per_class: int = 100,
    scale: int = 10,
    stability_mask: ee.Image | None = None,
    collection_id: str = GOOGLE_EMBEDDING_COLLECTION,
    embedding_bands: Sequence[str] = GOOGLE_EMBEDDING_BANDS,
    seed: int = 42,
    tile_scale: int = 4,
) -> SimilaritySearchResult:
    """Augment training samples via cosine similarity on Google Satellite Embeddings.

    Loads ``GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`` for ``year``, computes each
    class's unit-normalized mean embedding vector from ``seed_samples``, scores
    all pixels in ``aoi`` by cosine similarity (dot product), masks by
    ``similarity >= min_similarity`` (and ``stability_mask == 1`` if provided),
    and samples up to ``samples_per_class`` new candidate points per class.

    Parameters
    ----------
    seed_samples : ee.FeatureCollection
        Existing labelled points/polygons containing ``class_property``.
    aoi : ee.Geometry
        Study-area geometry to search within.
    year : int
        Annual embedding epoch (e.g. ``2024``).
    class_property : str, default 'class_id'
        Property holding integer class IDs.
    class_ids : Sequence[int], optional
        Explicit class IDs to augment. When ``None``, queried from
        ``seed_samples``.
    min_similarity : float, default 0.85
        Minimum cosine similarity in ``[-1, 1]`` for a pixel to be eligible.
    samples_per_class : int, default 100
        Maximum number of candidate points sampled per class.
    scale : int, default 10
        Sampling resolution in metres (native Google Embedding resolution is 10 m).
    stability_mask : ee.Image, optional
        Optional binary mask (e.g. from :func:`ccdc_segment.ccdc.stable_in_period`)
        restricting candidates to undisturbed pixels.
    collection_id : str, default 'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
        Earth Engine ImageCollection asset ID for annual satellite embeddings.
    embedding_bands : Sequence[str], default ('A00', ..., 'A63')
        Embedding band names.
    seed : int, default 42
        Random seed for ``ee.Image.sample``.
    tile_scale : int, default 4
        GEE ``tileScale`` passed to ``reduceRegion`` and ``sample``.
    """
    if not (-1.0 <= min_similarity <= 1.0):
        raise ValueError(f"min_similarity must lie in [-1.0, 1.0], got {min_similarity!r}.")
    if samples_per_class < 1:
        raise ValueError(f"samples_per_class must be >= 1, got {samples_per_class!r}.")

    bands_list = list(embedding_bands)
    if not bands_list:
        raise ValueError("embedding_bands must contain at least one band name.")

    embedding_image = (
        ee.ImageCollection(collection_id)
        .filterDate(f"{int(year)}-01-01", f"{int(year) + 1}-01-01")
        .filterBounds(aoi)
        .mosaic()
        .clip(aoi)
        .select(bands_list)
    )
    unit_embed = _unit_normalize_image(embedding_image)

    if class_ids is None:
        raw_ids = seed_samples.aggregate_array(class_property).distinct().sort().getInfo()
        resolved_ids = [int(c) for c in raw_ids]
    else:
        resolved_ids = [int(c) for c in class_ids]

    if not resolved_ids:
        raise ValueError("No class IDs found in seed_samples.")

    similarity_images: dict[int, ee.Image] = {}
    per_class_candidates: list[ee.FeatureCollection] = []

    for cid in resolved_ids:
        class_seeds = seed_samples.filter(ee.Filter.eq(class_property, cid))
        mean_dict = unit_embed.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=class_seeds.geometry(),
            scale=scale,
            bestEffort=True,
            tileScale=tile_scale,
        )
        proto_vals = mean_dict.toArray(bands_list)
        proto_img = ee.Image.constant(proto_vals).arrayFlatten([bands_list])
        proto_unit = _unit_normalize_image(proto_img)

        sim_img = (
            unit_embed.multiply(proto_unit)
            .reduce(ee.Reducer.sum())
            .rename("similarity")
        )
        similarity_images[cid] = sim_img

        eligible_mask = sim_img.gte(min_similarity)
        if stability_mask is not None:
            eligible_mask = eligible_mask.And(stability_mask.eq(1))

        masked_sim = sim_img.updateMask(eligible_mask)
        sampled = masked_sim.sample(
            region=aoi,
            scale=scale,
            numPixels=samples_per_class,
            seed=seed + cid,
            geometries=True,
            tileScale=tile_scale,
        ).map(lambda feat, _cid=cid: feat.set(class_property, _cid))
        per_class_candidates.append(sampled)

    candidates = ee.FeatureCollection(per_class_candidates).flatten()
    return SimilaritySearchResult(
        candidates=candidates,
        similarity_images=similarity_images,
        embedding_image=embedding_image,
    )
