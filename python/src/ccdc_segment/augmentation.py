"""Training data augmentation: Google Embedding similarity search, outlier flagging & t-SNE inspection.

Designed around a CSV-first, human-in-the-loop workflow compatible with ``luma_ge``:

1. **Similarity search (GEE)**: :func:`search_similar_samples` finds new
   candidate training points from ``GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`` using
   per-class cosine similarity, optionally gated by a CCDC ``stability_mask``.
2. **Feature extraction to CSV (GEE -> local)**: :func:`extract_samples_to_csv`
   delegates to ``luma_ge.sample_data_quality.sample_quality`` to sample a
   feature stack and write a tabular CSV usable by local tools (e.g., RFECV).
3. **Outlier detection & flagging (local, non-destructive)**:
   :func:`filter_outliers` runs a swappable :class:`OutlierDetector` adapter
   (:class:`IsolationForestDetector` or :class:`SOMOutlierDetector`), assigns a
   ``point_id`` if missing, appends ``is_outlier`` and ``anomaly_score`` without
   dropping any rows, and optionally exports the full flagged table to CSV
   and/or GeoJSON so human annotators decide which samples to remove.
4. **Visual inspection (local)**: :func:`compute_outlier_tsne` and
   :func:`plot_outlier_tsne` project the flagged table into 2D/3D t-SNE space
   with ``point_id``, ``anomaly_score``, and ``is_outlier`` preserved for
   interactive inspection.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import ee
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

GOOGLE_EMBEDDING_COLLECTION: str = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
GOOGLE_EMBEDDING_BANDS: tuple[str, ...] = tuple(f"A{i:02d}" for i in range(64))

OutlierMethod = Literal["isolation_forest", "som"]
#column to ignore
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
        "point_id",
        "class_name",
        "lulc_type",
        "is_outlier",
        "anomaly_score",
        "outlier_method",
        "som_eval",
        "prior_prob",
        "posterior_prob",
        "neuron_majority_class",
        "som_neuron",
    }
)

#spatial coordinate column for generating geosjon output
_COORD_COLUMN_PAIRS: tuple[tuple[str, str], ...] = (
    ("lon", "lat"),
    ("longitude", "latitude"),
    ("x", "y"),
)
#Outlier detection seam & adapters (local, NumPy / scikit-learn)
class OutlierDetector(Protocol):
    """Seam for local tabular outlier-detection adapters."""

    def fit_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit on feature matrix ``x`` of shape ``(n_samples, n_features)``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(inlier_mask, anomaly_scores)`` where ``inlier_mask`` is a 1D
            boolean array (``True`` = inlier, ``False`` = flagged outlier) and
            ``anomaly_scores`` is a 1D float array where larger values indicate
            stronger anomalies.
        """
        ...

#core methods for isolation forest
@dataclass(frozen=True)
class Isolation_forest:
    """Outlier-detection via Isolation Forest"""

    contamination: float = 0.1
    n_estimators: int = 300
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

#Global anomaly detection inspired by SITS handbook
#reference: https://e-sensing.github.io/sitsbook/ts_som.html#creating-the-som-map
#Santos et al (2021): https://doi.org/10.1016/j.isprsjprs.2021.04.014
@dataclass(frozen=True)
class SOM_outlier_detection:
    """Kohonen Self-Organizing Map (SOM) sample quality & outlier adapter.
    trains one global 2D Kohonen SOM across all classes together on z-scored
    features, then evaluates each sample's label reliability using:

    - **Prior probability**: proportion of samples in the sample's Best Matching
      Unit (BMU) neuron sharing the sample's class label.
    - **Posterior probability**: neighborhood-smoothed class probability across
      the BMU neuron and its adjacent neurons within ``neighbor_radius``.
    - **3-tier evaluation tag** (``som_eval``):
      - ``"remove"``: ``prior_prob < prior_threshold`` (likely mislabeled)
      - ``"analyze"``: ``prior_prob >= prior_threshold`` and
        ``posterior_prob < posterior_threshold`` (mixed / borderline neighborhood)
      - ``"clean"``: both probabilities ``>=`` thresholds

    When called without labels via :meth:`fit_predict`, falls back to BMU
    quantization error with ``contamination``.
    """

    grid_shape: tuple[int, int] = (5, 5)
    num_iterations: int = 200
    learning_rate: float = 0.5
    sigma: float | None = None
    prior_threshold: float = 0.6
    posterior_threshold: float = 0.6
    neighbor_radius: float = 1.5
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
        if not (0.0 <= self.prior_threshold <= 1.0):
            raise ValueError(
                f"prior_threshold must lie in [0.0, 1.0], got {self.prior_threshold!r}."
            )
        if not (0.0 <= self.posterior_threshold <= 1.0):
            raise ValueError(
                f"posterior_threshold must lie in [0.0, 1.0], got {self.posterior_threshold!r}."
            )
        if self.neighbor_radius < 0.0:
            raise ValueError(
                f"neighbor_radius must be >= 0.0, got {self.neighbor_radius!r}."
            )
        if not (0.0 < self.contamination <= 0.5):
            raise ValueError(
                f"contamination must lie in (0.0, 0.5], got {self.contamination!r}."
            )

    def _train_som(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Standardize ``x``, train the 2D Kohonen lattice, and return BMU assignments."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D array, got shape {arr.shape}.")

        n_samples, _ = arr.shape
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        z = (arr - mean) / std

        rows, cols = self.grid_shape
        n_nodes = rows * cols
        rng = np.random.default_rng(self.random_state)

        init_idx = rng.choice(n_samples, size=n_nodes, replace=n_nodes > n_samples)
        weights = z[init_idx].copy()

        grid_r, grid_c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        coords = np.stack([grid_r.ravel(), grid_c.ravel()], axis=1).astype(np.float64)
        sigma0 = float(self.sigma) if self.sigma is not None else max(rows, cols) / 2.0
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

        diff = z[:, None, :] - weights[None, :, :]
        sq_dists = np.sum(diff * diff, axis=2)
        bmu_indices = np.argmin(sq_dists, axis=1)
        q_errors = np.sqrt(sq_dists[np.arange(n_samples), bmu_indices])
        return bmu_indices, q_errors, coords, weights

    def evaluate_samples(
        self, x: np.ndarray, labels: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Run SITS-style global SOM evaluation with prior/posterior probabilities.

        Parameters
        ----------
        x : np.ndarray
            Feature matrix of shape ``(n_samples, n_features)``.
        labels : np.ndarray
            1D array of class labels aligned with ``x``.

        Returns
        -------
        dict[str, np.ndarray]
            Arrays for ``inlier_mask``, ``anomaly_scores``, ``prior_prob``,
            ``posterior_prob``, ``som_eval`` (``'clean' | 'analyze' | 'remove'``),
            ``som_neuron``, and ``neuron_majority_class``.
        """
        y = np.asarray(labels)
        if y.ndim != 1 or len(y) != len(x):
            raise ValueError(
                f"labels length ({len(y)}) must match x rows ({len(x)})."
            )

        bmu_indices, _, coords, _ = self._train_som(x)
        n_samples = len(y)
        n_nodes = coords.shape[0]

        # Precompute per-neuron class counts
        neuron_counts: list[dict[Any, int]] = [{} for _ in range(n_nodes)]
        neuron_totals = np.zeros(n_nodes, dtype=int)
        for idx in range(n_samples):
            node = int(bmu_indices[idx])
            cls_val = y[idx].item() if isinstance(y[idx], np.generic) else y[idx]
            neuron_counts[node][cls_val] = neuron_counts[node].get(cls_val, 0) + 1
            neuron_totals[node] += 1

        # Precompute majority class per populated neuron
        neuron_majority: dict[int, Any] = {}
        for node in range(n_nodes):
            if neuron_counts[node]:
                neuron_majority[node] = max(
                    neuron_counts[node].items(), key=lambda kv: kv[1]
                )[0]

        # Pairwise lattice distances to find neighborhood N(k) within neighbor_radius
        grid_dist = np.sqrt(
            np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2)
        )
        neighbors_by_node = [
            np.flatnonzero(grid_dist[node] <= self.neighbor_radius)
            for node in range(n_nodes)
        ]

        prior_prob = np.zeros(n_samples, dtype=np.float64)
        posterior_prob = np.zeros(n_samples, dtype=np.float64)
        eval_tags = np.empty(n_samples, dtype=object)
        majority_out = np.empty(n_samples, dtype=object)

        for idx in range(n_samples):
            node = int(bmu_indices[idx])
            cls_val = y[idx].item() if isinstance(y[idx], np.generic) else y[idx]

            p_prior = neuron_counts[node].get(cls_val, 0) / max(int(neuron_totals[node]), 1)
            nbrs = neighbors_by_node[node]
            nbr_cls_count = sum(neuron_counts[int(nb)].get(cls_val, 0) for nb in nbrs)
            nbr_total = int(neuron_totals[nbrs].sum())
            p_post = nbr_cls_count / max(nbr_total, 1)

            prior_prob[idx] = p_prior
            posterior_prob[idx] = p_post
            majority_out[idx] = neuron_majority.get(node, cls_val)

            if p_prior < self.prior_threshold:
                eval_tags[idx] = "remove"
            elif p_post < self.posterior_threshold:
                eval_tags[idx] = "analyze"
            else:
                eval_tags[idx] = "clean"

        inlier_mask = eval_tags == "clean"
        anomaly_scores = 1.0 - posterior_prob
        return {
            "inlier_mask": inlier_mask,
            "anomaly_scores": anomaly_scores,
            "prior_prob": prior_prob,
            "posterior_prob": posterior_prob,
            "som_eval": eval_tags,
            "som_neuron": bmu_indices.astype(int),
            "neuron_majority_class": majority_out,
        }

    # Unsupervised fallback satisfying OutlierDetector protocol
    def fit_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, q_errors, _, _ = self._train_som(x)
        threshold = float(np.quantile(q_errors, 1.0 - self.contamination))
        inlier_mask = q_errors <= threshold
        return inlier_mask, q_errors
#orchestrator for outlier detection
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
        return Isolation_forest(
            contamination=contamination,
            random_state=random_state,
            **kwargs,
        )
    if normalized == "som":
        return SOM_outlier_detection(
            contamination=contamination,
            random_state=random_state,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported outlier detection method {method!r}; "
        "expected 'isolation_forest' or 'som'."
    )

#Anomaly / Outlier detection is conducted based on extracted samples so that various algorithms is supported
#Anomaly detection algorithm are:
# - Isolation Forest (https://doi.org/10.1109/TGRS.2021.3104998)
# - Kohonen Self Organizing Maps (SOM) (https://doi.org/10.1016/j.isprsjprs.2021.04.014)
@dataclass(frozen=True)
class OutlierFilterResult:
    """Non-destructive flagging outputs of :func:`filter_outliers`.

    Attributes
    ----------
    flagged : pd.DataFrame
        Full input table with all rows preserved, ``point_id`` ensured, and
        ``is_outlier``, ``anomaly_score``, and ``outlier_method`` columns added.
    outliers : pd.DataFrame
        Subset of ``flagged`` where ``is_outlier == True`` for quick review.
    scores : pd.Series
        Anomaly score per row (aligned to ``flagged.index``).
    inlier_mask : pd.Series
        Boolean mask (``True`` = inlier, ``False`` = flagged outlier).
    summary : pd.DataFrame
        Per-class counts (``total``, ``inliers``, ``flagged``, ``flagged_pct``).
    feature_columns : tuple[str, ...]
        Predictor columns evaluated by the outlier detector.
    point_id_column : str
        Name of the sample identifier column in ``flagged``.
    """

    flagged: pd.DataFrame
    outliers: pd.DataFrame
    scores: pd.Series
    inlier_mask: pd.Series
    summary: pd.DataFrame
    feature_columns: tuple[str, ...]
    point_id_column: str = "point_id"


def _infer_feature_columns(
    df: pd.DataFrame,
    class_column: str,
    point_id_column: str = "point_id",
) -> list[str]:
    """Select numeric predictor columns excluding class, ID, and metadata columns."""
    exclude = _NON_FEATURE_COLUMNS | {class_column.lower(), point_id_column.lower()}
    cols: list[str] = []
    for col in df.columns:
        if str(col).lower() in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def _resolve_coord_columns(
    df: pd.DataFrame,
    lon_column: str | None = None,
    lat_column: str | None = None,
) -> tuple[str, str] | None:
    """Resolve ``(lon_col, lat_col)`` explicitly or by common naming conventions."""
    if (lon_column is None) != (lat_column is None):
        raise ValueError("Provide both lon_column and lat_column, or neither.")
    if lon_column is not None and lat_column is not None:
        missing = [c for c in (lon_column, lat_column) if c not in df.columns]
        if missing:
            raise ValueError(f"Coordinate column(s) missing from DataFrame: {missing}.")
        return lon_column, lat_column

    lower_map = {str(c).lower(): c for c in df.columns}
    for lon_key, lat_key in _COORD_COLUMN_PAIRS:
        if lon_key in lower_map and lat_key in lower_map:
            return lower_map[lon_key], lower_map[lat_key]
    return None


def _sanitize_json_value(value: Any) -> Any:
    """Convert NumPy / pandas scalars and NaNs into strict JSON-safe Python types."""
    if value is None:
        return None
    if isinstance(value, float | np.floating) and np.isnan(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value

#writting output spatial data
def _write_flagged_geojson(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    lon_column: str | None = None,
    lat_column: str | None = None,
) -> Path:
    """Export a flagged DataFrame or GeoDataFrame to a GeoJSON FeatureCollection."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_geom_col = "geometry" in df.columns and hasattr(df, "crs")
    if has_geom_col:
        getattr(df, "to_file")(out_path, driver="GeoJSON")
        return out_path

    coords = _resolve_coord_columns(df, lon_column=lon_column, lat_column=lat_column)
    features: list[dict[str, Any]] = []
    for record in df.to_dict(orient="records"):
        props = {
            str(k): _sanitize_json_value(v)
            for k, v in record.items()
            if str(k) != "geometry"
        }
        geom: dict[str, Any] | None = None
        if coords is not None:
            lon_val = props.get(coords[0])
            lat_val = props.get(coords[1])
            if lon_val is not None and lat_val is not None:
                geom = {"type": "Point", "coordinates": [float(lon_val), float(lat_val)]}
        features.append({"type": "Feature", "geometry": geom, "properties": props})

    payload = {"type": "FeatureCollection", "features": features}
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return out_path


def _detector_label(detector: OutlierDetector | str) -> str:
    if isinstance(detector, str):
        return detector.strip().lower()
    if isinstance(detector, Isolation_forest):
        return "isolation_forest"
    if isinstance(detector, SOM_outlier_detection):
        return "som"
    return type(detector).__name__


def filter_outliers(
    data: pd.DataFrame | str | Path,
    *,
    class_column: str = "class_id",
    point_id_column: str = "point_id",
    feature_columns: Sequence[str] | None = None,
    detector: OutlierDetector | OutlierMethod = "isolation_forest",
    per_class: bool | None = None,
    min_class_samples: int = 10,
    contamination: float = 0.1,
    random_state: int = 42,
    output_csv: str | Path | None = None,
    output_geojson: str | Path | None = None,
    lon_column: str | None = None,
    lat_column: str | None = None,
    **detector_kwargs: Any,
) -> OutlierFilterResult:
    """Detect and flag spectral/feature outliers in a training table (non-destructive).

    All rows are preserved so human annotators can review flagged outliers by
    ``point_id`` and decide which samples to remove. When ``point_id_column`` is
    not present in ``data``, sequential 1-based IDs are assigned automatically.

    Parameters
    ----------
    data : pd.DataFrame or path-like
        Input training table (DataFrame / GeoDataFrame) or CSV file path.
    class_column : str, default 'class_id'
        Column containing class labels.
    point_id_column : str, default 'point_id'
        Identifier column preserved if present, or auto-assigned (``1..N``) at
        column index 0 when missing.
    feature_columns : Sequence[str], optional
        Columns passed to the outlier detector. When ``None``, all numeric
        columns except class, ID, and standard metadata/coordinate columns are used.
    detector : OutlierDetector or {'isolation_forest', 'som'}, default 'isolation_forest'
        Detector instance satisfying :class:`OutlierDetector` or method name.
    per_class : bool, optional
        If ``True``, fits a separate detector per class in ``class_column``
        (skipping classes with fewer than ``min_class_samples`` rows). Defaults
        to ``False`` (global SITS mode) for :class:`SOM_outlier_detection` and
        ``True`` (per-class mode) for :class:`Isolation_forest` and other adapters.
    min_class_samples : int, default 10
        Minimum samples required in a class before outlier flagging runs.
    contamination : float, default 0.1
        Expected outlier fraction when ``detector`` is given as a string name.
    random_state : int, default 42
        Random seed when ``detector`` is given as a string name.
    output_csv : path-like, optional
        If provided, writes the **full flagged table** to CSV (``index=False``).
    output_geojson : path-like, optional
        If provided, writes the **full flagged table** to GeoJSON (using an
        existing GeoDataFrame ``geometry`` column or ``lon_column``/``lat_column``).
    lon_column, lat_column : str, optional
        Explicit coordinate columns for GeoJSON export (auto-detected from
        ``lon/lat``, ``longitude/latitude``, or ``x/y`` when omitted).
    **detector_kwargs : Any
        Additional keyword arguments forwarded to :func:`make_outlier_detector`.
    """
    df = pd.read_csv(data) if isinstance(data, str | Path) else data.copy()
    if df.empty:
        raise ValueError("Input training table is empty.")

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
    method_name = _detector_label(detector)
    use_sits_som = isinstance(det, SOM_outlier_detection) and per_class is not True
    run_per_class = (not use_sits_som) if per_class is None else per_class

    if (run_per_class or use_sits_som) and class_column not in df.columns:
        raise ValueError(
            f"class_column {class_column!r} not found in columns {list(df.columns)}."
        )

    if point_id_column not in df.columns:
        df.insert(0, point_id_column, np.arange(1, len(df) + 1, dtype=int))

    feat_cols = (
        list(feature_columns)
        if feature_columns is not None
        else _infer_feature_columns(df, class_column, point_id_column=point_id_column)
    )
    if not feat_cols:
        raise ValueError("No numeric feature columns found for outlier detection.")
    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        raise ValueError(f"feature_columns missing from DataFrame: {missing}.")

    inlier_series = pd.Series(True, index=df.index, dtype=bool)
    score_series = pd.Series(0.0, index=df.index, dtype=float)
    som_extra_cols: dict[str, pd.Series] = {}

    if use_sits_som:
        assert isinstance(det, SOM_outlier_detection)
        sub = df[feat_cols]
        valid_rows = sub.notna().all(axis=1)
        valid_idx = sub.index[valid_rows]
        invalid_idx = sub.index[~valid_rows]

        som_eval_s = pd.Series("clean", index=df.index, dtype=object)
        prior_s = pd.Series(np.nan, index=df.index, dtype=float)
        post_s = pd.Series(np.nan, index=df.index, dtype=float)
        neuron_s = pd.Series(-1, index=df.index, dtype=int)
        maj_s = pd.Series(np.nan, index=df.index, dtype=object)

        if len(invalid_idx) > 0:
            inlier_series.loc[invalid_idx] = False
            score_series.loc[invalid_idx] = np.nan
            som_eval_s.loc[invalid_idx] = "remove"

        if len(valid_idx) >= min_class_samples:
            x = sub.loc[valid_idx].to_numpy(dtype=np.float64)
            y = df.loc[valid_idx, class_column].to_numpy()
            som_res = det.evaluate_samples(x, y)
            inlier_series.loc[valid_idx] = som_res["inlier_mask"]
            score_series.loc[valid_idx] = som_res["anomaly_scores"]
            som_eval_s.loc[valid_idx] = som_res["som_eval"]
            prior_s.loc[valid_idx] = som_res["prior_prob"]
            post_s.loc[valid_idx] = som_res["posterior_prob"]
            neuron_s.loc[valid_idx] = som_res["som_neuron"]
            maj_s.loc[valid_idx] = som_res["neuron_majority_class"]

        som_extra_cols = {
            "som_eval": som_eval_s,
            "prior_prob": prior_s,
            "posterior_prob": post_s,
            "neuron_majority_class": maj_s,
            "som_neuron": neuron_s,
        }
    else:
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

        if run_per_class:
            for _, grp in df.groupby(class_column, sort=True):
                _run_group(grp.index)
        else:
            _run_group(df.index)

    flagged = df.copy()
    flagged["is_outlier"] = ~inlier_series
    flagged["anomaly_score"] = score_series
    flagged["outlier_method"] = method_name
    for col_name, col_series in som_extra_cols.items():
        flagged[col_name] = col_series

    outliers = flagged.loc[flagged["is_outlier"]].copy()

    summary_rows: list[dict[str, Any]] = []
    if class_column in flagged.columns:
        for cls_val, grp in flagged.groupby(class_column, sort=True):
            total = len(grp)
            n_flagged = int(grp["is_outlier"].sum())
            n_inliers = total - n_flagged
            summary_rows.append(
                {
                    class_column: cls_val,
                    "total": total,
                    "inliers": n_inliers,
                    "flagged": n_flagged,
                    "flagged_pct": round(100.0 * n_flagged / total, 2) if total else 0.0,
                }
            )
    else:
        total = len(flagged)
        n_flagged = int(flagged["is_outlier"].sum())
        n_inliers = total - n_flagged
        summary_rows.append(
            {
                "total": total,
                "inliers": n_inliers,
                "flagged": n_flagged,
                "flagged_pct": round(100.0 * n_flagged / total, 2) if total else 0.0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        flagged.to_csv(out_path, index=False)

    if output_geojson is not None:
        _write_flagged_geojson(
            flagged,
            output_geojson,
            lon_column=lon_column,
            lat_column=lat_column,
        )

    return OutlierFilterResult(
        flagged=flagged,
        outliers=outliers,
        scores=score_series,
        inlier_mask=inlier_series,
        summary=summary_df,
        feature_columns=tuple(feat_cols),
        point_id_column=point_id_column,
    )
#t-Stochastic Neighbour Embedding (t-SNE visual) inspection for flagged outliers
def compute_outlier_tsne(
    data: pd.DataFrame | OutlierFilterResult,
    *,
    class_column: str = "class_id",
    point_id_column: str = "point_id",
    feature_columns: Sequence[str] | None = None,
    n_components: int = 2,
    perplexity: float = 30.0,
    max_samples: int | None = 3000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute 2D or 3D t-SNE coordinates on a flagged sample table.

    Unlike ``luma_ge.sample_data_quality.sample_quality.compute_tsne_coordinates``,
    this runs entirely locally without GEE objects, preserves ``point_id``,
    ``is_outlier``, and ``anomaly_score``, and guarantees all flagged outliers
    are retained when ``max_samples`` subsampling is active.
    """
    if isinstance(data, OutlierFilterResult):
        df = data.flagged.copy()
        feat_cols = list(feature_columns) if feature_columns is not None else list(data.feature_columns)
        pid_col = data.point_id_column
    else:
        df = data.copy()
        pid_col = point_id_column
        feat_cols = (
            list(feature_columns)
            if feature_columns is not None
            else _infer_feature_columns(df, class_column, point_id_column=pid_col)
        )

    if n_components not in (2, 3):
        raise ValueError(f"n_components must be 2 or 3, got {n_components!r}.")
    if df.empty or not feat_cols:
        raise ValueError("Input table must be non-empty and contain numeric feature columns.")

    if pid_col not in df.columns:
        df.insert(0, pid_col, np.arange(1, len(df) + 1, dtype=int))
    if "is_outlier" not in df.columns:
        df["is_outlier"] = False
    if "anomaly_score" not in df.columns:
        df["anomaly_score"] = np.nan

    clean = df.dropna(subset=feat_cols).copy()
    if len(clean) < 4:
        raise ValueError(f"t-SNE requires at least 4 valid rows, got {len(clean)}.")

    # Subsample inliers if needed, always preserving all flagged outliers
    if max_samples is not None and len(clean) > max_samples:
        flagged_rows = clean.loc[clean["is_outlier"].astype(bool)]
        inlier_rows = clean.loc[~clean["is_outlier"].astype(bool)]
        remaining = max(0, max_samples - len(flagged_rows))
        if remaining == 0:
            sub = flagged_rows.iloc[:max_samples].copy()
        elif remaining < len(inlier_rows):
            sampled_inliers = inlier_rows.sample(n=remaining, random_state=random_state)
            sub = pd.concat([flagged_rows, sampled_inliers], axis=0)
        else:
            sub = clean
    else:
        sub = clean

    n_samples = len(sub)
    effective_perplexity = float(min(perplexity, max(2.0, (n_samples - 1) / 3.0)))

    x_scaled = StandardScaler().fit_transform(sub[feat_cols].to_numpy(dtype=np.float64))
    tsne = TSNE(
        n_components=n_components,
        perplexity=effective_perplexity,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    )
    coords = tsne.fit_transform(x_scaled)

    keep_meta = [c for c in (pid_col, class_column, "is_outlier", "anomaly_score") if c in sub.columns]
    out = sub[keep_meta].reset_index(drop=True).copy()
    out["outlier_status"] = np.where(out["is_outlier"].astype(bool), "Outlier", "Inlier")
    for idx in range(n_components):
        out[f"TSNE_{idx + 1}"] = coords[:, idx]
    return out

#function to generate the plot
def plot_outlier_tsne(
    data: pd.DataFrame | OutlierFilterResult,
    *,
    class_column: str = "class_id",
    point_id_column: str = "point_id",
    feature_columns: Sequence[str] | None = None,
    n_components: int = 2,
    perplexity: float = 30.0,
    max_samples: int | None = 3000,
    random_state: int = 42,
    title: str | None = None,
    marker_size: int = 7,
    opacity: float = 0.8,
) -> Any:
    """Create an interactive Plotly t-SNE scatter plot highlighting flagged outliers.

    Colors points by ``class_column``, distinguishes inliers vs. outliers by
    marker symbol, and includes ``point_id``, ``anomaly_score``, and
    ``outlier_status`` in hover tooltips for human-in-the-loop review.
    """
    import plotly.express as px

    coords_df = compute_outlier_tsne(
        data,
        class_column=class_column,
        point_id_column=point_id_column,
        feature_columns=feature_columns,
        n_components=n_components,
        perplexity=perplexity,
        max_samples=max_samples,
        random_state=random_state,
    )
    pid_col = data.point_id_column if isinstance(data, OutlierFilterResult) else point_id_column
    color_col = class_column if class_column in coords_df.columns else "outlier_status"
    coords_df[color_col] = coords_df[color_col].astype(str)

    hover_cols = [
        c
        for c in (pid_col, class_column, "anomaly_score", "outlier_status")
        if c in coords_df.columns
    ]
    n_outliers = int(coords_df["is_outlier"].astype(bool).sum())
    plot_title = (
        title
        or f"t-SNE {n_components}D Outlier Inspection (n={len(coords_df)}, flagged={n_outliers})"
    )

    symbol_map = {"Inlier": "circle", "Outlier": "x"}
    if n_components == 3:
        fig = px.scatter_3d(
            coords_df,
            x="TSNE_1",
            y="TSNE_2",
            z="TSNE_3",
            color=color_col,
            symbol="outlier_status",
            symbol_map=symbol_map,
            hover_data=hover_cols,
            title=plot_title,
            opacity=opacity,
        )
    else:
        fig = px.scatter(
            coords_df,
            x="TSNE_1",
            y="TSNE_2",
            color=color_col,
            symbol="outlier_status",
            symbol_map=symbol_map,
            hover_data=hover_cols,
            title=plot_title,
            opacity=opacity,
        )

    fig.update_traces(marker={"size": marker_size})
    return fig

# CSV extraction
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

#conversion from python dataframe to ee feature collection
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
        props = {str(k): _sanitize_json_value(v) for k, v in record.items()}
        geom = None
        if lon_column is not None and lat_column is not None:
            geom = ee.Geometry.Point([float(props[lon_column]), float(props[lat_column])])
        features.append(ee.Feature(geom, props))

    return ee.FeatureCollection(features)

#Google Satellite Embedding similarity search (GEE)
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

#core function to perform similarity search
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
    """Augment training samples via cosine similarity on Google Satellite Embeddings."""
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
        resolved_ids = [int(c) for c in (raw_ids or [])]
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
