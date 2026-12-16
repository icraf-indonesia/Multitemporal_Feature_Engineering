"""CCDC pixel-level fit diagnostics and trajectory plotting.

Provides data-only sampling/metrics and matplotlib visualization for comparing
CCDC harmonic segments against real cloud-masked observations at individual
pixels or across a multi-point QA set.

The data path (:func:`sample_pixel_trajectory`, :func:`summarize_fit_quality`)
does not import ``matplotlib``, so batch QA loops remain lightweight in
headless environments. Plotting functions (:func:`plot_ccdc_trajectory`,
:func:`plot_fit_panel`) lazy-import ``matplotlib.pyplot``.
"""

from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import ee
import numpy as np
import pandas as pd

from ccdc_segment.ccdc.core import CCDCModel, CCDCProfile

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_OMEGA = 2.0 * math.pi

#: Heuristic per-band RMSE ceilings (0-1 reflectance) used only to flag fits
#: for manual review in :func:`summarize_fit_quality`.
RMSE_REVIEW_THRESHOLD: dict[str, float] = {
    "BLUE": 0.03,
    "GREEN": 0.03,
    "RED": 0.03,
    "NIR": 0.06,
    "SWIR1": 0.05,
    "SWIR2": 0.05,
}


def _ms_to_frac_year(ms: float) -> float:
    """Convert epoch milliseconds to fractional year (matching CCDC ``dateFormat=1``)."""
    dt = datetime.datetime.fromtimestamp(ms / 1000.0, tz=datetime.timezone.utc)
    y0 = datetime.datetime(dt.year, 1, 1, tzinfo=datetime.timezone.utc)
    y1 = datetime.datetime(dt.year + 1, 1, 1, tzinfo=datetime.timezone.utc)
    return dt.year + (dt - y0).total_seconds() / (y1 - y0).total_seconds()


def evaluate_ccdc_segment(
    coefs: Sequence[float],
    t: np.ndarray | Sequence[float] | float,
    coef_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one 8-term CCDC harmonic segment at fractional-year timestamps.

    Parameters
    ----------
    coefs:
        8-element CCDC coefficient vector
        ``[INTP, SLP, COS1, SIN1, COS2, SIN2, COS3, SIN3]``.
    t:
        Fractional-year timestamp(s).
    coef_scale:
        Divisor converting stored CCDC coefficients to 0-1 reflectance
        (``1.0`` for unit-scaled inputs, ``10000.0`` for 10,000-scaled inputs).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(full_fit, deseasonalized_trend)``, both in 0-1 reflectance units.
    """
    if len(coefs) < 8:
        raise ValueError(f"Expected 8 CCDC harmonic coefficients, got {len(coefs)}.")
    if coef_scale <= 0:
        raise ValueError(f"coef_scale must be > 0, got {coef_scale}.")

    t_arr = np.asarray(t, dtype=float)
    a0, c1, a1, b1, a2, b2, a3, b3 = (float(c) for c in coefs[:8])
    trend = (a0 + c1 * t_arr) / coef_scale
    harm = (
        a1 * np.cos(_OMEGA * t_arr)
        + b1 * np.sin(_OMEGA * t_arr)
        + a2 * np.cos(2.0 * _OMEGA * t_arr)
        + b2 * np.sin(2.0 * _OMEGA * t_arr)
        + a3 * np.cos(3.0 * _OMEGA * t_arr)
        + b3 * np.sin(3.0 * _OMEGA * t_arr)
    ) / coef_scale
    return trend + harm, trend


@dataclass
class PixelTrajectory:
    """Data-only result of :func:`sample_pixel_trajectory`.

    Attributes
    ----------
    lon, lat:
        Sampled point coordinates in WGS84 degrees.
    band:
        Canonical uppercase optical band name (e.g. ``"NIR"``, ``"SWIR1"``).
    coef_scale:
        Coefficient divisor used to convert CCDC coefficients to 0-1 reflectance.
    segments:
        DataFrame with one row per CCDC segment and per-segment fit metrics
        (``segment``, ``t_start``, ``t_end``, ``dur_yr``, ``t_break``,
        ``change_prob``, ``n_obs``, ``rmse``, ``mae``, ``bias``, ``r2``,
        ``ccdc_rmse``, ``trend_per_yr``, ``amp1``).
    observations:
        DataFrame of sampled observations with columns
        ``t``, ``y``, ``source``, ``segment``, ``fit``, ``resid``.
    coefs:
        Raw 8-element CCDC coefficient lists, indexed by segment number.
    """

    lon: float
    lat: float
    band: str
    coef_scale: float
    segments: pd.DataFrame
    observations: pd.DataFrame
    coefs: list[list[float]] = field(default_factory=list)

    @property
    def weighted_rmse(self) -> float:
        """Observation-count weighted RMSE across segments (NaN if no observations)."""
        seg = self.segments.dropna(subset=["rmse"])
        if seg.empty or seg["n_obs"].sum() == 0:
            return float("nan")
        return float(np.sqrt((seg["rmse"] ** 2 * seg["n_obs"]).sum() / seg["n_obs"].sum()))


def _resolve_model(
    ccdc_or_model: CCDCModel | ee.Image,
    profile: CCDCProfile | None,
) -> tuple[ee.Image, CCDCProfile]:
    """Extract ``(ccdc_image, profile)`` from either a ``CCDCModel`` or raw ``ee.Image``."""
    if isinstance(ccdc_or_model, CCDCModel):
        return ccdc_or_model.image, profile or ccdc_or_model.profile
    return ccdc_or_model, profile or CCDCProfile.standard()


def _build_report(
    lon: float,
    lat: float,
    band: str,
    coef_scale: float,
    t_starts: Sequence[float],
    t_ends: Sequence[float],
    t_breaks: Sequence[float],
    change_probs: Sequence[float],
    coefs_list: Sequence[Sequence[float]],
    ccdc_rmse: Sequence[float] | None,
    obs_frames: Sequence[pd.DataFrame],
) -> PixelTrajectory:
    """Evaluate CCDC segments against sampled observations (pure Python, no EE calls)."""
    obs = (
        pd.concat(list(obs_frames), ignore_index=True)
        if obs_frames
        else pd.DataFrame(columns=["t", "y", "source"])
    )
    obs = obs.sort_values("t").reset_index(drop=True)
    obs["segment"] = -1
    obs["fit"] = np.nan

    rows: list[dict[str, Any]] = []
    for s, (ts, te, tb, cp, coefs) in enumerate(
        zip(t_starts, t_ends, t_breaks, change_probs, coefs_list, strict=True)
    ):
        in_seg = (obs["t"] >= ts) & (obs["t"] <= te)
        obs.loc[in_seg, "segment"] = s
        n = int(in_seg.sum())
        rmse = mae = bias = r2 = float("nan")
        if n > 0:
            pred, _ = evaluate_ccdc_segment(coefs, obs.loc[in_seg, "t"].to_numpy(), coef_scale)
            obs.loc[in_seg, "fit"] = pred
            y_seg = obs.loc[in_seg, "y"].to_numpy()
            res = y_seg - pred
            rmse = float(np.sqrt(np.mean(res**2)))
            mae = float(np.mean(np.abs(res)))
            bias = float(np.mean(res))
            ss_tot = float(np.sum((y_seg - np.mean(y_seg)) ** 2))
            r2 = 1.0 - float(np.sum(res**2)) / ss_tot if ss_tot > 0 else float("nan")

        a0, c1, a1, b1 = (float(c) for c in coefs[:4])
        _ = a0
        rows.append(
            {
                "segment": s,
                "t_start": float(ts),
                "t_end": float(te),
                "dur_yr": float(te - ts),
                "t_break": float(tb),
                "change_prob": float(cp),
                "n_obs": n,
                "rmse": rmse,
                "mae": mae,
                "bias": bias,
                "r2": r2,
                "ccdc_rmse": (
                    float(ccdc_rmse[s]) / coef_scale
                    if ccdc_rmse is not None and s < len(ccdc_rmse)
                    else float("nan")
                ),
                "trend_per_yr": c1 / coef_scale,
                "amp1": math.hypot(a1, b1) / coef_scale,
            }
        )

    obs["resid"] = obs["y"] - obs["fit"]
    return PixelTrajectory(
        lon=float(lon),
        lat=float(lat),
        band=band,
        coef_scale=float(coef_scale),
        segments=pd.DataFrame(rows),
        observations=obs,
        coefs=[[float(c) for c in row] for row in coefs_list],
    )


def _fetch_observations(
    collection: ee.ImageCollection,
    pt: ee.Geometry,
    band: str,
    scale: float,
    obs_scale: float,
    source: str,
) -> pd.DataFrame:
    """Pull point-level observations via ``getRegion`` into a tidy DataFrame."""
    region = collection.filterBounds(pt).select([band]).getRegion(pt, scale).getInfo() or []
    if len(region) <= 1:
        return pd.DataFrame(columns=["t", "y", "source"])
    header = region[0]
    t_i, b_i = header.index("time"), header.index(band)
    rows = [
        (_ms_to_frac_year(r[t_i]), float(r[b_i]) / obs_scale, source)
        for r in region[1:]
        if r[t_i] is not None and r[b_i] is not None
    ]
    return pd.DataFrame(rows, columns=["t", "y", "source"])


def sample_pixel_trajectory(
    ccdc_or_model: CCDCModel | ee.Image,
    obs_collection: ee.ImageCollection,
    lon: float,
    lat: float,
    *,
    band: str = "NIR",
    scale: float = 20,
    obs_scale: float = 10000.0,
    fit_collection: ee.ImageCollection | None = None,
    profile: CCDCProfile | None = None,
) -> PixelTrajectory:
    """Pull CCDC segments and real observations at one pixel and compute fit metrics.

    Parameters
    ----------
    ccdc_or_model:
        A :class:`~ccdc_segment.ccdc.core.CCDCModel` or raw CCDC ``ee.Image``.
    obs_collection:
        Clear-sky observation ``ee.ImageCollection`` (plotted as grey dots).
    lon, lat:
        Point coordinates in WGS84 degrees.
    band:
        Optical band to inspect (case-insensitive, e.g. ``"NIR"``, ``"SWIR1"``).
    scale:
        Sampling scale in metres passed to ``reduceRegion`` and ``getRegion``.
    obs_scale:
        Divisor converting ``obs_collection`` / ``fit_collection`` band values
        to 0-1 reflectance (``10000.0`` for scaled integer reflectance,
        ``1.0`` for already-unit-scaled collections).
    fit_collection:
        Optional ``ee.ImageCollection`` actually fed into CCDC (e.g. monthly
        composites), overlaid separately as ``source="fit_input"``.
    profile:
        Optional :class:`~ccdc_segment.ccdc.core.CCDCProfile` override.
        Inferred from ``ccdc_or_model.profile`` when a ``CCDCModel`` is passed,
        or defaults to ``CCDCProfile.standard()`` for raw images.

    Returns
    -------
    PixelTrajectory
        Data-only container holding per-segment metrics and observation residuals.

    Raises
    ------
    ValueError
        If no CCDC segments exist at ``(lon, lat)``.
    """
    ccdc_image, resolved_profile = _resolve_model(ccdc_or_model, profile)
    band_upper = band.upper()
    pt = ee.Geometry.Point([lon, lat])
    coef_band = resolved_profile.coef_band_name(band_upper)
    coef_scale = resolved_profile.coef_scale

    vals = (
        ccdc_image.select(["tStart", "tEnd", "tBreak", "changeProb", coef_band])
        .reduceRegion(ee.Reducer.first(), pt, scale)
        .getInfo()
        or {}
    )
    t_starts = vals.get("tStart") or []
    if not t_starts:
        raise ValueError(
            f"No CCDC segments at ({lon}, {lat}); point is masked or outside the model."
        )

    # *_rmse only exists on live fits or assets exported with include_rmse=True
    ccdc_rmse = None
    rmse_band = resolved_profile.rmse_band_name(band_upper)
    try:
        rv = ccdc_image.select([rmse_band]).reduceRegion(ee.Reducer.first(), pt, scale).getInfo()
        if rv:
            ccdc_rmse = rv.get(rmse_band)
    except ee.EEException:
        pass

    frames = [_fetch_observations(obs_collection, pt, band_upper, scale, obs_scale, "scene")]
    if fit_collection is not None:
        frames.append(
            _fetch_observations(fit_collection, pt, band_upper, scale, obs_scale, "fit_input")
        )

    return _build_report(
        lon,
        lat,
        band_upper,
        coef_scale,
        t_starts,
        vals["tEnd"],
        vals["tBreak"],
        vals["changeProb"],
        vals[coef_band],
        ccdc_rmse,
        frames,
    )


def plot_ccdc_trajectory(
    traj: PixelTrajectory,
    *,
    ax: Axes | None = None,
    show_trend: bool = True,
    show_residuals: bool = True,
    title: str | None = None,
) -> Figure:
    """Plot observations, CCDC harmonic fits, de-seasonalized trends, breaks, and residuals.

    Parameters
    ----------
    traj:
        :class:`PixelTrajectory` returned by :func:`sample_pixel_trajectory`.
    ax:
        Optional existing matplotlib ``Axes`` to draw onto. When provided, the
        residual subplot is omitted and ``ax.figure`` is returned.
    show_trend:
        If ``True``, overlay the de-seasonalized linear trend ``(a0 + c1*t)``
        for each segment as a dashed line.
    show_residuals:
        If ``True`` and ``ax`` is ``None``, include a bottom residual panel
        (``obs - fit``).
    title:
        Optional custom plot title.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure (caller controls ``plt.show()`` or ``fig.savefig()``).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        if show_residuals:
            fig, (ax, ax_r) = plt.subplots(
                2,
                1,
                figsize=(12, 6.5),
                sharex=True,
                gridspec_kw={"height_ratios": [3, 1]},
            )
        else:
            fig, ax = plt.subplots(figsize=(12, 4.5))
            ax_r = None
    else:
        fig, ax_r = ax.figure, None

    assert ax is not None

    obs = traj.observations
    scenes = obs[obs["source"] == "scene"]
    fit_in = obs[obs["source"] == "fit_input"]
    ax.scatter(
        scenes["t"],
        scenes["y"],
        s=16,
        alpha=0.45,
        color="#555555",
        label=f"Scenes (n={len(scenes)})",
    )
    if len(fit_in):
        ax.scatter(
            fit_in["t"],
            fit_in["y"],
            s=34,
            marker="D",
            facecolors="none",
            edgecolors="#1f77b4",
            label=f"CCDC input (n={len(fit_in)})",
        )

    colors = plt.cm.tab10.colors
    for _, seg in traj.segments.iterrows():
        s = int(seg["segment"])
        col = colors[s % len(colors)]
        t_grid = np.linspace(seg["t_start"], seg["t_end"], 300)
        y_fit, y_trend = evaluate_ccdc_segment(traj.coefs[s], t_grid, traj.coef_scale)
        rmse = "n/a" if np.isnan(seg["rmse"]) else f"{seg['rmse']:.3f}"
        ax.plot(
            t_grid,
            y_fit,
            color=col,
            lw=2,
            label=(
                f"Seg {s} [{seg['t_start']:.2f}-{seg['t_end']:.2f}] "
                f"RMSE={rmse}, n={int(seg['n_obs'])}"
            ),
        )
        if show_trend:
            ax.plot(t_grid, y_trend, color=col, lw=1.2, ls="--", alpha=0.8)
        if seg["change_prob"] >= 1 and seg["t_break"] > 0:
            ax.axvline(seg["t_break"], color="crimson", ls=":", lw=1.5)
            if ax_r is not None:
                ax_r.axvline(seg["t_break"], color="crimson", ls=":", lw=1.5)

    ax.set_ylabel(f"{traj.band} reflectance (0-1)")
    ax.set_title(
        title
        or (
            f"CCDC fit vs observations | {traj.band} at ({traj.lon:.4f}, {traj.lat:.4f}) "
            f"| weighted RMSE={traj.weighted_rmse:.3f}"
        )
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    if ax_r is not None:
        r = obs.dropna(subset=["resid"])
        ax_r.axhline(0, color="k", lw=0.8)
        ax_r.scatter(r["t"], r["resid"], s=14, alpha=0.6, color="#333333")
        ax_r.set_ylabel("Obs - fit")
        ax_r.set_xlabel("Year")
        ax_r.grid(alpha=0.25)
    else:
        ax.set_xlabel("Year")

    fig.tight_layout()
    return fig


def plot_fit_panel(
    ccdc_or_model: CCDCModel | ee.Image,
    obs_collection: ee.ImageCollection,
    lon: float,
    lat: float,
    *,
    bands: Sequence[str] = ("GREEN", "NIR", "SWIR1"),
    fit_collection: ee.ImageCollection | None = None,
    scale: float = 20,
    obs_scale: float = 10000.0,
    profile: CCDCProfile | None = None,
    show_trend: bool = True,
) -> tuple[Figure, dict[str, PixelTrajectory]]:
    """Plot a stacked multi-band diagnostic panel at a single pixel.

    Parameters
    ----------
    ccdc_or_model:
        A :class:`~ccdc_segment.ccdc.core.CCDCModel` or raw CCDC ``ee.Image``.
    obs_collection:
        Clear-sky observation ``ee.ImageCollection``.
    lon, lat:
        Point coordinates in WGS84 degrees.
    bands:
        Ordered optical bands to stack vertically.
    fit_collection:
        Optional ``ee.ImageCollection`` actually fed into CCDC.
    scale:
        Sampling scale in metres.
    obs_scale:
        Divisor converting collection band values to 0-1 reflectance.
    profile:
        Optional :class:`~ccdc_segment.ccdc.core.CCDCProfile` override.
    show_trend:
        Whether to overlay the de-seasonalized linear trend per segment.

    Returns
    -------
    tuple[matplotlib.figure.Figure, dict[str, PixelTrajectory]]
        ``(fig, trajectories_by_band)``.
    """
    import matplotlib.pyplot as plt

    if not bands:
        raise ValueError("bands must be a non-empty sequence.")

    trajs: dict[str, PixelTrajectory] = {
        b.upper(): sample_pixel_trajectory(
            ccdc_or_model,
            obs_collection,
            lon,
            lat,
            band=b,
            scale=scale,
            obs_scale=obs_scale,
            fit_collection=fit_collection,
            profile=profile,
        )
        for b in bands
    }
    fig, axes = plt.subplots(len(trajs), 1, figsize=(12, 3.6 * len(trajs)), sharex=True)
    axes_arr = np.atleast_1d(axes)
    for ax, tr in zip(axes_arr, trajs.values(), strict=True):
        plot_ccdc_trajectory(tr, ax=ax, show_trend=show_trend, show_residuals=False)
    axes_arr[-1].set_xlabel("Year")
    fig.tight_layout()
    return fig, trajs


def summarize_fit_quality(
    ccdc_or_model: CCDCModel | ee.Image,
    obs_collection: ee.ImageCollection,
    points: Mapping[str, tuple[float, float]],
    *,
    bands: Sequence[str] = ("GREEN", "NIR", "SWIR1"),
    fit_collection: ee.ImageCollection | None = None,
    scale: float = 20,
    obs_scale: float = 10000.0,
    profile: CCDCProfile | None = None,
    rmse_thresholds: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Build a multi-point x multi-band fit-quality QA table (data only, no plots).

    Parameters
    ----------
    ccdc_or_model:
        A :class:`~ccdc_segment.ccdc.core.CCDCModel` or raw CCDC ``ee.Image``.
    obs_collection:
        Clear-sky observation ``ee.ImageCollection``.
    points:
        Mapping ``{label: (lon, lat)}`` of validation points.
    bands:
        Optical bands to evaluate at every point.
    fit_collection:
        Optional ``ee.ImageCollection`` actually fed into CCDC.
    scale:
        Sampling scale in metres.
    obs_scale:
        Divisor converting collection band values to 0-1 reflectance.
    profile:
        Optional :class:`~ccdc_segment.ccdc.core.CCDCProfile` override.
    rmse_thresholds:
        Optional override for per-band review ceilings (defaults to
        :data:`RMSE_REVIEW_THRESHOLD`).

    Returns
    -------
    pandas.DataFrame
        One row per ``(point, band)`` pair with segment counts, break counts,
        weighted RMSE, worst-segment RMSE, minimum observations per segment,
        and a boolean ``review`` flag.
    """
    thresholds = RMSE_REVIEW_THRESHOLD if rmse_thresholds is None else rmse_thresholds
    rows: list[dict[str, Any]] = []
    for label, (lon, lat) in points.items():
        for b in bands:
            b_upper = b.upper()
            try:
                tr = sample_pixel_trajectory(
                    ccdc_or_model,
                    obs_collection,
                    lon,
                    lat,
                    band=b_upper,
                    scale=scale,
                    obs_scale=obs_scale,
                    fit_collection=fit_collection,
                    profile=profile,
                )
            except ValueError as exc:
                rows.append({"point": label, "band": b_upper, "note": str(exc)})
                continue
            seg = tr.segments
            thr = thresholds.get(b_upper, 0.05)
            rows.append(
                {
                    "point": label,
                    "band": b_upper,
                    "n_segments": len(seg),
                    "n_breaks": int((seg["change_prob"] >= 1).sum()),
                    "n_obs": int(seg["n_obs"].sum()),
                    "weighted_rmse": tr.weighted_rmse,
                    "worst_seg_rmse": seg["rmse"].max(),
                    "min_obs_per_seg": int(seg["n_obs"].min()),
                    "review": (
                        bool(tr.weighted_rmse > thr) if not np.isnan(tr.weighted_rmse) else True
                    ),
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "PixelTrajectory",
    "RMSE_REVIEW_THRESHOLD",
    "evaluate_ccdc_segment",
    "plot_ccdc_trajectory",
    "plot_fit_panel",
    "sample_pixel_trajectory",
    "summarize_fit_quality",
]
