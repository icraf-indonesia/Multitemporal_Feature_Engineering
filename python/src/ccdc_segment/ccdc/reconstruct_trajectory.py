"""Stage 3 sensor-agnostic CCDC reconstruction, Mode B trajectory features, and stability masks.

Implements both temporal feature paradigms documented in
``docs/CCDC_TEMPORAL_SEGMENTATION.md``:
- **Mode A (Synthetic Snapshot & Harmonics)**: Nearest-segment lookup, trend
  clamping to ``[tStart, tEnd]``, plausibility masking, conditional 3x3 hole
  repair, and multi-order harmonic amplitude/phase extraction.
- **Mode B (Trajectory Segment Features)**: Segment-invariant de-seasonalized
  bounds/rates, spectral index trajectories, multi-order harmonic phenology,
  pre/post-segment contextual topology, and optional CSNR.
- **Stability & Breakpoint Masks**: Multi-epoch ``stable_in_period`` and
  ``extract_break_mask`` (``has_break``) for training sample transfer and
  post-classification transition synchronization.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import ee

from ccdc_segment.ccdc.core import BandCase, CCDCProfile, SegmentMatch

#: Supported sensor-agnostic trajectory spectral indices.
TRAJECTORY_INDICES: tuple[str, ...] = ("NBR", "NDVI", "NDMI", "MNDWI", "EVI")

_INDEX_REQUIRED_BANDS: dict[str, tuple[str, ...]] = {
    "NBR": ("NIR", "SWIR2"),
    "NDVI": ("NIR", "RED"),
    "NDMI": ("NIR", "SWIR1"),
    "MNDWI": ("GREEN", "SWIR1"),
    "EVI": ("NIR", "RED", "BLUE"),
}

_MIN_DURATION_YEARS: float = 0.1
_MIN_REL_DENOM: float = 0.01
_MIN_RMSE_DENOM: float = 1e-4


# ---------------------------------------------------------------------------
# Mode A: Nearest-segment lookup, synthetic reconstruction & harmonics
# ---------------------------------------------------------------------------


def nearest_segment(
    ccdc: ee.Image,
    target_date: float | ee.Number,
) -> SegmentMatch:
    """Locate the temporally closest CCDC segment per pixel at ``target_date``.

    Computes ``d(t, s) = max(0, tStart_s - t, t - tEnd_s)``. When ``t`` falls
    strictly inside an active segment, ``gap`` is ``0``.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image containing ``tStart`` and ``tEnd``.
    target_date : float or ee.Number
        Evaluation date in fractional years (e.g. ``2025.65``).

    Returns
    -------
    SegmentMatch
        Dataclass holding per-pixel ``idx``, ``gap`` (named ``'gap_years'``),
        ``t_start``, and ``t_end``.
    """
    t = ee.Number(target_date)
    t_start = ccdc.select("tStart")
    t_end = ccdc.select("tEnd")

    dist = t_start.subtract(t).max(t_end.multiply(-1).add(t)).max(0)

    idx = dist.multiply(-1).arrayArgmax().arrayGet([0])
    gap = dist.arrayReduce(ee.Reducer.min(), [0]).arrayGet([0]).rename("gap_years")

    return SegmentMatch(idx=idx, gap=gap, t_start=t_start, t_end=t_end)


def fill_isolated(
    image: ee.Image,
    min_neighbors: int = 5,
) -> ee.Image:
    """Repair isolated masked pixels via a conditional 3x3 focal median.

    A masked pixel is filled only when at least ``min_neighbors`` of its 8
    immediate neighbors are valid, preventing hallucination across larger
    contiguous gaps.

    Parameters
    ----------
    image : ee.Image
        Multi-band image containing potential isolated nodata dropouts.
    min_neighbors : int, default 5
        Minimum count of valid pixels in the 3x3 neighborhood (1..8).

    Returns
    -------
    ee.Image
        Image with isolated single/two-pixel dropouts repaired.
    """
    if not (1 <= min_neighbors <= 8):
        raise ValueError(f"min_neighbors must be between 1 and 8, got {min_neighbors!r}.")

    valid_neighbors = (
        image.select(0)
        .mask()
        .reduceNeighborhood(
            reducer=ee.Reducer.sum(),
            kernel=ee.Kernel.square(1),
        )
    )
    median_img = image.focalMedian(1, "square", "pixels")
    return image.unmask(median_img.updateMask(valid_neighbors.gte(min_neighbors)))


def get_synthetic_stack(
    ccdc: ee.Image,
    target_date: float | ee.Number,
    *,
    profile: CCDCProfile | None = None,
    bands: Sequence[str] | None = None,
    fill_holes: bool = True,
    min_neighbors: int = 5,
    include_diagnostics: bool = True,
) -> ee.Image:
    """Reconstruct cloud-free synthetic surface reflectance at ``target_date``.

    Evaluates the 8-parameter harmonic model with trend clamping:
    linear slope ``c1`` is evaluated at ``tc = clamp(t, tStart, tEnd)`` while
    the 1st, 2nd, and 3rd seasonal harmonics are evaluated at exact ``t``.
    Spectral indices are intentionally excluded to preserve stage separation.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image containing ``tStart``, ``tEnd``, and ``*_coefs`` bands.
    target_date : float or ee.Number
        Target evaluation date in fractional years (e.g. ``2025.65``).
    profile : CCDCProfile, optional
        Asset metadata profile controlling ``coef_scale``, ``coef_case``,
        ``tol_years``, ``bounds``, and default ``bands``. Defaults to
        :meth:`CCDCProfile.standard`.
    bands : Sequence[str], optional
        Canonical optical bands to reconstruct (overrides ``profile.bands``).
    fill_holes : bool, default True
        Whether to apply :func:`fill_isolated` after plausibility masking.
    min_neighbors : int, default 5
        Minimum valid neighbors passed to :func:`fill_isolated`.
    include_diagnostics : bool, default True
        If ``True``, appends ``'gap_years'`` and ``'synth_valid'`` bands.

    Returns
    -------
    ee.Image
        Synthetic surface reflectance stack in ``0..1`` scale with uppercase
        ``luma_ge`` band names (``BLUE..SWIR2``), optionally accompanied by
        diagnostic bands (``gap_years``, ``synth_valid``).
    """
    prof = profile if profile is not None else CCDCProfile.standard()
    target_bands = tuple(b.upper() for b in bands) if bands is not None else prof.bands
    if not target_bands:
        raise ValueError("bands must contain at least one band name.")

    t = ee.Number(target_date)
    seg = nearest_segment(ccdc, t)

    # Clamp linear trend time strictly to segment bounds [tStart, tEnd];
    # evaluate harmonic terms at the exact target fractional date t.
    tc = ee.Image(t).max(seg.t_start.arrayGet(seg.idx)).min(seg.t_end.arrayGet(seg.idx))
    omega = 2.0 * math.pi

    terms = ee.Image.cat(
        [
            ee.Image.constant(1),
            tc,
            ee.Image.constant(t.multiply(omega).cos()),
            ee.Image.constant(t.multiply(omega).sin()),
            ee.Image.constant(t.multiply(omega * 2.0).cos()),
            ee.Image.constant(t.multiply(omega * 2.0).sin()),
            ee.Image.constant(t.multiply(omega * 3.0).cos()),
            ee.Image.constant(t.multiply(omega * 3.0).sin()),
        ]
    ).toArray()

    synthetic_bands: list[ee.Image] = []
    for band in target_bands:
        coef_band_name = prof.coef_band_name(band)
        coefs = (
            ccdc.select(coef_band_name)
            .arraySlice(0, seg.idx, seg.idx.add(1))
            .arrayProject([1])
        )
        evaluated = (
            coefs.multiply(terms)
            .arrayReduce(ee.Reducer.sum(), [0])
            .arrayGet([0])
            .divide(prof.coef_scale)
            .rename(band)
        )
        synthetic_bands.append(evaluated)

    stack = ee.Image.cat(synthetic_bands)

    plausible = (
        stack.reduce(ee.Reducer.min())
        .gt(prof.bounds.min)
        .And(stack.reduce(ee.Reducer.max()).lt(prof.bounds.max))
    )
    within_tol = seg.gap.lte(prof.tol_years)
    synth_valid = plausible.And(within_tol).rename("synth_valid")

    masked_stack = stack.updateMask(synth_valid)
    if fill_holes:
        masked_stack = fill_isolated(masked_stack, min_neighbors=min_neighbors)

    if include_diagnostics:
        return masked_stack.addBands([seg.gap, synth_valid])
    return masked_stack


def get_harmonics(
    ccdc: ee.Image,
    target_date: float | ee.Number,
    *,
    profile: CCDCProfile | None = None,
    bands: Sequence[str] = ("NIR", "RED", "SWIR1"),
    orders: Sequence[int] = (1,),
    include_total_amplitude: bool = False,
    output_case: BandCase | None = None,
) -> ee.Image:
    """Extract annual, semi-annual, and/or trimodal harmonic amplitude and phase.

    From the nearest segment's harmonic cosine/sine coefficients ``(a_k, b_k)``
    scaled by ``profile.coef_scale`` for each requested order ``k in {1, 2, 3}``:
    - ``amplitude_k = sqrt(a_k^2 + b_k^2)`` (via ``a_k.hypot(b_k)``)
    - ``phase_k = atan2(b_k, a_k)`` in ``[-pi, pi]``

    When ``orders == (1,)`` (default), output bands use the compact backward-
    compatible names ``<BAND>_amp`` and ``<BAND>_phase``. When multiple orders
    or higher orders (``2`` or ``3``) are requested, output bands carry explicit
    order suffixes ``<BAND>_amp1``, ``<BAND>_phase1``, ``<BAND>_amp2``, etc.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image containing ``tStart``, ``tEnd``, and ``*_coefs`` bands.
    target_date : float or ee.Number
        Evaluation date in fractional years (typically mid-year ``YYYY.50``).
    profile : CCDCProfile, optional
        Asset metadata profile. Defaults to :meth:`CCDCProfile.standard`.
    bands : Sequence[str], default ('NIR', 'RED', 'SWIR1')
        Bands for which to extract amplitude and phase.
    orders : Sequence[int], default (1,)
        Harmonic orders to extract; each element must be ``1`` (annual),
        ``2`` (semi-annual / bimodal), or ``3`` (trimodal).
    include_total_amplitude : bool, default False
        If ``True``, also appends ``<BAND>_amp_total = sqrt(sum_k (a_k^2 + b_k^2))``
        across the requested ``orders``.
    output_case : {'lower', 'upper'}, optional
        Override for :attr:`CCDCProfile.harm_case` controlling output band
        prefix casing (e.g. ``'NIR_amp'`` vs ``'nir_amp'``).

    Returns
    -------
    ee.Image
        Multi-band amplitude/phase image masked where ``gap_years > tol_years``.
    """
    prof = profile if profile is not None else CCDCProfile.standard()
    target_bands = tuple(b.upper() for b in bands)
    if not target_bands:
        raise ValueError("bands must contain at least one band name.")

    order_tuple = tuple(int(k) for k in orders)
    if not order_tuple or any(k not in (1, 2, 3) for k in order_tuple):
        raise ValueError(
            f"orders must be a non-empty subset of (1, 2, 3), got {orders!r}."
        )
    if len(set(order_tuple)) != len(order_tuple):
        raise ValueError(f"orders must not contain duplicates, got {orders!r}.")

    use_order_suffix = order_tuple != (1,)

    t = ee.Number(target_date)
    seg = nearest_segment(ccdc, t)

    harmonic_images: list[ee.Image] = []
    for band in target_bands:
        coef_band_name = prof.coef_band_name(band)
        coefficients = (
            ccdc.select(coef_band_name)
            .arraySlice(0, seg.idx, seg.idx.add(1))
            .arrayProject([1])
        )
        base_amp_name, base_phase_name = prof.harmonic_band_names(
            band, output_case=output_case
        )
        prefix = base_amp_name[: -len("_amp")]

        sq_sum: ee.Image | None = None
        band_layers: list[ee.Image] = []
        for k in order_tuple:
            ak = coefficients.arrayGet([2 * k]).divide(prof.coef_scale)
            bk = coefficients.arrayGet([2 * k + 1]).divide(prof.coef_scale)
            amp_k = ak.hypot(bk)
            phase_k = bk.atan2(ak)

            amp_name = f"{prefix}_amp{k}" if use_order_suffix else base_amp_name
            phase_name = f"{prefix}_phase{k}" if use_order_suffix else base_phase_name
            band_layers.extend([amp_k.rename(amp_name), phase_k.rename(phase_name)])

            if include_total_amplitude:
                term_sq = ak.multiply(ak).add(bk.multiply(bk))
                sq_sum = term_sq if sq_sum is None else sq_sum.add(term_sq)

        if include_total_amplitude and sq_sum is not None:
            band_layers.append(sq_sum.sqrt().rename(f"{prefix}_amp_total"))

        harmonic_images.append(ee.Image.cat(band_layers))

    return ee.Image.cat(harmonic_images).updateMask(seg.gap.lte(prof.tol_years))


def get_multi_year_stacks(
    ccdc: ee.Image,
    years: Sequence[int],
    season_fraction: float = 0.50,
    *,
    profile: CCDCProfile | None = None,
    **kwargs: Any,
) -> dict[int, ee.Image]:
    """Generate synthetic reflectance stacks across multiple target years.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image.
    years : Sequence[int]
        Calendar years to evaluate (e.g. ``[2015, 2020, 2025]``).
    season_fraction : float, default 0.50
        Fractional-year offset added to each year (must lie in ``[0.0, 1.0)``).
    profile : CCDCProfile, optional
        Asset metadata profile forwarded to :func:`get_synthetic_stack`.
    **kwargs : Any
        Additional keyword arguments forwarded to :func:`get_synthetic_stack`.

    Returns
    -------
    dict[int, ee.Image]
        Mapping from calendar year to its reconstructed synthetic stack.
    """
    if not (0.0 <= season_fraction < 1.0):
        raise ValueError(
            f"season_fraction must lie in [0.0, 1.0), got {season_fraction!r}."
        )
    return {
        int(yr): get_synthetic_stack(
            ccdc,
            float(yr) + float(season_fraction),
            profile=profile,
            **kwargs,
        )
        for yr in years
    }


# ---------------------------------------------------------------------------
# Mode B: Segment-invariant trajectory features
# ---------------------------------------------------------------------------


def _validate_indices(
    indices: Sequence[str],
    available_bands: Sequence[str],
    param_name: str,
) -> tuple[str, ...]:
    """Validate index names and confirm required optical bands are available."""
    normalized = tuple(str(idx).strip().upper() for idx in indices)
    avail_set = {b.upper() for b in available_bands}
    for idx in normalized:
        if idx not in _INDEX_REQUIRED_BANDS:
            raise ValueError(
                f"Unsupported index {idx!r} in {param_name}. "
                f"Supported: {list(TRAJECTORY_INDICES)}."
            )
        missing = [b for b in _INDEX_REQUIRED_BANDS[idx] if b not in avail_set]
        if missing:
            raise ValueError(
                f"Index {idx!r} in {param_name} requires optical band(s) {missing}, "
                f"which are missing from bands={list(available_bands)}."
            )
    return normalized


def _compute_trajectory_index(optical_stack: ee.Image, index_name: str) -> ee.Image:
    """Compute a bounded spectral index on a de-seasonalized 0..1 optical stack."""
    safe = optical_stack.clamp(0.0, 1.0)
    if index_name == "NBR":
        return safe.normalizedDifference(["NIR", "SWIR2"])
    if index_name == "NDVI":
        return safe.normalizedDifference(["NIR", "RED"])
    if index_name == "NDMI":
        return safe.normalizedDifference(["NIR", "SWIR1"])
    if index_name == "MNDWI":
        return safe.normalizedDifference(["GREEN", "SWIR1"])
    if index_name == "EVI":
        nir = safe.select("NIR")
        red = safe.select("RED")
        blue = safe.select("BLUE")
        denom = nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0)
        safe_denom = denom.where(denom.abs().lt(1e-3), 1e-3)
        return nir.subtract(red).multiply(2.5).divide(safe_denom).clamp(-1.0, 1.5)
    raise ValueError(f"Unsupported trajectory index {index_name!r}.")


def _evaluate_segment_trend(
    ccdc: ee.Image,
    seg_idx: ee.Image,
    t_start_1d: ee.Image,
    t_end_1d: ee.Image,
    bands: Sequence[str],
    profile: CCDCProfile,
) -> dict[str, Any]:
    """Evaluate de-seasonalized linear trend ``(a0 + c1*tau)/coef_scale`` for ``seg_idx``."""
    t_s = t_start_1d.arrayGet(seg_idx)
    t_e = t_end_1d.arrayGet(seg_idx)
    t_mid = t_s.add(t_e).multiply(0.5)

    raw_dur = t_e.subtract(t_s).max(0.0)
    safe_dur = raw_dur.max(_MIN_DURATION_YEARS)

    start_imgs: list[ee.Image] = []
    end_imgs: list[ee.Image] = []
    mid_imgs: list[ee.Image] = []
    mag_by_band: dict[str, ee.Image] = {}
    rate_by_band: dict[str, ee.Image] = {}

    for band in bands:
        coef_band = profile.coef_band_name(band)
        coefs = (
            ccdc.select(coef_band)
            .arraySlice(0, seg_idx, seg_idx.add(1))
            .arrayProject([1])
        )
        a0 = coefs.arrayGet([0]).divide(profile.coef_scale)
        c1 = coefs.arrayGet([1]).divide(profile.coef_scale)

        v_start = a0.add(c1.multiply(t_s)).rename(band)
        v_end = a0.add(c1.multiply(t_e)).rename(band)
        v_mid = a0.add(c1.multiply(t_mid)).rename(band)
        v_mag = v_end.subtract(v_start)

        start_imgs.append(v_start)
        end_imgs.append(v_end)
        mid_imgs.append(v_mid)
        mag_by_band[band] = v_mag
        rate_by_band[band] = c1

    return {
        "raw_dur": raw_dur,
        "safe_dur": safe_dur,
        "start_stack": ee.Image.cat(start_imgs),
        "end_stack": ee.Image.cat(end_imgs),
        "mid_stack": ee.Image.cat(mid_imgs),
        "mag_by_band": mag_by_band,
        "rate_by_band": rate_by_band,
    }


def get_trajectory_features(
    ccdc: ee.Image,
    target_date: float | ee.Number,
    *,
    profile: CCDCProfile | None = None,
    bands: Sequence[str] | None = None,
    indices: Sequence[str] = TRAJECTORY_INDICES,
    harmonic_bands: Sequence[str] = ("NIR", "RED", "SWIR1"),
    harmonic_orders: Sequence[int] = (1, 2, 3),
    harmonic_output_case: BandCase | None = None,
    include_context: bool = True,
    context_indices: Sequence[str] = ("NBR", "NDVI"),
    include_csnr: bool = False,
) -> ee.Image:
    """Extract Mode B segment-invariant CCDC trajectory features at ``target_date``.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image containing ``tStart``, ``tEnd``, ``tBreak``,
        ``changeProb``, and ``*_coefs`` (plus ``*_rmse`` when ``include_csnr=True``).
    target_date : float or ee.Number
        Fractional year used to identify the active segment ``s*(t)`` (e.g.
        ``2020.50``). All emitted features depend strictly on ``s*(t)`` rather
        than ``target_date`` itself.
    profile : CCDCProfile, optional
        Asset metadata profile. Defaults to :meth:`CCDCProfile.standard`.
    bands : Sequence[str], optional
        Canonical optical bands for de-seasonalized segment bounds and rates.
        Defaults to ``profile.bands`` (``BLUE..SWIR2``).
    indices : Sequence[str], default ('NBR', 'NDVI', 'NDMI', 'MNDWI', 'EVI')
        Spectral indices evaluated on de-seasonalized segment start/end stacks
        to emit ``<IDX>_start``, ``<IDX>_end``, ``<IDX>_mag``, ``<IDX>_rate``,
        and ``<IDX>_rel_change``. Pass ``()`` to skip index trajectory bands.
    harmonic_bands : Sequence[str], default ('NIR', 'RED', 'SWIR1')
        Bands for segment-constant multi-order harmonic amplitude/phase metrics.
        Pass ``()`` to skip harmonic bands.
    harmonic_orders : Sequence[int], default (1, 2, 3)
        Harmonic orders extracted for ``harmonic_bands`` (annual, semi-annual,
        trimodal) along with ``<BAND>_amp_total``.
    harmonic_output_case : {'lower', 'upper'}, optional
        Override for harmonic band prefix casing.
    include_context : bool, default True
        When ``True``, appends zero-filled pre-segment (``s*-1``) and
        post-segment (``s*+1``) contextual topology features (``has_pre_seg``,
        ``pre_seg_dur``, ``pre_<IDX>_end``, ``pre_<IDX>_rate``,
        ``pre_<IDX>_break_mag``, and symmetric ``post_*`` bands).
    context_indices : Sequence[str], default ('NBR', 'NDVI')
        Subset of ``TRAJECTORY_INDICES`` summarized on ``s*-1`` and ``s*+1``
        when ``include_context=True``.
    include_csnr : bool, default False
        When ``True``, extracts ``<BAND>_rmse`` and Change Signal-to-Noise Ratio
        ``<BAND>_csnr = |<BAND>_mag| / max(<BAND>_rmse, 1e-4)``. Disabled by
        default so legacy trimmed CCDC tiles (without ``*_rmse``) work out of
        the box; enable for ``GOOGLE/GLOBAL_CCDC/V1`` or exports created with
        ``include_rmse=True``.

    Returns
    -------
    ee.Image
        Multi-band ``float32`` segment-invariant trajectory feature stack,
        masked where ``gap_years > profile.tol_years``.
    """
    prof = profile if profile is not None else CCDCProfile.standard()
    target_bands = tuple(b.upper() for b in bands) if bands is not None else prof.bands
    if not target_bands:
        raise ValueError("bands must contain at least one band name.")

    norm_indices = _validate_indices(indices, target_bands, "indices")
    norm_ctx_indices = (
        _validate_indices(context_indices, target_bands, "context_indices")
        if include_context
        else ()
    )

    t = ee.Number(target_date)
    seg = nearest_segment(ccdc, t)

    active = _evaluate_segment_trend(
        ccdc=ccdc,
        seg_idx=seg.idx,
        t_start_1d=seg.t_start,
        t_end_1d=seg.t_end,
        bands=target_bands,
        profile=prof,
    )

    out_layers: list[ee.Image] = []

    # 1. Active-segment de-seasonalized optical bounds & linear trend rates
    for band in target_bands:
        out_layers.extend(
            [
                active["start_stack"].select(band).rename(f"{band}_start"),
                active["end_stack"].select(band).rename(f"{band}_end"),
                active["mid_stack"].select(band).rename(f"{band}_mid"),
                active["mag_by_band"][band].rename(f"{band}_mag"),
                active["rate_by_band"][band].rename(f"{band}_rate"),
            ]
        )

    # 2. Active-segment spectral index bounds, magnitude, rate & relative change
    active_idx_start: dict[str, ee.Image] = {}
    active_idx_end: dict[str, ee.Image] = {}
    all_needed_indices = tuple(dict.fromkeys((*norm_indices, *norm_ctx_indices)))
    for idx_name in all_needed_indices:
        active_idx_start[idx_name] = _compute_trajectory_index(active["start_stack"], idx_name)
        active_idx_end[idx_name] = _compute_trajectory_index(active["end_stack"], idx_name)

    for idx_name in norm_indices:
        s_val = active_idx_start[idx_name]
        e_val = active_idx_end[idx_name]
        mag = e_val.subtract(s_val)
        rate = mag.divide(active["safe_dur"])
        rel_change = mag.divide(s_val.abs().max(_MIN_REL_DENOM))
        out_layers.extend(
            [
                s_val.rename(f"{idx_name}_start"),
                e_val.rename(f"{idx_name}_end"),
                mag.rename(f"{idx_name}_mag"),
                rate.rename(f"{idx_name}_rate"),
                rel_change.rename(f"{idx_name}_rel_change"),
            ]
        )

    # 3. Segment duration & total confirmed archive breakpoint count
    seg_dur = active["raw_dur"].rename("seg_dur")
    change_prob = ccdc.select("changeProb")
    num_breaks = (
        change_prob.arrayMask(change_prob.eq(1))
        .arrayLength(0)
        .toFloat()
        .rename("num_breaks")
    )
    out_layers.extend([seg_dur, num_breaks])

    # 4. Segment-constant multi-order harmonic phenology (k in harmonic_orders)
    if harmonic_bands and harmonic_orders:
        harm_img = get_harmonics(
            ccdc,
            t,
            profile=prof,
            bands=harmonic_bands,
            orders=harmonic_orders,
            include_total_amplitude=True,
            output_case=harmonic_output_case,
        )
        out_layers.append(harm_img)

    # 5. Optional residual RMSE & Change Signal-to-Noise Ratio (CSNR)
    if include_csnr:
        for band in target_bands:
            rmse_band = prof.rmse_band_name(band)
            rmse = (
                ccdc.select(rmse_band)
                .arraySlice(0, seg.idx, seg.idx.add(1))
                .arrayProject([1])
                .arrayGet([0])
                .divide(prof.coef_scale)
            )
            csnr = active["mag_by_band"][band].abs().divide(rmse.max(_MIN_RMSE_DENOM))
            out_layers.extend(
                [
                    rmse.rename(f"{band}_rmse"),
                    csnr.rename(f"{band}_csnr"),
                ]
            )

    # 6. Contextual temporal topology: pre-segment (s*-1) and post-segment (s*+1)
    if include_context:
        n_seg = seg.t_start.arrayLength(0)
        has_pre = seg.idx.gt(0)
        has_post = seg.idx.lt(n_seg.subtract(1))

        prev_idx = seg.idx.subtract(1).max(0)
        next_idx = seg.idx.add(1).min(n_seg.subtract(1).max(0))

        # Only evaluate optical bands required by context_indices
        ctx_bands = tuple(
            dict.fromkeys(b for idx in norm_ctx_indices for b in _INDEX_REQUIRED_BANDS[idx])
        ) or (target_bands[0],)

        prev_trend = _evaluate_segment_trend(
            ccdc=ccdc,
            seg_idx=prev_idx,
            t_start_1d=seg.t_start,
            t_end_1d=seg.t_end,
            bands=ctx_bands,
            profile=prof,
        )
        next_trend = _evaluate_segment_trend(
            ccdc=ccdc,
            seg_idx=next_idx,
            t_start_1d=seg.t_start,
            t_end_1d=seg.t_end,
            bands=ctx_bands,
            profile=prof,
        )

        out_layers.extend(
            [
                has_pre.toFloat().rename("has_pre_seg"),
                prev_trend["raw_dur"].multiply(has_pre).rename("pre_seg_dur"),
            ]
        )
        for idx_name in norm_ctx_indices:
            prev_s = _compute_trajectory_index(prev_trend["start_stack"], idx_name)
            prev_e = _compute_trajectory_index(prev_trend["end_stack"], idx_name)
            prev_rate = prev_e.subtract(prev_s).divide(prev_trend["safe_dur"])
            pre_break_mag = active_idx_start[idx_name].subtract(prev_e)
            out_layers.extend(
                [
                    prev_e.multiply(has_pre).rename(f"pre_{idx_name}_end"),
                    prev_rate.multiply(has_pre).rename(f"pre_{idx_name}_rate"),
                    pre_break_mag.multiply(has_pre).rename(f"pre_{idx_name}_break_mag"),
                ]
            )

        out_layers.extend(
            [
                has_post.toFloat().rename("has_post_seg"),
                next_trend["raw_dur"].multiply(has_post).rename("post_seg_dur"),
            ]
        )
        for idx_name in norm_ctx_indices:
            next_s = _compute_trajectory_index(next_trend["start_stack"], idx_name)
            next_e = _compute_trajectory_index(next_trend["end_stack"], idx_name)
            next_rate = next_e.subtract(next_s).divide(next_trend["safe_dur"])
            post_break_mag = next_s.subtract(active_idx_end[idx_name])
            out_layers.extend(
                [
                    next_s.multiply(has_post).rename(f"post_{idx_name}_start"),
                    next_rate.multiply(has_post).rename(f"post_{idx_name}_rate"),
                    post_break_mag.multiply(has_post).rename(f"post_{idx_name}_break_mag"),
                ]
            )

    return ee.Image.cat(out_layers).toFloat().updateMask(seg.gap.lte(prof.tol_years))


def get_multi_year_trajectories(
    ccdc: ee.Image,
    years: Sequence[int],
    season_fraction: float = 0.50,
    *,
    profile: CCDCProfile | None = None,
    **kwargs: Any,
) -> dict[int, ee.Image]:
    """Slice Mode B trajectory segment stacks across multiple target years.

    Pixels remaining on the same undisturbed segment across two target years
    receive bit-for-bit identical predictor stacks in both periods.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image.
    years : Sequence[int]
        Calendar years to slice (e.g. ``[2015, 2020, 2025]``).
    season_fraction : float, default 0.50
        Fractional-year offset added to each year (``[0.0, 1.0)``) when looking
        up the active segment ``s*(year + season_fraction)``.
    profile : CCDCProfile, optional
        Asset metadata profile forwarded to :func:`get_trajectory_features`.
    **kwargs : Any
        Additional keyword arguments forwarded to :func:`get_trajectory_features`.

    Returns
    -------
    dict[int, ee.Image]
        Mapping from calendar year to its segment-invariant trajectory stack.
    """
    if not (0.0 <= season_fraction < 1.0):
        raise ValueError(
            f"season_fraction must lie in [0.0, 1.0), got {season_fraction!r}."
        )
    return {
        int(yr): get_trajectory_features(
            ccdc,
            float(yr) + float(season_fraction),
            profile=profile,
            **kwargs,
        )
        for yr in years
    }


# ---------------------------------------------------------------------------
# Stability & breakpoint synchronization masks
# ---------------------------------------------------------------------------


def stable_in_period(
    ccdc: ee.Image,
    start_year: float,
    end_year: float,
    *,
    profile: CCDCProfile | None = None,
    apply_slope_filter: bool = True,
    drift_bands: Sequence[str] = ("NIR", "SWIR1"),
    max_drift: float = 0.12,
    midpoint_offset: float = 0.50,
) -> ee.Image:
    """Compute a binary stability mask for transferring samples across epochs.

    A pixel is marked stable (``1``) over ``[start_year, end_year]`` iff:
    1. **Zero confirmed breakpoints**: No segment break with ``changeProb == 1``
       occurs within ``[start_year, end_year]``.
    2. **Continuous single-segment coverage**: Both epoch midpoints
       (``floor(start_year) + midpoint_offset`` and
       ``floor(end_year) + midpoint_offset``) fall within ``profile.tol_years``
       and map to the exact same CCDC segment index.
    3. **Gradual drift bound** (when ``apply_slope_filter=True``): The
       cumulative linear reflectance drift ``|c1 / coef_scale| * (end_year - start_year)``
       does not exceed ``max_drift`` for every band in ``drift_bands``.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image containing ``tStart``, ``tEnd``, ``tBreak``,
        ``changeProb``, and coefficient arrays for ``drift_bands``.
    start_year : float
        Start of stability window (e.g. ``2015.0``).
    end_year : float
        End of stability window (e.g. ``2025.99``). Must be ``>= start_year``.
    profile : CCDCProfile, optional
        Asset metadata profile governing ``tol_years``, ``coef_scale``, and
        ``coef_case``. Defaults to :meth:`CCDCProfile.standard`.
    apply_slope_filter : bool, default True
        Whether to enforce the gradual linear drift threshold.
    drift_bands : Sequence[str], default ('NIR', 'SWIR1')
        Bands evaluated for gradual linear reflectance drift.
    max_drift : float, default 0.12
        Maximum allowable cumulative reflectance change (0..1 scale) across the
        period.
    midpoint_offset : float, default 0.50
        Fractional-year offset added to ``floor(start_year)`` and
        ``floor(end_year)`` for segment coverage checks.

    Returns
    -------
    ee.Image
        Unmasked single-band ``uint8`` (byte) image where ``1`` indicates a
        stable pixel and ``0`` indicates an unstable or unmodeled pixel.
    """
    if end_year < start_year:
        raise ValueError(
            f"end_year ({end_year}) must be >= start_year ({start_year})."
        )
    if max_drift < 0:
        raise ValueError(f"max_drift must be >= 0, got {max_drift!r}.")
    if not (0.0 <= midpoint_offset < 1.0):
        raise ValueError(
            f"midpoint_offset must lie in [0.0, 1.0), got {midpoint_offset!r}."
        )

    prof = profile if profile is not None else CCDCProfile.standard()

    # Condition 1: Zero confirmed breakpoints (changeProb == 1) in [start_year, end_year]
    t_break = ccdc.select("tBreak")
    change_prob = ccdc.select("changeProb")
    confirmed_break = t_break.multiply(change_prob.eq(1))
    breaks_in_window = confirmed_break.arrayMask(
        confirmed_break.gte(start_year).And(confirmed_break.lte(end_year))
    )
    no_break = breaks_in_window.arrayLength(0).eq(0)

    # Condition 2: Symmetric single-segment coverage within tol_years
    seg_start = nearest_segment(ccdc, math.floor(start_year) + midpoint_offset)
    seg_end = nearest_segment(ccdc, math.floor(end_year) + midpoint_offset)

    valid_coverage = (
        seg_start.gap.lte(prof.tol_years)
        .And(seg_end.gap.lte(prof.tol_years))
        .And(seg_start.idx.eq(seg_end.idx))
    )

    is_stable = no_break.And(valid_coverage)

    # Condition 3: Gradual linear drift constraint across drift_bands
    if apply_slope_filter and drift_bands:
        delta_years = float(end_year) - float(start_year)
        for band in drift_bands:
            coef_band = prof.coef_band_name(band)
            slope = (
                ccdc.select(coef_band)
                .arraySlice(0, seg_end.idx, seg_end.idx.add(1))
                .arrayProject([1])
                .arrayGet([1])
                .divide(prof.coef_scale)
                .abs()
            )
            is_stable = is_stable.And(slope.multiply(delta_years).lte(max_drift))

    return is_stable.unmask(0).toByte()


def extract_break_mask(
    ccdc: ee.Image,
    start_year: float,
    end_year: float,
    *,
    profile: CCDCProfile | None = None,
    apply_slope_filter: bool = False,
    drift_bands: Sequence[str] = ("NIR", "SWIR1"),
    max_drift: float = 0.12,
    midpoint_offset: float = 0.50,
) -> ee.Image:
    """Build a binary ``has_break`` mask synchronizing change and class transitions.

    Complements :func:`stable_in_period` and matches the ``has_break`` contract
    used by ``luma_ge`` post-classification HMM and Shimizu et al. (2023)
    transition rules:
    - ``has_break == 0``: pixel remained on the exact same undisturbed CCDC
      segment across ``[start_year, end_year]`` (class transitions can be locked).
    - ``has_break == 1``: a confirmed CCDC breakpoint, segment change, unmodeled
      gap, or (when ``apply_slope_filter=True``) large gradual drift occurred.

    Parameters
    ----------
    ccdc : ee.Image
        CCDC array image.
    start_year : float
        Earlier epoch boundary (e.g. ``2020.0``).
    end_year : float
        Later epoch boundary (e.g. ``2025.99``). Must be ``>= start_year``.
    profile : CCDCProfile, optional
        Asset metadata profile. Defaults to :meth:`CCDCProfile.standard`.
    apply_slope_filter : bool, default False
        If ``True``, also flags gradual linear drift ``> max_drift`` as
        ``has_break = 1``. Defaults to ``False`` so ``has_break`` reflects
        structural segment breaks.
    drift_bands : Sequence[str], default ('NIR', 'SWIR1')
        Bands checked when ``apply_slope_filter=True``.
    max_drift : float, default 0.12
        Maximum cumulative drift threshold when ``apply_slope_filter=True``.
    midpoint_offset : float, default 0.50
        Fractional-year offset used for epoch segment lookup.

    Returns
    -------
    ee.Image
        Unmasked single-band ``uint8`` image named ``'has_break'`` (``1`` = break,
        ``0`` = undisturbed segment).
    """
    stable = stable_in_period(
        ccdc,
        start_year=start_year,
        end_year=end_year,
        profile=profile,
        apply_slope_filter=apply_slope_filter,
        drift_bands=drift_bands,
        max_drift=max_drift,
        midpoint_offset=midpoint_offset,
    )
    return stable.eq(0).unmask(1).toByte().rename("has_break")
