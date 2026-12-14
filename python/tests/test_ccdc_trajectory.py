"""Unit tests for Mode B CCDC trajectory segment features (``ccdc.trajectory``)."""

from __future__ import annotations

import pytest
from conftest import FakeEE

from ccdc_segment.ccdc import (
    CCDCModel,
    CCDCProfile,
    extract_break_mask,
    get_multi_year_trajectories,
    get_trajectory_features,
)


def test_get_trajectory_features_full_mode_b_bands_and_legacy_compat(fake_ee: FakeEE) -> None:
    ccdc_img = fake_ee.Image("CCDC_S2_LEGACY")
    res = get_trajectory_features(
        ccdc_img,
        2020.50,
        profile=CCDCProfile.s2_legacy(),
        include_context=True,
        include_csnr=False,
    )
    assert res.kind == "updateMask"

    selected = [args[0] for name, args, _ in fake_ee.calls if name == "select"]
    # Reads lowercase blue_coefs from JS S2 tiles and does NOT require *_rmse by default
    assert "blue_coefs" in selected
    assert not any(isinstance(b, str) and b.endswith("_rmse") for b in selected)

    renames = [args[0] for name, args, _ in fake_ee.calls if name == "rename"]
    # 1. Optical de-seasonalized bounds & rates (uppercase BLUE..SWIR2)
    for suffix in ("start", "end", "mid", "mag", "rate"):
        assert f"BLUE_{suffix}" in renames
        assert f"SWIR1_{suffix}" in renames

    # 2. Spectral index trajectory metrics
    for idx in ("NBR", "NDVI", "NDMI", "MNDWI", "EVI"):
        for suffix in ("start", "end", "mag", "rate", "rel_change"):
            assert f"{idx}_{suffix}" in renames

    # 3. Timing & archive disturbance count
    assert "seg_dur" in renames
    assert "num_breaks" in renames

    # 4. Multi-order harmonics (s2_legacy harm_case='lower' -> nir_amp1..3, nir_amp_total)
    for k in (1, 2, 3):
        assert f"nir_amp{k}" in renames
        assert f"nir_phase{k}" in renames
    assert "nir_amp_total" in renames

    # 5. Pre/post-segment contextual topology (zero-filled)
    for expected_ctx in (
        "has_pre_seg",
        "pre_seg_dur",
        "pre_NBR_end",
        "pre_NBR_rate",
        "pre_NBR_break_mag",
        "has_post_seg",
        "post_seg_dur",
        "post_NDVI_start",
        "post_NDVI_rate",
        "post_NDVI_break_mag",
    ):
        assert expected_ctx in renames


def test_get_trajectory_features_supports_csnr_and_compact_no_context(fake_ee: FakeEE) -> None:
    ccdc_img = fake_ee.Image("CCDC_GLOBAL")
    get_trajectory_features(
        ccdc_img,
        2022.50,
        profile=CCDCProfile.google_global(),
        indices=("NBR",),
        harmonic_orders=(1, 2),
        include_context=False,
        include_csnr=True,
    )

    selected = [args[0] for name, args, _ in fake_ee.calls if name == "select"]
    assert "NIR_rmse" in selected
    assert "SWIR1_rmse" in selected

    renames = [args[0] for name, args, _ in fake_ee.calls if name == "rename"]
    assert "NIR_rmse" in renames
    assert "NIR_csnr" in renames
    assert "NIR_amp1" in renames
    assert "NIR_amp2" in renames
    assert "NIR_amp3" not in renames
    assert "has_pre_seg" not in renames
    assert "has_post_seg" not in renames


def test_trajectory_validation_errors(fake_ee: FakeEE) -> None:
    ccdc_img = fake_ee.Image("CCDC")

    with pytest.raises(ValueError, match="Unsupported index"):
        get_trajectory_features(ccdc_img, 2020.5, indices=("SAVI",))

    # EVI requires BLUE, RED, NIR
    with pytest.raises(ValueError, match="requires optical band"):
        get_trajectory_features(ccdc_img, 2020.5, bands=("NIR", "RED"), indices=("EVI",))

    with pytest.raises(ValueError, match="season_fraction"):
        get_multi_year_trajectories(ccdc_img, [2020, 2025], season_fraction=1.0)


def test_extract_break_mask_and_ccdc_model_trajectory_methods(fake_ee: FakeEE) -> None:
    ccdc_img = fake_ee.Image("CCDC")
    model = CCDCModel(image=ccdc_img, profile=CCDCProfile.standard())

    series = model.trajectory_series([2015, 2020, 2025], include_context=False)
    assert list(series.keys()) == [2015, 2020, 2025]

    brk = model.break_mask(2015.0, 2025.99)
    assert brk.kind == "rename"
    assert brk.args == ("has_break",)

    direct_brk = extract_break_mask(ccdc_img, 2020.0, 2025.99, apply_slope_filter=True)
    assert direct_brk.args == ("has_break",)
