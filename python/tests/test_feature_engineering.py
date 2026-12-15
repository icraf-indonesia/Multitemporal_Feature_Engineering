"""Unit tests for ``ccdc_segment.feature_engineering`` (offline, ``FakeEE``)."""

from __future__ import annotations

from typing import Any

import pytest

from ccdc_segment import feature_engineering as fe_mod
from ccdc_segment.ccdc import CCDCModel, CCDCProfile
from ccdc_segment.config import SeasonFractions
from ccdc_segment.constants import OPTICAL_BANDS
from ccdc_segment.feature_engineering import FeatureStackBundle, build_feature_stacks
from conftest import FakeEE


@pytest.fixture
def luma_calls(fake_ee: FakeEE, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the ``luma_ge`` entry points with recorders."""
    record: dict[str, Any] = {"predictors": [], "indices": []}

    def _fake_predictors(**kwargs: Any) -> dict[str, Any]:
        record["predictors"].append(kwargs)
        labels = kwargs["period_order"]
        return {
            "common_feature_bands": [*OPTICAL_BANDS, "elevation", "slope", "VV"],
            "predictor_stacks": {lb: fake_ee.Image(f"luma_{lb}") for lb in labels},
        }

    def _fake_indices(image: Any, **kwargs: Any) -> Any:
        record["indices"].append(kwargs)
        return fake_ee.Image("indices")

    monkeypatch.setattr(fe_mod, "compute_multitemporal_predictors", _fake_predictors)
    monkeypatch.setattr(fe_mod, "compute_single_image_indices", _fake_indices)
    return record


def _model(fake_ee: FakeEE) -> CCDCModel:
    return CCDCModel(image=fake_ee.Image("CCDC"), profile=CCDCProfile.standard())


def test_trajectory_mode_merges_sar_and_terrain_from_luma(
    fake_ee: FakeEE, luma_calls: dict[str, Any]
) -> None:
    bundle = build_feature_stacks(
        _model(fake_ee),
        fake_ee.Image("aoi"),
        SeasonFractions(),
        years=(2015, 2020, 2025),
        include_s1=True,
    )

    assert isinstance(bundle, FeatureStackBundle)
    assert bundle.segmentation_mode == "trajectory"
    assert set(bundle.feature_stacks) == {"2015", "2020", "2025"}
    assert set(bundle.optical_composites) == {"2015", "2020", "2025"}
    # Baseline defaults to the last year; only earlier years get stability masks
    assert set(bundle.stability_masks) == {"2015", "2020"}
    assert set(bundle.break_masks) == {"2015_2020", "2020_2025"}
    # Snapshot-only luma index computation is not used in trajectory mode
    assert luma_calls["indices"] == []

    cfg = luma_calls["predictors"][0]["predictor_config"]
    assert cfg["sentinel1"] is True
    assert cfg["palsar"] is False
    assert cfg["terrain"] is True and cfg["landform"] is True
    assert luma_calls["predictors"][0]["collections_by_period"]["2020"]["start_date"] == "2020-01-01"
    assert luma_calls["predictors"][0]["period_order"] == ["2015", "2020", "2025"]

    selected = [args[0] for name, args, _ in fake_ee.calls if name == "select" and args]
    merged = [s for s in selected if isinstance(s, list) and "VV" in s]
    assert merged, "non-optical luma bands (VV) must be merged into the stack"


def test_no_terrain_and_no_sar_skips_luma_call(
    fake_ee: FakeEE, luma_calls: dict[str, Any]
) -> None:
    bundle = build_feature_stacks(
        _model(fake_ee),
        fake_ee.Image("aoi"),
        SeasonFractions(),
        years=(2020, 2025),
        include_terrain=False,
    )
    assert luma_calls["predictors"] == []
    assert bundle.luma_metadata == {}
    assert set(bundle.feature_stacks) == {"2020", "2025"}


def test_snapshot_mode_builds_seasonal_deltas_and_wet_bands(
    fake_ee: FakeEE, luma_calls: dict[str, Any]
) -> None:
    bundle = build_feature_stacks(
        _model(fake_ee),
        fake_ee.Image("aoi"),
        SeasonFractions(),
        years=(2020, 2025),
        segmentation_mode="snapshot",
        spectral_indices=("NDVI", "NBR"),
        include_terrain=False,
    )
    assert bundle.segmentation_mode == "snapshot"
    assert len(luma_calls["indices"]) == 4  # dry + wet for each of 2 years
    assert luma_calls["indices"][0]["index_list"] == ["NDVI", "NBR"]

    renames = [args[0] for name, args, _ in fake_ee.calls if name == "rename"]
    assert "NDVI_delta" in renames
    assert "NBR_delta" in renames


def test_distance_only_triggers_luma_call_and_forwards_options(
    fake_ee: FakeEE, luma_calls: dict[str, Any]
) -> None:
    build_feature_stacks(
        _model(fake_ee),
        fake_ee.Image("aoi"),
        SeasonFractions(),
        years=(2020, 2025),
        include_terrain=False,
        distance=("dist_roads", "dist_coast"),
        distance_options={"max_dist": 20000},
    )
    assert len(luma_calls["predictors"]) == 1
    cfg = luma_calls["predictors"][0]["predictor_config"]
    assert cfg["terrain"] is False
    assert cfg["distance"] == ["dist_roads", "dist_coast"]
    assert cfg["distance_options"] == {"max_dist": 20000}


def test_baseline_year_controls_stability_masks(
    fake_ee: FakeEE, luma_calls: dict[str, Any]
) -> None:
    bundle = build_feature_stacks(
        _model(fake_ee),
        fake_ee.Image("aoi"),
        SeasonFractions(),
        years=(2015, 2020, 2025),
        baseline_year=2020,
        include_terrain=False,
    )
    assert set(bundle.stability_masks) == {"2015"}


def test_invalid_inputs_raise(fake_ee: FakeEE, luma_calls: dict[str, Any]) -> None:
    aoi = fake_ee.Image("aoi")
    with pytest.raises(ValueError, match="segmentation_mode"):
        build_feature_stacks(
            _model(fake_ee), aoi, SeasonFractions(), years=(2020, 2025), segmentation_mode="bad"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="at least 2"):
        build_feature_stacks(_model(fake_ee), aoi, SeasonFractions(), years=(2020,))
