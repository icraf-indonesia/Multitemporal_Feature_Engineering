"""Unit tests for ``ccdc_segment.inputs`` backed by ``luma_ge``."""

from __future__ import annotations

import pytest
from conftest import FakeEE

from ccdc_segment.inputs import (
    LandsatOptions,
    Sentinel2Options,
    composite,
    get_optical_collection,
    landsat,
    s2,
)


def test_landsat_delegates_to_luma_ge_merges_sensors_and_avoids_250_limit(fake_ee: FakeEE) -> None:
    roi = fake_ee.Geometry.Rectangle([125.0, -9.0, 126.0, -8.5])
    landsat.get_collection(roi, "2000-01-01", "2025-12-31")

    col_ids = [
        args[0]
        for name, args, _ in fake_ee.calls
        if name == "ee.ImageCollection" and args and isinstance(args[0], str)
    ]
    assert col_ids == [
        "LANDSAT/LT05/C02/T1_L2",
        "LANDSAT/LE07/C02/T1_L2",
        "LANDSAT/LC08/C02/T1_L2",
        "LANDSAT/LC09/C02/T1_L2",
    ]

    # Never truncates multi-year CCDC archives with luma_ge's 250-scene cap
    assert not any(name == "limit" for name, _, _ in fake_ee.calls)

    # Exercises luma_ge.mask_landsat_sr (bits 2, 3, 4 + confidence rightShift) + CCDC bits (0, 1, 5)
    bit_args = [args[0] for name, args, _ in fake_ee.calls if name == "bitwiseAnd"]
    for bit in (1, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5):
        assert bit in bit_args
    assert any(name == "rightShift" and args == (8,) for name, args, _ in fake_ee.calls)

    # Roy et al. (2016) RMA harmonization runs on L5 & L7 (2 sensors)
    roy_slope_calls = [
        args[0]
        for name, args, _ in fake_ee.calls
        if name == "ee.Image.constant" and args and args[0] == [0.9785, 0.9542, 0.9825, 1.0073, 1.0171, 0.9949]
    ]
    assert len(roy_slope_calls) == 2

    # Collection 2 scaling (0.0000275) + CCDC 10000 rescale + system:time_start preserved
    mult_args = [args[0] for name, args, _ in fake_ee.calls if name == "multiply"]
    assert 0.0000275 in mult_args
    assert 10000.0 in mult_args
    assert any(
        name == "copyProperties" and len(args) >= 2 and args[1] == ["system:time_start"]
        for name, args, _ in fake_ee.calls
    )


def test_landsat_supports_luma_brdf_scsc_and_sensor_subsets(fake_ee: FakeEE) -> None:
    roi = fake_ee.Geometry.Rectangle([125.0, -9.0, 126.0, -8.5])
    landsat.get_collection(
        roi,
        "2020-01-01",
        "2025-12-31",
        sensors=("L8_SR", "L9"),
        cloud_cover=80.0,
        apply_brdf=True,
        apply_topo_correction=True,
        reflectance_scale=1.0,
    )

    col_ids = [
        args[0]
        for name, args, _ in fake_ee.calls
        if name == "ee.ImageCollection" and args and isinstance(args[0], str)
    ]
    assert col_ids == ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]

    # Scene-level cloud filter applied when explicitly requested
    assert any(
        name == "ee.Filter.lt" and args == ("CLOUD_COVER_LAND", 80.0)
        for name, args, _ in fake_ee.calls
    )
    # BRDF_Correction invoked (pixelLonLat) & Topographic_Correction invoked (Terrain.slope + linearRegression)
    assert any(name == "ee.Image.pixelLonLat" for name, _, _ in fake_ee.calls)
    assert any(name == "ee.Terrain.slope" for name, _, _ in fake_ee.calls)
    assert any(name == "ee.Reducer.linearRegression" for name, _, _ in fake_ee.calls)

    # L8/L9 should NOT receive TM/ETM+ Roy 2016 RMA harmonization
    assert not any(
        name == "ee.Image.constant" and args and args[0] == [0.9785, 0.9542, 0.9825, 1.0073, 1.0171, 0.9949]
        for name, args, _ in fake_ee.calls
    )

    with pytest.raises(ValueError, match="Unsupported Landsat sensor"):
        LandsatOptions(sensors=("L1",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cloud_cover"):
        LandsatOptions(cloud_cover=150.0)


def test_s2_delegates_to_luma_ge_and_skips_unity_multiply(fake_ee: FakeEE) -> None:
    roi = fake_ee.Geometry.Rectangle([125.0, -9.0, 126.0, -8.5])
    s2.get_collection(roi, "2020-01-01", "2025-12-31", reflectance_scale=10000.0)

    assert not any(name == "limit" for name, _, _ in fake_ee.calls)
    assert any(
        name == "linkCollection" and args[1] == ["cs_cdf"]
        for name, args, _ in fake_ee.calls
    )
    # luma_ge.rename_s2_bands selects 10 S2 bands, then s2.get_collection selects 6 canonical uppercase bands
    assert any(
        name == "select"
        and len(args) == 2
        and args[0] == ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
        for name, args, _ in fake_ee.calls
    )
    assert any(
        name == "select"
        and args == (["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"],)
        for name, args, _ in fake_ee.calls
    )
    assert not any(name == "multiply" for name, _, _ in fake_ee.calls)


def test_s2_supports_brdf_scsc_direct_scale_and_cloud_filter(fake_ee: FakeEE) -> None:
    roi = fake_ee.Geometry.Rectangle([125.0, -9.0, 126.0, -8.5])
    s2.get_collection(
        roi,
        "2024-01-01",
        "2025-12-31",
        reflectance_scale=1.0,
        clear_threshold=0.55,
        cloud_cover=70.0,
        apply_brdf=True,
        apply_topo_correction=True,
    )

    assert any(
        name == "ee.Filter.lt" and args == ("CLOUDY_PIXEL_PERCENTAGE", 70.0)
        for name, args, _ in fake_ee.calls
    )
    assert any(
        name == "multiply" and args == (pytest.approx(1e-4),)
        for name, args, _ in fake_ee.calls
    )
    assert any(name == "gte" and args == (0.55,) for name, args, _ in fake_ee.calls)
    assert any(name == "ee.Image.pixelLonLat" for name, _, _ in fake_ee.calls)
    assert any(name == "ee.Terrain.slope" for name, _, _ in fake_ee.calls)

    with pytest.raises(ValueError, match="clear_threshold"):
        Sentinel2Options(clear_threshold=1.5)


def test_get_optical_collection_dispatcher(fake_ee: FakeEE) -> None:
    roi = fake_ee.Geometry.Rectangle([0, 0, 1, 1])
    get_optical_collection("s2", roi, "2024-01-01", "2025-01-01")
    get_optical_collection("landsat", roi, "2024-01-01", "2025-01-01", sensors=("L9",))

    with pytest.raises(ValueError, match="Unsupported optical sensor"):
        get_optical_collection("modis", roi, "2024-01-01", "2025-01-01")  # type: ignore[arg-type]


def test_to_monthly_median_uses_single_pass_join_and_stamps_15th(fake_ee: FakeEE) -> None:
    col = fake_ee.ImageCollection("DUMMY")
    composite.to_monthly_median(col, "2024-01-01", "2024-12-31")

    assert any(
        name == "ee.Join.saveAll" and args == ("month_images",)
        for name, args, _ in fake_ee.calls
    )
    assert any(
        name == "ee.Filter.equals" and kwargs == {"leftField": "ym", "rightField": "ym"}
        for name, _, kwargs in fake_ee.calls
    )
    assert any(name == "ee.Join.apply" for name, _, _ in fake_ee.calls)
    assert any(name == "advance" and args == (15, "day") for name, args, _ in fake_ee.calls)
    # Never nests collection.filterDate() inside ee.List.sequence().map()
    assert not any(name == "filterDate" for name, _, _ in fake_ee.calls)


def test_seasonal_composite_handles_december_end_month_and_wrap_around(fake_ee: FakeEE) -> None:
    col = fake_ee.ImageCollection("DUMMY")

    # End month == 12 must NOT call ee.Date.fromYMD(2025, 13, 1); FakeDate raises on month 13
    composite.seasonal_composite(col, 2025, 10, 12, reducer="median")
    assert any(
        name == "ee.Date.fromYMD" and args == (2025, 12, 1)
        for name, args, _ in fake_ee.calls
    )
    assert any(name == "advance" and args == (1, "month") for name, args, _ in fake_ee.calls)

    # Wrap-around season (Dec -> Apr) spans year-1 to year + calendarRange filter
    fake_ee.calls.clear()
    composite.seasonal_composite(col, 2025, 12, 4, reducer=25)
    assert any(
        name == "ee.Date.fromYMD" and args == (2024, 12, 1)
        for name, args, _ in fake_ee.calls
    )
    assert any(
        name == "ee.Filter.calendarRange" and args == (12, 4, "month")
        for name, args, _ in fake_ee.calls
    )
    assert any(
        name == "ee.Reducer.percentile" and args == ([25],)
        for name, args, _ in fake_ee.calls
    )

    with pytest.raises(ValueError, match="start_month"):
        composite.seasonal_composite(col, 2025, 0, 5)
    with pytest.raises(TypeError, match="not bool"):
        composite.seasonal_composite(col, 2025, 6, 10, reducer=True)  # type: ignore[arg-type]
