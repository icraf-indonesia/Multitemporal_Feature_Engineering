"""Stage 1 optical ingestion and temporal compositing subpackage."""

from __future__ import annotations

from typing import Any, Literal

import ee

from ccdc_segment.inputs import composite, landsat_retrieval, s2_retrieval
from ccdc_segment.inputs.composite import seasonal_composite, to_monthly_median
from ccdc_segment.inputs.landsat_retrieval import LandsatOptions
from ccdc_segment.inputs.s2_retrieval import Sentinel2Options

landsat = landsat_retrieval
s2 = s2_retrieval

OpticalSensor = Literal["landsat", "sentinel2", "s2"]


def get_optical_collection(
    sensor: OpticalSensor,
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
    **kwargs: Any,
) -> ee.ImageCollection:
    """Dispatch to the appropriate sensor harmonization module.

    Parameters
    ----------
    sensor : {'landsat', 'sentinel2', 's2'}
        Optical sensor family to ingest.
    roi : ee.Geometry
        Study-area geometry.
    start_date : str
        Inclusive start date (``YYYY-MM-DD``).
    end_date : str
        Exclusive end date (``YYYY-MM-DD``).
    **kwargs : Any
        Sensor-specific keyword arguments forwarded to
        :func:`landsat_retrieval.get_collection` or
        :func:`s2_retrieval.get_collection`.

    Returns
    -------
    ee.ImageCollection
        Harmonized six-band optical collection.
    """
    normalized = sensor.strip().lower()
    if normalized == "landsat":
        return landsat_retrieval.get_collection(roi, start_date, end_date, **kwargs)
    if normalized in ("sentinel2", "s2"):
        return s2_retrieval.get_collection(roi, start_date, end_date, **kwargs)
    raise ValueError(
        f"Unsupported optical sensor {sensor!r}; expected 'landsat', 'sentinel2', or 's2'."
    )


__all__ = [
    "LandsatOptions",
    "Sentinel2Options",
    "composite",
    "get_optical_collection",
    "landsat",
    "landsat_retrieval",
    "s2",
    "s2_retrieval",
    "seasonal_composite",
    "to_monthly_median",
]
