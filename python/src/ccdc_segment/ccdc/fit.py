"""CCDC model fitting, tiled mosaic loading, and export band preparation."""

from __future__ import annotations

from collections.abc import Sequence

import ee

from ccdc_segment.ccdc.specs import CCDCParams
from ccdc_segment.constants import CCDC_CORE_EXPORT_BANDS


#core function to fit ccdc model
def run_ccdc(collection: ee.ImageCollection, params: CCDCParams | None = None,
) -> ee.Image:
    """Execute GEE Continuous Change Detection and Classification (CCDC).

    Parameters
    ----------
    collection : ee.ImageCollection
        Harmonized optical time-series collection (scaled to ``0..10000`` for
        standard ``lambda_=20`` regularization).
    params : CCDCParams, optional
        CCDC hyperparameter configuration. Defaults to :class:`CCDCParams`
        (five breakpoint bands, ``date_format=1``, ``min_observations=6``,
        ``chi_square_probability=0.99``, ``lambda_=20``).

    Returns
    -------
    ee.Image
        Multi-band array image containing segment timing (``tStart``, ``tEnd``,
        ``tBreak``, ``changeProb``) and harmonic regression coefficients
        (``*_coefs``).
    """
    cfg = params if params is not None else CCDCParams()
    return ee.Algorithms.TemporalSegmentation.Ccdc(**cfg.to_ee_params(collection))

#load ccdc mosaic image from ee assets
def load_ccdc_mosaic(
    source: str | Sequence[str] | ee.ImageCollection,
    aoi: ee.Geometry | None = None,
    *,
    is_collection: bool = False,
) -> ee.Image:
    """Load and mosaic one or more pre-exported CCDC GEE assets.

    Parameters
    ----------
    source : str, Sequence[str], or ee.ImageCollection
        One of:
        - An ``ee.ImageCollection`` of CCDC tiles (e.g. ``GOOGLE/GLOBAL_CCDC/V1``),
        - A sequence of GEE ``ee.Image`` asset IDs to mosaic,
        - A single GEE ``ee.Image`` asset ID (or ``ImageCollection`` ID when
          ``is_collection=True``).
    aoi : ee.Geometry, optional
        If provided, filters ``ImageCollection`` sources by bounds before
        mosaicking and clips the final mosaic to ``aoi``.
    is_collection : bool, default False
        When ``source`` is a single string asset ID, set ``True`` to load it
        as ``ee.ImageCollection(source)`` (e.g. ``'GOOGLE/GLOBAL_CCDC/V1'``)
        instead of ``ee.Image(source)``.

    Returns
    -------
    ee.Image
        Seamless CCDC array image mosaic, optionally clipped to ``aoi``.
    """
    if isinstance(source, str):
        if is_collection:
            col = ee.ImageCollection(source)
            if aoi is not None:
                col = col.filterBounds(aoi)
            mosaic = col.mosaic()
        else:
            mosaic = ee.Image(source)
    elif isinstance(source, ee.ImageCollection):
        col = source.filterBounds(aoi) if aoi is not None else source
        mosaic = col.mosaic()
    elif isinstance(source, Sequence):
        if not source:
            raise ValueError("source must contain at least one CCDC tile asset ID.")
        images = [ee.Image(tile_id) if isinstance(tile_id, str) else tile_id for tile_id in source]
        mosaic = ee.ImageCollection(images).mosaic()
    else:
        raise TypeError(
            "source must be a GEE asset ID string, a sequence of tile IDs, "
            f"or an ee.ImageCollection; got {type(source).__name__}."
        )

    return mosaic.clip(aoi) if aoi is not None else mosaic


def prepare_ccdc_for_export(
    ccdc_image: ee.Image,
    *,
    bands: Sequence[str] | None = None,
    include_rmse: bool = False,
    include_magnitude: bool = False,
    include_num_obs: bool = False,
) -> ee.Image:
    """Trim a raw CCDC output image to the bands required downstream.

    By default retains ``tStart``, ``tEnd``, ``tBreak``, ``changeProb``, and
    ``.*_coefs`` to minimize asset storage. Set ``include_rmse=True`` when
    downstream Mode B trajectory stacks require ``<BAND>_rmse`` and Change
    Signal-to-Noise Ratio (``CSNR``).

    Parameters
    ----------
    ccdc_image : ee.Image
        Raw output image from :func:`run_ccdc`.
    bands : Sequence[str], optional
        Explicit band names or GEE regex selectors to retain. Overrides
        ``include_rmse``, ``include_magnitude``, and ``include_num_obs`` when provided.
    include_rmse : bool, default False
        Also retain ``.*_rmse`` array bands (needed for Mode B CSNR features).
    include_magnitude : bool, default False
        Also retain ``.*_magnitude`` breakpoint jump bands.
    include_num_obs : bool, default False
        Also retain ``numObs`` per-segment observation counts.

    Returns
    -------
    ee.Image
        Band-trimmed CCDC array image ready for asset export with
        ``pyramidingPolicy={'.default': 'sample'}``.
    """
    if bands is not None:
        band_list = list(bands)
    else:
        band_list = list(CCDC_CORE_EXPORT_BANDS)
        if include_num_obs:
            band_list.append("numObs")
        if include_rmse:
            band_list.append(".*_rmse")
        if include_magnitude:
            band_list.append(".*_magnitude")

    if not band_list:
        raise ValueError("bands must contain at least one band name or regex selector.")
    return ccdc_image.select(band_list)
