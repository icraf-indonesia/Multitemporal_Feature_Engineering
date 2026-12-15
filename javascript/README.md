# JavaScript Earth Engine API

This directory contains the repository's Google Earth Engine (GEE) JavaScript
modules for preparing optical and radar imagery, creating composites, running
CCDC, and building classification features. The modules are designed for the
Earth Engine Code Editor and its `require()` module system; they are not a
Node.js package.

## Modules

```text
javascript/
  config.js                 Project settings, class schema, CCDC assets, exports
  features.js               Spectral indices, texture, SAR, and terrain features
  inputs/
    landsat.js              Landsat 5/7/8/9 Collection 2 Level-2 preparation
    s2.js                   Sentinel-2 Harmonized and Cloud Score+ preparation
    composite.js            Monthly and seasonal optical composites
  ccdc/
    core.js                 Sensor-independent CCDC operations
    ccdc_landsat.js         Landsat compatibility facade
    ccdc_sentinel2.js       Sentinel-2 compatibility facade
```

## Requirements and setup

- An Earth Engine account and access to the public datasets used by the
  requested modules.
- Publish or sync this directory as a GEE module repository, then load modules
  with `require()`. For example, if it is published as `Luma`:

  ```javascript
  var cfg = require('users/your-user/Luma:config');
  var s2 = require('users/your-user/Luma:inputs/s2');
  var core = require('users/your-user/Luma:ccdc/core');
  ```

- `features.js` also imports
  `users/dmlmont/spectral:spectral` to compute spectral indices. Make that
  module available in Earth Engine when using `features.js`.
- `composite.js` and both CCDC compatibility facades import modules from
  `users/rg2icraf/Luma`. If the library is published under a different account
  or module name, update those internal `require()` paths to match.

The defaults in `config.js` include example project settings and asset IDs.
Review and replace them for your project before using the configuration helpers
or loading the listed CCDC tiles.

## Data conventions

The Landsat and Sentinel-2 input modules return collections with the common
lowercase bands `blue`, `green`, `red`, `nir`, `swir1`, and `swir2`, and preserve
`system:time_start`.

Both input modules default to a reflectance scale of `10000`, which is the
expected scale for the default CCDC LASSO `lambda` of `20`. Pass
`reflectanceScale: 1` for reflectance in approximately the `0..1` range; when
doing so, also adjust CCDC `lambda` (for example, `0.002`) to account for the
scale change. Synthetic reflectance stacks are returned on the `0..1` scale.

Dates passed to collection and composite functions use `YYYY-MM-DD`. GEE
`filterDate` treats the end date as exclusive. CCDC dates default to fractional
years, such as `2025.65` for a dry-season date.

## CCDC workflow example

```javascript
var cfg = require('users/your-user/Luma:config');
var s2 = require('users/your-user/Luma:inputs/s2');
var core = require('users/your-user/Luma:ccdc/core');

var aoi = ee.FeatureCollection(cfg.AOI_ASSET).geometry();
var collection = s2.getCollection(
  aoi,
  '2020-01-01',
  '2025-12-31',
  {
    clearThreshold: 0.60,
    qaBand: 'cs_cdf',
    reflectanceScale: 10000
  }
);

var ccdc = core.runCCDC(collection, {
  breakpointBands: ['green', 'red', 'nir', 'swir1'],
  minObservations: 6,
  lambda: 20
});

var dry2025 = core.getSyntheticStack(ccdc, 2025.65, {
  bands: ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'],
  coefScale: 10000,
  tolYears: 1.0
});

Map.centerObject(aoi, 10);
Map.addLayer(dry2025, { bands: ['red', 'green', 'blue'], min: 0, max: 0.3 });
```

`core.getSyntheticStack()` includes `gap_years` and `synth_valid` diagnostic
bands by default. See `ccdc/core.js` for options to control bands, coefficient
scale, allowable temporal gap, reflectance bounds, and hole filling.

## Other workflows

### Direct composites

Use the composite module when a CCDC model is not needed:

```javascript
var s2 = require('users/your-user/Luma:inputs/s2');
var composite = require('users/your-user/Luma:inputs/composite');

var collection = s2.getCollection(aoi, '2024-01-01', '2025-12-31', {
  reflectanceScale: 1
});

var monthly = composite.toMonthlyMedian(
  collection,
  '2024-01-01',
  '2025-12-31'
);
var dry2025 = composite.seasonalComposite(
  collection,
  2025,
  5,
  11,
  'median'
);
```

`seasonalComposite()` also supports a sensor-first form for fetching data and
building a wet or dry season composite in one call; see its source for options.

### Feature engineering

`features.js` exports helpers for seasonal spectral indices and wet-minus-dry
phenological deltas, GLCM texture, Sentinel-1 preprocessing and seasonal
backscatter, ALOS/PALSAR backscatter, ScanSAR features, topography, and loading
CCDC tile mosaics. For example:

```javascript
var features = require('users/your-user/Luma:features');

var indices = features.computeSeasonalIndices(
  dry2025,
  'S2',
  ['NDVI', 'MNDWI', 'NDBI'],
  'dry'
);
var texture = features.getGlcmTexture(dry2025.select('nir'));
var terrain = features.getTopography(aoi);
```

### Configuration and exports

`config.js` centralizes the AOI asset, CRS, sensor scales, seasonal fractions,
class schema and palette, smoothing weights, and example CCDC tile IDs. It also
provides `getAOI()`, `loadCCDCTiles()`, `toAsset()`, and `toDrive()` helpers.
Customize project-specific values before relying on these defaults.

### Compatibility facades

`ccdc/ccdc_landsat.js` and `ccdc/ccdc_sentinel2.js` expose sensor-specific
wrappers around the input, composite, and core CCDC modules. Use them to
maintain compatibility with existing scripts; new workflows can generally
compose the stage modules directly.

For the Python API and cross-runtime methodology, see the repository's
[main README](../README.md), [Python API Guide](../docs/PYTHON_API_GUIDE.md),
and [CCDC Temporal Segmentation guide](../docs/CCDC_TEMPORAL_SEGMENTATION.md).
