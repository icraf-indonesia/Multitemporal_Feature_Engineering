/**
 * Module: Landsat CCDC Pipeline 
 * =========================================================================
 * Provides backward compatibility for all existing scripts requiring:
 *   require('users/rg2icraf/Luma:ccdc_landsat')
 *   or define the script paths accordingly
 *
 * Internally delegates to the stage-based architecture:
 *   - src/inputs/landsat.js
 *   - src/inputs/composite.js
 *   - src/ccdc/core.js
 * =========================================================================
 */

//define the paths according to GEE code structure
var inputsLandsat = require('users/rg2icraf/Luma:inputs/landsat');
var composite     = require('users/rg2icraf/Luma:inputs/composite');
var core          = require('users/rg2icraf/Luma:ccdc/core');

// 1. Data Ingestion
exports.getLandsatTimeSeries = function(roi, startDate, endDate, options) {
  return inputsLandsat.getCollection(roi, startDate, endDate, options);
};

// 2. Compositing
exports.toMonthlyMedian = function(col, startDate, endDate) {
  return composite.toMonthlyMedian(col, startDate, endDate);
};

// 3. Execution
exports.runLandsatCCDC = function(lsCollection, options) {
  var opts = {};
  if (options) {
    Object.keys(options).forEach(function(k) { opts[k] = options[k]; });
  }
  opts.breakpointBands = opts.breakpointBands || ['green', 'red', 'nir', 'swir1', 'swir2'];

  // Default TMask bands ['green', 'swir1'] only if caller didn't specify tmaskBands
  // AND both bands exist in breakpointBands (GEE Ccdc requires tmaskBands ⊆ breakpointBands)
  if (opts.tmaskBands === undefined) {
    var bp = opts.breakpointBands;
    if (bp.indexOf('green') !== -1 && bp.indexOf('swir1') !== -1) {
      opts.tmaskBands = ['green', 'swir1'];
    }
  }
  return core.runCCDC(lsCollection, opts);
};

// 4. Nearest Segment Lookup
exports.nearestSegment = function(ccdc, t, dateFormat) {
  return core.nearestSegment(ccdc, t, dateFormat);
};

// 5. Hole Filling
exports.fillIsolated = function(img, minNeighbors) {
  return core.fillIsolated(img, minNeighbors);
};

// 6. Synthetic Reflectance Stack
exports.getSyntheticLandsatStack = function(ccdc, t, addIndices, tolYears, coefScale) {
  addIndices = addIndices !== undefined ? addIndices : true;
  tolYears  = tolYears !== undefined ? tolYears : 1.0;
  coefScale = coefScale !== undefined ? coefScale : 10000;

  var stack = core.getSyntheticStack(ccdc, t, {
    bands:          ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'],
    coefScale:      coefScale,
    tolYears:       tolYears,
    coefCase:       'auto', // Matches both legacy uppercase (BLUE_coefs) and new lowercase (blue_coefs)
    minReflectance: -0.05,
    maxReflectance: 1.0,
    fillHoles:      true
  });

  // Strip diagnostic bands for exact legacy band signature if desired, or keep
  var opticalBands = stack.select(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);

  if (addIndices) {
    var ndvi = opticalBands.normalizedDifference(['nir', 'red']).rename('NDVI');
    var ndwi = opticalBands.normalizedDifference(['green', 'nir']).rename('NDWI');
    var ndbi = opticalBands.normalizedDifference(['swir1', 'nir']).rename('NDBI');
    opticalBands = opticalBands.addBands([ndvi, ndwi, ndbi]);
  }

  return opticalBands.addBands(stack.select('gap_years'));
};

// 7. Harmonics
exports.getHarmonics = function(ccdc, t, bands, tolYears, coefScale) {
  tolYears  = tolYears !== undefined ? tolYears : 1.0;
  coefScale = coefScale !== undefined ? coefScale : 10000;

  return core.getHarmonics(ccdc, t, {
    bands:      bands || ['nir', 'red', 'swir1'],
    coefScale:  coefScale,
    tolYears:   tolYears,
    coefCase:   'auto',  // Matches both legacy uppercase and new lowercase *_coefs
    outputCase: 'upper'  // Legacy Landsat scripts expect 'NIR_amp', 'RED_amp'
  });
};

// 8. Multi-Epoch Stability & Break Helpers
exports.stableInPeriod = function(ccdc, startYear, endYear, options) {
  return core.stableInPeriod(ccdc, startYear, endYear, options);
};

exports.lastBreakDate = function(ccdc) {
  return core.lastBreakDate(ccdc);
};
