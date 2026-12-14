/**
 * Module: Temporal Composites (Direct Query or Non-CCDC Mode)
 * =========================================================================
 * Provides seasonal, annual, and monthly compositing directly from
 * harmonized optical collections (from src/inputs/landsat.js or src/inputs/s2.js).
 *
 * Used when temporalMode: 'composite' is selected in pipelines, eliminating the
 * need to run or export CCDC when multi-year harmonic modeling is not required.
 * =========================================================================
 */
//modified as required
var inputsS2      = require('users/rg2icraf/Luma:inputs/s2');
var inputsLandsat = require('users/rg2icraf/Luma:inputs/landsat');

/**
 * Creates monthly median composites from an optical time series collection.
 * Drops months with zero valid observations and sets timestamp to the 15th of the month.
 * Uses .round() on month difference so both exclusive ('2026-01-01') and end-of-year
 * ('2025-12-31') endDates include the final calendar month.
 *
 * @param {ee.ImageCollection} col       - Harmonized collection
 * @param {string}             startDate - Start date (YYYY-MM-DD)
 * @param {string}             endDate   - End date (YYYY-MM-DD)
 * @returns {ee.ImageCollection} Monthly median collection
 */
exports.toMonthlyMedian = function(col, startDate, endDate) {
  var start = ee.Date(startDate);
  var nMonths = ee.Date(endDate).difference(start, 'month').round();
  var composites = ee.List.sequence(0, nMonths.subtract(1)).map(function(month) {
    var monthStart = start.advance(month, 'month');
    var monthlyImages = col.filterDate(monthStart, monthStart.advance(1, 'month'));
    return monthlyImages.median()
      .set('system:time_start', monthStart.advance(15, 'day').millis())
      .set('n', monthlyImages.size());
  });

  return ee.ImageCollection.fromImages(composites)
    .filter(ee.Filter.gt('n', 0));
};

/**
 * Generates a seasonal composite (e.g. wet or dry season median/percentile) for a given year.
 * Supports two calling conventions:
 *   1. Collection-first: seasonalComposite(col, year, startMonth, endMonth, reducer)
 *   2. Sensor-first:     seasonalComposite(sensor, roi, year, season, options)
 *      where sensor = 'S2' | 'Landsat', season = 'wet' (Dec-Apr) | 'dry' (May-Nov),
 *      and options = { scaleReflectance: true, reducer: 'median', wetMonths: [12, 4], dryMonths: [5, 11] }.
 *
 * @param {ee.ImageCollection|string} colOrSensor - Harmonized collection OR sensor name ('S2' | 'Landsat')
 * @param {number|ee.Geometry}        yearOrRoi   - Target year (mode 1) OR ROI geometry (mode 2)
 * @param {number}                    arg3        - startMonth (1-12, mode 1) OR target year (mode 2)
 * @param {number|string}             arg4        - endMonth (1-12, mode 1) OR season ('wet' | 'dry', mode 2)
 * @param {string|number|Object}      [arg5]      - reducer ('median', 'mean', or percentile number, mode 1) OR options (mode 2)
 * @returns {ee.Image} Composite image with harmonized band names ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
 */
exports.seasonalComposite = function(colOrSensor, yearOrRoi, arg3, arg4, arg5) {
  var col, year, startMonth, endMonth, reducer;

  if (typeof colOrSensor === 'string') {
    var sensor = colOrSensor.toUpperCase();
    var roi    = yearOrRoi;
    year       = arg3;
    var season = (arg4 || 'dry').toLowerCase();
    var opts   = arg5 || {};

    var wetMonths = opts.wetMonths || [12, 4];
    var dryMonths = opts.dryMonths || [5, 11];
    var months    = (season === 'wet') ? wetMonths : dryMonths;
    startMonth    = months[0];
    endMonth      = months[1];
    reducer       = opts.reducer !== undefined ? opts.reducer : 'median';

    var refScale  = (opts.scaleReflectance === false) ? 10000 : 1.0;
    var fetchStart = (startMonth > endMonth)
      ? (year - 1) + '-' + (startMonth < 10 ? '0' + startMonth : startMonth) + '-01'
      : year + '-01-01';
    var fetchEnd = (year + 1) + '-01-01';

    col = (sensor === 'S2')
      ? inputsS2.getCollection(roi, fetchStart, fetchEnd, {
          reflectanceScale: refScale,
          clearThreshold:   opts.clearThreshold,
          qaBand:           opts.qaBand
        })
      : inputsLandsat.getCollection(roi, fetchStart, fetchEnd, {
          reflectanceScale: refScale
        });
  } else {
    col        = colOrSensor;
    year       = yearOrRoi;
    startMonth = arg3;
    endMonth   = arg4;
    reducer    = arg5 !== undefined ? arg5 : 'median';
  }

  // If startMonth > endMonth (e.g. Dec to Apr), spans year-1 to year
  var filtered;
  if (startMonth > endMonth) {
    var startDateWrap = ee.Date.fromYMD(year - 1, startMonth, 1);
    var endDateWrap   = ee.Date.fromYMD(year, endMonth, 1).advance(1, 'month');
    filtered = col.filterDate(startDateWrap, endDateWrap)
      .filter(ee.Filter.calendarRange(startMonth, endMonth, 'month'));
  } else {
    var startDate = ee.Date.fromYMD(year, startMonth, 1);
    var endDate   = ee.Date.fromYMD(year, endMonth, 1).advance(1, 'month');
    filtered = col.filterDate(startDate, endDate);
  }

  if (reducer === 'mean') {
    return filtered.mean();
  }
  if (typeof reducer === 'number') {
    var bandNames = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
    return filtered.reduce(ee.Reducer.percentile([reducer])).rename(bandNames);
  }
  return filtered.median();
};
