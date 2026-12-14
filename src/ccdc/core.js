/**
 * Module: Unified continous change detection and classification (CCDC) core functions
 * =========================================================================
 * Provides sensor-agnostic CCDC execution, nearest-segment lookup, trend-clamped
 * synthetic reflectance reconstruction, harmonic metric extraction, and
 * multi-epoch stability filtering.
 *
 * Applicable to both Landsat and Sentinel-2 CCDC array outputs.
 * =========================================================================
 */

/**
 * Executes the CCDC algorithm on a preprocessed optical collection.
 *
 * Note on scaling & LASSO penalty (aligned with gee-ccdc-tools):
 *   - Default lambda = 20 assumes input reflectance is scaled to 0..10,000.
 *   - If input reflectance is scaled to 0..1 floats, pass lambda = 20 / 10000 (0.002).
 *   - Pass lambda = 0 to use Ordinary Least Squares (OLS) instead of LASSO.
 *
 * @param {ee.ImageCollection} collection - Harmonized collection (scaled 0..10,000 by default)
 * @param {Object}             [options]  - CCDC hyperparameter overrides:
 *   @param {Array<string>}      [options.breakpointBands=['green', 'red', 'nir', 'swir1', 'swir2']]
 *   @param {Array<string>}      [options.tmaskBands] - Optional multi-temporal mask bands (must be a subset of breakpointBands)
 *   @param {number}             [options.dateFormat=1] - 0 = Julian days, 1 = fractional years, 2 = Unix ms
 *   @param {number}             [options.minObservations=6]
 *   @param {number}             [options.chiSquareProbability=0.99]
 *   @param {number}             [options.minNumOfYearsScaler=1.33]
 *   @param {number}             [options.lambda=20]
 *   @param {number}             [options.maxIterations=25000]
 * @returns {ee.Image} CCDC array output image containing coefficients and break metadata
 */
exports.runCCDC = function(collection, options) {
  options = options || {};

  var breakpointBands = options.breakpointBands || ['green', 'red', 'nir', 'swir1', 'swir2'];

  var params = {
    collection:           collection,
    breakpointBands:      breakpointBands,
    dateFormat:           options.dateFormat !== undefined ? options.dateFormat : 1,
    minObservations:      options.minObservations !== undefined ? options.minObservations : 6,
    chiSquareProbability: options.chiSquareProbability !== undefined ? options.chiSquareProbability : 0.99,
    minNumOfYearsScaler:  options.minNumOfYearsScaler !== undefined ? options.minNumOfYearsScaler : 1.33,
    lambda:               options.lambda !== undefined ? options.lambda : 20,
    maxIterations:        options.maxIterations !== undefined ? options.maxIterations : 25000
  };

  if (options.tmaskBands && options.tmaskBands.length > 0) {
    params.tmaskBands = options.tmaskBands;
  }

  return ee.Algorithms.TemporalSegmentation.Ccdc(params);
};

/**
 * Internal helper: selects a CCDC '*_coefs' band case-insensitively using RE2 regex
 * so both legacy uppercase assets ('NIR_coefs', GOOGLE/GLOBAL_CCDC/V1) and standard
 * lowercase runs ('nir_coefs') resolve seamlessly.
 *
 * @param {ee.Image} ccdcOutput - CCDC array image
 * @param {string}   band       - Base band name (e.g. 'nir' or 'NIR')
 * @returns {ee.Image} Single-band 2D coefficient array image
 */
function selectCoefBand(ccdcOutput, band) {
  return ccdcOutput.select('(?i)^' + band + '_coefs$');
}

/**
 * Angular frequencies (2*pi / period) indexed by CCDC dateFormat (0: jDays, 1: fracYears, 2: unixMs).
 * Matches gee-ccdc-tools (Arévalo et al., 2020) ccdcUtilities/ccdc.js.
 */
var MS_PER_YEAR = 1000 * 60 * 60 * 24 * 365.25;
var OMEGAS = [
  (2.0 * Math.PI) / 365.25,
  2.0 * Math.PI,
  (2.0 * Math.PI) / MS_PER_YEAR
];
var UNITS_PER_YEAR = [365.25, 1.0, MS_PER_YEAR];

/**
 * Finds the nearest CCDC segment in time per pixel and calculates the temporal distance.
 * Masks out pixels where CCDC initialized zero segments (empty 0-length arrays) to
 * prevent out-of-bounds array indexing errors in arrayArgmax / arrayGet.
 * Returns gap = 0 if target date t is strictly inside an active segment.
 *
 * @param {ee.Image}         ccdc           - CCDC array image containing 'tStart' and 'tEnd'
 * @param {number|ee.Number} t              - Target date in CCDC dateFormat units (default: fractional year, e.g. 2025.65)
 * @param {number}           [dateFormat=1] - 0 = Julian days, 1 = fractional years, 2 = Unix ms
 * @returns {Object} { idx: ee.Image, gap: ee.Image (in years), tS: ee.Image, tE: ee.Image }
 */
exports.nearestSegment = function(ccdc, t, dateFormat) {
  dateFormat = dateFormat !== undefined ? dateFormat : 1;
  var unitScale = UNITS_PER_YEAR[dateFormat] || 1.0;

  t = ee.Number(t);
  var rawTs = ccdc.select('tStart');
  var hasSeg = rawTs.arrayLength(0).gt(0);

  var tS = rawTs.updateMask(hasSeg);
  var tE = ccdc.select('tEnd').updateMask(hasSeg);

  // Distance is 0 if inside [tStart, tEnd], else distance to nearest segment edge
  var dist = tS.subtract(t).max(tE.multiply(-1).add(t)).max(0);

  return {
    idx: dist.multiply(-1).arrayArgmax().arrayGet([0]),
    gap: dist.arrayReduce(ee.Reducer.min(), [0]).arrayGet([0]).divide(unitScale).rename('gap_years'),
    tS:  tS,
    tE:  tE
  };
};

/**
 * Fills isolated nodata holes using 3x3 focal median only where enough neighbors are valid.
 * Uses an unnormalized 3x3 square kernel (normalize: false) with an unweighted sum so
 * neighbor counts are evaluated in integer pixels [0..8] rather than normalized weights [0..1].
 *
 * @param {ee.Image} img                   - Image with potential isolated holes
 * @param {number}   [minNeighbors=5]      - Minimum valid neighbors required in 3x3 window
 * @returns {ee.Image} Gap-filled image
 */
exports.fillIsolated = function(img, minNeighbors) {
  minNeighbors = minNeighbors !== undefined ? minNeighbors : 5;
  var kernel = ee.Kernel.square({ radius: 1, units: 'pixels', normalize: false });
  var n = img.select(0).mask().reduceNeighborhood({
    reducer: ee.Reducer.sum().unweighted(),
    kernel:  kernel
  });
  var med = img.focalMedian(1, 'square', 'pixels');
  return img.unmask(med.updateMask(n.gte(minNeighbors)));
};

/**
 * Generates a synthetic surface reflectance stack evaluated at target date t.
 * Implements:
 *   - Nearest-segment lookup with configurable gap tolerance (tolYears)
 *   - Trend-clamping (tc) to segment bounds to prevent runaway linear extrapolation
 *   - Physical plausibility masking with unified bounds ([-0.05, 1.0])
 *   - 3x3 focal median hole repair for isolated pixels
 *   - Diagnostic bands: 'gap_years' and 'synth_valid'
 *
 * @param {ee.Image}         ccdcOutput            - CCDC array output image
 * @param {number|ee.Number} targetDateFractional  - Date in CCDC dateFormat units (e.g. 2025.65)
 * @param {Object}           [options]             - Configuration options:
 *   @param {Array<string>}    [options.bands=['blue', 'green', 'red', 'nir', 'swir1', 'swir2']]
 *   @param {number}           [options.coefScale=10000] - Scaling divisor for coefficients
 *   @param {number}           [options.tolYears=1.0]    - Max allowable gap to segment in years
 *   @param {string}           [options.coefCase='auto'] - Case-insensitive by default ('auto', 'lower', or 'upper')
 *   @param {string}           [options.outputCase='lower'] - Output band name case ('lower' -> blue, 'upper' -> BLUE)
 *   @param {number}           [options.dateFormat=1]    - 0 = Julian days, 1 = fractional years, 2 = Unix ms
 *   @param {number}           [options.minReflectance=-0.05]
 *   @param {number}           [options.maxReflectance=1.0]
 *   @param {boolean}          [options.fillHoles=true]
 * @returns {ee.Image} Multi-band synthetic reflectance stack (0..1 scale) with diagnostic bands
 */
exports.getSyntheticStack = function(ccdcOutput, targetDateFractional, options) {
  options = options || {};

  var bands          = options.bands || ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
  var coefScale      = options.coefScale !== undefined ? options.coefScale : 10000;
  var tolYears       = options.tolYears !== undefined ? options.tolYears : 1.0;
  var outputCase     = options.outputCase || 'lower';
  var dateFormat     = options.dateFormat !== undefined ? options.dateFormat : 1;
  var minReflectance = options.minReflectance !== undefined ? options.minReflectance : -0.05;
  var maxReflectance = options.maxReflectance !== undefined ? options.maxReflectance : 1.0;
  var fillHoles      = options.fillHoles !== undefined ? options.fillHoles : true;

  var t = ee.Number(targetDateFractional);
  var seg = exports.nearestSegment(ccdcOutput, t, dateFormat);

  // Clamp only linear trend term to segment start/end; harmonics use exact target date t
  var tc = ee.Image.constant(t).max(seg.tS.arrayGet(seg.idx)).min(seg.tE.arrayGet(seg.idx));
  var omega = OMEGAS[dateFormat] || (2.0 * Math.PI);

  var terms = ee.Image.cat([
    ee.Image.constant(1),
    tc,
    ee.Image.constant(t.multiply(omega).cos()),
    ee.Image.constant(t.multiply(omega).sin()),
    ee.Image.constant(t.multiply(omega * 2).cos()),
    ee.Image.constant(t.multiply(omega * 2).sin()),
    ee.Image.constant(t.multiply(omega * 3).cos()),
    ee.Image.constant(t.multiply(omega * 3).sin())
  ]).toArray();

  var segMask = seg.idx.mask();

  var syntheticBands = bands.map(function(band) {
    var outName = (outputCase === 'upper') ? band.toUpperCase() : band.toLowerCase();

    var coefs = selectCoefBand(ccdcOutput, band)
      .updateMask(segMask)
      .arraySlice(0, seg.idx, seg.idx.add(1))
      .arrayProject([1]);

    return coefs.multiply(terms).arrayReduce(ee.Reducer.sum(), [0])
      .arrayGet([0]).divide(coefScale).rename(outName);
  });

  var stack = ee.Image.cat(syntheticBands);

  // Plausibility bounds check: all bands must fall within [minReflectance, maxReflectance]
  // and pixel must be within temporal gap tolerance
  var plausible = stack.reduce(ee.Reducer.min()).gt(minReflectance)
    .and(stack.reduce(ee.Reducer.max()).lt(maxReflectance));
  var withinTol = seg.gap.lte(tolYears);
  var synthValid = plausible.and(withinTol).rename('synth_valid');

  var maskedStack = stack.updateMask(synthValid);

  if (fillHoles) {
    maskedStack = exports.fillIsolated(maskedStack, 5);
  }

  return maskedStack.addBands([seg.gap, synthValid]);
};

/**
 * Extracts first-order annual harmonic amplitude and phase for specified bands.
 * Supports both (ccdcOutput, t, options) and (ccdcOutput, t, bandsArray, options) signatures.
 *
 * @param {ee.Image}         ccdcOutput           - CCDC array output image
 * @param {number|ee.Number} targetDateFractional - Target date in CCDC dateFormat units
 * @param {Object|Array}     [options]            - Configuration options (or bands array):
 *   @param {Array<string>}    [options.bands=['nir', 'red', 'swir1']]
 *   @param {number}           [options.coefScale=10000]
 *   @param {number}           [options.tolYears=1.0]
 *   @param {string}           [options.coefCase='auto'] - Case-insensitive by default
 *   @param {string}           [options.outputCase='lower'] - Case for output band names ('lower' -> nir_amp, 'upper' -> NIR_amp)
 *   @param {number}           [options.dateFormat=1]
 * @param {Object}           [extraOptions]       - Optional options object when 3rd arg is a bands array
 * @returns {ee.Image} Multi-band amplitude and phase image
 */
exports.getHarmonics = function(ccdcOutput, targetDateFractional, options, extraOptions) {
  if (Array.isArray(options)) {
    var merged = {};
    if (extraOptions) {
      Object.keys(extraOptions).forEach(function(k) { merged[k] = extraOptions[k]; });
    }
    merged.bands = options;
    options = merged;
  } else {
    options = options || {};
  }

  var bands      = options.bands || ['nir', 'red', 'swir1'];
  var coefScale  = options.coefScale !== undefined ? options.coefScale : 10000;
  var tolYears   = options.tolYears !== undefined ? options.tolYears : 1.0;
  var outputCase = options.outputCase || 'lower';
  var dateFormat = options.dateFormat !== undefined ? options.dateFormat : 1;

  var t = ee.Number(targetDateFractional);
  var seg = exports.nearestSegment(ccdcOutput, t, dateFormat);
  var segMask = seg.idx.mask();

  var harmonicImages = bands.map(function(band) {
    var coefficients = selectCoefBand(ccdcOutput, band)
      .updateMask(segMask)
      .arraySlice(0, seg.idx, seg.idx.add(1))
      .arrayProject([1]);

    var a1 = coefficients.arrayGet([2]).divide(coefScale); // cos(wt)
    var b1 = coefficients.arrayGet([3]).divide(coefScale); // sin(wt)

    var ampName   = (outputCase === 'upper') ? band.toUpperCase() + '_amp'   : band.toLowerCase() + '_amp';
    var phaseName = (outputCase === 'upper') ? band.toUpperCase() + '_phase' : band.toLowerCase() + '_phase';

    return ee.Image.cat([
      a1.hypot(b1).rename(ampName),
      b1.atan2(a1).rename(phaseName)
    ]);
  });

  return ee.Image.cat(harmonicImages).updateMask(seg.gap.lte(tolYears));
};

/**
 * Returns the most recent confirmed breakpoint date (changeProb == 1) per pixel,
 * or 0 if no confirmed breakpoint ever occurred. Pads with [0] (as in gee-ccdc-tools)
 * to avoid empty-array out-of-bounds errors on pixels with zero segments.
 *
 * @param {ee.Image} ccdcImage - CCDC array image containing 'tBreak' and 'changeProb'
 * @returns {ee.Image} Float image named 'last_tBreak'
 */
exports.lastBreakDate = function(ccdcImage) {
  var zeroPad = ee.Image(ee.Array([0]));
  var confirmedBreak = ccdcImage.select('tBreak')
    .multiply(ccdcImage.select('changeProb').eq(1))
    .arrayCat(zeroPad, 0);

  return confirmedBreak
    .arrayReduce(ee.Reducer.max(), [0])
    .arrayGet([0])
    .toFloat()
    .unmask(0)
    .rename('last_tBreak');
};

/**
 * Evaluates CCDC stability between startYear and endYear for training sample transfer.
 * Criteria:
 *   1. Zero confirmed CCDC breakpoints (changeProb == 1) in [windowStart, windowEnd].
 *   2. Valid segment coverage across the seasonal reconstruction window
 *      (startYear + wetFraction through endYear + dryFraction) within tolYears,
 *      mapping to the exact same CCDC segment.
 *   3. Optional gradual drift filter on NIR and SWIR1 linear slopes.
 *
 * @param {ee.Image} ccdcImage - Mosaicked CCDC array image
 * @param {number}   startYear - Start year (e.g. 2020 or 2020.0)
 * @param {number}   endYear   - End year (e.g. 2025 or 2025.99; integer years automatically include through .999)
 * @param {Object}   [options] - { tolYears: 1.0, coefScale: 10000, applySlopeFilter: true, maxDrift: 0.12, wetFraction: 0.16, dryFraction: 0.65, bandName: 'stable' }
 * @returns {ee.Image} Binary stability image (1 = stable, 0 = unstable)
 */
exports.stableInPeriod = function(ccdcImage, startYear, endYear, options) {
  options = options || {};

  var tolYears         = options.tolYears !== undefined ? options.tolYears : 1.0;
  var coefScale        = options.coefScale !== undefined ? options.coefScale : 10000;
  var applySlopeFilter = options.applySlopeFilter !== undefined ? options.applySlopeFilter : true;
  var maxDrift         = options.maxDrift !== undefined ? options.maxDrift : 0.12;
  var wetFraction      = options.wetFraction !== undefined ? options.wetFraction : 0.16;
  var dryFraction      = options.dryFraction !== undefined ? options.dryFraction : 0.65;
  var bandName         = options.bandName || 'stable';

  var startYrInt  = Math.floor(startYear);
  var endYrInt    = Math.floor(endYear);
  var windowStart = startYear;
  var windowEnd   = (endYear === endYrInt) ? (endYear + 0.999) : endYear;

  var hasSeg = ccdcImage.select('tStart').arrayLength(0).gt(0);

  // Condition 1: No confirmed breakpoint in [windowStart, windowEnd]
  var tBreak = ccdcImage.select('tBreak').updateMask(hasSeg);
  var changeProb = ccdcImage.select('changeProb').updateMask(hasSeg);
  var confirmedBreak = tBreak.multiply(changeProb.eq(1));
  var breaksInWindow = confirmedBreak.arrayMask(
    confirmedBreak.gte(windowStart).and(confirmedBreak.lte(windowEnd))
  );
  var noBreak = breaksInWindow.arrayLength(0).eq(0);

  // Condition 2: Continuous single-segment coverage from earliest wet season to latest dry season
  var segStart = exports.nearestSegment(ccdcImage, startYrInt + wetFraction);
  var segEnd   = exports.nearestSegment(ccdcImage, endYrInt + dryFraction);

  var validCoverage = segStart.gap.lte(tolYears)
    .and(segEnd.gap.lte(tolYears))
    .and(segStart.idx.eq(segEnd.idx));

  var isStable = hasSeg.and(noBreak).and(validCoverage);

  // Condition 3: Gradual linear drift filter on NIR and SWIR1 slopes
  if (applySlopeFilter) {
    var deltaYears = Math.max(1.0, windowEnd - windowStart);
    var segMask = segEnd.idx.mask();

    var nirSlope = selectCoefBand(ccdcImage, 'nir')
      .updateMask(segMask)
      .arraySlice(0, segEnd.idx, segEnd.idx.add(1)).arrayProject([1])
      .arrayGet([1]).divide(coefScale).abs();

    var swir1Slope = selectCoefBand(ccdcImage, 'swir1')
      .updateMask(segMask)
      .arraySlice(0, segEnd.idx, segEnd.idx.add(1)).arrayProject([1])
      .arrayGet([1]).divide(coefScale).abs();

    var lowDrift = nirSlope.multiply(deltaYears).lte(maxDrift)
      .and(swir1Slope.multiply(deltaYears).lte(maxDrift));

    isStable = isStable.and(lowDrift);
  }

  return isStable.unmask(0).toByte().rename(bandName);
};
