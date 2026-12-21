//! Uncertainty of DEM derivatives by simulation: a Monte Carlo over
//! spatially correlated error fields, and an ensemble over several DEMs
//! of the same area.
//!
//! Both return, per cell, the mean and standard deviation of a derivative
//! (slope, curvature, flow accumulation, HAND…), its minimum and maximum,
//! and how many realizations were valid there. For binary products
//! (stream cells) the mean is the probability.
//!
//! **Monte Carlo.** Each realization adds an error field to the DEM and
//! recomputes the derivative (Hunter & Goodchild 1997; Temme et al. 2009).
//! The field is a sum of independent components, each with a standard
//! deviation and a correlation range. A correlated component is white
//! noise convolved with a Gaussian kernel, which gives the Gaussian
//! covariance `C(h) = sd² · exp(-3 (h / range)²)`: `range` is the practical
//! range, where correlation falls to 0.05 (gstat's `Gau` convention). A
//! component with `range = 0` is uncorrelated. Realizations are folded
//! into per-cell accumulators (Welford 1962), so memory is that of one
//! realization plus the accumulators, whatever the number of
//! realizations. Noise is a hash of (seed, realization, component, cell):
//! results are bit-identical for any thread count.
//!
//! **Ensemble.** The same derivative computed on N co-registered DEMs
//! (Copernicus, FABDEM, ALOS, NASADEM…) and summarised the same way:
//! the spread measures how much the derivative depends on the choice of
//! DEM (Guth et al. 2024, 2025).
//!
//! Aspect is summarised with circular statistics: circular mean and
//! circular standard deviation `sqrt(-2 ln R)` (Mardia & Jupp 2000), in
//! degrees; min and max are not defined for it and stay NaN.
//!
//! **Experimental** (feature `unstable`): the API may change in a minor
//! release.

use ndarray::Array2;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

use crate::hydrology::{
    HandParams, PriorityFloodParams, flow_accumulation, flow_direction, hand, priority_flood,
};
use crate::maybe_rayon::*;
use crate::terrain::{
    AspectOutput, CurvatureParams, CurvatureType, SlopeParams, SlopeUnits, aspect, curvature,
    slope, twi,
};

/// The derivative whose uncertainty is estimated.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Derivative {
    /// The elevation itself (checks the error model; spread of an ensemble).
    Elevation,
    /// Slope in degrees (Horn).
    Slope,
    /// Aspect in degrees clockwise from north; circular statistics.
    Aspect,
    /// Curvature (Evans-Young, full formulas).
    Curvature(CurvatureType),
    /// `log10` of D8 flow accumulation in cells, after priority-flood
    /// filling (accumulation is too skewed to summarise linearly).
    FlowAccumulationLog10,
    /// Stream cells: D8 accumulation ≥ `threshold` cells. Mean is the
    /// probability that the cell is a channel.
    Streams {
        /// Accumulation threshold, in cells.
        threshold: f64,
    },
    /// Topographic wetness index `ln(a / tan β)`.
    Twi,
    /// Height above nearest drainage, metres; streams at ≥ `threshold`
    /// cells of accumulation.
    Hand {
        /// Accumulation threshold, in cells.
        threshold: f64,
    },
}

impl Derivative {
    /// Short name used in file names and messages.
    pub fn name(&self) -> String {
        match self {
            Derivative::Elevation => "elevation".into(),
            Derivative::Slope => "slope".into(),
            Derivative::Aspect => "aspect".into(),
            Derivative::Curvature(t) => format!("curvature_{t:?}").to_ascii_lowercase(),
            Derivative::FlowAccumulationLog10 => "flow_acc_log10".into(),
            Derivative::Streams { .. } => "streams".into(),
            Derivative::Twi => "twi".into(),
            Derivative::Hand { .. } => "hand".into(),
        }
    }

    /// Whether the derivative is an angle summarised circularly.
    pub fn is_circular(&self) -> bool {
        matches!(self, Derivative::Aspect)
    }
}

/// Compute `derivative` on `dem`. NaN marks cells without a value
/// (nodata, edges, flats for aspect).
// The params structs are `non_exhaustive` for downstream crates; this
// module keeps the same build-from-default style.
#[allow(clippy::field_reassign_with_default)]
pub fn derive(dem: &Raster<f64>, derivative: &Derivative) -> Result<Raster<f64>> {
    let slope_deg = |dem: &Raster<f64>| {
        let mut p = SlopeParams::default();
        p.units = SlopeUnits::Degrees;
        slope(dem, p)
    };
    let d8 = |dem: &Raster<f64>| -> Result<(Raster<u8>, Raster<f64>)> {
        let mut p = PriorityFloodParams::default();
        p.epsilon = 1e-4;
        let filled = priority_flood(dem, p)?;
        let fdir = flow_direction(&filled)?;
        let facc = flow_accumulation(&fdir)?;
        Ok((fdir, facc))
    };
    match *derivative {
        Derivative::Elevation => {
            let mut out = dem.clone();
            if let Some(nd) = dem.nodata().filter(|v| !v.is_nan()) {
                out.data_mut()
                    .mapv_inplace(|v| if v == nd { f64::NAN } else { v });
                out.set_nodata(Some(f64::NAN));
            }
            Ok(out)
        }
        Derivative::Slope => slope_deg(dem),
        Derivative::Aspect => {
            let mut a = aspect(dem, AspectOutput::Degrees)?;
            // Flat cells carry a negative sentinel: no direction.
            a.data_mut()
                .mapv_inplace(|v| if v < 0.0 { f64::NAN } else { v });
            Ok(a)
        }
        Derivative::Curvature(t) => {
            let mut p = CurvatureParams::default();
            p.curvature_type = t;
            curvature(dem, p)
        }
        Derivative::FlowAccumulationLog10 => {
            let (_, mut facc) = d8(dem)?;
            facc.data_mut().mapv_inplace(|v| {
                if v.is_finite() && v > 0.0 {
                    v.log10()
                } else {
                    f64::NAN
                }
            });
            Ok(facc)
        }
        Derivative::Streams { threshold } => {
            let (_, mut facc) = d8(dem)?;
            facc.data_mut().mapv_inplace(|v| {
                if !v.is_finite() {
                    f64::NAN
                } else if v >= threshold {
                    1.0
                } else {
                    0.0
                }
            });
            Ok(facc)
        }
        Derivative::Twi => {
            let (_, facc) = d8(dem)?;
            let mut p = SlopeParams::default();
            p.units = SlopeUnits::Radians;
            let s = slope(dem, p)?;
            twi(&facc, &s)
        }
        Derivative::Hand { threshold } => {
            let (fdir, facc) = d8(dem)?;
            let mut p = HandParams::default();
            p.stream_threshold = threshold;
            hand(dem, &fdir, &facc, p)
        }
    }
}

// ---------------------------------------------------------------------------
// Error model and correlated Gaussian fields
// ---------------------------------------------------------------------------

/// One independent component of the DEM error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorComponent {
    /// Standard deviation, in elevation units (metres).
    pub sd: f64,
    /// Practical correlation range in map units (correlation 0.05 at this
    /// distance); 0 = uncorrelated.
    pub range: f64,
}

/// DEM error as a sum of independent Gaussian components (e.g. a
/// short-range and a long-range one, as in multi-range variogram fits).
/// The total standard deviation is `sqrt(Σ sd²)`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ErrorModel {
    /// Components; at least one with `sd > 0`.
    pub components: Vec<ErrorComponent>,
}

impl ErrorModel {
    /// A single component.
    pub fn single(sd: f64, range: f64) -> Self {
        Self {
            components: vec![ErrorComponent { sd, range }],
        }
    }

    /// Total standard deviation.
    pub fn total_sd(&self) -> f64 {
        self.components
            .iter()
            .map(|c| c.sd * c.sd)
            .sum::<f64>()
            .sqrt()
    }

    fn validate(&self) -> Result<()> {
        if self.components.is_empty() {
            return Err(Error::Algorithm("error model has no components".into()));
        }
        for c in &self.components {
            if !(c.sd.is_finite() && c.sd >= 0.0 && c.range.is_finite() && c.range >= 0.0) {
                return Err(Error::Algorithm(format!(
                    "error component sd={} range={} must be finite and ≥ 0",
                    c.sd, c.range
                )));
            }
        }
        if self.total_sd() <= 0.0 {
            return Err(Error::Algorithm("error model has zero variance".into()));
        }
        Ok(())
    }
}

/// SplitMix64 finaliser.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Standard normal deviate for one cell, a pure function of its inputs
/// (Box–Muller on two hashed uniforms).
fn normal_at(stream: u64, i: usize, j: usize) -> f64 {
    let h = mix(stream ^ mix((i as u64) << 32 ^ j as u64));
    let h2 = mix(h);
    // Uniforms in (0, 1]: never 0, so ln is finite.
    let u1 = ((h >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
    let u2 = (h2 >> 11) as f64 / (1u64 << 53) as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Discrete Gaussian kernel with standard deviation `s` cells, normalised
/// so that the sum of squares is 1 (unit variance after convolving unit
/// white noise along one axis).
fn unit_variance_kernel(s: f64) -> Vec<f64> {
    let r = (3.0 * s).ceil().max(1.0) as isize;
    let mut k: Vec<f64> = (-r..=r)
        .map(|x| (-(x as f64).powi(2) / (2.0 * s * s)).exp())
        .collect();
    let norm = k.iter().map(|w| w * w).sum::<f64>().sqrt();
    k.iter_mut().for_each(|w| *w /= norm);
    k
}

/// A zero-mean Gaussian error field on a `rows × cols` grid with square
/// cells of `cell` map units, per `model`, for realization `realization`
/// of `seed`. Deterministic and thread-count independent.
pub fn error_field(
    rows: usize,
    cols: usize,
    cell: f64,
    model: &ErrorModel,
    seed: u64,
    realization: u64,
) -> Result<Array2<f64>> {
    model.validate()?;
    if !(cell.is_finite() && cell > 0.0) {
        return Err(Error::Algorithm(format!("cell size {cell} must be > 0")));
    }
    let mut field = Array2::<f64>::zeros((rows, cols));
    for (ci, comp) in model.components.iter().enumerate() {
        if comp.sd == 0.0 {
            continue;
        }
        let stream = mix(mix(seed) ^ mix(realization.wrapping_add(1) << 8 | ci as u64));
        // Practical range → Gaussian kernel sd in cells: convolving with
        // exp(-x²/2s²) yields correlation exp(-h²/4s²) = exp(-3 (h/range)²).
        let s = comp.range / (2.0 * 3f64.sqrt()) / cell;
        if s < 0.5 {
            // Uncorrelated (or correlated below the cell size).
            let sd = comp.sd;
            field
                .as_slice_mut()
                .expect("contiguous")
                .par_chunks_mut(cols.max(1))
                .enumerate()
                .for_each(|(i, row)| {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v += sd * normal_at(stream, i, j);
                    }
                });
            continue;
        }
        let k = unit_variance_kernel(s);
        let r = k.len() / 2;
        let (pr, pc) = (rows + 2 * r, cols + 2 * r);
        // Horizontal pass over padded white noise: (pr × cols).
        let mut tmp = vec![0.0f64; pr * cols];
        tmp.par_chunks_mut(cols.max(1))
            .enumerate()
            .for_each(|(i, out)| {
                let noise: Vec<f64> = (0..pc).map(|j| normal_at(stream, i, j)).collect();
                for (j, o) in out.iter_mut().enumerate() {
                    *o = k
                        .iter()
                        .zip(&noise[j..j + k.len()])
                        .map(|(w, z)| w * z)
                        .sum();
                }
            });
        // Vertical pass into the field.
        let sd = comp.sd;
        field
            .as_slice_mut()
            .expect("contiguous")
            .par_chunks_mut(cols.max(1))
            .enumerate()
            .for_each(|(i, out)| {
                for (j, o) in out.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (t, w) in k.iter().enumerate() {
                        acc += w * tmp[(i + t) * cols + j];
                    }
                    *o += sd * acc;
                }
            });
    }
    Ok(field)
}

// ---------------------------------------------------------------------------
// Per-cell accumulation
// ---------------------------------------------------------------------------

/// Per-cell summary of a derivative over realizations or ensemble members.
#[derive(Debug)]
pub struct UncertaintyStats {
    /// Mean (circular mean for aspect; probability for streams).
    pub mean: Raster<f64>,
    /// Standard deviation (sample, n − 1; circular sd for aspect).
    pub sd: Raster<f64>,
    /// Minimum (NaN for aspect).
    pub min: Raster<f64>,
    /// Maximum (NaN for aspect).
    pub max: Raster<f64>,
    /// Number of realizations or members with a value at the cell.
    pub count: Raster<f64>,
}

/// Running per-cell statistics (Welford's algorithm; sin/cos sums for
/// circular quantities).
pub struct Accumulator {
    rows: usize,
    cols: usize,
    circular: bool,
    n: Vec<u32>,
    a: Vec<f64>, // mean, or Σ sin
    b: Vec<f64>, // M2, or Σ cos
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl Accumulator {
    /// Empty accumulator for a `rows × cols` grid.
    pub fn new(rows: usize, cols: usize, circular: bool) -> Self {
        let n = rows * cols;
        Self {
            rows,
            cols,
            circular,
            n: vec![0; n],
            a: vec![0.0; n],
            b: vec![0.0; n],
            lo: vec![f64::INFINITY; n],
            hi: vec![f64::NEG_INFINITY; n],
        }
    }

    /// Fold one realization in; NaN cells are skipped.
    pub fn add(&mut self, r: &Raster<f64>) -> Result<()> {
        if r.shape() != (self.rows, self.cols) {
            return Err(Error::Algorithm(format!(
                "realization shape {:?} differs from {:?}",
                r.shape(),
                (self.rows, self.cols)
            )));
        }
        let data = r
            .data()
            .as_slice()
            .ok_or_else(|| Error::Algorithm("raster data must be contiguous".into()))?;
        let circular = self.circular;
        for (i, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            self.n[i] += 1;
            if circular {
                let t = v.to_radians();
                self.a[i] += t.sin();
                self.b[i] += t.cos();
            } else {
                let d = v - self.a[i];
                self.a[i] += d / self.n[i] as f64;
                self.b[i] += d * (v - self.a[i]);
                self.lo[i] = self.lo[i].min(v);
                self.hi[i] = self.hi[i].max(v);
            }
        }
        Ok(())
    }

    /// Final statistics on the grid of `like` (transform, CRS).
    pub fn finish(self, like: &Raster<f64>) -> UncertaintyStats {
        let mk = |v: Vec<f64>| {
            let mut r = like.with_same_meta::<f64>(self.rows, self.cols);
            *r.data_mut() = Array2::from_shape_vec((self.rows, self.cols), v).expect("shape");
            r.set_nodata(Some(f64::NAN));
            r
        };
        let len = self.n.len();
        let (mut mean, mut sd) = (vec![f64::NAN; len], vec![f64::NAN; len]);
        let (mut lo, mut hi) = (vec![f64::NAN; len], vec![f64::NAN; len]);
        for i in 0..len {
            let n = self.n[i];
            if n == 0 {
                continue;
            }
            if self.circular {
                let (s, c) = (self.a[i], self.b[i]);
                let rbar = (s * s + c * c).sqrt() / n as f64;
                mean[i] = s.atan2(c).to_degrees().rem_euclid(360.0);
                sd[i] = if rbar > 0.0 {
                    (-2.0 * rbar.min(1.0).ln()).sqrt().to_degrees()
                } else {
                    f64::INFINITY
                };
            } else {
                mean[i] = self.a[i];
                sd[i] = if n > 1 {
                    (self.b[i] / (n - 1) as f64).max(0.0).sqrt()
                } else {
                    0.0
                };
                lo[i] = self.lo[i];
                hi[i] = self.hi[i];
            }
        }
        let count = self.n.iter().map(|&n| n as f64).collect();
        UncertaintyStats {
            mean: mk(mean),
            sd: mk(sd),
            min: mk(lo),
            max: mk(hi),
            count: mk(count),
        }
    }
}

// ---------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------

/// Parameters of [`monte_carlo`].
#[derive(Debug, Clone)]
pub struct MonteCarloParams {
    /// Error model added to the DEM in each realization.
    pub error: ErrorModel,
    /// Number of realizations (≥ 2).
    pub realizations: usize,
    /// Seed; the same seed gives the same result.
    pub seed: u64,
    /// Per-cell standard deviation of the error, aligned with the DEM
    /// (heteroscedastic error, e.g. larger on steep slopes or under
    /// vegetation). When set, the error is `sd_map(x) · z(x)` where `z`
    /// is the field of `error` rescaled to unit variance: the components
    /// then only set the correlation structure (ranges and their
    /// relative weights), not the magnitude. NaN cells get no value.
    pub sd_map: Option<Raster<f64>>,
}

/// Monte Carlo uncertainty of `derivative` on `dem` under `params.error`.
///
/// `progress`, if given, is called after each realization with the
/// number completed. The DEM must be in a projected CRS with square
/// cells (ranges are in map units).
pub fn monte_carlo(
    dem: &Raster<f64>,
    derivative: &Derivative,
    params: &MonteCarloParams,
    mut progress: Option<&mut dyn FnMut(usize)>,
) -> Result<UncertaintyStats> {
    if params.realizations < 2 {
        return Err(Error::Algorithm(
            "at least 2 realizations are needed".into(),
        ));
    }
    params.error.validate()?;
    if dem.crs().is_some_and(|c| c.is_geographic()) || crate::terrain::looks_like_degrees(dem) {
        return Err(Error::Algorithm(
            "Monte Carlo needs a projected DEM: error ranges are in map units \
             (reproject to UTM or similar first)"
                .into(),
        ));
    }
    let gt = dem.transform();
    let (cw, ch) = (gt.pixel_width.abs(), gt.pixel_height.abs());
    if (cw - ch).abs() > 1e-6 * cw.max(ch) {
        return Err(Error::Algorithm(format!(
            "Monte Carlo needs square cells, got {cw} × {ch}"
        )));
    }
    let (rows, cols) = dem.shape();
    let sd_map = match &params.sd_map {
        Some(m) => {
            surtgis_core::raster::check_aligned(&[dem, m])
                .map_err(|e| Error::Algorithm(format!("sd map is not on the DEM grid: {e}")))?;
            if m.data().iter().any(|v| *v < 0.0) {
                return Err(Error::Algorithm("sd map has negative values".into()));
            }
            let mut m = derive(m, &Derivative::Elevation)?; // nodata → NaN
            let unit = 1.0 / params.error.total_sd();
            m.data_mut().mapv_inplace(|v| v * unit);
            Some(m)
        }
        None => None,
    };
    let base = derive(dem, &Derivative::Elevation)?;
    let mut acc = Accumulator::new(rows, cols, derivative.is_circular());
    for k in 0..params.realizations {
        let noise = error_field(rows, cols, cw, &params.error, params.seed, k as u64)?;
        let mut real = base.clone();
        match &sd_map {
            Some(m) => ndarray::Zip::from(real.data_mut())
                .and(&noise)
                .and(m.data())
                .for_each(|z, e, s| *z += e * s),
            None => real.data_mut().zip_mut_with(&noise, |z, e| *z += e),
        }
        let d = derive(&real, derivative)?;
        acc.add(&d)?;
        if let Some(p) = progress.as_mut() {
            p(k + 1);
        }
    }
    Ok(acc.finish(dem))
}

/// Ensemble uncertainty of `derivative` over co-registered DEMs (same
/// shape, transform and CRS; resample beforehand).
pub fn dem_ensemble(dems: &[&Raster<f64>], derivative: &Derivative) -> Result<UncertaintyStats> {
    if dems.len() < 2 {
        return Err(Error::Algorithm("an ensemble needs at least 2 DEMs".into()));
    }
    surtgis_core::raster::check_aligned(dems)?;
    let (rows, cols) = dems[0].shape();
    let mut acc = Accumulator::new(rows, cols, derivative.is_circular());
    for dem in dems {
        acc.add(&derive(dem, derivative)?)?;
    }
    Ok(acc.finish(dems[0]))
}

// ---------------------------------------------------------------------------
// Fitting the error model from control data
// ---------------------------------------------------------------------------

/// Parameters of [`fit_error_model`].
#[derive(Debug, Clone)]
pub struct ErrorFitParams {
    /// Slope classes (equal-count) for the NMAD-versus-slope fit.
    pub slope_bins: usize,
    /// Lag classes of the empirical variogram.
    pub n_lags: usize,
    /// Largest lag of the variogram, map units (default: a third of the
    /// largest distance between points).
    pub max_lag: Option<f64>,
    /// Points used for the variogram (it costs O(n²)); a deterministic
    /// subsample when there are more.
    pub max_variogram_points: usize,
}

impl Default for ErrorFitParams {
    fn default() -> Self {
        Self {
            slope_bins: 10,
            n_lags: 15,
            max_lag: None,
            max_variogram_points: 4000,
        }
    }
}

/// One slope class of the heteroscedasticity fit.
#[derive(Debug, Clone, Copy)]
pub struct SlopeBin {
    /// Median slope of the class, degrees.
    pub slope_deg: f64,
    /// NMAD of the (bias-corrected) differences in the class, metres.
    pub nmad: f64,
    /// Points in the class.
    pub count: usize,
}

/// The DEM error model estimated from control data.
#[derive(Debug)]
pub struct FittedError {
    /// Control points with a DEM value.
    pub n_points: usize,
    /// Median of DEM − reference (not removed from the DEM; a large
    /// value calls for co-registration or a vertical shift first).
    pub bias: f64,
    /// NMAD of all bias-corrected differences, metres.
    pub nmad: f64,
    /// `sd = a + b · tan(slope)`: intercept `a` (metres).
    pub sd_intercept: f64,
    /// `sd = a + b · tan(slope)`: coefficient `b` (metres per unit tan).
    pub sd_slope_coef: f64,
    /// Slope classes behind the fit.
    pub bins: Vec<SlopeBin>,
    /// Per-cell sd raster on the DEM grid (`a + b · tan(slope)`; `a` on
    /// edge cells without a slope).
    pub sd_map: Raster<f64>,
    /// Correlation structure of the standardized differences: an
    /// uncorrelated component (the nugget) and a Gaussian one, with sds
    /// that are relative weights (to be used with `sd_map`).
    pub correlation: ErrorModel,
    /// Empirical variogram of the standardized differences.
    pub variogram: crate::interpolation::EmpiricalVariogram,
    /// Gaussian fit of that variogram.
    pub variogram_fit: crate::interpolation::FittedVariogram,
}

/// Normalised median absolute deviation (1.4826 · MAD), robust sd.
fn nmad(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let med = median(v);
    let dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    1.4826 * median(&dev)
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Bilinear value of `r` at map coordinates, NaN outside or near NaN.
fn bilinear_at(r: &Raster<f64>, x: f64, y: f64) -> f64 {
    let (col, row) = r.transform().geo_to_pixel(x, y);
    let (fc, fr) = (col - 0.5, row - 0.5);
    let (rows, cols) = r.shape();
    if !(fc >= 0.0 && fr >= 0.0) || fc > (cols - 1) as f64 || fr > (rows - 1) as f64 {
        return f64::NAN;
    }
    let (c0, r0) = (fc.floor() as usize, fr.floor() as usize);
    let (c1, r1) = ((c0 + 1).min(cols - 1), (r0 + 1).min(rows - 1));
    let (tx, ty) = (fc - c0 as f64, fr - r0 as f64);
    let d = r.data();
    let v = |i: usize, j: usize| d[[i, j]];
    (1.0 - ty) * ((1.0 - tx) * v(r0, c0) + tx * v(r0, c1))
        + ty * ((1.0 - tx) * v(r1, c0) + tx * v(r1, c1))
}

/// Fit `γ(h) = c₀ + c·(1 − exp(−3h²/a²))` to an empirical variogram by
/// weighted least squares (weights = pair counts). For a given range the
/// model is linear in (c₀, c), solved exactly with c₀, c ≥ 0; the range
/// is scanned on a fine log grid.
fn fit_nugget_gaussian(
    v: &crate::interpolation::EmpiricalVariogram,
    max_lag: f64,
) -> Result<crate::interpolation::FittedVariogram> {
    use crate::interpolation::{FittedVariogram, VariogramModel};
    let obs: Vec<(f64, f64, f64)> = v
        .lags
        .iter()
        .zip(&v.semivariance)
        .zip(&v.pair_counts)
        .filter(|((h, g), n)| h.is_finite() && g.is_finite() && **n > 0)
        .map(|((h, g), n)| (*h, *g, *n as f64))
        .collect();
    if obs.len() < 3 {
        return Err(Error::Algorithm(
            "too few variogram lags with pairs to fit a model".into(),
        ));
    }
    // Weighted LS of g ≈ c0·1 + c·f for fixed f(h); non-negativity by
    // falling back to the one-parameter fits.
    let solve = |f: &dyn Fn(f64) -> f64| -> (f64, f64, f64) {
        let (mut sw, mut sf, mut sg, mut sff, mut sfg) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(h, g, w) in &obs {
            let x = f(h);
            sw += w;
            sf += w * x;
            sg += w * g;
            sff += w * x * x;
            sfg += w * x * g;
        }
        let den = sw * sff - sf * sf;
        let mut cands = vec![];
        if den.abs() > 1e-15 {
            let c = (sw * sfg - sf * sg) / den;
            let c0 = (sg - c * sf) / sw;
            if c >= 0.0 && c0 >= 0.0 {
                cands.push((c0, c));
            }
        }
        cands.push((sg / sw, 0.0)); // pure nugget
        if sff > 0.0 {
            cands.push((0.0, (sfg / sff).max(0.0))); // no nugget
        }
        cands
            .into_iter()
            .map(|(c0, c)| {
                let rss: f64 = obs
                    .iter()
                    .map(|&(h, g, w)| w * (g - c0 - c * f(h)).powi(2))
                    .sum();
                (c0, c, rss)
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .expect("at least one candidate")
    };
    let h_min = obs.iter().map(|o| o.0).fold(f64::MAX, f64::min).max(1e-9);
    let (lo, hi) = ((h_min * 0.5).ln(), (2.0 * max_lag).ln());
    let mut best = (0.0, 0.0, f64::INFINITY, h_min);
    for i in 0..=400 {
        let a = (lo + (hi - lo) * i as f64 / 400.0).exp();
        let f = move |h: f64| 1.0 - (-3.0 * h * h / (a * a)).exp();
        let (c0, c, rss) = solve(&f);
        if rss < best.2 {
            best = (c0, c, rss, a);
        }
    }
    let (c0, c, rss, a) = best;
    Ok(FittedVariogram {
        model: VariogramModel::Gaussian,
        nugget: c0,
        sill: c0 + c,
        range: a,
        partial_sill: c,
        rss,
    })
}

/// Estimate the DEM error model from control data: `reference` holds
/// points (in the DEM's CRS) whose `value` is the true elevation (GNSS,
/// LiDAR ground returns).
///
/// The DEM is interpolated bilinearly at each point and `dh = DEM − ref`.
/// Then, after removing the median bias:
/// 1. **Heteroscedasticity**: the NMAD of `dh` in equal-count slope
///    classes is fitted as `sd = a + b · tan(slope)` (weighted least
///    squares, `b ≥ 0`), giving the per-cell `sd_map` (Hugonnet et al.
///    2022 bin dispersion by terrain attributes the same way).
/// 2. **Spatial correlation**: `dh / sd` is standardized and its empirical
///    variogram fitted with a nugget plus a Gaussian structure, the
///    covariance of [`error_field`], so the result feeds [`monte_carlo`]
///    directly (`sd_map` + `correlation`).
#[allow(clippy::field_reassign_with_default)]
pub fn fit_error_model(
    dem: &Raster<f64>,
    reference: &[crate::interpolation::SamplePoint],
    params: &ErrorFitParams,
) -> Result<FittedError> {
    use crate::interpolation::{SamplePoint, VariogramParams, empirical_variogram};
    let dem = derive(dem, &Derivative::Elevation)?; // nodata → NaN
    let mut sp = SlopeParams::default();
    sp.units = SlopeUnits::Degrees;
    let slope_r = slope(&dem, sp)?;

    // dh and slope at every usable point.
    let mut pts: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(reference.len()); // x, y, dh, slope°
    for p in reference {
        if !p.value.is_finite() {
            continue;
        }
        let z = bilinear_at(&dem, p.x, p.y);
        let s = bilinear_at(&slope_r, p.x, p.y);
        if z.is_finite() && s.is_finite() {
            pts.push((p.x, p.y, z - p.value, s));
        }
    }
    let n = pts.len();
    let needed = 10 * params.slope_bins.max(1);
    if n < needed.max(50) {
        return Err(Error::Algorithm(format!(
            "only {n} control points fall on valid DEM cells; at least {} are needed",
            needed.max(50)
        )));
    }
    let dh_all: Vec<f64> = pts.iter().map(|p| p.2).collect();
    let bias = median(&dh_all);
    for p in &mut pts {
        p.2 -= bias;
    }
    let dh: Vec<f64> = pts.iter().map(|p| p.2).collect();
    let nmad_all = nmad(&dh);

    // 1. NMAD by equal-count slope classes, then a + b·tan(slope).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| pts[i].3.total_cmp(&pts[j].3));
    let k = params.slope_bins.max(1);
    let mut bins = Vec::with_capacity(k);
    for b in 0..k {
        let idx = &order[b * n / k..(b + 1) * n / k];
        if idx.is_empty() {
            continue;
        }
        let d: Vec<f64> = idx.iter().map(|&i| pts[i].2).collect();
        let s: Vec<f64> = idx.iter().map(|&i| pts[i].3).collect();
        bins.push(SlopeBin {
            slope_deg: median(&s),
            nmad: nmad(&d),
            count: idx.len(),
        });
    }
    let (sw, sx, sy, sxx, sxy) = bins.iter().fold((0.0, 0.0, 0.0, 0.0, 0.0), |a, b| {
        let w = b.count as f64;
        let x = b.slope_deg.to_radians().tan();
        (
            a.0 + w,
            a.1 + w * x,
            a.2 + w * b.nmad,
            a.3 + w * x * x,
            a.4 + w * x * b.nmad,
        )
    });
    let den = sw * sxx - sx * sx;
    let (mut a, mut b) = if den.abs() > 1e-12 {
        let b = (sw * sxy - sx * sy) / den;
        ((sy - b * sx) / sw, b)
    } else {
        (sy / sw, 0.0)
    };
    if b < 0.0 {
        // Error that falls with slope is not physical: keep it uniform.
        b = 0.0;
        a = sy / sw;
    }
    // A non-positive intercept would zero the error on flat ground.
    let floor = 0.1 * nmad_all.max(1e-6);
    if a < floor {
        a = floor;
    }
    let mut sd_map = slope_r.clone();
    ndarray::Zip::from(sd_map.data_mut())
        .and(dem.data())
        .for_each(|v, &z| {
            *v = if !z.is_finite() {
                f64::NAN
            } else if v.is_finite() {
                a + b * v.to_radians().tan()
            } else {
                a
            };
        });
    sd_map.set_nodata(Some(f64::NAN));

    // 2. Variogram of the standardized differences.
    let mut std_pts: Vec<SamplePoint> = pts
        .iter()
        .map(|&(x, y, d, s)| SamplePoint {
            x,
            y,
            value: d / (a + b * s.to_radians().tan()),
        })
        .collect();
    if std_pts.len() > params.max_variogram_points {
        // Deterministic subsample: keep the points with the smallest hash.
        let mut keyed: Vec<(u64, SamplePoint)> = std_pts
            .into_iter()
            .enumerate()
            .map(|(i, p)| (mix(i as u64 ^ 0x5EED), p))
            .collect();
        keyed.sort_by_key(|(h, _)| *h);
        keyed.truncate(params.max_variogram_points);
        std_pts = keyed.into_iter().map(|(_, p)| p).collect();
    }
    let max_lag = match params.max_lag {
        Some(m) => m,
        None => {
            let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for p in &std_pts {
                x0 = x0.min(p.x);
                x1 = x1.max(p.x);
                y0 = y0.min(p.y);
                y1 = y1.max(p.y);
            }
            ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt() / 3.0
        }
    };
    let mut vp = VariogramParams::default();
    vp.n_lags = params.n_lags.max(3);
    vp.max_lag = Some(max_lag);
    let variogram = empirical_variogram(&std_pts, vp)?;
    let fit = fit_nugget_gaussian(&variogram, max_lag)?;
    let mut components = vec![];
    if fit.nugget > 0.0 {
        components.push(ErrorComponent {
            sd: fit.nugget.sqrt(),
            range: 0.0,
        });
    }
    if fit.partial_sill > 0.0 {
        components.push(ErrorComponent {
            sd: fit.partial_sill.sqrt(),
            range: fit.range,
        });
    }
    if components.is_empty() {
        components.push(ErrorComponent {
            sd: 1.0,
            range: 0.0,
        });
    }
    Ok(FittedError {
        n_points: n,
        bias,
        nmad: nmad_all,
        sd_intercept: a,
        sd_slope_coef: b,
        bins,
        sd_map,
        correlation: ErrorModel { components },
        variogram,
        variogram_fit: fit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;
    use surtgis_core::crs::CRS;

    fn grid(rows: usize, cols: usize, cell: f64, f: impl Fn(usize, usize) -> f64) -> Raster<f64> {
        let mut r = Raster::<f64>::new(rows, cols);
        r.set_transform(GeoTransform::new(500_000.0, 6_300_000.0, cell, -cell));
        r.set_crs(Some(CRS::from_epsg(32719)));
        for i in 0..rows {
            for j in 0..cols {
                r.data_mut()[[i, j]] = f(i, j);
            }
        }
        r
    }

    #[test]
    fn uncorrelated_field_has_the_requested_variance() {
        let m = ErrorModel::single(2.0, 0.0);
        let f = error_field(300, 300, 30.0, &m, 7, 0).unwrap();
        let n = f.len() as f64;
        let mean = f.sum() / n;
        let var = f.mapv(|v| (v - mean).powi(2)).sum() / (n - 1.0);
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var.sqrt() - 2.0).abs() < 0.03, "sd {}", var.sqrt());
    }

    #[test]
    fn correlated_field_follows_the_gaussian_covariance() {
        // range 600 m on 30 m cells: correlation exp(-3 (h/600)²).
        let m = ErrorModel::single(1.5, 600.0);
        let (rows, cols) = (400, 400);
        let mut sd_sum = 0.0;
        let lags = [0usize, 5, 10, 20, 30];
        let mut corr = vec![0.0; lags.len()];
        let reps = 6;
        for rep in 0..reps {
            let f = error_field(rows, cols, 30.0, &m, 11, rep).unwrap();
            let n = f.len() as f64;
            let mean = f.sum() / n;
            let var = f.mapv(|v| (v - mean).powi(2)).sum() / n;
            sd_sum += var.sqrt();
            for (li, &lag) in lags.iter().enumerate() {
                let mut s = 0.0;
                let mut c = 0usize;
                for i in 0..rows {
                    for j in 0..cols - lag {
                        s += (f[[i, j]] - mean) * (f[[i, j + lag]] - mean);
                        c += 1;
                    }
                }
                corr[li] += s / c as f64 / var / reps as f64;
            }
        }
        let sd = sd_sum / reps as f64;
        assert!((sd - 1.5).abs() < 0.15, "sd {sd}");
        for (li, &lag) in lags.iter().enumerate() {
            let h = lag as f64 * 30.0;
            let want = (-3.0 * (h / 600.0).powi(2)).exp();
            assert!(
                (corr[li] - want).abs() < 0.08,
                "lag {h} m: corr {} vs {want}",
                corr[li]
            );
        }
    }

    #[test]
    fn fields_are_deterministic_per_seed_and_differ_across_realizations() {
        let m = ErrorModel {
            components: vec![
                ErrorComponent {
                    sd: 1.0,
                    range: 0.0,
                },
                ErrorComponent {
                    sd: 2.0,
                    range: 300.0,
                },
            ],
        };
        let a = error_field(50, 60, 30.0, &m, 3, 4).unwrap();
        let b = error_field(50, 60, 30.0, &m, 3, 4).unwrap();
        let c = error_field(50, 60, 30.0, &m, 3, 5).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    /// Slope of a plane under uncorrelated error: Horn's dz/dx has
    /// variance 12 σ² / (8 Δ)², so for a plane tilted along x with
    /// gradient g the slope sd is ≈ σ_p / (1 + g²) radians.
    #[test]
    fn plane_slope_sd_matches_first_order_propagation() {
        let (cell, g, sigma) = (10.0, 0.2, 0.5);
        let dem = grid(60, 60, cell, |_, j| j as f64 * cell * g);
        let p = MonteCarloParams {
            error: ErrorModel::single(sigma, 0.0),
            realizations: 400,
            seed: 1,
            sd_map: None,
        };
        let st = monte_carlo(&dem, &Derivative::Slope, &p, None).unwrap();
        let sd_p = (12.0f64).sqrt() * sigma / (8.0 * cell);
        // q also perturbs slope, but only at second order here.
        let want = (sd_p / (1.0 + g * g)).to_degrees();
        let inner: Vec<f64> = (5..55)
            .flat_map(|i| (5..55).map(move |j| (i, j)))
            .map(|(i, j)| st.sd.data()[[i, j]])
            .collect();
        let got = inner.iter().sum::<f64>() / inner.len() as f64;
        assert!(
            (got - want).abs() / want < 0.05,
            "slope sd {got:.4}° vs first-order {want:.4}°"
        );
        let mean = st.mean.data()[[30, 30]];
        assert!((mean - g.atan().to_degrees()).abs() < 0.1, "mean {mean}");
    }

    #[test]
    fn sd_map_sets_the_error_magnitude_per_cell() {
        let dem = grid(80, 80, 30.0, |_, _| 500.0);
        // Left half sd 1 m, right half sd 3 m; the components only give
        // the correlation shape (their own sd is irrelevant).
        let sd = grid(80, 80, 30.0, |_, j| if j < 40 { 1.0 } else { 3.0 });
        let p = MonteCarloParams {
            error: ErrorModel {
                components: vec![
                    ErrorComponent {
                        sd: 5.0,
                        range: 0.0,
                    },
                    ErrorComponent {
                        sd: 5.0,
                        range: 150.0,
                    },
                ],
            },
            realizations: 300,
            seed: 9,
            sd_map: Some(sd),
        };
        let st = monte_carlo(&dem, &Derivative::Elevation, &p, None).unwrap();
        let mean_sd = |c0: usize, c1: usize| {
            let mut s = 0.0;
            for i in 0..80 {
                for j in c0..c1 {
                    s += st.sd.data()[[i, j]];
                }
            }
            s / (80 * (c1 - c0)) as f64
        };
        let (l, r) = (mean_sd(0, 40), mean_sd(40, 80));
        assert!((l - 1.0).abs() < 0.05, "left sd {l}");
        assert!((r - 3.0).abs() < 0.15, "right sd {r}");
    }

    /// Plant a known error model and recover it: bias 1.5 m, sd =
    /// 0.5 + 2·tan(slope), 30 % uncorrelated + 70 % Gaussian of range
    /// 600 m.
    #[test]
    fn fit_error_model_recovers_a_planted_model() {
        use crate::interpolation::SamplePoint;
        let (rows, cols, cell) = (300, 300, 20.0);
        // Hills with slopes from flat to ~40°.
        let dem = grid(rows, cols, cell, |i, j| {
            let (x, y) = (j as f64 * cell, i as f64 * cell);
            800.0 * (x / 1500.0).sin() * (y / 2100.0).cos() + 0.15 * x
        });
        let mut sp = SlopeParams::default();
        sp.units = SlopeUnits::Degrees;
        let s = slope(&dem, sp).unwrap();
        let (a, b, bias) = (0.5, 2.0, 1.5);
        let mut sd = s.clone();
        sd.data_mut().mapv_inplace(|v| {
            if v.is_finite() {
                a + b * v.to_radians().tan()
            } else {
                a
            }
        });
        let z = error_field(
            rows,
            cols,
            cell,
            &ErrorModel {
                components: vec![
                    ErrorComponent {
                        sd: 0.3f64.sqrt(),
                        range: 0.0,
                    },
                    ErrorComponent {
                        sd: 0.7f64.sqrt(),
                        range: 600.0,
                    },
                ],
            },
            42,
            0,
        )
        .unwrap();
        // Reference = DEM − bias − sd·z, sampled at cell centres on a
        // sparse lattice (as GNSS points would be).
        let gt = *dem.transform();
        let mut refs = vec![];
        for i in (5..rows - 5).step_by(3) {
            for j in (5..cols - 5).step_by(3) {
                let (x, y) = gt.pixel_to_geo(j, i);
                let e = sd.data()[[i, j]] * z[[i, j]];
                refs.push(SamplePoint {
                    x,
                    y,
                    value: dem.data()[[i, j]] - bias - e,
                });
            }
        }
        let f = fit_error_model(&dem, &refs, &ErrorFitParams::default()).unwrap();
        assert!((f.bias - bias).abs() < 0.1, "bias {}", f.bias);
        assert!((f.sd_intercept - a).abs() < 0.15, "a {}", f.sd_intercept);
        assert!((f.sd_slope_coef - b).abs() < 0.35, "b {}", f.sd_slope_coef);
        let total: f64 = f.correlation.components.iter().map(|c| c.sd * c.sd).sum();
        let nug = f
            .correlation
            .components
            .iter()
            .filter(|c| c.range == 0.0)
            .map(|c| c.sd * c.sd)
            .sum::<f64>()
            / total;
        let range = f
            .correlation
            .components
            .iter()
            .find(|c| c.range > 0.0)
            .map(|c| c.range)
            .unwrap_or(0.0);
        eprintln!(
            "planted bias 1.5 a 0.5 b 2.0 nugget 0.30 range 600 | fitted bias {:.3} a {:.3} b {:.3} nugget {nug:.3} range {range:.0} ({} points)",
            f.bias, f.sd_intercept, f.sd_slope_coef, f.n_points
        );
        assert!((nug - 0.3).abs() < 0.15, "nugget fraction {nug}");
        assert!((range - 600.0).abs() < 200.0, "range {range}");
    }

    #[test]
    fn identical_ensemble_members_have_zero_spread() {
        let dem = grid(20, 20, 30.0, |i, j| (i * 3 + j * 5) as f64);
        let st = dem_ensemble(&[&dem, &dem, &dem], &Derivative::Slope).unwrap();
        let v = st.sd.data()[[10, 10]];
        assert!(v.abs() < 1e-12, "{v}");
        assert_eq!(st.count.data()[[10, 10]], 3.0);
    }

    #[test]
    fn ensemble_of_offset_dems_reports_the_offset_spread() {
        let a = grid(10, 10, 30.0, |_, _| 100.0);
        let b = grid(10, 10, 30.0, |_, _| 102.0);
        let c = grid(10, 10, 30.0, |_, _| 104.0);
        let st = dem_ensemble(&[&a, &b, &c], &Derivative::Elevation).unwrap();
        assert_eq!(st.mean.data()[[5, 5]], 102.0);
        assert!((st.sd.data()[[5, 5]] - 2.0).abs() < 1e-12);
        assert_eq!(st.min.data()[[5, 5]], 100.0);
        assert_eq!(st.max.data()[[5, 5]], 104.0);
    }

    #[test]
    fn aspect_is_averaged_on_the_circle() {
        let mut acc = Accumulator::new(1, 1, true);
        for v in [350.0, 10.0] {
            let mut r = Raster::<f64>::new(1, 1);
            r.data_mut()[[0, 0]] = v;
            acc.add(&r).unwrap();
        }
        let like = Raster::<f64>::new(1, 1);
        let st = acc.finish(&like);
        let m = st.mean.data()[[0, 0]];
        assert!(m < 1e-9 || (360.0 - m) < 1e-9, "circular mean {m}");
        assert!(st.sd.data()[[0, 0]] < 11.0);
    }

    #[test]
    fn streams_mean_is_a_probability() {
        let dem = grid(40, 40, 30.0, |i, j| {
            1000.0 - i as f64 * 5.0 + (j as f64 - 20.0).abs() * 2.0
        });
        let p = MonteCarloParams {
            error: ErrorModel::single(1.0, 90.0),
            realizations: 8,
            seed: 2,
            sd_map: None,
        };
        let st = monte_carlo(&dem, &Derivative::Streams { threshold: 20.0 }, &p, None).unwrap();
        assert!(
            st.mean
                .data()
                .iter()
                .filter(|v| v.is_finite())
                .all(|&v| (0.0..=1.0).contains(&v))
        );
        // The valley axis is a channel in every realization.
        assert_eq!(st.mean.data()[[38, 20]], 1.0);
    }

    #[test]
    fn geographic_dems_are_refused() {
        let mut dem = grid(10, 10, 0.0003, |_, _| 1.0);
        dem.set_crs(Some(CRS::from_epsg(4326)));
        let p = MonteCarloParams {
            error: ErrorModel::single(1.0, 0.0),
            realizations: 2,
            seed: 0,
            sd_map: None,
        };
        assert!(monte_carlo(&dem, &Derivative::Slope, &p, None).is_err());
    }
}
