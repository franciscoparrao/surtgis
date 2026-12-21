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

    /// Rows of context a block needs on each side to compute this
    /// derivative exactly (a 3×3 window needs 1); `None` for derivatives
    /// that depend on the whole flow network (flow accumulation, streams,
    /// TWI, HAND), which cannot be computed by blocks.
    pub fn halo(&self) -> Option<usize> {
        match self {
            Derivative::Elevation => Some(0),
            Derivative::Slope | Derivative::Aspect | Derivative::Curvature(_) => Some(1),
            _ => None,
        }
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
fn normal_at(stream: u64, i: i64, j: i64) -> f64 {
    // Global cell coordinates, possibly negative (kernel padding): two
    // chained bijective mixes, so (i, j) pairs never alias by construction
    // of the bit layout.
    let h = mix(mix(stream ^ i as u64) ^ j as u64);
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
    error_field_window(0, 0, rows, cols, cell, model, seed, realization)
}

/// The window `[row0, row0 + rows) × [col0, col0 + cols)` of the error
/// field of the whole grid: noise is a function of global cell
/// coordinates, so a window equals the same cells of [`error_field`] bit
/// for bit, and a raster processed by blocks gets the same realizations.
#[allow(clippy::too_many_arguments)]
pub fn error_field_window(
    row0: i64,
    col0: i64,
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
                        *v += sd * normal_at(stream, row0 + i as i64, col0 + j as i64);
                    }
                });
            continue;
        }
        let k = unit_variance_kernel(s);
        let r = k.len() / 2;
        let ri = r as i64;
        let (pr, pc) = (rows + 2 * r, cols + 2 * r);
        // Horizontal pass over padded white noise: (pr × cols), padded row
        // p is global row row0 − r + p, padded column q global col0 − r + q.
        let mut tmp = vec![0.0f64; pr * cols];
        tmp.par_chunks_mut(cols.max(1))
            .enumerate()
            .for_each(|(p, out)| {
                let gi = row0 - ri + p as i64;
                let noise: Vec<f64> = (0..pc)
                    .map(|q| normal_at(stream, gi, col0 - ri + q as i64))
                    .collect();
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
        self.add_rows(r, 0)
    }

    /// Fold rows `start .. start + rows` of a taller realization in (a
    /// block with halo rows above and below).
    pub fn add_rows(&mut self, r: &Raster<f64>, start: usize) -> Result<()> {
        let (rr, rc) = r.shape();
        if rc != self.cols || start + self.rows > rr {
            return Err(Error::Algorithm(format!(
                "block {rr}×{rc} cannot supply rows {start}..{} of width {}",
                start + self.rows,
                self.cols
            )));
        }
        let all = r
            .data()
            .as_slice()
            .ok_or_else(|| Error::Algorithm("raster data must be contiguous".into()))?;
        let data = &all[start * rc..(start + self.rows) * rc];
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
    progress: Option<&mut dyn FnMut(usize)>,
) -> Result<UncertaintyStats> {
    let rows = dem.shape().0;
    monte_carlo_block(dem, 0, 0, rows, derivative, params, progress)
}

/// [`monte_carlo`] on one block of a larger DEM, for bounded-memory
/// processing.
///
/// `block` holds rows `block_row0 ..` of the full DEM (its transform must
/// be that of the block), including `derivative.halo()` rows of context
/// above and below where the full DEM has them; the statistics are those
/// of the `center_rows` rows starting at local row `center_start`.
/// Because the error field is a function of global cell coordinates, the
/// result equals the same rows of [`monte_carlo`] on the whole DEM bit for
/// bit. `params.sd_map`, if any, must be on the block's grid. Derivatives
/// without a halo (flow-based ones) need the whole DEM: `block` must be
/// all of it.
pub fn monte_carlo_block(
    block: &Raster<f64>,
    block_row0: usize,
    center_start: usize,
    center_rows: usize,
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
    if block.crs().is_some_and(|c| c.is_geographic()) || crate::terrain::looks_like_degrees(block) {
        return Err(Error::Algorithm(
            "Monte Carlo needs a projected DEM: error ranges are in map units \
             (reproject to UTM or similar first)"
                .into(),
        ));
    }
    let gt = block.transform();
    let (cw, ch) = (gt.pixel_width.abs(), gt.pixel_height.abs());
    if (cw - ch).abs() > 1e-6 * cw.max(ch) {
        return Err(Error::Algorithm(format!(
            "Monte Carlo needs square cells, got {cw} × {ch}"
        )));
    }
    let (rows, cols) = block.shape();
    if center_start + center_rows > rows {
        return Err(Error::Algorithm(format!(
            "center rows {center_start}..{} exceed the block's {rows} rows",
            center_start + center_rows
        )));
    }
    let sd_map = match &params.sd_map {
        Some(m) => {
            surtgis_core::raster::check_aligned(&[block, m])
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
    let base = derive(block, &Derivative::Elevation)?;
    let mut acc = Accumulator::new(center_rows, cols, derivative.is_circular());
    for k in 0..params.realizations {
        let noise = error_field_window(
            block_row0 as i64,
            0,
            rows,
            cols,
            cw,
            &params.error,
            params.seed,
            k as u64,
        )?;
        let mut real = base.clone();
        match &sd_map {
            Some(m) => ndarray::Zip::from(real.data_mut())
                .and(&noise)
                .and(m.data())
                .for_each(|z, e, s| *z += e * s),
            None => real.data_mut().zip_mut_with(&noise, |z, e| *z += e),
        }
        let d = derive(&real, derivative)?;
        acc.add_rows(&d, center_start)?;
        if let Some(p) = progress.as_mut() {
            p(k + 1);
        }
    }
    Ok(acc.finish(&center_like(block, center_start, center_rows)))
}

/// A raster carrying the metadata (CRS, transform shifted down by
/// `start` rows) of rows `start .. start + rows` of `block`.
fn center_like(block: &Raster<f64>, start: usize, rows: usize) -> Raster<f64> {
    let cols = block.shape().1;
    let mut like = block.with_same_meta::<f64>(rows, cols);
    let mut gt = *block.transform();
    gt.origin_y += start as f64 * gt.pixel_height;
    gt.origin_x += start as f64 * gt.row_rotation;
    like.set_transform(gt);
    like
}

/// [`dem_ensemble`] on one block: every member holds the same rows of
/// its co-registered DEM (with `derivative.halo()` rows of context), and
/// the statistics are those of the `center_rows` rows from `center_start`.
pub fn dem_ensemble_block(
    blocks: &[&Raster<f64>],
    center_start: usize,
    center_rows: usize,
    derivative: &Derivative,
) -> Result<UncertaintyStats> {
    if blocks.len() < 2 {
        return Err(Error::Algorithm("an ensemble needs at least 2 DEMs".into()));
    }
    surtgis_core::raster::check_aligned(blocks)?;
    let cols = blocks[0].shape().1;
    if center_start + center_rows > blocks[0].shape().0 {
        return Err(Error::Algorithm("center rows exceed the block".into()));
    }
    let mut acc = Accumulator::new(center_rows, cols, derivative.is_circular());
    for b in blocks {
        acc.add_rows(&derive(b, derivative)?, center_start)?;
    }
    Ok(acc.finish(&center_like(blocks[0], center_start, center_rows)))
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
    /// Second explanatory variable of the error sd, aligned with the DEM
    /// (e.g. canopy or building height, sub-cell roughness): the sd is
    /// then `a + b·tan(slope) + c·x`, fitted on slope × `x` classes.
    pub bin_by: Option<Raster<f64>>,
    /// Classes of `bin_by` within each slope class.
    pub by_bins: usize,
}

impl Default for ErrorFitParams {
    fn default() -> Self {
        Self {
            slope_bins: 10,
            n_lags: 15,
            max_lag: None,
            max_variogram_points: 4000,
            bin_by: None,
            by_bins: 5,
        }
    }
}

/// One slope class of the heteroscedasticity fit.
#[derive(Debug, Clone, Copy)]
pub struct SlopeBin {
    /// Median slope of the class, degrees.
    pub slope_deg: f64,
    /// Median of the `bin_by` variable in the class (NaN without one).
    pub by_value: f64,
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
    /// Coefficient `c` of the `bin_by` variable (metres per unit of it;
    /// 0 without one).
    pub sd_by_coef: f64,
    /// Count-weighted RMS of the class NMADs around the fitted sd, metres
    /// (how well the sd model explains the dispersion).
    pub fit_rmse: f64,
    /// Points dropped because `bin_by` had no value there.
    pub dropped_no_by: usize,
    /// Factor applied to the class fit so that `dh / sd` has NMAD 1 over
    /// all points (`a`, `b`, `c` above already include it).
    pub scale: f64,
    /// Calibration by `bin_by` class (equal-count over all points): the
    /// class median of the variable and the NMAD of `dh / sd` there. A
    /// well-specified sd model gives values near 1 in every class.
    /// Empty without `bin_by`.
    pub calibration_by: Vec<(f64, f64)>,
    /// The same calibration for a slope-only sd model fitted on the same
    /// points (`a' + b'·tan(slope)`), to judge what `bin_by` adds.
    pub calibration_by_slope_only: Vec<(f64, f64)>,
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

/// Count-weighted least squares of `y ≈ a + b·t + c·x` over rows
/// `(w, t, x, y)`, with `b, c ≥ 0` (an error that shrinks with slope or
/// with canopy height is not physical): terms that come out negative are
/// dropped and the rest refitted. Without `use_x`, `c = 0`.
fn fit_sd_model(rows: &[(f64, f64, f64, f64)], use_x: bool) -> (f64, f64, f64) {
    // Solve the normal equations for the active columns (1, t, x).
    let solve = |use_t: bool, use_x: bool| -> Option<(f64, f64, f64)> {
        let cols: Vec<usize> = [Some(0), use_t.then_some(1), use_x.then_some(2)]
            .into_iter()
            .flatten()
            .collect();
        let k = cols.len();
        let mut m = vec![vec![0.0f64; k + 1]; k];
        for &(w, t, x, y) in rows {
            let f = [1.0, t, x];
            for (r, &ci) in cols.iter().enumerate() {
                for (q, &cj) in cols.iter().enumerate() {
                    m[r][q] += w * f[ci] * f[cj];
                }
                m[r][k] += w * f[ci] * y;
            }
        }
        // Gaussian elimination with partial pivoting.
        for col in 0..k {
            let piv = (col..k).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))?;
            if m[piv][col].abs() < 1e-12 {
                return None;
            }
            m.swap(col, piv);
            for r in 0..k {
                if r != col {
                    let f = m[r][col] / m[col][col];
                    for q in col..=k {
                        m[r][q] -= f * m[col][q];
                    }
                }
            }
        }
        let mut beta = [0.0; 3];
        for (r, &ci) in cols.iter().enumerate() {
            beta[ci] = m[r][k] / m[r][r];
        }
        Some((beta[0], beta[1], beta[2]))
    };
    let mean = {
        let (sw, sy) = rows
            .iter()
            .fold((0.0, 0.0), |a, r| (a.0 + r.0, a.1 + r.0 * r.3));
        if sw > 0.0 { sy / sw } else { 0.0 }
    };
    let (mut use_t, mut use_x) = (true, use_x);
    loop {
        match solve(use_t, use_x) {
            Some((a, b, c)) => {
                if use_t && b < 0.0 && (!use_x || b <= c) {
                    use_t = false;
                } else if use_x && c < 0.0 {
                    use_x = false;
                } else if use_t && b < 0.0 {
                    use_t = false;
                } else {
                    return (a, b.max(0.0), c.max(0.0));
                }
            }
            None if use_x => use_x = false,
            None if use_t => use_t = false,
            None => return (mean, 0.0, 0.0),
        }
    }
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

    let by = match &params.bin_by {
        Some(r) => {
            surtgis_core::raster::check_aligned(&[&dem, r]).map_err(|e| {
                Error::Algorithm(format!("bin_by raster is not on the DEM grid: {e}"))
            })?;
            Some(derive(r, &Derivative::Elevation)?) // nodata → NaN
        }
        None => None,
    };

    // dh, slope and the covariate at every usable point.
    // (x, y, dh, slope°, covariate)
    let mut pts: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(reference.len());
    let mut dropped_no_by = 0usize;
    for p in reference {
        if !p.value.is_finite() {
            continue;
        }
        let z = bilinear_at(&dem, p.x, p.y);
        let s = bilinear_at(&slope_r, p.x, p.y);
        if z.is_finite() && s.is_finite() {
            let c = match &by {
                Some(r) => bilinear_at(r, p.x, p.y),
                None => 0.0,
            };
            if c.is_finite() {
                pts.push((p.x, p.y, z - p.value, s, c));
            } else {
                dropped_no_by += 1;
            }
        }
    }
    let n = pts.len();
    let kx = if by.is_some() {
        params.by_bins.max(1)
    } else {
        1
    };
    let needed = 10 * params.slope_bins.max(1) * kx;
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

    // 1. NMAD in equal-count slope classes (and, with a covariate,
    //    equal-count covariate classes within each), then
    //    sd = a + b·tan(slope) [+ c·x] by count-weighted least squares.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| pts[i].3.total_cmp(&pts[j].3));
    let k = params.slope_bins.max(1);
    let mut bins = Vec::with_capacity(k * kx);
    for b in 0..k {
        let mut idx = order[b * n / k..(b + 1) * n / k].to_vec();
        idx.sort_by(|&i, &j| pts[i].4.total_cmp(&pts[j].4));
        let m = idx.len();
        for c in 0..kx {
            let cell = &idx[c * m / kx..(c + 1) * m / kx];
            if cell.len() < 5 {
                continue;
            }
            let d: Vec<f64> = cell.iter().map(|&i| pts[i].2).collect();
            let sl: Vec<f64> = cell.iter().map(|&i| pts[i].3).collect();
            let cv: Vec<f64> = cell.iter().map(|&i| pts[i].4).collect();
            bins.push(SlopeBin {
                slope_deg: median(&sl),
                by_value: if by.is_some() { median(&cv) } else { f64::NAN },
                nmad: nmad(&d),
                count: cell.len(),
            });
        }
    }
    let rows: Vec<(f64, f64, f64, f64)> = bins
        .iter()
        .map(|b| {
            let x = if b.by_value.is_finite() {
                b.by_value
            } else {
                0.0
            };
            (b.count as f64, b.slope_deg.to_radians().tan(), x, b.nmad)
        })
        .collect();
    let (mut a, mut b, mut c) = fit_sd_model(&rows, by.is_some());
    // A non-positive intercept would zero the error on flat bare ground.
    let floor = 0.1 * nmad_all.max(1e-6);
    if a < floor {
        a = floor;
    }
    let fit_rmse = {
        let (sw, se) = rows.iter().fold((0.0, 0.0), |acc, &(w, t, x, y)| {
            let e = y - (a + b * t + c * x);
            (acc.0 + w, acc.1 + w * e * e)
        });
        (se / sw).sqrt()
    };
    // Class NMADs are smaller than the NMAD of the mixture they come from,
    // so the fitted sd alone would understate the total dispersion that
    // Monte Carlo simulates. Rescale it so that dh / sd has NMAD 1 over
    // all points.
    let scale_to_unit = |a: f64, b: f64, c: f64| {
        let z: Vec<f64> = pts
            .iter()
            .map(|p| p.2 / (a + b * p.3.to_radians().tan() + c * p.4))
            .collect();
        let s = nmad(&z);
        if s.is_finite() && s > 0.0 { s } else { 1.0 }
    };
    let scale = scale_to_unit(a, b, c);
    (a, b, c) = (a * scale, b * scale, c * scale);
    let sd_at = |s_deg: f64, x: f64| a + b * s_deg.to_radians().tan() + c * x;
    // Cells without a covariate value use its median at the points.
    let x_fill = if by.is_some() {
        median(&pts.iter().map(|p| p.4).collect::<Vec<_>>())
    } else {
        0.0
    };
    let calibrate = |sd: &dyn Fn(f64, f64) -> f64| -> Vec<(f64, f64)> {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&i, &j| pts[i].4.total_cmp(&pts[j].4));
        (0..kx)
            .map(|c| {
                let cell = &idx[c * n / kx..(c + 1) * n / kx];
                let cv: Vec<f64> = cell.iter().map(|&i| pts[i].4).collect();
                let z: Vec<f64> = cell
                    .iter()
                    .map(|&i| pts[i].2 / sd(pts[i].3, pts[i].4))
                    .collect();
                (median(&cv), nmad(&z))
            })
            .collect()
    };
    let (calibration_by, calibration_by_slope_only) = if by.is_some() {
        // Slope-only reference model on the same points (1-D slope classes).
        let rows1: Vec<(f64, f64, f64, f64)> = (0..k)
            .filter_map(|b| {
                let idx = &order[b * n / k..(b + 1) * n / k];
                (!idx.is_empty()).then(|| {
                    let d: Vec<f64> = idx.iter().map(|&i| pts[i].2).collect();
                    let sl: Vec<f64> = idx.iter().map(|&i| pts[i].3).collect();
                    (
                        idx.len() as f64,
                        median(&sl).to_radians().tan(),
                        0.0,
                        nmad(&d),
                    )
                })
            })
            .collect();
        let (a1, b1, _) = fit_sd_model(&rows1, false);
        let a1 = a1.max(floor);
        let s1 = scale_to_unit(a1, b1, 0.0);
        let (a1, b1) = (a1 * s1, b1 * s1);
        (
            calibrate(&|s_deg, x| sd_at(s_deg, x)),
            calibrate(&|s_deg, _| a1 + b1 * s_deg.to_radians().tan()),
        )
    } else {
        (vec![], vec![])
    };
    let mut sd_map = slope_r.clone();
    {
        let cov = by.as_ref().map(|r| r.data());
        let zdata = dem.data();
        for ((i, j), v) in sd_map.data_mut().indexed_iter_mut() {
            let z = zdata[[i, j]];
            if !z.is_finite() {
                *v = f64::NAN;
                continue;
            }
            let s_deg = if v.is_finite() { *v } else { 0.0 };
            let x = cov
                .map(|d| d[[i, j]])
                .filter(|x| x.is_finite())
                .unwrap_or(x_fill);
            *v = sd_at(s_deg, x);
        }
    }
    sd_map.set_nodata(Some(f64::NAN));

    // 2. Variogram of the standardized differences.
    let mut std_pts: Vec<SamplePoint> = pts
        .iter()
        .map(|&(x, y, d, s, cv)| SamplePoint {
            x,
            y,
            value: d / sd_at(s, cv),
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
        sd_by_coef: c,
        fit_rmse,
        dropped_no_by,
        scale,
        calibration_by,
        calibration_by_slope_only,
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
    /// 600 m. A single realization over ~10 ranges per side gives a noisy
    /// variogram, so the check is on the median over 9 seeds.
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
        let model = ErrorModel {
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
        };
        let gt = *dem.transform();
        let mut est: Vec<[f64; 5]> = vec![];
        for seed in 40..49u64 {
            let z = error_field(rows, cols, cell, &model, seed, 0).unwrap();
            // Reference = DEM − bias − sd·z, sampled at cell centres on a
            // sparse lattice (as GNSS points would be).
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
            est.push([f.bias, f.sd_intercept, f.sd_slope_coef, nug, range]);
        }
        let med = |k: usize| median(&est.iter().map(|e| e[k]).collect::<Vec<_>>());
        let (mb, ma, mbb, mn, mr) = (med(0), med(1), med(2), med(3), med(4));
        eprintln!(
            "planted bias 1.5 a 0.5 b 2.0 nugget 0.30 range 600 | median over 9 seeds: bias {mb:.3} a {ma:.3} b {mbb:.3} nugget {mn:.3} range {mr:.0}"
        );
        assert!((mb - bias).abs() < 0.1, "bias {mb}");
        assert!((ma - a).abs() < 0.15, "a {ma}");
        assert!((mbb - b).abs() < 0.35, "b {mbb}");
        assert!((mn - 0.3).abs() < 0.1, "nugget fraction {mn}");
        assert!((mr - 600.0).abs() < 120.0, "range {mr}");
    }

    /// A second variable (a "canopy height" from 0 to 20 m) that raises
    /// the error: sd = 0.5 + 2·tan(slope) + 0.15·h. `bin_by` must recover
    /// `c` and explain the dispersion better than slope alone.
    #[test]
    fn fit_error_model_recovers_a_covariate_term() {
        use crate::interpolation::SamplePoint;
        let (rows, cols, cell) = (300, 300, 20.0);
        let dem = grid(rows, cols, cell, |i, j| {
            let (x, y) = (j as f64 * cell, i as f64 * cell);
            800.0 * (x / 1500.0).sin() * (y / 2100.0).cos() + 0.15 * x
        });
        // Canopy height unrelated to slope: a different spatial pattern.
        let canopy = grid(rows, cols, cell, |i, j| {
            10.0 + 10.0 * ((i as f64 / 23.0).sin() * (j as f64 / 31.0).cos())
        });
        let mut sp = SlopeParams::default();
        sp.units = SlopeUnits::Degrees;
        let s = slope(&dem, sp).unwrap();
        let z = error_field(rows, cols, cell, &ErrorModel::single(1.0, 0.0), 7, 0).unwrap();
        let gt = *dem.transform();
        let mut refs = vec![];
        for i in (5..rows - 5).step_by(2) {
            for j in (5..cols - 5).step_by(2) {
                let (x, y) = gt.pixel_to_geo(j, i);
                let sd =
                    0.5 + 2.0 * s.data()[[i, j]].to_radians().tan() + 0.15 * canopy.data()[[i, j]];
                refs.push(SamplePoint {
                    x,
                    y,
                    value: dem.data()[[i, j]] - sd * z[[i, j]],
                });
            }
        }
        let plain = fit_error_model(&dem, &refs, &ErrorFitParams::default()).unwrap();
        let canopy_copy = canopy.clone();
        let with = fit_error_model(
            &dem,
            &refs,
            &ErrorFitParams {
                bin_by: Some(canopy),
                ..Default::default()
            },
        )
        .unwrap();
        // Calibration of the slope-only model in the same canopy classes.
        let mut v: Vec<(f64, f64)> = refs
            .iter()
            .filter_map(|p| {
                let zz = bilinear_at(&dem, p.x, p.y);
                let sl = bilinear_at(&s, p.x, p.y);
                let h = bilinear_at(&canopy_copy, p.x, p.y);
                (zz.is_finite() && sl.is_finite() && h.is_finite()).then(|| {
                    let sd = plain.sd_intercept + plain.sd_slope_coef * sl.to_radians().tan();
                    (h, (zz - p.value - plain.bias) / sd)
                })
            })
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let nv = v.len();
        let plain_cal: Vec<f64> = (0..5)
            .map(|c| {
                let z: Vec<f64> = v[c * nv / 5..(c + 1) * nv / 5]
                    .iter()
                    .map(|p| p.1)
                    .collect();
                nmad(&z)
            })
            .collect();
        let with_cal: Vec<f64> = with.calibration_by.iter().map(|c| c.1).collect();
        let spread = |v: &[f64]| {
            v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)
        };
        let r2 = |v: &[f64]| {
            v.iter()
                .map(|x| (x * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        };
        eprintln!(
            "planted a 0.5 b 2.0 c 0.15 | fitted a {:.3} b {:.3} c {:.3}; standardized NMAD by canopy class: with {:?}, slope only {:?}",
            with.sd_intercept,
            with.sd_slope_coef,
            with.sd_by_coef,
            r2(&with_cal),
            r2(&plain_cal)
        );
        assert!(
            (with.sd_by_coef - 0.15).abs() < 0.04,
            "c {}",
            with.sd_by_coef
        );
        assert!(
            (with.sd_slope_coef - 2.0).abs() < 0.5,
            "b {}",
            with.sd_slope_coef
        );
        assert!(
            with_cal.iter().all(|v| (v - 1.0).abs() < 0.15),
            "{with_cal:?}"
        );
        assert!(spread(&with_cal) < 0.5 * spread(&plain_cal));
        assert_eq!(plain.sd_by_coef, 0.0);
    }

    /// Processing by blocks with a 1-row halo gives the whole-DEM result
    /// bit for bit (correlated noise is a function of global coordinates).
    #[test]
    fn blocks_equal_the_whole_dem_bit_for_bit() {
        let dem = grid(90, 70, 30.0, |i, j| {
            500.0 + 40.0 * ((i as f64) / 9.0).sin() * ((j as f64) / 7.0).cos() + 2.0 * i as f64
        });
        let p = MonteCarloParams {
            error: ErrorModel {
                components: vec![
                    ErrorComponent {
                        sd: 0.7,
                        range: 0.0,
                    },
                    ErrorComponent {
                        sd: 1.5,
                        range: 400.0,
                    },
                ],
            },
            realizations: 6,
            seed: 3,
            sd_map: None,
        };
        for d in [
            Derivative::Slope,
            Derivative::Aspect,
            Derivative::Curvature(CurvatureType::Plan),
            Derivative::Elevation,
        ] {
            let full = monte_carlo(&dem, &d, &p, None).unwrap();
            let halo = d.halo().unwrap();
            let (rows, cols) = dem.shape();
            let step = 17;
            let mut r0 = 0;
            while r0 < rows {
                let r1 = (r0 + step).min(rows);
                let (b0, b1) = (r0.saturating_sub(halo), (r1 + halo).min(rows));
                let mut block = dem.with_same_meta::<f64>(b1 - b0, cols);
                block
                    .data_mut()
                    .assign(&dem.data().slice(ndarray::s![b0..b1, ..]));
                let mut gt = *dem.transform();
                gt.origin_y += b0 as f64 * gt.pixel_height;
                block.set_transform(gt);
                let st = monte_carlo_block(&block, b0, r0 - b0, r1 - r0, &d, &p, None).unwrap();
                for (a, b) in [
                    (&st.mean, &full.mean),
                    (&st.sd, &full.sd),
                    (&st.count, &full.count),
                ] {
                    let fb = b.data().slice(ndarray::s![r0..r1, ..]);
                    for (x, y) in a.data().iter().zip(fb.iter()) {
                        assert!(
                            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                            "{d:?} rows {r0}..{r1}: {x} vs {y}"
                        );
                    }
                }
                assert_eq!(
                    st.mean.transform().origin_y,
                    full.mean.transform().origin_y + r0 as f64 * gt.pixel_height
                );
                r0 = r1;
            }
        }
    }

    #[test]
    fn flow_derivatives_have_no_halo() {
        assert_eq!(Derivative::Hand { threshold: 10.0 }.halo(), None);
        assert_eq!(Derivative::Streams { threshold: 10.0 }.halo(), None);
        assert_eq!(Derivative::Twi.halo(), None);
        assert_eq!(Derivative::Slope.halo(), Some(1));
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
