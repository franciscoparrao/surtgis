//! Multi-Resolution Valley Bottom Flatness (MRVBF) and Ridge Top Flatness (MRRTF)
//!
//! Gallant, J.C. & Dowling, T.I. (2003). A multiresolution index of valley
//! bottom flatness for mapping depositional areas. *Water Resources Research*
//! 39(12), 1347. doi:10.1029/2002WR001426
//!
//! Each step `L = 1, 2, ...` combines two fuzzy memberships:
//!
//! * flatness `F_L = 1 / (1 + (S_L / t_L)^n)` with the slope `S_L` in percent,
//!   `t_1 = 16 %` divided by `slope_reduction` (2) at every step and `n = 4`;
//! * lowness `PV_L = 1 / (1 + (PCTL_L / 0.4)^3)`, where `PCTL_L` is the
//!   fraction of cells in a circular neighbourhood that are lower than the
//!   centre cell (ridges use `PR_L = 1 / (1 + ((1 - PCTL_L) / 0.35)^3)`, the
//!   SAGA `T_PCTL_R` default).
//!
//! Flatness is carried across scales as the combined flatness
//! `CF_L = CF_(L-1) * F_L`, so a cell must be flat at every finer scale, and the
//! step value is the product `VF_L = CF_L * PV_L`. Steps are merged with the
//! soft weight
//!
//! ```text
//! W_L      = 1 - 1 / (1 + (VF_L / 0.4)^p_L),  p_L = ln((L - 0.5) / 0.1) / ln(1.5)
//! MRVBF_1  = VF_1
//! MRVBF_L  = W_L * (L - 1 + VF_L) + (1 - W_L) * MRVBF_(L-1)
//! ```
//!
//! (`p_2 = 6.68`). MRRTF is built the same way from `CF_L * PR_L`. Values
//! below 0.5 are not valley bottom; values around `L - 1 .. L` indicate a
//! valley bottom resolved at step `L` (Gallant & Dowling's classes).
//!
//! Resolution schedule, as in the paper: steps 1 and 2 use the input DEM with
//! a percentile radius of 3 and 6 cells. From step 3 on the DEM is aggregated
//! by a factor of 3 per step and the percentile radius stays at 6 (coarse)
//! cells; slope and percentile are interpolated bilinearly back to the input
//! grid before they enter `CF_L` and `VF_L`.
//!
//! Differences from the paper, kept small on purpose: the coarsening uses a
//! 3x3 block mean instead of the paper's Gaussian smoothing before
//! subsampling, slope is Horn's 3x3 gradient, and the iteration stops early
//! when the coarse grid would have fewer than 3 rows or columns.

use crate::maybe_rayon::*;
use ndarray::Array2;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

/// Lowness percentile threshold for valley bottoms (Gallant & Dowling 2003).
const T_PCTL_V: f64 = 0.4;
/// Highness percentile threshold for ridge tops (SAGA `T_PCTL_R` default).
const T_PCTL_R: f64 = 0.35;
/// Shape of the percentile membership function.
const P_PCTL: f64 = 3.0;
/// Threshold of the step weight `W_L`.
const T_WEIGHT: f64 = 0.4;

/// Parameters for MRVBF
#[derive(Debug, Clone)]
pub struct MrvbfParams {
    /// Initial slope threshold in percent (default 16%)
    pub initial_slope_threshold: f64,
    /// Slope reduction factor per step (default 2.0)
    pub slope_reduction: f64,
    /// Number of resolution steps (default 3). Steps 1-2 run at the input
    /// resolution; each later step coarsens the DEM by a factor of 3.
    pub steps: usize,
    /// Shape parameter of the slope flatness transformation (default 4.0)
    pub shape: f64,
}

impl Default for MrvbfParams {
    fn default() -> Self {
        Self {
            initial_slope_threshold: 16.0,
            slope_reduction: 2.0,
            steps: 3,
            shape: 4.0,
        }
    }
}

/// Compute MRVBF and MRRTF (Gallant & Dowling 2003).
///
/// Returns (MRVBF, MRRTF) rasters on the input grid. See the module
/// documentation for the equations.
///
/// MRVBF values: below 0.5 = not valley bottom; values between `L - 1` and
/// `L` (more exactly around `L - 0.5 .. L`) = valley bottom resolved at step
/// `L`, so larger values mean broader, flatter valleys. The output never
/// exceeds `steps`. MRRTF is the same for ridge tops. Nodata cells of the
/// input are NaN in both outputs.
///
/// # Arguments
/// * `dem` - Input DEM
/// * `params` - MRVBF parameters
pub fn mrvbf(dem: &Raster<f64>, params: MrvbfParams) -> Result<(Raster<f64>, Raster<f64>)> {
    if params.steps == 0 {
        return Err(Error::Algorithm("Steps must be > 0".into()));
    }

    let (rows, cols) = dem.shape();
    let cell_size = dem.cell_size();

    // Input DEM with every nodata cell as NaN.
    let base: Array2<f64> = dem
        .data()
        .mapv(|v| if dem.is_nodata(v) { f64::NAN } else { v });

    let mut vbf = Array2::from_elem((rows, cols), f64::NAN);
    let mut rtf = Array2::from_elem((rows, cols), f64::NAN);
    let mut cf = Array2::from_elem((rows, cols), 1.0_f64);

    // Grid used at the current step and its size relative to the input grid.
    let mut grid = base.clone();
    let mut grid_cs = cell_size;
    let mut factor = 1usize;
    let mut threshold = params.initial_slope_threshold;

    for level in 1..=params.steps {
        if level >= 2 {
            threshold /= params.slope_reduction;
        }
        if level >= 3 {
            let (gr, gc) = grid.dim();
            if gr.div_ceil(3) < 3 || gc.div_ceil(3) < 3 {
                break;
            }
            grid = aggregate3(&grid);
            grid_cs *= 3.0;
            factor *= 3;
        }
        let radius = if level == 1 { 3 } else { 6 };

        let slope = compute_slope_percent(&grid, grid_cs);
        let pctl = compute_percentile(&grid, radius);
        let (slope, pctl) = if factor == 1 {
            (slope, pctl)
        } else {
            (
                upsample_bilinear(&slope, rows, cols, factor),
                upsample_bilinear(&pctl, rows, cols, factor),
            )
        };

        let p_w = ((level as f64 - 0.5) / 0.1).ln() / 1.5_f64.ln();
        let offset = (level - 1) as f64;

        for r in 0..rows {
            for c in 0..cols {
                if base[(r, c)].is_nan() {
                    continue;
                }
                let s = slope[(r, c)];
                let pc = pctl[(r, c)];
                if s.is_nan() || pc.is_nan() {
                    continue;
                }
                let f = sigmoid(s, threshold, params.shape);
                cf[(r, c)] *= f;
                let vf = cf[(r, c)] * pctl_membership(pc, T_PCTL_V);
                let rf = cf[(r, c)] * pctl_membership(1.0 - pc, T_PCTL_R);

                if level == 1 {
                    vbf[(r, c)] = vf;
                    rtf[(r, c)] = rf;
                } else {
                    let prev_v = vbf[(r, c)];
                    let prev_r = rtf[(r, c)];
                    let wv = 1.0 - sigmoid(vf, T_WEIGHT, p_w);
                    let wr = 1.0 - sigmoid(rf, T_WEIGHT, p_w);
                    vbf[(r, c)] = wv * (offset + vf) + (1.0 - wv) * prev_v;
                    rtf[(r, c)] = wr * (offset + rf) + (1.0 - wr) * prev_r;
                }
            }
        }
    }

    let mut vbf_raster = dem.with_same_meta::<f64>(rows, cols);
    vbf_raster.set_nodata(Some(f64::NAN));
    *vbf_raster.data_mut() = vbf;

    let mut rtf_raster = dem.with_same_meta::<f64>(rows, cols);
    rtf_raster.set_nodata(Some(f64::NAN));
    *rtf_raster.data_mut() = rtf;

    Ok((vbf_raster, rtf_raster))
}

/// `1 / (1 + (x / t)^p)`, the membership function of the paper.
fn sigmoid(x: f64, t: f64, p: f64) -> f64 {
    1.0 / (1.0 + (x.max(0.0) / t).powf(p))
}

/// Percentile membership `1 / (1 + (pctl / t)^3)`.
fn pctl_membership(pctl: f64, t: f64) -> f64 {
    sigmoid(pctl, t, P_PCTL)
}

/// Horn slope in percent. Edge cells and NaN neighbours reuse the centre
/// value, so every valid cell gets a slope.
fn compute_slope_percent(data: &Array2<f64>, cs: f64) -> Array2<f64> {
    let (rows, cols) = data.dim();
    let eight_cs = 8.0 * cs;
    let out: Vec<f64> = (0..rows)
        .into_par_iter()
        .flat_map(|row| {
            let mut line = vec![f64::NAN; cols];
            for (col, slot) in line.iter_mut().enumerate() {
                let z0 = data[(row, col)];
                if z0.is_nan() {
                    continue;
                }
                let at = |dr: isize, dc: isize| -> f64 {
                    let nr = row as isize + dr;
                    let nc = col as isize + dc;
                    if nr < 0 || nc < 0 || nr as usize >= rows || nc as usize >= cols {
                        return z0;
                    }
                    let v = data[(nr as usize, nc as usize)];
                    if v.is_nan() { z0 } else { v }
                };
                let (a, b, c) = (at(-1, -1), at(-1, 0), at(-1, 1));
                let (d, f) = (at(0, -1), at(0, 1));
                let (g, h, i) = (at(1, -1), at(1, 0), at(1, 1));
                let dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / eight_cs;
                let dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / eight_cs;
                *slot = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt() * 100.0;
            }
            line
        })
        .collect();
    Array2::from_shape_vec((rows, cols), out).expect("shape matches")
}

/// Fraction of valid cells within a circle of `radius` cells (centre
/// included) whose elevation is strictly lower than the centre cell.
fn compute_percentile(data: &Array2<f64>, radius: usize) -> Array2<f64> {
    let (rows, cols) = data.dim();
    let r = radius as isize;
    let r2 = r * r;
    let offsets: Vec<(isize, isize)> = (-r..=r)
        .flat_map(|dr| (-r..=r).map(move |dc| (dr, dc)))
        .filter(|(dr, dc)| dr * dr + dc * dc <= r2)
        .collect();
    let out: Vec<f64> = (0..rows)
        .into_par_iter()
        .flat_map(|row| {
            let mut line = vec![f64::NAN; cols];
            for (col, slot) in line.iter_mut().enumerate() {
                let z0 = data[(row, col)];
                if z0.is_nan() {
                    continue;
                }
                let mut lower = 0usize;
                let mut total = 0usize;
                for &(dr, dc) in &offsets {
                    let nr = row as isize + dr;
                    let nc = col as isize + dc;
                    if nr < 0 || nc < 0 || nr as usize >= rows || nc as usize >= cols {
                        continue;
                    }
                    let z = data[(nr as usize, nc as usize)];
                    if z.is_nan() {
                        continue;
                    }
                    total += 1;
                    if z < z0 {
                        lower += 1;
                    }
                }
                *slot = lower as f64 / total as f64;
            }
            line
        })
        .collect();
    Array2::from_shape_vec((rows, cols), out).expect("shape matches")
}

/// Aggregate by a factor of 3 (mean of the valid cells of each 3x3 block;
/// partial blocks at the right and bottom edges use the cells they have).
fn aggregate3(data: &Array2<f64>) -> Array2<f64> {
    let (rows, cols) = data.dim();
    let (cr, cc) = (rows.div_ceil(3), cols.div_ceil(3));
    let mut out = Array2::from_elem((cr, cc), f64::NAN);
    for i in 0..cr {
        for j in 0..cc {
            let mut sum = 0.0;
            let mut n = 0usize;
            for r in 3 * i..(3 * i + 3).min(rows) {
                for c in 3 * j..(3 * j + 3).min(cols) {
                    let v = data[(r, c)];
                    if !v.is_nan() {
                        sum += v;
                        n += 1;
                    }
                }
            }
            if n > 0 {
                out[(i, j)] = sum / n as f64;
            }
        }
    }
    out
}

/// Bilinear interpolation of a grid coarsened by `factor` back onto the
/// `rows x cols` input grid. Coarse cell `i` covers input cells
/// `i*factor .. (i+1)*factor`; NaN coarse cells are left out of the weights.
fn upsample_bilinear(coarse: &Array2<f64>, rows: usize, cols: usize, factor: usize) -> Array2<f64> {
    let (cr, cc) = coarse.dim();
    let f = factor as f64;
    let coord = |i: usize, n: usize| -> (usize, usize, f64) {
        let u = ((i as f64 + 0.5) / f - 0.5).clamp(0.0, (n - 1) as f64);
        let i0 = u.floor() as usize;
        let i1 = (i0 + 1).min(n - 1);
        (i0, i1, u - i0 as f64)
    };
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    for r in 0..rows {
        let (r0, r1, tr) = coord(r, cr);
        for c in 0..cols {
            let (c0, c1, tc) = coord(c, cc);
            let mut acc = 0.0;
            let mut wsum = 0.0;
            for (rr, wr) in [(r0, 1.0 - tr), (r1, tr)] {
                for (ccol, wc) in [(c0, 1.0 - tc), (c1, tc)] {
                    let w = wr * wc;
                    let v = coarse[(rr, ccol)];
                    if w > 0.0 && !v.is_nan() {
                        acc += w * v;
                        wsum += w;
                    }
                }
            }
            if wsum > 0.0 {
                out[(r, c)] = acc / wsum;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    #[test]
    fn test_mrvbf_valley() {
        let mut dem = Raster::new(30, 30);
        dem.set_transform(GeoTransform::new(0.0, 30.0, 10.0, -10.0));

        // Create a V-shaped valley
        for row in 0..30 {
            for col in 0..30 {
                let dist_from_center = (col as f64 - 15.0).abs();
                dem.set(row, col, dist_from_center * 10.0).unwrap();
            }
        }

        let (vbf, _rtf) = mrvbf(&dem, MrvbfParams::default()).unwrap();
        let valley_bottom = vbf.get(15, 15).unwrap();
        let slope_side = vbf.get(15, 25).unwrap();

        assert!(
            valley_bottom > slope_side,
            "Valley bottom should have higher MRVBF: {} vs {}",
            valley_bottom,
            slope_side
        );
    }

    #[test]
    fn test_mrvbf_ridge() {
        let mut dem = Raster::new(30, 30);
        dem.set_transform(GeoTransform::new(0.0, 30.0, 10.0, -10.0));

        // Create an inverted V (ridge)
        for row in 0..30 {
            for col in 0..30 {
                let dist_from_center = (col as f64 - 15.0).abs();
                dem.set(row, col, 100.0 - dist_from_center * 10.0).unwrap();
            }
        }

        let (_vbf, rtf) = mrvbf(&dem, MrvbfParams::default()).unwrap();
        let ridge_top = rtf.get(15, 15).unwrap();
        let slope_side = rtf.get(15, 25).unwrap();

        assert!(
            ridge_top > slope_side,
            "Ridge top should have higher MRRTF: {} vs {}",
            ridge_top,
            slope_side
        );
    }

    fn flat(n: usize) -> Raster<f64> {
        let mut dem = Raster::filled(n, n, 100.0_f64);
        dem.set_transform(GeoTransform::new(0.0, n as f64 * 10.0, 10.0, -10.0));
        dem
    }

    /// Gallant & Dowling (2003): MRVBF_1 = VF_1 = F_1 * PV_1. A flat plane has
    /// slope 0 (F = 1) and PCTL = 0 (PV = 1), so MRVBF_1 = 1 exactly, not 1.5.
    #[test]
    fn test_mrvbf_step1_flat_is_one() {
        let (vbf, rtf) = mrvbf(
            &flat(20),
            MrvbfParams {
                steps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let v = vbf.get(10, 10).unwrap();
        assert!((v - 1.0).abs() < 1e-12, "MRVBF_1 on a flat plane = {v}");
        // MRRTF: PR = 1/(1+((1-0)/0.35)^3)
        let pr = 1.0 / (1.0 + (1.0_f64 / 0.35).powi(3));
        let r = rtf.get(10, 10).unwrap();
        assert!((r - pr).abs() < 1e-12, "MRRTF_1 on a flat plane = {r}");
    }

    /// Step L adds the weighted term W_L (L - 1 + VF_L): on a plane flat at
    /// every scale MRVBF stays within [L - 1, L], never above L.
    #[test]
    fn test_mrvbf_flat_bounded_by_steps() {
        for steps in 1..=4 {
            let (vbf, _) = mrvbf(
                &flat(90),
                MrvbfParams {
                    steps,
                    ..Default::default()
                },
            )
            .unwrap();
            let v = vbf.get(45, 45).unwrap();
            assert!(
                v <= steps as f64 + 1e-12 && v >= steps as f64 - 1.0,
                "steps={steps}: MRVBF = {v}"
            );
        }
    }

    /// Paper value at step 2 on a plane flat at all scales:
    /// W_2 = 1 - 1/(1 + (1/0.4)^p2), p2 = ln(1.5/0.1)/ln(1.5) = 6.68,
    /// MRVBF_2 = W_2 * (1 + 1) + (1 - W_2) * 1.
    #[test]
    fn test_mrvbf_step2_weighting() {
        let (vbf, _) = mrvbf(
            &flat(40),
            MrvbfParams {
                steps: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let p2 = (1.5_f64 / 0.1).ln() / 1.5_f64.ln();
        assert!((p2 - 6.68).abs() < 0.005);
        let w = 1.0 - 1.0 / (1.0 + (1.0_f64 / 0.4).powf(p2));
        let expected = w * 2.0 + (1.0 - w);
        let v = vbf.get(20, 20).unwrap();
        assert!(
            (v - expected).abs() < 1e-9,
            "MRVBF_2 = {v}, expected {expected}"
        );
    }

    /// Lowness is the sigmoid PV = 1/(1+(PCTL/0.4)^3), not 1 - PCTL. A flat
    /// cell with PCTL = 0.45 (13 lower cells of the 29 in the radius-3 circle) is not
    /// valley bottom in the paper (VF = 0.41 < 0.5); the linear form gave 0.55.
    #[test]
    fn test_pv_sigmoid_and_product() {
        assert!((pctl_membership(0.45, 0.4) - 0.4125).abs() < 1e-3);
        assert!((pctl_membership(0.0, 0.4) - 1.0).abs() < 1e-12);
        assert!((pctl_membership(0.4, 0.4) - 0.5).abs() < 1e-12);
    }

    /// Combined flatness CF_L = CF_(L-1) * F_L: terrain rough at the base
    /// resolution (F_1 ~ 0) cannot become valley bottom at coarser steps even
    /// if the coarse grid is smooth.
    #[test]
    fn test_combined_flatness_suppresses_fine_roughness() {
        let n = 81;
        let mut dem = Raster::new(n, n);
        dem.set_transform(GeoTransform::new(0.0, n as f64 * 10.0, 10.0, -10.0));
        for row in 0..n {
            for col in 0..n {
                // Period-3 stripes (0, 0, 30 m): Horn slope at 10 m cells is
                // 150 % on the stripe flanks, while the 3x3 block mean of
                // step 3 is exactly flat (10 m everywhere).
                let z = if col % 3 == 2 { 30.0 } else { 0.0 };
                dem.set(row, col, z).unwrap();
            }
        }
        let (vbf, _) = mrvbf(&dem, MrvbfParams::default()).unwrap();
        for row in 20..60 {
            for col in (20..60).filter(|c| c % 3 != 2) {
                let v = vbf.get(row, col).unwrap();
                assert!(v < 0.5, "rough cell ({row},{col}) got MRVBF {v}");
            }
        }
    }

    #[test]
    fn test_mrvbf_nodata_propagates() {
        let mut dem = flat(20);
        dem.set_nodata(Some(f64::NAN));
        dem.set(5, 5, f64::NAN).unwrap();
        let (vbf, rtf) = mrvbf(&dem, MrvbfParams::default()).unwrap();
        assert!(vbf.get(5, 5).unwrap().is_nan());
        assert!(rtf.get(5, 5).unwrap().is_nan());
        assert!(vbf.get(10, 10).unwrap().is_finite());
    }

    #[test]
    fn test_mrvbf_steps_zero() {
        let dem = Raster::filled(10, 10, 100.0_f64);
        assert!(
            mrvbf(
                &dem,
                MrvbfParams {
                    steps: 0,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}
