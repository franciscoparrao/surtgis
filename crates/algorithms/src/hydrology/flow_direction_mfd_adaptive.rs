//! MFD based on the maximum downslope gradient (MFD-md, Qin et al. 2007)
//!
//! Instead of a fixed flow-partition exponent, the exponent adapts to the
//! local terrain through the maximum downslope gradient `e` (the tangent of
//! the steepest downslope angle):
//!
//! ```text
//! f(e) = 8.9 × min(e, 1) + 1.1                          (Qin et al. 2007, Eq. 4)
//! d_i  = tan(β_i)^f(e) × L_i / Σ_j tan(β_j)^f(e) × L_j  (Eq. 5)
//! ```
//!
//! with `L_i` the effective contour length of Quinn et al. (1991): 0.5 for
//! cardinal and 0.354 for diagonal neighbours, outside the power. Flat
//! terrain (e → 0) uses p = 1.1 and disperses flow; terrain at 45° or
//! steeper uses p = 10 and approaches a single flow direction.
//!
//! Until v1.10.7 the exponent was `8.9 × e` clamped to [0.5, 20] and the
//! weight `(tan β_i × L_i)^β`. With the contour length inside the power the
//! cardinal and diagonal terms of a planar slope become equal, so the three
//! 3 × 3 examples of the paper's Figure 3 split almost uniformly (≈ 33 %)
//! instead of 9.0/82.1 %, 27.8/44.5 % and 31.5/37.1 %, which this
//! implementation now reproduces (see the tests). The documentation also
//! cited the paper as 2011.
//!
//! Reference:
//! Qin, C., Zhu, A.-X., Pei, T., Li, B., Zhou, C., Yang, L. (2007). An
//! adaptive approach to selecting a flow-partition exponent for a
//! multiple-flow-direction algorithm. *International Journal of
//! Geographical Information Science*, 21(4), 443–458.
//! doi:10.1080/13658810601073240

use ndarray::Array2;
use surtgis_core::Result;
use surtgis_core::raster::Raster;

use super::d8::{D8_DISTANCE as D8_DIST, D8_OFFSETS};

/// Effective contour length L_i (Quinn et al. 1991), as used in Qin et al.
/// (2007) Eq. 1 and 5: 0.5 cardinal, 0.354 diagonal (in cell sizes).
const CONTOUR_FRACTION: [f64; 8] = [0.5, 0.354, 0.5, 0.354, 0.5, 0.354, 0.5, 0.354];

/// Parameters for MFD-md (Qin et al. 2007).
///
/// The exponent is `f(e) = min(min_exponent + scale_factor × e,
/// max_exponent)`, the linear form of the paper's Eq. 3 with e_min = 0:
/// `scale_factor = (p_u - p_l) / e_max`. The defaults (1.1, 8.9, 10) give
/// Eq. 4, `8.9 × min(e, 1) + 1.1`.
#[derive(Debug, Clone)]
pub struct AdaptiveMfdParams {
    /// Slope of f(e) in e (tangent of the maximum downslope angle).
    /// Default: 8.9 = (10 - 1.1) / 1.
    pub scale_factor: f64,
    /// Lower bound p_l of the exponent, used on flat terrain (e = 0).
    /// Default: 1.1 (Freeman 1991). Until v1.10.7 this was a floor of 0.5
    /// without being added to the slope term.
    pub min_exponent: f64,
    /// Upper bound p_u of the exponent. Default: 10 (Holmgren 1994;
    /// Quinn et al. 1995). Until v1.10.7: 20.
    pub max_exponent: f64,
}

impl Default for AdaptiveMfdParams {
    fn default() -> Self {
        Self {
            scale_factor: 8.9,
            min_exponent: 1.1,
            max_exponent: 10.0,
        }
    }
}

/// Compute flow accumulation with MFD-md (Qin et al. 2007).
///
/// The exponent adapts to the local maximum downslope gradient e:
/// `f(e) = min(min_exponent + scale_factor × e, max_exponent)`, and each
/// downslope neighbour gets `tan(β_i)^f(e) × L_i` of the flow (normalised).
/// In flat terrain f(e) is small → flow disperses widely.
/// In steep terrain f(e) is large → flow concentrates (approaches D8).
///
/// # Arguments
/// * `dem` — Input DEM (should be hydrologically conditioned)
/// * `params` — Adaptive MFD parameters
///
/// # Returns
/// `Raster<f64>` with flow accumulation (contributing area in cell counts)
pub fn flow_accumulation_mfd_adaptive(
    dem: &Raster<f64>,
    params: AdaptiveMfdParams,
) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();
    let cell_size = dem.cell_size();
    let total = rows * cols;

    // Step 1: Build sorted cells (highest first)
    let mut cells: Vec<(usize, usize, f64)> = Vec::with_capacity(total);
    for row in 0..rows {
        for col in 0..cols {
            let z = unsafe { dem.get_unchecked(row, col) };
            let is_nd = dem.is_nodata(z);
            if !is_nd {
                cells.push((row, col, z));
            }
        }
    }
    cells.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    // Step 2: Initialize accumulation
    let mut accumulation = Array2::<f64>::ones((rows, cols));
    for row in 0..rows {
        for col in 0..cols {
            let z = unsafe { dem.get_unchecked(row, col) };
            let is_nd = dem.is_nodata(z);
            if is_nd {
                accumulation[(row, col)] = 0.0;
            }
        }
    }

    // Step 3: Process cells with adaptive exponent
    for &(row, col, z) in &cells {
        let current_acc = accumulation[(row, col)];

        // Compute slopes to all 8 neighbors and find max downslope gradient
        let mut slopes_raw = [0.0_f64; 8];
        let mut max_slope = 0.0_f64;

        for (idx, &(dr, dc)) in D8_OFFSETS.iter().enumerate() {
            let nr = row as isize + dr;
            let nc = col as isize + dc;
            if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
                continue;
            }

            let nz = unsafe { dem.get_unchecked(nr as usize, nc as usize) };
            if dem.is_nodata(nz) {
                continue;
            }

            let drop = z - nz;
            if drop <= 0.0 {
                continue;
            }

            let distance = D8_DIST[idx] * cell_size;
            let slope = drop / distance;
            slopes_raw[idx] = slope;

            if slope > max_slope {
                max_slope = slope;
            }
        }

        // Adaptive exponent f(e) (Qin et al. 2007, Eq. 3/4)
        let beta = (params.min_exponent + params.scale_factor * max_slope).min(params.max_exponent);

        // Compute weighted flow fractions
        let mut weights = [0.0_f64; 8];
        let mut sum_weighted = 0.0_f64;

        for idx in 0..8 {
            if slopes_raw[idx] <= 0.0 {
                continue;
            }
            // tan(β_i)^f(e) × L_i (Qin et al. 2007, Eq. 5): L outside the power
            let w = slopes_raw[idx].powf(beta) * CONTOUR_FRACTION[idx];
            weights[idx] = w;
            sum_weighted += w;
        }

        // Distribute flow
        if sum_weighted > 0.0 {
            for (idx, &(dr, dc)) in D8_OFFSETS.iter().enumerate() {
                if weights[idx] <= 0.0 {
                    continue;
                }
                let nr = (row as isize + dr) as usize;
                let nc = (col as isize + dc) as usize;
                accumulation[(nr, nc)] += current_acc * (weights[idx] / sum_weighted);
            }
        }
    }

    // Subtract self-contribution
    for row in 0..rows {
        for col in 0..cols {
            let z = unsafe { dem.get_unchecked(row, col) };
            let is_nd = dem.is_nodata(z);
            if !is_nd {
                accumulation[(row, col)] = (accumulation[(row, col)] - 1.0).max(0.0);
            }
        }
    }

    let mut output = dem.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() = accumulation;

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    #[test]
    fn test_adaptive_mfd_south_slope() {
        let mut dem = Raster::new(5, 5);
        dem.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));
        for row in 0..5 {
            for col in 0..5 {
                dem.set(row, col, (5 - row) as f64 * 10.0).unwrap();
            }
        }

        let acc = flow_accumulation_mfd_adaptive(&dem, AdaptiveMfdParams::default()).unwrap();
        let top = acc.get(0, 2).unwrap();
        let bottom = acc.get(4, 2).unwrap();
        assert!(
            bottom > top,
            "Bottom should have more accumulation: top={}, bottom={}",
            top,
            bottom
        );
    }

    #[test]
    fn test_adaptive_mfd_converges_to_d8_steep() {
        // Very steep terrain with high scale_factor → very high β → D8-like
        let mut dem = Raster::new(5, 5);
        dem.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));
        for row in 0..5 {
            for col in 0..5 {
                dem.set(row, col, (5 - row) as f64 * 100.0).unwrap();
            }
        }

        let acc = flow_accumulation_mfd_adaptive(
            &dem,
            AdaptiveMfdParams {
                scale_factor: 100.0,
                ..Default::default()
            },
        )
        .unwrap();

        // With very concentrated flow, pattern should be D8-like
        let bottom_center = acc.get(4, 2).unwrap();
        assert!(bottom_center > 0.0, "Should have positive accumulation");
    }

    #[test]
    fn test_adaptive_mfd_disperses_in_flat() {
        // Nearly flat terrain → low β → dispersed flow
        let mut dem = Raster::new(7, 7);
        dem.set_transform(GeoTransform::new(0.0, 7.0, 1.0, -1.0));
        for row in 0..7 {
            for col in 0..7 {
                dem.set(row, col, (7 - row) as f64 * 0.01).unwrap();
            }
        }

        let acc = flow_accumulation_mfd_adaptive(&dem, AdaptiveMfdParams::default()).unwrap();

        // In flat terrain, flow should be well-distributed
        let mut nonzero = 0;
        for col in 0..7 {
            if acc.get(6, col).unwrap() > 0.5 {
                nonzero += 1;
            }
        }
        assert!(
            nonzero >= 2,
            "Flat terrain should distribute flow to multiple cells: {}",
            nonzero
        );
    }

    #[test]
    fn test_adaptive_mfd_pit() {
        let mut dem = Raster::new(3, 3);
        dem.set_transform(GeoTransform::new(0.0, 3.0, 1.0, -1.0));
        for row in 0..3 {
            for col in 0..3 {
                dem.set(row, col, 5.0).unwrap();
            }
        }
        dem.set(1, 1, 1.0).unwrap();

        let acc = flow_accumulation_mfd_adaptive(&dem, AdaptiveMfdParams::default()).unwrap();
        let center = acc.get(1, 1).unwrap();
        assert!(
            (center - 8.0).abs() < 0.5,
            "Center pit should accumulate ~8, got {}",
            center
        );
    }

    #[test]
    fn test_adaptive_vs_fixed_different() {
        // Verify adaptive produces different results than fixed exponent
        let mut dem = Raster::new(11, 11);
        dem.set_transform(GeoTransform::new(0.0, 11.0, 1.0, -1.0));
        for row in 0..11 {
            for col in 0..11 {
                // Mix of steep and flat areas
                let z = if row < 5 {
                    (5 - row) as f64 * 50.0 + col as f64
                } else {
                    (11 - row) as f64 * 0.5 + col as f64 * 0.1
                };
                dem.set(row, col, z).unwrap();
            }
        }

        let adaptive = flow_accumulation_mfd_adaptive(&dem, AdaptiveMfdParams::default()).unwrap();
        let fixed = crate::hydrology::flow_accumulation_mfd(
            &dem,
            crate::hydrology::MfdParams { exponent: 1.1 },
        )
        .unwrap();

        // Should be different at some cells (adaptive varies β per cell)
        let mut diffs = 0;
        for row in 0..11 {
            for col in 0..11 {
                let a = adaptive.get(row, col).unwrap();
                let f = fixed.get(row, col).unwrap();
                if (a - f).abs() > 0.1 {
                    diffs += 1;
                }
            }
        }
        assert!(diffs > 0, "Adaptive should differ from fixed at some cells");
    }

    /// The three 3 x 3 examples of Qin et al. (2007), Figure 3 (1 m cells):
    /// the centre sends 9.0 / 82.1 %, 27.8 / 44.5 % and 31.5 / 37.1 % of its
    /// flow to its east and south-east neighbours. Cells that are not the
    /// centre or one of its three receivers are nodata, so the east cell's
    /// accumulation is exactly the centre's share. The paper prints one
    /// decimal, hence the 0.1-point tolerance. The pre-1.10.8 formula gave
    /// about 33 % in all three.
    #[test]
    fn test_mfd_md_reproduces_qin_2007_figure_3() {
        let cases: [([[f64; 3]; 3], f64); 3] = [
            (
                [
                    [101.0, 101.0, 100.0],
                    [101.0, 100.0, 99.5],
                    [100.0, 99.5, 99.0],
                ],
                9.0,
            ),
            (
                [
                    [100.1, 100.1, 100.0],
                    [100.1, 100.0, 99.9],
                    [100.0, 99.9, 99.8],
                ],
                27.8,
            ),
            (
                [
                    [100.06, 100.03, 100.0],
                    [100.03, 100.0, 99.97],
                    [100.0, 99.97, 99.94],
                ],
                31.5,
            ),
        ];
        let nd = -9999.0;
        for (z, east_pct) in cases {
            let mut dem = Raster::new(3, 3);
            dem.set_transform(GeoTransform::new(0.0, 3.0, 1.0, -1.0));
            dem.set_nodata(Some(nd));
            for (r, row) in z.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    let keep = (r, c) == (1, 1)
                        || (r, c) == (1, 2)
                        || (r, c) == (2, 1)
                        || (r, c) == (2, 2);
                    dem.set(r, c, if keep { v } else { nd }).unwrap();
                }
            }
            let acc = flow_accumulation_mfd_adaptive(&dem, AdaptiveMfdParams::default()).unwrap();
            let east = acc.get(1, 2).unwrap() * 100.0;
            let south = acc.get(2, 1).unwrap() * 100.0;
            assert!(
                (east - east_pct).abs() <= 0.1,
                "east {east:.3} % vs paper {east_pct} %"
            );
            assert!(
                (south - east_pct).abs() <= 0.1,
                "south {south:.3} % vs paper {east_pct} %"
            );
        }
    }
}
