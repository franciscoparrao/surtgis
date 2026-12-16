//! TFGA — Facet-to-Facet Multiple Flow Direction
//!
//! Li Z. et al. (2024): Divides the central pixel into 8 triangular sub-facets
//! (each shared with an adjacent neighbor pair). For each sub-facet, computes
//! the exact gradient direction using the 3 vertices (center + 2 neighbors),
//! then distributes flow proportionally.
//!
//! Key advantage: ~1 order of magnitude more precise than Quinn MFD, because
//! flow proportions are derived from strict mathematical surface normals rather
//! than simple slope-to-neighbor gradients.
//!
//! Reference:
//! Li, Z. et al. (2024). A facet-to-facet multiple flow direction algorithm.
//! *Computers & Geosciences*.

use ndarray::Array2;
use surtgis_core::Result;
use surtgis_core::raster::Raster;

/// Parameters for TFGA flow accumulation
#[derive(Debug, Clone)]
pub struct TfgaParams {
    /// Minimum slope to distribute flow (avoids division by zero). Default: 1e-8
    pub min_slope: f64,
}

impl Default for TfgaParams {
    fn default() -> Self {
        Self { min_slope: 1e-8 }
    }
}

use super::d8::D8_OFFSETS as OFFSETS;

/// Compute TFGA (Facet-to-Facet) flow accumulation.
///
/// For each cell, constructs 8 triangular facets between consecutive neighbor
/// pairs (e.g., E-NE, NE-N, ...). For each facet, computes the planar gradient
/// direction. If the gradient points into the facet's angular range, flow is
/// distributed to the two bounding neighbors in inverse proportion to their
/// angular distance from the gradient (the closer neighbour receives more, as
/// in D-infinity; a gradient aligned with one neighbour sends all of the
/// facet's flow to it).
///
/// # Arguments
/// * `dem` — Input DEM (hydrologically conditioned)
/// * `params` — TFGA parameters
///
/// # Returns
/// `Raster<f64>` with flow accumulation (contributing area in cell counts)
pub fn flow_accumulation_tfga(dem: &Raster<f64>, params: TfgaParams) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();
    let cell_size = dem.cell_size();
    let n = rows * cols;

    // Sort cells highest first
    let mut cells: Vec<(usize, usize, f64)> = Vec::with_capacity(n);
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

    let mut acc = Array2::<f64>::ones((rows, cols));
    // Mark nodata as 0
    for row in 0..rows {
        for col in 0..cols {
            let z = unsafe { dem.get_unchecked(row, col) };
            let is_nd = dem.is_nodata(z);
            if is_nd {
                acc[(row, col)] = 0.0;
            }
        }
    }

    let dir_angle = offset_angles();

    for &(row, col, z0) in &cells {
        let current_acc = acc[(row, col)];
        if current_acc <= 0.0 {
            continue;
        }

        // Get neighbor elevations
        let mut nz = [f64::NAN; 8];
        for (i, &(dr, dc)) in OFFSETS.iter().enumerate() {
            let nr = row as isize + dr;
            let nc = col as isize + dc;
            if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
                continue;
            }
            let z = unsafe { dem.get_unchecked(nr as usize, nc as usize) };
            if !dem.is_nodata(z) {
                nz[i] = z;
            }
        }

        let (flow_to, total_flow) =
            facet_flow_weights(&nz, z0, cell_size, &dir_angle, params.min_slope);

        // Distribute accumulated flow
        if total_flow > 0.0 {
            for (i, &(dr, dc)) in OFFSETS.iter().enumerate() {
                if flow_to[i] <= 0.0 {
                    continue;
                }
                let nr = (row as isize + dr) as usize;
                let nc = (col as isize + dc) as usize;
                acc[(nr, nc)] += current_acc * flow_to[i] / total_flow;
            }
        }
    }

    // Subtract self-contribution
    for row in 0..rows {
        for col in 0..cols {
            let z = unsafe { dem.get_unchecked(row, col) };
            let is_nd = dem.is_nodata(z);
            if !is_nd {
                acc[(row, col)] = (acc[(row, col)] - 1.0).max(0.0);
            }
        }
    }

    let mut output = dem.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() = acc;

    Ok(output)
}

/// Angle of each `D8_OFFSETS` entry in the `atan2(dr, dc)` frame, in [0, 2π).
fn offset_angles() -> [f64; 8] {
    std::array::from_fn(|i| {
        let (dr, dc) = OFFSETS[i];
        (dr as f64)
            .atan2(dc as f64)
            .rem_euclid(2.0 * std::f64::consts::PI)
    })
}

/// Unnormalised flow weights from one cell to its 8 D8 neighbours.
///
/// `nz` holds the neighbour elevations in `D8_OFFSETS` order (NaN where the
/// neighbour is outside the grid or nodata), `z0` the centre elevation and
/// `dir_angle` the angle of each offset in the `atan2(dr, dc)` frame. The
/// second value is the sum of the weights (0 when the cell has no outlet).
fn facet_flow_weights(
    nz: &[f64; 8],
    z0: f64,
    cell_size: f64,
    dir_angle: &[f64; 8],
    min_slope: f64,
) -> ([f64; 8], f64) {
    let two_pi = 2.0 * std::f64::consts::PI;
    // For each facet (pair of consecutive neighbors), compute gradient direction
    let mut flow_to = [0.0_f64; 8]; // total flow fraction to each neighbor
    let mut total_flow = 0.0_f64;

    for i in 0..8 {
        let j = (i + 1) % 8;

        if nz[i].is_nan() || nz[j].is_nan() {
            continue;
        }

        // Facet triangle: center (0,0), neighbor i, neighbor j
        // Compute planar gradient on this triangular facet
        let xi = OFFSETS[i].1 as f64 * cell_size;
        let yi = OFFSETS[i].0 as f64 * cell_size;
        let zi = nz[i] - z0;

        let xj = OFFSETS[j].1 as f64 * cell_size;
        let yj = OFFSETS[j].0 as f64 * cell_size;
        let zj = nz[j] - z0;

        // Gradient of plane through (0,0,0), (xi,yi,zi), (xj,yj,zj):
        // dz/dx and dz/dy from cross product of edge vectors
        let det = xi * yj - xj * yi;
        if det.abs() < 1e-15 {
            continue;
        }

        let dzdx = (zi * yj - zj * yi) / det;
        let dzdy = (xi * zj - xj * zi) / det;

        let slope_mag = (dzdx * dzdx + dzdy * dzdy).sqrt();
        if slope_mag < min_slope {
            continue;
        }

        // Gradient direction (downslope = negative gradient)
        // Consistent with atan2(dr, dc): dr-component = -dzdy, dc-component = -dzdx
        let grad_angle = (-dzdy).atan2(-dzdx).rem_euclid(two_pi);

        // Check if gradient falls within this facet's angular range
        let a_i = dir_angle[i];
        let a_j = dir_angle[j];

        // Compute angular midpoint and half-width for the facet
        let (lo, hi) = if a_i <= a_j {
            if a_j - a_i <= std::f64::consts::PI {
                (a_i, a_j)
            } else {
                (a_j, a_i + two_pi) // wrap
            }
        } else if a_i - a_j <= std::f64::consts::PI {
            (a_j, a_i)
        } else {
            (a_i, a_j + two_pi) // wrap
        };

        // Normalize gradient angle into the range
        let mut ga = grad_angle;
        if ga < lo {
            ga += two_pi;
        }
        if ga > hi + two_pi {
            ga -= two_pi;
        }

        if ga >= lo && ga <= hi {
            // Flow is within this facet — distribute to neighbors i and j
            // in inverse proportion to their angular distance from the flow
            // direction (the D-infinity split, Tarboton 1997): the closer
            // neighbour gets more. `lo`/`hi` are sorted angles, not i/j, so
            // measure the distance to a_i itself (wrapped to [0, π]).
            let range = hi - lo;
            let d_i = (ga - a_i).rem_euclid(two_pi);
            let d_i = d_i.min(two_pi - d_i);
            let fi = (1.0 - d_i / range).clamp(0.0, 1.0);
            let fj = 1.0 - fi;

            let w = slope_mag; // weight by gradient magnitude

            flow_to[i] += fi * w;
            flow_to[j] += fj * w;
            total_flow += w;
        }
    }

    // Fallback: if no facet captured the gradient, use slope-proportional
    // distribution to all downslope neighbors (like Quinn MFD with exp=1)
    if total_flow <= 0.0 {
        for (i, &(dr, dc)) in OFFSETS.iter().enumerate() {
            if nz[i].is_nan() {
                continue;
            }
            let drop = z0 - nz[i];
            if drop > min_slope {
                let dist = if dr != 0 && dc != 0 {
                    cell_size * std::f64::consts::SQRT_2
                } else {
                    cell_size
                };
                let slope = drop / dist;
                flow_to[i] = slope;
                total_flow += slope;
            }
        }
    }

    (flow_to, total_flow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    /// Split of one cell's outflow on a plane whose downslope direction makes
    /// `theta_deg` with east, measured toward south (the `atan2(dr, dc)` frame:
    /// 0 = E, 45 = SE, 90 = S, ...). Returns fractions in D8_OFFSETS order
    /// (E, NE, N, NW, W, SW, S, SE).
    fn plane_split(theta_deg: f64) -> [f64; 8] {
        let t = theta_deg.to_radians();
        let cs = 1.0;
        let z0 = 100.0;
        let nz: [f64; 8] = std::array::from_fn(|i| {
            let (dr, dc) = OFFSETS[i];
            z0 - (dc as f64 * cs * t.cos() + dr as f64 * cs * t.sin())
        });
        let (w, total) = facet_flow_weights(&nz, z0, cs, &offset_angles(), 1e-8);
        assert!(total > 0.0);
        std::array::from_fn(|i| w[i] / total)
    }

    const E: usize = 0;
    const NE: usize = 1;
    const S: usize = 6;
    const SE: usize = 7;
    const SW: usize = 5;

    fn assert_close(got: f64, want: f64, what: &str) {
        assert!((got - want).abs() < 1e-9, "{what}: got {got}, want {want}");
    }

    #[test]
    fn test_tfga_split_closer_neighbour_gets_more() {
        // 10 deg from E toward SE: D-infinity angular split, E = 35/45, SE = 10/45.
        let f = plane_split(10.0);
        assert_close(f[E], 35.0 / 45.0, "E at 10 deg");
        assert_close(f[SE], 10.0 / 45.0, "SE at 10 deg");
        // 35 deg: SE is now the closer neighbour.
        let f = plane_split(35.0);
        assert_close(f[E], 10.0 / 45.0, "E at 35 deg");
        assert_close(f[SE], 35.0 / 45.0, "SE at 35 deg");
        // 100 deg: between S (90) and SW (135); S is closer.
        let f = plane_split(100.0);
        assert_close(f[S], 35.0 / 45.0, "S at 100 deg");
        assert_close(f[SW], 10.0 / 45.0, "SW at 100 deg");
        // 330 deg: in the wrapping E-NE facet (NE = 315); NE is closer.
        let f = plane_split(330.0);
        assert_close(f[NE], 30.0 / 45.0, "NE at 330 deg");
        assert_close(f[E], 15.0 / 45.0, "E at 330 deg");
    }

    #[test]
    fn test_tfga_split_aligned_planes_single_neighbour() {
        // Exactly along a cardinal or a diagonal, all flow goes to that neighbour.
        for (theta, k) in [
            (0.0, E),
            (45.0, SE),
            (90.0, S),
            (135.0, SW),
            (315.0, NE),
            (180.0, 4),
            (270.0, 2),
            (225.0, 3),
        ] {
            let f = plane_split(theta);
            assert_close(f[k], 1.0, &format!("neighbour {k} at {theta} deg"));
        }
    }

    #[test]
    fn test_tfga_split_sums_to_one() {
        let mut theta = 0.0;
        while theta < 360.0 {
            let f = plane_split(theta);
            assert_close(f.iter().sum::<f64>(), 1.0, &format!("sum at {theta} deg"));
            assert!(f.iter().all(|&x| x >= 0.0));
            theta += 7.5;
        }
    }

    #[test]
    fn test_tfga_east_plane_routes_along_row() {
        // A plane falling due east: every interior cell sends all its flow to
        // its E neighbour, so the accumulation along a row is 0, 1, 2, ...
        let mut dem = Raster::new(3, 6);
        dem.set_transform(GeoTransform::new(0.0, 3.0, 1.0, -1.0));
        for row in 0..3 {
            for col in 0..6 {
                dem.set(row, col, 100.0 - col as f64).unwrap();
            }
        }
        let acc = flow_accumulation_tfga(&dem, TfgaParams::default()).unwrap();
        for col in 0..6 {
            assert_close(
                acc.get(1, col).unwrap(),
                col as f64,
                &format!("row 1 col {col}"),
            );
        }
    }

    #[test]
    fn test_tfga_south_slope() {
        let mut dem = Raster::new(5, 5);
        dem.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));
        for row in 0..5 {
            for col in 0..5 {
                dem.set(row, col, (5 - row) as f64 * 10.0).unwrap();
            }
        }

        let acc = flow_accumulation_tfga(&dem, TfgaParams::default()).unwrap();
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
    fn test_tfga_pit() {
        let mut dem = Raster::new(3, 3);
        dem.set_transform(GeoTransform::new(0.0, 3.0, 1.0, -1.0));
        for row in 0..3 {
            for col in 0..3 {
                dem.set(row, col, 5.0).unwrap();
            }
        }
        dem.set(1, 1, 1.0).unwrap();

        let acc = flow_accumulation_tfga(&dem, TfgaParams::default()).unwrap();
        let center = acc.get(1, 1).unwrap();
        assert!(
            (center - 8.0).abs() < 1.0,
            "Center pit should accumulate ~8, got {}",
            center
        );
    }

    #[test]
    fn test_tfga_conservation() {
        let mut dem = Raster::new(5, 5);
        dem.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));
        for row in 0..5 {
            for col in 0..5 {
                dem.set(row, col, (10 - row - col) as f64 * 10.0).unwrap();
            }
        }

        let acc = flow_accumulation_tfga(&dem, TfgaParams::default()).unwrap();
        let corner = acc.get(4, 4).unwrap();
        assert!(
            corner > 5.0,
            "SE corner should accumulate significant flow, got {}",
            corner
        );
    }

    #[test]
    fn test_tfga_vs_mfd_different() {
        let mut dem = Raster::new(7, 7);
        dem.set_transform(GeoTransform::new(0.0, 7.0, 1.0, -1.0));
        for row in 0..7 {
            for col in 0..7 {
                let z =
                    (7 - row) as f64 * 10.0 + col as f64 * 3.0 + ((row as f64 * 0.5).sin()) * 5.0;
                dem.set(row, col, z).unwrap();
            }
        }

        let tfga = flow_accumulation_tfga(&dem, TfgaParams::default()).unwrap();
        let mfd = crate::hydrology::flow_accumulation_mfd(
            &dem,
            crate::hydrology::MfdParams { exponent: 1.1 },
        )
        .unwrap();

        let mut diffs = 0;
        for row in 0..7 {
            for col in 0..7 {
                let t = tfga.get(row, col).unwrap();
                let m = mfd.get(row, col).unwrap();
                if (t - m).abs() > 0.1 {
                    diffs += 1;
                }
            }
        }
        assert!(diffs > 0, "TFGA should differ from MFD at some cells");
    }
}
