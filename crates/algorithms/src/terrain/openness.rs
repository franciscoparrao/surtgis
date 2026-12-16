//! Terrain Openness (Yokoyama et al. 2002)
//!
//! Positive openness: mean of zenith angles to horizon in all directions.
//! Negative openness: mean of nadir angles in all directions.
//! Both expressed in degrees (0-180).
//!
//! For a direction `D` and search distance `L`, the zenith angle is
//! `φ = 90° − β` and the nadir angle is `ψ = 90° + δ`, where `β` and `δ` are
//! the maximum and minimum *signed* elevation angles of the terrain within
//! `L`. Both angles can be negative, so convex forms (peaks, ridges) have
//! positive openness above 90°, concave forms (pits, valleys) have negative
//! openness above 90°, and a flat or uniformly inclined plane gives 90°.
//!
//! Reference: Yokoyama, R., Shirasawa, M. & Pike, R.J. (2002). Visualizing
//! topography by openness: a new application of image processing to digital
//! elevation models. *Photogrammetric Engineering & Remote Sensing*, 68(3),
//! 257–265.

use crate::maybe_rayon::*;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

/// Parameters for openness computation
#[derive(Debug, Clone)]
pub struct OpennessParams {
    /// Search radius in cells (default 10)
    pub radius: usize,
    /// Number of azimuth directions (default 8)
    pub directions: usize,
}

impl Default for OpennessParams {
    fn default() -> Self {
        Self {
            radius: 10,
            directions: 8,
        }
    }
}

/// Compute positive terrain openness
///
/// For each cell, the positive openness is the mean of (90° − β) over all
/// directions, where β is the maximum signed elevation angle within the
/// radius. Flat or uniformly inclined terrain gives 90°, convex forms (peaks,
/// ridges) more than 90°, concave forms less. Range 0–180°.
///
/// Directions that have no valid sample (DEM edge, NoData neighbour) are left
/// out of the mean; a cell with no valid direction is NoData (NaN).
///
/// # Returns
/// Raster with openness values in degrees
pub fn positive_openness(dem: &Raster<f64>, params: OpennessParams) -> Result<Raster<f64>> {
    compute_openness(dem, params, true)
}

/// Compute negative terrain openness
///
/// Negative openness is the mean of (90° + δ) over all directions, where δ is
/// the minimum signed elevation angle within the radius (90° minus the
/// maximum angle looking down). Flat or uniformly inclined terrain gives 90°,
/// concave forms (pits, valleys) more than 90°, convex forms less. Range
/// 0–180°. Edge and NoData handling as in [`positive_openness`].
///
/// # Returns
/// Raster with negative openness values in degrees
pub fn negative_openness(dem: &Raster<f64>, params: OpennessParams) -> Result<Raster<f64>> {
    compute_openness(dem, params, false)
}

fn compute_openness(
    dem: &Raster<f64>,
    params: OpennessParams,
    positive: bool,
) -> Result<Raster<f64>> {
    if params.radius == 0 || params.directions == 0 {
        return Err(Error::Algorithm("Radius and directions must be > 0".into()));
    }

    let (rows, cols) = dem.shape();
    let cell_size = dem.cell_size();
    let n_dirs = params.directions;

    let dir_vectors: Vec<(f64, f64)> = (0..n_dirs)
        .map(|i| {
            let angle = 2.0 * std::f64::consts::PI * i as f64 / n_dirs as f64;
            (angle.sin(), angle.cos())
        })
        .collect();

    let output_data = par_map_rows(rows, cols, |row, out_row| {
        for (col, row_data_col) in out_row.iter_mut().enumerate() {
            let z0 = unsafe { dem.get_unchecked(row, col) };
            if z0.is_nan() {
                continue;
            }

            let mut angle_sum = 0.0;
            let mut n_valid = 0usize;

            for &(dc_step, dr_step) in &dir_vectors {
                let angle = if positive {
                    compute_positive_angle(
                        dem,
                        row,
                        col,
                        z0,
                        dr_step,
                        dc_step,
                        params.radius,
                        cell_size,
                        rows,
                        cols,
                    )
                } else {
                    compute_negative_angle(
                        dem,
                        row,
                        col,
                        z0,
                        dr_step,
                        dc_step,
                        params.radius,
                        cell_size,
                        rows,
                        cols,
                    )
                };
                // Directions with no valid sample (DEM edge, NoData) are
                // left out of the mean instead of being counted as 90°.
                if angle.is_finite() {
                    angle_sum += angle;
                    n_valid += 1;
                }
            }

            *row_data_col = if n_valid > 0 {
                angle_sum / n_valid as f64
            } else {
                f64::NAN
            };
        }
    });

    let mut output = dem.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() = output_data;

    Ok(output)
}

/// Positive openness angle for one direction: `φ = 90° − β`, where `β` is
/// the maximum signed elevation angle `atan((z − z0) / d)` along the ray.
///
/// `β` is negative when all terrain within the radius lies below the cell, so
/// `φ` ranges over 0–180° (Yokoyama et al. 2002). Returns `NaN` when the ray
/// has no valid sample (DEM edge or NoData next to the cell).
#[allow(clippy::too_many_arguments)]
fn compute_positive_angle(
    dem: &Raster<f64>,
    row: usize,
    col: usize,
    z0: f64,
    dr_step: f64,
    dc_step: f64,
    radius: usize,
    cell_size: f64,
    rows: usize,
    cols: usize,
) -> f64 {
    let max_angle = max_signed_angle(
        dem, row, col, z0, dr_step, dc_step, radius, cell_size, rows, cols, 1.0,
    );
    (90.0_f64.to_radians() - max_angle).to_degrees()
}

/// Negative openness angle for one direction: `ψ = 90° + δ`, where `δ` is
/// the minimum signed elevation angle along the ray (equivalently
/// `90° − max depression angle`). Ranges over 0–180°; `NaN` when the ray has
/// no valid sample.
#[allow(clippy::too_many_arguments)]
fn compute_negative_angle(
    dem: &Raster<f64>,
    row: usize,
    col: usize,
    z0: f64,
    dr_step: f64,
    dc_step: f64,
    radius: usize,
    cell_size: f64,
    rows: usize,
    cols: usize,
) -> f64 {
    let max_depression = max_signed_angle(
        dem, row, col, z0, dr_step, dc_step, radius, cell_size, rows, cols, -1.0,
    );
    (90.0_f64.to_radians() - max_depression).to_degrees()
}

/// Maximum of `atan(sign · (z − z0) / d)` over the samples of one ray, with no
/// clamp at zero. `d` is the horizontal distance to the cell actually sampled
/// (the rounded grid position), so diagonal rays use the correct distance.
/// Returns `NaN` if the ray leaves the grid or hits NoData before any sample.
#[allow(clippy::too_many_arguments)]
fn max_signed_angle(
    dem: &Raster<f64>,
    row: usize,
    col: usize,
    z0: f64,
    dr_step: f64,
    dc_step: f64,
    radius: usize,
    cell_size: f64,
    rows: usize,
    cols: usize,
    sign: f64,
) -> f64 {
    let mut max_angle = f64::NEG_INFINITY;

    for step in 1..=radius {
        let fr = row as f64 + dr_step * step as f64;
        let fc = col as f64 + dc_step * step as f64;
        let nr = fr.round() as isize;
        let nc = fc.round() as isize;

        if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
            break;
        }

        let z = unsafe { dem.get_unchecked(nr as usize, nc as usize) };
        if z.is_nan() {
            break;
        }

        let dr = nr as f64 - row as f64;
        let dc = nc as f64 - col as f64;
        let dist = (dr * dr + dc * dc).sqrt() * cell_size;
        if dist < f64::EPSILON {
            continue;
        }

        let angle = (sign * (z - z0) / dist).atan();
        if angle > max_angle {
            max_angle = angle;
        }
    }

    if max_angle == f64::NEG_INFINITY {
        f64::NAN
    } else {
        max_angle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    #[test]
    fn test_positive_openness_flat() {
        let mut dem = Raster::filled(21, 21, 100.0_f64);
        dem.set_transform(GeoTransform::new(0.0, 21.0, 1.0, -1.0));

        let result = positive_openness(&dem, OpennessParams::default()).unwrap();
        let v = result.get(10, 10).unwrap();
        assert!(
            (v - 90.0).abs() < 1.0,
            "Flat openness should be ~90°, got {}",
            v
        );
    }

    #[test]
    fn test_positive_openness_pit() {
        let mut dem = Raster::new(21, 21);
        dem.set_transform(GeoTransform::new(0.0, 21.0, 1.0, -1.0));
        for row in 0..21 {
            for col in 0..21 {
                let dx = col as f64 - 10.0;
                let dy = row as f64 - 10.0;
                dem.set(row, col, (dx * dx + dy * dy).sqrt() * 10.0)
                    .unwrap();
            }
        }

        let result = positive_openness(&dem, OpennessParams::default()).unwrap();
        let center = result.get(10, 10).unwrap();
        assert!(
            center < 80.0,
            "Pit should have lower positive openness, got {}",
            center
        );
    }

    #[test]
    fn test_negative_openness_peak() {
        let mut dem = Raster::new(21, 21);
        dem.set_transform(GeoTransform::new(0.0, 21.0, 1.0, -1.0));
        for row in 0..21 {
            for col in 0..21 {
                let dx = col as f64 - 10.0;
                let dy = row as f64 - 10.0;
                dem.set(row, col, 100.0 - (dx * dx + dy * dy).sqrt() * 5.0)
                    .unwrap();
            }
        }

        let result = negative_openness(&dem, OpennessParams::default()).unwrap();
        let center = result.get(10, 10).unwrap();
        assert!(
            center < 80.0,
            "Peak should have lower negative openness, got {}",
            center
        );
    }

    fn grid(n: usize, f: impl Fn(f64, f64) -> f64) -> Raster<f64> {
        let mut dem = Raster::new(n, n);
        dem.set_transform(GeoTransform::new(0.0, n as f64, 1.0, -1.0));
        let c = (n / 2) as f64;
        for row in 0..n {
            for col in 0..n {
                dem.set(row, col, f(col as f64 - c, row as f64 - c))
                    .unwrap();
            }
        }
        dem
    }

    /// Yokoyama et al. (2002): convex forms have positive openness > 90°.
    /// For a cone with 30° flanks every zenith angle is 90° + 30° = 120°.
    #[test]
    fn test_positive_openness_peak_exceeds_90() {
        let t = 30.0_f64.to_radians().tan();
        let dem = grid(21, |dx, dy| 100.0 - (dx * dx + dy * dy).sqrt() * t);
        let v = positive_openness(&dem, OpennessParams::default())
            .unwrap()
            .get(10, 10)
            .unwrap();
        assert!((v - 120.0).abs() < 1e-9, "peak positive openness {v}");
    }

    /// Concave forms have negative openness > 90° (cone pit, 30° flanks).
    #[test]
    fn test_negative_openness_pit_exceeds_90() {
        let t = 30.0_f64.to_radians().tan();
        let dem = grid(21, |dx, dy| (dx * dx + dy * dy).sqrt() * t);
        let r = negative_openness(&dem, OpennessParams::default()).unwrap();
        let v = r.get(10, 10).unwrap();
        assert!((v - 120.0).abs() < 1e-9, "pit negative openness {v}");
        // and the pit's positive openness is the complement: 90 - 30 = 60
        let p = positive_openness(&dem, OpennessParams::default())
            .unwrap()
            .get(10, 10)
            .unwrap();
        assert!((p - 60.0).abs() < 1e-9, "pit positive openness {p}");
    }

    /// A uniformly inclined plane has openness 90° (opposite directions
    /// cancel), including the diagonal rays, whose distance must be measured
    /// to the cell actually sampled.
    #[test]
    fn test_openness_inclined_plane_is_90() {
        let dem = grid(41, |dx, dy| 0.5 * dx + 0.2 * dy);
        for positive in [true, false] {
            let r = compute_openness(&dem, OpennessParams::default(), positive).unwrap();
            let v = r.get(20, 20).unwrap();
            assert!((v - 90.0).abs() < 1e-9, "plane openness ({positive}) {v}");
        }
        // Single-direction check on a diagonal ray of the plane z = 0.5 x:
        // the true elevation angle is atan(0.5 / sqrt(2)) for every sample.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let a = compute_positive_angle(&dem, 20, 20, 0.0, s, s, 10, 1.0, 41, 41);
        let expected = 90.0 - (0.5 * s + 0.2 * s).atan().to_degrees();
        assert!(
            (a - expected).abs() < 1e-9,
            "diagonal angle {a} vs {expected}"
        );
    }

    /// Edge cells average only the directions that have samples; a cell with
    /// no valid neighbour in any direction is NoData.
    #[test]
    fn test_openness_edges_and_isolated_cell() {
        let dem = grid(21, |_, _| 100.0);
        let r = positive_openness(&dem, OpennessParams::default()).unwrap();
        let corner = r.get(0, 0).unwrap();
        assert!((corner - 90.0).abs() < 1e-9, "corner {corner}");
        let single = Raster::filled(1, 1, 5.0_f64);
        let r = negative_openness(&single, OpennessParams::default()).unwrap();
        assert!(r.get(0, 0).unwrap().is_nan());
    }
}
