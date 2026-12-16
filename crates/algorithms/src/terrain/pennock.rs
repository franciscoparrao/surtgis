//! Pennock Landform Classification (1987)
//!
//! Classifies terrain into 7 landform elements based on slope,
//! profile curvature, and plan curvature:
//!
//! | Class | Name                    | Slope    | Profile   | Plan        |
//! |-------|------------------------|----------|-----------|-------------|
//! | 1     | Level                  | ≤ thresh | -         | -           |
//! | 2     | Divergent shoulder     | > thresh | > 0       | > 0         |
//! | 3     | Convergent shoulder    | > thresh | > 0       | < 0         |
//! | 4     | Divergent backslope    | > thresh | ≈ 0       | > 0         |
//! | 5     | Convergent backslope   | > thresh | ≈ 0       | < 0         |
//! | 6     | Divergent footslope    | > thresh | < 0       | > 0         |
//! | 7     | Convergent footslope   | > thresh | < 0       | < 0         |
//!
//! Profile curvature > 0 = convex (shoulder), < 0 = concave (footslope).
//! Plan curvature > 0 = divergent, < 0 = convergent.
//!
//! Curvature thresholds are in **degrees per metre** (°/m), as in Pennock
//! et al. (1987) and WhiteboxTools `PennockLandformClass`: the defaults are
//! slope 3°, profile curvature ±0.10 °/m and plan curvature 0 °/m. The
//! curvatures (Evans-Young, 1/m = rad/m) are converted to °/m before the
//! comparison.
//!
//! Reference: Pennock, Zebarth & De Jong (1987) "Landform classification
//! and soil distribution in hummocky terrain, Saskatchewan"

use crate::maybe_rayon::*;
use crate::terrain::{CurvatureParams, CurvatureType, SlopeParams, SlopeUnits, curvature, slope};
use ndarray::Array2;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

/// Parameters for Pennock classification.
#[derive(Debug, Clone)]
pub struct PennockParams {
    /// Slope threshold in degrees below which terrain is "level" (default 3.0)
    pub slope_threshold: f64,
    /// Profile curvature threshold in degrees per metre (°/m): values within
    /// ±this are "linear/backslope" (default 0.1 °/m, Pennock et al. 1987;
    /// equals 0.001745 1/m)
    pub profile_curv_threshold: f64,
    /// Plan curvature threshold in degrees per metre (°/m): cells with plan
    /// curvature above it are divergent, the rest convergent
    /// (default 0.0 = split at zero)
    pub plan_curv_threshold: f64,
}

impl Default for PennockParams {
    fn default() -> Self {
        Self {
            slope_threshold: 3.0,
            profile_curv_threshold: 0.1,
            plan_curv_threshold: 0.0,
        }
    }
}

/// Pennock landform class codes.
pub const PENNOCK_LEVEL: u8 = 1;
pub const PENNOCK_DIV_SHOULDER: u8 = 2;
pub const PENNOCK_CONV_SHOULDER: u8 = 3;
pub const PENNOCK_DIV_BACKSLOPE: u8 = 4;
pub const PENNOCK_CONV_BACKSLOPE: u8 = 5;
pub const PENNOCK_DIV_FOOTSLOPE: u8 = 6;
pub const PENNOCK_CONV_FOOTSLOPE: u8 = 7;

/// Classify terrain using Pennock (1987) method.
///
/// Returns a raster with class codes 1-7 (see constants above).
pub fn pennock(dem: &Raster<f64>, params: PennockParams) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();

    // Compute inputs
    let slp = slope(
        dem,
        SlopeParams {
            units: SlopeUnits::Degrees,
            z_factor: 1.0,
        },
    )?;
    let prof = curvature(
        dem,
        CurvatureParams {
            curvature_type: CurvatureType::Profile,
            z_factor: 1.0,
            ..CurvatureParams::default()
        },
    )?;
    let plan = curvature(
        dem,
        CurvatureParams {
            curvature_type: CurvatureType::Plan,
            z_factor: 1.0,
            ..CurvatureParams::default()
        },
    )?;

    let st = params.slope_threshold;
    let pct = params.profile_curv_threshold;
    let plct = params.plan_curv_threshold;

    let output_data: Vec<f64> = (0..rows)
        .into_par_iter()
        .flat_map(|row| {
            let mut row_data = vec![f64::NAN; cols];

            for col in 0..cols {
                let elev = unsafe { dem.get_unchecked(row, col) };
                if dem.is_nodata(elev) {
                    continue;
                }

                let s = unsafe { slp.get_unchecked(row, col) };
                // curvature() returns 1/m (rad/m); thresholds are in °/m.
                let pc = unsafe { prof.get_unchecked(row, col) }.to_degrees();
                let plc = unsafe { plan.get_unchecked(row, col) }.to_degrees();

                if s.is_nan() || pc.is_nan() || plc.is_nan() {
                    continue;
                }

                let class = if s <= st {
                    PENNOCK_LEVEL
                } else if pc > pct {
                    // Convex profile = shoulder
                    if plc > plct {
                        PENNOCK_DIV_SHOULDER
                    } else {
                        PENNOCK_CONV_SHOULDER
                    }
                } else if pc < -pct {
                    // Concave profile = footslope
                    if plc > plct {
                        PENNOCK_DIV_FOOTSLOPE
                    } else {
                        PENNOCK_CONV_FOOTSLOPE
                    }
                } else {
                    // Linear profile = backslope
                    if plc > plct {
                        PENNOCK_DIV_BACKSLOPE
                    } else {
                        PENNOCK_CONV_BACKSLOPE
                    }
                };

                row_data[col] = class as f64;
            }

            row_data
        })
        .collect();

    let mut output = dem.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() = Array2::from_shape_vec((rows, cols), output_data)
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    #[test]
    fn test_flat_is_level() {
        let mut dem = Raster::filled(10, 10, 100.0);
        dem.set_transform(GeoTransform::new(0.0, 10.0, 1.0, -1.0));

        let result = pennock(&dem, PennockParams::default()).unwrap();
        let v = result.get(5, 5).unwrap();
        if !v.is_nan() {
            assert!(
                (v - PENNOCK_LEVEL as f64).abs() < 0.5,
                "Flat DEM should be Level (1), got {}",
                v
            );
        }
    }

    /// Cylinder z = 0.2·x − c·x²/2 on a 10 m grid (slope ≈ 11.3°, plan
    /// curvature 0). Its profile curvature at the centre is
    /// c / (1 + 0.2²)^1.5 ≈ 0.943·c in 1/m.
    fn cylinder(c: f64) -> Raster<f64> {
        let n = 21;
        let mut dem = Raster::new(n, n);
        dem.set_transform(GeoTransform::new(0.0, 210.0, 10.0, -10.0));
        for r in 0..n {
            for col in 0..n {
                let x = (col as f64 - 10.0) * 10.0;
                dem.set(r, col, 500.0 + 0.2 * x - c * x * x / 2.0).unwrap();
            }
        }
        dem
    }

    fn centre_class(c: f64, params: PennockParams) -> u8 {
        pennock(&cylinder(c), params).unwrap().get(10, 10).unwrap() as u8
    }

    #[test]
    fn test_threshold_is_degrees_per_metre() {
        // kv ≈ 0.0047 1/m = 0.27 °/m: beyond the default ±0.1 °/m, so the
        // convex cell is a shoulder and the concave one a footslope
        // (Pennock et al. 1987; WhiteboxTools PennockLandformClass).
        let convex = centre_class(0.005, PennockParams::default());
        assert!(
            convex == PENNOCK_DIV_SHOULDER || convex == PENNOCK_CONV_SHOULDER,
            "convex 0.27 deg/m should be a shoulder, got {convex}"
        );
        let concave = centre_class(-0.005, PennockParams::default());
        assert!(
            concave == PENNOCK_DIV_FOOTSLOPE || concave == PENNOCK_CONV_FOOTSLOPE,
            "concave -0.27 deg/m should be a footslope, got {concave}"
        );
    }

    #[test]
    fn test_threshold_boundary_degrees_per_metre() {
        // kv ≈ 0.00094 1/m = 0.054 °/m: inside ±0.1 °/m → backslope.
        let weak = centre_class(0.001, PennockParams::default());
        assert!(
            weak == PENNOCK_DIV_BACKSLOPE || weak == PENNOCK_CONV_BACKSLOPE,
            "0.054 deg/m should be a backslope, got {weak}"
        );
        // Lowering the threshold to 0.03 °/m makes the same cell a shoulder.
        let strict = centre_class(
            0.001,
            PennockParams {
                profile_curv_threshold: 0.03,
                ..PennockParams::default()
            },
        );
        assert!(
            strict == PENNOCK_DIV_SHOULDER || strict == PENNOCK_CONV_SHOULDER,
            "0.054 deg/m with threshold 0.03 deg/m should be a shoulder, got {strict}"
        );
    }

    #[test]
    fn test_classes_in_range() {
        let mut dem = Raster::new(20, 20);
        dem.set_transform(GeoTransform::new(0.0, 20.0, 1.0, -1.0));
        for r in 0..20 {
            for c in 0..20 {
                let x = c as f64 - 10.0;
                let y = r as f64 - 10.0;
                dem.set(r, c, 500.0 - x * x - y * y + (x * 0.5).sin() * 20.0)
                    .unwrap();
            }
        }

        let result = pennock(&dem, PennockParams::default()).unwrap();
        for r in 0..20 {
            for c in 0..20 {
                let v = result.get(r, c).unwrap();
                if !v.is_nan() {
                    assert!(
                        v >= 1.0 && v <= 7.0,
                        "Class should be 1-7, got {} at ({},{})",
                        v,
                        r,
                        c
                    );
                }
            }
        }
    }
}
