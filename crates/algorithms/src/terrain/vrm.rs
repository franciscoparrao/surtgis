//! Vector Ruggedness Measure (VRM)
//!
//! Measures terrain ruggedness as the dispersion of surface normal vectors
//! in a neighborhood. Unlike TRI which uses elevation differences, VRM
//! captures both slope and aspect variation simultaneously.
//!
//! ```text
//! VRM = 1 - |R| / n
//! ```
//! where R is the resultant vector of all unit normal vectors in the
//! neighborhood and n is the number of cells.
//!
//! VRM ranges from 0 (flat or uniformly tilted) to 1 (maximally rugged).
//! It is less correlated with slope than elevation-difference indices — a
//! steep but uniform hillside has low VRM — but it is not independent of
//! slope: the normals are built from the true slope angle, so for a given
//! aspect pattern steeper terrain disperses them more.
//!
//! Slope and aspect use Horn's gradient divided by `8 · cell_size`, as in
//! the standard GIS slope/aspect grids Sappington et al. (2007) build the
//! normals from. Cell sizes come from the raster's geotransform (per-row
//! metric sizes on a geographic CRS, as in [`super::slope`]), so the
//! horizontal and vertical units must agree.
//!
//! Reference:
//! Sappington, J.M., Longshore, K.M. & Thompson, D.B. (2007).
//! Quantifying landscape ruggedness for animal habitat analysis.
//! Journal of Wildlife Management, 71(5), 1419–1425.

use super::spheroidal_grid::{CellSizes, SpheroidalParams, cell_dimensions};
use crate::maybe_rayon::*;
use ndarray::Array2;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

/// Parameters for VRM calculation
#[derive(Debug, Clone)]
pub struct VrmParams {
    /// Neighborhood radius in cells (default 1 → 3×3 window)
    pub radius: usize,
}

impl Default for VrmParams {
    fn default() -> Self {
        Self { radius: 1 }
    }
}

/// Compute the unit surface normal vector at a single cell using Horn's
/// (1981) gradient, `dz/dx = Σ / (8·dx)` and `dz/dy = Σ / (8·dy)`.
/// `eight_dx`/`eight_dy` are `8 · cell_size` for the cell's row (metric
/// on geographic grids). Returns `(nx, ny, nz)` or `None` if the cell is
/// on the border or any 3×3 stencil neighbor is NaN.
///
/// Shared per-cell kernel for the batch (`vrm`) and streaming
/// (`VrmStreaming`) paths.
#[inline]
fn normal_at(
    data: &Array2<f64>,
    row: usize,
    col: usize,
    eight_dx: f64,
    eight_dy: f64,
) -> Option<(f64, f64, f64)> {
    let (rows, cols) = data.dim();
    if row == 0 || row >= rows - 1 || col == 0 || col >= cols - 1 {
        return None;
    }

    let z1 = data[[row - 1, col - 1]];
    let z2 = data[[row - 1, col]];
    let z3 = data[[row - 1, col + 1]];
    let z4 = data[[row, col - 1]];
    let z6 = data[[row, col + 1]];
    let z7 = data[[row + 1, col - 1]];
    let z8 = data[[row + 1, col]];
    let z9 = data[[row + 1, col + 1]];

    if z1.is_nan()
        || z2.is_nan()
        || z3.is_nan()
        || z4.is_nan()
        || z6.is_nan()
        || z7.is_nan()
        || z8.is_nan()
        || z9.is_nan()
    {
        return None;
    }

    // Horn's method, scaled to a true gradient (rise over run)
    let dz_dx = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) / eight_dx;
    let dz_dy = ((z7 + 2.0 * z8 + z9) - (z1 + 2.0 * z2 + z3)) / eight_dy;

    // Slope angle
    let slope = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt().atan();

    // Aspect angle (radians, 0=north, clockwise)
    let aspect = if dz_dx.abs() < 1e-15 && dz_dy.abs() < 1e-15 {
        0.0
    } else {
        let a = (-dz_dy).atan2(-dz_dx);
        if a < 0.0 {
            a + 2.0 * std::f64::consts::PI
        } else {
            a
        }
    };

    // Unit normal vector components
    let sin_s = slope.sin();
    let cos_s = slope.cos();
    Some((sin_s * aspect.sin(), sin_s * aspect.cos(), cos_s))
}

/// Compute the Vector Ruggedness Measure.
///
/// # Algorithm
///
/// 1. For each cell, compute slope and aspect from a 3×3 window (Horn's
///    method, gradient divided by `8 · cell_size`; cell sizes from the
///    geotransform, per-row metric on a geographic CRS)
/// 2. Convert to unit surface normal vector: (sin(slope)·sin(aspect), sin(slope)·cos(aspect), cos(slope))
/// 3. In the neighborhood of radius r, sum all normal vectors → resultant R
/// 4. VRM = 1 - |R| / n where n is the number of valid cells
///
/// # Arguments
/// * `dem` — Input DEM raster
/// * `params` — VRM parameters (neighborhood radius)
///
/// # Returns
/// `Raster<f64>` with VRM values in [0, 1].
pub fn vrm(dem: &Raster<f64>, params: VrmParams) -> Result<Raster<f64>> {
    let rows = dem.rows();
    let cols = dem.cols();

    if rows < 3 || cols < 3 {
        return Err(Error::Algorithm("DEM must be at least 3×3 for VRM".into()));
    }

    let data = dem.data();
    let r = params.radius;
    let cell_sizes = CellSizes::for_dem(dem);

    // Step 1: Compute unit normal vectors (nx, ny, nz) for each cell
    // using Horn's method for slope and aspect
    let mut nx = Array2::from_elem((rows, cols), f64::NAN);
    let mut ny = Array2::from_elem((rows, cols), f64::NAN);
    let mut nz = Array2::from_elem((rows, cols), f64::NAN);

    // Compute normals for interior cells (need 1-cell border for Horn)
    for row in 1..rows - 1 {
        let (dx, dy) = cell_sizes.at_row(row);
        for col in 1..cols - 1 {
            if let Some((vx, vy, vz)) = normal_at(data, row, col, 8.0 * dx, 8.0 * dy) {
                nx[[row, col]] = vx;
                ny[[row, col]] = vy;
                nz[[row, col]] = vz;
            }
        }
    }

    // Step 2: Compute VRM using neighborhood averaging of normal vectors
    let output_data = par_map_rows(rows, cols, |row, out_row| {
        // Need border of r+1 (r for neighborhood + 1 for normal computation)
        if row < r + 1 || row >= rows - r - 1 {
            return;
        }

        #[allow(clippy::needless_range_loop)]
        for col in (r + 1)..(cols - r - 1) {
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut sum_z = 0.0;
            let mut count = 0_usize;

            for nr in row.saturating_sub(r)..=(row + r).min(rows - 1) {
                for nc in col.saturating_sub(r)..=(col + r).min(cols - 1) {
                    let vx = nx[[nr, nc]];
                    if !vx.is_nan() {
                        sum_x += vx;
                        sum_y += ny[[nr, nc]];
                        sum_z += nz[[nr, nc]];
                        count += 1;
                    }
                }
            }

            if count > 0 {
                let resultant = (sum_x * sum_x + sum_y * sum_y + sum_z * sum_z).sqrt();
                out_row[col] = 1.0 - resultant / count as f64;
            }
        }
    });

    let mut output = Raster::new(rows, cols);
    output.set_transform(*dem.transform());
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() = output_data;

    Ok(output)
}

// ─── Streaming implementation ──────────────────────────────────────────

/// Streaming VRM calculator implementing `WindowAlgorithm`.
///
/// Processes a DEM strip-by-strip with bounded memory.
/// Uses the same Sappington et al. (2007) method as `vrm()`:
/// `VRM = 1 - |R| / n` where R is the resultant of unit normal vectors.
///
/// The kernel radius is `radius + 1` because VRM needs a 3x3 Horn window
/// to compute normals at each neighbor, plus the neighborhood radius.
#[derive(Debug, Clone)]
pub struct VrmStreaming {
    /// Neighborhood radius in cells.
    pub radius: usize,
}

impl Default for VrmStreaming {
    fn default() -> Self {
        Self { radius: 1 }
    }
}

impl VrmStreaming {
    /// Shared body of `process_chunk` and `process_chunk_geo`.
    /// `eight_at(ir)` returns `(8·dx, 8·dy)` for input row `ir`.
    fn process_with<F>(&self, input: &Array2<f64>, output: &mut Array2<f64>, eight_at: F)
    where
        F: Fn(usize) -> (f64, f64) + Sync,
    {
        let (in_rows, cols) = input.dim();
        let kr = self.radius + 1; // kernel radius (the value returned by kernel_radius)
        let r = self.radius;

        output
            .as_slice_mut()
            .expect("process_chunk output must be in standard layout")
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(row_out, out_row)| {
                let ir = row_out + kr; // input row corresponding to output row

                // Check vertical edges: need full kernel above and below
                if ir < kr || ir + kr >= in_rows {
                    out_row.fill(f64::NAN);
                    return;
                }

                let row_sizes: Vec<(f64, f64)> = ((ir - r)..=(ir + r)).map(&eight_at).collect();

                for (c, out_v) in out_row.iter_mut().enumerate() {
                    // Check horizontal edges: need r+1 on each side
                    if c < kr || c + kr >= cols {
                        *out_v = f64::NAN;
                        continue;
                    }

                    // Sum normal vectors in the neighborhood
                    let mut sum_x = 0.0;
                    let mut sum_y = 0.0;
                    let mut sum_z = 0.0;
                    let mut count = 0_usize;

                    for (k, nr) in ((ir - r)..=(ir + r)).enumerate() {
                        let (e_dx, e_dy) = row_sizes[k];
                        for nc in (c - r)..=(c + r) {
                            if let Some((nx, ny, nz)) = normal_at(input, nr, nc, e_dx, e_dy) {
                                sum_x += nx;
                                sum_y += ny;
                                sum_z += nz;
                                count += 1;
                            }
                        }
                    }

                    if count > 0 {
                        let resultant = (sum_x * sum_x + sum_y * sum_y + sum_z * sum_z).sqrt();
                        *out_v = 1.0 - resultant / count as f64;
                    } else {
                        *out_v = f64::NAN;
                    }
                }
            });
    }
}

impl surtgis_core::WindowAlgorithm for VrmStreaming {
    fn kernel_radius(&self) -> usize {
        // Need radius for neighborhood + 1 for Horn's method at the border neighbors
        self.radius + 1
    }

    fn process_chunk(
        &self,
        input: &Array2<f64>,
        output: &mut Array2<f64>,
        _nodata: Option<f64>,
        cell_size_x: f64,
        cell_size_y: f64,
    ) {
        let eight = (8.0 * cell_size_x, 8.0 * cell_size_y);
        self.process_with(input, output, |_| eight);
    }

    /// Geographic (lon/lat) rasters: per-row metric cell sizes, matching
    /// the batch path's `CellSizes::for_dem`/`at_row`.
    fn process_chunk_geo(
        &self,
        input: &Array2<f64>,
        output: &mut Array2<f64>,
        nodata: Option<f64>,
        cell_size_x: f64,
        cell_size_y: f64,
        geo_ctx: Option<surtgis_core::GeoRowContext>,
    ) {
        let Some(ctx) = geo_ctx else {
            return self.process_chunk(input, output, nodata, cell_size_x, cell_size_y);
        };
        let kr = self.radius + 1;
        self.process_with(input, output, |ir| {
            // Input row `ir` is absolute row `row_offset + ir - kr`; rows in
            // the halo above the raster are NaN and never yield a normal.
            let abs_row = (ctx.row_offset + ir) as f64 - kr as f64;
            let lat = ctx.origin_y + (abs_row + 0.5) * ctx.pixel_height;
            let dims = cell_dimensions(lat, cell_size_x, cell_size_y, &SpheroidalParams::default());
            (8.0 * dims.dx, 8.0 * dims.dy)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::raster::GeoTransform;

    fn flat_dem(rows: usize, cols: usize) -> Raster<f64> {
        let mut r = Raster::new(rows, cols);
        r.set_transform(GeoTransform::new(0.0, rows as f64 * 10.0, 10.0, -10.0));
        *r.data_mut() = Array2::from_elem((rows, cols), 100.0);
        r
    }

    fn tilted_dem(rows: usize, cols: usize) -> Raster<f64> {
        let mut data = Array2::zeros((rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                data[[r, c]] = c as f64 * 10.0; // uniform slope in x
            }
        }
        let mut r = Raster::new(rows, cols);
        r.set_transform(GeoTransform::new(0.0, rows as f64 * 10.0, 10.0, -10.0));
        *r.data_mut() = data;
        r
    }

    fn rugged_dem(rows: usize, cols: usize) -> Raster<f64> {
        let mut data = Array2::zeros((rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                // Pseudo-random surface with varying slopes and aspects
                data[[r, c]] = ((r * 7 + c * 13) % 17) as f64 * 10.0;
            }
        }
        let mut r = Raster::new(rows, cols);
        r.set_transform(GeoTransform::new(0.0, rows as f64 * 10.0, 10.0, -10.0));
        *r.data_mut() = data;
        r
    }

    #[test]
    fn test_vrm_flat() {
        let dem = flat_dem(10, 10);
        let result = vrm(&dem, VrmParams::default()).unwrap();

        // Flat surface: all normals point straight up → VRM = 0
        for row in 2..8 {
            for col in 2..8 {
                let v = result.get(row, col).unwrap();
                if !v.is_nan() {
                    assert!(
                        v.abs() < 0.01,
                        "VRM on flat should be ~0, got {:.4} at ({},{})",
                        v,
                        row,
                        col
                    );
                }
            }
        }
    }

    #[test]
    fn test_vrm_tilted_uniform() {
        let dem = tilted_dem(10, 10);
        let result = vrm(&dem, VrmParams::default()).unwrap();

        // Uniformly tilted: all normals point same direction → VRM ≈ 0
        for row in 2..8 {
            for col in 2..8 {
                let v = result.get(row, col).unwrap();
                if !v.is_nan() {
                    assert!(
                        v < 0.05,
                        "VRM on uniform slope should be near 0, got {:.4} at ({},{})",
                        v,
                        row,
                        col
                    );
                }
            }
        }
    }

    #[test]
    fn test_vrm_rugged() {
        let dem = rugged_dem(10, 10);
        let result = vrm(&dem, VrmParams::default()).unwrap();

        // Rugged surface: normals point in many directions → VRM > 0
        let center = result.get(5, 5).unwrap();
        assert!(
            !center.is_nan() && center > 0.1,
            "VRM on rugged terrain should be high, got {:.4}",
            center
        );
    }

    #[test]
    fn test_vrm_range() {
        let dem = rugged_dem(10, 10);
        let result = vrm(&dem, VrmParams::default()).unwrap();

        for row in 0..10 {
            for col in 0..10 {
                let v = result.get(row, col).unwrap();
                if !v.is_nan() {
                    assert!(
                        v >= -0.001 && v <= 1.001,
                        "VRM should be in [0,1], got {:.4} at ({},{})",
                        v,
                        row,
                        col
                    );
                }
            }
        }
    }

    /// V-shaped valley: z = |c - c0| · dz on a grid of cell size `cs`.
    fn v_valley(rows: usize, cols: usize, cs: f64, dz: f64) -> Raster<f64> {
        let c0 = (cols / 2) as f64;
        let mut data = Array2::zeros((rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                data[[r, c]] = (c as f64 - c0).abs() * dz;
            }
        }
        let mut r = Raster::new(rows, cols);
        r.set_transform(GeoTransform::new(0.0, rows as f64 * cs, cs, -cs));
        *r.data_mut() = data;
        r
    }

    #[test]
    fn test_vrm_normal_uses_true_slope() {
        // 10 m rise per 10 m cell = 45° plane. The normal's vertical
        // component must be cos(45°), not cos(atan(8·10·1)).
        let dem = tilted_dem(5, 5);
        let cs = CellSizes::for_dem(&dem);
        let (dx, dy) = cs.at_row(2);
        let (_, _, nz) = normal_at(dem.data(), 2, 2, 8.0 * dx, 8.0 * dy).unwrap();
        let expected = std::f64::consts::FRAC_PI_4.cos();
        assert!(
            (nz - expected).abs() < 1e-12,
            "nz on a 45° plane: expected {expected}, got {nz}"
        );
    }

    #[test]
    fn test_vrm_v_valley_analytic() {
        // Window centred on the valley axis: 3 normals tilted +θ, 3 flat
        // (Horn gradient is 0 on the axis), 3 tilted −θ. The resultant is
        // (0, 0, 6·cosθ + 3), so VRM = 2·(1 − cosθ)/3.
        for &(cs, dz) in &[(10.0, 10.0), (30.0, 3.0), (1.0, 0.25), (5.0, 20.0)] {
            let dem = v_valley(9, 9, cs, dz);
            let out = vrm(&dem, VrmParams::default()).unwrap();
            let theta = (dz / cs as f64).atan();
            let expected = 2.0 * (1.0 - theta.cos()) / 3.0;
            let got = out.get(4, 4).unwrap();
            assert!(
                (got - expected).abs() < 1e-12,
                "cs={cs} dz={dz}: expected VRM {expected}, got {got}"
            );
        }
    }

    #[test]
    fn test_vrm_invariant_to_uniform_rescaling() {
        // Scaling the cell size and the elevations by the same factor
        // preserves every slope angle, so VRM must not change.
        let a = rugged_dem(12, 12);
        let mut b = a.clone();
        b.set_transform(GeoTransform::new(0.0, 12.0 * 30.0, 30.0, -30.0));
        b.data_mut().mapv_inplace(|z| z * 3.0);
        let va = vrm(&a, VrmParams::default()).unwrap();
        let vb = vrm(&b, VrmParams::default()).unwrap();
        for row in 2..10 {
            for col in 2..10 {
                let (x, y) = (va.get(row, col).unwrap(), vb.get(row, col).unwrap());
                assert!((x - y).abs() < 1e-12, "({row},{col}): {x} vs {y}");
            }
        }
    }

    #[test]
    fn test_vrm_depends_on_cell_size() {
        // Same elevations, coarser cells → gentler slopes → lower VRM.
        let fine = rugged_dem(12, 12);
        let mut coarse = fine.clone();
        coarse.set_transform(GeoTransform::new(0.0, 12.0 * 100.0, 100.0, -100.0));
        let vf = vrm(&fine, VrmParams::default()).unwrap().get(6, 6).unwrap();
        let vc = vrm(&coarse, VrmParams::default())
            .unwrap()
            .get(6, 6)
            .unwrap();
        assert!(vc < vf, "coarser cells must give lower VRM: {vc} vs {vf}");
    }

    #[test]
    fn test_vrm_geographic_uses_metric_cell_size() {
        use super::super::spheroidal_grid::{SpheroidalParams, cell_dimensions};
        // V valley on an EPSG:4326 grid at 45°S: the batch path must use the
        // per-row metric cell size, like slope() does.
        let px = 0.001;
        let mut dem = v_valley(9, 9, 1.0, 20.0);
        dem.set_transform(GeoTransform::new(-71.0, -45.0, px, -px));
        dem.set_crs(Some(surtgis_core::crs::CRS::from_epsg(4326)));
        let out = vrm(&dem, VrmParams::default()).unwrap();
        let lat = -45.0 + 4.5 * (-px);
        let dims = cell_dimensions(lat, px, px, &SpheroidalParams::default());
        let theta = (20.0 / dims.dx).atan();
        let expected = 2.0 * (1.0 - theta.cos()) / 3.0;
        let got = out.get(4, 4).unwrap();
        // The three rows of the window have slightly different metric dx;
        // the centre-row value is accurate to well under 1e-4.
        assert!(
            (got - expected).abs() < 1e-4,
            "geographic VRM: expected {expected}, got {got}"
        );
    }

    #[test]
    fn test_vrm_larger_radius() {
        let dem = rugged_dem(20, 20);
        let r1 = vrm(&dem, VrmParams { radius: 1 }).unwrap();
        let r3 = vrm(&dem, VrmParams { radius: 3 }).unwrap();

        // Both should produce valid results
        let v1 = r1.get(10, 10).unwrap();
        let v3 = r3.get(10, 10).unwrap();
        assert!(!v1.is_nan() && !v3.is_nan());
    }
}
