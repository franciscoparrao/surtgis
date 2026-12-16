//! Surface curvature from DEMs
//!
//! Calculates profile, plan and general (mean) curvature using second-order
//! partial derivatives estimated from a 3×3 neighborhood.
//!
//! ```text
//! a b c      z1 z2 z3
//! d e f  ->  z4 z5 z6
//! g h i      z7 z8 z9
//! ```
//!
//! Supports two derivative estimation methods:
//!
//! - **Evans-Young** (default): Weighted least-squares on all 9 cells.
//!   More robust — recommended by Florinsky (2025).
//! - **Zevenbergen-Thorne**: Central differences on cardinal/diagonal neighbors.
//!   Legacy method, available for backward compatibility.
//!
//! And two curvature formula variants:
//!
//! - **Full** (default): Includes √(1+p²+q²) denominators.
//!   Correct on steep terrain.
//! - **Simplified**: Omits denominators. Only valid for gentle slopes (<10°).
//!   Error >15% at 30°, >30% at 45°.

use crate::maybe_rayon::*;
use ndarray::Array2;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

/// Which curvature to compute
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CurvatureType {
    /// General (mean) curvature: -(d²z/dx² + d²z/dy²) / 2
    #[default]
    General,
    /// Profile curvature: along the direction of maximum slope
    Profile,
    /// Plan (tangential) curvature: perpendicular to the slope direction
    Plan,
}

/// Method for estimating partial derivatives from the 3×3 neighborhood
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DerivativeMethod {
    /// Evans-Young (1979/1978): weighted least-squares using all 9 cells.
    /// Recommended by Florinsky (2025) as the standard 3×3 approach.
    #[default]
    EvansYoung,
    /// Zevenbergen & Thorne (1987): central differences.
    /// Legacy method; less robust but widely used historically.
    ZevenbergenThorne,
}

/// Whether to use full or simplified curvature formulas
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CurvatureFormula {
    /// Full formulas with √(1+p²+q²) denominators (Florinsky 2025).
    /// Correct for all slopes. Recommended.
    #[default]
    Full,
    /// Simplified formulas omitting denominators (Z&T 1987).
    /// Only valid for gentle terrain (<10°). Error >15% at 30°.
    Simplified,
}

/// Parameters for curvature calculation
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CurvatureParams {
    /// Type of curvature to compute
    pub curvature_type: CurvatureType,
    /// Method for partial derivative estimation
    pub method: DerivativeMethod,
    /// Full vs simplified curvature formulas
    pub formula: CurvatureFormula,
    /// Vertical exaggeration applied to elevations before the gradient
    /// (GDAL/ArcGIS convention: `z' = z_factor * z`). Default 1.0.
    ///
    /// Rasters with a geographic CRS get automatic per-row metric cell
    /// sizes (`dx`, `dy` in metres at each row's latitude, as in
    /// slope/aspect/hillshade) — do NOT use the legacy `111320` cell-size
    /// hack, which relied on the pre-0.17 reciprocal semantics and cannot
    /// work for curvature anyway (second derivatives scale with 1/cell²).
    pub z_factor: f64,
}

impl Default for CurvatureParams {
    fn default() -> Self {
        Self {
            curvature_type: CurvatureType::General,
            method: DerivativeMethod::EvansYoung,
            formula: CurvatureFormula::Full,
            z_factor: 1.0,
        }
    }
}

/// Cell-size divisors for one row, derived from that row's `(dx, dy)`.
///
/// With `dx == dy == cs` every divisor equals the one the scalar
/// formulas used (`6·cs`, `3·cs²`, `4·cs²`, ...), bit for bit, so square
/// projected grids give exactly the same output as before rectangular and
/// geographic spacing were supported.
#[derive(Debug, Clone, Copy)]
struct Spacing {
    // Evans-Young: 6·dx, 6·dy, 3·dx², 3·dy², 4·dx·dy
    ey_p: f64,
    ey_q: f64,
    ey_r: f64,
    ey_t: f64,
    ey_s: f64,
    // Zevenbergen-Thorne: 2·dx, 2·dy, dx², dy², 4·dx·dy
    zt_p: f64,
    zt_q: f64,
    zt_r: f64,
    zt_t: f64,
    zt_s: f64,
}

impl Spacing {
    #[inline]
    fn new(dx: f64, dy: f64) -> Self {
        let dx2 = dx * dx;
        let dy2 = dy * dy;
        let dxdy = dx * dy;
        Self {
            ey_p: 6.0 * dx,
            ey_q: 6.0 * dy,
            ey_r: 3.0 * dx2,
            ey_t: 3.0 * dy2,
            ey_s: 4.0 * dxdy,
            zt_p: 2.0 * dx,
            zt_q: 2.0 * dy,
            zt_r: dx2,
            zt_t: dy2,
            zt_s: 4.0 * dxdy,
        }
    }
}

/// Per-cell curvature kernel shared by the batch (`curvature`) and
/// streaming (`CurvatureStreaming::process_chunk`) paths.
///
/// `z1..z9` is the validated (non-NaN) 3×3 neighborhood:
/// ```text
/// z1 z2 z3
/// z4 z5 z6
/// z7 z8 z9
/// ```
/// `sp` holds the method-specific divisors for the current row, built from
/// that row's `(dx, dy)`: the raster's pixel width/height for projected
/// grids, or per-row metric sizes for geographic ones (the same
/// `CellSizes::for_dem`/`cell_dimensions` correction slope/aspect/hillshade
/// use). x derivatives divide by dx, y derivatives by dy and the twist
/// term by dx·dy. `zf` is the vertical exaggeration (GDAL
/// convention: all five partial derivatives are linear in z, so scaling
/// them by `zf` after computation is exactly `z' = zf*z`).
///
/// Computes the Evans-Young or Zevenbergen-Thorne partial derivatives
/// (`p, q, r, s, t`) and then the requested curvature type/formula.
#[inline]
#[allow(clippy::too_many_arguments)]
fn curvature_kernel(
    z1: f64,
    z2: f64,
    z3: f64,
    z4: f64,
    z5: f64,
    z6: f64,
    z7: f64,
    z8: f64,
    z9: f64,
    sp: Spacing,
    zf: f64,
    method: DerivativeMethod,
    formula: CurvatureFormula,
    curvature_type: CurvatureType,
) -> f64 {
    // Compute partial derivatives based on method
    let (p, q, r, s, t) = match method {
        DerivativeMethod::EvansYoung => {
            let p = (z3 + z6 + z9 - z1 - z4 - z7) / sp.ey_p;
            let q = (z1 + z2 + z3 - z7 - z8 - z9) / sp.ey_q;
            let r = (z1 + z3 + z4 + z6 + z7 + z9 - 2.0 * (z2 + z5 + z8)) / sp.ey_r;
            let s = (z3 + z7 - z1 - z9) / sp.ey_s;
            let t = (z1 + z2 + z3 + z7 + z8 + z9 - 2.0 * (z4 + z5 + z6)) / sp.ey_t;
            (p, q, r, s, t)
        }
        DerivativeMethod::ZevenbergenThorne => {
            let p = (z6 - z4) / sp.zt_p;
            let q = (z2 - z8) / sp.zt_q;
            let r = (z4 - 2.0 * z5 + z6) / sp.zt_r;
            let s = (z3 - z1 - z9 + z7) / sp.zt_s;
            let t = (z2 - 2.0 * z5 + z8) / sp.zt_t;
            (p, q, r, s, t)
        }
    };

    // GDAL-convention z_factor: z' = zf·z (all derivatives linear in z)
    let (p, q, r, s, t) = (zf * p, zf * q, zf * r, zf * s, zf * t);

    let p2 = p * p;
    let q2 = q * q;
    let p2q2 = p2 + q2;

    match (curvature_type, formula) {
        // --- Full formulas (with denominators) ---
        (CurvatureType::General, CurvatureFormula::Full) => {
            let w = 1.0 + p2q2;
            -((1.0 + q2) * r - 2.0 * p * q * s + (1.0 + p2) * t) / (2.0 * w * w.sqrt())
        }
        (CurvatureType::Profile, CurvatureFormula::Full) => {
            if p2q2 < 1e-20 {
                0.0
            } else {
                let w = 1.0 + p2q2;
                -(p2 * r + 2.0 * p * q * s + q2 * t) / (p2q2 * w * w.sqrt())
            }
        }
        (CurvatureType::Plan, CurvatureFormula::Full) => {
            if p2q2 < 1e-20 {
                0.0
            } else {
                let w_sqrt = (1.0 + p2q2).sqrt();
                -(q2 * r - 2.0 * p * q * s + p2 * t) / (p2q2 * w_sqrt)
            }
        }
        // --- Simplified formulas (legacy Z&T, no denominators) ---
        (CurvatureType::General, CurvatureFormula::Simplified) => -(r + t) / 2.0,
        (CurvatureType::Profile, CurvatureFormula::Simplified) => {
            if p2q2 < 1e-20 {
                0.0
            } else {
                -(p2 * r + 2.0 * p * q * s + q2 * t) / p2q2
            }
        }
        (CurvatureType::Plan, CurvatureFormula::Simplified) => {
            if p2q2 < 1e-20 {
                0.0
            } else {
                -(q2 * r - 2.0 * p * q * s + p2 * t) / p2q2
            }
        }
    }
}

/// Calculate surface curvature from a DEM
///
/// Supports Evans-Young (default) and Zevenbergen-Thorne derivative methods,
/// and full (default) or simplified curvature formulas.
///
/// Sign convention (matches ArcGIS/Esri, verified by `test_general_curvature_bowl`
/// below: the bowl z = x² + y² yields -2.0, not +2.0): positive values
/// indicate convex surfaces (e.g. a ridge crest); negative values indicate
/// concave surfaces (e.g. a bowl or valley bottom). For profile curvature
/// this means positive = decelerating downslope flow, negative =
/// accelerating flow; for plan curvature, positive = diverging flow,
/// negative = converging flow.
///
/// Cell sizes: x derivatives use the pixel width and y derivatives the
/// pixel height, so rectangular cells are handled. A DEM whose CRS is
/// geographic (lon/lat) gets per-row metric `(dx, dy)` at each row's
/// latitude, as in slope/aspect/hillshade. A DEM with no CRS uses its
/// transform verbatim (a warning is printed if it looks like degrees).
///
/// # Arguments
/// * `dem` - Input DEM raster
/// * `params` - Curvature parameters (type, method, formula, z_factor)
///
/// # Returns
/// Raster with curvature values (1/m by default)
pub fn curvature(dem: &Raster<f64>, params: CurvatureParams) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();
    // z_factor scales the ELEVATIONS (GDAL convention). All five partial
    // derivatives (p, q, r, s, t) are linear in z, so scaling them by
    // z_factor after computation is exactly z' = zf*z. Folding zf into the
    // cell size (the old scheme) is wrong for second derivatives, where
    // the cell size enters squared.
    let zf = params.z_factor;
    // Per-axis cell sizes; per-row metric sizes on geographic CRSs.
    let cell_sizes = super::spheroidal_grid::CellSizes::for_dem(dem);
    let nodata = dem.nodata();
    let method = params.method;
    let formula = params.formula;
    let curvature_type = params.curvature_type;

    let data = dem
        .data()
        .as_slice()
        .ok_or_else(|| Error::Other("raster data must be contiguous".into()))?;

    let output_data = par_map_rows(rows, cols, |row, out_row| {
        if row == 0 || row == rows - 1 {
            return; // edge rows stay NaN
        }
        let top = &data[(row - 1) * cols..row * cols];
        let mid = &data[row * cols..(row + 1) * cols];
        let bot = &data[(row + 1) * cols..(row + 2) * cols];

        let (dx, dy) = cell_sizes.at_row(row);
        let sp = Spacing::new(dx, dy);

        for col in 1..cols - 1 {
            let z5 = mid[col];
            if z5.is_nan() || nodata.is_some_and(|nd| z5 == nd) {
                continue; // stays NaN
            }

            let (z1, z2, z3) = (top[col - 1], top[col], top[col + 1]);
            let (z4, z6) = (mid[col - 1], mid[col + 1]);
            let (z7, z8, z9) = (bot[col - 1], bot[col], bot[col + 1]);

            if [z1, z2, z3, z4, z6, z7, z8, z9].iter().any(|v| v.is_nan()) {
                continue; // stays NaN
            }

            out_row[col] = curvature_kernel(
                z1,
                z2,
                z3,
                z4,
                z5,
                z6,
                z7,
                z8,
                z9,
                sp,
                zf,
                method,
                formula,
                curvature_type,
            );
        }
    });

    let mut output = dem.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() = output_data;

    Ok(output)
}

// ─── Streaming implementation ──────────────────────────────────────────

/// Streaming curvature calculator implementing `WindowAlgorithm`.
///
/// Processes a DEM strip-by-strip with bounded memory.
/// Uses the same Evans-Young / Zevenbergen-Thorne derivative methods
/// and full/simplified curvature formulas as `curvature()`.
#[derive(Debug, Clone)]
pub struct CurvatureStreaming {
    /// Which curvature component to compute (profile, plan, mean, etc.).
    pub curvature_type: CurvatureType,
    /// Finite-difference derivative method (Evans-Young or Zevenbergen-Thorne).
    pub method: DerivativeMethod,
    /// Full or simplified curvature formula variant.
    pub formula: CurvatureFormula,
    /// Vertical exaggeration applied to elevations before the derivatives.
    pub z_factor: f64,
}

impl Default for CurvatureStreaming {
    fn default() -> Self {
        Self {
            curvature_type: CurvatureType::General,
            method: DerivativeMethod::EvansYoung,
            formula: CurvatureFormula::Full,
            z_factor: 1.0,
        }
    }
}

impl surtgis_core::WindowAlgorithm for CurvatureStreaming {
    fn kernel_radius(&self) -> usize {
        1 // 3×3 kernel
    }

    fn process_chunk(
        &self,
        input: &Array2<f64>,
        output: &mut Array2<f64>,
        nodata: Option<f64>,
        cell_size_x: f64,
        cell_size_y: f64,
    ) {
        let sp = Spacing::new(cell_size_x.abs(), cell_size_y.abs());
        for r in 0..output.nrows() {
            self.process_row(input, output, nodata, r, sp);
        }
    }

    /// On geographic (lon/lat) rasters, re-derive each row's metric
    /// `(dx, dy)` from its latitude, exactly like the batch path
    /// (`CellSizes::for_dem`/`at_row`). Without this override the default
    /// method used the degree spacing as metres.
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
        for r in 0..output.nrows() {
            let abs_row = ctx.row_offset + r;
            let lat = ctx.origin_y + (abs_row as f64 + 0.5) * ctx.pixel_height;
            let dims = super::spheroidal_grid::cell_dimensions(
                lat,
                cell_size_x.abs(),
                cell_size_y.abs(),
                &super::spheroidal_grid::SpheroidalParams::default(),
            );
            self.process_row(input, output, nodata, r, Spacing::new(dims.dx, dims.dy));
        }
    }
}

impl CurvatureStreaming {
    /// Process output row `r` (input row `r + 1`) with the given spacing.
    fn process_row(
        &self,
        input: &Array2<f64>,
        output: &mut Array2<f64>,
        nodata: Option<f64>,
        r: usize,
        sp: Spacing,
    ) {
        let (in_rows, cols) = input.dim();
        let ir = r + 1; // kernel radius 1
        if ir >= in_rows - 1 {
            for c in 0..cols {
                output[[r, c]] = f64::NAN;
            }
            return;
        }

        // z_factor scales z (GDAL convention) — see curvature().
        let zf = self.z_factor;

        for c in 0..cols {
            if c == 0 || c >= cols - 1 {
                output[[r, c]] = f64::NAN;
                continue;
            }

            let z5 = input[[ir, c]];
            if z5.is_nan() || nodata.is_some_and(|nd| z5 == nd) {
                output[[r, c]] = f64::NAN;
                continue;
            }

            let z1 = input[[ir - 1, c - 1]];
            let z2 = input[[ir - 1, c]];
            let z3 = input[[ir - 1, c + 1]];
            let z4 = input[[ir, c - 1]];
            let z6 = input[[ir, c + 1]];
            let z7 = input[[ir + 1, c - 1]];
            let z8 = input[[ir + 1, c]];
            let z9 = input[[ir + 1, c + 1]];

            if [z1, z2, z3, z4, z6, z7, z8, z9].iter().any(|v| v.is_nan()) {
                output[[r, c]] = f64::NAN;
                continue;
            }

            output[[r, c]] = curvature_kernel(
                z1,
                z2,
                z3,
                z4,
                z5,
                z6,
                z7,
                z8,
                z9,
                sp,
                zf,
                self.method,
                self.formula,
                self.curvature_type,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    /// Tilted plane z = row + col → constant first derivatives, zero second derivatives
    fn tilted_plane() -> Raster<f64> {
        let mut dem = Raster::new(10, 10);
        dem.set_transform(GeoTransform::new(0.0, 10.0, 1.0, -1.0));
        for r in 0..10 {
            for c in 0..10 {
                dem.set(r, c, (r + c) as f64).unwrap();
            }
        }
        dem
    }

    /// Parabolic bowl z = x² + y² → positive curvature (concave up)
    fn bowl() -> Raster<f64> {
        let mut dem = Raster::new(21, 21);
        dem.set_transform(GeoTransform::new(0.0, 20.0, 1.0, -1.0));
        for r in 0..21 {
            for c in 0..21 {
                let x = c as f64 - 10.0;
                let y = r as f64 - 10.0;
                dem.set(r, c, x * x + y * y).unwrap();
            }
        }
        dem
    }

    #[test]
    fn test_general_curvature_flat_plane() {
        let dem = tilted_plane();
        let result = curvature(&dem, CurvatureParams::default()).unwrap();
        // Plane has zero curvature everywhere
        let val = result.get(5, 5).unwrap();
        assert!(
            val.abs() < 1e-10,
            "Expected ~0 curvature for plane, got {}",
            val
        );
    }

    #[test]
    fn test_general_curvature_bowl() {
        let dem = bowl();
        let result = curvature(
            &dem,
            CurvatureParams {
                curvature_type: CurvatureType::General,
                ..Default::default()
            },
        )
        .unwrap();

        // z = x² + y² → d²z/dx²=2, d²z/dy²=2 → general = -(2+2)/2 = -2
        let val = result.get(10, 10).unwrap();
        assert!(
            (val - (-2.0)).abs() < 1e-6,
            "Expected -2.0 general curvature for bowl center, got {}",
            val
        );
    }

    #[test]
    fn test_profile_curvature_plane() {
        let dem = tilted_plane();
        let result = curvature(
            &dem,
            CurvatureParams {
                curvature_type: CurvatureType::Profile,
                ..Default::default()
            },
        )
        .unwrap();

        let val = result.get(5, 5).unwrap();
        assert!(
            val.abs() < 1e-10,
            "Expected ~0 profile curvature for plane, got {}",
            val
        );
    }

    #[test]
    fn test_plan_curvature_plane() {
        let dem = tilted_plane();
        let result = curvature(
            &dem,
            CurvatureParams {
                curvature_type: CurvatureType::Plan,
                ..Default::default()
            },
        )
        .unwrap();

        let val = result.get(5, 5).unwrap();
        assert!(
            val.abs() < 1e-10,
            "Expected ~0 plan curvature for plane, got {}",
            val
        );
    }

    /// Separable bowl `z = a·col² + b·row²` (index units). At the centre
    /// p = q = s = 0, so for both derivative methods the general curvature
    /// is exactly `-(a/dx² + b/dy²)`: each second derivative must use its
    /// own axis spacing.
    fn index_bowl(n: usize, a: f64, b: f64, tf: GeoTransform) -> Raster<f64> {
        let mut dem = Raster::new(n, n);
        dem.set_transform(tf);
        let c0 = (n / 2) as f64;
        for r in 0..n {
            for c in 0..n {
                let x = c as f64 - c0;
                let y = r as f64 - c0;
                dem.set(r, c, a * x * x + b * y * y).unwrap();
            }
        }
        dem
    }

    /// Rectangular (dx != dy) projected cells: r uses dx², t uses dy².
    /// Before the fix both used `pixel_width`, giving -0.02 instead of
    /// -(1/100 + 1/400) = -0.0125.
    #[test]
    fn test_rectangular_cells_use_dx_and_dy() {
        let n = 11;
        let dem = index_bowl(n, 1.0, 1.0, GeoTransform::new(0.0, 220.0, 10.0, -20.0));
        let expected = -(1.0 / 100.0 + 1.0 / 400.0);
        for method in [
            DerivativeMethod::EvansYoung,
            DerivativeMethod::ZevenbergenThorne,
        ] {
            let mut p = CurvatureParams::default();
            p.method = method;
            let got = curvature(&dem, p).unwrap().get(n / 2, n / 2).unwrap();
            assert!(
                (got - expected).abs() < 1e-12,
                "{method:?}: expected {expected} got {got}"
            );
        }
    }

    /// The twist term s = ∂²z/∂x∂y divides by dx·dy. Saddle z = X·Y in
    /// metres (Y grows northwards, i.e. against the row index) has
    /// p = Y, q = X, r = t = 0, s = 1, so the full general curvature is
    /// `p·q / (1 + p² + q²)^1.5`.
    #[test]
    fn test_twist_term_on_rectangular_cells() {
        let n = 11;
        let (dx, dy) = (10.0, 20.0);
        let mut dem = Raster::new(n, n);
        dem.set_transform(GeoTransform::new(0.0, n as f64 * dy, dx, -dy));
        let (rc, cc) = (4usize, 6usize);
        for r in 0..n {
            for c in 0..n {
                let x = (c as f64 - 5.0) * dx * 0.01;
                let y = -(r as f64 - 5.0) * dy * 0.01;
                dem.set(r, c, x * y).unwrap();
            }
        }
        // The DEM is z = k·X·Y with X, Y in metres and k = 1e-4.
        let k = 0.01 * 0.01;
        let xm = (cc as f64 - 5.0) * dx;
        let ym = -(rc as f64 - 5.0) * dy;
        let (p, q, s) = (k * ym, k * xm, k);
        let w = 1.0 + p * p + q * q;
        let expected = -(-2.0 * p * q * s) / (2.0 * w * w.sqrt());
        for method in [
            DerivativeMethod::EvansYoung,
            DerivativeMethod::ZevenbergenThorne,
        ] {
            let mut prm = CurvatureParams::default();
            prm.method = method;
            let got = curvature(&dem, prm).unwrap().get(rc, cc).unwrap();
            assert!(
                (got - expected).abs() < 1e-12 * expected.abs().max(1.0),
                "{method:?}: expected {expected} got {got}"
            );
        }
    }

    /// Geographic (EPSG:4326) DEMs get per-row metric cell sizes, like
    /// slope/aspect/hillshade. Before the fix the cell size was used in
    /// degrees, so a bowl with second differences of 2 m per cell at 45°S
    /// came out as ≈ -2e6 1/m instead of ≈ -2.4e-4 1/m (about 1e10 off).
    #[test]
    fn test_geographic_crs_uses_metric_cell_sizes() {
        use super::super::spheroidal_grid::{SpheroidalParams, cell_dimensions};

        let n = 11;
        let px = 0.001;
        let lat0 = -45.0;
        let mut dem = index_bowl(n, 1.0, 1.0, GeoTransform::new(-71.0, lat0, px, -px));
        dem.set_crs(Some(surtgis_core::crs::CRS::from_epsg(4326)));

        let row = n / 2;
        let lat = lat0 + (row as f64 + 0.5) * (-px);
        let dims = cell_dimensions(lat, px, px, &SpheroidalParams::default());
        let expected = -(1.0 / (dims.dx * dims.dx) + 1.0 / (dims.dy * dims.dy));
        for method in [
            DerivativeMethod::EvansYoung,
            DerivativeMethod::ZevenbergenThorne,
        ] {
            let mut p = CurvatureParams::default();
            p.method = method;
            let got = curvature(&dem, p).unwrap().get(row, n / 2).unwrap();
            assert!(
                (got - expected).abs() < 1e-9 * expected.abs(),
                "{method:?}: expected {expected} got {got}"
            );
        }

        // Without a CRS the transform is used verbatim (documented
        // behaviour for rasters with unknown units).
        dem.set_crs(None);
        let raw = curvature(&dem, CurvatureParams::default())
            .unwrap()
            .get(row, n / 2)
            .unwrap();
        assert!((raw - (-2.0 / (px * px))).abs() < 1e-3, "raw {raw}");
    }

    #[test]
    fn test_curvature_nodata_border() {
        let dem = bowl();
        let result = curvature(&dem, CurvatureParams::default()).unwrap();
        // Borders should be NaN
        assert!(result.get(0, 0).unwrap().is_nan());
        assert!(result.get(0, 10).unwrap().is_nan());
    }
}
