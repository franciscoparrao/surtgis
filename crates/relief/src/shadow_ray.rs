//! Per-cell shadow ray-march with early exit.
//!
//! This is **the** primitive `ray_shade` needs. The terrain crate already
//! offers [`horizon_angle_map`](surtgis_algorithms::terrain::horizon_angle_map),
//! but that function computes the *maximum* elevation angle to an occluder
//! along a fixed azimuth at every cell — it walks the whole ray even after
//! finding occluders. The shadow query is much cheaper: at every step we
//! only need to know whether the ray has been blocked yet, and we can
//! early-exit the moment we find any single occluder. Skipping that
//! distinction is what makes pre-M2 timings show
//! `horizon_angle_map × 11 ≈ 5 s` while rayshader's full
//! `ray_shade` lands at ~1.24 s on the same DEM.
//!
//! Algorithm — for each interior cell with starting elevation `z0`:
//!   ```text
//!   for every point where the ray crosses a row or column line:
//!     distance_world = distance_along_ray * cell_size;
//!     required_ray_height = z0 + distance_world * tan(sun_altitude);
//!     if terrain_at(ray_position) > required_ray_height: SHADOWED, exit;
//!   ```
//!
//! The terrain is the bilinear surface through the cell centres (integer
//! indices), sampled at the ray's real position. Reading the cell under a
//! truncated position instead put a diagonal step 1.41 cells away while
//! crediting one cell of distance, so slopes facing away from a diagonal sun
//! shaded themselves well below the sun's altitude (issue #153). Sampling at
//! the row and column lines the ray crosses, rather than every whole cell
//! of distance, leaves no cell centre between two samples, so a one-cell
//! occluder beside the ray is not stepped over. Between two crossings the
//! ray stays in one grid square, where the bilinear surface along it is a
//! parabola; where that parabola is concave its maximum inside the segment
//! is checked too, in closed form, so a ridge that rises above the ray
//! between two crossings is not missed either. The result is the exact
//! shadow of the bilinear surface.
//!
//! Border / NaN cells are returned as NaN.

use ndarray::Array2;
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use surtgis_core::raster::Raster;

use crate::Result;

/// Internal helper: run `f` over `0..n` in parallel on native, sequentially
/// on wasm32. Mirrors the `maybe_rayon` pattern from `surtgis-algorithms`.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn map_rows<F>(rows: usize, f: F) -> Vec<Vec<f64>>
where
    F: Fn(usize) -> Vec<f64> + Sync + Send,
{
    (0..rows).into_par_iter().map(f).collect()
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn map_rows<F>(rows: usize, f: F) -> Vec<Vec<f64>>
where
    F: Fn(usize) -> Vec<f64>,
{
    (0..rows).map(f).collect()
}

/// One sample of a ray, the same for every starting cell: the ray leaves
/// from integer indices, so where it crosses the row and column lines
/// depends only on its direction.
struct Step {
    /// Distance from the start along the ray, in cells.
    dist: f64,
    /// Distance of the previous sample (0 for the first): the segment
    /// `prev..dist` lies in one grid square.
    prev: f64,
    /// Offset of that square's top-left cell centre.
    sq_r0: isize,
    sq_c0: isize,
    /// Offset of the top-left of the four neighbours.
    dr0: isize,
    dc0: isize,
    /// Extra row / column used by the bilinear stencil (0 when the offset
    /// is integral along that axis, 1 otherwise).
    er: isize,
    ec: isize,
    /// Weights of (r0,c0), (r0,c1), (r1,c0), (r1,c1).
    w: [f64; 4],
}

/// Bilinear stencils at every point where a ray along the unit vector
/// `(dr, dc)` crosses an integer row or column line, up to `radius` cells
/// of distance, in order (cell centres at integer indices). A diagonal
/// crossing both lines at once is one sample. Offsets within 1e-9 of an
/// integer are snapped to it, so a cardinal ray reads exactly one cell.
fn ray_steps(dr: f64, dc: f64, radius: usize) -> Vec<Step> {
    let split = |x: f64| {
        let n = x.round();
        let x = if (x - n).abs() < 1e-9 { n } else { x };
        let i = x.floor();
        (i as isize, x - i)
    };
    let radius = radius as f64;
    let mut dists = Vec::new();
    for d in [dr.abs(), dc.abs()] {
        if d > 1e-12 {
            let mut k = 1.0;
            while k / d <= radius + 1e-9 {
                dists.push(k / d);
                k += 1.0;
            }
        }
    }
    dists.sort_by(f64::total_cmp);
    dists.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let prevs: Vec<f64> = std::iter::once(0.0).chain(dists.iter().copied()).collect();
    dists
        .into_iter()
        .zip(prevs)
        .map(|(t, prev)| {
            let (dr0, fr) = split(t * dr);
            let (dc0, fc) = split(t * dc);
            let mid = 0.5 * (prev + t);
            Step {
                dist: t,
                prev,
                sq_r0: (mid * dr).floor() as isize,
                sq_c0: (mid * dc).floor() as isize,
                dr0,
                dc0,
                er: isize::from(fr > 0.0),
                ec: isize::from(fc > 0.0),
                w: [
                    (1.0 - fr) * (1.0 - fc),
                    (1.0 - fr) * fc,
                    fr * (1.0 - fc),
                    fr * fc,
                ],
            }
        })
        .collect()
}

/// Terrain under `step` from `(row, col)`: `None` once the stencil leaves
/// the grid; NaN when a neighbour with non-zero weight is nodata (a
/// neighbour the ray does not touch has weight 0 and is not read).
#[inline]
fn sample(
    dem: &Raster<f64>,
    rows: usize,
    cols: usize,
    row: usize,
    col: usize,
    s: &Step,
) -> Option<f64> {
    let r0 = row as isize + s.dr0;
    let c0 = col as isize + s.dc0;
    if r0 < 0 || c0 < 0 || r0 + s.er >= rows as isize || c0 + s.ec >= cols as isize {
        return None;
    }
    let (r0, c0) = (r0 as usize, c0 as usize);
    let (r1, c1) = (r0 + s.er as usize, c0 + s.ec as usize);
    // SAFETY: r0 <= r1 < rows and c0 <= c1 < cols by the check above.
    let mut z = s.w[0] * unsafe { dem.get_unchecked(r0, c0) };
    if s.ec != 0 {
        z += s.w[1] * unsafe { dem.get_unchecked(r0, c1) };
    }
    if s.er != 0 {
        z += s.w[2] * unsafe { dem.get_unchecked(r1, c0) };
        if s.ec != 0 {
            z += s.w[3] * unsafe { dem.get_unchecked(r1, c1) };
        }
    }
    Some(z)
}

/// The bilinear surface along the segment ending at `s`, as
/// `z(t) = a + b t + c t²` in the distance `t` (cells) from `(row, col)`.
/// `None` when the segment's square is not inside the grid or a corner is
/// nodata, or when the ray runs along a grid axis (`c = 0`: the surface is
/// linear on the segment and its samples already bound it).
#[inline]
#[allow(clippy::too_many_arguments)]
fn segment_quad(
    dem: &Raster<f64>,
    rows: usize,
    cols: usize,
    row: usize,
    col: usize,
    s: &Step,
    dr: f64,
    dc: f64,
) -> Option<(f64, f64, f64)> {
    if dr.abs() < 1e-12 || dc.abs() < 1e-12 {
        return None;
    }
    let r0 = row as isize + s.sq_r0;
    let c0 = col as isize + s.sq_c0;
    if r0 < 0 || c0 < 0 || r0 + 1 >= rows as isize || c0 + 1 >= cols as isize {
        return None;
    }
    let (r0, c0) = (r0 as usize, c0 as usize);
    // SAFETY: r0 + 1 < rows and c0 + 1 < cols by the check above.
    let (z00, z01, z10, z11) = unsafe {
        (
            dem.get_unchecked(r0, c0),
            dem.get_unchecked(r0, c0 + 1),
            dem.get_unchecked(r0 + 1, c0),
            dem.get_unchecked(r0 + 1, c0 + 1),
        )
    };
    let k = z00 - z01 - z10 + z11;
    if k.is_nan() {
        return None;
    }
    // u = t dr - sq_r0, v = t dc - sq_c0 inside the square.
    let (au, av) = (-(s.sq_r0 as f64), -(s.sq_c0 as f64));
    let a = z00 + (z10 - z00) * au + (z01 - z00) * av + k * au * av;
    let b = (z10 - z00) * dr + (z01 - z00) * dc + k * (au * dc + av * dr);
    Some((a, b, k * dr * dc))
}

/// Per-sample bound on how far the surface can rise above the chord
/// between two samples: on a segment of length `Δt` the parabola's excess
/// is at most `|k dr dc| Δt² / 4`, with `|k|` bounded by the largest
/// `|z00 - z01 - z10 + z11|` of the grid (computed once, no extra memory).
/// Lets the loops skip the four-corner read wherever the ray is clearly
/// above the terrain at both ends of the segment.
fn segment_excess(dem: &Raster<f64>, steps: &[Step], dr: f64, dc: f64) -> Vec<f64> {
    let (rows, cols) = dem.shape();
    let mut kmax = 0.0f64;
    if dr.abs() >= 1e-12 && dc.abs() >= 1e-12 {
        for r in 0..rows.saturating_sub(1) {
            for c in 0..cols.saturating_sub(1) {
                // SAFETY: r + 1 < rows and c + 1 < cols.
                let k = unsafe {
                    dem.get_unchecked(r, c)
                        - dem.get_unchecked(r, c + 1)
                        - dem.get_unchecked(r + 1, c)
                        + dem.get_unchecked(r + 1, c + 1)
                };
                if k.abs() > kmax {
                    kmax = k.abs();
                }
            }
        }
    }
    let w = kmax * (dr * dc).abs() / 4.0;
    steps
        .iter()
        .map(|s| w * (s.dist - s.prev).powi(2))
        .collect()
}

/// Per-cell binary shadow mask: `1.0` = lit, `0.0` = in shadow.
///
/// `azimuth_rad`: 0 = N, π/2 = E (clockwise), matching the SurtGIS
/// hillshade / horizon-angle convention.
///
/// `altitude_rad`: 0 = grazing, π/2 = overhead.
///
/// `radius`: maximum ray-march distance in cells. Past this distance the
/// ray is assumed unoccluded. For a typical 600×600 DEM, a radius of
/// `max(rows, cols)` is the rayshader-equivalent setting (~850 cells).
pub fn cast_shadow_ray_mask(
    dem: &Raster<f64>,
    azimuth_rad: f64,
    altitude_rad: f64,
    radius: usize,
) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();
    let cell_size = dem.cell_size();
    let tan_alt = altitude_rad.tan();

    // Direction vector matching horizon_angle_map's convention:
    //   N = (-1,  0), E = ( 0,  1)
    let dr = -azimuth_rad.cos();
    let dc = azimuth_rad.sin();

    // Climb of the ray at every sample, precomputed once per call.
    let steps = ray_steps(dr, dc, radius);
    let climb_per_cell = cell_size * tan_alt;
    let climb: Vec<f64> = steps.iter().map(|s| s.dist * climb_per_cell).collect();
    let excess = segment_excess(dem, &steps, dr, dc);

    // Per-row parallel pass. Each row produces a `cols`-long vector of
    // intensities, which we then assemble into the output.
    let row_results: Vec<Vec<f64>> = map_rows(rows, |row| {
        let mut out_row = vec![1.0f64; cols];

        for col in 0..cols {
            let z0 = unsafe { dem.get_unchecked(row, col) };
            if z0.is_nan() {
                out_row[col] = f64::NAN;
                continue;
            }

            let mut shadowed = false;
            // Terrain minus ray at the previous sample (0 at the start).
            let mut g_prev = 0.0f64;
            for ((step, &rise), &ex) in steps.iter().zip(&climb).zip(&excess) {
                let Some(z) = sample(dem, rows, cols, row, col, step) else {
                    break;
                };
                // NaN (nodata) never shadows; rayshader does the same.
                let g = z - (z0 + rise);
                if g > 0.0 {
                    shadowed = true;
                    break;
                }
                // Ridge between the two samples: terrain minus ray is a
                // parabola that rises at most `ex` above its chord. Only
                // when that could reach the ray, and the parabola is
                // concave, test its maximum inside the segment.
                if g_prev.max(g) + ex > 0.0
                    && let Some((a, b, c)) = segment_quad(dem, rows, cols, row, col, step, dr, dc)
                    && c < 0.0
                {
                    let bg = b - climb_per_cell;
                    let t = -bg / (2.0 * c);
                    if t > step.prev && t < step.dist && a - z0 + bg * t + c * t * t > 1e-9 {
                        shadowed = true;
                        break;
                    }
                }
                g_prev = g;
            }
            if shadowed {
                out_row[col] = 0.0;
            }
        }

        out_row
    });

    let mut data = Vec::with_capacity(rows * cols);
    for r in row_results {
        data.extend(r);
    }
    let mut out = Raster::new(rows, cols);
    out.set_transform(*dem.transform());
    out.set_nodata(Some(f64::NAN));
    *out.data_mut() = Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| crate::ReliefError::Shape(e.to_string()))?;
    Ok(out)
}

/// Per-cell maximum `tan(angle_to_occluder)` along a single azimuth.
///
/// Like [`cast_shadow_ray_mask`] but instead of an early-exit "is there any
/// occluder above altitude X" query, this walks the full radius and tracks
/// `max_k (z(k) - z0) / dist_world(k)`. The output is the tangent of the
/// horizon angle. Cells with no positive elevation gain along the ray get
/// `0.0`; nodata cells stay NaN.
///
/// This is the amortisation primitive used by [`crate::ray_shade`] when the
/// caller's sun samples all share an azimuth (the rayshader recipe). One
/// call here replaces N calls to [`cast_shadow_ray_mask`] — then each
/// altitude reduces to an O(N) thresholding `tan(alt) >= horizon_tan?`.
///
/// Hot-loop optimisations:
///   - per-step bilinear stencils (offsets and weights) precomputed once
///     per call, since every ray shares its direction
///   - `1 / dist_world(k)` pre-computed so the inner-loop tan is one
///     multiply (no division)
///   - `unsafe get_unchecked` once the index is bounds-checked against the
///     grid dimensions
pub fn horizon_tan_map(dem: &Raster<f64>, azimuth_rad: f64, radius: usize) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();
    let cell_size = dem.cell_size();

    let dr = -azimuth_rad.cos();
    let dc = azimuth_rad.sin();

    // 1 / distance of every sample, so the inner-loop tan is one multiply.
    let steps = ray_steps(dr, dc, radius);
    let inv_dist: Vec<f64> = steps.iter().map(|s| 1.0 / (s.dist * cell_size)).collect();
    let excess = segment_excess(dem, &steps, dr, dc);

    let row_results: Vec<Vec<f64>> = map_rows(rows, |row| {
        let mut out_row = vec![0.0f64; cols];

        for col in 0..cols {
            let z0 = unsafe { dem.get_unchecked(row, col) };
            if z0.is_nan() {
                out_row[col] = f64::NAN;
                continue;
            }

            let mut max_tan = 0.0f64;

            let mut z_prev = z0;
            for ((step, &inv_d), &ex) in steps.iter().zip(&inv_dist).zip(&excess) {
                let Some(z) = sample(dem, rows, cols, row, col, step) else {
                    break;
                };
                // Between the two samples the terrain can beat `max_tan`
                // only if it can rise above the line at that tangent;
                // then (z(t) - z0) / t is stationary where c t² = a - z0
                // on the segment's parabola: evaluate it there when that
                // point falls inside the segment.
                let line = max_tan * cell_size;
                let gp = z_prev - z0 - line * step.prev;
                let gc = z - z0 - line * step.dist;
                if !(gp.max(gc) + ex <= 0.0)
                    && let Some((a, b, c)) = segment_quad(dem, rows, cols, row, col, step, dr, dc)
                {
                    // On the first segment the surface starts at z0, so the
                    // tangent tends to the initial slope b as t -> 0: a
                    // cell on a slope steeper than the sun shades itself.
                    if step.prev == 0.0 {
                        let tan = b / cell_size;
                        if tan > max_tan {
                            max_tan = tan;
                        }
                    }
                    let t2 = (a - z0) / c;
                    if t2 > 0.0 {
                        let t = t2.sqrt();
                        if t > step.prev && t < step.dist {
                            let tan = (a - z0 + b * t + c * t * t) / (t * cell_size);
                            if tan > max_tan {
                                max_tan = tan;
                            }
                        }
                    }
                }
                z_prev = z;
                if z.is_nan() {
                    continue;
                }
                let dz = z - z0;
                if dz > 0.0 {
                    let t = dz * inv_d;
                    if t > max_tan {
                        max_tan = t;
                    }
                }
            }

            out_row[col] = max_tan;
        }

        out_row
    });

    let mut data = Vec::with_capacity(rows * cols);
    for r in row_results {
        data.extend(r);
    }
    let mut out = Raster::new(rows, cols);
    out.set_transform(*dem.transform());
    out.set_nodata(Some(f64::NAN));
    *out.data_mut() = Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| crate::ReliefError::Shape(e.to_string()))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ridge_dem(rows: usize, cols: usize, peak_col: usize, height: f64) -> Raster<f64> {
        let mut dem = Raster::new(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                let d = (c as f64 - peak_col as f64).abs();
                let e = (height - d).max(0.0);
                dem.set(r, c, e).unwrap();
            }
        }
        dem
    }

    #[test]
    fn flat_dem_overhead_sun_lit_everywhere() {
        let mut dem = Raster::new(8, 8);
        for r in 0..8 {
            for c in 0..8 {
                dem.set(r, c, 50.0).unwrap();
            }
        }
        let out = cast_shadow_ray_mask(&dem, 0.0, 80f64.to_radians(), 10).unwrap();
        for v in out.data().iter() {
            assert!(v.is_nan() || (*v - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn horizon_tan_map_flat_dem_is_zero() {
        let mut dem = Raster::new(8, 8);
        for r in 0..8 {
            for c in 0..8 {
                dem.set(r, c, 50.0).unwrap();
            }
        }
        let out = horizon_tan_map(&dem, 90f64.to_radians(), 10).unwrap();
        for v in out.data().iter() {
            assert!(v.is_nan() || v.abs() < 1e-12, "got {v}");
        }
    }

    #[test]
    fn horizon_tan_map_matches_shadow_mask_threshold() {
        // Ridge at column 8 (peak 5m). Sun in the east, low altitude.
        // For each cell, the horizon-tan map should produce a value `T`
        // such that the binary shadow mask at altitude `alt` matches
        // `tan(alt) >= T`.
        let dem = ridge_dem(4, 16, 8, 5.0);
        let az = 90f64.to_radians();
        let alt_deg: f64 = 5.0;
        let alt_rad = alt_deg.to_radians();
        let radius = 16;
        let tan_map = horizon_tan_map(&dem, az, radius).unwrap();
        let mask = cast_shadow_ray_mask(&dem, az, alt_rad, radius).unwrap();
        let tan_alt = alt_rad.tan();
        let mut compared = 0;
        for r in 0..4 {
            for c in 0..16 {
                let t = tan_map.get(r, c).unwrap();
                let m = mask.get(r, c).unwrap();
                if t.is_nan() || m.is_nan() {
                    continue;
                }
                let amortised_lit = if tan_alt >= t { 1.0 } else { 0.0 };
                assert!(
                    (amortised_lit - m).abs() < 1e-9,
                    "({r},{c}) tan_map={t} mask={m} tan_alt={tan_alt}"
                );
                compared += 1;
            }
        }
        assert!(compared > 0, "no cells compared");
    }

    /// Issue #153: a plane rising toward the sun at `slope_deg`, 30 m
    /// cells. Under a 30° sun no interior cell is shadowed below 30° of
    /// slope and all are above it, whatever the azimuth. Reading the cell
    /// under a truncated position put the first diagonal step 1.41 cells
    /// away while crediting 1 cell of climb, so at 315° slopes from ~22°
    /// were shadowed.
    #[test]
    fn plane_toward_the_sun_is_shadowed_only_above_the_sun_altitude() {
        use surtgis_core::GeoTransform;
        let (n, cell, alt) = (60usize, 30.0, 30f64.to_radians());
        for az_deg in [
            0.0, 20.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 300.0, 315.0,
        ] {
            let az = f64::to_radians(az_deg);
            let (dr, dc) = (-az.cos(), az.sin());
            for (slope_deg, want_shadow) in
                [(20.0, false), (25.0, false), (28.0, false), (32.0, true)]
            {
                let tan_s = f64::to_radians(slope_deg).tan();
                let mut dem = Raster::new(n, n);
                dem.set_transform(GeoTransform::new(0.0, n as f64 * cell, cell, -cell));
                for r in 0..n {
                    for c in 0..n {
                        let along = (r as f64 * dr + c as f64 * dc) * cell;
                        dem.set(r, c, 1000.0 + along * tan_s).unwrap();
                    }
                }
                let mask = cast_shadow_ray_mask(&dem, az, alt, 20).unwrap();
                let tan_map = horizon_tan_map(&dem, az, 20).unwrap();
                let (mut shadowed, mut tan_shadowed, mut cells) = (0, 0, 0);
                // Interior cells whose first step toward the sun stays inside.
                for r in 3..n - 3 {
                    for c in 3..n - 3 {
                        cells += 1;
                        shadowed += usize::from(mask.get(r, c).unwrap() < 0.5);
                        tan_shadowed += usize::from(alt.tan() < tan_map.get(r, c).unwrap());
                    }
                }
                let want = if want_shadow { cells } else { 0 };
                assert_eq!(shadowed, want, "mask: az {az_deg}°, slope {slope_deg}°");
                assert_eq!(
                    tan_shadowed, want,
                    "horizon_tan: az {az_deg}°, slope {slope_deg}°"
                );
            }
        }
    }

    /// Issue #153 follow-up: a 5 x 5 tower, 300 m high on flat ground, under
    /// a 30° sun at azimuth 20°. Unit steps along the ray passed beside the
    /// tower's cells and lost 8 of its ~100 shadow cells; sampling at every
    /// row / column crossing must not. Checked against a march written here
    /// with 0.01-cell steps on the same bilinear surface.
    #[test]
    fn narrow_tower_is_not_stepped_over() {
        use surtgis_core::GeoTransform;
        let (n, cell) = (80usize, 30.0);
        let (az, alt) = (20f64.to_radians(), 30f64.to_radians());
        let mut dem = Raster::new(n, n);
        dem.set_transform(GeoTransform::new(0.0, n as f64 * cell, cell, -cell));
        for r in 0..n {
            for c in 0..n {
                let tower = (38..43).contains(&r) && (38..43).contains(&c);
                dem.set(r, c, if tower { 300.0 } else { 0.0 }).unwrap();
            }
        }
        // The shadow is about 17 cells long: 40 cells of ray cover it.
        let mask = cast_shadow_ray_mask(&dem, az, alt, 40).unwrap();
        let z = |r: f64, c: f64| {
            let (r0, c0) = (r.floor(), c.floor());
            let (fr, fc) = (r - r0, c - c0);
            let at = |rr: f64, cc: f64| dem.get(rr as usize, cc as usize).unwrap();
            let (r1, c1) = (
                (r0 + 1.0).min(n as f64 - 1.0),
                (c0 + 1.0).min(n as f64 - 1.0),
            );
            at(r0, c0) * (1.0 - fr) * (1.0 - fc)
                + at(r0, c1) * (1.0 - fr) * fc
                + at(r1, c0) * fr * (1.0 - fc)
                + at(r1, c1) * fr * fc
        };
        let (dr, dc) = (-az.cos(), az.sin());
        let (mut missed, mut false_shadow, mut shadow) = (0, 0, 0);
        for r in 0..n {
            for c in 0..n {
                let z0 = dem.get(r, c).unwrap();
                let mut fine = false;
                for k in 1..=4_000 {
                    let d = k as f64 * 0.01;
                    let (pr, pc) = (r as f64 + d * dr, c as f64 + d * dc);
                    if pr < 0.0 || pc < 0.0 || pr > (n - 1) as f64 || pc > (n - 1) as f64 {
                        break;
                    }
                    if z(pr, pc) > z0 + d * cell * alt.tan() + 1e-9 {
                        fine = true;
                        break;
                    }
                }
                let ours = mask.get(r, c).unwrap() < 0.5;
                shadow += usize::from(fine);
                missed += usize::from(fine && !ours);
                false_shadow += usize::from(ours && !fine);
            }
        }
        assert!(shadow > 80, "{shadow} shadow cells");
        assert_eq!(false_shadow, 0);
        assert!(missed <= 2, "{missed} of {shadow} shadow cells missed");
    }

    /// Grazing rays: between two crossings the bilinear surface along the
    /// ray is a parabola whose top can rise above the ray where neither
    /// crossing does. On a rugged pseudo-random DEM the mask must match a
    /// 0.005-cell march to within 1 µm (cells closer than that to grazing
    /// are left out), and `horizon_tan_map` must agree with the mask.
    #[test]
    fn rugged_dem_matches_a_fine_march_and_the_horizon_map() {
        use surtgis_core::GeoTransform;
        let (n, cell, radius) = (40usize, 30.0, 20usize);
        let mut dem = Raster::new(n, n);
        dem.set_transform(GeoTransform::new(0.0, n as f64 * cell, cell, -cell));
        let mut seed = 12345u64;
        for r in 0..n {
            for c in 0..n {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = (seed >> 33) as f64 / (1u64 << 31) as f64;
                dem.set(r, c, 100.0 * noise + 2.0 * (r + c) as f64).unwrap();
            }
        }
        let z = |r: f64, c: f64| {
            let (r0, c0) = (r.floor(), c.floor());
            let (fr, fc) = (r - r0, c - c0);
            let at = |rr: f64, cc: f64| dem.get(rr as usize, cc as usize).unwrap();
            let (r1, c1) = (
                (r0 + 1.0).min(n as f64 - 1.0),
                (c0 + 1.0).min(n as f64 - 1.0),
            );
            at(r0, c0) * (1.0 - fr) * (1.0 - fc)
                + at(r0, c1) * (1.0 - fr) * fc
                + at(r1, c0) * fr * (1.0 - fc)
                + at(r1, c1) * fr * fc
        };
        let alt = 35f64.to_radians();
        let mut compared = 0;
        for az_deg in [20.0, 315.0] {
            let az = f64::to_radians(az_deg);
            let (dr, dc) = (-az.cos(), az.sin());
            let mask = cast_shadow_ray_mask(&dem, az, alt, radius).unwrap();
            let tan_map = horizon_tan_map(&dem, az, radius).unwrap();
            for r in 0..n {
                for c in 0..n {
                    let z0 = dem.get(r, c).unwrap();
                    let mut best = f64::NEG_INFINITY;
                    for k in 1..=(radius * 200) {
                        let d = k as f64 * 0.005;
                        let (pr, pc) = (r as f64 + d * dr, c as f64 + d * dc);
                        if pr < 0.0 || pc < 0.0 || pr > (n - 1) as f64 || pc > (n - 1) as f64 {
                            break;
                        }
                        best = best.max(z(pr, pc) - z0 - d * cell * alt.tan());
                    }
                    if best.abs() < 1e-6 {
                        continue;
                    }
                    let shadow = mask.get(r, c).unwrap() < 0.5;
                    assert_eq!(
                        shadow,
                        best > 0.0,
                        "az {az_deg}° ({r},{c}): fine march max {best}"
                    );
                    let by_tan = alt.tan() < tan_map.get(r, c).unwrap();
                    assert_eq!(
                        shadow, by_tan,
                        "az {az_deg}° ({r},{c}): mask vs horizon_tan_map"
                    );
                    compared += 1;
                }
            }
        }
        assert!(compared > 2000, "{compared} cells compared");
    }

    #[test]
    fn ridge_shadows_the_lit_side_with_grazing_east_sun() {
        // Ridge at column 8. Sun in the east (azimuth 90°) at very low
        // altitude (5°). Cells west of the ridge sit behind it from the
        // sun's POV → shadowed. Cells east are lit.
        let dem = ridge_dem(4, 16, 8, 5.0);
        let out = cast_shadow_ray_mask(&dem, 90f64.to_radians(), 5f64.to_radians(), 16).unwrap();
        // Spot-check a few specific cells.
        let east = out.get(2, 12).unwrap();
        let west = out.get(2, 3).unwrap();
        assert!(east > 0.5, "east of ridge should be lit, got {east}");
        assert!(west < 0.5, "west of ridge should be in shadow, got {west}");
    }
}
