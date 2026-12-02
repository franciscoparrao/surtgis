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
//! occluder beside the ray is not stepped over.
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
    dists
        .into_iter()
        .map(|t| {
            let (dr0, fr) = split(t * dr);
            let (dc0, fc) = split(t * dc);
            Step {
                dist: t,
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
    let climb: Vec<f64> = steps.iter().map(|s| s.dist * cell_size * tan_alt).collect();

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
            for (step, &rise) in steps.iter().zip(&climb) {
                let required = z0 + rise;
                let Some(z) = sample(dem, rows, cols, row, col, step) else {
                    break;
                };
                if z.is_nan() {
                    // Treat nodata as non-occluder; rayshader does the
                    // same when stepping outside the heightmap.
                    continue;
                }
                if z > required {
                    shadowed = true;
                    break;
                }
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

    let row_results: Vec<Vec<f64>> = map_rows(rows, |row| {
        let mut out_row = vec![0.0f64; cols];

        for col in 0..cols {
            let z0 = unsafe { dem.get_unchecked(row, col) };
            if z0.is_nan() {
                out_row[col] = f64::NAN;
                continue;
            }

            let mut max_tan = 0.0f64;

            for (step, &inv_d) in steps.iter().zip(&inv_dist) {
                let Some(z) = sample(dem, rows, cols, row, col, step) else {
                    break;
                };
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
