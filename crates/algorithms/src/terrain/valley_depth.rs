//! Valley Depth: vertical distance from each cell down from an interpolated
//! ridge-level surface.
//!
//! Valley depth is the difference between a *ridge level* (a smooth surface
//! that passes through the ridge lines of the terrain) and the elevation of
//! each cell. It is 0 on ridges and grows toward valley bottoms. This follows
//! the "Valley Depth" tool of SAGA GIS (Conrad et al., 2015), which detects
//! ridges as the channel network of the inverted DEM and interpolates the
//! ridge level with the base-level interpolation of "Vertical Distance to
//! Channel Network".
//!
//! Algorithm:
//! 1. Invert the DEM (`max_elev - dem`), so ridges become channels.
//! 2. Fill depressions of the inverted DEM (Priority-Flood) and route D8 flow
//!    over it.
//! 3. Compute the Strahler order of the inverted drainage tree; cells of order
//!    `>= 4` (SAGA's default ridge-detection threshold) are ridge cells. When
//!    the grid is too small to reach order 4, the highest order present is
//!    used instead.
//! 4. Interpolate the ridge level from the elevations of the ridge cells by
//!    harmonic (Laplace) interpolation, solved coarse-to-fine on a grid
//!    pyramid, and keep it at or above the surface (SAGA's "keep ridge level
//!    above surface" option, on by default).
//! 5. Valley depth = ridge level − DEM.
//!
//! Differences from SAGA: the coarse-to-fine solver relaxes 8-neighbour
//! averages with over-relaxed Gauss-Seidel sweeps until the largest change
//! is below 1e-4 of the elevation range (at most 100 sweeps per level);
//! SAGA's "tension threshold" (default 1 DEM unit) is not exposed. On a
//! 600 x 600 synthetic sinusoidal DEM (relief of a few hundred metres) the
//! result stays within 2 m of a fully converged Laplace solution. Values can
//! therefore differ from SAGA in detail while matching it in meaning.
//!
//! Reference:
//! Conrad, O., Bechtel, B., Bock, M., Dietrich, H., Fischer, E., Gerlitz, L.,
//! Wehberg, J., Wichmann, V., & Böhner, J. (2015). System for Automated
//! Geoscientific Analyses (SAGA) v. 2.1.4. *Geoscientific Model Development*,
//! 8, 1991–2007. <https://doi.org/10.5194/gmd-8-1991-2015>

use ndarray::Array2;
use std::collections::VecDeque;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

use crate::hydrology::d8::D8_OFFSETS;
use crate::hydrology::{PriorityFloodParams, flow_direction, priority_flood};

/// Strahler order of the inverted drainage network from which cells count as
/// ridges (SAGA "Valley Depth" default).
const RIDGE_ORDER: u32 = 4;
/// Maximum relaxation sweeps per pyramid level.
const MAX_ITER_PER_LEVEL: usize = 100;
/// Over-relaxation factor of the Gauss-Seidel sweeps (0 < omega < 2).
const SOR_OMEGA: f64 = 1.6;
/// Convergence tolerance, relative to the elevation range.
const REL_TOLERANCE: f64 = 1e-4;

/// Compute valley depth: the height of an interpolated ridge-level surface
/// above each cell.
///
/// Ridges are detected as the channel network (Strahler order >= 4, or the
/// highest order present on small grids) of the inverted DEM, and the ridge
/// level is interpolated between them; see the module documentation.
///
/// # Arguments
/// * `dem` - Input DEM raster
///
/// # Returns
/// Raster with valley depth values (DEM units, >= 0). Ridges have depth 0,
/// valley bottoms have the largest values. Nodata cells stay NaN.
pub fn valley_depth(dem: &Raster<f64>) -> Result<Raster<f64>> {
    valley_depth_impl(dem, REL_TOLERANCE, MAX_ITER_PER_LEVEL)
}

fn valley_depth_impl(dem: &Raster<f64>, rel_tol: f64, max_iter: usize) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();

    // Valid mask and elevation range
    let mut valid = Array2::<bool>::from_elem((rows, cols), false);
    let mut max_elev = f64::NEG_INFINITY;
    let mut min_elev = f64::INFINITY;
    for row in 0..rows {
        for col in 0..cols {
            let val = unsafe { dem.get_unchecked(row, col) };
            if dem.is_nodata(val) || !val.is_finite() {
                continue;
            }
            valid[(row, col)] = true;
            max_elev = max_elev.max(val);
            min_elev = min_elev.min(val);
        }
    }

    if max_elev.is_infinite() {
        return Err(Error::Other("DEM contains no valid elevation data".into()));
    }

    // Step 1: inverted DEM (ridges become channels)
    let mut inverted_data = Array2::<f64>::from_elem((rows, cols), f64::NAN);
    for row in 0..rows {
        for col in 0..cols {
            if valid[(row, col)] {
                inverted_data[(row, col)] = max_elev - unsafe { dem.get_unchecked(row, col) };
            }
        }
    }
    let mut inverted = dem.with_same_meta::<f64>(rows, cols);
    inverted.set_nodata(Some(f64::NAN));
    *inverted.data_mut() = inverted_data;

    // Step 2: fill and route flow on the inverted DEM
    let filled = priority_flood(&inverted, PriorityFloodParams { epsilon: 0.0 })?;
    let flow_dir = flow_direction(&filled)?;

    // Step 3: Strahler order of the inverted drainage tree; ridge cells
    let order = strahler_all_cells(flow_dir.data(), &valid);
    let max_order = order.iter().copied().max().unwrap_or(0);
    let threshold = RIDGE_ORDER.min(max_order).max(1);

    let mut fixed = Array2::<f64>::from_elem((rows, cols), f64::NAN);
    for row in 0..rows {
        for col in 0..cols {
            if valid[(row, col)] && order[(row, col)] >= threshold {
                fixed[(row, col)] = unsafe { dem.get_unchecked(row, col) };
            }
        }
    }

    // Step 4: interpolate the ridge level
    let tol = rel_tol * (max_elev - min_elev).max(1.0);
    let ridge_level = interpolate_ridge_level(&fixed, &valid, tol, max_iter);

    // Step 5: valley depth, with the ridge level kept above the surface
    let mut output_data = Array2::<f64>::from_elem((rows, cols), f64::NAN);
    for row in 0..rows {
        for col in 0..cols {
            if !valid[(row, col)] {
                continue;
            }
            let z = unsafe { dem.get_unchecked(row, col) };
            let level = ridge_level[(row, col)];
            output_data[(row, col)] = if level.is_finite() {
                (level - z).max(0.0)
            } else {
                0.0
            };
        }
    }

    let mut output = dem.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() = output_data;

    Ok(output)
}

/// Strahler order of every valid cell of a D8 drainage tree (every cell is a
/// channel). Headwater cells (no inflow) have order 1; a cell whose largest
/// inflowing order `k` arrives from two or more donors gets `k + 1`, otherwise
/// `k`. Cells left in a cycle (none expected on a filled surface) keep 0.
fn strahler_all_cells(flow_dir: &Array2<u8>, valid: &Array2<bool>) -> Array2<u32> {
    let (rows, cols) = valid.dim();
    let n = rows * cols;

    let downstream = |idx: usize| -> Option<usize> {
        let (r, c) = (idx / cols, idx % cols);
        let dir = flow_dir[(r, c)];
        if !(1..=8).contains(&dir) {
            return None;
        }
        let (dr, dc) = D8_OFFSETS[(dir - 1) as usize];
        let nr = r as isize + dr;
        let nc = c as isize + dc;
        if nr < 0 || nc < 0 || nr as usize >= rows || nc as usize >= cols {
            return None;
        }
        let (nr, nc) = (nr as usize, nc as usize);
        if !valid[(nr, nc)] {
            return None;
        }
        Some(nr * cols + nc)
    };

    let mut in_degree = vec![0u32; n];
    for idx in 0..n {
        if valid[(idx / cols, idx % cols)]
            && let Some(d) = downstream(idx)
        {
            in_degree[d] += 1;
        }
    }

    let mut order = vec![0u32; n];
    let mut max_in = vec![0u32; n];
    let mut count_max = vec![0u32; n];
    let mut queue = VecDeque::new();
    for idx in 0..n {
        if valid[(idx / cols, idx % cols)] && in_degree[idx] == 0 {
            order[idx] = 1;
            queue.push_back(idx);
        }
    }

    while let Some(idx) = queue.pop_front() {
        let Some(d) = downstream(idx) else {
            continue;
        };
        let o = order[idx];
        if o > max_in[d] {
            max_in[d] = o;
            count_max[d] = 1;
        } else if o == max_in[d] {
            count_max[d] += 1;
        }
        in_degree[d] -= 1;
        if in_degree[d] == 0 {
            order[d] = if count_max[d] >= 2 {
                max_in[d] + 1
            } else {
                max_in[d]
            };
            queue.push_back(d);
        }
    }

    Array2::from_shape_vec((rows, cols), order).expect("shape matches")
}

/// Harmonic interpolation of the ridge level from the fixed (non-NaN) cells of
/// `fixed`, restricted to `valid` cells, solved coarse-to-fine.
///
/// At each pyramid level (block size `s`, from the largest power of two that
/// leaves at least 2 blocks along the longest side down to 1), a block is
/// valid if it holds a valid cell and fixed if it holds a fixed cell (value:
/// mean of its fixed cells). Free blocks start from the coarser solution and
/// are relaxed with over-relaxed Gauss-Seidel sweeps toward the mean of their
/// valid 8-neighbours, until the
/// largest change is below `tol` or `max_iter` sweeps are done.
fn interpolate_ridge_level(
    fixed: &Array2<f64>,
    valid: &Array2<bool>,
    tol: f64,
    max_iter: usize,
) -> Array2<f64> {
    let (rows, cols) = valid.dim();

    // Global mean of the fixed cells: initial guess at the coarsest level.
    let (mut sum, mut cnt) = (0.0, 0usize);
    for (&v, &ok) in fixed.iter().zip(valid.iter()) {
        if ok && v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return Array2::from_elem((rows, cols), f64::NAN);
    }
    let global_mean = sum / cnt as f64;

    let longest = rows.max(cols);
    let mut step = 1usize;
    while longest.div_ceil(step * 2) >= 2 {
        step *= 2;
    }

    let mut prev: Option<(usize, Array2<f64>)> = None;
    loop {
        let nr = rows.div_ceil(step);
        let nc = cols.div_ceil(step);

        // Aggregate validity and fixed values into blocks of `step`.
        let mut bvalid = Array2::<bool>::from_elem((nr, nc), false);
        let mut fsum = Array2::<f64>::zeros((nr, nc));
        let mut fcnt = Array2::<u32>::zeros((nr, nc));
        for r in 0..rows {
            for c in 0..cols {
                if !valid[(r, c)] {
                    continue;
                }
                let (br, bc) = (r / step, c / step);
                bvalid[(br, bc)] = true;
                let v = fixed[(r, c)];
                if v.is_finite() {
                    fsum[(br, bc)] += v;
                    fcnt[(br, bc)] += 1;
                }
            }
        }

        // Initial values: fixed blocks take their mean, free blocks the
        // coarser solution (or the global mean at the coarsest level).
        let mut cur = Array2::<f64>::from_elem((nr, nc), f64::NAN);
        for br in 0..nr {
            for bc in 0..nc {
                if !bvalid[(br, bc)] {
                    continue;
                }
                cur[(br, bc)] = if fcnt[(br, bc)] > 0 {
                    fsum[(br, bc)] / fcnt[(br, bc)] as f64
                } else if let Some((pstep, ref p)) = prev {
                    upsample_bilinear(p, pstep / step, br, bc).unwrap_or(global_mean)
                } else {
                    global_mean
                };
            }
        }

        // Successive over-relaxation (Gauss-Seidel order) of the free blocks.
        let free: Vec<bool> = bvalid
            .iter()
            .zip(fcnt.iter())
            .map(|(&ok, &n)| ok && n == 0)
            .collect();
        let buf = cur
            .as_slice_mut()
            .expect("freshly allocated arrays are contiguous");
        for _ in 0..max_iter {
            if sor_sweep(buf, &free, nr, nc) < tol {
                break;
            }
        }

        if step == 1 {
            return cur;
        }
        prev = Some((step, cur));
        step /= 2;
    }
}

/// Bilinear value of the coarse grid `p` (NaN = outside the domain) at the
/// centre of fine block `(br, bc)`, where each coarse block spans `f` fine
/// blocks. Only finite coarse values take part; `None` when none is finite.
fn upsample_bilinear(p: &Array2<f64>, f: usize, br: usize, bc: usize) -> Option<f64> {
    let (pr, pc) = p.dim();
    let y = ((br as f64 + 0.5) / f as f64 - 0.5).clamp(0.0, (pr - 1) as f64);
    let x = ((bc as f64 + 0.5) / f as f64 - 0.5).clamp(0.0, (pc - 1) as f64);
    let (y0, x0) = (y.floor() as usize, x.floor() as usize);
    let (y1, x1) = ((y0 + 1).min(pr - 1), (x0 + 1).min(pc - 1));
    let (ty, tx) = (y - y0 as f64, x - x0 as f64);
    let corners = [
        (y0, x0, (1.0 - ty) * (1.0 - tx)),
        (y0, x1, (1.0 - ty) * tx),
        (y1, x0, ty * (1.0 - tx)),
        (y1, x1, ty * tx),
    ];
    let (mut s, mut w) = (0.0, 0.0);
    for (r, c, wt) in corners {
        let v = p[(r, c)];
        if v.is_finite() && wt > 0.0 {
            s += v * wt;
            w += wt;
        }
    }
    if w > 0.0 {
        return Some(s / w);
    }
    // Exactly on a coarse centre whose value is missing, or all weighted
    // corners are outside the domain: fall back to any finite corner.
    corners
        .iter()
        .map(|&(r, c, _)| p[(r, c)])
        .find(|v| v.is_finite())
}

/// One over-relaxed Gauss-Seidel sweep of the free cells of a row-major
/// `nr x nc` grid (NaN = outside the domain). Returns the largest change.
fn sor_sweep(buf: &mut [f64], free: &[bool], nr: usize, nc: usize) -> f64 {
    let mut max_change = 0.0f64;
    for r in 0..nr {
        let r0 = r.saturating_sub(1);
        let r1 = (r + 1).min(nr - 1);
        for c in 0..nc {
            let idx = r * nc + c;
            if !free[idx] {
                continue;
            }
            let c0 = c.saturating_sub(1);
            let c1 = (c + 1).min(nc - 1);
            let (mut s, mut k) = (0.0, 0u32);
            for rr in r0..=r1 {
                let base = rr * nc;
                for cc in c0..=c1 {
                    let j = base + cc;
                    if j == idx {
                        continue;
                    }
                    let w = buf[j];
                    if w.is_finite() {
                        s += w;
                        k += 1;
                    }
                }
            }
            if k > 0 {
                let v = buf[idx];
                let delta = SOR_OMEGA * (s / k as f64 - v);
                max_change = max_change.max(delta.abs());
                buf[idx] = v + delta;
            }
        }
    }
    max_change
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    /// Two parallel N-S ridges (cols 10 and 30, 100 m above the valley floor
    /// at col 20) with a gentle southward tilt.
    fn two_ridges(rows: usize, cols: usize) -> Raster<f64> {
        let mut dem = Raster::new(rows, cols);
        dem.set_transform(GeoTransform::new(0.0, rows as f64, 1.0, -1.0));
        for r in 0..rows {
            for c in 0..cols {
                let x = (c as f64 - 10.0) / 20.0 * std::f64::consts::TAU;
                dem.set(r, c, 50.0 * x.cos() + 50.0 + 0.05 * r as f64)
                    .unwrap();
            }
        }
        dem
    }

    #[test]
    fn valley_between_two_ridges_is_deep_and_ridges_are_zero() {
        // Before the fix the output was 0 in the valley (it measured the
        // height of closed hills above their spill saddle instead).
        let dem = two_ridges(41, 41);
        let vd = valley_depth(&dem).unwrap();
        for r in 5..36 {
            let valley = vd.get(r, 20).unwrap();
            let ridge_w = vd.get(r, 10).unwrap();
            let ridge_e = vd.get(r, 30).unwrap();
            assert!(
                (valley - 100.0).abs() < 5.0,
                "row {r}: valley floor depth should be ~100, got {valley}"
            );
            assert!(
                ridge_w < 1.0 && ridge_e < 1.0,
                "row {r}: ridges {ridge_w} {ridge_e}"
            );
            // Depth increases monotonically from the ridge to the valley floor.
            for c in 10..20 {
                let a = vd.get(r, c).unwrap();
                let b = vd.get(r, c + 1).unwrap();
                assert!(
                    b >= a - 1e-6,
                    "row {r}: depth not increasing at col {c}: {a} -> {b}"
                );
            }
        }
    }

    #[test]
    fn hill_summit_is_not_deeper_than_valley() {
        // A Gaussian hill standing in the valley: before the fix its summit
        // got the largest "valley depth" of the grid.
        let mut dem = two_ridges(41, 41);
        for r in 0..41 {
            for c in 0..41 {
                let d2 = ((r as f64 - 20.0).powi(2) + (c as f64 - 20.0).powi(2)) / 4.0;
                let z = dem.get(r, c).unwrap() + 60.0 * (-d2).exp();
                dem.set(r, c, z).unwrap();
            }
        }
        let vd = valley_depth(&dem).unwrap();
        let summit = vd.get(20, 20).unwrap();
        let floor = vd.get(5, 20).unwrap();
        assert!(
            summit < floor - 30.0,
            "summit depth {summit} should be well below the valley-floor depth {floor}"
        );
        for v in vd.data().iter() {
            assert!(*v >= 0.0, "valley depth must be non-negative, got {v}");
        }
    }

    #[test]
    fn nodata_is_preserved() {
        let mut dem = two_ridges(41, 41);
        dem.set_nodata(Some(-9999.0));
        dem.set(0, 0, -9999.0).unwrap();
        dem.set(20, 20, -9999.0).unwrap();
        let vd = valley_depth(&dem).unwrap();
        assert!(vd.get(0, 0).unwrap().is_nan());
        assert!(vd.get(20, 20).unwrap().is_nan());
        let near = vd.get(20, 19).unwrap();
        assert!((near - 100.0).abs() < 6.0, "next to the hole: {near}");
    }

    #[test]
    fn all_nodata_is_an_error() {
        let mut dem = Raster::filled(4, 4, -9999.0);
        dem.set_nodata(Some(-9999.0));
        assert!(valley_depth(&dem).is_err());
    }

    #[test]
    fn test_valley_depth_flat_surface() {
        // Flat surface: all depths should be ~0
        let mut dem = Raster::filled(5, 5, 100.0);
        dem.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));

        let result = valley_depth(&dem).unwrap();

        for row in 0..5 {
            for col in 0..5 {
                let val = result.get(row, col).unwrap();
                assert!(
                    val.abs() < 1e-6,
                    "Flat surface should have 0 valley depth at ({},{}), got {}",
                    row,
                    col,
                    val
                );
            }
        }
    }

    #[test]
    fn strahler_counts_only_two_equal_orders() {
        //   row0: a h b      a, h, b are headwaters (order 1) draining to c
        //   row1: . c d      c receives three order-1 donors -> 2
        //   row2: . e .      e receives c (2) and d (1) -> stays 2
        let valid = Array2::from_elem((3, 3), true);
        let mut fd = Array2::<u8>::zeros((3, 3));
        fd[(0, 0)] = 8; // a -> SE (1,1)
        fd[(0, 1)] = 7; // h -> S  (1,1)
        fd[(0, 2)] = 6; // b -> SW (1,1)
        fd[(1, 1)] = 7; // c -> S  (2,1)
        fd[(1, 2)] = 6; // d -> SW (2,1)
        let ord = strahler_all_cells(&fd, &valid);
        assert_eq!(ord[(1, 1)], 2);
        assert_eq!(ord[(2, 1)], 2, "order 2 + order 1 must stay 2");
    }
}
