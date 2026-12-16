//! Advanced hydrology algorithms
//!
//! - **Strahler Order**: Stream ordering from D8 flow direction + stream mask
//! - **Flow Path Length**: Distance along flow path to outlet
//! - **Isobasins**: Equal-area watershed subdivision
//! - **Flood Fill Simulation**: Water level flood modeling

use crate::maybe_rayon::*;
use ndarray::Array2;
use std::collections::VecDeque;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

use super::d8::D8_OFFSETS;

// ─────────────────────────────────────────────────────────
// Strahler Order
// ─────────────────────────────────────────────────────────

/// Compute Strahler stream order.
///
/// Stream order classification where:
/// - First-order = headwater streams (no upstream tributaries)
/// - When two streams of the same order merge → order + 1
/// - When a lower-order stream joins a higher → keeps the higher order
///
/// # Arguments
/// * `flow_dir` - D8 flow direction raster (codes 1-8, 0=pit)
/// * `stream_mask` - Stream network raster (0=no stream, 1=stream)
///
/// # Returns
/// Raster with Strahler order values for stream cells, 0 for non-stream cells
pub fn strahler_order(flow_dir: &Raster<u8>, stream_mask: &Raster<u8>) -> Result<Raster<f64>> {
    let (rows, cols) = flow_dir.shape();
    if stream_mask.shape() != (rows, cols) {
        return Err(Error::SizeMismatch {
            er: rows,
            ec: cols,
            ar: stream_mask.rows(),
            ac: stream_mask.cols(),
        });
    }

    let n = rows * cols;

    // Count incoming stream flows for each cell
    let mut in_degree = vec![0u32; n];
    for r in 0..rows {
        for c in 0..cols {
            let sm = unsafe { stream_mask.get_unchecked(r, c) };
            if sm == 0 {
                continue;
            }

            let dir = unsafe { flow_dir.get_unchecked(r, c) };
            if (1..=8).contains(&dir) {
                let (dr, dc) = D8_OFFSETS[(dir - 1) as usize];
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr >= 0 && nc >= 0 && (nr as usize) < rows && (nc as usize) < cols {
                    let target_sm = unsafe { stream_mask.get_unchecked(nr as usize, nc as usize) };
                    if target_sm > 0 {
                        in_degree[nr as usize * cols + nc as usize] += 1;
                    }
                }
            }
        }
    }

    // Topological sort starting from headwater cells (in_degree=0 and is stream)
    let mut order = vec![0u32; n];
    let mut queue: VecDeque<usize> = VecDeque::new();

    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let sm = unsafe { stream_mask.get_unchecked(r, c) };
            if sm > 0 && in_degree[idx] == 0 {
                order[idx] = 1; // Headwater = order 1
                queue.push_back(idx);
            }
        }
    }

    while let Some(idx) = queue.pop_front() {
        let r = idx / cols;
        let c = idx % cols;
        let dir = unsafe { flow_dir.get_unchecked(r, c) };

        if !(1..=8).contains(&dir) {
            continue;
        }

        let (dr, dc) = D8_OFFSETS[(dir - 1) as usize];
        let nr = r as isize + dr;
        let nc = c as isize + dc;

        if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
            continue;
        }

        let nidx = nr as usize * cols + nc as usize;
        let target_sm = unsafe { stream_mask.get_unchecked(nr as usize, nc as usize) };
        if target_sm == 0 {
            continue;
        }

        // Strahler rule: track max order and count of max
        in_degree[nidx] -= 1;

        let my_order = order[idx];
        let target_order = order[nidx];

        if my_order > target_order {
            order[nidx] = my_order;
        } else if my_order == target_order && my_order > 0 {
            order[nidx] = my_order + 1;
        }
        // else: keep higher existing order

        if in_degree[nidx] == 0 {
            queue.push_back(nidx);
        }
    }

    // Build output
    let data: Vec<f64> = order.iter().map(|&o| o as f64).collect();
    let mut output = flow_dir.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(0.0));
    *output.data_mut() =
        Array2::from_shape_vec((rows, cols), data).map_err(|e| Error::Other(e.to_string()))?;

    Ok(output)
}

// ─────────────────────────────────────────────────────────
// Flow Path Length
// ─────────────────────────────────────────────────────────

/// Compute downstream flow path length.
///
/// For each cell, traces the D8 flow path to the outlet (edge or pit)
/// and accumulates the Euclidean distance.
///
/// # Arguments
/// * `flow_dir` - D8 flow direction raster (codes 1-8, 0=pit)
///
/// # Returns
/// Raster with flow path length in cell units
pub fn flow_path_length(flow_dir: &Raster<u8>) -> Result<Raster<f64>> {
    let (rows, cols) = flow_dir.shape();

    let data: Vec<f64> = (0..rows)
        .into_par_iter()
        .flat_map(|row| {
            let mut row_data = vec![0.0; cols];
            for (col, out) in row_data.iter_mut().enumerate() {
                let mut r = row;
                let mut c = col;
                let mut length = 0.0;
                let mut visited = 0u32;
                let max_steps = (rows * cols) as u32;

                loop {
                    let dir = unsafe { flow_dir.get_unchecked(r, c) };
                    if !(1..=8).contains(&dir) {
                        break; // Pit or edge
                    }

                    let (dr, dc) = D8_OFFSETS[(dir - 1) as usize];
                    let dist = if dr.abs() + dc.abs() == 2 {
                        std::f64::consts::SQRT_2
                    } else {
                        1.0
                    };

                    let nr = r as isize + dr;
                    let nc = c as isize + dc;

                    if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
                        break; // Edge
                    }

                    length += dist;
                    r = nr as usize;
                    c = nc as usize;

                    visited += 1;
                    if visited > max_steps {
                        break; // Cycle protection
                    }
                }

                *out = length;
            }
            row_data
        })
        .collect();

    let mut output = flow_dir.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() =
        Array2::from_shape_vec((rows, cols), data).map_err(|e| Error::Other(e.to_string()))?;

    Ok(output)
}

// ─────────────────────────────────────────────────────────
// Isobasins
// ─────────────────────────────────────────────────────────

/// Parameters for isobasin generation
#[derive(Debug, Clone)]
pub struct IsobasinParams {
    /// Target area for each basin (in cells)
    pub target_area: usize,
}

impl Default for IsobasinParams {
    fn default() -> Self {
        Self { target_area: 1000 }
    }
}

/// Generate approximately equal-area sub-basins (isobasins).
///
/// Every cell that drains somewhere is assigned to exactly one sub-basin,
/// and the partition does not depend on how the raster is oriented.
///
/// # Method
///
/// Cells are visited in downstream (topological) order of the D8 flow
/// directions, so every cell is processed after all the cells that drain
/// into it. Each cell carries its *unassigned upstream area*: one for
/// itself plus the unassigned area of its upstream neighbours. When that
/// area reaches `target_area` the cell becomes a pour point and its
/// unassigned upstream cells form a new sub-basin; nothing of it is passed
/// further downstream.
///
/// At a confluence the merged area can overshoot the target. Before cutting
/// at the confluence cell, the largest incoming tributary is cut at its own
/// mouth whenever its area is closer to the target than the merged area
/// is, and this repeats on the remainder. A basin cut at a confluence is
/// therefore smaller than `2 * target_area`; a tributary cut at its mouth
/// can be smaller than the target. Along a single channel every sub-basin
/// has exactly `target_area` cells.
///
/// Cells that drain to an outlet (direction 0, a direction leaving the
/// grid, or a cell flowing into an excluded cell) without reaching the
/// target form a final, smaller sub-basin of their own, so the area next
/// to the outlet is not left unassigned.
///
/// # Arguments
/// * `flow_dir` - D8 flow direction raster (codes 1-8, 0 = pit/outlet)
/// * `flow_acc` - Flow accumulation raster, used only as a validity mask:
///   cells with a non-finite accumulation are excluded (label 0)
/// * `params` - Target area parameters
///
/// # Returns
/// Raster with basin IDs (1, 2, 3, ...). 0 (nodata) marks excluded cells:
/// non-finite accumulation, or a `flow_dir` nodata cell that receives no
/// flow (e.g. the nodata margin of a DEM).
pub fn isobasins(
    flow_dir: &Raster<u8>,
    flow_acc: &Raster<f64>,
    params: IsobasinParams,
) -> Result<Raster<f64>> {
    let (rows, cols) = flow_dir.shape();
    if flow_acc.shape() != (rows, cols) {
        return Err(Error::SizeMismatch {
            er: rows,
            ec: cols,
            ar: flow_acc.rows(),
            ac: flow_acc.cols(),
        });
    }

    if params.target_area == 0 {
        return Err(Error::Algorithm("Target area must be > 0".into()));
    }

    let target = params.target_area;
    let n = rows * cols;
    let dir_nodata = flow_dir.nodata();

    let valid: Vec<bool> = (0..n)
        .map(|i| unsafe { flow_acc.get_unchecked(i / cols, i % cols) }.is_finite())
        .collect();

    // Downstream neighbour of each valid cell (None = outlet).
    let downstream = |idx: usize| -> Option<usize> {
        let (r, c) = (idx / cols, idx % cols);
        let dir = unsafe { flow_dir.get_unchecked(r, c) };
        if !(1..=8).contains(&dir) {
            return None;
        }
        let (dr, dc) = D8_OFFSETS[(dir - 1) as usize];
        let nr = r as isize + dr;
        let nc = c as isize + dc;
        if nr < 0 || nc < 0 || nr as usize >= rows || nc as usize >= cols {
            return None;
        }
        let nidx = nr as usize * cols + nc as usize;
        valid[nidx].then_some(nidx)
    };

    let down: Vec<Option<usize>> = (0..n)
        .map(|i| if valid[i] { downstream(i) } else { None })
        .collect();

    // Upstream lists (CSR) and in-degrees.
    let mut in_degree = vec![0usize; n];
    for d in down.iter().flatten() {
        in_degree[*d] += 1;
    }
    let mut up_start = vec![0usize; n + 1];
    for i in 0..n {
        up_start[i + 1] = up_start[i] + in_degree[i];
    }
    let mut fill = up_start.clone();
    let mut up = vec![0usize; up_start[n]];
    for (i, d) in down.iter().enumerate() {
        if let Some(d) = *d {
            up[fill[d]] = i;
            fill[d] += 1;
        }
    }

    // Excluded: invalid cells, and flow_dir nodata cells that receive no flow.
    let excluded: Vec<bool> = (0..n)
        .map(|i| {
            if !valid[i] {
                return true;
            }
            let dir = unsafe { flow_dir.get_unchecked(i / cols, i % cols) };
            dir_nodata == Some(dir) && in_degree[i] == 0
        })
        .collect();

    let mut basin_id = vec![0.0f64; n];
    let mut remaining = vec![0usize; n];
    let mut label = 0.0f64;

    // Label the unassigned cells upstream of (and including) `root`.
    let mut stack: Vec<usize> = Vec::new();
    let mut cut = |root: usize, basin_id: &mut [f64], label: &mut f64| {
        *label += 1.0;
        basin_id[root] = *label;
        stack.push(root);
        while let Some(i) = stack.pop() {
            for &u in &up[up_start[i]..up_start[i + 1]] {
                if basin_id[u] == 0.0 && !excluded[u] {
                    basin_id[u] = *label;
                    stack.push(u);
                }
            }
        }
    };

    // Kahn topological order, seeded in row-major order (deterministic).
    let mut pending = in_degree.clone();
    let mut queue: VecDeque<usize> = (0..n).filter(|&i| valid[i] && in_degree[i] == 0).collect();
    let mut children: Vec<usize> = Vec::with_capacity(8);

    while let Some(i) = queue.pop_front() {
        if let Some(d) = down[i] {
            pending[d] -= 1;
            if pending[d] == 0 {
                queue.push_back(d);
            }
        }
        if excluded[i] {
            continue;
        }

        children.clear();
        children.extend(
            up[up_start[i]..up_start[i + 1]]
                .iter()
                .copied()
                .filter(|&u| remaining[u] > 0),
        );
        let mut area = 1 + children.iter().map(|&u| remaining[u]).sum::<usize>();

        if area >= target {
            // Largest tributary first; ties broken by cell index.
            children.sort_by(|&a, &b| remaining[b].cmp(&remaining[a]).then(a.cmp(&b)));
            for &child in &children {
                let a = remaining[child];
                // Cut the tributary at its mouth when that basin is closer
                // to the target than the merged basin would be.
                if area > target && target - a < area - target {
                    cut(child, &mut basin_id, &mut label);
                    remaining[child] = 0;
                    area -= a;
                } else {
                    break;
                }
            }
        }

        if area >= target || down[i].is_none() {
            cut(i, &mut basin_id, &mut label);
            remaining[i] = 0;
        } else {
            remaining[i] = area;
        }
    }

    let mut output = flow_dir.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(0.0));
    *output.data_mut() =
        Array2::from_shape_vec((rows, cols), basin_id).map_err(|e| Error::Other(e.to_string()))?;

    Ok(output)
}

// ─────────────────────────────────────────────────────────
// Flood Fill Simulation
// ─────────────────────────────────────────────────────────

/// Flood fill simulation parameters
#[derive(Debug, Clone)]
pub struct FloodSimParams {
    /// Water surface elevation
    pub water_level: f64,
}

/// Simulate flooding at a given water level.
///
/// Returns a raster where flooded cells show the water depth
/// (water_level - DEM elevation) and non-flooded cells are NaN.
/// Only cells hydraulically connected to the boundary (or lowest point)
/// are flooded — isolated depressions below water level but surrounded
/// by higher terrain are NOT flooded (proper hydrological modeling).
///
/// # Arguments
/// * `dem` - Digital Elevation Model
/// * `params` - Flood parameters (water level)
///
/// # Returns
/// Raster with water depth (> 0 = flooded, NaN = dry)
pub fn flood_fill_simulation(dem: &Raster<f64>, params: FloodSimParams) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();
    let water_level = params.water_level;

    // BFS from all boundary cells that are below water level
    let mut flooded = vec![false; rows * cols];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    // Seed from boundary cells
    for r in 0..rows {
        for c in 0..cols {
            let is_boundary = r == 0 || r == rows - 1 || c == 0 || c == cols - 1;
            if !is_boundary {
                continue;
            }

            let elev = unsafe { dem.get_unchecked(r, c) };
            if elev.is_finite() && elev <= water_level {
                let idx = r * cols + c;
                if !flooded[idx] {
                    flooded[idx] = true;
                    queue.push_back((r, c));
                }
            }
        }
    }

    // BFS flood fill
    while let Some((r, c)) = queue.pop_front() {
        for &(dr, dc) in &D8_OFFSETS {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
                continue;
            }
            let nr = nr as usize;
            let nc = nc as usize;
            let idx = nr * cols + nc;
            if flooded[idx] {
                continue;
            }

            let elev = unsafe { dem.get_unchecked(nr, nc) };
            if elev.is_finite() && elev <= water_level {
                flooded[idx] = true;
                queue.push_back((nr, nc));
            }
        }
    }

    // Build depth raster
    let data: Vec<f64> = (0..rows * cols)
        .map(|idx| {
            if flooded[idx] {
                let r = idx / cols;
                let c = idx % cols;
                let elev = unsafe { dem.get_unchecked(r, c) };
                water_level - elev
            } else {
                f64::NAN
            }
        })
        .collect();

    let mut output = dem.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));
    *output.data_mut() =
        Array2::from_shape_vec((rows, cols), data).map_err(|e| Error::Other(e.to_string()))?;

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    fn simple_flow_dir() -> Raster<u8> {
        // 5x5 raster, all flowing East (dir=1)
        let mut r = Raster::new(5, 5);
        r.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));
        for row in 0..5 {
            for col in 0..5 {
                r.set(row, col, if col < 4 { 1u8 } else { 0u8 }).unwrap(); // 0 at east edge
            }
        }
        r
    }

    fn simple_stream_mask() -> Raster<u8> {
        // Stream along row 2
        let mut r = Raster::new(5, 5);
        r.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));
        for col in 0..5 {
            r.set(2, col, 1u8).unwrap();
        }
        r
    }

    #[test]
    fn test_strahler_simple() {
        let fdir = simple_flow_dir();
        let stream = simple_stream_mask();
        let result = strahler_order(&fdir, &stream).unwrap();

        // Headwater (col=0) should be order 1
        let v = result.get(2, 0).unwrap();
        assert!(v >= 1.0, "Headwater should be at least order 1, got {}", v);
    }

    #[test]
    fn test_flow_path_length() {
        let fdir = simple_flow_dir();
        let result = flow_path_length(&fdir).unwrap();

        // Cell at (2,0) flows 4 cells east → length = 4.0
        let v = result.get(2, 0).unwrap();
        assert!(
            (v - 4.0).abs() < 1e-10,
            "Flow path length should be 4.0, got {}",
            v
        );

        // Cell at (2,3) flows 1 cell east → length = 1.0
        let v3 = result.get(2, 3).unwrap();
        assert!(
            (v3 - 1.0).abs() < 1e-10,
            "Flow path length should be 1.0, got {}",
            v3
        );

        // Cell at (2,4) is a pit → length = 0
        let v4 = result.get(2, 4).unwrap();
        assert!(v4.abs() < 1e-10, "Pit should have length 0, got {}", v4);
    }

    #[test]
    fn test_flood_fill_simulation() {
        // Bowl-shaped DEM: center = 0, edges = 10
        let mut dem = Raster::new(10, 10);
        dem.set_transform(GeoTransform::new(0.0, 10.0, 1.0, -1.0));
        for row in 0..10 {
            for col in 0..10 {
                let dist = ((row as f64 - 4.5).powi(2) + (col as f64 - 4.5).powi(2)).sqrt();
                dem.set(row, col, dist * 2.0).unwrap(); // Higher at edges
            }
        }

        let result = flood_fill_simulation(&dem, FloodSimParams { water_level: 8.0 }).unwrap();

        // Boundary cells with elev <= 8 should be flooded
        let corner = result.get(0, 0).unwrap();
        // Corner distance ≈ 6.36, elev ≈ 12.73 > 8 → not flooded
        assert!(corner.is_nan(), "Corner should not be flooded");

        // Edge center (0,5) distance ≈ 4.53, elev ≈ 9.06 > 8 → not flooded
        // But (0,4) or (0,5) distance ~ 4.5, elev ~ 9 > 8...
        // Let's just verify the function runs without error
    }

    #[test]
    fn test_flood_fill_flat() {
        // Flat DEM at elevation 5
        let mut dem = Raster::filled(10, 10, 5.0);
        dem.set_transform(GeoTransform::new(0.0, 10.0, 1.0, -1.0));

        let result = flood_fill_simulation(&dem, FloodSimParams { water_level: 10.0 }).unwrap();

        // All cells should be flooded with depth 5
        let v = result.get(5, 5).unwrap();
        assert!((v - 5.0).abs() < 1e-10, "Depth should be 5.0, got {}", v);
    }

    /// D8 accumulation (cell itself excluded), as `flow_accumulation` does.
    fn acc_from_dir(fdir: &Raster<u8>) -> Raster<f64> {
        crate::hydrology::flow_accumulation(fdir).unwrap()
    }

    fn row_raster(dirs: &[u8]) -> Raster<u8> {
        let mut r = Raster::new(1, dirs.len());
        r.set_transform(GeoTransform::new(0.0, 1.0, 1.0, -1.0));
        for (c, &d) in dirs.iter().enumerate() {
            r.set(0, c, d).unwrap();
        }
        r
    }

    fn basin_sizes(res: &Raster<f64>) -> Vec<usize> {
        let mut counts = std::collections::BTreeMap::new();
        for &v in res.data().iter() {
            *counts.entry(v as i64).or_insert(0usize) += 1;
        }
        let mut sizes: Vec<usize> = counts
            .into_iter()
            .map(|(id, n)| {
                assert!(id > 0, "cell left unassigned (id {id})");
                n
            })
            .collect();
        sizes.sort_unstable();
        sizes
    }

    #[test]
    fn test_isobasins_row_is_orientation_invariant() {
        // 1x20 channel, target 5 cells. Flowing east (outlet at col 19)
        // and its mirror flowing west (outlet at col 0) must give the same
        // partition: four basins of 5 cells, every cell assigned.
        let mut east = vec![1u8; 20];
        east[19] = 0;
        let mut west = vec![5u8; 20];
        west[0] = 0;
        let params = IsobasinParams { target_area: 5 };

        let fe = row_raster(&east);
        let re = isobasins(&fe, &acc_from_dir(&fe), params.clone()).unwrap();
        let fw = row_raster(&west);
        let rw = isobasins(&fw, &acc_from_dir(&fw), params).unwrap();

        assert_eq!(basin_sizes(&re), vec![5, 5, 5, 5]);
        assert_eq!(basin_sizes(&rw), vec![5, 5, 5, 5]);
        // Mirror check cell by cell: same basin membership.
        for c in 0..20 {
            for k in 0..20 {
                let same_e = re.get(0, c).unwrap() == re.get(0, k).unwrap();
                let same_w = rw.get(0, 19 - c).unwrap() == rw.get(0, 19 - k).unwrap();
                assert_eq!(same_e, same_w, "membership differs for cols {c},{k}");
            }
        }
    }

    #[test]
    fn test_isobasins_residual_outlet_area_gets_its_own_basin() {
        // 1x12 channel, target 5: two full basins and a 2-cell residual at
        // the outlet, which must be labelled, not left as nodata.
        let mut east = vec![1u8; 12];
        east[11] = 0;
        let f = row_raster(&east);
        let r = isobasins(&f, &acc_from_dir(&f), IsobasinParams { target_area: 5 }).unwrap();
        assert_eq!(basin_sizes(&r), vec![2, 5, 5]);
        // The outlet shares the basin of its upstream neighbour.
        assert_eq!(r.get(0, 11).unwrap(), r.get(0, 10).unwrap());
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn test_isobasins_all_orientations_of_a_grid() {
        // 9x9 grid where every row drains east into column 8, which drains
        // south to the outlet at (8, 8). Rotating/mirroring the grid must
        // not change the multiset of basin sizes. Each row is a 9-cell
        // tributary (8 cells + its cell in column 8); the old scan-order
        // code found no pour point at all here (no accumulation is an exact
        // multiple of 10) and returned a single 81-cell basin.
        let n = 9;
        let target = 10;
        let mut base = vec![vec![1u8; n]; n];
        for row in base.iter_mut().take(n - 1) {
            row[n - 1] = 7; // S
        }
        base[n - 1][n - 1] = 0;

        // Direction code remaps for the 8 symmetries of the square.
        // Offsets (dr, dc) -> transformed offsets; codes looked up from D8_OFFSETS.
        let code_of = |dr: isize, dc: isize| -> u8 {
            D8_OFFSETS
                .iter()
                .position(|&o| o == (dr, dc))
                .map(|i| i as u8 + 1)
                .unwrap()
        };
        type Sym = fn(isize, isize) -> (isize, isize);
        let transforms: [Sym; 8] = [
            |r, c| (r, c),
            |r, c| (c, -r),
            |r, c| (-r, -c),
            |r, c| (-c, r),
            |r, c| (r, -c),
            |r, c| (-r, c),
            |r, c| (c, r),
            |r, c| (-c, -r),
        ];

        let mut reference: Option<Vec<usize>> = None;
        for t in &transforms {
            let mut fd = Raster::new(n, n);
            fd.set_transform(GeoTransform::new(0.0, n as f64, 1.0, -1.0));
            let half = (n as isize - 1) / 2;
            for r in 0..n {
                for c in 0..n {
                    let (tr, tc) = t(r as isize - half, c as isize - half);
                    let (tr, tc) = ((tr + half) as usize, (tc + half) as usize);
                    let d = base[r][c];
                    let nd = if d == 0 {
                        0
                    } else {
                        let (dr, dc) = D8_OFFSETS[(d - 1) as usize];
                        let (tdr, tdc) = t(dr, dc);
                        code_of(tdr, tdc)
                    };
                    fd.set(tr, tc, nd).unwrap();
                }
            }
            let res = isobasins(
                &fd,
                &acc_from_dir(&fd),
                IsobasinParams {
                    target_area: target,
                },
            )
            .unwrap();
            let sizes = basin_sizes(&res);
            assert_eq!(sizes.iter().sum::<usize>(), n * n);
            assert!(sizes.iter().all(|&s| s < 2 * target), "{sizes:?}");
            assert_eq!(sizes, vec![9; 9]);
            match &reference {
                None => reference = Some(sizes),
                Some(r0) => assert_eq!(&sizes, r0, "partition depends on orientation"),
            }
        }
    }

    #[test]
    fn test_isobasins_dem_pipeline_covers_every_valid_cell() {
        // Synthetic DEM (tilted plane plus a valley) with a NaN margin, run
        // through the same fill -> flow_direction -> flow_accumulation chain
        // the GUI uses. Every valid cell gets a basin, the NaN margin stays
        // 0, and no basin reaches twice the target.
        use crate::hydrology::{FillSinksParams, fill_sinks, flow_direction};
        let n = 40;
        let mut dem = Raster::new(n, n);
        dem.set_transform(GeoTransform::new(0.0, n as f64, 1.0, -1.0));
        dem.set_nodata(Some(f64::NAN));
        for r in 0..n {
            for c in 0..n {
                let v = if r == 0 || c == 0 {
                    f64::NAN
                } else {
                    let x = c as f64;
                    let y = r as f64;
                    100.0 - 0.5 * y
                        + 0.3 * (x - 20.0).abs()
                        + 0.05 * ((x * 0.7).sin() + (y * 1.3).cos())
                };
                dem.set(r, c, v).unwrap();
            }
        }
        let filled = fill_sinks(&dem, FillSinksParams { min_slope: 0.01 }).unwrap();
        let fdir = flow_direction(&filled).unwrap();
        let facc = acc_from_dir(&fdir);
        let target = 50;
        let res = isobasins(
            &fdir,
            &facc,
            IsobasinParams {
                target_area: target,
            },
        )
        .unwrap();

        let mut counts = std::collections::HashMap::new();
        for r in 0..n {
            for c in 0..n {
                let id = res.get(r, c).unwrap();
                if r == 0 || c == 0 {
                    assert_eq!(id, 0.0, "NaN margin cell ({r},{c}) got basin {id}");
                } else {
                    assert!(id > 0.0, "valid cell ({r},{c}) left unassigned");
                    *counts.entry(id as i64).or_insert(0usize) += 1;
                }
            }
        }
        assert_eq!(counts.values().sum::<usize>(), (n - 1) * (n - 1));
        assert!(counts.values().all(|&s| s < 2 * target), "{counts:?}");
        assert!(counts.values().any(|&s| s >= target));
    }

    #[test]
    fn test_isobasins_rejects_zero_target() {
        let f = row_raster(&[1, 1, 0]);
        assert!(isobasins(&f, &acc_from_dir(&f), IsobasinParams { target_area: 0 }).is_err());
    }
}
