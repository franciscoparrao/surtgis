//! Breach depressions for hydrological conditioning
//!
//! Removes depressions by "breaching" — carving channels from pit cells
//! toward lower terrain, rather than filling them. Breaching preserves
//! more of the original DEM surface than filling.
//!
//! Algorithm (least-cost breaching):
//! 1. Identify all pit cells (cells with no downslope D8 neighbor)
//! 2. For each pit, use Dijkstra's algorithm to find the least-cost
//!    path to an outlet: a cell lower than the pit, or a border cell
//! 3. Carve the path by lowering cells along it so that elevation
//!    decreases strictly from the pit to the outlet. Towards a lower
//!    cell the channel is a linear ramp; towards a border cell that is
//!    not lower than the pit, the channel (border cell included) is set
//!    just below the pit, dropping by a small decrement per cell, so
//!    the pit drains off the edge of the grid
//!
//! Reference:
//! Lindsay, J.B. (2016). Efficient hybrid breaching-filling sink removal
//! methods for flow path enforcement in digital elevation models.
//! *Hydrological Processes*, 30(6), 846–857.

use ndarray::Array2;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use surtgis_core::Result;
use surtgis_core::raster::Raster;

/// Elevation drop per cell along a breach channel that ends at a border
/// cell not lower than the pit. Same magnitude as the Priority-Flood
/// epsilon used by `fill_remaining`.
const BREACH_DECREMENT: f64 = 1e-5;

// Row-major scan order (not D8-code order): preserves the historical
// tie-breaking of breach path selection. See `d8` module docs.
use super::d8::{SCAN_DISTANCE as D8_DIST, SCAN_OFFSETS as D8_OFFSETS};

/// Parameters for breach depressions
#[derive(Debug, Clone)]
pub struct BreachParams {
    /// Maximum breach depth (meters). Depressions deeper than this
    /// will be partially filled after breaching.
    /// Default: f64::MAX (no limit)
    pub max_depth: f64,

    /// Maximum breach length (cells). Longer breach paths are truncated
    /// and the remaining depression is filled.
    /// Default: usize::MAX (no limit)
    pub max_length: usize,

    /// Whether to fill remaining depressions after breaching.
    /// If true (default), any depressions that couldn't be fully
    /// breached are filled to create a hydrologically complete surface.
    pub fill_remaining: bool,
}

impl Default for BreachParams {
    fn default() -> Self {
        Self {
            max_depth: f64::MAX,
            max_length: usize::MAX,
            fill_remaining: true,
        }
    }
}

/// Cell for Dijkstra's priority queue
#[derive(Debug, Clone)]
struct BreachCell {
    cost: f64,
    row: usize,
    col: usize,
}

impl PartialEq for BreachCell {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}

impl Eq for BreachCell {}

impl PartialOrd for BreachCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BreachCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: lower cost = higher priority
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
    }
}

/// Breach depressions in a DEM.
///
/// Carves channels from pit cells toward lower terrain or the grid edge
/// using least-cost paths, lowering every channel cell so that the pit
/// drains along a strictly descending D8 path. Preserves more of the
/// original DEM than filling.
///
/// # Arguments
/// * `dem` - Input DEM raster
/// * `params` - Breach parameters
///
/// # Returns
/// A new raster with depressions breached (and optionally filled)
pub fn breach_depressions(dem: &Raster<f64>, params: BreachParams) -> Result<Raster<f64>> {
    let (rows, cols) = dem.shape();

    // Copy DEM to output
    let mut output = Array2::<f64>::from_elem((rows, cols), f64::NAN);
    for row in 0..rows {
        for col in 0..cols {
            output[(row, col)] = unsafe { dem.get_unchecked(row, col) };
        }
    }

    // Find all pit cells (not on border, with no downslope D8 neighbor)
    let mut pits: Vec<(usize, usize)> = Vec::new();

    for row in 1..rows.saturating_sub(1) {
        for col in 1..cols.saturating_sub(1) {
            let z = output[(row, col)];
            if dem.is_nodata(z) {
                continue;
            }

            let mut is_pit = true;
            for &(dr, dc) in &D8_OFFSETS {
                let nr = (row as isize + dr) as usize;
                let nc = (col as isize + dc) as usize;
                let nz = output[(nr, nc)];
                if nz.is_nan() {
                    continue;
                }
                if nz < z {
                    is_pit = false;
                    break;
                }
            }

            if is_pit {
                pits.push((row, col));
            }
        }
    }

    // Breach each pit using Dijkstra least-cost path
    for &(pit_row, pit_col) in &pits {
        let pit_elev = output[(pit_row, pit_col)];

        if pit_elev.is_nan() {
            continue;
        }

        // Dijkstra: find least-cost path to a cell lower than the pit
        // or to a border cell
        let total = rows * cols;
        let mut cost = vec![f64::MAX; total];
        let mut prev = vec![usize::MAX; total];
        let mut visited = vec![false; total];

        let start_idx = pit_row * cols + pit_col;
        cost[start_idx] = 0.0;

        let mut heap = BinaryHeap::new();
        heap.push(BreachCell {
            cost: 0.0,
            row: pit_row,
            col: pit_col,
        });

        let mut target_idx: Option<usize> = None;
        let mut depth_from_start: Vec<usize> = vec![0; total];

        while let Some(cell) = heap.pop() {
            let idx = cell.row * cols + cell.col;

            if visited[idx] {
                continue;
            }
            visited[idx] = true;

            let z = output[(cell.row, cell.col)];

            // Check if this is a valid target:
            // (1) lower than the pit, or (2) on the border
            if idx != start_idx {
                let on_border =
                    cell.row == 0 || cell.row == rows - 1 || cell.col == 0 || cell.col == cols - 1;

                if on_border || z < pit_elev {
                    target_idx = Some(idx);
                    break;
                }
            }

            // Check breach length limit
            if depth_from_start[idx] >= params.max_length {
                continue;
            }

            // Expand neighbors
            for (d_idx, &(dr, dc)) in D8_OFFSETS.iter().enumerate() {
                let nr = cell.row as isize + dr;
                let nc = cell.col as isize + dc;

                if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
                    continue;
                }

                let nr = nr as usize;
                let nc = nc as usize;
                let n_idx = nr * cols + nc;

                if visited[n_idx] {
                    continue;
                }

                let nz = output[(nr, nc)];
                if dem.is_nodata(nz) {
                    continue;
                }

                // Cost = amount we'd need to carve, weighted by distance
                let carve = if nz > pit_elev { nz - pit_elev } else { 0.0 };
                let dist = D8_DIST[d_idx];
                let edge_cost = carve * dist;
                let new_cost = cell.cost + edge_cost;

                if new_cost < cost[n_idx] {
                    cost[n_idx] = new_cost;
                    prev[n_idx] = idx;
                    depth_from_start[n_idx] = depth_from_start[idx] + 1;
                    heap.push(BreachCell {
                        cost: new_cost,
                        row: nr,
                        col: nc,
                    });
                }
            }
        }

        // Trace back and carve the path
        if let Some(target) = target_idx {
            let mut path: Vec<usize> = Vec::new();
            let mut trace = target;
            while trace != start_idx && trace != usize::MAX {
                path.push(trace);
                trace = prev[trace];
            }
            path.reverse();

            // Carve: enforce strictly decreasing elevation along the path
            // from the pit to the outlet, so the pit drains (Lindsay 2016).
            let target_elev = output[(target / cols, target % cols)];
            let n_steps = path.len();

            if n_steps > 0 {
                for (step, &idx) in path.iter().enumerate() {
                    let r = idx / cols;
                    let c = idx % cols;

                    let target_z = if target_elev < pit_elev {
                        // Outlet lower than the pit: linear ramp from the pit
                        // down to it (the target itself is never lowered).
                        let frac = (step + 1) as f64 / (n_steps + 1) as f64;
                        pit_elev + frac * (target_elev - pit_elev)
                    } else {
                        // Border outlet at or above the pit: the channel
                        // must descend below the pit all the way to the
                        // edge, where flow leaves the grid. Every
                        // intermediate path cell is >= pit_elev (otherwise
                        // the search would have stopped there), so this
                        // yields a strictly decreasing profile.
                        pit_elev - (step + 1) as f64 * BREACH_DECREMENT
                    };

                    // Only lower, never raise
                    if output[(r, c)] > target_z {
                        let depth = output[(r, c)] - target_z;
                        if depth <= params.max_depth {
                            output[(r, c)] = target_z;
                        }
                    }
                }
            }
        }
    }

    // Optionally fill remaining depressions using Priority-Flood
    if params.fill_remaining {
        let eps = 1e-5;
        let mut pf_visited = Array2::<bool>::from_elem((rows, cols), false);
        let mut pf_heap = BinaryHeap::new();

        // Seed border cells and nodata
        for row in 0..rows {
            for col in 0..cols {
                let val = output[(row, col)];
                let is_nd = dem.is_nodata(val);

                if is_nd {
                    pf_visited[(row, col)] = true;
                    continue;
                }

                if row == 0 || row == rows - 1 || col == 0 || col == cols - 1 {
                    pf_heap.push(BreachCell {
                        cost: val,
                        row,
                        col,
                    });
                    pf_visited[(row, col)] = true;
                }
            }
        }

        // Process in elevation order
        while let Some(cell) = pf_heap.pop() {
            for &(dr, dc) in &D8_OFFSETS {
                let nr = cell.row as isize + dr;
                let nc = cell.col as isize + dc;
                if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
                    continue;
                }
                let nr = nr as usize;
                let nc = nc as usize;

                if pf_visited[(nr, nc)] {
                    continue;
                }
                pf_visited[(nr, nc)] = true;

                let nz = output[(nr, nc)];
                if nz.is_nan() {
                    continue;
                }

                let filled = if nz < cell.cost + eps {
                    cell.cost + eps
                } else {
                    nz
                };

                output[(nr, nc)] = filled;
                pf_heap.push(BreachCell {
                    cost: filled,
                    row: nr,
                    col: nc,
                });
            }
        }
    }

    let mut result = dem.with_same_meta::<f64>(rows, cols);
    result.set_nodata(dem.nodata());
    *result.data_mut() = output;

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    fn create_dem_with_sink() -> Raster<f64> {
        let mut dem = Raster::new(7, 7);
        dem.set_transform(GeoTransform::new(0.0, 7.0, 1.0, -1.0));

        let values = [
            9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 8.0, 8.0, 8.0, 8.0, 8.0, 9.0, 9.0, 8.0, 7.0,
            7.0, 7.0, 8.0, 9.0, 9.0, 8.0, 7.0, 3.0, 7.0, 8.0, 9.0, 9.0, 8.0, 7.0, 7.0, 7.0, 8.0,
            9.0, 9.0, 8.0, 8.0, 8.0, 8.0, 8.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0,
        ];

        for (idx, &val) in values.iter().enumerate() {
            dem.set(idx / 7, idx % 7, val).unwrap();
        }
        dem
    }

    #[test]
    fn test_breach_removes_depression() {
        let dem = create_dem_with_sink();
        let result = breach_depressions(&dem, BreachParams::default()).unwrap();

        // After breaching, the center cell should have a path to the border.
        // Verify no interior pits remain (every interior cell has a downslope neighbor)
        for row in 1..6 {
            for col in 1..6 {
                let z = result.get(row, col).unwrap();
                let mut has_lower = false;
                for &(dr, dc) in &D8_OFFSETS {
                    let nr = (row as isize + dr) as usize;
                    let nc = (col as isize + dc) as usize;
                    let nz = result.get(nr, nc).unwrap();
                    if nz < z {
                        has_lower = true;
                        break;
                    }
                }
                // All interior cells should have at least one lower neighbor
                // (or be at the same level as the border)
                assert!(
                    has_lower || z >= 9.0 - 0.01,
                    "Cell ({},{}) z={} should have a downslope path",
                    row,
                    col,
                    z
                );
            }
        }
    }

    #[test]
    fn test_breach_preserves_more_than_fill() {
        let dem = create_dem_with_sink();
        let breached = breach_depressions(&dem, BreachParams::default()).unwrap();

        // Breaching should modify fewer cells than filling
        let (rows, cols) = dem.shape();
        let mut breach_changes = 0;

        for row in 0..rows {
            for col in 0..cols {
                let orig = dem.get(row, col).unwrap();
                let b = breached.get(row, col).unwrap();
                if (orig - b).abs() > 1e-10 {
                    breach_changes += 1;
                }
            }
        }

        // Breaching should change fewer cells than the total interior
        assert!(
            breach_changes < 25,
            "Breaching should modify fewer cells than filling, changed {}",
            breach_changes
        );
    }

    #[test]
    fn test_breach_no_change_on_clean_dem() {
        // Plane with no sinks
        let mut dem = Raster::new(10, 10);
        dem.set_transform(GeoTransform::new(0.0, 10.0, 1.0, -1.0));
        for row in 0..10 {
            for col in 0..10 {
                dem.set(row, col, (row + col) as f64).unwrap();
            }
        }

        let result = breach_depressions(&dem, BreachParams::default()).unwrap();

        for row in 0..10 {
            for col in 0..10 {
                let orig = dem.get(row, col).unwrap();
                let res = result.get(row, col).unwrap();
                assert!(
                    (orig - res).abs() < 1e-10,
                    "Clean DEM should be unchanged at ({},{}): orig={}, result={}",
                    row,
                    col,
                    orig,
                    res
                );
            }
        }
    }

    #[test]
    fn test_breach_never_raises_elevation() {
        let dem = create_dem_with_sink();
        let result = breach_depressions(
            &dem,
            BreachParams {
                fill_remaining: false,
                ..Default::default()
            },
        )
        .unwrap();

        let (rows, cols) = dem.shape();
        for row in 0..rows {
            for col in 0..cols {
                let orig = dem.get(row, col).unwrap();
                let res = result.get(row, col).unwrap();
                assert!(
                    res <= orig + 1e-10,
                    "Breaching (without fill) should never raise elevation at ({},{}): orig={}, result={}",
                    row,
                    col,
                    orig,
                    res
                );
            }
        }
    }
    /// Follow the steepest D8 descent from `(row, col)` and return true if
    /// it reaches the raster border through strictly decreasing elevations.
    fn drains_to_border(r: &Raster<f64>, mut row: usize, mut col: usize) -> bool {
        let (rows, cols) = r.shape();
        loop {
            if row == 0 || col == 0 || row == rows - 1 || col == cols - 1 {
                return true;
            }
            let z = r.get(row, col).unwrap();
            let mut best: Option<(usize, usize, f64)> = None;
            for &(dr, dc) in &D8_OFFSETS {
                let nr = (row as isize + dr) as usize;
                let nc = (col as isize + dc) as usize;
                let nz = r.get(nr, nc).unwrap();
                if nz < z && best.is_none_or(|(_, _, bz)| nz < bz) {
                    best = Some((nr, nc, nz));
                }
            }
            match best {
                Some((nr, nc, _)) => {
                    row = nr;
                    col = nc;
                }
                None => return false,
            }
        }
    }

    #[test]
    fn test_breach_without_fill_drains_pit_to_border() {
        // Closed depression: the only outlet is the border, which is higher
        // than the pit. The breach channel must descend from the pit to the
        // edge (Lindsay 2016), not ramp up towards the border elevation.
        let dem = create_dem_with_sink();
        let result = breach_depressions(
            &dem,
            BreachParams {
                fill_remaining: false,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(
            drains_to_border(&result, 3, 3),
            "pit (3,3) must have a strictly descending D8 path to the border after breaching"
        );
        // The pit itself is not modified.
        assert_eq!(result.get(3, 3).unwrap(), 3.0);
        // Every carved cell lies below the pit elevation.
        let (rows, cols) = dem.shape();
        let mut carved = 0;
        for row in 0..rows {
            for col in 0..cols {
                let o = dem.get(row, col).unwrap();
                let v = result.get(row, col).unwrap();
                if v != o {
                    carved += 1;
                    assert!(v < 3.0, "carved cell ({row},{col}) = {v} not below the pit");
                }
            }
        }
        // Shortest breach: ring 7, ring 8 and the border cell.
        assert_eq!(carved, 3, "breach channel should be 3 cells long");
    }

    #[test]
    fn test_breach_default_breaches_instead_of_filling() {
        // With fill_remaining=true the pit must be drained by the channel,
        // so the final fill has nothing left to raise at the pit.
        let dem = create_dem_with_sink();
        let result = breach_depressions(&dem, BreachParams::default()).unwrap();
        let pit = result.get(3, 3).unwrap();
        assert!(
            pit <= 3.0 + 1e-9,
            "pit was raised to {pit}: the depression was filled, not breached"
        );
        assert!(drains_to_border(&result, 3, 3));
    }

    #[test]
    fn test_breach_to_lower_interior_cell_keeps_ramp() {
        // Pit at (2,2) = 5 behind a rim of 8; a lower interior basin at
        // (2,4) = 1 drained to the border. The channel ramps down from the
        // pit to the lower cell, which stays untouched.
        let mut dem = Raster::new(5, 7);
        dem.set_transform(GeoTransform::new(0.0, 5.0, 1.0, -1.0));
        let values = [
            [9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
            [9.0, 8.0, 8.0, 8.0, 8.0, 8.0, 9.0],
            [9.0, 8.0, 5.0, 8.0, 1.0, 0.5, 0.0],
            [9.0, 8.0, 8.0, 8.0, 8.0, 8.0, 9.0],
            [9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
        ];
        for (r, row) in values.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                dem.set(r, c, v).unwrap();
            }
        }
        let result = breach_depressions(
            &dem,
            BreachParams {
                fill_remaining: false,
                ..Default::default()
            },
        )
        .unwrap();
        // The path is [(2,3), (2,4)]: the rim cell gets the first of two
        // equal steps from the pit (5) to the target (1): 5 - 4/3.
        assert!((result.get(2, 3).unwrap() - (5.0 - 4.0 / 3.0)).abs() < 1e-12);
        assert_eq!(result.get(2, 4).unwrap(), 1.0);
        assert_eq!(result.get(2, 2).unwrap(), 5.0);
        assert!(drains_to_border(&result, 2, 2));
    }

    #[test]
    fn test_breach_to_lower_border_cell_keeps_ramp() {
        // Pit at (1,1) = 5 next to a border cell (1,0) = 2 that is already
        // lower than the pit: nothing needs carving.
        let mut dem = Raster::new(3, 3);
        dem.set_transform(GeoTransform::new(0.0, 3.0, 1.0, -1.0));
        let values = [[9.0, 9.0, 9.0], [2.0, 5.0, 9.0], [9.0, 9.0, 9.0]];
        for (r, row) in values.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                dem.set(r, c, v).unwrap();
            }
        }
        let result = breach_depressions(
            &dem,
            BreachParams {
                fill_remaining: false,
                ..Default::default()
            },
        )
        .unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(result.get(r, c).unwrap(), values[r][c]);
            }
        }
    }
}
