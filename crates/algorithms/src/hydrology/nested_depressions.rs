//! Nested Depression Delineation
//!
//! Builds the hierarchy of nested depressions of a DEM: small depressions
//! merge into larger compound depressions as the water level rises, and
//! every depression ends when it overflows at its spill (pour) point, into
//! a neighbouring depression or out of the DEM.
//!
//! A *depression* is a closed region: water standing in it cannot leave
//! without first rising to the spill elevation. The DEM edge and every
//! valid cell next to nodata are outlets (water that reaches them leaves the
//! DEM), as in Priority-Flood filling (Barnes et al., 2014). Terrain that
//! drains freely to an outlet is not a depression, so a DEM without closed
//! depressions yields none. With `min_depth = 0` and `min_area = 1`, the
//! depth raster equals `priority_flood_flat(dem) - dem`.
//!
//! The algorithm (bottom-up level set with union-find):
//! 1. Sort all valid cells by elevation; seed a virtual outlet node.
//! 2. Add cells from lowest to highest. A cell with no lower visited
//!    neighbour starts a new basin; a cell touching one basin joins it.
//! 3. A cell that touches two or more pre-existing basins (or a basin and
//!    the outlet) is their spill point, at elevation `z` of that cell.
//!    Each basin with `z - min ≥ min_depth` and at least `min_area` cells
//!    below `z` is recorded as a depression with spill elevation `z`;
//!    smaller basins are absorbed as noise. If two or more recorded basins
//!    meet, they become the children of a new compound basin; if a basin
//!    meets the outlet, it is a top-level depression.
//!
//! The result is the same hierarchy that Wu et al. (2019) obtain with a
//! top-down level-set slicing of each compound depression found by
//! filling; this implementation reaches it bottom-up, in a single
//! O(n log n) pass, like the depression hierarchy of Barnes et al. (2020).
//!
//! References:
//! - Wu, Q., Lane, C. R., Wang, L., Vanderhoof, M. K., Christensen, J. R.,
//!   & Liu, H. (2019). Efficient delineation of nested depression hierarchy
//!   in digital elevation models for hydrological analysis using level-set
//!   method. *Journal of the American Water Resources Association*, 55(2),
//!   354–368. doi:10.1111/1752-1688.12689
//! - Barnes, R., Callaghan, K. L., & Wickert, A. D. (2020). Computing water
//!   flow through complex landscapes – Part 2: Finding hierarchies in
//!   depressions and morphological segmentations. *Earth Surface Dynamics*,
//!   8, 431–445.
//! - Barnes, R., Lehman, C., & Mulla, D. (2014). Priority-Flood: An optimal
//!   depression-filling and watershed-labeling algorithm for digital
//!   elevation models. *Computers & Geosciences*, 62, 117–127.

use ndarray::Array2;
use surtgis_core::Result;
use surtgis_core::raster::Raster;

/// A depression in the hierarchy
#[derive(Debug, Clone)]
pub struct Depression {
    /// Unique ID for this depression (its index in
    /// [`NestedDepressionResult::depressions`])
    pub id: u32,
    /// Minimum (bottom) elevation
    pub min_elevation: f64,
    /// Spill elevation: the level at which the depression overflows its
    /// pour point, into a neighbouring depression or out of the DEM
    pub spill_elevation: f64,
    /// Depth = spill_elevation - min_elevation
    pub depth: f64,
    /// Number of cells below the spill elevation (children included)
    pub area_cells: usize,
    /// Volume in elevation-area units (sum of spill_elev - cell_elev over
    /// the cells of the depression, children included)
    pub volume: f64,
    /// Row, Col of the lowest point
    pub min_location: (usize, usize),
    /// Parent depression ID (None if top-level)
    pub parent: Option<u32>,
    /// Child depression IDs
    pub children: Vec<u32>,
}

/// Result of nested depression analysis
#[derive(Debug)]
pub struct NestedDepressionResult {
    /// Label raster: each cell holds `id + 1` of the innermost depression
    /// that contains it (a leaf, or a compound depression for cells above
    /// its children's spill levels); 0 outside depressions
    pub labels: Raster<u32>,
    /// Depth raster: water depth when every reported top-level depression is
    /// filled to its spill elevation (`spill_elevation - cell_elevation` of
    /// the outermost depression containing the cell); 0 outside depressions,
    /// NaN on nodata cells
    pub depth: Raster<f64>,
    /// List of all depressions (leaf and compound)
    pub depressions: Vec<Depression>,
}

/// Parameters for nested depression delineation
#[derive(Debug, Clone)]
pub struct NestedDepressionParams {
    /// Minimum depression depth to report (default 0.1). Shallower basins
    /// are treated as noise and absorbed by the basin they overflow into.
    pub min_depth: f64,
    /// Minimum area in cells (below the spill elevation) to report
    /// (default 3). Smaller basins are absorbed like shallow ones.
    pub min_area: usize,
}

impl Default for NestedDepressionParams {
    fn default() -> Self {
        Self {
            min_depth: 0.1,
            min_area: 3,
        }
    }
}

/// Union-find over the cells plus one virtual outlet node, with per-root
/// statistics of the component.
struct Components {
    parent: Vec<usize>,
    rank: Vec<u8>,
    min_elev: Vec<f64>,
    min_loc: Vec<(usize, usize)>,
    /// Number of cells
    count: Vec<usize>,
    /// Sum of cell elevations
    sum_z: Vec<f64>,
    /// Highest elevation in the component and how many cells sit there
    top_z: Vec<f64>,
    top_count: Vec<usize>,
    /// Basin the component currently belongs to
    basin: Vec<usize>,
}

impl Components {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
            min_elev: vec![f64::INFINITY; n],
            min_loc: vec![(0, 0); n],
            count: vec![0; n],
            sum_z: vec![0.0; n],
            top_z: vec![f64::NEG_INFINITY; n],
            top_count: vec![0; n],
            basin: vec![usize::MAX; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]]; // path halving
            x = self.parent[x];
        }
        x
    }

    /// Union two roots, merging their statistics; returns the new root.
    fn union_roots(&mut self, ra: usize, rb: usize) -> usize {
        if ra == rb {
            return ra;
        }
        let (root, child) = if self.rank[ra] >= self.rank[rb] {
            (ra, rb)
        } else {
            (rb, ra)
        };
        self.parent[child] = root;
        if self.rank[root] == self.rank[child] {
            self.rank[root] = self.rank[root].saturating_add(1);
        }
        if self.min_elev[child] < self.min_elev[root] {
            self.min_elev[root] = self.min_elev[child];
            self.min_loc[root] = self.min_loc[child];
        }
        self.count[root] += self.count[child];
        self.sum_z[root] += self.sum_z[child];
        if self.top_z[child] > self.top_z[root] {
            self.top_z[root] = self.top_z[child];
            self.top_count[root] = self.top_count[child];
        } else if self.top_z[child] == self.top_z[root] {
            self.top_count[root] += self.top_count[child];
        }
        root
    }

    /// Cells of the component strictly below level `z` (all its cells are
    /// at or below `z`, since cells are added in elevation order).
    fn area_below(&self, r: usize, z: f64) -> usize {
        if self.top_z[r] >= z {
            self.count[r] - self.top_count[r]
        } else {
            self.count[r]
        }
    }
}

// Row-major scan order (not D8-code order). See `d8` module docs.
use super::d8::SCAN_OFFSETS as NEIGHBORS;

/// Basin index of the outlet (DEM edge and nodata-adjacent cells).
const OUTLET: usize = 0;
const NONE: usize = usize::MAX;

/// Delineate nested depressions using a bottom-up level set with union-find.
///
/// Processes cells from lowest to highest elevation. As the "water level"
/// rises, basins form; a basin ends at its spill point, where it meets
/// another basin or an outlet (the DEM edge or a cell next to nodata).
/// Basins that pass `min_depth` and `min_area` at their spill point are
/// reported; when two or more of them meet, they become the children of a
/// compound depression. Terrain that drains to an outlet is never reported.
///
/// # Arguments
/// * `dem` — Input DEM (NaN or the nodata value mark invalid cells, which
///   act as outlets)
/// * `params` — Filtering parameters (min depth, min area)
///
/// # Returns
/// [`NestedDepressionResult`] with labels, depth raster, and depression hierarchy.
pub fn nested_depressions(
    dem: &Raster<f64>,
    params: NestedDepressionParams,
) -> Result<NestedDepressionResult> {
    let (rows, cols) = dem.shape();
    let n = rows * cols;
    let is_nodata = |v: f64| v.is_nan() || dem.is_nodata(v);
    let min_area = params.min_area.max(1);

    // Step 1: valid cells sorted by elevation (stable: ties keep row-major
    // order), and outlet flags.
    let mut cells: Vec<(usize, f64)> = Vec::with_capacity(n);
    let mut is_outlet = vec![false; n];
    for row in 0..rows {
        for col in 0..cols {
            let z = unsafe { dem.get_unchecked(row, col) };
            if is_nodata(z) {
                continue;
            }
            let idx = row * cols + col;
            cells.push((idx, z));
            let on_border = row == 0 || col == 0 || row == rows - 1 || col == cols - 1;
            is_outlet[idx] = on_border
                || NEIGHBORS.iter().any(|&(dr, dc)| {
                    let nr = (row as isize + dr) as usize;
                    let nc = (col as isize + dc) as usize;
                    is_nodata(unsafe { dem.get_unchecked(nr, nc) })
                });
        }
    }
    cells.sort_by(|a, b| a.1.total_cmp(&b.1));

    // Step 2: level-set sweep.
    let outlet_node = n;
    let mut comp = Components::new(n + 1);
    comp.basin[outlet_node] = OUTLET;
    // Basin tree: parent basin, recorded depression, and the recorded
    // depressions directly inside the basin that still lack a parent.
    let mut basin_parent: Vec<usize> = vec![NONE];
    let mut basin_dep: Vec<Option<u32>> = vec![None];
    let mut basin_tops: Vec<Vec<u32>> = vec![Vec::new()];
    let mut cell_basin = vec![NONE; n];
    let mut visited = vec![false; n];
    let mut depressions: Vec<Depression> = Vec::new();
    let mut roots: Vec<usize> = Vec::with_capacity(9);
    let mut significant: Vec<usize> = Vec::with_capacity(9);

    for &(idx, z) in &cells {
        let row = idx / cols;
        let col = idx % cols;

        // Distinct components that existed before this cell.
        roots.clear();
        if is_outlet[idx] {
            roots.push(comp.find(outlet_node));
        }
        for &(dr, dc) in &NEIGHBORS {
            let nr = row as isize + dr;
            let nc = col as isize + dc;
            if nr < 0 || nc < 0 || (nr as usize) >= rows || (nc as usize) >= cols {
                continue;
            }
            let nidx = nr as usize * cols + nc as usize;
            if !visited[nidx] {
                continue;
            }
            let r = comp.find(nidx);
            if !roots.contains(&r) {
                roots.push(r);
            }
        }

        visited[idx] = true;
        comp.min_elev[idx] = z;
        comp.min_loc[idx] = (row, col);
        comp.count[idx] = 1;
        comp.sum_z[idx] = z;
        comp.top_z[idx] = z;
        comp.top_count[idx] = 1;

        let target = match roots.len() {
            0 => {
                // Local minimum: a new basin.
                basin_parent.push(NONE);
                basin_dep.push(None);
                basin_tops.push(Vec::new());
                basin_parent.len() - 1
            }
            1 => comp.basin[roots[0]],
            _ => {
                // This cell is the spill point of every basin it touches.
                let has_outlet = roots.iter().any(|&r| comp.basin[r] == OUTLET);
                significant.clear();
                for &r in &roots {
                    if comp.basin[r] != OUTLET
                        && z - comp.min_elev[r] >= params.min_depth
                        && comp.area_below(r, z) >= min_area
                    {
                        significant.push(r);
                    }
                }
                let closes = has_outlet || significant.len() >= 2;
                let target = if has_outlet {
                    OUTLET
                } else if significant.len() >= 2 {
                    basin_parent.push(NONE);
                    basin_dep.push(None);
                    basin_tops.push(Vec::new());
                    basin_parent.len() - 1
                } else if let Some(&r) = significant.first() {
                    comp.basin[r]
                } else {
                    // Only noise basins meet: keep the deepest one.
                    let r = *roots
                        .iter()
                        .min_by(|&&a, &&b| comp.min_elev[a].total_cmp(&comp.min_elev[b]))
                        .expect("at least two roots");
                    comp.basin[r]
                };

                if closes {
                    for &r in &significant {
                        let id = depressions.len() as u32;
                        let b = comp.basin[r];
                        let children = std::mem::take(&mut basin_tops[b]);
                        for &c in &children {
                            depressions[c as usize].parent = Some(id);
                        }
                        let min_elevation = comp.min_elev[r];
                        let volume = comp.count[r] as f64 * z - comp.sum_z[r];
                        depressions.push(Depression {
                            id,
                            min_elevation,
                            spill_elevation: z,
                            depth: z - min_elevation,
                            area_cells: comp.area_below(r, z),
                            volume: volume.max(0.0),
                            min_location: comp.min_loc[r],
                            parent: None,
                            children,
                        });
                        basin_dep[b] = Some(id);
                        if target != OUTLET {
                            basin_tops[target].push(id);
                        }
                    }
                }
                // Every other basin ends here and flows into `target`.
                for &r in &roots {
                    let b = comp.basin[r];
                    if b != target && basin_parent[b] == NONE {
                        basin_parent[b] = target;
                        // A basin with recorded depressions inside is always
                        // significant, so this is normally empty.
                        let tops = std::mem::take(&mut basin_tops[b]);
                        if target != OUTLET {
                            basin_tops[target].extend(tops);
                        }
                    }
                }
                target
            }
        };

        let mut root = idx;
        for &r in &roots {
            root = comp.union_roots(root, r);
        }
        comp.basin[root] = target;
        cell_basin[idx] = target;
    }

    // Step 3: output rasters. For each basin, the nearest recorded
    // depression at or above it in the basin tree.
    let n_basins = basin_parent.len();
    let mut nearest: Vec<Option<Option<u32>>> = vec![None; n_basins];
    let mut chain: Vec<usize> = Vec::new();
    for b0 in 0..n_basins {
        if nearest[b0].is_some() {
            continue;
        }
        chain.clear();
        let mut b = b0;
        let found = loop {
            if let Some(v) = nearest[b] {
                break v;
            }
            chain.push(b);
            if let Some(d) = basin_dep[b] {
                break Some(d);
            }
            if basin_parent[b] == NONE {
                break None;
            }
            b = basin_parent[b];
        };
        for &c in &chain {
            nearest[c] = Some(found);
        }
    }

    let mut labels = Array2::from_elem((rows, cols), 0_u32);
    let mut depth_arr = Array2::from_elem((rows, cols), 0.0_f64);
    for row in 0..rows {
        for col in 0..cols {
            let idx = row * cols + col;
            let z = unsafe { dem.get_unchecked(row, col) };
            if is_nodata(z) {
                depth_arr[(row, col)] = f64::NAN;
                continue;
            }
            let b = cell_basin[idx];
            if b == NONE {
                continue;
            }
            // Innermost depression whose spill level is above the cell.
            let mut dep = nearest[b].flatten();
            while let Some(d) = dep {
                if depressions[d as usize].spill_elevation > z {
                    break;
                }
                dep = depressions[d as usize].parent;
            }
            let Some(inner) = dep else { continue };
            let mut outer = inner;
            while let Some(p) = depressions[outer as usize].parent {
                outer = p;
            }
            labels[(row, col)] = inner + 1; // 1-indexed (0 = no depression)
            depth_arr[(row, col)] = depressions[outer as usize].spill_elevation - z;
        }
    }

    let mut label_raster = dem.with_same_meta::<u32>(rows, cols);
    label_raster.set_nodata(Some(0));
    *label_raster.data_mut() = labels;

    let mut depth_raster = dem.with_same_meta::<f64>(rows, cols);
    depth_raster.set_nodata(Some(f64::NAN));
    *depth_raster.data_mut() = depth_arr;

    Ok(NestedDepressionResult {
        labels: label_raster,
        depth: depth_raster,
        depressions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    fn make_dem_with_pits() -> Raster<f64> {
        // 11×11 plane sloping south with two pits
        let mut dem = Raster::new(11, 11);
        dem.set_transform(GeoTransform::new(0.0, 11.0, 1.0, -1.0));
        for row in 0..11 {
            for col in 0..11 {
                dem.set(row, col, (11 - row) as f64 * 2.0).unwrap();
            }
        }
        // Pit 1: centered at (5, 3), depth ~3
        dem.set(5, 3, 5.0).unwrap();
        dem.set(4, 3, 8.0).unwrap();
        dem.set(6, 3, 8.0).unwrap();
        dem.set(5, 2, 8.0).unwrap();
        dem.set(5, 4, 8.0).unwrap();

        // Pit 2: centered at (5, 8), depth ~3
        dem.set(5, 8, 5.0).unwrap();
        dem.set(4, 8, 8.0).unwrap();
        dem.set(6, 8, 8.0).unwrap();
        dem.set(5, 7, 8.0).unwrap();
        dem.set(5, 9, 8.0).unwrap();

        dem
    }

    #[test]
    fn test_nested_depressions_finds_pits() {
        let dem = make_dem_with_pits();
        let result = nested_depressions(
            &dem,
            NestedDepressionParams {
                min_depth: 0.5,
                min_area: 1,
            },
        )
        .unwrap();

        // Should find at least one depression
        let leaf_count = result
            .depressions
            .iter()
            .filter(|d| d.children.is_empty())
            .count();
        assert!(
            leaf_count >= 1,
            "Should find at least 1 depression, got {}",
            leaf_count
        );
    }

    #[test]
    fn test_nested_depth_raster() {
        let dem = make_dem_with_pits();
        let result = nested_depressions(
            &dem,
            NestedDepressionParams {
                min_depth: 0.1,
                min_area: 1,
            },
        )
        .unwrap();

        // Pit centers should have positive depth
        let d1 = result.depth.get(5, 3).unwrap();
        let d2 = result.depth.get(5, 8).unwrap();
        // At least one should be detected
        assert!(
            d1 > 0.0 || d2 > 0.0,
            "At least one pit center should have depth > 0: d1={}, d2={}",
            d1,
            d2
        );
    }

    #[test]
    fn test_flat_terrain_no_depressions() {
        // Truly flat terrain: all merges at same elevation → depth = 0
        let mut dem = Raster::filled(11, 11, 100.0_f64);
        dem.set_transform(GeoTransform::new(0.0, 11.0, 1.0, -1.0));

        let result = nested_depressions(
            &dem,
            NestedDepressionParams {
                min_depth: 0.1,
                min_area: 3,
            },
        )
        .unwrap();
        let leaf_count = result
            .depressions
            .iter()
            .filter(|d| d.children.is_empty() && d.depth >= 0.1)
            .count();
        assert_eq!(leaf_count, 0, "Flat terrain should have no depressions");
    }

    #[test]
    fn test_single_deep_pit() {
        // Single deep pit
        let mut dem = Raster::filled(7, 7, 10.0_f64);
        dem.set_transform(GeoTransform::new(0.0, 7.0, 1.0, -1.0));
        dem.set(3, 3, 1.0).unwrap();
        dem.set(2, 3, 5.0).unwrap();
        dem.set(4, 3, 5.0).unwrap();
        dem.set(3, 2, 5.0).unwrap();
        dem.set(3, 4, 5.0).unwrap();

        let result = nested_depressions(
            &dem,
            NestedDepressionParams {
                min_depth: 0.5,
                min_area: 1,
            },
        )
        .unwrap();

        // Should detect the pit
        let has_depression = result
            .depressions
            .iter()
            .any(|d| d.children.is_empty() && d.depth > 1.0);
        assert!(has_depression, "Should detect the deep pit");
    }

    #[test]
    fn test_depression_hierarchy() {
        let dem = make_dem_with_pits();
        let result = nested_depressions(
            &dem,
            NestedDepressionParams {
                min_depth: 0.1,
                min_area: 1,
            },
        )
        .unwrap();

        // Check hierarchy: some depressions should have parents
        let with_parent = result
            .depressions
            .iter()
            .filter(|d| d.parent.is_some())
            .count();
        // If two pits were found and merged, there should be a parent
        // This is not guaranteed with the specific terrain, so just verify
        // the structure is valid
        for dep in &result.depressions {
            assert!(dep.depth >= 0.0, "Depth should be non-negative");
            assert!(
                dep.spill_elevation >= dep.min_elevation,
                "Spill should be >= min elevation"
            );
        }
        let _ = with_parent; // Use the variable
    }
    // --- Fidelity tests: spill level, open boundary, fill oracle ---------

    fn raster_from(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> Raster<f64> {
        let mut dem = Raster::new(rows, cols);
        dem.set_transform(GeoTransform::new(0.0, rows as f64, 1.0, -1.0));
        for r in 0..rows {
            for c in 0..cols {
                dem.set(r, c, f(r, c)).unwrap();
            }
        }
        dem
    }

    #[test]
    fn test_single_pit_spills_at_rim() {
        // 7x7 at 10, pit 1, cross of 5s: the only way out is over the
        // rim at 10, so spill = 10 and depth = 9 (priority-flood fill).
        let mut dem = Raster::filled(7, 7, 10.0_f64);
        dem.set_transform(GeoTransform::new(0.0, 7.0, 1.0, -1.0));
        dem.set(3, 3, 1.0).unwrap();
        for (r, c) in [(2, 3), (4, 3), (3, 2), (3, 4)] {
            dem.set(r, c, 5.0).unwrap();
        }
        let res = nested_depressions(&dem, NestedDepressionParams::default()).unwrap();
        assert_eq!(res.depressions.len(), 1, "{:?}", res.depressions);
        let d = &res.depressions[0];
        assert_eq!(d.min_elevation, 1.0);
        assert_eq!(d.spill_elevation, 10.0);
        assert_eq!(d.depth, 9.0);
        assert_eq!(d.area_cells, 5);
        assert_eq!(d.volume, 9.0 + 4.0 * 5.0);
        assert_eq!(d.min_location, (3, 3));
        assert_eq!(res.depth.get(3, 3).unwrap(), 9.0);
        assert_eq!(res.depth.get(2, 3).unwrap(), 5.0);
        assert_eq!(res.depth.get(1, 1).unwrap(), 0.0);
        assert_eq!(res.labels.get(3, 3).unwrap(), d.id + 1);
        assert_eq!(res.labels.get(2, 3).unwrap(), d.id + 1);
        assert_eq!(res.labels.get(1, 1).unwrap(), 0);
    }

    #[test]
    fn test_cone_bowl_matches_fill() {
        // Closed bowl z = distance to centre; lowest rim point at 10.
        let dem = raster_from(21, 21, |r, c| {
            ((r as f64 - 10.0).powi(2) + (c as f64 - 10.0).powi(2)).sqrt()
        });
        let res = nested_depressions(&dem, NestedDepressionParams::default()).unwrap();
        assert_eq!(res.depressions.len(), 1, "{:?}", res.depressions);
        let d = &res.depressions[0];
        assert_eq!(d.spill_elevation, 10.0);
        assert_eq!(d.depth, 10.0);
        let filled = crate::hydrology::priority_flood_flat(&dem).unwrap();
        let mut n_wet = 0;
        for r in 0..21 {
            for c in 0..21 {
                let want = filled.get(r, c).unwrap() - dem.get(r, c).unwrap();
                let got = res.depth.get(r, c).unwrap();
                assert!(
                    (got - want).abs() < 1e-12,
                    "({r},{c}) got {got} want {want}"
                );
                if want > 0.0 {
                    n_wet += 1;
                }
            }
        }
        assert_eq!(d.area_cells, n_wet);
    }

    #[test]
    fn test_open_slopes_have_no_depressions() {
        // Ridge draining to both edges, tilted plane, tent: nothing is closed.
        let dems = [
            raster_from(11, 11, |_, c| 5.0 - (c as f64 - 5.0).abs()),
            raster_from(11, 11, |r, _| r as f64),
            raster_from(10, 21, |_, c| 10.0 - (c as f64 - 10.0).abs()),
        ];
        for dem in &dems {
            let res = nested_depressions(dem, NestedDepressionParams::default()).unwrap();
            assert!(res.depressions.is_empty(), "{:?}", res.depressions);
            assert!(res.depth.data().iter().all(|&v| v == 0.0));
            assert!(res.labels.data().iter().all(|&v| v == 0));
        }
    }

    #[test]
    fn test_two_pits_hierarchy() {
        // Rim 20; pit A (bottom 2) and pit B (bottom 4) separated by a
        // saddle at 8, inside a common basin whose floor is 6.
        let mut dem = raster_from(9, 13, |r, c| {
            if r == 0 || c == 0 || r == 8 || c == 12 {
                20.0
            } else {
                6.0
            }
        });
        for r in 1..8 {
            dem.set(r, 6, 8.0).unwrap(); // dividing wall at 8
        }
        dem.set(4, 3, 2.0).unwrap();
        dem.set(4, 9, 4.0).unwrap();
        let res = nested_depressions(&dem, NestedDepressionParams::default()).unwrap();
        assert_eq!(res.depressions.len(), 3, "{:?}", res.depressions);
        let a = res
            .depressions
            .iter()
            .find(|d| d.min_location == (4, 3) && d.children.is_empty())
            .unwrap();
        let b = res
            .depressions
            .iter()
            .find(|d| d.min_location == (4, 9))
            .unwrap();
        let p = res
            .depressions
            .iter()
            .find(|d| !d.children.is_empty())
            .unwrap();
        assert_eq!((a.spill_elevation, a.depth, a.area_cells), (8.0, 6.0, 35));
        assert_eq!((b.spill_elevation, b.depth, b.area_cells), (8.0, 4.0, 35));
        assert_eq!(
            (p.spill_elevation, p.depth, p.min_elevation),
            (20.0, 18.0, 2.0)
        );
        assert_eq!(p.area_cells, 7 * 11);
        assert_eq!(a.parent, Some(p.id));
        assert_eq!(b.parent, Some(p.id));
        assert_eq!(p.parent, None);
        let mut ch = p.children.clone();
        ch.sort();
        let mut want = vec![a.id, b.id];
        want.sort();
        assert_eq!(ch, want);
        // Depth raster is the fill depth (top-level spill), labels the
        // innermost depression.
        assert_eq!(res.depth.get(4, 3).unwrap(), 18.0);
        assert_eq!(res.depth.get(2, 6).unwrap(), 12.0);
        assert_eq!(res.labels.get(4, 3).unwrap(), a.id + 1);
        assert_eq!(res.labels.get(2, 6).unwrap(), p.id + 1);
        assert_eq!(p.volume, res.depth.data().iter().sum::<f64>());
    }

    #[test]
    fn test_small_dimple_does_not_split_bowl() {
        // A 0.05 m dimple on the wall of the cone (below min_depth) must not
        // truncate the bowl at the dimple's rim.
        let mut dem = raster_from(21, 21, |r, c| {
            ((r as f64 - 10.0).powi(2) + (c as f64 - 10.0).powi(2)).sqrt()
        });
        // (10,15) sits at 5; drop it to 3.95, 0.05 below its lowest
        // neighbour (10,14) = 4.
        dem.set(10, 15, 3.95).unwrap();
        let res = nested_depressions(&dem, NestedDepressionParams::default()).unwrap();
        assert_eq!(res.depressions.len(), 1, "{:?}", res.depressions);
        assert_eq!(res.depressions[0].spill_elevation, 10.0);
    }

    #[test]
    fn test_nodata_acts_as_outlet() {
        // Bowl whose rim is broken by a nodata cell: water leaves through
        // the hole, so the bowl only holds water up to the lowest cell
        // next to the hole (5).
        let mut dem = raster_from(7, 7, |r, c| {
            if r == 0 || c == 0 || r == 6 || c == 6 {
                10.0
            } else {
                3.0
            }
        });
        dem.set(3, 3, 1.0).unwrap();
        dem.set_nodata(Some(-9999.0));
        dem.set(0, 3, -9999.0).unwrap();
        for c in 2..=4 {
            dem.set(1, c, 5.0).unwrap(); // the cells that touch the hole
        }
        let res = nested_depressions(&dem, NestedDepressionParams::default()).unwrap();
        assert_eq!(res.depressions.len(), 1, "{:?}", res.depressions);
        assert_eq!(res.depressions[0].spill_elevation, 5.0);
        assert_eq!(res.depressions[0].depth, 4.0);
        assert!(res.depth.get(0, 3).unwrap().is_nan());
        assert_eq!(res.labels.get(0, 3).unwrap(), 0);
    }

    #[test]
    fn test_depth_matches_priority_flood_on_random_dems() {
        // With no filtering the depth raster must equal fill(DEM) - DEM,
        // including DEMs full of ties (integer elevations 0..4).
        let mut seed: u64 = 0x9e3779b97f4a7c15;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for trial in 0..40 {
            let modulus = if trial % 2 == 0 { 1000 } else { 5 };
            let vals: Vec<f64> = (0..15 * 17)
                .map(|_| (next() % modulus) as f64 / 7.0)
                .collect();
            let dem = raster_from(15, 17, |r, c| vals[r * 17 + c]);
            let res = nested_depressions(
                &dem,
                NestedDepressionParams {
                    min_depth: 0.0,
                    min_area: 1,
                },
            )
            .unwrap();
            let filled = crate::hydrology::priority_flood_flat(&dem).unwrap();
            let (mut n_wet, mut sum_depth) = (0usize, 0.0f64);
            for r in 0..15 {
                for c in 0..17 {
                    let want = filled.get(r, c).unwrap() - dem.get(r, c).unwrap();
                    let got = res.depth.get(r, c).unwrap();
                    assert!((got - want).abs() < 1e-9, "({r},{c}) got {got} want {want}");
                    assert_eq!(res.labels.get(r, c).unwrap() != 0, want > 0.0);
                    if want > 0.0 {
                        n_wet += 1;
                        sum_depth += want;
                    }
                }
            }
            let tops: Vec<&Depression> = res
                .depressions
                .iter()
                .filter(|d| d.parent.is_none())
                .collect();
            assert_eq!(tops.iter().map(|d| d.area_cells).sum::<usize>(), n_wet);
            let vol: f64 = tops.iter().map(|d| d.volume).sum();
            assert!(
                (vol - sum_depth).abs() < 1e-9,
                "volume {vol} vs {sum_depth}"
            );
            for d in &res.depressions {
                assert_eq!(res.depressions[d.id as usize].id, d.id);
                assert!(d.depth > 0.0 && d.area_cells >= 1);
                if let Some(p) = d.parent {
                    let p = &res.depressions[p as usize];
                    assert!(p.spill_elevation >= d.spill_elevation);
                    assert!(p.area_cells > d.area_cells);
                    assert!(p.children.contains(&d.id));
                }
            }
        }
    }
}
