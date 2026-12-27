//! The composite orchestrator: search → asset resolution → output-grid
//! determination → strip loop → sink.
//!
//! [`CompositeEngine`] owns the STAC client and download runtime and drives
//! the whole pipeline described by a [`CompositeSpec`]. Everything that is
//! *not* pure cloud/STAC work is injected as a trait so the engine stays
//! decoupled from `surtgis-algorithms` (cloud masking), from the CLI (asset
//! naming, progress reporting) and from the output medium (in-memory buffers
//! today, streaming COG tiles tomorrow):
//!
//! - [`AssetResolver`] — map a band/mask key to a STAC asset href.
//! - [`MaskApplier`] — apply a scene's cloud mask to a data raster.
//! - [`StripSink`] — receive each composited band strip.
//! - [`CompositeProgress`] — receive progress and RAM-diagnostic hooks.
//!
//! The RAM-critical structure is preserved verbatim from the CLI pipeline it
//! replaces (outer-band loop, per-scene mask cache dropped at strip end,
//! SAS-token refresh, bounded-concurrency chunked download); allocator
//! management (e.g. `mi_collect`) lives in the caller's
//! [`CompositeProgress::strip_finished`] hook, since a library must not pin
//! a global allocator.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ndarray::Array2;
use surtgis_core::{CRS, GeoTransform, Raster};

use super::budget::MemoryBudget;
use super::plan::{
    DateCandidate, DateSelection, StripPlan, StripPlanInput, pick_grid_epsg, plan_strips,
    select_dates, strip_bounds,
};
use super::reduce::composite_scene_strips;
use super::spec::{CompositeSpec, OutputGrid};
use super::tiles::{
    TileOutcome, classify_benign_tile_error, cog_cache_key, mosaic_tiles_on_grid_crs,
    overview_for_target_resolution, reproject_bbox_between_crs, retry_jitter_ms, tile_to_grid_crs,
};
use crate::blocking::{CogReaderBlocking, StacClientBlocking};
use crate::stac_models::StacItem;
use crate::{
    BBox, CloudError, CogReaderOptions, Result, StacCatalog, StacClientOptions, StacSearchParams,
    reproject,
};

/// Resolve a band/mask key to the original (unsigned) asset href in a STAC
/// item. The CLI implements this over its band-alias table; the engine then
/// signs the returned href via the STAC client.
pub trait AssetResolver: Send + Sync {
    /// Return the original href of asset `key` in `item`, or `None` if the
    /// item has no matching asset.
    fn resolve(&self, item: &StacItem, key: &str) -> Option<String>;
}

/// Apply a scene's mosaicked cloud mask to a data raster, returning the
/// masked data. Implemented by the caller over its cloud-mask strategy
/// (e.g. `surtgis_algorithms::imagery::CloudMaskStrategy`).
pub trait MaskApplier: Send + Sync {
    /// Mask `data` using `mask` (both on the same grid after mosaicking).
    fn apply(&self, data: &Raster<f64>, mask: &Raster<f64>) -> Raster<f64>;
}

/// Receive composited band strips as the engine produces them. Called once
/// per (band, strip) with the band's composited values for that strip.
pub trait StripSink {
    /// Called once, after the output grid is determined and before the first
    /// strip, so the sink can size its storage. Default: no-op.
    fn begin(&mut self, grid: &OutputGrid) -> Result<()> {
        let _ = grid;
        Ok(())
    }
    /// Accept the composited `strip` for band `band_idx`, whose top row is
    /// `strip_row_start` on the output grid.
    fn accept(&mut self, band_idx: usize, strip_row_start: usize, strip: Array2<f64>)
    -> Result<()>;

    /// Whether the full output is held in RAM (`n_bands × rows × cols × 8`)
    /// for the sink's lifetime, or streamed to disk strip by strip.
    ///
    /// Governs whether strip planning must reserve budget for the output
    /// buffers: a streaming sink holds nothing, so subtracting the output
    /// size (tens of GB for a large grid) would drive strips to the 8-row
    /// floor and produce a needless storm of tiny HTTP reads. Default `true`
    /// (the conservative in-RAM assumption).
    fn holds_output_in_ram(&self) -> bool {
        true
    }
}

/// Progress and RAM-diagnostic callbacks. Every method has a no-op default,
/// so a headless caller can pass [`NoProgress`].
#[allow(unused_variables)]
pub trait CompositeProgress {
    /// STAC search finished: total items, distinct dates, dates selected.
    fn search_done(&mut self, items: usize, dates_total: usize, dates_used: usize) {}
    /// Scenes resolved (all requested bands present).
    fn scenes_resolved(&mut self, n_scenes: usize, n_bands: usize) {}
    /// Output grid determined.
    fn grid_ready(&mut self, grid: &OutputGrid, n_scenes: usize) {}
    /// Strip-sizing plan computed.
    fn plan_ready(&mut self, plan: &StripPlan, budget_gb: f64) {}
    /// A strip started (0-based `idx` of `num`).
    fn strip_started(&mut self, idx: usize, num: usize, row_start: usize, row_end: usize) {}
    /// A strip finished, after its mask cache was dropped. The caller may
    /// reclaim allocator pages here (e.g. `mi_collect`).
    fn strip_finished(&mut self, idx: usize, num: usize) {}
    /// The scene dates were chosen: the effective `method` (it may differ
    /// from the requested one — see `note`), the chosen dates in rank order
    /// with their cloud measures, and how many dates competed.
    fn dates_selected(
        &mut self,
        method: DateSelection,
        chosen: &[DateCandidate],
        candidates: usize,
        note: Option<&str>,
    ) {
    }
    /// A strip is complete: tiles asked/read/failed, scenes that contributed
    /// and valid cells per band. Called for **every** strip (the
    /// `band_contribution` hook it replaces only fired for the first one,
    /// which is how four empty strips went unnoticed).
    fn strip_stats(&mut self, stats: &StripStats) {}
    /// A RAM-diagnostic checkpoint with a preformatted label.
    fn ram_checkpoint(&mut self, label: &str) {}
    /// A tile download failed after retries.
    fn tile_failed(&mut self, msg: &str) {}
    /// Radiometric harmonisation decided: `offset_tiles` of `total_tiles`
    /// get `offset_dn` added (Sentinel-2 L2A, baseline ≥ 04.00, offset not
    /// applied by the catalog); `enabled` is false when the caller turned
    /// it off.
    fn harmonize_summary(
        &mut self,
        offset_tiles: usize,
        total_tiles: usize,
        offset_dn: f64,
        enabled: bool,
    ) {
    }
}

/// A [`CompositeProgress`] that does nothing.
pub struct NoProgress;
impl CompositeProgress for NoProgress {}

/// What happened in one strip of the output grid.
#[derive(Debug, Clone, PartialEq)]
pub struct StripStats {
    /// 0-based strip index.
    pub index: usize,
    /// Number of strips.
    pub of: usize,
    /// First output row (inclusive).
    pub row_start: usize,
    /// One past the last output row.
    pub row_end: usize,
    /// Cells in the strip (`rows × cols`), per band.
    pub cells: usize,
    /// Scenes (dates) being composited.
    pub scenes: usize,
    /// Per band: scenes that contributed at least one valid cell.
    pub scenes_contributing: Vec<usize>,
    /// Per band: valid (finite) cells of the composited strip, gap fill
    /// included.
    pub valid_cells: Vec<usize>,
    /// Tile reads requested (mask and data assets, all scenes and bands).
    pub tiles_requested: usize,
    /// Tile reads that returned data.
    pub tiles_read: usize,
    /// Tile reads that fell outside the strip or hit a 404 (benign).
    pub tiles_outside: usize,
    /// Tile reads that failed after retries, plus tiles that could not be
    /// brought onto the output grid.
    pub tiles_failed: usize,
    /// The same tile counts and valid cells broken down by scene (date), in
    /// the order the scenes are composited.
    pub per_scene: Vec<SceneStripStats>,
}

/// What one scene (date) did in one strip: the tiles it asked for and what
/// came of them, and the valid cells it brought per band after the cloud
/// mask and the resampling onto the grid — before compositing, so the cells
/// of two dates overlap.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneStripStats {
    /// Acquisition date, `YYYY-MM-DD`.
    pub date: String,
    /// Tile reads requested (mask and data assets, all bands).
    pub tiles_requested: usize,
    /// Tile reads that returned data.
    pub tiles_read: usize,
    /// Tile reads that fell outside the strip or hit a 404 (benign).
    pub tiles_outside: usize,
    /// Tile reads that failed after retries, plus tiles that could not be
    /// brought onto the output grid.
    pub tiles_failed: usize,
    /// Per band: valid (finite) cells this scene contributed to the strip.
    pub valid_cells: Vec<usize>,
}

impl StripStats {
    /// Valid fraction (0–1) of the strip over all bands.
    pub fn valid_fraction(&self) -> f64 {
        let total = self.cells * self.valid_cells.len();
        if total == 0 {
            return 0.0;
        }
        self.valid_cells.iter().sum::<usize>() as f64 / total as f64
    }

    /// `true` when some band has no valid cell at all in this strip.
    pub fn is_empty(&self) -> bool {
        self.cells > 0 && self.valid_cells.contains(&0)
    }
}

#[derive(Default, Clone, Copy)]
struct TileTally {
    requested: usize,
    read: usize,
    outside: usize,
    failed: usize,
}

impl TileTally {
    fn count<T>(&mut self, outcome: &TileOutcome<T>) {
        self.requested += 1;
        match outcome {
            TileOutcome::Data(_) => self.read += 1,
            TileOutcome::OutsideOrMissing => self.outside += 1,
            TileOutcome::Failed(_) => self.failed += 1,
        }
    }
}

/// Summary returned by [`CompositeEngine::run`].
#[derive(Debug, Clone)]
pub struct CompositeReport {
    /// Number of scene dates composited.
    pub scenes_used: usize,
    /// Total tiles across all scenes.
    pub total_tiles: usize,
    /// Tiles that failed after retries (real gaps, not benign misses).
    pub failed_tiles: usize,
    /// Distinct scene dates touched by a failure.
    pub failed_dates: usize,
    /// Last failure message, if any.
    pub last_error: Option<String>,
    /// The output grid the composite was written onto.
    pub grid: OutputGrid,
    /// The dates composited, in rank order, with their cloud measures.
    pub dates: Vec<DateCandidate>,
    /// The date-selection rule that was actually applied.
    pub date_selection: DateSelection,
    /// Per-strip statistics, in strip order.
    pub strips: Vec<StripStats>,
    /// Tile reads served from a COG overview (reduced resolution).
    pub overview_reads: usize,
    /// Tile reads served from the full-resolution level.
    pub full_res_reads: usize,
}

impl CompositeReport {
    /// Valid fraction (0–1) of the whole output, over all bands.
    pub fn valid_fraction(&self) -> f64 {
        let total: usize = self
            .strips
            .iter()
            .map(|s| s.cells * s.valid_cells.len())
            .sum();
        if total == 0 {
            return 0.0;
        }
        let valid: usize = self
            .strips
            .iter()
            .map(|s| s.valid_cells.iter().sum::<usize>())
            .sum();
        valid as f64 / total as f64
    }

    /// Valid fraction (0–1) of band `band_idx`.
    pub fn band_valid_fraction(&self, band_idx: usize) -> f64 {
        let total: usize = self.strips.iter().map(|s| s.cells).sum();
        if total == 0 {
            return 0.0;
        }
        let valid: usize = self
            .strips
            .iter()
            .filter_map(|s| s.valid_cells.get(band_idx))
            .sum();
        valid as f64 / total as f64
    }

    /// Strips in which some band came out without a single valid cell.
    pub fn empty_strips(&self) -> Vec<&StripStats> {
        self.strips.iter().filter(|s| s.is_empty()).collect()
    }
}

/// How long a SAS token is trusted before proactive re-signing.
const TOKEN_REFRESH_THRESHOLD: Duration = Duration::from_secs(30 * 60);
/// Strip-bbox padding (grid CRS units) for tile overlap.
const STRIP_PAD: f64 = 100.0;
/// Long side, in cells, of the coarse grid the local cloud measure is taken
/// on. 192 cells over a 44 km bbox is ~230 m: an 8× overview of the 20 m SCL.
const SCORE_GRID_PX: usize = 192;
/// The local measure is taken on at most `max(LOCAL_POOL_FACTOR ×
/// max_scenes, LOCAL_POOL_MIN)` dates (the best by metadata), so a
/// year-long search does not read thousands of masks.
const LOCAL_POOL_FACTOR: usize = 4;
const LOCAL_POOL_MIN: usize = 24;
/// Decode budget of the mask reads of the local cloud measure.
const SCORE_DECODE_BYTES: usize = 256 * 1024 * 1024;

/// Per-tile resolved+signed asset references for one STAC item.
struct TileRef {
    /// `(signed_href, original_href)` per band, in `spec.band_keys` order.
    band_hrefs: Vec<(String, String)>,
    mask_href: String,
    original_mask_href: String,
    epsg: Option<u32>,
    signed_at: Instant,
    /// Added to every valid DN of this tile's data bands before compositing
    /// (see [`s2_boa_offset_dn`]); 0 when nothing is to be applied.
    dn_offset: f64,
}

/// One scene date with its resolved tiles.
struct Scene {
    date: String,
    tiles: Vec<TileRef>,
    epsg: Option<u32>,
}

/// Drives a [`CompositeSpec`] to completion.
pub struct CompositeEngine {
    spec: CompositeSpec,
    client: StacClientBlocking,
    runtime: tokio::runtime::Runtime,
    harmonize: bool,
    overview_reads: Arc<AtomicUsize>,
    full_res_reads: Arc<AtomicUsize>,
}

/// Sentinel-2 L2A radiometric offset, in DN, that puts a tile on the
/// pre-04.00 scale (`reflectance = DN / 10000`).
///
/// Since processing baseline 04.00 (2022-01-25) ESA ships L2A with
/// `BOA_ADD_OFFSET = -1000`: `reflectance = (DN + offset) / 10000`. Catalogs
/// differ in what their COGs hold: Planetary Computer serves the DN as
/// produced (offset **not** applied) and exposes `s2:processing_baseline`;
/// Earth Search applies it when building its COGs and says so with
/// `earthsearch:boa_offset_applied: true`. Without this correction every
/// scene from 2022 on sits 1000 DN too high — ocean at ~1100 instead of
/// ~100, and every normalised index or reflectance-scaled constant biased.
///
/// Returns `-1000.0` for a Sentinel-2 L2A item with baseline ≥ 04.00 whose
/// offset is not already applied, `0.0` otherwise (older baselines, other
/// collections, unknown baseline — nothing is guessed).
pub fn s2_boa_offset_dn(item: &StacItem, collection: &str) -> f64 {
    let coll = item
        .collection
        .as_deref()
        .unwrap_or(collection)
        .to_ascii_lowercase();
    if !(coll.contains("sentinel-2") || coll.contains("sentinel2")) || !coll.contains("l2a") {
        return 0.0;
    }
    let extra = &item.properties.extra;
    if extra
        .get("earthsearch:boa_offset_applied")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return 0.0;
    }
    let baseline = extra
        .get("s2:processing_baseline")
        .and_then(|v| v.as_str())
        .and_then(|b| b.trim().parse::<f64>().ok());
    match baseline {
        Some(pb) if pb >= 4.0 => -1000.0,
        _ => 0.0,
    }
}

/// Add `offset` to every finite cell (nodata is already NaN here).
fn apply_dn_offset(mut r: Raster<f64>, offset: f64) -> Raster<f64> {
    if offset != 0.0 {
        r.data_mut()
            .mapv_inplace(|v| if v.is_finite() { v + offset } else { v });
    }
    r
}

impl CompositeEngine {
    /// Build an engine for `spec`: opens the STAC client for the catalog and
    /// creates the shared 8-worker download runtime.
    pub fn new(spec: CompositeSpec) -> Result<Self> {
        let cat = StacCatalog::from_str_or_url(&spec.catalog);
        let search_limit =
            super::plan::estimate_search_limit(&spec.bbox_wgs84, spec.max_scenes).limit as usize;
        let client_opts = StacClientOptions {
            max_items: search_limit,
            ..StacClientOptions::default()
        };
        let client = StacClientBlocking::new(cat, client_opts)?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(8)
            .enable_all()
            .build()
            .map_err(|e| CloudError::Composite(format!("failed to build download runtime: {e}")))?;
        Ok(Self {
            spec,
            client,
            runtime,
            harmonize: true,
            overview_reads: Arc::new(AtomicUsize::new(0)),
            full_res_reads: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Whether Sentinel-2 L2A tiles get the BOA offset of their processing
    /// baseline applied before compositing (see [`s2_boa_offset_dn`]).
    /// Default `true`; `false` reproduces the pre-1.5.2 raw-DN behaviour.
    pub fn set_harmonize(&mut self, on: bool) {
        self.harmonize = on;
    }

    /// Run the composite, streaming each band strip to `sink`.
    ///
    /// On success the sink has received every `(band, strip)`; on an abort
    /// (tile-failure threshold exceeded) an [`CloudError::Composite`] is
    /// returned and the caller should discard any partial sink state.
    pub fn run(
        &mut self,
        resolver: &dyn AssetResolver,
        mask: &dyn MaskApplier,
        sink: &mut dyn StripSink,
        progress: &mut dyn CompositeProgress,
    ) -> Result<CompositeReport> {
        let grouped = self.search_items()?;
        let n_items: usize = grouped.values().map(|v| v.len()).sum();
        let (chosen, method) = self.choose_dates(&grouped, resolver, mask, progress)?;
        progress.search_done(n_items, grouped.len(), chosen.len());
        let dates: Vec<String> = chosen.iter().map(|c| c.date.clone()).collect();
        let mut scenes = self.resolve_scenes(&dates, &grouped, resolver, progress)?;
        let grid = self.determine_grid(&scenes)?;
        progress.grid_ready(&grid, scenes.len());
        sink.begin(&grid)?;

        // Only the composite's own reads count (not the date-ranking ones).
        self.overview_reads.store(0, Ordering::Relaxed);
        self.full_res_reads.store(0, Ordering::Relaxed);
        let mut report = self.run_strips(&mut scenes, &grid, mask, sink, progress)?;
        report.dates = chosen;
        report.date_selection = method;
        Ok(report)
    }

    /// STAC search; returns the items grouped by acquisition date.
    fn search_items(&self) -> Result<BTreeMap<String, Vec<StacItem>>> {
        let cat = StacCatalog::from_str_or_url(&self.spec.catalog);
        let bb = &self.spec.bbox_wgs84;
        let est = super::plan::estimate_search_limit(bb, self.spec.max_scenes);
        let params = StacSearchParams::new()
            .bbox(bb.min_x, bb.min_y, bb.max_x, bb.max_y)
            .datetime(&self.spec.datetime)
            .collections(&[&self.spec.collection])
            .limit(est.limit.min(cat.max_page_size()));
        let items = self.client.search_all(&params)?;
        if items.is_empty() {
            return Err(CloudError::Composite(
                "no items found matching the search criteria".into(),
            ));
        }
        Ok(group_items_by_date(items))
    }

    /// Choose the scene dates under `spec.date_selection` / `spec.max_cloud`.
    /// Returns the chosen dates (rank order) and the rule actually applied,
    /// which differs from the requested one when the collection lacks what
    /// that rule needs (no `eo:cloud_cover`, no mask asset).
    fn choose_dates(
        &self,
        grouped: &BTreeMap<String, Vec<StacItem>>,
        resolver: &dyn AssetResolver,
        mask: &dyn MaskApplier,
        progress: &mut dyn CompositeProgress,
    ) -> Result<(Vec<DateCandidate>, DateSelection)> {
        let mut cands = date_candidates(grouped);
        let n_candidates = cands.len();
        let has_cloud = cands.iter().any(|c| c.cloud_cover.is_some());
        let mut method = self.spec.date_selection;
        let mut note: Option<String> = None;

        if method == DateSelection::LocalClear {
            if self.spec.mask_key.is_none() {
                method = DateSelection::CloudCover;
                note = Some("no cloud-mask asset for this collection: ranking by eo:cloud_cover instead of the local measure".into());
            } else {
                // Bound the cost: measure only the best dates by metadata.
                let pool = (LOCAL_POOL_FACTOR * self.spec.max_scenes).max(LOCAL_POOL_MIN);
                let pre = if has_cloud {
                    DateSelection::CloudCover
                } else {
                    DateSelection::Tiles
                };
                if cands.len() > pool {
                    note = Some(format!(
                        "local cloud measure taken on the {pool} best of {n_candidates} dates by {}",
                        if has_cloud {
                            "eo:cloud_cover"
                        } else {
                            "tile count"
                        }
                    ));
                }
                cands = select_dates(cands, pre, pool, None);
                let fractions =
                    self.local_clear_fractions(&cands, grouped, resolver, mask, progress);
                for c in &mut cands {
                    c.clear_fraction = fractions.get(&c.date).copied();
                }
            }
        }
        if method == DateSelection::CloudCover && !has_cloud {
            method = DateSelection::Tiles;
            note =
                Some("items carry no eo:cloud_cover: ranking dates by tile count instead".into());
        }

        let clearest = cands
            .iter()
            .filter_map(|c| c.cloud_percent(method).map(|p| (p, c.date.clone())))
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let chosen = select_dates(cands, method, self.spec.max_scenes, self.spec.max_cloud);
        if chosen.is_empty() {
            let limit = self.spec.max_cloud.unwrap_or(100.0);
            return Err(CloudError::Composite(match clearest {
                Some((p, d)) => format!(
                    "no date passes max_cloud = {limit:.0} %: the clearest of {n_candidates} dates is {d} with {p:.0} %"
                ),
                None => "no date left after date selection".to_string(),
            }));
        }
        progress.dates_selected(method, &chosen, n_candidates, note.as_deref());
        Ok((chosen, method))
    }

    /// Measure, for each candidate date, the fraction of the bbox the cloud
    /// mask would leave valid.
    ///
    /// The mask asset of every item of the date is read at a coarse overview
    /// (the scoring grid is at most [`SCORE_GRID_PX`] cells on its long
    /// side), brought onto one CRS, and passed through the **same**
    /// [`MaskApplier`] the composite uses, so the number is exactly "share
    /// of the bbox this date can contribute" — nodata outside the swath
    /// counts against it just like cloud and shadow. Dates whose masks could
    /// not be read are absent from the result.
    fn local_clear_fractions(
        &self,
        cands: &[DateCandidate],
        grouped: &BTreeMap<String, Vec<StacItem>>,
        resolver: &dyn AssetResolver,
        mask: &dyn MaskApplier,
        progress: &mut dyn CompositeProgress,
    ) -> BTreeMap<String, f64> {
        let mut out = BTreeMap::new();
        let Some(mask_key) = self.spec.mask_key.as_deref() else {
            return out;
        };
        let collection = &self.spec.collection;
        let epsgs: Vec<u32> = cands
            .iter()
            .filter_map(|c| grouped.get(&c.date))
            .flatten()
            .filter_map(|i| i.epsg())
            .collect();
        let grid_epsg = pick_grid_epsg(&epsgs, &self.spec.bbox_wgs84);
        let bb = match grid_epsg {
            Some(e) if !reproject::is_wgs84(e) => {
                reproject::reproject_bbox_to_cog(&self.spec.bbox_wgs84, e)
            }
            _ => self.spec.bbox_wgs84,
        };
        let (w, h) = (bb.max_x - bb.min_x, bb.max_y - bb.min_y);
        if !(w > 0.0 && h > 0.0) {
            return out;
        }
        let px = w.max(h) / SCORE_GRID_PX as f64;
        let cols = ((w / px).ceil() as usize).max(1);
        let rows = ((h / px).ceil() as usize).max(1);

        let mut tasks: Vec<(String, BBox)> = Vec::new();
        let mut task_meta: Vec<(usize, Option<u32>)> = Vec::new();
        for (di, cand) in cands.iter().enumerate() {
            for item in grouped.get(&cand.date).into_iter().flatten() {
                let Some(orig) = resolver.resolve(item, mask_key) else {
                    continue;
                };
                let Ok(signed) = self
                    .client
                    .sign_asset_href(&orig, item.collection.as_deref().unwrap_or(collection))
                else {
                    continue;
                };
                tasks.push((signed, tile_task_bbox(item.epsg(), grid_epsg, &bb)));
                task_meta.push((di, item.epsg()));
            }
        }
        let budget = MemoryBudget::new(SCORE_DECODE_BYTES);
        let nominal =
            super::plan::nominal_tile_bytes(&StacCatalog::from_str_or_url(&self.spec.catalog));
        let outcomes = self.download_tiles(&tasks, &budget, nominal, false, px, progress);

        let mut clear: Vec<Option<Vec<bool>>> = vec![None; cands.len()];
        for (outcome, (di, tile_epsg)) in outcomes.into_iter().zip(task_meta) {
            let TileOutcome::Data(raw) = outcome else {
                continue;
            };
            let Ok(m) = tile_to_grid_crs(raw, tile_epsg, grid_epsg, true) else {
                continue;
            };
            let (mr, mc) = m.shape();
            let mut ones = Raster::<f64>::filled(mr, mc, 1.0);
            ones.set_transform(*m.transform());
            ones.set_crs(m.crs().cloned());
            let kept = mask.apply(&ones, &m);
            let gt = *kept.transform();
            let (kr, kc) = kept.shape();
            let cells = clear[di].get_or_insert_with(|| vec![false; rows * cols]);
            for r in 0..rows {
                let y = bb.max_y - (r as f64 + 0.5) * px;
                let src_r = ((y - gt.origin_y) / gt.pixel_height).floor();
                if src_r < 0.0 || src_r as usize >= kr {
                    continue;
                }
                for c in 0..cols {
                    let x = bb.min_x + (c as f64 + 0.5) * px;
                    let src_c = ((x - gt.origin_x) / gt.pixel_width).floor();
                    if src_c < 0.0 || src_c as usize >= kc {
                        continue;
                    }
                    if kept.data()[[src_r as usize, src_c as usize]].is_finite() {
                        cells[r * cols + c] = true;
                    }
                }
            }
        }
        for (cand, cells) in cands.iter().zip(clear) {
            if let Some(cells) = cells {
                let n = cells.iter().filter(|v| **v).count();
                out.insert(cand.date.clone(), n as f64 / cells.len() as f64);
            }
        }
        out
    }

    /// Resolve every requested band + the mask asset for each item of each
    /// selected date, signing hrefs. Items missing any band are skipped.
    fn resolve_scenes(
        &self,
        dates: &[String],
        grouped: &BTreeMap<String, Vec<StacItem>>,
        resolver: &dyn AssetResolver,
        progress: &mut dyn CompositeProgress,
    ) -> Result<Vec<Scene>> {
        let collection = &self.spec.collection;
        let search_url = self.client.catalog().search_url();
        let catalog_root = search_url
            .strip_suffix("/search")
            .unwrap_or(&search_url)
            .to_string();
        let mut scenes: Vec<Scene> = Vec::new();

        for date in dates {
            let Some(items) = grouped.get(date) else {
                continue;
            };
            let mut tiles = Vec::new();
            let mut scene_epsg = None;

            for item in items {
                let tile_epsg = item.epsg();

                let mut band_hrefs: Vec<(String, String)> = Vec::with_capacity(self.spec.n_bands());
                let mut all_ok = true;
                for band_key in &self.spec.band_keys {
                    match resolver.resolve(item, band_key) {
                        Some(original) => match self.client.sign_asset_href(
                            &original,
                            item.collection.as_deref().unwrap_or(collection),
                        ) {
                            Ok(signed) => band_hrefs.push((signed, original)),
                            Err(_) => {
                                all_ok = false;
                                break;
                            }
                        },
                        None => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if !all_ok {
                    continue; // spatial consistency: need every band
                }

                let (mask_href, original_mask_href) = self
                    .spec
                    .mask_key
                    .as_deref()
                    .and_then(|mk| {
                        resolver.resolve(item, mk).and_then(|orig| {
                            self.client
                                .sign_asset_href(
                                    &orig,
                                    item.collection.as_deref().unwrap_or(collection),
                                )
                                .ok()
                                .map(|signed| (signed, orig))
                        })
                    })
                    .unwrap_or_default();

                if scene_epsg.is_none() {
                    scene_epsg = tile_epsg;
                }
                let dn_offset = if self.harmonize {
                    s2_boa_offset_dn(item, collection)
                } else {
                    0.0
                };
                // Provenance: which STAC item (never the signed URL) this
                // output reads, and when — so a record can later be checked
                // against a provider's list of bad items.
                let mut assets = self.spec.band_keys.clone();
                if !original_mask_href.is_empty()
                    && let Some(mk) = &self.spec.mask_key
                {
                    assets.push(mk.clone());
                }
                let mut rec = surtgis_core::provenance::StacItemRecord::new(
                    catalog_root.as_str(),
                    item.collection.as_deref().unwrap_or(collection),
                    item.id.as_str(),
                )
                .with_assets(assets);
                if let Some(dt) = &item.properties.datetime {
                    rec = rec.with_datetime(dt.clone());
                }
                surtgis_core::provenance::observe_stac_item(rec);
                tiles.push(TileRef {
                    band_hrefs,
                    mask_href,
                    original_mask_href,
                    epsg: tile_epsg,
                    signed_at: Instant::now(),
                    dn_offset,
                });
            }

            if !tiles.is_empty() {
                scenes.push(Scene {
                    date: date.clone(),
                    tiles,
                    epsg: scene_epsg,
                });
            }
        }

        if scenes.is_empty() {
            return Err(CloudError::Composite(
                "no valid scenes found (all bands must be present in each item)".into(),
            ));
        }
        progress.scenes_resolved(scenes.len(), self.spec.n_bands());
        let (n_tiles, n_offset) = scenes
            .iter()
            .flat_map(|s| s.tiles.iter())
            .fold((0usize, 0usize), |(n, k), t| {
                (n + 1, k + usize::from(t.dn_offset != 0.0))
            });
        progress.harmonize_summary(n_offset, n_tiles, -1000.0, self.harmonize);
        Ok(scenes)
    }

    /// Use the aligned grid if given, else derive the output grid from the
    /// AOI, the CRS chosen by [`pick_grid_epsg`] over the selected tiles, and
    /// either `spec.resolution` or the native pixel size of a tile in that
    /// CRS.
    fn determine_grid(&self, scenes: &[Scene]) -> Result<OutputGrid> {
        if let Some(grid) = &self.spec.align_grid {
            return Ok(grid.clone());
        }
        let epsgs: Vec<u32> = scenes
            .iter()
            .flat_map(|s| s.tiles.iter())
            .filter_map(|t| t.epsg)
            .collect();
        let grid_epsg = pick_grid_epsg(&epsgs, &self.spec.bbox_wgs84).or(scenes[0].epsg);
        // Probe a tile that lives in the grid CRS for the native pixel size.
        let probe_tile = scenes
            .iter()
            .flat_map(|s| s.tiles.iter())
            .find(|t| t.epsg == grid_epsg)
            .unwrap_or(&scenes[0].tiles[0]);
        let probe =
            CogReaderBlocking::open(&probe_tile.band_hrefs[0].0, CogReaderOptions::default())?;
        let meta = probe.metadata();

        let bb = &self.spec.bbox_wgs84;
        let cog_bb = match grid_epsg {
            Some(epsg) if !reproject::is_wgs84(epsg) => reproject::reproject_bbox_to_cog(bb, epsg),
            _ => *bb,
        };
        let (pw, ph) = match self.spec.resolution {
            Some(res) => {
                if !(res.is_finite() && res > 0.0) {
                    return Err(CloudError::Composite(format!(
                        "resolution must be a positive number, got {res}"
                    )));
                }
                if grid_epsg.is_none_or(reproject::is_wgs84) {
                    return Err(CloudError::Composite(
                        "resolution is given in metres and needs a projected output grid; \
                         this collection is served in geographic coordinates"
                            .into(),
                    ));
                }
                (res, res)
            }
            None => (
                meta.geo_transform.pixel_width.abs(),
                meta.geo_transform.pixel_height.abs(),
            ),
        };
        let cols = (((cog_bb.max_x - cog_bb.min_x) / pw).round() as usize).max(1);
        let rows = (((cog_bb.max_y - cog_bb.min_y) / ph).round() as usize).max(1);
        Ok(OutputGrid {
            cols,
            rows,
            transform: GeoTransform::new(cog_bb.min_x, cog_bb.max_y, pw, -ph),
            crs: grid_epsg.map(CRS::from_epsg),
            bbox: cog_bb,
        })
    }

    /// The strip loop: per strip, precompute per-scene masks (Phase A), then
    /// per band-chunk download → mask → resample → composite → sink (Phase B).
    fn run_strips(
        &self,
        scenes: &mut [Scene],
        grid: &OutputGrid,
        mask: &dyn MaskApplier,
        sink: &mut dyn StripSink,
        progress: &mut dyn CompositeProgress,
    ) -> Result<CompositeReport> {
        let spec = &self.spec;
        let n_bands = spec.n_bands();
        let n_scenes = scenes.len();
        let out_cols = grid.cols;
        let out_rows = grid.rows;
        let out_epsg = grid.epsg();
        let out_pixel_size = grid.pixel_size();

        let plan = plan_strips(&StripPlanInput {
            catalog: StacCatalog::from_str_or_url(&spec.catalog),
            n_bands,
            n_scenes,
            out_rows,
            out_cols,
            band_chunk_size: spec.band_chunk_size,
            strip_rows_cfg: spec.strip_rows,
            budget_gb: spec.budget_gb,
            output_in_ram: sink.holds_output_in_ram(),
        });
        progress.plan_ready(&plan, spec.budget_gb);
        let (strip_rows, num_strips, k) = (plan.strip_rows, plan.num_strips, plan.band_chunk);
        // Bound concurrent tile decode by bytes, not a fixed count: each tile
        // acquires `tile_bytes` before decoding, so the number decoding at
        // once emerges from the budget (RAM can't overshoot regardless of any
        // size estimate) and the fixed-count chunk convoy is gone.
        let decode_budget = MemoryBudget::new(plan.decode_budget_bytes);
        let tile_bytes = plan.tile_bytes;

        let mut failed_tiles = 0usize;
        let mut failed_dates: HashSet<String> = HashSet::new();
        let mut last_error: Option<String> = None;
        let mut cumulative_tiles = 0usize;
        let mut strips: Vec<StripStats> = Vec::with_capacity(num_strips);

        for strip_idx in 0..num_strips {
            let bounds = strip_bounds(
                strip_idx,
                strip_rows,
                out_rows,
                &grid.transform,
                &grid.bbox,
                STRIP_PAD,
            );
            let actual_rows = bounds.rows;
            let tile_bb = bounds.padded_bbox;
            progress.strip_started(strip_idx, num_strips, bounds.row_start, bounds.row_end);
            let strip_ref = bounds.reference_raster(&grid.transform, out_cols);
            let mut tally = TileTally::default();
            let mut strip_valid = vec![0usize; n_bands];
            let mut strip_contrib = vec![0usize; n_bands];
            let mut scene_tally = vec![TileTally::default(); n_scenes];
            let mut scene_valid = vec![vec![0usize; n_bands]; n_scenes];

            // --- Phase A: mosaicked cloud masks, one per scene ---
            let mut scene_masks: Vec<Option<Raster<f64>>> = Vec::with_capacity(n_scenes);
            let mut phase_a_tiles = 0usize;
            for (si, scene) in scenes.iter_mut().enumerate() {
                self.refresh_tokens_if_stale(scene);
                let (mask_tasks, mask_epsg): (Vec<(String, BBox)>, Vec<Option<u32>>) = scene
                    .tiles
                    .iter()
                    .filter(|t| !t.mask_href.is_empty())
                    .map(|t| {
                        (
                            (
                                t.mask_href.clone(),
                                tile_task_bbox(t.epsg, out_epsg, &tile_bb),
                            ),
                            t.epsg,
                        )
                    })
                    .unzip();
                let outcomes = self.download_tiles(
                    &mask_tasks,
                    &decode_budget,
                    tile_bytes,
                    /* zero_to_nan */ false,
                    out_pixel_size,
                    progress,
                );
                phase_a_tiles += mask_tasks.len();
                cumulative_tiles += mask_tasks.len();
                let mut mask_tiles = Vec::with_capacity(outcomes.len());
                for (outcome, epsg) in outcomes.into_iter().zip(mask_epsg) {
                    tally.count(&outcome);
                    scene_tally[si].count(&outcome);
                    match outcome {
                        TileOutcome::Data(r) => mask_tiles.push((r, epsg)),
                        TileOutcome::Failed(msg) => {
                            failed_tiles += 1;
                            failed_dates.insert(scene.date.clone());
                            last_error = Some(msg);
                        }
                        TileOutcome::OutsideOrMissing => {}
                    }
                }
                // Masks are categorical: nearest neighbour across zones.
                let (mask_mosaic, problems) =
                    mosaic_tiles_on_grid_crs(mask_tiles, out_epsg, /* categorical */ true);
                for msg in problems {
                    progress.tile_failed(&msg);
                    failed_tiles += 1;
                    tally.failed += 1;
                    scene_tally[si].failed += 1;
                    failed_dates.insert(scene.date.clone());
                    last_error = Some(msg);
                }
                scene_masks.push(mask_mosaic);
            }
            progress.ram_checkpoint(&format!(
                "strip {}/{} phase A masks loaded (phase_a_tiles={}, cumulative={})",
                strip_idx + 1,
                num_strips,
                phase_a_tiles,
                cumulative_tiles
            ));

            // --- Phase B: outer band-chunk loop ---
            let mut chunk_start = 0usize;
            while chunk_start < n_bands {
                let chunk_end = (chunk_start + k).min(n_bands);
                let chunk_bands: Vec<usize> = (chunk_start..chunk_end).collect();
                let chunk_k = chunk_bands.len();
                let mut chunk_scene_strips: Vec<Vec<Array2<f64>>> =
                    (0..chunk_k).map(|_| Vec::with_capacity(n_scenes)).collect();

                for (si, scene) in scenes.iter_mut().enumerate() {
                    self.refresh_tokens_if_stale(scene);
                    let mut all_tasks: Vec<(String, BBox)> = Vec::new();
                    let mut task_band_local: Vec<usize> = Vec::new();
                    let mut task_offset: Vec<f64> = Vec::new();
                    let mut task_epsg: Vec<Option<u32>> = Vec::new();
                    for (bi_local, &bi) in chunk_bands.iter().enumerate() {
                        for tile in &scene.tiles {
                            let Some((signed, _)) = tile.band_hrefs.get(bi) else {
                                continue;
                            };
                            if signed.is_empty() {
                                continue;
                            }
                            all_tasks.push((
                                signed.clone(),
                                tile_task_bbox(tile.epsg, out_epsg, &tile_bb),
                            ));
                            task_band_local.push(bi_local);
                            task_offset.push(tile.dn_offset);
                            task_epsg.push(tile.epsg);
                        }
                    }

                    let all_rasters = self.download_tiles(
                        &all_tasks,
                        &decode_budget,
                        tile_bytes,
                        /* zero_to_nan */ true,
                        out_pixel_size,
                        progress,
                    );
                    cumulative_tiles += all_tasks.len();

                    let mut per_band: Vec<Vec<(Raster<f64>, Option<u32>)>> =
                        (0..chunk_k).map(|_| Vec::new()).collect();
                    for (((outcome, &bi_local), &off), &epsg) in all_rasters
                        .into_iter()
                        .zip(task_band_local.iter())
                        .zip(task_offset.iter())
                        .zip(task_epsg.iter())
                    {
                        tally.count(&outcome);
                        scene_tally[si].count(&outcome);
                        match outcome {
                            TileOutcome::Data(r) => {
                                per_band[bi_local].push((apply_dn_offset(r, off), epsg))
                            }
                            TileOutcome::Failed(msg) => {
                                failed_tiles += 1;
                                failed_dates.insert(scene.date.clone());
                                last_error = Some(msg);
                            }
                            TileOutcome::OutsideOrMissing => {}
                        }
                    }

                    for (bi_local, data_tiles) in per_band.into_iter().enumerate() {
                        if data_tiles.is_empty() {
                            continue;
                        }
                        // Bring every tile onto the output grid's CRS before
                        // mosaicking: `resample_to_grid` below only compares
                        // coordinates, so a mosaic left in a neighbouring
                        // UTM zone would land beside the grid and the strip
                        // would come out empty.
                        let (data_mosaic, problems) = mosaic_tiles_on_grid_crs(
                            data_tiles, out_epsg, /* categorical */ false,
                        );
                        for msg in problems {
                            progress.tile_failed(&msg);
                            failed_tiles += 1;
                            tally.failed += 1;
                            scene_tally[si].failed += 1;
                            failed_dates.insert(scene.date.clone());
                            last_error = Some(msg);
                        }
                        let Some(data_m) = data_mosaic else {
                            continue;
                        };
                        let clean = match &scene_masks[si] {
                            Some(m) => mask.apply(&data_m, m),
                            None => data_m,
                        };
                        let resampled = surtgis_core::resample_to_grid(
                            &clean,
                            &strip_ref,
                            surtgis_core::ResampleMethod::Bilinear,
                        )
                        .unwrap_or(clean);
                        let valid = resampled.data().iter().filter(|v| v.is_finite()).count();
                        scene_valid[si][chunk_bands[bi_local]] = valid;
                        if valid > 0 {
                            chunk_scene_strips[bi_local].push(resampled.data().to_owned());
                        }
                    }
                }

                for (bi_local, &bi) in chunk_bands.iter().enumerate() {
                    let scene_strips = std::mem::take(&mut chunk_scene_strips[bi_local]);
                    strip_contrib[bi] = scene_strips.len();
                    let strip_out = composite_scene_strips(&scene_strips, actual_rows, out_cols);
                    strip_valid[bi] = strip_out.iter().filter(|v| v.is_finite()).count();
                    sink.accept(bi, bounds.row_start, strip_out)?;
                }

                progress.ram_checkpoint(&format!(
                    "strip {}/{} chunk bands [{}..{}] end (cumulative={})",
                    strip_idx + 1,
                    num_strips,
                    chunk_start,
                    chunk_end,
                    cumulative_tiles
                ));
                chunk_start = chunk_end;
            }

            drop(scene_masks);
            progress.strip_finished(strip_idx, num_strips);
            let stats = StripStats {
                index: strip_idx,
                of: num_strips,
                row_start: bounds.row_start,
                row_end: bounds.row_end,
                cells: actual_rows * out_cols,
                scenes: n_scenes,
                scenes_contributing: strip_contrib,
                valid_cells: strip_valid,
                tiles_requested: tally.requested,
                tiles_read: tally.read,
                tiles_outside: tally.outside,
                tiles_failed: tally.failed,
                per_scene: scenes
                    .iter()
                    .zip(scene_tally)
                    .zip(scene_valid)
                    .map(|((scene, t), valid_cells)| SceneStripStats {
                        date: scene.date.clone(),
                        tiles_requested: t.requested,
                        tiles_read: t.read,
                        tiles_outside: t.outside,
                        tiles_failed: t.failed,
                        valid_cells,
                    })
                    .collect(),
            };
            progress.strip_stats(&stats);
            strips.push(stats);

            if spec.max_tile_failures > 0 && failed_tiles > spec.max_tile_failures {
                return Err(CloudError::Composite(format!(
                    "aborting: {} tiles failed after retries (> max_tile_failures={}), \
                     {} scenes affected. Partial output was NOT written. Last error: {}",
                    failed_tiles,
                    spec.max_tile_failures,
                    failed_dates.len(),
                    last_error.as_deref().unwrap_or("(none)")
                )));
            }
        }

        let total_tiles = scenes.iter().map(|s| s.tiles.len()).sum();
        Ok(CompositeReport {
            scenes_used: n_scenes,
            total_tiles,
            failed_tiles,
            failed_dates: failed_dates.len(),
            last_error,
            grid: grid.clone(),
            dates: Vec::new(),
            date_selection: spec.date_selection,
            strips,
            overview_reads: self.overview_reads.load(Ordering::Relaxed),
            full_res_reads: self.full_res_reads.load(Ordering::Relaxed),
        })
    }

    /// Re-sign a scene's SAS tokens if they are older than the refresh
    /// threshold (cheap no-op when fresh).
    fn refresh_tokens_if_stale(&self, scene: &mut Scene) {
        let stale = scene
            .tiles
            .first()
            .map(|t| t.signed_at.elapsed() > TOKEN_REFRESH_THRESHOLD)
            .unwrap_or(false);
        if !stale {
            return;
        }
        for tile in &mut scene.tiles {
            for (signed, original) in &mut tile.band_hrefs {
                if let Ok(h) = self.client.sign_asset_href(original, "") {
                    *signed = h;
                }
            }
            if !tile.original_mask_href.is_empty()
                && let Ok(h) = self.client.sign_asset_href(&tile.original_mask_href, "")
            {
                tile.mask_href = h;
            }
            tile.signed_at = Instant::now();
        }
    }

    /// Download a batch of COG tiles, bounding concurrent decode by a byte
    /// budget instead of a fixed count, with an on-disk cache and one bounded
    /// retry per tile (the cloud HTTP client has already exhausted its own
    /// retries by the time an error surfaces).
    ///
    /// Every tile task opens the COG (cheap: IFD only), then acquires the
    /// window's *real* decoded size (`rows×cols×8`, from the chosen overview's
    /// geometry) before reading pixels, and holds it through the decode. The
    /// number of tiles decoding at once therefore emerges from the budget at
    /// their true size — a bigger budget decodes more in parallel. All tasks
    /// spawn at once; those beyond the budget park on `acquire`, so there is
    /// no fixed-size chunk barrier (the old "convoy"). `tile_bytes` is only a
    /// fallback for a window whose size can't be computed (bbox outside).
    ///
    /// The permit is released when the task returns the decoded raster, so it
    /// bounds *concurrent decode*, not the tiles subsequently accumulated for
    /// the mosaic (that resident set is the mosaic's inherent floor). Tying
    /// the permit to the raster's whole lifetime is a further step.
    fn download_tiles(
        &self,
        tasks: &[(String, BBox)],
        budget: &MemoryBudget,
        tile_bytes: usize,
        zero_to_nan: bool,
        out_pixel_size: f64,
        progress: &mut dyn CompositeProgress,
    ) -> Vec<TileOutcome<Raster<f64>>> {
        if tasks.is_empty() {
            return Vec::new();
        }
        let use_cache = self.spec.use_cache;
        let out_px = out_pixel_size;
        let outcomes = self.runtime.block_on(async {
            use crate::CogReader;

            let mut results: Vec<TileOutcome<Raster<f64>>> = (0..tasks.len())
                .map(|_| TileOutcome::OutsideOrMissing)
                .collect();

            let mut needs_download: Vec<usize> = Vec::with_capacity(tasks.len());
            for (idx, (href, bb)) in tasks.iter().enumerate() {
                if use_cache && let Some(r) = cache_read(&cache_path(href, bb)) {
                    results[idx] = TileOutcome::Data(r);
                    continue;
                }
                needs_download.push(idx);
            }

            // Spawn every tile at once; the byte budget throttles how many
            // actually decode concurrently (no fixed-count chunk barrier).
            let mut handles: Vec<(usize, tokio::task::JoinHandle<TileOutcome<Raster<f64>>>)> =
                Vec::with_capacity(needs_download.len());
            {
                for &idx in &needs_download {
                    let (href, bb) = tasks[idx].clone();
                    let do_cache = use_cache;
                    let zero_nan = zero_to_nan;
                    let href_cache = href.clone();
                    let task_salt = idx as u64;
                    let budget = budget.clone();
                    let (n_overview, n_full) =
                        (self.overview_reads.clone(), self.full_res_reads.clone());
                    handles.push((
                        idx,
                        tokio::spawn(async move {
                            const MAX_ATTEMPTS: u8 = 2;
                            let mut last_err: Option<String> = None;
                            for attempt in 0..MAX_ATTEMPTS {
                                if attempt > 0 {
                                    let base_ms: u64 = 500;
                                    let jitter = retry_jitter_ms(task_salt, base_ms);
                                    tokio::time::sleep(Duration::from_millis(base_ms + jitter))
                                        .await;
                                }
                                let mut reader =
                                    match CogReader::open(&href, CogReaderOptions::default()).await
                                    {
                                        Ok(r) => r,
                                        Err(e) => {
                                            if let Some(o) = classify_benign_tile_error(&e) {
                                                return o;
                                            }
                                            last_err = Some(e.to_string());
                                            continue;
                                        }
                                    };
                                let nodata_val = reader.metadata().nodata.unwrap_or(0.0);
                                let overview = {
                                    let meta = reader.metadata();
                                    overview_for_target_resolution(
                                        meta.width,
                                        meta.height,
                                        meta.geo_transform.pixel_width.abs(),
                                        &reader.overviews(),
                                        out_px,
                                    )
                                };
                                // Reserve the *real* decoded size of this
                                // window (rows×cols×8), computed from the
                                // chosen overview's geometry before any pixels
                                // are read — not the server's nominal tile
                                // size, which undercounts a strip×granule read
                                // several-fold. Held across the read, released
                                // when the task returns the decoded tile.
                                let read_bytes = reader
                                    .output_shape_for(&bb, overview)
                                    .map(|(r, c)| r * c * std::mem::size_of::<f64>())
                                    .unwrap_or(tile_bytes);
                                let _permit = budget.acquire(read_bytes).await;
                                match reader.read_bbox::<f64>(&bb, overview).await {
                                    Ok(mut r) => {
                                        if overview.is_some() {
                                            n_overview.fetch_add(1, Ordering::Relaxed);
                                        } else {
                                            n_full.fetch_add(1, Ordering::Relaxed);
                                        }
                                        if zero_nan {
                                            for val in r.data_mut().iter_mut() {
                                                if *val == nodata_val || *val == 0.0 {
                                                    *val = f64::NAN;
                                                }
                                            }
                                        }
                                        if do_cache {
                                            cache_write(&cache_path(&href_cache, &bb), &r);
                                        }
                                        return TileOutcome::Data(r);
                                    }
                                    Err(e) => {
                                        if let Some(o) = classify_benign_tile_error(&e) {
                                            return o;
                                        }
                                        last_err = Some(e.to_string());
                                    }
                                }
                            }
                            TileOutcome::Failed(
                                last_err.unwrap_or_else(|| "unknown error".to_string()),
                            )
                        }),
                    ));
                }
                for (idx, h) in handles {
                    results[idx] = h
                        .await
                        .unwrap_or_else(|e| TileOutcome::Failed(format!("task panicked: {e}")));
                }
            }
            results
        });
        for o in &outcomes {
            if let TileOutcome::Failed(msg) = o {
                progress.tile_failed(msg);
            }
        }
        outcomes
    }
}

/// Group STAC items by their `YYYY-MM-DD` acquisition date.
fn group_items_by_date(items: Vec<StacItem>) -> BTreeMap<String, Vec<StacItem>> {
    let mut by_date: BTreeMap<String, Vec<StacItem>> = BTreeMap::new();
    for item in items {
        let date = item
            .properties
            .datetime
            .as_deref()
            .unwrap_or("")
            .get(..10)
            .unwrap_or("unknown")
            .to_string();
        by_date.entry(date).or_default().push(item);
    }
    by_date
}

/// Key that identifies the *tile* an item belongs to, so two items of the
/// same tile on the same day (reprocessings, split datatakes) count once.
fn tile_key(item: &StacItem) -> String {
    let extra = &item.properties.extra;
    for k in ["grid:code", "s2:mgrs_tile", "mgrs:grid_square"] {
        if let Some(v) = extra.get(k).and_then(|v| v.as_str()) {
            if k == "mgrs:grid_square" {
                let zone = extra.get("mgrs:utm_zone").map(|z| z.to_string());
                let band = extra.get("mgrs:latitude_band").and_then(|b| b.as_str());
                return format!("{}{}{v}", zone.unwrap_or_default(), band.unwrap_or(""));
            }
            return v.to_string();
        }
    }
    if let (Some(p), Some(r)) = (extra.get("landsat:wrs_path"), extra.get("landsat:wrs_row")) {
        return format!("wrs-{p}-{r}");
    }
    item.id.clone()
}

/// Summarise the searched items per date for date selection: item count,
/// distinct tiles and the mean `eo:cloud_cover` over the distinct tiles
/// (items of the same tile are averaged first).
fn date_candidates(grouped: &BTreeMap<String, Vec<StacItem>>) -> Vec<DateCandidate> {
    grouped
        .iter()
        .map(|(date, items)| {
            let mut per_tile: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            let mut keys: BTreeSet<String> = BTreeSet::new();
            for item in items {
                let key = tile_key(item);
                if let Some(cc) = item.properties.eo_cloud_cover {
                    per_tile.entry(key.clone()).or_default().push(cc);
                }
                keys.insert(key);
            }
            let cloud_cover = if per_tile.is_empty() {
                None
            } else {
                let means: Vec<f64> = per_tile
                    .values()
                    .map(|v| v.iter().sum::<f64>() / v.len() as f64)
                    .collect();
                Some(means.iter().sum::<f64>() / means.len() as f64)
            };
            DateCandidate {
                date: date.clone(),
                items: items.len(),
                tiles: keys.len(),
                cloud_cover,
                clear_fraction: None,
            }
        })
        .collect()
}

/// Translate the output-grid strip bbox into a tile's CRS when it lives in a
/// different UTM zone.
fn tile_task_bbox(tile_epsg: Option<u32>, out_epsg: Option<u32>, tile_bb: &BBox) -> BBox {
    match (tile_epsg, out_epsg) {
        (Some(te), Some(oe)) if te != oe => reproject_bbox_between_crs(tile_bb, oe, te),
        _ => *tile_bb,
    }
}

/// On-disk cache path for a tile read, mirroring the CLI cache layout.
fn cache_path(href: &str, bb: &BBox) -> std::path::PathBuf {
    let hex = cog_cache_key(href, bb);
    let cache_dir = std::env::var("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|_| std::path::PathBuf::from("/tmp"))
        .join("surtgis")
        .join("cog");
    cache_dir
        .join(&hex[..2])
        .join(&hex[2..4])
        .join(format!("{}.tif", &hex[4..]))
}

fn cache_read(path: &std::path::Path) -> Option<Raster<f64>> {
    if !path.exists() {
        return None;
    }
    surtgis_core::io::read_geotiff::<f64, _>(path, None).ok()
}

fn cache_write(path: &std::path::Path, raster: &Raster<f64>) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = surtgis_core::io::write_geotiff(
        raster,
        path,
        Some(surtgis_core::io::GeoTiffOptions {
            compression: "DEFLATE".into(),
            ..Default::default()
        }),
    );
}

#[cfg(test)]
mod harmonize_tests {
    use super::*;

    fn item(collection: &str, props: serde_json::Value) -> StacItem {
        let v = serde_json::json!({
            "type": "Feature", "stac_version": "1.0.0", "id": "x",
            "collection": collection,
            "geometry": null, "bbox": [0.0, 0.0, 1.0, 1.0],
            "properties": props, "assets": {}, "links": []
        });
        serde_json::from_value(v).expect("item")
    }

    #[test]
    fn offset_rule_matches_the_catalogs() {
        // Planetary Computer: baseline in the item, offset not applied.
        let pc = item(
            "sentinel-2-l2a",
            serde_json::json!({"datetime": "2024-04-17T14:37:49Z", "s2:processing_baseline": "05.10"}),
        );
        assert_eq!(s2_boa_offset_dn(&pc, "sentinel-2-l2a"), -1000.0);
        // Pre-04.00 baseline: nothing to add.
        let old = item(
            "sentinel-2-l2a",
            serde_json::json!({"datetime": "2021-06-01T00:00:00Z", "s2:processing_baseline": "03.01"}),
        );
        assert_eq!(s2_boa_offset_dn(&old, "sentinel-2-l2a"), 0.0);
        // Earth Search applied it when building the COG.
        let es = item(
            "sentinel-2-l2a",
            serde_json::json!({"datetime": "2024-04-20T00:00:00Z", "s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": true}),
        );
        assert_eq!(s2_boa_offset_dn(&es, "sentinel-2-l2a"), 0.0);
        // Unknown baseline: do not guess.
        let unk = item(
            "sentinel-2-l2a",
            serde_json::json!({"datetime": "2024-04-20T00:00:00Z"}),
        );
        assert_eq!(s2_boa_offset_dn(&unk, "sentinel-2-l2a"), 0.0);
        // Other collections are untouched even with a baseline field.
        let ls = item(
            "landsat-c2-l2",
            serde_json::json!({"datetime": "2024-04-20T00:00:00Z", "s2:processing_baseline": "05.10"}),
        );
        assert_eq!(s2_boa_offset_dn(&ls, "landsat-c2-l2"), 0.0);
        // Item without collection falls back to the search collection.
        let mut noc = pc.clone();
        noc.collection = None;
        assert_eq!(s2_boa_offset_dn(&noc, "sentinel-2-l2a"), -1000.0);
    }

    #[test]
    fn offset_is_added_to_valid_cells_only() {
        let mut r = Raster::<f64>::new(1, 3);
        r.data_mut()[[0, 0]] = 1088.0;
        r.data_mut()[[0, 1]] = f64::NAN;
        r.data_mut()[[0, 2]] = 3500.0;
        let out = apply_dn_offset(r, -1000.0);
        assert_eq!(out.data()[[0, 0]], 88.0);
        assert!(out.data()[[0, 1]].is_nan());
        assert_eq!(out.data()[[0, 2]], 2500.0);
        let mut r = Raster::<f64>::new(1, 1);
        r.data_mut()[[0, 0]] = 7.0;
        assert_eq!(apply_dn_offset(r, 0.0).data()[[0, 0]], 7.0);
    }
}
