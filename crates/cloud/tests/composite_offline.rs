//! Offline end-to-end tests of the STAC composite engine.
//!
//! No network: a local STAC server (plain `TcpListener`) answers
//! `POST /search` with items whose assets are small synthetic COGs written
//! to a temp dir and read through the engine's normal COG path (`file`
//! hrefs use the same range-read machinery as HTTP).
//!
//! The scenes are built on purpose around the UTM 27/28 boundary (18° W,
//! 64° N — the Vatnajökull case of the 2026-12 bug report), with tiles in
//! both zones and strips that fall on different tiles, so every test
//! exercises the cross-zone path.
//!
//! Run: `cargo test -p surtgis-cloud --features native,unstable --test composite_offline`

#![cfg(all(feature = "native", feature = "unstable"))]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ndarray::Array2;
use surtgis_cloud::BBox;
use surtgis_cloud::composite::{
    AssetResolver, CompositeEngine, CompositeProgress, CompositeSpec, DateCandidate, DateSelection,
    DefaultAssetResolver, MaskApplier, OutputGrid, SceneStripStats, StripSink, StripStats,
};
use surtgis_cloud::reproject::{parse_utm_epsg, utm_to_wgs84, wgs84_to_utm};
use surtgis_core::io::{CogOptions, write_cog};
use surtgis_core::{CRS, GeoTransform, Raster};

// ---------------------------------------------------------------------------
// Synthetic scene
// ---------------------------------------------------------------------------

/// Area of interest: straddles the 27/28 zone boundary at 18° W; its centre
/// (17.95° W) is in zone 28.
pub const AOI: (f64, f64, f64, f64) = (-18.30, 64.00, -17.60, 64.20);
/// Native pixel size of the synthetic "10 m" bands, in metres.
pub const PX: f64 = 100.0;

/// Smooth field in lon/lat: every tile, whatever its zone, samples the same
/// function, so a correct cross-zone composite reproduces it everywhere.
pub fn field(lon: f64, lat: f64) -> f64 {
    1000.0 + 500.0 * (lon + 18.5) + 500.0 * (lat - 63.9)
}

/// A lon/lat footprint `(west, south, east, north)`.
pub type Footprint = (f64, f64, f64, f64);

pub const SOUTH: Footprint = (-18.45, 63.95, -17.45, 64.10);
pub const NORTH: Footprint = (-18.45, 64.08, -17.45, 64.25);
pub const NORTH_EAST: Footprint = (-17.85, 64.08, -17.45, 64.25);
pub const WHOLE: Footprint = (-18.45, 63.95, -17.45, 64.25);

/// Write a single-band COG covering `fp` in `epsg` at `px` metres, each cell
/// holding `value(lon, lat)` of its centre. Returns the path.
pub fn write_tile(
    dir: &Path,
    name: &str,
    epsg: u32,
    fp: Footprint,
    px: f64,
    value: &dyn Fn(f64, f64) -> f64,
) -> PathBuf {
    let (zone, north) = parse_utm_epsg(epsg).expect("UTM epsg");
    let corners = [(fp.0, fp.1), (fp.0, fp.3), (fp.2, fp.1), (fp.2, fp.3)];
    let (mut min_e, mut min_n, mut max_e, mut max_n) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (lon, lat) in corners {
        let (e, n) = wgs84_to_utm(lon, lat, zone, north);
        min_e = min_e.min(e);
        min_n = min_n.min(n);
        max_e = max_e.max(e);
        max_n = max_n.max(n);
    }
    // Snap outward to the pixel lattice, like a real MGRS tile.
    let min_e = (min_e / px).floor() * px;
    let max_n = (max_n / px).ceil() * px;
    let cols = ((max_e - min_e) / px).ceil() as usize;
    let rows = ((max_n - min_n) / px).ceil() as usize;

    let mut r = Raster::<f32>::new(rows, cols);
    r.set_transform(GeoTransform::new(min_e, max_n, px, -px));
    r.set_crs(Some(CRS::from_epsg(epsg)));
    for row in 0..rows {
        for col in 0..cols {
            let e = min_e + (col as f64 + 0.5) * px;
            let n = max_n - (row as f64 + 0.5) * px;
            let (lon, lat) = utm_to_wgs84(e, n, zone, north);
            r.data_mut()[[row, col]] = value(lon, lat) as f32;
        }
    }
    let path = dir.join(format!("{name}.tif"));
    let opts = CogOptions {
        tile_size: 64,
        ..CogOptions::default()
    };
    write_cog(&r, &path, &opts).expect("write synthetic COG");
    path
}

/// One STAC item of the mock catalog. `id` doubles as the MGRS-like tile
/// code up to the first `#`, so `"T28S#1"` and `"T28S#2"` are two items of
/// the same tile (Earth Search lists such duplicates on some days).
pub fn stac_item(
    id: &str,
    datetime: &str,
    epsg: u32,
    cloud_cover: f64,
    assets: &[(&str, &Path)],
) -> serde_json::Value {
    let tile_code = id.split('#').next().unwrap_or(id);
    let assets: serde_json::Map<String, serde_json::Value> = assets
        .iter()
        .map(|(k, p)| {
            (
                k.to_string(),
                serde_json::json!({
                    "href": p.to_string_lossy(),
                    "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                    "roles": ["data"]
                }),
            )
        })
        .collect();
    serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": id,
        "collection": "sentinel-2-l2a",
        "geometry": null,
        "bbox": [AOI.0, AOI.1, AOI.2, AOI.3],
        "properties": {
            "datetime": datetime,
            "proj:epsg": epsg,
            "grid:code": format!("MGRS-{tile_code}"),
            "eo:cloud_cover": cloud_cover
        },
        "assets": assets,
        "links": []
    })
}

/// Serve `POST /search` over `items`, honouring the request's `datetime`
/// interval the way a STAC API does (closed interval on the item instant).
/// Returns the base URL and the list of `datetime` strings it was asked for.
pub fn spawn_stac(items: Vec<serde_json::Value>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let asked: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let asked_srv = asked.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let body = loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break String::new();
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf).to_string();
                if let Some(i) = text.find("\r\n\r\n") {
                    let len: usize = text[..i]
                        .lines()
                        .filter_map(|l| l.split_once(':'))
                        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                        .and_then(|(_, v)| v.trim().parse().ok())
                        .unwrap_or(0);
                    if buf.len() >= i + 4 + len {
                        break text[i + 4..i + 4 + len].to_string();
                    }
                }
            };
            let req: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
            let dt = req
                .get("datetime")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            asked_srv.lock().unwrap().push(dt.clone());
            let keep = |item: &serde_json::Value| -> bool {
                let when = item["properties"]["datetime"].as_str().unwrap_or("");
                match dt.split_once('/') {
                    Some((a, b)) => {
                        (a == ".." || a.is_empty() || when >= a)
                            && (b == ".." || b.is_empty() || when <= b)
                    }
                    None if dt.is_empty() => true,
                    None => when == dt,
                }
            };
            let features: Vec<&serde_json::Value> = items.iter().filter(|i| keep(i)).collect();
            let json = serde_json::json!({
                "type": "FeatureCollection",
                "features": features,
                "links": []
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/geo+json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
                json.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (base, asked)
}

/// In-memory sink: one `rows × cols` buffer per band.
#[derive(Default)]
pub struct MemSink {
    pub bands: Vec<Array2<f64>>,
    pub n_bands: usize,
}

impl MemSink {
    pub fn new(n_bands: usize) -> Self {
        Self {
            bands: Vec::new(),
            n_bands,
        }
    }
}

impl StripSink for MemSink {
    fn begin(&mut self, grid: &OutputGrid) -> surtgis_cloud::Result<()> {
        self.bands = (0..self.n_bands)
            .map(|_| Array2::from_elem((grid.rows, grid.cols), f64::NAN))
            .collect();
        Ok(())
    }
    fn accept(
        &mut self,
        band_idx: usize,
        strip_row_start: usize,
        strip: Array2<f64>,
    ) -> surtgis_cloud::Result<()> {
        let (rows, cols) = strip.dim();
        for r in 0..rows {
            for c in 0..cols {
                self.bands[band_idx][[strip_row_start + r, c]] = strip[[r, c]];
            }
        }
        Ok(())
    }
}

/// SCL-like categorical mask: keeps a cell when the mask class under its
/// centre is in `keep` (nearest neighbour, any resolution ratio).
pub struct KeepClasses(pub Vec<u8>);

impl MaskApplier for KeepClasses {
    fn apply(&self, data: &Raster<f64>, mask: &Raster<f64>) -> Raster<f64> {
        let mut out = data.clone();
        let (rows, cols) = data.shape();
        let (mrows, mcols) = mask.shape();
        let (dg, mg) = (*data.transform(), *mask.transform());
        for r in 0..rows {
            for c in 0..cols {
                let x = dg.origin_x + (c as f64 + 0.5) * dg.pixel_width;
                let y = dg.origin_y + (r as f64 + 0.5) * dg.pixel_height;
                let mc = ((x - mg.origin_x) / mg.pixel_width).floor();
                let mr = ((y - mg.origin_y) / mg.pixel_height).floor();
                let keep =
                    mc >= 0.0 && mr >= 0.0 && (mc as usize) < mcols && (mr as usize) < mrows && {
                        let v = mask.data()[[mr as usize, mc as usize]];
                        v.is_finite() && self.0.contains(&(v as u8))
                    };
                if !keep {
                    out.data_mut()[[r, c]] = f64::NAN;
                }
            }
        }
        out
    }
}

/// A mask applier for runs without a mask asset.
pub struct NoMask;
impl MaskApplier for NoMask {
    fn apply(&self, data: &Raster<f64>, _mask: &Raster<f64>) -> Raster<f64> {
        data.clone()
    }
}

/// Records what the engine reports through its progress hooks.
#[derive(Default)]
pub struct Recorder {
    pub strips: Vec<StripStats>,
    pub chosen: Vec<DateCandidate>,
    pub method: Option<DateSelection>,
    pub note: Option<String>,
    pub failures: Vec<String>,
}

impl CompositeProgress for Recorder {
    fn dates_selected(
        &mut self,
        method: DateSelection,
        chosen: &[DateCandidate],
        _candidates: usize,
        note: Option<&str>,
    ) {
        self.method = Some(method);
        self.chosen = chosen.to_vec();
        self.note = note.map(|s| s.to_string());
    }
    fn strip_stats(&mut self, stats: &StripStats) {
        self.strips.push(stats.clone());
    }
    fn tile_failed(&mut self, msg: &str) {
        self.failures.push(msg.to_string());
    }
}

pub fn base_spec(
    catalog: &str,
    bands: &[&str],
    mask: Option<&str>,
    datetime: &str,
) -> CompositeSpec {
    CompositeSpec {
        catalog: catalog.to_string(),
        collection: "sentinel-2-l2a".into(),
        bbox_wgs84: BBox::new(AOI.0, AOI.1, AOI.2, AOI.3),
        band_keys: bands.iter().map(|s| s.to_string()).collect(),
        mask_key: mask.map(|s| s.to_string()),
        datetime: datetime.to_string(),
        max_scenes: 4,
        align_grid: None,
        strip_rows: 32,
        band_chunk_size: 1,
        budget_gb: 1.0,
        max_tile_failures: 0,
        use_cache: false,
        date_selection: DateSelection::default(),
        max_cloud: None,
        resolution: None,
    }
}

/// Fraction of finite cells in rows `r0..r1` of `band`.
pub fn valid_fraction(band: &Array2<f64>, r0: usize, r1: usize) -> f64 {
    let cols = band.ncols();
    let n = (r0..r1)
        .flat_map(|r| (0..cols).map(move |c| (r, c)))
        .filter(|&(r, c)| band[[r, c]].is_finite())
        .count();
    n as f64 / ((r1 - r0) * cols) as f64
}

/// Largest |composite − field| over the finite cells of a zone-28 grid.
pub fn max_field_error(band: &Array2<f64>, grid: &OutputGrid) -> f64 {
    let (zone, north) = parse_utm_epsg(grid.epsg().expect("grid epsg")).unwrap();
    let gt = grid.transform;
    let mut worst = 0.0f64;
    for r in 0..grid.rows {
        for c in 0..grid.cols {
            let v = band[[r, c]];
            if !v.is_finite() {
                continue;
            }
            let x = gt.origin_x + (c as f64 + 0.5) * gt.pixel_width;
            let y = gt.origin_y + (r as f64 + 0.5) * gt.pixel_height;
            let (lon, lat) = utm_to_wgs84(x, y, zone, north);
            worst = worst.max((v - field(lon, lat)).abs());
        }
    }
    worst
}

fn resolver() -> &'static dyn AssetResolver {
    &DefaultAssetResolver
}

// ---------------------------------------------------------------------------
// 1. Cross-UTM strips (bug: whole strips empty, exit code 0)
// ---------------------------------------------------------------------------

/// The Vatnajökull layout: the output grid is in zone 28 (first tile of the
/// scene), the southern strips are covered by a zone-28 tile, and the
/// northern strips by a zone-27 tile plus a zone-28 tile that only reaches
/// the north-east corner. STAC lists them `[south 28, north 27, north-east
/// 28]`, as Earth Search did (28VDR, 27WXM, 28WDS).
///
/// Up to 1.17.0 the tiles of a strip were unified to the CRS of *the first
/// tile that intersected the strip*, not to the output grid's: in the
/// northern strips that was zone 27, the mosaic landed ~290 km east of the
/// zone-28 grid, and every northern strip came out empty.
#[test]
fn cross_utm_strips_are_filled_and_correct() {
    let dir = tempfile::tempdir().unwrap();
    let south = write_tile(dir.path(), "south28", 32628, SOUTH, PX, &field);
    let north27 = write_tile(dir.path(), "north27", 32627, NORTH, PX, &field);
    let ne28 = write_tile(dir.path(), "ne28", 32628, NORTH_EAST, PX, &field);
    let dt = "2026-08-10T12:59:00Z";
    let (base, _) = spawn_stac(vec![
        stac_item("28S", dt, 32628, 1.0, &[("red", &south)]),
        stac_item("27N", dt, 32627, 1.0, &[("red", &north27)]),
        stac_item("28NE", dt, 32628, 1.0, &[("red", &ne28)]),
    ]);

    let spec = base_spec(&base, &["red"], None, "2026-08-01/2026-08-31");
    let mut engine = CompositeEngine::new(spec).unwrap();
    let mut sink = MemSink::new(1);
    let report = engine
        .run(resolver(), &NoMask, &mut sink, &mut Recorder::default())
        .expect("composite runs");

    let grid = &report.grid;
    assert_eq!(grid.epsg(), Some(32628));
    let band = &sink.bands[0];
    let strip_rows = 32;
    let n_strips = grid.rows.div_ceil(strip_rows);
    assert!(n_strips >= 6, "need several strips, got {n_strips}");
    for s in 0..n_strips {
        let (r0, r1) = (s * strip_rows, ((s + 1) * strip_rows).min(grid.rows));
        let f = valid_fraction(band, r0, r1);
        assert!(
            f > 0.97,
            "strip {}/{} (rows {r0}-{r1}) is only {:.1}% valid — cross-zone tiles were dropped",
            s + 1,
            n_strips,
            100.0 * f
        );
    }
    // Values are the field, including the north-west quadrant that only the
    // zone-27 tile covers (one cell of bilinear slack: the field changes by
    // ~1 unit per 100 m cell).
    let err = max_field_error(band, grid);
    assert!(err < 1.5, "composite departs from the field by {err:.2}");
    assert_eq!(report.failed_tiles, 0);
    assert!(report.empty_strips().is_empty());
}

/// The grid CRS must not depend on which tile STAC lists first: with the
/// zone-27 tile first, 1.17.0 built the grid in zone 27 although the bbox
/// centre and most tiles are in zone 28.
#[test]
fn grid_zone_does_not_depend_on_listing_order() {
    let dir = tempfile::tempdir().unwrap();
    let south = write_tile(dir.path(), "south28", 32628, SOUTH, PX, &field);
    let north27 = write_tile(dir.path(), "north27", 32627, NORTH, PX, &field);
    let ne28 = write_tile(dir.path(), "ne28", 32628, NORTH_EAST, PX, &field);
    let dt = "2026-08-10T12:59:00Z";
    let (base, _) = spawn_stac(vec![
        stac_item("27N", dt, 32627, 1.0, &[("red", &north27)]),
        stac_item("28NE", dt, 32628, 1.0, &[("red", &ne28)]),
        stac_item("28S", dt, 32628, 1.0, &[("red", &south)]),
    ]);
    let spec = base_spec(&base, &["red"], None, "2026-08-10");
    let mut engine = CompositeEngine::new(spec).unwrap();
    let mut sink = MemSink::new(1);
    let report = engine
        .run(resolver(), &NoMask, &mut sink, &mut Recorder::default())
        .unwrap();
    // The AOI centre (17.95° W) is in zone 28, and so are two of three tiles.
    assert_eq!(report.grid.epsg(), Some(32628));
    assert!(
        report.valid_fraction() > 0.97,
        "{}",
        report.valid_fraction()
    );
    assert!(max_field_error(&sink.bands[0], &report.grid) < 1.5);
}

// ---------------------------------------------------------------------------
// 2. Date selection looks at the clouds
// ---------------------------------------------------------------------------

/// SCL classes used by the synthetic masks.
const CLEAR: f64 = 4.0;
const CLOUD: f64 = 9.0;

/// One whole-AOI scene on a date: a data tile holding `field` and a mask
/// tile (half resolution, like the 20 m SCL) of a constant class, both in
/// `epsg`. Returns the item.
fn whole_scene(
    dir: &Path,
    id: &str,
    datetime: &str,
    epsg: u32,
    tile_cloud_cover: f64,
    scl_class: f64,
) -> serde_json::Value {
    let tag = id.replace('#', "_");
    let red = write_tile(
        dir,
        &format!("{tag}_{}_red", &datetime[..10]),
        epsg,
        WHOLE,
        PX,
        &field,
    );
    let scl = write_tile(
        dir,
        &format!("{tag}_{}_scl", &datetime[..10]),
        epsg,
        WHOLE,
        2.0 * PX,
        &|_, _| scl_class,
    );
    stac_item(
        id,
        datetime,
        epsg,
        tile_cloud_cover,
        &[("red", &red), ("scl", &scl)],
    )
}

fn run_masked(
    base: &str,
    datetime: &str,
    tweak: impl FnOnce(&mut CompositeSpec),
) -> (
    surtgis_cloud::Result<surtgis_cloud::composite::CompositeReport>,
    MemSink,
    Recorder,
) {
    let mut spec = base_spec(base, &["red"], Some("scl"), datetime);
    tweak(&mut spec);
    let mut engine = CompositeEngine::new(spec).unwrap();
    let mut sink = MemSink::new(1);
    let mut rec = Recorder::default();
    let report = engine.run(
        resolver(),
        &KeepClasses(vec![4, 5, 6, 11]),
        &mut sink,
        &mut rec,
    );
    (report, sink, rec)
}

/// Vatnajökull, July–August 2026, in miniature: the days with most items are
/// overcast (and owe their item count to duplicates of one tile); the clear
/// day has a single item. The rule up to 1.17.0 picked the overcast days.
#[test]
fn cloud_selection_picks_the_clear_date_and_legacy_rule_does_not() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let (base, _) = spawn_stac(vec![
        // Item ids are unique (the client drops repeated ids); the part
        // before `#` is the tile.
        whole_scene(d, "28A#0706_0", "2026-07-06T12:59:00Z", 32628, 95.0, CLOUD),
        whole_scene(d, "28A#0706_1", "2026-07-06T12:59:10Z", 32628, 95.0, CLOUD),
        whole_scene(d, "28A#0716_0", "2026-07-16T12:59:00Z", 32628, 70.0, CLOUD),
        whole_scene(d, "28A#0716_1", "2026-07-16T12:59:10Z", 32628, 70.0, CLOUD),
        whole_scene(d, "28A#0810_0", "2026-08-10T12:59:00Z", 32628, 2.0, CLEAR),
    ]);
    let range = "2026-07-01/2026-09-05";

    // Legacy rule: 2 items beat 1; earliest date on ties.
    let (report, _sink, rec) = run_masked(&base, range, |s| {
        s.max_scenes = 1;
        s.date_selection = DateSelection::Tiles;
    });
    let report = report.unwrap();
    assert_eq!(rec.chosen[0].date, "2026-07-06");
    assert_eq!(
        report.valid_fraction(),
        0.0,
        "an overcast date yields nothing"
    );
    assert_eq!(report.empty_strips().len(), report.strips.len());

    // Default rule: the clear date, counted as ONE tile on every date.
    let (report, sink, rec) = run_masked(&base, range, |s| s.max_scenes = 1);
    let report = report.unwrap();
    assert_eq!(rec.method, Some(DateSelection::CloudCover));
    assert_eq!(rec.chosen.len(), 1);
    assert_eq!(rec.chosen[0].date, "2026-08-10");
    assert_eq!(rec.chosen[0].tiles, 1);
    assert_eq!(report.dates[0].cloud_cover, Some(2.0));
    assert!(report.valid_fraction() > 0.97);
    assert!(max_field_error(&sink.bands[0], &report.grid) < 1.5);

    // --max-cloud keeps only what passes, even if fewer than max_scenes…
    let (report, _, _) = run_masked(&base, range, |s| {
        s.max_scenes = 3;
        s.max_cloud = Some(50.0);
    });
    let dates: Vec<String> = report.unwrap().dates.into_iter().map(|c| c.date).collect();
    assert_eq!(dates, vec!["2026-08-10"]);
    // …and fails loudly, naming the clearest date, when nothing passes.
    let (report, _, _) = run_masked(&base, range, |s| s.max_cloud = Some(1.0));
    let msg = report.unwrap_err().to_string();
    assert!(msg.contains("no date passes"), "{msg}");
    assert!(msg.contains("2026-08-10"), "{msg}");
}

/// The tile-wide `eo:cloud_cover` can be wrong for a bbox that is a small
/// part of the tile: here the "5 % cloudy" date is overcast over the AOI and
/// the "60 % cloudy" one is clear over it. Only the local measure — the SCL
/// read at an overview, through the composite's own mask — gets it right,
/// and it must do so across two UTM zones.
#[test]
fn local_selection_measures_the_bbox_across_zones() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let clear_dt = "2026-08-02T12:59:00Z";
    let s_red = write_tile(d, "c_s28_red", 32628, SOUTH, PX, &field);
    let s_scl = write_tile(d, "c_s28_scl", 32628, SOUTH, 2.0 * PX, &|_, _| CLEAR);
    let n_red = write_tile(d, "c_n27_red", 32627, NORTH, PX, &field);
    let n_scl = write_tile(d, "c_n27_scl", 32627, NORTH, 2.0 * PX, &|_, _| CLEAR);
    let (base, _) = spawn_stac(vec![
        whole_scene(d, "28A", "2026-08-01T12:59:00Z", 32628, 5.0, CLOUD),
        stac_item(
            "28S",
            clear_dt,
            32628,
            60.0,
            &[("red", &s_red), ("scl", &s_scl)],
        ),
        stac_item(
            "27N",
            clear_dt,
            32627,
            60.0,
            &[("red", &n_red), ("scl", &n_scl)],
        ),
    ]);
    let range = "2026-08-01/2026-08-31";

    // Metadata ranking is fooled.
    let (_, _, rec) = run_masked(&base, range, |s| s.max_scenes = 1);
    assert_eq!(rec.chosen[0].date, "2026-08-01");

    let (report, sink, rec) = run_masked(&base, range, |s| {
        s.max_scenes = 1;
        s.date_selection = DateSelection::LocalClear;
    });
    let report = report.unwrap();
    assert_eq!(rec.method, Some(DateSelection::LocalClear));
    assert_eq!(rec.chosen[0].date, "2026-08-02");
    let clear = rec.chosen[0].clear_fraction.expect("measured");
    assert!(
        clear > 0.97,
        "clear date measured {clear:.3} valid over the bbox"
    );
    assert!(report.valid_fraction() > 0.97);
    assert!(max_field_error(&sink.bands[0], &report.grid) < 1.5);

    // The overcast date measures ~0 and --max-cloud is applied to that.
    let (report, _, rec) = run_masked(&base, range, |s| {
        s.max_scenes = 5;
        s.date_selection = DateSelection::LocalClear;
        s.max_cloud = Some(20.0);
    });
    assert_eq!(report.unwrap().dates.len(), 1);
    assert_eq!(rec.chosen[0].date, "2026-08-02");
}

// ---------------------------------------------------------------------------
// 3. A bare date is a whole day
// ---------------------------------------------------------------------------

#[test]
fn single_day_range_finds_the_scenes_of_that_day() {
    let dir = tempfile::tempdir().unwrap();
    let (base, asked) = spawn_stac(vec![
        whole_scene(
            dir.path(),
            "28A#09",
            "2026-08-09T12:59:00Z",
            32628,
            2.0,
            CLEAR,
        ),
        whole_scene(
            dir.path(),
            "28A#10",
            "2026-08-10T12:44:00.730000Z",
            32628,
            2.0,
            CLEAR,
        ),
        whole_scene(
            dir.path(),
            "28A#11",
            "2026-08-11T12:59:00Z",
            32628,
            2.0,
            CLEAR,
        ),
    ]);
    for dt in ["2026-08-10/2026-08-10", "2026-08-10"] {
        let (report, _, rec) = run_masked(&base, dt, |_| {});
        let report = report.unwrap_or_else(|e| panic!("--datetime {dt}: {e}"));
        assert_eq!(rec.chosen.len(), 1, "--datetime {dt}");
        assert_eq!(report.dates[0].date, "2026-08-10");
        assert_eq!(
            asked.lock().unwrap().last().unwrap(),
            "2026-08-10T00:00:00Z/2026-08-10T23:59:59Z"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Nothing fails silently
// ---------------------------------------------------------------------------

/// Tiles cover only the south: the northern strips must be reported as
/// empty, strip by strip, and the totals must say how much is valid.
#[test]
fn empty_strips_are_reported_per_strip() {
    let dir = tempfile::tempdir().unwrap();
    let south = write_tile(dir.path(), "south28", 32628, SOUTH, PX, &field);
    let (base, _) = spawn_stac(vec![stac_item(
        "28S",
        "2026-08-10T12:59:00Z",
        32628,
        1.0,
        &[("red", &south)],
    )]);
    let spec = base_spec(&base, &["red"], None, "2026-08-10");
    let mut engine = CompositeEngine::new(spec).unwrap();
    let mut sink = MemSink::new(1);
    let mut rec = Recorder::default();
    let report = engine
        .run(resolver(), &NoMask, &mut sink, &mut rec)
        .unwrap();

    let n = report.strips.len();
    assert!(n >= 6);
    assert_eq!(rec.strips, report.strips, "one strip_stats call per strip");
    // Row 0 is the north edge (64.20° N); the tile stops at 64.10° N.
    let empty = report.empty_strips();
    assert!(!empty.is_empty() && empty.len() < n);
    assert!(
        empty.iter().all(|s| s.index < n / 2),
        "empty strips are the northern ones"
    );
    assert_eq!(report.strips[0].valid_cells, vec![0]);
    assert_eq!(report.strips[0].scenes_contributing, vec![0]);
    assert_eq!(report.strips[0].tiles_failed, 0);
    assert_eq!(report.strips[n - 1].scenes_contributing, vec![1]);
    assert!(report.strips[n - 1].valid_fraction() > 0.97);
    // The report's numbers are the output's numbers.
    let band = &sink.bands[0];
    let valid = band.iter().filter(|v| v.is_finite()).count() as f64 / band.len() as f64;
    assert!((report.valid_fraction() - valid).abs() < 1e-12);
    assert!((report.band_valid_fraction(0) - valid).abs() < 1e-12);
    assert!(
        valid > 0.3 && valid < 0.7,
        "about half the AOI, got {valid}"
    );
}

/// A tile that cannot be read is a *failure*, counted per strip and passed
/// to `tile_failed` — not a benign "outside the bbox".
#[test]
fn unreadable_tiles_are_counted_as_failures() {
    let dir = tempfile::tempdir().unwrap();
    let south = write_tile(dir.path(), "south28", 32628, SOUTH, PX, &field);
    let dt = "2026-08-10T12:59:00Z";
    // A file that exists but is not a TIFF: every read of it fails.
    let broken = dir.path().join("broken.tif");
    std::fs::write(&broken, b"this is not a tiff").unwrap();
    let (base, _) = spawn_stac(vec![
        stac_item("28S", dt, 32628, 1.0, &[("red", &south)]),
        stac_item("28N", dt, 32628, 1.0, &[("red", &broken)]),
    ]);
    let spec = base_spec(&base, &["red"], None, "2026-08-10");
    let mut engine = CompositeEngine::new(spec).unwrap();
    let mut sink = MemSink::new(1);
    let mut rec = Recorder::default();
    let report = engine
        .run(resolver(), &NoMask, &mut sink, &mut rec)
        .unwrap();
    assert!(report.failed_tiles > 0);
    assert_eq!(report.failed_tiles, rec.failures.len());
    assert!(report.strips.iter().all(|s| s.tiles_failed == 1));
    assert_eq!(
        report.strips.iter().map(|s| s.tiles_failed).sum::<usize>(),
        report.failed_tiles
    );
}

/// The per-date breakdown of a strip (what `-v` prints) adds up to the strip
/// totals, puts each failure on the date it belongs to, and never credits a
/// date with more valid cells than the composite has.
#[test]
fn strip_stats_break_down_by_date() {
    let dir = tempfile::tempdir().unwrap();
    let south = write_tile(dir.path(), "south28", 32628, SOUTH, PX, &field);
    let north27 = write_tile(dir.path(), "north27", 32627, NORTH, PX, &field);
    let broken = dir.path().join("broken.tif");
    std::fs::write(&broken, b"this is not a tiff").unwrap();
    let (d1, d2) = ("2026-08-10T12:59:00Z", "2026-08-12T12:59:00Z");
    let (base, _) = spawn_stac(vec![
        stac_item("28S", d1, 32628, 1.0, &[("red", &south)]),
        stac_item("28N", d1, 32628, 1.0, &[("red", &broken)]),
        stac_item("28S", d2, 32628, 1.0, &[("red", &south)]),
        stac_item("27N", d2, 32627, 1.0, &[("red", &north27)]),
    ]);
    let spec = base_spec(&base, &["red"], None, "2026-08-01/2026-08-31");
    let mut engine = CompositeEngine::new(spec).unwrap();
    let mut sink = MemSink::new(1);
    let report = engine
        .run(resolver(), &NoMask, &mut sink, &mut Recorder::default())
        .unwrap();

    for s in &report.strips {
        assert_eq!(s.per_scene.len(), s.scenes);
        let sum = |f: fn(&SceneStripStats) -> usize| s.per_scene.iter().map(f).sum::<usize>();
        assert_eq!(sum(|d| d.tiles_requested), s.tiles_requested);
        assert_eq!(sum(|d| d.tiles_read), s.tiles_read);
        assert_eq!(sum(|d| d.tiles_outside), s.tiles_outside);
        assert_eq!(sum(|d| d.tiles_failed), s.tiles_failed);
        for d in &s.per_scene {
            assert!(d.valid_cells[0] <= s.valid_cells[0], "{d:?} vs {s:?}");
            if d.date == "2026-08-12" {
                assert_eq!(d.tiles_failed, 0, "the failure belongs to 2026-08-10");
            }
        }
    }
    let failed_d1: usize = report
        .strips
        .iter()
        .flat_map(|s| &s.per_scene)
        .filter(|d| d.date == "2026-08-10")
        .map(|d| d.tiles_failed)
        .sum();
    assert_eq!(failed_d1, report.failed_tiles);
    assert!(failed_d1 > 0);
    // The zone-27 tile of 2026-08-12 is the only one north of the seam:
    // some strip owes its valid cells to that date alone.
    assert!(
        report
            .strips
            .iter()
            .any(|s| s.per_scene.iter().any(|d| d.date == "2026-08-12"
                && d.valid_cells[0] > 0
                && d.valid_cells[0] == s.valid_cells[0]))
    );
}

// ---------------------------------------------------------------------------
// 5. Output resolution and overviews
// ---------------------------------------------------------------------------

#[test]
fn coarser_resolution_reads_overviews_across_zones() {
    let dir = tempfile::tempdir().unwrap();
    let south = write_tile(dir.path(), "south28", 32628, SOUTH, PX, &field);
    let north27 = write_tile(dir.path(), "north27", 32627, NORTH, PX, &field);
    let dt = "2026-08-10T12:59:00Z";
    let (base, _) = spawn_stac(vec![
        stac_item("28S", dt, 32628, 1.0, &[("red", &south)]),
        stac_item("27N", dt, 32627, 1.0, &[("red", &north27)]),
    ]);
    let run = |resolution: Option<f64>| {
        let mut spec = base_spec(&base, &["red"], None, "2026-08-10");
        spec.resolution = resolution;
        let mut engine = CompositeEngine::new(spec).unwrap();
        let mut sink = MemSink::new(1);
        let report = engine
            .run(resolver(), &NoMask, &mut sink, &mut Recorder::default())
            .unwrap();
        (report, sink)
    };

    let (native, _) = run(None);
    assert_eq!(native.grid.pixel_size(), PX);
    assert_eq!(native.overview_reads, 0);
    assert!(native.full_res_reads > 0);

    let (coarse, sink) = run(Some(4.0 * PX));
    assert_eq!(coarse.grid.pixel_size(), 4.0 * PX);
    assert_eq!(coarse.grid.epsg(), Some(32628));
    let ratio_c = native.grid.cols as f64 / coarse.grid.cols as f64;
    let ratio_r = native.grid.rows as f64 / coarse.grid.rows as f64;
    assert!((ratio_c - 4.0).abs() < 0.1 && (ratio_r - 4.0).abs() < 0.1);
    assert_eq!(
        coarse.full_res_reads, 0,
        "a 4× coarser grid must not read full resolution"
    );
    assert!(coarse.overview_reads > 0);
    assert!(
        coarse.valid_fraction() > 0.95,
        "{}",
        coarse.valid_fraction()
    );
    // 400 m cells: the field changes by ~4 units per cell.
    let err = max_field_error(&sink.bands[0], &coarse.grid);
    assert!(
        err < 6.0,
        "coarse composite departs from the field by {err:.2}"
    );

    // Nonsense values are rejected, not silently replaced.
    let mut spec = base_spec(&base, &["red"], None, "2026-08-10");
    spec.resolution = Some(0.0);
    let mut engine = CompositeEngine::new(spec).unwrap();
    let err = engine
        .run(
            resolver(),
            &NoMask,
            &mut MemSink::new(1),
            &mut Recorder::default(),
        )
        .unwrap_err();
    assert!(err.to_string().contains("resolution"), "{err}");
}
