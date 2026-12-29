//! `surtgis stac composite` end to end, without network: the real binary
//! against a local STAC server whose assets are synthetic COGs in two UTM
//! zones (27 and 28, around 18° W / 64° N).
//!
//! Covers what only the binary can show: the coverage summary, the warning
//! for empty strips, the `--min-coverage` exit code, whole-day `--datetime`
//! and `--resolution`.

#![cfg(feature = "cloud")]

use assert_cmd::Command;
use predicates::prelude::*;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use surtgis_cloud::reproject::{parse_utm_epsg, utm_to_wgs84, wgs84_to_utm};
use surtgis_core::io::{CogOptions, write_cog};
use surtgis_core::{CRS, GeoTransform, Raster};

const BBOX: &str = "-18.30,64.00,-17.60,64.20";
type Footprint = (f64, f64, f64, f64);
const SOUTH: Footprint = (-18.45, 63.95, -17.45, 64.10);
const NORTH: Footprint = (-18.45, 64.08, -17.45, 64.25);

fn field(lon: f64, lat: f64) -> f64 {
    1000.0 + 500.0 * (lon + 18.5) + 500.0 * (lat - 63.9)
}

fn write_tile(
    dir: &Path,
    name: &str,
    epsg: u32,
    fp: Footprint,
    px: f64,
    value: &dyn Fn(f64, f64) -> f64,
) -> PathBuf {
    let (zone, north) = parse_utm_epsg(epsg).unwrap();
    let (mut min_e, mut min_n, mut max_e, mut max_n) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (lon, lat) in [(fp.0, fp.1), (fp.0, fp.3), (fp.2, fp.1), (fp.2, fp.3)] {
        let (e, n) = wgs84_to_utm(lon, lat, zone, north);
        min_e = min_e.min(e);
        min_n = min_n.min(n);
        max_e = max_e.max(e);
        max_n = max_n.max(n);
    }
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
    write_cog(&r, &path, &opts).unwrap();
    path
}

fn item(
    tile: &str,
    datetime: &str,
    epsg: u32,
    cloud: f64,
    red: &Path,
    scl: &Path,
) -> serde_json::Value {
    // Unique id per item; `grid:code` carries the tile.
    let id = format!("{tile}_{datetime}");
    serde_json::json!({
        "type": "Feature", "stac_version": "1.0.0", "id": id,
        "collection": "sentinel-2-l2a", "geometry": null,
        "bbox": [-18.30, 64.00, -17.60, 64.20],
        "properties": {
            "datetime": datetime, "proj:epsg": epsg,
            "grid:code": format!("MGRS-{tile}"), "eo:cloud_cover": cloud
        },
        "assets": {
            "red": {"href": red.to_string_lossy(), "roles": ["data"]},
            "scl": {"href": scl.to_string_lossy(), "roles": ["data"]}
        },
        "links": []
    })
}

/// `POST /search` over `items`, filtering by the request's closed datetime
/// interval like a STAC API. Leaks its thread.
fn spawn_stac(items: Vec<serde_json::Value>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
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
            let dt = req.get("datetime").and_then(|v| v.as_str()).unwrap_or("");
            let features: Vec<&serde_json::Value> = items
                .iter()
                .filter(|it| {
                    let when = it["properties"]["datetime"].as_str().unwrap_or("");
                    match dt.split_once('/') {
                        Some((a, b)) => when >= a && when <= b,
                        None => dt.is_empty() || when == dt,
                    }
                })
                .collect();
            let json = serde_json::json!({
                "type": "FeatureCollection", "features": features, "links": []
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/geo+json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
                json.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    base
}

/// A clear date (2026-08-10) whose south is a zone-28 tile and whose north
/// is a zone-27 tile, plus an overcast date (2026-07-06) listed twice.
/// `with_north = false` leaves the north without any tile.
fn catalog(dir: &Path, with_north: bool) -> String {
    let clear = |_: f64, _: f64| 4.0;
    let cloud = |_: f64, _: f64| 9.0;
    let s_red = write_tile(dir, "s28_red", 32628, SOUTH, 100.0, &field);
    let s_scl = write_tile(dir, "s28_scl", 32628, SOUTH, 200.0, &clear);
    let n_red = write_tile(dir, "n27_red", 32627, NORTH, 100.0, &field);
    let n_scl = write_tile(dir, "n27_scl", 32627, NORTH, 200.0, &clear);
    let c_scl = write_tile(dir, "s28_cloud_scl", 32628, SOUTH, 200.0, &cloud);
    let mut items = vec![
        item("28S", "2026-07-06T12:59:00Z", 32628, 95.0, &s_red, &c_scl),
        item("28S", "2026-07-06T12:59:10Z", 32628, 95.0, &s_red, &c_scl),
        item(
            "28S",
            "2026-08-10T12:44:00.730000Z",
            32628,
            2.0,
            &s_red,
            &s_scl,
        ),
    ];
    if with_north {
        items.push(item(
            "27N",
            "2026-08-10T12:44:10Z",
            32627,
            2.0,
            &n_red,
            &n_scl,
        ));
    }
    spawn_stac(items)
}

fn composite(base: &str, out: &Path) -> Command {
    let mut cmd = Command::cargo_bin("surtgis").unwrap();
    cmd.args(["stac", "composite", "--catalog", base])
        .arg(format!("--bbox={BBOX}"))
        .args(["--collection", "sentinel-2-l2a", "--asset", "red"])
        .args(["--strip-rows", "32", "--max-scenes", "1"])
        .env("SURTGIS_RAM_BUDGET_GB", "1")
        .env("SURTGIS_NO_PROVENANCE", "1");
    cmd.arg(out);
    cmd
}

fn read(out: &Path) -> Raster<f64> {
    surtgis_core::io::read_geotiff(out, None).unwrap()
}

fn valid_share(r: &Raster<f64>) -> f64 {
    r.data().iter().filter(|v| v.is_finite()).count() as f64 / r.data().len() as f64
}

/// Two zones, one clear day asked for as a single bare date: the composite
/// is complete, in zone 28, and the summary says so.
#[test]
fn two_zone_single_day_composite_is_complete() {
    let dir = tempfile::tempdir().unwrap();
    let base = catalog(dir.path(), true);
    let out = dir.path().join("out.tif");
    composite(&base, &out)
        .args([
            "--datetime",
            "2026-08-10/2026-08-10",
            "--min-coverage",
            "95",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("2026-08-10"))
        .stdout(predicate::str::contains("Coverage: "))
        .stdout(predicate::str::contains("valid per strip"))
        .stderr(predicate::str::contains("EMPTY").not());
    let r = read(&out);
    assert_eq!(r.crs().and_then(|c| c.epsg()), Some(32628));
    assert!(valid_share(&r) > 0.97, "{}", valid_share(&r));
}

/// Without the northern tile the top strips are empty: exit 0 by default
/// but with a visible warning, and non-zero under `--min-coverage`.
#[test]
fn empty_strips_warn_and_min_coverage_fails() {
    let dir = tempfile::tempdir().unwrap();
    let base = catalog(dir.path(), false);
    let out = dir.path().join("out.tif");
    composite(&base, &out)
        .args(["--datetime", "2026-08-10"])
        .assert()
        .success()
        .stderr(predicate::str::contains("strips have NO valid data"))
        .stderr(predicate::str::contains("(rows 0-"));
    let share = valid_share(&read(&out));
    assert!(share > 0.3 && share < 0.7, "{share}");

    let out2 = dir.path().join("out2.tif");
    composite(&base, &out2)
        .args(["--datetime", "2026-08-10", "--min-coverage", "90"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("below --min-coverage"));
    assert!(out2.exists(), "the output is still written");
}

/// Default date selection takes the clear day; the legacy rule takes the
/// overcast day that merely has more items, and `--max-cloud` refuses it.
#[test]
fn date_selection_and_max_cloud() {
    let dir = tempfile::tempdir().unwrap();
    let base = catalog(dir.path(), true);
    let range = "2026-07-01/2026-09-05";
    let out = dir.path().join("cloud.tif");
    composite(&base, &out)
        .args(["--datetime", range])
        .assert()
        .success()
        .stdout(predicate::str::contains("--date-selection cloud"))
        .stdout(predicate::str::contains("  2026-08-10  "));
    assert!(valid_share(&read(&out)) > 0.97);

    let legacy = dir.path().join("legacy.tif");
    composite(&base, &legacy)
        .args(["--datetime", range, "--date-selection", "tiles"])
        .assert()
        .success()
        .stdout(predicate::str::contains("  2026-07-06  "))
        .stderr(predicate::str::contains("strips have NO valid data"));

    composite(&base, &dir.path().join("none.tif"))
        .args([
            "--datetime",
            range,
            "--date-selection",
            "tiles",
            "--max-cloud",
            "1",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("no date passes"));

    let local = dir.path().join("local.tif");
    composite(&base, &local)
        .args(["--datetime", range, "--date-selection", "local"])
        .assert()
        .success()
        .stdout(predicate::str::contains("  2026-08-10  "))
        .stdout(predicate::str::contains("bbox valid"));
    assert!(valid_share(&read(&local)) > 0.97);
}

/// `--resolution 400` over 100 m tiles: a 4× smaller grid, read from the
/// overviews, still complete across the zone boundary.
#[test]
fn resolution_reads_overviews() {
    let dir = tempfile::tempdir().unwrap();
    let base = catalog(dir.path(), true);
    let native = dir.path().join("native.tif");
    composite(&base, &native)
        .args(["--datetime", "2026-08-10"])
        .assert()
        .success()
        .stdout(predicate::str::contains("0 from overviews"));
    let coarse = dir.path().join("coarse.tif");
    composite(&base, &coarse)
        .args(["--datetime", "2026-08-10", "--resolution", "400"])
        .assert()
        .success()
        .stdout(predicate::str::contains("400.0 m pixels"))
        .stdout(predicate::str::contains(", 0 at full resolution"));
    let (a, b) = (read(&native), read(&coarse));
    assert_eq!(b.transform().pixel_width, 400.0);
    let ratio = a.shape().1 as f64 / b.shape().1 as f64;
    assert!((ratio - 4.0).abs() < 0.1, "{ratio}");
    assert!(valid_share(&b) > 0.95, "{}", valid_share(&b));
}

/// `--scl-keep` is honoured again: on the overcast day the SCL says
/// "cloud high" (9) over the whole southern tile, so the default classes
/// leave that tile empty, and keeping class 9 fills it (the salt-flat case,
/// where the SCL calls bright salt cloud). Out-of-range classes fail.
#[test]
fn scl_keep_changes_the_mask() {
    let dir = tempfile::tempdir().unwrap();
    let base = catalog(dir.path(), false);

    let masked = dir.path().join("masked.tif");
    composite(&base, &masked)
        .args(["--datetime", "2026-07-06", "--date-selection", "tiles"])
        .assert()
        .success()
        .stderr(predicate::str::contains(
            "SCL classes kept: 4,5,6,11 (default)",
        ));
    assert_eq!(
        valid_share(&read(&masked)),
        0.0,
        "class 9 masked by default"
    );

    let kept = dir.path().join("kept.tif");
    composite(&base, &kept)
        .args(["--datetime", "2026-07-06", "--date-selection", "tiles"])
        .args(["--scl-keep", "11,9,6,5,4,9"])
        .assert()
        .success()
        .stderr(predicate::str::contains("SCL classes kept: 4,5,6,9,11"))
        .stderr(predicate::str::contains("IGNORED").not());
    let share = valid_share(&read(&kept));
    assert!(
        share > 0.3,
        "keeping class 9 must fill the southern tile: {share}"
    );

    composite(&base, &dir.path().join("bad.tif"))
        .args(["--datetime", "2026-07-06", "--scl-keep", "4,12"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not a Sentinel-2 SCL class"));
}
