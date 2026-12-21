//! `surtgis gem15` (GEM-15 global 15 m DSM/DTM) and `surtgis
//! vertical-datum` (ellipsoid / EGM96 / EGM2008 conversion).

use anyhow::{Context, Result};
use std::path::Path;
use std::time::Instant;

use surtgis_cloud::gem15::{Gem15Layer, Gem15Params, fetch, tile_name, tile_url, tiles_for_bbox};
use surtgis_cloud::geoid::{VerticalDatum, convert_vertical};

use crate::commands::Gem15Commands;
use crate::helpers::{done, parse_bbox, read_dem, spinner, write_result};

fn parse_epsg(s: &str) -> Result<u32> {
    s.trim()
        .trim_start_matches("EPSG:")
        .trim_start_matches("epsg:")
        .parse()
        .with_context(|| format!("'{s}' is not an EPSG code"))
}

pub fn handle(cmd: Gem15Commands, compress: bool) -> Result<()> {
    match cmd {
        Gem15Commands::Fetch {
            output,
            bbox,
            layer,
            to,
            res,
            to_datum,
        } => {
            let layer = Gem15Layer::parse(&layer)?;
            let params = Gem15Params {
                bbox: parse_bbox(&bbox)?,
                layer,
                epsg: to.as_deref().map(parse_epsg).transpose()?,
                resolution: res,
            };
            let start = Instant::now();
            let pb = spinner("Fetching GEM-15 tiles...");
            let got = fetch(&params).context("GEM-15 fetch failed")?;
            pb.finish_and_clear();
            let mut r = got.raster;
            let (rows, cols) = r.shape();
            let epsg = r.crs().and_then(|c| c.epsg()).unwrap_or(0);
            println!(
                "GEM-15 {:?}: {cols}×{rows} cells, EPSG:{epsg}, from {}",
                layer,
                got.tiles.join(", ")
            );
            if !got.missing.is_empty() {
                eprintln!(
                    "  no GEM-15 tile for {} (outside the coverage); those cells are NaN",
                    got.missing.join(", ")
                );
            }
            let valid = r.data().iter().filter(|v| v.is_finite()).count();
            if valid < r.len() {
                println!(
                    "  {:.1} % of cells have no value (masked water or stereo failures, or no tile)",
                    100.0 * (r.len() - valid) as f64 / r.len() as f64
                );
            }
            if let Some(d) = to_datum {
                let to = VerticalDatum::parse(&d)?;
                if !layer.is_height() {
                    anyhow::bail!("--to-datum applies to heights, not to {layer:?}");
                }
                r = convert_vertical(&r, VerticalDatum::Egm96, to)
                    .context("vertical datum conversion failed")?;
                println!("  heights converted EGM96 → {}", to.name());
            } else if layer.is_height() {
                println!("  heights are EGM96 (Copernicus/FABDEM use EGM2008: see --to-datum)");
            }
            write_result(&r, &output, compress)?;
            println!("  GEM-15: Batchu et al. (2026), EarthArXiv 16034, CC BY 4.0");
            done("GEM-15 fetch", &output, start.elapsed());
        }
        Gem15Commands::Tiles { bbox, layer } => {
            let layer = Gem15Layer::parse(&layer)?;
            let b = parse_bbox(&bbox)?;
            for (lon, lat) in tiles_for_bbox(&b) {
                let url = tile_url(lon, lat, layer);
                let status = match surtgis_cloud::blocking::CogReaderBlocking::open(
                    &url,
                    surtgis_cloud::CogReaderOptions::default(),
                ) {
                    Ok(_) => "ok".to_string(),
                    Err(e) => match e.status() {
                        Some(403 | 404) => "missing (outside the coverage)".to_string(),
                        _ => format!("error: {e}"),
                    },
                };
                println!("{:10} {status:32} {url}", tile_name(lon, lat));
            }
        }
    }
    Ok(())
}

pub fn vertical_datum(
    input: &Path,
    output: &Path,
    from: &str,
    to: &str,
    compress: bool,
) -> Result<()> {
    let (from, to) = (VerticalDatum::parse(from)?, VerticalDatum::parse(to)?);
    let start = Instant::now();
    let dem = read_dem(&input.to_path_buf())?;
    let pb = spinner("Reading geoid grids...");
    let out = convert_vertical(&dem, from, to).context("vertical datum conversion failed")?;
    pb.finish_and_clear();
    let shift: Vec<f64> = out
        .data()
        .iter()
        .zip(dem.data().iter())
        .map(|(a, b)| a - b)
        .filter(|v| v.is_finite())
        .collect();
    if let (Some(lo), Some(hi)) = (
        shift.iter().copied().reduce(f64::min),
        shift.iter().copied().reduce(f64::max),
    ) {
        println!(
            "{} → {}: shift {lo:+.3} … {hi:+.3} m",
            from.name(),
            to.name()
        );
    }
    write_result(&out, &output.to_path_buf(), compress)?;
    done("Vertical datum", output, start.elapsed());
    Ok(())
}
