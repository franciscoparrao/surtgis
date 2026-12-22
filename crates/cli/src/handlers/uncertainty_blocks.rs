//! Bounded-memory (block) path of `surtgis uncertainty`: the DEM is read
//! strip by strip with a halo, each block is simulated (or each ensemble
//! member's block summarised), and the per-cell statistics are written
//! strip by strip to every output at once. Results equal the in-memory
//! path bit for bit (the error field is a function of global cell
//! coordinates).

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use ndarray::Array2;
use surtgis_algorithms::dem_uncertainty::{
    Derivative, MonteCarloParams, UncertaintyStats, dem_ensemble_block, monte_carlo_block,
};
use surtgis_core::Raster;
use surtgis_core::io::strip_reader::StripReader;
use surtgis_core::io::strip_writer::{StripWriterConfig, write_geotiff_streaming};

use crate::memory;

/// Working memory of the in-memory Monte Carlo per DEM cell (DEM,
/// realization, noise, convolution buffer, derivative and its internals,
/// five accumulators).
pub const MC_BYTES_PER_CELL: u64 = 120;

/// Decide between the in-memory and the block path. `--streaming` forces
/// blocks; otherwise blocks are used when the in-memory working set
/// (`bytes_per_cell` per DEM cell) exceeds the memory budget. Flow-based
/// derivatives cannot be split: they run in memory, or fail clearly when
/// blocks are forced.
pub fn use_blocks(
    input: &Path,
    derivative: &Derivative,
    bytes_per_cell: u64,
    force: bool,
    max_memory: Option<u64>,
) -> Result<bool> {
    let splittable = derivative.halo().is_some();
    if force {
        if !splittable {
            bail!(
                "--streaming: {} depends on the whole flow network and cannot be computed by \
                 blocks; clip the DEM to the catchments of interest instead",
                derivative.name()
            );
        }
        return Ok(true);
    }
    let Ok(bytes) = memory::estimate_decompressed_size(input) else {
        return Ok(false);
    };
    let cells = bytes / 8;
    // stream_decision charges IN_MEMORY_BYTES_PER_CELL per cell; scale the
    // cell count so that it charges `bytes_per_cell`.
    let scaled = cells.saturating_mul(bytes_per_cell) / memory::IN_MEMORY_BYTES_PER_CELL;
    let d = memory::stream_decision(scaled, max_memory, memory::available_memory_bytes());
    if !d.stream {
        return Ok(false);
    }
    if !splittable {
        eprintln!(
            "Note: the in-memory path needs ~{} MB, more than the budget ({} MB), but {} needs \
             the whole flow network; running in memory anyway (clip the DEM if it fails)",
            d.needed / 1_000_000,
            d.budget / 1_000_000,
            derivative.name()
        );
        return Ok(false);
    }
    eprintln!(
        "Note: the in-memory path needs ~{} MB, more than the budget ({} MB); processing by blocks",
        d.needed / 1_000_000,
        d.budget / 1_000_000
    );
    Ok(true)
}

/// Rows per block so that one block's working set fits the budget.
fn block_rows(cols: usize, rows: usize, bytes_per_cell: u64, max_memory: Option<u64>) -> usize {
    let budget = max_memory.unwrap_or_else(|| {
        memory::available_memory_bytes()
            .map(|a| (a as f64 * memory::AVAILABLE_FRACTION) as u64)
            .unwrap_or(memory::FALLBACK_BUDGET_BYTES)
    });
    let per_row = (cols as u64).saturating_mul(bytes_per_cell).max(1);
    ((budget / per_row) as usize)
        .clamp(32, 2048)
        .min(rows.max(1))
}

/// One output file fed strip by strip from a channel.
struct Output {
    tx: SyncSender<Array2<f64>>,
    handle: JoinHandle<surtgis_core::Result<()>>,
    path: PathBuf,
}

fn spawn_output(path: PathBuf, config: StripWriterConfig) -> Output {
    let (tx, rx): (SyncSender<Array2<f64>>, Receiver<Array2<f64>>) = sync_channel(1);
    let p = path.clone();
    let handle = std::thread::spawn(move || {
        write_geotiff_streaming(&p, &config, |_, n| {
            let a = rx.recv().map_err(|_| {
                surtgis_core::Error::Other("block producer stopped before the last strip".into())
            })?;
            if a.nrows() != n {
                return Err(surtgis_core::Error::Other(format!(
                    "strip of {} rows where {n} were expected",
                    a.nrows()
                )));
            }
            Ok(a)
        })
    });
    Output { tx, handle, path }
}

/// The grid all blocks share, from the reference reader.
struct Grid {
    rows: usize,
    cols: usize,
    transform: surtgis_core::GeoTransform,
    crs: Option<surtgis_core::crs::CRS>,
}

impl Grid {
    fn of(r: &StripReader) -> Self {
        Self {
            rows: r.rows(),
            cols: r.cols(),
            transform: *r.transform(),
            crs: r.crs().cloned(),
        }
    }

    /// Rows `b0..b1` read from `reader` as a raster on this grid.
    fn block(&self, reader: &mut StripReader, b0: usize, b1: usize) -> Result<Raster<f64>> {
        let a = reader.read_rows(b0, b1 - b0).context("block read failed")?;
        let mut r = Raster::from_array(a);
        let mut gt = self.transform;
        gt.origin_y += b0 as f64 * gt.pixel_height;
        r.set_transform(gt);
        r.set_crs(self.crs.clone());
        r.set_nodata(reader.nodata());
        Ok(r)
    }

    /// Error unless `other` is on exactly this grid.
    fn require_same(&self, other: &StripReader, path: &Path) -> Result<()> {
        let o = other.transform();
        let t = &self.transform;
        let tol = 1e-6 * t.pixel_width.abs();
        let same = other.rows() == self.rows
            && other.cols() == self.cols
            && (o.origin_x - t.origin_x).abs() < tol
            && (o.origin_y - t.origin_y).abs() < tol
            && (o.pixel_width - t.pixel_width).abs() < tol
            && (o.pixel_height - t.pixel_height).abs() < tol
            && other.crs().and_then(|c| c.epsg()) == self.crs.as_ref().and_then(|c| c.epsg());
        if !same {
            bail!(
                "{} is not on the grid of the first DEM; the block path needs aligned rasters: \
                 resample it first (surtgis resample --reference <first DEM> …)",
                path.display()
            );
        }
        Ok(())
    }
}

/// Output files of a derivative, opened as streaming writers.
fn open_outputs(
    outdir: &Path,
    derivative: &Derivative,
    grid: &Grid,
    strip_rows: usize,
    compress: bool,
) -> Result<Vec<(&'static str, Output)>> {
    std::fs::create_dir_all(outdir)
        .with_context(|| format!("cannot create {}", outdir.display()))?;
    let mean = if matches!(derivative, Derivative::Streams { .. }) {
        "probability"
    } else {
        "mean"
    };
    let mut names = vec![mean, "sd", "count"];
    if !derivative.is_circular() {
        names.extend(["min", "max"]);
    }
    Ok(names
        .into_iter()
        .map(|suffix| {
            let config = StripWriterConfig {
                rows: grid.rows,
                cols: grid.cols,
                transform: grid.transform,
                crs: grid.crs.clone(),
                nodata: Some(f64::NAN),
                compress,
                rows_per_strip: strip_rows as u32,
            };
            let path = outdir.join(format!("{}_{suffix}.tif", derivative.name()));
            (suffix, spawn_output(path, config))
        })
        .collect())
}

fn send(outputs: &[(&'static str, Output)], s: UncertaintyStats) -> Result<()> {
    for (suffix, out) in outputs {
        let r = match *suffix {
            "mean" | "probability" => &s.mean,
            "sd" => &s.sd,
            "count" => &s.count,
            "min" => &s.min,
            _ => &s.max,
        };
        if out.tx.send(r.data().clone()).is_err() {
            // The writer failed; its error surfaces in `finish`.
            break;
        }
    }
    Ok(())
}

fn finish(outputs: Vec<(&'static str, Output)>) -> Result<()> {
    let mut first_err = None;
    for (_, out) in outputs {
        drop(out.tx);
        let res = out
            .handle
            .join()
            .map_err(|_| anyhow::anyhow!("writer thread panicked"))?;
        match res {
            Ok(()) => println!("  {}", out.path.display()),
            Err(e) if first_err.is_none() => {
                first_err = Some(anyhow::anyhow!("{}: {e}", out.path.display()))
            }
            Err(_) => {}
        }
    }
    first_err.map_or(Ok(()), Err)
}

/// Monte Carlo by blocks. `sd_map` (if any) must be on the DEM's grid.
#[allow(clippy::too_many_arguments)]
pub fn monte_carlo_blocks(
    input: &Path,
    sd_map: Option<&Path>,
    outdir: &Path,
    derivative: &Derivative,
    params: &MonteCarloParams,
    max_memory: Option<u64>,
    compress: bool,
) -> Result<()> {
    let halo = derivative
        .halo()
        .context("this derivative cannot be computed by blocks")?;
    let mut reader = StripReader::open(input).context("cannot open the DEM")?;
    let grid = Grid::of(&reader);
    let mut sd_reader = match sd_map {
        Some(p) => {
            let r = StripReader::open(p).context("cannot open --rmse-raster")?;
            grid.require_same(&r, p)?;
            Some(r)
        }
        None => None,
    };
    let strip = block_rows(grid.cols, grid.rows, MC_BYTES_PER_CELL, max_memory);
    let n_blocks = grid.rows.div_ceil(strip);
    eprintln!(
        "  {} blocks of {strip} rows × {} columns",
        n_blocks, grid.cols
    );
    let outputs = open_outputs(outdir, derivative, &grid, strip, compress)?;
    let pb = indicatif::ProgressBar::new((n_blocks * params.realizations) as u64);
    pb.set_style(
        indicatif::ProgressStyle::default_bar()
            .template("{bar:40.green} {pos}/{len} block realizations ({eta})")
            .unwrap(),
    );
    let mut run = || -> Result<()> {
        let mut r0 = 0;
        while r0 < grid.rows {
            let r1 = (r0 + strip).min(grid.rows);
            let (b0, b1) = (r0.saturating_sub(halo), (r1 + halo).min(grid.rows));
            let block = grid.block(&mut reader, b0, b1)?;
            let mut p = params.clone();
            p.sd_map = match &mut sd_reader {
                Some(r) => Some(grid.block(r, b0, b1)?),
                None => None,
            };
            let mut tick = |_k: usize| pb.inc(1);
            let stats = monte_carlo_block(
                &block,
                b0,
                r0 - b0,
                r1 - r0,
                derivative,
                &p,
                Some(&mut tick),
            )
            .context("Monte Carlo failed")?;
            send(&outputs, stats)?;
            r0 = r1;
        }
        Ok(())
    };
    let res = run();
    pb.finish_and_clear();
    let written = finish(outputs);
    res.and(written)
}

/// Ensemble by blocks. Every member must be on the first DEM's grid;
/// `convert(block, member_index)` may change a member block's heights
/// (vertical datum) before it is used.
pub fn ensemble_blocks(
    inputs: &[PathBuf],
    outdir: &Path,
    derivative: &Derivative,
    max_memory: Option<u64>,
    compress: bool,
    convert: &dyn Fn(Raster<f64>, usize) -> Result<Raster<f64>>,
) -> Result<()> {
    let halo = derivative
        .halo()
        .context("this derivative cannot be computed by blocks")?;
    let mut readers = inputs
        .iter()
        .map(|p| StripReader::open(p).with_context(|| format!("cannot open {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let grid = Grid::of(&readers[0]);
    for (r, p) in readers.iter().zip(inputs).skip(1) {
        grid.require_same(r, p)?;
    }
    let per_cell = 8 * inputs.len() as u64 + 80;
    let strip = block_rows(grid.cols, grid.rows, per_cell, max_memory);
    let n_blocks = grid.rows.div_ceil(strip);
    eprintln!(
        "  {} blocks of {strip} rows × {} columns",
        n_blocks, grid.cols
    );
    let outputs = open_outputs(outdir, derivative, &grid, strip, compress)?;
    let pb = indicatif::ProgressBar::new(n_blocks as u64);
    let mut run = || -> Result<()> {
        let mut r0 = 0;
        while r0 < grid.rows {
            let r1 = (r0 + strip).min(grid.rows);
            let (b0, b1) = (r0.saturating_sub(halo), (r1 + halo).min(grid.rows));
            let mut blocks = Vec::with_capacity(readers.len());
            for (i, r) in readers.iter_mut().enumerate() {
                blocks.push(convert(grid.block(r, b0, b1)?, i)?);
            }
            let refs: Vec<&Raster<f64>> = blocks.iter().collect();
            let stats = dem_ensemble_block(&refs, r0 - b0, r1 - r0, derivative)
                .context("Ensemble failed")?;
            send(&outputs, stats)?;
            pb.inc(1);
            r0 = r1;
        }
        Ok(())
    };
    let res = run();
    pb.finish_and_clear();
    let written = finish(outputs);
    res.and(written)
}
