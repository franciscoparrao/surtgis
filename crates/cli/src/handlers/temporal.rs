//! Handler for temporal analysis subcommands.

use anyhow::{Context, Result};
use std::path::PathBuf;
use std::time::Instant;

use surtgis_algorithms::imagery::{RasterDiffParams, raster_difference};
use surtgis_algorithms::temporal::{
    AnomalyMethod, PhenologyParams, TheilSenTrend, linear_trend, mann_kendall_with_times,
    reduce_temporal, sens_slope_with_times, temporal_anomaly, temporal_percentile, temporal_stats,
    vegetation_phenology,
};

use crate::commands::TemporalCommands;
use crate::helpers::{done, read_dem, write_result};

pub fn handle(cmd: TemporalCommands, compress: bool) -> Result<()> {
    match cmd {
        TemporalCommands::Stats {
            input,
            outdir,
            stats,
        } => handle_stats(input, outdir, stats, compress),
        TemporalCommands::Trend {
            input,
            outdir,
            method,
            times,
        } => handle_trend(input, outdir, method, times, compress),
        TemporalCommands::Change {
            before,
            after,
            output,
            decrease_threshold,
            increase_threshold,
        } => handle_change(
            before,
            after,
            output,
            decrease_threshold,
            increase_threshold,
            compress,
        ),
        TemporalCommands::Anomaly {
            reference,
            target,
            outdir,
            method,
        } => handle_anomaly(reference, target, outdir, method, compress),
        TemporalCommands::Phenology {
            input,
            outdir,
            doys,
            threshold,
            smooth,
        } => handle_phenology(input, outdir, doys, threshold, smooth, compress),
    }
}

fn load_raster_stack(paths: &[PathBuf]) -> Result<Vec<surtgis_core::Raster<f64>>> {
    println!("Loading {} rasters...", paths.len());
    let mut rasters = Vec::with_capacity(paths.len());
    for (i, path) in paths.iter().enumerate() {
        let r = read_dem(path)
            .with_context(|| format!("Failed to read raster {}: {}", i, path.display()))?;
        rasters.push(r);
    }
    Ok(rasters)
}

fn parse_times(times_str: &str) -> Result<Vec<f64>> {
    times_str
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .with_context(|| format!("invalid time value: '{}'", s))
        })
        .collect()
}

fn handle_stats(
    input: Vec<PathBuf>,
    outdir: PathBuf,
    stats_str: String,
    compress: bool,
) -> Result<()> {
    let rasters = load_raster_stack(&input)?;
    let refs: Vec<&surtgis_core::Raster<f64>> = rasters.iter().collect();

    std::fs::create_dir_all(&outdir)?;
    let start = Instant::now();

    let requested: Vec<&str> = stats_str.split(',').map(|s| s.trim()).collect();

    // Use single-pass temporal_stats for the common ones
    let has_basic = requested
        .iter()
        .any(|s| matches!(*s, "mean" | "std" | "min" | "max" | "count"));

    if has_basic {
        println!("Computing temporal statistics...");
        let ts = temporal_stats(&refs).context("temporal_stats failed")?;

        for stat_name in &requested {
            let (raster, name) = match *stat_name {
                "mean" => (Some(&ts.mean), "mean"),
                "std" => (Some(&ts.std), "std"),
                "min" => (Some(&ts.min), "min"),
                "max" => (Some(&ts.max), "max"),
                "count" => (Some(&ts.count), "count"),
                _ => (None, *stat_name),
            };
            if let Some(r) = raster {
                let path = outdir.join(format!("{}.tif", name));
                write_result(r, &path, compress)?;
                println!("  {} → {}", name, path.display());
            }
        }
    }

    // Handle percentiles
    for stat_name in &requested {
        if stat_name.starts_with('p') {
            if let Ok(pct) = stat_name[1..].parse::<f64>() {
                println!("Computing percentile {}...", pct);
                let r = temporal_percentile(&refs, pct)
                    .with_context(|| format!("percentile {} failed", pct))?;
                let path = outdir.join(format!("p{}.tif", pct as u32));
                write_result(&r, &path, compress)?;
                println!("  p{} → {}", pct as u32, path.display());
            }
        }
    }

    done("Temporal statistics", &outdir, start.elapsed());
    Ok(())
}

fn handle_trend(
    input: Vec<PathBuf>,
    outdir: PathBuf,
    method: String,
    times_str: Option<String>,
    compress: bool,
) -> Result<()> {
    let rasters = load_raster_stack(&input)?;
    let times = times_str.as_ref().map(|s| parse_times(s)).transpose()?;

    std::fs::create_dir_all(&outdir)?;
    let start = Instant::now();

    match method.as_str() {
        "linear" | "ols" => {
            let refs: Vec<&surtgis_core::Raster<f64>> = rasters.iter().collect();
            println!("Computing linear trend (OLS)...");
            let result = linear_trend(&refs, times.as_deref()).context("linear_trend failed")?;

            let slope_path = outdir.join("slope.tif");
            let intercept_path = outdir.join("intercept.tif");
            let r2_path = outdir.join("r_squared.tif");
            let pval_path = outdir.join("p_value.tif");

            write_result(&result.slope, &slope_path, compress)?;
            write_result(&result.intercept, &intercept_path, compress)?;
            write_result(&result.r_squared, &r2_path, compress)?;
            write_result(&result.p_value, &pval_path, compress)?;

            println!("  slope     → {}", slope_path.display());
            println!("  intercept → {}", intercept_path.display());
            println!("  R²        → {}", r2_path.display());
            println!("  p-value   → {}", pval_path.display());
        }
        "mann-kendall" | "mk" => {
            let refs: Vec<&surtgis_core::Raster<f64>> = rasters.iter().collect();
            println!("Computing Mann-Kendall trend test...");
            // --times feeds Sen's slope (units become "per unit of times");
            // S/tau/p are rank statistics and don't depend on the spacing.
            let result =
                mann_kendall_with_times(&refs, times.as_deref()).context("mann_kendall failed")?;

            let tau_path = outdir.join("tau.tif");
            let pval_path = outdir.join("p_value.tif");
            let trend_path = outdir.join("trend.tif");
            let sens_path = outdir.join("sens_slope.tif");

            write_result(&result.tau, &tau_path, compress)?;
            write_result(&result.p_value, &pval_path, compress)?;
            write_result(&result.trend, &trend_path, compress)?;
            write_result(&result.sens_slope, &sens_path, compress)?;

            println!("  tau        → {}", tau_path.display());
            println!("  p-value    → {}", pval_path.display());
            println!(
                "  trend      → {} (1=up, 0=none, -1=down)",
                trend_path.display()
            );
            println!("  Sen's slope → {}", sens_path.display());
        }
        "sens" | "sens-slope" => {
            let refs: Vec<&surtgis_core::Raster<f64>> = rasters.iter().collect();
            println!("Computing Sen's slope...");
            let result =
                sens_slope_with_times(&refs, times.as_deref()).context("sens_slope failed")?;
            let path = outdir.join("sens_slope.tif");
            write_result(&result, &path, compress)?;
            println!("  Sen's slope → {}", path.display());
        }
        "theil-sen" | "streaming" => {
            // Demonstrates the streaming CubeSource reducer end-to-end over
            // a local dated GeoTIFF stack — no STAC needed (SPEC_SURTGIS_
            // TEMPORAL_STREAMING.md §6: it runs over any CubeSource). RAM is
            // bounded by chunk_rows, not by the number of input rasters.
            println!("Computing Theil-Sen trend (streaming reducer, chunked)...");
            let slope = theil_sen_streaming(rasters, times.as_deref())?;
            let slope_path = outdir.join("slope.tif");
            write_result(&slope, &slope_path, compress)?;
            println!("  slope (Theil-Sen) → {}", slope_path.display());
        }
        _ => anyhow::bail!(
            "unknown trend method: '{}'. Use: linear, mann-kendall, sens, theil-sen",
            method
        ),
    }

    done("Trend analysis", &outdir, start.elapsed());
    Ok(())
}

/// Integer cube ticks per unit of the user's `--times` (micro-units). The
/// streaming `Cube` stores times as `i64`, so fractional times such as
/// `2019.25` are scaled up before building the cube.
const THEIL_SEN_TICKS_PER_UNIT: f64 = 1_000_000.0;

/// Theil-Sen slope through the streaming `CubeSource` reducer, in value units
/// per unit of `times` (the same units as `sens_slope_with_times`).
///
/// `times` are converted to integer ticks (`THEIL_SEN_TICKS_PER_UNIT` per
/// unit) for the cube; the reducer's slope is per tick, so it is scaled back
/// by the same factor. Since the Theil-Sen slope is a median of pairwise
/// ratios, multiplying every time difference by a positive constant divides
/// the median by that constant, so the rescale is exact apart from rounding
/// each time to 1e-6 units.
fn theil_sen_streaming(
    rasters: Vec<surtgis_core::Raster<f64>>,
    times: Option<&[f64]>,
) -> Result<surtgis_core::Raster<f64>> {
    let n = rasters.len();
    let (time_ticks, scale): (Vec<i64>, f64) = match times {
        Some(t) => {
            if t.len() != n {
                anyhow::bail!(
                    "--times has {} values but {} input rasters were given",
                    t.len(),
                    n
                );
            }
            let limit = i64::MAX as f64 / THEIL_SEN_TICKS_PER_UNIT / 2.0;
            let mut ticks = Vec::with_capacity(n);
            for &v in t {
                if !v.is_finite() || v.abs() > limit {
                    anyhow::bail!("--times value {} is not finite or too large", v);
                }
                ticks.push((v * THEIL_SEN_TICKS_PER_UNIT).round() as i64);
            }
            for (i, pair) in ticks.windows(2).enumerate() {
                if pair[1] <= pair[0] {
                    anyhow::bail!(
                        "--times must be strictly increasing with steps of at least 1e-6 \
                         (got {} then {})",
                        t[i],
                        t[i + 1]
                    );
                }
            }
            (ticks, THEIL_SEN_TICKS_PER_UNIT)
        }
        None => ((0..n as i64).collect(), 1.0),
    };
    let cube = surtgis_core::Cube::from_slices(time_ticks, vec!["value".to_string()], rasters)
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    let mut outputs =
        reduce_temporal(&cube, &TheilSenTrend, 256).map_err(|e| anyhow::anyhow!("{}", e))?;
    let mut slope = outputs.swap_remove(0);
    if scale != 1.0 {
        // NaN (no-data / too few samples) stays NaN.
        slope.data_mut().mapv_inplace(|v| v * scale);
    }
    Ok(slope)
}

fn handle_change(
    before: PathBuf,
    after: PathBuf,
    output: PathBuf,
    decrease_threshold: f64,
    increase_threshold: f64,
    compress: bool,
) -> Result<()> {
    let before_r = read_dem(&before)?;
    let after_r = read_dem(&after)?;

    let start = Instant::now();
    println!("Computing change detection...");

    let params = RasterDiffParams {
        decrease_threshold,
        increase_threshold,
    };
    let (diff, cat) =
        raster_difference(&before_r, &after_r, params).context("raster_difference failed")?;

    // Write difference raster
    write_result(&diff, &output, compress)?;

    // Write categorical raster alongside
    let cat_path = output.with_file_name(format!(
        "{}_categorical.tif",
        output.file_stem().unwrap_or_default().to_string_lossy()
    ));
    write_result(&cat, &cat_path, compress)?;

    println!("  difference  → {}", output.display());
    println!(
        "  categorical → {} (1=decrease, 2=stable, 3=increase)",
        cat_path.display()
    );

    done("Change detection", &output, start.elapsed());
    Ok(())
}

fn handle_anomaly(
    reference: Vec<PathBuf>,
    target: Vec<PathBuf>,
    outdir: PathBuf,
    method_str: String,
    compress: bool,
) -> Result<()> {
    let ref_rasters = load_raster_stack(&reference)?;
    let tgt_rasters = load_raster_stack(&target)?;
    let ref_refs: Vec<&surtgis_core::Raster<f64>> = ref_rasters.iter().collect();
    let tgt_refs: Vec<&surtgis_core::Raster<f64>> = tgt_rasters.iter().collect();

    let method = AnomalyMethod::from_str(&method_str).map_err(|e| anyhow::anyhow!("{}", e))?;

    std::fs::create_dir_all(&outdir)?;
    let start = Instant::now();

    println!(
        "Computing anomaly ({:?}) with {} reference, {} target rasters...",
        method,
        ref_rasters.len(),
        tgt_rasters.len()
    );

    let results =
        temporal_anomaly(&ref_refs, &tgt_refs, method).map_err(|e| anyhow::anyhow!("{}", e))?;

    for (i, result) in results.iter().enumerate() {
        let name = target[i]
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("anomaly_{}", i));
        let path = outdir.join(format!("{}_anomaly.tif", name));
        write_result(result, &path, compress)?;
        println!("  {} → {}", name, path.display());
    }

    done("Anomaly detection", &outdir, start.elapsed());
    Ok(())
}

fn handle_phenology(
    input: Vec<PathBuf>,
    outdir: PathBuf,
    doys_str: Option<String>,
    threshold: f64,
    smooth: usize,
    compress: bool,
) -> Result<()> {
    let rasters = load_raster_stack(&input)?;
    let refs: Vec<&surtgis_core::Raster<f64>> = rasters.iter().collect();

    let doys = doys_str.as_ref().map(|s| parse_times(s)).transpose()?;

    let params = PhenologyParams {
        threshold,
        smooth_window: if smooth % 2 == 1 { smooth } else { smooth + 1 },
    };

    std::fs::create_dir_all(&outdir)?;
    let start = Instant::now();

    println!(
        "Extracting vegetation phenology ({} time steps, threshold={:.2})...",
        rasters.len(),
        threshold
    );

    let result = vegetation_phenology(&refs, doys.as_deref(), &params)
        .map_err(|e| anyhow::anyhow!("{}", e))?;

    let outputs = [
        (&result.sos, "sos", "Start of Season"),
        (&result.eos, "eos", "End of Season"),
        (&result.peak, "peak", "Peak value"),
        (&result.peak_time, "peak_time", "Peak time"),
        (&result.amplitude, "amplitude", "Amplitude"),
        (&result.season_length, "season_length", "Season length"),
    ];

    for (raster, name, desc) in &outputs {
        let path = outdir.join(format!("{}.tif", name));
        write_result(raster, &path, compress)?;
        println!("  {} ({}) → {}", name, desc, path.display());
    }

    done("Phenology", &outdir, start.elapsed());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use surtgis_core::Raster;

    /// A 3×4 stack whose pixel (r, c) follows `v = a + b·(t − t0)` with a
    /// per-pixel rate `b`, plus one NaN pixel at one date.
    fn stack(times: &[f64]) -> Vec<Raster<f64>> {
        times
            .iter()
            .enumerate()
            .map(|(k, &t)| {
                let mut a = Array2::from_shape_fn((3, 4), |(r, c)| {
                    let rate = 0.5 + r as f64 - 0.25 * c as f64;
                    10.0 + rate * (t - times[0])
                });
                if k == 1 {
                    a[[2, 3]] = f64::NAN;
                }
                Raster::from_array(a)
            })
            .collect()
    }

    fn assert_same(streaming: &Raster<f64>, in_memory: &Raster<f64>) {
        for (s, m) in streaming.data().iter().zip(in_memory.data().iter()) {
            if m.is_nan() {
                assert!(s.is_nan(), "expected NaN, got {s}");
            } else {
                assert!(
                    (s - m).abs() <= 1e-9 * m.abs().max(1.0),
                    "theil-sen {s} != sens {m}"
                );
            }
        }
    }

    #[test]
    fn theil_sen_matches_sens_with_fractional_year_times() {
        let times = [2018.5, 2019.25, 2020.0, 2021.75, 2023.1];
        let refs_owned = stack(&times);
        let refs: Vec<&Raster<f64>> = refs_owned.iter().collect();
        let sens = sens_slope_with_times(&refs, Some(&times)).unwrap();
        let streaming = theil_sen_streaming(stack(&times), Some(&times)).unwrap();
        assert_same(&streaming, &sens);
        // Pixel (0, 0) has rate 0.5 units per year.
        assert!((streaming.data()[[0, 0]] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn theil_sen_matches_sens_with_epoch_like_times() {
        // Large absolute times (Unix seconds) must not overflow the ticks.
        let times = [1.6e9, 1.6e9 + 86_400.0, 1.6e9 + 3.0 * 86_400.0];
        let refs_owned = stack(&times);
        let refs: Vec<&Raster<f64>> = refs_owned.iter().collect();
        let sens = sens_slope_with_times(&refs, Some(&times)).unwrap();
        let streaming = theil_sen_streaming(stack(&times), Some(&times)).unwrap();
        assert_same(&streaming, &sens);
    }

    #[test]
    fn theil_sen_matches_sens_without_times() {
        let idx = [0.0, 1.0, 2.0, 3.0];
        let refs_owned = stack(&idx);
        let refs: Vec<&Raster<f64>> = refs_owned.iter().collect();
        let sens = sens_slope_with_times(&refs, None).unwrap();
        let streaming = theil_sen_streaming(stack(&idx), None).unwrap();
        assert_same(&streaming, &sens);
    }

    #[test]
    fn theil_sen_rejects_times_closer_than_tick() {
        let times = [2020.0, 2020.0000001, 2021.0];
        let err = theil_sen_streaming(stack(&times), Some(&times)).unwrap_err();
        assert!(err.to_string().contains("strictly increasing"), "{err}");
    }

    #[test]
    fn theil_sen_rejects_times_length_mismatch() {
        let err = theil_sen_streaming(stack(&[0.0, 1.0, 2.0]), Some(&[0.0, 1.0])).unwrap_err();
        assert!(err.to_string().contains("--times has 2 values"), "{err}");
    }
}
