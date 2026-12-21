//! `surtgis uncertainty`: uncertainty of DEM derivatives by Monte Carlo
//! over correlated error fields, or over an ensemble of DEMs.

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::time::Instant;

use surtgis_algorithms::dem_uncertainty::{
    Derivative, ErrorComponent, ErrorModel, MonteCarloParams, UncertaintyStats, dem_ensemble,
    monte_carlo,
};
use surtgis_algorithms::terrain::CurvatureType;
use surtgis_core::Raster;

use crate::commands::UncertaintyCommands;
use crate::helpers::{done, read_dem, spinner, write_result};

pub fn handle(
    cmd: UncertaintyCommands,
    compress: bool,
    streaming: bool,
    max_memory: Option<u64>,
) -> Result<()> {
    match cmd {
        UncertaintyCommands::MonteCarlo {
            input,
            outdir,
            derivative,
            threshold,
            rmse,
            range,
            error,
            rmse_raster,
            realizations,
            seed,
        } => {
            let derivative = parse_derivative(&derivative, threshold)?;
            let model = error_model(rmse, range, &error, rmse_raster.is_some())?;
            if crate::handlers::uncertainty_blocks::use_blocks(
                &input,
                &derivative,
                crate::handlers::uncertainty_blocks::MC_BYTES_PER_CELL,
                streaming,
                max_memory,
            )? {
                let start = Instant::now();
                crate::handlers::uncertainty_blocks::monte_carlo_blocks(
                    &input,
                    rmse_raster.as_deref(),
                    &outdir,
                    &derivative,
                    &MonteCarloParams {
                        error: model,
                        realizations,
                        seed,
                        sd_map: None,
                    },
                    max_memory,
                    compress,
                )?;
                done("Monte Carlo uncertainty (blocks)", &outdir, start.elapsed());
                return Ok(());
            }
            let dem = read_dem(&input)?;
            let sd_map = match &rmse_raster {
                Some(p) => Some(align_to(&read_dem(p)?, &dem, p)?),
                None => None,
            };
            let start = Instant::now();
            let pb = indicatif::ProgressBar::new(realizations as u64);
            pb.set_style(
                indicatif::ProgressStyle::default_bar()
                    .template("{bar:40.green} {pos}/{len} realizations ({eta})")
                    .unwrap(),
            );
            let mut tick = |_k: usize| pb.inc(1);
            let stats = monte_carlo(
                &dem,
                &derivative,
                &MonteCarloParams {
                    error: model.clone(),
                    realizations,
                    seed,
                    sd_map,
                },
                Some(&mut tick),
            )
            .context("Monte Carlo failed")?;
            pb.finish_and_clear();
            let parts: Vec<String> = if let Some(p) = &rmse_raster {
                let total = model.total_sd();
                let shape: Vec<String> = model
                    .components
                    .iter()
                    .map(|c| {
                        format!(
                            "{:.0} % range {} m",
                            100.0 * (c.sd / total).powi(2),
                            c.range
                        )
                    })
                    .collect();
                vec![format!(
                    "sd per cell from {}, correlation {}",
                    p.display(),
                    shape.join(" + ")
                )]
            } else {
                model
                    .components
                    .iter()
                    .map(|c| format!("sd {} m, range {} m", c.sd, c.range))
                    .collect()
            };
            println!(
                "{} over {realizations} realizations (seed {seed}); error: {}",
                derivative.name(),
                parts.join(" + ")
            );
            write_stats(&stats, &outdir, &derivative, compress)?;
            done("Monte Carlo uncertainty", &outdir, start.elapsed());
        }
        UncertaintyCommands::FitError {
            input,
            output,
            points,
            z_field,
            reference,
            slope_bins,
            max_lag,
            report,
            bin_by,
            by_bins,
        } => fit_error(
            &input,
            &output,
            points.as_deref(),
            &z_field,
            reference.as_deref(),
            slope_bins,
            max_lag,
            report.as_deref(),
            bin_by.as_deref(),
            by_bins,
            compress,
        )?,
        UncertaintyCommands::Ensemble {
            inputs,
            outdir,
            derivative,
            threshold,
            datums,
        } => {
            if inputs.len() < 2 {
                bail!("an ensemble needs at least 2 DEMs");
            }
            let datums: Option<Vec<String>> = datums.map(|d| {
                d.split(',')
                    .map(|s| s.trim().to_string())
                    .collect::<Vec<_>>()
            });
            if let Some(d) = &datums {
                if d.len() != inputs.len() {
                    bail!(
                        "--datums lists {} datums for {} DEMs (one per input, in order)",
                        d.len(),
                        inputs.len()
                    );
                }
            }
            let derivative = parse_derivative(&derivative, threshold)?;
            let start = Instant::now();
            if crate::handlers::uncertainty_blocks::use_blocks(
                &inputs[0],
                &derivative,
                8 * inputs.len() as u64 + 80,
                streaming,
                max_memory,
            )? {
                let convert = |b: Raster<f64>, i: usize| -> Result<Raster<f64>> {
                    match &datums {
                        Some(d) if i > 0 => to_datum_of_first(&b, &d[i], &d[0], &inputs[i]),
                        _ => Ok(b),
                    }
                };
                crate::handlers::uncertainty_blocks::ensemble_blocks(
                    &inputs,
                    &outdir,
                    &derivative,
                    max_memory,
                    compress,
                    &convert,
                )?;
                done(
                    "DEM ensemble uncertainty (blocks)",
                    &outdir,
                    start.elapsed(),
                );
                return Ok(());
            }
            let reference = read_dem(&inputs[0])?;
            let mut members = vec![];
            for (i, path) in inputs.iter().enumerate().skip(1) {
                let dem = read_dem(path)?;
                let aligned = align_to(&dem, &reference, path)?;
                members.push(match &datums {
                    Some(d) => to_datum_of_first(&aligned, &d[i], &d[0], path)?,
                    None => aligned,
                });
            }
            if datums.is_none() {
                eprintln!(
                    "  note: no --datums given; DEMs on different vertical datums (Copernicus \
                     EGM2008, NASADEM/ALOS/GEM-15 EGM96) differ by a smooth offset"
                );
            }
            let mut all: Vec<&Raster<f64>> = vec![&reference];
            all.extend(members.iter());
            let pb = spinner(&format!("{} on {} DEMs...", derivative.name(), all.len()));
            let stats = dem_ensemble(&all, &derivative).context("Ensemble failed")?;
            pb.finish_and_clear();
            println!(
                "{} over {} DEMs on the grid of {}",
                derivative.name(),
                all.len(),
                inputs[0].display()
            );
            write_stats(&stats, &outdir, &derivative, compress)?;
            done("DEM ensemble uncertainty", &outdir, start.elapsed());
        }
    }
    Ok(())
}

/// `dem` on the grid of `reference`: unchanged when already aligned,
/// otherwise warped (bilinear) into it, reprojecting if the CRS differs.
fn align_to(dem: &Raster<f64>, reference: &Raster<f64>, path: &Path) -> Result<Raster<f64>> {
    if surtgis_core::raster::check_aligned(&[reference, dem]).is_ok() {
        return Ok(dem.clone());
    }
    #[cfg(feature = "projections")]
    {
        use surtgis_core::warp::{GridSpec, Resampling, Transformer, warp};
        let epsg = |r: &Raster<f64>, what: &Path| {
            r.crs()
                .and_then(|c| c.epsg())
                .with_context(|| format!("{}: no EPSG code to align it", what.display()))
        };
        let (rows, cols) = reference.shape();
        let grid = GridSpec {
            transform: *reference.transform(),
            rows,
            cols,
            epsg: epsg(reference, Path::new("reference DEM"))?,
        };
        let tf = Transformer::new(epsg(dem, path)?, grid.epsg)
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let mut src = dem.clone();
        if let Some(nd) = src.nodata().filter(|v| !v.is_nan()) {
            src.data_mut()
                .mapv_inplace(|v| if v == nd { f64::NAN } else { v });
            src.set_nodata(Some(f64::NAN));
        }
        let out = warp(&[src], dem.transform(), &tf, &grid, Resampling::Bilinear)
            .map_err(|e| anyhow::anyhow!("{}: warp failed: {e}", path.display()))?;
        eprintln!(
            "  {}: resampled (bilinear) onto the reference grid",
            path.display()
        );
        Ok(out.into_iter().next().expect("one band"))
    }
    #[cfg(not(feature = "projections"))]
    bail!(
        "{} is not on the grid of the reference DEM; resample it first \
         (this build has no `projections` feature)",
        path.display()
    )
}

fn parse_derivative(name: &str, threshold: f64) -> Result<Derivative> {
    Ok(match name.to_ascii_lowercase().replace('_', "-").as_str() {
        "elevation" => Derivative::Elevation,
        "slope" => Derivative::Slope,
        "aspect" => Derivative::Aspect,
        "curvature" | "curvature-general" => Derivative::Curvature(CurvatureType::General),
        "curvature-profile" => Derivative::Curvature(CurvatureType::Profile),
        "curvature-plan" => Derivative::Curvature(CurvatureType::Plan),
        "flow-acc" | "flow-accumulation" => Derivative::FlowAccumulationLog10,
        "streams" => Derivative::Streams { threshold },
        "twi" => Derivative::Twi,
        "hand" => Derivative::Hand { threshold },
        other => bail!(
            "unknown derivative '{other}': elevation, slope, aspect, curvature-general, \
             curvature-profile, curvature-plan, flow-acc, streams, twi, hand"
        ),
    })
}

/// The error model from `--rmse/--range` and repeatable `--error sd=..,range=..`;
/// with an sd raster, only the correlation structure.
fn error_model(
    rmse: Option<f64>,
    range: f64,
    extra: &[String],
    has_sd_map: bool,
) -> Result<ErrorModel> {
    let mut components = vec![];
    if let Some(sd) = rmse {
        components.push(ErrorComponent { sd, range });
    }
    for spec in extra {
        let (mut sd, mut rg) = (None, 0.0);
        for kv in spec.split(',') {
            let (k, v) = kv
                .split_once('=')
                .with_context(|| format!("--error '{spec}': expected sd=<m>,range=<m>"))?;
            let v: f64 = v
                .trim()
                .parse()
                .with_context(|| format!("--error '{spec}': '{v}' is not a number"))?;
            match k.trim() {
                "sd" | "rmse" => sd = Some(v),
                "range" => rg = v,
                k => bail!("--error '{spec}': unknown key '{k}' (sd, range)"),
            }
        }
        components.push(ErrorComponent {
            sd: sd.with_context(|| format!("--error '{spec}': missing sd=<m>"))?,
            range: rg,
        });
    }
    if components.is_empty() && has_sd_map {
        // Magnitude from the raster; one component gives the correlation.
        components.push(ErrorComponent { sd: 1.0, range });
    }
    if components.is_empty() {
        bail!("give the DEM error with --rmse <m> [--range <m>] and/or --error sd=<m>,range=<m>");
    }
    Ok(ErrorModel { components })
}

fn write_stats(
    s: &UncertaintyStats,
    outdir: &PathBuf,
    derivative: &Derivative,
    compress: bool,
) -> Result<()> {
    std::fs::create_dir_all(outdir)
        .with_context(|| format!("cannot create {}", outdir.display()))?;
    let name = derivative.name();
    let mean_name = if matches!(derivative, Derivative::Streams { .. }) {
        "probability"
    } else {
        "mean"
    };
    let mut files = vec![(mean_name, &s.mean), ("sd", &s.sd), ("count", &s.count)];
    if !derivative.is_circular() {
        files.push(("min", &s.min));
        files.push(("max", &s.max));
    }
    for (suffix, r) in files {
        let path = outdir.join(format!("{name}_{suffix}.tif"));
        write_result(r, &path, compress)?;
        println!("  {}", path.display());
    }
    Ok(())
}

/// Most reference-DEM cells turned into control points (a regular
/// lattice); more adds little to the fit and costs time.
const MAX_REFERENCE_POINTS: usize = 40_000;

#[allow(clippy::too_many_arguments)]
fn fit_error(
    input: &Path,
    output: &Path,
    points: Option<&Path>,
    z_field: &str,
    reference: Option<&Path>,
    slope_bins: usize,
    max_lag: Option<f64>,
    report: Option<&Path>,
    bin_by: Option<&Path>,
    by_bins: usize,
    compress: bool,
) -> Result<()> {
    use surtgis_algorithms::dem_uncertainty::{ErrorFitParams, fit_error_model};
    use surtgis_algorithms::interpolation::SamplePoint;
    let start = Instant::now();
    let dem = read_dem(&input.to_path_buf())?;
    let samples: Vec<SamplePoint> = match (points, reference) {
        (Some(p), None) => crate::handlers::interpolation::load_samples(p, z_field)?,
        (None, Some(r)) => {
            let refr = align_to(&read_dem(&r.to_path_buf())?, &dem, r)?;
            let (rows, cols) = refr.shape();
            let valid = refr.data().iter().filter(|v| v.is_finite()).count();
            let stride =
                ((valid as f64 / MAX_REFERENCE_POINTS as f64).sqrt().ceil() as usize).max(1);
            let gt = *refr.transform();
            let mut v = vec![];
            for i in (0..rows).step_by(stride) {
                for j in (0..cols).step_by(stride) {
                    let z = refr.data()[[i, j]];
                    if z.is_finite() {
                        let (x, y) = gt.pixel_to_geo(j, i);
                        v.push(SamplePoint { x, y, value: z });
                    }
                }
            }
            v
        }
        _ => bail!("give the control data with --points <file> or --reference <dem>"),
    };
    let bin_by_raster = match bin_by {
        Some(p) => Some(align_to(&read_dem(&p.to_path_buf())?, &dem, p)?),
        None => None,
    };
    let params = ErrorFitParams {
        slope_bins,
        max_lag,
        bin_by: bin_by_raster,
        by_bins,
        ..Default::default()
    };
    let pb = spinner(&format!(
        "Fitting the error model on {} points...",
        samples.len()
    ));
    let f = fit_error_model(&dem, &samples, &params).context("Error-model fit failed")?;
    pb.finish_and_clear();

    println!("Control points on valid DEM cells: {}", f.n_points);
    println!("Bias (median DEM − reference): {:+.3} m", f.bias);
    if f.bias.abs() > 0.5 * f.nmad {
        println!(
            "  note: the bias is large next to the dispersion; co-register or shift the DEM \
             first, Monte Carlo simulates zero-mean error"
        );
    }
    println!("NMAD (bias removed): {:.3} m", f.nmad);
    if let Some(p) = bin_by {
        println!(
            "sd = {:.3} + {:.3} · tan(slope) + {:.4} · x  [m]   x = {}  ({} slope × {} classes)",
            f.sd_intercept,
            f.sd_slope_coef,
            f.sd_by_coef,
            p.display(),
            slope_bins,
            by_bins
        );
        println!(
            "  rescaled ×{:.3} so that dh/sd has NMAD 1 over all points",
            f.scale
        );
        if f.dropped_no_by > 0 {
            println!(
                "  {} points dropped: no --bin-by value there",
                f.dropped_no_by
            );
        }
        println!(
            "  calibration by class of x (NMAD of dh/sd): look for even values across classes; all \
             below 1 is normal with heavy tails"
        );
        println!(
            "    {:>10}  {:>11}  {:>10}",
            "x", "with --bin-by", "slope only"
        );
        for ((x, z), (_, z1)) in f.calibration_by.iter().zip(&f.calibration_by_slope_only) {
            println!("    {x:10.3}  {z:13.2}  {z1:10.2}");
        }
    } else {
        println!(
            "sd = {:.3} + {:.3} · tan(slope)  [m]   (from {} slope classes)",
            f.sd_intercept,
            f.sd_slope_coef,
            f.bins.len()
        );
        for b in &f.bins {
            println!(
                "    slope {:5.1}°  NMAD {:.3} m  ({} pts)",
                b.slope_deg, b.nmad, b.count
            );
        }
        println!(
            "  rescaled ×{:.3} so that dh/sd has NMAD 1 over all points",
            f.scale
        );
    }
    let total: f64 = f.correlation.components.iter().map(|c| c.sd * c.sd).sum();
    let parts: Vec<String> = f
        .correlation
        .components
        .iter()
        .map(|c| {
            if c.range == 0.0 {
                format!("{:.0} % uncorrelated", 100.0 * c.sd * c.sd / total)
            } else {
                format!(
                    "{:.0} % correlated, range {:.0} m",
                    100.0 * c.sd * c.sd / total,
                    c.range
                )
            }
        })
        .collect();
    println!(
        "Standardized error: sill {:.2} = {}",
        f.variogram_fit.sill,
        parts.join(" + ")
    );
    write_result(&f.sd_map, &output.to_path_buf(), compress)?;
    let flags: Vec<String> = f
        .correlation
        .components
        .iter()
        .map(|c| format!("--error sd={:.4},range={:.0}", c.sd, c.range))
        .collect();
    println!(
        "\nUse it with:\n  surtgis uncertainty monte-carlo {} -o <outdir> -d <derivative> \\\n    --rmse-raster {} {}",
        input.display(),
        output.display(),
        flags.join(" ")
    );
    if let Some(r) = report {
        let json = serde_json::json!({
            "dem": input.display().to_string(),
            "n_points": f.n_points,
            "bias_m": f.bias,
            "nmad_m": f.nmad,
            "sd_model": {
                "formula": if bin_by.is_some() { "a + b * tan(slope) + c * x" } else { "a + b * tan(slope)" },
                "a_m": f.sd_intercept, "b_m": f.sd_slope_coef, "c": f.sd_by_coef,
                "x": bin_by.map(|p| p.display().to_string()),
                "fit_rmse_m": f.fit_rmse,
                "scale": f.scale,
                "calibration_by_x": f.calibration_by.iter().zip(&f.calibration_by_slope_only).map(|((x, z), (_, z1))| serde_json::json!({"x": x, "nmad_std": z, "nmad_std_slope_only": z1})).collect::<Vec<_>>(),
            },
            "bins": f.bins.iter().map(|b| serde_json::json!({
                "slope_deg": b.slope_deg, "x": if b.by_value.is_finite() { Some(b.by_value) } else { None },
                "nmad_m": b.nmad, "count": b.count})).collect::<Vec<_>>(),
            "correlation": f.correlation.components.iter().map(|c| serde_json::json!({
                "relative_sd": c.sd, "range_m": c.range})).collect::<Vec<_>>(),
            "variogram": {
                "model": "nugget + gaussian, gamma(h) = c0 + c (1 - exp(-3 h^2 / a^2))",
                "nugget": f.variogram_fit.nugget,
                "partial_sill": f.variogram_fit.partial_sill,
                "range_m": f.variogram_fit.range,
                "lags_m": f.variogram.lags,
                "semivariance": f.variogram.semivariance,
                "pairs": f.variogram.pair_counts,
            },
        });
        std::fs::write(r, serde_json::to_string_pretty(&json)?)
            .with_context(|| format!("cannot write {}", r.display()))?;
        println!("Report: {}", r.display());
    }
    done("Error-model fit", output, start.elapsed());
    Ok(())
}

/// Convert an ensemble member from its datum to the first DEM's.
#[cfg(all(feature = "cloud", feature = "projections"))]
fn to_datum_of_first(dem: &Raster<f64>, from: &str, to: &str, path: &Path) -> Result<Raster<f64>> {
    use surtgis_cloud::geoid::{VerticalDatum, convert_vertical};
    let (f, t) = (VerticalDatum::parse(from)?, VerticalDatum::parse(to)?);
    if f == t {
        return Ok(dem.clone());
    }
    let out = convert_vertical(dem, f, t)
        .with_context(|| format!("{}: vertical datum conversion failed", path.display()))?;
    eprintln!(
        "  {}: heights converted {} → {}",
        path.display(),
        f.name(),
        t.name()
    );
    Ok(out)
}

#[cfg(not(all(feature = "cloud", feature = "projections")))]
fn to_datum_of_first(dem: &Raster<f64>, from: &str, to: &str, path: &Path) -> Result<Raster<f64>> {
    if from.trim().eq_ignore_ascii_case(to.trim()) {
        return Ok(dem.clone());
    }
    bail!(
        "{}: --datums needs a build with the `cloud` and `projections` features",
        path.display()
    )
}
