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

pub fn handle(cmd: UncertaintyCommands, compress: bool) -> Result<()> {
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
        UncertaintyCommands::Ensemble {
            inputs,
            outdir,
            derivative,
            threshold,
        } => {
            if inputs.len() < 2 {
                bail!("an ensemble needs at least 2 DEMs");
            }
            let derivative = parse_derivative(&derivative, threshold)?;
            let start = Instant::now();
            let reference = read_dem(&inputs[0])?;
            let mut members = vec![];
            for path in &inputs[1..] {
                let dem = read_dem(path)?;
                members.push(align_to(&dem, &reference, path)?);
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
