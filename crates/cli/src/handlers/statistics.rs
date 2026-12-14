//! Handlers for statistics algorithms (focal, zonal, spatial autocorrelation).

use anyhow::{Context, Result};
use std::time::Instant;

use surtgis_algorithms::statistics::{
    FocalParams, FocalStatistic, ZonalStatistic, focal_statistics, global_morans_i, local_getis_ord,
};
use surtgis_algorithms::statistics::{
    ZonalHistogram, zonal_histogram, zonal_statistics_raster_with, zonal_statistics_with,
};
use surtgis_core::io::read_geotiff_any;
use surtgis_core::{Raster, RasterElement, dispatch_any};

use crate::commands::StatisticsCommands;
use crate::helpers::{done, read_dem, spinner, write_result};

fn parse_focal_stat(s: &str) -> FocalStatistic {
    match s.to_lowercase().as_str() {
        "mean" | "avg" => FocalStatistic::Mean,
        "std" | "stddev" | "sd" => FocalStatistic::StdDev,
        "min" => FocalStatistic::Min,
        "max" => FocalStatistic::Max,
        "range" => FocalStatistic::Range,
        "sum" => FocalStatistic::Sum,
        "count" => FocalStatistic::Count,
        "median" => FocalStatistic::Median,
        _ => {
            eprintln!("Unknown statistic '{}', using Mean", s);
            FocalStatistic::Mean
        }
    }
}

fn parse_zonal_stat(s: &str) -> ZonalStatistic {
    match s.to_lowercase().as_str() {
        "mean" | "avg" => ZonalStatistic::Mean,
        "std" | "stddev" | "sd" => ZonalStatistic::StdDev,
        "min" => ZonalStatistic::Min,
        "max" => ZonalStatistic::Max,
        "range" => ZonalStatistic::Range,
        "sum" => ZonalStatistic::Sum,
        "count" => ZonalStatistic::Count,
        "median" => ZonalStatistic::Median,
        _ => {
            eprintln!("Unknown statistic '{}', using Mean", s);
            ZonalStatistic::Mean
        }
    }
}

/// Sentinel marking zone-raster cells that belong to no zone.
const NO_ZONE: i32 = i32::MIN;

/// Read a zone raster as integer zone ids, marking every cell that has
/// no zone with an explicit nodata value.
///
/// A cell has no zone when it is NaN (float zone rasters, e.g. the output
/// of `rasterize` or a Float32 GeoTIFF written by GDAL), equals the
/// file's nodata value, or does not fit in an `i32`. Reading such a file
/// straight into `Raster<i32>` turned NaN cells into `i32::MIN` without
/// declaring it as nodata, so `statistics zonal` reported them as a zone
/// with id -2147483648 and `zonal-raster` gave them that fake zone's
/// statistic. Here those cells become [`NO_ZONE`] and the raster's nodata
/// is set to it, which the zonal algorithms skip. Finite non-integer
/// zone values are truncated toward zero, as before.
fn read_zone_raster(path: &std::path::Path) -> Result<Raster<i32>> {
    let any = read_geotiff_any(path, None).context("Failed to read zone raster")?;
    Ok(dispatch_any!(any, r => zones_to_i32(r)))
}

/// Convert a zone raster of any sample type to `Raster<i32>`; see
/// [`read_zone_raster`] for which cells become [`NO_ZONE`].
fn zones_to_i32<T: RasterElement>(r: Raster<T>) -> Raster<i32> {
    let (rows, cols) = r.shape();
    let nodata = r.nodata();
    let mut any_missing = false;
    let data: Vec<i32> = r
        .data()
        .iter()
        .map(|&v| {
            // `is_nodata` is NaN-aware for floats and an equality test
            // for integers; `to_f64` is exact for every zone sample type.
            let z = if v.is_nodata(nodata) {
                None
            } else {
                v.to_f64()
                    .filter(|x| x.is_finite())
                    .map(f64::trunc)
                    .filter(|x| *x > f64::from(NO_ZONE) && *x <= f64::from(i32::MAX))
                    .map(|x| x as i32)
            };
            z.unwrap_or_else(|| {
                any_missing = true;
                NO_ZONE
            })
        })
        .collect();
    let mut out = Raster::from_vec(data, rows, cols).expect("shape preserved by construction");
    out.set_transform(*r.transform());
    out.set_crs(r.crs().cloned());
    out.set_nodata(if any_missing || nodata.is_some() {
        Some(NO_ZONE)
    } else {
        None
    });
    out
}

pub fn handle(algorithm: StatisticsCommands, compress: bool) -> Result<()> {
    match algorithm {
        StatisticsCommands::Focal {
            input,
            output,
            stat,
            radius,
            circular,
        } => {
            let raster = read_dem(&input)?;
            let start = Instant::now();
            let statistic = parse_focal_stat(&stat);
            let pb = spinner(&format!("Focal {} (radius={})...", stat, radius));
            let result = focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.radius = radius;
                p.statistic = statistic;
                p.circular = circular;
                p
            })
            .context("Focal statistics failed")?;
            pb.finish_and_clear();
            write_result(&result, &output, compress)?;
            done(&format!("Focal {}", stat), &output, start.elapsed());
        }

        StatisticsCommands::Zonal {
            input,
            output,
            zones,
            format,
            include_zero,
            histogram,
        } => {
            let values = read_dem(&input)?;
            let pb = spinner("Reading zones...");
            let zone_raster = read_zone_raster(&zones)?;
            pb.finish_and_clear();

            let start = Instant::now();
            let background = if include_zero { None } else { Some(0) };
            let csv = match format.as_deref() {
                Some(f) => f == "csv",
                None => output
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("csv")),
            };

            if histogram {
                let pb = spinner("Computing zonal class histogram...");
                let hist = zonal_histogram(&values, &zone_raster, background)
                    .context("Zonal histogram failed")?;
                pb.finish_and_clear();
                let text = histogram_text(&hist, csv, &input, &zones, background)?;
                std::fs::write(&output, &text).context("Failed to write output")?;
                println!(
                    "  {} zones computed, class histogram ({}{})",
                    hist.len(),
                    if csv { "CSV" } else { "JSON" },
                    if include_zero {
                        ""
                    } else {
                        "; zone 0 treated as background"
                    }
                );
                done("Zonal Histogram", &output, start.elapsed());
                return Ok(());
            }

            let pb = spinner("Computing zonal statistics...");
            let results = zonal_statistics_with(&values, &zone_raster, background)
                .context("Zonal statistics failed")?;
            pb.finish_and_clear();

            let mut zone_ids: Vec<&i32> = results.keys().collect();
            zone_ids.sort();
            let text = if csv {
                let mut csv = String::from("zone_id,count,sum,mean,std_dev,min,max,range,median\n");
                for id in &zone_ids {
                    let z = &results[id];
                    csv.push_str(&format!(
                        "{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                        z.zone_id,
                        z.count,
                        z.sum,
                        z.mean,
                        z.std_dev,
                        z.min,
                        z.max,
                        z.range,
                        z.median
                    ));
                }
                csv
            } else {
                let num = |v: f64| {
                    if v.is_finite() {
                        serde_json::json!(v)
                    } else {
                        serde_json::Value::Null
                    }
                };
                let zones_json: Vec<serde_json::Value> = zone_ids
                    .iter()
                    .map(|id| {
                        let z = &results[id];
                        serde_json::json!({
                            "zone_id": z.zone_id,
                            "count": z.count,
                            "sum": num(z.sum),
                            "mean": num(z.mean),
                            "std_dev": num(z.std_dev),
                            "min": num(z.min),
                            "max": num(z.max),
                            "range": num(z.range),
                            "median": num(z.median),
                        })
                    })
                    .collect();
                let doc = serde_json::json!({
                    "input": input.display().to_string(),
                    "zones": zones.display().to_string(),
                    "background_zone": background,
                    "zones_computed": zones_json.len(),
                    "statistics": zones_json,
                });
                serde_json::to_string_pretty(&doc).expect("serialisable") + "\n"
            };
            std::fs::write(&output, &text).context("Failed to write output")?;
            println!(
                "  {} zones computed ({}{})",
                results.len(),
                if csv { "CSV" } else { "JSON" },
                if include_zero {
                    ""
                } else {
                    "; zone 0 treated as background"
                }
            );
            done("Zonal Statistics", &output, start.elapsed());
        }

        StatisticsCommands::ZonalRaster {
            input,
            output,
            zones,
            stat,
            include_zero,
        } => {
            let values = read_dem(&input)?;
            let pb = spinner("Reading zones...");
            let zone_raster = read_zone_raster(&zones)?;
            pb.finish_and_clear();

            let start = Instant::now();
            let statistic = parse_zonal_stat(&stat);
            let pb = spinner(&format!("Zonal {} (raster output)...", stat));
            let background = if include_zero { None } else { Some(0) };
            let result = zonal_statistics_raster_with(&values, &zone_raster, statistic, background)
                .context("Zonal statistics raster failed")?;
            pb.finish_and_clear();
            write_result(&result, &output, compress)?;
            done(&format!("Zonal {}", stat), &output, start.elapsed());
        }

        StatisticsCommands::MoransI { input } => {
            let raster = read_dem(&input)?;
            let start = Instant::now();
            let pb = spinner("Computing Moran's I...");
            let result = global_morans_i(&raster).context("Moran's I failed")?;
            pb.finish_and_clear();
            println!("Moran's I: {:.6}", result.i);
            println!("  Expected: {:.6}", result.expected);
            println!("  Z-score:  {:.4}", result.z_score);
            println!("  P-value:  {:.6}", result.p_value);
            println!("  Time:     {:.2?}", start.elapsed());
        }

        StatisticsCommands::GetisOrd {
            input,
            output,
            radius,
        } => {
            let raster = read_dem(&input)?;
            let start = Instant::now();
            let pb = spinner(&format!("Getis-Ord Gi* (radius={})...", radius));
            let result = local_getis_ord(&raster, radius).context("Getis-Ord failed")?;
            pb.finish_and_clear();
            write_result(&result.z_scores, &output, compress)?;
            // Also write p-values
            let p_path = output.with_file_name(format!(
                "{}_pvalues.tif",
                output.file_stem().unwrap_or_default().to_string_lossy()
            ));
            write_result(&result.p_values, &p_path, compress)?;
            println!("  Z-scores: {}", output.display());
            println!("  P-values: {}", p_path.display());
            done("Getis-Ord Gi*", &output, start.elapsed());
        }
    }
    Ok(())
}

/// Most distinct values `statistics zonal --histogram` accepts. A land-cover
/// or other categorical raster has tens to a few thousand classes; far more
/// means a continuous input, whose "histogram" would be one column per cell
/// value.
const MAX_HISTOGRAM_CLASSES: usize = 65_536;

/// Write a class value for JSON/CSV: integral values as integers (`10`,
/// not `10.0`), anything else with its shortest round-trip form.
fn class_json(v: f64) -> serde_json::Value {
    if v.fract() == 0.0 && v.abs() < 9.0e15 {
        serde_json::json!(v as i64)
    } else {
        serde_json::json!(v)
    }
}

fn class_label(v: f64) -> String {
    class_json(v).to_string()
}

/// Render the output of `statistics zonal --histogram`.
///
/// JSON: `{input, zones, background_zone, mode: "histogram", zones_computed,
/// values: [every value seen, ascending], histogram: [{zone_id, count,
/// classes: [{value, count}]}]}`. CSV (wide): `zone_id,count,<value>...`,
/// one row per zone, 0 where the zone has no cell of that value.
fn histogram_text(
    hist: &[ZonalHistogram],
    csv: bool,
    input: &std::path::Path,
    zones: &std::path::Path,
    background: Option<i32>,
) -> Result<String> {
    let mut all: Vec<f64> = hist
        .iter()
        .flat_map(|z| z.classes.iter().map(|c| c.0))
        .collect();
    all.sort_by(|a, b| a.total_cmp(b));
    all.dedup_by(|a, b| a.to_bits() == b.to_bits());
    if all.len() > MAX_HISTOGRAM_CLASSES {
        anyhow::bail!(
            "--histogram: the input has {} distinct values (limit {}); it looks \
             continuous, not categorical. Reclassify it into classes first",
            all.len(),
            MAX_HISTOGRAM_CLASSES
        );
    }

    if csv {
        let mut out = String::from("zone_id,count");
        for v in &all {
            out.push(',');
            out.push_str(&class_label(*v));
        }
        out.push('\n');
        for z in hist {
            out.push_str(&format!("{},{}", z.zone_id, z.count));
            // Both lists are sorted by value: merge them.
            let mut it = z.classes.iter().peekable();
            for v in &all {
                let n = match it.peek() {
                    Some((cv, n)) if cv.to_bits() == v.to_bits() => {
                        it.next();
                        *n
                    }
                    _ => 0,
                };
                out.push_str(&format!(",{n}"));
            }
            out.push('\n');
        }
        return Ok(out);
    }

    let zones_json: Vec<serde_json::Value> = hist
        .iter()
        .map(|z| {
            let classes: Vec<serde_json::Value> = z
                .classes
                .iter()
                .map(|(v, n)| serde_json::json!({ "value": class_json(*v), "count": n }))
                .collect();
            serde_json::json!({
                "zone_id": z.zone_id,
                "count": z.count,
                "classes": classes,
            })
        })
        .collect();
    let doc = serde_json::json!({
        "input": input.display().to_string(),
        "zones": zones.display().to_string(),
        "background_zone": background,
        "mode": "histogram",
        "zones_computed": zones_json.len(),
        "values": all.iter().map(|v| class_json(*v)).collect::<Vec<_>>(),
        "histogram": zones_json,
    });
    Ok(serde_json::to_string_pretty(&doc).expect("serialisable") + "\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_values_print_as_integers_when_integral() {
        assert_eq!(class_label(10.0), "10");
        assert_eq!(class_label(-3.0), "-3");
        assert_eq!(class_label(0.0), "0");
        assert_eq!(class_label(2.5), "2.5");
    }

    #[test]
    fn float_zones_nan_and_nodata_become_no_zone() {
        let mut r =
            Raster::from_vec(vec![1.0f32, f32::NAN, -9999.0, 2.9, -1.5, 3.0e10], 2, 3).unwrap();
        r.set_nodata(Some(-9999.0));
        let z = zones_to_i32(r);
        assert_eq!(z.nodata(), Some(NO_ZONE));
        let got: Vec<i32> = z.data().iter().copied().collect();
        // NaN, the nodata sentinel and an out-of-range value have no zone;
        // finite values truncate toward zero.
        assert_eq!(got, vec![1, NO_ZONE, NO_ZONE, 2, -1, NO_ZONE]);
    }

    #[test]
    fn integer_zones_keep_ids_and_map_nodata() {
        let mut r = Raster::from_vec(vec![0u8, 1, 7, 255], 2, 2).unwrap();
        r.set_nodata(Some(255));
        let z = zones_to_i32(r);
        assert_eq!(z.nodata(), Some(NO_ZONE));
        let got: Vec<i32> = z.data().iter().copied().collect();
        assert_eq!(got, vec![0, 1, 7, NO_ZONE]);

        // No nodata and nothing missing: no nodata declared.
        let r = Raster::from_vec(vec![3i32, -4, 5, 6], 2, 2).unwrap();
        let z = zones_to_i32(r);
        assert_eq!(z.nodata(), None);
        assert_eq!(
            z.data().iter().copied().collect::<Vec<_>>(),
            vec![3, -4, 5, 6]
        );
    }
}
