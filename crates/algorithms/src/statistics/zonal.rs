//! Zonal statistics
//!
//! Computes statistics for each zone defined by an integer zone raster.
//! Zones are identified by unique integer values in the zone raster.

use std::collections::HashMap;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

/// Available zonal statistics
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ZonalStatistic {
    /// Arithmetic mean of the zone's values.
    Mean,
    /// Population standard deviation of the zone's values.
    StdDev,
    /// Minimum value in the zone.
    Min,
    /// Maximum value in the zone.
    Max,
    /// Difference between the zone's maximum and minimum.
    Range,
    /// Sum of the zone's values.
    Sum,
    /// Number of valid cells in the zone.
    Count,
    /// Median value of the zone.
    Median,
    /// Most frequent value in the zone (mode).
    Majority,
    /// Least frequent value in the zone.
    Minority,
    /// Count of distinct values in the zone.
    Variety,
}

/// Result of zonal statistics for one zone
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ZonalResult {
    /// Integer identifier of the zone.
    pub zone_id: i32,
    /// Number of valid cells in the zone.
    pub count: usize,
    /// Sum of the zone's values.
    pub sum: f64,
    /// Arithmetic mean of the zone's values.
    pub mean: f64,
    /// Population standard deviation of the zone's values.
    pub std_dev: f64,
    /// Minimum value in the zone.
    pub min: f64,
    /// Maximum value in the zone.
    pub max: f64,
    /// Difference between the zone's maximum and minimum.
    pub range: f64,
    /// Median value of the zone.
    pub median: f64,
    /// Most frequent value in the zone (mode). NaN if the zone is empty.
    pub majority: f64,
    /// Least frequent value in the zone (anti-mode). NaN if the zone is empty.
    pub minority: f64,
    /// Number of distinct values in the zone.
    pub variety: usize,
}

/// Check that the value and zone rasters share the same geotransform and
/// (lenient, EPSG-only) CRS.
///
/// `zonal_statistics` combines a `Raster<f64>` (values) with a `Raster<i32>`
/// (zones), so the shared-type `surtgis_core::raster::check_aligned` helper
/// cannot be used directly (it requires a homogeneous `&[&Raster<T>]`
/// slice). This mirrors its tolerance and CRS-lenience semantics for the
/// two-type case. Shape is checked separately by the caller via
/// `Error::SizeMismatch`.
fn check_geo_alignment(values: &Raster<f64>, zones: &Raster<i32>) -> Result<()> {
    const REL_TOL: f64 = 1e-9;
    let gt_v = values.transform().to_gdal();
    let gt_z = zones.transform().to_gdal();
    for (a, b) in gt_v.iter().zip(gt_z.iter()) {
        let tol = REL_TOL * a.abs().max(b.abs()).max(1.0);
        if (a - b).abs() > tol {
            return Err(Error::Misaligned {
                reason: format!(
                    "geotransform mismatch: values raster has {gt_v:?} but zones \
                     raster has {gt_z:?} (GDAL coefficient order)"
                ),
            });
        }
    }

    if let (Some(a), Some(b)) = (
        values.crs().and_then(|c| c.epsg()),
        zones.crs().and_then(|c| c.epsg()),
    ) && a != b
    {
        return Err(Error::Misaligned {
            reason: format!("CRS mismatch: values raster is EPSG:{a} but zones raster is EPSG:{b}"),
        });
    }

    Ok(())
}

/// Compute the mode (majority), anti-mode (minority), and cardinality (variety)
/// of a set of values by grouping on exact bit-pattern equality.
///
/// Values are treated as categorical class codes (e.g. integer class values
/// stored as `f64`), so grouping uses `to_bits()` rather than a float
/// tolerance comparison — this avoids NaN/partial-ordering pitfalls and
/// matches how the rest of the zone raster represents discrete classes.
/// `values` must not contain NaN (callers already filter NaN as nodata).
fn categorical_stats(values: &[f64]) -> (f64, f64, usize) {
    let mut freq: HashMap<u64, (f64, usize)> = HashMap::new();
    for &v in values {
        let entry = freq.entry(v.to_bits()).or_insert((v, 0));
        entry.1 += 1;
    }

    // Ties are broken towards the smallest class value, so the answer is a
    // function of the data and not of HashMap iteration order (which is
    // randomised per instance and would flip the class run to run).
    let by_count_then_value = |a: &&(f64, usize), b: &&(f64, usize)| {
        a.1.cmp(&b.1)
            .then_with(|| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal))
    };
    let majority = freq
        .values()
        .max_by(by_count_then_value)
        .map(|(v, _)| *v)
        .unwrap_or(f64::NAN);
    let minority = freq
        .values()
        .min_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .map(|(v, _)| *v)
        .unwrap_or(f64::NAN);
    let variety = freq.len();

    (majority, minority, variety)
}

/// Compute zonal statistics
///
/// For each unique zone in the zone raster, computes statistics from
/// the corresponding cells in the value raster.
///
/// # Arguments
/// * `values` - Input raster with values to analyze
/// * `zones` - Zone raster (integer identifiers)
///
/// # Returns
/// HashMap mapping zone_id → ZonalResult
///
/// Zone `0` is background and is not reported, nor are cells equal to the
/// zone raster's nodata value or whose value is NaN. Use
/// [`zonal_statistics_with`] to report zone 0 (or to pick another
/// background value).
pub fn zonal_statistics(
    values: &Raster<f64>,
    zones: &Raster<i32>,
) -> Result<HashMap<i32, ZonalResult>> {
    zonal_statistics_with(values, zones, Some(0))
}

/// [`zonal_statistics`] with an explicit background zone: cells of zone
/// `background` are skipped (`None` reports every zone, including 0).
/// Cells equal to the zone raster's nodata value and NaN values are
/// always skipped.
pub fn zonal_statistics_with(
    values: &Raster<f64>,
    zones: &Raster<i32>,
    background: Option<i32>,
) -> Result<HashMap<i32, ZonalResult>> {
    let zone_nodata = zones.nodata();
    let (rows_v, cols_v) = values.shape();
    let (rows_z, cols_z) = zones.shape();

    if rows_v != rows_z || cols_v != cols_z {
        return Err(Error::SizeMismatch {
            er: rows_v,
            ec: cols_v,
            ar: rows_z,
            ac: cols_z,
        });
    }

    check_geo_alignment(values, zones)?;

    // Collect values per zone
    let mut zone_values: HashMap<i32, Vec<f64>> = HashMap::new();

    for row in 0..rows_v {
        for col in 0..cols_v {
            let zone = unsafe { zones.get_unchecked(row, col) };
            let val = unsafe { values.get_unchecked(row, col) };

            if Some(zone) == background || Some(zone) == zone_nodata || val.is_nan() {
                continue;
            }

            zone_values.entry(zone).or_default().push(val);
        }
    }

    // Compute statistics per zone
    let mut results = HashMap::new();

    for (zone_id, mut vals) in zone_values {
        if vals.is_empty() {
            continue;
        }

        let count = vals.len();
        let sum: f64 = vals.iter().sum();
        let mean = sum / count as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count as f64;
        let std_dev = var.sqrt();

        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let min = vals[0];
        let max = vals[vals.len() - 1];
        let range = max - min;

        let median = if count % 2 == 0 {
            (vals[count / 2 - 1] + vals[count / 2]) / 2.0
        } else {
            vals[count / 2]
        };

        let (majority, minority, variety) = categorical_stats(&vals);

        results.insert(
            zone_id,
            ZonalResult {
                zone_id,
                count,
                sum,
                mean,
                std_dev,
                min,
                max,
                range,
                median,
                majority,
                minority,
                variety,
            },
        );
    }

    Ok(results)
}

/// Class histogram of one zone: how many cells of each distinct input value
/// fall inside the zone. Produced by [`zonal_histogram`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ZonalHistogram {
    /// Integer identifier of the zone.
    pub zone_id: i32,
    /// Number of valid (non-NaN) cells in the zone; the sum of the class
    /// counts.
    pub count: usize,
    /// `(value, cell count)` for every distinct value present in the zone,
    /// sorted by ascending value. Values with no cells are not listed.
    pub classes: Vec<(f64, usize)>,
}

/// Cross-tabulate a categorical raster against zones: for each zone, count
/// the cells of every distinct input value (a per-zone class histogram,
/// e.g. land-cover class areas per administrative region).
///
/// Values are treated as category codes and grouped by exact equality
/// (`-0.0` and `0.0` are the same class). NaN values (the in-memory form
/// of nodata) are skipped, as are cells of zone `background` (`None` keeps
/// every zone, including 0) and cells equal to the zone raster's nodata.
/// The result is sorted by zone id; zones with no valid cell are absent.
///
/// The two rasters must have the same shape, geotransform and (when both
/// declare one) EPSG code.
pub fn zonal_histogram(
    values: &Raster<f64>,
    zones: &Raster<i32>,
    background: Option<i32>,
) -> Result<Vec<ZonalHistogram>> {
    let zone_nodata = zones.nodata();
    let (rows_v, cols_v) = values.shape();
    let (rows_z, cols_z) = zones.shape();
    if rows_v != rows_z || cols_v != cols_z {
        return Err(Error::SizeMismatch {
            er: rows_v,
            ec: cols_v,
            ar: rows_z,
            ac: cols_z,
        });
    }
    check_geo_alignment(values, zones)?;

    // zone -> (value bits -> cell count). Keying on the bit pattern of a
    // canonical value keeps the map exact and free of NaN ordering issues.
    let mut tally: HashMap<i32, HashMap<u64, usize>> = HashMap::new();
    for (&zone, &val) in zones.data().iter().zip(values.data().iter()) {
        if Some(zone) == background || Some(zone) == zone_nodata || val.is_nan() {
            continue;
        }
        let val = if val == 0.0 { 0.0 } else { val };
        *tally
            .entry(zone)
            .or_default()
            .entry(val.to_bits())
            .or_insert(0) += 1;
    }

    let mut out: Vec<ZonalHistogram> = tally
        .into_iter()
        .map(|(zone_id, counts)| {
            let mut classes: Vec<(f64, usize)> = counts
                .into_iter()
                .map(|(bits, n)| (f64::from_bits(bits), n))
                .collect();
            classes.sort_by(|a, b| a.0.total_cmp(&b.0));
            let count = classes.iter().map(|c| c.1).sum();
            ZonalHistogram {
                zone_id,
                count,
                classes,
            }
        })
        .collect();
    out.sort_by_key(|z| z.zone_id);
    Ok(out)
}

/// Create a raster where each cell is replaced by the zonal statistic
/// for its zone.
///
/// # Arguments
/// * `values` - Input value raster
/// * `zones` - Zone raster
/// * `statistic` - Which statistic to map back
///
/// # Returns
/// Raster where each cell contains the zone statistic
///
/// Background (zone 0) and nodata zone cells are NaN; see
/// [`zonal_statistics_raster_with`] to choose the background.
pub fn zonal_statistics_raster(
    values: &Raster<f64>,
    zones: &Raster<i32>,
    statistic: ZonalStatistic,
) -> Result<Raster<f64>> {
    zonal_statistics_raster_with(values, zones, statistic, Some(0))
}

/// [`zonal_statistics_raster`] with an explicit background zone (`None`
/// maps every zone, including 0).
pub fn zonal_statistics_raster_with(
    values: &Raster<f64>,
    zones: &Raster<i32>,
    statistic: ZonalStatistic,
    background: Option<i32>,
) -> Result<Raster<f64>> {
    let stats = zonal_statistics_with(values, zones, background)?;
    let (rows, cols) = values.shape();

    let mut output = values.with_same_meta::<f64>(rows, cols);
    output.set_nodata(Some(f64::NAN));

    for row in 0..rows {
        for col in 0..cols {
            let zone = unsafe { zones.get_unchecked(row, col) };
            if let Some(zr) = stats.get(&zone) {
                let val = match statistic {
                    ZonalStatistic::Mean => zr.mean,
                    ZonalStatistic::StdDev => zr.std_dev,
                    ZonalStatistic::Min => zr.min,
                    ZonalStatistic::Max => zr.max,
                    ZonalStatistic::Range => zr.range,
                    ZonalStatistic::Sum => zr.sum,
                    ZonalStatistic::Count => zr.count as f64,
                    ZonalStatistic::Median => zr.median,
                    ZonalStatistic::Majority => zr.majority,
                    ZonalStatistic::Minority => zr.minority,
                    ZonalStatistic::Variety => zr.variety as f64,
                };
                output.set(row, col, val).unwrap();
            } else {
                output.set(row, col, f64::NAN).unwrap();
            }
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    #[test]
    fn zonal_histogram_counts_classes_per_zone() {
        let t = GeoTransform::new(0.0, 3.0, 1.0, -1.0);
        let nan = f64::NAN;
        #[rustfmt::skip]
        let mut values = Raster::from_vec(vec![
            10.0, 10.0, 20.0, 30.0,
            -0.0,  0.0, nan,  20.0,
            10.0, 20.0, 20.0, 99.0,
        ], 3, 4).unwrap();
        values.set_transform(t);
        #[rustfmt::skip]
        let mut zones = Raster::from_vec(vec![
            1, 1, 2, 2,
            1, 1, 2, 2,
            0, 0, 2, -9,
        ], 3, 4).unwrap();
        zones.set_transform(t);
        zones.set_nodata(Some(-9));

        let h = zonal_histogram(&values, &zones, Some(0)).unwrap();
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].zone_id, 1);
        // -0.0 and 0.0 are one class; classes sorted by value.
        assert_eq!(h[0].classes, vec![(0.0, 2), (10.0, 2)]);
        assert_eq!(h[0].count, 4);
        assert_eq!(h[1].zone_id, 2);
        // The NaN cell and the nodata-zone cell (value 99) are skipped.
        assert_eq!(h[1].classes, vec![(20.0, 3), (30.0, 1)]);
        assert_eq!(h[1].count, 4);

        // Without a background, zone 0 is reported too.
        let h = zonal_histogram(&values, &zones, None).unwrap();
        assert_eq!(h.iter().map(|z| z.zone_id).collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(h[0].classes, vec![(10.0, 1), (20.0, 1)]);
    }

    #[test]
    fn zonal_histogram_agrees_with_reclassify_and_count() {
        // The histogram must equal what users did before: one zonal count
        // per class on a 0/1 reclassified raster.
        let (rows, cols) = (7, 9);
        let t = GeoTransform::new(0.0, rows as f64, 1.0, -1.0);
        let mut values = Raster::new(rows, cols);
        values.set_transform(t);
        let mut zones: Raster<i32> = Raster::new(rows, cols);
        zones.set_transform(t);
        for r in 0..rows {
            for c in 0..cols {
                let v = ((r * 7 + c * 3) % 5) as f64 * 10.0;
                let v = if (r + c) % 11 == 0 { f64::NAN } else { v };
                values.set(r, c, v).unwrap();
                zones.set(r, c, ((r + 2 * c) % 4) as i32).unwrap();
            }
        }
        let h = zonal_histogram(&values, &zones, Some(0)).unwrap();
        for class in [0.0, 10.0, 20.0, 30.0, 40.0] {
            let mut mask = values.clone();
            for v in mask.data_mut().iter_mut() {
                if !v.is_nan() {
                    *v = if *v == class { 1.0 } else { f64::NAN };
                }
            }
            let per_zone = zonal_statistics_with(&mask, &zones, Some(0)).unwrap();
            for z in &h {
                let expected = per_zone.get(&z.zone_id).map_or(0, |r| r.count);
                let got = z
                    .classes
                    .iter()
                    .find(|(v, _)| *v == class)
                    .map_or(0, |(_, n)| *n);
                assert_eq!(got, expected, "zone {} class {class}", z.zone_id);
            }
        }
    }

    #[test]
    fn zonal_histogram_rejects_shape_mismatch() {
        let values: Raster<f64> = Raster::new(2, 2);
        let zones: Raster<i32> = Raster::new(2, 3);
        assert!(zonal_histogram(&values, &zones, Some(0)).is_err());
    }

    #[test]
    fn test_zonal_basic() {
        let mut values = Raster::new(4, 4);
        values.set_transform(GeoTransform::new(0.0, 4.0, 1.0, -1.0));
        let mut zones: Raster<i32> = Raster::new(4, 4);
        zones.set_transform(GeoTransform::new(0.0, 4.0, 1.0, -1.0));

        // Zone 1: top-left 2x2, Zone 2: top-right 2x2
        for row in 0..4 {
            for col in 0..4 {
                values.set(row, col, (row * 4 + col) as f64).unwrap();
                let zone = if col < 2 { 1 } else { 2 };
                zones.set(row, col, zone).unwrap();
            }
        }

        let results = zonal_statistics(&values, &zones).unwrap();
        assert_eq!(results.len(), 2);

        let z1 = results.get(&1).unwrap();
        assert_eq!(z1.count, 8);

        let z2 = results.get(&2).unwrap();
        assert_eq!(z2.count, 8);
    }

    #[test]
    fn test_zonal_uniform_zone() {
        let values = Raster::filled(5, 5, 10.0_f64);
        let zones: Raster<i32> = Raster::filled(5, 5, 1);

        let results = zonal_statistics(&values, &zones).unwrap();
        let z1 = results.get(&1).unwrap();

        assert_eq!(z1.count, 25);
        assert!((z1.mean - 10.0).abs() < 1e-10);
        assert!(z1.std_dev.abs() < 1e-10);
        assert!((z1.min - 10.0).abs() < 1e-10);
        assert!((z1.max - 10.0).abs() < 1e-10);
        assert!(z1.range.abs() < 1e-10);
    }

    #[test]
    fn test_zonal_dimension_mismatch() {
        let values: Raster<f64> = Raster::new(5, 5);
        let zones: Raster<i32> = Raster::new(3, 3);
        let result = zonal_statistics(&values, &zones);
        assert!(result.is_err());
    }

    #[test]
    fn test_zonal_skip_nodata() {
        let mut values = Raster::new(3, 3);
        values.set_transform(GeoTransform::new(0.0, 3.0, 1.0, -1.0));
        let mut zones: Raster<i32> = Raster::filled(3, 3, 1);
        zones.set_transform(GeoTransform::new(0.0, 3.0, 1.0, -1.0));

        for row in 0..3 {
            for col in 0..3 {
                values.set(row, col, 5.0).unwrap();
            }
        }
        values.set(1, 1, f64::NAN).unwrap(); // NaN cell

        let results = zonal_statistics(&values, &zones).unwrap();
        let z1 = results.get(&1).unwrap();
        assert_eq!(z1.count, 8); // 9 - 1 NaN = 8
    }

    #[test]
    fn test_zonal_raster_output() {
        let mut values = Raster::new(4, 4);
        values.set_transform(GeoTransform::new(0.0, 4.0, 1.0, -1.0));
        let mut zones: Raster<i32> = Raster::new(4, 4);
        zones.set_transform(GeoTransform::new(0.0, 4.0, 1.0, -1.0));

        for row in 0..4 {
            for col in 0..4 {
                let zone = if row < 2 { 1 } else { 2 };
                zones.set(row, col, zone).unwrap();
                values
                    .set(row, col, if row < 2 { 10.0 } else { 20.0 })
                    .unwrap();
            }
        }

        let result = zonal_statistics_raster(&values, &zones, ZonalStatistic::Mean).unwrap();
        assert!((result.get(0, 0).unwrap() - 10.0).abs() < 1e-10);
        assert!((result.get(3, 3).unwrap() - 20.0).abs() < 1e-10);
    }

    #[test]
    fn test_categorical_stats_majority_minority_variety() {
        // [1,1,1,2,2,3] -> majority=1 (count 3), minority=3 (count 1), variety=3
        let vals = vec![1.0, 1.0, 1.0, 2.0, 2.0, 3.0];
        let (majority, minority, variety) = categorical_stats(&vals);
        assert_eq!(majority, 1.0);
        assert_eq!(minority, 3.0);
        assert_eq!(variety, 3);
    }

    #[test]
    fn test_zonal_majority_minority_variety_not_mean() {
        // CR-4 regression: Majority/Minority/Variety used to silently fall back
        // to the zone mean. A class raster with values [1,1,1,2,2,3] has
        // mean=1.6666..., but majority/minority/variety must be categorical.
        let mut values = Raster::new(2, 3);
        values.set_transform(GeoTransform::new(0.0, 2.0, 1.0, -1.0));
        let mut zones: Raster<i32> = Raster::filled(2, 3, 1);
        zones.set_transform(GeoTransform::new(0.0, 2.0, 1.0, -1.0));

        let class_vals = [1.0, 1.0, 1.0, 2.0, 2.0, 3.0];
        let mut idx = 0;
        for row in 0..2 {
            for col in 0..3 {
                values.set(row, col, class_vals[idx]).unwrap();
                idx += 1;
            }
        }

        let results = zonal_statistics(&values, &zones).unwrap();
        let z1 = results.get(&1).unwrap();
        assert!((z1.mean - 1.6666666666666667).abs() < 1e-10);
        assert_eq!(z1.majority, 1.0);
        assert_eq!(z1.minority, 3.0);
        assert_eq!(z1.variety, 3);

        let majority_raster =
            zonal_statistics_raster(&values, &zones, ZonalStatistic::Majority).unwrap();
        let minority_raster =
            zonal_statistics_raster(&values, &zones, ZonalStatistic::Minority).unwrap();
        let variety_raster =
            zonal_statistics_raster(&values, &zones, ZonalStatistic::Variety).unwrap();

        assert_eq!(majority_raster.get(0, 0).unwrap(), 1.0);
        assert_eq!(minority_raster.get(0, 0).unwrap(), 3.0);
        assert_eq!(variety_raster.get(0, 0).unwrap(), 3.0);
    }
    #[test]
    fn background_zone_is_configurable_and_nodata_is_skipped() {
        let values = Raster::filled(4, 4, 2.0_f64);
        let mut zones: Raster<i32> = Raster::new(4, 4);
        for r in 0..4 {
            for c in 0..4 {
                zones.set(r, c, if c < 2 { 0 } else { 1 }).unwrap();
            }
        }
        zones.set(3, 3, -9999).unwrap();
        zones.set_nodata(Some(-9999));
        let default = zonal_statistics(&values, &zones).unwrap();
        assert_eq!(default.len(), 1, "zone 0 is background by default");
        assert_eq!(default[&1].count, 7, "nodata cell skipped");
        let all = zonal_statistics_with(&values, &zones, None).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[&0].count, 8);
        assert!(!all.contains_key(&-9999), "nodata is never a zone");
        let r = zonal_statistics_raster_with(&values, &zones, ZonalStatistic::Count, None).unwrap();
        assert_eq!(r.get(0, 0).unwrap(), 8.0);
        assert!(r.get(3, 3).unwrap().is_nan());
    }
}
