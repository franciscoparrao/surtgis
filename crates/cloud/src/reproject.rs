//! Pure-Rust WGS84 ↔ UTM reprojection (Snyder 1987, USGS formulas).
//!
//! Covers EPSG 326xx (UTM North) and 327xx (UTM South), which handles
//! Sentinel-2, Landsat, and most satellite imagery. No external C dependencies
//! (no libproj), so it works on WASM targets.

use crate::tile_index::BBox;

// ── WGS84 ellipsoid constants ────────────────────────────────────────────

const A: f64 = 6_378_137.0; // semi-major axis (m)
const F: f64 = 1.0 / 298.257_223_563; // flattening
const E2: f64 = 2.0 * F - F * F; // eccentricity squared
const E_PRIME2: f64 = E2 / (1.0 - E2); // second eccentricity squared
const K0: f64 = 0.9996; // UTM scale factor
const FALSE_EASTING: f64 = 500_000.0;
const FALSE_NORTHING_SOUTH: f64 = 10_000_000.0;

// ── Public API ───────────────────────────────────────────────────────────

/// Reproject a WGS84 bbox to the target EPSG CRS.
///
/// Returns the original bbox unchanged if the target is WGS84 (4326) or an
/// unsupported CRS.
pub fn reproject_bbox_to_cog(bbox: &BBox, target_epsg: u32) -> BBox {
    if is_wgs84(target_epsg) {
        return *bbox;
    }

    let Some((zone, north)) = parse_utm_epsg(target_epsg) else {
        // Not UTM — try proj4rs for other projections (Lambert, Albers, etc.)
        #[cfg(feature = "projections")]
        {
            if let Some(reprojected) = reproject_bbox_proj4rs(bbox, target_epsg) {
                return reprojected;
            }
        }
        #[cfg(feature = "native")]
        eprintln!(
            "warning: unsupported target CRS EPSG:{}, skipping bbox reprojection",
            target_epsg
        );
        return *bbox;
    };

    // Transform all four corners and take the envelope.
    // This handles the non-linear distortion of the UTM projection better
    // than transforming only min/max.
    let corners = [
        (bbox.min_x, bbox.min_y),
        (bbox.min_x, bbox.max_y),
        (bbox.max_x, bbox.min_y),
        (bbox.max_x, bbox.max_y),
    ];

    let mut min_e = f64::MAX;
    let mut min_n = f64::MAX;
    let mut max_e = f64::MIN;
    let mut max_n = f64::MIN;

    for &(lon, lat) in &corners {
        let (e, n) = wgs84_to_utm(lon, lat, zone, north);
        min_e = min_e.min(e);
        min_n = min_n.min(n);
        max_e = max_e.max(e);
        max_n = max_n.max(n);
    }

    BBox::new(min_e, min_n, max_e, max_n)
}

/// A WGS84 bbox in the CRS of a COG, ready for `CogReader::read_bbox`.
///
/// The STAC item's `proj:epsg` wins (it costs no request); otherwise the
/// COG's own CRS from its GeoKeys: an EPSG code, or a user-defined
/// sinusoidal CRS (the MODIS grid, which has no EPSG code and reads as
/// `GeoKey 3072 = 32767`). A CRS that cannot be reprojected leaves the
/// bbox unchanged (with a warning for a projected one), as before.
pub fn bbox_in_cog_crs(
    bbox: &BBox,
    item_epsg: Option<u32>,
    cog_crs: Option<&surtgis_core::crs::CRS>,
) -> BBox {
    if let Some(epsg) = item_epsg.or_else(|| cog_crs.and_then(|c| c.epsg())) {
        return if is_wgs84(epsg) {
            *bbox
        } else {
            reproject_bbox_to_cog(bbox, epsg)
        };
    }
    let Some(crs) = cog_crs else {
        return *bbox;
    };
    if let Some(s) = crs.sinusoidal()
        && let Some(out) = reproject_bbox_to_sinusoidal(bbox, &s)
    {
        return out;
    }
    #[cfg(feature = "native")]
    if !crs.is_geographic() {
        eprintln!(
            "warning: unsupported target CRS {}, skipping bbox reprojection",
            crs.identifier()
        );
    }
    *bbox
}

/// Envelope of a WGS84 bbox in a spherical sinusoidal projection.
///
/// Sinusoidal x depends on latitude (`x = R·Δλ·cos φ`), so the corners
/// alone miss the widest point when the bbox spans the equator; the edges
/// are densified and the equator sampled when crossed. `None` for an
/// ellipsoidal sinusoidal (not implemented).
pub fn reproject_bbox_to_sinusoidal(
    bbox: &BBox,
    s: &surtgis_core::crs::Sinusoidal,
) -> Option<BBox> {
    const N: usize = 32;
    let mut lats: Vec<f64> = (0..=N)
        .map(|i| bbox.min_y + (bbox.max_y - bbox.min_y) * i as f64 / N as f64)
        .collect();
    if bbox.min_y < 0.0 && bbox.max_y > 0.0 {
        lats.push(0.0);
    }
    let lons: Vec<f64> = (0..=N)
        .map(|i| bbox.min_x + (bbox.max_x - bbox.min_x) * i as f64 / N as f64)
        .collect();
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let mut add = |lon: f64, lat: f64| -> Option<()> {
        let (x, y) = s.forward(lon, lat)?;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        Some(())
    };
    // x is extreme on the meridians min_x/max_x, y on the parallels.
    for &lat in &lats {
        add(bbox.min_x, lat)?;
        add(bbox.max_x, lat)?;
    }
    for &lon in &lons {
        add(lon, bbox.min_y)?;
        add(lon, bbox.max_y)?;
    }
    Some(BBox::new(min_x, min_y, max_x, max_y))
}

/// Check if an EPSG code represents WGS84 geographic.
pub fn is_wgs84(epsg: u32) -> bool {
    epsg == 4326
}

/// Parse an EPSG code into UTM zone info: `Some((zone, is_north))`.
///
/// - EPSG 326xx → zone xx, North hemisphere
/// - EPSG 327xx → zone xx, South hemisphere
pub fn parse_utm_epsg(epsg: u32) -> Option<(u32, bool)> {
    if (32601..=32660).contains(&epsg) {
        Some((epsg - 32600, true))
    } else if (32701..=32760).contains(&epsg) {
        Some((epsg - 32700, false))
    } else {
        None
    }
}

// ── Core projection (Snyder 1987, USGS Prof. Paper 1395, pp. 61-64) ─────

/// Convert WGS84 (longitude, latitude) in degrees to UTM (easting, northing)
/// in metres for the given zone and hemisphere.
pub fn wgs84_to_utm(lon_deg: f64, lat_deg: f64, zone: u32, north: bool) -> (f64, f64) {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();

    // Central meridian of the zone
    let lon0 = ((zone as f64 - 1.0) * 6.0 - 180.0 + 3.0).to_radians();

    let sin_lat = lat.sin();
    let cos_lat = lat.cos();
    let tan_lat = lat.tan();

    let n = A / (1.0 - E2 * sin_lat * sin_lat).sqrt();
    let t = tan_lat * tan_lat;
    let c = E_PRIME2 * cos_lat * cos_lat;
    let a_coeff = cos_lat * (lon - lon0);

    // Meridional arc length M (Snyder eq. 3-21)
    let m = meridional_arc(lat);

    let a2 = a_coeff * a_coeff;
    let a4 = a2 * a2;
    let a6 = a4 * a2;

    // Easting (Snyder eq. 8-9)
    let easting = K0
        * n
        * (a_coeff
            + (1.0 - t + c) * a2 * a_coeff / 6.0
            + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * E_PRIME2) * a4 * a_coeff / 120.0)
        + FALSE_EASTING;

    // Northing (Snyder eq. 8-10)
    let northing = K0
        * (m + n
            * tan_lat
            * (a2 / 2.0
                + (5.0 - t + 9.0 * c + 4.0 * c * c) * a4 / 24.0
                + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * E_PRIME2) * a6 / 720.0));

    let northing = if north {
        northing
    } else {
        northing + FALSE_NORTHING_SOUTH
    };

    (easting, northing)
}

/// Convert UTM (easting, northing) to WGS84 (longitude, latitude) in degrees.
/// Snyder 1987, inverse formulas.
pub fn utm_to_wgs84(easting: f64, northing: f64, zone: u32, north: bool) -> (f64, f64) {
    let x = easting - FALSE_EASTING;
    let y = if north {
        northing
    } else {
        northing - FALSE_NORTHING_SOUTH
    };

    let m = y / K0;
    let mu = m / (A * (1.0 - E2 / 4.0 - 3.0 * E2 * E2 / 64.0 - 5.0 * E2 * E2 * E2 / 256.0));

    let e1 = (1.0 - (1.0 - E2).sqrt()) / (1.0 + (1.0 - E2).sqrt());

    let phi1 = mu
        + (3.0 * e1 / 2.0 - 27.0 * e1 * e1 * e1 / 32.0) * (2.0 * mu).sin()
        + (21.0 * e1 * e1 / 16.0 - 55.0 * e1 * e1 * e1 * e1 / 32.0) * (4.0 * mu).sin()
        + (151.0 * e1 * e1 * e1 / 96.0) * (6.0 * mu).sin();

    let sin_phi1 = phi1.sin();
    let cos_phi1 = phi1.cos();
    let tan_phi1 = phi1.tan();

    let n1 = A / (1.0 - E2 * sin_phi1 * sin_phi1).sqrt();
    let t1 = tan_phi1 * tan_phi1;
    let c1 = E_PRIME2 * cos_phi1 * cos_phi1;
    let r1 = A * (1.0 - E2) / (1.0 - E2 * sin_phi1 * sin_phi1).powf(1.5);
    let d = x / (n1 * K0);
    let d2 = d * d;
    let d4 = d2 * d2;
    let d6 = d4 * d2;

    let lat = phi1
        - (n1 * tan_phi1 / r1)
            * (d2 / 2.0
                - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * E_PRIME2) * d4 / 24.0
                + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 * t1
                    - 252.0 * E_PRIME2
                    - 3.0 * c1 * c1)
                    * d6
                    / 720.0);

    let lon0 = ((zone as f64 - 1.0) * 6.0 - 180.0 + 3.0).to_radians();
    let lon = lon0
        + (d - (1.0 + 2.0 * t1 + c1) * d2 * d / 6.0
            + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 * c1 + 8.0 * E_PRIME2 + 24.0 * t1 * t1)
                * d4
                * d
                / 120.0)
            / cos_phi1;

    (lon.to_degrees(), lat.to_degrees())
}

/// Reproject a single point from one UTM zone to another.
/// Returns (easting, northing) in the target zone.
pub fn reproject_utm_to_utm(
    easting: f64,
    northing: f64,
    src_zone: u32,
    src_north: bool,
    dst_zone: u32,
    dst_north: bool,
) -> (f64, f64) {
    let (lon, lat) = utm_to_wgs84(easting, northing, src_zone, src_north);
    wgs84_to_utm(lon, lat, dst_zone, dst_north)
}

/// Meridional arc from equator to latitude `lat` (radians).
/// Snyder eq. 3-21.
fn meridional_arc(lat: f64) -> f64 {
    let e2 = E2;
    let e4 = e2 * e2;
    let e6 = e4 * e2;

    A * ((1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * (2.0 * lat).sin()
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * (4.0 * lat).sin()
        - (35.0 * e6 / 3072.0) * (6.0 * lat).sin())
}

// ── Raster reprojection between UTM zones ────────────────────────────────

use surtgis_core::Raster;
use surtgis_core::crs::CRS;
use surtgis_core::raster::GeoTransform;

/// Reproject a raster from one UTM zone to another using bilinear interpolation.
///
/// The output raster has the same pixel size as the source but is georeferenced
/// in the target CRS. This is used to unify tiles across UTM zone boundaries
/// before mosaicking.
pub fn reproject_raster_utm(
    src: &Raster<f64>,
    src_epsg: u32,
    dst_epsg: u32,
) -> Option<Raster<f64>> {
    reproject_raster_utm_with(src, src_epsg, dst_epsg, false)
}

/// [`reproject_raster_utm`] with a choice of kernel: `nearest = true` copies
/// the source cell under each output centre, which is what a **categorical**
/// raster needs (a cloud mask: bilinear between classes 4 and 9 invents
/// class 6). The output origin is snapped to the pixel lattice of the target
/// CRS (multiples of the pixel size), so a reprojected tile lines up with
/// the native tiles of that zone when both are mosaicked.
pub fn reproject_raster_utm_with(
    src: &Raster<f64>,
    src_epsg: u32,
    dst_epsg: u32,
    nearest: bool,
) -> Option<Raster<f64>> {
    if src_epsg == dst_epsg {
        return Some(src.clone());
    }

    let (src_zone, src_north) = parse_utm_epsg(src_epsg)?;
    let (dst_zone, dst_north) = parse_utm_epsg(dst_epsg)?;

    let gt = src.transform();
    let (rows, cols) = src.shape();

    // Reproject the four corners to find the output extent
    let corners_src = [
        (gt.origin_x, gt.origin_y),
        (gt.origin_x + cols as f64 * gt.pixel_width, gt.origin_y),
        (gt.origin_x, gt.origin_y + rows as f64 * gt.pixel_height),
        (
            gt.origin_x + cols as f64 * gt.pixel_width,
            gt.origin_y + rows as f64 * gt.pixel_height,
        ),
    ];

    let mut min_e = f64::MAX;
    let mut min_n = f64::MAX;
    let mut max_e = f64::MIN;
    let mut max_n = f64::MIN;

    for &(e, n) in &corners_src {
        let (re, rn) = reproject_utm_to_utm(e, n, src_zone, src_north, dst_zone, dst_north);
        min_e = min_e.min(re);
        min_n = min_n.min(rn);
        max_e = max_e.max(re);
        max_n = max_n.max(rn);
    }

    let px_w = gt.pixel_width.abs();
    let px_h = gt.pixel_height.abs();
    if px_w <= 0.0 || px_h <= 0.0 || !min_e.is_finite() || !max_n.is_finite() {
        return None;
    }
    // Snap outward to the target lattice.
    let min_e = (min_e / px_w).floor() * px_w;
    let max_n = (max_n / px_h).ceil() * px_h;

    let out_cols = ((max_e - min_e) / px_w).ceil() as usize;
    let out_rows = ((max_n - min_n) / px_h).ceil() as usize;

    if out_cols == 0 || out_rows == 0 || out_cols > 100_000 || out_rows > 100_000 {
        return None;
    }

    let out_gt = GeoTransform::new(min_e, max_n, px_w, -px_h);

    let mut out = Raster::new(out_rows, out_cols);
    out.set_transform(out_gt);
    if let Some(nodata) = src.nodata() {
        out.set_nodata(Some(nodata));
    }
    out.set_crs(Some(CRS::from_epsg(dst_epsg)));

    // Fill with NaN
    for r in 0..out_rows {
        for c in 0..out_cols {
            let _ = out.set(r, c, f64::NAN);
        }
    }

    let src_data = src.data();
    let src_gt = src.transform();

    // For each output pixel, find the corresponding source position. The
    // exact UTM→UTM transform (two trigonometric series) is evaluated every
    // `STEP` columns of each row and interpolated linearly in between — the
    // map is smooth enough that the error over 16 cells is far below a
    // millimetre — which makes a full strip ~16× cheaper to reproject.
    const STEP: usize = 16;
    let n_knots = out_cols.div_ceil(STEP) + 1;
    let mut knots: Vec<(f64, f64)> = Vec::with_capacity(n_knots);
    for out_r in 0..out_rows {
        let dst_n = max_n - (out_r as f64 + 0.5) * px_h;
        knots.clear();
        for k in 0..n_knots {
            let dst_e = min_e + ((k * STEP) as f64 + 0.5) * px_w;
            knots.push(reproject_utm_to_utm(
                dst_e, dst_n, dst_zone, dst_north, src_zone, src_north,
            ));
        }
        for out_c in 0..out_cols {
            let k = out_c / STEP;
            let t = (out_c % STEP) as f64 / STEP as f64;
            let (e0, n0) = knots[k];
            let (e1, n1) = knots[k + 1];
            let src_e = e0 + (e1 - e0) * t;
            let src_n = n0 + (n1 - n0) * t;

            if nearest {
                let c = ((src_e - src_gt.origin_x) / src_gt.pixel_width).floor();
                let r = ((src_n - src_gt.origin_y) / src_gt.pixel_height).floor();
                if c >= 0.0 && r >= 0.0 && (c as usize) < cols && (r as usize) < rows {
                    let _ = out.set(out_r, out_c, src_data[[r as usize, c as usize]]);
                }
                continue;
            }

            let src_col_f = (src_e - src_gt.origin_x) / src_gt.pixel_width - 0.5;
            let src_row_f = (src_n - src_gt.origin_y) / src_gt.pixel_height - 0.5;

            let c0 = src_col_f.floor() as isize;
            let r0 = src_row_f.floor() as isize;
            let fc = src_col_f - c0 as f64;
            let fr = src_row_f - r0 as f64;

            if c0 >= 0 && r0 >= 0 && (c0 + 1) < cols as isize && (r0 + 1) < rows as isize {
                let r0u = r0 as usize;
                let c0u = c0 as usize;
                let v00 = src_data[[r0u, c0u]];
                let v01 = src_data[[r0u, c0u + 1]];
                let v10 = src_data[[r0u + 1, c0u]];
                let v11 = src_data[[r0u + 1, c0u + 1]];

                if v00.is_finite() && v01.is_finite() && v10.is_finite() && v11.is_finite() {
                    let val = v00 * (1.0 - fc) * (1.0 - fr)
                        + v01 * fc * (1.0 - fr)
                        + v10 * (1.0 - fc) * fr
                        + v11 * fc * fr;
                    let _ = out.set(out_r, out_c, val);
                }
            }
        }
    }

    Some(out)
}

/// Reproject a bbox FROM a UTM CRS back to WGS84.
///
/// Inverse of [`reproject_bbox_to_cog`]. Returns the original bbox if CRS
/// is already WGS84 or is unsupported.
pub fn reproject_bbox_from_utm(bbox: &BBox, source_epsg: u32) -> BBox {
    if is_wgs84(source_epsg) {
        return *bbox;
    }

    let Some((zone, north)) = parse_utm_epsg(source_epsg) else {
        return *bbox;
    };

    let corners = [
        (bbox.min_x, bbox.min_y),
        (bbox.min_x, bbox.max_y),
        (bbox.max_x, bbox.min_y),
        (bbox.max_x, bbox.max_y),
    ];

    let mut min_lon = f64::MAX;
    let mut min_lat = f64::MAX;
    let mut max_lon = f64::MIN;
    let mut max_lat = f64::MIN;

    for &(e, n) in &corners {
        let (lon, lat) = utm_to_wgs84(e, n, zone, north);
        min_lon = min_lon.min(lon);
        min_lat = min_lat.min(lat);
        max_lon = max_lon.max(lon);
        max_lat = max_lat.max(lat);
    }

    BBox::new(min_lon, min_lat, max_lon, max_lat)
}

// ── proj4rs fallback for non-UTM projections ────────────────────────────

/// Reproject a WGS84 bbox to any EPSG CRS using proj4rs.
///
/// Supports Lambert Conformal Conic, Albers Equal Area, Mercator, Polar
/// Stereographic, and any projection defined in the proj4rs CRS database.
#[cfg(feature = "projections")]
fn reproject_bbox_proj4rs(bbox: &BBox, target_epsg: u32) -> Option<BBox> {
    use proj4rs::Proj;

    let src = Proj::from_epsg_code(4326).ok()?;
    let dst = surtgis_core::warp::proj_from_epsg(target_epsg).ok()?;

    let corners = [
        (bbox.min_x, bbox.min_y),
        (bbox.min_x, bbox.max_y),
        (bbox.max_x, bbox.min_y),
        (bbox.max_x, bbox.max_y),
    ];

    let mut min_x = f64::MAX;
    let mut min_y = f64::MAX;
    let mut max_x = f64::MIN;
    let mut max_y = f64::MIN;

    for &(lon, lat) in &corners {
        // proj4rs geographic CRS expects radians
        let (in_x, in_y) = if src.is_latlong() {
            (lon.to_radians(), lat.to_radians())
        } else {
            (lon, lat)
        };
        let (x, y) = proj4rs::adaptors::transform_xy(&src, &dst, in_x, in_y).ok()?;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }

    Some(BBox::new(min_x, min_y, max_x, max_y))
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: assert two values are within `tol` of each other.
    fn assert_close(a: f64, b: f64, tol: f64, msg: &str) {
        let diff = (a - b).abs();
        assert!(
            diff < tol,
            "{msg}: expected {b}, got {a}, diff {diff} exceeds tolerance {tol}"
        );
    }

    #[test]
    fn parse_utm_north() {
        assert_eq!(parse_utm_epsg(32630), Some((30, true)));
        assert_eq!(parse_utm_epsg(32601), Some((1, true)));
        assert_eq!(parse_utm_epsg(32660), Some((60, true)));
    }

    #[test]
    fn parse_utm_south() {
        assert_eq!(parse_utm_epsg(32721), Some((21, false)));
        assert_eq!(parse_utm_epsg(32701), Some((1, false)));
        assert_eq!(parse_utm_epsg(32760), Some((60, false)));
    }

    #[test]
    fn parse_utm_invalid() {
        assert_eq!(parse_utm_epsg(4326), None);
        assert_eq!(parse_utm_epsg(3857), None);
        assert_eq!(parse_utm_epsg(32600), None); // zone 0 invalid
        assert_eq!(parse_utm_epsg(32661), None); // zone 61 invalid
        assert_eq!(parse_utm_epsg(32700), None);
    }

    #[test]
    fn is_wgs84_test() {
        assert!(is_wgs84(4326));
        assert!(!is_wgs84(32630));
        assert!(!is_wgs84(3857));
    }

    // Reference values from pyproj (PROJ 9.x):
    //   from pyproj import Transformer
    //   t = Transformer.from_crs(4326, 32630, always_xy=True)
    //   t.transform(-3.7037, 40.4168) → (440298.94, 4474257.31)
    #[test]
    fn madrid_wgs84_to_utm30n() {
        let (e, n) = wgs84_to_utm(-3.7037, 40.4168, 30, true);
        assert_close(e, 440_298.94, 1.0, "easting");
        assert_close(n, 4_474_257.31, 1.0, "northing");
    }

    // Buenos Aires: (-58.3816, -34.6037) → UTM 21S (EPSG:32721)
    //   t = Transformer.from_crs(4326, 32721, always_xy=True)
    //   t.transform(-58.3816, -34.6037) → (373317.50, 6170036.17)
    #[test]
    fn buenos_aires_wgs84_to_utm21s() {
        let (e, n) = wgs84_to_utm(-58.3816, -34.6037, 21, false);
        assert_close(e, 373_317.50, 1.0, "easting");
        assert_close(n, 6_170_036.17, 1.0, "northing");
    }

    // Equator at zone 30 central meridian (-3°): easting should be 500000
    #[test]
    fn equator_central_meridian() {
        let (e, n) = wgs84_to_utm(-3.0, 0.0, 30, true);
        assert_close(e, 500_000.0, 0.01, "easting at CM");
        assert_close(n, 0.0, 0.01, "northing at equator");
    }

    #[test]
    fn reproject_bbox_wgs84_noop() {
        let bbox = BBox::new(-3.75, 40.40, -3.70, 40.45);
        let result = reproject_bbox_to_cog(&bbox, 4326);
        assert!((result.min_x - bbox.min_x).abs() < f64::EPSILON);
        assert!((result.min_y - bbox.min_y).abs() < f64::EPSILON);
        assert!((result.max_x - bbox.max_x).abs() < f64::EPSILON);
        assert!((result.max_y - bbox.max_y).abs() < f64::EPSILON);
    }

    #[test]
    fn reproject_bbox_unknown_epsg_noop() {
        let bbox = BBox::new(-3.75, 40.40, -3.70, 40.45);
        // Use a truly invalid EPSG code
        let result = reproject_bbox_to_cog(&bbox, 99999);
        // Unknown → return original
        assert!((result.min_x - bbox.min_x).abs() < f64::EPSILON);
    }

    #[test]
    #[cfg(feature = "projections")]
    fn reproject_bbox_web_mercator() {
        let bbox = BBox::new(-3.75, 40.40, -3.70, 40.45);
        let result = reproject_bbox_to_cog(&bbox, 3857);
        // Web Mercator: coordinates in metres
        assert!(
            result.min_x.abs() > 1000.0,
            "expected metres, got {}",
            result.min_x
        );
    }

    #[test]
    fn reproject_bbox_madrid_utm30n() {
        let bbox = BBox::new(-3.75, 40.40, -3.70, 40.45);
        let result = reproject_bbox_to_cog(&bbox, 32630);

        // Result should be in UTM metres, not degrees
        assert!(result.min_x > 100_000.0, "easting should be in metres");
        assert!(result.min_y > 4_000_000.0, "northing should be in metres");
        assert!(result.max_x > result.min_x);
        assert!(result.max_y > result.min_y);

        // Width should be roughly 4km (0.05° lon at 40°N ≈ 4.3 km)
        let width = result.max_x - result.min_x;
        assert!(
            width > 3_000.0 && width < 6_000.0,
            "width ~4km, got {width}"
        );

        // Height should be roughly 5.5km (0.05° lat ≈ 5.5 km)
        let height = result.max_y - result.min_y;
        assert!(
            height > 4_000.0 && height < 7_000.0,
            "height ~5.5km, got {height}"
        );
    }

    #[test]
    #[cfg(feature = "projections")]
    fn reproject_bbox_lambert() {
        // Test Lambert Conformal Conic (EPSG:2154 — France Lambert-93)
        let bbox = BBox::new(2.0, 48.5, 3.0, 49.0); // Paris area
        // Test proj4rs directly
        let result = super::reproject_bbox_proj4rs(&bbox, 2154);
        assert!(result.is_some(), "proj4rs returned None for EPSG:2154");
        let r = result.unwrap();
        eprintln!(
            "Lambert-93 result: ({}, {}) to ({}, {})",
            r.min_x, r.min_y, r.max_x, r.max_y
        );
        // Lambert-93 Paris: x ~600000-700000, y ~6800000-6900000
        assert!(
            r.min_x > 500_000.0,
            "expected metres x > 500000, got {}",
            r.min_x
        );
        assert!(
            r.min_y > 6_000_000.0,
            "expected metres y > 6M, got {}",
            r.min_y
        );
    }

    #[test]
    #[cfg(feature = "projections")]
    fn reproject_bbox_ease_grid_2_global() {
        // EPSG:6933 is `+proj=cea`, which proj4rs only builds with its
        // `esri` feature; before enabling it this returned None.
        let bbox = BBox::new(10.0, 45.0, 10.0, 45.0);
        let r = super::reproject_bbox_proj4rs(&bbox, 6933).expect("EPSG:6933 must load");
        // Closed-form EASE-Grid 2.0 (and pyproj): (964 862.80, 5 180 102.33).
        assert!((r.min_x - 964_862.802_509).abs() < 1e-3, "{}", r.min_x);
        assert!((r.min_y - 5_180_102.328_839).abs() < 1e-3, "{}", r.min_y);
    }

    #[test]
    fn reproject_bbox_southern_hemisphere() {
        // Bbox around Buenos Aires
        let bbox = BBox::new(-58.40, -34.62, -58.35, -34.58);
        let result = reproject_bbox_to_cog(&bbox, 32721);

        assert!(result.min_x > 100_000.0, "easting in metres");
        // In UTM south, northing is offset by 10_000_000
        assert!(result.min_y > 6_000_000.0, "northing with south offset");
        assert!(result.max_x > result.min_x);
        assert!(result.max_y > result.min_y);
    }

    #[test]
    fn modis_sinusoidal_bbox_central_chile() {
        // 1x1 degree box in central Chile, inside MODIS tile h12v12
        // (x -6 671 703..-5 559 753, y -4 447 802..-3 335 852).
        use surtgis_core::crs::{CRS, Sinusoidal};
        let bbox = BBox::new(-71.5, -35.5, -70.5, -34.5);
        let crs = CRS::from_proj(Sinusoidal::MODIS.to_proj_string());
        let r = bbox_in_cog_crs(&bbox, None, Some(&crs));
        let s = Sinusoidal::MODIS;
        // West of the central meridian x = R·λ·cos φ is most negative at
        // the parallel nearest the equator (-34.5) and least negative at
        // the one farthest from it (-35.5); y is linear in latitude.
        let (x0, _) = s.forward(-71.5, -34.5).unwrap();
        let (x1, _) = s.forward(-70.5, -35.5).unwrap();
        assert!((r.min_x - x0).abs() < 1e-6 && (r.max_x - x1).abs() < 1e-6);
        assert!((r.min_y - s.forward(0.0, -35.5).unwrap().1).abs() < 1e-6);
        assert!((r.max_y - s.forward(0.0, -34.5).unwrap().1).abs() < 1e-6);
        assert!(r.min_x > -6_671_703.0 && r.max_x < -5_559_753.0, "{r:?}");
        assert!(r.min_y > -4_447_802.0 && r.max_y < -3_335_852.0, "{r:?}");
        // The STAC item's EPSG still wins over the COG CRS.
        let utm = bbox_in_cog_crs(&bbox, Some(32719), Some(&crs));
        assert!(utm.min_x > 100_000.0 && utm.min_y > 6_000_000.0);
    }

    #[test]
    fn sinusoidal_bbox_spanning_equator_samples_it() {
        use surtgis_core::crs::Sinusoidal;
        let s = Sinusoidal::MODIS;
        let r = reproject_bbox_to_sinusoidal(&BBox::new(10.0, -40.0, 20.0, 40.0), &s).unwrap();
        // Widest at the equator: x = R·20° there, not at ±40° (cos 40° = 0.77).
        assert!((r.max_x - s.forward(20.0, 0.0).unwrap().0).abs() < 1e-6);
    }
}
