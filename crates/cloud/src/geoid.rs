//! Vertical datum conversion between the WGS 84 ellipsoid and the EGM96
//! and EGM2008 geoids.
//!
//! Global DEMs disagree on their vertical reference: Copernicus GLO-30 and
//! FABDEM are EGM2008 heights, SRTM/NASADEM, ALOS AW3D30 and GEM-15 are
//! EGM96 heights, USGS 3DEP is NAVD88, ICESat-2 and GNSS give ellipsoidal
//! heights. Comparing or
//! averaging them without converting leaves a smooth offset of up to a few
//! metres in mountains.
//!
//! The geoid undulation `N` (geoid height above the ellipsoid) comes from
//! the NGA grids PROJ publishes as Cloud Optimized GeoTIFFs on its CDN
//! (`us_nga_egm96_15.tif`, 15′; `us_nga_egm08_25.tif`, 2.5′): only the
//! window around the raster is read, bilinearly warped onto its grid.
//! Then `H_to = H_from + N_from − N_to`, with `N = 0` for the ellipsoid.
//!
//! **NAVD88** (conterminous US) is realised by the GEOID18 model, whose
//! undulation is relative to the **NAD83(2011)** ellipsoid, not WGS 84: the
//! two frames differ by about a metre in ellipsoidal height across the US.
//! Its `N` relative to WGS 84 (taken as ITRF2014) is therefore GEOID18
//! (`us_noaa_g2018u0.tif`) plus the ellipsoidal-height shift of the NGS
//! Helmert transformation ITRF2014 → NAD83(2011) (EPSG dataset, the
//! parameters PROJ uses), evaluated at its reference epoch 2010.0. Plate
//! motion since then (a few cm) is ignored. Outside GEOID18's coverage the
//! result is NaN.

use surtgis_core::raster::{GeoTransform, Raster};
use surtgis_core::warp::{self, GridSpec, Resampling, Transformer};

use crate::CogReaderOptions;
use crate::blocking::CogReaderBlocking;
use crate::error::{CloudError, Result};
use crate::tile_index::BBox;

/// A vertical reference for elevations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerticalDatum {
    /// Heights above the WGS 84 ellipsoid (GNSS, ICESat-2).
    Ellipsoid,
    /// Orthometric heights on the EGM96 geoid.
    Egm96,
    /// Orthometric heights on the EGM2008 geoid.
    Egm2008,
    /// NAVD88 orthometric heights (conterminous US), via GEOID18 on
    /// NAD83(2011).
    Navd88,
}

impl VerticalDatum {
    /// Parse `ellipsoid`/`wgs84`, `egm96`, `egm2008`/`egm08`.
    pub fn parse(s: &str) -> Result<Self> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', ' '], "")
            .as_str()
        {
            "ellipsoid" | "wgs84" | "ellipsoidal" | "4979" => Ok(Self::Ellipsoid),
            "egm96" | "5773" => Ok(Self::Egm96),
            "egm2008" | "egm08" | "3855" => Ok(Self::Egm2008),
            "navd88" | "5703" | "geoid18" => Ok(Self::Navd88),
            name => Err(other(format!(
                "unknown vertical datum '{name}' (ellipsoid, egm96, egm2008, navd88)"
            ))),
        }
    }

    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ellipsoid => "ellipsoid",
            Self::Egm96 => "egm96",
            Self::Egm2008 => "egm2008",
            Self::Navd88 => "navd88",
        }
    }

    /// URL of the undulation grid (`None` for the ellipsoid).
    pub fn grid_url(self) -> Option<&'static str> {
        match self {
            Self::Ellipsoid => None,
            Self::Egm96 => Some("https://cdn.proj.org/us_nga_egm96_15.tif"),
            Self::Egm2008 => Some("https://cdn.proj.org/us_nga_egm08_25.tif"),
            Self::Navd88 => Some("https://cdn.proj.org/us_noaa_g2018u0.tif"),
        }
    }
}

fn other(msg: impl Into<String>) -> CloudError {
    CloudError::Core(surtgis_core::Error::Other(msg.into()))
}

/// GRS80 semi-major axis and flattening (NAD83; WGS 84 differs by 0.1 mm).
const GRS80_A: f64 = 6_378_137.0;
const GRS80_F: f64 = 1.0 / 298.257_222_101;

fn geodetic_to_ecef(lon: f64, lat: f64, h: f64) -> [f64; 3] {
    let e2 = GRS80_F * (2.0 - GRS80_F);
    let (sl, cl) = lat.to_radians().sin_cos();
    let (so, co) = lon.to_radians().sin_cos();
    let n = GRS80_A / (1.0 - e2 * sl * sl).sqrt();
    [
        (n + h) * cl * co,
        (n + h) * cl * so,
        (n * (1.0 - e2) + h) * sl,
    ]
}

/// Ellipsoidal height of an ECEF point (iterative, converges to µm in a
/// few steps near the surface).
fn ecef_height(x: f64, y: f64, z: f64) -> f64 {
    let e2 = GRS80_F * (2.0 - GRS80_F);
    let p = x.hypot(y);
    let mut lat = z.atan2(p * (1.0 - e2));
    let mut h = 0.0;
    for _ in 0..8 {
        let sl = lat.sin();
        let n = GRS80_A / (1.0 - e2 * sl * sl).sqrt();
        h = p / lat.cos() - n;
        lat = z.atan2(p * (1.0 - e2 * n / (n + h)));
    }
    h
}

/// Ellipsoidal height in ITRF2014 of the point at height 0 on the
/// NAD83(2011) ellipsoid at (`lon`, `lat`): the inverse of the NGS
/// transformation ITRF2014 → NAD83(2011) (EPSG dataset; PROJ:
/// `+proj=helmert +x=1.0053 +y=-1.90921 +z=-0.54157 +rx=0.02678138
/// +ry=-0.00042027 +rz=0.01093206 +s=0.00036891 +t_epoch=2010
/// +convention=coordinate_frame`), at epoch 2010.0.
pub fn nad83_2011_to_itrf2014_dh(lon: f64, lat: f64) -> f64 {
    const AS: f64 = std::f64::consts::PI / (180.0 * 3600.0);
    let (tx, ty, tz) = (1.0053, -1.90921, -0.54157);
    let (rx, ry, rz) = (0.02678138 * AS, -0.00042027 * AS, 0.01093206 * AS);
    let s = 0.00036891e-6;
    let [x, y, z] = geodetic_to_ecef(lon, lat, 0.0);
    // Forward (coordinate frame): X_nad = T + (1 + s) R X_itrf with
    // R = [[1, rz, -ry], [-rz, 1, rx], [ry, -rx, 1]]. Inverse with Rᵀ
    // (the rotations are ~1e-7 rad, so the error is ~1e-14).
    let (dx, dy, dz) = (
        (x - tx) / (1.0 + s),
        (y - ty) / (1.0 + s),
        (z - tz) / (1.0 + s),
    );
    let xi = dx - rz * dy + ry * dz;
    let yi = rz * dx + dy - rx * dz;
    let zi = -ry * dx + rx * dy + dz;
    ecef_height(xi, yi, zi)
}

fn epsg_of(r: &Raster<f64>) -> Result<u32> {
    r.crs()
        .and_then(|c| c.epsg())
        .ok_or_else(|| other("raster has no EPSG code"))
}

/// Geoid undulation of `datum` (metres; 0 for the ellipsoid) on the grid
/// of `like`.
pub fn undulation_on(like: &Raster<f64>, datum: VerticalDatum) -> Result<Raster<f64>> {
    let (rows, cols) = like.shape();
    let mut out = like.with_same_meta::<f64>(rows, cols);
    out.set_nodata(Some(f64::NAN));
    let Some(url) = datum.grid_url() else {
        out.data_mut().fill(0.0);
        return Ok(out);
    };
    let grid = GridSpec {
        transform: *like.transform(),
        rows,
        cols,
        epsg: epsg_of(like)?,
    };
    let tf = Transformer::new(4326, grid.epsg)?;
    let lonlat = warp::source_window(&grid, &tf, 2)?;
    // A margin of two geoid cells for the bilinear support.
    let m = 0.5;
    // GEOID18 uses longitudes 0..360 (east); the global grids -180..180.
    let lon_shift = if datum == VerticalDatum::Navd88 {
        360.0
    } else {
        0.0
    };
    let bbox = BBox::new(
        (lonlat.min_x - m).max(-180.0) + lon_shift,
        (lonlat.min_y - m).max(-90.0),
        (lonlat.max_x + m).min(180.0) + lon_shift,
        (lonlat.max_y + m).min(90.0),
    );
    let mut reader = CogReaderBlocking::open(url, CogReaderOptions::default())?;
    let mut n: Raster<f64> = match reader.read_bbox(&bbox, None) {
        Ok(n) => n,
        Err(CloudError::BBoxOutside) => {
            return Err(other(format!(
                "the raster lies outside the {} grid's coverage",
                datum.name()
            )));
        }
        Err(e) => return Err(e),
    };
    let mut src_gt: GeoTransform = *n.transform();
    if datum == VerticalDatum::Navd88 {
        src_gt.origin_x -= lon_shift;
        n.set_transform(src_gt);
        // GEOID18 is relative to NAD83(2011): add the ellipsoidal-height
        // shift to ITRF2014 (≈ WGS 84) at each grid node.
        let (r, c) = n.shape();
        for i in 0..r {
            for j in 0..c {
                let lon = src_gt.origin_x + (j as f64 + 0.5) * src_gt.pixel_width;
                let lat = src_gt.origin_y + (i as f64 + 0.5) * src_gt.pixel_height;
                n.data_mut()[[i, j]] += nad83_2011_to_itrf2014_dh(lon, lat);
            }
        }
    }
    let warped = warp::warp(&[n], &src_gt, &tf, &grid, Resampling::Bilinear)?;
    let w = warped.into_iter().next().expect("one band");
    *out.data_mut() = w.data().clone();
    Ok(out)
}

/// Convert `dem` heights from `from` to `to` (`H_to = H_from + N_from −
/// N_to`). Nodata/NaN cells stay NaN.
pub fn convert_vertical(
    dem: &Raster<f64>,
    from: VerticalDatum,
    to: VerticalDatum,
) -> Result<Raster<f64>> {
    let mut out = dem.clone();
    if let Some(nd) = dem.nodata().filter(|v| !v.is_nan()) {
        out.data_mut()
            .mapv_inplace(|v| if v == nd { f64::NAN } else { v });
    }
    out.set_nodata(Some(f64::NAN));
    if from == to {
        return Ok(out);
    }
    let n_from = undulation_on(dem, from)?;
    let n_to = undulation_on(dem, to)?;
    ndarray::Zip::from(out.data_mut())
        .and(n_from.data())
        .and(n_to.data())
        .for_each(|h, &a, &b| *h += a - b);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datum_names_parse() {
        assert_eq!(VerticalDatum::parse("EGM96").unwrap(), VerticalDatum::Egm96);
        assert_eq!(
            VerticalDatum::parse("egm08").unwrap(),
            VerticalDatum::Egm2008
        );
        assert_eq!(
            VerticalDatum::parse("EGM-2008").unwrap(),
            VerticalDatum::Egm2008
        );
        assert_eq!(
            VerticalDatum::parse("wgs84").unwrap(),
            VerticalDatum::Ellipsoid
        );
        assert_eq!(
            VerticalDatum::parse("NAVD88").unwrap(),
            VerticalDatum::Navd88
        );
        assert!(VerticalDatum::parse("ngvd29").is_err());
    }

    #[test]
    fn same_datum_is_identity_without_network() {
        let mut r = Raster::<f64>::new(2, 2);
        r.data_mut()[[0, 0]] = 10.0;
        let out = convert_vertical(&r, VerticalDatum::Egm96, VerticalDatum::Egm96).unwrap();
        assert_eq!(out.data()[[0, 0]], 10.0);
    }

    /// The NAD83(2011) → ITRF2014 height shift equals PROJ's (`cs2cs
    /// EPSG:6319 EPSG:7912`) at four places across the US.
    #[test]
    fn nad83_to_itrf_shift_matches_proj() {
        for (lat, lon, want) in [
            (40.01, -105.28, -0.8645),
            (27.95, -82.46, -1.5392),
            (47.61, -122.33, -0.3299),
            (44.31, -69.78, -1.1572),
        ] {
            let got = nad83_2011_to_itrf2014_dh(lon, lat);
            assert!(
                (got - want).abs() < 1e-3,
                "({lat}, {lon}): {got} vs PROJ {want}"
            );
        }
    }

    /// Needs network. NAVD88 → EGM2008 at Boulder: GEOID18 −15.5845,
    /// NAD83→ITRF −0.8645, EGM2008 −15.7636 (GDAL/PROJ) → −0.6854 m.
    #[test]
    #[ignore]
    fn navd88_to_egm2008_at_boulder() {
        let mut r = Raster::<f64>::new(3, 3);
        let (x, y) = (477_000.0, 4_428_800.0); // UTM 13N, ~(−105.27, 40.01)
        r.set_transform(GeoTransform::new(x - 45.0, y + 45.0, 30.0, -30.0));
        r.set_crs(Some(surtgis_core::crs::CRS::from_epsg(32613)));
        r.data_mut().fill(1600.0);
        let out = convert_vertical(&r, VerticalDatum::Navd88, VerticalDatum::Egm2008).unwrap();
        let shift = out.data()[[1, 1]] - 1600.0;
        assert!((shift + 0.685).abs() < 0.01, "shift {shift}");
    }

    /// Needs network (PROJ CDN). Santiago: N(EGM96) ≈ 30 m; the EGM2008
    /// − EGM96 difference there is well under 2 m.
    #[test]
    #[ignore]
    fn santiago_undulations_from_the_proj_cdn() {
        let mut r = Raster::<f64>::new(4, 4);
        r.set_transform(GeoTransform::new(350_000.0, 6_300_000.0, 30.0, -30.0));
        r.set_crs(Some(surtgis_core::crs::CRS::from_epsg(32719)));
        let n96 = undulation_on(&r, VerticalDatum::Egm96).unwrap();
        let n08 = undulation_on(&r, VerticalDatum::Egm2008).unwrap();
        let (a, b) = (n96.data()[[1, 1]], n08.data()[[1, 1]]);
        assert!((20.0..40.0).contains(&a), "N96 {a}");
        assert!((a - b).abs() < 2.0, "N96 {a} vs N08 {b}");
    }
}
