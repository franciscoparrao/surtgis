//! Vertical datum conversion between the WGS 84 ellipsoid and the EGM96
//! and EGM2008 geoids.
//!
//! Global DEMs disagree on their vertical reference: Copernicus GLO-30 and
//! FABDEM are EGM2008 heights, SRTM/NASADEM, ALOS AW3D30 and GEM-15 are
//! EGM96 heights, ICESat-2 and GNSS give ellipsoidal heights. Comparing or
//! averaging them without converting leaves a smooth offset of up to a few
//! metres in mountains.
//!
//! The geoid undulation `N` (geoid height above the ellipsoid) comes from
//! the NGA grids PROJ publishes as Cloud Optimized GeoTIFFs on its CDN
//! (`us_nga_egm96_15.tif`, 15′; `us_nga_egm08_25.tif`, 2.5′): only the
//! window around the raster is read, bilinearly warped onto its grid.
//! Then `H_to = H_from + N_from − N_to`, with `N = 0` for the ellipsoid.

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
            name => Err(other(format!(
                "unknown vertical datum '{name}' (ellipsoid, egm96, egm2008)"
            ))),
        }
    }

    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ellipsoid => "ellipsoid",
            Self::Egm96 => "egm96",
            Self::Egm2008 => "egm2008",
        }
    }

    /// URL of the undulation grid (`None` for the ellipsoid).
    pub fn grid_url(self) -> Option<&'static str> {
        match self {
            Self::Ellipsoid => None,
            Self::Egm96 => Some("https://cdn.proj.org/us_nga_egm96_15.tif"),
            Self::Egm2008 => Some("https://cdn.proj.org/us_nga_egm08_25.tif"),
        }
    }
}

fn other(msg: impl Into<String>) -> CloudError {
    CloudError::Core(surtgis_core::Error::Other(msg.into()))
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
    let bbox = BBox::new(
        (lonlat.min_x - m).max(-180.0),
        (lonlat.min_y - m).max(-90.0),
        (lonlat.max_x + m).min(180.0),
        (lonlat.max_y + m).min(90.0),
    );
    let mut reader = CogReaderBlocking::open(url, CogReaderOptions::default())?;
    let n: Raster<f64> = reader.read_bbox(&bbox, None)?;
    let src_gt: GeoTransform = *n.transform();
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
        assert!(VerticalDatum::parse("navd88").is_err());
    }

    #[test]
    fn same_datum_is_identity_without_network() {
        let mut r = Raster::<f64>::new(2, 2);
        r.data_mut()[[0, 0]] = 10.0;
        let out = convert_vertical(&r, VerticalDatum::Egm96, VerticalDatum::Egm96).unwrap();
        assert_eq!(out.data()[[0, 0]], 10.0);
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
