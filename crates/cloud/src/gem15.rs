//! GEM-15: Google's global 15 m elevation models (Batchu et al., 2026,
//! EarthArXiv 16034; CC BY 4.0), read by range from the public bucket.
//!
//! The dataset is a grid of 1° × 1° tiles, each a pair of Cloud Optimized
//! GeoTIFFs in the tile's own UTM zone at 15 m: a five-band surface file
//! (mean DSM, 5th/50th/95th percentiles, standard deviation of the
//! sub-cell heights) and a one-band bare-earth DTM. Heights are EGM96.
//! There is no STAC API (only a static catalog), so tiles are addressed by
//! name: `gem-15/<lat10>_<lon10>/w<lon>s<lat>/{dsm,dtm}/zall/mosaic.tif`,
//! with `m` for negative numbers (`m40_m80/wm71sm34` holds lon −71…−70,
//! lat −34…−33).
//!
//! [`fetch`] reads the window of every tile that a lon/lat box touches and
//! warps it onto one grid (by default the UTM zone of the box centre at
//! 15 m, aligned with the tiles so same-zone cells are copied unchanged),
//! across UTM zones if needed. Tiles outside the coverage (Russia, China,
//! Mongolia, Greenland, open ocean) are reported, not fatal; masked cells
//! (water, stereo failures) are NaN.

use surtgis_core::raster::{GeoTransform, Raster};
use surtgis_core::warp::{self, Bounds, GridSpec, Resampling, Transformer};

use crate::CogReaderOptions;
use crate::blocking::CogReaderBlocking;
use crate::error::{CloudError, Result};
use crate::tile_index::BBox;

/// Root of the public GEM-15 bucket.
pub const GEM15_BASE: &str = "https://storage.googleapis.com/climate-and-sustainability/gem-15";

/// Native grid spacing, metres.
pub const GEM15_RES: f64 = 15.0;

/// A GEM-15 layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Gem15Layer {
    /// Block-mean surface elevation (DSM).
    Dsm,
    /// 5th percentile of the sub-cell surface heights.
    DsmP5,
    /// Median of the sub-cell surface heights.
    DsmP50,
    /// 95th percentile of the sub-cell surface heights.
    DsmP95,
    /// Standard deviation of the sub-cell surface heights (roughness).
    DsmStd,
    /// Bare-earth terrain (DTM).
    Dtm,
}

impl Gem15Layer {
    /// Parse a layer name (`dsm`, `dsm_p5`, `dsm_p50`, `dsm_p95`,
    /// `dsm_std`, `dtm`; the dataset's `dsm_percentile_5` etc. also work).
    pub fn parse(s: &str) -> Result<Self> {
        Ok(
            match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                "dsm" => Self::Dsm,
                "dsm_p5" | "p5" | "dsm_percentile_5" => Self::DsmP5,
                "dsm_p50" | "p50" | "dsm_percentile_50" => Self::DsmP50,
                "dsm_p95" | "p95" | "dsm_percentile_95" => Self::DsmP95,
                "dsm_std" | "std" | "dsm_sd" => Self::DsmStd,
                "dtm" => Self::Dtm,
                other => {
                    return Err(other_err(format!(
                        "unknown GEM-15 layer '{other}' (dsm, dsm_p5, dsm_p50, dsm_p95, dsm_std, dtm)"
                    )));
                }
            },
        )
    }

    /// File (`dsm` or `dtm`) and 0-based band within it.
    fn file_band(self) -> (&'static str, usize) {
        match self {
            Self::Dsm => ("dsm", 0),
            Self::DsmP5 => ("dsm", 1),
            Self::DsmP50 => ("dsm", 2),
            Self::DsmP95 => ("dsm", 3),
            Self::DsmStd => ("dsm", 4),
            Self::Dtm => ("dtm", 0),
        }
    }

    /// Whether the layer is an elevation (EGM96 heights) rather than a
    /// spread in metres.
    pub fn is_height(self) -> bool {
        !matches!(self, Self::DsmStd)
    }
}

fn other_err(msg: impl Into<String>) -> CloudError {
    CloudError::Core(surtgis_core::Error::Other(msg.into()))
}

fn signed(v: i32) -> String {
    if v < 0 {
        format!("m{}", -v)
    } else {
        v.to_string()
    }
}

/// Name of the tile whose south-west corner is (`lon`, `lat`), e.g.
/// `wm71sm34` for (−71, −34).
pub fn tile_name(lon: i32, lat: i32) -> String {
    format!("w{}s{}", signed(lon), signed(lat))
}

/// URL of `layer`'s file for the tile at (`lon`, `lat`).
pub fn tile_url(lon: i32, lat: i32, layer: Gem15Layer) -> String {
    let fold = |v: i32| {
        let f = v.div_euclid(10) * 10;
        if f < 0 {
            format!("m{}", -f)
        } else {
            format!("p{f}")
        }
    };
    let (file, _) = layer.file_band();
    format!(
        "{GEM15_BASE}/{}_{}/{}/{file}/zall/mosaic.tif",
        fold(lat),
        fold(lon),
        tile_name(lon, lat)
    )
}

/// South-west corners of the 1° tiles a lon/lat box touches.
pub fn tiles_for_bbox(lonlat: &BBox) -> Vec<(i32, i32)> {
    let lon0 = lonlat.min_x.floor() as i32;
    let lon1 = (lonlat.max_x.ceil() as i32 - 1).max(lon0);
    let lat0 = lonlat.min_y.floor() as i32;
    let lat1 = (lonlat.max_y.ceil() as i32 - 1).max(lat0);
    let mut v = vec![];
    for lat in lat0..=lat1 {
        for lon in lon0..=lon1 {
            v.push((lon, lat));
        }
    }
    v
}

/// UTM EPSG code (WGS 84) of the zone containing (`lon`, `lat`).
pub fn utm_epsg(lon: f64, lat: f64) -> u32 {
    let zone = (((lon + 180.0) / 6.0).floor() as i64).clamp(0, 59) as u32 + 1;
    if lat >= 0.0 {
        32600 + zone
    } else {
        32700 + zone
    }
}

/// What [`fetch`] read.
#[derive(Debug)]
pub struct Gem15Result {
    /// The mosaic on the target grid; NaN where no tile has data.
    pub raster: Raster<f64>,
    /// Tiles that were read.
    pub tiles: Vec<String>,
    /// Tiles that do not exist (outside the GEM-15 coverage).
    pub missing: Vec<String>,
}

/// Parameters of [`fetch`].
#[derive(Debug, Clone)]
pub struct Gem15Params {
    /// Area, in degrees (EPSG:4326): min lon, min lat, max lon, max lat.
    pub bbox: BBox,
    /// Layer to read.
    pub layer: Gem15Layer,
    /// Target CRS; `None` = UTM zone of the box centre.
    pub epsg: Option<u32>,
    /// Target cell size in target units; `None` = 15 m (only for a
    /// projected target).
    pub resolution: Option<f64>,
}

/// Read `params.layer` over `params.bbox` from every GEM-15 tile it
/// touches and mosaic it on one grid.
pub fn fetch(params: &Gem15Params) -> Result<Gem15Result> {
    let b = params.bbox;
    if !(b.min_x < b.max_x && b.min_y < b.max_y)
        || b.min_x < -180.0
        || b.max_x > 180.0
        || b.min_y < -90.0
        || b.max_y > 90.0
    {
        return Err(other_err(format!(
            "bbox must be min_lon,min_lat,max_lon,max_lat in degrees, got {},{},{},{}",
            b.min_x, b.min_y, b.max_x, b.max_y
        )));
    }
    let epsg = params
        .epsg
        .unwrap_or_else(|| utm_epsg(0.5 * (b.min_x + b.max_x), 0.5 * (b.min_y + b.max_y)));
    let tf_box = Transformer::new(4326, epsg)?;
    let res = match (params.resolution, tf_box.dst_is_geographic()) {
        (Some(r), _) if r > 0.0 => r,
        (Some(r), _) => return Err(other_err(format!("resolution {r} must be > 0"))),
        (None, false) => GEM15_RES,
        (None, true) => {
            return Err(other_err(
                "a geographic target CRS needs an explicit resolution (degrees)",
            ));
        }
    };
    // Target grid: the box in the target CRS, snapped outward to the
    // resolution so 15 m grids line up with the tiles (aligned to the UTM
    // origin) and same-zone cells are copied, not interpolated.
    let box_gt = GeoTransform::new(b.min_x, b.max_y, b.max_x - b.min_x, -(b.max_y - b.min_y));
    let tb = warp::target_bounds(&box_gt, 1, 1, &tf_box)?;
    let snap = Bounds {
        min_x: (tb.min_x / res).floor() * res,
        min_y: (tb.min_y / res).floor() * res,
        max_x: (tb.max_x / res).ceil() * res,
        max_y: (tb.max_y / res).ceil() * res,
    };
    let cols = ((snap.max_x - snap.min_x) / res).round() as usize;
    let rows = ((snap.max_y - snap.min_y) / res).round() as usize;
    if rows == 0 || cols == 0 {
        return Err(other_err("empty target grid"));
    }
    if (rows as u64) * (cols as u64) > 1 << 31 {
        return Err(other_err(format!(
            "target grid {cols}×{rows} is too large; use a smaller box or a coarser resolution"
        )));
    }
    let grid = GridSpec {
        transform: GeoTransform::new(snap.min_x, snap.max_y, res, -res),
        rows,
        cols,
        epsg,
    };
    let mut out = Raster::<f64>::filled(rows, cols, f64::NAN);
    out.set_transform(grid.transform);
    out.set_crs(Some(surtgis_core::crs::CRS::from_epsg(epsg)));
    out.set_nodata(Some(f64::NAN));

    let (_, band) = params.layer.file_band();
    let (mut tiles, mut missing) = (vec![], vec![]);
    for (lon, lat) in tiles_for_bbox(&b) {
        let name = tile_name(lon, lat);
        let url = tile_url(lon, lat, params.layer);
        let mut reader = match CogReaderBlocking::open(&url, CogReaderOptions::default()) {
            Ok(r) => r,
            Err(e) if matches!(e.status(), Some(403 | 404)) => {
                missing.push(name);
                continue;
            }
            Err(e) => return Err(e),
        };
        let meta = reader.metadata();
        let tile_epsg = meta
            .crs
            .as_ref()
            .and_then(|c| c.epsg())
            .ok_or_else(|| other_err(format!("{name}: no EPSG code")))?;
        let tf = Transformer::new(tile_epsg, epsg)?;
        let win = warp::source_window(&grid, &tf, 2)?;
        // Overview: the coarsest one still at least as fine as the target.
        let native = meta.geo_transform.pixel_width.abs();
        let target_in_tile = if tile_epsg == epsg {
            res
        } else {
            win.width() / cols.max(1) as f64
        };
        let mut level = 0usize;
        while level < meta.num_overviews && native * (1u64 << (level + 1)) as f64 <= target_in_tile
        {
            level += 1;
        }
        let bbox = BBox::new(win.min_x, win.min_y, win.max_x, win.max_y);
        let ov = if level == 0 { None } else { Some(level) };
        let r: Raster<f64> = match reader.read_bbox_band(&bbox, ov, band) {
            Ok(r) => r,
            Err(CloudError::BBoxOutside) => continue,
            Err(e) => return Err(e),
        };
        let src_gt = *r.transform();
        let w = warp::warp(&[r], &src_gt, &tf, &grid, Resampling::Bilinear)?;
        let w = w.into_iter().next().expect("one band");
        ndarray::Zip::from(out.data_mut())
            .and(w.data())
            .for_each(|o, &v| {
                if o.is_nan() && v.is_finite() {
                    *o = v;
                }
            });
        tiles.push(name);
    }
    if tiles.is_empty() {
        return Err(other_err(format!(
            "no GEM-15 tile covers the box (missing: {}); GEM-15 does not cover Russia, \
             China, Mongolia, Greenland or open water",
            missing.join(", ")
        )));
    }
    Ok(Gem15Result {
        raster: out,
        tiles,
        missing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_names_and_urls_follow_the_bucket_layout() {
        assert_eq!(tile_name(-71, -34), "wm71sm34");
        assert_eq!(tile_name(0, 40), "w0s40");
        assert_eq!(tile_name(-41, -10), "wm41sm10");
        assert_eq!(
            tile_url(-71, -34, Gem15Layer::Dtm),
            format!("{GEM15_BASE}/m40_m80/wm71sm34/dtm/zall/mosaic.tif")
        );
        assert_eq!(
            tile_url(-41, -10, Gem15Layer::DsmStd),
            format!("{GEM15_BASE}/m10_m50/wm41sm10/dsm/zall/mosaic.tif")
        );
        assert_eq!(
            tile_url(-71, 3, Gem15Layer::Dsm),
            format!("{GEM15_BASE}/p0_m80/wm71s3/dsm/zall/mosaic.tif")
        );
        assert_eq!(
            tile_url(2, 41, Gem15Layer::Dtm),
            format!("{GEM15_BASE}/p40_p0/w2s41/dtm/zall/mosaic.tif")
        );
    }

    #[test]
    fn boxes_map_to_the_tiles_they_touch() {
        let t = tiles_for_bbox(&BBox::new(-70.56, -33.53, -70.44, -33.44));
        assert_eq!(t, vec![(-71, -34)]);
        let t = tiles_for_bbox(&BBox::new(-70.5, -33.5, -69.5, -32.5));
        assert_eq!(t.len(), 4);
        // A box ending exactly on a degree does not pull the next tile.
        assert_eq!(
            tiles_for_bbox(&BBox::new(-71.0, -34.0, -70.0, -33.0)).len(),
            1
        );
    }

    #[test]
    fn utm_zones() {
        assert_eq!(utm_epsg(-70.5, -33.5), 32719);
        assert_eq!(utm_epsg(-72.1, -33.5), 32718);
        assert_eq!(utm_epsg(2.3, 48.8), 32631);
    }

    /// Needs network. Macul (Santiago): the DTM is valid, plausible, and
    /// a box across the 72° W zone boundary mosaics two zones.
    #[test]
    #[ignore]
    fn macul_dtm_from_the_public_bucket() {
        let r = fetch(&Gem15Params {
            bbox: BBox::new(-70.56, -33.53, -70.50, -33.47),
            layer: Gem15Layer::Dtm,
            epsg: None,
            resolution: None,
        })
        .unwrap();
        assert_eq!(r.tiles, vec!["wm71sm34".to_string()]);
        let v: Vec<f64> = r
            .raster
            .data()
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        assert!(v.len() > r.raster.len() * 9 / 10);
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        assert!((500.0..1500.0).contains(&mean), "mean elevation {mean}");

        let cross = fetch(&Gem15Params {
            bbox: BBox::new(-72.03, -35.95, -71.97, -35.90),
            layer: Gem15Layer::Dtm,
            epsg: None,
            resolution: None,
        })
        .unwrap();
        assert_eq!(cross.tiles.len(), 2, "{:?}", cross.tiles);
        let finite = cross.raster.data().iter().filter(|v| v.is_finite()).count();
        assert!(
            finite > cross.raster.len() * 9 / 10,
            "{finite} of {}",
            cross.raster.len()
        );
    }
}
