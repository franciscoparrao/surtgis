//! GeoTIFF GeoKey directory <-> [`CRS`], shared by every reader and writer.
//!
//! A GeoTIFF names its CRS with an EPSG code under `ProjectedCSTypeGeoKey`
//! (3072) or `GeographicTypeGeoKey` (2048). When the CRS has no EPSG code
//! the code is 32767 ("user-defined") and the projection is spelled out in
//! further keys, with its numeric parameters in `GeoDoubleParamsTag`
//! (34736). MODIS land products (Planetary Computer `modis-*` collections)
//! are the common case: the MODIS sinusoidal grid,
//! `+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs`.
//!
//! Before this module the readers took 32767 for an EPSG code, so a MODIS
//! tile came out as `EPSG:32767`, a CRS that does not exist: nothing could
//! transform into it and `stac fetch-mosaic` could not clip MODIS tiles.
//! Decoding covers EPSG codes and the user-defined sinusoidal projection;
//! any other user-defined CRS decodes to `None` (unknown) instead of a
//! fake code.

use super::CRS;

/// The GeoTIFF "user-defined" code: the CRS is described by other keys.
pub const USER_DEFINED: u32 = 32767;

/// `GeoDoubleParamsTag`: a key stored at this location indexes the doubles.
const GEO_DOUBLE_PARAMS_TAG: u32 = 34736;

/// `ProjCoordTransGeoKey` value for the sinusoidal projection.
const CT_SINUSOIDAL: u32 = 24;

/// EPSG unit codes used by the GeoKeys below.
const UNIT_METRE: u32 = 9001;
const UNIT_RADIAN: u32 = 9101;
const UNIT_DEGREE: u32 = 9102;

/// Sinusoidal (Sanson-Flamsteed) projection parameters.
///
/// Only the spherical form is projected ([`Sinusoidal::forward`] /
/// [`Sinusoidal::inverse`] return `None` on an ellipsoid); it is the one
/// the MODIS grid uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sinusoidal {
    /// Central meridian, degrees.
    pub lon_0: f64,
    /// False easting, metres.
    pub x_0: f64,
    /// False northing, metres.
    pub y_0: f64,
    /// Semi-major axis, metres.
    pub a: f64,
    /// Semi-minor axis, metres (`== a` for a sphere).
    pub b: f64,
}

impl Sinusoidal {
    /// The MODIS land grid: a sphere of radius 6 371 007.181 m.
    pub const MODIS: Sinusoidal = Sinusoidal {
        lon_0: 0.0,
        x_0: 0.0,
        y_0: 0.0,
        a: 6_371_007.181,
        b: 6_371_007.181,
    };

    /// Whether the figure is a sphere (`a == b`).
    pub fn is_spherical(&self) -> bool {
        (self.a - self.b).abs() <= 1e-9 * self.a
    }

    /// PROJ string, e.g. the MODIS grid gives
    /// `+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs`.
    pub fn to_proj_string(&self) -> String {
        let figure = if self.is_spherical() {
            format!("+R={}", self.a)
        } else {
            format!("+a={} +b={}", self.a, self.b)
        };
        format!(
            "+proj=sinu +lon_0={} +x_0={} +y_0={} {} +units=m +no_defs",
            self.lon_0, self.x_0, self.y_0, figure
        )
    }

    /// Parse a `+proj=sinu` PROJ string (`+R`, or `+a` with `+b`; metres).
    /// `None` for any other projection or unit.
    pub fn from_proj_string(proj: &str) -> Option<Self> {
        let mut is_sinu = false;
        let (mut lon_0, mut x_0, mut y_0) = (0.0, 0.0, 0.0);
        let (mut r, mut a, mut b) = (None, None, None);
        for tok in proj.split_whitespace() {
            let tok = tok.trim_start_matches('+');
            let (k, v) = tok.split_once('=').unwrap_or((tok, ""));
            let num = || v.parse::<f64>().ok();
            match k {
                "proj" => is_sinu = v == "sinu",
                "lon_0" => lon_0 = num()?,
                "x_0" => x_0 = num()?,
                "y_0" => y_0 = num()?,
                "R" => r = Some(num()?),
                "a" => a = Some(num()?),
                "b" => b = Some(num()?),
                "units" if v != "m" => return None,
                _ => {}
            }
        }
        if !is_sinu {
            return None;
        }
        let (a, b) = match (r, a, b) {
            (Some(r), _, _) => (r, r),
            (None, Some(a), Some(b)) => (a, b),
            (None, Some(a), None) => (a, a),
            _ => return None,
        };
        Some(Sinusoidal {
            lon_0,
            x_0,
            y_0,
            a,
            b,
        })
    }

    /// Longitude/latitude (degrees) to projected metres. Spherical only.
    pub fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !self.is_spherical() || !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let lat = lat_deg.clamp(-90.0, 90.0).to_radians();
        let dlon = (lon_deg - self.lon_0).to_radians();
        Some((
            self.x_0 + self.a * dlon * lat.cos(),
            self.y_0 + self.a * lat,
        ))
    }

    /// Projected metres to longitude/latitude (degrees). Spherical only;
    /// `None` outside the projection's domain (|lat| > 90°, or at a pole).
    pub fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !self.is_spherical() {
            return None;
        }
        let lat = (y - self.y_0) / self.a;
        if lat.is_nan() || lat.abs() >= std::f64::consts::FRAC_PI_2 {
            return None;
        }
        let lon = self.lon_0.to_radians() + (x - self.x_0) / (self.a * lat.cos());
        Some((lon.to_degrees(), lat.to_degrees()))
    }
}

/// One GeoKey value: a SHORT stored in the directory or a DOUBLE in 34736.
#[derive(Clone, Copy)]
enum KeyValue {
    Short(u32),
    Double(f64),
}

/// Parse the GeoKey directory into `(key id, value)` pairs. Keys stored in
/// the ASCII tag (34737) are skipped: no decoding rule needs them.
fn parse_keys(dir: &[u32], doubles: &[f64]) -> Vec<(u32, KeyValue)> {
    let Some(&n) = dir.get(3) else {
        return Vec::new();
    };
    (0..n as usize)
        .map(|i| 4 + i * 4)
        .take_while(|&base| base + 3 < dir.len())
        .filter_map(|base| {
            let (id, loc, val) = (dir[base], dir[base + 1], dir[base + 3]);
            match loc {
                0 => Some((id, KeyValue::Short(val))),
                GEO_DOUBLE_PARAMS_TAG => doubles
                    .get(val as usize)
                    .map(|&d| (id, KeyValue::Double(d))),
                _ => None,
            }
        })
        .collect()
}

/// Decode a GeoKey directory (`GeoKeyDirectoryTag`, 34735, widened to
/// `u32`) and its `GeoDoubleParamsTag` (34736, empty when absent) into a
/// [`CRS`].
///
/// - `ProjectedCSTypeGeoKey` (3072) with an EPSG code wins, then
///   `GeographicTypeGeoKey` (2048) with one.
/// - A user-defined (32767) projected CRS decodes when it is sinusoidal
///   (`ProjCoordTransGeoKey` = 24): the MODIS grid.
/// - Anything else is `None`: an unknown CRS, never the code 32767.
pub fn crs_from_geokeys(dir: &[u32], doubles: &[f64]) -> Option<CRS> {
    let keys = parse_keys(dir, doubles);
    let short = |id: u32| {
        keys.iter().find_map(|&(k, v)| match v {
            KeyValue::Short(s) if k == id => Some(s),
            _ => None,
        })
    };
    let double = |id: u32| {
        keys.iter().find_map(|&(k, v)| match v {
            KeyValue::Double(d) if k == id => Some(d),
            _ => None,
        })
    };
    let is_code = |c: u32| c > 0 && c != USER_DEFINED;

    let projected = short(3072);
    if let Some(code) = projected.filter(|&c| is_code(c)) {
        return Some(CRS::from_epsg(code));
    }
    // User-defined projected: explicit 32767, or a projected model type
    // (1024 = 1) whose projection is given by ProjCoordTransGeoKey alone.
    if projected == Some(USER_DEFINED) || (projected.is_none() && short(1024) == Some(1)) {
        return user_defined_projected(&short, &double);
    }
    short(2048).filter(|&c| is_code(c)).map(CRS::from_epsg)
}

/// A user-defined projected CRS: the sinusoidal one, else `None`.
fn user_defined_projected(
    short: &dyn Fn(u32) -> Option<u32>,
    double: &dyn Fn(u32) -> Option<f64>,
) -> Option<CRS> {
    if short(3075)? != CT_SINUSOIDAL {
        return None;
    }
    // Linear unit (ProjLinearUnitsGeoKey): metres or unspecified.
    if short(3076).is_some_and(|u| u != UNIT_METRE) {
        return None;
    }
    // Angular unit (GeogAngularUnitsGeoKey) of the central meridian.
    let to_deg = match short(2054) {
        None | Some(UNIT_DEGREE) => 1.0,
        Some(UNIT_RADIAN) => 180.0 / std::f64::consts::PI,
        Some(_) => return None,
    };
    // ProjCenterLongGeoKey (GDAL writes this for sinusoidal), else
    // ProjNatOriginLongGeoKey.
    let lon_0 = double(3088).or_else(|| double(3080)).unwrap_or(0.0) * to_deg;
    let x_0 = double(3082).unwrap_or(0.0);
    let y_0 = double(3083).unwrap_or(0.0);
    let (a, b) = figure(short, double)?;
    let s = Sinusoidal {
        lon_0,
        x_0,
        y_0,
        a,
        b,
    };
    Some(CRS::from_proj(s.to_proj_string()))
}

/// Semi-axes of the geographic CRS under a user-defined projection: from
/// GeogSemiMajorAxis (2057) with GeogSemiMinorAxis (2058) or
/// GeogInvFlattening (2059), else from a WGS 84 code.
fn figure(
    short: &dyn Fn(u32) -> Option<u32>,
    double: &dyn Fn(u32) -> Option<f64>,
) -> Option<(f64, f64)> {
    if let Some(a) = double(2057).filter(|a| *a > 0.0) {
        let b = match (double(2058), double(2059)) {
            (Some(b), _) if b > 0.0 => b,
            (_, Some(inv_f)) if inv_f > 0.0 => a * (1.0 - 1.0 / inv_f),
            _ => a, // inverse flattening 0 or absent: a sphere
        };
        return Some((a, b));
    }
    // WGS 84 by GeographicType (4326), datum (6326) or ellipsoid (7030).
    if short(2048) == Some(4326) || short(2050) == Some(6326) || short(2056) == Some(7030) {
        return Some((6_378_137.0, 6_356_752.314_245_179));
    }
    None
}

/// GeoKeys for a CRS: the `GeoKeyDirectoryTag` (34735) payload and the
/// `GeoDoubleParamsTag` (34736) payload, empty when the tag is not needed.
///
/// - EPSG 4326: geographic model with `GeographicTypeGeoKey`.
/// - Other EPSG codes: projected model with `ProjectedCSTypeGeoKey`.
/// - A `+proj=sinu` PROJ string: the user-defined keys GDAL writes for
///   MODIS tiles, so GDAL/QGIS read the file back as sinusoidal.
/// - Anything else (or no CRS): projected model with no CRS keys.
pub fn geokeys_for_crs(crs: Option<&CRS>) -> (Vec<u16>, Vec<f64>) {
    // Header: version 1.1.0, then the key count.
    let with_header = |keys: &[[u16; 4]]| {
        let mut v = vec![1, 1, 0, keys.len() as u16];
        v.extend(keys.iter().flatten());
        v
    };
    const AREA: [u16; 4] = [1025, 0, 1, 1]; // RasterPixelIsArea
    let Some(crs) = crs else {
        return (with_header(&[[1024, 0, 1, 1], AREA]), Vec::new());
    };
    if let Some(epsg) = crs.epsg() {
        let keys = if epsg == 4326 {
            with_header(&[[1024, 0, 1, 2], AREA, [2048, 0, 1, epsg as u16]])
        } else {
            with_header(&[[1024, 0, 1, 1], AREA, [3072, 0, 1, epsg as u16]])
        };
        return (keys, Vec::new());
    }
    if let Some(s) = crs.sinusoidal() {
        const UD: u16 = USER_DEFINED as u16;
        const D: u16 = GEO_DOUBLE_PARAMS_TAG as u16;
        // Doubles: 0 central meridian, 1 false easting, 2 false northing,
        // 3 semi-major, 4 semi-minor. Keys in ascending id, as required.
        let keys = with_header(&[
            [1024, 0, 1, 1], // ModelTypeProjected
            AREA,
            [2048, 0, 1, UD],                   // GeographicType
            [2050, 0, 1, UD],                   // GeogGeodeticDatum
            [2054, 0, 1, UNIT_DEGREE as u16],   // GeogAngularUnits
            [2056, 0, 1, UD],                   // GeogEllipsoid
            [2057, D, 1, 3],                    // GeogSemiMajorAxis
            [2058, D, 1, 4],                    // GeogSemiMinorAxis
            [3072, 0, 1, UD],                   // ProjectedCSType
            [3074, 0, 1, UD],                   // Projection
            [3075, 0, 1, CT_SINUSOIDAL as u16], // ProjCoordTrans
            [3076, 0, 1, UNIT_METRE as u16],    // ProjLinearUnits
            [3082, D, 1, 1],                    // ProjFalseEasting
            [3083, D, 1, 2],                    // ProjFalseNorthing
            [3088, D, 1, 0],                    // ProjCenterLong
        ]);
        return (keys, vec![s.lon_0, s.x_0, s.y_0, s.a, s.b]);
    }
    (with_header(&[[1024, 0, 1, 1], AREA]), Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GeoKeys of a real MODIS tile (MCD64A1 h12v12, Planetary Computer,
    /// `modis-64A1-061`), as `listgeo`/GDAL show them.
    const MODIS_KEYS: [u32; 76] = [
        1, 1, 0, 18, 1024, 0, 1, 1, 1025, 0, 1, 1, 1026, 34737, 8, 0, 2048, 0, 1, 32767, 2049,
        34737, 153, 8, 2050, 0, 1, 32767, 2054, 0, 1, 9102, 2056, 0, 1, 32767, 2057, 34736, 1, 3,
        2058, 34736, 1, 4, 2061, 34736, 1, 5, 3072, 0, 1, 32767, 3074, 0, 1, 32767, 3075, 0, 1, 24,
        3076, 0, 1, 9001, 3082, 34736, 1, 1, 3083, 34736, 1, 2, 3088, 34736, 1, 0,
    ];
    const MODIS_DOUBLES: [f64; 6] = [0.0, 0.0, 0.0, 6371007.181, 6371007.181, 0.0];

    #[test]
    fn modis_tile_decodes_to_sinusoidal_not_epsg_32767() {
        let crs = crs_from_geokeys(&MODIS_KEYS, &MODIS_DOUBLES).expect("CRS");
        assert_eq!(crs.epsg(), None, "32767 is not an EPSG code");
        assert_eq!(
            crs.proj(),
            Some("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")
        );
        assert_eq!(crs.sinusoidal(), Some(Sinusoidal::MODIS));
        assert!(!crs.is_geographic());
    }

    #[test]
    fn epsg_codes_decode_as_before() {
        let utm = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32719];
        assert_eq!(crs_from_geokeys(&utm, &[]).unwrap().epsg(), Some(32719));
        let geo = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326];
        assert_eq!(crs_from_geokeys(&geo, &[]).unwrap().epsg(), Some(4326));
        // Both present: the projected code is the CRS, 2048 its base.
        let both = [1, 1, 0, 2, 2048, 0, 1, 4326, 3072, 0, 1, 32719];
        assert_eq!(crs_from_geokeys(&both, &[]).unwrap().epsg(), Some(32719));
    }

    #[test]
    fn unknown_user_defined_projection_is_none() {
        // User-defined Lambert (CT 8): not decoded, and never "EPSG:32767".
        let lcc = [1, 1, 0, 3, 1024, 0, 1, 1, 3072, 0, 1, 32767, 3075, 0, 1, 8];
        assert!(crs_from_geokeys(&lcc, &[]).is_none());
        // Bare 32767 (old SurtGIS output of a MODIS tile): unknown.
        let bare = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32767];
        assert!(crs_from_geokeys(&bare, &[]).is_none());
    }

    #[test]
    fn sinusoidal_geokeys_round_trip() {
        let crs = CRS::from_proj(Sinusoidal::MODIS.to_proj_string());
        let (keys, doubles) = geokeys_for_crs(Some(&crs));
        let keys32: Vec<u32> = keys.iter().map(|&k| k as u32).collect();
        let back = crs_from_geokeys(&keys32, &doubles).unwrap();
        assert!(back.is_equivalent(&crs));
        // Directory is well formed: count matches and ids ascend.
        let n = keys[3] as usize;
        assert_eq!(keys.len(), 4 + 4 * n);
        let ids: Vec<u16> = (0..n).map(|i| keys[4 + 4 * i]).collect();
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "{ids:?}");

        let ell = Sinusoidal {
            lon_0: -60.0,
            x_0: 1000.0,
            y_0: -5.0,
            a: 6_378_137.0,
            b: 6_356_752.314_245_179,
        };
        let crs = CRS::from_proj(ell.to_proj_string());
        let (keys, doubles) = geokeys_for_crs(Some(&crs));
        let keys32: Vec<u32> = keys.iter().map(|&k| k as u32).collect();
        assert_eq!(
            crs_from_geokeys(&keys32, &doubles).unwrap().sinusoidal(),
            Some(ell)
        );
    }

    #[test]
    fn epsg_geokeys_unchanged() {
        let (k, d) = geokeys_for_crs(Some(&CRS::from_epsg(32719)));
        assert_eq!(
            k,
            vec![1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32719]
        );
        assert!(d.is_empty());
        let (k, _) = geokeys_for_crs(None);
        assert_eq!(k, vec![1, 1, 0, 2, 1024, 0, 1, 1, 1025, 0, 1, 1]);
    }

    #[test]
    fn sinusoidal_forward_inverse() {
        let s = Sinusoidal::MODIS;
        // Upper-left corner of MODIS tile h12v12 is (-6671703.118, -3335851.559):
        // lat -30°, and at that latitude lon -69.282° (x = R·λ·cos φ).
        let (x, y) = s.forward(-69.282_032_302_755_1, -30.0).unwrap();
        assert!((x - -6_671_703.118).abs() < 0.01, "{x}");
        assert!((y - -3_335_851.559).abs() < 0.01, "{y}");
        let (lon, lat) = s.inverse(x, y).unwrap();
        assert!((lon - -69.282_032_302_755_1).abs() < 1e-9);
        assert!((lat - -30.0).abs() < 1e-9);
        assert!(s.inverse(0.0, 1e8).is_none());
        // Ellipsoidal form is not projected.
        let mut e = s;
        e.b = 6_350_000.0;
        assert!(e.forward(0.0, 0.0).is_none());
    }
}
