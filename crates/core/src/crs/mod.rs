//! Coordinate Reference System handling

use serde::{Deserialize, Serialize};
use std::fmt;

pub mod geokeys;
pub use geokeys::Sinusoidal;

/// Coordinate Reference System representation
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CRS {
    /// WKT representation (primary)
    wkt: Option<String>,
    /// EPSG code if known
    epsg: Option<u32>,
    /// PROJ string if available
    proj: Option<String>,
}

impl CRS {
    /// Create a CRS from an EPSG code
    pub fn from_epsg(code: u32) -> Self {
        Self {
            wkt: None,
            epsg: Some(code),
            proj: None,
        }
    }

    /// Create a CRS from a WKT string
    pub fn from_wkt(wkt: impl Into<String>) -> Self {
        Self {
            wkt: Some(wkt.into()),
            epsg: None,
            proj: None,
        }
    }

    /// Create a CRS from a PROJ string
    pub fn from_proj(proj: impl Into<String>) -> Self {
        Self {
            wkt: None,
            epsg: None,
            proj: Some(proj.into()),
        }
    }

    /// WGS84 geographic CRS (EPSG:4326)
    pub fn wgs84() -> Self {
        Self::from_epsg(4326)
    }

    /// Web Mercator (EPSG:3857)
    pub fn web_mercator() -> Self {
        Self::from_epsg(3857)
    }

    /// Get EPSG code if known, or inferred from the WKT: a trailing
    /// `AUTHORITY["EPSG","n"]`, or the well-known ESRI/OGC names of WGS 84
    /// (`GCS_WGS_1984`), its UTM zones (`WGS_1984_UTM_Zone_19S`,
    /// `WGS 84 / UTM zone 19S`) and Web Mercator — ESRI `.prj` files carry
    /// no authority, so the name is all there is.
    pub fn epsg(&self) -> Option<u32> {
        self.epsg
            .or_else(|| self.wkt.as_deref().and_then(infer_epsg_from_wkt))
    }

    /// Get WKT representation
    pub fn wkt(&self) -> Option<&str> {
        self.wkt.as_deref()
    }

    /// Get PROJ string
    pub fn proj(&self) -> Option<&str> {
        self.proj.as_deref()
    }

    /// Sinusoidal parameters when this CRS is a `+proj=sinu` PROJ string
    /// (the MODIS land grid, read from a GeoTIFF's user-defined GeoKeys).
    pub fn sinusoidal(&self) -> Option<Sinusoidal> {
        self.proj.as_deref().and_then(Sinusoidal::from_proj_string)
    }

    /// Whether this CRS is geographic (longitude/latitude in degrees).
    ///
    /// Detection is heuristic but covers the practical cases:
    /// - Known geographic EPSG codes (4326, 4269, 4258, 4267, 4283, 4617,
    ///   4674, 4759, plus the 4000–4999 block, which EPSG reserves for
    ///   geographic 2D CRS).
    /// - WKT starting with `GEOGCS`/`GEOGCRS` (WKT1/WKT2 geographic).
    /// - PROJ strings containing `+proj=longlat`.
    ///
    /// Returns `false` when the CRS carries no usable information — callers
    /// must not silently assume projected in that case if it matters.
    pub fn is_geographic(&self) -> bool {
        if let Some(code) = self.epsg {
            // The EPSG 4000-4999 block is geographic 2D (4326, 4269, ...).
            return (4000..5000).contains(&code);
        }
        if let Some(wkt) = &self.wkt {
            let head = wkt.trim_start().to_ascii_uppercase();
            return head.starts_with("GEOGCS") || head.starts_with("GEOGCRS");
        }
        if let Some(proj) = &self.proj {
            return proj.contains("+proj=longlat");
        }
        false
    }

    /// Check if two CRS are equivalent
    pub fn is_equivalent(&self, other: &CRS) -> bool {
        // If both resolve to an EPSG code (declared or inferred from the
        // WKT), that decides: an ESRI .prj "WGS_1984_UTM_Zone_19S" and
        // EPSG:32719 are the same CRS.
        if let (Some(a), Some(b)) = (self.epsg(), other.epsg()) {
            return a == b;
        }

        // If both have WKT, compare (this is imperfect)
        if let (Some(a), Some(b)) = (&self.wkt, &other.wkt) {
            return a == b;
        }

        // If both have PROJ, compare: parameter order and spacing do not
        // matter, nor do numeric spellings ("+R=6371007.181" vs
        // "+R=6371007.1810") for a sinusoidal CRS.
        if let (Some(a), Some(b)) = (&self.proj, &other.proj) {
            if let (Some(sa), Some(sb)) = (self.sinusoidal(), other.sinusoidal()) {
                return sa == sb;
            }
            let mut ta: Vec<&str> = a.split_whitespace().collect();
            let mut tb: Vec<&str> = b.split_whitespace().collect();
            ta.sort_unstable();
            tb.sort_unstable();
            return ta == tb;
        }

        false
    }

    /// Get a string identifier for this CRS
    pub fn identifier(&self) -> String {
        if let Some(code) = self.epsg() {
            return format!("EPSG:{}", code);
        }
        if let Some(proj) = &self.proj {
            return proj.clone();
        }
        if let Some(wkt) = &self.wkt {
            // First ~50 chars of WKT, cut at a char boundary (byte slicing
            // panics if byte 50 falls inside a multi-byte character, e.g.
            // accented datum names).
            let cut = wkt
                .char_indices()
                .map(|(i, _)| i)
                .take_while(|&i| i <= 50)
                .last()
                .unwrap_or(0);
            return format!("WKT:{}", &wkt[..cut.min(wkt.len())]);
        }
        "Unknown".to_string()
    }
}

impl fmt::Display for CRS {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.identifier())
    }
}

impl Default for CRS {
    fn default() -> Self {
        Self::wgs84()
    }
}

/// EPSG code of a WKT string: the outermost `AUTHORITY["EPSG","n"]`
/// (the last one in WKT1, where inner authorities belong to the datum,
/// spheroid, unit…), else the WGS 84 family by name (ESRI and OGC
/// spellings). `None` when nothing is recognised.
fn infer_epsg_from_wkt(wkt: &str) -> Option<u32> {
    let upper = wkt.to_ascii_uppercase();
    // The last AUTHORITY is the CRS's own (WKT1 nests datum/unit ones).
    if let Some(pos) = upper.rfind("AUTHORITY[\"EPSG\",")
        && upper[..pos].trim_end().ends_with(',')
        && let Some(rest) = upper[pos..].split_once("\",\"").map(|x| x.1)
        && let Some(code) = rest
            .split('"')
            .next()
            .and_then(|c| c.trim().parse::<u32>().ok())
    {
        return Some(code);
    }
    // Head name: PROJCS["..."] / GEOGCS["..."] / PROJCRS / GEOGCRS.
    let name_start = upper.find('"')? + 1;
    let name_end = upper[name_start..].find('"')? + name_start;
    let name = upper[name_start..name_end].replace(' ', "_");
    if name.starts_with("GCS_WGS_1984") || name == "WGS_84" || name == "WGS84" {
        return Some(4326);
    }
    if name.contains("WEB_MERCATOR") || name.contains("PSEUDO-MERCATOR") {
        return Some(3857);
    }
    // WGS_1984_UTM_Zone_19S | WGS_84_/_UTM_ZONE_19S
    if name.contains("WGS_1984") || name.contains("WGS_84") {
        let idx = name.find("ZONE_")?;
        let zone_str: String = name[idx + 5..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let zone: u32 = zone_str.parse().ok()?;
        if !(1..=60).contains(&zone) {
            return None;
        }
        let hemi = name[idx + 5 + zone_str.len()..].chars().next()?;
        return match hemi {
            'N' => Some(32600 + zone),
            'S' => Some(32700 + zone),
            _ => None,
        };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crs_epsg() {
        let crs = CRS::from_epsg(4326);
        assert_eq!(crs.epsg(), Some(4326));
        assert_eq!(crs.identifier(), "EPSG:4326");
    }

    #[test]
    fn test_is_geographic() {
        assert!(CRS::from_epsg(4326).is_geographic());
        assert!(CRS::from_epsg(4269).is_geographic()); // NAD83
        assert!(!CRS::from_epsg(32719).is_geographic()); // UTM 19S
        assert!(!CRS::from_epsg(3857).is_geographic());
        assert!(CRS::from_wkt("GEOGCS[\"WGS 84\",DATUM[...]]").is_geographic());
        assert!(!CRS::from_wkt("PROJCS[\"UTM 19S\",GEOGCS[...]]").is_geographic());
        assert!(CRS::from_proj("+proj=longlat +datum=WGS84").is_geographic());
        assert!(!CRS::from_proj("+proj=utm +zone=19 +south").is_geographic());
    }

    #[test]
    fn test_identifier_multibyte_wkt_no_panic() {
        // Byte 50 falls inside a multi-byte char — must not panic
        let wkt = format!("GEOGCS[\"{}\"]", "á".repeat(60));
        let crs = CRS::from_wkt(wkt);
        let _ = crs.identifier();
    }

    #[test]
    fn test_crs_equivalence() {
        let a = CRS::from_epsg(4326);
        let b = CRS::wgs84();
        assert!(a.is_equivalent(&b));
    }

    #[test]
    fn epsg_inferred_from_esri_and_ogc_wkt_names() {
        let esri = "PROJCS[\"WGS_1984_UTM_Zone_19S\",GEOGCS[\"GCS_WGS_1984\",DATUM[\"D_WGS_1984\",SPHEROID[\"WGS_1984\",6378137.0,298.257223563]],PRIMEM[\"Greenwich\",0.0],UNIT[\"Degree\",0.0174532925199433]],PROJECTION[\"Transverse_Mercator\"],UNIT[\"Meter\",1.0]]";
        assert_eq!(CRS::from_wkt(esri).epsg(), Some(32719));
        assert!(CRS::from_wkt(esri).is_equivalent(&CRS::from_epsg(32719)));
        assert_eq!(CRS::from_wkt(esri).identifier(), "EPSG:32719");
        let ogc = "PROJCS[\"WGS 84 / UTM zone 19N\",GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563,AUTHORITY[\"EPSG\",\"7030\"]],AUTHORITY[\"EPSG\",\"6326\"]],AUTHORITY[\"EPSG\",\"4326\"]],UNIT[\"metre\",1],AUTHORITY[\"EPSG\",\"32619\"]]";
        assert_eq!(CRS::from_wkt(ogc).epsg(), Some(32619));
        let gcs = "GEOGCS[\"GCS_WGS_1984\",DATUM[\"D_WGS_1984\",SPHEROID[\"WGS_1984\",6378137.0,298.257223563]],PRIMEM[\"Greenwich\",0.0],UNIT[\"Degree\",0.0174532925199433]]";
        assert_eq!(CRS::from_wkt(gcs).epsg(), Some(4326));
        assert!(CRS::from_wkt(gcs).is_geographic());
        assert_eq!(
            CRS::from_wkt("PROJCS[\"Custom_Lambert\",GEOGCS[\"x\"]]").epsg(),
            None
        );
        assert!(!CRS::from_wkt(esri).is_equivalent(&CRS::from_epsg(32718)));
    }
}
