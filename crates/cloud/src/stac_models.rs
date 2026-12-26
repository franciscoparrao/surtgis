//! STAC (SpatioTemporal Asset Catalog) data types.
//!
//! Lightweight serde models for STAC Item Search (POST /search) responses,
//! covering the subset needed by SurtGis: bbox, datetime, collections filtering,
//! pagination via `links`, and asset access.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Search request
// ---------------------------------------------------------------------------

/// Body for `POST /search` (STAC API – Item Search).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StacSearchParams {
    /// Spatial filter `[west, south, east, north]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox: Option<Vec<f64>>,

    /// Temporal filter: an RFC 3339 datetime or `start/end` range.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub datetime: Option<String>,

    /// Restrict the search to these collection IDs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collections: Option<Vec<String>>,

    /// Maximum number of items per page.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,

    /// Pagination token (next page).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

/// Normalise a datetime string to RFC 3339, treating a bare date as the
/// **whole UTC day**.
///
/// STAC intervals are closed on instants, so turning a bare end date into
/// `…T00:00:00Z` (as this did up to 1.17.0) silently dropped the last day:
/// `2026-08-10/2026-08-10` matched only items acquired at midnight sharp —
/// i.e. none — and a lone `2026-08-10` was a single instant.
///
/// - `"2024-06-01"` → `"2024-06-01T00:00:00Z/2024-06-01T23:59:59Z"`
/// - `"2024-06-01/2024-06-30"` → `"2024-06-01T00:00:00Z/2024-06-30T23:59:59Z"`
/// - Parts that already carry a time (contain `T`) and open ends (`..` or
///   empty) are left unchanged.
pub fn normalise_datetime(dt: &str) -> String {
    let is_bare = |s: &str| !s.is_empty() && s != ".." && !s.contains('T');
    match dt.split_once('/') {
        None => {
            let t = dt.trim();
            if is_bare(t) {
                format!("{t}T00:00:00Z/{t}T23:59:59Z")
            } else {
                t.to_string()
            }
        }
        Some((start, end)) => {
            let (start, end) = (start.trim(), end.trim());
            let start = if is_bare(start) {
                format!("{start}T00:00:00Z")
            } else {
                start.to_string()
            };
            let end = if is_bare(end) {
                format!("{end}T23:59:59Z")
            } else {
                end.to_string()
            };
            format!("{start}/{end}")
        }
    }
}

impl StacSearchParams {
    /// Create empty search params.
    pub fn new() -> Self {
        Self {
            bbox: None,
            datetime: None,
            collections: None,
            limit: None,
            token: None,
        }
    }

    /// Set the bounding box `[west, south, east, north]`.
    pub fn bbox(mut self, west: f64, south: f64, east: f64, north: f64) -> Self {
        self.bbox = Some(vec![west, south, east, north]);
        self
    }

    /// Set datetime or datetime range (e.g. `"2024-06-01/2024-06-30"`).
    ///
    /// Bare dates (`YYYY-MM-DD`) are normalised to RFC 3339 so that strict
    /// STAC APIs (Earth Search) accept them, and stand for the whole UTC day:
    /// a bare end date is inclusive, and a lone bare date is that day (see
    /// [`normalise_datetime`]).
    pub fn datetime(mut self, dt: &str) -> Self {
        self.datetime = Some(normalise_datetime(dt));
        self
    }

    /// Set collection filter.
    pub fn collections(mut self, cols: &[&str]) -> Self {
        self.collections = Some(cols.iter().map(|s| s.to_string()).collect());
        self
    }

    /// Set maximum items per page.
    pub fn limit(mut self, n: u32) -> Self {
        self.limit = Some(n);
        self
    }

    /// Set pagination token.
    pub fn token(mut self, tok: &str) -> Self {
        self.token = Some(tok.to_string());
        self
    }
}

impl Default for StacSearchParams {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Response types
// ---------------------------------------------------------------------------

/// A STAC Item Collection (GeoJSON FeatureCollection).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StacItemCollection {
    /// GeoJSON type discriminator (`"FeatureCollection"`).
    #[serde(rename = "type")]
    pub type_: String,

    /// The STAC items (features) returned in this page.
    pub features: Vec<StacItem>,

    /// Pagination and related links (e.g. the `"next"` link).
    #[serde(default)]
    pub links: Vec<StacLink>,

    /// Some catalogs return `numberMatched` or `context.matched`.
    #[serde(rename = "numberMatched", skip_serializing_if = "Option::is_none")]
    pub number_matched: Option<u64>,

    /// Some catalogs return `numberReturned` or `context.returned`.
    #[serde(rename = "numberReturned", skip_serializing_if = "Option::is_none")]
    pub number_returned: Option<u64>,

    /// Earth Search / some catalogs use `context` instead of numberMatched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<serde_json::Value>,
}

impl StacItemCollection {
    /// Find the `"next"` pagination link, if any.
    pub fn next_link(&self) -> Option<&StacLink> {
        self.links.iter().find(|l| l.rel == "next")
    }

    /// Whether there is a next page.
    pub fn has_next(&self) -> bool {
        self.next_link().is_some()
    }

    /// Total number of items in this page.
    pub fn len(&self) -> usize {
        self.features.len()
    }

    /// Whether this page contains no items.
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }
}

/// A single STAC Item (GeoJSON Feature).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StacItem {
    /// GeoJSON type discriminator (`"Feature"`).
    #[serde(rename = "type")]
    pub type_: String,

    /// Unique item identifier.
    pub id: String,

    /// Geometry as raw JSON (we don't need to parse it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry: Option<serde_json::Value>,

    /// Bounding box `[west, south, east, north]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox: Option<Vec<f64>>,

    /// Item properties, including `datetime` and any extension fields.
    pub properties: StacItemProperties,

    /// Downloadable assets keyed by asset name (e.g. band name).
    pub assets: HashMap<String, StacAsset>,

    /// Collection this item belongs to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,

    /// Links related to this item (e.g. `self`, `parent`, `collection`).
    #[serde(default)]
    pub links: Vec<StacLink>,
}

impl StacItem {
    /// Get an asset by key.
    pub fn asset(&self, key: &str) -> Option<&StacAsset> {
        self.assets.get(key)
    }

    /// Get the EPSG code from the `proj:epsg` property, if available.
    ///
    /// Most STAC items from Sentinel-2 / Landsat include this via the
    /// [projection extension](https://github.com/stac-extensions/projection).
    pub fn epsg(&self) -> Option<u32> {
        self.properties
            .extra
            .get("proj:epsg")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
    }

    /// Assets sorted by key. `assets` is a HashMap whose iteration order is
    /// randomised per instance; "first matching asset" must mean the same
    /// file every run.
    fn assets_in_key_order(&self) -> Vec<(&String, &StacAsset)> {
        let mut v: Vec<(&String, &StacAsset)> = self.assets.iter().collect();
        v.sort_by(|a, b| a.0.cmp(b.0));
        v
    }

    /// Find the first asset that looks like a COG (role contains "data" and
    /// media type is GeoTIFF or the href ends in `.tif`/`.tiff`).
    pub fn first_cog_asset(&self) -> Option<(&String, &StacAsset)> {
        self.assets_in_key_order().into_iter().find(|(_, a)| {
            let is_data_role = a
                .roles
                .as_ref()
                .map(|r| r.iter().any(|role| role == "data"))
                .unwrap_or(false);
            let is_geotiff = a
                .type_
                .as_ref()
                .map(|t| {
                    t.contains("geotiff") || t.contains("geo+tiff") || t.contains("cloud-optimized")
                })
                .unwrap_or(false);
            let href_tiff = a.href.ends_with(".tif") || a.href.ends_with(".tiff");
            is_data_role && (is_geotiff || href_tiff)
        })
    }

    /// Find the first asset that is a Zarr store.
    pub fn first_zarr_asset(&self) -> Option<(&String, &StacAsset)> {
        self.assets_in_key_order().into_iter().find(|(_, a)| {
            let is_data_role = a
                .roles
                .as_ref()
                .map(|r| r.iter().any(|role| role == "data"))
                .unwrap_or(false);
            is_data_role && a.is_zarr()
        })
    }

    /// Detect the format of a specific asset.
    pub fn asset_format(&self, key: &str) -> AssetFormat {
        match self.asset(key) {
            Some(a) if a.is_zarr() => AssetFormat::Zarr,
            Some(a) if a.is_grib() => AssetFormat::Grib,
            Some(a) if a.is_cog() => AssetFormat::Cog,
            Some(_) => AssetFormat::Unknown,
            None => AssetFormat::Unknown,
        }
    }
}

/// Detected format of a STAC asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetFormat {
    /// Cloud Optimized GeoTIFF.
    Cog,
    /// Zarr store.
    Zarr,
    /// GRIB2 meteorological data.
    Grib,
    /// Unknown format.
    Unknown,
}

/// STAC Item properties.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StacItemProperties {
    /// ISO 8601 datetime.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub datetime: Option<String>,

    /// Cloud cover percentage (EO extension).
    #[serde(rename = "eo:cloud_cover", skip_serializing_if = "Option::is_none")]
    pub eo_cloud_cover: Option<f64>,

    /// Platform name (e.g., "sentinel-2a").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,

    /// Constellation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constellation: Option<String>,

    /// GSD (ground sample distance).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gsd: Option<f64>,

    /// All other properties we don't model explicitly.
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

/// A single STAC Asset (file reference).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StacAsset {
    /// URL to the asset file.
    pub href: String,

    /// Media type (e.g., `"image/tiff; application=geotiff; profile=cloud-optimized"`).
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,

    /// Human-readable title.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,

    /// Roles: `["data"]`, `["thumbnail"]`, `["overview"]`, etc.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roles: Option<Vec<String>>,

    /// All other asset fields.
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl StacAsset {
    /// Check if this asset is a Zarr store (by media type).
    pub fn is_zarr(&self) -> bool {
        self.type_
            .as_ref()
            .is_some_and(|t| t.contains("zarr") || t.contains("application/vnd+zarr"))
    }

    /// Check if this asset is a GRIB2 file (by media type or extension).
    pub fn is_grib(&self) -> bool {
        self.type_
            .as_ref()
            .is_some_and(|t| t.contains("grib") || t.contains("GRIB"))
            || self.href.ends_with(".grib2")
            || self.href.ends_with(".grb2")
    }

    /// Check if this asset is a COG/GeoTIFF (by media type or extension).
    pub fn is_cog(&self) -> bool {
        let by_type = self.type_.as_ref().is_some_and(|t| {
            t.contains("geotiff") || t.contains("geo+tiff") || t.contains("cloud-optimized")
        });
        by_type || self.href.ends_with(".tif") || self.href.ends_with(".tiff")
    }
}

/// A STAC Link (used for pagination and related resources).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StacLink {
    /// Relationship: `"self"`, `"root"`, `"next"`, `"prev"`, etc.
    pub rel: String,

    /// Target URL.
    pub href: String,

    /// HTTP method for the link (default GET, but `"next"` often uses POST).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,

    /// Request body for POST-based pagination.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<serde_json::Value>,

    /// Merge mode: if true, merge body with previous request body.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merge: Option<bool>,

    /// Media type of the linked resource.
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = r#"{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "id": "S2A_MSIL2A_20240615T105621_R094_T30TVK_20240615T164132",
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[-3.95, 40.22], [-2.84, 40.22], [-2.84, 41.21], [-3.95, 41.21], [-3.95, 40.22]]]
      },
      "bbox": [-3.95, 40.22, -2.84, 41.21],
      "properties": {
        "datetime": "2024-06-15T10:56:21Z",
        "eo:cloud_cover": 5.2,
        "platform": "sentinel-2a",
        "gsd": 10.0,
        "proj:epsg": 32630
      },
      "assets": {
        "red": {
          "href": "https://example.com/B04.tif",
          "type": "image/tiff; application=geotiff; profile=cloud-optimized",
          "title": "Band 4 - Red",
          "roles": ["data"]
        },
        "nir": {
          "href": "https://example.com/B08.tif",
          "type": "image/tiff; application=geotiff; profile=cloud-optimized",
          "title": "Band 8 - NIR",
          "roles": ["data"]
        },
        "thumbnail": {
          "href": "https://example.com/thumb.png",
          "type": "image/png",
          "title": "Thumbnail",
          "roles": ["thumbnail"]
        }
      },
      "collection": "sentinel-2-l2a",
      "links": []
    }
  ],
  "links": [
    {
      "rel": "next",
      "href": "https://earth-search.aws.element84.com/v1/search",
      "method": "POST",
      "body": {"token": "abc123"},
      "merge": true
    },
    {
      "rel": "self",
      "href": "https://earth-search.aws.element84.com/v1/search"
    }
  ],
  "numberMatched": 42,
  "numberReturned": 1
}"#;

    #[test]
    fn parse_item_collection() {
        let col: StacItemCollection = serde_json::from_str(FIXTURE).unwrap();
        assert_eq!(col.type_, "FeatureCollection");
        assert_eq!(col.features.len(), 1);
        assert_eq!(col.number_matched, Some(42));
        assert_eq!(col.number_returned, Some(1));
    }

    #[test]
    fn parse_item() {
        let col: StacItemCollection = serde_json::from_str(FIXTURE).unwrap();
        let item = &col.features[0];
        assert_eq!(
            item.id,
            "S2A_MSIL2A_20240615T105621_R094_T30TVK_20240615T164132"
        );
        assert_eq!(item.collection.as_deref(), Some("sentinel-2-l2a"));
        assert!(item.geometry.is_some());
        assert_eq!(item.bbox.as_ref().unwrap().len(), 4);
    }

    #[test]
    fn parse_properties() {
        let col: StacItemCollection = serde_json::from_str(FIXTURE).unwrap();
        let props = &col.features[0].properties;
        assert_eq!(props.datetime.as_deref(), Some("2024-06-15T10:56:21Z"));
        assert!((props.eo_cloud_cover.unwrap() - 5.2).abs() < f64::EPSILON);
        assert_eq!(props.platform.as_deref(), Some("sentinel-2a"));
        assert!((props.gsd.unwrap() - 10.0).abs() < f64::EPSILON);
        // Extra fields should be captured by flatten
        assert!(props.extra.contains_key("proj:epsg"));
    }

    #[test]
    fn asset_lookup() {
        let col: StacItemCollection = serde_json::from_str(FIXTURE).unwrap();
        let item = &col.features[0];

        assert!(item.asset("red").is_some());
        assert!(item.asset("nir").is_some());
        assert!(item.asset("nonexistent").is_none());

        let red = item.asset("red").unwrap();
        assert_eq!(red.href, "https://example.com/B04.tif");
        assert!(red.type_.as_ref().unwrap().contains("geotiff"));
        assert_eq!(red.roles.as_ref().unwrap(), &["data"]);
    }

    #[test]
    fn epsg_from_proj_extension() {
        let col: StacItemCollection = serde_json::from_str(FIXTURE).unwrap();
        let item = &col.features[0];
        assert_eq!(item.epsg(), Some(32630));
    }

    #[test]
    fn first_cog_asset_finds_data_geotiff() {
        let col: StacItemCollection = serde_json::from_str(FIXTURE).unwrap();
        let item = &col.features[0];
        let (key, asset) = item.first_cog_asset().unwrap();
        // Should find one of the data assets (red or nir), both are COGs
        assert!(key == "red" || key == "nir");
        assert!(asset.href.ends_with(".tif"));
    }

    #[test]
    fn pagination_links() {
        let col: StacItemCollection = serde_json::from_str(FIXTURE).unwrap();
        assert!(col.has_next());

        let next = col.next_link().unwrap();
        assert_eq!(next.rel, "next");
        assert_eq!(next.method.as_deref(), Some("POST"));
        assert!(next.body.is_some());
        assert_eq!(next.merge, Some(true));
    }

    #[test]
    fn builder_serializes_correctly() {
        let params = StacSearchParams::new()
            .bbox(-3.75, 40.38, -3.65, 40.45)
            .datetime("2024-06-01/2024-06-30")
            .collections(&["sentinel-2-l2a"])
            .limit(5);

        let json = serde_json::to_value(&params).unwrap();
        assert_eq!(
            json["bbox"],
            serde_json::json!([-3.75, 40.38, -3.65, 40.45])
        );
        assert_eq!(
            json["datetime"],
            "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z"
        );
        assert_eq!(json["collections"], serde_json::json!(["sentinel-2-l2a"]));
        assert_eq!(json["limit"], 5);
        assert!(json.get("token").is_none());
    }

    /// Regression (1.17.0): `--datetime 2026-08-10/2026-08-10` and
    /// `--datetime 2026-08-10` both collapsed to the instant 00:00:00Z and
    /// found nothing, although the day had scenes.
    #[test]
    fn bare_dates_cover_the_whole_day() {
        assert_eq!(
            normalise_datetime("2026-08-10/2026-08-10"),
            "2026-08-10T00:00:00Z/2026-08-10T23:59:59Z"
        );
        assert_eq!(
            normalise_datetime("2026-08-10"),
            "2026-08-10T00:00:00Z/2026-08-10T23:59:59Z"
        );
        // Explicit instants and open ends are the caller's business.
        assert_eq!(
            normalise_datetime("2026-08-10T12:00:00Z"),
            "2026-08-10T12:00:00Z"
        );
        assert_eq!(
            normalise_datetime("2026-08-10T00:00:00Z/2026-08-11T00:00:00Z"),
            "2026-08-10T00:00:00Z/2026-08-11T00:00:00Z"
        );
        assert_eq!(
            normalise_datetime("2026-08-10/.."),
            "2026-08-10T00:00:00Z/.."
        );
        assert_eq!(
            normalise_datetime("../2026-08-10"),
            "../2026-08-10T23:59:59Z"
        );
        assert_eq!(
            normalise_datetime(" 2026-08-01 / 2026-08-10T06:00:00Z "),
            "2026-08-01T00:00:00Z/2026-08-10T06:00:00Z"
        );
    }

    #[test]
    fn empty_params_has_no_fields() {
        let params = StacSearchParams::new();
        let json = serde_json::to_value(&params).unwrap();
        let obj = json.as_object().unwrap();
        assert!(obj.is_empty());
    }

    #[test]
    fn no_next_link_when_absent() {
        let col = StacItemCollection {
            type_: "FeatureCollection".to_string(),
            features: vec![],
            links: vec![StacLink {
                rel: "self".to_string(),
                href: "https://example.com".to_string(),
                method: None,
                body: None,
                merge: None,
                type_: None,
            }],
            number_matched: None,
            number_returned: None,
            context: None,
        };
        assert!(!col.has_next());
        assert!(col.next_link().is_none());
    }
}
