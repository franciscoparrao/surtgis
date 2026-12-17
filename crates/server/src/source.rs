//! Raster sources: what `?url=` may point at, and how a window of it is read.
//!
//! Two kinds in M0:
//!
//! - **HTTP(S) COG**, read through `surtgis_cloud::CogReader` at the
//!   overview closest to the requested resolution, every band of a
//!   pixel-interleaved file.
//! - **Local GeoTIFF** under the configured root, read by window through
//!   `surtgis_core::io::window`: only the strips or tiles a tile touches
//!   are decoded, at the overview level matching the tile resolution, so
//!   memory is bounded by the window and gigapixel local COGs serve fine.
//! - **Local ECW** under the root (feature `ecw`), decoded per request
//!   through `surtgis_ecw` at the pyramid level that matches the tile —
//!   gigapixel orthomosaics without the vendor SDK.
//!
//! `?url=` is a server-side request forgery vector, so a source is only
//! accepted when it matches the allowlist (HTTP prefixes) or lives under
//! the root (local paths). Without an allowlist no remote source is
//! accepted at all.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use surtgis_cloud::BBox;

use crate::pool::ReaderPool;
use surtgis_core::Raster;
use surtgis_core::io::window::{GeoTiffInfo, geotiff_info, read_geotiff_window_bands};
use surtgis_core::raster::GeoTransform;
use surtgis_core::warp::Bounds;

use crate::error::ServeError;

/// Most values (cells × bands) one request may read from a source:
/// 2^26 ≈ 67 M, 512 MiB as f64. A tile needs about 0.1 M per band at the
/// right overview; without one, a low-zoom tile over a large file would
/// otherwise read the whole full-resolution image.
pub const MAX_WINDOW_VALUES: u64 = 1 << 26;

fn check_window_budget(cols: u64, rows: u64, bands: u64) -> Result<(), ServeError> {
    let values = cols.saturating_mul(rows).saturating_mul(bands.max(1));
    if values > MAX_WINDOW_VALUES {
        return Err(ServeError::BadRequest(format!(
            "this request would read {cols}×{rows}×{bands} values (limit {MAX_WINDOW_VALUES}): \
             the source has no overview coarse enough for this zoom; zoom in or add \
             overviews (e.g. gdaladdo, or rewrite it as a COG)"
        )));
    }
    Ok(())
}

/// Which sources a deployment accepts.
#[derive(Debug, Clone, Default)]
pub struct SourceConfig {
    /// URL prefixes that remote sources may start with.
    pub allow: Vec<String>,
    /// Directory local sources must live under (canonicalised).
    pub root: Option<PathBuf>,
}

/// A validated source.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Source {
    /// Remote Cloud Optimized GeoTIFF.
    Http(String),
    /// Local GeoTIFF under the root.
    Local(PathBuf),
    /// Local ECW orthomosaic under the root (feature `ecw`).
    Ecw(PathBuf),
}

/// Check every `--allow` entry parses as an `http(s)` URL with a host and
/// no credentials, query or fragment. Called once at startup.
pub fn validate_allowlist(allow: &[String]) -> Result<(), String> {
    for p in allow {
        let u = url::Url::parse(p).map_err(|e| format!("--allow {p}: {e}"))?;
        if !matches!(u.scheme(), "http" | "https") || u.host_str().is_none() {
            return Err(format!("--allow {p}: must be an http(s) URL with a host"));
        }
        if !u.username().is_empty() || u.password().is_some() {
            return Err(format!("--allow {p}: must not carry credentials"));
        }
        if u.query().is_some() || u.fragment().is_some() {
            return Err(format!("--allow {p}: must not carry a query or fragment"));
        }
    }
    Ok(())
}

/// Whether `url` falls under one of the `allow` prefixes, compared as
/// parsed URLs: same scheme, host and port, no userinfo in `url`, and a
/// path under the prefix path on a segment boundary. A raw string prefix
/// would let `https://data.example.cl` match `https://data.example.cl.evil.net/`
/// or `https://data.example.cl@evil.net/`.
pub fn allowed(url: &url::Url, allow: &[String]) -> bool {
    if !url.username().is_empty() || url.password().is_some() {
        return false;
    }
    allow.iter().any(|p| {
        let Ok(prefix) = url::Url::parse(p) else {
            return false;
        };
        if prefix.scheme() != url.scheme()
            || prefix.host_str() != url.host_str()
            || prefix.port_or_known_default() != url.port_or_known_default()
        {
            return false;
        }
        let pp = prefix.path();
        let up = url.path();
        if pp.is_empty() || pp == "/" || pp.ends_with('/') {
            up.starts_with(pp) || (pp.is_empty() && up.starts_with('/'))
        } else {
            up == pp
                || up
                    .strip_prefix(pp)
                    .is_some_and(|rest| rest.starts_with('/'))
        }
    })
}

impl Source {
    /// Validate `url` against the configuration.
    pub fn resolve(url: &str, cfg: &SourceConfig) -> Result<Source, ServeError> {
        let url = url.trim();
        if url.is_empty() {
            return Err(ServeError::BadRequest("missing url".into()));
        }
        if url.starts_with("http://") || url.starts_with("https://") {
            let parsed = url::Url::parse(url)
                .map_err(|e| ServeError::BadRequest(format!("malformed source URL: {e}")))?;
            if allowed(&parsed, &cfg.allow) {
                return Ok(Source::Http(url.to_string()));
            }
            return Err(ServeError::Forbidden(
                "remote source not in the allowlist (--allow <prefix>)".into(),
            ));
        }
        if url.contains("://") {
            return Err(ServeError::BadRequest(format!(
                "unsupported source scheme in '{url}' (http(s) URLs and local paths only)"
            )));
        }
        let Some(root) = &cfg.root else {
            return Err(ServeError::Forbidden(
                "local sources need --root <dir>".into(),
            ));
        };
        // A missing file and a file outside the root answer the same way,
        // and neither echoes the path: otherwise the difference is a
        // file-existence oracle for the whole host filesystem.
        let unavailable = || ServeError::NotFound("local source not found under --root".into());
        let candidate = if Path::new(url).is_absolute() {
            PathBuf::from(url)
        } else {
            root.join(url)
        };
        if !candidate.starts_with(root) {
            return Err(unavailable());
        }
        let canonical = candidate.canonicalize().map_err(|_| unavailable())?;
        if !canonical.starts_with(root) {
            return Err(unavailable());
        }
        let is_ecw = canonical
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("ecw"));
        if is_ecw {
            if cfg!(feature = "ecw") {
                return Ok(Source::Ecw(canonical));
            }
            return Err(ServeError::BadRequest(
                "ECW sources need a build with the `ecw` feature".into(),
            ));
        }
        Ok(Source::Local(canonical))
    }

    /// Stable identifier for cache keys and ETags.
    pub fn key(&self) -> String {
        match self {
            Source::Http(u) => u.clone(),
            Source::Local(p) | Source::Ecw(p) => p.display().to_string(),
        }
    }
}

/// What a client needs to know about a source before asking for tiles.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SourceInfo {
    /// EPSG code of the source CRS.
    pub epsg: u32,
    /// Outer bounds in the source CRS: `[min_x, min_y, max_x, max_y]`.
    pub bounds: [f64; 4],
    /// Full-resolution size.
    pub width: usize,
    /// Full-resolution size.
    pub height: usize,
    /// Pixel size in source units.
    pub pixel_size: f64,
    /// Number of bands the server can address.
    pub bands: usize,
    /// Reduced-resolution levels available (0 for in-memory sources).
    pub overviews: usize,
    /// Declared nodata, if any.
    pub nodata: Option<f64>,
}

/// A window of a source: co-registered f64 bands with nodata already
/// mapped to NaN, plus the CRS they are in.
pub struct Window {
    /// Bands, nodata as NaN.
    pub bands: Vec<Raster<f64>>,
    /// EPSG code of the bands' CRS.
    pub epsg: u32,
}

/// Parsed metadata of local sources (size, georeferencing, chunking),
/// so a tile does not re-read the IFD chain of a large COG.
#[derive(Default)]
pub struct LocalCache {
    entries: std::sync::Mutex<std::collections::HashMap<PathBuf, Arc<GeoTiffInfo>>>,
    /// Paths the native reader cannot decode; served via the COG reader.
    cog_fallback: std::sync::Mutex<std::collections::HashSet<PathBuf>>,
}

impl LocalCache {
    /// Number of local sources described so far.
    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }

    /// Whether no local source has been described yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the native window reader declined `path` (planar, ZSTD,
    /// bottom-up… layouts it does not decode) so the source is served
    /// through the COG reader's local backend instead.
    fn is_cog_fallback(&self, path: &Path) -> bool {
        self.cog_fallback.lock().unwrap().contains(path)
    }

    fn mark_cog_fallback(&self, path: &Path) {
        self.cog_fallback.lock().unwrap().insert(path.to_path_buf());
    }

    fn describe(&self, path: &Path) -> Result<Arc<GeoTiffInfo>, ServeError> {
        if let Some(i) = self.entries.lock().unwrap().get(path) {
            return Ok(i.clone());
        }
        let info =
            Arc::new(geotiff_info(path).map_err(|e| {
                ServeError::Source(format!("failed to read {}: {e}", path.display()))
            })?);
        self.entries
            .lock()
            .unwrap()
            .insert(path.to_path_buf(), info.clone());
        Ok(info)
    }
}

fn epsg_of(crs: Option<&surtgis_core::CRS>, what: &str) -> Result<u32, ServeError> {
    crs.and_then(|c| c.epsg())
        .ok_or_else(|| ServeError::Source(format!("{what}: source CRS has no EPSG code")))
}

/// Replace a finite nodata sentinel with NaN so resampling and the
/// algorithms never blend it with real values.
pub(crate) fn nan_nodata(mut r: Raster<f64>) -> Raster<f64> {
    if let Some(nd) = r.nodata().filter(|nd| nd.is_finite()) {
        r.data_mut()
            .mapv_inplace(|v| if v == nd { f64::NAN } else { v });
        r.set_nodata(Some(f64::NAN));
    }
    r
}

fn bounds_of(gt: &GeoTransform, rows: usize, cols: usize) -> Bounds {
    let x1 = gt.origin_x + cols as f64 * gt.pixel_width;
    let y1 = gt.origin_y + rows as f64 * gt.pixel_height;
    Bounds {
        min_x: gt.origin_x.min(x1),
        min_y: gt.origin_y.min(y1),
        max_x: gt.origin_x.max(x1),
        max_y: gt.origin_y.max(y1),
    }
}

impl Source {
    /// Describe the source.
    pub async fn info(
        &self,
        cache: &LocalCache,
        pool: &ReaderPool,
    ) -> Result<SourceInfo, ServeError> {
        match self {
            Source::Local(path) => {
                if cache.is_cog_fallback(path) {
                    return Self::info_via_pool(pool, &path.display().to_string()).await;
                }
                let info = match cache.describe(path) {
                    Ok(i) => i,
                    Err(native_err) => {
                        // Planar / ZSTD / bottom-up GeoTIFFs: the COG reader
                        // decodes them from the local file.
                        let url = path.display().to_string();
                        return match Self::info_via_pool(pool, &url).await {
                            Ok(i) => {
                                cache.mark_cog_fallback(path);
                                Ok(i)
                            }
                            Err(_) => Err(native_err),
                        };
                    }
                };
                let bb = bounds_of(&info.transform, info.height as usize, info.width as usize);
                Ok(SourceInfo {
                    epsg: epsg_of(info.crs.as_ref(), "local")?,
                    bounds: [bb.min_x, bb.min_y, bb.max_x, bb.max_y],
                    width: info.width as usize,
                    height: info.height as usize,
                    pixel_size: info.transform.pixel_width.abs(),
                    bands: info.bands,
                    overviews: info.levels.len() - 1,
                    nodata: info.nodata,
                })
            }
            #[cfg(feature = "ecw")]
            Source::Ecw(path) => ecw::info(path).await,
            #[cfg(not(feature = "ecw"))]
            Source::Ecw(_) => Err(ServeError::BadRequest(
                "ECW sources need a build with the `ecw` feature".into(),
            )),
            Source::Http(url) => Self::info_via_pool(pool, url).await,
        }
    }

    /// Describe a source through the COG reader (remote URL or local path).
    async fn info_via_pool(pool: &ReaderPool, url: &str) -> Result<SourceInfo, ServeError> {
        let reader = pool.acquire(url).await?;
        let m = reader.metadata();
        let bb = bounds_of(&m.geo_transform, m.height as usize, m.width as usize);
        Ok(SourceInfo {
            epsg: epsg_of(m.crs.as_ref(), "cog")?,
            bounds: [bb.min_x, bb.min_y, bb.max_x, bb.max_y],
            width: m.width as usize,
            height: m.height as usize,
            pixel_size: m.geo_transform.pixel_width.abs(),
            bands: reader.bands(),
            overviews: m.num_overviews,
            nodata: m.nodata,
        })
    }

    /// Read the source cells covering `bounds` (source CRS), at a
    /// resolution suited to `target_px` output pixels across the window.
    pub async fn read_window(
        &self,
        cache: &LocalCache,
        pool: &ReaderPool,
        bounds: &Bounds,
        target_px: usize,
    ) -> Result<Window, ServeError> {
        match self {
            Source::Local(path) if cache.is_cog_fallback(path) => {
                Self::read_window_via_pool(pool, &path.display().to_string(), bounds, target_px)
                    .await
            }
            Source::Local(path) => {
                let info = cache.describe(path)?;
                let epsg = epsg_of(info.crs.as_ref(), "local")?;
                // Coarsest level that still gives ≥ 1 source pixel per output pixel.
                let scale =
                    bounds.width() / target_px.max(1) as f64 / info.transform.pixel_width.abs();
                let level = info.level_for_scale(scale);
                let Some(pw) = info.window_for_bounds(
                    level,
                    bounds.min_x,
                    bounds.min_y,
                    bounds.max_x,
                    bounds.max_y,
                ) else {
                    return Err(ServeError::Outside);
                };
                check_window_budget(pw.width as u64, pw.height as u64, info.bands as u64)?;
                let (path, info) = (path.clone(), info.clone());
                let bands = tokio::task::spawn_blocking(move || {
                    read_geotiff_window_bands::<f64, _>(&path, &info, level, &pw)
                        .map_err(|e| ServeError::Source(format!("window read failed: {e}")))
                })
                .await
                .map_err(|e| ServeError::Source(format!("read task failed: {e}")))??;
                Ok(Window {
                    bands: bands.into_iter().map(nan_nodata).collect(),
                    epsg,
                })
            }
            #[cfg(feature = "ecw")]
            Source::Ecw(path) => ecw::read_window(path, bounds, target_px).await,
            #[cfg(not(feature = "ecw"))]
            Source::Ecw(_) => Err(ServeError::BadRequest(
                "ECW sources need a build with the `ecw` feature".into(),
            )),
            Source::Http(url) => Self::read_window_via_pool(pool, url, bounds, target_px).await,
        }
    }

    /// Read a window through the COG reader (remote URL or local path).
    async fn read_window_via_pool(
        pool: &ReaderPool,
        url: &str,
        bounds: &Bounds,
        target_px: usize,
    ) -> Result<Window, ServeError> {
        {
            {
                let mut reader = pool.acquire(url).await?;
                let m = reader.metadata();
                let epsg = epsg_of(m.crs.as_ref(), "cog")?;
                // Pick the coarsest overview that still gives at least one
                // source pixel per output pixel.
                let px = m.geo_transform.pixel_width.abs();
                let wanted = bounds.width() / target_px.max(1) as f64;
                let mut level = 0usize;
                while level < m.num_overviews && px * (1u64 << (level + 1)) as f64 <= wanted {
                    level += 1;
                }
                let bbox = BBox {
                    min_x: bounds.min_x,
                    min_y: bounds.min_y,
                    max_x: bounds.max_x,
                    max_y: bounds.max_y,
                };
                let ov = if level == 0 { None } else { Some(level) };
                if let Some((rows, cols)) = reader.output_shape_for(&bbox, ov) {
                    check_window_budget(cols as u64, rows as u64, reader.bands() as u64)?;
                }
                let rasters: Vec<Raster<f64>> = match reader
                    .read_bbox_bands::<f64>(&bbox, if level == 0 { None } else { Some(level) })
                    .await
                {
                    Ok(r) => r,
                    Err(surtgis_cloud::CloudError::BBoxOutside) => return Err(ServeError::Outside),
                    Err(e) => return Err(ServeError::Source(format!("read failed: {e}"))),
                };
                let bands = rasters
                    .into_iter()
                    .map(|mut r| {
                        if r.nodata().is_none() {
                            r.set_nodata(m.nodata);
                        }
                        nan_nodata(r)
                    })
                    .collect();
                Ok(Window { bands, epsg })
            }
        }
    }
}

/// `((first_col, last_col), (first_row, last_row), (out_cols, out_rows))`.
pub type CellWindow = ((u32, u32), (u32, u32), (u32, u32));

/// Cell window of a north-up grid (`origin`, `inc`, `size`) intersecting
/// `bounds`, as inclusive `(first, last)` columns and rows, plus the output
/// size that keeps at most `target_px` cells along the longer side.
/// `None` when the window is empty.
#[allow(clippy::too_many_arguments)]
pub fn cell_window(
    origin_x: f64,
    origin_y: f64,
    inc_x: f64,
    inc_y: f64,
    x_size: u32,
    y_size: u32,
    bounds: &Bounds,
    target_px: usize,
) -> Option<CellWindow> {
    if x_size == 0 || y_size == 0 || inc_x <= 0.0 || inc_y >= 0.0 {
        return None;
    }
    let inc_y = inc_y.abs();
    let c0 = ((bounds.min_x - origin_x) / inc_x).floor();
    let c1 = ((bounds.max_x - origin_x) / inc_x).ceil() - 1.0;
    let r0 = ((origin_y - bounds.max_y) / inc_y).floor();
    let r1 = ((origin_y - bounds.min_y) / inc_y).ceil() - 1.0;
    let c0 = c0.max(0.0) as u32;
    let r0 = r0.max(0.0) as u32;
    if c1 < 0.0 || r1 < 0.0 {
        return None;
    }
    let c1 = (c1 as u32).min(x_size - 1);
    let r1 = (r1 as u32).min(y_size - 1);
    if c0 > c1 || r0 > r1 {
        return None;
    }
    let (w, h) = (c1 - c0 + 1, r1 - r0 + 1);
    let target = target_px.max(1) as u32;
    let scale = (w.max(h) as f64 / target as f64).max(1.0);
    let nx = ((w as f64 / scale).round() as u32).clamp(1, w);
    let ny = ((h as f64 / scale).round() as u32).clamp(1, h);
    Some(((c0, c1), (r0, r1), (nx, ny)))
}

#[cfg(feature = "ecw")]
mod ecw {
    use std::path::Path;

    use surtgis_core::Raster;
    use surtgis_core::warp::Bounds;
    use surtgis_ecw::{EcwReader, RegionParams};

    use super::{SourceInfo, Window, cell_window};
    use crate::error::ServeError;

    fn open(path: &Path) -> Result<EcwReader, ServeError> {
        EcwReader::open(path)
            .map_err(|e| ServeError::Source(format!("failed to open {}: {e}", path.display())))
    }

    pub async fn info(path: &Path) -> Result<SourceInfo, ServeError> {
        let path = path.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let reader = open(&path)?;
            let h = reader.header();
            let epsg = h.epsg().ok_or_else(|| {
                ServeError::Source(format!(
                    "{}: ECW datum/projection '{}'/'{}' has no EPSG mapping",
                    path.display(),
                    h.datum,
                    h.projection
                ))
            })?;
            let (w, hh) = (f64::from(h.x_size), f64::from(h.y_size));
            let x1 = h.origin_x + w * h.cell_increment_x;
            let y1 = h.origin_y + hh * h.cell_increment_y;
            Ok(SourceInfo {
                epsg,
                bounds: [
                    h.origin_x.min(x1),
                    h.origin_y.min(y1),
                    h.origin_x.max(x1),
                    h.origin_y.max(y1),
                ],
                width: h.x_size as usize,
                height: h.y_size as usize,
                pixel_size: h.cell_increment_x.abs(),
                bands: h.nr_bands as usize,
                overviews: h.num_levels as usize,
                nodata: None,
            })
        })
        .await
        .map_err(|e| ServeError::Source(format!("ecw task failed: {e}")))?
    }

    pub async fn read_window(
        path: &Path,
        bounds: &Bounds,
        target_px: usize,
    ) -> Result<Window, ServeError> {
        let (path, bounds) = (path.to_path_buf(), *bounds);
        tokio::task::spawn_blocking(move || {
            let mut reader = open(&path)?;
            let h = reader.header();
            let epsg = h
                .epsg()
                .ok_or_else(|| ServeError::Source("ECW CRS has no EPSG mapping".into()))?;
            let Some(((c0, c1), (r0, r1), (nx, ny))) = cell_window(
                h.origin_x,
                h.origin_y,
                h.cell_increment_x,
                h.cell_increment_y,
                h.x_size,
                h.y_size,
                &bounds,
                target_px,
            ) else {
                return Err(ServeError::Outside);
            };
            let planes = reader
                .read_region(RegionParams {
                    start_x: c0,
                    start_y: r0,
                    end_x: c1,
                    end_y: r1,
                    number_x: nx,
                    number_y: ny,
                })
                .map_err(|e| ServeError::Source(format!("ECW read failed: {e}")))?;
            let bands: Vec<Raster<f64>> = planes
                .into_iter()
                .map(|p| {
                    let mut out = Raster::from_array(p.data().mapv(f64::from));
                    out.set_transform(*p.transform());
                    out.set_crs(p.crs().cloned());
                    out
                })
                .collect();
            if bands.is_empty() {
                return Err(ServeError::Source("ECW read returned no bands".into()));
            }
            Ok(Window { bands, epsg })
        })
        .await
        .map_err(|e| ServeError::Source(format!("ecw task failed: {e}")))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_and_root_gate_sources() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("dem.tif"), b"x").unwrap();
        let cfg = SourceConfig {
            allow: vec!["https://example.org/cogs/".into()],
            root: Some(root.clone()),
        };
        assert!(matches!(
            Source::resolve("https://example.org/cogs/a.tif", &cfg),
            Ok(Source::Http(_))
        ));
        assert!(matches!(
            Source::resolve("https://evil.example/a.tif", &cfg),
            Err(ServeError::Forbidden(_))
        ));
        // Prefix tricks that a raw string match would let through.
        for evil in [
            "https://example.org/cogs.evil.net/a.tif",
            "https://example.org/cogs/../secret/a.tif",
            "https://example.org@evil.net/cogs/a.tif",
            "https://user:pw@example.org/cogs/a.tif",
            "http://example.org/cogs/a.tif",
            "https://example.org:8443/cogs/a.tif",
        ] {
            assert!(
                matches!(Source::resolve(evil, &cfg), Err(ServeError::Forbidden(_))),
                "{evil} must be refused"
            );
        }
        let host_only = SourceConfig {
            allow: vec!["https://data.example.cl".into()],
            root: None,
        };
        assert!(matches!(
            Source::resolve("https://data.example.cl/x.tif", &host_only),
            Ok(Source::Http(_))
        ));
        assert!(matches!(
            Source::resolve("https://data.example.cl.evil.net/x.tif", &host_only),
            Err(ServeError::Forbidden(_))
        ));
        let no_slash = SourceConfig {
            allow: vec!["https://example.org/cogs".into()],
            root: None,
        };
        assert!(matches!(
            Source::resolve("https://example.org/cogs/a.tif", &no_slash),
            Ok(Source::Http(_))
        ));
        assert!(matches!(
            Source::resolve("https://example.org/cogsecret/a.tif", &no_slash),
            Err(ServeError::Forbidden(_))
        ));
        assert!(matches!(
            Source::resolve("dem.tif", &cfg),
            Ok(Source::Local(_))
        ));
        // Outside the root and missing answer alike (no existence oracle).
        let outside = Source::resolve("/etc/passwd", &cfg)
            .unwrap_err()
            .to_string();
        let missing = Source::resolve("nope.tif", &cfg).unwrap_err().to_string();
        assert_eq!(outside, missing);
        assert!(!outside.contains("passwd"));
        assert!(matches!(
            Source::resolve("../../etc/passwd", &cfg),
            Err(ServeError::NotFound(_))
        ));
        assert!(matches!(
            Source::resolve("s3://bucket/key", &cfg),
            Err(ServeError::BadRequest(_))
        ));
        let no_root = SourceConfig::default();
        assert!(matches!(
            Source::resolve("dem.tif", &no_root),
            Err(ServeError::Forbidden(_))
        ));
        assert!(matches!(
            Source::resolve("https://example.org/cogs/a.tif", &no_root),
            Err(ServeError::Forbidden(_))
        ));
    }

    #[test]
    fn window_budget_refuses_full_resolution_reads() {
        assert!(check_window_budget(260, 260, 64).is_ok());
        assert!(check_window_budget(100_000, 100_000, 1).is_err());
        assert!(check_window_budget(u64::MAX, u64::MAX, u64::MAX).is_err());
    }

    #[test]
    fn nodata_becomes_nan() {
        let mut r = Raster::<f64>::new(2, 2);
        r.data_mut()[[0, 0]] = -9999.0;
        r.data_mut()[[1, 1]] = 5.0;
        r.set_nodata(Some(-9999.0));
        let r = nan_nodata(r);
        assert!(r.data()[[0, 0]].is_nan());
        assert_eq!(r.data()[[1, 1]], 5.0);
        assert!(r.nodata().unwrap().is_nan());
    }

    /// ECW window arithmetic: a bounds box maps to inclusive cells, is
    /// clamped to the image, keeps aspect when reduced, and is `None`
    /// outside.
    #[test]
    fn cell_window_clamps_and_reduces() {
        // 1000×800 cells of 0.04 m from (300000, 6300000), north-up.
        let b = Bounds {
            min_x: 300_004.0,
            min_y: 6_299_990.0,
            max_x: 300_012.0,
            max_y: 6_299_998.0,
        };
        let ((c0, c1), (r0, r1), (nx, ny)) =
            cell_window(300_000.0, 6_300_000.0, 0.04, -0.04, 1000, 800, &b, 256).unwrap();
        assert_eq!((c0, c1), (100, 299));
        assert_eq!((r0, r1), (50, 249));
        assert_eq!((nx, ny), (200, 200)); // 200 cells ≤ 256: full resolution
        // Ask for 50 px across a 200-cell window → reduction 4.
        let (_, _, (nx, ny)) =
            cell_window(300_000.0, 6_300_000.0, 0.04, -0.04, 1000, 800, &b, 50).unwrap();
        assert_eq!((nx, ny), (50, 50));
        // Partly outside: clamped to the image.
        let b2 = Bounds {
            min_x: 299_990.0,
            min_y: 6_299_999.0,
            max_x: 300_001.0,
            max_y: 6_300_010.0,
        };
        let ((c0, c1), (r0, r1), _) =
            cell_window(300_000.0, 6_300_000.0, 0.04, -0.04, 1000, 800, &b2, 256).unwrap();
        assert_eq!((c0, r0), (0, 0));
        assert_eq!((c1, r1), (24, 24));
        // Fully outside.
        let b3 = Bounds {
            min_x: 400_000.0,
            min_y: 6_299_990.0,
            max_x: 400_010.0,
            max_y: 6_299_998.0,
        };
        assert!(cell_window(300_000.0, 6_300_000.0, 0.04, -0.04, 1000, 800, &b3, 256).is_none());
    }
}
