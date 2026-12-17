//! Embedded, verifiable provenance for every raster SurtGIS writes.
//!
//! A [`Provenance`] record says *how a file came to be*: which engine
//! version ran, the operation and its parameters (or the exact command
//! line), the inputs with their BLAKE3 digests, the thread count and
//! seed, and — filled in by the writer — a digest of the output pixel
//! array itself. The record travels **inside** the GeoTIFF/COG as the
//! `SURTGIS_PROVENANCE` item of the `GDAL_METADATA` tag (42112), so
//! `gdalinfo`, rasterio and QGIS show it as ordinary metadata and it
//! survives copies, renames and object-store round trips. Nothing about
//! it changes the pixels.
//!
//! Verification is a pure function of the file and its inputs:
//! [`crate::io::read_provenance`] returns the record, and the output
//! digest recomputed over the decoded array must equal
//! [`OutputRecord::data_blake3`]. Every input listed with a digest can be
//! re-hashed to confirm the lineage is intact. `surtgis verify` does
//! exactly that.
//!
//! # How records reach the writers
//!
//! Two paths, both optional:
//!
//! - **Explicit.** [`crate::io::write_geotiff_with_provenance`] and
//!   [`crate::io::write_cog_with_provenance`] take a record; the writer
//!   fills [`Provenance::output`] and embeds it. Use this from long-lived
//!   services (one record per job).
//! - **Process hooks.** A command-line tool installs an *input observer*
//!   ([`set_input_observer`]) that every native reader calls with the
//!   source it opens, and an *output provider* ([`set_output_provider`])
//!   that every native writer consults when no explicit record was
//!   given. The tool's provider assembles the record from its argv and
//!   the observed inputs. Without hooks the readers and writers behave
//!   exactly as before (no tag is written), so library users pay nothing.
//!
//! # Digest definition
//!
//! `data_blake3` is BLAKE3 over `b"surtgis-data/1\0<dtype>\0<rows>\0<cols>\0<bands>\0"`
//! followed by each band's samples in row-major order as their native
//! little-endian bytes, band after band. `<dtype>` is the Rust primitive
//! name (`f32`, `u16`, …). Multi-band stacks hash band-sequentially even
//! though the TIFF stores them interleaved; the streaming writer hashes
//! the `f32` strips it writes. Input digests are BLAKE3 over the raw file
//! bytes.

use std::path::Path;
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Version of the record layout.
pub const SCHEMA: &str = "surtgis-provenance/1";
/// Schema URL of the STAC Processing extension targeted by
/// [`Provenance::to_stac_processing`].
pub const PROCESSING_EXTENSION: &str =
    "https://stac-extensions.github.io/processing/v1.3.0/schema.json";

/// Name of the `GDAL_METADATA` item carrying the JSON record.
pub const METADATA_ITEM: &str = "SURTGIS_PROVENANCE";
/// Version of the output-array digest definition (see module docs).
pub const DATA_DIGEST_DOMAIN: &str = "surtgis-data/1";

/// Which software produced the file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Engine {
    /// Always `"surtgis"` for records written by this crate.
    pub name: String,
    /// Crate version (`CARGO_PKG_VERSION` of the engine).
    pub version: String,
}

/// One input the operation read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputRecord {
    /// Path or URL as the operation saw it.
    pub source: String,
    /// BLAKE3 of the file bytes, hex; `None` for remote or unhashed
    /// sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blake3: Option<String>,
    /// File size in bytes when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    /// Free-form role (`dem`, `release`, `band:red`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// One STAC item whose assets an operation read (a scene of a composite).
///
/// Lets a record answer "did this output use item X, read when?" after
/// the fact — e.g. against a provider's list of corrupted items. Signed
/// asset URLs are never stored: only the catalog root, the item identity
/// and the asset keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StacItemRecord {
    /// STAC API root (`https://planetarycomputer.microsoft.com/api/stac/v1`).
    pub catalog: String,
    /// Collection id (`sentinel-2-l2a`).
    pub collection: String,
    /// Item id.
    pub id: String,
    /// The item's nominal `datetime`, when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datetime: Option<String>,
    /// Assets read from the item, as the operation named them (band
    /// names such as `red`, `scl`; the collection profile maps them to the
    /// item's asset keys).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<String>,
    /// RFC 3339 UTC time the item's assets were resolved for reading.
    pub accessed: String,
}

impl StacItemRecord {
    /// A record for `collection/id` in `catalog`, accessed now.
    pub fn new(
        catalog: impl Into<String>,
        collection: impl Into<String>,
        id: impl Into<String>,
    ) -> Self {
        Self {
            catalog: catalog.into(),
            collection: collection.into(),
            id: id.into(),
            datetime: None,
            assets: Vec::new(),
            accessed: rfc3339_utc_now(),
        }
    }

    /// Set the item's nominal datetime.
    pub fn with_datetime(mut self, datetime: impl Into<String>) -> Self {
        self.datetime = Some(datetime.into());
        self
    }

    /// Set the asset keys read.
    pub fn with_assets(mut self, assets: impl IntoIterator<Item = String>) -> Self {
        self.assets = assets.into_iter().collect();
        self
    }

    /// The item's STAC API URL (`<catalog>/collections/<c>/items/<id>`).
    pub fn href(&self) -> String {
        format!(
            "{}/collections/{}/items/{}",
            self.catalog.trim_end_matches('/'),
            self.collection,
            self.id
        )
    }
}

/// Digest of the output array, filled in by the writer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputRecord {
    /// BLAKE3 of the pixel array (see module docs), hex.
    pub data_blake3: String,
    /// `[rows, cols]`.
    pub shape: [usize; 2],
    /// Number of bands hashed.
    pub bands: usize,
    /// Rust primitive name of the samples as written (`f32`, `u8`, …).
    pub dtype: String,
}

/// The provenance record. Construct with [`Provenance::new`] and the
/// `with_*` builders; readers get one back from
/// [`crate::io::read_provenance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Provenance {
    /// [`SCHEMA`].
    pub schema: String,
    /// Producing software.
    pub engine: Engine,
    /// RFC 3339 UTC timestamp of the write.
    pub created: String,
    /// Short operation name (`terrain slope`, `serve job`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<String>,
    /// Command line as typed, when the producer is a CLI.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub command: Vec<String>,
    /// Effective parameters as a JSON object; `Null` when not recorded.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub parameters: serde_json::Value,
    /// Inputs read.
    #[serde(default)]
    pub inputs: Vec<InputRecord>,
    /// STAC items whose assets were read (empty when none, and in records
    /// written before 1.7).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stac_items: Vec<StacItemRecord>,
    /// Output digest, set by the writer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<OutputRecord>,
    /// Worker threads the computation ran with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    /// Random seed when the operation is stochastic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// `<os>-<arch>` of the producing host.
    pub platform: String,
    /// Working directory the command ran in, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
}

impl Provenance {
    /// A record for this engine version, timestamped now, with no
    /// operation, inputs or output yet.
    pub fn new() -> Self {
        Self {
            schema: SCHEMA.to_string(),
            engine: Engine {
                name: "surtgis".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            created: rfc3339_utc_now(),
            operation: None,
            command: Vec::new(),
            parameters: serde_json::Value::Null,
            inputs: Vec::new(),
            stac_items: Vec::new(),
            output: None,
            threads: None,
            seed: None,
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            cwd: None,
        }
    }

    /// Set the operation name.
    pub fn with_operation(mut self, op: impl Into<String>) -> Self {
        self.operation = Some(op.into());
        self
    }

    /// Set the command line.
    ///
    /// Every argument goes through [`redact_source`]: a signed URL or
    /// `user:password@` typed on the command line never reaches the
    /// record.
    pub fn with_command(mut self, argv: impl IntoIterator<Item = String>) -> Self {
        self.command = argv.into_iter().map(|a| redact_source(&a)).collect();
        self
    }

    /// Set the parameters object.
    pub fn with_parameters(mut self, params: serde_json::Value) -> Self {
        self.parameters = params;
        self
    }

    /// Set the thread count.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Set the seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Record the working directory.
    pub fn with_cwd(mut self, cwd: impl Into<String>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Append an input described by hand (remote URL, in-memory buffer…).
    /// The source goes through [`redact_source`]: a signed URL never
    /// reaches the record.
    pub fn push_input(&mut self, mut input: InputRecord) {
        input.source = redact_source(&input.source);
        self.inputs.push(input);
    }

    /// Append a STAC item read by the operation.
    pub fn push_stac_item(&mut self, mut item: StacItemRecord) {
        item.catalog = redact_source(&item.catalog);
        self.stac_items.push(item);
    }

    /// The record as STAC Processing extension v1.3 fields, ready to merge
    /// into the STAC Item that describes the output: `processing:*`
    /// properties and a `derived_from` link per STAC item read.
    pub fn to_stac_processing(&self) -> serde_json::Value {
        let mut props = serde_json::Map::new();
        props.insert(
            "processing:software".into(),
            serde_json::json!({ &self.engine.name: &self.engine.version }),
        );
        props.insert("processing:datetime".into(), self.created.clone().into());
        if let Some(op) = &self.operation {
            let mut lineage = format!("{} {}", self.engine.name, op);
            if !self.command.is_empty() {
                lineage = format!("{lineage}: `{}`", self.command.join(" "));
            }
            props.insert("processing:lineage".into(), lineage.into());
        }
        let links: Vec<serde_json::Value> = self
            .stac_items
            .iter()
            .map(|i| {
                serde_json::json!({
                    "rel": "derived_from",
                    "href": i.href(),
                    "type": "application/geo+json",
                    "title": format!("{} (accessed {})", i.id, i.accessed),
                })
            })
            .collect();
        serde_json::json!({
            "stac_extensions": [PROCESSING_EXTENSION],
            "properties": props,
            "links": links,
        })
    }

    /// Append a local file as input, hashing its bytes. Fails only if the
    /// file cannot be read.
    pub fn push_input_file(&mut self, path: &Path, role: Option<&str>) -> Result<()> {
        let (digest, bytes) = hash_file(path)?;
        self.inputs.push(InputRecord {
            source: path.display().to_string(),
            blake3: Some(digest),
            bytes: Some(bytes),
            role: role.map(str::to_string),
        });
        Ok(())
    }

    /// Serialise to compact, pure-ASCII JSON: every non-ASCII character
    /// (a path under `chañaral/`, an argument with an accent) is written
    /// as a `\uXXXX` escape. The record lives in a TIFF ASCII tag, which
    /// cannot hold UTF-8 bytes; any JSON reader turns the escapes back
    /// into the original text.
    pub fn to_json(&self) -> String {
        ascii_json(&serde_json::to_string(self).expect("provenance serialises"))
    }

    /// Serialise to indented JSON.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("provenance serialises")
    }

    /// Parse a record (UTF-8 or `\u`-escaped); the schema must be one
    /// this crate understands.
    pub fn from_json(json: &str) -> Result<Self> {
        let p: Provenance = serde_json::from_str(json)
            .map_err(|e| Error::Other(format!("provenance: invalid JSON record: {e}")))?;
        if p.schema != SCHEMA {
            return Err(Error::Other(format!(
                "provenance: unsupported schema '{}' (this build reads '{}')",
                p.schema, SCHEMA
            )));
        }
        Ok(p)
    }
}

impl Default for Provenance {
    fn default() -> Self {
        Self::new()
    }
}

/// BLAKE3 of a file's bytes as hex, plus its length.
pub fn hash_file(path: &Path) -> Result<(String, u64)> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let bytes = std::io::copy(&mut file, &mut hasher)?;
    Ok((hasher.finalize().to_hex().to_string(), bytes))
}

/// Incremental digest of an output array following the definition in
/// the module docs. Writers feed it the header once, then the sample
/// bytes band by band, row-major.
pub struct DataDigest {
    hasher: blake3::Hasher,
    rows: usize,
    cols: usize,
    bands: usize,
    dtype: &'static str,
}

impl DataDigest {
    /// Start a digest for an array of the given geometry and sample type
    /// (`std::any::type_name` of the primitive, e.g. `"f32"`).
    pub fn new(rows: usize, cols: usize, bands: usize, dtype: &'static str) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(DATA_DIGEST_DOMAIN.as_bytes());
        hasher.update(b"\0");
        hasher.update(dtype.as_bytes());
        hasher.update(b"\0");
        hasher.update(rows.to_string().as_bytes());
        hasher.update(b"\0");
        hasher.update(cols.to_string().as_bytes());
        hasher.update(b"\0");
        hasher.update(bands.to_string().as_bytes());
        hasher.update(b"\0");
        Self {
            hasher,
            rows,
            cols,
            bands,
            dtype,
        }
    }

    /// Feed native little-endian sample bytes.
    pub fn update(&mut self, sample_bytes: &[u8]) {
        self.hasher.update(sample_bytes);
    }

    /// Finish into an [`OutputRecord`].
    pub fn finish(self) -> OutputRecord {
        OutputRecord {
            data_blake3: self.hasher.finalize().to_hex().to_string(),
            shape: [self.rows, self.cols],
            bands: self.bands,
            dtype: self.dtype.to_string(),
        }
    }
}

// ─── Process-level hooks ──────────────────────────────────────────────

type InputObserver = dyn Fn(&str) + Send + Sync;
type StacItemObserver = dyn Fn(StacItemRecord) + Send + Sync;
type OutputProvider = dyn Fn() -> Option<Provenance> + Send + Sync;

static INPUT_OBSERVER: RwLock<Option<Arc<InputObserver>>> = RwLock::new(None);
static STAC_ITEM_OBSERVER: RwLock<Option<Arc<StacItemObserver>>> = RwLock::new(None);
static OUTPUT_PROVIDER: RwLock<Option<Arc<OutputProvider>>> = RwLock::new(None);

/// Install (or clear) the process-wide STAC item observer. STAC-driven
/// readers (the composite engine) call it once per item they read.
pub fn set_stac_item_observer(observer: Option<Arc<StacItemObserver>>) {
    *STAC_ITEM_OBSERVER
        .write()
        .unwrap_or_else(|e| e.into_inner()) = observer;
}

/// Called by STAC-driven readers: report an item to the installed
/// observer, if any.
pub fn observe_stac_item(item: StacItemRecord) {
    let obs = STAC_ITEM_OBSERVER
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(obs) = obs {
        obs(item);
    }
}

/// `source` as it may be stored in a record: URLs lose their query string
/// (signed URLs — Planetary Computer SAS tokens, S3 presigned URLs, GCS
/// signatures — carry credentials there, and tokens change on every run)
/// and any `user:password@` userinfo; a `#fragment` is kept. Local paths
/// are returned unchanged.
///
/// The URL may be embedded in a longer argument (`--catalog=https://…`):
/// everything from the URL's scheme on is redacted, the prefix is kept.
pub fn redact_source(source: &str) -> String {
    let Some(sep) = source.find("://") else {
        return source.to_string();
    };
    let scheme_start = source[..sep]
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        .last()
        .map_or(sep, |(i, _)| i);
    let (prefix, url) = source.split_at(scheme_start);
    let after = sep - scheme_start + 3;
    let (scheme, rest) = url.split_at(after);
    // Authority ends at the first '/', '?' or '#'.
    let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(auth_end);
    let authority = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    let tail = match tail.find('?') {
        Some(q) => {
            let fragment = tail[q..].find('#').map_or("", |f| &tail[q + f..]);
            format!("{}{}", &tail[..q], fragment)
        }
        None => tail.to_string(),
    };
    format!("{prefix}{scheme}{authority}{tail}")
}

/// Install (or clear) the process-wide input observer. Every native
/// reader that opens a path or URL calls it once with that source.
pub fn set_input_observer(observer: Option<Arc<InputObserver>>) {
    *INPUT_OBSERVER.write().unwrap_or_else(|e| e.into_inner()) = observer;
}

/// Install (or clear) the process-wide output provider. Native writers
/// call it when they were not handed an explicit record; `None` means
/// "write no provenance".
pub fn set_output_provider(provider: Option<Arc<OutputProvider>>) {
    *OUTPUT_PROVIDER.write().unwrap_or_else(|e| e.into_inner()) = provider;
}

/// Called by readers: report a source to the installed observer, if any.
/// URLs are passed through [`redact_source`] first, so no observer ever
/// sees (or stores) a signed query string.
pub fn observe_input(source: &str) {
    let obs = INPUT_OBSERVER
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(obs) = obs {
        obs(&redact_source(source));
    }
}

/// Called by writers: the record to embed when none was given
/// explicitly.
pub fn provided_output() -> Option<Provenance> {
    let prov = OUTPUT_PROVIDER
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    prov.and_then(|p| p())
}

// ─── Time ─────────────────────────────────────────────────────────────

/// Current UTC time as RFC 3339 with second precision (no dependency).
pub fn rfc3339_utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    rfc3339_utc(secs)
}

/// Unix seconds → RFC 3339 UTC (`2026-09-28T14:03:07Z`).
pub fn rfc3339_utc(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    )
}

/// Rewrite every non-ASCII character of a serialised JSON document as a
/// `\uXXXX` escape (UTF-16 surrogate pairs above the BMP). Non-ASCII can
/// only occur inside JSON strings, where the escape is equivalent.
fn ascii_json(json: &str) -> String {
    if json.is_ascii() {
        return json.to_string();
    }
    let mut out = String::with_capacity(json.len() + 16);
    for c in json.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for unit in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_known_instants() {
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339_utc(1_790_000_000), "2026-09-21T14:13:20Z");
        assert_eq!(rfc3339_utc(-1), "1969-12-31T23:59:59Z");
    }

    #[test]
    fn json_round_trip_and_schema_check() {
        let mut p = Provenance::new()
            .with_operation("terrain slope")
            .with_command(["surtgis", "terrain", "slope", "a.tif", "b.tif"].map(String::from))
            .with_parameters(serde_json::json!({"units": "degrees"}))
            .with_threads(8);
        p.push_input(InputRecord {
            source: "a.tif".into(),
            blake3: Some("00".into()),
            bytes: Some(1),
            role: Some("dem".into()),
        });
        let back = Provenance::from_json(&p.to_json()).unwrap();
        assert_eq!(back, p);
        let bad = p.to_json().replace(SCHEMA, "surtgis-provenance/99");
        assert!(Provenance::from_json(&bad).is_err());
    }

    #[test]
    fn digest_depends_on_header_and_bytes() {
        let mut a = DataDigest::new(2, 2, 1, "u8");
        a.update(&[1, 2, 3, 4]);
        let mut b = DataDigest::new(2, 2, 1, "u8");
        b.update(&[1, 2, 3, 5]);
        let mut c = DataDigest::new(1, 4, 1, "u8");
        c.update(&[1, 2, 3, 4]);
        let (a, b, c) = (a.finish(), b.finish(), c.finish());
        assert_ne!(a.data_blake3, b.data_blake3);
        assert_ne!(a.data_blake3, c.data_blake3);
        assert_eq!(a.shape, [2, 2]);
        assert_eq!(a.dtype, "u8");
    }

    #[test]
    fn hooks_are_optional_and_replaceable() {
        assert!(provided_output().is_none());
        observe_input("nothing installed");
        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let s2 = seen.clone();
        set_input_observer(Some(Arc::new(move |s: &str| {
            s2.lock().unwrap().push(s.into())
        })));
        set_output_provider(Some(Arc::new(|| {
            Some(Provenance::new().with_operation("t"))
        })));
        observe_input("x.tif");
        assert_eq!(seen.lock().unwrap().as_slice(), ["x.tif"]);
        assert_eq!(provided_output().unwrap().operation.as_deref(), Some("t"));
        set_input_observer(None);
        set_output_provider(None);
        assert!(provided_output().is_none());
    }
    #[test]
    fn json_is_ascii_and_round_trips_non_ascii_paths() {
        let mut p = Provenance::new();
        p.command = vec!["surtgis".into(), "/datos/chañaral/Aysén/dem 𝛼.tif".into()];
        p.cwd = Some("/home/usuario/Ñuble".into());
        let json = p.to_json();
        assert!(json.is_ascii(), "{json}");
        assert!(json.contains("cha\\u00f1aral"), "{json}");
        assert!(json.contains("\\ud835\\udefc"), "surrogate pair: {json}");
        let back = Provenance::from_json(&json).unwrap();
        assert_eq!(back, p);
    }
    #[test]
    fn signed_urls_lose_their_query_string() {
        let sas = "https://acct.blob.core.windows.net/c/T19JCM_B04_10m.tif?st=2026&se=2026&sp=rl&sig=SECRET";
        assert_eq!(
            redact_source(sas),
            "https://acct.blob.core.windows.net/c/T19JCM_B04_10m.tif"
        );
        let s3 = "https://b.s3.amazonaws.com/k.tif?X-Amz-Signature=abc&X-Amz-Expires=60#band1";
        assert_eq!(redact_source(s3), "https://b.s3.amazonaws.com/k.tif#band1");
        assert_eq!(redact_source("s3://b/k.zarr#t2m"), "s3://b/k.zarr#t2m");
        assert_eq!(
            redact_source("/data/a?b.tif"),
            "/data/a?b.tif",
            "local paths untouched"
        );
        assert_eq!(
            redact_source("https://user:pw@host.example/a.tif?sig=x"),
            "https://host.example/a.tif"
        );
        assert_eq!(
            redact_source("https://user:pw@host.example"),
            "https://host.example"
        );
        assert_eq!(
            redact_source("--catalog=https://stac.example/api?token=T"),
            "--catalog=https://stac.example/api"
        );
        assert_eq!(redact_source("--bbox"), "--bbox");
    }

    #[test]
    fn command_line_secrets_never_reach_the_record() {
        let p = Provenance::new().with_command([
            "surtgis".to_string(),
            "cog".into(),
            "fetch".into(),
            "https://acct.blob.core.windows.net/c/x.tif?sv=1&sig=SECRET".into(),
            "--catalog=https://u:PASSWORD@stac.example/api".into(),
            "out.tif".into(),
        ]);
        let json = p.to_json();
        assert!(!json.contains("SECRET"), "{json}");
        assert!(!json.contains("PASSWORD"), "{json}");
        let stac = p.to_stac_processing().to_string();
        assert!(!stac.contains("SECRET") && !stac.contains("PASSWORD"));
        assert!(json.contains("https://acct.blob.core.windows.net/c/x.tif"));
    }

    #[test]
    fn stac_items_round_trip_and_map_to_processing_extension() {
        let mut p = Provenance::new().with_operation("stac composite");
        p.command = vec!["surtgis".into(), "stac".into(), "composite".into()];
        let item = StacItemRecord::new(
            "https://planetarycomputer.microsoft.com/api/stac/v1/",
            "sentinel-2-l2a",
            "S2B_MSIL2A_20240101T144729_R139_T19JCM_20240101T201759",
        )
        .with_datetime("2024-01-01T14:47:29Z")
        .with_assets(["B04".to_string(), "SCL".to_string()]);
        p.push_stac_item(item);
        let back = Provenance::from_json(&p.to_json()).unwrap();
        assert_eq!(back, p);

        // Records written before stac_items existed still parse.
        let old = Provenance::from_json(&Provenance::new().to_json()).unwrap();
        assert!(old.stac_items.is_empty());

        let stac = p.to_stac_processing();
        assert_eq!(stac["stac_extensions"][0], PROCESSING_EXTENSION);
        assert_eq!(
            stac["properties"]["processing:software"]["surtgis"],
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(stac["links"][0]["rel"], "derived_from");
        assert_eq!(
            stac["links"][0]["href"],
            "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/S2B_MSIL2A_20240101T144729_R139_T19JCM_20240101T201759"
        );
    }
    #[test]
    fn push_input_redacts_signed_urls() {
        let mut p = Provenance::new();
        p.push_input(InputRecord {
            source: "https://h/x.tif?sig=SECRET".into(),
            blake3: None,
            bytes: None,
            role: None,
        });
        assert_eq!(p.inputs[0].source, "https://h/x.tif");
        assert!(!p.to_json().contains("SECRET"));
    }
}
