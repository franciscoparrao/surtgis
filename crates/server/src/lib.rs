//! SurtGIS Server — an analysis-first dynamic tile server.
//!
//! A tile is not a stored byte but the result of a computation over a
//! remote or local raster, performed at request time: terrain operators,
//! spectral formulas and colormaps are parameters of a standard XYZ tile
//! URL. Design: `docs/surtgis_server_design.md`.
//!
//! ```text
//! GET /tiles/{z}/{x}/{y}.png?url=<COG|path>&alg=hillshade&cmap=terrain
//! GET /tilejson?url=…&alg=…        TileJSON 3.0 for a MapLibre/Leaflet source
//! GET /statistics?url=…&alg=…      min/max/mean/percentiles of the operator over the source
//! POST /jobs  GET /jobs  GET /jobs/{id}   materialise global operators (hydrology) as servable COGs
//! GET /info?url=…                  source metadata
//! GET /algorithms                  catalogue (name, class, gutter, params)
//! GET /metrics                     Prometheus text exposition
//! GET /healthz
//! GET /                            MapLibre demo page
//! ```
//!
//! Only local and focal operators tile on the fly; global ones (flow
//! accumulation, watersheds) are materialised offline and served as
//! ordinary sources.

#![deny(missing_docs)]

pub mod access;
pub mod algorithms;
pub mod cache;
pub mod error;
pub mod handlers;
pub mod jobs;
pub mod metrics;
pub mod pool;
pub mod source;
pub mod tiles;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::routing::get;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

pub use error::ServeError;
pub use source::{LocalCache, Source, SourceConfig, SourceInfo};

/// Deployment configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Socket to listen on.
    pub bind: SocketAddr,
    /// URL prefixes remote sources may start with (empty: no remote sources).
    pub allow: Vec<String>,
    /// Directory local sources must live under (none: no local sources).
    pub root: Option<PathBuf>,
    /// `Cache-Control: max-age` sent with tiles, in seconds.
    pub max_age: u32,
    /// L1 cache of rendered tiles, in MiB (0 disables).
    pub cache_mb: usize,
    /// L2 cache directory for rendered tiles (`{layer}/{z}/{x}/{y}.png`);
    /// none disables.
    pub cache_dir: Option<PathBuf>,
    /// Per-tile deadline, in milliseconds.
    pub timeout_ms: u64,
    /// Tiles rendered concurrently before requests are rejected with 503.
    pub max_inflight: usize,
    /// Open COG readers per URL.
    pub pool_per_url: usize,
    /// Folder for job outputs; default `<root>/_jobs`. Must lie under
    /// `root` to be servable.
    pub jobs_dir: Option<PathBuf>,
    /// Origins allowed to read responses cross-origin (`*` = any); empty
    /// = any origin when `token` is set, none otherwise.
    pub cors_origins: Vec<String>,
    /// Bearer token required on every request except `/healthz`.
    pub token: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: ([127, 0, 0, 1], 8080).into(),
            allow: Vec::new(),
            root: None,
            max_age: 3600,
            cache_mb: 256,
            cache_dir: None,
            timeout_ms: 30_000,
            max_inflight: 64,
            pool_per_url: 4,
            jobs_dir: None,
            cors_origins: Vec::new(),
            token: None,
        }
    }
}

/// Shared state behind every handler.
pub struct AppState {
    /// Source policy.
    pub sources: SourceConfig,
    /// Metadata of local sources.
    pub local: LocalCache,
    /// Open remote readers.
    pub pool: pool::ReaderPool,
    /// Rendered tiles (L1), keyed by the request's ETag.
    pub tile_cache: cache::ByteLru<String, Bytes>,
    /// Rendered tiles on disk (L2), if configured.
    pub disk: Option<cache::DiskCache>,
    /// Request counters.
    pub metrics: metrics::Metrics,
    /// Concurrency limit on rendering.
    pub inflight: tokio::sync::Semaphore,
    /// Per-tile deadline.
    pub timeout: Duration,
    /// `Cache-Control: max-age` for tiles.
    pub max_age: u32,
    /// Materialisation jobs.
    pub jobs: jobs::JobRegistry,
    /// Where job outputs go (`None`: jobs disabled).
    pub jobs_dir: Option<PathBuf>,
    /// One job at a time.
    pub job_worker: tokio::sync::Semaphore,
    /// Resolved `?ref=lon,lat` vectors, keyed by source and location.
    pub ref_cache: std::sync::Mutex<std::collections::HashMap<String, Vec<f64>>>,
    /// PCA fits, keyed by source.
    pub pca_cache: std::sync::Mutex<std::collections::HashMap<String, Arc<algorithms::PcaFit>>>,
    /// Token and `Host` policy.
    pub access: access::AccessPolicy,
    /// Bounds CPU work actually running on the blocking pool. Unlike
    /// `inflight`, a permit is held until the blocking closure returns,
    /// so a timed-out request cannot leave unbounded work behind.
    pub blocking: Arc<tokio::sync::Semaphore>,
}

impl AppState {
    /// Build the state from a configuration (canonicalising the root).
    pub fn new(cfg: &ServerConfig) -> anyhow::Result<Self> {
        let root = match &cfg.root {
            Some(r) => Some(
                r.canonicalize()
                    .map_err(|e| anyhow::anyhow!("--root {}: {e}", r.display()))?,
            ),
            None => None,
        };
        source::validate_allowlist(&cfg.allow).map_err(|e| anyhow::anyhow!(e))?;
        // Redirects must stay inside the allowlist: a redirect from an
        // allowed host to an internal one would otherwise bypass it.
        let allow = cfg.allow.clone();
        let client = surtgis_cloud::http::HttpClient::with_redirect_guard(
            Duration::from_secs(30),
            3,
            Arc::new(move |u: &url::Url| source::allowed(u, &allow)),
        )
        .map_err(|e| anyhow::anyhow!("HTTP client: {e}"))?;
        Ok(Self {
            sources: SourceConfig {
                allow: cfg.allow.clone(),
                root: root.clone(),
            },
            local: LocalCache::default(),
            pool: pool::ReaderPool::with_client(
                cfg.pool_per_url,
                Duration::from_secs(300),
                Arc::new(client),
            ),
            tile_cache: cache::ByteLru::new(cfg.cache_mb << 20, |b: &Bytes| b.len()),
            disk: match &cfg.cache_dir {
                Some(dir) => Some(
                    cache::DiskCache::new(dir.clone())
                        .map_err(|e| anyhow::anyhow!("--cache-dir {}: {e}", dir.display()))?,
                ),
                None => None,
            },
            metrics: metrics::Metrics::default(),
            inflight: tokio::sync::Semaphore::new(cfg.max_inflight.max(1)),
            timeout: Duration::from_millis(cfg.timeout_ms.max(100)),
            max_age: cfg.max_age,
            jobs: jobs::JobRegistry::default(),
            ref_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            pca_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            jobs_dir: match (&cfg.jobs_dir, &root) {
                (Some(dir), Some(root)) => {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| anyhow::anyhow!("--jobs-dir {}: {e}", dir.display()))?;
                    let dir = dir.canonicalize()?;
                    if !dir.starts_with(root) {
                        anyhow::bail!(
                            "--jobs-dir {} must lie under --root {} so outputs can be served",
                            dir.display(),
                            root.display()
                        );
                    }
                    Some(dir)
                }
                (Some(dir), None) => anyhow::bail!(
                    "--jobs-dir {} needs --root (outputs are served from under the root)",
                    dir.display()
                ),
                (None, Some(root)) => Some(jobs::default_jobs_dir(root)),
                (None, None) => None,
            },
            job_worker: tokio::sync::Semaphore::new(1),
            access: access::AccessPolicy {
                token: cfg.token.clone().filter(|t| !t.is_empty()),
                loopback_hosts_only: cfg.bind.ip().is_loopback(),
            },
            blocking: Arc::new(tokio::sync::Semaphore::new(cfg.max_inflight.max(1))),
        })
    }
}

/// The application router over `state`, without CORS (see
/// [`router_with_cors`]).
pub fn router(state: Arc<AppState>) -> Router {
    router_with_cors(state, None)
}

/// The application router over `state`, with an optional CORS layer.
pub fn router_with_cors(state: Arc<AppState>, cors: Option<CorsLayer>) -> Router {
    let app = Router::new()
        .route("/", get(handlers::demo))
        .route("/healthz", get(handlers::healthz))
        .route("/metrics", get(handlers::metrics))
        .route("/algorithms", get(handlers::algorithms_catalog))
        .route("/info", get(handlers::info))
        .route("/statistics", get(handlers::statistics))
        .route("/tilejson", get(handlers::tilejson))
        .route("/jobs", get(handlers::list_jobs).post(handlers::post_job))
        .route("/jobs/{id}", get(handlers::get_job))
        .route("/tiles/{z}/{x}/{y}", get(handlers::tile))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            access::enforce,
        ));
    let app = match cors {
        Some(c) => app.layer(c),
        None => app,
    };
    app.layer(
        TraceLayer::new_for_http()
            .on_failure(tower_http::trace::DefaultOnFailure::new().level(tracing::Level::WARN)),
    )
    .with_state(state)
}

/// Serve until Ctrl-C.
pub async fn serve(cfg: ServerConfig) -> anyhow::Result<()> {
    let has_token = cfg.token.as_ref().is_some_and(|t| !t.is_empty());
    let cors =
        access::cors_layer_for(&cfg.cors_origins, has_token).map_err(|e| anyhow::anyhow!(e))?;
    let state = Arc::new(AppState::new(&cfg)?);
    if !cfg.bind.ip().is_loopback() && state.access.token.is_none() {
        tracing::warn!(
            bind = %cfg.bind,
            "listening on a non-loopback address without a token: anyone who can reach \
             this port can read sources and submit jobs (set SURTGIS_SERVE_TOKEN)"
        );
        eprintln!(
            "warning: --bind {} is reachable from other hosts and no token is set; \
             set SURTGIS_SERVE_TOKEN to require `Authorization: Bearer <token>`",
            cfg.bind
        );
    }
    let app = router_with_cors(state, cors);
    let listener = tokio::net::TcpListener::bind(cfg.bind).await?;
    tracing::info!(
        bind = %cfg.bind,
        root = ?cfg.root,
        allow = ?cfg.allow,
        cache_mb = cfg.cache_mb,
        cache_dir = ?cfg.cache_dir,
        max_inflight = cfg.max_inflight,
        "surtgis serve listening"
    );
    eprintln!(
        "SurtGIS Server on http://{}  (demo at /, catalogue at /algorithms, metrics at /metrics)",
        cfg.bind
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

/// Build a Tokio runtime, install a `tracing` subscriber (`RUST_LOG`
/// honoured) and run [`serve`] to completion. For callers without an
/// async runtime of their own, such as the CLI.
pub fn serve_blocking(cfg: ServerConfig) -> anyhow::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(serve(cfg))
}
