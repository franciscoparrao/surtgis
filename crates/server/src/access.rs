//! Who may talk to the server: an optional bearer token, a `Host` check
//! against DNS rebinding when bound to loopback, and CORS only for the
//! origins the operator names.
//!
//! Without these, any web page the operator visits could read tiles,
//! statistics and job listings from a server on `127.0.0.1` (permissive
//! CORS, or a DNS-rebound hostname that resolves to loopback) and submit
//! jobs.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use tower_http::cors::{AllowOrigin, CorsLayer};

use crate::AppState;

/// Access policy of a running server.
#[derive(Debug, Clone, Default)]
pub struct AccessPolicy {
    /// Bearer token every request except `/healthz` and `/` must carry, as
    /// `Authorization: Bearer <token>` or `?token=<token>`.
    pub token: Option<String>,
    /// Accept only `localhost`, `127.0.0.1` and `[::1]` in the `Host`
    /// header (set when the server is bound to a loopback address).
    pub loopback_hosts_only: bool,
}

/// Whether `host` (a `Host` header value, possibly with a port) names
/// the loopback interface.
pub fn is_loopback_host(host: &str) -> bool {
    let name = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host.rsplit_once(':').map_or(host, |(h, _)| h)
    };
    name.eq_ignore_ascii_case("localhost")
        || name
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Compare without short-circuiting on the first differing byte.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn presented_token(req: &Request) -> Option<String> {
    if let Some(v) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    {
        return Some(v.trim().to_string());
    }
    req.uri().query().and_then(|q| {
        url::form_urlencoded::parse(q.as_bytes())
            .find(|(k, _)| k == "token")
            .map(|(_, v)| v.into_owned())
    })
}

/// Middleware enforcing [`AccessPolicy`].
pub async fn enforce(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let policy = &state.access;
    if policy.loopback_hosts_only {
        let host = req
            .headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .or_else(|| req.uri().authority().map(|a| a.as_str()));
        if !host.is_some_and(is_loopback_host) {
            return (
                StatusCode::MISDIRECTED_REQUEST,
                "Host must be localhost on a loopback-bound server",
            )
                .into_response();
        }
    }
    if let Some(expected) = &policy.token {
        // `/healthz` for probes and `/` (static demo HTML, no data).
        let open = req.method() == Method::GET && matches!(req.uri().path(), "/healthz" | "/");
        let preflight = req.method() == Method::OPTIONS;
        if !open && !preflight {
            let ok = presented_token(&req)
                .is_some_and(|t| constant_time_eq(t.as_bytes(), expected.as_bytes()));
            if !ok {
                return (
                    StatusCode::UNAUTHORIZED,
                    [(header::WWW_AUTHENTICATE, "Bearer")],
                    "missing or wrong token",
                )
                    .into_response();
            }
        }
    }
    next.run(req).await
}

/// CORS for a deployment: the named origins if any, otherwise any origin
/// when a token is required, otherwise none.
///
/// With a token, open CORS is safe: a foreign page can send requests but
/// cannot present the token, so it reads nothing but 401s. Without one,
/// open CORS would let any page the operator visits read a local server.
pub fn cors_layer_for(origins: &[String], has_token: bool) -> Result<Option<CorsLayer>, String> {
    if origins.is_empty() && has_token {
        return cors_layer(&["*".to_string()]);
    }
    cors_layer(origins)
}

/// CORS for the named origins; `*` allows any origin (the pre-1.11.1
/// behaviour). No origins → no CORS headers: only same-origin pages
/// (the demo at `/`) and non-browser clients can read responses.
pub fn cors_layer(origins: &[String]) -> Result<Option<CorsLayer>, String> {
    if origins.is_empty() {
        return Ok(None);
    }
    let base = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE])
        .expose_headers([header::ETAG, header::HeaderName::from_static("x-cache")]);
    if origins.iter().any(|o| o == "*") {
        return Ok(Some(base.allow_origin(AllowOrigin::any())));
    }
    let list = origins
        .iter()
        .map(|o| {
            HeaderValue::from_str(o.trim_end_matches('/'))
                .map_err(|e| format!("--cors-origin {o}: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(base.allow_origin(list)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_host_names() {
        for h in [
            "localhost",
            "localhost:8080",
            "127.0.0.1:8080",
            "[::1]:8080",
            "[::1]",
            "LOCALHOST",
        ] {
            assert!(is_loopback_host(h), "{h}");
        }
        for h in [
            "evil.example:8080",
            "localhost.evil.example",
            "10.0.0.1:8080",
            "",
        ] {
            assert!(!is_loopback_host(h), "{h}");
        }
    }

    #[test]
    fn constant_time_eq_matches_eq() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
    }
}
