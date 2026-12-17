//! Access policy end to end: token, `Host` check and CORS, over a real
//! socket (raw HTTP/1.1, so no client dependency).

use std::sync::Arc;

use surtgis_server::{AppState, ServerConfig, access, router_with_cors};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

async fn spawn(token: Option<&str>, cors: &[&str]) -> std::net::SocketAddr {
    let cfg = ServerConfig {
        bind: ([127, 0, 0, 1], 0).into(),
        token: token.map(str::to_string),
        cors_origins: cors.iter().map(|s| s.to_string()).collect(),
        ..ServerConfig::default()
    };
    let cors = access::cors_layer_for(&cfg.cors_origins, cfg.token.is_some()).unwrap();
    let state = Arc::new(AppState::new(&cfg).unwrap());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router_with_cors(state, cors))
            .await
            .unwrap();
    });
    addr
}

/// Send a GET and return the raw response head.
async fn get(addr: std::net::SocketAddr, path: &str, extra: &[(&str, &str)]) -> String {
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    let mut req = format!("GET {path} HTTP/1.1\r\nConnection: close\r\n");
    let mut has_host = false;
    for (k, v) in extra {
        has_host |= k.eq_ignore_ascii_case("host");
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !has_host {
        req.push_str(&format!("Host: {addr}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).await.unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).await.unwrap();
    out.split("\r\n\r\n").next().unwrap_or("").to_string()
}

fn status(head: &str) -> u16 {
    head.split_whitespace().nth(1).unwrap().parse().unwrap()
}

#[tokio::test]
async fn token_is_required_except_for_health_and_demo() {
    let addr = spawn(Some("s3cret"), &[]).await;
    assert_eq!(status(&get(addr, "/healthz", &[]).await), 200);
    assert_eq!(status(&get(addr, "/", &[]).await), 200);
    assert_eq!(status(&get(addr, "/algorithms", &[]).await), 401);
    assert_eq!(
        status(&get(addr, "/algorithms", &[("Authorization", "Bearer wrong")]).await),
        401
    );
    assert_eq!(
        status(&get(addr, "/algorithms", &[("Authorization", "Bearer s3cret")]).await),
        200
    );
    assert_eq!(
        status(&get(addr, "/algorithms?token=s3cret", &[]).await),
        200
    );
}

#[tokio::test]
async fn loopback_server_refuses_foreign_host_headers() {
    let addr = spawn(None, &[]).await;
    assert_eq!(status(&get(addr, "/algorithms", &[]).await), 200);
    assert_eq!(
        status(&get(addr, "/algorithms", &[("Host", "localhost:8080")]).await),
        200
    );
    // DNS rebinding: an attacker's name resolving to 127.0.0.1.
    assert_eq!(
        status(&get(addr, "/algorithms", &[("Host", "rebind.evil.example:8080")]).await),
        421
    );
}

#[tokio::test]
async fn cors_is_off_unless_an_origin_is_named() {
    let origin = [("Origin", "https://evil.example")];
    let closed = spawn(None, &[]).await;
    let head = get(closed, "/algorithms", &origin).await;
    assert!(
        !head
            .to_ascii_lowercase()
            .contains("access-control-allow-origin")
    );

    let open = spawn(None, &["https://viewer.example"]).await;
    let head = get(open, "/algorithms", &origin).await.to_ascii_lowercase();
    assert!(!head.contains("access-control-allow-origin"));
    let head = get(open, "/algorithms", &[("Origin", "https://viewer.example")])
        .await
        .to_ascii_lowercase();
    assert!(head.contains("access-control-allow-origin: https://viewer.example"));
}

#[tokio::test]
async fn token_opens_cors_to_any_origin() {
    let addr = spawn(Some("s3cret"), &[]).await;
    let head = get(
        addr,
        "/algorithms",
        &[
            ("Origin", "https://viewer.example"),
            ("Authorization", "Bearer s3cret"),
        ],
    )
    .await
    .to_ascii_lowercase();
    assert!(head.contains("access-control-allow-origin: *"), "{head}");
    // Open CORS without the token still reads nothing.
    let head = get(addr, "/algorithms", &[("Origin", "https://evil.example")]).await;
    assert_eq!(status(&head), 401);
}
