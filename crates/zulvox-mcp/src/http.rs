//! Streamable HTTP MCP transport (`2025-03-26`) with loopback guard and multi-session management.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::{RwLock, watch};
use tokio::task::JoinHandle;
use tracing::{info, warn};
use zulvox_contract::MCP_PROTOCOL_VERSION;

use crate::server::ZulvoxMcpServer;
use crate::tools::ToolSeparator;

const SESSION_HEADER: &str = "mcp-session-id";
const JSONRPC_PARSE_ERROR: i32 = -32700;
const JSONRPC_INVALID_REQUEST: i32 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i32 = -32601;
const JSONRPC_INVALID_PARAMS: i32 = -32602;

#[derive(Debug, Clone)]
pub struct HttpServerConfig {
    pub bind_ip: IpAddr,
    pub port: u16,
    pub allow_non_loopback: bool,
    pub print_ready_line: bool,
    pub tool_separator: ToolSeparator,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            bind_ip: IpAddr::from([127, 0, 0, 1]),
            port: 7777,
            allow_non_loopback: false,
            print_ready_line: true,
            tool_separator: ToolSeparator::Underscore,
        }
    }
}

#[derive(Debug, Error)]
pub enum HttpServerError {
    #[error(
        "refusing to bind Streamable HTTP MCP server to non-loopback address {0}; pass --allow-non-loopback to override"
    )]
    NonLoopbackBind(IpAddr),
    #[error("failed to bind HTTP listener: {0}")]
    Bind(#[from] std::io::Error),
}

type SessionMap = Arc<RwLock<HashMap<String, ZulvoxMcpServer>>>;

#[derive(Clone)]
struct HttpState {
    sessions: SessionMap,
    tool_separator: ToolSeparator,
}

pub struct RunningHttpServer {
    pub addr: SocketAddr,
    pub http_url: String,
    pub mcp_url: String,
    shutdown_tx: watch::Sender<bool>,
    handle: JoinHandle<()>,
    sessions: SessionMap,
}

impl RunningHttpServer {
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    pub async fn wait(self) {
        let _ = self.handle.await;
        let remaining: Vec<ZulvoxMcpServer> = {
            let mut guard = self.sessions.write().await;
            guard.drain().map(|(_, s)| s).collect()
        };
        for server in remaining {
            server.leave_service().await;
        }
    }
}

fn format_base_url(addr: SocketAddr) -> String {
    match addr.ip() {
        IpAddr::V4(ip) => format!("http://{ip}:{}", addr.port()),
        IpAddr::V6(ip) => format!("http://[{ip}]:{}", addr.port()),
    }
}

fn is_loopback_host(host: &str) -> bool {
    let bare = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host.split(':').next().unwrap_or("")
    };
    matches!(bare, "127.0.0.1" | "localhost" | "::1")
}

fn is_loopback_origin(origin: &str) -> bool {
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
        .unwrap_or(origin);
    let host_port = rest.split('/').next().unwrap_or("");
    is_loopback_host(host_port)
}

fn plain_json_error(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::to_string(&json!({
            "error": {
                "code": code,
                "message": message.into(),
            }
        }))
        .unwrap_or_default(),
    )
        .into_response()
}

fn rpc_error_payload(id: Value, code: i32, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

fn rpc_result_payload(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn accept_q(accept: &str, media_type: &str) -> Option<f32> {
    let mut best: Option<f32> = None;
    for part in accept.split(',') {
        let mut iter = part.split(';').map(str::trim);
        let Some(kind) = iter.next() else {
            continue;
        };
        if !kind.eq_ignore_ascii_case(media_type) {
            continue;
        }
        let mut q = 1.0_f32;
        for param in iter {
            if let Some(val) = param
                .strip_prefix("q=")
                .or_else(|| param.strip_prefix("Q="))
                && let Ok(parsed) = val.trim().parse::<f32>()
            {
                q = parsed;
            }
        }
        best = Some(best.map_or(q, |prev| prev.max(q)));
    }
    best
}

fn prefers_sse(headers: &HeaderMap) -> bool {
    let Some(accept) = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some(sse_q) = accept_q(accept, "text/event-stream") else {
        return false;
    };
    if sse_q <= 0.0 {
        return false;
    }
    match accept_q(accept, "application/json") {
        None => true,
        Some(json_q) => sse_q > json_q,
    }
}

fn accepts_sse(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .and_then(|accept| accept_q(accept, "text/event-stream"))
        .is_some_and(|q| q > 0.0)
}

fn encode_mcp_response(
    status: StatusCode,
    session_id: Option<&str>,
    use_sse: bool,
    payload: &Value,
) -> Response {
    let json_text = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    let mut resp = if use_sse {
        let frame = format!("event: message\ndata: {json_text}\n\n");
        (
            status,
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            frame,
        )
            .into_response()
    } else {
        (
            status,
            [(header::CONTENT_TYPE, "application/json")],
            json_text,
        )
            .into_response()
    };
    if let Some(sid) = session_id
        && let Ok(val) = HeaderValue::from_str(sid)
    {
        resp.headers_mut().insert(SESSION_HEADER, val);
    }
    resp
}

fn extract_session_id(headers: &HeaderMap) -> Result<&str, Response> {
    let Some(raw) = headers.get(SESSION_HEADER) else {
        return Err(plain_json_error(
            StatusCode::BAD_REQUEST,
            "missing_session",
            "Missing required Mcp-Session-Id header.",
        ));
    };
    let sid = raw.to_str().unwrap_or("").trim();
    if sid.is_empty() {
        return Err(plain_json_error(
            StatusCode::BAD_REQUEST,
            "missing_session",
            "Mcp-Session-Id header must not be empty.",
        ));
    }
    Ok(sid)
}

async fn loopback_guard(req: Request, next: Next) -> Response {
    let headers = req.headers();
    if let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok())
        && !is_loopback_host(host)
    {
        return plain_json_error(
            StatusCode::FORBIDDEN,
            "host_rejected",
            "Host header must be loopback.",
        );
    }
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok())
        && !is_loopback_origin(origin)
    {
        return plain_json_error(
            StatusCode::FORBIDDEN,
            "origin_rejected",
            "Origin header must be loopback.",
        );
    }
    next.run(req).await
}

async fn handle_health() -> Response {
    let body = json!({
        "ok": true,
        "server": "zulvox-mcp",
        "version": env!("CARGO_PKG_VERSION"),
        "transport": "streamable-http",
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "mcpEndpoint": "/mcp",
    });
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn handle_mcp_post(
    State(state): State<HttpState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let use_sse = prefers_sse(&headers);
    let msg: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            let err = rpc_error_payload(
                Value::Null,
                JSONRPC_PARSE_ERROR,
                format!("parse error: {e}"),
            );
            return encode_mcp_response(StatusCode::BAD_REQUEST, None, use_sse, &err);
        }
    };
    let Some(obj) = msg.as_object() else {
        let err = rpc_error_payload(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "expected a single JSON-RPC 2.0 request object",
        );
        return encode_mcp_response(StatusCode::BAD_REQUEST, None, use_sse, &err);
    };
    let Some(method) = obj.get("method").and_then(|v| v.as_str()) else {
        let id = obj.get("id").cloned().unwrap_or(Value::Null);
        let err = rpc_error_payload(
            id,
            JSONRPC_INVALID_REQUEST,
            "missing JSON-RPC 'method' string",
        );
        return encode_mcp_response(StatusCode::BAD_REQUEST, None, use_sse, &err);
    };

    let has_id = obj.contains_key("id");
    let id = obj.get("id").cloned().unwrap_or(Value::Null);
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    if method == "initialize" {
        let session_id = uuid::Uuid::new_v4().simple().to_string();
        let server = ZulvoxMcpServer::with_separator(state.tool_separator);
        let result = server.server_info_json();
        state
            .sessions
            .write()
            .await
            .insert(session_id.clone(), server);
        let payload = rpc_result_payload(id, result);
        return encode_mcp_response(StatusCode::OK, Some(&session_id), use_sse, &payload);
    }

    if !has_id
        || matches!(
            method,
            "notifications/initialized" | "notifications/cancelled"
        )
    {
        return StatusCode::ACCEPTED.into_response();
    }

    let session_id = match extract_session_id(&headers) {
        Ok(sid) => sid.to_string(),
        Err(resp) => return resp,
    };
    let server = {
        let guard = state.sessions.read().await;
        guard.get(&session_id).cloned()
    };
    let Some(server) = server else {
        return plain_json_error(
            StatusCode::NOT_FOUND,
            "unknown_session",
            format!("Unknown Mcp-Session-Id '{session_id}'."),
        );
    };

    let payload = match method {
        "ping" => rpc_result_payload(id, json!({})),
        "tools/list" => {
            let result = server.handle_list_tools().await;
            rpc_result_payload(id, result)
        }
        "tools/call" => {
            let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
                let err = rpc_error_payload(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "missing required string param 'name'",
                );
                return encode_mcp_response(StatusCode::OK, Some(&session_id), use_sse, &err);
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let result = server.handle_call_tool(name, args).await;
            rpc_result_payload(id, result)
        }
        "resources/list" => {
            let result = server.handle_list_resources().await;
            rpc_result_payload(id, result)
        }
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(|v| v.as_str()) else {
                let err = rpc_error_payload(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "missing required string param 'uri'",
                );
                return encode_mcp_response(StatusCode::OK, Some(&session_id), use_sse, &err);
            };
            match server.handle_read_resource(uri).await {
                Ok(result) => rpc_result_payload(id, result),
                Err((code, message)) => rpc_error_payload(id, code, message),
            }
        }
        other => rpc_error_payload(
            id,
            JSONRPC_METHOD_NOT_FOUND,
            format!("unknown method: {other}"),
        ),
    };

    encode_mcp_response(StatusCode::OK, Some(&session_id), use_sse, &payload)
}

async fn handle_mcp_get(State(state): State<HttpState>, headers: HeaderMap) -> Response {
    if !accepts_sse(&headers) {
        return plain_json_error(
            StatusCode::NOT_ACCEPTABLE,
            "accept_sse_required",
            "GET /mcp requires Accept: text/event-stream.",
        );
    }
    let session_id = match extract_session_id(&headers) {
        Ok(sid) => sid.to_string(),
        Err(resp) => return resp,
    };
    let exists = state.sessions.read().await.contains_key(&session_id);
    if !exists {
        return plain_json_error(
            StatusCode::NOT_FOUND,
            "unknown_session",
            format!("Unknown Mcp-Session-Id '{session_id}'."),
        );
    }
    let keepalive =
        format!(": zulvox-mcp keep-alive session={session_id} protocol={MCP_PROTOCOL_VERSION}\n\n");
    let mut resp = (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        keepalive,
    )
        .into_response();
    if let Ok(val) = HeaderValue::from_str(&session_id) {
        resp.headers_mut().insert(SESSION_HEADER, val);
    }
    resp
}

async fn handle_mcp_delete(State(state): State<HttpState>, headers: HeaderMap) -> Response {
    let session_id = match extract_session_id(&headers) {
        Ok(sid) => sid.to_string(),
        Err(resp) => return resp,
    };
    let removed = state.sessions.write().await.remove(&session_id);
    let Some(server) = removed else {
        return plain_json_error(
            StatusCode::NOT_FOUND,
            "unknown_session",
            format!("Unknown Mcp-Session-Id '{session_id}'."),
        );
    };
    server.leave_service().await;
    StatusCode::NO_CONTENT.into_response()
}

/// Starts the Streamable HTTP MCP server on the configured interface and port.
pub async fn start_http_server(
    cfg: HttpServerConfig,
) -> Result<RunningHttpServer, HttpServerError> {
    if !cfg.bind_ip.is_loopback() && !cfg.allow_non_loopback {
        return Err(HttpServerError::NonLoopbackBind(cfg.bind_ip));
    }
    let listener = TcpListener::bind(SocketAddr::new(cfg.bind_ip, cfg.port)).await?;
    let addr = listener.local_addr()?;
    let http_url = format_base_url(addr);
    let mcp_url = format!("{http_url}/mcp");

    let sessions: SessionMap = Arc::new(RwLock::new(HashMap::new()));
    let state = HttpState {
        sessions: sessions.clone(),
        tool_separator: cfg.tool_separator,
    };

    let mut router = Router::new()
        .route("/health", get(handle_health))
        .route(
            "/mcp",
            post(handle_mcp_post)
                .get(handle_mcp_get)
                .delete(handle_mcp_delete),
        )
        .with_state(state);

    if !cfg.allow_non_loopback {
        router = router.layer(middleware::from_fn(loopback_guard));
    }

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let handle = tokio::spawn(async move {
        let serve = axum::serve(listener, router).with_graceful_shutdown(async move {
            while !*shutdown_rx.borrow() {
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        });
        if let Err(err) = serve.await {
            warn!("zulvox-mcp HTTP server terminated with error: {err}");
        }
    });

    info!(http_url = %http_url, mcp_url = %mcp_url, "zulvox-mcp Streamable HTTP server listening");
    if cfg.print_ready_line {
        let ready = json!({
            "zulvoxMcpReady": true,
            "transport": "streamable-http",
            "httpUrl": http_url,
            "mcpUrl": mcp_url,
        });
        println!("{ready}");
    }

    Ok(RunningHttpServer {
        addr,
        http_url,
        mcp_url,
        shutdown_tx,
        handle,
        sessions,
    })
}
