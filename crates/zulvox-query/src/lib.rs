//! Loopback-only HTTP + WebSocket Query API v1 for Zulvox.
//!
//! Refuses non-loopback bind addresses, enforces `Host`/`Origin` loopback checks,
//! authenticates managed worker mutations via `x-zulvox-session` + `x-zulvox-nonce`,
//! and stamps every response with `x-zulvox-api`, `x-zulvox-frame`, and `x-zulvox-stamp`.

pub mod relay;
pub mod render_api;

use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::{Mutex, broadcast, watch};
use zulvox_contract::{
    Component, GraphicsQualityPreset, GraphicsSettings, QUERY_API_VERSION, SceneDocument,
    UiNodeKind,
};
use zulvox_profiler::{DEFAULT_REGRESSION_THRESHOLD_PCT, ProfileSummary, diff_profiles};
use zulvox_sim::{EntityState, GraphicsCommand, InputCommand, SimError, World, WorldSnapshot};

pub use render_api::{
    CameraBasisInfo, CameraOverride, FocusEntityAudit, InspectReport, InspectRequest, PixelPick,
    RenderBackend, RenderFrameRequest, RenderedFrame, ToneStats, VisibleEntityMetrics,
    project_world_point, resolve_camera_basis, resolve_camera_basis_for_player,
    resolve_entity_world_transform, world_ray_from_pixel,
};

#[derive(Debug, Error)]
pub enum QueryError {
    #[error("refusing to bind non-loopback address {0}; Query API is loopback-only")]
    NonLoopbackBind(IpAddr),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SessionKind {
    Standalone,
    Test,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceFlags {
    pub window: bool,
    pub offscreen_gpu: bool,
    pub gamepads: bool,
    pub audio_output: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionHandshake {
    pub api_version: String,
    pub session_id: String,
    pub kind: SessionKind,
    pub nonce: String,
    pub http_url: String,
    pub ws_url: String,
    pub pid: u32,
    pub devices: DeviceFlags,
}

#[derive(Clone)]
pub struct QueryServerConfig {
    pub bind_ip: IpAddr,
    pub port: u16,
    pub session_id: String,
    pub kind: SessionKind,
    pub nonce: Option<String>,
    pub print_ready_line: bool,
    pub has_window: bool,
    pub renderer: Option<Arc<dyn RenderBackend>>,
}

impl QueryServerConfig {
    pub fn standalone(port: u16) -> Self {
        Self {
            bind_ip: IpAddr::from([127, 0, 0, 1]),
            port,
            session_id: format!("ses_{}", uuid::Uuid::new_v4().simple()),
            kind: SessionKind::Standalone,
            nonce: None,
            print_ready_line: true,
            has_window: false,
            renderer: None,
        }
    }

    pub fn test_worker(session_id: String, port: u16) -> Self {
        Self {
            bind_ip: IpAddr::from([127, 0, 0, 1]),
            port,
            session_id,
            kind: SessionKind::Test,
            nonce: None,
            print_ready_line: true,
            has_window: false,
            renderer: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CapturedRevisionMeta {
    tick: u64,
    stamp: String,
    state_revision: u64,
    content_revision: String,
    frame_id: Option<u64>,
}

#[derive(Clone)]
pub struct AppState {
    pub world: Arc<Mutex<World>>,
    pub session_id: String,
    pub kind: SessionKind,
    pub nonce: String,
    pub http_url: String,
    pub ws_url: String,
    pub has_window: bool,
    pub renderer: Option<Arc<dyn RenderBackend>>,
    pub events_tx: broadcast::Sender<String>,
    pub shutdown_tx: watch::Sender<bool>,
    cached_revision: Arc<RwLock<CapturedRevisionMeta>>,
    next_frame_id: Arc<AtomicU64>,
}

pub struct RunningQueryServer {
    pub handshake: SessionHandshake,
    pub state: AppState,
    pub shutdown_rx: watch::Receiver<bool>,
    handle: tokio::task::JoinHandle<()>,
}

impl RunningQueryServer {
    pub async fn wait(self) {
        let _ = self.handle.await;
    }

    pub fn trigger_shutdown(&self) {
        let _ = self.state.shutdown_tx.send(true);
    }

    pub fn abort(self) {
        self.handle.abort();
    }
}

fn generate_nonce() -> String {
    uuid::Uuid::new_v4().simple().to_string()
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
        .or_else(|| origin.strip_prefix("ws://"))
        .or_else(|| origin.strip_prefix("wss://"))
        .unwrap_or(origin);
    let host_port = rest.split('/').next().unwrap_or("");
    is_loopback_host(host_port)
}

fn json_error(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": code,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

fn stamp_headers(resp: &mut Response, meta: &CapturedRevisionMeta) {
    let h = resp.headers_mut();
    h.insert("x-zulvox-api", HeaderValue::from_static(QUERY_API_VERSION));
    if let Ok(v) = HeaderValue::from_str(&meta.tick.to_string()) {
        h.insert("x-zulvox-frame", v.clone());
        h.insert("x-zulvox-tick", v);
    }
    if let Ok(v) = HeaderValue::from_str(&meta.stamp) {
        h.insert("x-zulvox-stamp", v);
    }
    if let Ok(v) = HeaderValue::from_str(&meta.state_revision.to_string()) {
        h.insert("x-zulvox-state-revision", v);
    }
    if !meta.content_revision.is_empty()
        && let Ok(v) = HeaderValue::from_str(&meta.content_revision)
    {
        h.insert("x-zulvox-content-revision", v);
    }
    if let Some(fid) = meta.frame_id
        && let Ok(v) = HeaderValue::from_str(&fid.to_string())
    {
        h.insert("x-zulvox-frame-id", v);
    }
}

fn with_revision_meta(mut resp: Response, meta: CapturedRevisionMeta) -> Response {
    resp.extensions_mut().insert(meta);
    resp
}

/// Checks loopback Host/Origin headers and managed-session identity (`x-zulvox-session` + `x-zulvox-nonce`).
async fn guard_middleware(State(state): State<AppState>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    if let Some(host) = headers.get("host").and_then(|v| v.to_str().ok())
        && !is_loopback_host(host)
    {
        return json_error(
            StatusCode::FORBIDDEN,
            "host_rejected",
            "Host header must be loopback",
        );
    }
    if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok())
        && !is_loopback_origin(origin)
    {
        return json_error(
            StatusCode::FORBIDDEN,
            "origin_rejected",
            "Cross-origin requests are refused",
        );
    }

    let provided_session = headers
        .get("x-zulvox-session")
        .and_then(|v| v.to_str().ok());
    let provided_nonce = headers.get("x-zulvox-nonce").and_then(|v| v.to_str().ok());

    // Any stale/wrong identity is rejected with 409 session_mismatch on every route.
    if let Some(s) = provided_session
        && s != state.session_id
    {
        return json_error(
            StatusCode::CONFLICT,
            "session_mismatch",
            "x-zulvox-session does not match this server instance",
        );
    }
    if let Some(n) = provided_nonce
        && n != state.nonce
    {
        return json_error(
            StatusCode::CONFLICT,
            "session_mismatch",
            "x-zulvox-nonce does not match this server instance",
        );
    }

    let path = req.uri().path();
    let method = req.method().as_str();
    let is_mutation_or_private = method == "POST" || path == "/snapshot";

    if state.kind == SessionKind::Test
        && is_mutation_or_private
        && (provided_nonce.is_none() || provided_session.is_none())
    {
        return json_error(
            StatusCode::PRECONDITION_REQUIRED,
            "session_required",
            "Managed test workers require x-zulvox-session and x-zulvox-nonce headers",
        );
    }

    let mut resp = next.run(req).await;
    let meta = if let Some(captured) = resp.extensions().get::<CapturedRevisionMeta>().cloned() {
        captured
    } else {
        state
            .cached_revision
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    };
    stamp_headers(&mut resp, &meta);
    resp
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(get_index))
        .route("/session", get(get_session))
        .route("/state", get(get_state))
        .route("/frame", get(get_frame))
        .route("/frame.png", get(get_frame_png))
        .route("/render", post(post_render))
        .route("/inspect", post(post_inspect))
        .route("/cameras", get(get_cameras))
        .route("/camera/project", get(get_camera_project))
        .route("/camera/ray", get(get_camera_ray))
        .route("/graphics/capabilities", get(get_graphics_capabilities))
        .route(
            "/graphics/settings",
            get(get_graphics_settings).post(post_graphics_settings),
        )
        .route("/digest", get(get_digest))
        .route("/entities", get(get_entities))
        .route("/entity/{id}", get(get_entity))
        .route("/entity/{id}/teleport", post(post_teleport))
        .route("/contacts", get(get_contacts))
        .route("/events", get(get_events))
        .route("/input", get(get_input).post(post_input))
        .route("/step", post(post_step))
        .route("/time", post(post_time))
        .route("/raycast", post(post_raycast))
        .route("/snapshot", get(get_snapshot).post(post_snapshot))
        .route("/live/patch", post(post_live_patch))
        .route("/live/reload/module", post(post_reload_module))
        .route("/scripts", get(get_scripts))
        .route("/scripts/logs", get(get_script_logs))
        .route("/ui", get(get_ui))
        .route("/ui/layout", get(get_ui_layout))
        .route("/ui/click", post(post_ui_click))
        .route("/debug/eval", post(post_debug_eval))
        .route("/net/lobby", get(get_net_lobby))
        .route("/net/lobby/action", post(post_net_lobby_action))
        .route("/reset", post(post_reset))
        .route("/audio", get(get_audio))
        .route("/nav/path", get(get_nav_path))
        .route("/terrain/height", get(get_terrain_height))
        .route("/vfx", get(get_vfx))
        .route("/anim/{id}", get(get_anim))
        .route("/profile/summary", get(get_profile_summary))
        .route("/profile/why", get(get_profile_why))
        .route("/profile/trace", get(get_profile_trace))
        .route("/profile/diff", post(post_profile_diff))
        .route("/schema", get(get_schema_list))
        .route("/schema/{name}", get(get_schema_by_name))
        .route("/shutdown", post(post_shutdown))
        .route("/stream", get(get_ws_stream))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            guard_middleware,
        ))
        .with_state(state)
}

pub async fn start_query_server(
    world: Arc<Mutex<World>>,
    cfg: QueryServerConfig,
) -> Result<RunningQueryServer, QueryError> {
    if !cfg.bind_ip.is_loopback() {
        return Err(QueryError::NonLoopbackBind(cfg.bind_ip));
    }

    let initial_meta = {
        let mut w = world.lock().await;
        if !w.has_initial_snapshot() {
            let _ = w.capture_initial_snapshot();
        }
        CapturedRevisionMeta {
            tick: w.clock.tick,
            stamp: w.stamp(),
            state_revision: w.state_revision,
            content_revision: w.content_revision().to_string(),
            frame_id: None,
        }
    };

    let addr = SocketAddr::new(cfg.bind_ip, cfg.port);
    let listener = TcpListener::bind(addr).await?;
    let local_addr = listener.local_addr()?;
    let host_disp = match local_addr.ip() {
        IpAddr::V6(ip) => format!("[{ip}]:{}", local_addr.port()),
        IpAddr::V4(ip) => format!("{ip}:{}", local_addr.port()),
    };
    let http_url = format!("http://{host_disp}");
    let ws_url = format!("ws://{host_disp}/stream");
    let nonce = cfg.nonce.unwrap_or_else(generate_nonce);

    let (events_tx, _) = broadcast::channel::<String>(256);
    let (shutdown_tx, mut shutdown_rx_task) = watch::channel(false);
    let shutdown_rx = shutdown_tx.subscribe();

    let handshake = SessionHandshake {
        api_version: QUERY_API_VERSION.to_string(),
        session_id: cfg.session_id.clone(),
        kind: cfg.kind,
        nonce: nonce.clone(),
        http_url: http_url.clone(),
        ws_url: ws_url.clone(),
        pid: std::process::id(),
        devices: DeviceFlags {
            window: cfg.has_window,
            offscreen_gpu: cfg.renderer.is_some(),
            gamepads: false,
            audio_output: false,
        },
    };

    let state = AppState {
        world,
        session_id: cfg.session_id,
        kind: cfg.kind,
        nonce,
        http_url,
        ws_url,
        has_window: cfg.has_window,
        renderer: cfg.renderer,
        events_tx,
        shutdown_tx,
        cached_revision: Arc::new(RwLock::new(initial_meta)),
        next_frame_id: Arc::new(AtomicU64::new(1)),
    };

    let router = build_router(state.clone());

    if cfg.print_ready_line {
        let line = serde_json::to_string(&handshake).expect("handshake serializes");
        println!("zulvox-ready {line}");
        use std::io::Write;
        let _ = std::io::stdout().flush();
    }

    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                while !*shutdown_rx_task.borrow() {
                    if shutdown_rx_task.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
    });

    Ok(RunningQueryServer {
        handshake,
        state,
        shutdown_rx,
        handle,
    })
}

async fn get_index() -> Json<Value> {
    Json(json!({
        "name": "zulvox-query",
        "apiVersion": QUERY_API_VERSION,
        "endpoints": [
            "GET /",
            "GET /session",
            "GET /state",
            "GET /frame",
            "GET /frame.png",
            "POST /render",
            "POST /inspect",
            "GET /cameras",
            "GET /camera/project",
            "GET /camera/ray",
            "GET /graphics/capabilities",
            "GET /graphics/settings",
            "POST /graphics/settings",
            "GET /digest",
            "GET /entities",
            "GET /entity/{id}",
            "POST /entity/{id}/teleport",
            "GET /contacts",
            "GET /events",
            "GET /input",
            "POST /input",
            "POST /step",
            "POST /time",
            "POST /raycast",
            "GET /snapshot",
            "POST /snapshot",
            "POST /live/patch",
            "POST /live/reload/module",
            "GET /scripts",
            "GET /scripts/logs",
            "GET /ui",
            "GET /ui/layout",
            "POST /ui/click",
            "POST /debug/eval",
            "GET /net/lobby",
            "POST /net/lobby/action",
            "POST /reset",
            "GET /audio",
            "GET /nav/path",
            "GET /terrain/height",
            "GET /vfx",
            "GET /anim/{id}",
            "GET /profile/summary",
            "GET /profile/why",
            "GET /profile/trace",
            "POST /profile/diff",
            "GET /schema",
            "GET /schema/{name}",
            "POST /shutdown",
            "GET /stream"
        ]
    }))
}

async fn get_session(State(state): State<AppState>, headers: HeaderMap) -> Json<Value> {
    let authed = headers
        .get("x-zulvox-nonce")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|n| n == state.nonce);
    let mut obj = json!({
        "apiVersion": QUERY_API_VERSION,
        "sessionId": state.session_id,
        "kind": state.kind,
        "httpUrl": state.http_url,
        "wsUrl": state.ws_url,
        "pid": std::process::id(),
        "devices": {
            "window": state.has_window,
            "offscreenGpu": state.renderer.is_some(),
            "gamepads": false,
            "audioOutput": false
        }
    });
    if authed {
        obj["nonce"] = Value::String(state.nonce.clone());
    }
    Json(obj)
}

async fn get_state(State(state): State<AppState>) -> Response {
    let (summary, meta) = {
        let w = state.world.lock().await;
        (w.summary(), state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(
        Json(serde_json::to_value(summary).expect("summary serializes")).into_response(),
        meta,
    )
}

async fn get_frame(State(state): State<AppState>) -> Response {
    let (tick, meta) = {
        let w = state.world.lock().await;
        (w.clock.tick, state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(Json(tick).into_response(), meta)
}

fn parse_vec3_param(s: &str) -> Option<[f32; 3]> {
    let mut parts = s.split(',').map(|p| p.trim().parse::<f32>().ok());
    Some([parts.next()??, parts.next()??, parts.next()??])
}

fn parse_finite_vec3_param(s: &str) -> Option<[f32; 3]> {
    let mut parts = s.split(',').map(|p| p.trim().parse::<f32>().ok());
    let v = [parts.next()??, parts.next()??, parts.next()??];
    if parts.next().is_some() || !v.iter().all(|c| c.is_finite()) {
        return None;
    }
    Some(v)
}

#[derive(Deserialize)]
struct FramePngQuery {
    width: Option<u32>,
    height: Option<u32>,
    alpha: Option<f32>,
    eye: Option<String>,
    target: Option<String>,
    fov: Option<f32>,
    ortho_size: Option<f32>,
}

async fn get_frame_png(State(state): State<AppState>, Query(q): Query<FramePngQuery>) -> Response {
    let Some(ref renderer) = state.renderer else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This worker is running headless without a GPU renderer; start with --offscreen or --window.",
        );
    };
    let camera = match (
        q.eye.as_deref().and_then(parse_vec3_param),
        q.target.as_deref().and_then(parse_vec3_param),
    ) {
        (Some(eye), Some(target)) => Some(CameraOverride {
            eye,
            target,
            fov_deg: q.fov,
            ortho_size: q.ortho_size,
        }),
        _ => None,
    };
    let req = RenderFrameRequest {
        width: q.width,
        height: q.height,
        render_width: None,
        render_height: None,
        alpha: q.alpha,
        camera,
        save_path: None,
        include_base64: Some(false),
        split_screen: None,
        ui_scale: None,
    };
    let frame_id = state.next_frame_id.fetch_add(1, Ordering::Relaxed);
    let alpha = req.alpha.unwrap_or(1.0);
    let (rendered, meta) = if renderer.supports_extracted_rendering() {
        let (extracted, meta) = {
            let w = state.world.lock().await;
            let ex = w.extract_frame_data_with_alpha(alpha, frame_id);
            let meta = state.capture_revision_from_extracted(&ex, Some(frame_id));
            (ex, meta)
        };
        let r = Arc::clone(renderer);
        let req_cloned = req.clone();
        let res =
            tokio::task::spawn_blocking(move || r.render_png_extracted(extracted, &req_cloned))
                .await
                .map_err(|e| format!("render task join failed: {e}"))
                .and_then(|inner| inner);
        (res, meta)
    } else {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, Some(frame_id));
        (renderer.render_png(&w, &req), meta)
    };
    match rendered {
        Ok(frame) => {
            if let Some(sample) = frame.frame_sample
                && let Ok(mut w) = state.world.try_lock()
            {
                let render_us = sample
                    .cpu_extract_us
                    .saturating_add(sample.cpu_submit_us)
                    .saturating_add(sample.readback_us)
                    .saturating_add(sample.png_encode_us);
                w.profiler.record_render_stats(render_us, sample.draw_count);
                w.profiler.record_frame_sample(sample);
            }
            let mut resp = frame.png_bytes.into_response();
            resp.headers_mut()
                .insert("content-type", HeaderValue::from_static("image/png"));
            with_revision_meta(resp, meta)
        }
        Err(e) => with_revision_meta(
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "render_failed", e),
            meta,
        ),
    }
}

async fn post_render(
    State(state): State<AppState>,
    Json(req): Json<RenderFrameRequest>,
) -> Response {
    let Some(ref renderer) = state.renderer else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This worker is running headless without a GPU renderer; start with --offscreen or --window.",
        );
    };
    let frame_id = state.next_frame_id.fetch_add(1, Ordering::Relaxed);
    let alpha = req.alpha.unwrap_or(1.0);
    let (rendered, meta) = if renderer.supports_extracted_rendering() {
        let (extracted, meta) = {
            let w = state.world.lock().await;
            let ex = w.extract_frame_data_with_alpha(alpha, frame_id);
            let meta = state.capture_revision_from_extracted(&ex, Some(frame_id));
            (ex, meta)
        };
        let r = Arc::clone(renderer);
        let req_cloned = req.clone();
        let res =
            tokio::task::spawn_blocking(move || r.render_png_extracted(extracted, &req_cloned))
                .await
                .map_err(|e| format!("render task join failed: {e}"))
                .and_then(|inner| inner);
        (res, meta)
    } else {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, Some(frame_id));
        (renderer.render_png(&w, &req), meta)
    };
    let frame = match rendered {
        Ok(f) => f,
        Err(e) => {
            return with_revision_meta(
                json_error(StatusCode::INTERNAL_SERVER_ERROR, "render_failed", e),
                meta,
            );
        }
    };
    if let Some(ref sample) = frame.frame_sample
        && let Ok(mut w) = state.world.try_lock()
    {
        let render_us = sample
            .cpu_extract_us
            .saturating_add(sample.cpu_submit_us)
            .saturating_add(sample.readback_us)
            .saturating_add(sample.png_encode_us);
        w.profiler.record_render_stats(render_us, sample.draw_count);
        w.profiler.record_frame_sample(sample.clone());
    }
    let saved_path = if let Some(ref save_to) = req.save_path {
        let p = std::path::Path::new(save_to);
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::write(p, &frame.png_bytes) {
            return with_revision_meta(
                json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "save_failed",
                    format!("failed to write PNG to {}: {e}", p.display()),
                ),
                meta,
            );
        }
        Some(save_to.clone())
    } else {
        None
    };
    let mut out = json!({
        "ok": true,
        "width": frame.width,
        "height": frame.height,
        "bytes": frame.png_bytes.len(),
        "tick": meta.tick,
        "stamp": meta.stamp,
        "frameId": frame_id,
        "stateRevision": meta.state_revision,
        "contentRevision": meta.content_revision,
        "adapter": frame.adapter,
        "backend": frame.backend,
    });
    if let Some(sp) = saved_path {
        out["savedPath"] = Value::String(sp);
    }
    if req.include_base64.unwrap_or(false) {
        out["pngBase64"] =
            Value::String(base64::engine::general_purpose::STANDARD.encode(&frame.png_bytes));
    }
    with_revision_meta(Json(out).into_response(), meta)
}

async fn post_inspect(State(state): State<AppState>, Json(req): Json<InspectRequest>) -> Response {
    let Some(ref renderer) = state.renderer else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This worker is running headless without a GPU renderer; start with --offscreen or --window.",
        );
    };
    let frame_id = state.next_frame_id.fetch_add(1, Ordering::Relaxed);
    let alpha = req.alpha.unwrap_or(1.0);
    let (inspected, meta) = if renderer.supports_extracted_rendering() {
        let (extracted, meta) = {
            let w = state.world.lock().await;
            let ex = w.extract_frame_data_with_alpha(alpha, frame_id);
            let meta = state.capture_revision_from_extracted(&ex, Some(frame_id));
            (ex, meta)
        };
        let r = Arc::clone(renderer);
        let req_cloned = req.clone();
        let res = tokio::task::spawn_blocking(move || r.inspect_extracted(extracted, &req_cloned))
            .await
            .map_err(|e| format!("inspect task join failed: {e}"))
            .and_then(|inner| inner);
        (res, meta)
    } else {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, Some(frame_id));
        (renderer.inspect(&w, &req), meta)
    };
    if let Some(sample) = renderer.take_last_frame_sample()
        && let Ok(mut w) = state.world.try_lock()
    {
        let render_us = sample
            .cpu_extract_us
            .saturating_add(sample.cpu_submit_us)
            .saturating_add(sample.readback_us);
        w.profiler.record_render_stats(render_us, sample.draw_count);
        w.profiler.record_frame_sample(sample);
    }
    match inspected {
        Ok(report) => with_revision_meta(
            Json(serde_json::to_value(report).expect("inspect report serializes")).into_response(),
            meta,
        ),
        Err(e) => with_revision_meta(
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "inspect_failed", e),
            meta,
        ),
    }
}

async fn get_cameras(State(state): State<AppState>) -> Response {
    let (primary, cameras, meta) = {
        let w = state.world.lock().await;
        let primary = resolve_camera_basis(&w, 1.0, None);
        let cameras: Vec<_> = w
            .entities
            .values()
            .filter_map(|e| match e.components.get("camera") {
                Some(Component::Camera(c)) => Some(json!({
                    "id": e.id,
                    "name": e.name,
                    "primary": c.primary,
                    "kind": c.kind,
                    "projection": c.projection,
                    "position": resolve_entity_world_transform(&w, &e.id, 1.0)
                        .map(|(p, _, _)| p)
                        .unwrap_or(e.transform.position),
                    "target": c.target,
                    "fov": c.fov,
                    "orthoSize": c.ortho_size,
                    "pixelsPerUnit": c.pixels_per_unit,
                    "pixelSnap": c.pixel_snap,
                })),
                _ => None,
            })
            .collect();
        (
            primary,
            cameras,
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(json!({
            "primary": primary,
            "cameras": cameras,
        }))
        .into_response(),
        meta,
    )
}

#[derive(Deserialize)]
struct ProjectQuery {
    entity: Option<String>,
    x: Option<f32>,
    y: Option<f32>,
    z: Option<f32>,
    width: Option<u32>,
    height: Option<u32>,
}

async fn get_camera_project(
    State(state): State<AppState>,
    Query(q): Query<ProjectQuery>,
) -> Response {
    let (point, cam, meta) = {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, None);
        let point = if let Some(ref eid) = q.entity {
            let Some(ent) = w.entities.get(eid) else {
                return with_revision_meta(
                    json_error(
                        StatusCode::NOT_FOUND,
                        "not_found",
                        format!("entity '{eid}' not found"),
                    ),
                    meta,
                );
            };
            resolve_entity_world_transform(&w, eid, 1.0)
                .map(|(p, _, _)| p)
                .unwrap_or(ent.transform.position)
        } else if let (Some(x), Some(y), Some(z)) = (q.x, q.y, q.z) {
            [x, y, z]
        } else {
            return with_revision_meta(
                json_error(
                    StatusCode::BAD_REQUEST,
                    "bad_request",
                    "provide either ?entity=<id> or ?x=&y=&z=",
                ),
                meta,
            );
        };
        (point, resolve_camera_basis(&w, 1.0, None), meta)
    };
    let width = q.width.unwrap_or(1280).max(1);
    let height = q.height.unwrap_or(720).max(1);
    let (px, py, depth, in_front, in_bounds) = project_world_point(&cam, point, width, height);
    with_revision_meta(
        Json(json!({
            "world": point,
            "px": px,
            "py": py,
            "depthM": depth,
            "inFront": in_front,
            "inBounds": in_bounds,
            "width": width,
            "height": height,
        }))
        .into_response(),
        meta,
    )
}

#[derive(Deserialize)]
struct CameraRayQuery {
    px: f32,
    py: f32,
    width: Option<u32>,
    height: Option<u32>,
}

async fn get_camera_ray(
    State(state): State<AppState>,
    Query(q): Query<CameraRayQuery>,
) -> Response {
    let (cam, meta) = {
        let w = state.world.lock().await;
        (
            resolve_camera_basis(&w, 1.0, None),
            state.capture_revision_from_world(&w, None),
        )
    };
    let width = q.width.unwrap_or(1280).max(1);
    let height = q.height.unwrap_or(720).max(1);
    let (origin, dir) = world_ray_from_pixel(&cam, q.px, q.py, width, height);
    with_revision_meta(
        Json(json!({
            "origin": origin,
            "dir": dir,
            "width": width,
            "height": height,
        }))
        .into_response(),
        meta,
    )
}

async fn get_graphics_capabilities(State(state): State<AppState>) -> Response {
    let Some(ref renderer) = state.renderer else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This worker is running headless without a GPU renderer; start with --offscreen or --window.",
        );
    };
    let Some(caps) = renderer.graphics_capabilities() else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This renderer backend does not expose graphics capabilities.",
        );
    };
    Json(caps).into_response()
}

fn effective_graphics_from_scene(scene: &SceneDocument) -> GraphicsSettings {
    let Some(env) = scene.meta.environment.as_ref() else {
        return GraphicsSettings::default();
    };
    let dxr = env.dxr.as_ref().filter(|d| d.enabled);
    let mut settings = if dxr.is_some() {
        GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra)
    } else {
        GraphicsSettings::default()
    };
    if let Some(d) = dxr {
        settings.ray_tracing = d.mode;
        settings.upscaler = zulvox_contract::UpscalerMode::Off;
        settings.upscaler_quality = zulvox_contract::UpscalerQuality::Native;
        settings.render_scale = 1.0;
    }
    if let Some(ref s) = env.shadows {
        settings.shadow_quality = if !s.enabled {
            zulvox_contract::ShadowQuality::Off
        } else if s.resolution <= 512 {
            zulvox_contract::ShadowQuality::Low
        } else if s.resolution <= 1024 {
            zulvox_contract::ShadowQuality::Medium
        } else if dxr.is_some() {
            zulvox_contract::ShadowQuality::Ultra
        } else {
            zulvox_contract::ShadowQuality::High
        };
    }
    if let Some(ref pfx) = env.post_fx {
        settings.bloom = pfx.bloom.as_ref().is_some_and(|b| b.enabled);
        settings.ssao = pfx.ssao.as_ref().is_some_and(|s| s.enabled);
        settings.ssr = pfx.ssr.as_ref().is_some_and(|s| s.enabled);
        settings.dof = pfx.dof.as_ref().is_some_and(|d| d.enabled);
        settings.motion_blur = pfx.motion_blur.as_ref().is_some_and(|m| m.enabled);
    }
    settings.volumetric_clouds = env.clouds.as_ref().is_some_and(|c| c.enabled);
    settings.ocean = env.ocean.as_ref().is_some_and(|o| o.enabled);
    settings
}

async fn get_graphics_settings(State(state): State<AppState>) -> Response {
    let Some(ref renderer) = state.renderer else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This worker is running headless without a GPU renderer; start with --offscreen or --window.",
        );
    };
    let Some(caps) = renderer.graphics_capabilities() else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This renderer backend does not expose graphics settings.",
        );
    };
    let (ov, effective, meta) = match renderer.graphics_settings() {
        Some(s) => {
            let meta = state
                .cached_revision
                .read()
                .map(|g| g.clone())
                .unwrap_or_default();
            (Some(s.clone()), s, meta)
        }
        None => {
            let w = state.world.lock().await;
            let eff = effective_graphics_from_scene(&w.scene);
            let meta = state.capture_revision_from_world(&w, None);
            (None, eff, meta)
        }
    };
    with_revision_meta(
        Json(json!({
            "override": ov,
            "effective": effective,
            "capabilities": caps,
        }))
        .into_response(),
        meta,
    )
}

async fn post_graphics_settings(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> Response {
    let Some(ref renderer) = state.renderer else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This worker is running headless without a GPU renderer; start with --offscreen or --window.",
        );
    };
    if renderer.graphics_capabilities().is_none() {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "no_renderer",
            "This renderer backend does not expose graphics settings.",
        );
    }

    let next_settings = if let Some(obj) = body.as_object() {
        if obj.contains_key("reset") {
            if obj.len() != 1 || obj.get("reset").and_then(Value::as_bool) != Some(true) {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "bad_request",
                    "expected `{ \"reset\": true }`",
                );
            }
            None
        } else {
            // Support read-modify-write envelopes from GET /graphics/settings.
            let mut patch = obj.clone();
            if patch.contains_key("capabilities")
                || patch.contains_key("override")
                || patch.contains_key("effective")
            {
                patch.remove("capabilities");
                let effective_obj = patch.remove("effective");
                if let Some(ov_val) = patch.remove("override") {
                    match ov_val {
                        Value::Object(ov_map) => {
                            for (k, v) in ov_map {
                                patch.entry(k).or_insert(v);
                            }
                        }
                        Value::Null if patch.is_empty() => {
                            if let Some(Value::Object(eff_map)) = effective_obj {
                                patch = eff_map;
                            } else {
                                return match renderer.set_graphics_settings(None) {
                                    Ok(caps) => Json(json!({
                                        "ok": true,
                                        "settings": Value::Null,
                                        "capabilities": caps,
                                    }))
                                    .into_response(),
                                    Err(e) => json_error(
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "graphics_settings_failed",
                                        e,
                                    ),
                                };
                            }
                        }
                        _ => {}
                    }
                } else if patch.is_empty()
                    && let Some(Value::Object(eff_map)) = effective_obj
                {
                    patch = eff_map;
                }
            }

            let explicit_preset = patch.remove("preset");
            let explicit_quality_preset = patch.contains_key("qualityPreset");
            let base = if let Some(preset_val) = explicit_preset {
                let preset: GraphicsQualityPreset = match serde_json::from_value(preset_val) {
                    Ok(p) => p,
                    Err(e) => {
                        return json_error(
                            StatusCode::BAD_REQUEST,
                            "bad_request",
                            format!("invalid graphics preset: {e}"),
                        );
                    }
                };
                GraphicsSettings::from_preset(preset)
            } else if let Some(cur) = renderer.graphics_settings() {
                cur
            } else {
                let w = state.world.lock().await;
                effective_graphics_from_scene(&w.scene)
            };

            let mut merged = serde_json::to_value(base)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            let had_non_preset_patch = !patch.is_empty();
            for (k, v) in patch {
                merged.insert(k, v);
            }
            if had_non_preset_patch && !explicit_quality_preset {
                merged.insert(
                    "qualityPreset".to_string(),
                    serde_json::to_value(GraphicsQualityPreset::Custom).expect("preset serializes"),
                );
            }

            let gs: GraphicsSettings = match serde_json::from_value(Value::Object(merged)) {
                Ok(g) => g,
                Err(e) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "bad_request",
                        format!("invalid graphics settings payload: {e}"),
                    );
                }
            };
            let report = zulvox_critic::validate_graphics_settings(&gs);
            if !report.ok {
                let msg = report
                    .findings
                    .iter()
                    .map(|f| f.message.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                return json_error(StatusCode::BAD_REQUEST, "graphics-settings-invalid", msg);
            }
            Some(gs)
        }
    } else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "expected a JSON object for graphics settings",
        );
    };

    match renderer.set_graphics_settings(next_settings.clone()) {
        Ok(caps) => {
            let meta = {
                let mut w = state.world.lock().await;
                let eff = next_settings
                    .clone()
                    .unwrap_or_else(|| effective_graphics_from_scene(&w.scene));
                w.sync_graphics_presentation(eff, Some(caps.clone()));
                state.capture_revision_from_world(&w, None)
            };
            with_revision_meta(
                Json(json!({
                    "ok": true,
                    "settings": next_settings,
                    "capabilities": caps,
                }))
                .into_response(),
                meta,
            )
        }
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "graphics_settings_failed",
            e,
        ),
    }
}

async fn get_digest(State(state): State<AppState>) -> Response {
    let (digest, meta) = {
        let w = state.world.lock().await;
        (w.digest(), state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(
        Json(serde_json::to_value(digest).expect("digest serializes")).into_response(),
        meta,
    )
}

#[derive(Deserialize)]
struct EntitiesQuery {
    tag: Option<String>,
    component: Option<String>,
    limit: Option<usize>,
    cursor: Option<usize>,
}

fn serialize_entity_response(w: &World, ent: &EntityState) -> Value {
    let mut val = serde_json::to_value(ent).expect("entity serializes");
    if let Some(obj) = val.as_object_mut() {
        if let Some(sv) = w.effective_sprite_visible(&ent.id) {
            obj.insert("spriteVisible".to_string(), json!(sv));
        }
        let eff = w
            .effective_entity_visible(&ent.id)
            .unwrap_or(ent.alive && ent.visible);
        obj.insert("effectiveVisible".to_string(), json!(eff));
    }
    val
}

async fn get_entities(State(state): State<AppState>, Query(q): Query<EntitiesQuery>) -> Response {
    let (total, end, page, meta) = {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, None);
        let filtered: Vec<_> = w
            .entities
            .values()
            .filter(|e| q.tag.as_ref().is_none_or(|t| e.tags.contains(t)))
            .filter(|e| {
                q.component
                    .as_ref()
                    .is_none_or(|c| e.components.contains_key(c))
            })
            .collect();
        let total = filtered.len();
        let start = q.cursor.unwrap_or(0).min(total);
        let limit = q.limit.unwrap_or(200).clamp(1, 1000);
        let end = (start + limit).min(total);
        let page: Vec<Value> = filtered[start..end]
            .iter()
            .map(|ent| serialize_entity_response(&w, ent))
            .collect();
        (total, end, page, meta)
    };

    let mut resp = Json(page).into_response();
    if let Ok(v) = HeaderValue::from_str(&total.to_string()) {
        resp.headers_mut().insert("x-zulvox-total", v);
    }
    if end < total
        && let Ok(v) = HeaderValue::from_str(&end.to_string())
    {
        resp.headers_mut().insert("x-zulvox-next-cursor", v);
    }
    with_revision_meta(resp, meta)
}

async fn get_entity(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (val, meta) = {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, None);
        let val = w
            .entities
            .get(&id)
            .map(|ent| serialize_entity_response(&w, ent));
        (val, meta)
    };
    match val {
        Some(v) => with_revision_meta(Json(v).into_response(), meta),
        None => with_revision_meta(
            json_error(
                StatusCode::NOT_FOUND,
                "not_found",
                format!("entity '{id}' not found"),
            ),
            meta,
        ),
    }
}

#[derive(Deserialize)]
struct TeleportRequest {
    position: [f32; 3],
    rotation: Option<[f32; 4]>,
}

async fn post_teleport(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<TeleportRequest>,
) -> Response {
    let mut w = state.world.lock().await;
    let res = w.teleport(&id, req.position, req.rotation);
    let pos = w.entities.get(&id).map(|e| e.transform.position);
    let meta = state.capture_revision_from_world(&w, None);
    drop(w);
    match res {
        Ok(()) => with_revision_meta(
            Json(json!({ "ok": true, "id": id, "position": pos.unwrap_or(req.position) }))
                .into_response(),
            meta,
        ),
        Err(e) => with_revision_meta(
            json_error(StatusCode::NOT_FOUND, "not_found", e.to_string()),
            meta,
        ),
    }
}

async fn get_contacts(State(state): State<AppState>) -> Response {
    let (contacts, meta) = {
        let w = state.world.lock().await;
        (
            w.physics.active_contacts(),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(serde_json::to_value(contacts).expect("contacts serialize")).into_response(),
        meta,
    )
}

#[derive(Deserialize)]
struct EventsQuery {
    after_seq: Option<u64>,
    name: Option<String>,
    limit: Option<usize>,
}

async fn get_events(State(state): State<AppState>, Query(q): Query<EventsQuery>) -> Response {
    let (latest_seq, evs, meta) = {
        let w = state.world.lock().await;
        let evs = w.events_since(
            q.after_seq.unwrap_or(0),
            q.name.as_deref(),
            q.limit.unwrap_or(100).clamp(1, 512),
        );
        (
            w.latest_event_seq(),
            evs,
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(json!({
            "latestSeq": latest_seq,
            "events": evs,
        }))
        .into_response(),
        meta,
    )
}

async fn get_input(State(state): State<AppState>) -> Response {
    let (input, meta) = {
        let w = state.world.lock().await;
        (w.input.clone(), state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(
        Json(serde_json::to_value(&input).expect("input serializes")).into_response(),
        meta,
    )
}

async fn post_input(State(state): State<AppState>, Json(cmd): Json<InputCommand>) -> Response {
    let (tick, meta) = {
        let mut w = state.world.lock().await;
        w.apply_input(cmd);
        (w.clock.tick, state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(
        Json(json!({ "ok": true, "tick": tick })).into_response(),
        meta,
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StepRequest {
    ticks: u64,
    #[serde(default)]
    inputs: Vec<InputCommand>,
    #[serde(default)]
    return_entities: bool,
    #[serde(default)]
    pause: Option<bool>,
}

async fn post_step(State(state): State<AppState>, Json(req): Json<StepRequest>) -> Response {
    let ticks = req.ticks.min(10_000);
    let (out, meta) = {
        let mut w = state.world.lock().await;
        let before_seq = w.latest_event_seq();
        for cmd in req.inputs {
            w.apply_input(cmd);
        }
        // Preserve debugger pause-after-step semantics by default for `play_step` harnesses.
        w.clock.paused = req.pause.unwrap_or(true);
        w.step_n(ticks);
        sync_queued_graphics_if_offscreen(&state, &mut w);
        let new_events = w.events_since(before_seq, None, 256);
        let digest = w.digest();
        let meta = state.capture_revision_from_world(&w, None);
        let mut out = json!({
            "frame": w.clock.tick,
            "simTime": w.clock.sim_time,
            "simulationPaused": w.clock.simulation_paused,
            "stateRevision": meta.state_revision,
            "contentRevision": meta.content_revision,
            "goalsReached": w.goals_reached.iter().cloned().collect::<Vec<_>>(),
            "digest": digest,
            "events": new_events,
        });
        if req.return_entities {
            let ents: Vec<_> = w
                .entities
                .values()
                .map(|e| {
                    let mut obj = json!({
                        "id": e.id,
                        "position": resolve_entity_world_transform(&w, &e.id, 1.0)
                        .map(|(p, _, _)| p)
                        .unwrap_or(e.transform.position),
                        "rotation": e.transform.rotation,
                        "velocity": e.linear_velocity,
                        "grounded": e.grounded,
                        "visible": e.visible,
                        "effectiveVisible": w.effective_entity_visible(&e.id).unwrap_or(e.alive && e.visible),
                    });
                    if let Some(sv) = w.effective_sprite_visible(&e.id) {
                        obj["spriteVisible"] = json!(sv);
                    }
                    obj
                })
                .collect();
            out["entities"] = Value::Array(ents);
        }
        let _ = state.events_tx.send(
            json!({ "type": "step", "frame": w.clock.tick, "events": out["events"] }).to_string(),
        );
        (out, meta)
    };
    with_revision_meta(Json(out).into_response(), meta)
}

#[derive(Deserialize)]
struct TimeRequest {
    paused: Option<bool>,
    scale: Option<f32>,
}

async fn post_time(State(state): State<AppState>, Json(req): Json<TimeRequest>) -> Response {
    let mut w = state.world.lock().await;
    if let Some(p) = req.paused {
        w.clock.paused = p;
    }
    if let Some(s) = req.scale {
        if !s.is_finite() || s < 0.0 || s > 16.0 {
            let meta = state.capture_revision_from_world(&w, None);
            return with_revision_meta(
                json_error(
                    StatusCode::BAD_REQUEST,
                    "bad_request",
                    "time scale must be finite and in 0..=16",
                ),
                meta,
            );
        }
        w.clock.time_scale = s;
    }
    let clock = w.clock.clone();
    let meta = state.capture_revision_from_world(&w, None);
    drop(w);
    with_revision_meta(
        Json(serde_json::to_value(&clock).expect("clock serializes")).into_response(),
        meta,
    )
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RaycastRequest {
    Batch { rays: Vec<SingleRay> },
    Single(SingleRay),
}

#[derive(Deserialize)]
struct SingleRay {
    from: [f32; 3],
    dir: [f32; 3],
    #[serde(default = "default_ray_max")]
    max: f32,
    exclude: Option<String>,
}

fn default_ray_max() -> f32 {
    100.0
}

async fn post_raycast(State(state): State<AppState>, Json(req): Json<RaycastRequest>) -> Response {
    let (val, meta) = {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, None);
        let val = match req {
            RaycastRequest::Single(r) => {
                let hit = w.raycast(r.from, r.dir, r.max, r.exclude.as_deref());
                serde_json::to_value(hit).expect("raycast hit serializes")
            }
            RaycastRequest::Batch { rays } => {
                let hits: Vec<_> = rays
                    .into_iter()
                    .map(|r| w.raycast(r.from, r.dir, r.max, r.exclude.as_deref()))
                    .collect();
                json!({ "hits": hits })
            }
        };
        (val, meta)
    };
    with_revision_meta(Json(val).into_response(), meta)
}

async fn get_snapshot(State(state): State<AppState>) -> Response {
    let (snap_res, meta) = {
        let w = state.world.lock().await;
        (w.snapshot(), state.capture_revision_from_world(&w, None))
    };
    match snap_res {
        Ok(snap) => with_revision_meta(Json(snap).into_response(), meta),
        Err(e) => with_revision_meta(
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
            meta,
        ),
    }
}

async fn post_snapshot(State(state): State<AppState>, Json(snap): Json<WorldSnapshot>) -> Response {
    let (res, body_opt, meta) = {
        let mut w = state.world.lock().await;
        let res = w.restore(&snap);
        let meta = state.capture_revision_from_world(&w, None);
        let body_opt = if res.is_ok() {
            Some(json!({
                "ok": true,
                "frame": w.clock.tick,
                "snapshotVersion": snap.snapshot_version,
                "contentRevision": w.content_revision(),
                "stateRevision": w.state_revision,
                "digest": w.digest(),
            }))
        } else {
            None
        };
        (res, body_opt, meta)
    };
    match res {
        Ok(()) => with_revision_meta(Json(body_opt.expect("body present")).into_response(), meta),
        Err(e) => {
            let code = match &e {
                SimError::ContentMissing(_) => "content_missing",
                SimError::IncompatibleSnapshot(_) => "incompatible_snapshot",
                SimError::SnapshotRejected(_) => "snapshot_rejected",
                SimError::Physics(_) => "incompatible_snapshot",
                SimError::Script(_) => "script_restore_failed",
                _ => "bad_request",
            };
            with_revision_meta(
                json_error(StatusCode::BAD_REQUEST, code, e.to_string()),
                meta,
            )
        }
    }
}

async fn post_live_patch(State(state): State<AppState>, Json(ops): Json<Value>) -> Response {
    let (res, meta) = {
        let mut w = state.world.lock().await;
        let res = w.apply_live_patch_detailed(&ops);
        let meta = state.capture_revision_from_world(&w, None);
        (res, meta)
    };
    match res {
        Ok(outcome) => with_revision_meta(
            Json(json!({
                "ok": true,
                "inversePatch": outcome.inverse_patch,
                "validation": outcome.validation,
                "classification": outcome.classification,
                "stateRevision": outcome.state_revision,
                "appliedBetweenTicks": outcome.applied_between_ticks,
            }))
            .into_response(),
            meta,
        ),
        Err(SimError::UnsupportedLiveMutation(reason)) => with_revision_meta(
            (
                StatusCode::CONFLICT,
                Json(json!({
                    "ok": false,
                    "error": "unsupported_live_mutation",
                    "restartRequired": true,
                    "restartReason": reason,
                    "message": format!("unsupported live mutation (restart required): {reason:?}"),
                })),
            )
                .into_response(),
            meta,
        ),
        Err(e) => with_revision_meta(
            json_error(StatusCode::BAD_REQUEST, "bad_request", e.to_string()),
            meta,
        ),
    }
}

#[derive(Deserialize)]
struct ReloadModuleRequest {
    module: String,
    #[serde(default)]
    source: Option<String>,
}

async fn post_reload_module(
    State(state): State<AppState>,
    Json(req): Json<ReloadModuleRequest>,
) -> Response {
    let (res, meta) = {
        let mut w = state.world.lock().await;
        let res = w.reload_script_module(&req.module, req.source.as_deref());
        let meta = state.capture_revision_from_world(&w, None);
        (res, meta)
    };
    match res {
        Ok(res) if res.ok => with_revision_meta(
            Json(serde_json::to_value(res).expect("reload serializes")).into_response(),
            meta,
        ),
        Ok(res) => with_revision_meta(
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::to_value(res).expect("reload serializes")),
            )
                .into_response(),
            meta,
        ),
        Err(e) => with_revision_meta(
            json_error(StatusCode::BAD_REQUEST, "reload_failed", e.to_string()),
            meta,
        ),
    }
}

async fn get_scripts(State(state): State<AppState>) -> Response {
    let (stats, meta) = {
        let w = state.world.lock().await;
        (
            w.script_stats(),
            state.capture_revision_from_world(&w, None),
        )
    };
    let val = match stats {
        Some(stats) => serde_json::to_value(stats).expect("stats serialize"),
        None => json!({
            "loadedModules": [],
            "activeInstances": 0,
            "disabledModules": [],
            "lastTickCalls": 0,
            "totalErrors": 0
        }),
    };
    with_revision_meta(Json(val).into_response(), meta)
}

#[derive(Deserialize)]
struct ScriptLogsQuery {
    limit: Option<usize>,
}

async fn get_script_logs(
    State(state): State<AppState>,
    Query(q): Query<ScriptLogsQuery>,
) -> Response {
    let limit = q.limit.unwrap_or(100).clamp(1, 512);
    let (logs, errors, meta) = {
        let w = state.world.lock().await;
        let logs: Vec<_> = w
            .script_logs
            .iter()
            .rev()
            .take(limit)
            .rev()
            .cloned()
            .collect();
        let errors: Vec<_> = w
            .script_errors
            .iter()
            .rev()
            .take(limit)
            .rev()
            .cloned()
            .collect();
        (logs, errors, state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(
        Json(json!({
            "logs": logs,
            "errors": errors,
        }))
        .into_response(),
        meta,
    )
}

async fn get_ui(State(state): State<AppState>) -> Response {
    let (val, meta) = {
        let w = state.world.lock().await;
        let bindings = w.ui_bindings();
        let val = json!({
            "present": w.scene.ui.is_some(),
            "doc": w.scene.ui,
            "bindings": bindings,
            "overlayOpen": w.builtin_overlay_open,
            "paused": w.clock.paused,
            "simulationPaused": w.clock.simulation_paused,
            "uiScaleOverride": w.ui_scale_override,
        });
        (val, state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(Json(val).into_response(), meta)
}

async fn post_reset(State(state): State<AppState>) -> Response {
    let (res, body_opt, meta) = {
        let mut w = state.world.lock().await;
        let res = w.reset_to_initial();
        let meta = state.capture_revision_from_world(&w, None);
        let body_opt = match &res {
            Ok(reset_performed) => Some(json!({
                "ok": true,
                "resetPerformed": reset_performed,
                "frame": w.clock.tick,
                "paused": w.clock.paused,
                "simulationPaused": w.clock.simulation_paused,
                "overlayOpen": w.builtin_overlay_open,
                "digest": w.digest(),
            })),
            Err(_) => None,
        };
        (res, body_opt, meta)
    };
    match res {
        Ok(_) => with_revision_meta(Json(body_opt.expect("body present")).into_response(), meta),
        Err(e) => with_revision_meta(
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "reset_failed",
                e.to_string(),
            ),
            meta,
        ),
    }
}

#[derive(Deserialize)]
struct UiLayoutQuery {
    width: Option<f32>,
    height: Option<f32>,
}

async fn get_ui_layout(State(state): State<AppState>, Query(q): Query<UiLayoutQuery>) -> Response {
    let width = q.width.unwrap_or(1280.0);
    let height = q.height.unwrap_or(720.0);
    let (res, meta) = {
        let w = state.world.lock().await;
        let meta = state.capture_revision_from_world(&w, None);
        let res = if let Some(doc) = w.scene.ui.as_ref() {
            let eff_doc = w.apply_ui_overrides(doc);
            let bindings = w.ui_bindings();
            let opts = zulvox_ui::UiLayoutOptions {
                default_font_asset: w.ui_config.default_font_asset.as_deref(),
                font_metrics: None,
            };
            match zulvox_ui::layout_ui_with_options(
                &eff_doc,
                width,
                height,
                &w.scene.meta.strings,
                &bindings,
                &opts,
            ) {
                Ok(layout) => {
                    let findings = zulvox_ui::audit_ui_layout_with_options(
                        &eff_doc,
                        &w.scene.meta.strings,
                        &bindings,
                        &[(width, height)],
                        &opts,
                    );
                    Ok(json!({
                        "layout": layout,
                        "findings": findings,
                    }))
                }
                Err(e) => Err(e.to_string()),
            }
        } else {
            Ok(json!({
                "layout": Value::Null,
                "findings": [],
            }))
        };
        (res, meta)
    };
    match res {
        Ok(val) => with_revision_meta(Json(val).into_response(), meta),
        Err(e) => with_revision_meta(json_error(StatusCode::BAD_REQUEST, "bad_request", e), meta),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DebugEvalRequest {
    expr: String,
}

async fn post_debug_eval(
    State(state): State<AppState>,
    Json(req): Json<DebugEvalRequest>,
) -> Response {
    let (res, meta) = {
        let mut w = state.world.lock().await;
        let res = w.eval_debug_expr(&req.expr);
        let meta = state.capture_revision_from_world(&w, None);
        (res, meta)
    };
    match res {
        Ok(result) => with_revision_meta(
            Json(json!({
                "ok": true,
                "result": result,
                "tick": meta.tick,
            }))
            .into_response(),
            meta,
        ),
        Err(err) => {
            with_revision_meta(json_error(StatusCode::BAD_REQUEST, "eval_error", err), meta)
        }
    }
}

async fn get_net_lobby(State(state): State<AppState>) -> Response {
    let (lobby, meta) = {
        let w = state.world.lock().await;
        (
            w.net_lobby().clone(),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(serde_json::to_value(lobby).expect("net lobby serializes")).into_response(),
        meta,
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct NetLobbyActionRequest {
    action: String,
}

async fn post_net_lobby_action(
    State(state): State<AppState>,
    Json(req): Json<NetLobbyActionRequest>,
) -> Response {
    let (res, meta) = {
        let mut w = state.world.lock().await;
        let res = w.apply_net_lobby_action(&req.action);
        let meta = state.capture_revision_from_world(&w, None);
        (res, meta)
    };
    match res {
        Ok(lobby) => with_revision_meta(
            Json(json!({
                "ok": true,
                "lobby": lobby,
            }))
            .into_response(),
            meta,
        ),
        Err(err) => with_revision_meta(
            json_error(StatusCode::BAD_REQUEST, "invalid_lobby_action", err),
            meta,
        ),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UiClickRequest {
    #[serde(default)]
    x: f32,
    #[serde(default)]
    y: f32,
    width: Option<f32>,
    height: Option<f32>,
    #[serde(alias = "id")]
    node_id: Option<String>,
}

async fn post_ui_click(State(state): State<AppState>, Json(req): Json<UiClickRequest>) -> Response {
    let width = req.width.unwrap_or(1280.0);
    let height = req.height.unwrap_or(720.0);
    let (res, meta) = {
        let mut w = state.world.lock().await;
        let res = if let Some(doc) = w.scene.ui.as_ref() {
            let eff_doc = w.apply_ui_overrides(doc);
            let bindings = w.ui_bindings();
            let opts = zulvox_ui::UiLayoutOptions {
                default_font_asset: w.ui_config.default_font_asset.as_deref(),
                font_metrics: None,
            };
            match zulvox_ui::layout_ui_with_options(
                &eff_doc,
                width,
                height,
                &w.scene.meta.strings,
                &bindings,
                &opts,
            ) {
                Ok(layout) => {
                    let hit = if let Some(ref target_id) = req.node_id {
                        layout.nodes.iter().find(|n| {
                            n.id == *target_id
                                && n.visible
                                && (n.kind == UiNodeKind::Button || n.action.is_some())
                        })
                    } else {
                        zulvox_ui::hit_test_ui(&layout, req.x, req.y)
                    };
                    if let Some((node_id, action)) = hit.map(|n| (n.id.clone(), n.action.clone())) {
                        let outcome = w.dispatch_ui_click(&node_id, action.as_deref());
                        sync_queued_graphics_if_offscreen(&state, &mut w);
                        Ok(json!({
                            "ok": true,
                            "clicked": true,
                            "nodeId": outcome.node_id,
                            "action": outcome.action,
                            "builtinHandled": outcome.builtin_handled,
                            "resetPerformed": outcome.reset_performed,
                            "overlayOpen": outcome.overlay_open,
                            "paused": outcome.paused,
                            "simulationPaused": w.clock.simulation_paused,
                            "tick": w.clock.tick,
                        }))
                    } else {
                        Ok(json!({
                            "ok": true,
                            "clicked": false,
                            "nodeId": Value::Null,
                            "action": Value::Null,
                            "builtinHandled": false,
                            "resetPerformed": false,
                            "overlayOpen": w.builtin_overlay_open,
                            "paused": w.clock.paused,
                            "simulationPaused": w.clock.simulation_paused,
                            "tick": w.clock.tick,
                        }))
                    }
                }
                Err(e) => Err(e.to_string()),
            }
        } else {
            Ok(json!({
                "ok": true,
                "clicked": false,
                "nodeId": Value::Null,
                "action": Value::Null,
                "builtinHandled": false,
                "resetPerformed": false,
                "overlayOpen": w.builtin_overlay_open,
                "paused": w.clock.paused,
                "simulationPaused": w.clock.simulation_paused,
                "tick": w.clock.tick,
            }))
        };
        let meta = state.capture_revision_from_world(&w, None);
        (res, meta)
    };
    match res {
        Ok(val) => with_revision_meta(Json(val).into_response(), meta),
        Err(e) => with_revision_meta(json_error(StatusCode::BAD_REQUEST, "bad_request", e), meta),
    }
}

fn sync_queued_graphics_if_offscreen(state: &AppState, w: &mut World) {
    if state.has_window {
        return;
    }
    let gfx_cmds = w.drain_graphics_commands();
    let graphics_changed = gfx_cmds.iter().any(|cmd| {
        matches!(
            cmd,
            GraphicsCommand::SetPreset(_)
                | GraphicsCommand::Apply(_)
                | GraphicsCommand::SetRenderResolution { .. }
                | GraphicsCommand::Reset
        )
    });
    if graphics_changed && let Some(ref renderer) = state.renderer {
        let _ = renderer.set_graphics_settings(Some(w.graphics_settings().clone()));
    }
}

async fn get_audio(State(state): State<AppState>) -> Response {
    let (val, meta) = {
        let w = state.world.lock().await;
        (
            json!({
                "pendingCues": w.pending_audio_cues,
                "cueCount": w.pending_audio_cues.len(),
            }),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(Json(val).into_response(), meta)
}

#[derive(Deserialize)]
struct NavPathQuery {
    from: Option<String>,
    to: Option<String>,
    radius: Option<f32>,
}

async fn get_nav_path(State(state): State<AppState>, Query(q): Query<NavPathQuery>) -> Response {
    let Some(from) = q.from.as_deref().and_then(parse_finite_vec3_param) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "invalid or missing 'from' query parameter; expected 'x,y,z' finite coordinates",
        );
    };
    let Some(to) = q.to.as_deref().and_then(parse_finite_vec3_param) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "invalid or missing 'to' query parameter; expected 'x,y,z' finite coordinates",
        );
    };
    let radius = q.radius.unwrap_or(0.45);
    if !radius.is_finite() || radius < 0.0 {
        return json_error(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "'radius' must be finite and >= 0",
        );
    }
    let (res, meta) = {
        let mut w = state.world.lock().await;
        (
            w.find_nav_path(from, to, radius),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(serde_json::to_value(res).expect("nav path result serializes")).into_response(),
        meta,
    )
}

#[derive(Deserialize)]
struct TerrainHeightQuery {
    x: Option<f32>,
    z: Option<f32>,
}

async fn get_terrain_height(
    State(state): State<AppState>,
    Query(q): Query<TerrainHeightQuery>,
) -> Response {
    let x = q.x.unwrap_or(0.0);
    let z = q.z.unwrap_or(0.0);
    if !x.is_finite() || !z.is_finite() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "'x' and 'z' must be finite numbers",
        );
    }
    let (height, meta) = {
        let w = state.world.lock().await;
        (
            w.sample_terrain_height(x, z),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(json!({
            "x": x,
            "z": z,
            "height": height,
            "found": height.is_some(),
        }))
        .into_response(),
        meta,
    )
}

async fn get_vfx(State(state): State<AppState>) -> Response {
    let (sum, meta) = {
        let w = state.world.lock().await;
        (w.vfx_summary(), state.capture_revision_from_world(&w, None))
    };
    with_revision_meta(
        Json(serde_json::to_value(sum).expect("vfx summary serializes")).into_response(),
        meta,
    )
}

async fn get_anim(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (info, meta) = {
        let w = state.world.lock().await;
        (
            w.anim_info(&id),
            state.capture_revision_from_world(&w, None),
        )
    };
    match info {
        Some((clip, time, playing)) => with_revision_meta(
            Json(json!({
                "id": id,
                "clip": clip,
                "time": time,
                "playing": playing,
            }))
            .into_response(),
            meta,
        ),
        None => with_revision_meta(
            json_error(
                StatusCode::NOT_FOUND,
                "not_found",
                format!("animator state for entity '{id}' not found"),
            ),
            meta,
        ),
    }
}

async fn get_profile_summary(State(state): State<AppState>) -> Response {
    let (sum, meta) = {
        let w = state.world.lock().await;
        (
            w.profile_summary(),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(serde_json::to_value(sum).expect("profile summary serializes")).into_response(),
        meta,
    )
}

#[derive(Deserialize)]
struct ProfileWhyQuery {
    budget_ms: Option<f64>,
}

async fn get_profile_why(
    State(state): State<AppState>,
    Query(q): Query<ProfileWhyQuery>,
) -> Response {
    if let Some(b) = q.budget_ms
        && (!b.is_finite() || b <= 0.0)
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "'budget_ms' must be finite and > 0",
        );
    }
    let (why, meta) = {
        let w = state.world.lock().await;
        (
            w.profile_why(q.budget_ms),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(
        Json(serde_json::to_value(why).expect("profile why serializes")).into_response(),
        meta,
    )
}

async fn get_profile_trace(State(state): State<AppState>) -> Response {
    let (trace, meta) = {
        let w = state.world.lock().await;
        (
            w.profile_trace(),
            state.capture_revision_from_world(&w, None),
        )
    };
    with_revision_meta(Json(trace).into_response(), meta)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProfileDiffRequest {
    before: ProfileSummary,
    #[serde(default)]
    after: Option<ProfileSummary>,
    #[serde(default)]
    threshold_pct: Option<f64>,
}

async fn post_profile_diff(
    State(state): State<AppState>,
    Json(req): Json<ProfileDiffRequest>,
) -> Response {
    let threshold = req
        .threshold_pct
        .unwrap_or(DEFAULT_REGRESSION_THRESHOLD_PCT);
    if !threshold.is_finite() || threshold < 0.0 {
        return json_error(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "'thresholdPct' must be finite and >= 0",
        );
    }
    let (after, meta_opt) = match req.after {
        Some(a) => (a, None),
        None => {
            let w = state.world.lock().await;
            (
                w.profile_summary(),
                Some(state.capture_revision_from_world(&w, None)),
            )
        }
    };
    let resp = Json(
        serde_json::to_value(diff_profiles(&req.before, &after, threshold))
            .expect("profile diff serializes"),
    )
    .into_response();
    if let Some(meta) = meta_opt {
        with_revision_meta(resp, meta)
    } else {
        resp
    }
}

async fn get_schema_list() -> Json<Value> {
    Json(json!({ "schemas": ["manifest", "scene"] }))
}

async fn get_schema_by_name(Path(name): Path<String>) -> Response {
    match name.as_str() {
        "manifest" => {
            let s = schemars::schema_for!(zulvox_contract::ProjectManifest);
            Json(s).into_response()
        }
        "scene" => {
            let s = schemars::schema_for!(SceneDocument);
            Json(s).into_response()
        }
        _ => json_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("unknown schema '{name}'"),
        ),
    }
}

async fn post_shutdown(State(state): State<AppState>) -> Json<Value> {
    let _ = state.shutdown_tx.send(true);
    Json(json!({ "ok": true }))
}

async fn get_ws_stream(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: AppState) {
    let hello = {
        let w = state.world.lock().await;
        json!({
            "type": "hello",
            "apiVersion": QUERY_API_VERSION,
            "sessionId": state.session_id,
            "frame": w.clock.tick,
            "stamp": w.stamp(),
        })
    };
    if socket
        .send(Message::Text(hello.to_string().into()))
        .await
        .is_err()
    {
        return;
    }
    let mut rx = state.events_tx.subscribe();
    let mut shutdown_rx = state.shutdown_rx_clone();
    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(txt) => {
                        if socket.send(Message::Text(txt.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            incoming = socket.recv() => {
                if incoming.is_none() || matches!(incoming, Some(Ok(Message::Close(_))) | Some(Err(_))) {
                    break;
                }
            }
        }
    }
}

impl AppState {
    fn shutdown_rx_clone(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    fn capture_revision_from_world(
        &self,
        w: &World,
        frame_id: Option<u64>,
    ) -> CapturedRevisionMeta {
        let meta = CapturedRevisionMeta {
            tick: w.clock.tick,
            stamp: w.stamp(),
            state_revision: w.state_revision,
            content_revision: w.content_revision().to_string(),
            frame_id,
        };
        if let Ok(mut guard) = self.cached_revision.write() {
            *guard = meta.clone();
        }
        meta
    }

    fn capture_revision_from_extracted(
        &self,
        ex: &zulvox_sim::ExtractedFrameData,
        frame_id: Option<u64>,
    ) -> CapturedRevisionMeta {
        let meta = CapturedRevisionMeta {
            tick: ex.captured_tick,
            stamp: ex.stamp.clone(),
            state_revision: ex.state_revision,
            content_revision: ex.content_revision.clone(),
            frame_id,
        };
        if let Ok(mut guard) = self.cached_revision.write() {
            *guard = meta.clone();
        }
        meta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockGraphicsRenderer {
        settings: std::sync::Mutex<Option<GraphicsSettings>>,
    }

    impl RenderBackend for MockGraphicsRenderer {
        fn render_png(
            &self,
            _world: &World,
            _req: &RenderFrameRequest,
        ) -> Result<RenderedFrame, String> {
            Err("unused".to_string())
        }

        fn inspect(&self, _world: &World, _req: &InspectRequest) -> Result<InspectReport, String> {
            Err("unused".to_string())
        }

        fn adapter_info(&self) -> (String, String) {
            ("mock".to_string(), "mock".to_string())
        }

        fn graphics_capabilities(&self) -> Option<zulvox_contract::GraphicsCapabilities> {
            Some(zulvox_contract::GraphicsCapabilities {
                adapter: "mock".to_string(),
                backend: "mock".to_string(),
                vendor_id: 0,
                vendor_name: "mock".to_string(),
                is_nvidia: false,
                dxr_inline_rt: false,
                streamline_interposer: false,
                streamline_bridge_compiled: false,
                dlss_sr_available: false,
                dlss_rr_available: false,
                dlss_fg_available: false,
                reflex_sdk_available: false,
                active_upscaler: "off".to_string(),
                active_ray_tracing: "off".to_string(),
                active_low_latency: "off".to_string(),
                active_frame_gen: "off".to_string(),
                notes: vec![],
            })
        }

        fn graphics_settings(&self) -> Option<GraphicsSettings> {
            self.settings.lock().unwrap().clone()
        }

        fn set_graphics_settings(
            &self,
            settings: Option<GraphicsSettings>,
        ) -> Result<zulvox_contract::GraphicsCapabilities, String> {
            *self.settings.lock().unwrap() = settings;
            Ok(self.graphics_capabilities().unwrap())
        }
    }

    #[tokio::test]
    async fn graphics_settings_partial_patch_and_get_roundtrip() {
        let scene = zulvox_contract::parse_scene_json(
            r#"{
                "schemaVersion": 1,
                "meta": { "name": "Gfx", "space": "3d" },
                "assets": {},
                "entities": []
            }"#,
        )
        .unwrap();
        let world = World::from_scene(scene, None, 1);
        let (events_tx, _) = broadcast::channel(8);
        let (shutdown_tx, _) = watch::channel(false);
        let state = AppState {
            world: Arc::new(Mutex::new(world)),
            session_id: "s".to_string(),
            kind: SessionKind::Test,
            nonce: "n".to_string(),
            http_url: "http://127.0.0.1:0".to_string(),
            ws_url: "ws://127.0.0.1:0/ws".to_string(),
            has_window: false,
            renderer: Some(Arc::new(MockGraphicsRenderer {
                settings: std::sync::Mutex::new(None),
            })),
            events_tx,
            shutdown_tx,
            cached_revision: Arc::new(RwLock::new(CapturedRevisionMeta::default())),
            next_frame_id: Arc::new(AtomicU64::new(1)),
        };

        // Partial patch auto-switches qualityPreset to custom.
        let resp =
            post_graphics_settings(State(state.clone()), Json(json!({ "bloom": true }))).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["ok"], true);
        assert_eq!(val["settings"]["bloom"], true);
        assert_eq!(val["settings"]["qualityPreset"], "custom");

        // GET returns override + effective + capabilities.
        let get_resp = get_graphics_settings(State(state.clone())).await;
        assert_eq!(get_resp.status(), StatusCode::OK);
        let get_body = axum::body::to_bytes(get_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let mut get_val: Value = serde_json::from_slice(&get_body).unwrap();
        assert!(get_val.get("override").is_some());
        assert!(get_val.get("effective").is_some());
        assert!(get_val.get("capabilities").is_some());

        // Round-trip modified GET payload cleanly.
        get_val["override"]["ssao"] = json!(true);
        let rt_resp = post_graphics_settings(State(state.clone()), Json(get_val)).await;
        assert_eq!(rt_resp.status(), StatusCode::OK);
        let rt_body = axum::body::to_bytes(rt_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let rt_val: Value = serde_json::from_slice(&rt_body).unwrap();
        assert_eq!(rt_val["settings"]["bloom"], true);
        assert_eq!(rt_val["settings"]["ssao"], true);
    }

    struct MockDebugEngine;
    impl zulvox_sim::ScriptEngine for MockDebugEngine {
        fn init_world(&mut self, _world: &mut World) -> Result<(), String> {
            Ok(())
        }
        fn step_scripts(
            &mut self,
            _world: &mut World,
            _dt: f32,
            _tick_events: &[zulvox_sim::SimEvent],
        ) {
        }
        fn on_entity_despawned(&mut self, _world: &mut World, _entity_id: &str) {}
        fn reload_module(
            &mut self,
            _world: &mut World,
            module_path: &str,
            _new_source: Option<&str>,
        ) -> zulvox_sim::ScriptReloadResult {
            zulvox_sim::ScriptReloadResult {
                ok: true,
                module: module_path.to_string(),
                reloaded_entities: Vec::new(),
                preserved_state_count: 0,
                errors: Vec::new(),
            }
        }
        fn on_world_restored(&mut self, _world: &mut World) -> Result<(), String> {
            Ok(())
        }
        fn stats(&self) -> zulvox_sim::ScriptStats {
            zulvox_sim::ScriptStats::default()
        }
        fn eval_debug(&mut self, world: &mut World, expr: &str) -> Result<String, String> {
            if expr == "tick" {
                Ok(world.clock.tick.to_string())
            } else {
                Ok(format!("echo:{expr}"))
            }
        }
    }

    #[tokio::test]
    async fn v34_net_lobby_and_debug_eval_routes() {
        let scene = zulvox_contract::parse_scene_json(
            r#"{
                "schemaVersion": 1,
                "meta": { "name": "LobbyTest", "space": "3d" },
                "assets": {},
                "entities": []
            }"#,
        )
        .unwrap();
        let mut world = World::from_scene(scene, None, 1);
        world
            .attach_script_engine(Box::new(MockDebugEngine))
            .unwrap();
        let before_digest = world.digest().overall;
        let (events_tx, _) = broadcast::channel(8);
        let (shutdown_tx, _) = watch::channel(false);
        let state = AppState {
            world: Arc::new(Mutex::new(world)),
            session_id: "s".to_string(),
            kind: SessionKind::Test,
            nonce: "n".to_string(),
            http_url: "http://127.0.0.1:0".to_string(),
            ws_url: "ws://127.0.0.1:0/ws".to_string(),
            has_window: false,
            renderer: None,
            events_tx,
            shutdown_tx,
            cached_revision: Arc::new(RwLock::new(CapturedRevisionMeta::default())),
            next_frame_id: Arc::new(AtomicU64::new(1)),
        };

        let eval_resp = post_debug_eval(
            State(state.clone()),
            Json(DebugEvalRequest {
                expr: "tick".to_string(),
            }),
        )
        .await;
        assert_eq!(eval_resp.status(), StatusCode::OK);
        let eval_val: Value = serde_json::from_slice(
            &axum::body::to_bytes(eval_resp.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(eval_val["ok"], true);
        assert_eq!(eval_val["result"], "0");

        let host_resp = post_net_lobby_action(
            State(state.clone()),
            Json(NetLobbyActionRequest {
                action: "ui-net-host".to_string(),
            }),
        )
        .await;
        assert_eq!(host_resp.status(), StatusCode::OK);
        let lobby_resp = get_net_lobby(State(state.clone())).await;
        let lobby: Value = serde_json::from_slice(
            &axum::body::to_bytes(lobby_resp.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(lobby["mode"], "hosting");
        assert_eq!(lobby["ready"], true);

        let spec_resp = post_net_lobby_action(
            State(state.clone()),
            Json(NetLobbyActionRequest {
                action: "ui-net-join:spectator:127.0.0.1:7802".to_string(),
            }),
        )
        .await;
        assert_eq!(spec_resp.status(), StatusCode::OK);
        let lobby_spec_resp = get_net_lobby(State(state.clone())).await;
        let lobby_spec: Value = serde_json::from_slice(
            &axum::body::to_bytes(lobby_spec_resp.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(lobby_spec["mode"], "spectating");
        assert_eq!(lobby_spec["spectators"], 1);

        let after_digest = state.world.lock().await.digest().overall;
        assert_eq!(before_digest, after_digest);

        let leave_resp = post_net_lobby_action(
            State(state.clone()),
            Json(NetLobbyActionRequest {
                action: "ui-net-leave".to_string(),
            }),
        )
        .await;
        assert_eq!(leave_resp.status(), StatusCode::OK);
        let lobby_off_resp = get_net_lobby(State(state)).await;
        let lobby_off: Value = serde_json::from_slice(
            &axum::body::to_bytes(lobby_off_resp.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(lobby_off["mode"], "offline");
    }

    async fn ws_connect(addr: SocketAddr, path: &str) -> tokio::net::TcpStream {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        let mut byte = [0u8; 1];
        while !buf.ends_with(b"\r\n\r\n") {
            let n = stream.read(&mut byte).await.unwrap();
            assert!(n > 0, "EOF during ws handshake");
            buf.push(byte[0]);
        }
        let header = String::from_utf8_lossy(&buf);
        assert!(
            header.starts_with("HTTP/1.1 101"),
            "unexpected ws reply: {header}"
        );
        stream
    }

    async fn ws_send_masked(stream: &mut tokio::net::TcpStream, opcode: u8, payload: &[u8]) {
        use tokio::io::AsyncWriteExt;
        let mut frame = vec![0x80 | opcode];
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        assert!(payload.len() < 126);
        frame.push(0x80 | (payload.len() as u8));
        frame.extend_from_slice(&mask);
        for (i, b) in payload.iter().enumerate() {
            frame.push(b ^ mask[i % 4]);
        }
        stream.write_all(&frame).await.unwrap();
    }

    async fn ws_recv_frame(stream: &mut tokio::net::TcpStream) -> (u8, Vec<u8>) {
        use tokio::io::AsyncReadExt;
        let mut hdr = [0u8; 2];
        stream.read_exact(&mut hdr).await.unwrap();
        let opcode = hdr[0] & 0x0F;
        let len = (hdr[1] & 0x7F) as usize;
        let mut data = vec![0u8; len];
        stream.read_exact(&mut data).await.unwrap();
        (opcode, data)
    }

    #[tokio::test]
    async fn v34_ws_relay_routes_binary_and_text_frames() {
        let relay = relay::start_ws_relay_server(IpAddr::from([127, 0, 0, 1]), 0)
            .await
            .expect("start ws relay");
        let h0: Value = reqwest::get(&relay.health_url)
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(h0["ok"], true);
        assert_eq!(h0["rooms"], 0);
        assert_eq!(h0["peers"], 0);

        let mut peer_a = ws_connect(relay.bind_addr, "/ws/relay/obs-room").await;
        let mut peer_b = ws_connect(relay.bind_addr, "/ws/relay/obs-room").await;
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;

        let h1: Value = reqwest::get(&relay.health_url)
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(h1["rooms"], 1);
        assert_eq!(h1["peers"], 2);

        let bin_msg = b"ZVNP\x01demo-packet";
        ws_send_masked(&mut peer_a, 0x02, bin_msg).await;
        let (op_bin, rx_bin) = ws_recv_frame(&mut peer_b).await;
        assert_eq!(op_bin, 0x02);
        assert_eq!(rx_bin, bin_msg);

        let txt_msg = r#"{"type":"SnapshotChunk","chunkIndex":0}"#;
        ws_send_masked(&mut peer_b, 0x01, txt_msg.as_bytes()).await;
        let (op_txt, rx_txt) = ws_recv_frame(&mut peer_a).await;
        assert_eq!(op_txt, 0x01);
        assert_eq!(String::from_utf8(rx_txt).unwrap(), txt_msg);

        drop(peer_a);
        drop(peer_b);
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;

        let h2: Value = reqwest::get(&relay.health_url)
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(h2["rooms"], 0);
        assert_eq!(h2["peers"], 0);

        relay.trigger_shutdown();
        relay.wait().await;
    }
}
