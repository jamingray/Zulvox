//! Loopback-only HTTP + WebSocket workspace service daemon (`.zulvox/service.json`).
//!
//! Coordinates concurrent human editor, MCP agent, and CLI sessions against a single
//! serialized [`Workspace`], broadcasts revision/presence/note events over WebSocket,
//! and enforces loopback bind addresses plus loopback `Host`/`Origin` headers.

use std::collections::BTreeMap;
use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, broadcast, watch};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};
use zulvox_contract::{AssetGenRequest, EntityDoc, TransformDoc};

use crate::{
    ImportAssetOptions, ImportBackend, NoteEntry, ScriptWriteOutcome, Workspace, WorkspaceError,
    WriteOptions, unix_now, write_atomic,
};

pub const SERVICE_DISCOVERY_FILE: &str = ".zulvox/service.json";
pub const PRESENCE_TTL_S: u64 = 30;
const DEFAULT_LIST_LIMIT: usize = 50;

pub fn discovery_path(project_root: &Path) -> PathBuf {
    project_root.join(".zulvox").join("service.json")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceDiscovery {
    pub http_url: String,
    pub ws_url: String,
    pub pid: u32,
    pub token: String,
    pub project_root: String,
    pub started_at_unix_s: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PresenceKind {
    HumanEditor,
    McpAgent,
    Cli,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresenceEntry {
    pub client_id: String,
    pub kind: PresenceKind,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_entity: Option<String>,
    pub status: String,
    pub last_seen_unix_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum WorkspaceEvent {
    #[serde(rename_all = "camelCase")]
    RevisionCommitted {
        revision_id: String,
        actor: String,
        action: String,
        summary: String,
        changed_files: Vec<String>,
    },
    #[serde(rename_all = "camelCase")]
    PresenceUpdated { entries: Vec<PresenceEntry> },
    #[serde(rename_all = "camelCase")]
    NoteAppended { entry: NoteEntry },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScenePatchRequest {
    pub ops: Value,
    pub actor: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_entity_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetEntityTransformRequest {
    pub id: String,
    pub transform: TransformDoc,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EntityAddRequest {
    pub entity: EntityDoc,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EntityDeleteRequest {
    pub id: String,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EntitySetComponentRequest {
    pub id: String,
    pub component: String,
    pub value: Value,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RevertRequest {
    pub revision_id: String,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WriteScriptRequest {
    pub path: String,
    pub content: String,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WriteJsonAssetRequest {
    pub path: String,
    pub json_text: String,
    pub actor: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenameAssetRequest {
    pub old_path: String,
    pub new_path: String,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WriteBinaryAssetRequest {
    pub path: String,
    pub data_hex: String,
    pub actor: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreatePrefabRequest {
    pub id: String,
    pub name: String,
    pub path: String,
    pub entity_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstantiatePrefabRequest {
    pub prefab_path: String,
    pub instance_prefix: String,
    pub position: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overrides: Option<BTreeMap<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetStringRequest {
    pub locale: String,
    pub key: String,
    pub value: String,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunAssetGenRequest {
    pub request: AssetGenRequest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<String>,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportAssetRequest {
    pub source_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    #[serde(default)]
    pub backend: ImportBackend,
    #[serde(default = "default_import_scale")]
    pub scale: f32,
    #[serde(default)]
    pub ground_y: bool,
    #[serde(default)]
    pub center_xz: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub register_asset_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default = "default_import_timeout")]
    pub timeout_s: u64,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
}

fn default_import_scale() -> f32 {
    1.0
}

fn default_import_timeout() -> u64 {
    120
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppendNoteRequest {
    pub actor: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresenceHeartbeatRequest {
    pub client_id: String,
    pub kind: PresenceKind,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_entity: Option<String>,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresenceLeaveRequest {
    pub client_id: String,
}

#[derive(Clone)]
struct ServiceState {
    workspace: Arc<Mutex<Workspace>>,
    presence: Arc<Mutex<BTreeMap<String, PresenceEntry>>>,
    events_tx: broadcast::Sender<String>,
    shutdown_tx: watch::Sender<bool>,
}

impl ServiceState {
    fn emit(&self, event: &WorkspaceEvent) {
        if let Ok(text) = serde_json::to_string(event) {
            let _ = self.events_tx.send(text);
        }
    }

    fn emit_revision(&self, ws: &Workspace, revision_id: &str) {
        match ws.read_revision(revision_id) {
            Ok(rec) => self.emit(&WorkspaceEvent::RevisionCommitted {
                revision_id: rec.revision_id,
                actor: rec.actor,
                action: rec.action,
                summary: rec.summary,
                changed_files: rec.changed_files,
            }),
            Err(err) => {
                warn!("failed to load revision '{revision_id}' for broadcast: {err}");
            }
        }
    }
}

pub struct WorkspaceServiceHandle {
    pub discovery: ServiceDiscovery,
    disc_path: PathBuf,
    shutdown_tx: watch::Sender<bool>,
    task: Option<JoinHandle<()>>,
}

impl WorkspaceServiceHandle {
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    pub async fn wait(mut self) {
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        remove_discovery_if_owned(&self.disc_path, &self.discovery.token);
    }
}

impl Drop for WorkspaceServiceHandle {
    fn drop(&mut self) {
        if self.task.is_some() {
            let _ = self.shutdown_tx.send(true);
            remove_discovery_if_owned(&self.disc_path, &self.discovery.token);
        }
    }
}

fn remove_discovery_if_owned(disc_path: &Path, token: &str) {
    let Ok(raw) = fs::read_to_string(disc_path) else {
        return;
    };
    let Ok(existing) = serde_json::from_str::<ServiceDiscovery>(&raw) else {
        return;
    };
    if existing.token == token {
        if let Err(err) = fs::remove_file(disc_path) {
            if err.kind() != std::io::ErrorKind::NotFound {
                warn!(
                    "failed to remove discovery file {}: {err}",
                    disc_path.display()
                );
            }
        } else {
            debug!(
                "removed workspace service discovery file {}",
                disc_path.display()
            );
        }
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

fn workspace_error_response(err: WorkspaceError) -> Response {
    match err {
        WorkspaceError::SceneMissing(msg) => {
            json_error(StatusCode::NOT_FOUND, "scene_missing", msg)
        }
        WorkspaceError::EntityMissing(msg) => {
            json_error(StatusCode::NOT_FOUND, "entity_missing", msg)
        }
        WorkspaceError::RevisionMissing(msg) => {
            json_error(StatusCode::NOT_FOUND, "revision_missing", msg)
        }
        WorkspaceError::ManifestMissing(msg) => {
            json_error(StatusCode::NOT_FOUND, "manifest_missing", msg)
        }
        WorkspaceError::PrefabMissing(msg) => {
            json_error(StatusCode::NOT_FOUND, "prefab_missing", msg)
        }
        WorkspaceError::SaveMissing(msg) => json_error(StatusCode::NOT_FOUND, "save_missing", msg),
        WorkspaceError::EntityExists(msg) => json_error(StatusCode::CONFLICT, "entity_exists", msg),
        WorkspaceError::CannotRevert(msg) => json_error(StatusCode::CONFLICT, "cannot_revert", msg),
        WorkspaceError::Conflict {
            expected,
            actual,
            detail,
        } => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": {
                    "code": "conflict",
                    "message": detail,
                    "expectedRevision": expected,
                    "actualRevision": actual,
                }
            })),
        )
            .into_response(),
        WorkspaceError::ChecksumMismatch(msg) => {
            json_error(StatusCode::CONFLICT, "checksum_mismatch", msg)
        }
        WorkspaceError::InvalidPath(msg) => {
            json_error(StatusCode::BAD_REQUEST, "invalid_path", msg)
        }
        WorkspaceError::InvalidPrefab(msg) => {
            json_error(StatusCode::BAD_REQUEST, "invalid_prefab", msg)
        }
        WorkspaceError::InvalidSlot(msg) => {
            json_error(StatusCode::BAD_REQUEST, "invalid_slot", msg)
        }
        WorkspaceError::InvalidLocale(msg) => {
            json_error(StatusCode::BAD_REQUEST, "invalid_locale", msg)
        }
        WorkspaceError::UnknownTemplate(msg) => {
            json_error(StatusCode::BAD_REQUEST, "unknown_template", msg)
        }
        WorkspaceError::AssetGenDisabled(msg) => {
            json_error(StatusCode::FORBIDDEN, "asset_gen_disabled", msg)
        }
        WorkspaceError::AssetGenProviderMissing(msg) => {
            json_error(StatusCode::NOT_FOUND, "asset_gen_provider_missing", msg)
        }
        WorkspaceError::AssetGenFailed(msg) => {
            json_error(StatusCode::BAD_GATEWAY, "asset_gen_failed", msg)
        }
        WorkspaceError::Patch(e) => {
            json_error(StatusCode::BAD_REQUEST, "patch_error", e.to_string())
        }
        WorkspaceError::Json(e) => json_error(StatusCode::BAD_REQUEST, "json_error", e.to_string()),
        WorkspaceError::ValidationRefused(report) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "error": {
                    "code": "validation_refused",
                    "message": "scene patch failed validation",
                },
                "validation": report,
            })),
        )
            .into_response(),
        WorkspaceError::NonLoopbackBind(ip) => json_error(
            StatusCode::FORBIDDEN,
            "non_loopback_bind",
            format!("refusing non-loopback address {ip}"),
        ),
        WorkspaceError::Io(e) => {
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "io_error", e.to_string())
        }
        WorkspaceError::Service(msg) => json_error(StatusCode::BAD_GATEWAY, "service_error", msg),
        WorkspaceError::ImportToolMissing(msg) => {
            json_error(StatusCode::PRECONDITION_FAILED, "import_tool_missing", msg)
        }
        WorkspaceError::ImportFailed(msg) => {
            json_error(StatusCode::UNPROCESSABLE_ENTITY, "import_failed", msg)
        }
        WorkspaceError::Http(e) => json_error(StatusCode::BAD_GATEWAY, "http_error", e.to_string()),
    }
}

async fn loopback_guard(req: Request, next: Next) -> Response {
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
    next.run(req).await
}

fn prune_presence(map: &mut BTreeMap<String, PresenceEntry>, now: u64) -> bool {
    let before = map.len();
    map.retain(|_, entry| now.saturating_sub(entry.last_seen_unix_s) <= PRESENCE_TTL_S);
    map.len() != before
}

fn presence_snapshot(map: &BTreeMap<String, PresenceEntry>) -> Vec<PresenceEntry> {
    map.values().cloned().collect()
}

pub async fn start_workspace_service(
    project_root: PathBuf,
    bind_ip: IpAddr,
    port: u16,
) -> Result<WorkspaceServiceHandle, WorkspaceError> {
    if !bind_ip.is_loopback() {
        return Err(WorkspaceError::NonLoopbackBind(bind_ip));
    }

    let ws = Workspace::open(&project_root)?;
    let canonical_root = ws
        .root()
        .canonicalize()
        .unwrap_or_else(|_| ws.root().to_path_buf());
    let disc_path = discovery_path(ws.root());

    let listener = TcpListener::bind(SocketAddr::new(bind_ip, port)).await?;
    let local_addr = listener.local_addr()?;
    let host_disp = match local_addr.ip() {
        IpAddr::V6(ip) => format!("[{ip}]:{}", local_addr.port()),
        IpAddr::V4(ip) => format!("{ip}:{}", local_addr.port()),
    };
    let http_url = format!("http://{host_disp}");
    let ws_url = format!("ws://{host_disp}/v1/ws");
    let token = uuid::Uuid::new_v4().simple().to_string();
    let started_at_unix_s = unix_now();

    let discovery = ServiceDiscovery {
        http_url: http_url.clone(),
        ws_url: ws_url.clone(),
        pid: std::process::id(),
        token: token.clone(),
        project_root: canonical_root.to_string_lossy().to_string(),
        started_at_unix_s,
    };

    let (events_tx, _) = broadcast::channel::<String>(256);
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    let state = ServiceState {
        workspace: Arc::new(Mutex::new(ws)),
        presence: Arc::new(Mutex::new(BTreeMap::new())),
        events_tx,
        shutdown_tx: shutdown_tx.clone(),
    };

    let router = build_router(state);

    write_atomic(&disc_path, &serde_json::to_vec_pretty(&discovery)?)?;
    info!(
        "workspace service listening on {} for {}",
        discovery.http_url, discovery.project_root
    );

    let disc_path_task = disc_path.clone();
    let token_task = token;
    let task = tokio::spawn(async move {
        let server = axum::serve(listener, router).with_graceful_shutdown(async move {
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        });
        if let Err(err) = server.await {
            warn!("workspace service terminated with error: {err}");
        }
        remove_discovery_if_owned(&disc_path_task, &token_task);
    });

    Ok(WorkspaceServiceHandle {
        discovery,
        disc_path,
        shutdown_tx,
        task: Some(task),
    })
}

fn build_router(state: ServiceState) -> Router {
    Router::new()
        .route("/v1/health", get(get_health))
        .route("/v1/scene", get(get_scene))
        .route("/v1/scene/patch", post(post_scene_patch))
        .route("/v1/entity/set_transform", post(post_entity_set_transform))
        .route("/v1/entity/add", post(post_entity_add))
        .route("/v1/entity/delete", post(post_entity_delete))
        .route("/v1/entity/set_component", post(post_entity_set_component))
        .route("/v1/script/write", post(post_script_write))
        .route("/v1/asset/json/write", post(post_json_asset_write))
        .route("/v1/asset/rename", post(post_asset_rename))
        .route("/v1/asset/binary/write", post(post_binary_asset_write))
        .route("/v1/asset/generate", post(post_asset_generate))
        .route("/v1/asset/import", post(post_asset_import))
        .route("/v1/prefab/create", post(post_prefab_create))
        .route("/v1/prefab/instantiate", post(post_prefab_instantiate))
        .route("/v1/strings/set", post(post_strings_set))
        .route("/v1/activity", get(get_activity))
        .route("/v1/revision/{id}", get(get_revision))
        .route("/v1/revert", post(post_revert))
        .route("/v1/notes", get(get_notes).post(post_notes))
        .route("/v1/presence", get(get_presence))
        .route("/v1/presence/heartbeat", post(post_presence_heartbeat))
        .route("/v1/presence/leave", post(post_presence_leave))
        .route("/v1/ws", get(get_ws))
        .route("/v1/shutdown", post(post_shutdown))
        .layer(middleware::from_fn(loopback_guard))
        .with_state(state)
}

async fn get_health(State(state): State<ServiceState>) -> Json<Value> {
    let presence_count = {
        let mut presence = state.presence.lock().await;
        let pruned = prune_presence(&mut presence, unix_now());
        let snap = presence_snapshot(&presence);
        let count = snap.len();
        drop(presence);
        if pruned {
            state.emit(&WorkspaceEvent::PresenceUpdated { entries: snap });
        }
        count
    };
    let mut ws = state.workspace.lock().await;
    let _ = ws.refresh_from_disk();
    Json(json!({
        "ok": true,
        "pid": std::process::id(),
        "headRevision": ws.head_revision(),
        "activeScene": ws.active_scene_path(),
        "projectRoot": ws.root().to_string_lossy(),
        "presenceCount": presence_count,
    }))
}

#[derive(Deserialize)]
struct SceneQuery {
    scene: Option<String>,
}

async fn get_scene(State(state): State<ServiceState>, Query(q): Query<SceneQuery>) -> Response {
    let mut ws = state.workspace.lock().await;
    let _ = ws.refresh_from_disk();
    let scene_path = q
        .scene
        .clone()
        .unwrap_or_else(|| ws.active_scene_path().to_string());
    match ws.read_scene(q.scene.as_deref()) {
        Ok(scene) => Json(json!({
            "scene": scene,
            "scenePath": scene_path,
            "headRevision": ws.head_revision(),
            "manifest": ws.manifest(),
        }))
        .into_response(),
        Err(err) => workspace_error_response(err),
    }
}

async fn post_scene_patch(
    State(state): State<ServiceState>,
    Json(req): Json<ScenePatchRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    let opts = WriteOptions {
        expected_revision: req.expected_revision,
        expected_entity_id: req.expected_entity_id,
    };
    match ws.apply_scene_patch_with_options(
        &req.actor,
        req.scene.as_deref(),
        &req.ops,
        &req.summary,
        false,
        &opts,
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_entity_set_transform(
    State(state): State<ServiceState>,
    Json(req): Json<SetEntityTransformRequest>,
) -> Response {
    let summary = req
        .summary
        .unwrap_or_else(|| format!("Updated transform for '{}'", req.id));
    let mut ws = state.workspace.lock().await;
    match ws.set_entity_transform_with_expected(
        req.scene.as_deref(),
        &req.id,
        req.transform,
        &req.actor,
        &summary,
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_entity_add(
    State(state): State<ServiceState>,
    Json(req): Json<EntityAddRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.entity_add_with_expected(
        &req.actor,
        req.scene.as_deref(),
        req.entity,
        req.summary.as_deref(),
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_entity_delete(
    State(state): State<ServiceState>,
    Json(req): Json<EntityDeleteRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.entity_delete_with_expected(
        &req.actor,
        req.scene.as_deref(),
        &req.id,
        req.summary.as_deref(),
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_entity_set_component(
    State(state): State<ServiceState>,
    Json(req): Json<EntitySetComponentRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.entity_set_component_with_expected(
        &req.actor,
        req.scene.as_deref(),
        &req.id,
        &req.component,
        req.value,
        req.summary.as_deref(),
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_script_write(
    State(state): State<ServiceState>,
    Json(req): Json<WriteScriptRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.write_script_with_expected(
        &req.actor,
        &req.path,
        &req.content,
        req.summary.as_deref(),
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_json_asset_write(
    State(state): State<ServiceState>,
    Json(req): Json<WriteJsonAssetRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.write_json_asset_with_expected(
        &req.path,
        &req.json_text,
        &req.actor,
        &req.summary,
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_asset_rename(
    State(state): State<ServiceState>,
    Json(req): Json<RenameAssetRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.rename_asset_with_expected(
        &req.actor,
        &req.old_path,
        &req.new_path,
        req.expected_revision.as_deref(),
    ) {
        Ok(report) => {
            state.emit_revision(&ws, &report.revision_id);
            Json(report).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_binary_asset_write(
    State(state): State<ServiceState>,
    Json(req): Json<WriteBinaryAssetRequest>,
) -> Response {
    let bytes = match hex::decode(req.data_hex.trim()) {
        Ok(b) => b,
        Err(err) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_hex",
                format!("invalid binary asset hex payload: {err}"),
            );
        }
    };
    let mut ws = state.workspace.lock().await;
    match ws.write_binary_asset_with_expected(
        &req.path,
        &bytes,
        &req.actor,
        &req.summary,
        req.expected_revision.as_deref(),
    ) {
        Ok(revision_id) => {
            state.emit_revision(&ws, &revision_id);
            Json(ScriptWriteOutcome {
                revision_id,
                path: req.path,
            })
            .into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_prefab_create(
    State(state): State<ServiceState>,
    Json(req): Json<CreatePrefabRequest>,
) -> Response {
    let summary = req
        .summary
        .unwrap_or_else(|| format!("Created prefab '{}'", req.path));
    let mut ws = state.workspace.lock().await;
    match ws.create_prefab_from_entities_with_expected(
        &req.id,
        &req.name,
        &req.path,
        &req.entity_ids,
        req.scene.as_deref(),
        &req.actor,
        &summary,
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_prefab_instantiate(
    State(state): State<ServiceState>,
    Json(req): Json<InstantiatePrefabRequest>,
) -> Response {
    let summary = req.summary.unwrap_or_else(|| {
        format!(
            "Instantiated prefab '{}' as '{}'",
            req.prefab_path, req.instance_prefix
        )
    });
    let mut ws = state.workspace.lock().await;
    match ws.instantiate_prefab_into_scene_with_expected(
        &req.prefab_path,
        &req.instance_prefix,
        req.position,
        req.rotation,
        req.scale,
        req.overrides.as_ref(),
        req.scene.as_deref(),
        &req.actor,
        &summary,
        req.expected_revision.as_deref(),
    ) {
        Ok(outcome) => {
            state.emit_revision(&ws, &outcome.revision_id);
            Json(outcome).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_strings_set(
    State(state): State<ServiceState>,
    Json(req): Json<SetStringRequest>,
) -> Response {
    let summary = req
        .summary
        .unwrap_or_else(|| format!("Set string '{}' for locale '{}'", req.key, req.locale));
    let mut ws = state.workspace.lock().await;
    match ws.set_string_with_expected(
        &req.locale,
        &req.key,
        &req.value,
        &req.actor,
        &summary,
        req.expected_revision.as_deref(),
    ) {
        Ok(revision_id) => {
            state.emit_revision(&ws, &revision_id);
            Json(json!({
                "ok": true,
                "revisionId": revision_id,
                "locale": req.locale,
                "key": req.key,
                "value": req.value,
                "path": format!("strings/{}.strings.json", req.locale),
            }))
            .into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_asset_generate(
    State(state): State<ServiceState>,
    Json(req): Json<RunAssetGenRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.run_asset_gen_hook_with_expected(
        &req.request,
        req.provider_id.as_deref(),
        &req.actor,
        req.expected_revision.as_deref(),
    ) {
        Ok(res) => {
            if let Some(rev) = ws.head_revision().map(ToOwned::to_owned) {
                state.emit_revision(&ws, &rev);
            }
            Json(res).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn post_asset_import(
    State(state): State<ServiceState>,
    Json(req): Json<ImportAssetRequest>,
) -> Response {
    let opts = ImportAssetOptions {
        source_path: PathBuf::from(&req.source_path),
        out_path: req.out_path,
        backend: req.backend,
        scale: req.scale,
        ground_y: req.ground_y,
        center_xz: req.center_xz,
        register_asset_key: req.register_asset_key,
        scene_rel: req.scene,
        timeout_s: req.timeout_s,
    };
    let mut ws = state.workspace.lock().await;
    match ws.import_asset_with_expected(&opts, &req.actor, req.expected_revision.as_deref()) {
        Ok(res) => {
            state.emit_revision(&ws, &res.revision);
            if let Some(head_rev) = ws.head_revision().map(ToOwned::to_owned)
                && head_rev != res.revision
            {
                state.emit_revision(&ws, &head_rev);
            }
            Json(res).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

#[derive(Deserialize)]
struct LimitQuery {
    limit: Option<usize>,
}

async fn get_activity(State(state): State<ServiceState>, Query(q): Query<LimitQuery>) -> Response {
    let limit = q.limit.unwrap_or(DEFAULT_LIST_LIMIT);
    let mut ws = state.workspace.lock().await;
    let _ = ws.refresh_from_disk();
    match ws.activity(limit, None) {
        Ok(entries) => Json(json!({
            "entries": entries,
            "headRevision": ws.head_revision(),
        }))
        .into_response(),
        Err(err) => workspace_error_response(err),
    }
}

async fn get_revision(
    State(state): State<ServiceState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    let _ = ws.refresh_from_disk();
    match ws.read_revision(&id) {
        Ok(rec) => Json(rec).into_response(),
        Err(err) => workspace_error_response(err),
    }
}

async fn post_revert(
    State(state): State<ServiceState>,
    Json(req): Json<RevertRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.revert_with_options(
        &req.actor,
        &req.revision_id,
        req.expected_revision.as_deref(),
        req.force,
    ) {
        Ok(new_rev_id) => {
            let rec = ws.read_revision(&new_rev_id);
            state.emit_revision(&ws, &new_rev_id);
            match rec {
                Ok(r) => Json(json!({
                    "revisionId": r.revision_id,
                    "revertedRevision": req.revision_id,
                    "summary": r.summary,
                    "changedFiles": r.changed_files,
                }))
                .into_response(),
                Err(err) => workspace_error_response(err),
            }
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn get_notes(State(state): State<ServiceState>, Query(q): Query<LimitQuery>) -> Response {
    let limit = q.limit.unwrap_or(DEFAULT_LIST_LIMIT);
    let ws = state.workspace.lock().await;
    match ws.read_notes(limit) {
        Ok(entries) => Json(json!({ "entries": entries })).into_response(),
        Err(err) => workspace_error_response(err),
    }
}

async fn post_notes(
    State(state): State<ServiceState>,
    Json(req): Json<AppendNoteRequest>,
) -> Response {
    let mut ws = state.workspace.lock().await;
    match ws.append_note(&req.actor, &req.note) {
        Ok(entry) => {
            state.emit(&WorkspaceEvent::NoteAppended {
                entry: entry.clone(),
            });
            Json(entry).into_response()
        }
        Err(err) => workspace_error_response(err),
    }
}

async fn get_presence(State(state): State<ServiceState>) -> Json<Value> {
    let entries = {
        let mut presence = state.presence.lock().await;
        let pruned = prune_presence(&mut presence, unix_now());
        let snap = presence_snapshot(&presence);
        drop(presence);
        if pruned {
            state.emit(&WorkspaceEvent::PresenceUpdated {
                entries: snap.clone(),
            });
        }
        snap
    };
    Json(json!({ "entries": entries }))
}

async fn post_presence_heartbeat(
    State(state): State<ServiceState>,
    Json(req): Json<PresenceHeartbeatRequest>,
) -> Json<Value> {
    let now = unix_now();
    let entry = PresenceEntry {
        client_id: req.client_id,
        kind: req.kind,
        name: req.name,
        active_scene: req.active_scene,
        selected_entity: req.selected_entity,
        status: req.status,
        last_seen_unix_s: now,
    };
    let entries = {
        let mut presence = state.presence.lock().await;
        prune_presence(&mut presence, now);
        presence.insert(entry.client_id.clone(), entry.clone());
        presence_snapshot(&presence)
    };
    state.emit(&WorkspaceEvent::PresenceUpdated {
        entries: entries.clone(),
    });
    Json(json!({
        "ok": true,
        "entry": entry,
        "entries": entries,
    }))
}

async fn post_presence_leave(
    State(state): State<ServiceState>,
    Json(req): Json<PresenceLeaveRequest>,
) -> Json<Value> {
    let (removed, pruned, entries) = {
        let mut presence = state.presence.lock().await;
        let pruned = prune_presence(&mut presence, unix_now());
        let removed = presence.remove(&req.client_id).is_some();
        let snap = presence_snapshot(&presence);
        (removed, pruned, snap)
    };
    if removed || pruned {
        state.emit(&WorkspaceEvent::PresenceUpdated {
            entries: entries.clone(),
        });
    }
    Json(json!({
        "ok": true,
        "removed": removed,
        "entries": entries,
    }))
}

async fn post_shutdown(State(state): State<ServiceState>) -> Json<Value> {
    let _ = state.shutdown_tx.send(true);
    Json(json!({ "ok": true }))
}

async fn get_ws(ws: WebSocketUpgrade, State(state): State<ServiceState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: ServiceState) {
    let mut rx = state.events_tx.subscribe();
    let mut shutdown_rx = state.shutdown_tx.subscribe();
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
                if incoming.is_none()
                    || matches!(incoming, Some(Ok(Message::Close(_))) | Some(Err(_)))
                {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presence_prunes_entries_older_than_ttl() {
        let mut map = BTreeMap::new();
        map.insert(
            "stale".to_string(),
            PresenceEntry {
                client_id: "stale".to_string(),
                kind: PresenceKind::McpAgent,
                name: "Old Agent".to_string(),
                active_scene: None,
                selected_entity: None,
                status: "idle".to_string(),
                last_seen_unix_s: 100,
            },
        );
        map.insert(
            "fresh".to_string(),
            PresenceEntry {
                client_id: "fresh".to_string(),
                kind: PresenceKind::HumanEditor,
                name: "Editor".to_string(),
                active_scene: None,
                selected_entity: None,
                status: "editing".to_string(),
                last_seen_unix_s: 101,
            },
        );
        assert!(prune_presence(&mut map, 100 + PRESENCE_TTL_S + 1));
        assert!(!map.contains_key("stale"));
        assert!(map.contains_key("fresh"));
    }
}
