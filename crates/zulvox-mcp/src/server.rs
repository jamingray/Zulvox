use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use rmcp::ErrorData as McpError;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    ListResourcesResult, ListToolsResult, PaginatedRequestParams, ProgressNotificationParam,
    ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult, Resource,
    ResourceContents, ServerCapabilities, ServerConfig,
};
use rmcp::service::{Peer, RequestContext, RoleServer};
use serde_json::{Value, json};
use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore};
use zulvox_anim::load_skinned_gltf;
use zulvox_audio::{SAMPLE_RATE, SynthSpec, list_presets, preset_spec, synthesize_to_wav_file};
use zulvox_contract::{
    AssetGenKind, AssetGenProviderConfig, AssetGenRequest, DEFAULT_PROCGEN_PROVIDER_ID, EntityDoc,
    MCP_PROTOCOL_VERSION, SCHEMA_VERSION, SaveSlotDocument, SceneSpace, SettingsDocument,
    TerrainOp, UiDocument, component_meta, find_rule, list_shader_templates, parse_scene_json,
    render_for_ai_markdown, render_shader_wgsl_docs, search_explain, shader_template_source,
};
use zulvox_critic::{
    ValidationReport, resolve_ui_validation_config, validate_scene, validate_scene_ui_with_project,
    validate_wgsl_source,
};
use zulvox_export::{
    ExportConfig, ExportError, ExportProfile, ExportTarget, SigningConfig, ZPAK_FORMAT_VERSION,
    build_capability_manifest, execute_signing_plan, export_project, probe_signing_tools,
    resolve_player_binary, target_feature_parity, verify_export_target, verify_release_checksums,
};
use zulvox_playtest::{PlaytestConfig, measure_character_feel, run_playtest};
use zulvox_procgen::{
    MeshGenSpec, RoomGenSpec, TextureGenSpec, generate_mesh, generate_room, generate_texture,
};
use zulvox_script::{QuickJsScriptEngineFactory, ScriptConfig, render_api_dts, typecheck_project};
use zulvox_sim::{
    ContentLoadReport, DEFAULT_REGRESSION_THRESHOLD_PCT, ProfileSummary, ReplayFile, World,
    diff_profiles, verify_replay_world,
};
use zulvox_ui::{compile_tsx_ui, parse_hex_rgba, render_ui_dts};
use zulvox_vfx::list_presets as list_vfx_presets;
use zulvox_workspace::{
    ImportAssetOptions, ImportBackend, PresenceHeartbeatRequest, PresenceKind, Workspace,
    WorkspaceError, WorkspaceServiceClient, WriteOptions, probe_import_tools,
};

use crate::tools::{
    ToolSeparator, all_optional_toolsets, build_tool_list_with_separator, tools_for_toolsets,
    toolset_for_tool, validate_tool_args,
};
use crate::worker::{MAX_TOOL_QUEUE_DEPTH, ManagedWorker, PLAY_STEP_CHUNK_TICKS};

/// Tracks progress and cancellation state for an active chunked `play_step` / `step_many` call.
pub struct StepOperationState {
    pub operation_id: String,
    pub session_id: String,
    pub total_ticks: u64,
    pub completed_ticks: AtomicU64,
    pub cancelled: AtomicBool,
}

impl StepOperationState {
    pub fn progress(&self) -> (u64, u64, bool) {
        (
            self.completed_ticks.load(Ordering::Acquire),
            self.total_ticks,
            self.cancelled.load(Ordering::Acquire),
        )
    }
}

/// RAII guard holding one bounded slot from the MCP tool queue.
pub struct ToolQueueGuard {
    _permit: OwnedSemaphorePermit,
    pending: Arc<AtomicUsize>,
}

impl Drop for ToolQueueGuard {
    fn drop(&mut self) {
        self.pending.fetch_sub(1, Ordering::AcqRel);
    }
}

struct StepOpCleanup {
    active_steps: Arc<Mutex<BTreeMap<String, Arc<StepOperationState>>>>,
    op_id: String,
}

impl Drop for StepOpCleanup {
    fn drop(&mut self) {
        if let Ok(mut map) = self.active_steps.try_lock() {
            map.remove(&self.op_id);
        }
    }
}

struct McpCallMeta<'a> {
    cancelled: Arc<AtomicBool>,
    peer: &'a Peer<RoleServer>,
    progress_token: Option<rmcp::model::ProgressToken>,
}

struct ServerState {
    workspace: Option<Workspace>,
    service_client: Option<WorkspaceServiceClient>,
    service_client_id: Option<String>,
    workers: BTreeMap<String, Arc<ManagedWorker>>,
    active_worker: Option<String>,
    enabled_toolsets: HashSet<String>,
    tool_separator: ToolSeparator,
    actor: String,
}

#[derive(Clone)]
pub struct ZulvoxMcpServer {
    state: Arc<Mutex<ServerState>>,
    tool_queue_sem: Arc<Semaphore>,
    pending_tool_count: Arc<AtomicUsize>,
    active_steps: Arc<Mutex<BTreeMap<String, Arc<StepOperationState>>>>,
    next_op_seq: Arc<AtomicU64>,
}

impl Default for ZulvoxMcpServer {
    fn default() -> Self {
        Self::new()
    }
}

impl ZulvoxMcpServer {
    pub fn new() -> Self {
        Self::with_separator(ToolSeparator::Underscore)
    }

    pub fn with_separator(tool_separator: ToolSeparator) -> Self {
        let actor = std::env::var("ZULVOX_ACTOR").unwrap_or_else(|_| "mcp-agent".to_string());
        Self {
            state: Arc::new(Mutex::new(ServerState {
                workspace: None,
                service_client: None,
                service_client_id: None,
                workers: BTreeMap::new(),
                active_worker: None,
                enabled_toolsets: HashSet::new(),
                tool_separator,
                actor,
            })),
            tool_queue_sem: Arc::new(Semaphore::new(MAX_TOOL_QUEUE_DEPTH)),
            pending_tool_count: Arc::new(AtomicUsize::new(0)),
            active_steps: Arc::new(Mutex::new(BTreeMap::new())),
            next_op_seq: Arc::new(AtomicU64::new(1)),
        }
    }

    pub const fn max_tool_queue_depth() -> usize {
        MAX_TOOL_QUEUE_DEPTH
    }

    pub fn pending_tool_queue_depth(&self) -> usize {
        self.pending_tool_count.load(Ordering::Acquire)
    }

    pub fn try_acquire_tool_slot(&self) -> Result<ToolQueueGuard, Box<CallToolResponse>> {
        let permit = self
            .tool_queue_sem
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                Box::new(Self::err_json(
                    "queue_full",
                    format!("pending tool queue full (max depth {MAX_TOOL_QUEUE_DEPTH})"),
                ))
            })?;
        self.pending_tool_count.fetch_add(1, Ordering::AcqRel);
        Ok(ToolQueueGuard {
            _permit: permit,
            pending: Arc::clone(&self.pending_tool_count),
        })
    }

    pub async fn cancel_step_operation(&self, op_id: &str) -> bool {
        let steps = self.active_steps.lock().await;
        if let Some(op) = steps.get(op_id) {
            op.cancelled.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    pub async fn cancel_session_steps(&self, session_id: Option<&str>) -> usize {
        let steps = self.active_steps.lock().await;
        let mut count = 0usize;
        for op in steps.values() {
            if session_id.is_none_or(|sid| op.session_id == sid) {
                op.cancelled.store(true, Ordering::Release);
                count += 1;
            }
        }
        count
    }

    pub async fn step_operation_progress(&self, op_id: &str) -> Option<(u64, u64, bool)> {
        let steps = self.active_steps.lock().await;
        steps.get(op_id).map(|op| op.progress())
    }

    pub async fn worker_pending_queue_depth(&self, session_id: Option<&str>) -> Option<usize> {
        let st = self.state.lock().await;
        let sid = session_id.or(st.active_worker.as_deref())?;
        st.workers.get(sid).map(|w| w.pending_queue_depth())
    }

    pub async fn leave_service(&self) {
        let prev = {
            let mut st = self.state.lock().await;
            st.service_client.take().zip(st.service_client_id.take())
        };
        if let Some((client, client_id)) = prev {
            let _ = client.leave(&client_id).await;
        }
    }

    async fn connect_service_for_workspace(&self, root: &std::path::Path, active_scene: &str) {
        self.leave_service().await;
        let Some(client) = WorkspaceServiceClient::discover(root).await else {
            return;
        };
        let client_id = format!("mcp_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let req = PresenceHeartbeatRequest {
            client_id: client_id.clone(),
            kind: PresenceKind::McpAgent,
            name: "zulvox-mcp".to_string(),
            active_scene: Some(active_scene.to_string()),
            selected_entity: None,
            status: "connected".to_string(),
        };
        if client.heartbeat(&req).await.is_ok() {
            let mut st = self.state.lock().await;
            st.service_client = Some(client);
            st.service_client_id = Some(client_id);
        }
    }

    async fn ensure_service_client(
        &self,
    ) -> Option<(WorkspaceServiceClient, String, String, std::path::PathBuf)> {
        let (cached, root, active_scene) = {
            let st = self.state.lock().await;
            let ws = st.workspace.as_ref()?;
            (
                st.service_client.clone().zip(st.service_client_id.clone()),
                ws.root().to_path_buf(),
                ws.active_scene_path().to_string(),
            )
        };
        if let Some((client, client_id)) = cached {
            return Some((client, client_id, active_scene, root));
        }
        let client = WorkspaceServiceClient::discover(&root).await?;
        let client_id = format!("mcp_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let req = PresenceHeartbeatRequest {
            client_id: client_id.clone(),
            kind: PresenceKind::McpAgent,
            name: "zulvox-mcp".to_string(),
            active_scene: Some(active_scene.clone()),
            selected_entity: None,
            status: "connected".to_string(),
        };
        if client.heartbeat(&req).await.is_err() {
            return None;
        }
        let mut st = self.state.lock().await;
        st.service_client = Some(client.clone());
        st.service_client_id = Some(client_id.clone());
        Some((client, client_id, active_scene, root))
    }

    async fn clear_service_if_url(&self, http_url: &str) {
        let mut st = self.state.lock().await;
        if st
            .service_client
            .as_ref()
            .is_some_and(|c| c.http_url() == http_url)
        {
            st.service_client = None;
            st.service_client_id = None;
        }
    }

    async fn heartbeat_editing(
        &self,
        client: &WorkspaceServiceClient,
        client_id: &str,
        active_scene: &str,
        summary: &str,
    ) {
        let req = PresenceHeartbeatRequest {
            client_id: client_id.to_string(),
            kind: PresenceKind::McpAgent,
            name: "zulvox-mcp".to_string(),
            active_scene: Some(active_scene.to_string()),
            selected_entity: None,
            status: format!("editing: {summary}"),
        };
        if matches!(client.heartbeat(&req).await, Err(WorkspaceError::Http(_))) {
            self.clear_service_if_url(client.http_url()).await;
        }
    }

    async fn refresh_local_workspace(&self, root: &std::path::Path, prev_active_scene: &str) {
        if let Ok(mut ws) = Workspace::open(root) {
            if ws.active_scene_path() != prev_active_scene {
                let _ = ws.set_active_scene(prev_active_scene);
            }
            let mut st = self.state.lock().await;
            if st.workspace.as_ref().is_some_and(|w| w.root() == root) {
                st.workspace = Some(ws);
            }
        }
    }

    fn workspace_error_response(fallback_code: &str, err: WorkspaceError) -> CallToolResponse {
        match err {
            WorkspaceError::Conflict {
                expected,
                actual,
                detail,
            } => {
                let val = json!({
                    "error": {
                        "code": "conflict",
                        "message": detail,
                        "expectedRevision": expected,
                        "actualRevision": actual,
                    }
                });
                let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                CallToolResult::error(vec![ContentBlock::text(text)]).into()
            }
            WorkspaceError::ValidationRefused(rep) => Self::err_json(
                "validation_refused",
                serde_json::to_string(&rep).unwrap_or_default(),
            ),
            WorkspaceError::Service(msg) if msg.contains("validation_refused") => {
                Self::err_json("validation_refused", msg)
            }
            WorkspaceError::Service(msg) if msg.contains("asset_gen_disabled") => {
                Self::err_json("asset-gen-disabled", msg)
            }
            WorkspaceError::Service(msg) if msg.contains("asset_gen_provider_missing") => {
                Self::err_json("asset_gen_provider_missing", msg)
            }
            WorkspaceError::Service(msg) if msg.contains("import_tool_missing") => {
                Self::err_json("import_tool_missing", msg)
            }
            WorkspaceError::AssetGenDisabled(msg) => Self::err_json("asset-gen-disabled", msg),
            WorkspaceError::AssetGenProviderMissing(msg) => {
                Self::err_json("asset_gen_provider_missing", msg)
            }
            WorkspaceError::AssetGenFailed(msg) => Self::err_json("asset_gen_failed", msg),
            WorkspaceError::ImportToolMissing(msg) => Self::err_json("import_tool_missing", msg),
            WorkspaceError::ImportFailed(msg) => Self::err_json("import_failed", msg),
            other => Self::err_json(fallback_code, other.to_string()),
        }
    }

    fn service_error_response(fallback_code: &str, err: WorkspaceError) -> CallToolResponse {
        Self::workspace_error_response(fallback_code, err)
    }

    async fn write_binary_asset_tx(
        &self,
        rel_path: &str,
        bytes: &[u8],
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<String, Box<CallToolResponse>> {
        let actor = {
            let st = self.state.lock().await;
            if st.workspace.is_none() {
                return Err(Box::new(Self::err_json(
                    "no_project",
                    "Call project_open or project_create first.",
                )));
            }
            st.actor.clone()
        };
        if let Some((client, client_id, active_scene, root)) = self.ensure_service_client().await {
            match client
                .write_binary_asset(rel_path, bytes, &actor, summary, expected_revision)
                .await
            {
                Ok(outcome) => {
                    self.refresh_local_workspace(&root, &active_scene).await;
                    self.heartbeat_editing(&client, &client_id, &active_scene, summary)
                        .await;
                    return Ok(outcome.revision_id);
                }
                Err(WorkspaceError::Http(_)) => {
                    self.clear_service_if_url(client.http_url()).await;
                }
                Err(err) => {
                    return Err(Box::new(Self::workspace_error_response(
                        "asset_write_failed",
                        err,
                    )));
                }
            }
        }
        let mut st = self.state.lock().await;
        let Some(ref mut ws) = st.workspace else {
            return Err(Box::new(Self::err_json(
                "no_project",
                "Call project_open or project_create first.",
            )));
        };
        ws.write_binary_asset_with_expected(rel_path, bytes, &actor, summary, expected_revision)
            .map_err(|e| Box::new(Self::workspace_error_response("asset_write_failed", e)))
    }

    async fn write_ui_doc(
        &self,
        scene: Option<&str>,
        doc: UiDocument,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<zulvox_workspace::EditOutcome, Box<CallToolResponse>> {
        let (actor, original, root, manifest, rel) = {
            let mut st = self.state.lock().await;
            let actor = st.actor.clone();
            let Some(ref mut ws) = st.workspace else {
                return Err(Box::new(Self::err_json(
                    "no_project",
                    "Call project_open or project_create first.",
                )));
            };
            let _ = ws.refresh_from_disk();
            let rel = scene.unwrap_or(ws.active_scene_path()).to_string();
            let original = ws
                .read_scene(Some(&rel))
                .map_err(|e| Box::new(Self::err_json("ui_write_failed", e.to_string())))?;
            (
                actor,
                original,
                ws.root().to_path_buf(),
                ws.manifest().clone(),
                rel,
            )
        };

        let op = if original.ui.is_some() {
            "replace"
        } else {
            "add"
        };
        let ops = json!([{ "op": op, "path": "/ui", "value": doc }]);
        let patched = zulvox_contract::apply_scene_patch(&original, &ops)
            .map_err(|e| Box::new(Self::err_json("ui_write_failed", e.to_string())))?;
        let scene_report = validate_scene(&patched.scene, Some(&root), Some(&manifest));
        let ui_report = validate_scene_ui_with_project(
            &patched.scene,
            Some(&manifest),
            Some(&root),
            &BTreeMap::new(),
            None,
        );
        let mut findings = scene_report.findings;
        findings.extend(ui_report.findings);
        let report = ValidationReport::from_findings(findings);
        if !report.ok {
            return Err(Box::new(Self::err_json(
                "validation_refused",
                serde_json::to_string(&report).unwrap_or_default(),
            )));
        }

        if let Some((client, client_id, active_scene, ws_root)) = self.ensure_service_client().await
        {
            match client
                .patch_scene_with_expected(
                    Some(&rel),
                    &ops,
                    &actor,
                    summary,
                    expected_revision,
                    None,
                )
                .await
            {
                Ok(mut out) => {
                    out.validation = report;
                    self.refresh_local_workspace(&ws_root, &active_scene).await;
                    self.heartbeat_editing(&client, &client_id, &active_scene, summary)
                        .await;
                    return Ok(out);
                }
                Err(WorkspaceError::Http(_)) => {
                    self.clear_service_if_url(client.http_url()).await;
                }
                Err(err) => {
                    return Err(Box::new(Self::service_error_response(
                        "ui_write_failed",
                        err,
                    )));
                }
            }
        }

        let mut st = self.state.lock().await;
        let Some(ref mut ws) = st.workspace else {
            return Err(Box::new(Self::err_json(
                "no_project",
                "Call project_open or project_create first.",
            )));
        };
        ws.write_ui_with_expected(scene, doc, &actor, summary, expected_revision)
            .map_err(|e| Box::new(Self::workspace_error_response("ui_write_failed", e)))
    }

    fn ok_json(value: Value) -> CallToolResponse {
        let text = serde_json::to_string_pretty(&value).unwrap_or_else(|_| value.to_string());
        CallToolResult::success(vec![ContentBlock::text(text)]).into()
    }

    fn err_json(code: &str, message: impl Into<String>) -> CallToolResponse {
        let val = json!({ "error": { "code": code, "message": message.into() } });
        let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
        CallToolResult::error(vec![ContentBlock::text(text)]).into()
    }

    fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
        args.get(key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("missing required string argument '{key}'"))
    }

    fn arg_opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
        args.get(key).and_then(|v| v.as_str())
    }

    fn arg_vec3(args: &Value, key: &str) -> Result<[f32; 3], String> {
        let arr = args
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing required [x,y,z] array argument '{key}'"))?;
        if arr.len() != 3 {
            return Err(format!("argument '{key}' must have exactly 3 numbers"));
        }
        let x = arr[0]
            .as_f64()
            .ok_or_else(|| format!("argument '{key}[0]' must be a number"))? as f32;
        let y = arr[1]
            .as_f64()
            .ok_or_else(|| format!("argument '{key}[1]' must be a number"))? as f32;
        let z = arr[2]
            .as_f64()
            .ok_or_else(|| format!("argument '{key}[2]' must be a number"))? as f32;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(format!("argument '{key}' values must be finite"));
        }
        Ok([x, y, z])
    }

    fn resolve_project_rel_path(
        root: &std::path::Path,
        rel: &str,
    ) -> Result<std::path::PathBuf, String> {
        use std::path::Component as PathComp;
        let trimmed = rel.trim();
        if trimmed.is_empty() {
            return Err("path must not be empty".to_string());
        }
        if trimmed.contains('\0') {
            return Err(format!("path '{rel}' contains invalid NUL character"));
        }
        if trimmed.starts_with('/')
            || trimmed.starts_with('\\')
            || (trimmed.len() >= 2
                && trimmed.as_bytes()[0].is_ascii_alphabetic()
                && trimmed.as_bytes()[1] == b':')
        {
            return Err(format!("path '{rel}' must be project-relative"));
        }
        let p = std::path::Path::new(trimmed);
        if p.is_absolute() {
            return Err(format!("path '{rel}' must be project-relative"));
        }
        let mut has_normal = false;
        for c in p.components() {
            match c {
                PathComp::ParentDir | PathComp::RootDir | PathComp::Prefix(_) => {
                    return Err(format!(
                        "path '{rel}' must stay inside the project workspace"
                    ));
                }
                PathComp::Normal(_) => has_normal = true,
                PathComp::CurDir => {}
            }
        }
        if !has_normal {
            return Err(format!(
                "path '{rel}' must point to a file inside the workspace"
            ));
        }
        let joined = root.join(p);
        if let (Ok(canon_root), Ok(canon_target)) =
            (std::fs::canonicalize(root), std::fs::canonicalize(&joined))
            && !canon_target.starts_with(&canon_root)
        {
            return Err(format!("path '{rel}' escapes the project workspace"));
        }
        Ok(joined)
    }

    async fn resolve_revision_root_and_scene(
        &self,
        scene_rel: Option<&str>,
        revision_id: Option<&str>,
    ) -> Result<(PathBuf, PathBuf, String, zulvox_contract::ProjectManifest), (&'static str, String)>
    {
        let mut st = self.state.lock().await;
        let Some(ref mut ws) = st.workspace else {
            return Err((
                "no_project",
                "Call project_open or project_create first.".to_string(),
            ));
        };
        let _ = ws.refresh_from_disk();
        let target_rel = scene_rel
            .unwrap_or_else(|| ws.active_scene_path())
            .replace('\\', "/");
        let target_rev_id = revision_id
            .map(ToOwned::to_owned)
            .or_else(|| ws.head_revision().map(ToOwned::to_owned));

        if let Some(ref rev_id) = target_rev_id {
            let rec = ws
                .read_revision(rev_id)
                .map_err(|e| ("revision_missing", e.to_string()))?;
            if !rec.manifest_files.is_empty() {
                let mat_root = ws
                    .materialize_revision_root(Some(rev_id))
                    .map_err(|e| ("revision_materialize_failed", e.to_string()))?;
                let scene_path = Self::resolve_project_rel_path(&mat_root, &target_rel)
                    .map_err(|e| ("scene_missing", e))?;
                if !scene_path.is_file() {
                    return Err((
                        "scene_missing",
                        format!("scene '{target_rel}' not found in revision '{rev_id}'"),
                    ));
                }
                let manifest = fs::read_to_string(mat_root.join("zulvox.project.json"))
                    .ok()
                    .and_then(|raw| zulvox_contract::parse_manifest_json(&raw).ok())
                    .unwrap_or_else(|| ws.manifest().clone());
                return Ok((mat_root, scene_path, target_rel, manifest));
            }
            // Legacy pre-W1 revision (empty manifest_files): pair the workspace root with
            // either the legacy revision snapshot (when explicitly requested) or live scene.
            let effective_root = ws.root().to_path_buf();
            let scene_path = if revision_id.is_some() {
                let legacy_rel = Self::resolve_project_rel_path(
                    &effective_root
                        .join(".zulvox")
                        .join("revisions")
                        .join(rev_id)
                        .join("files"),
                    &target_rel,
                )
                .map_err(|e| ("scene_missing", e))?;
                if legacy_rel.is_file() {
                    legacy_rel
                } else {
                    Self::resolve_project_rel_path(&effective_root, &target_rel)
                        .map_err(|e| ("scene_missing", e))?
                }
            } else {
                Self::resolve_project_rel_path(&effective_root, &target_rel)
                    .map_err(|e| ("scene_missing", e))?
            };
            if !scene_path.is_file() {
                return Err(("scene_missing", format!("scene not found: {target_rel}")));
            }
            return Ok((
                effective_root,
                scene_path,
                target_rel,
                ws.manifest().clone(),
            ));
        }

        let effective_root = ws.root().to_path_buf();
        let scene_path = Self::resolve_project_rel_path(&effective_root, &target_rel)
            .map_err(|e| ("scene_missing", e))?;
        if !scene_path.is_file() {
            return Err(("scene_missing", format!("scene not found: {target_rel}")));
        }
        Ok((
            effective_root,
            scene_path,
            target_rel,
            ws.manifest().clone(),
        ))
    }

    pub async fn load_world_from_revision_with_report(
        &self,
        scene_rel: Option<&str>,
        revision_id: Option<&str>,
        seed: u64,
        attach_scripts: bool,
        tick_rate_override: Option<u32>,
    ) -> Result<(World, ContentLoadReport), (&'static str, String)> {
        let (effective_root, snap_path, target_rel, manifest) = self
            .resolve_revision_root_and_scene(scene_rel, revision_id)
            .await?;
        let raw =
            fs::read_to_string(&snap_path).map_err(|e| ("scene_read_failed", e.to_string()))?;
        let mut scene = parse_scene_json(&raw).map_err(|e| ("scene_invalid", e.to_string()))?;
        if let Some(tr) = tick_rate_override {
            scene.meta.tick_rate = Some(tr);
        }
        let mut world = World::from_scene(scene, Some(&manifest), seed);
        world.set_active_scene_path(target_rel);
        world.set_project_save_root(None, false);
        world.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
            ScriptConfig::default(),
        )));
        let report = world
            .load_project_content(&effective_root)
            .map_err(|e| ("content_load_failed", e))?;
        if attach_scripts && world.needs_scripts() {
            world
                .ensure_script_engine()
                .map_err(|e| ("script_init_failed", e))?;
        }
        Ok((world, report))
    }

    pub async fn load_world_from_revision(
        &self,
        scene_rel: Option<&str>,
        revision_id: Option<&str>,
        seed: u64,
        attach_scripts: bool,
    ) -> Result<World, (&'static str, String)> {
        self.load_world_from_revision_with_report(
            scene_rel,
            revision_id,
            seed,
            attach_scripts,
            None,
        )
        .await
        .map(|(w, _)| w)
    }

    fn srgb_to_linear(c: f32) -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    async fn run_ui_check(&self, args: &Value) -> CallToolResponse {
        let scene_rel = Self::arg_opt_str(args, "scene");
        let custom_vp = match (
            args.get("width").and_then(|v| v.as_u64()),
            args.get("height").and_then(|v| v.as_u64()),
        ) {
            (Some(w), Some(h)) => Some((w.max(1) as f32, h.max(1) as f32)),
            _ => None,
        };
        let mut bindings = BTreeMap::new();
        if let Some(obj) = args.get("bindings").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    bindings.insert(k.clone(), s.to_string());
                }
            }
        }
        let st = self.state.lock().await;
        let Some(ref ws) = st.workspace else {
            return Self::err_json("no_project", "Call project_open or project_create first.");
        };
        let (mut viewports, _) = resolve_ui_validation_config(Some(ws.manifest()));
        if let Some(custom) = custom_vp
            && !viewports
                .iter()
                .any(|&(vw, vh)| (vw - custom.0).abs() < 0.5 && (vh - custom.1).abs() < 0.5)
        {
            viewports.push(custom);
        }
        match ws.read_scene(scene_rel) {
            Ok(doc) => {
                let rep = validate_scene_ui_with_project(
                    &doc,
                    Some(ws.manifest()),
                    Some(ws.root()),
                    &bindings,
                    Some(&viewports),
                );
                Self::ok_json(serde_json::to_value(rep).expect("ui report serializes"))
            }
            Err(e) => Self::err_json("ui_check_failed", e.to_string()),
        }
    }

    fn supports_expected_revision(canonical_tool: &str) -> bool {
        matches!(
            canonical_tool,
            "scene_patch"
                | "entity_add"
                | "entity_delete"
                | "entity_set_component"
                | "entity_reparent"
                | "revert"
                | "script_write"
                | "ui_write"
                | "ui_compile_tsx"
                | "terrain_add_op"
                | "audio_synth"
                | "procgen_mesh"
                | "procgen_texture"
                | "procgen_room"
                | "prefab_create"
                | "prefab_instantiate"
                | "strings_set"
                | "assets_generate"
                | "assets_import"
        )
    }

    fn supports_revision_id_override(canonical_tool: &str) -> bool {
        matches!(
            canonical_tool,
            "replay_verify"
                | "play_start"
                | "critic_play"
                | "critic_feel"
                | "nav_path"
                | "nav_summary"
                | "terrain_sample"
        )
    }

    fn extract_optional_string_field(args: &Value, key: &str) -> Result<Option<String>, String> {
        match args.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(_) => Err(format!("argument '{key}' must be a string")),
        }
    }

    fn supports_play_ownership(canonical_tool: &str) -> bool {
        matches!(
            canonical_tool,
            "play_stop"
                | "play_step"
                | "step_many"
                | "play_input"
                | "play_query"
                | "play_wait_event"
                | "play_snapshot"
                | "play_restore"
                | "play_reload_module"
        )
    }

    fn extract_optional_u64_field(args: &Value, key: &str) -> Result<Option<u64>, String> {
        match args.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_u64()
                .map(Some)
                .ok_or_else(|| format!("argument '{key}' must be a non-negative integer")),
        }
    }

    async fn dispatch_tool(&self, name: &str, args: Value) -> Result<CallToolResponse, McpError> {
        self.dispatch_tool_with_context(name, args, None).await
    }

    async fn dispatch_tool_with_context(
        &self,
        name: &str,
        args: Value,
        mcp_meta: Option<McpCallMeta<'_>>,
    ) -> Result<CallToolResponse, McpError> {
        let _queue_guard = match self.try_acquire_tool_slot() {
            Ok(g) => g,
            Err(resp) => return Ok(*resp),
        };
        let canonical = name.replace('.', "_");
        let validation_name = if canonical == "step_many" {
            "play_step"
        } else {
            canonical.as_str()
        };
        let expected_revision = if Self::supports_expected_revision(&canonical) {
            match Self::extract_optional_string_field(&args, "expectedRevision") {
                Ok(v) => v,
                Err(err) => return Ok(Self::err_json("invalid_args", err)),
            }
        } else {
            None
        };
        let revision_id_override = if Self::supports_revision_id_override(&canonical) {
            match Self::extract_optional_string_field(&args, "revisionId") {
                Ok(v) => v,
                Err(err) => return Ok(Self::err_json("invalid_args", err)),
            }
        } else {
            None
        };
        let expected_entity_id = if canonical == "scene_patch" {
            match Self::extract_optional_string_field(&args, "expectedEntityId") {
                Ok(v) => v,
                Err(err) => return Ok(Self::err_json("invalid_args", err)),
            }
        } else {
            None
        };
        let expected_session_id = if Self::supports_play_ownership(&canonical) {
            match Self::extract_optional_string_field(&args, "expectedSessionId") {
                Ok(Some(v)) => Some(v),
                Ok(None) => match Self::extract_optional_string_field(&args, "expected_session_id")
                {
                    Ok(v) => v,
                    Err(err) => return Ok(Self::err_json("invalid_args", err)),
                },
                Err(err) => return Ok(Self::err_json("invalid_args", err)),
            }
        } else {
            None
        };
        let expected_tick = if Self::supports_play_ownership(&canonical) {
            match Self::extract_optional_u64_field(&args, "expectedTick") {
                Ok(Some(v)) => Some(v),
                Ok(None) => match Self::extract_optional_u64_field(&args, "expected_tick") {
                    Ok(v) => v,
                    Err(err) => return Ok(Self::err_json("invalid_args", err)),
                },
                Err(err) => return Ok(Self::err_json("invalid_args", err)),
            }
        } else {
            None
        };
        let chunk_size_opt = if matches!(canonical.as_str(), "play_step" | "step_many") {
            match Self::extract_optional_u64_field(&args, "chunkSize") {
                Ok(v) => v.map(|c| c.clamp(1, 1000)),
                Err(err) => return Ok(Self::err_json("invalid_args", err)),
            }
        } else {
            None
        };
        let operation_id_opt = if matches!(canonical.as_str(), "play_step" | "step_many") {
            match Self::extract_optional_string_field(&args, "operationId") {
                Ok(v) => v,
                Err(err) => return Ok(Self::err_json("invalid_args", err)),
            }
        } else {
            None
        };
        let schema_args = if args.as_object().is_some_and(|m| {
            (Self::supports_expected_revision(&canonical) && m.contains_key("expectedRevision"))
                || (Self::supports_revision_id_override(&canonical) && m.contains_key("revisionId"))
                || (canonical == "scene_patch" && m.contains_key("expectedEntityId"))
                || (Self::supports_play_ownership(&canonical)
                    && (m.contains_key("expectedSessionId")
                        || m.contains_key("expected_session_id")
                        || m.contains_key("expectedTick")
                        || m.contains_key("expected_tick")))
                || (matches!(canonical.as_str(), "play_step" | "step_many")
                    && (m.contains_key("chunkSize") || m.contains_key("operationId")))
        }) {
            let mut filtered = args.clone();
            if let Some(obj) = filtered.as_object_mut() {
                if Self::supports_expected_revision(&canonical) {
                    obj.remove("expectedRevision");
                }
                if Self::supports_revision_id_override(&canonical) {
                    obj.remove("revisionId");
                }
                if canonical == "scene_patch" {
                    obj.remove("expectedEntityId");
                }
                if Self::supports_play_ownership(&canonical) {
                    obj.remove("expectedSessionId");
                    obj.remove("expected_session_id");
                    obj.remove("expectedTick");
                    obj.remove("expected_tick");
                }
                if matches!(canonical.as_str(), "play_step" | "step_many") {
                    obj.remove("chunkSize");
                    obj.remove("operationId");
                }
            }
            filtered
        } else {
            args.clone()
        };
        if let Err(err) = validate_tool_args(validation_name, &schema_args) {
            return Ok(Self::err_json("invalid_args", err));
        }
        // Auto-enable toolset when calling one of its tools directly.
        if let Some(ts) = toolset_for_tool(validation_name) {
            let mut st = self.state.lock().await;
            st.enabled_toolsets.insert(ts.to_string());
        }

        match canonical.as_str() {
            "project_create" => {
                let dir = match Self::arg_str(&args, "dir") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let template = match Self::arg_str(&args, "template") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let proj_name = Self::arg_opt_str(&args, "name");
                match Workspace::create(dir, template, proj_name) {
                    Ok(ws) => {
                        let root = ws.root().to_path_buf();
                        let active_scene = ws.active_scene_path().to_string();
                        let out = json!({
                            "ok": true,
                            "dir": root.display().to_string(),
                            "name": ws.manifest().name,
                            "kind": ws.manifest().kind,
                            "activeScene": active_scene,
                            "revisionId": ws.head_revision(),
                        });
                        {
                            let mut st = self.state.lock().await;
                            st.workspace = Some(ws);
                        }
                        self.connect_service_for_workspace(&root, &active_scene)
                            .await;
                        Ok(Self::ok_json(out))
                    }
                    Err(e) => Ok(Self::err_json("project_create_failed", e.to_string())),
                }
            }
            "project_open" => {
                let dir = match Self::arg_str(&args, "dir") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                match Workspace::open(dir) {
                    Ok(ws) => {
                        let root = ws.root().to_path_buf();
                        let active_scene = ws.active_scene_path().to_string();
                        let out = json!({
                            "ok": true,
                            "dir": root.display().to_string(),
                            "name": ws.manifest().name,
                            "kind": ws.manifest().kind,
                            "activeScene": active_scene,
                            "revisionId": ws.head_revision(),
                        });
                        {
                            let mut st = self.state.lock().await;
                            st.workspace = Some(ws);
                        }
                        self.connect_service_for_workspace(&root, &active_scene)
                            .await;
                        Ok(Self::ok_json(out))
                    }
                    Err(e) => Ok(Self::err_json("project_open_failed", e.to_string())),
                }
            }
            "scene_list" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.list_scenes() {
                    Ok(scenes) => Ok(Self::ok_json(json!({
                        "activeScene": ws.active_scene_path(),
                        "scenes": scenes,
                    }))),
                    Err(e) => Ok(Self::err_json("scene_list_failed", e.to_string())),
                }
            }
            "scene_open" => {
                let scene = match Self::arg_str(&args, "scene") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.set_active_scene(scene) {
                    Ok(doc) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "activeScene": ws.active_scene_path(),
                        "entityCount": doc.entities.len(),
                        "space": doc.meta.space,
                    }))),
                    Err(e) => Ok(Self::err_json("scene_open_failed", e.to_string())),
                }
            }
            "scene_read" => {
                let scene = Self::arg_opt_str(&args, "scene");
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.read_scene(scene) {
                    Ok(doc) => Ok(Self::ok_json(
                        serde_json::to_value(doc).expect("scene serializes"),
                    )),
                    Err(e) => Ok(Self::err_json("scene_read_failed", e.to_string())),
                }
            }
            "scene_patch" => {
                let ops = match args.get("ops") {
                    Some(v) => v.clone(),
                    None => return Ok(Self::err_json("invalid_args", "missing 'ops' array")),
                };
                let summary = match Self::arg_str(&args, "summary") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let scene = Self::arg_opt_str(&args, "scene");
                let actor = self.state.lock().await.actor.clone();
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .patch_scene_with_expected(
                            scene,
                            &ops,
                            &actor,
                            summary,
                            expected_revision.as_deref(),
                            expected_entity_id.as_deref(),
                        )
                        .await
                    {
                        Ok(out) => {
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, summary)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out).expect("outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("scene_patch_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let write_opts = WriteOptions {
                    expected_revision,
                    expected_entity_id,
                };
                match ws.apply_scene_patch_with_options(
                    &actor,
                    scene,
                    &ops,
                    summary,
                    false,
                    &write_opts,
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("scene_patch_failed", e)),
                }
            }
            "entity_add" => {
                let ent_val = match args.get("entity") {
                    Some(v) => v.clone(),
                    None => return Ok(Self::err_json("invalid_args", "missing 'entity' object")),
                };
                let entity: EntityDoc = match serde_json::from_value(ent_val) {
                    Ok(e) => e,
                    Err(e) => return Ok(Self::err_json("schema_shape", e.to_string())),
                };
                let summary = Self::arg_opt_str(&args, "summary");
                let scene = Self::arg_opt_str(&args, "scene");
                let actor = self.state.lock().await.actor.clone();
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .entity_add_with_expected(
                            scene,
                            &entity,
                            &actor,
                            summary,
                            expected_revision.as_deref(),
                        )
                        .await
                    {
                        Ok(out) => {
                            let label = summary
                                .map(ToOwned::to_owned)
                                .unwrap_or_else(|| format!("Added entity '{}'", entity.id));
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &label)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out).expect("outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("entity_add_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.entity_add_with_expected(
                    &actor,
                    scene,
                    entity,
                    summary,
                    expected_revision.as_deref(),
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("entity_add_failed", e)),
                }
            }
            "entity_delete" => {
                let id = match Self::arg_str(&args, "id") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let summary = Self::arg_opt_str(&args, "summary");
                let scene = Self::arg_opt_str(&args, "scene");
                let actor = self.state.lock().await.actor.clone();
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .entity_delete_with_expected(
                            scene,
                            id,
                            &actor,
                            summary,
                            expected_revision.as_deref(),
                        )
                        .await
                    {
                        Ok(out) => {
                            let label = summary
                                .map(ToOwned::to_owned)
                                .unwrap_or_else(|| format!("Deleted entity '{id}'"));
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &label)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out).expect("outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("entity_delete_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.entity_delete_with_expected(
                    &actor,
                    scene,
                    id,
                    summary,
                    expected_revision.as_deref(),
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("entity_delete_failed", e)),
                }
            }
            "entity_set_component" => {
                let id = match Self::arg_str(&args, "id") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let component = match Self::arg_str(&args, "component") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let value = match args.get("value") {
                    Some(v) => v.clone(),
                    None => return Ok(Self::err_json("invalid_args", "missing 'value' object")),
                };
                let summary = Self::arg_opt_str(&args, "summary");
                let scene = Self::arg_opt_str(&args, "scene");
                let actor = self.state.lock().await.actor.clone();
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .entity_set_component_with_expected(
                            scene,
                            id,
                            component,
                            value.clone(),
                            &actor,
                            summary,
                            expected_revision.as_deref(),
                        )
                        .await
                    {
                        Ok(out) => {
                            let label = summary.map(ToOwned::to_owned).unwrap_or_else(|| {
                                format!("Set component '{component}' on '{id}'")
                            });
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &label)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out).expect("outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("set_component_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.entity_set_component_with_expected(
                    &actor,
                    scene,
                    id,
                    component,
                    value,
                    summary,
                    expected_revision.as_deref(),
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("set_component_failed", e)),
                }
            }
            "entity_reparent" => {
                let id = match Self::arg_str(&args, "id") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let parent = args.get("parent").and_then(|v| v.as_str());
                let summary = Self::arg_opt_str(&args, "summary");
                let scene = Self::arg_opt_str(&args, "scene");
                let (actor, reparent_ops) = {
                    let st = self.state.lock().await;
                    let Some(ref ws) = st.workspace else {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    };
                    let ops = ws.read_scene(scene).ok().and_then(|doc| {
                        let idx = doc.entities.iter().position(|e| e.id == id)?;
                        let val = parent.map_or(Value::Null, |p| Value::String(p.to_string()));
                        Some(json!([{
                            "op": "add",
                            "path": format!("/entities/{idx}/parent"),
                            "value": val,
                        }]))
                    });
                    (st.actor.clone(), ops)
                };
                if let Some(ops) = reparent_ops
                    && let Some((client, client_id, active_scene, root)) =
                        self.ensure_service_client().await
                {
                    let label = summary
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| format!("Reparented entity '{id}'"));
                    match client
                        .patch_scene_with_expected(
                            scene,
                            &ops,
                            &actor,
                            &label,
                            expected_revision.as_deref(),
                            Some(id),
                        )
                        .await
                    {
                        Ok(out) => {
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &label)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out).expect("outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("reparent_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.entity_reparent_with_expected(
                    &actor,
                    scene,
                    id,
                    parent,
                    summary,
                    expected_revision.as_deref(),
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("reparent_failed", e)),
                }
            }
            "critic_check" => {
                let scene = Self::arg_opt_str(&args, "scene");
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.read_scene(scene) {
                    Ok(doc) => {
                        let rep = validate_scene(&doc, Some(ws.root()), Some(ws.manifest()));
                        Ok(Self::ok_json(
                            serde_json::to_value(rep).expect("report serializes"),
                        ))
                    }
                    Err(e) => Ok(Self::err_json("critic_check_failed", e.to_string())),
                }
            }
            "critic_selftest" => {
                let scenario = Self::arg_opt_str(&args, "scenario").unwrap_or("smoke");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let scene = Self::arg_opt_str(&args, "scene");
                let project_dir = {
                    let st = self.state.lock().await;
                    let Some(ref ws) = st.workspace else {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    };
                    ws.root().to_path_buf()
                };
                if let Some(sc) = scene
                    && let Err(e) = Self::resolve_project_rel_path(&project_dir, sc)
                {
                    return Ok(Self::err_json("invalid_args", e));
                }
                let bin = match ManagedWorker::resolve_zulvox_bin() {
                    Ok(b) => b,
                    Err(e) => return Ok(Self::err_json("worker_missing", e)),
                };
                let mut cmd = Command::new(bin);
                cmd.arg("run")
                    .arg(&project_dir)
                    .arg("--headless")
                    .arg("--seed")
                    .arg(seed.to_string())
                    .arg("--self-test")
                    .arg(scenario);
                if let Some(sc) = scene {
                    cmd.arg("--scene").arg(sc);
                }
                let out = cmd.output();
                match out {
                    Ok(res) => {
                        let stdout = String::from_utf8_lossy(&res.stdout);
                        if let Some(line) = stdout
                            .lines()
                            .find_map(|l| l.strip_prefix("zulvox-self-test "))
                        {
                            let val: Value = serde_json::from_str(line)
                                .unwrap_or_else(|_| json!({ "raw": line }));
                            Ok(Self::ok_json(val))
                        } else {
                            let stderr = String::from_utf8_lossy(&res.stderr);
                            Ok(Self::err_json(
                                "selftest_failed",
                                format!("{stdout} {stderr}"),
                            ))
                        }
                    }
                    Err(e) => Ok(Self::err_json("selftest_exec_failed", e.to_string())),
                }
            }
            "activity" => {
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
                let actor = Self::arg_opt_str(&args, "actor");
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.activity(limit, actor) {
                    Ok(entries) => Ok(Self::ok_json(json!({ "entries": entries }))),
                    Err(e) => Ok(Self::err_json("activity_failed", e.to_string())),
                }
            }
            "revert" => {
                let rev_id = match Self::arg_str(&args, "revisionId") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let actor = self.state.lock().await.actor.clone();
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .revert_with_expected(rev_id, &actor, expected_revision.as_deref(), false)
                        .await
                    {
                        Ok(res) => {
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(
                                &client,
                                &client_id,
                                &active_scene,
                                &format!("reverted {rev_id}"),
                            )
                            .await;
                            return Ok(Self::ok_json(json!({
                                "ok": true,
                                "revertedRevision": rev_id,
                                "newRevisionId": res.revision_id,
                            })));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("revert_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.revert_with_options(&actor, rev_id, expected_revision.as_deref(), false) {
                    Ok(new_rev) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "revertedRevision": rev_id,
                        "newRevisionId": new_rev,
                    }))),
                    Err(e) => Ok(Self::workspace_error_response("revert_failed", e)),
                }
            }
            "notes_read" => {
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.read_notes(limit) {
                    Ok(notes) => Ok(Self::ok_json(json!({ "notes": notes }))),
                    Err(e) => Ok(Self::err_json("notes_read_failed", e.to_string())),
                }
            }
            "notes_append" => {
                let note = match Self::arg_str(&args, "note") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let actor = self.state.lock().await.actor.clone();
                if let Some((client, _, _, _)) = self.ensure_service_client().await {
                    match client.append_note(&actor, note).await {
                        Ok(entry) => {
                            return Ok(Self::ok_json(
                                serde_json::to_value(entry).expect("note serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("notes_append_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.append_note(&actor, note) {
                    Ok(entry) => Ok(Self::ok_json(
                        serde_json::to_value(entry).expect("note serializes"),
                    )),
                    Err(e) => Ok(Self::err_json("notes_append_failed", e.to_string())),
                }
            }
            "play_start" => {
                let scene = Self::arg_opt_str(&args, "scene");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let (project_root, target_path, _, _) = match self
                    .resolve_revision_root_and_scene(scene, revision_id_override.as_deref())
                    .await
                {
                    Ok(res) => res,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let offscreen = args
                    .get("offscreen")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let session_id = format!("ses_{}", uuid::Uuid::new_v4().simple());
                match ManagedWorker::spawn(
                    &target_path,
                    Some(&project_root),
                    session_id.clone(),
                    seed,
                    offscreen,
                ) {
                    Ok(worker) => {
                        let out = json!({
                            "ok": true,
                            "sessionId": session_id,
                            "apiVersion": worker.handshake.api_version,
                            "pid": worker.handshake.pid,
                            "httpUrl": worker.handshake.http_url,
                        });
                        let mut st = self.state.lock().await;
                        st.active_worker = Some(session_id.clone());
                        st.workers.insert(session_id, Arc::new(worker));
                        Ok(Self::ok_json(out))
                    }
                    Err(e) => Ok(Self::err_json("play_start_failed", e)),
                }
            }
            "play_stop" => {
                let req_sid = Self::arg_opt_str(&args, "sessionId").map(ToOwned::to_owned);
                let worker = {
                    let mut st = self.state.lock().await;
                    let sid = req_sid.or_else(|| st.active_worker.clone());
                    let Some(sid) = sid else {
                        return Ok(Self::err_json("no_session", "No active play session."));
                    };
                    if let Some(ref exp_sid) = expected_session_id
                        && exp_sid != &sid
                    {
                        return Ok(Self::err_json(
                            "session_mismatch",
                            format!("expected session '{exp_sid}', resolved session is '{sid}'"),
                        ));
                    }
                    if st.active_worker.as_deref() == Some(sid.as_str()) {
                        st.active_worker = None;
                    }
                    st.workers.remove(&sid)
                };
                if let Some(w) = worker {
                    if let Err((code, msg)) = w
                        .check_ownership(expected_session_id.as_deref(), expected_tick)
                        .await
                    {
                        let mut st = self.state.lock().await;
                        st.active_worker = Some(w.session_id.clone());
                        st.workers.insert(w.session_id.clone(), w);
                        return Ok(Self::err_json(code, msg));
                    }
                    let sid = w.session_id.clone();
                    let _ = self.cancel_session_steps(Some(&sid)).await;
                    w.stop().await;
                    Ok(Self::ok_json(json!({ "ok": true, "stopped": sid })))
                } else {
                    Ok(Self::err_json("session_not_found", "Session ID not found."))
                }
            }
            "play_step" | "step_many" => {
                let ticks = match args.get("ticks").and_then(|v| v.as_u64()) {
                    Some(t) => t,
                    None => return Ok(Self::err_json("invalid_args", "missing 'ticks' integer")),
                };
                let worker = match self
                    .resolve_checked_worker(
                        Self::arg_opt_str(&args, "sessionId"),
                        expected_session_id.as_deref(),
                        expected_tick,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err(resp) => return Ok(*resp),
                };
                let inputs = args.get("inputs").cloned().unwrap_or_else(|| json!([]));
                let return_entities = args
                    .get("returnEntities")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let chunk_ticks = chunk_size_opt.unwrap_or(PLAY_STEP_CHUNK_TICKS).max(1);
                let op_id = operation_id_opt.unwrap_or_else(|| {
                    let seq = self.next_op_seq.fetch_add(1, Ordering::Relaxed);
                    format!("step_{seq}")
                });
                let op_state = Arc::new(StepOperationState {
                    operation_id: op_id.clone(),
                    session_id: worker.session_id.clone(),
                    total_ticks: ticks,
                    completed_ticks: AtomicU64::new(0),
                    cancelled: AtomicBool::new(false),
                });
                {
                    let mut active = self.active_steps.lock().await;
                    active.insert(op_id.clone(), Arc::clone(&op_state));
                }
                let _cleanup = StepOpCleanup {
                    active_steps: Arc::clone(&self.active_steps),
                    op_id: op_id.clone(),
                };

                let mut completed = 0u64;
                let mut chunks_executed = 0u64;
                let mut all_events: Vec<Value> = Vec::new();
                let mut last_resp: Option<Value> = None;
                let mut was_cancelled = false;

                while completed < ticks {
                    let cancelled_now = op_state.cancelled.load(Ordering::Acquire)
                        || mcp_meta
                            .as_ref()
                            .is_some_and(|m| m.cancelled.load(Ordering::Acquire));
                    if cancelled_now {
                        op_state.cancelled.store(true, Ordering::Release);
                        was_cancelled = true;
                        break;
                    }
                    let remaining = ticks - completed;
                    let step_n = chunk_ticks.min(remaining);
                    let is_first = chunks_executed == 0;
                    let is_last = completed + step_n >= ticks;
                    let body = json!({
                        "ticks": step_n,
                        "inputs": if is_first { inputs.clone() } else { json!([]) },
                        "returnEntities": return_entities && is_last,
                    });
                    let chunk_val = match worker.request("POST", "/step", Some(body)).await {
                        Ok(v) => v,
                        Err(e) => {
                            let code = if e.starts_with("queue_full:") {
                                "queue_full"
                            } else {
                                "worker_error"
                            };
                            return Ok(Self::err_json(code, e));
                        }
                    };
                    completed += step_n;
                    chunks_executed += 1;
                    op_state.completed_ticks.store(completed, Ordering::Release);
                    if let Some(evs) = chunk_val.get("events").and_then(|e| e.as_array()) {
                        all_events.extend(evs.iter().cloned());
                    }
                    last_resp = Some(chunk_val);

                    if let Some(ref meta) = mcp_meta
                        && let Some(ref token) = meta.progress_token
                        && let Ok(param) =
                            serde_json::from_value::<ProgressNotificationParam>(json!({
                                "progressToken": token,
                                "progress": completed as f64,
                                "total": ticks as f64,
                                "message": format!(
                                    "stepped {completed}/{ticks} ticks (chunk {chunks_executed})"
                                ),
                            }))
                    {
                        let _ = meta.peer.notify_progress(param).await;
                    }
                }

                let mut out = last_resp.unwrap_or_else(|| json!({}));
                if let Some(obj) = out.as_object_mut() {
                    obj.insert("events".to_string(), Value::Array(all_events));
                    obj.insert("operationId".to_string(), Value::String(op_id));
                    obj.insert(
                        "sessionId".to_string(),
                        Value::String(worker.session_id.clone()),
                    );
                    obj.insert("chunksExecuted".to_string(), json!(chunks_executed));
                    obj.insert("cancelled".to_string(), json!(was_cancelled));
                    obj.insert(
                        "progress".to_string(),
                        json!({
                            "completedTicks": completed,
                            "totalTicks": ticks,
                            "cancelled": was_cancelled,
                        }),
                    );
                }
                Ok(Self::ok_json(out))
            }
            "play_input" => {
                let worker = match self
                    .resolve_checked_worker(
                        Self::arg_opt_str(&args, "sessionId"),
                        expected_session_id.as_deref(),
                        expected_tick,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err(resp) => return Ok(*resp),
                };
                let mut body = serde_json::Map::new();
                for k in ["action", "pressed", "axis", "frames"] {
                    if let Some(v) = args.get(k) {
                        body.insert(k.to_string(), v.clone());
                    }
                }
                match worker
                    .request("POST", "/input", Some(Value::Object(body)))
                    .await
                {
                    Ok(v) => Ok(Self::ok_json(v)),
                    Err(e) => Ok(Self::worker_err_response(e)),
                }
            }
            "play_query" => {
                let worker = match self
                    .resolve_checked_worker(
                        Self::arg_opt_str(&args, "sessionId"),
                        expected_session_id.as_deref(),
                        expected_tick,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err(resp) => return Ok(*resp),
                };
                let method = Self::arg_opt_str(&args, "method").unwrap_or("GET");
                let path = match Self::arg_str(&args, "path") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let body = args.get("body").cloned();
                match worker.request(method, path, body).await {
                    Ok(v) => Ok(Self::ok_json(v)),
                    Err(e) => Ok(Self::worker_err_response(e)),
                }
            }
            "play_wait_event" => {
                let ev_name = match Self::arg_str(&args, "name") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let max_ticks = args.get("maxTicks").and_then(|v| v.as_u64()).unwrap_or(600);
                let worker = match self
                    .resolve_checked_worker(
                        Self::arg_opt_str(&args, "sessionId"),
                        expected_session_id.as_deref(),
                        expected_tick,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err(resp) => return Ok(*resp),
                };
                let mut elapsed = 0u64;
                let chunk = 10u64;
                while elapsed < max_ticks {
                    if mcp_meta
                        .as_ref()
                        .is_some_and(|m| m.cancelled.load(Ordering::Acquire))
                    {
                        return Ok(Self::ok_json(json!({
                            "found": false,
                            "cancelled": true,
                            "ticksWaited": elapsed,
                            "eventName": ev_name,
                        })));
                    }
                    let step_n = chunk.min(max_ticks - elapsed);
                    let resp = worker
                        .request("POST", "/step", Some(json!({ "ticks": step_n })))
                        .await;
                    let val = match resp {
                        Ok(v) => v,
                        Err(e) => return Ok(Self::err_json("wait_event_failed", e)),
                    };
                    elapsed += step_n;
                    if let Some(evs) = val.get("events").and_then(|e| e.as_array())
                        && let Some(hit) = evs.iter().find(|e| {
                            e.get("name").and_then(|n| n.as_str()) == Some(ev_name.as_str())
                        })
                    {
                        return Ok(Self::ok_json(json!({
                            "found": true,
                            "ticksWaited": elapsed,
                            "event": hit,
                        })));
                    }
                }
                Ok(Self::ok_json(json!({
                    "found": false,
                    "ticksWaited": elapsed,
                    "eventName": ev_name,
                })))
            }
            "play_snapshot" => {
                let worker = match self
                    .resolve_checked_worker(
                        Self::arg_opt_str(&args, "sessionId"),
                        expected_session_id.as_deref(),
                        expected_tick,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err(resp) => return Ok(*resp),
                };
                match worker.request("GET", "/snapshot", None).await {
                    Ok(v) => Ok(Self::ok_json(v)),
                    Err(e) => Ok(Self::worker_err_response(e)),
                }
            }
            "play_restore" => {
                let snap = match args.get("snapshot") {
                    Some(v) => v.clone(),
                    None => return Ok(Self::err_json("invalid_args", "missing 'snapshot' object")),
                };
                let worker = match self
                    .resolve_checked_worker(
                        Self::arg_opt_str(&args, "sessionId"),
                        expected_session_id.as_deref(),
                        expected_tick,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err(resp) => return Ok(*resp),
                };
                match worker.request("POST", "/snapshot", Some(snap)).await {
                    Ok(v) => Ok(Self::ok_json(v)),
                    Err(e) => Ok(Self::worker_err_response(e)),
                }
            }
            "play_reload_module" => {
                let module = match Self::arg_str(&args, "module") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let worker = match self
                    .resolve_checked_worker(
                        Self::arg_opt_str(&args, "sessionId"),
                        expected_session_id.as_deref(),
                        expected_tick,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err(resp) => return Ok(*resp),
                };
                let mut body = json!({ "module": module });
                if let Some(src) = Self::arg_opt_str(&args, "source") {
                    body["source"] = Value::String(src.to_string());
                }
                match worker
                    .request("POST", "/live/reload/module", Some(body))
                    .await
                {
                    Ok(v) => Ok(Self::ok_json(v)),
                    Err(e) => Ok(Self::worker_err_response(e)),
                }
            }
            "script_read" => {
                let path = match Self::arg_str(&args, "path") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.read_script(path) {
                    Ok(content) => Ok(Self::ok_json(json!({ "path": path, "content": content }))),
                    Err(e) => Ok(Self::err_json("script_read_failed", e.to_string())),
                }
            }
            "script_write" => {
                let path = match Self::arg_str(&args, "path") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let content = match Self::arg_str(&args, "content") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let summary = Self::arg_opt_str(&args, "summary");
                let actor = {
                    let st = self.state.lock().await;
                    if st.workspace.is_none() {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    }
                    st.actor.clone()
                };
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .write_script(&actor, path, content, summary, expected_revision.as_deref())
                        .await
                    {
                        Ok(outcome) => {
                            let label = summary
                                .map(ToOwned::to_owned)
                                .unwrap_or_else(|| format!("Wrote script '{path}'"));
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &label)
                                .await;
                            let tc = typecheck_project(&root, false);
                            return Ok(Self::ok_json(json!({
                                "ok": tc.ok,
                                "revisionId": outcome.revision_id,
                                "path": outcome.path,
                                "typecheck": tc,
                            })));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("script_write_failed", err));
                        }
                    }
                }
                let (write_res, root) = {
                    let mut st = self.state.lock().await;
                    let Some(ref mut ws) = st.workspace else {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    };
                    (
                        ws.write_script_with_expected(
                            &actor,
                            path,
                            content,
                            summary,
                            expected_revision.as_deref(),
                        ),
                        ws.root().to_path_buf(),
                    )
                };
                match write_res {
                    Ok(outcome) => {
                        let tc = typecheck_project(&root, false);
                        Ok(Self::ok_json(json!({
                            "ok": tc.ok,
                            "revisionId": outcome.revision_id,
                            "path": outcome.path,
                            "typecheck": tc,
                        })))
                    }
                    Err(e) => Ok(Self::workspace_error_response("script_write_failed", e)),
                }
            }
            "script_check" => {
                let require_tsc = args
                    .get("requireTsc")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let root = {
                    let st = self.state.lock().await;
                    let Some(ref ws) = st.workspace else {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    };
                    ws.root().to_path_buf()
                };
                let tc = typecheck_project(&root, require_tsc);
                Ok(Self::ok_json(
                    serde_json::to_value(tc).expect("typecheck serializes"),
                ))
            }
            "script_list" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.list_scripts() {
                    Ok(scripts) => Ok(Self::ok_json(json!({ "scripts": scripts }))),
                    Err(e) => Ok(Self::err_json("script_list_failed", e.to_string())),
                }
            }
            "script_logs" => {
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(100);
                self.proxy_worker(
                    Self::arg_opt_str(&args, "sessionId"),
                    "GET",
                    &format!("/scripts/logs?limit={limit}"),
                    None,
                )
                .await
            }
            "script_stats" => {
                self.proxy_worker(
                    Self::arg_opt_str(&args, "sessionId"),
                    "GET",
                    "/scripts",
                    None,
                )
                .await
            }
            "view_render" => {
                let render_width = match args.get("renderWidth") {
                    None => None,
                    Some(v) => match v.as_u64() {
                        Some(n) if (64..=7680).contains(&n) => Some(n as u32),
                        _ => {
                            return Ok(Self::err_json(
                                "invalid_args",
                                "'renderWidth' must be an integer between 64 and 7680",
                            ));
                        }
                    },
                };
                let render_height = match args.get("renderHeight") {
                    None => None,
                    Some(v) => match v.as_u64() {
                        Some(n) if (64..=4320).contains(&n) => Some(n as u32),
                        _ => {
                            return Ok(Self::err_json(
                                "invalid_args",
                                "'renderHeight' must be an integer between 64 and 4320",
                            ));
                        }
                    },
                };
                if render_width.is_some() != render_height.is_some() {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "'renderWidth' and 'renderHeight' must both be provided together",
                    ));
                }
                let mut body = json!({});
                if let Some(w) = args.get("width") {
                    body["width"] = w.clone();
                }
                if let Some(h) = args.get("height") {
                    body["height"] = h.clone();
                }
                if let (Some(rw), Some(rh)) = (render_width, render_height) {
                    body["renderWidth"] = json!(rw);
                    body["renderHeight"] = json!(rh);
                }
                if let (Some(eye), Some(target)) = (args.get("eye"), args.get("target")) {
                    let mut cam = json!({ "eye": eye, "target": target });
                    if let Some(fov) = args.get("fov") {
                        cam["fovDeg"] = fov.clone();
                    }
                    if let Some(os) = args.get("orthoSize") {
                        cam["orthoSize"] = os.clone();
                    }
                    body["camera"] = cam;
                }
                if let Some(sp) = args.get("savePath") {
                    body["savePath"] = sp.clone();
                }
                if let Some(b64) = args.get("includeBase64") {
                    body["includeBase64"] = b64.clone();
                }
                if let Some(ui_scale) = args.get("uiScale") {
                    body["uiScale"] = ui_scale.clone();
                }
                self.proxy_worker(
                    Self::arg_opt_str(&args, "sessionId"),
                    "POST",
                    "/render",
                    Some(body),
                )
                .await
            }
            "view_inspect" => {
                let mut body = json!({});
                for k in ["width", "height", "camera", "focus", "pick"] {
                    if let Some(v) = args.get(k) {
                        body[k] = v.clone();
                    }
                }
                self.proxy_worker(
                    Self::arg_opt_str(&args, "sessionId"),
                    "POST",
                    "/inspect",
                    Some(body),
                )
                .await
            }
            "view_cameras" => {
                self.proxy_worker(
                    Self::arg_opt_str(&args, "sessionId"),
                    "GET",
                    "/cameras",
                    None,
                )
                .await
            }
            "view_project" => {
                let w = args.get("width").and_then(|v| v.as_u64()).unwrap_or(1280);
                let h = args.get("height").and_then(|v| v.as_u64()).unwrap_or(720);
                let path = if let Some(eid) = Self::arg_opt_str(&args, "entity") {
                    format!("/camera/project?entity={eid}&width={w}&height={h}")
                } else if let Some(pos) = args.get("position").and_then(|v| v.as_array())
                    && pos.len() == 3
                {
                    format!(
                        "/camera/project?x={}&y={}&z={}&width={w}&height={h}",
                        pos[0], pos[1], pos[2]
                    )
                } else {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "provide 'entity' or 'position' [x,y,z]",
                    ));
                };
                self.proxy_worker(Self::arg_opt_str(&args, "sessionId"), "GET", &path, None)
                    .await
            }
            "tools_enable" => {
                let list = match args.get("toolsets").and_then(|v| v.as_array()) {
                    Some(a) => a,
                    None => return Ok(Self::err_json("invalid_args", "missing 'toolsets' array")),
                };
                let mut requested = Vec::new();
                for item in list {
                    let Some(ts) = item.as_str() else {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!(
                                "each entry in 'toolsets' must be a string; valid toolsets: [{}]",
                                all_optional_toolsets().join(", ")
                            ),
                        ));
                    };
                    if !all_optional_toolsets().contains(&ts) {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!(
                                "unknown toolset '{ts}'; valid toolsets: [{}]",
                                all_optional_toolsets().join(", ")
                            ),
                        ));
                    }
                    requested.push(ts.to_string());
                }
                let (enabled_toolsets, added, tool_defs) = {
                    let mut st = self.state.lock().await;
                    let mut added = Vec::new();
                    for ts in &requested {
                        if st.enabled_toolsets.insert(ts.clone()) {
                            added.push(ts.clone());
                        }
                    }
                    let tool_defs = tools_for_toolsets(&requested, st.tool_separator);
                    (
                        st.enabled_toolsets.iter().cloned().collect::<Vec<_>>(),
                        added,
                        tool_defs,
                    )
                };
                Ok(Self::ok_json(json!({
                    "ok": true,
                    "enabledToolsets": enabled_toolsets,
                    "added": added,
                    "tools": tool_defs,
                })))
            }
            "explain_search" => {
                let q = match Self::arg_str(&args, "query") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                Ok(Self::ok_json(json!({ "hits": search_explain(q) })))
            }
            "explain_component" => {
                let comp = match Self::arg_str(&args, "component") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                match component_meta(comp) {
                    Some(m) => Ok(Self::ok_json(
                        serde_json::to_value(m).expect("meta serializes"),
                    )),
                    None => Ok(Self::err_json(
                        "not_found",
                        format!("unknown component '{comp}'"),
                    )),
                }
            }
            "explain_rule" => {
                let code = match Self::arg_str(&args, "code") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                match find_rule(code) {
                    Some(r) => Ok(Self::ok_json(
                        serde_json::to_value(r).expect("rule serializes"),
                    )),
                    None => Ok(Self::err_json(
                        "not_found",
                        format!("unknown rule code '{code}'"),
                    )),
                }
            }
            "replay_verify" => {
                let replay_path = match Self::arg_str(&args, "replayPath") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let scene_rel = Self::arg_opt_str(&args, "scene");
                let raw = match fs::read_to_string(replay_path) {
                    Ok(r) => r,
                    Err(e) => return Ok(Self::err_json("replay_read_failed", e.to_string())),
                };
                let replay: ReplayFile = match serde_json::from_str(&raw) {
                    Ok(r) => r,
                    Err(e) => return Ok(Self::err_json("replay_invalid", e.to_string())),
                };
                let (mut world, _load_report) = match self
                    .load_world_from_revision_with_report(
                        scene_rel,
                        revision_id_override.as_deref(),
                        replay.seed,
                        true,
                        Some(replay.tick_rate),
                    )
                    .await
                {
                    Ok(res) => res,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let res = verify_replay_world(&mut world, &replay);
                Ok(Self::ok_json(
                    serde_json::to_value(res).expect("replay result serializes"),
                ))
            }
            "ui_read" => {
                let scene = Self::arg_opt_str(&args, "scene");
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.read_ui(scene) {
                    Ok(ui) => Ok(Self::ok_json(json!({
                        "scene": scene.unwrap_or(ws.active_scene_path()),
                        "ui": ui,
                    }))),
                    Err(e) => Ok(Self::err_json("ui_read_failed", e.to_string())),
                }
            }
            "ui_write" => {
                let ui_val = match args.get("ui") {
                    Some(v) => v.clone(),
                    None => return Ok(Self::err_json("invalid_args", "missing 'ui' object")),
                };
                let doc: UiDocument = match serde_json::from_value(ui_val) {
                    Ok(d) => d,
                    Err(e) => return Ok(Self::err_json("schema_shape", e.to_string())),
                };
                let scene = Self::arg_opt_str(&args, "scene");
                let summary = Self::arg_opt_str(&args, "summary").unwrap_or("Updated scene UI");
                match self
                    .write_ui_doc(scene, doc, summary, expected_revision.as_deref())
                    .await
                {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("ui write outcome serializes"),
                    )),
                    Err(resp) => Ok(*resp),
                }
            }
            "ui_compile_tsx" => {
                let tsx_src = if let Some(src) = Self::arg_opt_str(&args, "tsxSource") {
                    src.to_string()
                } else if let Some(rel) = Self::arg_opt_str(&args, "tsxPath") {
                    let full = {
                        let st = self.state.lock().await;
                        let Some(ref ws) = st.workspace else {
                            return Ok(Self::err_json(
                                "no_project",
                                "Call project_open or project_create first.",
                            ));
                        };
                        match Self::resolve_project_rel_path(ws.root(), rel) {
                            Ok(p) => p,
                            Err(e) => return Ok(Self::err_json("invalid_path", e)),
                        }
                    };
                    match fs::read_to_string(&full) {
                        Ok(s) => s,
                        Err(e) => {
                            return Ok(Self::err_json("tsx_read_failed", e.to_string()));
                        }
                    }
                } else {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "provide either 'tsxSource' or 'tsxPath'",
                    ));
                };

                let css_src = if let Some(src) = Self::arg_opt_str(&args, "cssSource") {
                    Some(src.to_string())
                } else if let Some(rel) = Self::arg_opt_str(&args, "cssPath") {
                    let full = {
                        let st = self.state.lock().await;
                        let Some(ref ws) = st.workspace else {
                            return Ok(Self::err_json(
                                "no_project",
                                "Call project_open or project_create first.",
                            ));
                        };
                        match Self::resolve_project_rel_path(ws.root(), rel) {
                            Ok(p) => p,
                            Err(e) => return Ok(Self::err_json("invalid_path", e)),
                        }
                    };
                    match fs::read_to_string(&full) {
                        Ok(s) => Some(s),
                        Err(e) => {
                            return Ok(Self::err_json("css_read_failed", e.to_string()));
                        }
                    }
                } else {
                    None
                };

                let doc_id = Self::arg_opt_str(&args, "id").unwrap_or("hud");
                let doc_name = Self::arg_opt_str(&args, "name").unwrap_or("HUD");
                let doc = match compile_tsx_ui(&tsx_src, css_src.as_deref(), doc_id, doc_name) {
                    Ok(d) => d,
                    Err(e) => return Ok(Self::err_json("tsx_compile_failed", e.to_string())),
                };

                let write_to_scene = args
                    .get("writeToScene")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if write_to_scene {
                    let scene = Self::arg_opt_str(&args, "scene");
                    let summary =
                        Self::arg_opt_str(&args, "summary").unwrap_or("Compiled TSX UI to scene");
                    match self
                        .write_ui_doc(scene, doc.clone(), summary, expected_revision.as_deref())
                        .await
                    {
                        Ok(out) => Ok(Self::ok_json(json!({
                            "ok": true,
                            "ui": doc,
                            "revisionId": out.revision_id,
                            "scenePath": out.scene_path,
                            "inversePatch": out.inverse_patch,
                            "validation": out.validation,
                        }))),
                        Err(resp) => Ok(*resp),
                    }
                } else {
                    Ok(Self::ok_json(json!({
                        "ok": true,
                        "ui": doc,
                    })))
                }
            }
            "ui_check" | "critic_check_ui" => Ok(self.run_ui_check(&args).await),
            "audio_presets" => Ok(Self::ok_json(json!({ "presets": list_presets() }))),
            "audio_status" => {
                let st = self.state.lock().await;
                let all_assets: Vec<String> = match st.workspace {
                    Some(ref ws) => ws.list_assets().unwrap_or_default(),
                    None => Vec::new(),
                };
                let wav_assets: Vec<String> = all_assets
                    .iter()
                    .filter(|p| p.to_ascii_lowercase().ends_with(".wav"))
                    .cloned()
                    .collect();
                let audio_assets: Vec<String> = all_assets
                    .into_iter()
                    .filter(|p| zulvox_audio::is_supported_audio_extension(p))
                    .collect();
                Ok(Self::ok_json(json!({
                    "sampleRate": SAMPLE_RATE,
                    "presets": list_presets(),
                    "supportedFormats": ["wav", "ogg", "mp3"],
                    "wavAssets": wav_assets,
                    "audioAssets": audio_assets,
                    "activeWorker": st.active_worker,
                    "backend": "null+cpal",
                })))
            }
            "audio_synth" => {
                let rel_path = match Self::arg_str(&args, "path") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(1);
                let mut spec = if let Some(preset) = Self::arg_opt_str(&args, "preset") {
                    match preset_spec(preset, seed) {
                        Some(s) => s,
                        None => {
                            return Ok(Self::err_json(
                                "unknown_preset",
                                format!(
                                    "unknown preset '{preset}'; valid presets: {}",
                                    list_presets().join(", ")
                                ),
                            ));
                        }
                    }
                } else {
                    SynthSpec {
                        seed,
                        ..Default::default()
                    }
                };
                if let Some(freq) = args.get("freq").and_then(|v| v.as_f64()) {
                    spec.freq_hz = freq as f32;
                    spec.notes_hz = None;
                }
                if let Some(duration) = args.get("duration").and_then(|v| v.as_f64()) {
                    spec.duration_s = duration as f32;
                }
                let summary = Self::arg_opt_str(&args, "summary")
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("Synthesized audio asset '{rel_path}'"));
                let tmp_path = std::env::temp_dir().join(format!(
                    "zulvox-synth-{}.wav",
                    uuid::Uuid::new_v4().simple()
                ));
                let mut report = match synthesize_to_wav_file(&spec, &tmp_path) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = fs::remove_file(&tmp_path);
                        return Ok(Self::err_json("audio_synth_failed", e.to_string()));
                    }
                };
                let wav_bytes = match fs::read(&tmp_path) {
                    Ok(b) => {
                        let _ = fs::remove_file(&tmp_path);
                        b
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&tmp_path);
                        return Ok(Self::err_json("audio_synth_io", e.to_string()));
                    }
                };
                match self
                    .write_binary_asset_tx(
                        &rel_path,
                        &wav_bytes,
                        &summary,
                        expected_revision.as_deref(),
                    )
                    .await
                {
                    Ok(rev_id) => {
                        report.path = rel_path.replace('\\', "/");
                        let mut out =
                            serde_json::to_value(&report).expect("synth report serializes");
                        out["ok"] = Value::Bool(true);
                        out["revisionId"] = Value::String(rev_id);
                        Ok(Self::ok_json(out))
                    }
                    Err(resp) => Ok(*resp),
                }
            }
            "procgen_mesh" => {
                let kind = match Self::arg_str(&args, "kind") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let rel_path = match Self::arg_str(&args, "path") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let mut spec = MeshGenSpec {
                    kind,
                    seed: args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
                    ..Default::default()
                };
                if let Some(arr) = args.get("scale").and_then(|v| v.as_array())
                    && arr.len() == 3
                    && let (Some(x), Some(y), Some(z)) =
                        (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
                {
                    spec.scale = [x as f32, y as f32, z as f32];
                }
                if let Some(hex) = Self::arg_opt_str(&args, "color") {
                    let Some(rgba) = parse_hex_rgba(hex) else {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!("invalid hex color '{hex}'"),
                        ));
                    };
                    spec.color = [
                        Self::srgb_to_linear(rgba[0]),
                        Self::srgb_to_linear(rgba[1]),
                        Self::srgb_to_linear(rgba[2]),
                        rgba[3],
                    ];
                }
                if let Some(m) = args.get("metallic").and_then(|v| v.as_f64()) {
                    spec.metallic = m as f32;
                }
                if let Some(r) = args.get("roughness").and_then(|v| v.as_f64()) {
                    spec.roughness = r as f32;
                }
                let mesh = match generate_mesh(&spec) {
                    Ok(m) => m,
                    Err(e) => return Ok(Self::err_json("procgen_mesh_failed", e.to_string())),
                };
                let summary = Self::arg_opt_str(&args, "summary")
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("Generated mesh '{}' at '{rel_path}'", spec.kind));
                match self
                    .write_binary_asset_tx(
                        &rel_path,
                        &mesh.glb_bytes,
                        &summary,
                        expected_revision.as_deref(),
                    )
                    .await
                {
                    Ok(rev_id) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "revisionId": rev_id,
                        "path": rel_path.replace('\\', "/"),
                        "kind": mesh.kind,
                        "vertexCount": mesh.vertex_count,
                        "triangleCount": mesh.triangle_count,
                        "boundsMin": mesh.bounds_min,
                        "boundsMax": mesh.bounds_max,
                        "bytes": mesh.glb_bytes.len(),
                    }))),
                    Err(resp) => Ok(*resp),
                }
            }
            "procgen_texture" => {
                let kind = match Self::arg_str(&args, "kind") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let rel_path = match Self::arg_str(&args, "path") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let spec = TextureGenSpec {
                    kind,
                    seed: args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
                    width: args.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    height: args.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    primary_color: Self::arg_opt_str(&args, "primaryColor").map(ToOwned::to_owned),
                    secondary_color: Self::arg_opt_str(&args, "secondaryColor")
                        .map(ToOwned::to_owned),
                    accent_color: Self::arg_opt_str(&args, "accentColor").map(ToOwned::to_owned),
                };
                let tex = match generate_texture(&spec) {
                    Ok(t) => t,
                    Err(e) => return Ok(Self::err_json("procgen_texture_failed", e.to_string())),
                };
                let summary = Self::arg_opt_str(&args, "summary")
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| {
                        format!("Generated texture '{}' at '{rel_path}'", spec.kind)
                    });
                match self
                    .write_binary_asset_tx(
                        &rel_path,
                        &tex.png_bytes,
                        &summary,
                        expected_revision.as_deref(),
                    )
                    .await
                {
                    Ok(rev_id) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "revisionId": rev_id,
                        "path": rel_path.replace('\\', "/"),
                        "kind": tex.kind,
                        "width": tex.width,
                        "height": tex.height,
                        "bytes": tex.png_bytes.len(),
                    }))),
                    Err(resp) => Ok(*resp),
                }
            }
            "procgen_room" => {
                let space_str = match Self::arg_str(&args, "space") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let space = match space_str.to_ascii_lowercase().as_str() {
                    "3d" => SceneSpace::ThreeD,
                    "2d" => SceneSpace::TwoD,
                    other => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!("invalid space '{other}'; expected '3d' or '2d'"),
                        ));
                    }
                };
                let spec = RoomGenSpec {
                    space,
                    width: args.get("width").and_then(|v| v.as_f64()).unwrap_or(16.0) as f32,
                    depth: args.get("depth").and_then(|v| v.as_f64()).unwrap_or(16.0) as f32,
                    seed: args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
                    obstacle_count: args.get("obstacles").and_then(|v| v.as_u64()).unwrap_or(4)
                        as usize,
                    include_goal: args
                        .get("includeGoal")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                };
                let room = generate_room(&spec);
                let mut out = serde_json::to_value(&room).expect("room serializes");
                out["ok"] = Value::Bool(true);
                if let Some(save_path) = Self::arg_opt_str(&args, "savePath") {
                    let bytes =
                        serde_json::to_vec_pretty(&room).expect("room pretty JSON serializes");
                    let summary = format!("Generated {space_str} room layout at '{save_path}'");
                    match self
                        .write_binary_asset_tx(
                            save_path,
                            &bytes,
                            &summary,
                            expected_revision.as_deref(),
                        )
                        .await
                    {
                        Ok(rev_id) => {
                            out["savedPath"] = Value::String(save_path.replace('\\', "/"));
                            out["revisionId"] = Value::String(rev_id);
                        }
                        Err(resp) => return Ok(*resp),
                    }
                }
                Ok(Self::ok_json(out))
            }
            "critic_play" => {
                let scene_rel = Self::arg_opt_str(&args, "scene");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let mut cfg = PlaytestConfig::default();
                if let Some(t) = args.get("maxTicks").and_then(|v| v.as_u64()) {
                    cfg.max_ticks = t;
                }
                if let Some(s) = args.get("maxStuckTicks").and_then(|v| v.as_u64()) {
                    cfg.max_stuck_ticks = s;
                }
                if let Some(d) = args.get("allowDetours").and_then(|v| v.as_bool()) {
                    cfg.allow_detours = d;
                }
                let mut world = match self
                    .load_world_from_revision(
                        scene_rel,
                        revision_id_override.as_deref(),
                        seed,
                        true,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let report = run_playtest(&mut world, &cfg);
                Ok(Self::ok_json(
                    serde_json::to_value(report).expect("playtest report serializes"),
                ))
            }
            "anim_clips" => {
                let rel = match Self::arg_str(&args, "path") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let full_path = {
                    let st = self.state.lock().await;
                    let Some(ref ws) = st.workspace else {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    };
                    match Self::resolve_project_rel_path(ws.root(), &rel) {
                        Ok(p) => p,
                        Err(e) => return Ok(Self::err_json("invalid_path", e)),
                    }
                };
                match load_skinned_gltf(&full_path) {
                    Ok(asset) => {
                        let clips: Vec<Value> = asset
                            .clips
                            .values()
                            .map(|c| {
                                json!({
                                    "name": c.name,
                                    "durationS": c.duration_s,
                                    "channelCount": c.channels.len(),
                                })
                            })
                            .collect();
                        let joints: Vec<&str> =
                            asset.joints.iter().map(|j| j.name.as_str()).collect();
                        Ok(Self::ok_json(json!({
                            "ok": true,
                            "path": rel.replace('\\', "/"),
                            "jointCount": asset.joints.len(),
                            "joints": joints,
                            "clipCount": clips.len(),
                            "clips": clips,
                        })))
                    }
                    Err(e) => Ok(Self::err_json("anim_load_failed", e.to_string())),
                }
            }
            "critic_feel" => {
                let scene_rel = Self::arg_opt_str(&args, "scene");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let mut world = match self
                    .load_world_from_revision(
                        scene_rel,
                        revision_id_override.as_deref(),
                        seed,
                        true,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let report = measure_character_feel(&mut world);
                Ok(Self::ok_json(
                    serde_json::to_value(report).expect("feel report serializes"),
                ))
            }
            "nav_path" => {
                let from = match Self::arg_vec3(&args, "from") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let to = match Self::arg_vec3(&args, "to") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let radius = args.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.45) as f32;
                let scene_rel = Self::arg_opt_str(&args, "scene");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let mut world = match self
                    .load_world_from_revision(
                        scene_rel,
                        revision_id_override.as_deref(),
                        seed,
                        false,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let res = world.find_nav_path(from, to, radius);
                Ok(Self::ok_json(
                    serde_json::to_value(res).expect("nav path serializes"),
                ))
            }
            "nav_summary" => {
                let radius = args.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.45) as f32;
                let scene_rel = Self::arg_opt_str(&args, "scene");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let mut world = match self
                    .load_world_from_revision(
                        scene_rel,
                        revision_id_override.as_deref(),
                        seed,
                        false,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let agents: Vec<Value> = world
                    .entities
                    .iter()
                    .filter_map(|(id, ent)| {
                        if !ent.alive {
                            return None;
                        }
                        match ent.components.get("navAgent") {
                            Some(zulvox_contract::Component::NavAgent(nav)) => Some(json!({
                                "id": id,
                                "mode": nav.mode,
                                "speed": nav.speed,
                                "radius": nav.radius,
                            })),
                            _ => None,
                        }
                    })
                    .collect();
                let grid = world.ensure_nav_grid(radius);
                let total_cells = grid.walkable.len();
                let walkable_cells = grid.walkable.iter().filter(|&&w| w).count();
                let walkable_ratio = if total_cells > 0 {
                    walkable_cells as f64 / total_cells as f64
                } else {
                    0.0
                };
                Ok(Self::ok_json(json!({
                    "ok": true,
                    "space": grid.space,
                    "agentCount": agents.len(),
                    "agents": agents,
                    "cols": grid.cols,
                    "rows": grid.rows,
                    "cellSize": grid.cell_size,
                    "origin": grid.origin,
                    "totalCells": total_cells,
                    "walkableCells": walkable_cells,
                    "walkableRatio": walkable_ratio,
                })))
            }
            "terrain_sample" => {
                let x = match args.get("x").and_then(|v| v.as_f64()) {
                    Some(v) if v.is_finite() => v as f32,
                    _ => return Ok(Self::err_json("invalid_args", "missing finite number 'x'")),
                };
                let z = match args.get("z").and_then(|v| v.as_f64()) {
                    Some(v) if v.is_finite() => v as f32,
                    _ => return Ok(Self::err_json("invalid_args", "missing finite number 'z'")),
                };
                let scene_rel = Self::arg_opt_str(&args, "scene");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let world = match self
                    .load_world_from_revision(
                        scene_rel,
                        revision_id_override.as_deref(),
                        seed,
                        false,
                    )
                    .await
                {
                    Ok(w) => w,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let mut best: Option<(String, f32, [f32; 3], f32)> = None;
                if world.scene.meta.space == SceneSpace::ThreeD {
                    for (id, grid) in &world.terrain_grids {
                        let Some(ent) = world.entities.get(id) else {
                            continue;
                        };
                        if !ent.alive {
                            continue;
                        }
                        let sx = ent.transform.scale[0].abs().max(0.001);
                        let sy = ent.transform.scale[1].abs().max(0.001);
                        let sz = ent.transform.scale[2].abs().max(0.001);
                        let lx = (x - ent.transform.position[0]) / sx;
                        let lz = (z - ent.transform.position[2]) / sz;
                        let half_x = grid.size[0] * 0.5;
                        let half_z = grid.size[1] * 0.5;
                        if lx >= -half_x - 1e-4
                            && lx <= half_x + 1e-4
                            && lz >= -half_z - 1e-4
                            && lz <= half_z + 1e-4
                        {
                            let h = ent.transform.position[1] + grid.sample_height(lx, lz) * sy;
                            if h.is_finite() && best.as_ref().is_none_or(|b| h > b.1) {
                                let ln = grid.sample_normal(lx, lz);
                                let nx = ln[0] / sx;
                                let ny = ln[1] / sy;
                                let nz = ln[2] / sz;
                                let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                                let normal = [nx / nlen, ny / nlen, nz / nlen];
                                let slope_deg = normal[1].clamp(-1.0, 1.0).acos().to_degrees();
                                best = Some((id.clone(), h, normal, slope_deg));
                            }
                        }
                    }
                }
                match best {
                    Some((entity_id, height, normal, slope_deg)) => Ok(Self::ok_json(json!({
                        "found": true,
                        "entityId": entity_id,
                        "x": x,
                        "z": z,
                        "height": height,
                        "normal": normal,
                        "slopeDeg": slope_deg,
                    }))),
                    None => Ok(Self::ok_json(json!({
                        "found": false,
                        "x": x,
                        "z": z,
                        "height": Value::Null,
                        "normal": Value::Null,
                        "slopeDeg": Value::Null,
                    }))),
                }
            }
            "terrain_add_op" => {
                let entity_id = match Self::arg_str(&args, "id") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let op_val = match args.get("op") {
                    Some(v) => v.clone(),
                    None => return Ok(Self::err_json("invalid_args", "missing 'op' object")),
                };
                if let Err(e) = serde_json::from_value::<TerrainOp>(op_val.clone()) {
                    return Ok(Self::err_json(
                        "schema_shape",
                        format!("invalid TerrainOp: {e}"),
                    ));
                }
                let scene_rel = Self::arg_opt_str(&args, "scene");
                let summary = Self::arg_opt_str(&args, "summary")
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("Added terrain op to '{entity_id}'"));
                let mut st = self.state.lock().await;
                let actor = st.actor.clone();
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let scene = match ws.read_scene(scene_rel) {
                    Ok(s) => s,
                    Err(e) => return Ok(Self::err_json("scene_read_failed", e.to_string())),
                };
                let Some((idx, ent)) = scene
                    .entities
                    .iter()
                    .enumerate()
                    .find(|(_, e)| e.id == entity_id)
                else {
                    return Ok(Self::err_json(
                        "entity_not_found",
                        format!("entity '{entity_id}' not found in scene"),
                    ));
                };
                if !ent.components.contains_key("terrain") {
                    return Ok(Self::err_json(
                        "terrain_missing",
                        format!("entity '{entity_id}' has no 'terrain' component"),
                    ));
                }
                let patch = json!([{
                    "op": "add",
                    "path": format!("/entities/{idx}/components/terrain/ops/-"),
                    "value": op_val,
                }]);
                drop(st);
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .patch_scene_with_expected(
                            scene_rel,
                            &patch,
                            &actor,
                            &summary,
                            expected_revision.as_deref(),
                            Some(&entity_id),
                        )
                        .await
                    {
                        Ok(out) => {
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &summary)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out).expect("patch outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("terrain_add_op_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let write_opts = WriteOptions {
                    expected_revision,
                    expected_entity_id: Some(entity_id),
                };
                match ws.apply_scene_patch_with_options(
                    &actor,
                    scene_rel,
                    &patch,
                    &summary,
                    false,
                    &write_opts,
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("patch outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("terrain_add_op_failed", e)),
                }
            }
            "vfx_presets" => Ok(Self::ok_json(json!({ "presets": list_vfx_presets() }))),
            "vfx_burst" => {
                let mut data = serde_json::Map::new();
                for k in ["preset", "position", "count", "seed", "id"] {
                    if let Some(v) = args.get(k) {
                        data.insert(k.to_string(), v.clone());
                    }
                }
                let target = Self::arg_opt_str(&args, "target").map(ToOwned::to_owned);
                let mut payload = json!({
                    "name": "vfx-burst",
                    "data": Value::Object(data),
                });
                if let Some(ref t) = target {
                    payload["target"] = Value::String(t.clone());
                }
                let req_sid = Self::arg_opt_str(&args, "sessionId").map(ToOwned::to_owned);
                let has_worker = {
                    let st = self.state.lock().await;
                    req_sid
                        .as_deref()
                        .or(st.active_worker.as_deref())
                        .is_some_and(|sid| st.workers.contains_key(sid))
                };
                if has_worker
                    && let Ok(resp) = self
                        .proxy_worker_raw(
                            req_sid.as_deref(),
                            "POST",
                            "/events",
                            Some(payload.clone()),
                        )
                        .await
                {
                    return Ok(Self::ok_json(json!({
                        "ok": true,
                        "dispatched": true,
                        "eventName": "vfx-burst",
                        "response": resp,
                    })));
                }
                Ok(Self::ok_json(json!({
                    "ok": true,
                    "dispatched": false,
                    "eventName": "vfx-burst",
                    "payload": payload,
                })))
            }
            "workspace_presence" => {
                let has_project = self.state.lock().await.workspace.is_some();
                if !has_project {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                }
                if let Some((client, client_id, _, _)) = self.ensure_service_client().await {
                    match client.presence().await {
                        Ok(resp) => {
                            return Ok(Self::ok_json(json!({
                                "ok": true,
                                "serviceConnected": true,
                                "httpUrl": client.http_url(),
                                "wsUrl": client.ws_url(),
                                "clientId": client_id,
                                "entries": resp.entries,
                            })));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("presence_failed", err));
                        }
                    }
                }
                Ok(Self::ok_json(json!({
                    "ok": true,
                    "serviceConnected": false,
                    "entries": [],
                })))
            }
            "workspace_revision" => {
                let requested = Self::arg_opt_str(&args, "revisionId").map(ToOwned::to_owned);
                let head_rev = {
                    let st = self.state.lock().await;
                    let Some(ref ws) = st.workspace else {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    };
                    ws.head_revision().map(ToOwned::to_owned)
                };
                if let Some((client, _, _, _)) = self.ensure_service_client().await {
                    let rev_id = match requested.clone() {
                        Some(r) => Some(r),
                        None => match client.health().await {
                            Ok(h) => h.head_revision.or_else(|| head_rev.clone()),
                            Err(WorkspaceError::Http(_)) => {
                                self.clear_service_if_url(client.http_url()).await;
                                head_rev.clone()
                            }
                            Err(_) => head_rev.clone(),
                        },
                    };
                    if let Some(ref id) = rev_id {
                        match client.revision(id).await {
                            Ok(rec) => {
                                return Ok(Self::ok_json(
                                    serde_json::to_value(rec).expect("revision record serializes"),
                                ));
                            }
                            Err(WorkspaceError::Http(_)) => {
                                self.clear_service_if_url(client.http_url()).await;
                            }
                            Err(err) => {
                                return Ok(Self::service_error_response("revision_failed", err));
                            }
                        }
                    }
                }
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let Some(rev_id) = requested.or_else(|| ws.head_revision().map(ToOwned::to_owned))
                else {
                    return Ok(Self::err_json(
                        "revision_missing",
                        "Project has no committed revisions yet.",
                    ));
                };
                match ws.read_revision(&rev_id) {
                    Ok(rec) => Ok(Self::ok_json(
                        serde_json::to_value(rec).expect("revision record serializes"),
                    )),
                    Err(e) => Ok(Self::err_json("revision_failed", e.to_string())),
                }
            }
            "profile_summary" => {
                self.proxy_worker(
                    Self::arg_opt_str(&args, "sessionId"),
                    "GET",
                    "/profile/summary",
                    None,
                )
                .await
            }
            "profile_why" => {
                let path = match args.get("budgetMs").and_then(|v| v.as_f64()) {
                    Some(b) if b.is_finite() && b > 0.0 => {
                        format!("/profile/why?budget_ms={b}")
                    }
                    Some(_) => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            "'budgetMs' must be a finite number > 0",
                        ));
                    }
                    None => "/profile/why".to_string(),
                };
                self.proxy_worker(Self::arg_opt_str(&args, "sessionId"), "GET", &path, None)
                    .await
            }
            "profile_diff" => {
                let before_val = match args.get("before") {
                    Some(v) => v.clone(),
                    None => return Ok(Self::err_json("invalid_args", "missing 'before' object")),
                };
                let threshold = args
                    .get("thresholdPct")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(DEFAULT_REGRESSION_THRESHOLD_PCT);
                if !threshold.is_finite() || threshold < 0.0 {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "'thresholdPct' must be a finite number >= 0",
                    ));
                }
                let after_opt = args.get("after").cloned();
                let sid_opt = Self::arg_opt_str(&args, "sessionId");
                let has_worker = {
                    let st = self.state.lock().await;
                    let sid = sid_opt.or(st.active_worker.as_deref());
                    sid.is_some_and(|id| st.workers.contains_key(id))
                };
                if let Some(after_val) = after_opt
                    && !has_worker
                {
                    let before: ProfileSummary = match serde_json::from_value(before_val) {
                        Ok(b) => b,
                        Err(e) => return Ok(Self::err_json("schema_shape", e.to_string())),
                    };
                    let after: ProfileSummary = match serde_json::from_value(after_val) {
                        Ok(a) => a,
                        Err(e) => return Ok(Self::err_json("schema_shape", e.to_string())),
                    };
                    let report = diff_profiles(&before, &after, threshold);
                    return Ok(Self::ok_json(
                        serde_json::to_value(report).expect("profile diff serializes"),
                    ));
                }
                let mut body = json!({
                    "before": before_val,
                    "thresholdPct": threshold,
                });
                if let Some(after_val) = args.get("after") {
                    body["after"] = after_val.clone();
                }
                self.proxy_worker(sid_opt, "POST", "/profile/diff", Some(body))
                    .await
            }
            "profile_trace" => {
                self.proxy_worker(
                    Self::arg_opt_str(&args, "sessionId"),
                    "GET",
                    "/profile/trace",
                    None,
                )
                .await
            }
            "shader_check" => {
                let (source, path_hint) = if let Some(src) = Self::arg_opt_str(&args, "source") {
                    (
                        src.to_string(),
                        Self::arg_opt_str(&args, "path").map(ToOwned::to_owned),
                    )
                } else if let Some(rel) = Self::arg_opt_str(&args, "path") {
                    let full = {
                        let st = self.state.lock().await;
                        let Some(ref ws) = st.workspace else {
                            return Ok(Self::err_json(
                                "no_project",
                                "Call project_open or project_create first.",
                            ));
                        };
                        match Self::resolve_project_rel_path(ws.root(), rel) {
                            Ok(p) => p,
                            Err(e) => return Ok(Self::err_json("invalid_path", e)),
                        }
                    };
                    match fs::read_to_string(&full) {
                        Ok(src) => (src, Some(rel.to_string())),
                        Err(e) => {
                            return Ok(Self::err_json("shader_read_failed", e.to_string()));
                        }
                    }
                } else {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "provide either 'source' or 'path'",
                    ));
                };
                let report = validate_wgsl_source(&source, path_hint.as_deref());
                Ok(Self::ok_json(
                    serde_json::to_value(report).expect("shader report serializes"),
                ))
            }
            "shader_templates" => {
                let templates: Vec<Value> = list_shader_templates()
                    .into_iter()
                    .map(|tpl| {
                        json!({
                            "name": tpl.name,
                            "summary": tpl.summary,
                            "params": tpl.params,
                            "source": shader_template_source(tpl.name).unwrap_or(""),
                        })
                    })
                    .collect();
                Ok(Self::ok_json(json!({ "templates": templates })))
            }
            "prefab_list" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.list_prefabs() {
                    Ok(prefabs) => Ok(Self::ok_json(json!({ "prefabs": prefabs }))),
                    Err(e) => Ok(Self::err_json("prefab_list_failed", e.to_string())),
                }
            }
            "prefab_create" => {
                let id = match Self::arg_str(&args, "id") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let name = match Self::arg_str(&args, "name") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let path = match Self::arg_str(&args, "path") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let entity_ids: Vec<String> = match args.get("entityIds").and_then(|v| v.as_array())
                {
                    Some(arr) => {
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            match item.as_str() {
                                Some(s) => out.push(s.to_string()),
                                None => {
                                    return Ok(Self::err_json(
                                        "invalid_args",
                                        "entityIds entries must be strings",
                                    ));
                                }
                            }
                        }
                        out
                    }
                    None => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            "missing required array argument 'entityIds'",
                        ));
                    }
                };
                let scene = Self::arg_opt_str(&args, "scene");
                let summary_owned = Self::arg_opt_str(&args, "summary")
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("Created prefab '{id}' at {path}"));
                let actor = {
                    let st = self.state.lock().await;
                    if st.workspace.is_none() {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    }
                    st.actor.clone()
                };
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .create_prefab_from_entities(
                            id,
                            name,
                            path,
                            &entity_ids,
                            scene,
                            &actor,
                            &summary_owned,
                            expected_revision.as_deref(),
                        )
                        .await
                    {
                        Ok(out) => {
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(
                                &client,
                                &client_id,
                                &active_scene,
                                &summary_owned,
                            )
                            .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out).expect("prefab write outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("prefab_create_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.create_prefab_from_entities_with_expected(
                    id,
                    name,
                    path,
                    &entity_ids,
                    scene,
                    &actor,
                    &summary_owned,
                    expected_revision.as_deref(),
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("prefab write outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("prefab_create_failed", e)),
                }
            }
            "prefab_instantiate" => {
                let prefab = match Self::arg_str(&args, "prefab") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let id = match Self::arg_str(&args, "id") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let position = match Self::arg_vec3(&args, "position") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let rotation: Option<[f32; 4]> = match args.get("rotation") {
                    Some(v) => match serde_json::from_value(v.clone()) {
                        Ok(r) => Some(r),
                        Err(e) => return Ok(Self::err_json("invalid_args", e.to_string())),
                    },
                    None => None,
                };
                let scale: Option<[f32; 3]> = match args.get("scale") {
                    Some(_) => match Self::arg_vec3(&args, "scale") {
                        Ok(s) => Some(s),
                        Err(e) => return Ok(Self::err_json("invalid_args", e)),
                    },
                    None => None,
                };
                let overrides: Option<BTreeMap<String, Value>> = match args.get("overrides") {
                    Some(v) => match serde_json::from_value(v.clone()) {
                        Ok(m) => Some(m),
                        Err(e) => return Ok(Self::err_json("invalid_args", e.to_string())),
                    },
                    None => None,
                };
                let scene = Self::arg_opt_str(&args, "scene");
                let summary_owned = Self::arg_opt_str(&args, "summary")
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("Instantiated prefab '{prefab}' as '{id}'"));
                let actor = {
                    let st = self.state.lock().await;
                    if st.workspace.is_none() {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    }
                    st.actor.clone()
                };
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .instantiate_prefab(
                            prefab,
                            id,
                            position,
                            rotation,
                            scale,
                            overrides.as_ref(),
                            scene,
                            &actor,
                            &summary_owned,
                            expected_revision.as_deref(),
                        )
                        .await
                    {
                        Ok(out) => {
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(
                                &client,
                                &client_id,
                                &active_scene,
                                &summary_owned,
                            )
                            .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(out)
                                    .expect("prefab instantiate outcome serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response(
                                "prefab_instantiate_failed",
                                err,
                            ));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.instantiate_prefab_into_scene_with_expected(
                    prefab,
                    id,
                    position,
                    rotation,
                    scale,
                    overrides.as_ref(),
                    scene,
                    &actor,
                    &summary_owned,
                    expected_revision.as_deref(),
                ) {
                    Ok(out) => Ok(Self::ok_json(
                        serde_json::to_value(out).expect("prefab instantiate outcome serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response(
                        "prefab_instantiate_failed",
                        e,
                    )),
                }
            }
            "save_list" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.list_saves() {
                    Ok(saves) => Ok(Self::ok_json(json!({ "saves": saves }))),
                    Err(e) => Ok(Self::err_json("save_list_failed", e.to_string())),
                }
            }
            "save_read" => {
                let slot = match Self::arg_str(&args, "slot") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.read_save(slot) {
                    Ok((doc, checksum_valid)) => Ok(Self::ok_json(json!({
                        "save": doc,
                        "checksumValid": checksum_valid,
                    }))),
                    Err(e) => Ok(Self::err_json("save_read_failed", e.to_string())),
                }
            }
            "save_write" => {
                let slot = match Self::arg_str(&args, "slot") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let scene = Self::arg_opt_str(&args, "scene")
                    .unwrap_or(ws.active_scene_path())
                    .to_string();
                let tick = args.get("tick").and_then(|v| v.as_u64()).unwrap_or(0);
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let goals_reached: Vec<String> = match args.get("goalsReached") {
                    Some(v) => match serde_json::from_value(v.clone()) {
                        Ok(g) => g,
                        Err(e) => return Ok(Self::err_json("invalid_args", e.to_string())),
                    },
                    None => Vec::new(),
                };
                let player_position: Option<[f32; 3]> = match args.get("playerPosition") {
                    Some(_) => match Self::arg_vec3(&args, "playerPosition") {
                        Ok(p) => Some(p),
                        Err(e) => return Ok(Self::err_json("invalid_args", e)),
                    },
                    None => None,
                };
                let data: BTreeMap<String, Value> = match args.get("data") {
                    Some(v) => match serde_json::from_value(v.clone()) {
                        Ok(d) => d,
                        Err(e) => return Ok(Self::err_json("invalid_args", e.to_string())),
                    },
                    None => BTreeMap::new(),
                };
                let state_digest = Self::arg_opt_str(&args, "stateDigest").map(ToOwned::to_owned);
                let doc = SaveSlotDocument {
                    schema_version: SCHEMA_VERSION,
                    slot,
                    scene,
                    tick,
                    seed,
                    timestamp_unix_s: 0,
                    goals_reached,
                    player_position,
                    data,
                    state_digest,
                    checksum: String::new(),
                };
                match ws.write_save(&doc) {
                    Ok((path, saved)) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "path": path.to_string_lossy(),
                        "save": saved,
                        "checksumValid": true,
                    }))),
                    Err(e) => Ok(Self::err_json("save_write_failed", e.to_string())),
                }
            }
            "settings_read" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.read_settings() {
                    Ok(settings) => Ok(Self::ok_json(
                        serde_json::to_value(settings).expect("settings serialize"),
                    )),
                    Err(e) => Ok(Self::err_json("settings_read_failed", e.to_string())),
                }
            }
            "settings_write" => {
                let patch_val = match args.get("settings") {
                    Some(v) => v.clone(),
                    None => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            "missing required object argument 'settings'",
                        ));
                    }
                };
                let Some(patch_obj) = patch_val.as_object() else {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "'settings' must be a JSON object",
                    ));
                };
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let current = match ws.read_settings() {
                    Ok(s) => s,
                    Err(e) => return Ok(Self::err_json("settings_read_failed", e.to_string())),
                };
                let mut merged = serde_json::to_value(current).expect("settings serialize");
                if let Some(base) = merged.as_object_mut() {
                    for (k, v) in patch_obj {
                        base.insert(k.clone(), v.clone());
                    }
                }
                let updated: SettingsDocument = match serde_json::from_value(merged) {
                    Ok(s) => s,
                    Err(e) => return Ok(Self::err_json("schema_shape", e.to_string())),
                };
                match ws.write_settings(&updated) {
                    Ok((path, saved)) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "path": path.to_string_lossy(),
                        "settings": saved,
                    }))),
                    Err(e) => Ok(Self::err_json("settings_write_failed", e.to_string())),
                }
            }
            "strings_audit" => {
                let scene = Self::arg_opt_str(&args, "scene");
                let base_locale = Self::arg_opt_str(&args, "baseLocale");
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.audit_strings(scene, base_locale) {
                    Ok(report) => Ok(Self::ok_json(
                        serde_json::to_value(report).expect("strings audit report serializes"),
                    )),
                    Err(e) => Ok(Self::err_json("strings_audit_failed", e.to_string())),
                }
            }
            "strings_set" => {
                let locale = match Self::arg_str(&args, "locale") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let key = match Self::arg_str(&args, "key") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let value = match Self::arg_str(&args, "value") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let summary_owned = Self::arg_opt_str(&args, "summary")
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("Set string '{key}' for locale '{locale}'"));
                let actor = {
                    let st = self.state.lock().await;
                    if st.workspace.is_none() {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    }
                    st.actor.clone()
                };
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .set_string(
                            locale,
                            key,
                            value,
                            &actor,
                            &summary_owned,
                            expected_revision.as_deref(),
                        )
                        .await
                    {
                        Ok(res) => {
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(
                                &client,
                                &client_id,
                                &active_scene,
                                &summary_owned,
                            )
                            .await;
                            return Ok(Self::ok_json(json!({
                                "ok": true,
                                "revisionId": res.revision_id,
                                "locale": res.locale,
                                "key": res.key,
                                "value": res.value,
                            })));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("strings_set_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.set_string_with_expected(
                    locale,
                    key,
                    value,
                    &actor,
                    &summary_owned,
                    expected_revision.as_deref(),
                ) {
                    Ok(revision_id) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "revisionId": revision_id,
                        "locale": locale,
                        "key": key,
                        "value": value,
                    }))),
                    Err(e) => Ok(Self::workspace_error_response("strings_set_failed", e)),
                }
            }
            "export_targets" => {
                let win_rel =
                    resolve_player_binary(ExportTarget::Windows, ExportProfile::Release, None);
                let win_dbg =
                    resolve_player_binary(ExportTarget::Windows, ExportProfile::Debug, None);
                let linux_rel =
                    resolve_player_binary(ExportTarget::Linux, ExportProfile::Release, None);
                let linux_dbg =
                    resolve_player_binary(ExportTarget::Linux, ExportProfile::Debug, None);
                let mac_rel =
                    resolve_player_binary(ExportTarget::Macos, ExportProfile::Release, None);
                let mac_dbg =
                    resolve_player_binary(ExportTarget::Macos, ExportProfile::Debug, None);
                let opt_str = |p: &Option<PathBuf>| {
                    p.as_ref()
                        .map(|path| Value::String(path.to_string_lossy().into_owned()))
                        .unwrap_or(Value::Null)
                };
                let win_parity = target_feature_parity(ExportTarget::Windows);
                let linux_parity = target_feature_parity(ExportTarget::Linux);
                let mac_parity = target_feature_parity(ExportTarget::Macos);
                let android_parity = target_feature_parity(ExportTarget::Android);
                let ios_parity = target_feature_parity(ExportTarget::Ios);
                let web_parity = target_feature_parity(ExportTarget::Web);
                Ok(Self::ok_json(json!({
                    "ok": true,
                    "hostOs": std::env::consts::OS,
                    "zpakFormatVersion": ZPAK_FORMAT_VERSION,
                    "capabilities": {
                        "zpak": true,
                        "embeddedExecutable": true,
                        "wasm": true,
                        "webGpu": true,
                        "webGl2": true,
                        "webSri": true,
                        "macosMetal": true,
                        "mobilePipelines": true,
                        "signingHelpers": true,
                        "capabilityManifest": true,
                        "headlessBrowserVerify": true,
                    },
                    "targets": [
                        {
                            "target": "windows",
                            "nativeEmbedSupported": true,
                            "hostSupported": win_parity.host_supported,
                            "scaffoldOnly": win_parity.scaffold_only,
                            "qualificationStatus": win_parity.qualification_status,
                            "releasePlayerAvailable": win_rel.is_some(),
                            "releasePlayerPath": opt_str(&win_rel),
                            "debugPlayerAvailable": win_dbg.is_some(),
                            "debugPlayerPath": opt_str(&win_dbg),
                            "featureParity": win_parity,
                            "capabilityManifest": build_capability_manifest(ExportTarget::Windows, None, None),
                        },
                        {
                            "target": "linux",
                            "nativeEmbedSupported": true,
                            "portableFallbackSupported": true,
                            "hostSupported": linux_parity.host_supported,
                            "scaffoldOnly": linux_parity.scaffold_only,
                            "qualificationStatus": linux_parity.qualification_status,
                            "releasePlayerAvailable": linux_rel.is_some(),
                            "releasePlayerPath": opt_str(&linux_rel),
                            "debugPlayerAvailable": linux_dbg.is_some(),
                            "debugPlayerPath": opt_str(&linux_dbg),
                            "featureParity": linux_parity,
                            "capabilityManifest": build_capability_manifest(ExportTarget::Linux, None, None),
                        },
                        {
                            "target": "macos",
                            "nativeEmbedSupported": true,
                            "portableFallbackSupported": true,
                            "backend": "metal",
                            "hostSupported": mac_parity.host_supported,
                            "scaffoldOnly": mac_parity.scaffold_only,
                            "qualificationStatus": mac_parity.qualification_status,
                            "releasePlayerAvailable": mac_rel.is_some(),
                            "releasePlayerPath": opt_str(&mac_rel),
                            "debugPlayerAvailable": mac_dbg.is_some(),
                            "debugPlayerPath": opt_str(&mac_dbg),
                            "featureParity": mac_parity,
                            "capabilityManifest": build_capability_manifest(ExportTarget::Macos, None, None),
                        },
                        {
                            "target": "android",
                            "nativeEmbedSupported": false,
                            "gradleKotlinDsl": true,
                            "hostSupported": android_parity.host_supported,
                            "scaffoldOnly": android_parity.scaffold_only,
                            "qualificationStatus": android_parity.qualification_status,
                            "featureParity": android_parity,
                            "capabilityManifest": build_capability_manifest(ExportTarget::Android, None, None),
                        },
                        {
                            "target": "ios",
                            "nativeEmbedSupported": false,
                            "xcodegenMetal": true,
                            "hostSupported": ios_parity.host_supported,
                            "scaffoldOnly": ios_parity.scaffold_only,
                            "qualificationStatus": ios_parity.qualification_status,
                            "featureParity": ios_parity,
                            "capabilityManifest": build_capability_manifest(ExportTarget::Ios, None, None),
                        },
                        {
                            "target": "web",
                            "nativeEmbedSupported": false,
                            "wasmSupported": true,
                            "webGpuSupported": true,
                            "webGl2Supported": true,
                            "sriEnabled": true,
                            "hostSupported": web_parity.host_supported,
                            "scaffoldOnly": web_parity.scaffold_only,
                            "qualificationStatus": web_parity.qualification_status,
                            "featureParity": web_parity,
                            "capabilityManifest": build_capability_manifest(ExportTarget::Web, None, None),
                            "bundleFiles": [
                                "game.zpak",
                                "game.bundle.json",
                                "capability-manifest.json",
                                "zulvox_core.wasm",
                                "index.html",
                                "styles.css",
                                "zulvox-meshes.js",
                                "zulvox-shaders.js",
                                "zulvox-gpu.js",
                                "zulvox-sim-web.js",
                                "zulvox-ui-web.js",
                                "zulvox-web.js",
                                "sri-manifest.json",
                                "package.json",
                                "selftest-web.mjs",
                                "SHA256SUMS.txt"
                            ],
                        }
                    ],
                })))
            }
            "export_build" => {
                let target_raw = match Self::arg_str(&args, "target") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let target = match target_raw.trim().to_ascii_lowercase().as_str() {
                    "windows" => ExportTarget::Windows,
                    "linux" => ExportTarget::Linux,
                    "macos" | "mac" | "darwin" => ExportTarget::Macos,
                    "android" => ExportTarget::Android,
                    "ios" => ExportTarget::Ios,
                    "web" => ExportTarget::Web,
                    other => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!(
                                "unknown export target '{other}'; expected windows, linux, macos, android, ios, or web"
                            ),
                        ));
                    }
                };
                let out_dir = match Self::arg_str(&args, "outDir") {
                    Ok(v) => PathBuf::from(v),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let profile_raw = Self::arg_opt_str(&args, "profile").unwrap_or("release");
                let profile = match profile_raw.trim().to_ascii_lowercase().as_str() {
                    "release" => ExportProfile::Release,
                    "debug" => ExportProfile::Debug,
                    other => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!("unknown export profile '{other}'; expected release or debug"),
                        ));
                    }
                };
                let project_root = if let Some(dir) = Self::arg_opt_str(&args, "dir") {
                    PathBuf::from(dir)
                } else {
                    let st = self.state.lock().await;
                    let Some(ref ws) = st.workspace else {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project.open or project.create first, or pass 'dir'.",
                        ));
                    };
                    ws.root().to_path_buf()
                };
                let player_bin = Self::arg_opt_str(&args, "playerBin").map(PathBuf::from);
                let require_tsc = args
                    .get("requireTsc")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let skip_validation = args
                    .get("skipValidation")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                let cfg = ExportConfig {
                    project_root,
                    target,
                    out_dir,
                    profile,
                    player_bin,
                    require_tsc,
                    skip_validation,
                };
                let result = tokio::task::spawn_blocking(move || export_project(&cfg)).await;
                match result {
                    Ok(Ok(report)) => Ok(Self::ok_json(
                        serde_json::to_value(report).expect("export report serializes"),
                    )),
                    Ok(Err(ExportError::PreflightFailed(msg))) => {
                        Ok(Self::err_json("export_preflight_failed", msg))
                    }
                    Ok(Err(ExportError::PakCorrupted(msg))) => {
                        Ok(Self::err_json("export_pak_corrupted", msg))
                    }
                    Ok(Err(ExportError::UnsupportedTarget(msg))) => {
                        Ok(Self::err_json("export_unsupported_target", msg))
                    }
                    Ok(Err(e)) => Ok(Self::err_json("export_build_failed", e.to_string())),
                    Err(e) => Ok(Self::err_json("export_task_failed", e.to_string())),
                }
            }
            "export_verify" => {
                let path_raw = match Self::arg_str(&args, "path") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let target_path = PathBuf::from(path_raw);
                let result =
                    tokio::task::spawn_blocking(move || verify_export_target(&target_path)).await;
                match result {
                    Ok(Ok(mut val)) => {
                        if let Some(obj) = val.as_object_mut() {
                            let ok = obj.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                            obj.entry("packageOk".to_string())
                                .or_insert(Value::Bool(ok));
                            obj.entry("runtimeExecuted".to_string())
                                .or_insert(Value::Bool(false));
                            obj.entry("runtimeStatus".to_string())
                                .or_insert_with(|| Value::String("skipped".to_string()));
                            obj.entry("scaffoldOnly".to_string())
                                .or_insert(Value::Bool(false));
                            obj.entry("releaseOk".to_string())
                                .or_insert(Value::Bool(false));
                        }
                        Ok(Self::ok_json(val))
                    }
                    Ok(Err(e)) => Ok(Self::err_json("export_verify_failed", e.to_string())),
                    Err(e) => Ok(Self::err_json("export_task_failed", e.to_string())),
                }
            }
            "assets_hooks_status" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let config_path = ws.root().join(".zulvox").join("asset-gen.json");
                let config_exists = config_path.is_file();
                match ws.read_asset_gen_config() {
                    Ok(cfg) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "configPath": config_path.display().to_string(),
                        "configExists": config_exists,
                        "config": cfg,
                        "defaultProvider": DEFAULT_PROCGEN_PROVIDER_ID,
                        "builtinProviders": [
                            {
                                "id": DEFAULT_PROCGEN_PROVIDER_ID,
                                "kinds": ["mesh", "texture", "audio", "shader"],
                                "enabled": true,
                                "network": false,
                                "description": "Deterministic built-in local procedural asset generator (glTF mesh, RGBA PNG texture, WAV SFX, WGSL surface shader)."
                            }
                        ],
                    }))),
                    Err(e) => Ok(Self::err_json("asset_gen_status_failed", e.to_string())),
                }
            }
            "assets_hooks_configure" => {
                let Some(enabled) = args.get("enabled").and_then(|v| v.as_bool()) else {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "missing required boolean argument 'enabled'",
                    ));
                };
                let Some(allow_external_commands) =
                    args.get("allowExternalCommands").and_then(|v| v.as_bool())
                else {
                    return Ok(Self::err_json(
                        "invalid_args",
                        "missing required boolean argument 'allowExternalCommands'",
                    ));
                };
                let providers_override: Option<Vec<AssetGenProviderConfig>> =
                    match args.get("providers") {
                        None | Some(Value::Null) => None,
                        Some(val) => match serde_json::from_value(val.clone()) {
                            Ok(parsed) => Some(parsed),
                            Err(e) => return Ok(Self::err_json("schema_shape", e.to_string())),
                        },
                    };
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let mut cfg = match ws.read_asset_gen_config() {
                    Ok(c) => c,
                    Err(e) => return Ok(Self::err_json("asset_gen_config_failed", e.to_string())),
                };
                cfg.schema_version = SCHEMA_VERSION;
                cfg.enabled = enabled;
                cfg.allow_external_commands = allow_external_commands;
                if let Some(providers) = providers_override {
                    cfg.providers = providers;
                }
                match ws.write_asset_gen_config(&cfg) {
                    Ok(path) => Ok(Self::ok_json(json!({
                        "ok": true,
                        "path": path.display().to_string(),
                        "config": cfg,
                    }))),
                    Err(e) => Ok(Self::err_json("asset_gen_config_failed", e.to_string())),
                }
            }
            "assets_generate" => {
                let kind_raw = match Self::arg_str(&args, "kind") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let kind = match kind_raw.trim().to_ascii_lowercase().as_str() {
                    "mesh" => AssetGenKind::Mesh,
                    "texture" => AssetGenKind::Texture,
                    "audio" => AssetGenKind::Audio,
                    "shader" => AssetGenKind::Shader,
                    other => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!(
                                "unknown asset kind '{other}'; expected mesh, texture, audio, or shader"
                            ),
                        ));
                    }
                };
                let prompt = match Self::arg_str(&args, "prompt") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let out_path = match Self::arg_str(&args, "outPath") {
                    Ok(v) => v.to_string(),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let provider = Self::arg_opt_str(&args, "provider");
                let style = Self::arg_opt_str(&args, "style").map(ToOwned::to_owned);
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
                let params: BTreeMap<String, Value> = match args.get("params") {
                    None | Some(Value::Null) => BTreeMap::new(),
                    Some(v) => match serde_json::from_value(v.clone()) {
                        Ok(map) => map,
                        Err(e) => return Ok(Self::err_json("schema_shape", e.to_string())),
                    },
                };
                let req = AssetGenRequest {
                    kind,
                    prompt,
                    out_path,
                    seed,
                    style,
                    params,
                };
                let actor = {
                    let st = self.state.lock().await;
                    if st.workspace.is_none() {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    }
                    st.actor.clone()
                };
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .run_asset_gen_hook(&req, provider, &actor, expected_revision.as_deref())
                        .await
                    {
                        Ok(res) => {
                            let label = format!("Generated asset '{}'", res.out_path);
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &label)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(res).expect("asset gen result serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("asset_gen_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.run_asset_gen_hook_with_expected(
                    &req,
                    provider,
                    &actor,
                    expected_revision.as_deref(),
                ) {
                    Ok(res) => Ok(Self::ok_json(
                        serde_json::to_value(res).expect("asset gen result serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("asset_gen_failed", e)),
                }
            }
            "assets_import_probe" => Ok(Self::ok_json(
                serde_json::to_value(probe_import_tools()).expect("import probe serializes"),
            )),
            "assets_import" => {
                let source_path = match Self::arg_str(&args, "sourcePath") {
                    Ok(v) => PathBuf::from(v),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let backend = match Self::arg_opt_str(&args, "backend") {
                    None => ImportBackend::Auto,
                    Some(raw) => match ImportBackend::parse(raw) {
                        Some(b) => b,
                        None => {
                            return Ok(Self::err_json(
                                "invalid_args",
                                format!(
                                    "unknown backend '{raw}'; expected auto, native, blender, assimp, or fbx2gltf"
                                ),
                            ));
                        }
                    },
                };
                let opts = ImportAssetOptions {
                    source_path,
                    out_path: Self::arg_opt_str(&args, "outPath").map(ToOwned::to_owned),
                    backend,
                    scale: args.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                    ground_y: args
                        .get("groundY")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    center_xz: args
                        .get("centerXz")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    register_asset_key: Self::arg_opt_str(&args, "registerAssetKey")
                        .map(ToOwned::to_owned),
                    scene_rel: Self::arg_opt_str(&args, "scene").map(ToOwned::to_owned),
                    timeout_s: args.get("timeoutS").and_then(|v| v.as_u64()).unwrap_or(120),
                };
                let actor = {
                    let st = self.state.lock().await;
                    if st.workspace.is_none() {
                        return Ok(Self::err_json(
                            "no_project",
                            "Call project_open or project_create first.",
                        ));
                    }
                    st.actor.clone()
                };
                if let Some((client, client_id, active_scene, root)) =
                    self.ensure_service_client().await
                {
                    match client
                        .import_asset(&opts, &actor, expected_revision.as_deref())
                        .await
                    {
                        Ok(res) => {
                            let label = format!("Imported asset '{}'", res.out_path);
                            self.refresh_local_workspace(&root, &active_scene).await;
                            self.heartbeat_editing(&client, &client_id, &active_scene, &label)
                                .await;
                            return Ok(Self::ok_json(
                                serde_json::to_value(res).expect("import result serializes"),
                            ));
                        }
                        Err(WorkspaceError::Http(_)) => {
                            self.clear_service_if_url(client.http_url()).await;
                        }
                        Err(err) => {
                            return Ok(Self::service_error_response("import_failed", err));
                        }
                    }
                }
                let mut st = self.state.lock().await;
                let Some(ref mut ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                match ws.import_asset_with_expected(&opts, &actor, expected_revision.as_deref()) {
                    Ok(res) => Ok(Self::ok_json(
                        serde_json::to_value(res).expect("import result serializes"),
                    )),
                    Err(e) => Ok(Self::workspace_error_response("import_failed", e)),
                }
            }
            "net_simulate" => {
                let scene_rel = Self::arg_opt_str(&args, "scene").map(ToOwned::to_owned);
                let (root, snap_path, _, manifest) = match self
                    .resolve_revision_root_and_scene(scene_rel.as_deref(), None)
                    .await
                {
                    Ok(res) => res,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let scene = match fs::read_to_string(&snap_path)
                    .map_err(|e| e.to_string())
                    .and_then(|raw| parse_scene_json(&raw).map_err(|e| e.to_string()))
                {
                    Ok(s) => s,
                    Err(e) => return Ok(Self::err_json("scene_error", e)),
                };
                let cfg = zulvox_net::NetSimConfig {
                    players: args
                        .get("players")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(2)
                        .clamp(1, 4) as u8,
                    ticks: args
                        .get("ticks")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(180)
                        .clamp(1, 1800),
                    seed: args.get("seed").and_then(|v| v.as_u64()).unwrap_or(42),
                    latency_ticks: args
                        .get("latencyTicks")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(3)
                        .min(30),
                    jitter_ticks: args
                        .get("jitterTicks")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(1)
                        .min(15),
                    packet_loss_pct: args
                        .get("packetLossPct")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(10.0)
                        .clamp(0.0, 50.0) as f32,
                    reorder_pct: args
                        .get("reorderPct")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(15.0)
                        .clamp(0.0, 50.0) as f32,
                    input_delay_frames: args
                        .get("inputDelayFrames")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(2)
                        .min(16) as u32,
                    max_rollback_frames: args
                        .get("maxRollbackFrames")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(12)
                        .clamp(1, 60) as u32,
                    desync_check_interval: args
                        .get("desyncCheckInterval")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(30)
                        .min(600),
                    input_redundancy: 8,
                    inject_desync_tick: args.get("injectDesyncTick").and_then(|v| v.as_u64()),
                };
                let res = zulvox_net::run_net_simulation(&scene, Some(&manifest), &cfg, &|w| {
                    w.set_project_save_root(None, false);
                    w.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
                        ScriptConfig::default(),
                    )));
                    w.load_project_content(&root)?;
                    if w.needs_scripts() {
                        w.ensure_script_engine()?;
                    }
                    Ok(())
                });
                match res {
                    Ok(rep) => Ok(Self::ok_json(
                        serde_json::to_value(rep).expect("net sim report serializes"),
                    )),
                    Err(e) => Ok(Self::err_json("net_sim_failed", e.to_string())),
                }
            }
            "net_loopback_verify" => {
                let scene_rel = Self::arg_opt_str(&args, "scene").map(ToOwned::to_owned);
                let (root, snap_path, _, manifest) = match self
                    .resolve_revision_root_and_scene(scene_rel.as_deref(), None)
                    .await
                {
                    Ok(res) => res,
                    Err((code, msg)) => return Ok(Self::err_json(code, msg)),
                };
                let scene = match fs::read_to_string(&snap_path)
                    .map_err(|e| e.to_string())
                    .and_then(|raw| parse_scene_json(&raw).map_err(|e| e.to_string()))
                {
                    Ok(s) => s,
                    Err(e) => return Ok(Self::err_json("scene_error", e)),
                };
                let ticks = args
                    .get("ticks")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(90)
                    .clamp(1, 1200);
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(7);
                let res = zulvox_net::run_udp_loopback_verification(
                    &scene,
                    Some(&manifest),
                    ticks,
                    seed,
                    &|w| {
                        w.set_project_save_root(None, false);
                        w.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
                            ScriptConfig::default(),
                        )));
                        w.load_project_content(&root)?;
                        if w.needs_scripts() {
                            w.ensure_script_engine()?;
                        }
                        Ok(())
                    },
                );
                match res {
                    Ok(rep) => Ok(Self::ok_json(
                        serde_json::to_value(rep).expect("net loopback report serializes"),
                    )),
                    Err(e) => Ok(Self::err_json("net_loopback_failed", e.to_string())),
                }
            }
            "splitscreen_preview" => {
                let save_path = match Self::arg_str(&args, "savePath") {
                    Ok(v) => PathBuf::from(v),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let layout = Self::arg_opt_str(&args, "layout").unwrap_or("2h");
                let width = args
                    .get("width")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(640)
                    .clamp(64, 4096) as u32;
                let height = args
                    .get("height")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(360)
                    .clamp(64, 4096) as u32;
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Ok(Self::err_json(
                        "no_project",
                        "Call project_open or project_create first.",
                    ));
                };
                let target_path = if let Some(scene_rel) = Self::arg_opt_str(&args, "scene") {
                    match Self::resolve_project_rel_path(ws.root(), scene_rel) {
                        Ok(p) => p,
                        Err(e) => return Ok(Self::err_json("invalid_args", e)),
                    }
                } else {
                    ws.root().to_path_buf()
                };
                let runtime_bin = match ManagedWorker::resolve_zulvox_bin() {
                    Ok(p) => p,
                    Err(e) => return Ok(Self::err_json("splitscreen_failed", e)),
                };
                let root = ws.root().to_path_buf();
                drop(st);

                let mut cmd = tokio::process::Command::new(&runtime_bin);
                cmd.arg("run")
                    .arg(&target_path)
                    .arg("--project-root")
                    .arg(&root)
                    .arg("--offscreen")
                    .arg("--frames")
                    .arg("1")
                    .arg("--width")
                    .arg(width.to_string())
                    .arg("--height")
                    .arg(height.to_string())
                    .arg("--split-screen")
                    .arg(layout)
                    .arg("--screenshot")
                    .arg(&save_path);
                #[cfg(windows)]
                cmd.creation_flags(0x0800_0000);
                let out = match cmd.output().await {
                    Ok(o) => o,
                    Err(e) => {
                        return Ok(Self::err_json(
                            "splitscreen_failed",
                            format!("failed to invoke zulvox runtime: {e}"),
                        ));
                    }
                };
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    return Ok(Self::err_json(
                        "splitscreen_failed",
                        format!("offscreen split-screen render failed: {stderr}"),
                    ));
                }
                let players = match layout {
                    "4" | "4g" => 4,
                    "3" => 3,
                    _ => 2,
                };
                Ok(Self::ok_json(json!({
                    "ok": true,
                    "path": save_path.display().to_string(),
                    "layout": layout,
                    "players": players,
                    "width": width,
                    "height": height,
                })))
            }
            "export_sign_probe" => {
                let probe = probe_signing_tools();
                Ok(Self::ok_json(
                    serde_json::to_value(probe).expect("probe serializes"),
                ))
            }
            "export_sign_plan" => {
                let target_raw = match Self::arg_str(&args, "target") {
                    Ok(v) => v,
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let target = match target_raw.trim().to_ascii_lowercase().as_str() {
                    "windows" => ExportTarget::Windows,
                    "linux" => ExportTarget::Linux,
                    "macos" | "mac" | "darwin" => ExportTarget::Macos,
                    "android" => ExportTarget::Android,
                    "ios" => ExportTarget::Ios,
                    "web" => ExportTarget::Web,
                    other => {
                        return Ok(Self::err_json(
                            "invalid_args",
                            format!("unknown export target '{other}'"),
                        ));
                    }
                };
                let artifact_path = match Self::arg_str(&args, "artifactPath") {
                    Ok(v) => PathBuf::from(v),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                let cfg = SigningConfig {
                    target,
                    artifact_path,
                    identity: Self::arg_opt_str(&args, "identity").map(ToOwned::to_owned),
                    keystore: Self::arg_opt_str(&args, "keystore").map(PathBuf::from),
                    entitlements: Self::arg_opt_str(&args, "entitlements").map(PathBuf::from),
                    timestamp_url: Self::arg_opt_str(&args, "timestampUrl").map(ToOwned::to_owned),
                    apple_team_id: Self::arg_opt_str(&args, "appleTeamId").map(ToOwned::to_owned),
                    dry_run: args.get("dryRun").and_then(|v| v.as_bool()).unwrap_or(true),
                };
                match tokio::task::spawn_blocking(move || execute_signing_plan(&cfg)).await {
                    Ok(Ok(rep)) => Ok(Self::ok_json(
                        serde_json::to_value(rep).expect("signing report serializes"),
                    )),
                    Ok(Err(e)) => Ok(Self::err_json("sign_plan_failed", e.to_string())),
                    Err(e) => Ok(Self::err_json("sign_task_failed", e.to_string())),
                }
            }
            "export_verify_checksums" => {
                let dir_raw = match Self::arg_str(&args, "dir") {
                    Ok(v) => PathBuf::from(v),
                    Err(e) => return Ok(Self::err_json("invalid_args", e)),
                };
                match tokio::task::spawn_blocking(move || verify_release_checksums(&dir_raw)).await
                {
                    Ok(rep) => Ok(Self::ok_json(
                        serde_json::to_value(rep).expect("checksum report serializes"),
                    )),
                    Err(e) => Ok(Self::err_json("checksum_task_failed", e.to_string())),
                }
            }
            _ => Err(McpError::invalid_params(
                format!("unknown tool: {name}"),
                None,
            )),
        }
    }

    fn worker_err_response(err: String) -> CallToolResponse {
        if err.starts_with("queue_full:") {
            Self::err_json("queue_full", err)
        } else {
            Self::err_json("worker_error", err)
        }
    }

    async fn resolve_worker_arc(
        &self,
        session_id: Option<&str>,
    ) -> Result<Arc<ManagedWorker>, String> {
        let st = self.state.lock().await;
        let sid = session_id
            .or(st.active_worker.as_deref())
            .ok_or_else(|| "no active play session; call play.start first".to_string())?;
        st.workers
            .get(sid)
            .cloned()
            .ok_or_else(|| format!("session '{sid}' not found"))
    }

    async fn resolve_checked_worker(
        &self,
        session_id: Option<&str>,
        expected_session_id: Option<&str>,
        expected_tick: Option<u64>,
    ) -> Result<Arc<ManagedWorker>, Box<CallToolResponse>> {
        let worker = self
            .resolve_worker_arc(session_id)
            .await
            .map_err(|e| Box::new(Self::err_json("worker_error", e)))?;
        worker
            .check_ownership(expected_session_id, expected_tick)
            .await
            .map_err(|(code, msg)| Box::new(Self::err_json(code, msg)))?;
        Ok(worker)
    }

    async fn proxy_worker_raw(
        &self,
        session_id: Option<&str>,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value, String> {
        let worker = self.resolve_worker_arc(session_id).await?;
        worker.request(method, path, body).await
    }

    async fn proxy_worker(
        &self,
        session_id: Option<&str>,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> Result<CallToolResponse, McpError> {
        match self.proxy_worker_raw(session_id, method, path, body).await {
            Ok(v) => Ok(Self::ok_json(v)),
            Err(e) => Ok(Self::worker_err_response(e)),
        }
    }
    const INSTRUCTIONS: &'static str = "Zulvox AI-first 3D + 2D game engine MCP server. Start with project.create or project.open, \
edit scenes with scene.patch / entity.*, validate with critic.check, and test headlessly with play.start / play.step / play.query / critic.selftest. \
Use explain_search / explain_component / explain_rule or zulvox://docs/for-ai for schema details.";

    pub fn server_info_json(&self) -> Value {
        json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {
                "tools": { "listChanged": true },
                "resources": {},
            },
            "serverInfo": {
                "name": "zulvox-mcp",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "instructions": Self::INSTRUCTIONS,
        })
    }

    pub async fn handle_list_tools(&self) -> Value {
        let st = self.state.lock().await;
        let result = ListToolsResult::with_all_items(build_tool_list_with_separator(
            &st.enabled_toolsets,
            st.tool_separator,
        ));
        serde_json::to_value(result).expect("ListToolsResult serializes")
    }

    pub async fn handle_call_tool(&self, name: &str, args: Value) -> Value {
        let resp = match self.dispatch_tool(name, args).await {
            Ok(resp) => resp,
            Err(err) => Self::err_json("unknown_tool", err.message.to_string()),
        };
        match resp {
            CallToolResponse::Complete(result) => {
                serde_json::to_value(result).expect("CallToolResult serializes")
            }
            CallToolResponse::InputRequired(result) => {
                serde_json::to_value(result).expect("InputRequiredResult serializes")
            }
            CallToolResponse::Task(result) => {
                serde_json::to_value(result).expect("CreateTaskResult serializes")
            }
            _ => serde_json::to_value(CallToolResult::error(vec![ContentBlock::text(
                json!({
                    "error": {
                        "code": "unsupported_response",
                        "message": "unsupported tool response variant"
                    }
                })
                .to_string(),
            )]))
            .expect("CallToolResult serializes"),
        }
    }

    fn build_resources() -> Vec<Resource> {
        let r1 = Resource::new("zulvox://docs/for-ai", "Zulvox for AI")
            .with_description(
                "Auto-generated single-file reference for all components, assets, and rules.",
            )
            .with_mime_type("text/markdown");
        let r2 = Resource::new("zulvox://project/manifest", "Active Project Manifest")
            .with_description("Currently open project's zulvox.project.json.")
            .with_mime_type("application/json");
        let r3 = Resource::new("zulvox://scene/active", "Active Scene JSON")
            .with_description("Canonical JSON of the currently active scene.")
            .with_mime_type("application/json");
        let r4 = Resource::new("zulvox://docs/api.d.ts", "Zulvox @zulvox/api Declarations")
            .with_description("Canonical TypeScript declarations for QuickJS gameplay scripts.")
            .with_mime_type("text/typescript");
        let r5 = Resource::new("zulvox://docs/ui.d.ts", "Zulvox @zulvox/ui Declarations")
            .with_description(
                "Canonical TypeScript declarations for @zulvox/ui TSX HUD/menu components.",
            )
            .with_mime_type("text/typescript");
        let r6 = Resource::new(
            "zulvox://docs/shader-wgsl",
            "Zulvox Custom WGSL Shader Docs",
        )
        .with_description(
            "Canonical contract, SurfaceInput struct, sandbox restrictions, and templates for custom WGSL surface shaders.",
        )
        .with_mime_type("text/markdown");
        vec![r1, r2, r3, r4, r5, r6]
    }

    pub async fn handle_list_resources(&self) -> Value {
        let result = ListResourcesResult::with_all_items(Self::build_resources());
        serde_json::to_value(result).expect("ListResourcesResult serializes")
    }

    async fn read_resource_inner(&self, uri: &str) -> Result<ReadResourceResult, (i32, String)> {
        match uri {
            "zulvox://docs/api.d.ts" => {
                let text = render_api_dts().to_string();
                Ok(ReadResourceResult::new(vec![
                    ResourceContents::text(text, uri).with_mime_type("text/typescript"),
                ]))
            }
            "zulvox://docs/ui.d.ts" => {
                let text = render_ui_dts().to_string();
                Ok(ReadResourceResult::new(vec![
                    ResourceContents::text(text, uri).with_mime_type("text/typescript"),
                ]))
            }
            "zulvox://docs/shader-wgsl" => {
                let text = render_shader_wgsl_docs();
                Ok(ReadResourceResult::new(vec![
                    ResourceContents::text(text, uri).with_mime_type("text/markdown"),
                ]))
            }
            "zulvox://docs/for-ai" => {
                let text = render_for_ai_markdown();
                Ok(ReadResourceResult::new(vec![
                    ResourceContents::text(text, uri).with_mime_type("text/markdown"),
                ]))
            }
            "zulvox://project/manifest" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Err((-32602, "no project open".to_string()));
                };
                let text = serde_json::to_string_pretty(ws.manifest()).unwrap_or_default();
                Ok(ReadResourceResult::new(vec![
                    ResourceContents::text(text, uri).with_mime_type("application/json"),
                ]))
            }
            "zulvox://scene/active" => {
                let st = self.state.lock().await;
                let Some(ref ws) = st.workspace else {
                    return Err((-32602, "no project open".to_string()));
                };
                let doc = ws.read_scene(None).map_err(|e| (-32603, e.to_string()))?;
                let text = doc.to_canonical_json().unwrap_or_default();
                Ok(ReadResourceResult::new(vec![
                    ResourceContents::text(text, uri).with_mime_type("application/json"),
                ]))
            }
            _ => Err((-32602, format!("unknown resource URI: {uri}"))),
        }
    }

    pub async fn handle_read_resource(&self, uri: &str) -> Result<Value, (i32, String)> {
        let result = self.read_resource_inner(uri).await?;
        Ok(serde_json::to_value(result).expect("ReadResourceResult serializes"))
    }
}

impl ServerHandler for ZulvoxMcpServer {
    fn get_info(&self) -> ServerConfig {
        let caps = ServerCapabilities::builder()
            .enable_tools()
            .enable_tool_list_changed()
            .enable_resources()
            .build();
        ServerConfig::new(caps)
            .with_server_info(Implementation::new("zulvox-mcp", env!("CARGO_PKG_VERSION")))
            .with_instructions(Self::INSTRUCTIONS)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        let st = self.state.lock().await;
        Ok(ListToolsResult::with_all_items(
            build_tool_list_with_separator(&st.enabled_toolsets, st.tool_separator),
        ))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let args = request
            .arguments
            .map(Value::Object)
            .unwrap_or_else(|| json!({}));
        let before = self.state.lock().await.enabled_toolsets.len();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let ct_clone = context.ct.clone();
        let flag_clone = Arc::clone(&cancel_flag);
        let cancel_watcher = tokio::spawn(async move {
            ct_clone.cancelled().await;
            flag_clone.store(true, Ordering::Release);
        });
        let meta = McpCallMeta {
            cancelled: cancel_flag,
            peer: &context.peer,
            progress_token: context.meta.get_progress_token(),
        };
        let resp = self
            .dispatch_tool_with_context(&request.name, args, Some(meta))
            .await;
        cancel_watcher.abort();
        let resp = resp?;
        let after = self.state.lock().await.enabled_toolsets.len();
        if after > before {
            let _ = context.peer.notify_tool_list_changed().await;
        }
        Ok(resp)
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        Ok(ListResourcesResult::with_all_items(Self::build_resources()))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        self.read_resource_inner(request.uri.as_str())
            .await
            .map(Into::into)
            .map_err(|(code, msg)| {
                if code == -32603 {
                    McpError::internal_error(msg, None)
                } else {
                    McpError::invalid_params(msg, None)
                }
            })
    }
}

#[cfg(test)]
mod r1_mcp_queue_tests {
    use super::*;
    use crate::worker::WorkerHandshake;
    use axum::{
        Json, Router,
        extract::State,
        routing::{get, post},
    };
    use std::time::Duration;

    async fn spawn_mock_worker() -> (String, tokio::task::JoinHandle<()>) {
        let frame = Arc::new(AtomicU64::new(0));
        let app = Router::new()
            .route(
                "/frame",
                get(|State(f): State<Arc<AtomicU64>>| async move {
                    Json(json!(f.load(Ordering::Acquire)))
                }),
            )
            .route(
                "/step",
                post(
                    |State(f): State<Arc<AtomicU64>>, Json(body): Json<Value>| async move {
                        let ticks = body.get("ticks").and_then(|v| v.as_u64()).unwrap_or(1);
                        // Small async yield so concurrent cancellation tests can catch long chunked loops mid-flight.
                        tokio::time::sleep(Duration::from_millis(2)).await;
                        let new_frame = f.fetch_add(ticks, Ordering::AcqRel) + ticks;
                        Json(json!({ "frame": new_frame, "ticksStepped": ticks }))
                    },
                ),
            )
            .with_state(frame);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock worker");
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn tool_queue_bounds_return_queue_full_and_release_permits() {
        let server = ZulvoxMcpServer::new();
        assert_eq!(ZulvoxMcpServer::max_tool_queue_depth(), 64);

        let mut guards = Vec::new();
        for _ in 0..MAX_TOOL_QUEUE_DEPTH {
            guards.push(server.try_acquire_tool_slot().expect("permit available"));
        }
        assert_eq!(server.pending_tool_queue_depth(), 64);

        let overflow = server
            .handle_call_tool("explain_search", json!({ "query": "camera" }))
            .await;
        let text = overflow["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["error"]["code"], "queue_full");

        guards.pop();
        assert_eq!(server.pending_tool_queue_depth(), 63);
        let ok = server
            .handle_call_tool("explain_search", json!({ "query": "camera" }))
            .await;
        assert_ne!(ok["isError"], json!(true));
        assert_eq!(server.pending_tool_queue_depth(), 63);
    }

    #[tokio::test]
    async fn chunked_play_step_ownership_and_cancellation() {
        let (http_url, worker_srv) = spawn_mock_worker().await;

        let server = ZulvoxMcpServer::new();
        let worker = ManagedWorker::from_in_process_handshake(WorkerHandshake {
            api_version: "3.4.0".to_string(),
            session_id: "mcp_ses_1".to_string(),
            kind: "test".to_string(),
            nonce: "test-nonce".to_string(),
            http_url,
            ws_url: String::new(),
            pid: 1,
        });
        {
            let mut st = server.state.lock().await;
            st.active_worker = Some("mcp_ses_1".to_string());
            st.workers.insert("mcp_ses_1".to_string(), Arc::new(worker));
        }
        assert_eq!(
            server.worker_pending_queue_depth(Some("mcp_ses_1")).await,
            Some(0)
        );

        // Ownership mismatch checks: wrong expectedSessionId & wrong expectedTick.
        let bad_sid = server
            .handle_call_tool(
                "play_step",
                json!({ "ticks": 5, "expectedSessionId": "wrong_ses" }),
            )
            .await;
        let bad_sid_val: Value =
            serde_json::from_str(bad_sid["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(bad_sid_val["error"]["code"], "session_mismatch");

        let bad_tick = server
            .handle_call_tool("play_step", json!({ "ticks": 5, "expectedTick": 999 }))
            .await;
        let bad_tick_val: Value =
            serde_json::from_str(bad_tick["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(bad_tick_val["error"]["code"], "tick_mismatch");

        // Chunked step_many with expectedSessionId + expectedTick == 0.
        let chunked = server
            .handle_call_tool(
                "step_many",
                json!({
                    "ticks": 25,
                    "chunkSize": 10,
                    "expectedSessionId": "mcp_ses_1",
                    "expectedTick": 0
                }),
            )
            .await;
        let chunked_val: Value =
            serde_json::from_str(chunked["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(chunked_val["frame"], 25);
        assert_eq!(chunked_val["chunksExecuted"], 3);
        assert_eq!(chunked_val["cancelled"], false);
        assert_eq!(chunked_val["progress"]["completedTicks"], 25);

        // Mid-flight cancellation of chunked play_step.
        let srv_clone = server.clone();
        let step_handle = tokio::spawn(async move {
            srv_clone
                .handle_call_tool(
                    "play_step",
                    json!({
                        "ticks": 1000,
                        "chunkSize": 10,
                        "operationId": "cancel_op_1"
                    }),
                )
                .await
        });
        // Wait until operation registers, then cancel it.
        for _ in 0..50 {
            if server
                .step_operation_progress("cancel_op_1")
                .await
                .is_some()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert!(server.cancel_step_operation("cancel_op_1").await);
        let cancelled_res = step_handle.await.unwrap();
        let cancelled_val: Value =
            serde_json::from_str(cancelled_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(cancelled_val["cancelled"], true);
        assert!(
            cancelled_val["progress"]["completedTicks"]
                .as_u64()
                .unwrap()
                < 1000
        );

        worker_srv.abort();
    }
}
