//! Main `EditorApp` UI state, viewport camera, picking, gizmo commits, and Supervisor panels.

use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Instant;

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Frame, Layout, Margin, PointerButton, Pos2, Rect,
    RichText, ScrollArea, Sense, Stroke, TextEdit, TextureId, Ui, Vec2,
};
use glam::{EulerRot, Quat, Vec3};
use zulvox_contract::{
    Component, EntityDoc, EnvironmentConfig, GraphicsCapabilities, GraphicsQualityPreset,
    GraphicsSettings, MeshComponent, SceneDocument, SceneSpace, TransformDoc,
};
use zulvox_critic::{ValidationReport, validate_scene, validate_scene_ui};
use zulvox_playtest::{PlaytestConfig, PlaytestReport, run_playtest};
use zulvox_query::{CameraOverride, InspectRequest, resolve_camera_basis};
use zulvox_render::WgpuRenderer;
use zulvox_script::{QuickJsScriptEngine, ScriptConfig};
use zulvox_sim::{World, WorldSnapshot};
use zulvox_workspace::{
    JournalEntry, NoteEntry, PresenceEntry, PresenceHeartbeatRequest, PresenceKind, RevisionRecord,
    Workspace, WorkspaceServiceClient, WorkspaceServiceHandle, start_workspace_service,
};

use crate::browser::{
    AssetCatalogEntry, AssetCategory, BrowserDragPayload, viewport_uv_to_world_pos,
};
use crate::code_editor::CodeEditorState;
use crate::egui_wgpu::EguiWgpuPainter;
use crate::gizmo::{
    GizmoAxis, GizmoGeometry, GizmoMode, apply_gizmo_drag, draw_gizmo, pick_gizmo_axis,
    project_gizmo,
};
pub use crate::theme::apply_studio_theme;
use crate::theme::{
    ACCENT, ACCENT_DIM, AMBER, BG_CARD, BG_CARD_ALT, BG_INPUT, BG_PANEL, BG_WINDOW, BORDER,
    BORDER_SUBTLE, GREEN, GREEN_BG, RED, RED_BG, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, YELLOW,
    actor_style, card_frame, component_badge, finding_row, pill, pill_button, pill_with_tooltip,
    toolbar_toggle,
};

pub const VIEWPORT_TEX_ID: TextureId = TextureId::User(1);
pub const EDITOR_BG_COLOR: wgpu::Color = wgpu::Color {
    r: 0.003,
    g: 0.005,
    b: 0.015,
    a: 1.0,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorMode {
    Edit,
    Play,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    Entity,
    Environment,
    Graphics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupervisorTab {
    ActivityDiff,
    PresenceNotes,
    Diagnostics,
    AssetsPrefabs,
    CodeEditor,
}

#[derive(Debug, Clone)]
pub struct EditorConfig {
    pub project_dir: PathBuf,
    pub initial_selection: Option<String>,
    pub width: u32,
    pub height: u32,
    pub initial_inspector_tab: Option<InspectorTab>,
    pub initial_supervisor_tab: Option<SupervisorTab>,
    pub initial_code_file: Option<String>,
}

struct ViewportTarget {
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    size: [u32; 2],
}

pub struct EditorApp {
    pub workspace: Workspace,
    pub scene_doc: SceneDocument,
    pub world: World,
    edit_snapshot: Option<WorldSnapshot>,

    pub mode: EditorMode,
    pub gizmo_mode: GizmoMode,
    pub snap_enabled: bool,
    pub graphics_preset: Option<GraphicsQualityPreset>,
    applied_graphics_preset: Option<GraphicsQualityPreset>,
    pub(crate) graphics_override: Option<GraphicsSettings>,
    pub(crate) graphics_dirty: bool,
    pub(crate) cached_caps: Option<GraphicsCapabilities>,
    dxr_supported: bool,
    dxr_tooltip: String,
    gpu_caps_cached: bool,
    pub inspector_tab: InspectorTab,
    pub supervisor_tab: SupervisorTab,
    pub bottom_panel_expanded: bool,
    pub selected_entity: Option<String>,
    pub search_query: String,

    // v1.7.0 rich inspector, browser & code editor state.
    pub(crate) env_draft: EnvironmentConfig,
    pub(crate) env_dirty: bool,
    pub(crate) dirty_shader_reload: bool,
    pub(crate) dirty_temporal_reset: bool,
    pub(crate) add_component_key: String,
    pub(crate) asset_category: AssetCategory,
    pub(crate) asset_search: String,
    pub(crate) asset_catalog: Vec<AssetCatalogEntry>,
    pub(crate) active_drag: Option<BrowserDragPayload>,
    pub(crate) import_panel_open: bool,
    pub(crate) import_source_path: String,
    pub(crate) import_ground: bool,
    pub(crate) import_tools_status: zulvox_workspace::ImportToolsStatus,
    pub code_editor: CodeEditorState,

    // Orbit camera (Edit mode).
    pub(crate) orbit_target: Vec3,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    pub(crate) is_2d: bool,
    ortho_size: f32,

    // Viewport state & pending GPU pick.
    viewport_target: Option<ViewportTarget>,
    last_viewport_rect: Rect,
    pending_pick: Option<[f32; 2]>,

    // Gizmo interaction state.
    hovered_axis: Option<GizmoAxis>,
    dragging_axis: Option<GizmoAxis>,
    drag_start_transform: Option<TransformDoc>,
    drag_start_geom: Option<GizmoGeometry>,
    drag_accum: Vec2,

    // Inspector editing draft.
    pub(crate) draft_entity_id: Option<String>,
    pub(crate) pos_draft: [f32; 3],
    pub(crate) rot_deg_draft: [f32; 3],
    pub(crate) scale_draft: [f32; 3],

    // Supervisor state & optional live Workspace Service connection.
    pub(crate) activity_cache: Vec<JournalEntry>,
    pub(crate) selected_revision: Option<String>,
    pub(crate) revision_cache: Option<RevisionRecord>,
    pub(crate) notes_cache: Vec<NoteEntry>,
    pub(crate) note_draft: String,
    pub(crate) presence_entries: Vec<PresenceEntry>,
    pub(crate) presence_label: String,
    pub(crate) client_id: String,
    pub(crate) service_rt: Option<tokio::runtime::Runtime>,
    pub(crate) service_client: Option<WorkspaceServiceClient>,
    pub(crate) service_handle: Option<WorkspaceServiceHandle>,
    pub(crate) last_service_sync: Instant,
    pub(crate) status_toast: Option<(String, bool)>,

    // Validation & playtest.
    pub validation_report: ValidationReport,
    pub playtest_report: Option<PlaytestReport>,

    // Timing readout.
    pub fps_display: f32,
    pub(crate) sim_accum_s: f64,
    pub(crate) prop_counter: u32,
}

fn build_world(workspace: &Workspace, scene_doc: &SceneDocument) -> World {
    let mut world = World::from_scene(scene_doc.clone(), Some(workspace.manifest()), 42);
    if let Ok(engine) = QuickJsScriptEngine::new(
        Some(workspace.root().to_path_buf()),
        ScriptConfig::default(),
    ) {
        let _ = world.attach_script_engine(Box::new(engine));
    }
    world
}

fn compute_validation(
    scene_doc: &SceneDocument,
    workspace: &Workspace,
    world: &World,
) -> ValidationReport {
    let mut findings = validate_scene(
        scene_doc,
        Some(workspace.root()),
        Some(workspace.manifest()),
    )
    .findings;
    let bindings = world.ui_bindings();
    findings.extend(validate_scene_ui(scene_doc, &bindings, None).findings);
    ValidationReport::from_findings(findings)
}

fn read_revision_record(project_root: &Path, rev_id: &str) -> Option<RevisionRecord> {
    let path = project_root
        .join(".zulvox")
        .join("revisions")
        .join(rev_id)
        .join("revision.json");
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn clean_zero_f32(v: f32) -> f32 {
    if !v.is_finite() || v.abs() < 1e-4 {
        0.0
    } else {
        v
    }
}

pub(crate) fn quat_to_euler_deg(q: [f32; 4]) -> [f32; 3] {
    let quat = Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize();
    let (y, x, z) = quat.to_euler(EulerRot::YXZ);
    [
        clean_zero_f32(x.to_degrees()),
        clean_zero_f32(y.to_degrees()),
        clean_zero_f32(z.to_degrees()),
    ]
}

pub(crate) fn euler_deg_to_quat(deg: [f32; 3]) -> [f32; 4] {
    let q = Quat::from_euler(
        EulerRot::YXZ,
        deg[1].to_radians(),
        deg[0].to_radians(),
        deg[2].to_radians(),
    )
    .normalize();
    [q.x, q.y, q.z, q.w]
}

fn pick_default_selection(doc: &SceneDocument, requested: Option<&str>) -> Option<String> {
    if let Some(req) = requested
        && doc.entities.iter().any(|e| e.id == req)
    {
        return Some(req.to_string());
    }
    if let Some(e) = doc
        .entities
        .iter()
        .find(|e| e.components.contains_key("controller"))
    {
        return Some(e.id.clone());
    }
    if let Some(e) = doc
        .entities
        .iter()
        .find(|e| e.components.contains_key("mesh") || e.components.contains_key("sprite"))
    {
        return Some(e.id.clone());
    }
    doc.entities.first().map(|e| e.id.clone())
}

fn init_orbit_from_world(world: &World, is_2d: bool) -> (Vec3, f32, f32, f32, f32) {
    let basis = resolve_camera_basis(world, 1.0, None);
    let eye = Vec3::from_array(basis.eye);
    let target = Vec3::from_array(basis.target);
    let offset = eye - target;
    let dist = offset.length().max(2.0);
    if is_2d {
        return (target, 0.0, 0.0, dist, basis.ortho_size.max(4.0));
    }
    if offset.length() < 2.5 {
        // Fixed scene cameras store their look target 1m forward; project the orbit pivot
        // into the scene so Edit mode does not start behind behind-camera geometry.
        let fwd = (target - eye).normalize_or(Vec3::NEG_Z);
        let pivot = eye + fwd * 12.0;
        let yaw = (-fwd.x).atan2(-fwd.z) + 0.14;
        let pitch = (-fwd.y).clamp(-0.95, 0.95).asin().clamp(0.10, 0.45);
        return (pivot, yaw, pitch, 12.0, basis.ortho_size.max(4.0));
    }
    // Slight editorial 3/4 elevation offset when framing Edit mode so depth & gizmo read clearly.
    let yaw = offset.x.atan2(offset.z) + 0.28;
    let pitch = (offset.y / dist).clamp(-0.95, 0.95).asin().max(0.28);
    (
        target,
        yaw,
        pitch,
        dist.max(10.0),
        basis.ortho_size.max(4.0),
    )
}

impl EditorApp {
    pub fn open(config: EditorConfig) -> Result<Self, String> {
        let workspace = Workspace::open(&config.project_dir)
            .map_err(|e| format!("failed to open workspace: {e}"))?;
        let scene_doc = workspace
            .read_scene(None)
            .map_err(|e| format!("failed to read active scene: {e}"))?;
        let is_2d = scene_doc.meta.space == SceneSpace::TwoD;
        let world = build_world(&workspace, &scene_doc);
        let validation_report = compute_validation(&scene_doc, &workspace, &world);
        let selected_entity =
            pick_default_selection(&scene_doc, config.initial_selection.as_deref());
        let (orbit_target, orbit_yaw, orbit_pitch, orbit_distance, ortho_size) =
            init_orbit_from_world(&world, is_2d);

        let env_draft = scene_doc.meta.environment.clone().unwrap_or_default();
        let initial_inspector_tab = config.initial_inspector_tab.unwrap_or(InspectorTab::Entity);
        let initial_supervisor_tab = config
            .initial_supervisor_tab
            .unwrap_or(SupervisorTab::ActivityDiff);
        let initial_code_file = config.initial_code_file.clone();
        let expand_bottom = matches!(
            initial_supervisor_tab,
            SupervisorTab::AssetsPrefabs | SupervisorTab::CodeEditor
        ) || initial_code_file.is_some();

        let mut app = Self {
            workspace,
            scene_doc,
            world,
            edit_snapshot: None,
            mode: EditorMode::Edit,
            gizmo_mode: GizmoMode::Translate,
            snap_enabled: false,
            graphics_preset: None,
            applied_graphics_preset: None,
            graphics_override: None,
            graphics_dirty: false,
            cached_caps: None,
            dxr_supported: false,
            dxr_tooltip: "Initializing GPU adapter...".to_string(),
            gpu_caps_cached: false,
            inspector_tab: initial_inspector_tab,
            supervisor_tab: initial_supervisor_tab,
            bottom_panel_expanded: expand_bottom,
            selected_entity,
            search_query: String::new(),
            env_draft,
            env_dirty: false,
            dirty_shader_reload: false,
            dirty_temporal_reset: false,
            add_component_key: "light".to_string(),
            asset_category: AssetCategory::All,
            asset_search: String::new(),
            asset_catalog: Vec::new(),
            active_drag: None,
            import_panel_open: false,
            import_source_path: String::new(),
            import_ground: false,
            import_tools_status: zulvox_workspace::probe_import_tools(),
            code_editor: CodeEditorState::default(),
            orbit_target,
            orbit_yaw,
            orbit_pitch,
            orbit_distance,
            is_2d,
            ortho_size,
            viewport_target: None,
            last_viewport_rect: Rect::from_min_size(
                Pos2::new(232.0, 40.0),
                Vec2::new(
                    (config.width as f32 - 540.0).max(200.0),
                    (config.height as f32 - 212.0).max(160.0),
                ),
            ),
            pending_pick: None,
            hovered_axis: None,
            dragging_axis: None,
            drag_start_transform: None,
            drag_start_geom: None,
            drag_accum: Vec2::ZERO,
            draft_entity_id: None,
            pos_draft: [0.0; 3],
            rot_deg_draft: [0.0; 3],
            scale_draft: [1.0; 3],
            activity_cache: Vec::new(),
            selected_revision: None,
            revision_cache: None,
            notes_cache: Vec::new(),
            note_draft: String::new(),
            presence_entries: Vec::new(),
            presence_label: "local".to_string(),
            client_id: format!("editor_{}", uuid::Uuid::new_v4().simple()),
            service_rt: None,
            service_client: None,
            service_handle: None,
            last_service_sync: Instant::now(),
            status_toast: None,
            validation_report,
            playtest_report: None,
            fps_display: 60.0,
            sim_accum_s: 0.0,
            prop_counter: 1,
        };
        app.refresh_supervisor_caches();
        app.refresh_asset_browser();
        app.sync_inspector_draft();
        if let Some(ref code_path) = initial_code_file {
            let _ = app.open_code_file(code_path);
        }
        Ok(app)
    }

    pub fn last_viewport_rect(&self) -> Rect {
        self.last_viewport_rect
    }

    pub fn has_service(&self) -> bool {
        self.service_client.is_some()
    }

    /// Discovers an active `.zulvox/service.json` daemon or starts an embedded loopback
    /// Workspace Service, then announces `human-editor` presence.
    pub fn connect_or_start_service(&mut self) {
        if self.service_client.is_some() {
            return;
        }
        let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
        else {
            return;
        };
        let root = self.workspace.root().to_path_buf();
        let discovered = rt.block_on(WorkspaceServiceClient::discover(&root));
        let (client, handle) = if let Some(c) = discovered {
            (c, None)
        } else {
            let bind_ip = IpAddr::from([127, 0, 0, 1]);
            match rt.block_on(start_workspace_service(root, bind_ip, 0)) {
                Ok(h) => {
                    let c = WorkspaceServiceClient::from_url(h.discovery.http_url.clone());
                    (c, Some(h))
                }
                Err(e) => {
                    self.set_status(format!("Service offline: {e}"), true);
                    return;
                }
            }
        };
        self.presence_label = if handle.is_some() {
            "embedded".to_string()
        } else {
            "connected".to_string()
        };
        self.service_rt = Some(rt);
        self.service_client = Some(client);
        self.service_handle = handle;
        self.sync_service_now();
    }

    /// Sends a heartbeat and refreshes presence/activity/notes if >= 2s elapsed.
    pub fn poll_service_sync(&mut self) {
        if self.service_client.is_some() && self.last_service_sync.elapsed().as_secs_f32() >= 2.0 {
            self.sync_service_now();
        }
    }

    fn sync_service_now(&mut self) {
        self.last_service_sync = Instant::now();
        let (Some(rt), Some(client)) = (self.service_rt.as_ref(), self.service_client.as_ref())
        else {
            return;
        };
        let req = PresenceHeartbeatRequest {
            client_id: self.client_id.clone(),
            kind: PresenceKind::HumanEditor,
            name: "Supervisor Editor".to_string(),
            active_scene: Some(self.workspace.active_scene_path().to_string()),
            selected_entity: self.selected_entity.clone(),
            status: match self.mode {
                EditorMode::Edit => "editing".to_string(),
                EditorMode::Play => "playing".to_string(),
                EditorMode::Paused => "paused".to_string(),
            },
        };
        if let Ok(resp) = rt.block_on(client.heartbeat(&req)) {
            self.presence_entries = resp.entries;
        }
        if let Ok(act) = rt.block_on(client.activity(40)) {
            self.activity_cache = act.entries;
            if self.selected_revision.is_none()
                || !self
                    .activity_cache
                    .iter()
                    .any(|e| Some(&e.revision_id) == self.selected_revision.as_ref())
            {
                self.selected_revision = self.activity_cache.first().map(|e| e.revision_id.clone());
            }
        }
        if let Some(ref rev_id) = self.selected_revision
            && let Ok(rec) = rt.block_on(client.revision(rev_id))
        {
            self.revision_cache = Some(rec);
        }
        if let Ok(notes) = rt.block_on(client.notes(40)) {
            self.notes_cache = notes.entries;
        }
    }

    pub fn orbit_camera_override(&self) -> CameraOverride {
        if self.is_2d {
            CameraOverride {
                eye: [
                    self.orbit_target.x,
                    self.orbit_target.y,
                    self.orbit_distance.max(5.0),
                ],
                target: [self.orbit_target.x, self.orbit_target.y, 0.0],
                fov_deg: None,
                ortho_size: Some(self.ortho_size.max(2.0)),
            }
        } else {
            let cp = self.orbit_pitch.cos();
            let eye = self.orbit_target
                + Vec3::new(
                    self.orbit_yaw.sin() * cp,
                    self.orbit_pitch.sin(),
                    self.orbit_yaw.cos() * cp,
                ) * self.orbit_distance.max(1.5);
            CameraOverride {
                eye: eye.to_array(),
                target: self.orbit_target.to_array(),
                fov_deg: Some(54.0),
                ortho_size: None,
            }
        }
    }

    pub fn active_camera_override(&self) -> Option<CameraOverride> {
        if self.mode == EditorMode::Edit {
            Some(self.orbit_camera_override())
        } else {
            None
        }
    }

    pub fn refresh_supervisor_caches(&mut self) {
        self.activity_cache = self.workspace.activity(40, None).unwrap_or_default();
        self.notes_cache = self.workspace.read_notes(40).unwrap_or_default();
        if self.selected_revision.is_none()
            || !self
                .activity_cache
                .iter()
                .any(|e| Some(&e.revision_id) == self.selected_revision.as_ref())
        {
            self.selected_revision = self.activity_cache.first().map(|e| e.revision_id.clone());
        }
        self.revision_cache = self.selected_revision.as_deref().and_then(|id| {
            self.workspace
                .read_revision(id)
                .ok()
                .or_else(|| read_revision_record(self.workspace.root(), id))
        });
    }

    pub(crate) fn reload_scene_from_disk(&mut self) {
        if let Ok(doc) = self.workspace.read_scene(None) {
            self.scene_doc = doc;
            self.env_draft = self.scene_doc.meta.environment.clone().unwrap_or_default();
            self.env_dirty = false;
            self.world = build_world(&self.workspace, &self.scene_doc);
            self.edit_snapshot = None;
            self.mode = EditorMode::Edit;
            self.validation_report =
                compute_validation(&self.scene_doc, &self.workspace, &self.world);
            if let Some(ref sel) = self.selected_entity
                && !self.scene_doc.entities.iter().any(|e| &e.id == sel)
            {
                self.selected_entity = pick_default_selection(&self.scene_doc, None);
            }
            self.sync_inspector_draft();
            self.dirty_temporal_reset = true;
        }
        self.refresh_supervisor_caches();
        self.refresh_asset_browser();
    }

    pub(crate) fn reload_script_engine(&mut self) {
        let mut new_world = build_world(&self.workspace, &self.scene_doc);
        new_world.entities = self.world.entities.clone();
        self.world = new_world;
        self.validation_report = compute_validation(&self.scene_doc, &self.workspace, &self.world);
    }

    pub fn commit_entity_component(
        &mut self,
        entity_id: &str,
        key: &str,
        comp: Component,
    ) -> Result<String, String> {
        let val = comp.inner_value();
        let summary = format!("Updated component '{key}' on '{entity_id}'");
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.entity_set_component(
                None,
                entity_id,
                key,
                val,
                "human",
                Some(&summary),
            ))
        } else {
            self.workspace
                .entity_set_component("human", None, entity_id, key, val, Some(&summary))
        };
        match res {
            Ok(outcome) => {
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.set_status(format!("Committed {key} ({})", outcome.revision_id), false);
                Ok(outcome.revision_id)
            }
            Err(e) => {
                let msg = format!("Commit {key} failed: {e}");
                self.set_status(msg.clone(), true);
                Err(msg)
            }
        }
    }

    pub fn remove_entity_component(
        &mut self,
        entity_id: &str,
        key: &str,
    ) -> Result<String, String> {
        let summary = format!("Removed component '{key}' from '{entity_id}'");
        let res =
            self.workspace
                .entity_remove_component("human", None, entity_id, key, Some(&summary));
        match res {
            Ok(outcome) => {
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.set_status(format!("Removed {key} ({})", outcome.revision_id), false);
                Ok(outcome.revision_id)
            }
            Err(e) => {
                let msg = format!("Remove {key} failed: {e}");
                self.set_status(msg.clone(), true);
                Err(msg)
            }
        }
    }

    pub fn commit_environment(&mut self, env: EnvironmentConfig) -> Result<String, String> {
        let res = self.workspace.set_scene_environment(
            "human",
            None,
            env,
            Some("Updated scene environment"),
        );
        match res {
            Ok(outcome) => {
                self.selected_revision = Some(outcome.revision_id.clone());
                self.env_dirty = false;
                self.reload_scene_from_disk();
                self.dirty_temporal_reset = true;
                self.set_status(format!("Committed env ({})", outcome.revision_id), false);
                Ok(outcome.revision_id)
            }
            Err(e) => {
                let msg = format!("Environment commit failed: {e}");
                self.set_status(msg.clone(), true);
                Err(msg)
            }
        }
    }

    fn sync_inspector_draft(&mut self) {
        if self.draft_entity_id != self.selected_entity {
            self.draft_entity_id = self.selected_entity.clone();
            if let Some(ref id) = self.selected_entity
                && let Some(ent) = self.world.entities.get(id)
            {
                self.pos_draft = ent.transform.position;
                self.rot_deg_draft = quat_to_euler_deg(ent.transform.rotation);
                self.scale_draft = ent.transform.scale;
            }
        }
    }

    fn force_sync_draft_from_world(&mut self) {
        if let Some(ref id) = self.selected_entity
            && let Some(ent) = self.world.entities.get(id)
        {
            self.pos_draft = ent.transform.position;
            self.rot_deg_draft = quat_to_euler_deg(ent.transform.rotation);
            self.scale_draft = ent.transform.scale;
        }
    }

    pub fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_toast = Some((msg.into(), is_error));
    }

    pub fn tick_playback(&mut self, dt_s: f64) {
        if self.mode != EditorMode::Play {
            return;
        }
        let fixed_dt = self.world.clock.fixed_dt.max(1.0 / 240.0);
        self.sim_accum_s = (self.sim_accum_s + dt_s.min(0.1)).min(0.25);
        while self.sim_accum_s >= fixed_dt {
            self.world.step_tick();
            self.sim_accum_s -= fixed_dt;
        }
    }

    fn enter_play(&mut self) {
        if self.mode == EditorMode::Edit {
            self.edit_snapshot = self.world.snapshot().ok();
            self.sim_accum_s = 0.0;
        }
        self.mode = EditorMode::Play;
        self.dragging_axis = None;
    }

    fn pause_play(&mut self) {
        if self.mode == EditorMode::Play {
            self.mode = EditorMode::Paused;
        }
    }

    fn return_to_edit(&mut self) {
        if let Some(snap) = self.edit_snapshot.take() {
            let _ = self.world.restore(&snap);
        }
        self.mode = EditorMode::Edit;
        self.sim_accum_s = 0.0;
        self.force_sync_draft_from_world();
    }

    fn step_once(&mut self) {
        if self.mode == EditorMode::Edit {
            self.edit_snapshot = self.world.snapshot().ok();
        }
        self.world.step_tick();
        self.mode = EditorMode::Paused;
        self.force_sync_draft_from_world();
    }

    pub(crate) fn commit_entity_transform(
        &mut self,
        entity_id: &str,
        transform: TransformDoc,
        summary: &str,
    ) {
        let Some(idx) = self
            .scene_doc
            .entities
            .iter()
            .position(|e| e.id == entity_id)
        else {
            return;
        };
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.set_entity_transform(None, entity_id, transform, "human", summary))
        } else {
            self.workspace
                .set_entity_transform(None, entity_id, transform, "human", summary)
        };
        match res {
            Ok(outcome) => {
                self.scene_doc.entities[idx].transform = transform;
                if let Some(ent) = self.world.entities.get_mut(entity_id) {
                    ent.prev_transform = transform;
                    ent.transform = transform;
                }
                self.validation_report =
                    compute_validation(&self.scene_doc, &self.workspace, &self.world);
                self.selected_revision = Some(outcome.revision_id.clone());
                self.refresh_supervisor_caches();
                self.force_sync_draft_from_world();
                self.set_status(format!("Committed {}", outcome.revision_id), false);
            }
            Err(e) => {
                self.set_status(format!("Patch failed: {e}"), true);
            }
        }
    }

    fn add_prop_entity(&mut self) {
        let id = loop {
            let candidate = format!("prop_{}", self.prop_counter);
            self.prop_counter += 1;
            if self.scene_doc.entity(&candidate).is_none() {
                break candidate;
            }
        };
        let mut ent = EntityDoc::new(id.clone(), format!("Prop {id}"));
        ent.tags.push("prop".to_string());
        let pos = [
            self.orbit_target.x,
            self.orbit_target.y + 0.5,
            self.orbit_target.z,
        ];
        ent.transform.position = pos;
        ent.components.insert(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: Some("#38bdf8".to_string()),
            cast_shadow: true,
            receive_shadow: true,
            shader: None,
            shader_params: std::collections::BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
            normal_scale: None,
            emissive: None,
            emissive_strength: None,
        }));
        let summary = format!("Added prop '{id}'");
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.entity_add(None, &ent, "human", Some(&summary)))
        } else {
            self.workspace
                .entity_add("human", None, ent, Some(&summary))
        };
        match res {
            Ok(outcome) => {
                self.selected_entity = Some(id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.set_status(format!("Added '{id}' ({})", outcome.revision_id), false);
            }
            Err(e) => self.set_status(format!("Add prop failed: {e}"), true),
        }
    }

    fn delete_selected_entity(&mut self) {
        let Some(id) = self.selected_entity.clone() else {
            return;
        };
        let summary = format!("Deleted entity '{id}'");
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.entity_delete(None, &id, "human", Some(&summary)))
        } else {
            self.workspace
                .entity_delete("human", None, &id, Some(&summary))
        };
        match res {
            Ok(outcome) => {
                self.selected_revision = Some(outcome.revision_id.clone());
                self.selected_entity = None;
                self.reload_scene_from_disk();
                self.set_status(format!("Deleted '{id}' ({})", outcome.revision_id), false);
            }
            Err(e) => self.set_status(format!("Delete failed: {e}"), true),
        }
    }

    fn run_scene_playtest(&mut self) {
        let mut test_world = build_world(&self.workspace, &self.scene_doc);
        let report = run_playtest(&mut test_world, &PlaytestConfig::default());
        let summary = format!(
            "Playtest {}: {}/{} goals in {}t",
            if report.ok { "PASS" } else { "FAIL" },
            report.goals_reached.len(),
            report.goals_total,
            report.ticks
        );
        self.set_status(summary, !report.ok);
        self.playtest_report = Some(report);
        self.supervisor_tab = SupervisorTab::Diagnostics;
    }

    fn revert_revision(&mut self, rev_id: &str) {
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.revert(rev_id, "human"))
                .map(|r| r.revision_id)
        } else {
            self.workspace.revert("human", rev_id)
        };
        match res {
            Ok(new_rev) => {
                self.selected_revision = Some(new_rev.clone());
                self.reload_scene_from_disk();
                self.set_status(format!("Reverted {rev_id} -> {new_rev}"), false);
            }
            Err(e) => self.set_status(format!("Revert failed: {e}"), true),
        }
    }

    /// Renders the live 3D/2D `World` into the offscreen viewport texture registered as `TextureId::User(1)`
    /// and fulfills any pending click-to-pick request.
    pub fn render_viewport(
        &mut self,
        renderer: &mut WgpuRenderer,
        painter: &mut EguiWgpuPainter,
        pixels_per_point: f32,
    ) {
        if self.dirty_shader_reload {
            renderer.invalidate_custom_shaders();
            self.dirty_shader_reload = false;
            self.dirty_temporal_reset = true;
        }
        if self.graphics_dirty || self.applied_graphics_preset != self.graphics_preset {
            let next_override = if self.graphics_dirty {
                self.graphics_override.clone()
            } else {
                let ov = self.graphics_preset.map(GraphicsSettings::from_preset);
                self.graphics_override = ov.clone();
                ov
            };
            let caps = renderer.set_graphics_settings(next_override);
            self.applied_graphics_preset = self.graphics_preset;
            self.graphics_dirty = false;
            self.dxr_supported = caps.dxr_inline_rt;
            self.dxr_tooltip = format_dxr_tooltip(&caps);
            self.cached_caps = Some(caps);
            self.gpu_caps_cached = true;
        } else if !self.gpu_caps_cached {
            let caps = renderer.graphics_capabilities();
            self.dxr_supported = caps.dxr_inline_rt;
            self.dxr_tooltip = format_dxr_tooltip(&caps);
            self.cached_caps = Some(caps);
            self.gpu_caps_cached = true;
        }
        if self.dirty_temporal_reset {
            renderer.reset_temporal_caches();
            self.dirty_temporal_reset = false;
        }

        let ppp = pixels_per_point.max(0.5);
        let vw = (self.last_viewport_rect.width() * ppp).round().max(64.0) as u32;
        let vh = (self.last_viewport_rect.height() * ppp).round().max(64.0) as u32;

        let needs_alloc = self
            .viewport_target
            .as_ref()
            .is_none_or(|t| t.size != [vw, vh]);
        if needs_alloc {
            let device = renderer.device();
            let color_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-editor-viewport-color"),
                size: wgpu::Extent3d {
                    width: vw,
                    height: vh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-editor-viewport-depth"),
                size: wgpu::Extent3d {
                    width: vw,
                    height: vh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            painter.register_external_texture(device, VIEWPORT_TEX_ID, &color_view);
            self.viewport_target = Some(ViewportTarget {
                _color_tex: color_tex,
                color_view,
                _depth_tex: depth_tex,
                depth_view,
                size: [vw, vh],
            });
        }

        let cam_override = self.active_camera_override();
        if let Some(ref target) = self.viewport_target {
            renderer.render_to_view_with_camera(
                &self.world,
                &target.color_view,
                &target.depth_view,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                target.size[0],
                target.size[1],
                1.0,
                cam_override.as_ref(),
            );
        }

        if let Some([nx, ny]) = self.pending_pick.take() {
            let pick_w = 320u32;
            let pick_h = ((pick_w as f32) * (vh as f32 / vw.max(1) as f32))
                .round()
                .clamp(90.0, 320.0) as u32;
            let px = (nx * pick_w as f32).round().clamp(0.0, (pick_w - 1) as f32) as u32;
            let py = (ny * pick_h as f32).round().clamp(0.0, (pick_h - 1) as f32) as u32;
            let req = InspectRequest {
                width: Some(pick_w),
                height: Some(pick_h),
                alpha: Some(1.0),
                camera: cam_override,
                focus: Vec::new(),
                pick: Some([px, py]),
            };
            if let Ok(report) = renderer.inspect(&self.world, &req)
                && let Some(hit) = report.pixel_pick.and_then(|p| p.entity_id)
            {
                self.selected_entity = Some(hit);
                self.sync_inspector_draft();
            }
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.sync_inspector_draft();

        // Top Toolbar.
        egui::Panel::top("zulvox_top_toolbar")
            .resizable(false)
            .exact_size(40.0)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(10, 6))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| self.draw_top_toolbar(ui));

        // Bottom Supervisor Panel.
        let bottom_default = if self.bottom_panel_expanded {
            296.0
        } else {
            172.0
        };
        egui::Panel::bottom("zulvox_supervisor_panel")
            .resizable(true)
            .exact_size(bottom_default)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(10, 6))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| self.draw_supervisor_panel(ui));

        // Left Hierarchy Panel.
        egui::Panel::left("zulvox_hierarchy_panel")
            .resizable(true)
            .default_size(232.0)
            .min_size(180.0)
            .max_size(340.0)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(8, 8))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| self.draw_hierarchy_panel(ui));

        // Right Inspector Panel.
        egui::Panel::right("zulvox_inspector_panel")
            .resizable(true)
            .default_size(308.0)
            .min_size(250.0)
            .max_size(420.0)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(10, 8))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| self.draw_inspector_panel(ui));

        // Center Live Viewport.
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_WINDOW).inner_margin(Margin::same(0)))
            .show(ui, |ui| self.draw_viewport_panel(ui));
    }

    fn draw_top_toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            // Brand mark.
            let brand_frame = Frame::new()
                .fill(ACCENT_DIM)
                .stroke(Stroke::new(1.0, ACCENT))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(7, 2));
            brand_frame.show(ui, |ui| {
                ui.label(
                    RichText::new("ZULVOX")
                        .color(Color32::WHITE)
                        .strong()
                        .size(11.5),
                );
            });
            ui.label(
                RichText::new(&self.scene_doc.meta.name)
                    .color(TEXT_PRIMARY)
                    .strong()
                    .size(12.0),
            );
            ui.separator();

            // Mode controls.
            if toolbar_toggle(ui, "Edit", self.mode == EditorMode::Edit, ACCENT) {
                self.return_to_edit();
            }
            if toolbar_toggle(ui, "Play", self.mode == EditorMode::Play, GREEN) {
                self.enter_play();
            }
            if toolbar_toggle(ui, "Pause", self.mode == EditorMode::Paused, AMBER) {
                self.pause_play();
            }
            if ui.button(RichText::new("Step").size(11.5)).clicked() {
                self.step_once();
            }
            ui.separator();

            // Gizmo mode toggles.
            if toolbar_toggle(ui, "Move", self.gizmo_mode == GizmoMode::Translate, ACCENT) {
                self.gizmo_mode = GizmoMode::Translate;
            }
            if toolbar_toggle(ui, "Rotate", self.gizmo_mode == GizmoMode::Rotate, ACCENT) {
                self.gizmo_mode = GizmoMode::Rotate;
            }
            if toolbar_toggle(ui, "Scale", self.gizmo_mode == GizmoMode::Scale, ACCENT) {
                self.gizmo_mode = GizmoMode::Scale;
            }
            if toolbar_toggle(ui, "Snap", self.snap_enabled, YELLOW) {
                self.snap_enabled = !self.snap_enabled;
            }
            ui.separator();

            // Graphics preset selector + live DXR capability pill.
            egui::ComboBox::from_id_salt("zulvox_graphics_preset")
                .selected_text(
                    RichText::new(graphics_preset_label(self.graphics_preset)).size(11.0),
                )
                .width(68.0)
                .show_ui(ui, |ui| {
                    for (value, label) in [
                        (None, "Scene"),
                        (Some(GraphicsQualityPreset::Low), "Low"),
                        (Some(GraphicsQualityPreset::Medium), "Medium"),
                        (Some(GraphicsQualityPreset::High), "High"),
                        (Some(GraphicsQualityPreset::Ultra), "Ultra"),
                    ] {
                        ui.selectable_value(&mut self.graphics_preset, value, label);
                    }
                })
                .response
                .on_hover_text("Graphics quality preset (Scene default or override)");

            let (dxr_text, dxr_bg, dxr_border, dxr_fg) = if self.dxr_supported {
                ("DXR 1.1", GREEN_BG, GREEN, GREEN)
            } else {
                ("SW", BG_CARD, BORDER, TEXT_MUTED)
            };
            pill_with_tooltip(ui, dxr_text, dxr_bg, dxr_border, dxr_fg, &self.dxr_tooltip);

            // Right side status pills.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!(
                        "{:.0} FPS | {} Hz",
                        self.fps_display, self.world.clock.tick_rate
                    ))
                    .monospace()
                    .color(TEXT_MUTED)
                    .size(11.0),
                );

                let head = self.workspace.head_revision().unwrap_or("rev_uncommitted");
                pill(ui, head, BG_CARD, BORDER, TEXT_PRIMARY);

                if ui
                    .button(RichText::new("Playtest").color(Color32::WHITE).size(11.5))
                    .clicked()
                {
                    self.run_scene_playtest();
                }

                let err_count = self.validation_report.errors;
                let (v_label, v_bg, v_fg, v_border) = if err_count == 0 {
                    ("Validate: 0 errors".to_string(), GREEN_BG, GREEN, GREEN)
                } else {
                    (format!("Validate: {err_count} err"), RED_BG, RED, RED)
                };
                if pill_button(ui, &v_label, v_bg, v_border, v_fg) {
                    self.supervisor_tab = SupervisorTab::Diagnostics;
                }
            });
        });
    }

    fn draw_hierarchy_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("SCENE HIERARCHY")
                    .color(TEXT_MUTED)
                    .strong()
                    .size(10.5),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{}", self.scene_doc.entities.len()))
                        .monospace()
                        .color(ACCENT)
                        .size(10.5),
                );
            });
        });
        ui.add_space(4.0);

        ui.add(
            TextEdit::singleline(&mut self.search_query)
                .hint_text("Filter entities...")
                .desired_width(f32::INFINITY),
        );
        ui.add_space(4.0);

        let query = self.search_query.trim().to_ascii_lowercase();
        let footer_h = 34.0;
        let list_h = (ui.available_height() - footer_h).max(60.0);

        let mut clicked_id: Option<String> = None;
        ScrollArea::vertical()
            .max_height(list_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for ent in &self.scene_doc.entities {
                    if !query.is_empty()
                        && !ent.id.to_ascii_lowercase().contains(&query)
                        && !ent.name.to_ascii_lowercase().contains(&query)
                        && !ent
                            .tags
                            .iter()
                            .any(|t| t.to_ascii_lowercase().contains(&query))
                    {
                        continue;
                    }
                    let selected = self.selected_entity.as_deref() == Some(ent.id.as_str());
                    let row_bg = if selected {
                        Color32::from_rgb(0x16, 0x33, 0x52)
                    } else {
                        Color32::TRANSPARENT
                    };
                    let row_stroke = if selected {
                        Stroke::new(1.0, ACCENT)
                    } else {
                        Stroke::NONE
                    };
                    let resp = Frame::new()
                        .fill(row_bg)
                        .stroke(row_stroke)
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(6, 3))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(&ent.id)
                                        .color(if selected {
                                            Color32::WHITE
                                        } else {
                                            TEXT_PRIMARY
                                        })
                                        .monospace()
                                        .size(11.0),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    // Show up to 2 crisp component badges.
                                    for (key, _) in ent.components.iter().take(2) {
                                        let (tag, col) = component_badge(key);
                                        let bg = Color32::from_rgba_unmultiplied(
                                            col.r(),
                                            col.g(),
                                            col.b(),
                                            32,
                                        );
                                        pill(ui, tag, bg, col, col);
                                    }
                                });
                            });
                        })
                        .response
                        .interact(Sense::click());
                    if resp.clicked() {
                        clicked_id = Some(ent.id.clone());
                    }
                }
            });
        if let Some(id) = clicked_id {
            self.selected_entity = Some(id);
            self.sync_inspector_draft();
        }

        ui.add_space(4.0);
        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .button(RichText::new("+ Prop").color(ACCENT).size(11.0))
                .clicked()
            {
                self.add_prop_entity();
            }
            if ui
                .button(RichText::new("+ Light").color(YELLOW).size(11.0))
                .clicked()
            {
                self.add_light_entity();
            }
            let can_del = self.selected_entity.is_some();
            if ui
                .add_enabled(
                    can_del,
                    egui::Button::new(RichText::new("Delete").color(RED).size(11.0)),
                )
                .clicked()
            {
                self.delete_selected_entity();
            }
        });
    }

    fn draw_viewport_panel(&mut self, ui: &mut Ui) {
        let rect = ui.available_rect_before_wrap();
        self.last_viewport_rect = rect;
        let response = ui.allocate_rect(rect, Sense::click_and_drag());

        // Draw live rendered 3D/2D scene texture filling viewport.
        if self.viewport_target.is_some() {
            ui.painter().image(
                VIEWPORT_TEX_ID,
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            ui.painter().rect_filled(rect, 0.0, BG_WINDOW);
            ui.painter().text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Initializing Viewport...",
                FontId::proportional(14.0),
                TEXT_MUTED,
            );
        }

        // Project & render gizmo in Edit mode.
        let cam_override = self.active_camera_override();
        let cam_basis = resolve_camera_basis(&self.world, 1.0, cam_override.as_ref());
        let vp_painter = ui.painter().with_clip_rect(rect);

        let selected_geom = if self.mode == EditorMode::Edit {
            self.selected_entity.as_deref().and_then(|id| {
                let ent = self.world.entities.get(id)?;
                Some((
                    id.to_string(),
                    ent.transform,
                    project_gizmo(&cam_basis, ent.transform.position, rect),
                ))
            })
        } else {
            None
        };

        // Handle pointer input inside viewport.
        if self.mode == EditorMode::Edit {
            let pointer_pos = response.hover_pos();
            if self.dragging_axis.is_none() {
                self.hovered_axis = pointer_pos.and_then(|pos| {
                    let (_, _, geom) = selected_geom.as_ref()?;
                    pick_gizmo_axis(geom, self.gizmo_mode, pos, 11.0)
                });
            }

            // Orbit camera: right-drag or Alt+left-drag.
            let alt_down = ui.input(|i| i.modifiers.alt);
            if response.dragged_by(PointerButton::Secondary)
                || (alt_down && response.dragged_by(PointerButton::Primary))
            {
                let d = response.drag_delta();
                self.orbit_yaw -= d.x * 0.008;
                self.orbit_pitch = (self.orbit_pitch + d.y * 0.008).clamp(-1.35, 1.35);
            } else if response.dragged_by(PointerButton::Middle) {
                let d = response.drag_delta();
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let scale = self.orbit_distance * 0.0025;
                self.orbit_target -= right * (d.x * scale);
                self.orbit_target.y += d.y * scale;
            }

            // Zoom with wheel when hovered.
            if response.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.01 {
                    if self.is_2d {
                        self.ortho_size =
                            (self.ortho_size * (1.0 - scroll * 0.0015)).clamp(2.0, 60.0);
                    } else {
                        self.orbit_distance =
                            (self.orbit_distance * (1.0 - scroll * 0.0018)).clamp(2.0, 90.0);
                    }
                }
            }

            // Start / update / commit Gizmo drag on primary pointer.
            if response.drag_started_by(PointerButton::Primary)
                && !alt_down
                && let Some(axis) = self.hovered_axis
                && let Some((_, start_t, geom)) = &selected_geom
            {
                self.dragging_axis = Some(axis);
                self.drag_start_transform = Some(*start_t);
                self.drag_start_geom = Some(geom.clone());
                self.drag_accum = Vec2::ZERO;
            }

            if let Some(axis) = self.dragging_axis {
                if response.dragged_by(PointerButton::Primary) {
                    self.drag_accum += response.drag_delta();
                    if let (Some(start_t), Some(geom), Some(sel_id)) = (
                        self.drag_start_transform,
                        self.drag_start_geom.as_ref(),
                        self.selected_entity.as_deref(),
                    ) {
                        let next = apply_gizmo_drag(
                            &start_t,
                            self.gizmo_mode,
                            axis,
                            geom,
                            self.drag_accum,
                            self.snap_enabled,
                        );
                        if let Some(ent) = self.world.entities.get_mut(sel_id) {
                            ent.prev_transform = next;
                            ent.transform = next;
                        }
                        self.pos_draft = next.position;
                        self.rot_deg_draft = quat_to_euler_deg(next.rotation);
                        self.scale_draft = next.scale;
                    }
                } else {
                    // Drag released: commit atomic revision.
                    let commit_data = self.selected_entity.clone().zip(
                        self.world
                            .entities
                            .get(self.selected_entity.as_deref().unwrap_or(""))
                            .map(|e| e.transform),
                    );
                    if let Some((sel_id, final_t)) = commit_data {
                        let mode_lbl = self.gizmo_mode.label();
                        let summary =
                            format!("{mode_lbl} '{}' along {} axis", sel_id, axis.label());
                        self.commit_entity_transform(&sel_id, final_t, &summary);
                    }
                    self.dragging_axis = None;
                    self.drag_start_transform = None;
                    self.drag_start_geom = None;
                    self.drag_accum = Vec2::ZERO;
                }
            } else if response.clicked_by(PointerButton::Primary)
                && !alt_down
                && let Some(pos) = response.interact_pointer_pos()
                && rect.width() > 1.0
                && rect.height() > 1.0
            {
                let nx = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                let ny = ((pos.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                self.pending_pick = Some([nx, ny]);
            }
        }

        if let Some((ref label, _, ref geom)) = selected_geom {
            draw_gizmo(
                &vp_painter,
                geom,
                self.gizmo_mode,
                self.hovered_axis,
                self.dragging_axis,
                Some(label),
            );
        }

        // Viewport drag-and-drop ghost crosshair + drop dispatch.
        if let Some(payload) = self.active_drag.clone() {
            let ptr_pos = ui.input(|i| i.pointer.hover_pos().or(i.pointer.interact_pos()));
            let released = ui.input(|i| i.pointer.any_released());
            if let Some(pos) = ptr_pos
                && rect.contains(pos)
                && rect.width() > 1.0
                && rect.height() > 1.0
            {
                let nx = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                let ny = ((pos.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                let drop_world = viewport_uv_to_world_pos(
                    &cam_basis,
                    [nx, ny],
                    self.is_2d,
                    0.0,
                    self.snap_enabled,
                );
                vp_painter.line_segment(
                    [
                        Pos2::new(pos.x - 14.0, pos.y),
                        Pos2::new(pos.x + 14.0, pos.y),
                    ],
                    Stroke::new(1.5, ACCENT),
                );
                vp_painter.line_segment(
                    [
                        Pos2::new(pos.x, pos.y - 14.0),
                        Pos2::new(pos.x, pos.y + 14.0),
                    ],
                    Stroke::new(1.5, ACCENT),
                );
                let drop_txt = format!(
                    "Drop {} at [{:.1}, {:.1}, {:.1}]",
                    payload.label(),
                    drop_world[0],
                    drop_world[1],
                    drop_world[2]
                );
                let galley =
                    vp_painter.layout_no_wrap(drop_txt, FontId::monospace(10.0), Color32::WHITE);
                let badge_rect = Rect::from_min_size(
                    Pos2::new(pos.x + 14.0, pos.y - 24.0),
                    galley.size() + Vec2::new(12.0, 6.0),
                );
                vp_painter.rect_filled(badge_rect, 4.0, ACCENT_DIM);
                vp_painter.rect_stroke(
                    badge_rect,
                    4.0,
                    Stroke::new(1.0, ACCENT),
                    egui::StrokeKind::Inside,
                );
                vp_painter.galley(
                    badge_rect.center() - galley.size() * 0.5,
                    galley,
                    Color32::WHITE,
                );
                if released {
                    self.active_drag = None;
                    if let Err(e) = self.drop_asset_at_viewport_uv(payload, [nx, ny]) {
                        self.set_status(e, true);
                    }
                }
            } else if released {
                self.active_drag = None;
            }
        }

        // Single sleek bottom-right viewport HUD strip sized dynamically (avoids game HUD corners).
        let mode_str = match self.mode {
            EditorMode::Edit => "EDIT",
            EditorMode::Play => "PLAY",
            EditorMode::Paused => "PAUSED",
        };
        let status_txt = if let Some(ref sel) = self.selected_entity {
            if let Some(ent) = self.world.entities.get(sel) {
                format!(
                    "{mode_str} | {} | {sel} [{:.2}, {:.2}, {:.2}] | t:{} | RMB Orbit",
                    self.gizmo_mode.label(),
                    ent.transform.position[0],
                    ent.transform.position[1],
                    ent.transform.position[2],
                    self.world.clock.tick
                )
            } else {
                format!(
                    "{mode_str} | {} | t:{}",
                    self.gizmo_mode.label(),
                    self.world.clock.tick
                )
            }
        } else {
            format!(
                "{mode_str} | {} | no selection | t:{}",
                self.gizmo_mode.label(),
                self.world.clock.tick
            )
        };
        let bot_galley =
            vp_painter.layout_no_wrap(status_txt, FontId::monospace(10.0), TEXT_PRIMARY);
        let bot_size = bot_galley.size() + Vec2::new(14.0, 8.0);
        let bot_pill = Rect::from_min_size(
            Pos2::new(
                (rect.max.x - bot_size.x - 10.0).max(rect.min.x + 10.0),
                rect.max.y - bot_size.y - 10.0,
            ),
            bot_size,
        );
        vp_painter.rect_filled(
            bot_pill,
            4.0,
            Color32::from_rgba_unmultiplied(11, 17, 32, 222),
        );
        vp_painter.rect_stroke(
            bot_pill,
            4.0,
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );
        vp_painter.galley(
            bot_pill.center() - bot_galley.size() * 0.5,
            bot_galley,
            TEXT_PRIMARY,
        );

        // Border frame around viewport.
        vp_painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );
    }

    fn draw_supervisor_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("SUPERVISOR")
                    .color(TEXT_MUTED)
                    .strong()
                    .size(10.5),
            );
            ui.separator();
            if toolbar_toggle(
                ui,
                "Activity & Diff",
                self.supervisor_tab == SupervisorTab::ActivityDiff,
                ACCENT,
            ) {
                self.supervisor_tab = SupervisorTab::ActivityDiff;
            }
            if toolbar_toggle(
                ui,
                "Presence & Notes",
                self.supervisor_tab == SupervisorTab::PresenceNotes,
                ACCENT,
            ) {
                self.supervisor_tab = SupervisorTab::PresenceNotes;
            }
            let diag_count = self.validation_report.findings.len()
                + self
                    .playtest_report
                    .as_ref()
                    .map(|p| p.findings.len())
                    .unwrap_or(0);
            let diag_lbl = format!("Diagnostics ({diag_count})");
            if toolbar_toggle(
                ui,
                &diag_lbl,
                self.supervisor_tab == SupervisorTab::Diagnostics,
                if self.validation_report.errors > 0 {
                    RED
                } else {
                    GREEN
                },
            ) {
                self.supervisor_tab = SupervisorTab::Diagnostics;
            }
            if toolbar_toggle(
                ui,
                "Assets & Prefabs",
                self.supervisor_tab == SupervisorTab::AssetsPrefabs,
                AMBER,
            ) {
                self.supervisor_tab = SupervisorTab::AssetsPrefabs;
                self.bottom_panel_expanded = true;
            }
            if toolbar_toggle(
                ui,
                "Code & Shaders",
                self.supervisor_tab == SupervisorTab::CodeEditor,
                ACCENT,
            ) {
                self.supervisor_tab = SupervisorTab::CodeEditor;
                self.bottom_panel_expanded = true;
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let sz_lbl = if self.bottom_panel_expanded {
                    "Compact"
                } else {
                    "Expand"
                };
                if ui
                    .small_button(RichText::new(sz_lbl).color(TEXT_MUTED).size(9.5))
                    .clicked()
                {
                    self.bottom_panel_expanded = !self.bottom_panel_expanded;
                }
                if let Some((ref msg, is_err)) = self.status_toast {
                    ui.label(
                        RichText::new(msg)
                            .color(if is_err { RED } else { GREEN })
                            .monospace()
                            .size(10.0),
                    );
                }
            });
        });
        ui.add_space(4.0);
        ui.separator();

        match self.supervisor_tab {
            SupervisorTab::ActivityDiff => self.draw_activity_diff_tab(ui),
            SupervisorTab::PresenceNotes => self.draw_presence_notes_tab(ui),
            SupervisorTab::Diagnostics => self.draw_diagnostics_tab(ui),
            SupervisorTab::AssetsPrefabs => self.draw_assets_prefabs_tab(ui),
            SupervisorTab::CodeEditor => self.draw_code_editor_tab(ui),
        }
    }

    fn draw_activity_diff_tab(&mut self, ui: &mut Ui) {
        let h = ui.available_height().max(70.0);
        ui.columns(2, |cols| {
            // Left: revision timeline.
            ScrollArea::vertical()
                .id_salt("activity_scroll")
                .max_height(h)
                .auto_shrink([false, false])
                .show(&mut cols[0], |ui| {
                    if self.activity_cache.is_empty() {
                        card_frame(ui, |ui| {
                            ui.label(
                                RichText::new("No committed revisions yet.")
                                    .color(TEXT_PRIMARY)
                                    .strong()
                                    .size(11.0),
                            );
                            ui.label(
                                RichText::new(
                                    "Drag a gizmo, commit an Inspector transform, or add/delete a prop to record a revertible rev_ entry.",
                                )
                                .color(TEXT_MUTED)
                                .size(10.5),
                            );
                        });
                        return;
                    }
                    let mut picked: Option<String> = None;
                    for entry in &self.activity_cache {
                        let is_sel =
                            self.selected_revision.as_deref() == Some(entry.revision_id.as_str());
                        let (actor_bg, actor_fg) = actor_style(&entry.actor);
                        let resp = Frame::new()
                            .fill(if is_sel { BG_CARD } else { BG_CARD_ALT })
                            .stroke(Stroke::new(1.0, if is_sel { ACCENT } else { BORDER_SUBTLE }))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(6, 3))
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    pill(ui, &entry.actor, actor_bg, actor_fg, actor_fg);
                                    ui.label(
                                        RichText::new(&entry.revision_id)
                                            .monospace()
                                            .color(ACCENT)
                                            .size(10.5),
                                    );
                                    ui.label(
                                        RichText::new(&entry.summary)
                                            .color(TEXT_PRIMARY)
                                            .size(10.5),
                                    );
                                });
                            })
                            .response
                            .interact(Sense::click());
                        if resp.clicked() {
                            picked = Some(entry.revision_id.clone());
                        }
                    }
                    if let Some(id) = picked {
                        self.selected_revision = Some(id.clone());
                        self.revision_cache = read_revision_record(self.workspace.root(), &id);
                    }
                });

            // Right: inverse patch diff & one-click revert.
            ScrollArea::vertical()
                .id_salt("diff_scroll")
                .max_height(h)
                .auto_shrink([false, false])
                .show(&mut cols[1], |ui| {
                    let Some(rec) = self.revision_cache.clone() else {
                        card_frame(ui, |ui| {
                            ui.label(
                                RichText::new("DIFF & REVERT INSPECTOR")
                                    .color(ACCENT)
                                    .strong()
                                    .size(10.5),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Workspace: {} | Scene: {} | Entities: {}",
                                    self.workspace.manifest().name,
                                    self.workspace.active_scene_path(),
                                    self.scene_doc.entities.len()
                                ))
                                .monospace()
                                .color(TEXT_MUTED)
                                .size(10.5),
                            );
                            ui.label(
                                RichText::new(
                                    "Select any revision on the left to inspect changed files, RFC 6902 inverse patches, and perform one-click Revert.",
                                )
                                .color(TEXT_DIM)
                                .size(10.5),
                            );
                        });
                        return;
                    };

                    card_frame(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&rec.revision_id)
                                    .monospace()
                                    .color(ACCENT)
                                    .strong()
                                    .size(11.0),
                            );
                            ui.label(
                                RichText::new(&rec.action).color(TEXT_MUTED).size(10.5),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let can_revert = !rec.inverse_patches.is_empty()
                                    || !rec.previous_text_files.is_empty();
                                if ui
                                    .add_enabled(
                                        can_revert,
                                        egui::Button::new(
                                            RichText::new("Revert Revision")
                                                .color(AMBER)
                                                .size(10.5),
                                        ),
                                    )
                                    .clicked()
                                {
                                    self.revert_revision(&rec.revision_id);
                                }
                            });
                        });
                        ui.label(
                            RichText::new(format!("Files: {}", rec.changed_files.join(", ")))
                                .color(TEXT_MUTED)
                                .monospace()
                                .size(10.0),
                        );
                        if !rec.inverse_patches.is_empty() {
                            let preview = serde_json::to_string_pretty(&rec.inverse_patches)
                                .unwrap_or_default();
                            ui.label(
                                RichText::new(preview)
                                    .monospace()
                                    .color(TEXT_PRIMARY)
                                    .size(10.0),
                            );
                        }
                    });
                });
        });
    }

    fn draw_presence_notes_tab(&mut self, ui: &mut Ui) {
        let h = ui.available_height().max(70.0);
        ui.columns(2, |cols| {
            // Left: Presence list.
            ScrollArea::vertical()
                .id_salt("presence_scroll")
                .max_height(h)
                .auto_shrink([false, false])
                .show(&mut cols[0], |ui| {
                    card_frame(ui, |ui| {
                        ui.label(
                            RichText::new("CONNECTED PARTICIPANTS")
                                .color(ACCENT)
                                .strong()
                                .size(10.5),
                        );
                        if self.presence_entries.is_empty() {
                            ui.horizontal(|ui| {
                                pill(
                                    ui,
                                    "human-editor",
                                    Color32::from_rgb(0x45, 0x1a, 0x03),
                                    AMBER,
                                    AMBER,
                                );
                                ui.label(
                                    RichText::new(format!("editor ({})", self.presence_label))
                                        .color(TEXT_PRIMARY)
                                        .size(10.5),
                                );
                                if let Some(ref sel) = self.selected_entity {
                                    ui.label(
                                        RichText::new(format!("sel: {sel}"))
                                            .monospace()
                                            .color(TEXT_MUTED)
                                            .size(10.0),
                                    );
                                }
                            });
                        } else {
                            for p in &self.presence_entries {
                                let (badge, bg, fg) = match p.kind {
                                    PresenceKind::HumanEditor => (
                                        "human-editor",
                                        Color32::from_rgb(0x45, 0x1a, 0x03),
                                        AMBER,
                                    ),
                                    PresenceKind::McpAgent => ("mcp-agent", ACCENT_DIM, ACCENT),
                                    PresenceKind::Cli => ("cli", BG_INPUT, TEXT_MUTED),
                                };
                                ui.horizontal(|ui| {
                                    pill(ui, badge, bg, fg, fg);
                                    ui.label(
                                        RichText::new(format!("{} ({})", p.name, p.status))
                                            .color(TEXT_PRIMARY)
                                            .size(10.5),
                                    );
                                    if let Some(ref sel) = p.selected_entity {
                                        ui.label(
                                            RichText::new(format!("sel: {sel}"))
                                                .monospace()
                                                .color(TEXT_MUTED)
                                                .size(10.0),
                                        );
                                    }
                                });
                            }
                        }
                        ui.label(
                            RichText::new(
                                "Synced via .zulvox/service.json loopback Workspace Service (30s TTL).",
                            )
                            .color(TEXT_DIM)
                            .size(10.0),
                        );
                    });
                });

            // Right: Shared notes.
            cols[1].vertical(|ui| {
                ScrollArea::vertical()
                    .id_salt("notes_scroll")
                    .max_height((h - 30.0).max(40.0))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.notes_cache.is_empty() {
                            ui.label(
                                RichText::new("No shared project notes yet.")
                                    .color(TEXT_MUTED)
                                    .size(10.5),
                            );
                        }
                        for n in &self.notes_cache {
                            let (bg, fg) = actor_style(&n.actor);
                            ui.horizontal_wrapped(|ui| {
                                pill(ui, &n.actor, bg, fg, fg);
                                ui.label(RichText::new(&n.note).color(TEXT_PRIMARY).size(10.5));
                            });
                        }
                    });
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut self.note_draft)
                            .hint_text("Leave a note for agents or teammates...")
                            .desired_width((ui.available_width() - 80.0).max(80.0)),
                    );
                    if ui.button("Add Note").clicked() && !self.note_draft.trim().is_empty() {
                        let text = self.note_draft.trim().to_string();
                        let ok = if let (Some(rt), Some(client)) =
                            (self.service_rt.as_ref(), self.service_client.as_ref())
                        {
                            rt.block_on(client.append_note("human", &text)).is_ok()
                        } else {
                            self.workspace.append_note("human", &text).is_ok()
                        };
                        if ok {
                            self.note_draft.clear();
                            self.refresh_supervisor_caches();
                            self.set_status("Note added", false);
                        }
                    }
                });
            });
        });
    }

    fn draw_diagnostics_tab(&mut self, ui: &mut Ui) {
        let h = ui.available_height().max(70.0);
        ScrollArea::vertical()
            .id_salt("diag_scroll")
            .max_height(h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if let Some(ref pt) = self.playtest_report {
                    card_frame(ui, |ui| {
                        let col = if pt.ok { GREEN } else { RED };
                        ui.label(
                            RichText::new(format!(
                                "PLAYTEST {}: {}/{} goals | {} ticks | {} stuck | {} script errors",
                                if pt.ok { "PASS" } else { "FAIL" },
                                pt.goals_reached.len(),
                                pt.goals_total,
                                pt.ticks,
                                pt.stuck_events,
                                pt.script_errors
                            ))
                            .color(col)
                            .strong()
                            .size(11.0),
                        );
                        for f in &pt.findings {
                            finding_row(ui, &f.code, f.severity, &f.message);
                        }
                    });
                    ui.add_space(4.0);
                }

                if self.validation_report.findings.is_empty() {
                    card_frame(ui, |ui| {
                        ui.label(
                            RichText::new("All static scene & UI critic checks passed (0 errors, 0 warnings).")
                                .color(GREEN)
                                .size(11.0),
                        );
                    });
                } else {
                    for f in &self.validation_report.findings {
                        finding_row(ui, &f.code, f.severity, &f.message);
                    }
                }
            });
    }
}

fn graphics_preset_label(preset: Option<GraphicsQualityPreset>) -> &'static str {
    match preset {
        None => "Scene",
        Some(GraphicsQualityPreset::Low) => "Low",
        Some(GraphicsQualityPreset::Medium) => "Medium",
        Some(GraphicsQualityPreset::High) => "High",
        Some(GraphicsQualityPreset::Ultra) => "Ultra",
        Some(GraphicsQualityPreset::Custom) => "Custom",
    }
}

fn format_dxr_tooltip(caps: &GraphicsCapabilities) -> String {
    let dxr = if caps.dxr_inline_rt {
        "DXR 1.1 Inline RT"
    } else {
        "Software fallback (no DXR 1.1)"
    };
    let sl = if caps.streamline_interposer && caps.dlss_sr_available {
        "Ready"
    } else if caps.streamline_interposer {
        "Interposer loaded (no DLSS SR)"
    } else {
        "Fallback (no DLL)"
    };
    format!(
        "{} ({})\nRT: {dxr}\nStreamline: {sl}",
        caps.adapter, caps.backend
    )
}

/// Captures a deterministic offscreen PNG of the full Supervisor Editor chrome + viewport + gizmo.
pub fn capture_editor_screenshot(config: EditorConfig, out_path: &Path) -> Result<Vec<u8>, String> {
    let w = config.width.max(320);
    let h = config.height.max(240);
    let mut app = EditorApp::open(config)?;
    let mut renderer = WgpuRenderer::new_offscreen(Some(app.workspace.root().to_path_buf()))
        .map_err(|e| format!("failed to init offscreen WgpuRenderer: {e}"))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut painter = EguiWgpuPainter::new(renderer.device(), renderer.queue(), format);
    let ctx = egui::Context::default();
    apply_studio_theme(&ctx);

    let color_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("zulvox-editor-screenshot-color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut final_primitives = Vec::new();
    let mut final_ppp = 1.0f32;

    // Run 2 warm-up UI passes so panel widths/viewport rect settle, then final render pass.
    for pass in 0..3 {
        if pass > 0 {
            app.render_viewport(&mut renderer, &mut painter, 1.0);
        }
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(w as f32, h as f32),
            )),
            ..Default::default()
        };
        let mut full_output = ctx.run_ui(raw_input, |ui| {
            app.ui(ui);
        });
        painter.apply_textures_delta(
            renderer.device(),
            renderer.queue(),
            &mut full_output.textures_delta,
        );
        final_ppp = full_output.pixels_per_point;
        final_primitives = ctx.tessellate(full_output.shapes, final_ppp);
    }

    // Ensure viewport reflects final settled layout dimensions.
    app.render_viewport(&mut renderer, &mut painter, final_ppp);

    let mut encoder = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("zulvox-editor-screenshot-enc"),
        });
    painter.paint(
        renderer.device(),
        renderer.queue(),
        &mut encoder,
        &color_view,
        w,
        h,
        final_ppp,
        &final_primitives,
        EDITOR_BG_COLOR,
    );

    let padded_bpr =
        (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback_buf = renderer.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("zulvox-editor-readback"),
        size: (padded_bpr * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue().submit(std::iter::once(encoder.finish()));

    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = renderer.device().poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("readback channel error: {e}"))?
        .map_err(|e| format!("readback map error: {e}"))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("mapped range error: {e}"))?;
    let unpadded = (w * 4) as usize;
    let mut rgba = Vec::with_capacity(unpadded * h as usize);
    for row in 0..h as usize {
        let start = row * padded_bpr as usize;
        rgba.extend_from_slice(&mapped[start..start + unpadded]);
    }
    drop(mapped);
    readback_buf.unmap();

    let img = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(w, h, rgba)
        .ok_or_else(|| "invalid RGBA buffer dimensions".to_string())?;
    let mut png_bytes = Vec::new();
    img.write_to(
        &mut std::io::Cursor::new(&mut png_bytes),
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("PNG encode failed: {e}"))?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create output dir: {e}"))?;
    }
    fs::write(out_path, &png_bytes).map_err(|e| format!("failed to write PNG: {e}"))?;
    Ok(png_bytes)
}

impl Drop for EditorApp {
    fn drop(&mut self) {
        if let (Some(rt), Some(client)) = (self.service_rt.as_ref(), self.service_client.as_ref()) {
            let _ = rt.block_on(client.leave(&self.client_id));
            if let Some(handle) = self.service_handle.take() {
                handle.shutdown();
                rt.block_on(handle.wait());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quat_to_euler_deg_eliminates_negative_zero() {
        let id = quat_to_euler_deg([0.0, 0.0, 0.0, 1.0]);
        for v in id {
            assert_eq!(v, 0.0);
            assert!(!v.is_sign_negative(), "expected +0.0, got {v:?}");
        }

        let id_neg = quat_to_euler_deg([-0.0, -0.0, -0.0, 1.0]);
        for v in id_neg {
            assert_eq!(v, 0.0);
            assert!(!v.is_sign_negative(), "expected +0.0, got {v:?}");
        }

        for deg in [0.0_f32, 45.0, 90.0, -90.0, 180.0, -135.0] {
            let half = deg.to_radians() * 0.5;
            let q = [0.0, half.sin(), 0.0, half.cos()];
            let euler = quat_to_euler_deg(q);
            assert_eq!(euler[0], 0.0);
            assert!(
                !euler[0].is_sign_negative(),
                "yaw={deg}: x was negative zero"
            );
            assert_eq!(euler[2], 0.0);
            assert!(
                !euler[2].is_sign_negative(),
                "yaw={deg}: z was negative zero"
            );
        }
    }
}
