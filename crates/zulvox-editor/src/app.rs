//! Main `EditorApp` UI state, viewport camera, picking, gizmo commits, and Supervisor panels.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::net::IpAddr;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Instant;

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Frame, Key, Layout, Margin, PointerButton, Pos2,
    Rect, RichText, ScrollArea, Sense, Stroke, TextEdit, TextureId, Ui, Vec2,
};
use glam::{EulerRot, Quat, Vec3};
use zulvox_contract::storage::StoragePaths;
use zulvox_contract::{
    AssetKind, CameraComponent, CameraKind, CameraProjection, Component, EntityDoc,
    EnvironmentConfig, GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings,
    LightComponent, LightKind, MeshComponent, SceneDocument, SceneKind, SceneMeta, SceneSpace,
    ScriptComponent, TransformDoc, TriggerComponent,
};
use zulvox_critic::{ValidationReport, validate_scene, validate_scene_ui};
use zulvox_playtest::{PlaytestConfig, PlaytestReport, run_playtest};
use zulvox_query::{CameraOverride, InspectRequest, project_world_point, resolve_camera_basis};
use zulvox_render::{StepClock, WgpuRenderer};
use zulvox_script::{QuickJsScriptEngine, QuickJsScriptEngineFactory, ScriptConfig};
use zulvox_sim::{
    ContentLoadReport, InputCommand, ScriptEngineFactory, SessionBuildConfig, World, WorldSnapshot,
    build_session_world,
};
use zulvox_workspace::{
    AssetRenameReport, JournalEntry, NoteEntry, PresenceEntry, PresenceHeartbeatRequest,
    PresenceKind, RevisionRecord, Workspace, WorkspaceError, WorkspaceServiceClient,
    WorkspaceServiceHandle, start_workspace_service,
};

use crate::browser::{
    AssetCatalogEntry, AssetCategory, BrowserDragPayload, ThumbnailCache, viewport_uv_to_world_pos,
};
use crate::code_editor::CodeEditorState;
use crate::debug_draw::{DebugShowFlags, draw_debug_wireframes};
use crate::dialogs::{FileDialogProvider, NativeFileDialogProvider};
use crate::egui_wgpu::EguiWgpuPainter;
use crate::gizmo::{
    GizmoAxis, GizmoGeometry, GizmoMode, apply_gizmo_drag, draw_gizmo, pick_gizmo_axis,
    project_gizmo,
};
use crate::menus::{EntityCreateKind, HelpModalKind, NewProjectModalState};
use crate::node_graph::NodeGraphState;
use crate::painter::{
    PainterState, ViewportToolMode, apply_terrain_brush_op, apply_tilemap_brush_cell,
    draw_painter_toolbar,
};
use crate::settings::{EditorPreferences, ProjectSettingsModalState, SettingsModalKind};
use crate::tabs::{EditorDocumentTab, EditorTabsState, TabBarAction, draw_document_tabs};
pub use crate::theme::apply_studio_theme;
use crate::theme::{
    ACCENT, ACCENT_DIM, AMBER, BG_BASE, BG_CARD, BG_CARD_ALT, BG_ELEVATED, BG_INPUT, BG_OVERLAY,
    BG_PANEL, BORDER, BORDER_SUBTLE, FONT_SECTION, FONT_SM, FONT_XS, GREEN, GREEN_BG, PURPLE, RED,
    RED_BG, TEAL, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, YELLOW, actor_style, card_frame,
    component_badge, finding_row, pill, pill_button, pill_with_tooltip, toolbar_toggle,
};
use crate::timeline::TimelineState;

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
    NodeGraph,
    Timeline,
    WatchConsole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HierarchyFilter {
    All,
    Meshes,
    Lights,
    Cameras,
    Gameplay,
}

#[derive(Debug, Clone)]
pub enum PendingDialogKind {
    BrowseNewProjectLocation,
    OpenProject,
    OpenScene,
    ImportAsset {
        entity_id: Option<String>,
        target_comp: Option<&'static str>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct EditorPanelRects {
    pub menu_bar: Option<Rect>,
    pub toolbar: Option<Rect>,
    pub hierarchy: Option<Rect>,
    pub inspector: Option<Rect>,
    pub supervisor: Option<Rect>,
    pub viewport: Option<Rect>,
}

/// Optional workspace container supporting welcome-screen startup while keeping `Deref<Target = Workspace>`
/// compatibility for downstream editor modules.
pub struct WorkspaceSlot(Option<Workspace>);

impl WorkspaceSlot {
    pub fn empty() -> Self {
        Self(None)
    }

    pub fn some(ws: Workspace) -> Self {
        Self(Some(ws))
    }

    pub fn is_open(&self) -> bool {
        self.0.is_some()
    }

    pub fn as_ref(&self) -> Option<&Workspace> {
        self.0.as_ref()
    }

    pub fn as_mut(&mut self) -> Option<&mut Workspace> {
        self.0.as_mut()
    }

    pub fn replace(&mut self, ws: Workspace) -> Option<Workspace> {
        self.0.replace(ws)
    }
}

impl Deref for WorkspaceSlot {
    type Target = Workspace;
    fn deref(&self) -> &Self::Target {
        self.0
            .as_ref()
            .expect("attempted to access Workspace while no project is open")
    }
}

impl DerefMut for WorkspaceSlot {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0
            .as_mut()
            .expect("attempted to mutably access Workspace while no project is open")
    }
}

#[derive(Debug, Clone)]
pub struct EditorConfig {
    pub project_dir: Option<PathBuf>,
    pub initial_selection: Option<String>,
    pub width: u32,
    pub height: u32,
    pub initial_inspector_tab: Option<InspectorTab>,
    pub initial_supervisor_tab: Option<SupervisorTab>,
    pub initial_code_file: Option<String>,
}

impl EditorConfig {
    pub fn welcome(width: u32, height: u32) -> Self {
        Self {
            project_dir: None,
            initial_selection: None,
            width,
            height,
            initial_inspector_tab: None,
            initial_supervisor_tab: None,
            initial_code_file: None,
        }
    }

    pub fn for_project(project_dir: PathBuf) -> Self {
        Self {
            project_dir: Some(project_dir),
            initial_selection: None,
            width: 1280,
            height: 720,
            initial_inspector_tab: None,
            initial_supervisor_tab: None,
            initial_code_file: None,
        }
    }
}

struct ViewportTarget {
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    size: [u32; 2],
}

pub struct EditorApp {
    pub workspace: WorkspaceSlot,
    pub scene_doc: SceneDocument,
    pub world: World,
    edit_snapshot: Option<WorldSnapshot>,

    pub mode: EditorMode,
    pub gizmo_mode: GizmoMode,
    pub gizmo_local_space: bool,
    pub snap_enabled: bool,
    pub graphics_preset: Option<GraphicsQualityPreset>,
    applied_graphics_preset: Option<GraphicsQualityPreset>,
    pub(crate) graphics_override: Option<GraphicsSettings>,
    pub graphics_dirty: bool,
    pub(crate) cached_caps: Option<GraphicsCapabilities>,
    dxr_supported: bool,
    dxr_tooltip: String,
    gpu_caps_cached: bool,
    pub inspector_tab: InspectorTab,
    pub supervisor_tab: SupervisorTab,
    pub bottom_panel_expanded: bool,
    pub selected_entity: Option<String>,
    pub search_query: String,
    pub hierarchy_filter: HierarchyFilter,
    pub renaming_entity: Option<String>,
    pub rename_buffer: String,

    // R3 UI overhaul: dialogs, preferences, modals, panels.
    pub prefs: EditorPreferences,
    pub persist_prefs: bool,
    pub dialog_provider: Arc<dyn FileDialogProvider>,
    pub owner_hwnd: Option<isize>,
    pending_dialog: Option<PendingDialogKind>,
    dialog_rx: Option<mpsc::Receiver<(PendingDialogKind, Option<PathBuf>)>>,
    pub show_welcome_overlay: bool,
    pub new_project_modal: NewProjectModalState,
    pub active_settings_modal: Option<SettingsModalKind>,
    pub project_settings_modal: Option<ProjectSettingsModalState>,
    pub help_modal: Option<HelpModalKind>,
    pub request_exit: bool,
    pub show_hierarchy_panel: bool,
    pub show_inspector_panel: bool,
    pub show_supervisor_panel: bool,
    pub play_cursor_captured: bool,
    pub(crate) play_held_jump: bool,
    pub(crate) play_held_interact: bool,
    pub(crate) panel_rects: EditorPanelRects,

    // Rich inspector, browser & code editor state.
    pub(crate) env_draft: EnvironmentConfig,
    pub(crate) env_dirty: bool,
    pub(crate) dirty_shader_reload: bool,
    pub(crate) dirty_script_reload: bool,
    pub(crate) dirty_project_reload: bool,
    pub(crate) dirty_temporal_reset: bool,
    pub(crate) pending_invalidated_assets: Vec<String>,
    pub(crate) add_component_key: String,
    pub(crate) add_component_popup_open: bool,
    pub(crate) add_component_filter: String,
    pub(crate) collapsed_components: BTreeSet<String>,
    pub(crate) asset_category: AssetCategory,
    pub(crate) asset_folder_filter: String,
    pub(crate) asset_search: String,
    pub asset_catalog: Vec<AssetCatalogEntry>,
    pub thumbnail_cache: ThumbnailCache,
    pub renaming_asset: Option<String>,
    pub asset_rename_buffer: String,
    pub tabs: EditorTabsState,
    pub painter: PainterState,
    pub undo_stack: Vec<String>,
    pub redo_stack: Vec<String>,
    pub(crate) active_drag: Option<BrowserDragPayload>,
    pub(crate) import_panel_open: bool,
    pub(crate) import_source_path: String,
    pub(crate) import_ground: bool,
    pub(crate) import_tools_status: zulvox_workspace::ImportToolsStatus,
    pub code_editor: CodeEditorState,
    pub node_graph: NodeGraphState,
    pub timeline: TimelineState,
    pub(crate) last_timeline_tick: Option<Instant>,
    pub debug_show: DebugShowFlags,
    pub watch_entities: Vec<String>,
    pub repl_input: String,
    pub repl_history: Vec<(String, String, bool)>,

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
    pub(crate) name_draft: String,
    pub(crate) pos_draft: [f32; 3],
    pub(crate) rot_deg_draft: [f32; 3],
    pub(crate) scale_draft: [f32; 3],

    // Supervisor state & optional live Workspace Service connection.
    pub(crate) known_head_revision: Option<String>,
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
    pub last_render_ms: f32,
    pub(crate) step_clock: StepClock,
    pub(crate) prop_counter: u32,
}

fn empty_scene_doc() -> SceneDocument {
    SceneDocument {
        schema_version: zulvox_contract::SCHEMA_VERSION,
        meta: SceneMeta {
            name: "No Project".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: None,
            bounds: None,
            gravity: None,
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: Vec::new(),
        ui: None,
    }
}

pub fn build_world(
    workspace: &Workspace,
    scene_doc: &SceneDocument,
) -> Result<(World, ContentLoadReport), String> {
    let storage_paths =
        StoragePaths::for_dev_project(workspace.root(), &workspace.manifest().application.id, None)
            .ok();
    let factory: Arc<dyn ScriptEngineFactory> =
        Arc::new(QuickJsScriptEngineFactory::new(ScriptConfig::default()));
    build_session_world(
        scene_doc.clone(),
        Some(workspace.manifest()),
        SessionBuildConfig {
            project_root: Some(workspace.root().to_path_buf()),
            storage_paths,
            save_disk_enabled: false,
            script_engine_factory: Some(factory),
            active_scene_path: Some(workspace.active_scene_path().to_string()),
            seed: Some(0),
        },
    )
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
        let fwd = (target - eye).normalize_or(Vec3::NEG_Z);
        let pivot = eye + fwd * 12.0;
        let yaw = (-fwd.x).atan2(-fwd.z) + 0.14;
        let pitch = (-fwd.y).clamp(-0.95, 0.95).asin().clamp(0.10, 0.45);
        return (pivot, yaw, pitch, 12.0, basis.ortho_size.max(4.0));
    }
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
        let prefs = EditorPreferences::load();
        let initial_inspector_tab = config.initial_inspector_tab.unwrap_or(InspectorTab::Entity);
        let initial_supervisor_tab = config
            .initial_supervisor_tab
            .unwrap_or(SupervisorTab::ActivityDiff);
        let initial_code_file = config.initial_code_file.clone();
        let expand_bottom = matches!(
            initial_supervisor_tab,
            SupervisorTab::AssetsPrefabs | SupervisorTab::CodeEditor
        ) || initial_code_file.is_some();

        let empty_scene = empty_scene_doc();
        let empty_world = World::from_scene(empty_scene.clone(), None, 0);

        let mut app = Self {
            workspace: WorkspaceSlot::empty(),
            scene_doc: empty_scene,
            world: empty_world,
            edit_snapshot: None,
            mode: EditorMode::Edit,
            gizmo_mode: GizmoMode::Translate,
            gizmo_local_space: false,
            snap_enabled: prefs.grid_snap,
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
            selected_entity: None,
            search_query: String::new(),
            hierarchy_filter: HierarchyFilter::All,
            renaming_entity: None,
            rename_buffer: String::new(),
            prefs,
            persist_prefs: true,
            dialog_provider: NativeFileDialogProvider::shared(),
            owner_hwnd: None,
            pending_dialog: None,
            dialog_rx: None,
            show_welcome_overlay: config.project_dir.is_none(),
            new_project_modal: NewProjectModalState::default(),
            active_settings_modal: None,
            project_settings_modal: None,
            help_modal: None,
            request_exit: false,
            show_hierarchy_panel: true,
            show_inspector_panel: true,
            show_supervisor_panel: true,
            play_cursor_captured: false,
            play_held_jump: false,
            play_held_interact: false,
            panel_rects: EditorPanelRects::default(),
            env_draft: EnvironmentConfig::default(),
            env_dirty: false,
            dirty_shader_reload: false,
            dirty_script_reload: false,
            dirty_project_reload: false,
            dirty_temporal_reset: false,
            pending_invalidated_assets: Vec::new(),
            add_component_key: "light".to_string(),
            add_component_popup_open: false,
            add_component_filter: String::new(),
            collapsed_components: BTreeSet::new(),
            asset_category: AssetCategory::All,
            asset_folder_filter: String::new(),
            asset_search: String::new(),
            asset_catalog: Vec::new(),
            thumbnail_cache: ThumbnailCache::default(),
            renaming_asset: None,
            asset_rename_buffer: String::new(),
            tabs: EditorTabsState::default(),
            painter: PainterState::default(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            active_drag: None,
            import_panel_open: false,
            import_source_path: String::new(),
            import_ground: false,
            import_tools_status: zulvox_workspace::probe_import_tools(),
            code_editor: CodeEditorState::default(),
            node_graph: NodeGraphState::default(),
            timeline: TimelineState::default(),
            last_timeline_tick: None,
            debug_show: DebugShowFlags::default(),
            watch_entities: Vec::new(),
            repl_input: String::new(),
            repl_history: Vec::new(),
            orbit_target: Vec3::ZERO,
            orbit_yaw: 0.4,
            orbit_pitch: 0.35,
            orbit_distance: 12.0,
            is_2d: false,
            ortho_size: 12.0,
            viewport_target: None,
            last_viewport_rect: Rect::from_min_size(
                Pos2::new(232.0, 68.0),
                Vec2::new(
                    (config.width as f32 - 552.0).max(200.0),
                    (config.height as f32 - 240.0).max(160.0),
                ),
            ),
            pending_pick: None,
            hovered_axis: None,
            dragging_axis: None,
            drag_start_transform: None,
            drag_start_geom: None,
            drag_accum: Vec2::ZERO,
            draft_entity_id: None,
            name_draft: String::new(),
            pos_draft: [0.0; 3],
            rot_deg_draft: [0.0; 3],
            scale_draft: [1.0; 3],
            known_head_revision: None,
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
            validation_report: ValidationReport::from_findings(Vec::new()),
            playtest_report: None,
            fps_display: 60.0,
            last_render_ms: 16.6,
            step_clock: StepClock::with_max_catchup_ticks(Instant::now(), 8),
            prop_counter: 1,
        };

        if let Some(dir) = config.project_dir {
            app.open_workspace_with_selection(&dir, config.initial_selection.as_deref(), false)?;
            if let Some(ref code_path) = initial_code_file {
                let _ = app.open_code_file(code_path);
            }
        }
        Ok(app)
    }

    pub fn set_dialog_provider(&mut self, provider: Arc<dyn FileDialogProvider>) {
        self.dialog_provider = provider;
    }

    pub fn set_owner_hwnd(&mut self, hwnd: Option<isize>) {
        self.owner_hwnd = hwnd;
    }

    pub fn set_persist_prefs(&mut self, persist: bool) {
        self.persist_prefs = persist;
    }

    pub fn request_dialog(&mut self, kind: PendingDialogKind) {
        if self.dialog_rx.is_some() {
            self.set_status("A file dialog is already open", false);
            return;
        }
        if matches!(
            kind,
            PendingDialogKind::OpenScene | PendingDialogKind::ImportAsset { .. }
        ) && !self.workspace.is_open()
        {
            self.set_status("Open a project first", true);
            return;
        }
        self.pending_dialog = Some(kind);
        self.set_status("Waiting for file dialog...", false);
    }

    pub fn is_dialog_in_flight(&self) -> bool {
        self.dialog_rx.is_some()
    }

    pub fn take_pending_dialog(&mut self) -> Option<PendingDialogKind> {
        self.pending_dialog.take()
    }

    /// Spawns the queued native OS file/folder dialog on a background worker thread so
    /// `IFileOpenDialog::Show` never blocks inside `egui_ctx.run_ui()` or while holding a
    /// swapchain frame.
    pub fn spawn_pending_dialog(&mut self) {
        if self.dialog_rx.is_some() {
            return;
        }
        let Some(kind) = self.pending_dialog.take() else {
            return;
        };
        let provider = self.dialog_provider.clone();
        let hwnd = self.owner_hwnd;
        let initial_dir = match &kind {
            PendingDialogKind::BrowseNewProjectLocation => {
                let d = self.new_project_modal.location_dir.clone();
                d.exists().then_some(d)
            }
            PendingDialogKind::OpenProject => None,
            PendingDialogKind::OpenScene => self.workspace.as_ref().map(|ws| {
                let scenes = ws.root().join("scenes");
                if scenes.is_dir() {
                    scenes
                } else {
                    ws.root().to_path_buf()
                }
            }),
            PendingDialogKind::ImportAsset { .. } => {
                self.workspace.as_ref().map(|ws| ws.root().to_path_buf())
            }
        };

        let (tx, rx) = mpsc::channel();
        let spawn_res = std::thread::Builder::new()
            .name("zulvox-file-dialog".to_string())
            .spawn(move || {
                let picked = match &kind {
                    PendingDialogKind::BrowseNewProjectLocation => provider.pick_folder(
                        "Select Project Parent Directory",
                        initial_dir.as_deref(),
                        hwnd,
                    ),
                    PendingDialogKind::OpenProject => provider.pick_project_file(hwnd),
                    PendingDialogKind::OpenScene => {
                        provider.pick_scene_file(initial_dir.as_deref(), hwnd)
                    }
                    PendingDialogKind::ImportAsset { .. } => {
                        provider.pick_import_asset(initial_dir.as_deref(), hwnd)
                    }
                };
                let _ = tx.send((kind, picked));
            });

        match spawn_res {
            Ok(_) => {
                self.dialog_rx = Some(rx);
            }
            Err(err) => {
                self.set_status(format!("Failed to open file dialog: {err}"), true);
            }
        }
    }

    /// Polls any in-flight background file dialog and applies its result on the UI thread.
    pub fn poll_dialog_result(&mut self) {
        let Some(ref rx) = self.dialog_rx else {
            return;
        };
        let outcome = match rx.try_recv() {
            Ok(msg) => {
                self.dialog_rx = None;
                Some(msg)
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.dialog_rx = None;
                self.set_status("File dialog closed unexpectedly", true);
                None
            }
        };
        let Some((kind, picked)) = outcome else {
            return;
        };
        if self
            .status_toast
            .as_ref()
            .is_some_and(|(msg, is_err)| !*is_err && msg == "Waiting for file dialog...")
        {
            self.status_toast = None;
        }
        let Some(path) = picked else {
            return;
        };

        match kind {
            PendingDialogKind::BrowseNewProjectLocation => {
                self.new_project_modal.location_dir = path;
                self.new_project_modal.error = None;
            }
            PendingDialogKind::OpenProject => {
                let project_dir = if path.is_dir() {
                    path
                } else {
                    path.parent().map(Path::to_path_buf).unwrap_or(path)
                };
                if let Err(e) = self.open_workspace(&project_dir) {
                    self.set_status(e, true);
                }
            }
            PendingDialogKind::OpenScene => {
                if let Err(e) = self.open_scene_file_path(&path) {
                    self.set_status(e, true);
                }
            }
            PendingDialogKind::ImportAsset {
                entity_id,
                target_comp,
            } => match self.trigger_native_import_with(&path, self.import_ground) {
                Ok(rel_path) => {
                    self.pending_invalidated_assets.push(rel_path.clone());
                    if let (Some(sel_id), Some(comp_name)) = (entity_id, target_comp)
                        && let Some(ent) = self.scene_doc.entity(&sel_id).cloned()
                    {
                        match comp_name {
                            "mesh" => {
                                if let Some(Component::Mesh(mut m)) =
                                    ent.components.get("mesh").cloned()
                                    && let Ok(key) =
                                        self.ensure_asset_decl(AssetKind::Mesh, &rel_path)
                                {
                                    m.asset = key;
                                    let _ = self.commit_entity_component(
                                        &sel_id,
                                        "mesh",
                                        Component::Mesh(m),
                                    );
                                }
                            }
                            "script" => {
                                let comp = Component::Script(ScriptComponent {
                                    module: rel_path,
                                    props: BTreeMap::new(),
                                    run_while_paused: false,
                                });
                                let _ = self.commit_entity_component(&sel_id, "script", comp);
                            }
                            "audio" => {
                                if let Some(Component::Audio(mut a)) =
                                    ent.components.get("audio").cloned()
                                    && let Ok(key) =
                                        self.ensure_asset_decl(AssetKind::Audio, &rel_path)
                                {
                                    a.asset = key;
                                    let _ = self.commit_entity_component(
                                        &sel_id,
                                        "audio",
                                        Component::Audio(a),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Err(e) => self.set_status(e, true),
            },
        }
    }

    pub fn open_workspace(&mut self, project_dir: &Path) -> Result<(), String> {
        self.open_workspace_with_selection(project_dir, None, true)
    }

    fn open_workspace_with_selection(
        &mut self,
        project_dir: &Path,
        requested_selection: Option<&str>,
        save_recent: bool,
    ) -> Result<(), String> {
        self.shutdown_service();

        let workspace =
            Workspace::open(project_dir).map_err(|e| format!("failed to open workspace: {e}"))?;
        let scene_doc = workspace
            .read_scene(None)
            .map_err(|e| format!("failed to read active scene: {e}"))?;
        let is_2d = scene_doc.meta.space == SceneSpace::TwoD;
        let (world, _) = build_world(&workspace, &scene_doc)?;
        let validation_report = compute_validation(&scene_doc, &workspace, &world);
        let selected_entity = pick_default_selection(&scene_doc, requested_selection);
        let (orbit_target, orbit_yaw, orbit_pitch, orbit_distance, ortho_size) =
            init_orbit_from_world(&world, is_2d);

        self.known_head_revision = workspace.head_revision().map(ToOwned::to_owned);
        self.workspace.replace(workspace);
        self.scene_doc = scene_doc;
        self.world = world;
        self.edit_snapshot = None;
        self.mode = EditorMode::Edit;
        self.play_cursor_captured = false;
        self.is_2d = is_2d;
        self.orbit_target = orbit_target;
        self.orbit_yaw = orbit_yaw;
        self.orbit_pitch = orbit_pitch;
        self.orbit_distance = orbit_distance;
        self.ortho_size = ortho_size;
        self.env_draft = self.scene_doc.meta.environment.clone().unwrap_or_default();
        self.env_dirty = false;
        self.validation_report = validation_report;
        self.playtest_report = None;
        self.selected_entity = selected_entity;
        self.draft_entity_id = None;
        self.renaming_entity = None;
        self.code_editor = CodeEditorState::default();
        self.last_timeline_tick = None;
        self.active_settings_modal = None;
        self.project_settings_modal = None;
        self.show_welcome_overlay = false;
        self.viewport_target = None;
        self.dirty_project_reload = true;
        self.dirty_shader_reload = true;
        self.dirty_temporal_reset = true;

        self.refresh_supervisor_caches();
        self.refresh_asset_browser();
        self.sync_inspector_draft();
        if let Some(ws) = self.workspace.as_ref() {
            self.tabs.sync_initial_scene(ws.active_scene_path());
        }
        self.thumbnail_cache.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.renaming_asset = None;

        if save_recent {
            self.prefs.push_recent(project_dir);
            if self.persist_prefs {
                let _ = self.prefs.save();
            }
        }
        Ok(())
    }

    fn shutdown_service(&mut self) {
        if let (Some(rt), Some(client)) = (self.service_rt.take(), self.service_client.take()) {
            let _ = rt.block_on(client.leave(&self.client_id));
            if let Some(handle) = self.service_handle.take() {
                handle.shutdown();
                rt.block_on(handle.wait());
            }
        }
    }

    pub fn last_viewport_rect(&self) -> Rect {
        self.last_viewport_rect
    }

    pub fn panel_rects(&self) -> &EditorPanelRects {
        &self.panel_rects
    }

    pub fn clear_viewport_target(&mut self) {
        self.viewport_target = None;
    }

    pub fn has_service(&self) -> bool {
        self.service_client.is_some()
    }

    /// Discovers an active `.zulvox/service.json` daemon or starts an embedded loopback
    /// Workspace Service, then announces `human-editor` presence.
    pub fn connect_or_start_service(&mut self) {
        if self.service_client.is_some() || !self.workspace.is_open() {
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
        let active_scene = self
            .workspace
            .as_ref()
            .map(|w| w.active_scene_path().to_string());
        let req = PresenceHeartbeatRequest {
            client_id: self.client_id.clone(),
            kind: PresenceKind::HumanEditor,
            name: "Supervisor Editor".to_string(),
            active_scene,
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
                fov_deg: Some(self.prefs.viewport_fov_deg.clamp(25.0, 110.0)),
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
        let Some(ws) = self.workspace.as_ref() else {
            self.activity_cache.clear();
            self.notes_cache.clear();
            self.revision_cache = None;
            return;
        };
        self.activity_cache = ws.activity(40, None).unwrap_or_default();
        self.notes_cache = ws.read_notes(40).unwrap_or_default();
        if self.selected_revision.is_none()
            || !self
                .activity_cache
                .iter()
                .any(|e| Some(&e.revision_id) == self.selected_revision.as_ref())
        {
            self.selected_revision = self.activity_cache.first().map(|e| e.revision_id.clone());
        }
        self.revision_cache = self.selected_revision.as_deref().and_then(|id| {
            ws.read_revision(id)
                .ok()
                .or_else(|| read_revision_record(ws.root(), id))
        });
    }

    pub(crate) fn reload_scene_from_disk(&mut self) {
        let mut load_err: Option<String> = None;
        if let Some(ws) = self.workspace.as_mut() {
            let _ = ws.refresh_from_disk();
            self.known_head_revision = ws.head_revision().map(ToOwned::to_owned);
            if let Ok(doc) = ws.read_scene(None) {
                match build_world(ws, &doc) {
                    Ok((world, _)) => {
                        self.scene_doc = doc;
                        self.is_2d = self.scene_doc.meta.space == SceneSpace::TwoD;
                        self.env_draft =
                            self.scene_doc.meta.environment.clone().unwrap_or_default();
                        self.env_dirty = false;
                        self.world = world;
                        self.edit_snapshot = None;
                        self.mode = EditorMode::Edit;
                        self.play_cursor_captured = false;
                        self.step_clock.reset(Instant::now());
                        self.validation_report =
                            compute_validation(&self.scene_doc, ws, &self.world);
                        if let Some(ref sel) = self.selected_entity
                            && !self.scene_doc.entities.iter().any(|e| &e.id == sel)
                        {
                            self.selected_entity = pick_default_selection(&self.scene_doc, None);
                        }
                        self.draft_entity_id = None;
                        self.sync_inspector_draft();
                        self.dirty_temporal_reset = true;
                    }
                    Err(e) => {
                        load_err = Some(format!("Scene load failed: {e}"));
                    }
                }
            }
        }
        self.refresh_supervisor_caches();
        self.refresh_asset_browser();
        if let Some(err) = load_err {
            self.set_status(err, true);
        }
    }

    pub(crate) fn reload_script_engine(&mut self) {
        let built = {
            let Some(ws) = self.workspace.as_ref() else {
                return;
            };
            build_world(ws, &self.scene_doc)
        };
        match built {
            Ok((mut new_world, _)) => {
                new_world.entities = self.world.entities.clone();
                self.world = new_world;
                if let Some(ws) = self.workspace.as_ref() {
                    self.validation_report = compute_validation(&self.scene_doc, ws, &self.world);
                }
            }
            Err(e) => {
                self.set_status(format!("Script reload failed: {e}"), true);
            }
        }
    }

    pub(crate) fn format_and_handle_workspace_error(
        &mut self,
        action: &str,
        err: WorkspaceError,
    ) -> String {
        match err {
            WorkspaceError::Conflict {
                expected,
                actual,
                detail,
            } => {
                let msg = format!(
                    "Conflict during {action}: {detail} (expected {}, actual {}). Refreshed workspace.",
                    expected.as_deref().unwrap_or("none"),
                    actual.as_deref().unwrap_or("none"),
                );
                self.reload_scene_from_disk();
                self.set_status(msg.clone(), true);
                msg
            }
            WorkspaceError::ValidationRefused(report) => {
                let detail = if report.findings.is_empty() {
                    "validation failed".to_string()
                } else {
                    report
                        .findings
                        .iter()
                        .map(|f| format!("[{}] {}", f.code, f.message))
                        .collect::<Vec<_>>()
                        .join("; ")
                };
                let msg = format!("{action} failed validation: {detail}");
                self.set_status(msg.clone(), true);
                msg
            }
            other => {
                let msg = format!("{action} failed: {other}");
                self.set_status(msg.clone(), true);
                msg
            }
        }
    }

    pub(crate) fn commit_entity_add(
        &mut self,
        entity: EntityDoc,
        summary: &str,
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let expected = self.known_head_revision.clone();
        let entity_id = entity.id.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.entity_add_with_expected(
                None,
                &entity,
                "human",
                Some(summary),
                expected.as_deref(),
            ))
        } else {
            self.workspace.as_mut().unwrap().entity_add_with_expected(
                "human",
                None,
                entity,
                Some(summary),
                expected.as_deref(),
            )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_entity = Some(entity_id);
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                Ok(outcome.revision_id)
            }
            Err(e) => Err(self.format_and_handle_workspace_error("Add entity", e)),
        }
    }

    pub fn write_script_asset(
        &mut self,
        rel_path: &str,
        content: &str,
        summary: Option<&str>,
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.write_script(
                "human",
                rel_path,
                content,
                summary,
                expected.as_deref(),
            ))
        } else {
            self.workspace.as_mut().unwrap().write_script_with_expected(
                "human",
                rel_path,
                content,
                summary,
                expected.as_deref(),
            )
        };
        match res {
            Ok(out) => {
                self.known_head_revision = Some(out.revision_id.clone());
                self.record_undo_rev(out.revision_id.clone());
                self.selected_revision = Some(out.revision_id.clone());
                self.dirty_script_reload = true;
                self.pending_invalidated_assets.push(rel_path.to_string());
                self.reload_script_engine();
                self.refresh_asset_browser();
                self.refresh_supervisor_caches();
                Ok(out.revision_id)
            }
            Err(e) => {
                Err(self.format_and_handle_workspace_error(&format!("Write script {rel_path}"), e))
            }
        }
    }

    pub fn write_shader_asset(
        &mut self,
        rel_path: &str,
        content: &str,
        summary: Option<&str>,
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let expected = self.known_head_revision.clone();
        let res = self.workspace.as_mut().unwrap().write_shader_with_expected(
            "human",
            rel_path,
            content,
            summary,
            expected.as_deref(),
        );
        match res {
            Ok(out) => {
                self.known_head_revision = Some(out.revision_id.clone());
                self.record_undo_rev(out.revision_id.clone());
                self.selected_revision = Some(out.revision_id.clone());
                self.dirty_shader_reload = true;
                self.pending_invalidated_assets.push(rel_path.to_string());
                self.refresh_asset_browser();
                self.refresh_supervisor_caches();
                Ok(out.revision_id)
            }
            Err(e) => {
                Err(self.format_and_handle_workspace_error(&format!("Write shader {rel_path}"), e))
            }
        }
    }

    pub fn rename_asset(
        &mut self,
        old_rel: &str,
        new_rel: &str,
    ) -> Result<AssetRenameReport, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.rename_asset("human", old_rel, new_rel, expected.as_deref()))
        } else {
            self.workspace.as_mut().unwrap().rename_asset_with_expected(
                "human",
                old_rel,
                new_rel,
                expected.as_deref(),
            )
        };
        match res {
            Ok(rep) => {
                self.thumbnail_cache.remove(old_rel);
                self.known_head_revision = Some(rep.revision_id.clone());
                self.record_undo_rev(rep.revision_id.clone());
                self.selected_revision = Some(rep.revision_id.clone());
                self.pending_invalidated_assets.push(old_rel.to_string());
                self.pending_invalidated_assets.push(rep.new_path.clone());
                self.reload_scene_from_disk();
                self.set_status(
                    format!(
                        "Renamed -> {} ({} scenes, {} prefabs)",
                        rep.new_path,
                        rep.updated_scenes.len(),
                        rep.updated_prefabs.len()
                    ),
                    false,
                );
                Ok(rep)
            }
            Err(e) => Err(self.format_and_handle_workspace_error("Rename asset", e)),
        }
    }

    pub fn commit_entity_component(
        &mut self,
        entity_id: &str,
        key: &str,
        comp: Component,
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let val = comp.inner_value();
        let summary = format!("Updated component '{key}' on '{entity_id}'");
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.entity_set_component_with_expected(
                None,
                entity_id,
                key,
                val,
                "human",
                Some(&summary),
                expected.as_deref(),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .entity_set_component_with_expected(
                    "human",
                    None,
                    entity_id,
                    key,
                    val,
                    Some(&summary),
                    expected.as_deref(),
                )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.set_status(format!("Committed {key} ({})", outcome.revision_id), false);
                Ok(outcome.revision_id)
            }
            Err(e) => Err(self.format_and_handle_workspace_error(&format!("Commit {key}"), e)),
        }
    }

    pub fn remove_entity_component(
        &mut self,
        entity_id: &str,
        key: &str,
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let summary = format!("Removed component '{key}' from '{entity_id}'");
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            let Some(idx) = self
                .scene_doc
                .entities
                .iter()
                .position(|e| e.id == entity_id)
            else {
                return Err(format!("entity '{entity_id}' not found"));
            };
            let ops = serde_json::json!([
                { "op": "remove", "path": format!("/entities/{idx}/components/{key}") }
            ]);
            rt.block_on(client.patch_scene_with_expected(
                None,
                &ops,
                "human",
                &summary,
                expected.as_deref(),
                Some(entity_id),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .entity_remove_component_with_expected(
                    "human",
                    None,
                    entity_id,
                    key,
                    Some(&summary),
                    expected.as_deref(),
                )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.set_status(format!("Removed {key} ({})", outcome.revision_id), false);
                Ok(outcome.revision_id)
            }
            Err(e) => Err(self.format_and_handle_workspace_error(&format!("Remove {key}"), e)),
        }
    }

    pub fn commit_environment(&mut self, env: EnvironmentConfig) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            let op = if self.scene_doc.meta.environment.is_some() {
                "replace"
            } else {
                "add"
            };
            let ops = serde_json::json!([
                { "op": op, "path": "/meta/environment", "value": env }
            ]);
            rt.block_on(client.patch_scene_with_expected(
                None,
                &ops,
                "human",
                "Updated scene environment",
                expected.as_deref(),
                None,
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .set_scene_environment_with_expected(
                    "human",
                    None,
                    env,
                    Some("Updated scene environment"),
                    expected.as_deref(),
                )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.env_dirty = false;
                self.reload_scene_from_disk();
                self.dirty_temporal_reset = true;
                self.set_status(format!("Committed env ({})", outcome.revision_id), false);
                Ok(outcome.revision_id)
            }
            Err(e) => Err(self.format_and_handle_workspace_error("Commit environment", e)),
        }
    }

    pub fn rename_entity(&mut self, entity_id: &str, new_name: &str) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("entity name must not be empty".to_string());
        }
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let expected = self.known_head_revision.clone();
        let summary = format!("Renamed '{entity_id}' to '{trimmed}'");
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            let Some(idx) = self
                .scene_doc
                .entities
                .iter()
                .position(|e| e.id == entity_id)
            else {
                return Err(format!("entity '{entity_id}' not found"));
            };
            let ops = serde_json::json!([
                { "op": "replace", "path": format!("/entities/{idx}/name"), "value": trimmed }
            ]);
            rt.block_on(client.patch_scene_with_expected(
                None,
                &ops,
                "human",
                &summary,
                expected.as_deref(),
                Some(entity_id),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .entity_rename_with_expected(
                    "human",
                    None,
                    entity_id,
                    trimmed,
                    Some(&summary),
                    expected.as_deref(),
                )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.set_status(format!("Renamed '{entity_id}'"), false);
                Ok(outcome.revision_id)
            }
            Err(e) => Err(self.format_and_handle_workspace_error("Rename entity", e)),
        }
    }

    pub fn reparent_entity(&mut self, entity_id: &str, parent: Option<&str>) {
        if !self.workspace.is_open() {
            return;
        }
        if parent == Some(entity_id) {
            self.set_status("Cannot parent an entity to itself", true);
            return;
        }
        let summary = match parent {
            Some(p) => format!("Reparented '{entity_id}' under '{p}'"),
            None => format!("Reparented '{entity_id}' to root"),
        };
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            let Some(idx) = self
                .scene_doc
                .entities
                .iter()
                .position(|e| e.id == entity_id)
            else {
                self.set_status(format!("entity '{entity_id}' not found"), true);
                return;
            };
            let parent_val = match parent {
                Some(p) => serde_json::Value::String(p.to_string()),
                None => serde_json::Value::Null,
            };
            let ops = serde_json::json!([
                { "op": "add", "path": format!("/entities/{idx}/parent"), "value": parent_val }
            ]);
            rt.block_on(client.patch_scene_with_expected(
                None,
                &ops,
                "human",
                &summary,
                expected.as_deref(),
                Some(entity_id),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .entity_reparent_with_expected(
                    "human",
                    None,
                    entity_id,
                    parent,
                    Some(&summary),
                    expected.as_deref(),
                )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id);
                self.reload_scene_from_disk();
                self.set_status(summary, false);
            }
            Err(e) => {
                let _ = self.format_and_handle_workspace_error("Reparent entity", e);
            }
        }
    }

    pub fn duplicate_selected_entity(&mut self) {
        let Some(sel_id) = self.selected_entity.clone() else {
            return;
        };
        self.duplicate_entity(&sel_id);
    }

    pub fn duplicate_entity(&mut self, entity_id: &str) {
        let Some(orig) = self.scene_doc.entity(entity_id).cloned() else {
            return;
        };
        if !self.workspace.is_open() {
            return;
        }
        let mut idx = 1u32;
        let new_id = loop {
            let cand = format!("{entity_id}_copy_{idx}");
            if self.scene_doc.entity(&cand).is_none() {
                break cand;
            }
            idx += 1;
        };
        let mut clone = orig;
        clone.id = new_id.clone();
        clone.name = format!("{} Copy", clone.name);
        clone.transform.position[0] += 1.0;
        let summary = format!("Duplicated '{entity_id}' as '{new_id}'");
        if self.commit_entity_add(clone, &summary).is_ok() {
            self.set_status(format!("Duplicated -> '{new_id}'"), false);
        }
    }

    pub fn create_entity_preset(&mut self, kind: EntityCreateKind, parent_id: Option<&str>) {
        if !self.workspace.is_open() {
            return;
        }
        let prefix = match kind {
            EntityCreateKind::Empty => "empty",
            EntityCreateKind::Box => "box",
            EntityCreateKind::Sphere => "sphere",
            EntityCreateKind::Capsule => "capsule",
            EntityCreateKind::PointLight => "point_light",
            EntityCreateKind::DirectionalLight => "dir_light",
            EntityCreateKind::Camera => "camera",
            EntityCreateKind::Trigger => "trigger",
        };
        let id = loop {
            let candidate = format!("{prefix}_{}", self.prop_counter);
            self.prop_counter += 1;
            if self.scene_doc.entity(&candidate).is_none() {
                break candidate;
            }
        };
        let label = match kind {
            EntityCreateKind::Empty => format!("Empty {id}"),
            EntityCreateKind::Box => format!("Box {id}"),
            EntityCreateKind::Sphere => format!("Sphere {id}"),
            EntityCreateKind::Capsule => format!("Capsule {id}"),
            EntityCreateKind::PointLight => format!("Point Light {id}"),
            EntityCreateKind::DirectionalLight => format!("Directional Light {id}"),
            EntityCreateKind::Camera => format!("Camera {id}"),
            EntityCreateKind::Trigger => format!("Trigger {id}"),
        };
        let mut ent = EntityDoc::new(id.clone(), label);
        ent.parent = parent_id.map(ToOwned::to_owned);
        ent.transform.position = if parent_id.is_some() {
            [0.0, 0.0, 0.0]
        } else {
            [
                self.orbit_target.x,
                self.orbit_target.y
                    + match kind {
                        EntityCreateKind::PointLight | EntityCreateKind::Camera => 2.5,
                        EntityCreateKind::DirectionalLight => 8.0,
                        _ if !self.is_2d => 0.5,
                        _ => 0.0,
                    },
                self.orbit_target.z,
            ]
        };

        let make_mesh = |asset: &str, color: &str| {
            Component::Mesh(MeshComponent {
                asset: asset.to_string(),
                material: None,
                color: Some(color.to_string()),
                cast_shadow: true,
                receive_shadow: true,
                shader: None,
                shader_params: BTreeMap::new(),
                albedo_map: None,
                normal_map: None,
                metallic_roughness_map: None,
                emissive_map: None,
                ao_map: None,
                metallic: Some(0.1),
                roughness: Some(0.5),
                normal_scale: None,
                emissive: None,
                emissive_strength: None,
                alpha_mode: None,
                alpha_cutoff: None,
                opacity: None,
                transmission: None,
                ior: None,
                double_sided: None,
                outline: None,
            })
        };

        match kind {
            EntityCreateKind::Empty => {}
            EntityCreateKind::Box => {
                ent.tags.push("prop".to_string());
                ent.components.insert(make_mesh("builtin:box", "#38bdf8"));
            }
            EntityCreateKind::Sphere => {
                ent.tags.push("prop".to_string());
                ent.components
                    .insert(make_mesh("builtin:sphere", "#a855f7"));
            }
            EntityCreateKind::Capsule => {
                ent.tags.push("prop".to_string());
                ent.components
                    .insert(make_mesh("builtin:capsule", "#2dd4bf"));
            }
            EntityCreateKind::PointLight => {
                ent.tags.push("light".to_string());
                ent.components.insert(Component::Light(LightComponent {
                    kind: LightKind::Point,
                    color: "#fde68a".to_string(),
                    intensity: 5.0,
                    range: Some(16.0),
                    angle_deg: None,
                    cast_shadow: false,
                }));
            }
            EntityCreateKind::DirectionalLight => {
                ent.tags.push("light".to_string());
                ent.components.insert(Component::Light(LightComponent {
                    kind: LightKind::Directional,
                    color: "#fff7ed".to_string(),
                    intensity: 2.5,
                    range: None,
                    angle_deg: None,
                    cast_shadow: true,
                }));
            }
            EntityCreateKind::Camera => {
                ent.tags.push("camera".to_string());
                ent.components.insert(Component::Camera(CameraComponent {
                    kind: if self.is_2d {
                        CameraKind::Ortho2d
                    } else {
                        CameraKind::ThirdPerson
                    },
                    projection: if self.is_2d {
                        CameraProjection::Orthographic
                    } else {
                        CameraProjection::Perspective
                    },
                    fov: (!self.is_2d).then_some(58.0),
                    ortho_size: self.is_2d.then_some(12.0),
                    near: Some(0.1),
                    far: Some(300.0),
                    ..CameraComponent::default()
                }));
            }
            EntityCreateKind::Trigger => {
                ent.tags.push("trigger".to_string());
                ent.components.insert(Component::Trigger(TriggerComponent {
                    event: format!("trigger_{id}"),
                    once: false,
                }));
            }
        }

        let summary = format!("Added entity '{id}'");
        if let Ok(rev) = self.commit_entity_add(ent, &summary) {
            self.set_status(format!("Added '{id}' ({rev})"), false);
        }
    }

    pub fn focus_selected_entity(&mut self) {
        if let Some(ref sel) = self.selected_entity
            && let Some(ent) = self.world.entities.get(sel)
        {
            self.orbit_target = Vec3::from_array(ent.transform.position);
            if !self.is_2d {
                self.orbit_distance = self.orbit_distance.clamp(4.0, 12.0);
            }
            self.set_status(format!("Focused on '{sel}'"), false);
        }
    }

    pub fn frame_scene_camera(&mut self) {
        let (target, yaw, pitch, dist, ortho) = init_orbit_from_world(&self.world, self.is_2d);
        self.orbit_target = target;
        self.orbit_yaw = yaw;
        self.orbit_pitch = pitch;
        self.orbit_distance = dist;
        self.ortho_size = ortho;
    }

    pub fn save_active_scene(&mut self) {
        if !self.workspace.is_open() {
            return;
        }
        if let Some(ref sel) = self.selected_entity.clone()
            && let Some(ent) = self.world.entities.get(sel).cloned()
            && let Some(saved) = self.scene_doc.entity(sel)
            && saved.transform != ent.transform
        {
            self.commit_entity_transform(sel, ent.transform, "Saved transform");
        }
        if self.env_dirty {
            let env = self.env_draft.clone();
            let _ = self.commit_environment(env);
        }
        if self.prefs.auto_validate_on_save {
            self.run_validation_now();
        } else {
            self.set_status("Scene saved", false);
        }
    }

    pub fn run_validation_now(&mut self) {
        let Some(ws) = self.workspace.as_ref() else {
            return;
        };
        self.validation_report = compute_validation(&self.scene_doc, ws, &self.world);
        if self.validation_report.errors == 0 {
            self.set_status(
                format!(
                    "Validation OK (0 errors, {} warnings)",
                    self.validation_report.warnings
                ),
                false,
            );
        } else {
            self.set_status(
                format!("Validation: {} errors", self.validation_report.errors),
                true,
            );
            self.supervisor_tab = SupervisorTab::Diagnostics;
        }
    }

    pub fn toggle_play_mode(&mut self) {
        if self.mode == EditorMode::Play {
            self.return_to_edit();
        } else {
            self.enter_play();
        }
    }

    pub fn reset_layout(&mut self) {
        self.show_hierarchy_panel = true;
        self.show_inspector_panel = true;
        self.show_supervisor_panel = true;
        self.bottom_panel_expanded = false;
        self.inspector_tab = InspectorTab::Entity;
        self.supervisor_tab = SupervisorTab::ActivityDiff;
        self.set_status("Layout reset", false);
    }

    fn sync_inspector_draft(&mut self) {
        if self.draft_entity_id != self.selected_entity {
            self.draft_entity_id = self.selected_entity.clone();
            if let Some(ref id) = self.selected_entity
                && let Some(ent) = self.world.entities.get(id)
            {
                self.name_draft = ent.name.clone();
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
            self.name_draft = ent.name.clone();
            self.pos_draft = ent.transform.position;
            self.rot_deg_draft = quat_to_euler_deg(ent.transform.rotation);
            self.scale_draft = ent.transform.scale;
        }
    }

    pub fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_toast = Some((msg.into(), is_error));
    }

    pub fn known_head_revision(&self) -> Option<&str> {
        self.known_head_revision.as_deref()
    }

    pub fn sim_accum_s(&self) -> f64 {
        self.step_clock.accum_s
    }

    pub fn tick_playback(&mut self, dt_s: f64) {
        let hard_paused = self.mode != EditorMode::Play || self.world.clock.paused;
        let fixed_dt = self.world.clock.fixed_dt.max(1.0 / 240.0);
        self.step_clock
            .advance_dt(dt_s, hard_paused, false, fixed_dt);
        if hard_paused {
            return;
        }
        let world = &mut self.world;
        self.step_clock.step_ticks(fixed_dt, || {
            world.step_tick();
        });
    }

    pub fn handle_play_device_mouse_motion(&mut self, dx: f64, dy: f64) {
        if self.mode == EditorMode::Play && self.play_cursor_captured {
            self.world.apply_player_look_delta(0, dx as f32, dy as f32);
        }
    }

    pub fn enter_play(&mut self) {
        if !self.workspace.is_open() {
            return;
        }
        if self.mode == EditorMode::Edit {
            self.edit_snapshot = self.world.snapshot().ok();
        }
        self.step_clock.reset(Instant::now());
        self.mode = EditorMode::Play;
        self.dragging_axis = None;
        // Auto-capture cursor for FirstPerson cameras if lock_cursor != Some(false).
        let is_fp = self.scene_doc.entities.iter().any(|e| {
            matches!(
                e.components.get("camera"),
                Some(Component::Camera(c)) if c.primary && c.kind == CameraKind::FirstPerson && c.lock_cursor != Some(false)
            )
        });
        self.play_cursor_captured = is_fp;
    }

    pub fn clear_play_inputs(&mut self) {
        self.play_cursor_captured = false;
        self.play_held_jump = false;
        self.play_held_interact = false;
        if self.mode == EditorMode::Play {
            let held: Vec<String> = self.world.input.buttons_held.iter().cloned().collect();
            self.world.apply_player_input(
                0,
                InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([0.0, 0.0]),
                    frames: None,
                },
            );
            self.world.apply_player_input(
                0,
                InputCommand {
                    action: "look".to_string(),
                    pressed: None,
                    axis: Some([0.0, 0.0]),
                    frames: None,
                },
            );
            let look_d = self.world.player_look_delta(0);
            if look_d[0] != 0.0 || look_d[1] != 0.0 {
                self.world
                    .apply_player_look_delta(0, -look_d[0], -look_d[1]);
            }
            for action in ["jump", "interact"] {
                self.world.apply_player_input(
                    0,
                    InputCommand {
                        action: action.to_string(),
                        pressed: Some(false),
                        axis: None,
                        frames: None,
                    },
                );
            }
            for action in held {
                if action != "jump" && action != "interact" {
                    self.world.apply_player_input(
                        0,
                        InputCommand {
                            action,
                            pressed: Some(false),
                            axis: None,
                            frames: None,
                        },
                    );
                }
            }
        }
    }

    pub fn pause_play(&mut self) {
        if self.mode == EditorMode::Play {
            self.clear_play_inputs();
            self.mode = EditorMode::Paused;
            self.step_clock.reset(Instant::now());
        }
    }

    pub fn return_to_edit(&mut self) {
        self.clear_play_inputs();
        if let Some(snap) = self.edit_snapshot.take() {
            let _ = self.world.restore(&snap);
        }
        self.mode = EditorMode::Edit;
        self.step_clock.reset(Instant::now());
        self.force_sync_draft_from_world();
    }

    pub fn step_once(&mut self) {
        if !self.workspace.is_open() {
            return;
        }
        if self.mode == EditorMode::Edit {
            self.edit_snapshot = self.world.snapshot().ok();
        }
        self.step_clock.reset(Instant::now());
        self.world.step_tick();
        self.mode = EditorMode::Paused;
        self.play_cursor_captured = false;
        self.force_sync_draft_from_world();
    }

    pub(crate) fn commit_entity_transform(
        &mut self,
        entity_id: &str,
        transform: TransformDoc,
        summary: &str,
    ) {
        if !self.workspace.is_open() {
            return;
        }
        let Some(idx) = self
            .scene_doc
            .entities
            .iter()
            .position(|e| e.id == entity_id)
        else {
            return;
        };
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.set_entity_transform_with_expected(
                None,
                entity_id,
                transform,
                "human",
                summary,
                expected.as_deref(),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .set_entity_transform_with_expected(
                    None,
                    entity_id,
                    transform,
                    "human",
                    summary,
                    expected.as_deref(),
                )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.scene_doc.entities[idx].transform = transform;
                if let Some(ent) = self.world.entities.get_mut(entity_id) {
                    ent.prev_transform = transform;
                    ent.transform = transform;
                }
                if let Some(ws_ref) = self.workspace.as_ref() {
                    self.validation_report =
                        compute_validation(&self.scene_doc, ws_ref, &self.world);
                }
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.refresh_supervisor_caches();
                self.force_sync_draft_from_world();
                self.set_status(format!("Committed {}", outcome.revision_id), false);
            }
            Err(e) => {
                let _ = self.format_and_handle_workspace_error("Set transform", e);
            }
        }
    }

    fn add_prop_entity(&mut self) {
        self.create_entity_preset(EntityCreateKind::Box, None);
    }

    pub(crate) fn delete_selected_entity(&mut self) {
        let Some(id) = self.selected_entity.clone() else {
            return;
        };
        self.delete_entity_by_id(&id);
    }

    fn delete_entity_by_id(&mut self, id: &str) {
        if !self.workspace.is_open() {
            return;
        }
        let summary = format!("Deleted entity '{id}'");
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.entity_delete_with_expected(
                None,
                id,
                "human",
                Some(&summary),
                expected.as_deref(),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .entity_delete_with_expected("human", None, id, Some(&summary), expected.as_deref())
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                if self.selected_entity.as_deref() == Some(id) {
                    self.selected_entity = None;
                }
                self.reload_scene_from_disk();
                self.set_status(format!("Deleted '{id}' ({})", outcome.revision_id), false);
            }
            Err(e) => {
                let _ = self.format_and_handle_workspace_error("Delete entity", e);
            }
        }
    }

    pub(crate) fn run_scene_playtest(&mut self) {
        let built = {
            let Some(ws) = self.workspace.as_ref() else {
                return;
            };
            build_world(ws, &self.scene_doc)
        };
        let mut test_world = match built {
            Ok((w, _)) => w,
            Err(e) => {
                self.set_status(format!("Playtest init failed: {e}"), true);
                return;
            }
        };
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

    pub fn record_undo_rev(&mut self, rev_id: String) {
        if self.undo_stack.last().map(String::as_str) != Some(rev_id.as_str()) {
            self.undo_stack.push(rev_id);
        }
        self.redo_stack.clear();
    }

    pub fn perform_undo(&mut self) -> Option<String> {
        let rev_id = self.undo_stack.last().cloned()?;
        let new_rev = self.revert_revision_returning_id(&rev_id)?;
        self.undo_stack.pop();
        self.redo_stack.push(new_rev.clone());
        Some(new_rev)
    }

    pub fn perform_redo(&mut self) -> Option<String> {
        let rev_id = self.redo_stack.last().cloned()?;
        let new_rev = self.revert_revision_returning_id(&rev_id)?;
        self.redo_stack.pop();
        self.undo_stack.push(new_rev.clone());
        Some(new_rev)
    }

    fn revert_revision_returning_id(&mut self, rev_id: &str) -> Option<String> {
        if !self.workspace.is_open() {
            return None;
        }
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.revert_with_expected(rev_id, "human", expected.as_deref(), false))
                .map(|r| r.revision_id)
        } else {
            self.workspace.as_mut().unwrap().revert_with_options(
                "human",
                rev_id,
                expected.as_deref(),
                false,
            )
        };
        match res {
            Ok(new_rev) => {
                self.known_head_revision = Some(new_rev.clone());
                self.selected_revision = Some(new_rev.clone());
                self.reload_scene_from_disk();
                let changed_files = self
                    .revision_cache
                    .as_ref()
                    .map(|rec| rec.changed_files.clone())
                    .unwrap_or_default();
                for f in &changed_files {
                    self.pending_invalidated_assets.push(f.clone());
                    if f.ends_with(".wgsl") {
                        self.dirty_shader_reload = true;
                    }
                    if f.ends_with(".ts") || f.ends_with(".js") || f.ends_with(".mjs") {
                        self.dirty_script_reload = true;
                    }
                }
                if let Some(tl_rel) = self.timeline.rel_path.clone()
                    && changed_files.iter().any(|f| f == &tl_rel)
                {
                    let disk_raw = self
                        .workspace
                        .as_ref()
                        .and_then(|w| w.read_text_file(&tl_rel).ok());
                    match disk_raw {
                        Some(raw) => {
                            if let Err(err) =
                                self.timeline.load_json_preserving_state(&tl_rel, &raw)
                            {
                                self.timeline.status_msg = Some((err, true));
                            } else {
                                self.timeline.dirty = false;
                                self.timeline.status_msg =
                                    Some((format!("Reloaded ({new_rev})"), false));
                            }
                        }
                        None => {
                            self.timeline.rel_path = None;
                            self.timeline.doc = None;
                            self.timeline.raw_json = None;
                            self.timeline.playing = false;
                            self.timeline.dirty = false;
                            self.timeline.status_msg =
                                Some((format!("Reverted deleted '{tl_rel}'"), false));
                        }
                    }
                    self.last_timeline_tick = None;
                }
                if let Some(ng_rel) = self.node_graph.doc.as_ref().map(|d| d.rel_path.clone())
                    && changed_files.iter().any(|f| f == &ng_rel)
                {
                    let disk_raw = self
                        .workspace
                        .as_ref()
                        .and_then(|w| w.read_text_file(&ng_rel).ok());
                    match disk_raw {
                        Some(raw) => {
                            if let Err(err) = self
                                .node_graph
                                .load_json_preserving_selection(&ng_rel, &raw)
                            {
                                self.node_graph.status_msg = Some((err, true));
                            } else {
                                if let Some(doc) = self.node_graph.doc.as_mut() {
                                    doc.dirty = false;
                                }
                                self.node_graph.status_msg =
                                    Some((format!("Reloaded ({new_rev})"), false));
                            }
                        }
                        None => {
                            self.node_graph.doc = None;
                            self.node_graph.selected_node = None;
                            self.node_graph.status_msg =
                                Some((format!("Reverted deleted '{ng_rel}'"), false));
                        }
                    }
                }
                self.set_status(format!("Reverted {rev_id} -> {new_rev}"), false);
                Some(new_rev)
            }
            Err(e) => {
                let _ = self.format_and_handle_workspace_error(&format!("Revert {rev_id}"), e);
                None
            }
        }
    }

    pub(crate) fn revert_revision(&mut self, rev_id: &str) {
        let _ = self.revert_revision_returning_id(rev_id);
    }

    pub fn open_scene_in_tab(&mut self, rel_path: &str) {
        let Some(ws) = self.workspace.as_mut() else {
            return;
        };
        match ws.set_active_scene(rel_path) {
            Ok(_) => {
                self.tabs.open_scene_tab(rel_path);
                self.reload_scene_from_disk();
                self.set_status(format!("Opened scene tab: {rel_path}"), false);
            }
            Err(e) => self.set_status(format!("Open scene failed: {e}"), true),
        }
    }

    pub fn open_prefab_in_stage(&mut self, rel_path: &str) {
        let prefab_res = {
            let Some(ws) = self.workspace.as_ref() else {
                return;
            };
            ws.read_prefab(rel_path)
        };
        match prefab_res {
            Ok(prefab_doc) => {
                let preview_scene =
                    EditorTabsState::build_prefab_preview_scene(&prefab_doc, self.is_2d);
                let built = {
                    let ws = self.workspace.as_ref().unwrap();
                    build_world(ws, &preview_scene)
                };
                match built {
                    Ok((world, _)) => {
                        self.tabs.open_prefab_stage(rel_path, prefab_doc);
                        self.scene_doc = preview_scene;
                        self.world = world;
                        self.selected_entity = pick_default_selection(&self.scene_doc, None);
                        self.draft_entity_id = None;
                        self.sync_inspector_draft();
                        self.dirty_temporal_reset = true;
                        self.set_status(format!("Opened Prefab Stage: {rel_path}"), false);
                    }
                    Err(e) => self.set_status(format!("Open prefab failed: {e}"), true),
                }
            }
            Err(e) => self.set_status(format!("Open prefab failed: {e}"), true),
        }
    }

    fn handle_tab_bar_action(&mut self, action: TabBarAction) {
        match action {
            TabBarAction::None => {}
            TabBarAction::SwitchTo(idx) => {
                if idx < self.tabs.tabs.len() {
                    self.tabs.active_index = idx;
                    match self.tabs.tabs[idx].clone() {
                        EditorDocumentTab::Scene { rel_path, .. } => {
                            if let Some(ws) = self.workspace.as_mut() {
                                let _ = ws.set_active_scene(&rel_path);
                            }
                            self.reload_scene_from_disk();
                        }
                        EditorDocumentTab::PrefabStage { prefab_doc, .. } => {
                            let preview_scene = EditorTabsState::build_prefab_preview_scene(
                                &prefab_doc,
                                self.is_2d,
                            );
                            let built = {
                                let Some(ws) = self.workspace.as_ref() else {
                                    return;
                                };
                                build_world(ws, &preview_scene)
                            };
                            match built {
                                Ok((world, _)) => {
                                    self.scene_doc = preview_scene;
                                    self.world = world;
                                    self.selected_entity =
                                        pick_default_selection(&self.scene_doc, None);
                                    self.draft_entity_id = None;
                                    self.sync_inspector_draft();
                                    self.dirty_temporal_reset = true;
                                }
                                Err(e) => {
                                    self.set_status(format!("Prefab stage load failed: {e}"), true);
                                }
                            }
                        }
                    }
                }
            }
            TabBarAction::Close(idx) => {
                if let Some(next_idx) = self.tabs.close_tab(idx) {
                    self.handle_tab_bar_action(TabBarAction::SwitchTo(next_idx));
                }
            }
            TabBarAction::SaveActivePrefab => {
                if !self.workspace.is_open() {
                    return;
                }
                let expected = self.known_head_revision.clone();
                let res = self.tabs.save_active_prefab_with_expected(
                    self.workspace.as_mut().unwrap(),
                    &self.scene_doc,
                    expected.as_deref(),
                );
                match res {
                    Ok((rel, rev)) => {
                        self.known_head_revision = Some(rev.clone());
                        self.record_undo_rev(rev.clone());
                        self.refresh_supervisor_caches();
                        self.refresh_asset_browser();
                        self.set_status(format!("Saved prefab '{rel}' ({rev})"), false);
                    }
                    Err(e) => {
                        let _ = self.format_and_handle_workspace_error("Save prefab", e);
                    }
                }
            }
        }
    }

    pub fn apply_viewport_brush_at_uv(&mut self, uv: [f32; 2]) -> Result<Option<String>, String> {
        let cam_override = self.active_camera_override();
        let cam_basis = resolve_camera_basis(&self.world, 1.0, cam_override.as_ref());
        let world_pos = viewport_uv_to_world_pos(&cam_basis, uv, self.is_2d, 0.0, false);

        match self.painter.tool_mode {
            ViewportToolMode::TerrainBrush => {
                let target_id = self
                    .selected_entity
                    .clone()
                    .filter(|id| {
                        self.scene_doc
                            .entity(id)
                            .is_some_and(|e| e.components.contains_key("terrain"))
                    })
                    .or_else(|| {
                        self.scene_doc
                            .entities
                            .iter()
                            .find(|e| e.components.contains_key("terrain"))
                            .map(|e| e.id.clone())
                    })
                    .ok_or_else(|| "No entity with a 'terrain' component in scene".to_string())?;
                let ent = self.scene_doc.entity(&target_id).unwrap();
                let Some(Component::Terrain(mut terrain)) = ent.components.get("terrain").cloned()
                else {
                    return Ok(None);
                };
                let local_xz = [
                    world_pos[0] - ent.transform.position[0],
                    world_pos[2] - ent.transform.position[2],
                ];
                if apply_terrain_brush_op(&mut terrain, local_xz, &self.painter) {
                    let rev = self.commit_entity_component(
                        &target_id,
                        "terrain",
                        Component::Terrain(terrain),
                    )?;
                    return Ok(Some(rev));
                }
                Ok(None)
            }
            ViewportToolMode::TilemapBrush => {
                let target_id = self
                    .selected_entity
                    .clone()
                    .filter(|id| {
                        self.scene_doc
                            .entity(id)
                            .is_some_and(|e| e.components.contains_key("tilemap"))
                    })
                    .or_else(|| {
                        self.scene_doc
                            .entities
                            .iter()
                            .find(|e| e.components.contains_key("tilemap"))
                            .map(|e| e.id.clone())
                    })
                    .ok_or_else(|| "No entity with a 'tilemap' component in scene".to_string())?;
                let ent = self.scene_doc.entity(&target_id).unwrap();
                let Some(Component::Tilemap(mut tilemap)) = ent.components.get("tilemap").cloned()
                else {
                    return Ok(None);
                };
                let local_xy = [
                    world_pos[0] - ent.transform.position[0],
                    world_pos[1] - ent.transform.position[1],
                ];
                if apply_tilemap_brush_cell(&mut tilemap, local_xy, &self.painter) {
                    let rev = self.commit_entity_component(
                        &target_id,
                        "tilemap",
                        Component::Tilemap(tilemap),
                    )?;
                    return Ok(Some(rev));
                }
                Ok(None)
            }
            ViewportToolMode::SelectGizmo => Ok(None),
        }
    }

    /// Renders the live 3D/2D `World` into the offscreen viewport texture registered as `TextureId::User(1)`
    /// and fulfills any pending click-to-pick request.
    pub fn clear_dirty_project_reload(&mut self) {
        self.dirty_project_reload = false;
    }

    pub fn render_viewport(
        &mut self,
        renderer: &mut WgpuRenderer,
        painter: &mut EguiWgpuPainter,
        pixels_per_point: f32,
    ) {
        let start = Instant::now();
        if self.dirty_project_reload {
            let root_opt = self.workspace.as_ref().map(|w| w.root().to_path_buf());
            renderer.set_project_root(root_opt);
            self.dirty_project_reload = false;
            self.dirty_shader_reload = false;
            self.dirty_script_reload = false;
            self.pending_invalidated_assets.clear();
            self.dirty_temporal_reset = true;
        }
        if self.dirty_shader_reload {
            renderer.invalidate_custom_shaders();
            self.dirty_shader_reload = false;
            self.dirty_temporal_reset = true;
        }
        if self.dirty_script_reload {
            renderer.invalidate_scripts();
            self.dirty_script_reload = false;
        }
        if !self.pending_invalidated_assets.is_empty() {
            for asset in self.pending_invalidated_assets.drain(..) {
                renderer.invalidate_asset(&asset);
            }
            self.dirty_temporal_reset = true;
        }
        renderer.ignore_manifest_render_res = true;
        if self.graphics_dirty || self.applied_graphics_preset != self.graphics_preset {
            let mut next_override = if self.graphics_dirty {
                self.graphics_override.clone()
            } else {
                let ov = self.graphics_preset.map(GraphicsSettings::from_preset);
                self.graphics_override = ov.clone();
                ov
            };
            if let Some(ref mut ov) = next_override {
                ov.render_width = None;
                ov.render_height = None;
            }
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

        if !self.workspace.is_open() {
            self.last_render_ms = start.elapsed().as_secs_f32() * 1000.0;
            return;
        }

        let ppp = pixels_per_point.max(0.5);
        let vw = (self.last_viewport_rect.width() * ppp).round().max(64.0) as u32;
        let vh = (self.last_viewport_rect.height() * ppp).round().max(64.0) as u32;

        let needs_alloc = self
            .viewport_target
            .as_ref()
            .is_none_or(|t| t.size != [vw, vh]);
        if needs_alloc {
            if self.viewport_target.is_some() {
                let _ = renderer.notify_streamline_resize_pre(None, vw, vh);
            }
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
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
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
            renderer.set_selected_entity(self.selected_entity.clone());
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
        self.last_render_ms = start.elapsed().as_secs_f32() * 1000.0;
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        let wants_kb = ctx.egui_wants_keyboard_input();
        let (
            ctrl,
            n,
            o,
            s,
            i_key,
            z,
            y,
            shift,
            d,
            del,
            f_key,
            q_key,
            w_key,
            e_key,
            r_key,
            f5,
            f7,
            esc,
            zoom_in,
            zoom_out,
            zoom_reset,
        ) = ctx.input(|i| {
            (
                i.modifiers.ctrl || i.modifiers.command,
                i.key_pressed(Key::N),
                i.key_pressed(Key::O),
                i.key_pressed(Key::S),
                i.key_pressed(Key::I),
                i.key_pressed(Key::Z),
                i.key_pressed(Key::Y),
                i.modifiers.shift,
                i.key_pressed(Key::D),
                i.key_pressed(Key::Delete),
                i.key_pressed(Key::F),
                i.key_pressed(Key::Q),
                i.key_pressed(Key::W),
                i.key_pressed(Key::E),
                i.key_pressed(Key::R),
                i.key_pressed(Key::F5),
                i.key_pressed(Key::F7),
                i.key_pressed(Key::Escape),
                i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals),
                i.key_pressed(Key::Minus),
                i.key_pressed(Key::Num0),
            )
        });

        if ctrl && (zoom_in || zoom_out || zoom_reset) {
            let next = if zoom_reset {
                1.0
            } else if zoom_in {
                ((self.prefs.ui_scale + 0.1) * 10.0).round() / 10.0
            } else {
                ((self.prefs.ui_scale - 0.1) * 10.0).round() / 10.0
            };
            self.prefs.ui_scale = next.clamp(0.8, 2.0);
            ctx.set_zoom_factor(self.prefs.ui_scale);
            if self.persist_prefs {
                let _ = self.prefs.save();
            }
            self.set_status(
                format!("UI Scale: {:.0}%", self.prefs.ui_scale * 100.0),
                false,
            );
            return;
        }
        if ctrl && n {
            self.open_new_project_wizard();
            return;
        }
        if ctrl && o {
            self.request_dialog(PendingDialogKind::OpenProject);
            return;
        }
        if ctrl && s && self.workspace.is_open() {
            self.save_active_scene();
            return;
        }
        if ctrl && i_key && self.workspace.is_open() {
            self.request_dialog(PendingDialogKind::ImportAsset {
                entity_id: None,
                target_comp: None,
            });
            return;
        }
        if f5 && self.workspace.is_open() {
            self.toggle_play_mode();
            return;
        }
        if f7 && self.workspace.is_open() {
            self.run_validation_now();
            return;
        }
        if esc && self.mode == EditorMode::Play && self.play_cursor_captured {
            self.play_cursor_captured = false;
            return;
        }

        if wants_kb {
            return;
        }

        if ctrl && (y || (z && shift)) {
            if self.perform_redo().is_none() {
                self.set_status("Nothing to redo", false);
            }
            return;
        }
        if ctrl && z {
            if !self.undo_stack.is_empty() {
                let _ = self.perform_undo();
            } else if let Some(rev) = self.selected_revision.clone() {
                self.revert_revision(&rev);
            }
            return;
        }
        if ctrl && d {
            self.duplicate_selected_entity();
            return;
        }
        if del && self.mode == EditorMode::Edit {
            self.delete_selected_entity();
            return;
        }
        if f_key && self.mode == EditorMode::Edit {
            self.focus_selected_entity();
            return;
        }
        if self.mode == EditorMode::Edit {
            if q_key || w_key {
                self.gizmo_mode = GizmoMode::Translate;
            } else if e_key {
                self.gizmo_mode = GizmoMode::Rotate;
            } else if r_key {
                self.gizmo_mode = GizmoMode::Scale;
            }
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        // Multiply user UI scale on top of OS native DPI scaling instead of replacing it.
        ctx.set_zoom_factor(self.prefs.ui_scale.clamp(0.8, 2.0));
        self.handle_global_shortcuts(&ctx);
        self.sync_inspector_draft();
        self.panel_rects = EditorPanelRects::default();

        // Sync live AI running nodes and advance timeline scrubber preview outside StateDigest.
        self.node_graph.live_running_nodes.clear();
        for id in self.world.entities.keys() {
            if let Some(node_id) = self.world.ai_running_node(id) {
                self.node_graph.live_running_nodes.insert(node_id);
            }
        }
        self.step_timeline_preview(Instant::now());
        if self.timeline.playing {
            ctx.request_repaint();
        }

        // Top Menu Bar.
        let menu_resp = egui::Panel::top("zulvox_menu_bar")
            .resizable(false)
            .exact_size(30.0)
            .frame(
                Frame::new()
                    .fill(BG_BASE)
                    .inner_margin(Margin::symmetric(8, 3))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| self.draw_menu_bar(ui));
        self.panel_rects.menu_bar = Some(menu_resp.response.rect);

        if !self.workspace.is_open() || self.show_welcome_overlay {
            egui::CentralPanel::default()
                .frame(Frame::new().fill(BG_BASE).inner_margin(Margin::same(0)))
                .show(ui, |ui| self.draw_welcome_overlay(ui));
            self.draw_new_project_wizard(ui);
            self.draw_settings_modal(ui);
            self.draw_help_modal(ui);
            return;
        }

        // Top Toolbar.
        let tb_resp = egui::Panel::top("zulvox_top_toolbar")
            .resizable(false)
            .exact_size(42.0)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(10, 5))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| self.draw_top_toolbar(ui));
        self.panel_rects.toolbar = Some(tb_resp.response.rect);

        // Bottom Supervisor Panel.
        if self.show_supervisor_panel {
            let bottom_default = if self.bottom_panel_expanded {
                296.0
            } else {
                172.0
            };
            let sup_resp = egui::Panel::bottom("zulvox_supervisor_panel")
                .resizable(true)
                .exact_size(bottom_default)
                .frame(
                    Frame::new()
                        .fill(BG_PANEL)
                        .inner_margin(Margin::symmetric(10, 6))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
                )
                .show(ui, |ui| self.draw_supervisor_panel(ui));
            self.panel_rects.supervisor = Some(sup_resp.response.rect);
        }

        // Left Hierarchy Panel.
        if self.show_hierarchy_panel {
            let hier_resp = egui::Panel::left("zulvox_hierarchy_panel")
                .resizable(true)
                .default_size(236.0)
                .min_size(180.0)
                .max_size(340.0)
                .frame(
                    Frame::new()
                        .fill(BG_PANEL)
                        .inner_margin(Margin::symmetric(8, 8))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
                )
                .show(ui, |ui| self.draw_hierarchy_panel(ui));
            self.panel_rects.hierarchy = Some(hier_resp.response.rect);
        }

        // Right Inspector Panel.
        if self.show_inspector_panel {
            let insp_resp = egui::Panel::right("zulvox_inspector_panel")
                .resizable(true)
                .default_size(324.0)
                .min_size(260.0)
                .max_size(430.0)
                .frame(
                    Frame::new()
                        .fill(BG_PANEL)
                        .inner_margin(Margin::symmetric(10, 8))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
                )
                .show(ui, |ui| self.draw_inspector_panel(ui));
            self.panel_rects.inspector = Some(insp_resp.response.rect);
        }

        // Center Live Viewport with Document Tabs & Painter Toolbar.
        let vp_resp = egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_BASE).inner_margin(Margin::same(0)))
            .show(ui, |ui| {
                let tab_action = draw_document_tabs(ui, &self.tabs);
                if tab_action != TabBarAction::None {
                    self.handle_tab_bar_action(tab_action);
                }
                if self.mode == EditorMode::Edit {
                    Frame::new()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                draw_painter_toolbar(ui, &mut self.painter);
                                ui.separator();
                                self.debug_show.draw_dropdown(ui);
                            });
                        });
                } else {
                    Frame::new()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .inner_margin(Margin::symmetric(8, 2))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                self.debug_show.draw_dropdown(ui);
                            });
                        });
                }
                self.draw_viewport_panel(ui);
            });
        self.panel_rects.viewport = Some(vp_resp.response.rect);

        // Modals rendered above panels.
        self.draw_new_project_wizard(ui);
        self.draw_settings_modal(ui);
        self.draw_help_modal(ui);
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
                        .size(FONT_SM),
                );
            });
            ui.label(
                RichText::new(&self.scene_doc.meta.name)
                    .color(TEXT_PRIMARY)
                    .strong()
                    .size(FONT_SECTION),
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
            if ui.button(RichText::new("Step").size(FONT_SM)).clicked() {
                self.step_once();
            }
            if ui
                .add_enabled(
                    !self.undo_stack.is_empty(),
                    egui::Button::new(RichText::new("Undo").size(FONT_SM)),
                )
                .on_hover_text("Undo last workspace revision (Ctrl+Z)")
                .clicked()
            {
                let _ = self.perform_undo();
            }
            if ui
                .add_enabled(
                    !self.redo_stack.is_empty(),
                    egui::Button::new(RichText::new("Redo").size(FONT_SM)),
                )
                .on_hover_text("Redo reverted revision (Ctrl+Y)")
                .clicked()
            {
                let _ = self.perform_redo();
            }
            ui.separator();

            // Graphics preset selector + live DXR capability pill.
            egui::ComboBox::from_id_salt("zulvox_graphics_preset")
                .selected_text(
                    RichText::new(graphics_preset_label(self.graphics_preset)).size(FONT_SM),
                )
                .width(66.0)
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

            if ui
                .button(RichText::new("Settings").color(TEXT_MUTED).size(FONT_SM))
                .on_hover_text("Open Project / Graphics / Editor Settings")
                .clicked()
            {
                self.open_settings_modal(SettingsModalKind::ProjectSettings);
            }

            // Right side status pills.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let head = self
                    .workspace
                    .as_ref()
                    .and_then(|w| w.head_revision())
                    .unwrap_or("rev_uncommitted");
                pill(ui, head, BG_CARD, BORDER, TEXT_PRIMARY);

                if ui
                    .button(
                        RichText::new("Playtest")
                            .color(Color32::WHITE)
                            .size(FONT_SM),
                    )
                    .clicked()
                {
                    self.run_scene_playtest();
                }

                let err_count = self.validation_report.errors;
                let (v_label, v_bg, v_fg, v_border) = if err_count == 0 {
                    ("Validate: 0 err".to_string(), GREEN_BG, GREEN, GREEN)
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
        let mut pending_create: Option<EntityCreateKind> = None;
        let mut pending_create_child: Option<String> = None;
        let mut pending_reparent_root: Option<String> = None;
        let mut pending_duplicate: Option<String> = None;
        let mut pending_delete: Option<String> = None;
        let mut pending_focus: Option<String> = None;
        let mut pending_rename_commit: Option<(String, String)> = None;

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("SCENE HIERARCHY")
                    .color(TEXT_MUTED)
                    .strong()
                    .size(FONT_SM),
            );
            pill(
                ui,
                &format!("{}", self.scene_doc.entities.len()),
                BG_INPUT,
                BORDER_SUBTLE,
                ACCENT,
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.menu_button(RichText::new("+ Add").color(ACCENT).size(FONT_SM), |ui| {
                    for (lbl, kind) in [
                        ("Empty Entity", EntityCreateKind::Empty),
                        ("Box Prop", EntityCreateKind::Box),
                        ("Sphere", EntityCreateKind::Sphere),
                        ("Capsule", EntityCreateKind::Capsule),
                        ("Point Light", EntityCreateKind::PointLight),
                        ("Directional Light", EntityCreateKind::DirectionalLight),
                        ("Camera", EntityCreateKind::Camera),
                        ("Trigger Volume", EntityCreateKind::Trigger),
                    ] {
                        if ui.button(lbl).clicked() {
                            pending_create = Some(kind);
                            ui.close();
                        }
                    }
                });
            });
        });
        ui.add_space(4.0);

        ui.add(
            TextEdit::singleline(&mut self.search_query)
                .hint_text("Search id, name, tag...")
                .desired_width(f32::INFINITY),
        );
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            for (flt, lbl) in [
                (HierarchyFilter::All, "All"),
                (HierarchyFilter::Meshes, "Mesh"),
                (HierarchyFilter::Lights, "Light"),
                (HierarchyFilter::Cameras, "Cam"),
                (HierarchyFilter::Gameplay, "Play"),
            ] {
                if toolbar_toggle(ui, lbl, self.hierarchy_filter == flt, ACCENT) {
                    self.hierarchy_filter = flt;
                }
            }
        });
        ui.add_space(4.0);

        let query = self.search_query.trim().to_ascii_lowercase();
        let flt = self.hierarchy_filter;
        let matches_filter = |ent: &EntityDoc| -> bool {
            let text_ok = query.is_empty()
                || ent.id.to_ascii_lowercase().contains(&query)
                || ent.name.to_ascii_lowercase().contains(&query)
                || ent
                    .tags
                    .iter()
                    .any(|t| t.to_ascii_lowercase().contains(&query))
                || ent
                    .components
                    .0
                    .keys()
                    .any(|k| k.to_ascii_lowercase().contains(&query));
            if !text_ok {
                return false;
            }
            match flt {
                HierarchyFilter::All => true,
                HierarchyFilter::Meshes => {
                    ent.components.contains_key("mesh") || ent.components.contains_key("sprite")
                }
                HierarchyFilter::Lights => ent.components.contains_key("light"),
                HierarchyFilter::Cameras => ent.components.contains_key("camera"),
                HierarchyFilter::Gameplay => {
                    ent.components.contains_key("controller")
                        || ent.components.contains_key("spawn")
                        || ent.components.contains_key("trigger")
                        || ent.components.contains_key("goal")
                        || ent.components.contains_key("navAgent")
                }
            }
        };

        // Build flattened indented tree order when not filtering, or flat filtered list.
        let ordered_rows: Vec<(EntityDoc, usize)> =
            if query.is_empty() && flt == HierarchyFilter::All {
                let mut by_parent: BTreeMap<Option<String>, Vec<EntityDoc>> = BTreeMap::new();
                let all_ids: HashSet<&str> = self
                    .scene_doc
                    .entities
                    .iter()
                    .map(|e| e.id.as_str())
                    .collect();
                for ent in &self.scene_doc.entities {
                    let valid_parent = ent
                        .parent
                        .as_ref()
                        .filter(|p| all_ids.contains(p.as_str()) && p.as_str() != ent.id.as_str())
                        .cloned();
                    by_parent.entry(valid_parent).or_default().push(ent.clone());
                }
                let mut out = Vec::with_capacity(self.scene_doc.entities.len());
                let mut visited = HashSet::new();
                fn walk_tree(
                    parent: Option<&str>,
                    depth: usize,
                    by_parent: &BTreeMap<Option<String>, Vec<EntityDoc>>,
                    visited: &mut HashSet<String>,
                    out: &mut Vec<(EntityDoc, usize)>,
                ) {
                    let key = parent.map(ToOwned::to_owned);
                    if let Some(children) = by_parent.get(&key) {
                        for child in children {
                            if visited.insert(child.id.clone()) {
                                out.push((child.clone(), depth));
                                walk_tree(Some(&child.id), depth + 1, by_parent, visited, out);
                            }
                        }
                    }
                }
                walk_tree(None, 0, &by_parent, &mut visited, &mut out);
                for ent in &self.scene_doc.entities {
                    if visited.insert(ent.id.clone()) {
                        out.push((ent.clone(), 0));
                    }
                }
                out
            } else {
                self.scene_doc
                    .entities
                    .iter()
                    .filter(|e| matches_filter(e))
                    .cloned()
                    .map(|e| (e, 0))
                    .collect()
            };

        let footer_h = 34.0;
        let list_h = (ui.available_height() - footer_h).max(60.0);
        let mut clicked_id: Option<String> = None;

        ScrollArea::vertical()
            .id_salt("hierarchy_tree_scroll")
            .max_height(list_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (ent, depth) in &ordered_rows {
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
                    let indent_px = (*depth as f32).min(4.0) * 12.0;

                    let resp = Frame::new()
                        .fill(row_bg)
                        .stroke(row_stroke)
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(6, 3))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal(|ui| {
                                if indent_px > 0.0 {
                                    ui.add_space(indent_px);
                                    ui.label(
                                        RichText::new("|-")
                                            .monospace()
                                            .color(TEXT_DIM)
                                            .size(FONT_XS),
                                    );
                                }
                                if self.renaming_entity.as_deref() == Some(ent.id.as_str()) {
                                    let edit_resp = ui.add(
                                        TextEdit::singleline(&mut self.rename_buffer)
                                            .desired_width(115.0),
                                    );
                                    if edit_resp.lost_focus() {
                                        if ui.input(|i| i.key_pressed(Key::Enter)) {
                                            pending_rename_commit =
                                                Some((ent.id.clone(), self.rename_buffer.clone()));
                                        }
                                        self.renaming_entity = None;
                                    }
                                } else {
                                    ui.label(
                                        RichText::new(&ent.id)
                                            .color(if selected {
                                                Color32::WHITE
                                            } else {
                                                TEXT_PRIMARY
                                            })
                                            .monospace()
                                            .size(FONT_SM),
                                    );
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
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
                    resp.context_menu(|ui| {
                        if ui.button("Rename").clicked() {
                            self.renaming_entity = Some(ent.id.clone());
                            self.rename_buffer = ent.name.clone();
                            ui.close();
                        }
                        if ui.button("Duplicate (Ctrl+D)").clicked() {
                            pending_duplicate = Some(ent.id.clone());
                            ui.close();
                        }
                        if ui.button("Focus Camera (F)").clicked() {
                            pending_focus = Some(ent.id.clone());
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Create Child Entity").clicked() {
                            pending_create_child = Some(ent.id.clone());
                            ui.close();
                        }
                        if ent.parent.is_some() && ui.button("Reparent to Root").clicked() {
                            pending_reparent_root = Some(ent.id.clone());
                            ui.close();
                        }
                        ui.separator();
                        if ui
                            .button(RichText::new("Delete (Del)").color(RED))
                            .clicked()
                        {
                            pending_delete = Some(ent.id.clone());
                            ui.close();
                        }
                    });
                }
            });

        if let Some(id) = clicked_id {
            self.selected_entity = Some(id);
            self.sync_inspector_draft();
        }
        if let Some((id, new_name)) = pending_rename_commit {
            let _ = self.rename_entity(&id, &new_name);
        }
        if let Some(kind) = pending_create {
            self.create_entity_preset(kind, None);
        }
        if let Some(parent_id) = pending_create_child {
            self.create_entity_preset(EntityCreateKind::Empty, Some(&parent_id));
        }
        if let Some(id) = pending_reparent_root {
            self.reparent_entity(&id, None);
        }
        if let Some(id) = pending_duplicate {
            self.duplicate_entity(&id);
        }
        if let Some(id) = pending_focus {
            self.selected_entity = Some(id);
            self.sync_inspector_draft();
            self.focus_selected_entity();
        }
        if let Some(id) = pending_delete {
            self.delete_entity_by_id(&id);
        }

        ui.add_space(4.0);
        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .button(RichText::new("+ Prop").color(ACCENT).size(FONT_SM))
                .clicked()
            {
                self.add_prop_entity();
            }
            if ui
                .button(RichText::new("+ Light").color(YELLOW).size(FONT_SM))
                .clicked()
            {
                self.add_light_entity();
            }
            let can_del = self.selected_entity.is_some();
            if ui
                .add_enabled(
                    can_del,
                    egui::Button::new(RichText::new("Delete").color(RED).size(FONT_SM)),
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
            ui.painter().rect_filled(rect, 0.0, BG_BASE);
            ui.painter().text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Initializing Viewport...",
                FontId::proportional(16.0),
                TEXT_MUTED,
            );
        }

        // Project & render viewport overlays + gizmo in Edit mode.
        let cam_override = self.active_camera_override();
        let cam_basis = resolve_camera_basis(&self.world, 1.0, cam_override.as_ref());
        let vp_painter = ui.painter().with_clip_rect(rect);

        if self.mode == EditorMode::Edit
            && self.prefs.show_grid
            && !self.is_2d
            && rect.width() > 32.0
        {
            draw_viewport_grid(&vp_painter, &cam_basis, rect);
        }
        if self.mode == EditorMode::Edit
            && self.prefs.show_bounds
            && rect.width() > 32.0
            && let Some(ref sel) = self.selected_entity
            && let Some(ent) = self.world.entities.get(sel)
        {
            draw_entity_bounds(&vp_painter, &cam_basis, rect, ent);
        }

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
            let orbit_speed = 0.008 * self.prefs.camera_move_speed.clamp(0.25, 4.0);
            if response.dragged_by(PointerButton::Secondary)
                || (alt_down && response.dragged_by(PointerButton::Primary))
            {
                let d = response.drag_delta();
                self.orbit_yaw -= d.x * orbit_speed;
                self.orbit_pitch = (self.orbit_pitch + d.y * orbit_speed).clamp(-1.35, 1.35);
            } else if response.dragged_by(PointerButton::Middle) {
                let d = response.drag_delta();
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let scale = self.orbit_distance * 0.0025 * self.prefs.camera_move_speed;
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
                if self.painter.tool_mode == ViewportToolMode::SelectGizmo {
                    self.pending_pick = Some([nx, ny]);
                } else if let Err(e) = self.apply_viewport_brush_at_uv([nx, ny]) {
                    self.set_status(e, true);
                }
            }
        } else if self.mode == EditorMode::Play {
            // Play mode R2 look & movement input inside viewport.
            if response.clicked_by(PointerButton::Primary) {
                self.play_cursor_captured = true;
            }
            if response.dragged_by(PointerButton::Secondary) {
                let d = response.drag_delta();
                if d.x.abs() > 0.001 || d.y.abs() > 0.001 {
                    self.world.apply_player_look_delta(0, d.x, d.y);
                }
            }
            if ui.ctx().egui_wants_keyboard_input() {
                if self.play_held_jump
                    || self.play_held_interact
                    || self.world.input.axis("move") != [0.0, 0.0]
                {
                    let was_captured = self.play_cursor_captured;
                    self.clear_play_inputs();
                    self.play_cursor_captured = was_captured;
                }
            } else {
                let (
                    mx,
                    my,
                    space_down,
                    space_pressed,
                    space_released,
                    e_down,
                    e_pressed,
                    e_released,
                ) = ui.input(|i| {
                    let mut x = 0.0f32;
                    let mut y = 0.0f32;
                    if i.key_down(Key::D) || i.key_down(Key::ArrowRight) {
                        x += 1.0;
                    }
                    if i.key_down(Key::A) || i.key_down(Key::ArrowLeft) {
                        x -= 1.0;
                    }
                    if i.key_down(Key::W) || i.key_down(Key::ArrowUp) {
                        y += 1.0;
                    }
                    if i.key_down(Key::S) || i.key_down(Key::ArrowDown) {
                        y -= 1.0;
                    }
                    let len = (x * x + y * y).sqrt();
                    if len > 1.0 {
                        x /= len;
                        y /= len;
                    }
                    (
                        x,
                        y,
                        i.key_down(Key::Space),
                        i.key_pressed(Key::Space),
                        i.key_released(Key::Space),
                        i.key_down(Key::E),
                        i.key_pressed(Key::E),
                        i.key_released(Key::E),
                    )
                });
                self.world.apply_player_input(
                    0,
                    InputCommand {
                        action: "move".to_string(),
                        pressed: None,
                        axis: Some([mx, my]),
                        frames: None,
                    },
                );
                if space_pressed || (space_down && !self.play_held_jump) {
                    self.world.apply_player_input(
                        0,
                        InputCommand {
                            action: "jump".to_string(),
                            pressed: Some(true),
                            axis: None,
                            frames: None,
                        },
                    );
                    self.play_held_jump = true;
                }
                if space_released || (!space_down && self.play_held_jump) {
                    self.world.apply_player_input(
                        0,
                        InputCommand {
                            action: "jump".to_string(),
                            pressed: Some(false),
                            axis: None,
                            frames: None,
                        },
                    );
                    self.play_held_jump = false;
                }
                if e_pressed || (e_down && !self.play_held_interact) {
                    self.world.apply_player_input(
                        0,
                        InputCommand {
                            action: "interact".to_string(),
                            pressed: Some(true),
                            axis: None,
                            frames: None,
                        },
                    );
                    self.play_held_interact = true;
                }
                if e_released || (!e_down && self.play_held_interact) {
                    self.world.apply_player_input(
                        0,
                        InputCommand {
                            action: "interact".to_string(),
                            pressed: Some(false),
                            axis: None,
                            frames: None,
                        },
                    );
                    self.play_held_interact = false;
                }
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
        draw_debug_wireframes(&vp_painter, &self.world, &cam_basis, rect, &self.debug_show);

        // Viewport drag-and-drop highlight + ghost crosshair + drop dispatch.
        if let Some(payload) = self.active_drag.clone() {
            vp_painter.rect_stroke(
                rect.shrink(2.0),
                4.0,
                Stroke::new(2.0, ACCENT),
                egui::StrokeKind::Inside,
            );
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
                    vp_painter.layout_no_wrap(drop_txt, FontId::monospace(11.5), Color32::WHITE);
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

        // Floating top-left translucent viewport toolbar pill.
        let mut pill_pos = Pos2::new(rect.min.x + 10.0, rect.min.y + 10.0);
        egui::Area::new(egui::Id::unique("vp_floating_toolbar"))
            .order(egui::Order::Middle)
            .fixed_pos(pill_pos)
            .constrain_to(rect)
            .show(ui.ctx(), |ui| {
                Frame::new()
                    .fill(BG_OVERLAY)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(6, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            if toolbar_toggle(
                                ui,
                                "W Move",
                                self.gizmo_mode == GizmoMode::Translate,
                                ACCENT,
                            ) {
                                self.gizmo_mode = GizmoMode::Translate;
                            }
                            if toolbar_toggle(
                                ui,
                                "E Rot",
                                self.gizmo_mode == GizmoMode::Rotate,
                                ACCENT,
                            ) {
                                self.gizmo_mode = GizmoMode::Rotate;
                            }
                            if toolbar_toggle(
                                ui,
                                "R Scale",
                                self.gizmo_mode == GizmoMode::Scale,
                                ACCENT,
                            ) {
                                self.gizmo_mode = GizmoMode::Scale;
                            }
                            let space_lbl = if self.gizmo_local_space {
                                "Local"
                            } else {
                                "World"
                            };
                            if toolbar_toggle(ui, space_lbl, self.gizmo_local_space, TEAL_OR_ACCENT)
                            {
                                self.gizmo_local_space = !self.gizmo_local_space;
                            }
                            if toolbar_toggle(ui, "Snap", self.snap_enabled, YELLOW) {
                                self.snap_enabled = !self.snap_enabled;
                                self.prefs.grid_snap = self.snap_enabled;
                            }
                            if ui
                                .small_button(
                                    RichText::new("Focus").color(TEXT_MUTED).size(FONT_XS),
                                )
                                .on_hover_text("Focus selected entity (F)")
                                .clicked()
                            {
                                self.focus_selected_entity();
                            }
                            if ui
                                .small_button(
                                    RichText::new("Reset").color(TEXT_MUTED).size(FONT_XS),
                                )
                                .on_hover_text("Reset viewport camera")
                                .clicked()
                            {
                                self.frame_scene_camera();
                            }
                            if toolbar_toggle(ui, "Grid", self.prefs.show_grid, ACCENT) {
                                self.prefs.show_grid = !self.prefs.show_grid;
                            }
                            if toolbar_toggle(ui, "Bounds", self.prefs.show_bounds, AMBER) {
                                self.prefs.show_bounds = !self.prefs.show_bounds;
                            }
                        });
                    });
            });
        let _ = &mut pill_pos;

        // Floating top-right perf HUD pill.
        if self.prefs.show_stats_hud {
            let scale_pct = self
                .graphics_override
                .as_ref()
                .map(|g| (g.effective_render_scale() * 100.0).round() as u32)
                .unwrap_or(100);
            let rt_tag = self
                .cached_caps
                .as_ref()
                .map(|c| c.active_ray_tracing.as_str())
                .unwrap_or(if self.dxr_supported { "DXR" } else { "SW" });
            let up_tag = self
                .cached_caps
                .as_ref()
                .map(|c| c.active_upscaler.as_str())
                .unwrap_or("Off");
            let hud_txt = format!(
                "{:.0} FPS | {:.1} ms | {}% | {} | {}",
                self.fps_display, self.last_render_ms, scale_pct, rt_tag, up_tag
            );
            let hud_galley =
                vp_painter.layout_no_wrap(hud_txt, FontId::monospace(11.5), TEXT_PRIMARY);
            let hud_size = hud_galley.size() + Vec2::new(14.0, 8.0);
            let hud_rect = Rect::from_min_size(
                Pos2::new(
                    (rect.max.x - hud_size.x - 10.0).max(rect.min.x + 10.0),
                    rect.min.y + 10.0,
                ),
                hud_size,
            );
            vp_painter.rect_filled(hud_rect, 5.0, BG_OVERLAY);
            vp_painter.rect_stroke(
                hud_rect,
                5.0,
                Stroke::new(1.0, BORDER),
                egui::StrokeKind::Inside,
            );
            vp_painter.galley(
                hud_rect.center() - hud_galley.size() * 0.5,
                hud_galley,
                TEXT_PRIMARY,
            );
        }

        // Play-mode cursor-lock hint pill (bottom-left).
        if self.mode == EditorMode::Play {
            let hint_txt = if self.play_cursor_captured {
                "PLAY · Cursor Locked · WASD Move · Esc Release"
            } else {
                "PLAY · Click viewport or hold RMB to look · WASD Move"
            };
            let hint_galley =
                vp_painter.layout_no_wrap(hint_txt.to_string(), FontId::monospace(11.5), GREEN);
            let hint_size = hint_galley.size() + Vec2::new(14.0, 8.0);
            let hint_rect = Rect::from_min_size(
                Pos2::new(rect.min.x + 10.0, rect.max.y - hint_size.y - 10.0),
                hint_size,
            );
            vp_painter.rect_filled(hint_rect, 4.0, BG_OVERLAY);
            vp_painter.rect_stroke(
                hint_rect,
                4.0,
                Stroke::new(1.0, GREEN),
                egui::StrokeKind::Inside,
            );
            vp_painter.galley(
                hint_rect.center() - hint_galley.size() * 0.5,
                hint_galley,
                GREEN,
            );
        }

        // Bottom-right viewport status pill.
        let mode_str = match self.mode {
            EditorMode::Edit => "EDIT",
            EditorMode::Play => "PLAY",
            EditorMode::Paused => "PAUSED",
        };
        let status_txt = if let Some(ref sel) = self.selected_entity {
            if let Some(ent) = self.world.entities.get(sel) {
                format!(
                    "{mode_str} | {} | {sel} ({:.1},{:.1},{:.1}) | t:{}",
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
            vp_painter.layout_no_wrap(status_txt, FontId::monospace(11.5), TEXT_PRIMARY);
        let bot_size = bot_galley.size() + Vec2::new(14.0, 8.0);
        let bot_pill = Rect::from_min_size(
            Pos2::new(
                (rect.max.x - bot_size.x - 10.0).max(rect.min.x + 10.0),
                rect.max.y - bot_size.y - 10.0,
            ),
            bot_size,
        );
        vp_painter.rect_filled(bot_pill, 4.0, BG_OVERLAY);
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

        vp_painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );
    }

    fn draw_supervisor_panel(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("SUPERVISOR")
                    .color(TEXT_MUTED)
                    .strong()
                    .size(FONT_SM),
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
            if toolbar_toggle(
                ui,
                "Node Graph",
                self.supervisor_tab == SupervisorTab::NodeGraph,
                PURPLE,
            ) {
                self.supervisor_tab = SupervisorTab::NodeGraph;
                self.bottom_panel_expanded = true;
            }
            if toolbar_toggle(
                ui,
                "Timeline",
                self.supervisor_tab == SupervisorTab::Timeline,
                TEAL,
            ) {
                self.supervisor_tab = SupervisorTab::Timeline;
                self.bottom_panel_expanded = true;
            }
            if toolbar_toggle(
                ui,
                "Watch & Console",
                self.supervisor_tab == SupervisorTab::WatchConsole,
                YELLOW,
            ) {
                self.supervisor_tab = SupervisorTab::WatchConsole;
                self.bottom_panel_expanded = true;
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let sz_lbl = if self.bottom_panel_expanded {
                    "Compact"
                } else {
                    "Expand"
                };
                if ui
                    .small_button(RichText::new(sz_lbl).color(TEXT_MUTED).size(FONT_XS))
                    .clicked()
                {
                    self.bottom_panel_expanded = !self.bottom_panel_expanded;
                }
                if let Some((ref msg, is_err)) = self.status_toast {
                    ui.label(
                        RichText::new(msg)
                            .color(if is_err { RED } else { GREEN })
                            .monospace()
                            .size(FONT_XS),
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
            SupervisorTab::NodeGraph => {
                if let Some((rel, json_text)) = self.node_graph.draw(ui) {
                    let _ = self.finish_save_node_graph_dock(&rel, &json_text);
                }
            }
            SupervisorTab::Timeline => {
                if let Some((rel, json_text)) = self.timeline.draw(ui) {
                    let _ = self.finish_save_timeline_dock(&rel, &json_text);
                }
            }
            SupervisorTab::WatchConsole => self.draw_watch_console_tab(ui),
        }
    }

    pub fn step_timeline_preview(&mut self, now: Instant) {
        if !self.timeline.playing {
            self.last_timeline_tick = None;
            return;
        }
        if let Some(prev) = self.last_timeline_tick {
            let dt_s = now
                .saturating_duration_since(prev)
                .as_secs_f32()
                .clamp(0.0, 0.1);
            self.timeline.advance(dt_s);
        }
        self.last_timeline_tick = if self.timeline.playing {
            Some(now)
        } else {
            None
        };
    }

    pub fn open_node_graph_file(&mut self, rel_path: &str) -> Result<(), String> {
        let root = self
            .workspace
            .as_ref()
            .map(|w| w.root().to_path_buf())
            .ok_or_else(|| "no workspace open".to_string())?;
        let raw = std::fs::read_to_string(root.join(rel_path))
            .map_err(|e| format!("failed to read '{rel_path}': {e}"))?;
        self.node_graph.load_json(rel_path, &raw)?;
        self.supervisor_tab = SupervisorTab::NodeGraph;
        self.bottom_panel_expanded = true;
        Ok(())
    }

    pub fn open_timeline_file(&mut self, rel_path: &str) -> Result<(), String> {
        let root = self
            .workspace
            .as_ref()
            .map(|w| w.root().to_path_buf())
            .ok_or_else(|| "no workspace open".to_string())?;
        let raw = std::fs::read_to_string(root.join(rel_path))
            .map_err(|e| format!("failed to read '{rel_path}': {e}"))?;
        self.timeline.load_json(rel_path, &raw)?;
        self.last_timeline_tick = None;
        self.supervisor_tab = SupervisorTab::Timeline;
        self.bottom_panel_expanded = true;
        Ok(())
    }

    fn finish_save_node_graph_dock(
        &mut self,
        rel: &str,
        json_text: &str,
    ) -> Result<String, String> {
        let summary = format!("Save node graph {rel}");
        match self.save_json_asset_from_dock(rel, json_text, &summary) {
            Ok(rev) => {
                if let Some(canonical) = self
                    .workspace
                    .as_ref()
                    .and_then(|w| w.read_text_file(rel).ok())
                {
                    let _ = self
                        .node_graph
                        .load_json_preserving_selection(rel, &canonical);
                }
                if let Some(doc) = self.node_graph.doc.as_mut() {
                    doc.dirty = false;
                }
                self.node_graph.status_msg = Some((format!("Saved ({rev})"), false));
                Ok(rev)
            }
            Err(e) => {
                self.node_graph.status_msg = Some((e.clone(), true));
                Err(e)
            }
        }
    }

    fn finish_save_timeline_dock(&mut self, rel: &str, json_text: &str) -> Result<String, String> {
        let summary = format!("Save sequence timeline {rel}");
        match self.save_json_asset_from_dock(rel, json_text, &summary) {
            Ok(rev) => {
                if let Some(canonical) = self
                    .workspace
                    .as_ref()
                    .and_then(|w| w.read_text_file(rel).ok())
                {
                    let _ = self.timeline.load_json_preserving_state(rel, &canonical);
                }
                self.timeline.dirty = false;
                self.timeline.status_msg = Some((format!("Saved ({rev})"), false));
                Ok(rev)
            }
            Err(e) => {
                self.timeline.status_msg = Some((e.clone(), true));
                Err(e)
            }
        }
    }

    pub fn save_node_graph_dock(&mut self) -> Result<String, String> {
        let rel = self
            .node_graph
            .doc
            .as_ref()
            .map(|d| d.rel_path.clone())
            .ok_or_else(|| "no node graph loaded".to_string())?;
        let json_text = match self.node_graph.serialize_pretty() {
            Ok(txt) => txt,
            Err(e) => {
                self.node_graph.status_msg = Some((e.clone(), true));
                self.set_status(e.clone(), true);
                return Err(e);
            }
        };
        self.finish_save_node_graph_dock(&rel, &json_text)
    }

    pub fn save_timeline_dock(&mut self) -> Result<String, String> {
        let rel = self
            .timeline
            .rel_path
            .clone()
            .ok_or_else(|| "no sequence loaded".to_string())?;
        let json_text = match self.timeline.serialize_pretty() {
            Ok(txt) => txt,
            Err(e) => {
                self.timeline.status_msg = Some((e.clone(), true));
                self.set_status(e.clone(), true);
                return Err(e);
            }
        };
        self.finish_save_timeline_dock(&rel, &json_text)
    }

    pub fn save_json_asset_from_dock(
        &mut self,
        rel_path: &str,
        json_text: &str,
        summary: &str,
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no workspace open".to_string());
        }
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.write_json_asset(
                rel_path,
                json_text,
                "human",
                summary,
                expected.as_deref(),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .write_json_asset_with_expected(
                    rel_path,
                    json_text,
                    "human",
                    summary,
                    expected.as_deref(),
                )
        };
        match res {
            Ok(out) => {
                self.known_head_revision = Some(out.revision_id.clone());
                self.record_undo_rev(out.revision_id.clone());
                self.selected_revision = Some(out.revision_id.clone());
                self.pending_invalidated_assets.push(rel_path.to_string());
                self.refresh_supervisor_caches();
                self.set_status(format!("Saved {rel_path} ({})", out.revision_id), false);
                Ok(out.revision_id)
            }
            Err(e) => Err(self.format_and_handle_workspace_error(&format!("Save {rel_path}"), e)),
        }
    }

    pub fn eval_repl(&mut self, expr: &str) -> Result<String, String> {
        let trimmed = expr.trim();
        let res = match self.world.eval_debug_expr(trimmed) {
            Err(e) if e == "no script engine attached" => {
                let root = self.workspace.as_ref().map(|w| w.root().to_path_buf());
                match QuickJsScriptEngine::new(root, ScriptConfig::default()) {
                    Ok(mut temp) => {
                        use zulvox_sim::ScriptEngine;
                        temp.eval_debug(&mut self.world, trimmed)
                    }
                    Err(err) => Err(err),
                }
            }
            other => other,
        };
        match &res {
            Ok(out) => self
                .repl_history
                .push((trimmed.to_string(), out.clone(), false)),
            Err(err) => self
                .repl_history
                .push((trimmed.to_string(), err.clone(), true)),
        }
        if self.repl_history.len() > 64 {
            let drain = self.repl_history.len() - 64;
            self.repl_history.drain(0..drain);
        }
        res
    }

    fn draw_watch_console_tab(&mut self, ui: &mut Ui) {
        let h = ui.available_height().max(80.0);
        ui.columns(3, |cols| {
            // Column 1: Live Entity Watch.
            cols[0].horizontal(|ui| {
                ui.label(
                    RichText::new("ENTITY WATCH")
                        .color(TEXT_MUTED)
                        .strong()
                        .size(FONT_XS),
                );
                if let Some(sel) = self.selected_entity.clone() {
                    if let Some(pos) = self.watch_entities.iter().position(|id| id == &sel) {
                        if ui.small_button("Unpin").clicked() {
                            self.watch_entities.remove(pos);
                        }
                    } else if ui.small_button("Pin Selected").clicked() {
                        self.watch_entities.push(sel);
                    }
                }
            });
            ScrollArea::vertical()
                .id_salt("watch_entities_scroll")
                .max_height((h - 24.0).max(40.0))
                .auto_shrink([false, false])
                .show(&mut cols[0], |ui| {
                    if self.watch_entities.is_empty() {
                        ui.label(
                            RichText::new("Select an entity and click Pin Selected.")
                                .color(TEXT_DIM)
                                .size(FONT_XS),
                        );
                    }
                    for eid in &self.watch_entities {
                        if let Some(ent) = self.world.entities.get(eid) {
                            let p = ent.world_transform.position;
                            let ai = self
                                .world
                                .ai_running_node(eid)
                                .unwrap_or_else(|| "-".to_string());
                            ui.label(
                                RichText::new(format!(
                                    "{eid}: [{:.2}, {:.2}, {:.2}] ai={ai}",
                                    p[0], p[1], p[2]
                                ))
                                .monospace()
                                .color(TEXT_PRIMARY)
                                .size(FONT_XS),
                            );
                        } else {
                            ui.label(
                                RichText::new(format!("{eid}: <missing>"))
                                    .monospace()
                                    .color(TEXT_DIM)
                                    .size(FONT_XS),
                            );
                        }
                    }
                });

            // Column 2: EventBus Stream (last 20 events).
            cols[1].label(
                RichText::new("EVENTBUS STREAM")
                    .color(TEXT_MUTED)
                    .strong()
                    .size(FONT_XS),
            );
            ScrollArea::vertical()
                .id_salt("event_bus_scroll")
                .max_height((h - 24.0).max(40.0))
                .auto_shrink([false, false])
                .show(&mut cols[1], |ui| {
                    let recent_events = self.world.events_since(0, None, 200);
                    if recent_events.is_empty() {
                        ui.label(
                            RichText::new("No events emitted yet.")
                                .color(TEXT_DIM)
                                .size(FONT_XS),
                        );
                    }
                    for ev in recent_events.iter().rev().take(20) {
                        ui.label(
                            RichText::new(format!(
                                "t{} {} ({})",
                                ev.tick,
                                ev.name,
                                ev.source.as_deref().unwrap_or("world")
                            ))
                            .monospace()
                            .color(TEAL)
                            .size(FONT_XS),
                        );
                    }
                });

            // Column 3: Sandboxed QuickJS REPL.
            cols[2].label(
                RichText::new("QUICKJS REPL (read-only ctx)")
                    .color(TEXT_MUTED)
                    .strong()
                    .size(FONT_XS),
            );
            let mut run_expr: Option<String> = None;
            cols[2].horizontal(|ui| {
                let te = egui::TextEdit::singleline(&mut self.repl_input)
                    .hint_text("ctx.world.entityCount")
                    .desired_width((ui.available_width() - 52.0).max(80.0));
                let resp = ui.add(te);
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.small_button("Run").clicked() || enter {
                    run_expr = Some(self.repl_input.clone());
                    self.repl_input.clear();
                }
            });
            if let Some(expr) = run_expr
                && !expr.trim().is_empty()
            {
                let _ = self.eval_repl(&expr);
            }
            ScrollArea::vertical()
                .id_salt("repl_hist_scroll")
                .max_height((h - 46.0).max(32.0))
                .auto_shrink([false, false])
                .show(&mut cols[2], |ui| {
                    for (expr, out, is_err) in self.repl_history.iter().rev().take(20) {
                        ui.label(
                            RichText::new(format!("> {expr}\n{out}"))
                                .monospace()
                                .color(if *is_err { RED } else { GREEN })
                                .size(FONT_XS),
                        );
                    }
                });
        });
    }

    fn draw_activity_diff_tab(&mut self, ui: &mut Ui) {
        let h = ui.available_height().max(70.0);
        ui.columns(2, |cols| {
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
                                    .size(FONT_SM),
                            );
                            ui.label(
                                RichText::new(
                                    "Drag a gizmo, commit an Inspector transform, or add/delete a prop to record a revertible rev_ entry.",
                                )
                                .color(TEXT_MUTED)
                                .size(FONT_SM),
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
                                            .size(FONT_SM),
                                    );
                                    ui.label(
                                        RichText::new(&entry.summary)
                                            .color(TEXT_PRIMARY)
                                            .size(FONT_SM),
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
                        if let Some(ws) = self.workspace.as_ref() {
                            self.revision_cache = read_revision_record(ws.root(), &id);
                        }
                    }
                });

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
                                    .size(FONT_SM),
                            );
                            if let Some(ws) = self.workspace.as_ref() {
                                ui.label(
                                    RichText::new(format!(
                                        "Workspace: {} | Scene: {} | Entities: {}",
                                        ws.manifest().name,
                                        ws.active_scene_path(),
                                        self.scene_doc.entities.len()
                                    ))
                                    .monospace()
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                                );
                            }
                            ui.label(
                                RichText::new(
                                    "Select any revision on the left to inspect changed files, RFC 6902 inverse patches, and perform one-click Revert.",
                                )
                                .color(TEXT_DIM)
                                .size(FONT_SM),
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
                                    .size(FONT_SM),
                            );
                            ui.label(
                                RichText::new(&rec.action).color(TEXT_MUTED).size(FONT_SM),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let can_revert = !rec.inverse_patches.is_empty()
                                    || !rec.previous_text_files.is_empty()
                                    || !rec.file_ops.is_empty();
                                if ui
                                    .add_enabled(
                                        can_revert,
                                        egui::Button::new(
                                            RichText::new("Revert Revision")
                                                .color(AMBER)
                                                .size(FONT_SM),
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
                                .size(FONT_XS),
                        );
                        if !rec.inverse_patches.is_empty() {
                            let preview = serde_json::to_string_pretty(&rec.inverse_patches)
                                .unwrap_or_default();
                            ui.label(
                                RichText::new(preview)
                                    .monospace()
                                    .color(TEXT_PRIMARY)
                                    .size(FONT_XS),
                            );
                        }
                    });
                });
        });
    }

    fn draw_presence_notes_tab(&mut self, ui: &mut Ui) {
        let h = ui.available_height().max(70.0);
        ui.columns(2, |cols| {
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
                                .size(FONT_SM),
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
                                        .size(FONT_SM),
                                );
                                if let Some(ref sel) = self.selected_entity {
                                    ui.label(
                                        RichText::new(format!("sel: {sel}"))
                                            .monospace()
                                            .color(TEXT_MUTED)
                                            .size(FONT_XS),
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
                                            .size(FONT_SM),
                                    );
                                    if let Some(ref sel) = p.selected_entity {
                                        ui.label(
                                            RichText::new(format!("sel: {sel}"))
                                                .monospace()
                                                .color(TEXT_MUTED)
                                                .size(FONT_XS),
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
                            .size(FONT_XS),
                        );
                    });
                });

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
                                    .size(FONT_SM),
                            );
                        }
                        for n in &self.notes_cache {
                            let (bg, fg) = actor_style(&n.actor);
                            ui.horizontal_wrapped(|ui| {
                                pill(ui, &n.actor, bg, fg, fg);
                                ui.label(RichText::new(&n.note).color(TEXT_PRIMARY).size(FONT_SM));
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
                        } else if let Some(ws) = self.workspace.as_mut() {
                            ws.append_note("human", &text).is_ok()
                        } else {
                            false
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
                            .size(FONT_SM),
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
                                .size(FONT_SM),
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

const TEAL_OR_ACCENT: Color32 = crate::theme::TEAL;

fn draw_viewport_grid(
    painter: &egui::Painter,
    cam: &zulvox_query::CameraBasisInfo,
    viewport: Rect,
) {
    let w = viewport.width().max(1.0).round() as u32;
    let h = viewport.height().max(1.0).round() as u32;
    let extent = 12i32;
    let step = 2i32;
    for i in (-extent..=extent).step_by(step as usize) {
        let f = i as f32;
        let col = if i == 0 {
            Color32::from_rgba_unmultiplied(100, 116, 139, 90)
        } else {
            Color32::from_rgba_unmultiplied(51, 65, 85, 55)
        };
        let (x0, y0, _, ok0, _) = project_world_point(cam, [f, 0.0, -(extent as f32)], w, h);
        let (x1, y1, _, ok1, _) = project_world_point(cam, [f, 0.0, extent as f32], w, h);
        if ok0 && ok1 {
            painter.line_segment(
                [
                    Pos2::new(viewport.min.x + x0, viewport.min.y + y0),
                    Pos2::new(viewport.min.x + x1, viewport.min.y + y1),
                ],
                Stroke::new(1.0, col),
            );
        }
        let (zx0, zy0, _, zok0, _) = project_world_point(cam, [-(extent as f32), 0.0, f], w, h);
        let (zx1, zy1, _, zok1, _) = project_world_point(cam, [extent as f32, 0.0, f], w, h);
        if zok0 && zok1 {
            painter.line_segment(
                [
                    Pos2::new(viewport.min.x + zx0, viewport.min.y + zy0),
                    Pos2::new(viewport.min.x + zx1, viewport.min.y + zy1),
                ],
                Stroke::new(1.0, col),
            );
        }
    }
}

fn draw_entity_bounds(
    painter: &egui::Painter,
    cam: &zulvox_query::CameraBasisInfo,
    viewport: Rect,
    ent: &zulvox_sim::EntityState,
) {
    let w = viewport.width().max(1.0).round() as u32;
    let h = viewport.height().max(1.0).round() as u32;
    let p = Vec3::from_array(ent.transform.position);
    let half = Vec3::new(
        ent.transform.scale[0].abs().max(0.25) * 0.55,
        ent.transform.scale[1].abs().max(0.25) * 0.55,
        ent.transform.scale[2].abs().max(0.25) * 0.55,
    );
    let corners = [
        p + Vec3::new(-half.x, -half.y, -half.z),
        p + Vec3::new(half.x, -half.y, -half.z),
        p + Vec3::new(half.x, half.y, -half.z),
        p + Vec3::new(-half.x, half.y, -half.z),
        p + Vec3::new(-half.x, -half.y, half.z),
        p + Vec3::new(half.x, -half.y, half.z),
        p + Vec3::new(half.x, half.y, half.z),
        p + Vec3::new(-half.x, half.y, half.z),
    ];
    let mut pts = [None; 8];
    for (idx, c) in corners.iter().enumerate() {
        let (px, py, _, front, _) = project_world_point(cam, c.to_array(), w, h);
        if front {
            pts[idx] = Some(Pos2::new(viewport.min.x + px, viewport.min.y + py));
        }
    }
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in edges {
        if let (Some(pa), Some(pb)) = (pts[a], pts[b]) {
            painter.line_segment([pa, pb], Stroke::new(1.2, AMBER));
        }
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
    let sl = if !caps.streamline_bridge_compiled {
        "Stub Build"
    } else if caps.streamline_interposer && caps.dlss_sr_available {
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

/// Captures a deterministic offscreen PNG of the full Supervisor Editor chrome + viewport + gizmo
/// from an `EditorConfig`.
pub fn capture_editor_screenshot(config: EditorConfig, out_path: &Path) -> Result<Vec<u8>, String> {
    let w = config.width.max(320);
    let h = config.height.max(240);
    let mut app = EditorApp::open(config)?;
    capture_app_screenshot(&mut app, w, h, out_path)
}

/// Captures a deterministic offscreen PNG of an arbitrary `EditorApp` state (including Welcome
/// screen, New Project Wizard, or Settings modals).
pub fn capture_app_screenshot(
    app: &mut EditorApp,
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<Vec<u8>, String> {
    let w = width.max(320);
    let h = height.max(240);
    let root_opt = app.workspace.as_ref().map(|ws| ws.root().to_path_buf());
    let mut renderer = WgpuRenderer::new_offscreen(root_opt)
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

    for pass in 0..3 {
        let ppp = ctx.pixels_per_point().max(0.5);
        if pass > 0 {
            app.render_viewport(&mut renderer, &mut painter, ppp);
        }
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(w as f32 / ppp, h as f32 / ppp),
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
    let _ = BG_ELEVATED;
    Ok(png_bytes)
}

impl Drop for EditorApp {
    fn drop(&mut self) {
        self.shutdown_service();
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

    #[test]
    fn step_clock_editor_1hz_and_multi_rate_stepping() {
        let mut app = EditorApp::open(EditorConfig::welcome(1280, 720)).expect("open welcome");
        app.set_persist_prefs(false);
        let mut scene = empty_scene_doc();
        scene.meta.tick_rate = Some(1);
        app.scene_doc = scene.clone();
        app.world = World::from_scene(scene, None, 0);
        assert!((app.world.clock.fixed_dt - 1.0).abs() < 1e-6);

        app.mode = EditorMode::Play;
        app.step_clock.reset(Instant::now());
        // Step at 60 FPS cadence (1/60s per frame) for 60 frames -> 1 full 1 Hz tick without starving.
        for _ in 0..60 {
            app.tick_playback(1.0 / 60.0);
        }
        assert_eq!(
            app.world.clock.tick, 1,
            "1 Hz editor stepping must not starve"
        );

        // Hard pause drops accumulated wall time cleanly.
        app.tick_playback(0.75);
        assert!((app.sim_accum_s() - 0.75).abs() < 1e-6);
        app.world.clock.paused = true;
        app.tick_playback(0.5);
        assert_eq!(app.sim_accum_s(), 0.0);
    }
}
