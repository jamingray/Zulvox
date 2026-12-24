//! Native `winit` + `wgpu 31` + `egui 0.38` Studio Editor for Zulvox.

pub mod app;
pub mod browser;
pub mod code_editor;
pub mod debug_draw;
pub mod dialogs;
pub mod egui_wgpu;
pub mod gizmo;
pub mod inspector;
pub mod menus;
pub mod node_graph;
pub mod painter;
pub mod settings;
pub mod tabs;
pub mod theme;
pub mod timeline;

pub use app::{
    EditorApp, EditorConfig, EditorMode, EditorPanelRects, HierarchyFilter, InspectorTab,
    SupervisorTab, WorkspaceSlot, capture_app_screenshot, capture_editor_screenshot,
};
pub use browser::{
    AssetCatalogEntry, AssetCategory, BrowserDragPayload, ThumbnailCache, viewport_uv_to_world_pos,
};
pub use code_editor::{CodeDiagnostic, CodeEditorState, CodeFileKind};
pub use debug_draw::{DebugShowFlags, draw_debug_wireframes};
pub use dialogs::{
    DialogCallKind, DialogFilter, FileDialogProvider, MockFileDialogProvider,
    NativeFileDialogProvider, hwnd_from_winit_window,
};
pub use egui_wgpu::EguiWgpuPainter;
pub use gizmo::{
    GizmoAxis, GizmoGeometry, GizmoMode, apply_gizmo_drag, draw_gizmo, pick_gizmo_axis,
    project_gizmo,
};
pub use menus::{EntityCreateKind, HelpModalKind, NewProjectModalState};
pub use node_graph::{NodeGraphDocument, NodeGraphKind, NodeGraphState};
pub use painter::{
    PainterState, TerrainBrushKind, ViewportToolMode, apply_terrain_brush_op,
    apply_tilemap_brush_cell, draw_painter_toolbar,
};
pub use settings::{
    EditorPreferences, ProjectSettingsModalState, ProjectSettingsTab, SettingsModalKind,
};
pub use tabs::{EditorDocumentTab, EditorTabsState, TabBarAction, draw_document_tabs};
pub use timeline::TimelineState;
