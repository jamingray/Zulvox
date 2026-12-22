//! Native `winit` + `wgpu 31` + `egui 0.38` Rich Supervisor Editor for Zulvox.

pub mod app;
pub mod browser;
pub mod code_editor;
pub mod egui_wgpu;
pub mod gizmo;
pub mod inspector;
pub mod theme;

pub use app::{EditorApp, EditorConfig, EditorMode, InspectorTab, SupervisorTab};
pub use browser::{AssetCatalogEntry, AssetCategory, BrowserDragPayload, viewport_uv_to_world_pos};
pub use code_editor::{CodeDiagnostic, CodeEditorState, CodeFileKind};
pub use egui_wgpu::EguiWgpuPainter;
pub use gizmo::{
    GizmoAxis, GizmoGeometry, GizmoMode, apply_gizmo_drag, draw_gizmo, pick_gizmo_axis,
    project_gizmo,
};
