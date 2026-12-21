//! Native `winit` + `wgpu 31` + `egui 0.38` Supervisor Editor for Zulvox.

pub mod app;
pub mod egui_wgpu;
pub mod gizmo;

pub use app::{EditorApp, EditorConfig, EditorMode, SupervisorTab};
pub use egui_wgpu::EguiWgpuPainter;
pub use gizmo::{
    GizmoAxis, GizmoGeometry, GizmoMode, apply_gizmo_drag, draw_gizmo, pick_gizmo_axis,
    project_gizmo,
};
