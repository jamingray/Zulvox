//! Unified `wgpu` 3D PBR + 2D Sprite/Tilemap renderer, offscreen PNG capture,
//! GPU ID+Depth `/inspect`, and unlocked-FPS `winit` native Play window for Zulvox.
//!
//! All graphics and windowing crates (`wgpu`, `winit`, `gltf`, `image`) are isolated here.

pub mod camera;
pub mod clouds;
pub mod deferred;
pub mod dxr;
pub mod geometry;
pub mod graphics_ui;
pub mod ibl;
pub mod nvidia;
pub mod ocean;
pub mod pathtracer;
pub mod postfx;
pub mod renderer;
pub mod rtgi;
pub mod shaders;
pub mod shadow;
pub mod splitscreen;
pub mod streamline;
pub mod ui_pass;
pub mod upscaler;
pub mod virtual_geo;
pub mod window;

pub use camera::{
    ResolvedCamera, interpolate_transform, pixel_ray, project_point, resolve_camera,
    resolve_camera_for_player,
};
pub use geometry::{CpuMesh, Vertex3D, parse_hex_color_linear};
pub use graphics_ui::{
    GraphicsOverlayState, OverlayKey, OverlayOutcome, apply_graphics_overlay_action,
    apply_graphics_overlay_key, build_settings_overlay_doc, graphics_settings_from_scene,
    load_project_settings, save_project_settings,
};
pub use nvidia::{NvidiaProbeReport, probe_nvidia, resolve_capabilities};
pub use renderer::{RenderError, SharedWgpuRenderer, WgpuRenderer, create_wgpu_instance};
pub use splitscreen::{ViewportRect, build_player_badges_doc, compute_split_viewports};
pub use upscaler::halton_jitter_ndc;
pub use virtual_geo::{
    ClusterLod, ClusterRange, MeshletCluster, VirtualGeoStats, VirtualMesh, build_virtual_mesh,
    extract_frustum_planes, select_visible_clusters,
};
pub use window::{NetWindowConfig, NetWindowMode, WindowRunOptions, run_play_window};
