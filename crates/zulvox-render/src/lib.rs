//! Unified `wgpu` 3D PBR + 2D Sprite/Tilemap renderer, offscreen PNG capture,
//! GPU ID+Depth `/inspect`, and unlocked-FPS `winit` native Play window for Zulvox.
//!
//! All graphics and windowing crates (`wgpu`, `winit`, `gltf`, `image`) are isolated here.

pub mod camera;
pub mod clouds;
pub mod deferred;
pub mod geometry;
pub mod ibl;
pub mod ocean;
pub mod postfx;
pub mod renderer;
pub mod rtgi;
pub mod shaders;
pub mod shadow;
pub mod ui_pass;
pub mod virtual_geo;
pub mod window;

pub use camera::{ResolvedCamera, interpolate_transform, pixel_ray, project_point, resolve_camera};
pub use geometry::{CpuMesh, Vertex3D, parse_hex_color_linear};
pub use renderer::{RenderError, SharedWgpuRenderer, WgpuRenderer, create_wgpu_instance};
pub use virtual_geo::{
    ClusterLod, ClusterRange, MeshletCluster, VirtualGeoStats, VirtualMesh, build_virtual_mesh,
    extract_frustum_planes, select_visible_clusters,
};
pub use window::{WindowRunOptions, run_play_window};
