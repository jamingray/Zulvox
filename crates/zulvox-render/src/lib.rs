//! Unified `wgpu` 3D PBR + 2D Sprite/Tilemap renderer, offscreen PNG capture,
//! GPU ID+Depth `/inspect`, and unlocked-FPS `winit` native Play window for Zulvox.
//!
//! All graphics and windowing crates (`wgpu`, `winit`, `gltf`, `image`) are isolated here.

pub mod asset_cache;
pub mod camera;
pub mod clouds;
pub mod decal;
pub mod deferred;
pub mod dxr;
pub mod fog_volume;
pub mod foliage;
pub mod geometry;
pub mod gpu_cull;
pub mod gpu_particles;
pub mod graphics_ui;
pub mod ibl;
pub mod ktx2;
pub mod light2d;
pub mod lut3d;
pub mod nvidia;
pub mod ocean;
pub mod outline;
pub mod pathtracer;
pub mod postfx;
pub mod probes;
pub mod renderer;
pub mod rtgi;
pub mod shaders;
pub mod shadow;
pub mod splitscreen;
pub mod streaming;
pub mod streamline;
pub mod terrain_splat;
pub mod ui_pass;
pub mod upscaler;
pub mod virtual_geo;
pub mod window;

pub use asset_cache::{
    AssetCacheKind, AssetCacheStats, AssetResidencyState, AssetResidencyTracker,
    MAX_ASSET_LOAD_RETRIES, TypedAssetKey,
};
pub use camera::{
    ResolvedCamera, camera_from_basis, interpolate_transform, pixel_ray, project_point,
    resolve_camera, resolve_camera_for_player,
};
pub use geometry::{CpuMesh, Vertex3D, parse_hex_color_linear};
pub use gpu_cull::RenderBatchStats;
pub use graphics_ui::{
    DISPLAY_RESOLUTION_PRESETS, GraphicsOverlayState, OverlayKey, OverlayOutcome,
    RENDER_RESOLUTION_PRESETS, SETTINGS_ROW_COUNT, UI_SCALE_PRESETS, apply_graphics_overlay_action,
    apply_graphics_overlay_key, build_settings_overlay_doc, compute_effective_ui_scale,
    graphics_settings_from_scene, graphics_settings_from_scene_with_profile, load_project_settings,
    load_project_settings_with_presence, save_project_settings,
};
pub use ktx2::{
    KTX2_MAGIC, Ktx2Format, Ktx2Image, Ktx2Level, Ktx2PackReport, decode_bc7_mode6_to_rgba,
    decode_ktx2_level0_to_rgba, encode_ktx2_bc7_mipmapped, encode_ktx2_rgba_mipmapped,
    is_ktx2_bytes, is_ktx2_path, pack_ktx2_file, parse_ktx2,
};
pub use nvidia::{NvidiaProbeReport, probe_nvidia, resolve_capabilities};
pub use renderer::{RenderError, SharedWgpuRenderer, WgpuRenderer, create_wgpu_instance};
pub use splitscreen::{ViewportRect, build_player_badges_doc, compute_split_viewports};
pub use streaming::{AssetStreamQueue, CompletedTexture, DecodedTexturePayload, StreamingStats};
pub use upscaler::halton_jitter_ndc;
pub use virtual_geo::{
    ClusterLod, ClusterRange, MeshletCluster, VirtualGeoStats, VirtualMesh, aabb_in_frustum,
    build_virtual_mesh, coalesce_cluster_ranges, extract_frustum_planes, select_visible_clusters,
    transform_aabb,
};
pub use window::{
    NetWindowConfig, NetWindowMode, WindowRunOptions, apply_custom_ui_graphics_action,
    resolve_initial_overlay_state, run_play_window, select_best_video_mode_index,
    select_exclusive_video_mode,
};
