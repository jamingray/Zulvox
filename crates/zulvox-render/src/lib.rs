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
pub mod fallback_glyphs;
pub mod fog_volume;
pub mod foliage;
pub mod geometry;
pub mod gpu_cull;
pub mod gpu_particles;
pub mod graphics_ui;
pub mod ibl;
pub mod input_routing;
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
pub mod ui_text_input;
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
pub use input_routing::{
    ActiveRumble, DEFAULT_MAX_CATCHUP_TICKS, DEFAULT_STICK_DEADZONE, DEFAULT_TRIGGER_THRESHOLD,
    GAMEPAD_BUTTON_BINDINGS, GamepadBackend, GamepadSnapshot, InputDeviceId, InputRouter,
    InputRoutingSettings, InputSource, MockGamepadBackend, SETTINGS_INPUT_ROUTING_KEY, StepClock,
    WindowsXInputBackend, XINPUT_A, XINPUT_B, XINPUT_BACK, XINPUT_DPAD_DOWN, XINPUT_DPAD_LEFT,
    XINPUT_DPAD_RIGHT, XINPUT_DPAD_UP, XINPUT_LEFT_SHOULDER, XINPUT_LEFT_THUMB,
    XINPUT_RIGHT_SHOULDER, XINPUT_RIGHT_THUMB, XINPUT_START, XINPUT_X, XINPUT_Y,
    apply_radial_deadzone, default_device_assignments, resolve_gamepad_action,
    resolve_keyboard_action, trigger_pressed, trigger_value,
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
pub use ui_pass::{UiFontLibrary, UiPass};
pub use ui_text_input::{
    TextInputKeyAction, UiTextInputManager, ime_event_from_winit, text_input_key_action_from_winit,
};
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
