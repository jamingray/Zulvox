//! Native NVIDIA Streamline 2.x SDK C-ABI bridge (`--features nvidia-streamline`).
//!
//! Dynamically loads `sl.interposer.dll` at runtime on Windows when the `nvidia-streamline`
//! feature is enabled, extracting raw D3D12 COM pointers and DXGI adapter LUID from
//! `wgpu::hal::api::Dx12`. Struct layouts match Streamline SDK `v2.14.16` byte-for-byte.
//! When the feature is disabled, on non-Windows targets, or when `sl.interposer.dll` is absent,
//! returns an honest inactive [`StreamlineBridgeStatus`] with zero panics and zero faked features.

use core::ffi::c_void;

use crate::nvidia::NvidiaProbeReport;

/// Streamline `sl::StructType` (GUID, 16 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlStructType {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

/// Streamline `sl::BaseStructure` (32 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlBaseStructure {
    pub next: *mut SlBaseStructure,
    pub struct_type: SlStructType,
    pub struct_version: usize,
}

impl SlBaseStructure {
    pub const fn new(struct_type: SlStructType, struct_version: usize) -> Self {
        Self {
            next: core::ptr::null_mut(),
            struct_type,
            struct_version,
        }
    }
}

/// Streamline `sl::Version` (12 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlVersion {
    pub major: u32,
    pub minor: u32,
    pub build: u32,
}

impl SlVersion {
    pub fn is_nonzero(self) -> bool {
        self.major != 0 || self.minor != 0 || self.build != 0
    }

    pub fn format_semver(self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.build)
    }
}

/// Streamline `sl::AdapterInfo` (`kStructVersion1`, 56 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlAdapterInfo {
    pub base: SlBaseStructure,
    pub device_luid: *mut u8,
    pub device_luid_size_in_bytes: u32,
    pub _pad0: u32,
    pub vk_physical_device: *mut c_void,
}

impl SlAdapterInfo {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x0677_315f,
        data2: 0xa746,
        data3: 0x4492,
        data4: [0x9f, 0x42, 0xcb, 0x61, 0x42, 0xc9, 0xc3, 0xd4],
    };

    pub const fn new(luid_ptr: *mut u8, luid_len: u32) -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            device_luid: luid_ptr,
            device_luid_size_in_bytes: luid_len,
            _pad0: 0,
            vk_physical_device: core::ptr::null_mut(),
        }
    }
}

impl Default for SlAdapterInfo {
    fn default() -> Self {
        Self::new(core::ptr::null_mut(), 0)
    }
}

/// Streamline `sl::ViewportHandle` (`kStructVersion1`, 40 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlViewportHandle {
    pub base: SlBaseStructure,
    pub value: u32,
    pub _pad0: u32,
}

impl SlViewportHandle {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x171b_6435,
        data2: 0x9b3c,
        data3: 0x4fc8,
        data4: [0x99, 0x94, 0xfb, 0xe5, 0x25, 0x69, 0xaa, 0xa4],
    };

    pub const fn new(value: u32) -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            value,
            _pad0: 0,
        }
    }
}

impl Default for SlViewportHandle {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Streamline `sl::FeatureVersion` (`kStructVersion1`, 56 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlFeatureVersion {
    pub base: SlBaseStructure,
    pub version_sl: SlVersion,
    pub version_ngx: SlVersion,
}

impl SlFeatureVersion {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x6d5b_51f0,
        data2: 0x076b,
        data3: 0x486d,
        data4: [0x99, 0x95, 0x5a, 0x56, 0x10, 0x43, 0xf5, 0xc1],
    };
}

impl Default for SlFeatureVersion {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            version_sl: SlVersion::default(),
            version_ngx: SlVersion::default(),
        }
    }
}

/// Streamline `sl::Preferences` (`kStructVersion1`, 144 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlPreferences {
    pub base: SlBaseStructure,
    pub show_console: u8,
    pub _pad0: [u8; 3],
    pub log_level: u32,
    pub paths_to_plugins: *const *const u16,
    pub num_paths_to_plugins: u32,
    pub _pad1: u32,
    pub path_to_logs_and_data: *const u16,
    pub allocate_callback: *mut c_void,
    pub release_callback: *mut c_void,
    pub log_message_callback: Option<unsafe extern "C" fn(log_type: u32, msg: *const u8)>,
    pub flags: u64,
    pub features_to_load: *const u32,
    pub num_features_to_load: u32,
    pub application_id: u32,
    pub engine: u32,
    pub _pad2: u32,
    pub engine_version: *const u8,
    pub project_id: *const u8,
    pub render_api: u32,
    pub _pad3: u32,
}

impl SlPreferences {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x1ca1_0965,
        data2: 0xbf8e,
        data3: 0x432b,
        data4: [0x8d, 0xa1, 0x67, 0x16, 0xd8, 0x79, 0xfb, 0x14],
    };
}

impl Default for SlPreferences {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            show_console: 0,
            _pad0: [0; 3],
            log_level: 1, // LogLevel::eDefault
            paths_to_plugins: core::ptr::null(),
            num_paths_to_plugins: 0,
            _pad1: 0,
            path_to_logs_and_data: core::ptr::null(),
            allocate_callback: core::ptr::null_mut(),
            release_callback: core::ptr::null_mut(),
            log_message_callback: None,
            flags: SL_PREF_DISABLE_CL_STATE_TRACKING
                | SL_PREF_USE_MANUAL_HOOKING
                | SL_PREF_USE_FRAME_BASED_RESOURCE_TAGGING,
            features_to_load: core::ptr::null(),
            num_features_to_load: 0,
            application_id: 0,
            engine: SL_ENGINE_CUSTOM,
            _pad2: 0,
            engine_version: core::ptr::null(),
            project_id: core::ptr::null(),
            render_api: SL_RENDER_API_D3D12,
            _pad3: 0,
        }
    }
}

/// Streamline `sl::Constants` per-frame camera/motion parameters (`kStructVersion2`, 456 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlConstants {
    pub base: SlBaseStructure,
    pub camera_view_to_clip: [[f32; 4]; 4],
    pub clip_to_camera_view: [[f32; 4]; 4],
    pub clip_to_lens_clip: [[f32; 4]; 4],
    pub clip_to_prev_clip: [[f32; 4]; 4],
    pub prev_clip_to_clip: [[f32; 4]; 4],
    pub jitter_offset: [f32; 2],
    pub mvec_scale: [f32; 2],
    pub camera_pinhole_offset: [f32; 2],
    pub camera_pos: [f32; 3],
    pub camera_up: [f32; 3],
    pub camera_right: [f32; 3],
    pub camera_fwd: [f32; 3],
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov: f32,
    pub camera_aspect_ratio: f32,
    pub motion_vectors_invalid_value: f32,
    pub depth_inverted: u8,
    pub camera_motion_included: u8,
    pub motion_vectors_3d: u8,
    pub reset: u8,
    pub orthographic_projection: u8,
    pub motion_vectors_dilated: u8,
    pub motion_vectors_jittered: u8,
    pub _pad0: u8,
    pub min_relative_linear_depth_object_separation: f32,
}

impl SlConstants {
    pub const GUID: SlStructType = SlStructType {
        data1: 0xdcd3_5ad7,
        data2: 0x4e4a,
        data3: 0x4bad,
        data4: [0xa9, 0x0c, 0xe0, 0xc4, 0x9e, 0xb2, 0x3a, 0xfe],
    };
}

impl Default for SlConstants {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 2),
            camera_view_to_clip: [[0.0; 4]; 4],
            clip_to_camera_view: [[0.0; 4]; 4],
            clip_to_lens_clip: [[0.0; 4]; 4],
            clip_to_prev_clip: [[0.0; 4]; 4],
            prev_clip_to_clip: [[0.0; 4]; 4],
            jitter_offset: [f32::MAX; 2],
            mvec_scale: [f32::MAX; 2],
            camera_pinhole_offset: [f32::MAX; 2],
            camera_pos: [f32::MAX; 3],
            camera_up: [f32::MAX; 3],
            camera_right: [f32::MAX; 3],
            camera_fwd: [f32::MAX; 3],
            camera_near: f32::MAX,
            camera_far: f32::MAX,
            camera_fov: f32::MAX,
            camera_aspect_ratio: f32::MAX,
            motion_vectors_invalid_value: f32::MAX,
            depth_inverted: SL_BOOL_INVALID,
            camera_motion_included: SL_BOOL_INVALID,
            motion_vectors_3d: SL_BOOL_INVALID,
            reset: SL_BOOL_INVALID,
            orthographic_projection: SL_BOOL_FALSE,
            motion_vectors_dilated: SL_BOOL_FALSE,
            motion_vectors_jittered: SL_BOOL_FALSE,
            _pad0: 0,
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

/// Streamline `sl::Resource` (`kStructVersion1`, 112 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlResource {
    pub base: SlBaseStructure,
    pub resource_type: u8,
    pub _pad0: [u8; 7],
    pub native: *mut c_void,
    pub memory: *mut c_void,
    pub view: *mut c_void,
    pub state: u32,
    pub width: u32,
    pub height: u32,
    pub native_format: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub gpu_virtual_address: u64,
    pub flags: u32,
    pub usage: u32,
    pub internal_flags: u16,
    pub reserved: u16,
    pub _pad1: u32,
}

impl SlResource {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x3a9d_70cf,
        data2: 0x2418,
        data3: 0x4b72,
        data4: [0x83, 0x91, 0x13, 0xf8, 0x72, 0x1c, 0x72, 0x61],
    };
}

impl Default for SlResource {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            resource_type: 0, // ResourceType::eTex2d
            _pad0: [0; 7],
            native: core::ptr::null_mut(),
            memory: core::ptr::null_mut(),
            view: core::ptr::null_mut(),
            state: u32::MAX,
            width: 0,
            height: 0,
            native_format: 0,
            mip_levels: 0,
            array_layers: 0,
            gpu_virtual_address: 0,
            flags: 0,
            usage: 0,
            internal_flags: 0,
            reserved: 0,
            _pad1: 0,
        }
    }
}

/// Streamline `sl::ResourceTag` (`kStructVersion1`, 64 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlResourceTag {
    pub base: SlBaseStructure,
    pub resource: *mut SlResource,
    pub resource_type: u32,
    pub lifecycle: u32,
    pub extent: [u32; 4],
}

impl SlResourceTag {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x4c6a_5aad,
        data2: 0xb445,
        data3: 0x496c,
        data4: [0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53],
    };
}

impl Default for SlResourceTag {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            resource: core::ptr::null_mut(),
            resource_type: 0,
            lifecycle: 0,
            extent: [0; 4],
        }
    }
}

/// Streamline `sl::DLSSOptions` (`kStructVersion3`, 88 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssOptions {
    pub base: SlBaseStructure,
    pub mode: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub exposure_scale: f32,
    pub color_buffers_hdr: u8,
    pub indicator_invert_axis_x: u8,
    pub indicator_invert_axis_y: u8,
    pub _pad0: u8,
    pub dlaa_preset: u32,
    pub quality_preset: u32,
    pub balanced_preset: u32,
    pub performance_preset: u32,
    pub ultra_performance_preset: u32,
    pub ultra_quality_preset: u32,
    pub use_auto_exposure: u8,
    pub alpha_upscaling_enabled: u8,
    pub _pad1: [u8; 2],
}

impl SlDlssOptions {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x6ac8_26e4,
        data2: 0x4c61,
        data3: 0x4101,
        data4: [0xa9, 0x2d, 0x63, 0x8d, 0x42, 0x10, 0x57, 0xb8],
    };
}

impl Default for SlDlssOptions {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 3),
            mode: 0, // DLSSMode::eOff
            output_width: u32::MAX,
            output_height: u32::MAX,
            sharpness: 0.0,
            pre_exposure: 1.0,
            exposure_scale: 1.0,
            color_buffers_hdr: SL_BOOL_TRUE,
            indicator_invert_axis_x: SL_BOOL_FALSE,
            indicator_invert_axis_y: SL_BOOL_FALSE,
            _pad0: 0,
            dlaa_preset: 0,
            quality_preset: 0,
            balanced_preset: 0,
            performance_preset: 0,
            ultra_performance_preset: 0,
            ultra_quality_preset: 0,
            use_auto_exposure: SL_BOOL_FALSE,
            alpha_upscaling_enabled: SL_BOOL_FALSE,
            _pad1: [0; 2],
        }
    }
}

/// Streamline `sl::DLSSOptimalSettings` (`kStructVersion1`, 64 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssOptimalSettings {
    pub base: SlBaseStructure,
    pub optimal_render_width: u32,
    pub optimal_render_height: u32,
    pub optimal_sharpness: f32,
    pub render_width_min: u32,
    pub render_height_min: u32,
    pub render_width_max: u32,
    pub render_height_max: u32,
    pub _pad0: u32,
}

impl SlDlssOptimalSettings {
    pub const GUID: SlStructType = SlStructType {
        data1: 0xef1d_0957,
        data2: 0xfd58,
        data3: 0x4df7,
        data4: [0xb5, 0x04, 0x8b, 0x69, 0xd8, 0xaa, 0x6b, 0x76],
    };
}

impl Default for SlDlssOptimalSettings {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            optimal_render_width: 0,
            optimal_render_height: 0,
            optimal_sharpness: 0.0,
            render_width_min: 0,
            render_height_min: 0,
            render_width_max: 0,
            render_height_max: 0,
            _pad0: 0,
        }
    }
}

/// Streamline `sl::DLSSState` (`kStructVersion1`, 40 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssState {
    pub base: SlBaseStructure,
    pub estimated_vram_usage_in_bytes: u64,
}

impl SlDlssState {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x9366_b056,
        data2: 0x8c01,
        data3: 0x463c,
        data4: [0xbb, 0x91, 0xe6, 0x87, 0x82, 0x63, 0x6c, 0xe9],
    };
}

impl Default for SlDlssState {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            estimated_vram_usage_in_bytes: 0,
        }
    }
}

/// Streamline `sl::DLSSDOptions` (Ray Reconstruction, `kStructVersion3`, 224 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssdOptions {
    pub base: SlBaseStructure,
    pub mode: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub exposure_scale: f32,
    pub color_buffers_hdr: u8,
    pub indicator_invert_axis_x: u8,
    pub indicator_invert_axis_y: u8,
    pub _pad0: u8,
    pub normal_roughness_mode: u32,
    pub world_to_camera_view: [[f32; 4]; 4],
    pub camera_view_to_world: [[f32; 4]; 4],
    pub alpha_upscaling_enabled: u8,
    pub _pad1: [u8; 3],
    pub dlaa_preset: u32,
    pub quality_preset: u32,
    pub balanced_preset: u32,
    pub performance_preset: u32,
    pub ultra_performance_preset: u32,
    pub ultra_quality_preset: u32,
    pub _pad2: u32,
}

impl SlDlssdOptions {
    pub const GUID: SlStructType = SlStructType {
        data1: 0x0ad8_7504,
        data2: 0x774e,
        data3: 0x4bf3,
        data4: [0x96, 0x33, 0xa4, 0x4d, 0x1f, 0x7f, 0x9c, 0xb8],
    };
}

impl Default for SlDlssdOptions {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 3),
            mode: 0,
            output_width: u32::MAX,
            output_height: u32::MAX,
            sharpness: 0.0,
            pre_exposure: 1.0,
            exposure_scale: 1.0,
            color_buffers_hdr: SL_BOOL_TRUE,
            indicator_invert_axis_x: SL_BOOL_FALSE,
            indicator_invert_axis_y: SL_BOOL_FALSE,
            _pad0: 0,
            normal_roughness_mode: 0, // DLSSDNormalRoughnessMode::eUnpacked
            world_to_camera_view: [[0.0; 4]; 4],
            camera_view_to_world: [[0.0; 4]; 4],
            alpha_upscaling_enabled: SL_BOOL_FALSE,
            _pad1: [0; 3],
            dlaa_preset: 0,
            quality_preset: 0,
            balanced_preset: 0,
            performance_preset: 0,
            ultra_performance_preset: 0,
            ultra_quality_preset: 0,
            _pad2: 0,
        }
    }
}

/// Streamline `sl::DLSSDOptimalSettings` (`kStructVersion1`, 64 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssdOptimalSettings {
    pub base: SlBaseStructure,
    pub optimal_render_width: u32,
    pub optimal_render_height: u32,
    pub optimal_sharpness: f32,
    pub render_width_min: u32,
    pub render_height_min: u32,
    pub render_width_max: u32,
    pub render_height_max: u32,
    pub _pad0: u32,
}

impl SlDlssdOptimalSettings {
    pub const GUID: SlStructType = SlStructType {
        data1: 0xfbd0_c637,
        data2: 0xa28f,
        data3: 0x41f2,
        data4: [0xbc, 0x91, 0xb4, 0x21, 0xfa, 0xee, 0x8e, 0x1e],
    };
}

impl Default for SlDlssdOptimalSettings {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            optimal_render_width: 0,
            optimal_render_height: 0,
            optimal_sharpness: 0.0,
            render_width_min: 0,
            render_height_min: 0,
            render_width_max: 0,
            render_height_max: 0,
            _pad0: 0,
        }
    }
}

/// Streamline `sl::ReflexOptions` (`kStructVersion1`, 48 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlReflexOptions {
    pub base: SlBaseStructure,
    pub mode: u32,
    pub frame_limit_us: u32,
    pub use_markers_to_optimize: u8,
    pub _pad0: u8,
    pub virtual_key: u16,
    pub id_thread: u32,
}

impl SlReflexOptions {
    pub const GUID: SlStructType = SlStructType {
        data1: 0xf03a_f81a,
        data2: 0x6d0b,
        data3: 0x4902,
        data4: [0xa6, 0x51, 0xc4, 0x96, 0x5e, 0x21, 0x54, 0x34],
    };
}

impl Default for SlReflexOptions {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            mode: 0, // ReflexMode::eOff
            frame_limit_us: 0,
            use_markers_to_optimize: 0,
            _pad0: 0,
            virtual_key: 0,
            id_thread: 0,
        }
    }
}

/// Streamline `sl::PCLOptions` (`kStructVersion1`, 40 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlPclOptions {
    pub base: SlBaseStructure,
    pub virtual_key: i16,
    pub _pad0: u16,
    pub id_thread: u32,
}

impl SlPclOptions {
    pub const GUID: SlStructType = SlStructType {
        data1: 0xcfa3_2f9b,
        data2: 0x023c,
        data3: 0x420e,
        data4: [0x90, 0x56, 0x68, 0x32, 0xb7, 0x4f, 0x89, 0xb4],
    };
}

impl Default for SlPclOptions {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 1),
            virtual_key: 0, // PCLHotKey::eUsePingMessage
            _pad0: 0,
            id_thread: 0,
        }
    }
}

/// Streamline `sl::DLSSGOptions` (`kStructVersion5`, 120 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssgOptions {
    pub base: SlBaseStructure,
    pub mode: u32,
    pub num_frames_to_generate: u32,
    pub flags: u32,
    pub dynamic_res_width: u32,
    pub dynamic_res_height: u32,
    pub num_back_buffers: u32,
    pub mvec_depth_width: u32,
    pub mvec_depth_height: u32,
    pub color_width: u32,
    pub color_height: u32,
    pub color_buffer_format: u32,
    pub mvec_buffer_format: u32,
    pub depth_buffer_format: u32,
    pub hud_less_buffer_format: u32,
    pub ui_buffer_format: u32,
    pub _pad0: u32,
    pub on_error_callback: *mut c_void,
    pub b_reserved_15: u8,
    pub _pad1: [u8; 3],
    pub queue_parallelism_mode: u32,
    pub enable_ui_recomposition: u8,
    pub _pad2: [u8; 3],
    pub dynamic_target_frame_rate: f32,
}

impl SlDlssgOptions {
    pub const GUID: SlStructType = SlStructType {
        data1: 0xfac5_f1cb,
        data2: 0x2dfd,
        data3: 0x4f36,
        data4: [0xa1, 0xe6, 0x3a, 0x9e, 0x86, 0x52, 0x56, 0xc5],
    };
}

impl Default for SlDlssgOptions {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 5),
            mode: 0, // DLSSGMode::eOff
            num_frames_to_generate: 1,
            flags: 0,
            dynamic_res_width: 0,
            dynamic_res_height: 0,
            num_back_buffers: 0,
            mvec_depth_width: 0,
            mvec_depth_height: 0,
            color_width: 0,
            color_height: 0,
            color_buffer_format: 0,
            mvec_buffer_format: 0,
            depth_buffer_format: 0,
            hud_less_buffer_format: 0,
            ui_buffer_format: 0,
            _pad0: 0,
            on_error_callback: core::ptr::null_mut(),
            b_reserved_15: SL_BOOL_INVALID,
            _pad1: [0; 3],
            queue_parallelism_mode: 0,
            enable_ui_recomposition: SL_BOOL_FALSE,
            _pad2: [0; 3],
            dynamic_target_frame_rate: 0.0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<SlStructType>() == 16);
const _: () = assert!(std::mem::size_of::<SlVersion>() == 12);
const _: () = assert!(std::mem::align_of::<SlVersion>() == 4);
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<SlBaseStructure>() == 32);
    assert!(std::mem::size_of::<SlAdapterInfo>() == 56);
    assert!(std::mem::size_of::<SlViewportHandle>() == 40);
    assert!(std::mem::size_of::<SlFeatureVersion>() == 56);
    assert!(std::mem::size_of::<SlPreferences>() == 144);
    assert!(std::mem::offset_of!(SlPreferences, flags) == 88);
    assert!(std::mem::offset_of!(SlPreferences, render_api) == 136);
    assert!(std::mem::size_of::<SlConstants>() == 456);
    assert!(std::mem::offset_of!(SlConstants, jitter_offset) == 352);
    assert!(std::mem::offset_of!(SlConstants, min_relative_linear_depth_object_separation) == 452);
    assert!(std::mem::size_of::<SlResource>() == 112);
    assert!(std::mem::offset_of!(SlResource, gpu_virtual_address) == 88);
    assert!(std::mem::size_of::<SlResourceTag>() == 64);
    assert!(std::mem::size_of::<SlDlssOptions>() == 88);
    assert!(std::mem::offset_of!(SlDlssOptions, dlaa_preset) == 60);
    assert!(std::mem::offset_of!(SlDlssOptions, use_auto_exposure) == 84);
    assert!(std::mem::size_of::<SlDlssOptimalSettings>() == 64);
    assert!(std::mem::size_of::<SlDlssState>() == 40);
    assert!(std::mem::size_of::<SlDlssdOptions>() == 224);
    assert!(std::mem::offset_of!(SlDlssdOptions, world_to_camera_view) == 64);
    assert!(std::mem::offset_of!(SlDlssdOptions, dlaa_preset) == 196);
    assert!(std::mem::size_of::<SlDlssdOptimalSettings>() == 64);
    assert!(std::mem::size_of::<SlReflexOptions>() == 48);
    assert!(std::mem::offset_of!(SlReflexOptions, virtual_key) == 42);
    assert!(std::mem::offset_of!(SlReflexOptions, id_thread) == 44);
    assert!(std::mem::size_of::<SlPclOptions>() == 40);
    assert!(std::mem::size_of::<SlDlssgOptions>() == 120);
    assert!(std::mem::offset_of!(SlDlssgOptions, on_error_callback) == 96);
    assert!(std::mem::offset_of!(SlDlssgOptions, dynamic_target_frame_rate) == 116);
};

// Streamline `v2.14.16` SDK constants.
pub const SL_SDK_VERSION_MAGIC: u64 = 0xfedc;
pub const SL_SDK_VERSION_2_14_16: u64 =
    (2u64 << 48) | (14u64 << 32) | (16u64 << 16) | SL_SDK_VERSION_MAGIC;

// `sl::Boolean` (`enum : char`).
pub const SL_BOOL_FALSE: u8 = 0;
pub const SL_BOOL_TRUE: u8 = 1;
pub const SL_BOOL_INVALID: u8 = 2;

// `sl::EngineType` and `sl::RenderAPI`.
pub const SL_ENGINE_CUSTOM: u32 = 0;
pub const SL_RENDER_API_D3D11: u32 = 0;
pub const SL_RENDER_API_D3D12: u32 = 1;
pub const SL_RENDER_API_VULKAN: u32 = 2;

// `sl::PreferenceFlags`.
pub const SL_PREF_DISABLE_CL_STATE_TRACKING: u64 = 1 << 0;
pub const SL_PREF_USE_MANUAL_HOOKING: u64 = 1 << 2;
pub const SL_PREF_USE_FRAME_BASED_RESOURCE_TAGGING: u64 = 1 << 7;

// Streamline 2.x feature IDs.
pub const SL_FEATURE_DLSS: u32 = 0;
pub const SL_FEATURE_REFLEX: u32 = 3;
pub const SL_FEATURE_PCL: u32 = 4;
pub const SL_FEATURE_DLSS_G: u32 = 1000;
pub const SL_FEATURE_DLSS_RR: u32 = 1001;

// Streamline PCL marker IDs (`sl::PCLMarker` values 0..=5).
pub const SL_REFLEX_MARKER_SIMULATION_START: u32 = 0;
pub const SL_REFLEX_MARKER_SIMULATION_END: u32 = 1;
pub const SL_REFLEX_MARKER_RENDERSUBMIT_START: u32 = 2;
pub const SL_REFLEX_MARKER_RENDERSUBMIT_END: u32 = 3;
pub const SL_REFLEX_MARKER_PRESENT_START: u32 = 4;
pub const SL_REFLEX_MARKER_PRESENT_END: u32 = 5;

/// Human-readable name for a Streamline `sl::Result` code (`sl_result.h`).
pub fn sl_result_name(rc: i32) -> &'static str {
    match rc {
        0 => "eOk",
        1 => "eErrorIO",
        2 => "eErrorDriverOutOfDate",
        3 => "eErrorOSOutOfDate",
        4 => "eErrorOSDisabledHWS",
        5 => "eErrorDeviceNotCreated",
        6 => "eErrorNoSupportedAdapterFound",
        7 => "eErrorAdapterNotSupported",
        8 => "eErrorNoPlugins",
        9 => "eErrorVulkanAPI",
        10 => "eErrorDXGIAPI",
        11 => "eErrorD3DAPI",
        12 => "eErrorNRDAPI",
        13 => "eErrorNVAPI",
        14 => "eErrorReflexAPI",
        15 => "eErrorNGXFailed",
        16 => "eErrorJSONParsing",
        17 => "eErrorMissingProxy",
        18 => "eErrorMissingResourceState",
        19 => "eErrorInvalidIntegration",
        20 => "eErrorMissingInputParameter",
        21 => "eErrorNotInitialized",
        22 => "eErrorComputeFailed",
        23 => "eErrorInitNotCalled",
        24 => "eErrorExceptionHandler",
        25 => "eErrorInvalidParameter",
        26 => "eErrorMissingConstants",
        27 => "eErrorDuplicatedConstants",
        28 => "eErrorMissingOrInvalidAPI",
        29 => "eErrorCommonConstantsMissing",
        30 => "eErrorUnsupportedInterface",
        31 => "eErrorFeatureMissing",
        32 => "eErrorFeatureNotSupported",
        33 => "eErrorFeatureMissingHooks",
        34 => "eErrorFeatureFailedToLoad",
        35 => "eErrorFeatureWrongPriority",
        36 => "eErrorFeatureMissingDependency",
        37 => "eErrorFeatureManagerInvalidState",
        38 => "eErrorInvalidState",
        39 => "eWarnOutOfVRAM",
        _ => "eUnknown",
    }
}

/// Honest runtime status of the Streamline 2.x dynamic bridge.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamlineBridgeStatus {
    pub bridge_compiled: bool,
    pub interposer_loaded: bool,
    pub initialized: bool,
    pub d3d12_device_bound: bool,
    pub dlss_sr_supported: bool,
    pub dlss_rr_supported: bool,
    pub dlss_fg_supported: bool,
    pub reflex_supported: bool,
    pub pcl_supported: bool,
    pub dlss_sr_version: Option<String>,
    pub dlss_rr_version: Option<String>,
    pub dlss_fg_version: Option<String>,
    pub reflex_version: Option<String>,
    pub feature_diagnostics: Vec<String>,
    pub dll_path: Option<String>,
    pub last_error: Option<String>,
}

#[cfg(all(target_os = "windows", feature = "nvidia-streamline"))]
mod imp {
    use super::*;
    use std::ffi::{CStr, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_module: *mut c_void) -> i32;
    }

    type FnSlInit = unsafe extern "C" fn(pref: *const SlPreferences, sdk_version: u64) -> i32;
    type FnSlShutdown = unsafe extern "C" fn() -> i32;
    type FnSlSetD3DDevice = unsafe extern "C" fn(d3d_device: *mut c_void) -> i32;
    type FnSlIsFeatureSupported =
        unsafe extern "C" fn(feature: u32, adapter_info: *const SlAdapterInfo) -> i32;
    type FnSlGetFeatureVersion =
        unsafe extern "C" fn(feature: u32, version: *mut SlFeatureVersion) -> i32;
    type FnSlGetNewFrameToken =
        unsafe extern "C" fn(token: *mut *mut c_void, frame_index: *const u32) -> i32;
    type FnSlSetConstants = unsafe extern "C" fn(
        values: *const SlConstants,
        frame: *const c_void,
        viewport: *const SlViewportHandle,
    ) -> i32;
    type FnSlSetTag = unsafe extern "C" fn(
        viewport: *const SlViewportHandle,
        tags: *const SlResourceTag,
        num_tags: u32,
        cmd_buffer: *mut c_void,
    ) -> i32;
    type FnSlSetTagForFrame = unsafe extern "C" fn(
        frame: *const c_void,
        viewport: *const SlViewportHandle,
        tags: *const SlResourceTag,
        num_tags: u32,
        cmd_buffer: *mut c_void,
    ) -> i32;
    type FnSlEvaluateFeature = unsafe extern "C" fn(
        feature: u32,
        frame: *const c_void,
        inputs: *const *const SlBaseStructure,
        num_inputs: u32,
        cmd_buffer: *mut c_void,
    ) -> i32;
    type FnSlGetFeatureFunction = unsafe extern "C" fn(
        feature: u32,
        function_name: *const u8,
        function: *mut *mut c_void,
    ) -> i32;

    #[repr(C)]
    struct DxgiAdapterDesc {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u8; 8],
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<DxgiAdapterDesc>() == 304);

    #[derive(Clone, Copy)]
    struct SlSymbols {
        sl_init: FnSlInit,
        sl_shutdown: FnSlShutdown,
        sl_set_d3d_device: FnSlSetD3DDevice,
        sl_is_feature_supported: FnSlIsFeatureSupported,
        sl_get_feature_version: FnSlGetFeatureVersion,
        sl_get_new_frame_token: FnSlGetNewFrameToken,
        _sl_set_constants: FnSlSetConstants,
        _sl_set_tag: FnSlSetTag,
        _sl_set_tag_for_frame: Option<FnSlSetTagForFrame>,
        _sl_evaluate_feature: FnSlEvaluateFeature,
        sl_get_feature_function: FnSlGetFeatureFunction,
    }

    struct SlGlobalRuntime {
        module: *mut c_void,
        symbols: Option<SlSymbols>,
        status: StreamlineBridgeStatus,
        bound_device: usize,
        ref_count: usize,
        _plugin_dir_wide: Vec<u16>,
        _plugin_dir_ptrs: Vec<*const u16>,
    }

    // SAFETY: Serialized exclusively through `SL_RUNTIME`'s `Mutex`.
    unsafe impl Send for SlGlobalRuntime {}

    impl Default for SlGlobalRuntime {
        fn default() -> Self {
            Self {
                module: core::ptr::null_mut(),
                symbols: None,
                status: StreamlineBridgeStatus {
                    bridge_compiled: true,
                    ..StreamlineBridgeStatus::default()
                },
                bound_device: 0,
                ref_count: 0,
                _plugin_dir_wide: Vec::new(),
                _plugin_dir_ptrs: Vec::new(),
            }
        }
    }

    static SL_RUNTIME: OnceLock<Mutex<SlGlobalRuntime>> = OnceLock::new();

    fn runtime_mutex() -> &'static Mutex<SlGlobalRuntime> {
        SL_RUNTIME.get_or_init(|| Mutex::new(SlGlobalRuntime::default()))
    }

    unsafe extern "C" fn sl_log_callback(log_type: u32, msg: *const u8) {
        if msg.is_null() {
            return;
        }
        let text = unsafe { CStr::from_ptr(msg.cast()) }
            .to_string_lossy()
            .trim()
            .to_string();
        if text.is_empty() {
            return;
        }
        match log_type {
            2 => tracing::warn!(target: "zulvox_render::streamline", "{text}"),
            1 => tracing::debug!(target: "zulvox_render::streamline", "{text}"),
            _ => tracing::trace!(target: "zulvox_render::streamline", "{text}"),
        }
    }

    /// Raw DX12 COM pointers extracted safely from `wgpu` handles.
    pub fn extract_dx12_device_ptr(device: &wgpu::Device) -> Option<*mut c_void> {
        // SAFETY: Only reads the underlying COM pointer from an active `wgpu::hal::api::Dx12` device.
        unsafe {
            let guard = device.as_hal::<wgpu::hal::api::Dx12>()?;
            let raw_dev = guard.raw_device();
            assert_eq!(
                std::mem::size_of_val(raw_dev),
                std::mem::size_of::<*mut c_void>()
            );
            let ptr = std::ptr::read(raw_dev as *const _ as *const *mut c_void);
            (!ptr.is_null()).then_some(ptr)
        }
    }

    pub fn extract_dx12_queue_ptr(queue: &wgpu::Queue) -> Option<*mut c_void> {
        // SAFETY: Only reads the underlying COM pointer from an active `wgpu::hal::api::Dx12` queue.
        unsafe {
            let guard = queue.as_hal::<wgpu::hal::api::Dx12>()?;
            let raw_q = guard.as_raw();
            assert_eq!(
                std::mem::size_of_val(raw_q),
                std::mem::size_of::<*mut c_void>()
            );
            let ptr = std::ptr::read(raw_q as *const _ as *const *mut c_void);
            (!ptr.is_null()).then_some(ptr)
        }
    }

    pub fn extract_dx12_texture_ptr(texture: &wgpu::Texture) -> Option<*mut c_void> {
        // SAFETY: Only reads the underlying COM pointer from an active `wgpu::hal::api::Dx12` texture.
        unsafe {
            let guard = texture.as_hal::<wgpu::hal::api::Dx12>()?;
            let raw_res = guard.raw_resource();
            assert_eq!(
                std::mem::size_of_val(raw_res),
                std::mem::size_of::<*mut c_void>()
            );
            let ptr = std::ptr::read(raw_res as *const _ as *const *mut c_void);
            (!ptr.is_null()).then_some(ptr)
        }
    }

    pub fn extract_dx12_swapchain_ptr(surface: &wgpu::Surface<'_>) -> Option<*mut c_void> {
        // SAFETY: Only reads the underlying COM pointer from an active `wgpu::hal::api::Dx12` swapchain.
        unsafe {
            let guard = surface.as_hal::<wgpu::hal::api::Dx12>()?;
            let sc = guard.swap_chain()?;
            assert_eq!(
                std::mem::size_of_val(&sc),
                std::mem::size_of::<*mut c_void>()
            );
            let ptr = std::ptr::read(&sc as *const _ as *const *mut c_void);
            (!ptr.is_null()).then_some(ptr)
        }
    }

    pub fn extract_dxgi_adapter_luid(adapter: &wgpu::Adapter) -> Option<[u8; 8]> {
        // SAFETY: Reads the COM `IDXGIAdapter3*` from `wgpu::hal::api::Dx12` and calls
        // `IDXGIAdapter::GetDesc` (vtable slot 8) into a matching `#[repr(C)]` struct.
        unsafe {
            let guard = adapter.as_hal::<wgpu::hal::api::Dx12>()?;
            let raw_adapter = guard.as_raw();
            assert_eq!(
                std::mem::size_of_val(raw_adapter),
                std::mem::size_of::<*mut c_void>()
            );
            let com_ptr = std::ptr::read(raw_adapter as *const _ as *const *mut c_void);
            if com_ptr.is_null() {
                return None;
            }
            let vtable = *(com_ptr as *const *const *mut c_void);
            if vtable.is_null() {
                return None;
            }
            let get_desc_ptr = *vtable.add(8);
            if get_desc_ptr.is_null() {
                return None;
            }
            let get_desc: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc) -> i32 =
                std::mem::transmute_copy(&get_desc_ptr);
            let mut desc: DxgiAdapterDesc = core::mem::zeroed();
            let hr = get_desc(com_ptr, &mut desc);
            if hr >= 0 {
                Some(desc.adapter_luid)
            } else {
                None
            }
        }
    }

    fn search_interposer_candidates() -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Ok(custom) = std::env::var("ZULVOX_STREAMLINE_DIR")
            && !custom.trim().is_empty()
        {
            dirs.push(PathBuf::from(custom));
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            dirs.push(dir.to_path_buf());
            dirs.push(dir.join("streamline"));
        }
        dirs.push(PathBuf::from(r"C:\Windows\System32"));
        dirs.into_iter()
            .map(|d| d.join("sl.interposer.dll"))
            .collect()
    }

    unsafe fn resolve_fn<T: Copy>(module: *mut c_void, name: &[u8]) -> Option<T> {
        debug_assert_eq!(name.last().copied(), Some(0));
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
        let sym = unsafe { GetProcAddress(module, name.as_ptr()) };
        if sym.is_null() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
    }

    fn format_feature_version(ver: &SlFeatureVersion) -> Option<String> {
        match (ver.version_sl.is_nonzero(), ver.version_ngx.is_nonzero()) {
            (true, true) => Some(format!(
                "SL {} / NGX {}",
                ver.version_sl.format_semver(),
                ver.version_ngx.format_semver()
            )),
            (true, false) => Some(format!("SL {}", ver.version_sl.format_semver())),
            (false, true) => Some(format!("NGX {}", ver.version_ngx.format_semver())),
            (false, false) => None,
        }
    }

    fn query_feature(
        syms: &SlSymbols,
        feature: u32,
        label: &str,
        adapter_info: &SlAdapterInfo,
        diagnostics: &mut Vec<String>,
    ) -> (bool, Option<String>) {
        let rc = unsafe { (syms.sl_is_feature_supported)(feature, adapter_info) };
        if rc != 0 {
            diagnostics.push(format!("{label}: {} ({rc})", sl_result_name(rc)));
            return (false, None);
        }
        let mut ver = SlFeatureVersion::default();
        let vrc = unsafe { (syms.sl_get_feature_version)(feature, &mut ver) };
        let version_str = if vrc == 0 {
            format_feature_version(&ver)
        } else {
            None
        };
        (true, version_str)
    }

    fn get_feature_fn<T: Copy>(syms: &SlSymbols, feature: u32, name: &[u8]) -> Option<T> {
        debug_assert_eq!(name.last().copied(), Some(0));
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
        let mut fn_ptr: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { (syms.sl_get_feature_function)(feature, name.as_ptr(), &mut fn_ptr) };
        if rc != 0 || fn_ptr.is_null() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&fn_ptr) })
    }

    fn init_global_runtime(
        rt: &mut SlGlobalRuntime,
        adapter: Option<&wgpu::Adapter>,
        device: &wgpu::Device,
        probe: &NvidiaProbeReport,
    ) {
        if rt.status.initialized {
            if rt.bound_device == 0
                && let Some(syms) = rt.symbols
                && let Some(d3d_ptr) = extract_dx12_device_ptr(device)
            {
                let bind_rc = unsafe { (syms.sl_set_d3d_device)(d3d_ptr) };
                if bind_rc == 0 {
                    rt.bound_device = d3d_ptr as usize;
                    rt.status.d3d12_device_bound = true;
                }
            }
            return;
        }

        let mut status = StreamlineBridgeStatus {
            bridge_compiled: true,
            ..StreamlineBridgeStatus::default()
        };

        if !probe.is_nvidia {
            status.last_error =
                Some("Non-NVIDIA GPU adapter; Streamline bridge inactive.".to_string());
            rt.status = status;
            return;
        }

        let mut loaded: Option<(*mut c_void, PathBuf)> = None;
        for candidate in search_interposer_candidates() {
            if !candidate.is_file() {
                continue;
            }
            let wide: Vec<u16> = OsStr::new(&candidate)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            if !handle.is_null() {
                loaded = Some((handle, candidate));
                break;
            }
        }

        let Some((module, path)) = loaded else {
            status.last_error = Some("sl.interposer.dll not found on search path.".to_string());
            rt.status = status;
            return;
        };
        status.interposer_loaded = true;
        status.dll_path = Some(path.display().to_string());

        let syms = unsafe {
            match (
                resolve_fn::<FnSlInit>(module, b"slInit\0"),
                resolve_fn::<FnSlShutdown>(module, b"slShutdown\0"),
                resolve_fn::<FnSlSetD3DDevice>(module, b"slSetD3DDevice\0"),
                resolve_fn::<FnSlIsFeatureSupported>(module, b"slIsFeatureSupported\0"),
                resolve_fn::<FnSlGetFeatureVersion>(module, b"slGetFeatureVersion\0"),
                resolve_fn::<FnSlGetNewFrameToken>(module, b"slGetNewFrameToken\0"),
                resolve_fn::<FnSlSetConstants>(module, b"slSetConstants\0"),
                resolve_fn::<FnSlSetTag>(module, b"slSetTag\0"),
                resolve_fn::<FnSlEvaluateFeature>(module, b"slEvaluateFeature\0"),
                resolve_fn::<FnSlGetFeatureFunction>(module, b"slGetFeatureFunction\0"),
            ) {
                (
                    Some(sl_init),
                    Some(sl_shutdown),
                    Some(sl_set_d3d_device),
                    Some(sl_is_feature_supported),
                    Some(sl_get_feature_version),
                    Some(sl_get_new_frame_token),
                    Some(_sl_set_constants),
                    Some(_sl_set_tag),
                    Some(_sl_evaluate_feature),
                    Some(sl_get_feature_function),
                ) => SlSymbols {
                    sl_init,
                    sl_shutdown,
                    sl_set_d3d_device,
                    sl_is_feature_supported,
                    sl_get_feature_version,
                    sl_get_new_frame_token,
                    _sl_set_constants,
                    _sl_set_tag,
                    _sl_set_tag_for_frame: resolve_fn::<FnSlSetTagForFrame>(
                        module,
                        b"slSetTagForFrame\0",
                    ),
                    _sl_evaluate_feature,
                    sl_get_feature_function,
                },
                _ => {
                    let _ = FreeLibrary(module);
                    status.interposer_loaded = false;
                    status.last_error = Some(
                        "sl.interposer.dll missing one or more required Streamline 2.x exports."
                            .to_string(),
                    );
                    rt.status = status;
                    return;
                }
            }
        };

        let plugin_dir = path.parent().unwrap_or(path.as_path());
        let plugin_dir_wide: Vec<u16> = OsStr::new(plugin_dir)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let plugin_dir_ptrs = vec![plugin_dir_wide.as_ptr()];

        let features = [
            SL_FEATURE_DLSS,
            SL_FEATURE_REFLEX,
            SL_FEATURE_PCL,
            SL_FEATURE_DLSS_G,
            SL_FEATURE_DLSS_RR,
        ];
        const ENGINE_VERSION: &[u8] = b"1.6.0\0";
        const PROJECT_ID: &[u8] = b"a3b2da1e-a7df-481d-9c7c-d49b96090eaf\0";
        let prefs = SlPreferences {
            paths_to_plugins: plugin_dir_ptrs.as_ptr(),
            num_paths_to_plugins: plugin_dir_ptrs.len() as u32,
            log_message_callback: Some(sl_log_callback),
            flags: SL_PREF_DISABLE_CL_STATE_TRACKING
                | SL_PREF_USE_MANUAL_HOOKING
                | SL_PREF_USE_FRAME_BASED_RESOURCE_TAGGING,
            features_to_load: features.as_ptr(),
            num_features_to_load: features.len() as u32,
            engine: SL_ENGINE_CUSTOM,
            engine_version: ENGINE_VERSION.as_ptr(),
            project_id: PROJECT_ID.as_ptr(),
            render_api: SL_RENDER_API_D3D12,
            ..SlPreferences::default()
        };

        rt._plugin_dir_wide = plugin_dir_wide;
        rt._plugin_dir_ptrs = plugin_dir_ptrs;

        let init_rc = unsafe { (syms.sl_init)(&prefs, SL_SDK_VERSION_2_14_16) };
        if init_rc != 0 {
            status.last_error = Some(format!(
                "slInit returned {} ({init_rc})",
                sl_result_name(init_rc)
            ));
            let _ = unsafe { FreeLibrary(module) };
            status.interposer_loaded = false;
            rt.module = core::ptr::null_mut();
            rt.symbols = None;
            rt.status = status;
            return;
        }
        status.initialized = true;

        if let Some(d3d_ptr) = extract_dx12_device_ptr(device) {
            let bind_rc = unsafe { (syms.sl_set_d3d_device)(d3d_ptr) };
            if bind_rc == 0 {
                status.d3d12_device_bound = true;
                rt.bound_device = d3d_ptr as usize;
            } else {
                status.last_error = Some(format!(
                    "slSetD3DDevice returned {} ({bind_rc})",
                    sl_result_name(bind_rc)
                ));
            }
        } else {
            status.last_error = Some(
                "Active wgpu device is not DX12; cannot bind Streamline D3D12 device.".to_string(),
            );
        }

        if status.d3d12_device_bound {
            let mut luid_bytes = adapter.and_then(extract_dxgi_adapter_luid);
            let adapter_info = if let Some(ref mut luid) = luid_bytes {
                SlAdapterInfo::new(luid.as_mut_ptr(), luid.len() as u32)
            } else {
                SlAdapterInfo::default()
            };

            let (dlss_sr, dlss_sr_ver) = query_feature(
                &syms,
                SL_FEATURE_DLSS,
                "DLSS_SR",
                &adapter_info,
                &mut status.feature_diagnostics,
            );
            let (dlss_rr, dlss_rr_ver) = query_feature(
                &syms,
                SL_FEATURE_DLSS_RR,
                "DLSS_RR",
                &adapter_info,
                &mut status.feature_diagnostics,
            );
            let (dlss_fg, dlss_fg_ver) = query_feature(
                &syms,
                SL_FEATURE_DLSS_G,
                "DLSS_G",
                &adapter_info,
                &mut status.feature_diagnostics,
            );
            let (reflex, reflex_ver) = query_feature(
                &syms,
                SL_FEATURE_REFLEX,
                "Reflex",
                &adapter_info,
                &mut status.feature_diagnostics,
            );
            let (pcl, _pcl_ver) = query_feature(
                &syms,
                SL_FEATURE_PCL,
                "PCL",
                &adapter_info,
                &mut status.feature_diagnostics,
            );

            status.dlss_sr_supported = dlss_sr;
            status.dlss_sr_version = dlss_sr_ver;
            status.dlss_rr_supported = dlss_rr;
            status.dlss_rr_version = dlss_rr_ver;
            status.dlss_fg_supported = dlss_fg;
            status.dlss_fg_version = dlss_fg_ver;
            status.reflex_supported = reflex;
            status.reflex_version = reflex_ver;
            status.pcl_supported = pcl;

            if pcl
                && let Some(set_pcl_opts) = get_feature_fn::<
                    unsafe extern "C" fn(opts: *const SlPclOptions) -> i32,
                >(
                    &syms, SL_FEATURE_PCL, b"slPCLSetOptions\0"
                )
            {
                let pcl_opts = SlPclOptions::default();
                let _ = unsafe { set_pcl_opts(&pcl_opts) };
            }
        }

        rt.module = module;
        rt.symbols = Some(syms);
        rt.status = status;
    }

    pub struct StreamlineBridge {
        status: StreamlineBridgeStatus,
        holds_ref: bool,
    }

    // SAFETY: All calls into Streamline are serialized through `SL_RUNTIME`'s `Mutex`.
    unsafe impl Send for StreamlineBridge {}

    impl StreamlineBridge {
        pub fn try_init(device: &wgpu::Device, probe: &NvidiaProbeReport) -> Self {
            Self::try_init_with_adapter(None, device, probe)
        }

        pub fn try_init_with_adapter(
            adapter: Option<&wgpu::Adapter>,
            device: &wgpu::Device,
            probe: &NvidiaProbeReport,
        ) -> Self {
            let mut rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.initialized {
                init_global_runtime(&mut rt, adapter, device, probe);
            } else if rt.bound_device == 0
                && let Some(syms) = rt.symbols
                && let Some(d3d_ptr) = extract_dx12_device_ptr(device)
            {
                let bind_rc = unsafe { (syms.sl_set_d3d_device)(d3d_ptr) };
                if bind_rc == 0 {
                    rt.bound_device = d3d_ptr as usize;
                    rt.status.d3d12_device_bound = true;
                }
            }
            let holds_ref = rt.status.initialized;
            if holds_ref {
                rt.ref_count += 1;
            }
            Self {
                status: rt.status.clone(),
                holds_ref,
            }
        }

        pub fn status(&self) -> &StreamlineBridgeStatus {
            &self.status
        }

        pub fn frame_token(&self, frame_index: u32) -> Option<*mut c_void> {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.initialized {
                return None;
            }
            let syms = rt.symbols?;
            let mut token: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { (syms.sl_get_new_frame_token)(&mut token, &frame_index) };
            (rc == 0 && !token.is_null()).then_some(token)
        }

        pub fn query_dlss_optimal_settings(
            &self,
            mode: u32,
            out_w: u32,
            out_h: u32,
        ) -> Option<(u32, u32)> {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.dlss_sr_supported {
                return None;
            }
            let syms = rt.symbols?;
            let get_opt = get_feature_fn::<
                unsafe extern "C" fn(
                    opts: *const SlDlssOptions,
                    settings: *mut SlDlssOptimalSettings,
                ) -> i32,
            >(&syms, SL_FEATURE_DLSS, b"slDLSSGetOptimalSettings\0")?;
            let opts = SlDlssOptions {
                mode,
                output_width: out_w,
                output_height: out_h,
                ..SlDlssOptions::default()
            };
            let mut settings = SlDlssOptimalSettings::default();
            let rc = unsafe { get_opt(&opts, &mut settings) };
            (rc == 0 && settings.optimal_render_width > 0 && settings.optimal_render_height > 0)
                .then_some((
                    settings.optimal_render_width,
                    settings.optimal_render_height,
                ))
        }

        pub fn query_dlssd_optimal_settings(
            &self,
            mode: u32,
            out_w: u32,
            out_h: u32,
        ) -> Option<(u32, u32)> {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.dlss_rr_supported {
                return None;
            }
            let syms = rt.symbols?;
            let get_opt = get_feature_fn::<
                unsafe extern "C" fn(
                    opts: *const SlDlssdOptions,
                    settings: *mut SlDlssdOptimalSettings,
                ) -> i32,
            >(&syms, SL_FEATURE_DLSS_RR, b"slDLSSDGetOptimalSettings\0")?;
            let opts = SlDlssdOptions {
                mode,
                output_width: out_w,
                output_height: out_h,
                ..SlDlssdOptions::default()
            };
            let mut settings = SlDlssdOptimalSettings::default();
            let rc = unsafe { get_opt(&opts, &mut settings) };
            (rc == 0 && settings.optimal_render_width > 0 && settings.optimal_render_height > 0)
                .then_some((
                    settings.optimal_render_width,
                    settings.optimal_render_height,
                ))
        }

        pub fn configure_dlss(&self, opts: &SlDlssOptions) -> bool {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.dlss_sr_supported {
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let Some(set_opts) = get_feature_fn::<
                unsafe extern "C" fn(
                    viewport: *const SlViewportHandle,
                    opts: *const SlDlssOptions,
                ) -> i32,
            >(&syms, SL_FEATURE_DLSS, b"slDLSSSetOptions\0") else {
                return false;
            };
            let vp = SlViewportHandle::new(0);
            unsafe { set_opts(&vp, opts) == 0 }
        }

        pub fn configure_dlss_rr(&self, opts: &SlDlssdOptions) -> bool {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.dlss_rr_supported {
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let Some(set_opts) = get_feature_fn::<
                unsafe extern "C" fn(
                    viewport: *const SlViewportHandle,
                    opts: *const SlDlssdOptions,
                ) -> i32,
            >(&syms, SL_FEATURE_DLSS_RR, b"slDLSSDSetOptions\0") else {
                return false;
            };
            let vp = SlViewportHandle::new(0);
            unsafe { set_opts(&vp, opts) == 0 }
        }

        pub fn configure_reflex(&self, opts: &SlReflexOptions) -> bool {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.reflex_supported {
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let Some(set_opts) = get_feature_fn::<
                unsafe extern "C" fn(opts: *const SlReflexOptions) -> i32,
            >(&syms, SL_FEATURE_REFLEX, b"slReflexSetOptions\0") else {
                return false;
            };
            unsafe { set_opts(opts) == 0 }
        }

        pub fn reflex_sleep(&self, frame_id: u64) -> bool {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.reflex_supported {
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let mut token: *mut c_void = core::ptr::null_mut();
            let fidx = frame_id as u32;
            if unsafe { (syms.sl_get_new_frame_token)(&mut token, &fidx) } != 0 || token.is_null() {
                return false;
            }
            let Some(sleep_fn) = get_feature_fn::<
                unsafe extern "C" fn(frame_token: *const c_void) -> i32,
            >(&syms, SL_FEATURE_REFLEX, b"slReflexSleep\0") else {
                return false;
            };
            unsafe { sleep_fn(token) == 0 }
        }

        /// Records a frame latency marker via Streamline's `kFeaturePCL` (`slPCLSetMarker`).
        pub fn set_reflex_marker(&self, marker: u32, frame_id: u64) -> bool {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.pcl_supported {
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let mut token: *mut c_void = core::ptr::null_mut();
            let fidx = frame_id as u32;
            if unsafe { (syms.sl_get_new_frame_token)(&mut token, &fidx) } != 0 || token.is_null() {
                return false;
            }
            let Some(marker_fn) = get_feature_fn::<
                unsafe extern "C" fn(marker: u32, frame_token: *const c_void) -> i32,
            >(&syms, SL_FEATURE_PCL, b"slPCLSetMarker\0") else {
                return false;
            };
            unsafe { marker_fn(marker, token) == 0 }
        }

        pub fn configure_dlssg(&self, opts: &SlDlssgOptions) -> bool {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.dlss_fg_supported {
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let Some(set_opts) = get_feature_fn::<
                unsafe extern "C" fn(
                    viewport: *const SlViewportHandle,
                    opts: *const SlDlssgOptions,
                ) -> i32,
            >(&syms, SL_FEATURE_DLSS_G, b"slDLSSGSetOptions\0") else {
                return false;
            };
            let vp = SlViewportHandle::new(0);
            unsafe { set_opts(&vp, opts) == 0 }
        }

        pub fn queue_handle_present(
            &self,
            queue: &wgpu::Queue,
            surface: &wgpu::Surface<'_>,
        ) -> bool {
            self.status.d3d12_device_bound
                && extract_dx12_queue_ptr(queue).is_some()
                && extract_dx12_swapchain_ptr(surface).is_some()
        }

        pub fn texture_handle_ok(&self, texture: &wgpu::Texture) -> bool {
            self.status.d3d12_device_bound && extract_dx12_texture_ptr(texture).is_some()
        }

        pub fn shutdown(&mut self) {
            if !self.holds_ref {
                return;
            }
            self.holds_ref = false;
            self.status.initialized = false;
            self.status.d3d12_device_bound = false;
            self.status.dlss_sr_supported = false;
            self.status.dlss_rr_supported = false;
            self.status.dlss_fg_supported = false;
            self.status.reflex_supported = false;
            self.status.pcl_supported = false;

            let mut rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if rt.ref_count > 0 {
                rt.ref_count -= 1;
            }
            if rt.ref_count == 0 {
                if let Some(syms) = rt.symbols
                    && rt.status.initialized
                {
                    let _ = unsafe { (syms.sl_shutdown)() };
                }
                rt.symbols = None;
                rt.bound_device = 0;
                rt.status.initialized = false;
                rt.status.d3d12_device_bound = false;
                rt.status.dlss_sr_supported = false;
                rt.status.dlss_rr_supported = false;
                rt.status.dlss_fg_supported = false;
                rt.status.reflex_supported = false;
                rt.status.pcl_supported = false;
                if !rt.module.is_null() {
                    let _ = unsafe { FreeLibrary(rt.module) };
                    rt.module = core::ptr::null_mut();
                    rt.status.interposer_loaded = false;
                }
            }
        }
    }

    impl Drop for StreamlineBridge {
        fn drop(&mut self) {
            self.shutdown();
        }
    }
}

#[cfg(not(all(target_os = "windows", feature = "nvidia-streamline")))]
mod imp {
    use super::*;

    /// Zero-cost stub Streamline bridge when `--features nvidia-streamline` is disabled
    /// or on non-Windows targets.
    pub struct StreamlineBridge {
        status: StreamlineBridgeStatus,
    }

    impl StreamlineBridge {
        pub fn try_init(_device: &wgpu::Device, _probe: &NvidiaProbeReport) -> Self {
            Self::try_init_with_adapter(None, _device, _probe)
        }

        pub fn try_init_with_adapter(
            _adapter: Option<&wgpu::Adapter>,
            _device: &wgpu::Device,
            _probe: &NvidiaProbeReport,
        ) -> Self {
            Self {
                status: StreamlineBridgeStatus {
                    bridge_compiled: false,
                    last_error: Some(
                        "Built without --features nvidia-streamline (stub bridge active)."
                            .to_string(),
                    ),
                    ..StreamlineBridgeStatus::default()
                },
            }
        }

        pub fn status(&self) -> &StreamlineBridgeStatus {
            &self.status
        }

        pub fn frame_token(&self, _frame_index: u32) -> Option<*mut c_void> {
            None
        }

        pub fn query_dlss_optimal_settings(
            &self,
            _mode: u32,
            _out_w: u32,
            _out_h: u32,
        ) -> Option<(u32, u32)> {
            None
        }

        pub fn query_dlssd_optimal_settings(
            &self,
            _mode: u32,
            _out_w: u32,
            _out_h: u32,
        ) -> Option<(u32, u32)> {
            None
        }

        pub fn configure_dlss(&self, _opts: &SlDlssOptions) -> bool {
            false
        }

        pub fn configure_dlss_rr(&self, _opts: &SlDlssdOptions) -> bool {
            false
        }

        pub fn configure_reflex(&self, _opts: &SlReflexOptions) -> bool {
            false
        }

        pub fn reflex_sleep(&self, _frame_id: u64) -> bool {
            false
        }

        pub fn set_reflex_marker(&self, _marker: u32, _frame_id: u64) -> bool {
            false
        }

        pub fn configure_dlssg(&self, _opts: &SlDlssgOptions) -> bool {
            false
        }

        pub fn queue_handle_present(
            &self,
            _queue: &wgpu::Queue,
            _surface: &wgpu::Surface<'_>,
        ) -> bool {
            false
        }

        pub fn texture_handle_ok(&self, _texture: &wgpu::Texture) -> bool {
            false
        }

        pub fn shutdown(&mut self) {}
    }
}

pub use imp::StreamlineBridge;
