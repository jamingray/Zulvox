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

/// Streamline `sl::DLSSGState` (`kStructVersion4`, 88 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssgState {
    pub base: SlBaseStructure,
    pub estimated_vram_usage_in_bytes: u64,
    pub status: u32,
    pub min_width_or_height: u32,
    pub num_frames_actually_presented: u32,
    pub num_frames_to_generate_max: u32,
    pub b_reserved_4: u8,
    pub b_is_vsync_support_available: u8,
    pub _pad0: [u8; 6],
    pub inputs_processing_completion_fence: *mut c_void,
    pub last_present_inputs_processing_completion_fence_value: u64,
    pub b_is_dynamic_mfg_supported: u8,
    pub _pad1: [u8; 7],
}

impl SlDlssgState {
    pub const GUID: SlStructType = SlStructType {
        data1: 0xcc8a_c8e1,
        data2: 0xa179,
        data3: 0x44f5,
        data4: [0x97, 0xfa, 0xe7, 0x41, 0x12, 0xf9, 0xbc, 0x61],
    };
}

impl Default for SlDlssgState {
    fn default() -> Self {
        Self {
            base: SlBaseStructure::new(Self::GUID, 4),
            estimated_vram_usage_in_bytes: 0,
            status: 0,
            min_width_or_height: 0,
            num_frames_actually_presented: 0,
            num_frames_to_generate_max: 0,
            b_reserved_4: SL_BOOL_INVALID,
            b_is_vsync_support_available: SL_BOOL_INVALID,
            _pad0: [0; 6],
            inputs_processing_completion_fence: core::ptr::null_mut(),
            last_present_inputs_processing_completion_fence_value: 0,
            b_is_dynamic_mfg_supported: SL_BOOL_FALSE,
            _pad1: [0; 7],
        }
    }
}

/// D3D12 `D3D12_RESOURCE_BARRIER` (transition variant, 32 B on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12ResourceBarrier {
    pub barrier_type: u32,
    pub flags: u32,
    pub resource: *mut c_void,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
    pub _pad: u32,
}

impl D3d12ResourceBarrier {
    pub const fn transition(resource: *mut c_void, state_before: u32, state_after: u32) -> Self {
        Self {
            barrier_type: 0, // D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
            flags: 0,        // D3D12_RESOURCE_BARRIER_FLAG_NONE
            resource,
            subresource: u32::MAX, // D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
            state_before,
            state_after,
            _pad: 0,
        }
    }
}

/// DXGI `DXGI_SWAP_CHAIN_DESC1` (48 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DxgiSwapChainDesc1 {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub stereo: i32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub buffer_usage: u32,
    pub buffer_count: u32,
    pub scaling: u32,
    pub swap_effect: u32,
    pub alpha_mode: u32,
    pub flags: u32,
}

/// Per-frame camera and projection inputs used to build [`SlConstants`] and [`SlDlssdOptions`].
#[derive(Debug, Clone, Copy)]
pub struct SlCameraFrameParams {
    pub view: glam::Mat4,
    pub proj: glam::Mat4,
    pub view_proj: glam::Mat4,
    pub prev_view_proj: glam::Mat4,
    pub camera_pos: [f32; 3],
    pub camera_up: [f32; 3],
    pub camera_right: [f32; 3],
    pub camera_fwd: [f32; 3],
    pub near: f32,
    pub far: f32,
    pub fov_rad: f32,
    pub aspect: f32,
    pub jitter_ndc: [f32; 2],
    pub render_w: u32,
    pub render_h: u32,
    pub reset: bool,
    pub orthographic: bool,
}

/// Builds a Streamline `sl::Constants` struct from engine camera state.
/// Matrices use `glam::Mat4::to_cols_array_2d()`, matching HLSL/Streamline row-vector layout.
pub fn build_sl_constants(p: &SlCameraFrameParams) -> SlConstants {
    let inv_vp = p.view_proj.inverse();
    let inv_prev_vp = p.prev_view_proj.inverse();
    let inv_proj = p.proj.inverse();
    let clip_to_prev = p.prev_view_proj * inv_vp;
    let prev_to_clip = p.view_proj * inv_prev_vp;
    let jitter_px = [
        p.jitter_ndc[0] * 0.5 * (p.render_w.max(1) as f32),
        -p.jitter_ndc[1] * 0.5 * (p.render_h.max(1) as f32),
    ];
    SlConstants {
        base: SlBaseStructure::new(SlConstants::GUID, 2),
        camera_view_to_clip: p.proj.to_cols_array_2d(),
        clip_to_camera_view: inv_proj.to_cols_array_2d(),
        clip_to_lens_clip: glam::Mat4::IDENTITY.to_cols_array_2d(),
        clip_to_prev_clip: clip_to_prev.to_cols_array_2d(),
        prev_clip_to_clip: prev_to_clip.to_cols_array_2d(),
        jitter_offset: jitter_px,
        mvec_scale: [1.0, 1.0],
        camera_pinhole_offset: [0.0, 0.0],
        camera_pos: p.camera_pos,
        camera_up: p.camera_up,
        camera_right: p.camera_right,
        camera_fwd: p.camera_fwd,
        camera_near: p.near.max(0.001),
        camera_far: p.far.max(p.near + 0.1),
        camera_fov: p.fov_rad.clamp(0.01, core::f32::consts::PI - 0.01),
        camera_aspect_ratio: p.aspect.max(0.01),
        motion_vectors_invalid_value: 0.0,
        depth_inverted: SL_BOOL_FALSE,
        camera_motion_included: SL_BOOL_TRUE,
        motion_vectors_3d: SL_BOOL_FALSE,
        reset: if p.reset { SL_BOOL_TRUE } else { SL_BOOL_FALSE },
        orthographic_projection: if p.orthographic {
            SL_BOOL_TRUE
        } else {
            SL_BOOL_FALSE
        },
        motion_vectors_dilated: SL_BOOL_FALSE,
        motion_vectors_jittered: SL_BOOL_FALSE,
        _pad0: 0,
        min_relative_linear_depth_object_separation: 40.0,
    }
}

/// Inputs required to evaluate native NVIDIA DLSS Super Resolution (`SL_FEATURE_DLSS`).
pub struct SlDlssSrInputs<'a> {
    pub frame_id: u64,
    pub mode: u32,
    pub render_w: u32,
    pub render_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub sharpness: f32,
    pub color_in: &'a wgpu::Texture,
    pub color_in_state: u32,
    pub color_out: &'a wgpu::Texture,
    pub color_out_state_before: u32,
    pub color_out_state_after: u32,
    pub depth: &'a wgpu::Texture,
    pub depth_state: u32,
    pub mvec: &'a wgpu::Texture,
    pub mvec_state: u32,
    pub cam: SlCameraFrameParams,
}

/// Inputs required to evaluate native NVIDIA DLSS Ray Reconstruction (`SL_FEATURE_DLSS_RR`).
pub struct SlDlssRrInputs<'a> {
    pub frame_id: u64,
    pub mode: u32,
    pub render_w: u32,
    pub render_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub sharpness: f32,
    pub color_in: &'a wgpu::Texture,
    pub color_out: &'a wgpu::Texture,
    pub color_out_state_before: u32,
    pub color_out_state_after: u32,
    pub diff_albedo: &'a wgpu::Texture,
    pub spec_albedo: &'a wgpu::Texture,
    pub normal_roughness: &'a wgpu::Texture,
    pub linear_depth: &'a wgpu::Texture,
    pub spec_hit_distance: &'a wgpu::Texture,
    pub mvec: &'a wgpu::Texture,
    pub cam: SlCameraFrameParams,
}

const _: () = assert!(std::mem::size_of::<SlStructType>() == 16);
const _: () = assert!(std::mem::size_of::<SlVersion>() == 12);
const _: () = assert!(std::mem::align_of::<SlVersion>() == 4);
const _: () = assert!(std::mem::size_of::<DxgiSwapChainDesc1>() == 48);
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<D3d12ResourceBarrier>() == 32);
    assert!(std::mem::offset_of!(D3d12ResourceBarrier, resource) == 8);
    assert!(std::mem::offset_of!(D3d12ResourceBarrier, state_after) == 24);
    assert!(std::mem::size_of::<SlDlssgState>() == 88);
    assert!(std::mem::offset_of!(SlDlssgState, status) == 40);
    assert!(std::mem::offset_of!(SlDlssgState, inputs_processing_completion_fence) == 64);
    assert!(std::mem::offset_of!(SlDlssgState, b_is_dynamic_mfg_supported) == 80);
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
pub const SL_FEATURE_COMMON: u32 = u32::MAX;
pub const SL_FEATURE_DLSS: u32 = 0;
pub const SL_FEATURE_REFLEX: u32 = 3;
pub const SL_FEATURE_PCL: u32 = 4;
pub const SL_FEATURE_DLSS_G: u32 = 1000;
pub const SL_FEATURE_DLSS_RR: u32 = 1001;

// Streamline `sl::BufferType` constants (`sl_core_types.h`).
pub const SL_BUFFER_TYPE_DEPTH: u32 = 0;
pub const SL_BUFFER_TYPE_MOTION_VECTORS: u32 = 1;
pub const SL_BUFFER_TYPE_HUDLESS_COLOR: u32 = 2;
pub const SL_BUFFER_TYPE_SCALING_INPUT_COLOR: u32 = 3;
pub const SL_BUFFER_TYPE_SCALING_OUTPUT_COLOR: u32 = 4;
pub const SL_BUFFER_TYPE_ALBEDO: u32 = 7;
pub const SL_BUFFER_TYPE_SPECULAR_ALBEDO: u32 = 8;
pub const SL_BUFFER_TYPE_NORMAL_ROUGHNESS: u32 = 14;
pub const SL_BUFFER_TYPE_UI_COLOR_AND_ALPHA: u32 = 23;
pub const SL_BUFFER_TYPE_SPECULAR_HIT_DISTANCE: u32 = 42;
pub const SL_BUFFER_TYPE_LINEAR_DEPTH: u32 = 49;

// Streamline `sl::ResourceLifecycle` constants.
pub const SL_TAG_LIFE_ONLY_VALID_NOW: u32 = 0;
pub const SL_TAG_LIFE_VALID_UNTIL_PRESENT: u32 = 1;
pub const SL_TAG_LIFE_VALID_UNTIL_EVALUATE: u32 = 2;

// Streamline `sl::DLSSGFlags`.
pub const SL_DLSSG_FLAG_RETAIN_RESOURCES_WHEN_OFF: u32 = 1 << 3;

// Common `D3D12_RESOURCE_STATES` values.
pub const D3D12_STATE_COMMON: u32 = 0;
pub const D3D12_STATE_RENDER_TARGET: u32 = 0x4;
pub const D3D12_STATE_UAV: u32 = 0x8;
pub const D3D12_STATE_NON_PIXEL_SRV: u32 = 0x40;
pub const D3D12_STATE_SRV_ALL: u32 = 0xC0;
pub const D3D12_STATE_COPY_DEST: u32 = 0x400;
pub const D3D12_STATE_COPY_SOURCE: u32 = 0x800;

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
    pub dlss_sr_active: bool,
    pub dlss_rr_active: bool,
    pub dlss_fg_proxy_active: bool,
    pub dlss_fg_status: u32,
    pub dlss_sr_version: Option<String>,
    pub dlss_rr_version: Option<String>,
    pub dlss_fg_version: Option<String>,
    pub reflex_version: Option<String>,
    pub feature_diagnostics: Vec<String>,
    pub dll_path: Option<String>,
    pub last_error: Option<String>,
}

/// Temporarily silences both Win32 `STD_OUTPUT_HANDLE` and UCRT fd `1` (`stdout`) to `NUL`,
/// suppressing `sl.interposer.dll`'s hardcoded `printf` signature-verification banner so piped
/// `--json` output stays strictly clean.
#[cfg(target_os = "windows")]
pub(crate) mod stdout_guard {
    use core::ffi::c_void;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_WRITE: u32 = 2;
    const OPEN_EXISTING: u32 = 3;
    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
    const O_WRONLY: i32 = 1;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleA(lp_module_name: *const u8) -> *mut c_void;
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn SetStdHandle(n_std_handle: u32, h_handle: *mut c_void) -> i32;
        fn CreateFileA(
            lp_file_name: *const u8,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    type FnDup = unsafe extern "C" fn(i32) -> i32;
    type FnDup2 = unsafe extern "C" fn(i32, i32) -> i32;
    type FnOpen = unsafe extern "C" fn(*const u8, i32, i32) -> i32;
    type FnClose = unsafe extern "C" fn(i32) -> i32;
    type FnFflush = unsafe extern "C" fn(*mut c_void) -> i32;

    #[derive(Clone, Copy)]
    struct CrtFns {
        dup: FnDup,
        dup2: FnDup2,
        open: FnOpen,
        close: FnClose,
        fflush: FnFflush,
    }

    unsafe fn sym<T: Copy>(m: *mut c_void, name: &[u8]) -> Option<T> {
        let p = unsafe { GetProcAddress(m, name.as_ptr()) };
        (!p.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }

    fn resolve_crt() -> Option<CrtFns> {
        unsafe {
            let mut m = GetModuleHandleA(c"ucrtbase.dll".as_ptr().cast());
            if m.is_null() {
                m = LoadLibraryA(c"ucrtbase.dll".as_ptr().cast());
            }
            if m.is_null() {
                return None;
            }
            Some(CrtFns {
                dup: sym(m, b"_dup\0")?,
                dup2: sym(m, b"_dup2\0")?,
                open: sym(m, b"_open\0")?,
                close: sym(m, b"_close\0")?,
                fflush: sym(m, b"fflush\0")?,
            })
        }
    }

    static SILENCER_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    pub struct StdoutSilencer {
        _guard: MutexGuard<'static, ()>,
        crt: Option<CrtFns>,
        orig_fd: i32,
        nul_fd: i32,
        orig_std_handle: *mut c_void,
        nul_handle: *mut c_void,
    }

    impl StdoutSilencer {
        pub fn enter() -> Self {
            let _guard = SILENCER_LOCK
                .get_or_init(|| Mutex::new(()))
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let crt = resolve_crt();
            let mut orig_fd = -1;
            let mut nul_fd = -1;
            let mut orig_std_handle = core::ptr::null_mut();
            let mut nul_handle = INVALID_HANDLE_VALUE;
            unsafe {
                if let Some(c) = crt {
                    let _ = (c.fflush)(core::ptr::null_mut());
                    let saved = (c.dup)(1);
                    let opened = (c.open)(c"NUL".as_ptr().cast(), O_WRONLY, 0);
                    if saved >= 0 && opened >= 0 {
                        if (c.dup2)(opened, 1) == 0 {
                            orig_fd = saved;
                            nul_fd = opened;
                        } else {
                            let _ = (c.close)(saved);
                            let _ = (c.close)(opened);
                        }
                    } else {
                        if saved >= 0 {
                            let _ = (c.close)(saved);
                        }
                        if opened >= 0 {
                            let _ = (c.close)(opened);
                        }
                    }
                }
                // Only redirect Win32 STD_OUTPUT_HANDLE directly if UCRT dup2 did not run;
                // UCRT `_dup2(fd, 1)` already updates STD_OUTPUT_HANDLE and closes the previous
                // fd 1 handle, so saving/restoring STD_OUTPUT_HANDLE around `_dup2` clobbers it.
                if orig_fd < 0 {
                    let prev = GetStdHandle(STD_OUTPUT_HANDLE);
                    let nh = CreateFileA(
                        c"NUL".as_ptr().cast(),
                        GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        core::ptr::null_mut(),
                        OPEN_EXISTING,
                        0,
                        core::ptr::null_mut(),
                    );
                    if nh != INVALID_HANDLE_VALUE && !nh.is_null() {
                        if SetStdHandle(STD_OUTPUT_HANDLE, nh) != 0 {
                            orig_std_handle = prev;
                            nul_handle = nh;
                        } else {
                            let _ = CloseHandle(nh);
                        }
                    }
                }
            }
            Self {
                _guard,
                crt,
                orig_fd,
                nul_fd,
                orig_std_handle,
                nul_handle,
            }
        }
    }

    impl Drop for StdoutSilencer {
        fn drop(&mut self) {
            unsafe {
                // Flush CRT stdout while fd 1 is still routed to NUL so buffered DLL text never leaks.
                if let Some(c) = self.crt {
                    let _ = (c.fflush)(core::ptr::null_mut());
                    if self.orig_fd >= 0 {
                        let _ = (c.dup2)(self.orig_fd, 1);
                        let _ = (c.close)(self.orig_fd);
                    }
                    if self.nul_fd >= 0 {
                        let _ = (c.close)(self.nul_fd);
                    }
                }
                if self.nul_handle != INVALID_HANDLE_VALUE && !self.nul_handle.is_null() {
                    let _ = SetStdHandle(STD_OUTPUT_HANDLE, self.orig_std_handle);
                    let _ = CloseHandle(self.nul_handle);
                }
            }
        }
    }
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
        fn CreateEventW(
            lp_event_attributes: *mut c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    const INFINITE: u32 = 0xFFFF_FFFF;
    const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
    const DXGI_FORMAT_R32_FLOAT: u32 = 41;
    const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
    const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
    const DXGI_ALPHA_MODE_IGNORE: u32 = 3;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_COMMAND_ALLOCATOR: Guid = Guid {
        data1: 0x6102_dee4,
        data2: 0xaf59,
        data3: 0x4b09,
        data4: [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    };
    const IID_FENCE: Guid = Guid {
        data1: 0x0a75_3dcf,
        data2: 0xc4d8,
        data3: 0x4b91,
        data4: [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    };
    const IID_GRAPHICS_CMD_LIST: Guid = Guid {
        data1: 0x5b16_0d0f,
        data2: 0xac1b,
        data3: 0x4185,
        data4: [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    };
    const IID_RESOURCE: Guid = Guid {
        data1: 0x6964_42be,
        data2: 0xa72e,
        data3: 0x4059,
        data4: [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    };
    const IID_SWAPCHAIN3: Guid = Guid {
        data1: 0x94d9_9bdb,
        data2: 0xf1f8,
        data3: 0x4ab0,
        data4: [0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1],
    };

    #[inline]
    unsafe fn com_vtable(ptr: *mut c_void) -> *const *mut c_void {
        unsafe { *(ptr as *const *const *mut c_void) }
    }

    unsafe fn com_add_ref(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute_copy(&*com_vtable(ptr).add(1));
            let _ = f(ptr);
        }
    }

    unsafe fn com_release(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute_copy(&*com_vtable(ptr).add(2));
            let _ = f(ptr);
        }
    }

    unsafe fn com_query_interface(ptr: *mut c_void, iid: &Guid) -> Option<*mut c_void> {
        if ptr.is_null() {
            return None;
        }
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
                std::mem::transmute_copy(&*com_vtable(ptr));
            let mut out = core::ptr::null_mut();
            let hr = f(ptr, iid, &mut out);
            (hr >= 0 && !out.is_null()).then_some(out)
        }
    }

    unsafe fn dx12_create_command_allocator(dev: *mut c_void) -> Option<*mut c_void> {
        unsafe {
            let f: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute_copy(&*com_vtable(dev).add(9));
            let mut out = core::ptr::null_mut();
            let hr = f(dev, 0, &IID_COMMAND_ALLOCATOR, &mut out); // D3D12_COMMAND_LIST_TYPE_DIRECT = 0
            (hr >= 0 && !out.is_null()).then_some(out)
        }
    }

    unsafe fn dx12_create_command_list(
        dev: *mut c_void,
        alloc: *mut c_void,
    ) -> Option<*mut c_void> {
        unsafe {
            let f: unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *mut c_void,
                *mut c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute_copy(&*com_vtable(dev).add(12));
            let mut out = core::ptr::null_mut();
            let hr = f(
                dev,
                0,
                0,
                alloc,
                core::ptr::null_mut(),
                &IID_GRAPHICS_CMD_LIST,
                &mut out,
            );
            (hr >= 0 && !out.is_null()).then_some(out)
        }
    }

    unsafe fn dx12_create_fence(dev: *mut c_void) -> Option<*mut c_void> {
        unsafe {
            let f: unsafe extern "system" fn(
                *mut c_void,
                u64,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute_copy(&*com_vtable(dev).add(36));
            let mut out = core::ptr::null_mut();
            let hr = f(dev, 0, 0, &IID_FENCE, &mut out);
            (hr >= 0 && !out.is_null()).then_some(out)
        }
    }

    unsafe fn dx12_alloc_reset(alloc: *mut c_void) -> i32 {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void) -> i32 =
                std::mem::transmute_copy(&*com_vtable(alloc).add(8));
            f(alloc)
        }
    }

    unsafe fn dx12_cmd_close(cmd: *mut c_void) -> i32 {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void) -> i32 =
                std::mem::transmute_copy(&*com_vtable(cmd).add(9));
            f(cmd)
        }
    }

    unsafe fn dx12_cmd_reset(cmd: *mut c_void, alloc: *mut c_void) -> i32 {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> i32 =
                std::mem::transmute_copy(&*com_vtable(cmd).add(10));
            f(cmd, alloc, core::ptr::null_mut())
        }
    }

    unsafe fn dx12_cmd_copy_resource(cmd: *mut c_void, dst: *mut c_void, src: *mut c_void) {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute_copy(&*com_vtable(cmd).add(17));
            f(cmd, dst, src);
        }
    }

    unsafe fn dx12_cmd_barriers(cmd: *mut c_void, barriers: &[D3d12ResourceBarrier]) {
        if barriers.is_empty() {
            return;
        }
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, u32, *const D3d12ResourceBarrier) =
                std::mem::transmute_copy(&*com_vtable(cmd).add(26));
            f(cmd, barriers.len() as u32, barriers.as_ptr());
        }
    }

    unsafe fn dx12_queue_execute(queue: *mut c_void, cmd: *mut c_void) {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) =
                std::mem::transmute_copy(&*com_vtable(queue).add(10));
            let lists = [cmd];
            f(queue, 1, lists.as_ptr());
        }
    }

    unsafe fn dx12_queue_signal(queue: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 =
                std::mem::transmute_copy(&*com_vtable(queue).add(14));
            f(queue, fence, value)
        }
    }

    unsafe fn dx12_fence_completed(fence: *mut c_void) -> u64 {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void) -> u64 =
                std::mem::transmute_copy(&*com_vtable(fence).add(8));
            f(fence)
        }
    }

    unsafe fn dx12_fence_set_event(fence: *mut c_void, value: u64, event: *mut c_void) -> i32 {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> i32 =
                std::mem::transmute_copy(&*com_vtable(fence).add(9));
            f(fence, value, event)
        }
    }

    /// Isolated 3-slot D3D12 command list ring executed on `wgpu`'s raw queue after `queue.submit`.
    struct SlDx12Executor {
        allocs: [*mut c_void; 3],
        fence_vals: [u64; 3],
        cmd_list: *mut c_void,
        fence: *mut c_void,
        event: *mut c_void,
        slot: usize,
        next_fence_val: u64,
        queue_ptr: *mut c_void,
    }

    unsafe impl Send for SlDx12Executor {}

    impl SlDx12Executor {
        fn new(dev: *mut c_void, queue: *mut c_void) -> Option<Self> {
            unsafe {
                let mut allocs = [core::ptr::null_mut(); 3];
                for a in &mut allocs {
                    let Some(p) = dx12_create_command_allocator(dev) else {
                        for prev in allocs {
                            com_release(prev);
                        }
                        return None;
                    };
                    *a = p;
                }
                let Some(cmd_list) = dx12_create_command_list(dev, allocs[0]) else {
                    for a in allocs {
                        com_release(a);
                    }
                    return None;
                };
                let _ = dx12_cmd_close(cmd_list);
                let Some(fence) = dx12_create_fence(dev) else {
                    com_release(cmd_list);
                    for a in allocs {
                        com_release(a);
                    }
                    return None;
                };
                let event = CreateEventW(core::ptr::null_mut(), 0, 0, core::ptr::null());
                if event.is_null() {
                    com_release(fence);
                    com_release(cmd_list);
                    for a in allocs {
                        com_release(a);
                    }
                    return None;
                }
                com_add_ref(queue);
                Some(Self {
                    allocs,
                    fence_vals: [0; 3],
                    cmd_list,
                    fence,
                    event,
                    slot: 0,
                    next_fence_val: 1,
                    queue_ptr: queue,
                })
            }
        }

        fn wait_for_val(&self, val: u64) {
            if val == 0 {
                return;
            }
            unsafe {
                if dx12_fence_completed(self.fence) < val
                    && dx12_fence_set_event(self.fence, val, self.event) >= 0
                {
                    let _ = WaitForSingleObject(self.event, INFINITE);
                }
            }
        }

        fn record_and_submit<F>(&mut self, queue_ptr: *mut c_void, f: F) -> bool
        where
            F: FnOnce(*mut c_void) -> bool,
        {
            let idx = self.slot;
            self.wait_for_val(self.fence_vals[idx]);
            unsafe {
                let alloc = self.allocs[idx];
                if dx12_alloc_reset(alloc) < 0 || dx12_cmd_reset(self.cmd_list, alloc) < 0 {
                    return false;
                }
                let ok = f(self.cmd_list);
                if dx12_cmd_close(self.cmd_list) < 0 {
                    return false;
                }
                if ok {
                    dx12_queue_execute(queue_ptr, self.cmd_list);
                    let fv = self.next_fence_val;
                    self.next_fence_val += 1;
                    let _ = dx12_queue_signal(queue_ptr, self.fence, fv);
                    self.fence_vals[idx] = fv;
                    self.slot = (idx + 1) % 3;
                }
                ok
            }
        }

        fn flush_all(&self) {
            let max_v = self.fence_vals.into_iter().max().unwrap_or(0);
            self.wait_for_val(max_v);
        }
    }

    impl Drop for SlDx12Executor {
        fn drop(&mut self) {
            self.flush_all();
            unsafe {
                if !self.event.is_null() {
                    let _ = CloseHandle(self.event);
                }
                com_release(self.fence);
                com_release(self.cmd_list);
                for a in self.allocs {
                    com_release(a);
                }
                com_release(self.queue_ptr);
            }
        }
    }

    type FnSlUpgradeInterface = unsafe extern "C" fn(base_interface: *mut *mut c_void) -> i32;
    type FnSlFreeResources =
        unsafe extern "C" fn(feature: u32, viewport: *const SlViewportHandle) -> i32;
    type FnSlCommonHookPresent = unsafe extern "C" fn(
        swap_chain: *mut c_void,
        sync_interval: u32,
        flags: u32,
        skip: *mut bool,
    ) -> i32;
    type FnSlCommonHookAfterPresent = unsafe extern "C" fn(flags: u32) -> i32;
    type FnSlCommonHookResizePre = unsafe extern "C" fn(
        swap_chain: *mut c_void,
        buffer_count: u32,
        width: u32,
        height: u32,
        new_format: u32,
        swap_chain_flags: u32,
        skip: *mut bool,
    ) -> i32;

    static COMMON_PRESENT_HOOK_COUNT: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);
    static PRESENT_COMMON_MISSING_WARNINGS: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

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
        sl_set_constants: FnSlSetConstants,
        sl_set_tag: FnSlSetTag,
        sl_set_tag_for_frame: Option<FnSlSetTagForFrame>,
        sl_evaluate_feature: FnSlEvaluateFeature,
        sl_free_resources: Option<FnSlFreeResources>,
        sl_upgrade_interface: Option<FnSlUpgradeInterface>,
        sl_get_feature_function: FnSlGetFeatureFunction,
    }

    struct SlGlobalRuntime {
        module: *mut c_void,
        symbols: Option<SlSymbols>,
        status: StreamlineBridgeStatus,
        bound_device: usize,
        ref_count: usize,
        executor: Option<SlDx12Executor>,
        last_dlss_sr_ok: bool,
        last_dlss_rr_ok: bool,
        last_dlss_err: Option<String>,
        common_hook_present: Option<FnSlCommonHookPresent>,
        common_hook_after_present: Option<FnSlCommonHookAfterPresent>,
        common_hook_resize_pre: Option<FnSlCommonHookResizePre>,
        common_hooks_resolved: bool,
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
                executor: None,
                last_dlss_sr_ok: false,
                last_dlss_rr_ok: false,
                last_dlss_err: None,
                common_hook_present: None,
                common_hook_after_present: None,
                common_hook_resize_pre: None,
                common_hooks_resolved: false,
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
            2 => {
                if text.contains("presentCommon() was not observed") {
                    PRESENT_COMMON_MISSING_WARNINGS
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                tracing::warn!(target: "zulvox_render::streamline", "{text}");
            }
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

    pub fn extract_dxgi_factory4_ptr(instance: &wgpu::Instance) -> Option<*mut c_void> {
        unsafe {
            let guard = instance.as_hal::<wgpu::hal::api::Dx12>()?;
            let raw_f = guard.raw_factory4();
            assert_eq!(
                std::mem::size_of_val(raw_f),
                std::mem::size_of::<*mut c_void>()
            );
            let ptr = std::ptr::read(raw_f as *const _ as *const *mut c_void);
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

    fn resolve_common_hooks(rt: &mut SlGlobalRuntime) {
        if rt.common_hooks_resolved || !rt.status.initialized || !rt.status.d3d12_device_bound {
            return;
        }
        let Some(syms) = rt.symbols else {
            return;
        };
        rt.common_hook_present =
            get_feature_fn::<FnSlCommonHookPresent>(&syms, SL_FEATURE_COMMON, b"slHookPresent\0");
        rt.common_hook_after_present = get_feature_fn::<FnSlCommonHookAfterPresent>(
            &syms,
            SL_FEATURE_COMMON,
            b"slHookAfterPresent\0",
        );
        rt.common_hook_resize_pre = get_feature_fn::<FnSlCommonHookResizePre>(
            &syms,
            SL_FEATURE_COMMON,
            b"slHookResizeSwapChainPre\0",
        );
        rt.common_hooks_resolved = true;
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

        let _silence = super::stdout_guard::StdoutSilencer::enter();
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
                    Some(sl_set_constants),
                    Some(sl_set_tag),
                    Some(sl_evaluate_feature),
                    Some(sl_get_feature_function),
                ) => SlSymbols {
                    sl_init,
                    sl_shutdown,
                    sl_set_d3d_device,
                    sl_is_feature_supported,
                    sl_get_feature_version,
                    sl_get_new_frame_token,
                    sl_set_constants,
                    sl_set_tag,
                    sl_set_tag_for_frame: resolve_fn::<FnSlSetTagForFrame>(
                        module,
                        b"slSetTagForFrame\0",
                    ),
                    sl_evaluate_feature,
                    sl_free_resources: resolve_fn::<FnSlFreeResources>(
                        module,
                        b"slFreeResources\0",
                    ),
                    sl_upgrade_interface: resolve_fn::<FnSlUpgradeInterface>(
                        module,
                        b"slUpgradeInterface\0",
                    ),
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
        const ENGINE_VERSION: &[u8] = b"1.7.1\0";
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

        pub fn live_status(&self) -> StreamlineBridgeStatus {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut st = rt.status.clone();
            st.dlss_sr_active = self.status.dlss_sr_active || rt.status.dlss_sr_active;
            st.dlss_rr_active = self.status.dlss_rr_active || rt.status.dlss_rr_active;
            st.dlss_fg_proxy_active =
                self.status.dlss_fg_proxy_active || rt.status.dlss_fg_proxy_active;
            st.dlss_fg_status = self.status.dlss_fg_status.max(rt.status.dlss_fg_status);
            st
        }

        pub fn set_dlss_sr_active(&mut self, active: bool) {
            self.status.dlss_sr_active = active;
        }

        pub fn set_dlss_rr_active(&mut self, active: bool) {
            self.status.dlss_rr_active = active;
        }

        pub fn set_dlss_fg_proxy_state(&mut self, active: bool, fg_status: u32) {
            self.status.dlss_fg_proxy_active = active;
            self.status.dlss_fg_status = fg_status;
            let mut rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            rt.status.dlss_fg_proxy_active = active;
            rt.status.dlss_fg_status = fg_status;
        }

        pub fn set_common_constants(&self, frame_id: u64, cam: &SlCameraFrameParams) -> bool {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.initialized {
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
            let consts = build_sl_constants(cam);
            let vp = SlViewportHandle::new(0);
            unsafe { (syms.sl_set_constants)(&consts, token, &vp) == 0 }
        }

        /// Evaluates native NVIDIA DLSS Super Resolution (`SL_FEATURE_DLSS`) on an isolated D3D12
        /// command list submitted immediately after `wgpu`'s pre-upscale `queue.submit`.
        pub fn evaluate_dlss_sr(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            inputs: &SlDlssSrInputs<'_>,
        ) -> bool {
            let mut rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.dlss_sr_supported || !rt.status.d3d12_device_bound {
                self.status.dlss_sr_active = false;
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let (Some(dev_ptr), Some(q_ptr)) = (
                extract_dx12_device_ptr(device),
                extract_dx12_queue_ptr(queue),
            ) else {
                return false;
            };
            if dev_ptr as usize != rt.bound_device {
                self.status.dlss_sr_active = false;
                return false;
            }
            let (Some(res_in), Some(res_out), Some(res_depth), Some(res_mvec)) = (
                extract_dx12_texture_ptr(inputs.color_in),
                extract_dx12_texture_ptr(inputs.color_out),
                extract_dx12_texture_ptr(inputs.depth),
                extract_dx12_texture_ptr(inputs.mvec),
            ) else {
                return false;
            };
            if rt.executor.is_none() {
                rt.executor = SlDx12Executor::new(dev_ptr, q_ptr);
            }
            let _silence = super::stdout_guard::StdoutSilencer::enter();
            let mut token: *mut c_void = core::ptr::null_mut();
            let fidx = inputs.frame_id as u32;
            if unsafe { (syms.sl_get_new_frame_token)(&mut token, &fidx) } != 0 || token.is_null() {
                return false;
            }
            let Some(set_opts) = get_feature_fn::<
                unsafe extern "C" fn(*const SlViewportHandle, *const SlDlssOptions) -> i32,
            >(&syms, SL_FEATURE_DLSS, b"slDLSSSetOptions\0") else {
                return false;
            };
            let vp = SlViewportHandle::new(0);
            let opts = SlDlssOptions {
                mode: inputs.mode,
                output_width: inputs.out_w,
                output_height: inputs.out_h,
                sharpness: inputs.sharpness,
                pre_exposure: 1.0,
                exposure_scale: 1.0,
                color_buffers_hdr: SL_BOOL_TRUE,
                ..SlDlssOptions::default()
            };
            if unsafe { set_opts(&vp, &opts) } != 0 {
                return false;
            }
            let consts = build_sl_constants(&inputs.cam);
            if unsafe { (syms.sl_set_constants)(&consts, token, &vp) } != 0 {
                return false;
            }

            let mut sl_in = SlResource {
                native: res_in,
                state: D3D12_STATE_SRV_ALL,
                width: inputs.render_w,
                height: inputs.render_h,
                native_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                mip_levels: 1,
                array_layers: 1,
                ..SlResource::default()
            };
            let mut sl_out = SlResource {
                native: res_out,
                state: D3D12_STATE_UAV,
                width: inputs.out_w,
                height: inputs.out_h,
                native_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                mip_levels: 1,
                array_layers: 1,
                ..SlResource::default()
            };
            let mut sl_depth = SlResource {
                native: res_depth,
                state: D3D12_STATE_SRV_ALL,
                width: inputs.render_w,
                height: inputs.render_h,
                native_format: DXGI_FORMAT_R32_FLOAT,
                mip_levels: 1,
                array_layers: 1,
                ..SlResource::default()
            };
            let mut sl_mvec = SlResource {
                native: res_mvec,
                state: D3D12_STATE_SRV_ALL,
                width: inputs.render_w,
                height: inputs.render_h,
                native_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                mip_levels: 1,
                array_layers: 1,
                ..SlResource::default()
            };
            let r_ext = [0, 0, inputs.render_w, inputs.render_h]; // sl::Extent { top, left, width, height }
            let o_ext = [0, 0, inputs.out_w, inputs.out_h];
            let tags = [
                SlResourceTag {
                    resource: &mut sl_in,
                    resource_type: SL_BUFFER_TYPE_SCALING_INPUT_COLOR,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_out,
                    resource_type: SL_BUFFER_TYPE_SCALING_OUTPUT_COLOR,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: o_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_depth,
                    resource_type: SL_BUFFER_TYPE_DEPTH,
                    lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_mvec,
                    resource_type: SL_BUFFER_TYPE_MOTION_VECTORS,
                    lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
            ];

            let mut eval_rc = -1i32;
            let Some(exec) = rt.executor.as_mut() else {
                return false;
            };
            let ok = exec.record_and_submit(q_ptr, |cmd| {
                let mut pre = Vec::with_capacity(4);
                if inputs.color_in_state != D3D12_STATE_SRV_ALL {
                    pre.push(D3d12ResourceBarrier::transition(
                        res_in,
                        inputs.color_in_state,
                        D3D12_STATE_SRV_ALL,
                    ));
                }
                if inputs.color_out_state_before != D3D12_STATE_UAV {
                    pre.push(D3d12ResourceBarrier::transition(
                        res_out,
                        inputs.color_out_state_before,
                        D3D12_STATE_UAV,
                    ));
                }
                if inputs.depth_state != D3D12_STATE_SRV_ALL {
                    pre.push(D3d12ResourceBarrier::transition(
                        res_depth,
                        inputs.depth_state,
                        D3D12_STATE_SRV_ALL,
                    ));
                }
                if inputs.mvec_state != D3D12_STATE_SRV_ALL {
                    pre.push(D3d12ResourceBarrier::transition(
                        res_mvec,
                        inputs.mvec_state,
                        D3D12_STATE_SRV_ALL,
                    ));
                }
                unsafe { dx12_cmd_barriers(cmd, &pre) };
                let trc = if let Some(tag_ff) = syms.sl_set_tag_for_frame {
                    unsafe { tag_ff(token, &vp, tags.as_ptr(), tags.len() as u32, cmd) }
                } else {
                    unsafe { (syms.sl_set_tag)(&vp, tags.as_ptr(), tags.len() as u32, cmd) }
                };
                if trc != 0 {
                    eval_rc = trc;
                } else {
                    let input_ptrs: [*const SlBaseStructure; 1] = [&vp.base];
                    eval_rc = unsafe {
                        (syms.sl_evaluate_feature)(
                            SL_FEATURE_DLSS,
                            token,
                            input_ptrs.as_ptr(),
                            1,
                            cmd,
                        )
                    };
                }
                let mut post = Vec::with_capacity(4);
                if inputs.color_in_state != D3D12_STATE_SRV_ALL {
                    post.push(D3d12ResourceBarrier::transition(
                        res_in,
                        D3D12_STATE_SRV_ALL,
                        inputs.color_in_state,
                    ));
                }
                if inputs.color_out_state_after != D3D12_STATE_UAV {
                    post.push(D3d12ResourceBarrier::transition(
                        res_out,
                        D3D12_STATE_UAV,
                        inputs.color_out_state_after,
                    ));
                }
                if inputs.depth_state != D3D12_STATE_SRV_ALL {
                    post.push(D3d12ResourceBarrier::transition(
                        res_depth,
                        D3D12_STATE_SRV_ALL,
                        inputs.depth_state,
                    ));
                }
                if inputs.mvec_state != D3D12_STATE_SRV_ALL {
                    post.push(D3d12ResourceBarrier::transition(
                        res_mvec,
                        D3D12_STATE_SRV_ALL,
                        inputs.mvec_state,
                    ));
                }
                unsafe { dx12_cmd_barriers(cmd, &post) };
                eval_rc == 0
            });
            rt.last_dlss_sr_ok = ok;
            rt.status.dlss_sr_active = ok;
            self.status.dlss_sr_active = ok;
            if !ok {
                let msg = format!(
                    "slEvaluateFeature(DLSS_SR) returned {} ({eval_rc})",
                    sl_result_name(eval_rc)
                );
                tracing::warn!(target: "zulvox_render::streamline", "{msg}");
                rt.last_dlss_err = Some(msg);
            }
            ok
        }

        /// Evaluates native NVIDIA DLSS Ray Reconstruction (`SL_FEATURE_DLSS_RR`) on an isolated
        /// D3D12 command list using raw path-traced HDR + G-buffer guide textures.
        pub fn evaluate_dlss_rr(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            inputs: &SlDlssRrInputs<'_>,
        ) -> bool {
            let mut rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.dlss_rr_supported || !rt.status.d3d12_device_bound {
                self.status.dlss_rr_active = false;
                return false;
            }
            let Some(syms) = rt.symbols else {
                return false;
            };
            let (Some(dev_ptr), Some(q_ptr)) = (
                extract_dx12_device_ptr(device),
                extract_dx12_queue_ptr(queue),
            ) else {
                return false;
            };
            if dev_ptr as usize != rt.bound_device {
                self.status.dlss_rr_active = false;
                return false;
            }
            let (
                Some(res_in),
                Some(res_out),
                Some(res_diff_alb),
                Some(res_spec_alb),
                Some(res_nr),
                Some(res_ldepth),
                Some(res_hit_d),
                Some(res_mvec),
            ) = (
                extract_dx12_texture_ptr(inputs.color_in),
                extract_dx12_texture_ptr(inputs.color_out),
                extract_dx12_texture_ptr(inputs.diff_albedo),
                extract_dx12_texture_ptr(inputs.spec_albedo),
                extract_dx12_texture_ptr(inputs.normal_roughness),
                extract_dx12_texture_ptr(inputs.linear_depth),
                extract_dx12_texture_ptr(inputs.spec_hit_distance),
                extract_dx12_texture_ptr(inputs.mvec),
            )
            else {
                return false;
            };
            if rt.executor.is_none() {
                rt.executor = SlDx12Executor::new(dev_ptr, q_ptr);
            }
            let _silence = super::stdout_guard::StdoutSilencer::enter();
            let mut token: *mut c_void = core::ptr::null_mut();
            let fidx = inputs.frame_id as u32;
            if unsafe { (syms.sl_get_new_frame_token)(&mut token, &fidx) } != 0 || token.is_null() {
                return false;
            }
            let Some(set_opts) = get_feature_fn::<
                unsafe extern "C" fn(*const SlViewportHandle, *const SlDlssdOptions) -> i32,
            >(&syms, SL_FEATURE_DLSS_RR, b"slDLSSDSetOptions\0") else {
                return false;
            };
            let vp = SlViewportHandle::new(0);
            let opts = SlDlssdOptions {
                mode: inputs.mode,
                output_width: inputs.out_w,
                output_height: inputs.out_h,
                sharpness: inputs.sharpness,
                pre_exposure: 1.0,
                exposure_scale: 1.0,
                color_buffers_hdr: SL_BOOL_TRUE,
                normal_roughness_mode: 1, // ePacked (linear roughness in .w)
                world_to_camera_view: inputs.cam.view.to_cols_array_2d(),
                camera_view_to_world: inputs.cam.view.inverse().to_cols_array_2d(),
                ..SlDlssdOptions::default()
            };
            if unsafe { set_opts(&vp, &opts) } != 0 {
                return false;
            }
            let consts = build_sl_constants(&inputs.cam);
            if unsafe { (syms.sl_set_constants)(&consts, token, &vp) } != 0 {
                return false;
            }

            let mk = |native: *mut c_void, w: u32, h: u32, fmt: u32, state: u32| SlResource {
                native,
                state,
                width: w,
                height: h,
                native_format: fmt,
                mip_levels: 1,
                array_layers: 1,
                ..SlResource::default()
            };
            let (rw, rh, ow, oh) = (inputs.render_w, inputs.render_h, inputs.out_w, inputs.out_h);
            let mut sl_in = mk(
                res_in,
                rw,
                rh,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_STATE_SRV_ALL,
            );
            let mut sl_out = mk(
                res_out,
                ow,
                oh,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_STATE_UAV,
            );
            let mut sl_diff = mk(
                res_diff_alb,
                rw,
                rh,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_STATE_SRV_ALL,
            );
            let mut sl_spec = mk(
                res_spec_alb,
                rw,
                rh,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_STATE_SRV_ALL,
            );
            let mut sl_nr = mk(
                res_nr,
                rw,
                rh,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_STATE_SRV_ALL,
            );
            let mut sl_ldepth = mk(
                res_ldepth,
                rw,
                rh,
                DXGI_FORMAT_R32_FLOAT,
                D3D12_STATE_SRV_ALL,
            );
            let mut sl_hit = mk(
                res_hit_d,
                rw,
                rh,
                DXGI_FORMAT_R32_FLOAT,
                D3D12_STATE_SRV_ALL,
            );
            let mut sl_mvec = mk(
                res_mvec,
                rw,
                rh,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_STATE_SRV_ALL,
            );
            let r_ext = [0, 0, rw, rh];
            let o_ext = [0, 0, ow, oh];
            let tags = [
                SlResourceTag {
                    resource: &mut sl_in,
                    resource_type: SL_BUFFER_TYPE_SCALING_INPUT_COLOR,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_out,
                    resource_type: SL_BUFFER_TYPE_SCALING_OUTPUT_COLOR,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: o_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_diff,
                    resource_type: SL_BUFFER_TYPE_ALBEDO,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_spec,
                    resource_type: SL_BUFFER_TYPE_SPECULAR_ALBEDO,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_nr,
                    resource_type: SL_BUFFER_TYPE_NORMAL_ROUGHNESS,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_ldepth,
                    resource_type: SL_BUFFER_TYPE_LINEAR_DEPTH,
                    lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_hit,
                    resource_type: SL_BUFFER_TYPE_SPECULAR_HIT_DISTANCE,
                    lifecycle: SL_TAG_LIFE_ONLY_VALID_NOW,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
                SlResourceTag {
                    resource: &mut sl_mvec,
                    resource_type: SL_BUFFER_TYPE_MOTION_VECTORS,
                    lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                    extent: r_ext,
                    ..SlResourceTag::default()
                },
            ];

            let mut eval_rc = -1i32;
            let Some(exec) = rt.executor.as_mut() else {
                return false;
            };
            let ok = exec.record_and_submit(q_ptr, |cmd| {
                // `cs_pt_dlss_rr_pack` writes rr_* as UAV (0x8) and reads diff_albedo as NON_PIXEL_SRV (0x40).
                let mut pre = Vec::with_capacity(8);
                for r in [
                    res_in,
                    res_spec_alb,
                    res_nr,
                    res_ldepth,
                    res_hit_d,
                    res_mvec,
                ] {
                    pre.push(D3d12ResourceBarrier::transition(
                        r,
                        D3D12_STATE_UAV,
                        D3D12_STATE_SRV_ALL,
                    ));
                }
                pre.push(D3d12ResourceBarrier::transition(
                    res_diff_alb,
                    D3D12_STATE_NON_PIXEL_SRV,
                    D3D12_STATE_SRV_ALL,
                ));
                if inputs.color_out_state_before != D3D12_STATE_UAV {
                    pre.push(D3d12ResourceBarrier::transition(
                        res_out,
                        inputs.color_out_state_before,
                        D3D12_STATE_UAV,
                    ));
                }
                unsafe { dx12_cmd_barriers(cmd, &pre) };
                let trc = if let Some(tag_ff) = syms.sl_set_tag_for_frame {
                    unsafe { tag_ff(token, &vp, tags.as_ptr(), tags.len() as u32, cmd) }
                } else {
                    unsafe { (syms.sl_set_tag)(&vp, tags.as_ptr(), tags.len() as u32, cmd) }
                };
                if trc != 0 {
                    eval_rc = trc;
                } else {
                    let input_ptrs: [*const SlBaseStructure; 1] = [&vp.base];
                    eval_rc = unsafe {
                        (syms.sl_evaluate_feature)(
                            SL_FEATURE_DLSS_RR,
                            token,
                            input_ptrs.as_ptr(),
                            1,
                            cmd,
                        )
                    };
                }
                let mut post = Vec::with_capacity(8);
                for r in [
                    res_in,
                    res_spec_alb,
                    res_nr,
                    res_ldepth,
                    res_hit_d,
                    res_mvec,
                ] {
                    post.push(D3d12ResourceBarrier::transition(
                        r,
                        D3D12_STATE_SRV_ALL,
                        D3D12_STATE_UAV,
                    ));
                }
                post.push(D3d12ResourceBarrier::transition(
                    res_diff_alb,
                    D3D12_STATE_SRV_ALL,
                    D3D12_STATE_NON_PIXEL_SRV,
                ));
                if inputs.color_out_state_after != D3D12_STATE_UAV {
                    post.push(D3d12ResourceBarrier::transition(
                        res_out,
                        D3D12_STATE_UAV,
                        inputs.color_out_state_after,
                    ));
                }
                unsafe { dx12_cmd_barriers(cmd, &post) };
                eval_rc == 0
            });
            rt.last_dlss_rr_ok = ok;
            rt.status.dlss_rr_active = ok;
            self.status.dlss_rr_active = ok;
            if !ok {
                let msg = format!(
                    "slEvaluateFeature(DLSS_RR) returned {} ({eval_rc})",
                    sl_result_name(eval_rc)
                );
                tracing::warn!(target: "zulvox_render::streamline", "{msg}");
                rt.last_dlss_err = Some(msg);
            }
            ok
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

        pub fn notify_common_present_begin(&self, surface: Option<&wgpu::Surface<'_>>) -> bool {
            if !self.status.d3d12_device_bound {
                return false;
            }
            let hook = {
                let mut rt = runtime_mutex()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                resolve_common_hooks(&mut rt);
                rt.common_hook_present
            };
            let Some(hook) = hook else {
                return false;
            };
            let sc_ptr = surface
                .and_then(extract_dx12_swapchain_ptr)
                .unwrap_or(core::ptr::null_mut());
            let mut skip = false;
            let hr = unsafe { hook(sc_ptr, 0, 0, &mut skip) };
            if hr >= 0 {
                COMMON_PRESENT_HOOK_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            } else {
                false
            }
        }

        pub fn notify_common_present_end(&self) -> bool {
            if !self.status.d3d12_device_bound {
                return false;
            }
            let hook = {
                let mut rt = runtime_mutex()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                resolve_common_hooks(&mut rt);
                rt.common_hook_after_present
            };
            let Some(hook) = hook else {
                return false;
            };
            unsafe { hook(0) >= 0 }
        }

        pub fn notify_common_present(&self, surface: Option<&wgpu::Surface<'_>>) -> bool {
            let begin_ok = self.notify_common_present_begin(surface);
            let _ = self.notify_common_present_end();
            begin_ok
        }

        pub fn notify_common_resize_pre(
            &self,
            surface: Option<&wgpu::Surface<'_>>,
            width: u32,
            height: u32,
        ) -> bool {
            if !self.status.d3d12_device_bound {
                return false;
            }
            let hook = {
                let mut rt = runtime_mutex()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                resolve_common_hooks(&mut rt);
                rt.common_hook_resize_pre
            };
            let Some(hook) = hook else {
                return false;
            };
            let sc_ptr = surface
                .and_then(extract_dx12_swapchain_ptr)
                .unwrap_or(core::ptr::null_mut());
            let mut skip = false;
            unsafe { hook(sc_ptr, 0, width.max(1), height.max(1), 0, 0, &mut skip) >= 0 }
        }

        pub fn common_present_hook_count(&self) -> u64 {
            COMMON_PRESENT_HOOK_COUNT.load(std::sync::atomic::Ordering::Relaxed)
        }

        pub fn present_common_missing_warnings(&self) -> u64 {
            PRESENT_COMMON_MISSING_WARNINGS.load(std::sync::atomic::Ordering::Relaxed)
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
                if let Some(exec) = rt.executor.take() {
                    drop(exec);
                }
                if let Some(syms) = rt.symbols
                    && rt.status.initialized
                {
                    let vp = SlViewportHandle::new(0);
                    if let Some(free_res) = syms.sl_free_resources {
                        let _ = unsafe { free_res(SL_FEATURE_DLSS, &vp) };
                        let _ = unsafe { free_res(SL_FEATURE_DLSS_RR, &vp) };
                    }
                    let _ = unsafe { (syms.sl_shutdown)() };
                }
                rt.symbols = None;
                rt.bound_device = 0;
                rt.common_hook_present = None;
                rt.common_hook_after_present = None;
                rt.common_hook_resize_pre = None;
                rt.common_hooks_resolved = false;
                rt.status.initialized = false;
                rt.status.d3d12_device_bound = false;
                rt.status.dlss_sr_supported = false;
                rt.status.dlss_rr_supported = false;
                rt.status.dlss_fg_supported = false;
                rt.status.reflex_supported = false;
                rt.status.pcl_supported = false;
                rt.status.dlss_sr_active = false;
                rt.status.dlss_rr_active = false;
                rt.status.dlss_fg_proxy_active = false;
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

    /// Native Streamline-proxied DXGI swapchain (`IDXGISwapChain3`) enabling live NVIDIA DLSS-G
    /// multi-frame generation on `HWND` without `wgpu` owning the swapchain directly.
    pub struct StreamlineSwapchain {
        swapchain: *mut c_void,
        back_buffers: Vec<*mut c_void>,
        exec: SlDx12Executor,
        width: u32,
        height: u32,
        buffer_count: u32,
        pub last_fg_status: u32,
        pub last_frames_presented: u32,
        pub fg_enabled: bool,
    }

    unsafe impl Send for StreamlineSwapchain {}

    impl StreamlineSwapchain {
        /// Creates a Streamline-upgraded `IDXGIFactory4` + `IDXGISwapChain3` proxy for `hwnd`.
        /// Must be called AFTER `WgpuRenderer::from_adapter` (so `slInit` + `slSetD3DDevice` ran)
        /// and BEFORE any non-proxied swapchain is bound to `hwnd`.
        /// # Safety
        /// `hwnd` must be a valid Win32 `HWND` that outlives the returned swapchain.
        pub unsafe fn create(
            instance: &wgpu::Instance,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            hwnd: *mut c_void,
            width: u32,
            height: u32,
        ) -> Option<Self> {
            let rt = runtime_mutex()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !rt.status.d3d12_device_bound
                || !(rt.status.dlss_fg_supported
                    || rt.status.dlss_sr_supported
                    || rt.status.dlss_rr_supported)
            {
                return None;
            }
            let syms = rt.symbols?;
            let upgrade = syms.sl_upgrade_interface?;
            let raw_factory = extract_dxgi_factory4_ptr(instance)?;
            let dev_ptr = extract_dx12_device_ptr(device)?;
            let q_ptr = extract_dx12_queue_ptr(queue)?;
            drop(rt);

            let _silence = super::stdout_guard::StdoutSilencer::enter();
            unsafe {
                // Upgrade a freshly AddRef'd factory pointer so we don't mutate wgpu's reference slot.
                let mut factory_iface = raw_factory;
                com_add_ref(factory_iface);
                let urc = upgrade(&mut factory_iface);
                if urc != 0 || factory_iface.is_null() {
                    com_release(factory_iface);
                    tracing::warn!(target: "zulvox_render::streamline", "slUpgradeInterface(IDXGIFactory4) returned {} ({urc})", sl_result_name(urc));
                    return None;
                }
                let buffer_count = 3u32;
                let desc = DxgiSwapChainDesc1 {
                    width: width.max(1),
                    height: height.max(1),
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    stereo: 0,
                    sample_count: 1,
                    sample_quality: 0,
                    buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                    buffer_count,
                    scaling: 0,
                    swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                    alpha_mode: DXGI_ALPHA_MODE_IGNORE,
                    flags: 0, // NEVER set DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
                };
                // IDXGIFactory2::CreateSwapChainForHwnd is vtable slot 15.
                let create_sc: unsafe extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *const DxgiSwapChainDesc1,
                    *const c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute_copy(&*com_vtable(factory_iface).add(15));
                let mut sc1: *mut c_void = core::ptr::null_mut();
                let hr = create_sc(
                    factory_iface,
                    q_ptr,
                    hwnd,
                    &desc,
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    &mut sc1,
                );
                com_release(factory_iface);
                if hr < 0 || sc1.is_null() {
                    tracing::warn!(target: "zulvox_render::streamline", "CreateSwapChainForHwnd failed with HRESULT {hr:#010x}");
                    return None;
                }
                let Some(sc3) = com_query_interface(sc1, &IID_SWAPCHAIN3) else {
                    com_release(sc1);
                    return None;
                };
                com_release(sc1);
                let mut back_buffers = Vec::with_capacity(buffer_count as usize);
                let get_buf: unsafe extern "system" fn(
                    *mut c_void,
                    u32,
                    *const Guid,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute_copy(&*com_vtable(sc3).add(9));
                for i in 0..buffer_count {
                    let mut bb = core::ptr::null_mut();
                    if get_buf(sc3, i, &IID_RESOURCE, &mut bb) < 0 || bb.is_null() {
                        for prev in back_buffers {
                            com_release(prev);
                        }
                        com_release(sc3);
                        return None;
                    }
                    back_buffers.push(bb);
                }
                let Some(exec) = SlDx12Executor::new(dev_ptr, q_ptr) else {
                    for prev in back_buffers {
                        com_release(prev);
                    }
                    com_release(sc3);
                    return None;
                };
                Some(Self {
                    swapchain: sc3,
                    back_buffers,
                    exec,
                    width: width.max(1),
                    height: height.max(1),
                    buffer_count,
                    last_fg_status: 0,
                    last_frames_presented: 1,
                    fg_enabled: false,
                })
            }
        }

        pub fn resize(&mut self, width: u32, height: u32) -> bool {
            let w = width.max(1);
            let h = height.max(1);
            if w == self.width && h == self.height {
                return true;
            }
            self.exec.flush_all();
            unsafe {
                for bb in self.back_buffers.drain(..) {
                    com_release(bb);
                }
                // IDXGISwapChain::ResizeBuffers is vtable slot 13.
                let resize: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> i32 =
                    std::mem::transmute_copy(&*com_vtable(self.swapchain).add(13));
                let hr = resize(
                    self.swapchain,
                    self.buffer_count,
                    w,
                    h,
                    DXGI_FORMAT_B8G8R8A8_UNORM,
                    0,
                );
                if hr < 0 {
                    return false;
                }
                let get_buf: unsafe extern "system" fn(
                    *mut c_void,
                    u32,
                    *const Guid,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute_copy(&*com_vtable(self.swapchain).add(9));
                for i in 0..self.buffer_count {
                    let mut bb = core::ptr::null_mut();
                    if get_buf(self.swapchain, i, &IID_RESOURCE, &mut bb) < 0 || bb.is_null() {
                        return false;
                    }
                    self.back_buffers.push(bb);
                }
            }
            self.width = w;
            self.height = h;
            true
        }

        #[allow(clippy::too_many_arguments)]
        pub fn present_frame(
            &mut self,
            queue: &wgpu::Queue,
            frame_id: u64,
            enable_fg: bool,
            vsync: bool,
            final_tex: &wgpu::Texture,
            final_state: u32,
            hudless_tex: Option<&wgpu::Texture>,
            ui_tex: Option<&wgpu::Texture>,
            depth_tex: Option<&wgpu::Texture>,
            depth_state: u32,
            mvec_tex: Option<&wgpu::Texture>,
            mvec_w: u32,
            mvec_h: u32,
            cam: Option<&SlCameraFrameParams>,
        ) -> bool {
            let Some(q_ptr) = extract_dx12_queue_ptr(queue) else {
                return false;
            };
            let Some(res_final) = extract_dx12_texture_ptr(final_tex) else {
                return false;
            };
            let (syms, dlss_fg_supported) = {
                let rt = runtime_mutex()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                (rt.symbols, rt.status.dlss_fg_supported)
            };
            let Some(syms) = syms else {
                return false;
            };

            let vp = SlViewportHandle::new(0);
            let mut token: *mut c_void = core::ptr::null_mut();
            let fidx = frame_id as u32;
            let _ = unsafe { (syms.sl_get_new_frame_token)(&mut token, &fidx) };
            let want_fg = dlss_fg_supported
                && enable_fg
                && mvec_tex.is_some()
                && depth_tex.is_some()
                && cam.is_some();

            if let Some(c) = cam
                && !token.is_null()
            {
                let consts = build_sl_constants(c);
                let _ = unsafe { (syms.sl_set_constants)(&consts, token, &vp) };
            }

            if dlss_fg_supported
                && let Some(set_dlssg) =
                    get_feature_fn::<
                        unsafe extern "C" fn(*const SlViewportHandle, *const SlDlssgOptions) -> i32,
                    >(&syms, SL_FEATURE_DLSS_G, b"slDLSSGSetOptions\0")
            {
                let opts = SlDlssgOptions {
                    mode: if want_fg { 1 } else { 0 }, // eOn / eOff
                    num_frames_to_generate: 1,
                    flags: SL_DLSSG_FLAG_RETAIN_RESOURCES_WHEN_OFF,
                    num_back_buffers: self.buffer_count,
                    mvec_depth_width: mvec_w.max(1),
                    mvec_depth_height: mvec_h.max(1),
                    color_width: self.width,
                    color_height: self.height,
                    color_buffer_format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    mvec_buffer_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    depth_buffer_format: DXGI_FORMAT_R32_FLOAT,
                    hud_less_buffer_format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                    ui_buffer_format: if ui_tex.is_some() {
                        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
                    } else {
                        0
                    },
                    ..SlDlssgOptions::default()
                };
                let _ = unsafe { set_dlssg(&vp, &opts) };
                self.fg_enabled = want_fg;
            } else if !dlss_fg_supported {
                self.fg_enabled = false;
            }

            // Mandatory call per DLSS-G programming guide (`eFailGetCurrentBackBufferIndexNotCalled`).
            let bb_idx = unsafe {
                let get_cur: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute_copy(&*com_vtable(self.swapchain).add(36));
                get_cur(self.swapchain) as usize
            };
            let Some(&bb_res) = self.back_buffers.get(bb_idx) else {
                return false;
            };

            let w = self.width;
            let h = self.height;
            let res_hudless = hudless_tex.and_then(extract_dx12_texture_ptr);
            let res_ui = ui_tex.and_then(extract_dx12_texture_ptr);
            let res_depth = depth_tex.and_then(extract_dx12_texture_ptr);
            let res_mvec = mvec_tex.and_then(extract_dx12_texture_ptr);

            let copied = self.exec.record_and_submit(q_ptr, |cmd| {
                let mut sl_hud = SlResource {
                    native: res_hudless.unwrap_or(core::ptr::null_mut()),
                    state: D3D12_STATE_COPY_DEST,
                    width: w,
                    height: h,
                    native_format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                    mip_levels: 1,
                    array_layers: 1,
                    ..SlResource::default()
                };
                let mut sl_ui = SlResource {
                    native: res_ui.unwrap_or(core::ptr::null_mut()),
                    state: D3D12_STATE_SRV_ALL,
                    width: w,
                    height: h,
                    native_format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                    mip_levels: 1,
                    array_layers: 1,
                    ..SlResource::default()
                };
                let mut sl_depth = SlResource {
                    native: res_depth.unwrap_or(core::ptr::null_mut()),
                    state: depth_state,
                    width: mvec_w.max(1),
                    height: mvec_h.max(1),
                    native_format: DXGI_FORMAT_R32_FLOAT,
                    mip_levels: 1,
                    array_layers: 1,
                    ..SlResource::default()
                };
                let mut sl_mvec = SlResource {
                    native: res_mvec.unwrap_or(core::ptr::null_mut()),
                    state: D3D12_STATE_UAV,
                    width: mvec_w.max(1),
                    height: mvec_h.max(1),
                    native_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    mip_levels: 1,
                    array_layers: 1,
                    ..SlResource::default()
                };
                if want_fg && !token.is_null() {
                    let mut tags = Vec::with_capacity(4);
                    let f_ext = [0, 0, w, h];
                    let m_ext = [0, 0, mvec_w.max(1), mvec_h.max(1)];
                    if res_depth.is_some() {
                        tags.push(SlResourceTag {
                            resource: &mut sl_depth,
                            resource_type: SL_BUFFER_TYPE_DEPTH,
                            lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                            extent: m_ext,
                            ..SlResourceTag::default()
                        });
                    }
                    if res_mvec.is_some() {
                        tags.push(SlResourceTag {
                            resource: &mut sl_mvec,
                            resource_type: SL_BUFFER_TYPE_MOTION_VECTORS,
                            lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                            extent: m_ext,
                            ..SlResourceTag::default()
                        });
                    }
                    if res_hudless.is_some() {
                        tags.push(SlResourceTag {
                            resource: &mut sl_hud,
                            resource_type: SL_BUFFER_TYPE_HUDLESS_COLOR,
                            lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                            extent: f_ext,
                            ..SlResourceTag::default()
                        });
                    }
                    if res_ui.is_some() {
                        tags.push(SlResourceTag {
                            resource: &mut sl_ui,
                            resource_type: SL_BUFFER_TYPE_UI_COLOR_AND_ALPHA,
                            lifecycle: SL_TAG_LIFE_VALID_UNTIL_PRESENT,
                            extent: f_ext,
                            ..SlResourceTag::default()
                        });
                    }
                    if !tags.is_empty() {
                        if let Some(tag_ff) = syms.sl_set_tag_for_frame {
                            let _ = unsafe {
                                tag_ff(token, &vp, tags.as_ptr(), tags.len() as u32, cmd)
                            };
                        } else {
                            let _ = unsafe {
                                (syms.sl_set_tag)(&vp, tags.as_ptr(), tags.len() as u32, cmd)
                            };
                        }
                    }
                }
                let mut pre = Vec::with_capacity(2);
                if final_state != D3D12_STATE_COPY_SOURCE {
                    pre.push(D3d12ResourceBarrier::transition(
                        res_final,
                        final_state,
                        D3D12_STATE_COPY_SOURCE,
                    ));
                }
                pre.push(D3d12ResourceBarrier::transition(
                    bb_res,
                    D3D12_STATE_COMMON,
                    D3D12_STATE_COPY_DEST,
                ));
                let mut post = Vec::with_capacity(2);
                if final_state != D3D12_STATE_COPY_SOURCE {
                    post.push(D3d12ResourceBarrier::transition(
                        res_final,
                        D3D12_STATE_COPY_SOURCE,
                        final_state,
                    ));
                }
                post.push(D3d12ResourceBarrier::transition(
                    bb_res,
                    D3D12_STATE_COPY_DEST,
                    D3D12_STATE_COMMON,
                ));
                unsafe {
                    dx12_cmd_barriers(cmd, &pre);
                    dx12_cmd_copy_resource(cmd, bb_res, res_final);
                    dx12_cmd_barriers(cmd, &post);
                }
                true
            });
            if !copied {
                return false;
            }
            let hr = unsafe {
                let present: unsafe extern "system" fn(*mut c_void, u32, u32) -> i32 =
                    std::mem::transmute_copy(&*com_vtable(self.swapchain).add(8));
                present(self.swapchain, u32::from(vsync), 0)
            };
            if dlss_fg_supported
                && let Some(get_state) =
                    get_feature_fn::<
                        unsafe extern "C" fn(
                            *const SlViewportHandle,
                            *mut SlDlssgState,
                            *const SlDlssgOptions,
                        ) -> i32,
                    >(&syms, SL_FEATURE_DLSS_G, b"slDLSSGGetState\0")
            {
                let mut st = SlDlssgState::default();
                if unsafe { get_state(&vp, &mut st, core::ptr::null()) } == 0 {
                    self.last_fg_status = st.status;
                    self.last_frames_presented = st.num_frames_actually_presented;
                }
            }
            hr >= 0
        }
    }

    impl Drop for StreamlineSwapchain {
        fn drop(&mut self) {
            self.exec.flush_all();
            unsafe {
                for bb in self.back_buffers.drain(..) {
                    com_release(bb);
                }
                com_release(self.swapchain);
            }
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

        pub fn live_status(&self) -> StreamlineBridgeStatus {
            self.status.clone()
        }

        pub fn set_dlss_sr_active(&mut self, _active: bool) {}

        pub fn set_dlss_rr_active(&mut self, _active: bool) {}

        pub fn set_dlss_fg_proxy_state(&mut self, _active: bool, _fg_status: u32) {}

        pub fn set_common_constants(&self, _frame_id: u64, _cam: &SlCameraFrameParams) -> bool {
            false
        }

        pub fn evaluate_dlss_sr(
            &mut self,
            _device: &wgpu::Device,
            _queue: &wgpu::Queue,
            _inputs: &SlDlssSrInputs<'_>,
        ) -> bool {
            false
        }

        pub fn evaluate_dlss_rr(
            &mut self,
            _device: &wgpu::Device,
            _queue: &wgpu::Queue,
            _inputs: &SlDlssRrInputs<'_>,
        ) -> bool {
            false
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

        pub fn notify_common_present_begin(&self, _surface: Option<&wgpu::Surface<'_>>) -> bool {
            false
        }

        pub fn notify_common_present_end(&self) -> bool {
            false
        }

        pub fn notify_common_present(&self, _surface: Option<&wgpu::Surface<'_>>) -> bool {
            false
        }

        pub fn notify_common_resize_pre(
            &self,
            _surface: Option<&wgpu::Surface<'_>>,
            _width: u32,
            _height: u32,
        ) -> bool {
            false
        }

        pub fn common_present_hook_count(&self) -> u64 {
            0
        }

        pub fn present_common_missing_warnings(&self) -> u64 {
            0
        }

        pub fn shutdown(&mut self) {}
    }

    pub struct StreamlineSwapchain {
        pub last_fg_status: u32,
        pub last_frames_presented: u32,
        pub fg_enabled: bool,
    }

    impl StreamlineSwapchain {
        /// # Safety
        /// `hwnd` must be a valid Win32 `HWND` that outlives the returned swapchain.
        pub unsafe fn create(
            _instance: &wgpu::Instance,
            _device: &wgpu::Device,
            _queue: &wgpu::Queue,
            _hwnd: *mut c_void,
            _width: u32,
            _height: u32,
        ) -> Option<Self> {
            None
        }

        pub fn resize(&mut self, _width: u32, _height: u32) -> bool {
            false
        }

        #[allow(clippy::too_many_arguments)]
        pub fn present_frame(
            &mut self,
            _queue: &wgpu::Queue,
            _frame_id: u64,
            _enable_fg: bool,
            _vsync: bool,
            _final_tex: &wgpu::Texture,
            _final_state: u32,
            _hudless_tex: Option<&wgpu::Texture>,
            _ui_tex: Option<&wgpu::Texture>,
            _depth_tex: Option<&wgpu::Texture>,
            _depth_state: u32,
            _mvec_tex: Option<&wgpu::Texture>,
            _mvec_w: u32,
            _mvec_h: u32,
            _cam: Option<&SlCameraFrameParams>,
        ) -> bool {
            false
        }
    }
}

pub use imp::{StreamlineBridge, StreamlineSwapchain};
