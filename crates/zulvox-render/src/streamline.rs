//! Native NVIDIA Streamline 2.x SDK C-ABI bridge (`--features nvidia-streamline`).
//!
//! Dynamically loads `sl.interposer.dll` at runtime on Windows when the `nvidia-streamline`
//! feature is enabled, extracting raw D3D12 COM pointers from `wgpu::hal::api::Dx12`.
//! When the feature is disabled, on non-Windows targets, or when `sl.interposer.dll` is absent,
//! returns an honest inactive [`StreamlineBridgeStatus`] with zero panics and zero faked features.

use core::ffi::c_void;

use crate::nvidia::NvidiaProbeReport;

/// Streamline `sl::Version` (12 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlVersion {
    pub major: u32,
    pub minor: u32,
    pub build: u32,
}

/// Streamline `sl::Preferences`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlPreferences {
    pub show_console: u32,
    pub flags: u32,
    pub num_paths_to_plugins: u32,
    pub _pad0: u32,
    pub paths_to_plugins: *const *const u16,
    pub num_features_to_load: u32,
    pub _pad1: u32,
    pub features_to_load: *const u32,
    pub application_id: u32,
    pub engine_type: u32,
    pub render_api: u32,
    pub _pad2: u32,
}

/// Streamline `sl::Constants` per-frame camera/motion parameters.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SlConstants {
    pub camera_view_to_clip: [[f32; 4]; 4],
    pub clip_to_camera_view: [[f32; 4]; 4],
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
    pub depth_inverted: u32,
    pub camera_motion_included: u32,
    pub motion_vectors_3d: u32,
    pub reset: u32,
    pub orthographic_projection: u32,
    pub motion_vectors_dilated: u32,
    pub motion_vectors_jittered: u32,
}

/// Streamline `sl::Resource`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlResource {
    pub resource_type: u32,
    pub _pad0: u32,
    pub native: *mut c_void,
    pub memory: *mut c_void,
    pub view: *mut c_void,
    pub state: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub native_format: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub flags: u32,
    pub usage: u32,
    pub reserved: u32,
}

/// Streamline `sl::ResourceTag`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlResourceTag {
    pub resource: *mut SlResource,
    pub resource_type: u32,
    pub lifecycle: u32,
    pub extent: [u32; 4],
}

/// Streamline `sl::DLSSOptions`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SlDlssOptions {
    pub mode: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub exposure_scale: f32,
    pub color_buffers_hdr: u32,
    pub indicator_invert_axis_x: u32,
    pub indicator_invert_axis_y: u32,
    pub use_auto_exposure: u32,
    pub alpha_upscaling_enabled: u32,
    pub preset: u32,
}

/// Streamline `sl::DLSSDOptions` (Ray Reconstruction).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SlDlssdOptions {
    pub mode: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub exposure_scale: f32,
    pub color_buffers_hdr: u32,
    pub indicator_invert_axis_x: u32,
    pub indicator_invert_axis_y: u32,
    pub normal_roughness_mode: u32,
    pub world_to_camera_view: [[f32; 4]; 4],
    pub camera_view_to_world: [[f32; 4]; 4],
    pub alpha_upscaling_enabled: u32,
    pub preset: u32,
}

/// Streamline `sl::ReflexOptions`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SlReflexOptions {
    pub mode: u32,
    pub frame_limit_us: u32,
    pub use_markers_to_optimize: u32,
    pub virtual_key: u16,
    pub id_thread: u16,
    pub _pad: u32,
}

/// Streamline `sl::DLSSGOptions`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlDlssgOptions {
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
    pub _pad: u32,
    pub on_error_callback: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<SlVersion>() == 12);
const _: () = assert!(std::mem::align_of::<SlVersion>() == 4);
const _: () = assert!(std::mem::size_of::<SlConstants>() == 376);
const _: () = assert!(std::mem::size_of::<SlDlssOptions>() == 48);
const _: () = assert!(std::mem::size_of::<SlDlssdOptions>() == 176);
const _: () = assert!(std::mem::size_of::<SlReflexOptions>() == 20);
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<SlPreferences>() == 56);
    assert!(std::mem::size_of::<SlResource>() == 72);
    assert!(std::mem::size_of::<SlResourceTag>() == 32);
    assert!(std::mem::size_of::<SlDlssgOptions>() == 72);
};

// Streamline 2.x feature IDs.
pub const SL_FEATURE_DLSS: u32 = 0;
pub const SL_FEATURE_REFLEX: u32 = 3;
pub const SL_FEATURE_DLSS_G: u32 = 1000;
pub const SL_FEATURE_DLSS_RR: u32 = 1001;

// Streamline Reflex marker IDs.
pub const SL_REFLEX_MARKER_SIMULATION_START: u32 = 0;
pub const SL_REFLEX_MARKER_SIMULATION_END: u32 = 1;
pub const SL_REFLEX_MARKER_RENDERSUBMIT_START: u32 = 2;
pub const SL_REFLEX_MARKER_RENDERSUBMIT_END: u32 = 3;
pub const SL_REFLEX_MARKER_PRESENT_START: u32 = 4;
pub const SL_REFLEX_MARKER_PRESENT_END: u32 = 5;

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
    pub dll_path: Option<String>,
    pub last_error: Option<String>,
}

#[cfg(all(target_os = "windows", feature = "nvidia-streamline"))]
mod imp {
    use super::*;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;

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
        unsafe extern "C" fn(feature: u32, adapter_info: *const c_void) -> i32;
    type FnSlGetNewFrameToken =
        unsafe extern "C" fn(token: *mut *mut c_void, frame_index: *const u32) -> i32;
    type FnSlSetConstants = unsafe extern "C" fn(
        values: *const SlConstants,
        frame: *const c_void,
        viewport: *const u32,
    ) -> i32;
    type FnSlSetTag = unsafe extern "C" fn(
        viewport: *const u32,
        tags: *const SlResourceTag,
        num_tags: u32,
        cmd_buffer: *mut c_void,
    ) -> i32;
    type FnSlEvaluateFeature = unsafe extern "C" fn(
        feature: u32,
        frame: *const c_void,
        inputs: *const SlResourceTag,
        num_inputs: u32,
        cmd_buffer: *mut c_void,
    ) -> i32;
    type FnSlGetFeatureFunction = unsafe extern "C" fn(
        feature: u32,
        function_name: *const u8,
        function: *mut *mut c_void,
    ) -> i32;

    const SL_SDK_VERSION_2_4: u64 = (2u64 << 48) | (4u64 << 32);

    struct SlSymbols {
        sl_init: FnSlInit,
        sl_shutdown: FnSlShutdown,
        sl_set_d3d_device: FnSlSetD3DDevice,
        sl_is_feature_supported: FnSlIsFeatureSupported,
        _sl_get_new_frame_token: FnSlGetNewFrameToken,
        _sl_set_constants: FnSlSetConstants,
        _sl_set_tag: FnSlSetTag,
        _sl_evaluate_feature: FnSlEvaluateFeature,
        sl_get_feature_function: FnSlGetFeatureFunction,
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

    pub struct StreamlineBridge {
        module: *mut c_void,
        symbols: Option<SlSymbols>,
        status: StreamlineBridgeStatus,
    }

    // SAFETY: Access to Streamline is serialized through `&mut self` / `&self` inside `WgpuRenderer`.
    unsafe impl Send for StreamlineBridge {}

    impl StreamlineBridge {
        pub fn try_init(device: &wgpu::Device, probe: &NvidiaProbeReport) -> Self {
            let mut status = StreamlineBridgeStatus {
                bridge_compiled: true,
                ..StreamlineBridgeStatus::default()
            };

            if !probe.is_nvidia {
                status.last_error =
                    Some("Non-NVIDIA GPU adapter; Streamline bridge inactive.".to_string());
                return Self {
                    module: core::ptr::null_mut(),
                    symbols: None,
                    status,
                };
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
                return Self {
                    module: core::ptr::null_mut(),
                    symbols: None,
                    status,
                };
            };
            status.interposer_loaded = true;
            status.dll_path = Some(path.display().to_string());

            let syms = unsafe {
                match (
                    resolve_fn::<FnSlInit>(module, b"slInit\0"),
                    resolve_fn::<FnSlShutdown>(module, b"slShutdown\0"),
                    resolve_fn::<FnSlSetD3DDevice>(module, b"slSetD3DDevice\0"),
                    resolve_fn::<FnSlIsFeatureSupported>(module, b"slIsFeatureSupported\0"),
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
                        Some(_sl_get_new_frame_token),
                        Some(_sl_set_constants),
                        Some(_sl_set_tag),
                        Some(_sl_evaluate_feature),
                        Some(sl_get_feature_function),
                    ) => SlSymbols {
                        sl_init,
                        sl_shutdown,
                        sl_set_d3d_device,
                        sl_is_feature_supported,
                        _sl_get_new_frame_token,
                        _sl_set_constants,
                        _sl_set_tag,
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
                        return Self {
                            module: core::ptr::null_mut(),
                            symbols: None,
                            status,
                        };
                    }
                }
            };

            let features = [
                SL_FEATURE_DLSS,
                SL_FEATURE_REFLEX,
                SL_FEATURE_DLSS_G,
                SL_FEATURE_DLSS_RR,
            ];
            let prefs = SlPreferences {
                show_console: 0,
                flags: 0,
                num_paths_to_plugins: 0,
                _pad0: 0,
                paths_to_plugins: core::ptr::null(),
                num_features_to_load: features.len() as u32,
                _pad1: 0,
                features_to_load: features.as_ptr(),
                application_id: 0,
                engine_type: 0,
                render_api: 0, // D3D12
                _pad2: 0,
            };

            let init_rc = unsafe { (syms.sl_init)(&prefs, SL_SDK_VERSION_2_4) };
            if init_rc != 0 {
                status.last_error = Some(format!("slInit returned error code {init_rc}"));
                return Self {
                    module,
                    symbols: Some(syms),
                    status,
                };
            }
            status.initialized = true;

            if let Some(d3d_ptr) = extract_dx12_device_ptr(device) {
                let bind_rc = unsafe { (syms.sl_set_d3d_device)(d3d_ptr) };
                if bind_rc == 0 {
                    status.d3d12_device_bound = true;
                } else {
                    status.last_error =
                        Some(format!("slSetD3DDevice returned error code {bind_rc}"));
                }
            } else {
                status.last_error = Some(
                    "Active wgpu device is not DX12; cannot bind Streamline D3D12 device."
                        .to_string(),
                );
            }

            if status.d3d12_device_bound {
                status.dlss_sr_supported = unsafe {
                    (syms.sl_is_feature_supported)(SL_FEATURE_DLSS, core::ptr::null()) == 0
                };
                status.dlss_rr_supported = unsafe {
                    (syms.sl_is_feature_supported)(SL_FEATURE_DLSS_RR, core::ptr::null()) == 0
                };
                status.dlss_fg_supported = unsafe {
                    (syms.sl_is_feature_supported)(SL_FEATURE_DLSS_G, core::ptr::null()) == 0
                };
                status.reflex_supported = unsafe {
                    (syms.sl_is_feature_supported)(SL_FEATURE_REFLEX, core::ptr::null()) == 0
                };
            }

            Self {
                module,
                symbols: Some(syms),
                status,
            }
        }

        pub fn status(&self) -> &StreamlineBridgeStatus {
            &self.status
        }

        pub fn configure_dlss(&self, _opts: &SlDlssOptions) -> bool {
            let Some(ref syms) = self.symbols else {
                return false;
            };
            if !self.status.dlss_sr_supported {
                return false;
            }
            let mut fn_ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                (syms.sl_get_feature_function)(
                    SL_FEATURE_DLSS,
                    b"slDLSSSetOptions\0".as_ptr(),
                    &mut fn_ptr,
                )
            };
            if rc != 0 || fn_ptr.is_null() {
                return false;
            }
            let set_opts: unsafe extern "C" fn(
                viewport: *const u32,
                opts: *const SlDlssOptions,
            ) -> i32 = unsafe { std::mem::transmute_copy(&fn_ptr) };
            let vp = 0u32;
            unsafe { set_opts(&vp, _opts) == 0 }
        }

        pub fn configure_dlss_rr(&self, _opts: &SlDlssdOptions) -> bool {
            let Some(ref syms) = self.symbols else {
                return false;
            };
            if !self.status.dlss_rr_supported {
                return false;
            }
            let mut fn_ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                (syms.sl_get_feature_function)(
                    SL_FEATURE_DLSS_RR,
                    b"slDLSSDSetOptions\0".as_ptr(),
                    &mut fn_ptr,
                )
            };
            if rc != 0 || fn_ptr.is_null() {
                return false;
            }
            let set_opts: unsafe extern "C" fn(
                viewport: *const u32,
                opts: *const SlDlssdOptions,
            ) -> i32 = unsafe { std::mem::transmute_copy(&fn_ptr) };
            let vp = 0u32;
            unsafe { set_opts(&vp, _opts) == 0 }
        }

        pub fn configure_reflex(&self, _opts: &SlReflexOptions) -> bool {
            let Some(ref syms) = self.symbols else {
                return false;
            };
            if !self.status.reflex_supported {
                return false;
            }
            let mut fn_ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                (syms.sl_get_feature_function)(
                    SL_FEATURE_REFLEX,
                    b"slReflexSetOptions\0".as_ptr(),
                    &mut fn_ptr,
                )
            };
            if rc != 0 || fn_ptr.is_null() {
                return false;
            }
            let set_opts: unsafe extern "C" fn(opts: *const SlReflexOptions) -> i32 =
                unsafe { std::mem::transmute_copy(&fn_ptr) };
            unsafe { set_opts(_opts) == 0 }
        }

        pub fn reflex_sleep(&self) -> bool {
            let Some(ref syms) = self.symbols else {
                return false;
            };
            if !self.status.reflex_supported {
                return false;
            }
            let mut fn_ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                (syms.sl_get_feature_function)(
                    SL_FEATURE_REFLEX,
                    b"slReflexSleep\0".as_ptr(),
                    &mut fn_ptr,
                )
            };
            if rc != 0 || fn_ptr.is_null() {
                return false;
            }
            let sleep_fn: unsafe extern "C" fn(frame_token: *const c_void) -> i32 =
                unsafe { std::mem::transmute_copy(&fn_ptr) };
            unsafe { sleep_fn(core::ptr::null()) == 0 }
        }

        pub fn set_reflex_marker(&self, marker: u32, frame_id: u64) -> bool {
            let Some(ref syms) = self.symbols else {
                return false;
            };
            if !self.status.reflex_supported {
                return false;
            }
            let mut fn_ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                (syms.sl_get_feature_function)(
                    SL_FEATURE_REFLEX,
                    b"slReflexSetMarker\0".as_ptr(),
                    &mut fn_ptr,
                )
            };
            if rc != 0 || fn_ptr.is_null() {
                return false;
            }
            let marker_fn: unsafe extern "C" fn(marker: u32, frame_token: *const c_void) -> i32 =
                unsafe { std::mem::transmute_copy(&fn_ptr) };
            let _ = frame_id;
            unsafe { marker_fn(marker, core::ptr::null()) == 0 }
        }

        pub fn configure_dlssg(&self, _opts: &SlDlssgOptions) -> bool {
            let Some(ref syms) = self.symbols else {
                return false;
            };
            if !self.status.dlss_fg_supported {
                return false;
            }
            let mut fn_ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                (syms.sl_get_feature_function)(
                    SL_FEATURE_DLSS_G,
                    b"slDLSSGSetOptions\0".as_ptr(),
                    &mut fn_ptr,
                )
            };
            if rc != 0 || fn_ptr.is_null() {
                return false;
            }
            let set_opts: unsafe extern "C" fn(
                viewport: *const u32,
                opts: *const SlDlssgOptions,
            ) -> i32 = unsafe { std::mem::transmute_copy(&fn_ptr) };
            let vp = 0u32;
            unsafe { set_opts(&vp, _opts) == 0 }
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
            if let Some(ref syms) = self.symbols
                && self.status.initialized
            {
                let _ = unsafe { (syms.sl_shutdown)() };
                self.status.initialized = false;
                self.status.d3d12_device_bound = false;
                self.status.dlss_sr_supported = false;
                self.status.dlss_rr_supported = false;
                self.status.dlss_fg_supported = false;
                self.status.reflex_supported = false;
            }
            self.symbols = None;
            if !self.module.is_null() {
                let _ = unsafe { FreeLibrary(self.module) };
                self.module = core::ptr::null_mut();
                self.status.interposer_loaded = false;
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

        pub fn configure_dlss(&self, _opts: &SlDlssOptions) -> bool {
            false
        }

        pub fn configure_dlss_rr(&self, _opts: &SlDlssdOptions) -> bool {
            false
        }

        pub fn configure_reflex(&self, _opts: &SlReflexOptions) -> bool {
            false
        }

        pub fn reflex_sleep(&self) -> bool {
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
