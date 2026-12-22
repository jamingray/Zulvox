//! Honest NVIDIA hardware, DXR 1.1, and Streamline/NGX DLL probing.
//!
//! Uses zero-dependency Windows `LoadLibraryW` / `FreeLibrary` probing (immediately freeing
//! handles so zero DLL locks are held). Never fakes DLSS, Reflex SDK, or DLSS-G support.

use zulvox_contract::{
    GraphicsCapabilities, GraphicsSettings, LowLatencyMode, RayTracingMode, UpscalerMode,
};

use crate::streamline::StreamlineBridgeStatus;

/// Result of probing the GPU adapter and optional NVIDIA Streamline/NGX runtime DLLs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaProbeReport {
    pub adapter_name: String,
    pub backend_name: String,
    pub vendor_id: u32,
    pub vendor_name: String,
    pub is_nvidia: bool,
    pub streamline_interposer: bool,
    pub dlss_sr: bool,
    pub dlss_rr: bool,
    pub dlss_fg: bool,
    pub reflex_sdk: bool,
}

/// Maps a PCI vendor ID to a human-readable GPU vendor name.
pub fn vendor_name_from_id(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x10DE => "NVIDIA",
        0x1002 => "AMD",
        0x8086 => "Intel",
        _ => "Other",
    }
}

/// Probes adapter vendor metadata and optional Streamline / NGX DLLs on disk.
pub fn probe_nvidia(info: &wgpu::AdapterInfo) -> NvidiaProbeReport {
    let vendor_name = vendor_name_from_id(info.vendor).to_string();
    let is_nvidia = info.vendor == 0x10DE;
    let (streamline_interposer, dlss_sr, dlss_rr, dlss_fg, reflex_sdk) = probe_streamline_dlls();
    NvidiaProbeReport {
        adapter_name: info.name.clone(),
        backend_name: format!("{:?}", info.backend),
        vendor_id: info.vendor,
        vendor_name,
        is_nvidia,
        streamline_interposer,
        dlss_sr,
        dlss_rr,
        dlss_fg,
        reflex_sdk,
    }
}

#[cfg(target_os = "windows")]
fn probe_streamline_dlls() -> (bool, bool, bool, bool, bool) {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut core::ffi::c_void;
        fn FreeLibrary(h_lib_module: *mut core::ffi::c_void) -> i32;
    }

    let _silence = crate::streamline::stdout_guard::StdoutSilencer::enter();
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(custom) = std::env::var("ZULVOX_STREAMLINE_DIR")
        && !custom.trim().is_empty()
    {
        search_dirs.push(PathBuf::from(custom));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        search_dirs.push(dir.to_path_buf());
        search_dirs.push(dir.join("streamline"));
    }
    search_dirs.push(PathBuf::from(r"C:\Windows\System32"));

    let can_load_any = |names: &[&str]| -> bool {
        for dir in &search_dirs {
            for name in names {
                let candidate = dir.join(name);
                if !candidate.is_file() {
                    continue;
                }
                let wide: Vec<u16> = OsStr::new(&candidate)
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();
                // SAFETY: `wide` is a valid NUL-terminated UTF-16 path; non-null handles are
                // immediately released via `FreeLibrary`.
                unsafe {
                    let handle = LoadLibraryW(wide.as_ptr());
                    if !handle.is_null() {
                        let _ = FreeLibrary(handle);
                        return true;
                    }
                }
            }
        }
        false
    };

    (
        can_load_any(&["sl.interposer.dll"]),
        can_load_any(&["sl.dlss.dll", "nvngx_dlss.dll"]),
        can_load_any(&["sl.dlss_d.dll", "nvngx_dlssd.dll"]),
        can_load_any(&["sl.dlss_g.dll", "nvngx_dlssg.dll"]),
        can_load_any(&["sl.reflex.dll"]),
    )
}

#[cfg(not(target_os = "windows"))]
fn probe_streamline_dlls() -> (bool, bool, bool, bool, bool) {
    (false, false, false, false, false)
}

/// Computes an honest [`GraphicsCapabilities`] summary combining hardware support, DLL probe
/// results, and the currently requested graphics/DXR settings.
pub fn resolve_capabilities(
    probe: &NvidiaProbeReport,
    dxr_inline_rt: bool,
    active_settings: Option<&GraphicsSettings>,
    scene_dxr_mode: Option<RayTracingMode>,
) -> GraphicsCapabilities {
    resolve_capabilities_with_bridge(probe, dxr_inline_rt, active_settings, scene_dxr_mode, None)
}

/// Computes an honest [`GraphicsCapabilities`] summary including optional live Streamline bridge status.
pub fn resolve_capabilities_with_bridge(
    probe: &NvidiaProbeReport,
    dxr_inline_rt: bool,
    active_settings: Option<&GraphicsSettings>,
    scene_dxr_mode: Option<RayTracingMode>,
    bridge: Option<&StreamlineBridgeStatus>,
) -> GraphicsCapabilities {
    let mut notes = Vec::new();
    let sl_compiled = bridge
        .map(|b| b.bridge_compiled)
        .unwrap_or(cfg!(feature = "nvidia-streamline"));
    let sl_loaded = bridge.is_some_and(|b| b.interposer_loaded) || probe.streamline_interposer;
    let dlss_sr_live = bridge.is_some_and(|b| b.dlss_sr_supported);
    let dlss_rr_live = bridge.is_some_and(|b| b.dlss_rr_supported);
    let dlss_fg_live = bridge.is_some_and(|b| b.dlss_fg_supported);
    let reflex_live = bridge.is_some_and(|b| b.reflex_supported);

    if !dxr_inline_rt {
        notes.push(
            "Adapter/backend does not expose EXPERIMENTAL_RAY_QUERY; hardware DXR 1.1 is unavailable."
                .to_string(),
        );
    }
    if probe.is_nvidia && !sl_loaded {
        notes.push(
            "Streamline interposer (sl.interposer.dll) not found; DLSS/Reflex/DLSS-G use built-in engine fallbacks."
                .to_string(),
        );
    }
    if let Some(b) = bridge
        && b.initialized
    {
        if let Some(ref v) = b.dlss_sr_version {
            notes.push(format!("Streamline DLSS SR version: {v}"));
        }
        if let Some(ref v) = b.dlss_rr_version {
            notes.push(format!("Streamline DLSS RR version: {v}"));
        }
        if let Some(ref v) = b.dlss_fg_version {
            notes.push(format!("Streamline DLSS-G version: {v}"));
        }
        if let Some(ref v) = b.reflex_version {
            notes.push(format!("Streamline Reflex version: {v}"));
        }
        for diag in &b.feature_diagnostics {
            notes.push(format!("Streamline feature note: {diag}"));
        }
    } else if let Some(b) = bridge
        && let Some(ref err) = b.last_error
        && !b.initialized
    {
        notes.push(format!("Streamline bridge inactive: {err}"));
    }

    let req_upscaler = active_settings
        .map(|s| s.upscaler)
        .unwrap_or(UpscalerMode::Off);
    let dlss_sr_active = bridge.is_some_and(|b| b.dlss_sr_active);
    let dlss_rr_active = bridge.is_some_and(|b| b.dlss_rr_active);
    let dlss_fg_active = bridge.is_some_and(|b| b.dlss_fg_proxy_active && b.dlss_fg_status == 0);
    let active_upscaler = match req_upscaler {
        UpscalerMode::Off => "Off".to_string(),
        UpscalerMode::Tsr => "TSR (Built-in Temporal + RCAS)".to_string(),
        UpscalerMode::Dlss => {
            if dlss_rr_active {
                "NVIDIA DLSS-RR (Streamline 2.x)".to_string()
            } else if dlss_sr_active {
                "NVIDIA DLSS SR (Streamline 2.x)".to_string()
            } else if dlss_sr_live {
                notes.push(
                    "DLSS SR is supported via Streamline 2.x; active frame fell back to TSR."
                        .to_string(),
                );
                "NVIDIA DLSS SR (Streamline 2.x; standby)".to_string()
            } else if sl_loaded && probe.dlss_sr {
                notes.push(
                    "Streamline DLSS SR DLLs detected, using built-in TSR because the live Streamline bridge is not initialized."
                        .to_string(),
                );
                "TSR (Streamline DLSS DLLs found; bridge inactive)".to_string()
            } else {
                notes.push(
                    "DLSS requested without sl.interposer.dll + sl.dlss.dll/nvngx_dlss.dll; falling back to built-in TSR."
                        .to_string(),
                );
                "TSR (DLSS fallback)".to_string()
            }
        }
    };

    let req_rt = active_settings
        .map(|s| s.ray_tracing)
        .or(scene_dxr_mode)
        .unwrap_or(RayTracingMode::Off);
    let active_ray_tracing = match (req_rt, dxr_inline_rt) {
        (RayTracingMode::Off, _) => "Off".to_string(),
        (_, false) => {
            notes.push(
                "Ray tracing mode requested on non-DXR device; falling back to raster/voxel path."
                    .to_string(),
            );
            "Software Fallback (no DXR 1.1)".to_string()
        }
        (RayTracingMode::Shadows, true) => "DXR 1.1 Shadows".to_string(),
        (RayTracingMode::Reflections, true) => "DXR 1.1 Reflections".to_string(),
        (RayTracingMode::RtxLighting, true) => "DXR 1.1 RTX Lighting".to_string(),
        (RayTracingMode::PathTracing, true) => {
            if dlss_rr_active || (req_upscaler == UpscalerMode::Dlss && dlss_rr_live) {
                "DXR 1.1 Path Tracing (DLSS-RR)".to_string()
            } else if active_settings.is_some_and(|s| s.ray_tracing == RayTracingMode::PathTracing)
            {
                "DXR 1.1 Path Tracing (SVGF)".to_string()
            } else {
                "DXR 1.1 Path Tracing".to_string()
            }
        }
    };

    let req_ll = active_settings
        .map(|s| s.low_latency)
        .unwrap_or(LowLatencyMode::Off);
    let active_low_latency = match req_ll {
        LowLatencyMode::Off => "Off".to_string(),
        LowLatencyMode::On => {
            if reflex_live {
                "NVIDIA Reflex (On; Streamline 2.x)".to_string()
            } else if probe.reflex_sdk {
                notes.push(
                    "sl.reflex.dll detected; active frame pacer uses engine queue-depth-1 because Streamline Reflex bridge is inactive."
                        .to_string(),
                );
                "Engine Queue-Depth-1 Pacer (On; Reflex DLL detected)".to_string()
            } else {
                notes.push(
                    "Reflex SDK (sl.reflex.dll) unavailable; using engine queue-depth-1 pacing."
                        .to_string(),
                );
                "Engine Queue-Depth-1 Pacer (On)".to_string()
            }
        }
        LowLatencyMode::Boost => {
            if reflex_live {
                "NVIDIA Reflex (Boost; Streamline 2.x)".to_string()
            } else if probe.reflex_sdk {
                notes.push(
                    "sl.reflex.dll detected; active frame pacer uses engine wait-idle because Streamline Reflex bridge is inactive."
                        .to_string(),
                );
                "Engine Wait-Idle Pacer (Boost; Reflex DLL detected)".to_string()
            } else {
                notes.push(
                    "Reflex SDK (sl.reflex.dll) unavailable; using engine wait-idle pacing."
                        .to_string(),
                );
                "Engine Wait-Idle Pacer (Boost)".to_string()
            }
        }
    };

    let req_fg = active_settings.is_some_and(|s| s.frame_gen);
    let active_frame_gen = if !req_fg {
        "Off".to_string()
    } else if dlss_fg_active {
        "NVIDIA DLSS-G 2x (Streamline 2.x)".to_string()
    } else if dlss_fg_live && bridge.is_some_and(|b| b.dlss_fg_proxy_active) {
        let code = bridge.map_or(0, |b| b.dlss_fg_status);
        notes.push(format!(
            "DLSS-G swapchain proxy active, waiting/status flags = {code:#x}."
        ));
        format!("NVIDIA DLSS-G (standby {code:#x})")
    } else if dlss_fg_live {
        notes.push(
            "DLSS-G is supported by Streamline 2.x; requires an active native DXGI swapchain proxy window (suspended in offscreen/editor mode)."
                .to_string(),
        );
        "Off (DLSS-G ready; window proxy required)".to_string()
    } else if sl_loaded && probe.dlss_fg {
        notes.push(
            "Streamline DLSS-G DLLs detected; frame generation remains Off while Streamline bridge is inactive."
                .to_string(),
        );
        "Off (Streamline DLLs detected; bridge inactive)".to_string()
    } else {
        notes.push(
            "Frame Generation requires Streamline sl.interposer.dll + sl.dlss_g.dll/nvngx_dlssg.dll and active Streamline bridge."
                .to_string(),
        );
        "Off (requires Streamline sl.dlss_g.dll + v1.6 hook)".to_string()
    };

    GraphicsCapabilities {
        adapter: probe.adapter_name.clone(),
        backend: probe.backend_name.clone(),
        vendor_id: probe.vendor_id,
        vendor_name: probe.vendor_name.clone(),
        is_nvidia: probe.is_nvidia,
        dxr_inline_rt,
        streamline_interposer: sl_loaded,
        streamline_bridge_compiled: sl_compiled,
        dlss_sr_available: probe.dlss_sr || dlss_sr_live,
        dlss_rr_available: probe.dlss_rr || dlss_rr_live,
        dlss_fg_available: probe.dlss_fg || dlss_fg_live,
        reflex_sdk_available: probe.reflex_sdk || reflex_live,
        active_upscaler,
        active_ray_tracing,
        active_low_latency,
        active_frame_gen,
        notes,
    }
}
