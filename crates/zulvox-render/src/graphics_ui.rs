//! In-game declarative `UiDocument` graphics settings overlay and `settings.json` persistence.

use std::path::{Path, PathBuf};

use zulvox_contract::storage::{
    DEFAULT_APPLICATION_ID, StoragePaths, StorageReadError, atomic_replace_file,
    read_with_backup_fallback, validate_application_id, write_durable_with_backup,
};
use zulvox_contract::{
    AntiAliasingMode, GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings,
    LowLatencyMode, PresentMode, ProjectUiConfig, RayTracingMode, SCHEMA_VERSION, SceneDocument,
    SettingsDocument, ShadowQuality, UiDocument, UiNode, UiNodeKind, UiScaleMode, UiStyle,
    UpscalerMode, UpscalerQuality, WindowMode, parse_manifest_json,
};
use zulvox_ui::AccessibilitySettings;

use crate::input_routing::{InputDeviceId, InputRoutingSettings};

pub const SETTINGS_ROW_COUNT: usize = 19;
pub const A11Y_INPUT_ROW_COUNT: usize = 15;

pub const DISPLAY_RESOLUTION_PRESETS: &[(u32, u32)] = &[
    (1280, 720),
    (1600, 900),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
];

pub const RENDER_RESOLUTION_PRESETS: &[Option<(u32, u32)>] = &[
    None,
    Some((960, 540)),
    Some((1280, 720)),
    Some((1600, 900)),
    Some((1920, 1080)),
    Some((2560, 1440)),
    Some((3840, 2160)),
];

/// Supported UI scale presets for the Settings overlay (`None` = Auto / follow DPI or `ui.scaleMode`).
pub const UI_SCALE_PRESETS: &[Option<f32>] = &[
    None,
    Some(0.75),
    Some(1.0),
    Some(1.25),
    Some(1.5),
    Some(1.75),
    Some(2.0),
    Some(2.5),
    Some(3.0),
];

/// Computes the effective logical UI scale factor from user override, project `ui.scaleMode`,
/// physical viewport height, and OS/window DPI `scale_factor`.
pub fn compute_effective_ui_scale(
    phys_height: u32,
    window_scale_factor: f64,
    ui_config: &ProjectUiConfig,
    user_override: Option<f32>,
) -> f32 {
    if let Some(s) = user_override
        && s.is_finite()
        && s > 0.0
    {
        return s.clamp(0.5, 4.0);
    }
    match ui_config.scale_mode {
        UiScaleMode::Dpi => {
            if window_scale_factor.is_finite() && window_scale_factor > 0.0 {
                (window_scale_factor as f32).clamp(0.5, 4.0)
            } else {
                1.0
            }
        }
        UiScaleMode::ReferenceHeight => {
            let ref_h = ui_config.reference_height.unwrap_or(720).max(240) as f32;
            (phys_height.max(1) as f32 / ref_h).clamp(0.5, 4.0)
        }
        UiScaleMode::Physical => 1.0,
    }
}

/// Derives initial overlay [`GraphicsSettings`] matching a scene's configured environment.
pub fn graphics_settings_from_scene(scene: &SceneDocument) -> GraphicsSettings {
    graphics_settings_from_scene_with_profile(scene, None)
}

/// Derives initial overlay [`GraphicsSettings`] matching a scene's configured environment and
/// project render profile (`"standard"` vs `"hd"`).
pub fn graphics_settings_from_scene_with_profile(
    scene: &SceneDocument,
    profile: Option<&str>,
) -> GraphicsSettings {
    let is_standard = profile.is_some_and(|p| p.eq_ignore_ascii_case("standard"));
    let mut settings = if let Some(env) = scene.meta.environment.as_ref() {
        let dxr = if is_standard {
            None
        } else {
            env.dxr.as_ref().filter(|d| d.enabled)
        };
        let mut s = if dxr.is_some() {
            GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra)
        } else {
            GraphicsSettings::default()
        };
        if let Some(d) = dxr {
            s.ray_tracing = d.mode;
            s.upscaler = UpscalerMode::Off;
            s.upscaler_quality = UpscalerQuality::Native;
            s.render_scale = 1.0;
        }
        if let Some(ref sh) = env.shadows {
            s.shadow_quality = if !sh.enabled {
                ShadowQuality::Off
            } else if sh.resolution <= 512 {
                ShadowQuality::Low
            } else if sh.resolution <= 1024 {
                ShadowQuality::Medium
            } else if dxr.is_some() {
                ShadowQuality::Ultra
            } else {
                ShadowQuality::High
            };
        }
        if let Some(ref pfx) = env.post_fx {
            s.bloom = pfx.bloom.as_ref().is_some_and(|b| b.enabled);
            s.ssao = pfx.ssao.as_ref().is_some_and(|x| x.enabled);
            s.ssr = pfx.ssr.as_ref().is_some_and(|x| x.enabled);
            s.dof = pfx.dof.as_ref().is_some_and(|d| d.enabled);
            s.motion_blur = pfx.motion_blur.as_ref().is_some_and(|m| m.enabled);
        }
        s.volumetric_clouds = env.clouds.as_ref().is_some_and(|c| c.enabled);
        s.ocean = env.ocean.as_ref().is_some_and(|o| o.enabled);
        s
    } else {
        GraphicsSettings::default()
    };

    if is_standard {
        settings.ray_tracing = RayTracingMode::Off;
        settings.ssao = false;
        settings.ssr = false;
        settings.bloom = false;
        settings.dof = false;
        settings.volumetric_clouds = false;
        settings.ocean = false;
        settings.motion_blur = false;
    }

    settings.sync_quality_preset();
    settings
}

/// Active tab/page inside the `[F10]` overlay modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverlayPage {
    #[default]
    Graphics,
    AccessibilityInput,
}

/// State of the in-game `[F10]` Graphics Settings overlay modal.
#[derive(Debug, Clone)]
pub struct GraphicsOverlayState {
    pub open: bool,
    pub page: OverlayPage,
    pub selected_row: usize,
    pub settings: GraphicsSettings,
    pub ui_scale: Option<f32>,
    pub effective_ui_scale: f32,
    pub window_mode: WindowMode,
    pub window_width: u32,
    pub window_height: u32,
    pub accessibility: AccessibilitySettings,
    pub input_routing: InputRoutingSettings,
    pub status_message: Option<String>,
    pub dirty: bool,
}

impl Default for GraphicsOverlayState {
    fn default() -> Self {
        Self {
            open: false,
            page: OverlayPage::Graphics,
            selected_row: 0,
            settings: GraphicsSettings::default(),
            ui_scale: None,
            effective_ui_scale: 1.0,
            window_mode: WindowMode::Windowed,
            window_width: 1280,
            window_height: 720,
            accessibility: AccessibilitySettings::default(),
            input_routing: InputRoutingSettings::default(),
            status_message: None,
            dirty: false,
        }
    }
}

impl GraphicsOverlayState {
    /// Writes graphics, display, accessibility, and input-routing state back into `doc`
    /// while preserving the frozen `v3.4.0` `SettingsDocument` schema (`custom` extensions).
    pub fn apply_to_settings_document(&self, doc: &mut SettingsDocument) {
        let mut a11y = self.accessibility.clone().normalized();
        a11y.ui_scale_override = self
            .ui_scale
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(|s| s.clamp(0.5, 4.0));
        doc.graphics = Some(self.settings.clone());
        doc.present_mode = self.settings.present_mode;
        doc.ui_scale = a11y.ui_scale_override;
        doc.window_mode = self.window_mode;
        doc.width = self.window_width;
        doc.height = self.window_height;
        a11y.apply_to_settings_doc(doc);
        if a11y.ui_scale_override.is_none() {
            doc.ui_scale = None;
        }
        self.input_routing.apply_to_settings_document(doc);
    }
}

/// Outcome returned after handling an overlay UI click or key press.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayOutcome {
    None,
    Changed,
    Save,
    Close,
    Quit,
}

/// Keyboard navigation inputs accepted by the graphics settings overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayKey {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Escape,
    F10,
}

fn preset_label(p: GraphicsQualityPreset) -> &'static str {
    match p {
        GraphicsQualityPreset::Low => "Low",
        GraphicsQualityPreset::Medium => "Medium",
        GraphicsQualityPreset::High => "High",
        GraphicsQualityPreset::Ultra => "Ultra",
        GraphicsQualityPreset::Custom => "Custom",
    }
}

fn upscaler_label(u: UpscalerMode, caps: &GraphicsCapabilities) -> String {
    match u {
        UpscalerMode::Off => "Off".to_string(),
        UpscalerMode::Tsr => "TSR".to_string(),
        UpscalerMode::Dlss => {
            if caps.active_upscaler.starts_with("NVIDIA DLSS-RR") {
                "DLSS-RR (Active)".to_string()
            } else if caps.active_upscaler.starts_with("NVIDIA DLSS SR")
                && !caps.active_upscaler.contains("standby")
            {
                "DLSS SR (Active)".to_string()
            } else if caps.streamline_bridge_compiled
                && caps.streamline_interposer
                && caps.dlss_sr_available
            {
                "DLSS (SDK Ready)".to_string()
            } else if caps.streamline_interposer && caps.dlss_sr_available {
                "DLSS -> TSR (Stub Build)".to_string()
            } else {
                "DLSS -> TSR Fallback".to_string()
            }
        }
    }
}

fn upscaler_quality_label(q: UpscalerQuality) -> &'static str {
    match q {
        UpscalerQuality::Performance => "Perf 50%",
        UpscalerQuality::Balanced => "Bal 58%",
        UpscalerQuality::Quality => "Qual 67%",
        UpscalerQuality::UltraQuality => "U.Qual 77%",
        UpscalerQuality::Native => "Native 100%",
    }
}

fn rt_label(m: RayTracingMode, caps: &GraphicsCapabilities) -> String {
    let base = match m {
        RayTracingMode::Off => return "Off".to_string(),
        RayTracingMode::Shadows => "Shadows",
        RayTracingMode::Reflections => "Reflections",
        RayTracingMode::RtxLighting => "RTX Lighting",
        RayTracingMode::PathTracing => "Path Tracing",
    };
    if caps.dxr_inline_rt {
        format!("{base} (DXR 1.1)")
    } else {
        format!("{base} (no DXR 1.1)")
    }
}

fn shadow_label(q: ShadowQuality) -> &'static str {
    match q {
        ShadowQuality::Off => "Off",
        ShadowQuality::Low => "Low",
        ShadowQuality::Medium => "Medium",
        ShadowQuality::High => "High",
        ShadowQuality::Ultra => "Ultra",
    }
}

fn low_latency_label(m: LowLatencyMode, caps: &GraphicsCapabilities) -> String {
    match m {
        LowLatencyMode::Off => "Off".to_string(),
        LowLatencyMode::On => {
            if caps.streamline_bridge_compiled
                && caps.streamline_interposer
                && caps.reflex_sdk_available
            {
                "On (NVIDIA Reflex)".to_string()
            } else if caps.reflex_sdk_available {
                "On (Queue-1; Reflex DLL)".to_string()
            } else {
                "On (Engine Queue-1)".to_string()
            }
        }
        LowLatencyMode::Boost => {
            if caps.streamline_bridge_compiled
                && caps.streamline_interposer
                && caps.reflex_sdk_available
            {
                "Boost (NVIDIA Reflex)".to_string()
            } else if caps.reflex_sdk_available {
                "Boost (Wait-Idle; Reflex DLL)".to_string()
            } else {
                "Boost (Engine Wait-Idle)".to_string()
            }
        }
    }
}

fn present_mode_label(p: PresentMode) -> &'static str {
    match p {
        PresentMode::Vsync => "VSync",
        PresentMode::Mailbox => "Mailbox",
        PresentMode::Immediate => "Immediate",
    }
}

fn row_label_and_value(
    row: usize,
    state: &GraphicsOverlayState,
    caps: &GraphicsCapabilities,
) -> (&'static str, String) {
    let settings = &state.settings;
    match row {
        0 => (
            "Quality Preset",
            preset_label(settings.quality_preset).to_string(),
        ),
        1 => ("Upscaler", upscaler_label(settings.upscaler, caps)),
        2 => (
            "Upscaler Quality",
            if settings.render_width.is_some() && settings.render_height.is_some() {
                "N/A (Fixed Render Res)".to_string()
            } else if settings.upscaler == UpscalerMode::Off {
                "N/A (Upscaler Off)".to_string()
            } else {
                upscaler_quality_label(settings.upscaler_quality).to_string()
            },
        ),
        3 => ("Ray Tracing (DXR)", rt_label(settings.ray_tracing, caps)),
        4 => (
            "Shadow Quality",
            shadow_label(settings.shadow_quality).to_string(),
        ),
        5 => ("SSAO", on_off(settings.ssao).to_string()),
        6 => ("Reflections", on_off(settings.ssr).to_string()),
        7 => ("Bloom & Post-FX", on_off(settings.bloom).to_string()),
        8 => (
            "Volumetric Clouds",
            on_off(settings.volumetric_clouds).to_string(),
        ),
        9 => ("Ocean", on_off(settings.ocean).to_string()),
        10 => (
            "DoF & Motion Blur",
            on_off(settings.dof || settings.motion_blur).to_string(),
        ),
        11 => (
            "Low Latency / Reflex",
            low_latency_label(settings.low_latency, caps),
        ),
        12 => {
            let fg_avail = caps.streamline_interposer && caps.dlss_fg_available;
            let text = if settings.frame_gen {
                if caps.active_frame_gen.starts_with("NVIDIA DLSS-G 2x") {
                    "On (DLSS-G 2x)".to_string()
                } else if caps.active_frame_gen.starts_with("NVIDIA DLSS-G") {
                    caps.active_frame_gen.clone()
                } else if caps.streamline_bridge_compiled && fg_avail {
                    "On (Window proxy req.)".to_string()
                } else if fg_avail {
                    "On -> N/A (Stub Build)".to_string()
                } else {
                    "On -> N/A (no DLL)".to_string()
                }
            } else if caps.streamline_bridge_compiled && fg_avail {
                "Off (DLSS-G Ready)".to_string()
            } else if fg_avail {
                "Off (Stub Build)".to_string()
            } else {
                "Off (N/A no DLL)".to_string()
            };
            ("Frame Generation", text)
        }
        13 => (
            "VSync / Present",
            present_mode_label(settings.present_mode).to_string(),
        ),
        14 => (
            "Anti-Aliasing",
            match settings.anti_aliasing {
                AntiAliasingMode::Off => "Off",
                AntiAliasingMode::Fxaa => "FXAA",
                AntiAliasingMode::Taa => "TAA",
            }
            .to_string(),
        ),
        15 => (
            "UI Scale",
            match state.ui_scale {
                None => format!("Auto ({:.0}%)", state.effective_ui_scale * 100.0),
                Some(s) => format!("{:.0}%", s * 100.0),
            },
        ),
        16 => (
            "Window Mode",
            match state.window_mode {
                WindowMode::Windowed => "Windowed",
                WindowMode::WindowedFullscreen => "Windowed Fullscreen",
                WindowMode::Fullscreen => "Fullscreen",
            }
            .to_string(),
        ),
        17 => (
            "Display Resolution",
            format!("{}x{}", state.window_width, state.window_height),
        ),
        18 => (
            "Render Resolution",
            match (settings.render_width, settings.render_height) {
                (Some(w), Some(h)) => format!("{w}x{h}"),
                _ => format!(
                    "Auto ({:.0}% Scale)",
                    settings.effective_render_scale() * 100.0
                ),
            },
        ),
        _ => ("", String::new()),
    }
}

fn on_off(v: bool) -> &'static str {
    if v { "On" } else { "Off" }
}

fn step_slice<T: Copy + PartialEq>(items: &[T], current: T, dir: i32) -> T {
    let idx = items.iter().position(|x| *x == current).unwrap_or(0) as i32;
    let next = (idx + dir).rem_euclid(items.len() as i32) as usize;
    items[next]
}

fn adjust_row(state: &mut GraphicsOverlayState, row: usize, dir: i32) {
    let s = &mut state.settings;
    match row {
        0 => {
            const PRESETS: [GraphicsQualityPreset; 4] = [
                GraphicsQualityPreset::Low,
                GraphicsQualityPreset::Medium,
                GraphicsQualityPreset::High,
                GraphicsQualityPreset::Ultra,
            ];
            let base = if s.quality_preset == GraphicsQualityPreset::Custom {
                GraphicsQualityPreset::High
            } else {
                s.quality_preset
            };
            let next_preset = step_slice(&PRESETS, base, dir);
            let keep_present = s.present_mode;
            *s = GraphicsSettings::from_preset(next_preset);
            s.present_mode = keep_present;
        }
        1 => {
            const MODES: [UpscalerMode; 3] =
                [UpscalerMode::Off, UpscalerMode::Tsr, UpscalerMode::Dlss];
            s.upscaler = step_slice(&MODES, s.upscaler, dir);
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        2 => {
            if (s.render_width.is_some() && s.render_height.is_some())
                || s.upscaler == UpscalerMode::Off
            {
                return;
            }
            const QUALS: [UpscalerQuality; 5] = [
                UpscalerQuality::Performance,
                UpscalerQuality::Balanced,
                UpscalerQuality::Quality,
                UpscalerQuality::UltraQuality,
                UpscalerQuality::Native,
            ];
            s.upscaler_quality = step_slice(&QUALS, s.upscaler_quality, dir);
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        3 => {
            const RT: [RayTracingMode; 5] = [
                RayTracingMode::Off,
                RayTracingMode::Shadows,
                RayTracingMode::Reflections,
                RayTracingMode::RtxLighting,
                RayTracingMode::PathTracing,
            ];
            s.ray_tracing = step_slice(&RT, s.ray_tracing, dir);
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        4 => {
            const SH: [ShadowQuality; 5] = [
                ShadowQuality::Off,
                ShadowQuality::Low,
                ShadowQuality::Medium,
                ShadowQuality::High,
                ShadowQuality::Ultra,
            ];
            s.shadow_quality = step_slice(&SH, s.shadow_quality, dir);
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        5 => {
            s.ssao = !s.ssao;
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        6 => {
            s.ssr = !s.ssr;
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        7 => {
            s.bloom = !s.bloom;
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        8 => {
            s.volumetric_clouds = !s.volumetric_clouds;
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        9 => {
            s.ocean = !s.ocean;
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        10 => {
            let next = !(s.dof || s.motion_blur);
            s.dof = next;
            s.motion_blur = next;
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        11 => {
            const LL: [LowLatencyMode; 3] = [
                LowLatencyMode::Off,
                LowLatencyMode::On,
                LowLatencyMode::Boost,
            ];
            s.low_latency = step_slice(&LL, s.low_latency, dir);
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        12 => {
            s.frame_gen = !s.frame_gen;
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        13 => {
            const PM: [PresentMode; 3] = [
                PresentMode::Vsync,
                PresentMode::Mailbox,
                PresentMode::Immediate,
            ];
            s.present_mode = step_slice(&PM, s.present_mode, dir);
        }
        14 => {
            const AA: [AntiAliasingMode; 3] = [
                AntiAliasingMode::Off,
                AntiAliasingMode::Fxaa,
                AntiAliasingMode::Taa,
            ];
            s.anti_aliasing = step_slice(&AA, s.anti_aliasing, dir);
            s.sync_quality_preset();
        }
        15 => {
            let cur_idx = match state.ui_scale {
                None => 0usize,
                Some(val) => UI_SCALE_PRESETS
                    .iter()
                    .position(|p| p.is_some_and(|x| (x - val).abs() < 0.01))
                    .unwrap_or(0),
            } as i32;
            let next_idx = (cur_idx + dir).rem_euclid(UI_SCALE_PRESETS.len() as i32) as usize;
            state.ui_scale = UI_SCALE_PRESETS[next_idx];
            state.accessibility.ui_scale_override = state.ui_scale;
        }
        16 => {
            const MODES: [WindowMode; 3] = [
                WindowMode::Windowed,
                WindowMode::WindowedFullscreen,
                WindowMode::Fullscreen,
            ];
            state.window_mode = step_slice(&MODES, state.window_mode, dir);
        }
        17 => {
            let cur = (state.window_width, state.window_height);
            let next = if let Some(idx) = DISPLAY_RESOLUTION_PRESETS.iter().position(|x| *x == cur)
            {
                let n =
                    (idx as i32 + dir).rem_euclid(DISPLAY_RESOLUTION_PRESETS.len() as i32) as usize;
                DISPLAY_RESOLUTION_PRESETS[n]
            } else if dir >= 0 {
                DISPLAY_RESOLUTION_PRESETS
                    .iter()
                    .copied()
                    .find(|(w, h)| (*w, *h) > cur)
                    .unwrap_or(DISPLAY_RESOLUTION_PRESETS[0])
            } else {
                DISPLAY_RESOLUTION_PRESETS
                    .iter()
                    .rev()
                    .copied()
                    .find(|(w, h)| (*w, *h) < cur)
                    .unwrap_or(*DISPLAY_RESOLUTION_PRESETS.last().unwrap())
            };
            state.window_width = next.0;
            state.window_height = next.1;
        }
        18 => {
            let cur = s.render_width.zip(s.render_height);
            let cur_idx = RENDER_RESOLUTION_PRESETS
                .iter()
                .position(|p| *p == cur)
                .unwrap_or(0) as i32;
            let next_idx =
                (cur_idx + dir).rem_euclid(RENDER_RESOLUTION_PRESETS.len() as i32) as usize;
            match RENDER_RESOLUTION_PRESETS[next_idx] {
                Some((rw, rh)) => {
                    s.render_width = Some(rw);
                    s.render_height = Some(rh);
                }
                None => {
                    s.render_width = None;
                    s.render_height = None;
                }
            }
            s.quality_preset = GraphicsQualityPreset::Custom;
        }
        _ => {}
    }
    if !matches!(row, 0 | 13 | 15 | 16 | 17) {
        state.settings.sync_quality_preset();
    }
    state.dirty = true;
}

fn a11y_input_row_label_and_value(
    row: usize,
    state: &GraphicsOverlayState,
) -> (&'static str, String) {
    let a = &state.accessibility;
    let r = &state.input_routing;
    let player_label = |dev: InputDeviceId| -> String {
        match r.device_assignments.get(&dev).copied() {
            Some(p) => format!("Player {}", p.min(3) + 1),
            None => "Unassigned".to_string(),
        }
    };
    match row {
        0 => ("High Contrast", on_off(a.high_contrast).to_string()),
        1 => ("Reduced Motion", on_off(a.reduced_motion).to_string()),
        2 => (
            "Focus Ring Visible",
            on_off(a.focus_ring_visible).to_string(),
        ),
        3 => (
            "UI Scale",
            match state.ui_scale {
                None => format!("Auto ({:.0}%)", state.effective_ui_scale * 100.0),
                Some(s) => format!("{:.0}%", s * 100.0),
            },
        ),
        4 => (
            "Stick Deadzone",
            format!("{:.0}%", r.stick_deadzone * 100.0),
        ),
        5 => (
            "Trigger Threshold",
            format!("{:.0}%", r.trigger_threshold * 100.0),
        ),
        6 => ("Invert Move X", on_off(r.invert_move_x).to_string()),
        7 => ("Invert Move Y", on_off(r.invert_move_y).to_string()),
        8 => ("Invert Look X", on_off(r.invert_look_x).to_string()),
        9 => ("Invert Look Y", on_off(r.invert_look_y).to_string()),
        10 => (
            "Keyboard/Mouse Assign",
            player_label(InputDeviceId::KeyboardMouse),
        ),
        11 => ("Gamepad 1 Assign", player_label(InputDeviceId::Gamepad(0))),
        12 => ("Gamepad 2 Assign", player_label(InputDeviceId::Gamepad(1))),
        13 => ("Gamepad 3 Assign", player_label(InputDeviceId::Gamepad(2))),
        14 => ("Gamepad 4 Assign", player_label(InputDeviceId::Gamepad(3))),
        _ => ("", String::new()),
    }
}

fn cycle_device_player(
    map: &mut std::collections::BTreeMap<InputDeviceId, u8>,
    dev: InputDeviceId,
    dir: i32,
) {
    let opts: [Option<u8>; 5] = [Some(0), Some(1), Some(2), Some(3), None];
    let cur = map.get(&dev).copied().map(|p| p.min(3));
    let idx = opts.iter().position(|o| *o == cur).unwrap_or(0) as i32;
    let next = opts[(idx + dir).rem_euclid(opts.len() as i32) as usize];
    match next {
        Some(p) => {
            map.insert(dev, p);
        }
        None => {
            map.remove(&dev);
        }
    }
}

fn adjust_a11y_input_row(state: &mut GraphicsOverlayState, row: usize, dir: i32) {
    match row {
        0 => state.accessibility.high_contrast = !state.accessibility.high_contrast,
        1 => state.accessibility.reduced_motion = !state.accessibility.reduced_motion,
        2 => state.accessibility.focus_ring_visible = !state.accessibility.focus_ring_visible,
        3 => {
            let cur_idx = match state.ui_scale {
                None => 0usize,
                Some(val) => UI_SCALE_PRESETS
                    .iter()
                    .position(|p| p.is_some_and(|x| (x - val).abs() < 0.01))
                    .unwrap_or(0),
            } as i32;
            let next_idx = (cur_idx + dir).rem_euclid(UI_SCALE_PRESETS.len() as i32) as usize;
            state.ui_scale = UI_SCALE_PRESETS[next_idx];
            state.accessibility.ui_scale_override = state.ui_scale;
        }
        4 => {
            let step = 0.05 * dir.signum() as f32;
            state.input_routing.stick_deadzone =
                ((state.input_routing.stick_deadzone + step) * 20.0).round() / 20.0;
            state.input_routing.stick_deadzone =
                state.input_routing.stick_deadzone.clamp(0.05, 0.60);
        }
        5 => {
            let step = 0.05 * dir.signum() as f32;
            state.input_routing.trigger_threshold =
                ((state.input_routing.trigger_threshold + step) * 20.0).round() / 20.0;
            state.input_routing.trigger_threshold =
                state.input_routing.trigger_threshold.clamp(0.05, 0.90);
        }
        6 => state.input_routing.invert_move_x = !state.input_routing.invert_move_x,
        7 => state.input_routing.invert_move_y = !state.input_routing.invert_move_y,
        8 => state.input_routing.invert_look_x = !state.input_routing.invert_look_x,
        9 => state.input_routing.invert_look_y = !state.input_routing.invert_look_y,
        10 => cycle_device_player(
            &mut state.input_routing.device_assignments,
            InputDeviceId::KeyboardMouse,
            dir,
        ),
        11 => cycle_device_player(
            &mut state.input_routing.device_assignments,
            InputDeviceId::Gamepad(0),
            dir,
        ),
        12 => cycle_device_player(
            &mut state.input_routing.device_assignments,
            InputDeviceId::Gamepad(1),
            dir,
        ),
        13 => cycle_device_player(
            &mut state.input_routing.device_assignments,
            InputDeviceId::Gamepad(2),
            dir,
        ),
        14 => cycle_device_player(
            &mut state.input_routing.device_assignments,
            InputDeviceId::Gamepad(3),
            dir,
        ),
        _ => {}
    }
    state.dirty = true;
}

/// Builds the declarative `UiDocument` for either the collapsed `[F10] Graphics` button or the
/// expanded dark-slate modal containing all 19 graphics settings rows (or the Accessibility & Input tab).
pub fn build_settings_overlay_doc(
    state: &GraphicsOverlayState,
    caps: &GraphicsCapabilities,
) -> UiDocument {
    if !state.open {
        return UiDocument {
            schema_version: SCHEMA_VERSION,
            id: "gfx-overlay-collapsed".to_string(),
            name: "Graphics Button".to_string(),
            root: UiNode {
                id: "gfx_root".to_string(),
                kind: UiNodeKind::Container,
                visible: true,
                text: None,
                text_key: None,
                action: None,
                value: None,
                max: None,
                style: UiStyle {
                    display: Some("flex".to_string()),
                    width_pct: Some(100.0),
                    height_pct: Some(100.0),
                    ..UiStyle::default()
                },
                children: vec![UiNode {
                    id: "gfx_open_btn".to_string(),
                    kind: UiNodeKind::Button,
                    visible: true,
                    text: Some("[F10] Graphics".to_string()),
                    text_key: None,
                    action: Some("gfx-open".to_string()),
                    value: None,
                    max: None,
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        top: Some(12.0),
                        right: Some(12.0),
                        width: Some(152.0),
                        height: Some(30.0),
                        font_size: Some(12.0),
                        background: Some("#0f172ae6".to_string()),
                        border_color: Some("#38bdf8".to_string()),
                        border_width: Some(1.0),
                        border_radius: Some(6.0),
                        color: Some("#f8fafc".to_string()),
                        ..UiStyle::default()
                    },
                    children: Vec::new(),
                    ..UiNode::default()
                }],
                ..UiNode::default()
            },
        };
    }

    let dxr_tag = if caps.dxr_inline_rt { "ON" } else { "OFF" };
    let sl_tag = if !caps.streamline_bridge_compiled {
        "Stub Build"
    } else if caps.streamline_interposer && caps.dlss_sr_available {
        "Ready"
    } else {
        "Fallback"
    };
    let subtitle = format!(
        "{} | DXR 1.1: {} | Streamline: {}",
        caps.adapter, dxr_tag, sl_tag
    );

    let row_count = match state.page {
        OverlayPage::Graphics => SETTINGS_ROW_COUNT,
        OverlayPage::AccessibilityInput => A11Y_INPUT_ROW_COUNT,
    };
    let mut children = Vec::with_capacity(row_count + 4);
    children.push(UiNode {
        id: "gfx_header".to_string(),
        kind: UiNodeKind::Text,
        visible: true,
        text: Some(
            match state.page {
                OverlayPage::Graphics => "GRAPHICS SETTINGS",
                OverlayPage::AccessibilityInput => "ACCESSIBILITY & INPUT ROUTING",
            }
            .to_string(),
        ),
        text_key: None,
        action: None,
        value: None,
        max: None,
        style: UiStyle {
            width: Some(720.0),
            height: Some(20.0),
            font_size: Some(16.0),
            color: Some("#38bdf8".to_string()),
            ..UiStyle::default()
        },
        children: Vec::new(),
        ..UiNode::default()
    });
    children.push(UiNode {
        id: "gfx_subtitle".to_string(),
        kind: UiNodeKind::Text,
        visible: true,
        text: Some(subtitle),
        text_key: None,
        action: None,
        value: None,
        max: None,
        style: UiStyle {
            width: Some(720.0),
            height: Some(15.0),
            font_size: Some(11.0),
            color: Some("#94a3b8".to_string()),
            ..UiStyle::default()
        },
        children: Vec::new(),
        ..UiNode::default()
    });

    for row in 0..row_count {
        let selected = row == state.selected_row;
        let (label, value, id_prefix, act_prefix) = match state.page {
            OverlayPage::Graphics => {
                let (l, v) = row_label_and_value(row, state, caps);
                (l, v, "gfx_row", "gfx-row")
            }
            OverlayPage::AccessibilityInput => {
                let (l, v) = a11y_input_row_label_and_value(row, state);
                (l, v, "gfx_a11y_row", "gfx-a11y-row")
            }
        };
        let row_bg = if selected { "#1e293bf0" } else { "#0b1220b0" };
        let row_border = if selected { "#38bdf8" } else { "#1e293b" };
        children.push(UiNode {
            id: format!("{id_prefix}_{row}"),
            kind: UiNodeKind::Panel,
            visible: true,
            text: None,
            text_key: None,
            action: Some(format!("{act_prefix}-{row}-next")),
            value: None,
            max: None,
            style: UiStyle {
                direction: Some("row".to_string()),
                align_items: Some("center".to_string()),
                justify_content: Some("space-between".to_string()),
                width: Some(720.0),
                height: Some(21.0),
                padding: Some([0.0, 8.0, 0.0, 10.0]),
                gap: Some(8.0),
                background: Some(row_bg.to_string()),
                border_color: Some(row_border.to_string()),
                border_width: Some(1.0),
                border_radius: Some(5.0),
                ..UiStyle::default()
            },
            children: vec![
                UiNode {
                    id: format!("{id_prefix}_{row}_label"),
                    kind: UiNodeKind::Text,
                    visible: true,
                    text: Some(label.to_string()),
                    text_key: None,
                    action: None,
                    value: None,
                    max: None,
                    style: UiStyle {
                        width: Some(220.0),
                        height: Some(18.0),
                        font_size: Some(11.0),
                        color: Some(if selected { "#f8fafc" } else { "#cbd5e1" }.to_string()),
                        ..UiStyle::default()
                    },
                    children: Vec::new(),
                    ..UiNode::default()
                },
                UiNode {
                    id: format!("{id_prefix}_{row}_ctrl"),
                    kind: UiNodeKind::Container,
                    visible: true,
                    text: None,
                    text_key: None,
                    action: None,
                    value: None,
                    max: None,
                    style: UiStyle {
                        direction: Some("row".to_string()),
                        align_items: Some("center".to_string()),
                        gap: Some(6.0),
                        width: Some(462.0),
                        height: Some(18.0),
                        ..UiStyle::default()
                    },
                    children: vec![
                        UiNode {
                            id: format!("{id_prefix}_{row}_prev"),
                            kind: UiNodeKind::Button,
                            visible: true,
                            text: Some("<".to_string()),
                            text_key: None,
                            action: Some(format!("{act_prefix}-{row}-prev")),
                            value: None,
                            max: None,
                            style: UiStyle {
                                width: Some(28.0),
                                height: Some(18.0),
                                font_size: Some(11.0),
                                background: Some("#1e293b".to_string()),
                                border_color: Some("#475569".to_string()),
                                border_width: Some(1.0),
                                border_radius: Some(4.0),
                                color: Some("#e2e8f0".to_string()),
                                ..UiStyle::default()
                            },
                            children: Vec::new(),
                            ..UiNode::default()
                        },
                        UiNode {
                            id: format!("{id_prefix}_{row}_val"),
                            kind: UiNodeKind::Badge,
                            visible: true,
                            text: Some(value),
                            text_key: None,
                            action: Some(format!("{act_prefix}-{row}-next")),
                            value: None,
                            max: None,
                            style: UiStyle {
                                width: Some(394.0),
                                height: Some(18.0),
                                font_size: Some(11.0),
                                background: Some("#0f172a".to_string()),
                                border_color: Some(
                                    if selected { "#38bdf8" } else { "#334155" }.to_string(),
                                ),
                                border_width: Some(1.0),
                                border_radius: Some(4.0),
                                color: Some("#f1f5f9".to_string()),
                                ..UiStyle::default()
                            },
                            children: Vec::new(),
                            ..UiNode::default()
                        },
                        UiNode {
                            id: format!("{id_prefix}_{row}_next"),
                            kind: UiNodeKind::Button,
                            visible: true,
                            text: Some(">".to_string()),
                            text_key: None,
                            action: Some(format!("{act_prefix}-{row}-next")),
                            value: None,
                            max: None,
                            style: UiStyle {
                                width: Some(28.0),
                                height: Some(18.0),
                                font_size: Some(11.0),
                                background: Some("#1e293b".to_string()),
                                border_color: Some("#475569".to_string()),
                                border_width: Some(1.0),
                                border_radius: Some(4.0),
                                color: Some("#e2e8f0".to_string()),
                                ..UiStyle::default()
                            },
                            children: Vec::new(),
                            ..UiNode::default()
                        },
                    ],
                    ..UiNode::default()
                },
            ],
            ..UiNode::default()
        });
    }

    let status_text = state
        .status_message
        .as_deref()
        .unwrap_or("Up/Down select  |  Left/Right change  |  F10 or Esc close");
    children.push(UiNode {
        id: "gfx_status".to_string(),
        kind: UiNodeKind::Text,
        visible: true,
        text: Some(status_text.to_string()),
        text_key: None,
        action: None,
        value: None,
        max: None,
        style: UiStyle {
            width: Some(720.0),
            height: Some(15.0),
            font_size: Some(11.0),
            color: Some(
                if state.status_message.is_some() {
                    "#38bdf8"
                } else {
                    "#94a3b8"
                }
                .to_string(),
            ),
            ..UiStyle::default()
        },
        children: Vec::new(),
        ..UiNode::default()
    });

    let footer_btn = |id: &str, label: &str, action: &str, bg: &str, border: &str| UiNode {
        id: id.to_string(),
        kind: UiNodeKind::Button,
        visible: true,
        text: Some(label.to_string()),
        text_key: None,
        action: Some(action.to_string()),
        value: None,
        max: None,
        style: UiStyle {
            width: Some(128.0),
            height: Some(28.0),
            font_size: Some(12.0),
            background: Some(bg.to_string()),
            border_color: Some(border.to_string()),
            border_width: Some(1.0),
            border_radius: Some(5.0),
            color: Some("#f8fafc".to_string()),
            ..UiStyle::default()
        },
        children: Vec::new(),
        ..UiNode::default()
    };

    let (page_label, page_action) = match state.page {
        OverlayPage::Graphics => ("A11y / Input", "gfx-page-a11y"),
        OverlayPage::AccessibilityInput => ("Graphics", "gfx-page-graphics"),
    };

    children.push(UiNode {
        id: "gfx_footer".to_string(),
        kind: UiNodeKind::Container,
        visible: true,
        text: None,
        text_key: None,
        action: None,
        value: None,
        max: None,
        style: UiStyle {
            direction: Some("row".to_string()),
            justify_content: Some("space-between".to_string()),
            align_items: Some("center".to_string()),
            width: Some(720.0),
            height: Some(28.0),
            gap: Some(8.0),
            ..UiStyle::default()
        },
        children: vec![
            footer_btn(
                "gfx_page_btn",
                page_label,
                page_action,
                "#0f172a",
                "#38bdf8",
            ),
            footer_btn("gfx_save_btn", "Save", "gfx-save", "#0284c7", "#38bdf8"),
            footer_btn("gfx_reset_btn", "Reset", "gfx-reset", "#334155", "#64748b"),
            footer_btn("gfx_close_btn", "Resume", "gfx-close", "#1e293b", "#38bdf8"),
            footer_btn("gfx_quit_btn", "Quit", "gfx-quit", "#7f1d1d", "#ef4444"),
        ],
        ..UiNode::default()
    });

    UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "gfx-overlay-modal".to_string(),
        name: "Graphics Settings".to_string(),
        root: UiNode {
            id: "gfx_backdrop".to_string(),
            kind: UiNodeKind::Panel,
            visible: true,
            text: None,
            text_key: None,
            action: None,
            value: None,
            max: None,
            style: UiStyle {
                display: Some("flex".to_string()),
                direction: Some("column".to_string()),
                align_items: Some("center".to_string()),
                justify_content: Some("center".to_string()),
                width_pct: Some(100.0),
                height_pct: Some(100.0),
                background: Some("#050a14d4".to_string()),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "gfx_modal".to_string(),
                kind: UiNodeKind::Panel,
                visible: true,
                text: None,
                text_key: None,
                action: None,
                value: None,
                max: None,
                style: UiStyle {
                    direction: Some("column".to_string()),
                    align_items: Some("center".to_string()),
                    width: Some(760.0),
                    height: None,
                    padding: Some([10.0, 14.0, 10.0, 14.0]),
                    gap: Some(2.0),
                    background: Some("#0b1222f8".to_string()),
                    border_color: Some("#38bdf8".to_string()),
                    border_width: Some(2.0),
                    border_radius: Some(10.0),
                    ..UiStyle::default()
                },
                children,
                ..UiNode::default()
            }],
            ..UiNode::default()
        },
    }
}

/// Applies a clicked overlay button action (`gfx-open`, `gfx-close`, `gfx-save`, `gfx-reset`,
/// `gfx-quit`, `gfx-row-N-prev`, `gfx-row-N-next`, `gfx-row-N-cycle`).
pub fn apply_graphics_overlay_action(
    state: &mut GraphicsOverlayState,
    _caps: &GraphicsCapabilities,
    action: &str,
) -> OverlayOutcome {
    match action {
        "gfx-open" => {
            state.open = true;
            state.status_message = None;
            OverlayOutcome::None
        }
        "gfx-close" => {
            state.open = false;
            state.status_message = None;
            OverlayOutcome::Close
        }
        "gfx-page-a11y" => {
            state.page = OverlayPage::AccessibilityInput;
            state.selected_row = 0;
            state.status_message = None;
            OverlayOutcome::None
        }
        "gfx-page-graphics" => {
            state.page = OverlayPage::Graphics;
            state.selected_row = 0;
            state.status_message = None;
            OverlayOutcome::None
        }
        "gfx-save" => OverlayOutcome::Save,
        "gfx-reset" => {
            let keep_pm = state.settings.present_mode;
            state.settings = GraphicsSettings::default();
            state.settings.present_mode = keep_pm;
            state.ui_scale = None;
            state.accessibility = AccessibilitySettings::default();
            state.input_routing = InputRoutingSettings::default();
            state.dirty = true;
            state.status_message = Some("Reset to High preset defaults".to_string());
            OverlayOutcome::Changed
        }
        "gfx-quit" => OverlayOutcome::Quit,
        _ => {
            if let Some(rest) = action.strip_prefix("gfx-row-") {
                let mut parts = rest.split('-');
                if let (Some(idx_s), Some(op)) = (parts.next(), parts.next())
                    && let Ok(row) = idx_s.parse::<usize>()
                    && row < SETTINGS_ROW_COUNT
                {
                    state.page = OverlayPage::Graphics;
                    state.selected_row = row;
                    let dir = if op == "prev" { -1 } else { 1 };
                    adjust_row(state, row, dir);
                    state.status_message = None;
                    return OverlayOutcome::Changed;
                }
            } else if let Some(rest) = action.strip_prefix("gfx-a11y-row-") {
                let mut parts = rest.split('-');
                if let (Some(idx_s), Some(op)) = (parts.next(), parts.next())
                    && let Ok(row) = idx_s.parse::<usize>()
                    && row < A11Y_INPUT_ROW_COUNT
                {
                    state.page = OverlayPage::AccessibilityInput;
                    state.selected_row = row;
                    let dir = if op == "prev" { -1 } else { 1 };
                    adjust_a11y_input_row(state, row, dir);
                    state.status_message = None;
                    return OverlayOutcome::Changed;
                }
            }
            OverlayOutcome::None
        }
    }
}

/// Applies a keyboard navigation event to the graphics settings overlay.
pub fn apply_graphics_overlay_key(
    state: &mut GraphicsOverlayState,
    _caps: &GraphicsCapabilities,
    key: OverlayKey,
) -> OverlayOutcome {
    let row_count = match state.page {
        OverlayPage::Graphics => SETTINGS_ROW_COUNT,
        OverlayPage::AccessibilityInput => A11Y_INPUT_ROW_COUNT,
    };
    match key {
        OverlayKey::F10 => {
            state.open = !state.open;
            state.status_message = None;
            if state.open {
                OverlayOutcome::None
            } else {
                OverlayOutcome::Close
            }
        }
        OverlayKey::Escape => {
            if state.open {
                state.open = false;
                state.status_message = None;
                OverlayOutcome::Close
            } else {
                state.open = true;
                state.status_message = None;
                OverlayOutcome::None
            }
        }
        OverlayKey::Up if state.open => {
            let cur = state.selected_row.min(row_count.saturating_sub(1));
            state.selected_row = if cur == 0 { row_count - 1 } else { cur - 1 };
            OverlayOutcome::None
        }
        OverlayKey::Down if state.open => {
            state.selected_row = (state.selected_row + 1) % row_count;
            OverlayOutcome::None
        }
        OverlayKey::Left if state.open => {
            let cur = state.selected_row.min(row_count.saturating_sub(1));
            match state.page {
                OverlayPage::Graphics => adjust_row(state, cur, -1),
                OverlayPage::AccessibilityInput => adjust_a11y_input_row(state, cur, -1),
            }
            state.status_message = None;
            OverlayOutcome::Changed
        }
        OverlayKey::Right | OverlayKey::Enter if state.open => {
            let cur = state.selected_row.min(row_count.saturating_sub(1));
            match state.page {
                OverlayPage::Graphics => adjust_row(state, cur, 1),
                OverlayPage::AccessibilityInput => adjust_a11y_input_row(state, cur, 1),
            }
            state.status_message = None;
            OverlayOutcome::Changed
        }
        _ => OverlayOutcome::None,
    }
}

fn load_settings_from_file_with_backup(
    path: &Path,
) -> Result<Option<(SettingsDocument, bool)>, String> {
    match read_with_backup_fallback(path) {
        Ok((bytes, used_backup)) => match serde_json::from_slice::<SettingsDocument>(&bytes) {
            Ok(doc) => Ok(Some((doc, used_backup))),
            Err(primary_err) if !used_backup => {
                let bak = StoragePaths::backup_path(path);
                if bak.is_file() {
                    let bak_bytes = std::fs::read(&bak).map_err(|e| {
                        format!(
                            "read settings backup '{}' after schema error ({primary_err}): {e}",
                            bak.display()
                        )
                    })?;
                    serde_json::from_slice::<SettingsDocument>(&bak_bytes)
                        .map(|doc| Some((doc, true)))
                        .map_err(|bak_err| {
                            format!(
                                "settings.json failed ({primary_err}) and backup failed ({bak_err})"
                            )
                        })
                } else {
                    Err(format!("parse settings.json: {primary_err}"))
                }
            }
            Err(err) => Err(format!("parse settings backup: {err}")),
        },
        Err(StorageReadError::NotFound { .. }) => Ok(None),
        Err(err) => Err(err.to_string()),
    }
}

/// Resolves [`StoragePaths`] for graphics/user settings from `<project_root>/zulvox.project.json`
/// (`application.id` + `profile`), selecting either durable per-user OS storage or project-local
/// development storage (`.zulvox/`). Logs a warning if `application.id` uses `"dev.zulvox.game"`.
pub fn resolve_settings_storage_paths(
    project_root: &Path,
    profile: Option<&str>,
    durable_user_data: bool,
) -> Result<StoragePaths, String> {
    let manifest_path = project_root.join("zulvox.project.json");
    let app_id = if manifest_path.is_file() {
        let raw = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
        let manifest = parse_manifest_json(&raw)
            .map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
        manifest.application.id
    } else {
        DEFAULT_APPLICATION_ID.to_string()
    };

    let check = validate_application_id(&app_id).map_err(|e| e.to_string())?;
    if let Some(warning) = check.warning.as_deref() {
        tracing::warn!(app_id = %check.id, "{warning}");
    }

    if durable_user_data {
        StoragePaths::resolve(&check.id, profile, project_root, None).map_err(|e| e.to_string())
    } else {
        StoragePaths::for_dev_project(project_root, &check.id, profile).map_err(|e| e.to_string())
    }
}

/// Loads `settings.json` from `<root>/settings.json` using `.bak` recovery, surfacing corrupt
/// primary/backup errors explicitly instead of silently returning defaults.
pub fn try_load_project_settings_with_presence(
    root: Option<&Path>,
) -> Result<(SettingsDocument, bool), String> {
    let Some(dir) = root else {
        return Ok((SettingsDocument::default(), false));
    };
    let path = dir.join("settings.json");
    match load_settings_from_file_with_backup(&path)? {
        Some((doc, used_backup)) => {
            if used_backup {
                tracing::warn!(
                    path = %path.display(),
                    "recovered settings.json from .bak backup"
                );
            }
            Ok((doc, true))
        }
        None => Ok((SettingsDocument::default(), false)),
    }
}

/// Loads `<root>/settings.json` (recovering from `.bak` on corrupt primary) and reports whether
/// valid settings existed on disk.
pub fn load_project_settings_with_presence(root: Option<&Path>) -> (SettingsDocument, bool) {
    match try_load_project_settings_with_presence(root) {
        Ok(res) => res,
        Err(err) => {
            tracing::error!(error = %err, "failed to load settings.json");
            (SettingsDocument::default(), false)
        }
    }
}

/// Loads `<root>/settings.json` if present and valid (or `.bak` recoverable), otherwise returns
/// [`SettingsDocument::default`].
pub fn load_project_settings(root: Option<&Path>) -> SettingsDocument {
    load_project_settings_with_presence(root).0
}

/// Saves `doc` durably to `<root>/settings.json` via [`write_durable_with_backup`] (atomic
/// replacement + `.bak` preservation) while preserving all non-graphics fields.
pub fn save_project_settings(
    root: Option<&Path>,
    doc: &SettingsDocument,
) -> Result<PathBuf, String> {
    let dir = root
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok())
        .ok_or_else(|| {
            "no project root or working directory available for settings.json".to_string()
        })?;
    let path = dir.join("settings.json");
    let json =
        serde_json::to_string_pretty(doc).map_err(|e| format!("serialize settings.json: {e}"))?;
    let payload = format!("{json}\n");
    let bak = StoragePaths::backup_path(&path);
    let write_res = if path.is_file()
        && bak.is_file()
        && let Ok(existing) = std::fs::read(&path)
        && serde_json::from_slice::<SettingsDocument>(&existing).is_err()
    {
        atomic_replace_file(&path, payload.as_bytes())
    } else {
        write_durable_with_backup(&path, payload.as_bytes())
    };
    write_res.map_err(|e| format!("write settings.json: {e}"))?;
    Ok(path)
}

/// Loads `settings.json` from `paths.settings_path()` with `.bak` recovery.
pub fn load_settings_from_storage(
    paths: &StoragePaths,
) -> Result<(SettingsDocument, bool), String> {
    try_load_project_settings_with_presence(Some(&paths.user_data_dir))
}

/// Saves `doc` durably to `paths.settings_path()` with `.bak` preservation.
pub fn save_settings_to_storage(
    paths: &StoragePaths,
    doc: &SettingsDocument,
) -> Result<PathBuf, String> {
    if let Some(warning) = paths.app_id_warning.as_deref() {
        tracing::warn!(app_id = %paths.app_id, "{warning}");
    }
    save_project_settings(Some(&paths.user_data_dir), doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zulvox_contract::parse_scene_json;

    fn sample_caps(bridge_compiled: bool, interposer: bool, dlss_sr: bool) -> GraphicsCapabilities {
        GraphicsCapabilities {
            adapter: "Test GPU".to_string(),
            backend: "Dx12".to_string(),
            vendor_id: 0x10de,
            vendor_name: "NVIDIA".to_string(),
            is_nvidia: true,
            dxr_inline_rt: true,
            streamline_interposer: interposer,
            streamline_bridge_compiled: bridge_compiled,
            dlss_sr_available: dlss_sr,
            dlss_rr_available: false,
            dlss_fg_available: false,
            reflex_sdk_available: false,
            active_upscaler: "TSR".to_string(),
            active_ray_tracing: "Off".to_string(),
            active_low_latency: "Off".to_string(),
            active_frame_gen: "Off".to_string(),
            notes: Vec::new(),
        }
    }

    #[test]
    fn upscaler_quality_shows_na_when_off_and_streamline_tag_checks_bridge_compiled() {
        let mut state = GraphicsOverlayState {
            open: true,
            settings: GraphicsSettings::from_preset(GraphicsQualityPreset::Low),
            ..GraphicsOverlayState::default()
        };
        assert_eq!(state.settings.upscaler, UpscalerMode::Off);
        let stub_caps = sample_caps(false, true, true);
        let doc_stub = build_settings_overlay_doc(&state, &stub_caps);
        let json_stub = serde_json::to_string(&doc_stub).unwrap();
        assert!(json_stub.contains("N/A (Upscaler Off)"));
        assert!(json_stub.contains("Streamline: Stub Build"));

        let prev_q = state.settings.upscaler_quality;
        let _ = apply_graphics_overlay_action(&mut state, &stub_caps, "gfx-row-2-next");
        assert_eq!(state.settings.upscaler_quality, prev_q);

        let ready_caps = sample_caps(true, true, true);
        let doc_ready = build_settings_overlay_doc(&state, &ready_caps);
        assert!(
            serde_json::to_string(&doc_ready)
                .unwrap()
                .contains("Streamline: Ready")
        );

        let fallback_caps = sample_caps(true, false, false);
        let doc_fb = build_settings_overlay_doc(&state, &fallback_caps);
        assert!(
            serde_json::to_string(&doc_fb)
                .unwrap()
                .contains("Streamline: Fallback")
        );
    }

    #[test]
    fn standard_profile_disables_hd_passes_and_preserves_hd_defaults() {
        let scene = parse_scene_json(
            &serde_json::json!({
                "schemaVersion": 1,
                "meta": {
                    "name": "StdProfileTest",
                    "space": "3d",
                    "environment": {
                        "dxr": { "enabled": true, "mode": "rtx_lighting" },
                        "shadows": { "enabled": true, "resolution": 2048 },
                        "postFx": {
                            "enabled": true,
                            "bloom": { "enabled": true },
                            "ssao": { "enabled": true },
                            "ssr": { "enabled": true },
                            "dof": { "enabled": true },
                            "motionBlur": { "enabled": true }
                        },
                        "clouds": { "enabled": true },
                        "ocean": { "enabled": true }
                    }
                },
                "entities": []
            })
            .to_string(),
        )
        .unwrap();

        let hd = graphics_settings_from_scene(&scene);
        assert_eq!(hd.ray_tracing, RayTracingMode::RtxLighting);
        assert!(hd.ssr && hd.ssao && hd.volumetric_clouds && hd.ocean);

        let std = graphics_settings_from_scene_with_profile(&scene, Some("standard"));
        assert_eq!(std.ray_tracing, RayTracingMode::Off);
        assert!(!std.ssao);
        assert!(!std.ssr);
        assert!(!std.bloom);
        assert!(!std.dof);
        assert!(!std.volumetric_clouds);
        assert!(!std.ocean);
        assert!(!std.motion_blur);

        let low = GraphicsSettings::from_preset(GraphicsQualityPreset::Low);
        assert_eq!(low.ray_tracing, RayTracingMode::Off);
        assert_eq!(low.shadow_quality, ShadowQuality::Low);
        assert!(!low.ssao && !low.ssr && !low.bloom && !low.volumetric_clouds && !low.ocean);

        let med = GraphicsSettings::from_preset(GraphicsQualityPreset::Medium);
        assert_eq!(med.ray_tracing, RayTracingMode::Off);
        assert_eq!(med.shadow_quality, ShadowQuality::Medium);
        assert!(med.ssao && !med.ssr && !med.volumetric_clouds);
    }
}
