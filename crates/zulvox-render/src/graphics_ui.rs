//! In-game declarative `UiDocument` graphics settings overlay and `settings.json` persistence.

use std::path::{Path, PathBuf};

use zulvox_contract::{
    GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings, LowLatencyMode, PresentMode,
    RayTracingMode, SCHEMA_VERSION, SceneDocument, SettingsDocument, ShadowQuality, UiDocument,
    UiNode, UiNodeKind, UiStyle, UpscalerMode, UpscalerQuality,
};

pub const SETTINGS_ROW_COUNT: usize = 14;

/// Derives initial overlay [`GraphicsSettings`] matching a scene's configured environment.
pub fn graphics_settings_from_scene(scene: &SceneDocument) -> GraphicsSettings {
    let Some(env) = scene.meta.environment.as_ref() else {
        return GraphicsSettings::default();
    };
    let dxr = env.dxr.as_ref().filter(|d| d.enabled);
    let mut settings = if dxr.is_some() {
        GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra)
    } else {
        GraphicsSettings::default()
    };
    if let Some(d) = dxr {
        settings.ray_tracing = d.mode;
        settings.upscaler = UpscalerMode::Off;
        settings.upscaler_quality = UpscalerQuality::Native;
        settings.render_scale = 1.0;
    }
    if let Some(ref s) = env.shadows {
        settings.shadow_quality = if !s.enabled {
            ShadowQuality::Off
        } else if s.resolution <= 512 {
            ShadowQuality::Low
        } else if s.resolution <= 1024 {
            ShadowQuality::Medium
        } else if dxr.is_some() {
            ShadowQuality::Ultra
        } else {
            ShadowQuality::High
        };
    }
    if let Some(ref pfx) = env.post_fx {
        settings.bloom = pfx.bloom.as_ref().is_some_and(|b| b.enabled);
        settings.ssao = pfx.ssao.as_ref().is_some_and(|s| s.enabled);
        settings.ssr = pfx.ssr.as_ref().is_some_and(|s| s.enabled);
        settings.dof = pfx.dof.as_ref().is_some_and(|d| d.enabled);
        settings.motion_blur = pfx.motion_blur.as_ref().is_some_and(|m| m.enabled);
    }
    settings.volumetric_clouds = env.clouds.as_ref().is_some_and(|c| c.enabled);
    settings.ocean = env.ocean.as_ref().is_some_and(|o| o.enabled);
    settings
}

/// State of the in-game `[F10]` Graphics Settings overlay modal.
#[derive(Debug, Clone, Default)]
pub struct GraphicsOverlayState {
    pub open: bool,
    pub selected_row: usize,
    pub settings: GraphicsSettings,
    pub status_message: Option<String>,
    pub dirty: bool,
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
    settings: &GraphicsSettings,
    caps: &GraphicsCapabilities,
) -> (&'static str, String) {
    match row {
        0 => (
            "Quality Preset",
            preset_label(settings.quality_preset).to_string(),
        ),
        1 => ("Upscaler", upscaler_label(settings.upscaler, caps)),
        2 => (
            "Upscaler Quality",
            upscaler_quality_label(settings.upscaler_quality).to_string(),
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
        _ => {}
    }
    state.dirty = true;
}

/// Builds the declarative `UiDocument` for either the collapsed `[F10] Graphics` button or the
/// expanded dark-slate modal containing all 14 graphics settings rows.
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
                }],
            },
        };
    }

    let dxr_tag = if caps.dxr_inline_rt { "ON" } else { "OFF" };
    let sl_tag = if caps.streamline_interposer && caps.dlss_sr_available {
        "Ready"
    } else {
        "Fallback"
    };
    let subtitle = format!(
        "{} | DXR 1.1: {} | Streamline: {}",
        caps.adapter, dxr_tag, sl_tag
    );

    let mut children = Vec::with_capacity(SETTINGS_ROW_COUNT + 4);
    children.push(UiNode {
        id: "gfx_header".to_string(),
        kind: UiNodeKind::Text,
        visible: true,
        text: Some("GRAPHICS SETTINGS".to_string()),
        text_key: None,
        action: None,
        value: None,
        max: None,
        style: UiStyle {
            width: Some(720.0),
            height: Some(26.0),
            font_size: Some(20.0),
            color: Some("#38bdf8".to_string()),
            ..UiStyle::default()
        },
        children: Vec::new(),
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
            height: Some(18.0),
            font_size: Some(11.0),
            color: Some("#94a3b8".to_string()),
            ..UiStyle::default()
        },
        children: Vec::new(),
    });

    for row in 0..SETTINGS_ROW_COUNT {
        let selected = row == state.selected_row;
        let (label, value) = row_label_and_value(row, &state.settings, caps);
        let row_bg = if selected { "#1e293bf0" } else { "#0b1220b0" };
        let row_border = if selected { "#38bdf8" } else { "#1e293b" };
        children.push(UiNode {
            id: format!("gfx_row_{row}"),
            kind: UiNodeKind::Panel,
            visible: true,
            text: None,
            text_key: None,
            action: Some(format!("gfx-row-{row}-next")),
            value: None,
            max: None,
            style: UiStyle {
                direction: Some("row".to_string()),
                align_items: Some("center".to_string()),
                justify_content: Some("space-between".to_string()),
                width: Some(720.0),
                height: Some(30.0),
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
                    id: format!("gfx_row_{row}_label"),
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
                        font_size: Some(12.0),
                        color: Some(if selected { "#f8fafc" } else { "#cbd5e1" }.to_string()),
                        ..UiStyle::default()
                    },
                    children: Vec::new(),
                },
                UiNode {
                    id: format!("gfx_row_{row}_ctrl"),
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
                        height: Some(24.0),
                        ..UiStyle::default()
                    },
                    children: vec![
                        UiNode {
                            id: format!("gfx_row_{row}_prev"),
                            kind: UiNodeKind::Button,
                            visible: true,
                            text: Some("<".to_string()),
                            text_key: None,
                            action: Some(format!("gfx-row-{row}-prev")),
                            value: None,
                            max: None,
                            style: UiStyle {
                                width: Some(28.0),
                                height: Some(22.0),
                                font_size: Some(12.0),
                                background: Some("#1e293b".to_string()),
                                border_color: Some("#475569".to_string()),
                                border_width: Some(1.0),
                                border_radius: Some(4.0),
                                color: Some("#e2e8f0".to_string()),
                                ..UiStyle::default()
                            },
                            children: Vec::new(),
                        },
                        UiNode {
                            id: format!("gfx_row_{row}_val"),
                            kind: UiNodeKind::Badge,
                            visible: true,
                            text: Some(value),
                            text_key: None,
                            action: Some(format!("gfx-row-{row}-next")),
                            value: None,
                            max: None,
                            style: UiStyle {
                                width: Some(394.0),
                                height: Some(22.0),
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
                        },
                        UiNode {
                            id: format!("gfx_row_{row}_next"),
                            kind: UiNodeKind::Button,
                            visible: true,
                            text: Some(">".to_string()),
                            text_key: None,
                            action: Some(format!("gfx-row-{row}-next")),
                            value: None,
                            max: None,
                            style: UiStyle {
                                width: Some(28.0),
                                height: Some(22.0),
                                font_size: Some(12.0),
                                background: Some("#1e293b".to_string()),
                                border_color: Some("#475569".to_string()),
                                border_width: Some(1.0),
                                border_radius: Some(4.0),
                                color: Some("#e2e8f0".to_string()),
                                ..UiStyle::default()
                            },
                            children: Vec::new(),
                        },
                    ],
                },
            ],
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
            height: Some(18.0),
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
            width: Some(140.0),
            height: Some(32.0),
            font_size: Some(13.0),
            background: Some(bg.to_string()),
            border_color: Some(border.to_string()),
            border_width: Some(1.0),
            border_radius: Some(5.0),
            color: Some("#f8fafc".to_string()),
            ..UiStyle::default()
        },
        children: Vec::new(),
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
            height: Some(34.0),
            gap: Some(12.0),
            ..UiStyle::default()
        },
        children: vec![
            footer_btn("gfx_save_btn", "Save", "gfx-save", "#0284c7", "#38bdf8"),
            footer_btn("gfx_reset_btn", "Reset", "gfx-reset", "#334155", "#64748b"),
            footer_btn("gfx_close_btn", "Resume", "gfx-close", "#1e293b", "#38bdf8"),
            footer_btn("gfx_quit_btn", "Quit", "gfx-quit", "#7f1d1d", "#ef4444"),
        ],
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
                background: Some("#040814b8".to_string()),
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
                    height: Some(612.0),
                    padding: Some([14.0, 20.0, 14.0, 20.0]),
                    gap: Some(5.0),
                    background: Some("#0b1222f8".to_string()),
                    border_color: Some("#38bdf8".to_string()),
                    border_width: Some(2.0),
                    border_radius: Some(10.0),
                    ..UiStyle::default()
                },
                children,
            }],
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
        "gfx-save" => OverlayOutcome::Save,
        "gfx-reset" => {
            let keep_pm = state.settings.present_mode;
            state.settings = GraphicsSettings::default();
            state.settings.present_mode = keep_pm;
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
                    state.selected_row = row;
                    let dir = if op == "prev" { -1 } else { 1 };
                    adjust_row(state, row, dir);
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
            state.selected_row = if state.selected_row == 0 {
                SETTINGS_ROW_COUNT - 1
            } else {
                state.selected_row - 1
            };
            OverlayOutcome::None
        }
        OverlayKey::Down if state.open => {
            state.selected_row = (state.selected_row + 1) % SETTINGS_ROW_COUNT;
            OverlayOutcome::None
        }
        OverlayKey::Left if state.open => {
            adjust_row(state, state.selected_row, -1);
            state.status_message = None;
            OverlayOutcome::Changed
        }
        OverlayKey::Right | OverlayKey::Enter if state.open => {
            adjust_row(state, state.selected_row, 1);
            state.status_message = None;
            OverlayOutcome::Changed
        }
        _ => OverlayOutcome::None,
    }
}

/// Loads `<root>/settings.json` if present and valid, otherwise returns [`SettingsDocument::default`].
pub fn load_project_settings(root: Option<&Path>) -> SettingsDocument {
    let Some(dir) = root else {
        return SettingsDocument::default();
    };
    let path = dir.join("settings.json");
    let Ok(raw) = std::fs::read_to_string(path) else {
        return SettingsDocument::default();
    };
    serde_json::from_str::<SettingsDocument>(&raw).unwrap_or_default()
}

/// Saves `doc` to `<root>/settings.json` while preserving all non-graphics fields.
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
    std::fs::create_dir_all(&dir).map_err(|e| format!("create settings directory: {e}"))?;
    let path = dir.join("settings.json");
    let json =
        serde_json::to_string_pretty(doc).map_err(|e| format!("serialize settings.json: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("write settings.json: {e}"))?;
    Ok(path)
}
