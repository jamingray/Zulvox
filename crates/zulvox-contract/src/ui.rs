//! Declarative UI tree IR for HUDs, menus, overlays, and diagnostics (Milestone 4).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// Widget kind for a node inside a [`UiDocument`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum UiNodeKind {
    Container,
    Panel,
    Text,
    Button,
    Badge,
    ProgressBar,
    Image,
    Spacer,
    Slider,
    Toggle,
    ScrollView,
    Dropdown,
    TextInput,
}

fn default_ease_out() -> String {
    "ease-out".to_string()
}

/// Explicit directional or tab-order focus targets for keyboard/gamepad UI navigation (`v2.4.0`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiFocusNeighbors {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub down: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prev: Option<String>,
}

/// Declarative CSS-style property transition interpolated at render time (`v2.4.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiTransitionSpec {
    pub property: String,
    pub duration_ms: f32,
    #[serde(default = "default_ease_out")]
    pub easing: String,
}

/// Image sampling mode for `image` and 9-slice `panel`/`button` UI nodes (`v3.4.0`, `GAP-1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UiImageRendering {
    #[default]
    Auto,
    Pixelated,
}

/// Fill axis orientation for `progress-bar` UI nodes (`v3.4.0`, `GAP-1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UiProgressOrientation {
    #[default]
    Horizontal,
    Vertical,
}

/// Flexbox layout and visual styling properties for a [`UiNode`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiStyle {
    /// Layout display mode: `"flex"` or `"none"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<String>,
    /// Flex direction: `"row"` or `"column"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    /// Cross-axis alignment (`"start" | "center" | "end" | "stretch"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align_items: Option<String>,
    /// Main-axis justification (`"start" | "center" | "end" | "space-between" | "stretch"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub justify_content: Option<String>,
    /// Positioning mode: `"relative"` or `"absolute"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bottom: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_width: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_height: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flex_grow: Option<f32>,
    /// Padding `[top, right, bottom, left]` in logical pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding: Option<[f32; 4]>,
    /// Gap between flex children in logical pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border_width: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border_radius: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_size: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f32>,
    /// Vertical overflow handling for scroll views (`"visible"` or `"scroll"`/`"auto"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overflow_y: Option<String>,
    /// Render-time CSS-style property transitions (`opacity`, `background`, `color`, `offset-x`, `offset-y`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transitions: Vec<UiTransitionSpec>,
    /// Horizontal visual translation offset in logical pixels (from CSS `transform: translate(...)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_x: Option<f32>,
    /// Vertical visual translation offset in logical pixels (from CSS `transform: translate(...)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_y: Option<f32>,
    /// Optional 9-slice border insets `[top, right, bottom, left]` in pixels (`v2.5.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice: Option<[f32; 4]>,
    /// Optional `AssetKind::Font` key or relative font path overriding `ui.defaultFontAsset` (`v3.4.0`, `GAP-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_asset: Option<String>,
    /// Optional font anti-aliasing toggle (`true` by default; `false` forces crisp 1-bit pixel fonts, `v3.4.0`, `GAP-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_anti_alias: Option<bool>,
    /// Optional texture sampling mode for `imageAsset` / 9-slice panels (`v3.4.0`, `GAP-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_rendering: Option<UiImageRendering>,
    /// When `true`, enforces `padding[i] >= slice[i]` in layout (`v3.4.0`, `GAP-11`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_insets_content: Option<bool>,
}

/// Single node in a declarative UI tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiNode {
    pub id: String,
    pub kind: UiNodeKind,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scroll_y: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focusable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_neighbors: Option<UiFocusNeighbors>,
    /// Optional texture asset key or relative path for `image` / 9-slice `panel` nodes (`v2.5.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_asset: Option<String>,
    /// Optional discrete segment count for `progress-bar` widgets (`v3.4.0`, `GAP-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segments: Option<u32>,
    /// Gap in logical pixels between discrete `progress-bar` segments (`v3.4.0`, `GAP-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_gap_px: Option<f32>,
    /// Fill axis orientation for `progress-bar` widgets (`v3.4.0`, `GAP-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<UiProgressOrientation>,
    /// Optional fill color override for `progress-bar` segments (`v3.4.0`, `GAP-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_color: Option<String>,
    /// Declarative reactive property bindings (`{ "visible": "{state.pause.open}", ... }`, `v3.4.0`, `GAP-2`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bindings: BTreeMap<String, String>,
    #[serde(default)]
    pub style: UiStyle,
    #[serde(default)]
    pub children: Vec<UiNode>,
}

impl Default for UiNode {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: UiNodeKind::Container,
            visible: true,
            text: None,
            text_key: None,
            action: None,
            value: None,
            max: None,
            min: None,
            step: None,
            checked: None,
            options: Vec::new(),
            selected_index: None,
            placeholder: None,
            max_length: None,
            scroll_y: None,
            focusable: None,
            focus_neighbors: None,
            image_asset: None,
            segments: None,
            segment_gap_px: None,
            orientation: None,
            segment_color: None,
            bindings: BTreeMap::new(),
            style: UiStyle::default(),
            children: Vec::new(),
        }
    }
}

/// Canonical declarative UI document optionally embedded in `SceneDocument.ui`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiDocument {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    pub root: UiNode,
}

/// Metadata describing a built-in UI button action intercepted directly by the engine runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinUiActionMeta {
    pub action: &'static str,
    pub pattern: &'static str,
    pub summary: &'static str,
}

/// Canonical list of all built-in UI actions handled directly by `zulvox-sim` / `zulvox-render`.
pub const BUILTIN_UI_ACTIONS: &[BuiltinUiActionMeta] = &[
    BuiltinUiActionMeta {
        action: "ui-toggle-pause",
        pattern: "ui-toggle-pause",
        summary: "Toggle simulation pause state (`world.clock.paused`).",
    },
    BuiltinUiActionMeta {
        action: "ui-reset",
        pattern: "ui-reset",
        summary: "Restore the initial tick-0 snapshot, clear `paused`, close the built-in overlay, and invoke script `onReset(ctx)`.",
    },
    BuiltinUiActionMeta {
        action: "ui-open-graphics-settings",
        pattern: "ui-open-graphics-settings",
        summary: "Open the built-in Graphics Settings overlay modal (`gfx-overlay-modal`), save prior pause state, and pause simulation.",
    },
    BuiltinUiActionMeta {
        action: "ui-close-graphics-settings",
        pattern: "ui-close-graphics-settings",
        summary: "Close the built-in Graphics Settings overlay modal and restore prior pause state.",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-save",
        pattern: "ui-graphics-save",
        summary: "Persist active graphics settings and `uiScale` to `settings.json`.",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-reset",
        pattern: "ui-graphics-reset",
        summary: "Reset graphics settings to High preset defaults (preserving `presentMode`) and reset `uiScale` to Auto.",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-preset:*",
        pattern: "ui-graphics-preset:<low|medium|high|ultra>",
        summary: "Switch graphics quality preset while preserving `presentMode`.",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-upscaler:*",
        pattern: "ui-graphics-upscaler:<off|tsr|dlss>",
        summary: "Switch upscaler mode (`off`, `tsr`, or `dlss`) and set preset to `custom`.",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-rt:*",
        pattern: "ui-graphics-rt:<off|shadows|reflections|rtx_lighting|path_tracing>",
        summary: "Switch DXR ray-tracing mode and set preset to `custom`.",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-ui-scale:*",
        pattern: "ui-graphics-ui-scale:<auto|0.75|1.0|1.25|1.5|1.75|2.0|2.5|3.0>",
        summary: "Override the effective UI scale factor (`auto` follows DPI / `ui.scaleMode`; finite values clamped to `0.5..=4.0`).",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-window-mode:*",
        pattern: "ui-graphics-window-mode:<windowed|windowed_fullscreen|fullscreen>",
        summary: "Switch native window presentation mode (`windowed`, `windowed_fullscreen` / `borderless_fullscreen`, or `fullscreen`).",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-resolution:*",
        pattern: "ui-graphics-resolution:<W>x<H>",
        summary: "Switch display window resolution (`W` in `64..=7680`, `H` in `64..=4320`).",
    },
    BuiltinUiActionMeta {
        action: "ui-graphics-render-res:*",
        pattern: "ui-graphics-render-res:<auto|W>x<H>",
        summary: "Switch decoupled internal render resolution (`auto` or `<W>x<H>` with `W` in `64..=7680`, `H` in `64..=4320`).",
    },
    BuiltinUiActionMeta {
        action: "ui-audio-bus:*",
        pattern: "ui-audio-bus:<master|music|sfx|ambient|ui>[:<0..1>]",
        summary: "Set volume on an audio mixer bus directly (`ui-audio-bus:master:0.8`) or bind a `slider` widget (`ui-audio-bus:master`).",
    },
    BuiltinUiActionMeta {
        action: "ui-dialogue-advance",
        pattern: "ui-dialogue-advance",
        summary: "Advance the active dialogue node along its `next` edge or end it when `end: true`.",
    },
    BuiltinUiActionMeta {
        action: "ui-dialogue-choose:*",
        pattern: "ui-dialogue-choose:<index>",
        summary: "Select an available dialogue choice by zero-based index (`0..=63`).",
    },
    BuiltinUiActionMeta {
        action: "ui-dialogue-close",
        pattern: "ui-dialogue-close",
        summary: "Close the active dialogue graph immediately.",
    },
    BuiltinUiActionMeta {
        action: "ui-scene-load:*",
        pattern: "ui-scene-load:<scenePath>",
        summary: "Transition to a relative `.scene.json` scene at the next tick boundary (`v3.1.0`).",
    },
    BuiltinUiActionMeta {
        action: "ui-input-rebind:*",
        pattern: "ui-input-rebind:<action>",
        summary: "Enter key/button capture mode for `<action>` and persist to `settings.json` (`v3.1.0`).",
    },
    BuiltinUiActionMeta {
        action: "ui-input-rebind-reset",
        pattern: "ui-input-rebind-reset",
        summary: "Clear all runtime input rebinding overrides and restore manifest defaults (`v3.1.0`).",
    },
    BuiltinUiActionMeta {
        action: "ui-net-host",
        pattern: "ui-net-host",
        summary: "Open or start hosting a multiplayer lobby session (non-digested, `v3.4.0`).",
    },
    BuiltinUiActionMeta {
        action: "ui-net-join:*",
        pattern: "ui-net-join:<addr>",
        summary: "Join a multiplayer host (`host:port`, `spectator:host:port`, or `ws://`/`wss://` relay room; non-digested, `v3.4.0`).",
    },
    BuiltinUiActionMeta {
        action: "ui-net-ready",
        pattern: "ui-net-ready",
        summary: "Toggle ready state inside the active multiplayer lobby (non-digested, `v3.4.0`).",
    },
    BuiltinUiActionMeta {
        action: "ui-net-leave",
        pattern: "ui-net-leave",
        summary: "Leave the active multiplayer lobby or spectator session (non-digested, `v3.4.0`).",
    },
];

fn parse_strict_resolution_pair(raw: &str) -> Option<(u32, u32)> {
    let (w_str, h_str) = raw.split_once('x')?;
    if w_str.is_empty()
        || h_str.is_empty()
        || !w_str.bytes().all(|b| b.is_ascii_digit())
        || !h_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let w = w_str.parse::<u32>().ok()?;
    let h = h_str.parse::<u32>().ok()?;
    if (64..=7680).contains(&w) && (64..=4320).contains(&h) {
        Some((w, h))
    } else {
        None
    }
}

/// Returns `true` when `action` matches one of the engine's built-in UI actions.
pub fn is_builtin_ui_action(action: &str) -> bool {
    if matches!(
        action,
        "ui-toggle-pause"
            | "ui-reset"
            | "ui-open-graphics-settings"
            | "ui-close-graphics-settings"
            | "ui-graphics-save"
            | "ui-graphics-reset"
            | "ui-dialogue-advance"
            | "ui-dialogue-close"
            | "ui-input-rebind-reset"
            | "ui-net-host"
            | "ui-net-ready"
            | "ui-net-leave"
    ) {
        return true;
    }
    if let Some(addr) = action.strip_prefix("ui-net-join:") {
        let trimmed = addr.trim();
        if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
            return false;
        }
        let target = trimmed.strip_prefix("spectator:").unwrap_or(trimmed);
        return !target.is_empty()
            && (target.starts_with("ws://")
                || target.starts_with("wss://")
                || target.contains(':'));
    }
    if let Some(idx_s) = action.strip_prefix("ui-dialogue-choose:") {
        return !idx_s.is_empty()
            && idx_s.bytes().all(|b| b.is_ascii_digit())
            && idx_s.parse::<usize>().is_ok_and(|i| i <= 63);
    }
    if let Some(scene_path) = action.strip_prefix("ui-scene-load:") {
        return !scene_path.is_empty()
            && scene_path.ends_with(".scene.json")
            && !scene_path.starts_with('/')
            && !scene_path.contains('\\')
            && !scene_path.contains(':')
            && !scene_path
                .split('/')
                .any(|seg| seg.is_empty() || seg == "..");
    }
    if let Some(act) = action.strip_prefix("ui-input-rebind:") {
        return !act.is_empty()
            && act
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    }
    if let Some(p) = action.strip_prefix("ui-graphics-preset:") {
        return matches!(p, "low" | "medium" | "high" | "ultra");
    }
    if let Some(u) = action.strip_prefix("ui-graphics-upscaler:") {
        return matches!(u, "off" | "tsr" | "dlss");
    }
    if let Some(rt) = action.strip_prefix("ui-graphics-rt:") {
        return matches!(
            rt,
            "off" | "shadows" | "reflections" | "rtx_lighting" | "path_tracing"
        );
    }
    if let Some(scale) = action.strip_prefix("ui-graphics-ui-scale:") {
        if scale == "auto" {
            return true;
        }
        return scale
            .parse::<f32>()
            .is_ok_and(|v| v.is_finite() && (0.5..=4.0).contains(&v));
    }
    if let Some(mode) = action.strip_prefix("ui-graphics-window-mode:") {
        return matches!(
            mode,
            "windowed" | "windowed_fullscreen" | "borderless_fullscreen" | "fullscreen"
        );
    }
    if let Some(res) = action.strip_prefix("ui-graphics-resolution:") {
        return parse_strict_resolution_pair(res).is_some();
    }
    if let Some(res) = action.strip_prefix("ui-graphics-render-res:") {
        return res == "auto" || parse_strict_resolution_pair(res).is_some();
    }
    if let Some(rest) = action.strip_prefix("ui-audio-bus:") {
        let (bus, val_opt) = match rest.split_once(':') {
            Some((b, v)) => (b, Some(v)),
            None => (rest, None),
        };
        if !matches!(bus, "master" | "music" | "sfx" | "ambient" | "ui") {
            return false;
        }
        if let Some(v_str) = val_opt {
            return v_str
                .parse::<f32>()
                .is_ok_and(|v| v.is_finite() && (0.0..=1.0).contains(&v));
        }
        return true;
    }
    false
}

/// Metadata describing a built-in runtime event delivered to scripts and Query API consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeEventMeta {
    pub name: &'static str,
    pub source: &'static str,
    pub payload_schema: &'static str,
    pub summary: &'static str,
}

/// Canonical catalog of built-in runtime events emitted by the engine.
pub const BUILTIN_RUNTIME_EVENTS: &[RuntimeEventMeta] = &[
    RuntimeEventMeta {
        name: "ui-click",
        source: "ui",
        payload_schema: r#"{ "nodeId": string, "action": string | null }"#,
        summary: "Emitted when an interactive UI node is clicked (followed by an event named `<action>` when `action` is set). Preserved across ticks for QuickJS `onEvent`.",
    },
    RuntimeEventMeta {
        name: "ui-escape",
        source: "ui",
        payload_schema: r#"{}"#,
        summary: "Emitted when Escape is pressed and `window.builtinGraphicsOverlay` is `\"disabled\"`.",
    },
    RuntimeEventMeta {
        name: "ui-change",
        source: "ui",
        payload_schema: r#"{ "nodeId": string, "action": string | null, "value"?: number, "checked"?: boolean, "selectedIndex"?: number, "option"?: string, "text"?: string }"#,
        summary: "Emitted when an interactive widget (`slider`, `toggle`, `dropdown`, `text-input`) changes value.",
    },
    RuntimeEventMeta {
        name: "ui-focus",
        source: "ui",
        payload_schema: r#"{ "nodeId": string | null }"#,
        summary: "Emitted when keyboard or gamepad UI focus moves to a widget.",
    },
    RuntimeEventMeta {
        name: "mouse-look-state",
        source: "window",
        payload_schema: r#"{ "captured": boolean }"#,
        summary: "Emitted when pointer-lock / mouse-look capture changes state.",
    },
    RuntimeEventMeta {
        name: "trigger-enter",
        source: "physics",
        payload_schema: r#"{ "isSensor": true }"#,
        summary: "Emitted when a body enters a sensor/trigger collider (also invokes `onTrigger(ctx, other, \"enter\")`).",
    },
    RuntimeEventMeta {
        name: "trigger-exit",
        source: "physics",
        payload_schema: r#"{ "isSensor": true }"#,
        summary: "Emitted when a body exits a sensor/trigger collider (also invokes `onTrigger(ctx, other, \"exit\")`).",
    },
    RuntimeEventMeta {
        name: "contact-start",
        source: "physics",
        payload_schema: r#"{ "isSensor": false }"#,
        summary: "Emitted when two solid colliders begin touching (also invokes `onCollision(ctx, other, \"start\")`).",
    },
    RuntimeEventMeta {
        name: "contact-end",
        source: "physics",
        payload_schema: r#"{ "isSensor": false }"#,
        summary: "Emitted when two solid colliders stop touching (also invokes `onCollision(ctx, other, \"end\")`).",
    },
    RuntimeEventMeta {
        name: "goal-reached",
        source: "world",
        payload_schema: r#"{ "goalId": string }"#,
        summary: "Emitted the first time a player reaches a `goal` entity or script calls `ctx.world.reachGoal`.",
    },
    RuntimeEventMeta {
        name: "fell-out",
        source: "world",
        payload_schema: r#"{ "minY": number }"#,
        summary: "Emitted when a controllable player entity drops below `meta.bounds.min[1]`.",
    },
    RuntimeEventMeta {
        name: "audio-play",
        source: "script|world",
        payload_schema: r#"{ "asset": string, "position"?: [number, number, number], "volume"?: number, "spatial"?: boolean, "loop"?: boolean, "bus"?: "master" | "music" | "sfx" | "ambient" | "ui", "attenuation"?: "linear" | "inverse" | "exponential", "refDistance"?: number, "rolloff"?: number }"#,
        summary: "Queues a non-digested `AudioCue` for playback by the active audio backend.",
    },
    RuntimeEventMeta {
        name: "vfx-burst",
        source: "script|world",
        payload_schema: r#"{ "id"?: string, "preset"?: string, "position"?: [number, number, number], "count"?: number, "seed"?: number }"#,
        summary: "Triggers a deterministic one-shot VFX particle burst outside `StateDigest`.",
    },
];
