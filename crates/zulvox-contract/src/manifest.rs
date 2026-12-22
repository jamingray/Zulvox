use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::SCHEMA_VERSION;

pub const DEFAULT_TICK_RATE: u32 = 60;
pub const MIN_TICK_RATE: u32 = 1;
pub const MAX_TICK_RATE: u32 = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ProjectKind {
    #[serde(rename = "3d")]
    ThreeD,
    #[serde(rename = "2d")]
    TwoD,
    Hybrid,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum PresentMode {
    #[default]
    Vsync,
    Mailbox,
    Immediate,
}

/// Controls whether and how the built-in graphics settings overlay is exposed (v1.6.0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinGraphicsOverlayMode {
    #[default]
    Button,
    HotkeyOnly,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum InputActionKind {
    Button,
    Axis1,
    Axis2,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InputActionDecl {
    pub kind: InputActionKind,
    #[serde(default)]
    pub keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouse: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamepad: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InputMapConfig {
    pub default_context: String,
    #[serde(default)]
    pub contexts: BTreeMap<String, BTreeMap<String, InputActionDecl>>,
}

impl Default for InputMapConfig {
    fn default() -> Self {
        default_input_map_3d()
    }
}

pub fn default_input_map_3d() -> InputMapConfig {
    let mut gameplay = BTreeMap::new();
    gameplay.insert(
        "move".to_string(),
        InputActionDecl {
            kind: InputActionKind::Axis2,
            keys: vec![
                "KeyW".to_string(),
                "KeyS".to_string(),
                "KeyA".to_string(),
                "KeyD".to_string(),
            ],
            mouse: None,
            gamepad: Some("left-stick".to_string()),
        },
    );
    gameplay.insert(
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string()],
            mouse: None,
            gamepad: Some("south".to_string()),
        },
    );
    gameplay.insert(
        "interact".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["KeyE".to_string()],
            mouse: None,
            gamepad: Some("west".to_string()),
        },
    );
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), gameplay);
    InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts,
    }
}

pub fn default_input_map_2d() -> InputMapConfig {
    let mut gameplay = BTreeMap::new();
    gameplay.insert(
        "move".to_string(),
        InputActionDecl {
            kind: InputActionKind::Axis2,
            keys: vec![
                "ArrowUp".to_string(),
                "ArrowDown".to_string(),
                "ArrowLeft".to_string(),
                "ArrowRight".to_string(),
            ],
            mouse: None,
            gamepad: Some("left-stick".to_string()),
        },
    );
    gameplay.insert(
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string()],
            mouse: None,
            gamepad: Some("south".to_string()),
        },
    );
    gameplay.insert(
        "interact".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["KeyE".to_string()],
            mouse: None,
            gamepad: Some("west".to_string()),
        },
    );
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), gameplay);
    InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProjectPhysicsConfig {
    #[serde(default = "default_gravity_3d")]
    pub gravity: [f32; 3],
    /// Configurable fixed simulation tick rate in Hz (`1..=240`, default `60`).
    /// Independent of render frame rate, which is unlocked and interpolated.
    #[serde(default = "default_tick_rate")]
    pub tick_rate: u32,
}

impl Default for ProjectPhysicsConfig {
    fn default() -> Self {
        Self {
            gravity: default_gravity_3d(),
            tick_rate: DEFAULT_TICK_RATE,
        }
    }
}

fn default_gravity_3d() -> [f32; 3] {
    [0.0, -9.81, 0.0]
}

fn default_tick_rate() -> u32 {
    DEFAULT_TICK_RATE
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProjectRenderConfig {
    #[serde(default = "default_render_profile")]
    pub profile: String,
    #[serde(default = "default_clear_color")]
    pub clear_color: [f32; 4],
    #[serde(default = "default_pixels_per_unit")]
    pub pixels_per_unit: f32,
}

impl Default for ProjectRenderConfig {
    fn default() -> Self {
        Self {
            profile: default_render_profile(),
            clear_color: default_clear_color(),
            pixels_per_unit: default_pixels_per_unit(),
        }
    }
}

fn default_render_profile() -> String {
    "standard".to_string()
}

fn default_clear_color() -> [f32; 4] {
    [0.06, 0.08, 0.12, 1.0]
}

fn default_pixels_per_unit() -> f32 {
    16.0
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProjectWindowConfig {
    #[serde(default = "default_window_width")]
    pub width: u32,
    #[serde(default = "default_window_height")]
    pub height: u32,
    #[serde(default = "default_window_title")]
    pub title: String,
    /// Render presentation mode (decoupled from simulation tick rate).
    #[serde(default)]
    pub present_mode: PresentMode,
    /// Optional render FPS cap (`None` = uncapped / follows present mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps_cap: Option<u32>,
    /// Optional mode controlling the built-in graphics settings overlay (`None` defaults to `Button`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builtin_graphics_overlay: Option<BuiltinGraphicsOverlayMode>,
}

impl Default for ProjectWindowConfig {
    fn default() -> Self {
        Self {
            width: default_window_width(),
            height: default_window_height(),
            title: default_window_title(),
            present_mode: PresentMode::Vsync,
            fps_cap: None,
            builtin_graphics_overlay: None,
        }
    }
}

fn default_window_width() -> u32 {
    1280
}

fn default_window_height() -> u32 {
    720
}

fn default_window_title() -> String {
    "Zulvox Game".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ApplicationMeta {
    pub id: String,
    pub display_name: String,
    pub executable_name: String,
}

impl Default for ApplicationMeta {
    fn default() -> Self {
        Self {
            id: "dev.zulvox.game".to_string(),
            display_name: "Zulvox Game".to_string(),
            executable_name: "zulvox-game".to_string(),
        }
    }
}

/// Preferred mobile screen orientation for Android and iOS exports (`v2.0.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum MobileOrientation {
    #[default]
    Landscape,
    Portrait,
    Auto,
}

/// Preferred browser renderer backend for Web exports (`v2.0.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum WebBackendPreference {
    #[default]
    Auto,
    Webgpu,
    Webgl2,
    Canvas2d,
}

fn default_distribution_version() -> String {
    "1.0.0".to_string()
}

/// Optional cross-platform packaging, web backend, mobile, and code-signing metadata (`v2.0.0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DistributionConfig {
    #[serde(default = "default_distribution_version")]
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub android_package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apple_team_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macos_min_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ios_min_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub android_min_sdk: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<MobileOrientation>,
    /// Public signing certificate CN / Developer ID identity (never store private keys here).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signing_identity: Option<String>,
    /// Optional RFC 3161 HTTPS timestamp authority URL for code signing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web_backend: Option<WebBackendPreference>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web_sri: Option<bool>,
}

impl Default for DistributionConfig {
    fn default() -> Self {
        Self {
            version: default_distribution_version(),
            bundle_id: None,
            android_package: None,
            apple_team_id: None,
            macos_min_version: Some("13.0".to_string()),
            ios_min_version: Some("16.0".to_string()),
            android_min_sdk: Some(26),
            orientation: Some(MobileOrientation::Landscape),
            signing_identity: None,
            timestamp_url: None,
            web_backend: Some(WebBackendPreference::Auto),
            web_sri: Some(true),
        }
    }
}

/// Top-level `zulvox.project.json` project manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProjectManifest {
    pub schema_version: u32,
    pub name: String,
    pub kind: ProjectKind,
    pub startup_scene: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    #[serde(default)]
    pub physics: ProjectPhysicsConfig,
    #[serde(default)]
    pub render: ProjectRenderConfig,
    #[serde(default)]
    pub window: ProjectWindowConfig,
    #[serde(default)]
    pub input: InputMapConfig,
    #[serde(default)]
    pub application: ApplicationMeta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiplayer: Option<crate::scene::MultiplayerConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distribution: Option<DistributionConfig>,
}

impl ProjectManifest {
    pub fn new(
        name: impl Into<String>,
        kind: ProjectKind,
        startup_scene: impl Into<String>,
    ) -> Self {
        let name = name.into();
        let slug = slugify(&name);
        let input = match kind {
            ProjectKind::TwoD => default_input_map_2d(),
            ProjectKind::ThreeD | ProjectKind::Hybrid => default_input_map_3d(),
        };
        let gravity = match kind {
            ProjectKind::TwoD => [0.0, -18.0, 0.0],
            ProjectKind::ThreeD | ProjectKind::Hybrid => [0.0, -9.81, 0.0],
        };
        Self {
            schema_version: SCHEMA_VERSION,
            application: ApplicationMeta {
                id: format!("dev.zulvox.{slug}"),
                display_name: name.clone(),
                executable_name: slug,
            },
            name,
            kind,
            startup_scene: startup_scene.into(),
            engine_version: Some(crate::ENGINE_VERSION.to_string()),
            physics: ProjectPhysicsConfig {
                gravity,
                tick_rate: DEFAULT_TICK_RATE,
            },
            render: ProjectRenderConfig::default(),
            window: ProjectWindowConfig {
                title: "Zulvox Game".to_string(),
                ..ProjectWindowConfig::default()
            },
            input,
            multiplayer: None,
            distribution: None,
        }
    }
}

pub fn slugify(name: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_end_matches('-').to_string();
    if trimmed.is_empty() {
        "game".to_string()
    } else {
        trimmed
    }
}
