//! Save slots, persistent user settings, and localization catalogs for Zulvox M7.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::SCHEMA_VERSION;
use crate::manifest::{PresentMode, WindowMode};

/// Persistent gameplay save slot with SHA-256 tamper checksum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SaveSlotDocument {
    pub schema_version: u32,
    pub slot: String,
    pub scene: String,
    pub tick: u64,
    pub seed: u64,
    pub timestamp_unix_s: u64,
    #[serde(default)]
    pub goals_reached: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_position: Option<[f32; 3]>,
    #[serde(default)]
    pub data: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_digest: Option<String>,
    #[serde(default)]
    pub checksum: String,
}

impl SaveSlotDocument {
    /// Computes the lowercase hex SHA-256 checksum over canonical JSON with `checksum: ""`.
    pub fn compute_checksum(&self) -> String {
        let mut copy = self.clone();
        copy.checksum.clear();
        let raw = serde_json::to_value(&copy).expect("save slot serialization cannot fail");
        let canonical = canonicalize_json_value(raw);
        let bytes = serde_json::to_vec(&canonical).expect("canonical JSON serialization failed");
        hex::encode(Sha256::digest(bytes))
    }

    /// Verifies that `self.checksum` matches the computed canonical SHA-256 digest.
    pub fn verify_checksum(&self) -> bool {
        !self.checksum.is_empty() && self.checksum == self.compute_checksum()
    }
}

fn canonicalize_json_value(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonicalize_json_value).collect())
        }
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<String, serde_json::Value> = map
                .into_iter()
                .map(|(k, v)| (k, canonicalize_json_value(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            serde_json::Value::Object(out)
        }
        other => other,
    }
}

fn default_render_scale() -> f32 {
    1.0
}

/// Overall graphics quality preset for live rendering controls (v1.5.0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GraphicsQualityPreset {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
    Custom,
}

/// Temporal or AI upscaling mode (v1.5.0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UpscalerMode {
    #[default]
    Off,
    Tsr,
    Dlss,
}

/// Upscaler input resolution preset (v1.5.0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UpscalerQuality {
    Performance,
    Balanced,
    #[default]
    Quality,
    UltraQuality,
    Native,
}

impl UpscalerQuality {
    /// Returns the internal render resolution scale factor for this upscaler preset.
    pub fn scale(self) -> f32 {
        match self {
            Self::Performance => 0.50,
            Self::Balanced => 0.58,
            Self::Quality => 0.67,
            Self::UltraQuality => 0.77,
            Self::Native => 1.00,
        }
    }
}

/// Frame pacing / low-latency mode (v1.5.0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LowLatencyMode {
    #[default]
    Off,
    On,
    Boost,
}

/// Hardware or preview ray tracing mode (v1.5.0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RayTracingMode {
    #[default]
    Off,
    Shadows,
    Reflections,
    RtxLighting,
    PathTracing,
}

/// Shadow map quality tier (v1.5.0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShadowQuality {
    Off,
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AntiAliasingMode {
    Off,
    #[default]
    Fxaa,
    Taa,
}

/// Persistent and live-configurable graphics settings (v1.5.0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GraphicsSettings {
    pub quality_preset: GraphicsQualityPreset,
    pub upscaler: UpscalerMode,
    pub upscaler_quality: UpscalerQuality,
    #[serde(default = "default_render_scale")]
    pub render_scale: f32,
    #[serde(default)]
    pub anti_aliasing: AntiAliasingMode,
    pub ray_tracing: RayTracingMode,
    pub shadow_quality: ShadowQuality,
    pub ssao: bool,
    pub ssr: bool,
    pub bloom: bool,
    pub volumetric_clouds: bool,
    pub ocean: bool,
    pub dof: bool,
    pub motion_blur: bool,
    pub low_latency: LowLatencyMode,
    pub frame_gen: bool,
    pub present_mode: PresentMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_height: Option<u32>,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self::from_preset(GraphicsQualityPreset::High)
    }
}

impl GraphicsSettings {
    /// Builds canonical settings for the requested [`GraphicsQualityPreset`].
    pub fn from_preset(preset: GraphicsQualityPreset) -> Self {
        match preset {
            GraphicsQualityPreset::Low => Self {
                quality_preset: GraphicsQualityPreset::Low,
                upscaler: UpscalerMode::Off,
                upscaler_quality: UpscalerQuality::Quality,
                render_scale: 0.75,
                anti_aliasing: AntiAliasingMode::Off,
                ray_tracing: RayTracingMode::Off,
                shadow_quality: ShadowQuality::Low,
                ssao: false,
                ssr: false,
                bloom: false,
                volumetric_clouds: false,
                ocean: false,
                dof: false,
                motion_blur: false,
                low_latency: LowLatencyMode::Off,
                frame_gen: false,
                present_mode: PresentMode::Mailbox,
                render_width: None,
                render_height: None,
            },
            GraphicsQualityPreset::Medium => Self {
                quality_preset: GraphicsQualityPreset::Medium,
                upscaler: UpscalerMode::Off,
                upscaler_quality: UpscalerQuality::Quality,
                render_scale: 1.0,
                anti_aliasing: AntiAliasingMode::Fxaa,
                ray_tracing: RayTracingMode::Off,
                shadow_quality: ShadowQuality::Medium,
                ssao: true,
                ssr: false,
                bloom: true,
                volumetric_clouds: false,
                ocean: true,
                dof: false,
                motion_blur: false,
                low_latency: LowLatencyMode::On,
                frame_gen: false,
                present_mode: PresentMode::Mailbox,
                render_width: None,
                render_height: None,
            },
            GraphicsQualityPreset::High => Self {
                quality_preset: GraphicsQualityPreset::High,
                upscaler: UpscalerMode::Tsr,
                upscaler_quality: UpscalerQuality::Quality,
                render_scale: 1.0,
                anti_aliasing: AntiAliasingMode::Fxaa,
                ray_tracing: RayTracingMode::Off,
                shadow_quality: ShadowQuality::High,
                ssao: true,
                ssr: true,
                bloom: true,
                volumetric_clouds: true,
                ocean: true,
                dof: true,
                motion_blur: false,
                low_latency: LowLatencyMode::On,
                frame_gen: false,
                present_mode: PresentMode::Mailbox,
                render_width: None,
                render_height: None,
            },
            GraphicsQualityPreset::Ultra => Self {
                quality_preset: GraphicsQualityPreset::Ultra,
                upscaler: UpscalerMode::Off,
                upscaler_quality: UpscalerQuality::Native,
                render_scale: 1.0,
                anti_aliasing: AntiAliasingMode::Fxaa,
                ray_tracing: RayTracingMode::RtxLighting,
                shadow_quality: ShadowQuality::Ultra,
                ssao: true,
                ssr: true,
                bloom: true,
                volumetric_clouds: true,
                ocean: true,
                dof: true,
                motion_blur: true,
                low_latency: LowLatencyMode::Boost,
                frame_gen: false,
                present_mode: PresentMode::Mailbox,
                render_width: None,
                render_height: None,
            },
            GraphicsQualityPreset::Custom => Self {
                quality_preset: GraphicsQualityPreset::Custom,
                ..Self::from_preset(GraphicsQualityPreset::High)
            },
        }
    }

    /// Updates `quality_preset` to match canonical `Low`/`Medium`/`High`/`Ultra` (ignoring `present_mode`),
    /// or `Custom` when individual settings differ.
    pub fn sync_quality_preset(&mut self) {
        let pm = self.present_mode;
        for preset in [
            GraphicsQualityPreset::Low,
            GraphicsQualityPreset::Medium,
            GraphicsQualityPreset::High,
            GraphicsQualityPreset::Ultra,
        ] {
            let mut ref_cfg = Self::from_preset(preset);
            ref_cfg.present_mode = pm;
            let mut cur = self.clone();
            cur.quality_preset = preset;
            if cur == ref_cfg {
                self.quality_preset = preset;
                return;
            }
        }
        self.quality_preset = GraphicsQualityPreset::Custom;
    }

    /// Returns the effective internal render scale after applying the active upscaler mode.
    pub fn effective_render_scale(&self) -> f32 {
        if self.upscaler == UpscalerMode::Off {
            self.render_scale.clamp(0.5, 1.0)
        } else {
            self.upscaler_quality.scale()
        }
    }
}

/// Reported GPU adapter, DXR, Streamline/NGX, and active graphics feature capabilities (v1.5.0).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct GraphicsCapabilities {
    pub adapter: String,
    pub backend: String,
    pub vendor_id: u32,
    pub vendor_name: String,
    pub is_nvidia: bool,
    pub dxr_inline_rt: bool,
    pub streamline_interposer: bool,
    #[serde(default)]
    pub streamline_bridge_compiled: bool,
    pub dlss_sr_available: bool,
    pub dlss_rr_available: bool,
    pub dlss_fg_available: bool,
    pub reflex_sdk_available: bool,
    pub active_upscaler: String,
    pub active_ray_tracing: String,
    pub active_low_latency: String,
    pub active_frame_gen: String,
    pub notes: Vec<String>,
}

/// Persistent user settings (audio, display, graphics, locale, and custom keys).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SettingsDocument {
    pub schema_version: u32,
    pub audio_master: f32,
    pub audio_muted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_music: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_sfx: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_ambient: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_ui: Option<f32>,
    pub present_mode: PresentMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps_cap: Option<u32>,
    /// Optional user UI scale factor override (`None` = Auto / follow OS DPI `scale_factor`; clamped `0.5..=4.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_scale: Option<f32>,
    #[serde(default)]
    pub window_mode: WindowMode,
    pub width: u32,
    pub height: u32,
    pub locale: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graphics: Option<GraphicsSettings>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_bindings: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub custom: BTreeMap<String, serde_json::Value>,
}

impl Default for SettingsDocument {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            audio_master: 1.0,
            audio_muted: false,
            audio_music: None,
            audio_sfx: None,
            audio_ambient: None,
            audio_ui: None,
            present_mode: PresentMode::Mailbox,
            fps_cap: None,
            ui_scale: None,
            window_mode: WindowMode::Windowed,
            width: 1280,
            height: 720,
            locale: "en".to_string(),
            graphics: None,
            input_bindings: BTreeMap::new(),
            custom: BTreeMap::new(),
        }
    }
}

/// Localized string catalog keyed by message identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StringsCatalog {
    pub schema_version: u32,
    pub locale: String,
    #[serde(default)]
    pub entries: BTreeMap<String, String>,
}

/// Audit report comparing locale catalogs against the base locale.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StringsAuditReport {
    pub base_locale: String,
    pub locales: Vec<String>,
    pub total_keys: usize,
    pub missing_by_locale: BTreeMap<String, Vec<String>>,
    pub extra_by_locale: BTreeMap<String, Vec<String>>,
    pub ok: bool,
}

/// Resolves a localization key using fallback chain: active locale -> English -> scene strings -> key.
pub fn resolve_string<'a>(
    key: &'a str,
    active: Option<&'a StringsCatalog>,
    fallback_en: Option<&'a StringsCatalog>,
    scene_strings: &'a BTreeMap<String, String>,
) -> &'a str {
    if let Some(val) = active.and_then(|c| c.entries.get(key)) {
        return val.as_str();
    }
    if let Some(val) = fallback_en.and_then(|c| c.entries.get(key)) {
        return val.as_str();
    }
    if let Some(val) = scene_strings.get(key) {
        return val.as_str();
    }
    key
}
