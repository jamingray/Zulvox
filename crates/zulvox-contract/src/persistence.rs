//! Save slots, persistent user settings, and localization catalogs for Zulvox M7.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::SCHEMA_VERSION;
use crate::manifest::PresentMode;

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

/// Persistent user settings (audio, display, locale, and custom keys).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SettingsDocument {
    pub schema_version: u32,
    pub audio_master: f32,
    pub audio_muted: bool,
    pub present_mode: PresentMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps_cap: Option<u32>,
    pub width: u32,
    pub height: u32,
    pub locale: String,
    #[serde(default)]
    pub custom: BTreeMap<String, serde_json::Value>,
}

impl Default for SettingsDocument {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            audio_master: 1.0,
            audio_muted: false,
            present_mode: PresentMode::Mailbox,
            fps_cap: None,
            width: 1280,
            height: 720,
            locale: "en".to_string(),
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
