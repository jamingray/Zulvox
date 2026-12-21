//! Opt-in external asset-generation hook schema and request/result contracts.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Built-in deterministic local procedural generation provider ID.
pub const DEFAULT_PROCGEN_PROVIDER_ID: &str = "procgen-local";

fn default_timeout_s() -> u64 {
    60
}

/// Supported asset categories for generation hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum AssetGenKind {
    Mesh,
    Texture,
    Audio,
    Shader,
}

/// Configuration for a single external asset-generation provider command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AssetGenProviderConfig {
    pub id: String,
    pub kinds: Vec<AssetGenKind>,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "default_timeout_s")]
    pub timeout_s: u64,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Project-level `.zulvox/asset-gen.json` configuration (disabled by default for safety).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AssetGenHooksConfig {
    pub schema_version: u32,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub allow_external_commands: bool,
    #[serde(default)]
    pub providers: Vec<AssetGenProviderConfig>,
}

impl Default for AssetGenHooksConfig {
    fn default() -> Self {
        Self {
            schema_version: crate::SCHEMA_VERSION,
            enabled: false,
            allow_external_commands: false,
            providers: Vec::new(),
        }
    }
}

/// Request payload passed to an asset-generation provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AssetGenRequest {
    pub kind: AssetGenKind,
    pub prompt: String,
    pub out_path: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
}

/// Result returned after invoking an asset-generation provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct AssetGenResult {
    pub ok: bool,
    pub provider: String,
    pub kind: AssetGenKind,
    pub out_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub bytes: u64,
    pub notes: String,
}
