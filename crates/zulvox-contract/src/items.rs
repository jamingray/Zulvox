//! Declarative Item Database & Loot Table contract (`*.items.json`, `v3.2.0`, `GAP-RPG2`).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_schema_version() -> u32 {
    crate::SCHEMA_VERSION
}

fn default_true() -> bool {
    true
}

fn default_max_stack() -> u32 {
    99
}

fn default_weight() -> f32 {
    1.0
}

fn default_one_u32() -> u32 {
    1
}

/// Reusable item definition inside an [`ItemDatabaseDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ItemDef {
    pub id: String,
    pub name_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description_key: Option<String>,
    #[serde(default = "default_true")]
    pub stackable: bool,
    #[serde(default = "default_max_stack")]
    pub max_stack: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equip_slot: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite_asset: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stat_modifiers: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

/// Weighted entry inside a [`LootTableDef`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LootEntry {
    pub item: String,
    #[serde(default = "default_weight")]
    pub weight: f32,
    #[serde(default = "default_one_u32")]
    pub min_count: u32,
    #[serde(default = "default_one_u32")]
    pub max_count: u32,
}

/// Deterministic weighted loot table rolled with ChaCha8 RNG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LootTableDef {
    pub id: String,
    #[serde(default = "default_one_u32")]
    pub rolls: u32,
    #[serde(default)]
    pub entries: Vec<LootEntry>,
}

/// Reusable item & loot database stored under `assets/**/*.items.json` (`"kind": "items"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ItemDatabaseDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub items: Vec<ItemDef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loot_tables: Vec<LootTableDef>,
}

/// Parses a canonical `*.items.json` document.
pub fn parse_items_json(input: &str) -> Result<ItemDatabaseDocument, serde_json::Error> {
    serde_json::from_str(input)
}
