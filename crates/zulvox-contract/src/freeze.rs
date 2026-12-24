//! Deterministic v1.0.0 contract freeze snapshot and SHA-256 fingerprint.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::asset_gen::AssetGenHooksConfig;
use crate::behavior::BehaviorTreeDocument;
use crate::components::BUILTIN_ASSETS;
use crate::dialogue::DialogueDocument;
use crate::explain::list_components;
use crate::font::FontDocument;
use crate::items::ItemDatabaseDocument;
use crate::manifest::ProjectManifest;
use crate::material::MaterialDocument;
use crate::persistence::{SaveSlotDocument, SettingsDocument, StringsCatalog};
use crate::prefab::PrefabDocument;
use crate::rules::all_rules;
use crate::scene::SceneDocument;
use crate::spritesheet::SpriteSheetDocument;
use crate::ui::UiDocument;

/// Canonical frozen contract snapshot hashed for v1.0.0 compatibility checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContractFreezeSnapshot {
    pub contract_version: String,
    pub schema_version: u32,
    pub query_api_version: String,
    pub mcp_protocol_version: String,
    pub builtin_assets: Vec<String>,
    pub component_kinds: Vec<String>,
    pub rule_codes: Vec<String>,
    pub schemas: BTreeMap<String, serde_json::Value>,
    pub contract_sha256: String,
}

/// Builds the deterministic [`ContractFreezeSnapshot`] for the current `zulvox-contract`.
pub fn build_contract_freeze_snapshot() -> ContractFreezeSnapshot {
    let mut builtin_assets: Vec<String> = BUILTIN_ASSETS.iter().map(|s| (*s).to_string()).collect();
    builtin_assets.sort();

    let mut component_kinds: Vec<String> = list_components()
        .iter()
        .map(|c| c.name.to_string())
        .collect();
    component_kinds.sort();

    let mut rule_codes: Vec<String> = all_rules().iter().map(|r| r.code.to_string()).collect();
    rule_codes.sort();

    let mut schemas = BTreeMap::new();
    insert_schema::<ProjectManifest>(&mut schemas, "ProjectManifest");
    insert_schema::<BehaviorTreeDocument>(&mut schemas, "BehaviorTreeDocument");
    insert_schema::<DialogueDocument>(&mut schemas, "DialogueDocument");
    insert_schema::<ItemDatabaseDocument>(&mut schemas, "ItemDatabaseDocument");
    insert_schema::<MaterialDocument>(&mut schemas, "MaterialDocument");
    insert_schema::<SceneDocument>(&mut schemas, "SceneDocument");
    insert_schema::<SpriteSheetDocument>(&mut schemas, "SpriteSheetDocument");
    insert_schema::<PrefabDocument>(&mut schemas, "PrefabDocument");
    insert_schema::<SaveSlotDocument>(&mut schemas, "SaveSlotDocument");
    insert_schema::<SettingsDocument>(&mut schemas, "SettingsDocument");
    insert_schema::<StringsCatalog>(&mut schemas, "StringsCatalog");
    insert_schema::<UiDocument>(&mut schemas, "UiDocument");
    insert_schema::<FontDocument>(&mut schemas, "FontDocument");
    insert_schema::<AssetGenHooksConfig>(&mut schemas, "AssetGenHooksConfig");

    let mut snapshot = ContractFreezeSnapshot {
        contract_version: crate::CONTRACT_FROZEN_VERSION.to_string(),
        schema_version: crate::SCHEMA_VERSION,
        query_api_version: crate::QUERY_API_VERSION.to_string(),
        mcp_protocol_version: crate::MCP_PROTOCOL_VERSION.to_string(),
        builtin_assets,
        component_kinds,
        rule_codes,
        schemas,
        contract_sha256: String::new(),
    };

    let raw = serde_json::to_value(&snapshot).expect("contract freeze snapshot serialization");
    let canonical = canonicalize_json_value(raw);
    let bytes = serde_json::to_vec(&canonical).expect("canonical contract freeze JSON");
    snapshot.contract_sha256 = hex::encode(Sha256::digest(bytes));
    snapshot
}

/// Returns the deterministic lowercase hex SHA-256 fingerprint of the contract freeze snapshot.
pub fn contract_freeze_sha256() -> String {
    build_contract_freeze_snapshot().contract_sha256
}

fn insert_schema<T: JsonSchema>(out: &mut BTreeMap<String, serde_json::Value>, name: &str) {
    let raw = serde_json::to_value(schemars::schema_for!(T))
        .expect("JSON schema serialization cannot fail");
    out.insert(name.to_string(), canonicalize_json_value(raw));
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
