//! Declarative localized Dialogue & Quest/Flag Graph contract (`*.dialogue.json`, `v3.0.0`, `GAP-N1`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_schema_version() -> u32 {
    crate::SCHEMA_VERSION
}

fn default_one_u32() -> u32 {
    1
}

/// Typed value compared against quest flags/counters inside [`DialogueCondition`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum DialogueValue {
    Bool(bool),
    Int(i32),
    String(String),
}

/// Comparison operator used by [`DialogueCondition`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum DialogueCompareOp {
    #[default]
    Eq,
    Ne,
    Gt,
    Gte,
    Lt,
    Lte,
    Truthy,
    Falsy,
}

/// Guard controlling whether a [`DialogueChoice`] is available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DialogueCondition {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_count: Option<u32>,
    #[serde(default)]
    pub op: DialogueCompareOp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<DialogueValue>,
}

/// Deterministic state mutation or event emitted when entering a node or selecting a choice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
pub enum DialogueEffect {
    SetFlag {
        key: String,
        value: bool,
    },
    SetCounter {
        key: String,
        value: i32,
    },
    AddCounter {
        key: String,
        delta: i32,
    },
    GiveItem {
        item: String,
        #[serde(default = "default_one_u32")]
        count: u32,
    },
    TakeItem {
        item: String,
        #[serde(default = "default_one_u32")]
        count: u32,
    },
    #[serde(rename_all = "camelCase")]
    EmitEvent {
        event: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_entity: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<serde_json::Value>,
    },
}

/// Selectable player response attached to a [`DialogueNode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DialogueChoice {
    pub id: String,
    pub text_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<DialogueCondition>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<DialogueEffect>,
}

/// Single localized node inside a [`DialogueDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DialogueNode {
    pub id: String,
    pub speaker_key: String,
    pub line_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<DialogueChoice>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<DialogueEffect>,
    #[serde(default)]
    pub end: bool,
}

/// Reusable dialogue & quest graph asset stored under `assets/**/*.dialogue.json` (`"kind": "dialogue"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DialogueDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    pub entry_node: String,
    pub nodes: Vec<DialogueNode>,
}

/// Parses a canonical `*.dialogue.json` document.
pub fn parse_dialogue_json(input: &str) -> Result<DialogueDocument, serde_json::Error> {
    serde_json::from_str(input)
}
