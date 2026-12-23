//! Declarative deterministic Behavior Tree & Blackboard contract (`*.bt.json`, `v2.7.0`, `GAP-AI1`).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{canonical_zero_f32, scrub_f32, scrub_vec3};

fn default_schema_version() -> u32 {
    crate::SCHEMA_VERSION
}

fn default_one_u32() -> u32 {
    1
}

fn default_bt_stop() -> f32 {
    0.6
}

/// Typed deterministic blackboard value stored inside [`BehaviorTreeDocument`] and runtime snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum BlackboardValue {
    Bool(bool),
    Float(f32),
    Vec3([f32; 3]),
    String(String),
}

impl BlackboardValue {
    /// Scrubs non-finite floats and canonicalizes `-0.0` to `+0.0`.
    pub fn scrubbed(self) -> Self {
        match self {
            Self::Bool(b) => Self::Bool(b),
            Self::Float(v) => Self::Float(canonical_zero_f32(scrub_f32(v).0)),
            Self::Vec3(v) => Self::Vec3(scrub_vec3(v).0),
            Self::String(s) => Self::String(s),
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_vec3(&self) -> Option<[f32; 3]> {
        match self {
            Self::Vec3(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Comparison operator used by [`BtNode::CheckBlackboard`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum BtCompareOp {
    #[default]
    Eq,
    Ne,
    Gt,
    Gte,
    Lt,
    Lte,
    Exists,
}

/// Declarative Behavior Tree node (`*.bt.json`, `v2.7.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum BtNode {
    Selector {
        id: String,
        #[serde(default)]
        children: Vec<BtNode>,
    },
    Sequence {
        id: String,
        #[serde(default)]
        children: Vec<BtNode>,
    },
    #[serde(rename_all = "camelCase")]
    Parallel {
        id: String,
        #[serde(default = "default_one_u32")]
        success_threshold: u32,
        #[serde(default)]
        children: Vec<BtNode>,
    },
    Inverter {
        id: String,
        child: Box<BtNode>,
    },
    Repeat {
        id: String,
        /// `0` repeats until child returns `Failure`.
        #[serde(default)]
        times: u32,
        child: Box<BtNode>,
    },
    #[serde(rename_all = "camelCase")]
    Cooldown {
        id: String,
        duration_s: f32,
        child: Box<BtNode>,
    },
    CheckBlackboard {
        id: String,
        key: String,
        #[serde(default)]
        op: BtCompareOp,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<BlackboardValue>,
    },
    SetBlackboard {
        id: String,
        key: String,
        value: BlackboardValue,
    },
    #[serde(rename_all = "camelCase")]
    MoveTo {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_entity: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        position: Option<[f32; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        speed: Option<f32>,
        #[serde(default = "default_bt_stop")]
        stop_distance: f32,
    },
    #[serde(rename_all = "camelCase")]
    Wait {
        id: String,
        duration_s: f32,
    },
    #[serde(rename_all = "camelCase")]
    EmitEvent {
        id: String,
        event: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_entity: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<serde_json::Value>,
    },
    ScriptLeaf {
        id: String,
        action: String,
    },
}

impl BtNode {
    /// Returns the node's unique identifier within the tree document.
    pub fn id(&self) -> &str {
        match self {
            Self::Selector { id, .. }
            | Self::Sequence { id, .. }
            | Self::Parallel { id, .. }
            | Self::Inverter { id, .. }
            | Self::Repeat { id, .. }
            | Self::Cooldown { id, .. }
            | Self::CheckBlackboard { id, .. }
            | Self::SetBlackboard { id, .. }
            | Self::MoveTo { id, .. }
            | Self::Wait { id, .. }
            | Self::EmitEvent { id, .. }
            | Self::ScriptLeaf { id, .. } => id.as_str(),
        }
    }
}

/// Reusable Behavior Tree asset stored under `assets/**/*.bt.json` (`"kind": "behavior"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BehaviorTreeDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub initial_blackboard: BTreeMap<String, BlackboardValue>,
    pub root: BtNode,
}

/// Parses a canonical `*.bt.json` behavior tree document.
pub fn parse_behavior_tree_json(input: &str) -> Result<BehaviorTreeDocument, serde_json::Error> {
    serde_json::from_str(input)
}
