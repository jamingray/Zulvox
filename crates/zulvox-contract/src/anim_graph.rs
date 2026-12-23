//! Declarative Animation State Machine & Blend Tree contract (`*.anim.json`, `v2.3.0`).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_schema_version() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_crossfade_s() -> f32 {
    0.15
}

/// Typed animation graph parameter declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum AnimParamDef {
    Float {
        #[serde(default)]
        default: f32,
    },
    Bool {
        #[serde(default)]
        default: bool,
    },
}

/// Comparison operator for animation transition conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum AnimConditionOp {
    Gt,
    Gte,
    Lt,
    Lte,
    Eq,
    Neq,
}

/// Guard condition evaluated against an animation graph parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnimCondition {
    pub param: String,
    pub op: AnimConditionOp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_value: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bool_value: Option<bool>,
}

/// Single clip sample in a 1D animation blend tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BlendChild1D {
    pub clip: String,
    pub threshold: f32,
    #[serde(default = "default_one")]
    pub speed: f32,
}

/// Single clip sample in a 2D Cartesian animation blend tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BlendChild2D {
    pub clip: String,
    pub position: [f32; 2],
    #[serde(default = "default_one")]
    pub speed: f32,
}

/// Parametric 1D or 2D blend tree evaluated inside an animation state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum AnimBlendTree {
    #[serde(rename = "1d", rename_all = "camelCase")]
    OneD {
        param: String,
        children: Vec<BlendChild1D>,
    },
    #[serde(rename = "2d", rename_all = "camelCase")]
    TwoD {
        param_x: String,
        param_y: String,
        children: Vec<BlendChild2D>,
    },
}

/// Normalized timeline event marker emitted deterministically onto the simulation `EventBus`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnimEventMarker {
    pub name: String,
    pub time_norm: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// Named animation state playing either a single clip or a parametric blend tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnimStateDef {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_tree: Option<AnimBlendTree>,
    #[serde(rename = "loop", default = "default_true")]
    pub looped: bool,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<AnimEventMarker>,
}

/// Directed state transition with optional normalized exit time and guard conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnimTransitionDef {
    pub from: String,
    pub to: String,
    #[serde(default = "default_crossfade_s")]
    pub crossfade_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_time: Option<f32>,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub conditions: Vec<AnimCondition>,
}

/// Canonical `*.anim.json` document defining a deterministic animation state machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnimGraphDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub default_state: String,
    #[serde(default)]
    pub parameters: BTreeMap<String, AnimParamDef>,
    #[serde(default)]
    pub states: BTreeMap<String, AnimStateDef>,
    #[serde(default)]
    pub transitions: Vec<AnimTransitionDef>,
}

/// Parses an [`AnimGraphDocument`] from JSON text.
pub fn parse_anim_graph_json(text: &str) -> Result<AnimGraphDocument, serde_json::Error> {
    serde_json::from_str(text)
}
