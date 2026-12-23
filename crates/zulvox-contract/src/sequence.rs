//! Declarative deterministic Sequencer / Timeline contract (`*.seq.json`, `v2.4.0`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_schema_version() -> u32 {
    1
}

/// Interpolation easing curve between two consecutive sequence keyframes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SequenceEasing {
    #[default]
    Linear,
    Step,
    EaseIn,
    EaseOut,
    EaseInOut,
}

/// Single keyframe value along a [`SequenceTrack`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SequenceKeyframe {
    pub time_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vec3: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quat: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bool_value: Option<bool>,
    #[serde(default)]
    pub easing: SequenceEasing,
}

/// Track animating one property (`position`, `rotation`, `scale`, `visible`, or `fov`) of an entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SequenceTrack {
    pub target_entity: String,
    /// Property path: `"position"`, `"rotation"`, `"scale"`, `"visible"`, `"fov"`, or `"splineProgress"`.
    pub property: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spline_entity: Option<String>,
    #[serde(default)]
    pub keyframes: Vec<SequenceKeyframe>,
}

/// Deterministic timeline event marker emitted onto the simulation `EventBus`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SequenceEventMarker {
    pub time_s: f32,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_entity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// Canonical `*.seq.json` document defining a deterministic cutscene or platform track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SequenceDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub duration_s: f32,
    #[serde(rename = "loop", default)]
    pub looped: bool,
    #[serde(default)]
    pub tracks: Vec<SequenceTrack>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<SequenceEventMarker>,
}

/// Parses a [`SequenceDocument`] from JSON text.
pub fn parse_sequence_json(text: &str) -> Result<SequenceDocument, serde_json::Error> {
    serde_json::from_str(text)
}
