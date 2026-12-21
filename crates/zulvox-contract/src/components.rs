use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Built-in procedural/primitive assets usable via `builtin:<name>` in any scene.
pub const BUILTIN_ASSETS: &[&str] = &[
    "builtin:box",
    "builtin:sphere",
    "builtin:capsule",
    "builtin:cylinder",
    "builtin:plane",
    "builtin:quad",
    "builtin:pixel",
];

pub fn is_builtin_asset(path: &str) -> bool {
    BUILTIN_ASSETS.contains(&path)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum CameraKind {
    Fixed,
    Follow,
    FirstPerson,
    ThirdPerson,
    Orbit,
    #[serde(rename = "ortho-2d")]
    Ortho2d,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CameraProjection {
    #[default]
    Perspective,
    Orthographic,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CameraComponent {
    pub kind: CameraKind,
    #[serde(default)]
    pub projection: CameraProjection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ortho_size: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixels_per_unit: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_snap: Option<bool>,
    #[serde(default)]
    pub primary: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub far: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MeshComponent {
    pub asset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default = "default_true")]
    pub cast_shadow: bool,
    #[serde(default = "default_true")]
    pub receive_shadow: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpriteComponent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default = "default_sprite_size")]
    pub size: [f32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixels_per_unit: Option<f32>,
    #[serde(default = "default_anchor")]
    pub anchor: [f32; 2],
    #[serde(default)]
    pub sort_layer: i32,
    #[serde(default)]
    pub order: i32,
    #[serde(default)]
    pub flip_x: bool,
    #[serde(default)]
    pub flip_y: bool,
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default = "default_true")]
    pub visible: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TilemapLayer {
    pub name: String,
    #[serde(default)]
    pub sort_layer: i32,
    pub rows: Vec<String>,
    #[serde(default)]
    pub solid: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TilemapComponent {
    pub tileset: String,
    #[serde(default = "default_cell_size")]
    pub cell_size: [f32; 2],
    #[serde(default)]
    pub legend: BTreeMap<String, u32>,
    #[serde(default)]
    pub layers: Vec<TilemapLayer>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ColliderShape {
    Box,
    Sphere,
    Capsule,
    Cylinder,
    #[serde(rename = "rect2d")]
    Rect2d,
    #[serde(rename = "circle2d")]
    Circle2d,
    #[serde(rename = "capsule2d")]
    Capsule2d,
    Trimesh,
    Heightfield,
}

impl ColliderShape {
    pub fn is_2d(self) -> bool {
        matches!(self, Self::Rect2d | Self::Circle2d | Self::Capsule2d)
    }

    pub fn is_3d_only(self) -> bool {
        matches!(
            self,
            Self::Box
                | Self::Sphere
                | Self::Capsule
                | Self::Cylinder
                | Self::Trimesh
                | Self::Heightfield
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ColliderComponent {
    pub shape: ColliderShape,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f32>,
    #[serde(default)]
    pub center: [f32; 3],
    #[serde(default)]
    pub is_trigger: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restitution: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum RigidBodyKind {
    Static,
    Dynamic,
    Kinematic,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LockAxes {
    #[serde(default)]
    pub rotation_x: bool,
    #[serde(default)]
    pub rotation_y: bool,
    #[serde(default)]
    pub rotation_z: bool,
    #[serde(default)]
    pub translation_x: bool,
    #[serde(default)]
    pub translation_y: bool,
    #[serde(default)]
    pub translation_z: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RigidBodyComponent {
    pub kind: RigidBodyKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restitution: Option<f32>,
    #[serde(default)]
    pub ccd: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock_axes: Option<LockAxes>,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ControllerKind {
    #[serde(rename = "character3d")]
    Character3d,
    #[serde(rename = "character2d")]
    Character2d,
    #[serde(rename = "topdown2d")]
    Topdown2d,
}

impl ControllerKind {
    pub fn is_2d(self) -> bool {
        matches!(self, Self::Character2d | Self::Topdown2d)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ControllerComponent {
    pub kind: ControllerKind,
    pub speed: f32,
    #[serde(default)]
    pub jump: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fall_speed: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accel: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decel: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_height: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slope_limit_deg: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum LightKind {
    Directional,
    Point,
    Spot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LightComponent {
    pub kind: LightKind,
    pub color: String,
    pub intensity: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle_deg: Option<f32>,
    #[serde(default)]
    pub cast_shadow: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpawnComponent {
    #[serde(rename = "for")]
    pub for_kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GoalComponent {
    pub id: String,
    pub label_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TriggerComponent {
    pub event: String,
    #[serde(default)]
    pub once: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ScriptComponent {
    pub module: String,
    #[serde(default)]
    pub props: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AudioComponent {
    pub asset: String,
    #[serde(default)]
    pub spatial: bool,
    #[serde(rename = "loop", default)]
    pub looped: bool,
    #[serde(default = "default_one")]
    pub volume: f32,
    #[serde(default)]
    pub autoplay: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HudComponent {
    pub element: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_key: Option<String>,
}

/// Strictly typed union of all canonical M0/M1 scene components.
///
/// In scene JSON, each component is stored as `{ "<kind>": { ...fields } }` inside
/// `entity.components`. Unknown component keys and unknown fields are rejected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub enum Component {
    Camera(CameraComponent),
    Mesh(MeshComponent),
    Sprite(SpriteComponent),
    Tilemap(TilemapComponent),
    Collider(ColliderComponent),
    #[serde(rename = "rigidbody")]
    RigidBody(RigidBodyComponent),
    Controller(ControllerComponent),
    Light(LightComponent),
    Spawn(SpawnComponent),
    Goal(GoalComponent),
    Trigger(TriggerComponent),
    Script(ScriptComponent),
    Audio(AudioComponent),
    Hud(HudComponent),
}

impl Component {
    /// Returns the canonical JSON key for this component.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Camera(_) => "camera",
            Self::Mesh(_) => "mesh",
            Self::Sprite(_) => "sprite",
            Self::Tilemap(_) => "tilemap",
            Self::Collider(_) => "collider",
            Self::RigidBody(_) => "rigidbody",
            Self::Controller(_) => "controller",
            Self::Light(_) => "light",
            Self::Spawn(_) => "spawn",
            Self::Goal(_) => "goal",
            Self::Trigger(_) => "trigger",
            Self::Script(_) => "script",
            Self::Audio(_) => "audio",
            Self::Hud(_) => "hud",
        }
    }

    /// Parses a component from its canonical key name and JSON object value.
    pub fn from_key_value(key: &str, value: serde_json::Value) -> Result<Self, serde_json::Error> {
        let mut map = serde_json::Map::new();
        map.insert(key.to_string(), value);
        serde_json::from_value(serde_json::Value::Object(map))
    }

    /// Serializes only the inner component payload object (without the outer key wrapper).
    pub fn inner_value(&self) -> serde_json::Value {
        match self {
            Self::Camera(c) => serde_json::to_value(c),
            Self::Mesh(c) => serde_json::to_value(c),
            Self::Sprite(c) => serde_json::to_value(c),
            Self::Tilemap(c) => serde_json::to_value(c),
            Self::Collider(c) => serde_json::to_value(c),
            Self::RigidBody(c) => serde_json::to_value(c),
            Self::Controller(c) => serde_json::to_value(c),
            Self::Light(c) => serde_json::to_value(c),
            Self::Spawn(c) => serde_json::to_value(c),
            Self::Goal(c) => serde_json::to_value(c),
            Self::Trigger(c) => serde_json::to_value(c),
            Self::Script(c) => serde_json::to_value(c),
            Self::Audio(c) => serde_json::to_value(c),
            Self::Hud(c) => serde_json::to_value(c),
        }
        .expect("component serialization cannot fail")
    }
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_sprite_size() -> [f32; 2] {
    [1.0, 1.0]
}

fn default_anchor() -> [f32; 2] {
    [0.5, 0.5]
}

fn default_cell_size() -> [f32; 2] {
    [1.0, 1.0]
}
