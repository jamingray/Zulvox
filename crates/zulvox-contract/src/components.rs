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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_index: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_offset: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collision_pullback: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collision_margin: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouse_sensitivity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pitch_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pitch_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_yaw_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_pitch_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock_cursor: Option<bool>,
}

impl Default for CameraComponent {
    fn default() -> Self {
        Self {
            kind: CameraKind::Fixed,
            projection: CameraProjection::Perspective,
            fov: None,
            ortho_size: None,
            pixels_per_unit: None,
            pixel_snap: None,
            primary: false,
            target: None,
            distance: None,
            near: None,
            far: None,
            player_index: None,
            target_offset: None,
            collision_pullback: None,
            collision_margin: None,
            mouse_sensitivity: None,
            min_pitch_deg: None,
            max_pitch_deg: None,
            orbit_yaw_deg: None,
            orbit_pitch_deg: None,
            lock_cursor: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum AlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shader: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shader_params: BTreeMap<String, [f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub albedo_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_roughness_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ao_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_strength: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_mode: Option<AlphaMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_cutoff: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transmission: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ior: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub double_sided: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<OutlineConfig>,
}

impl Default for MeshComponent {
    fn default() -> Self {
        Self {
            asset: "builtin:box".to_string(),
            material: None,
            color: None,
            cast_shadow: true,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
            normal_scale: None,
            emissive: None,
            emissive_strength: None,
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            outline: None,
        }
    }
}

/// Optional exterior silhouette outline drawn strictly outside `StateDigest` (`v3.3.0`, `GAP-R7`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OutlineConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_outline_color")]
    pub color: String,
    #[serde(default = "default_outline_width_px")]
    pub width_px: f32,
}

impl Default for OutlineConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            color: default_outline_color(),
            width_px: default_outline_width_px(),
        }
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_map: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub lit: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub occluder: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<OutlineConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shader: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shader_params: BTreeMap<String, [f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palette_lut: Option<String>,
}

impl Default for SpriteComponent {
    fn default() -> Self {
        Self {
            asset: None,
            color: None,
            size: default_sprite_size(),
            pixels_per_unit: None,
            anchor: default_anchor(),
            sort_layer: 0,
            order: 0,
            flip_x: false,
            flip_y: false,
            opacity: 1.0,
            visible: true,
            normal_map: None,
            lit: false,
            occluder: false,
            outline: None,
            shader: None,
            shader_params: BTreeMap::new(),
            palette_lut: None,
        }
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_tileset: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub lit: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub occluders: bool,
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
    #[serde(
        default = "default_collision_layer",
        skip_serializing_if = "is_default_collision_layer"
    )]
    pub collision_layer: u32,
    #[serde(
        default = "default_collision_mask",
        skip_serializing_if = "is_default_collision_mask"
    )]
    pub collision_mask: u32,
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MovementSpace {
    #[default]
    Auto,
    CameraRelative,
    World,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_index: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_speed_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_movement: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub movement_space: Option<MovementSpace>,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub carry_on_moving_platforms: bool,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub coyote_time_s: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub jump_buffer_s: f32,
}

impl Default for ControllerComponent {
    fn default() -> Self {
        Self {
            kind: ControllerKind::Character3d,
            speed: 6.0,
            jump: 0.0,
            gravity: None,
            max_fall_speed: None,
            accel: None,
            decel: None,
            step_height: None,
            slope_limit_deg: None,
            player_index: None,
            turn_speed_deg: None,
            face_movement: None,
            movement_space: None,
            carry_on_moving_platforms: true,
            coyote_time_s: 0.0,
            jump_buffer_s: 0.0,
        }
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_index: Option<u8>,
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
    #[serde(default, skip_serializing_if = "is_false")]
    pub run_while_paused: bool,
}

/// Audio bus routing target (`v2.1.0`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AudioBus {
    Master,
    Music,
    #[default]
    Sfx,
    Ambient,
    Ui,
}

/// Spatial distance attenuation curve model (`v2.1.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioAttenuation {
    #[default]
    Linear,
    Inverse,
    Exponential,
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
    #[serde(default)]
    pub bus: AudioBus,
    #[serde(default)]
    pub attenuation: AudioAttenuation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_distance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolloff: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_start_s: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_end_s: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_start_sample: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_end_sample: Option<u64>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub persistent: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HudComponent {
    pub element: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_key: Option<String>,
}

/// 2D dynamic light kind (`v2.2.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Light2dKind {
    Point,
    Spot,
    Directional,
}

/// Dynamic 2D light source supporting normal maps and 2D shadow occluders (`v2.2.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Light2dComponent {
    pub kind: Light2dKind,
    pub color: String,
    #[serde(default = "default_one")]
    pub intensity: f32,
    #[serde(default = "default_light2d_radius")]
    pub radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cone_angle_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f32; 2]>,
    #[serde(default)]
    pub cast_shadows: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_softness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f32>,
}

/// Camera-relative parallax scrolling layer for 2D sprites (`v2.2.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Parallax2dComponent {
    #[serde(default = "default_parallax_scale")]
    pub scroll_scale: [f32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_size: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autoscroll: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_anchor: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_offset_px: Option<[f32; 2]>,
}

/// Physics joint/constraint kind (`v2.2.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum JointKind {
    Fixed,
    #[serde(alias = "revolute")]
    Hinge,
    #[serde(alias = "prismatic")]
    Slider,
    #[serde(alias = "distance")]
    Spring,
}

/// Deterministic physics impulse joint connecting the owning entity to `targetEntity` (`v2.2.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct JointComponent {
    pub kind: JointKind,
    pub target_entity: String,
    #[serde(default)]
    pub local_anchor_a: [f32; 3],
    #[serde(default)]
    pub local_anchor_b: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motor_target_velocity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motor_target_position: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motor_stiffness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motor_damping: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motor_max_force: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest_length: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stiffness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damping: Option<f32>,
    #[serde(default)]
    pub contacts_enabled: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Strictly typed union of all canonical M0–v2.3 scene components.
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
    Animator(AnimatorComponent),
    NavAgent(NavAgentComponent),
    Terrain(TerrainComponent),
    Vfx(VfxEmitterComponent),
    Light2d(Light2dComponent),
    Parallax2d(Parallax2dComponent),
    Joint(JointComponent),
    Decal(DecalComponent),
    ReflectionProbe(ReflectionProbeComponent),
    Sequencer(SequencerComponent),
    AudioZone(AudioZoneComponent),
    AdaptiveMusic(AdaptiveMusicComponent),
    Trail(TrailComponent),
    FogVolume(FogVolumeComponent),
    Behavior(BehaviorComponent),
    NavObstacle(NavObstacleComponent),
    NavLink(NavLinkComponent),
    NavCostZone(NavCostZoneComponent),
    Spline(SplineComponent),
    Foliage(FoliageScatterComponent),
    Dialogue(DialogueComponent),
    VirtualCamera(VirtualCameraComponent),
    BoneSocket(BoneSocketComponent),
    StreamVolume(StreamVolumeComponent),
    SpriteAnimator(SpriteAnimatorComponent),
    Stats(StatsComponent),
    Hitbox(HitboxComponent),
    Hurtbox(HurtboxComponent),
    Inventory(InventoryComponent),
    ForceVolume(ForceVolumeComponent),
    Vehicle(VehicleComponent),
    Destructible(DestructibleComponent),
    GpuParticles(GpuParticlesComponent),
    PostFxVolume(PostFxVolumeComponent),
}

/// Built-in preset for [`GpuParticlesComponent`] (`v3.3.0`, `GAP-V2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum GpuParticlePreset {
    Custom,
    Rain,
    Snow,
    #[default]
    Embers,
    Spores,
    Dust,
}

/// Compute-simulated GPU particle system (1k–65k particles, strictly outside `StateDigest`, `v3.3.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GpuParticlesComponent {
    #[serde(default)]
    pub preset: GpuParticlePreset,
    #[serde(default = "default_gpu_particle_count")]
    pub count: u32,
    #[serde(default = "default_gpu_particle_bounds")]
    pub bounds_extents: [f32; 3],
    #[serde(default = "default_gpu_particle_velocity")]
    pub velocity: [f32; 3],
    #[serde(default = "default_gpu_particle_gravity")]
    pub gravity: f32,
    #[serde(default = "default_gpu_particle_turb_strength")]
    pub turbulence_strength: f32,
    #[serde(default = "default_gpu_particle_turb_freq")]
    pub turbulence_frequency: f32,
    #[serde(default = "default_gpu_particle_size_range")]
    pub size_range: [f32; 2],
    #[serde(default = "default_gpu_particle_lifetime_range")]
    pub lifetime_range: [f32; 2],
    #[serde(default = "default_gpu_particle_color_start")]
    pub color_start: String,
    #[serde(default = "default_gpu_particle_color_end")]
    pub color_end: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flipbook_grid: Option<[u32; 2]>,
    #[serde(default = "default_gpu_particle_soft_fade")]
    pub soft_depth_fade: f32,
    #[serde(default)]
    pub depth_collision: bool,
    #[serde(default = "default_gpu_particle_bounce")]
    pub collision_bounce: f32,
    #[serde(default = "default_foliage_seed")]
    pub seed: u64,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for GpuParticlesComponent {
    fn default() -> Self {
        Self {
            preset: GpuParticlePreset::Embers,
            count: default_gpu_particle_count(),
            bounds_extents: default_gpu_particle_bounds(),
            velocity: default_gpu_particle_velocity(),
            gravity: default_gpu_particle_gravity(),
            turbulence_strength: default_gpu_particle_turb_strength(),
            turbulence_frequency: default_gpu_particle_turb_freq(),
            size_range: default_gpu_particle_size_range(),
            lifetime_range: default_gpu_particle_lifetime_range(),
            color_start: default_gpu_particle_color_start(),
            color_end: default_gpu_particle_color_end(),
            texture: None,
            flipbook_grid: None,
            soft_depth_fade: default_gpu_particle_soft_fade(),
            depth_collision: false,
            collision_bounce: default_gpu_particle_bounce(),
            seed: 1,
            enabled: true,
        }
    }
}

/// Shape of a [`PostFxVolumeComponent`] (`v3.3.0`, `GAP-R7`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum PostFxVolumeShape {
    #[default]
    Box,
    Sphere,
}

/// Localized priority-ranked post-FX & `.cube` 3D LUT grading volume (strictly outside `StateDigest`, `v3.3.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PostFxVolumeComponent {
    #[serde(default)]
    pub shape: PostFxVolumeShape,
    #[serde(default = "default_postfx_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_postfx_radius")]
    pub radius: f32,
    #[serde(default = "default_postfx_blend")]
    pub blend_distance: f32,
    #[serde(default = "default_vcam_priority")]
    pub priority: i32,
    #[serde(default)]
    pub global: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bloom_intensity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vignette: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lut_asset: Option<String>,
    #[serde(default = "default_one")]
    pub lut_intensity: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for PostFxVolumeComponent {
    fn default() -> Self {
        Self {
            shape: PostFxVolumeShape::Box,
            extents: default_postfx_extents(),
            radius: default_postfx_radius(),
            blend_distance: default_postfx_blend(),
            priority: default_vcam_priority(),
            global: false,
            exposure: None,
            bloom_intensity: None,
            vignette: None,
            saturation: None,
            contrast: None,
            temperature: None,
            tint: None,
            lut_asset: None,
            lut_intensity: 1.0,
            enabled: true,
        }
    }
}

/// PBR splat layer definition on [`TerrainComponent`] (`v3.3.0`, `GAP-R6`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TerrainSplatLayer {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub albedo_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_map: Option<String>,
    #[serde(default = "default_splat_color")]
    pub color: String,
    #[serde(default = "default_splat_roughness")]
    pub roughness: f32,
    #[serde(default = "default_splat_metallic")]
    pub metallic: f32,
    #[serde(default = "default_splat_uv_scale")]
    pub uv_scale: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_height: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_height: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_slope_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slope_deg: Option<f32>,
}

/// Atomic radial brush stroke painting one splat layer (`0..=3`) onto [`TerrainComponent`] (`v3.3.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TerrainSplatBrushOp {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub layer: u32,
    #[serde(default = "default_one")]
    pub strength: f32,
    #[serde(default = "default_splat_falloff")]
    pub falloff: f32,
}

/// How a timed [`StatusEffectSpec`] modifies a stat (`v3.2.0`, `GAP-RPG1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum StatusEffectOp {
    #[default]
    Add,
    Multiply,
    Dot,
    Regen,
}

/// Timed modifier or periodic damage/heal effect attached to [`StatsComponent`] or [`HitboxComponent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StatusEffectSpec {
    pub id: String,
    pub stat: String,
    #[serde(default)]
    pub op: StatusEffectOp,
    #[serde(default)]
    pub value: f32,
    #[serde(default = "default_one")]
    pub duration_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_interval_s: Option<f32>,
}

/// Declarative RPG stats, team affinity, attributes, and active status effects (`v3.2.0`, `GAP-RPG1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StatsComponent {
    #[serde(default = "default_hundred")]
    pub hp: f32,
    #[serde(default = "default_hundred")]
    pub max_hp: f32,
    #[serde(default = "default_hundred")]
    pub stamina: f32,
    #[serde(default = "default_hundred")]
    pub max_stamina: f32,
    #[serde(default)]
    pub mana: f32,
    #[serde(default)]
    pub max_mana: f32,
    #[serde(default = "default_neutral_team")]
    pub team: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_effects: Vec<StatusEffectSpec>,
    #[serde(default)]
    pub destroy_on_zero_hp: bool,
    #[serde(default = "default_hit_reaction_strength")]
    pub hit_reaction_strength: f32,
    #[serde(default = "default_camera_shake_on_hit")]
    pub camera_shake_on_hit: f32,
}

impl Default for StatsComponent {
    fn default() -> Self {
        Self {
            hp: 100.0,
            max_hp: 100.0,
            stamina: 100.0,
            max_stamina: 100.0,
            mana: 0.0,
            max_mana: 0.0,
            team: default_neutral_team(),
            attributes: BTreeMap::new(),
            active_effects: Vec::new(),
            destroy_on_zero_hp: false,
            hit_reaction_strength: default_hit_reaction_strength(),
            camera_shake_on_hit: default_camera_shake_on_hit(),
        }
    }
}

/// Collision volume shape for [`HitboxComponent`] and [`HurtboxComponent`] (`v3.2.0`, `GAP-RPG1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CombatBoxShape {
    #[default]
    Box,
    Sphere,
}

/// Offensive damage volume evaluated deterministically against opposing [`HurtboxComponent`]s (`v3.2.0`, `GAP-RPG1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HitboxComponent {
    #[serde(default)]
    pub shape: CombatBoxShape,
    #[serde(default = "default_combat_box_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_combat_box_radius")]
    pub radius: f32,
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default = "default_hitbox_damage")]
    pub damage: f32,
    #[serde(default = "default_hitbox_knockback")]
    pub knockback: [f32; 3],
    #[serde(default = "default_neutral_team")]
    pub team: String,
    #[serde(
        default = "default_collision_layer",
        skip_serializing_if = "is_default_collision_layer"
    )]
    pub layer: u32,
    #[serde(
        default = "default_collision_mask",
        skip_serializing_if = "is_default_collision_mask"
    )]
    pub mask: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_id: Option<String>,
    #[serde(default = "default_true")]
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_effect: Option<StatusEffectSpec>,
}

impl Default for HitboxComponent {
    fn default() -> Self {
        Self {
            shape: CombatBoxShape::Box,
            extents: default_combat_box_extents(),
            radius: default_combat_box_radius(),
            offset: [0.0; 3],
            damage: default_hitbox_damage(),
            knockback: default_hitbox_knockback(),
            team: default_neutral_team(),
            layer: default_collision_layer(),
            mask: default_collision_mask(),
            hit_id: None,
            active: true,
            status_effect: None,
        }
    }
}

/// Defensive damage receiver with i-frames and damage scaling (`v3.2.0`, `GAP-RPG1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HurtboxComponent {
    #[serde(default)]
    pub shape: CombatBoxShape,
    #[serde(default = "default_hurtbox_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_combat_box_radius")]
    pub radius: f32,
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default = "default_neutral_team")]
    pub team: String,
    #[serde(
        default = "default_collision_layer",
        skip_serializing_if = "is_default_collision_layer"
    )]
    pub layer: u32,
    #[serde(default = "default_iframes_s")]
    pub i_frames_s: f32,
    #[serde(default = "default_one")]
    pub damage_multiplier: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for HurtboxComponent {
    fn default() -> Self {
        Self {
            shape: CombatBoxShape::Box,
            extents: default_hurtbox_extents(),
            radius: default_combat_box_radius(),
            offset: [0.0; 3],
            team: default_neutral_team(),
            layer: default_collision_layer(),
            i_frames_s: default_iframes_s(),
            damage_multiplier: 1.0,
            enabled: true,
        }
    }
}

/// Item stack stored inside an [`InventoryComponent`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InventoryStack {
    pub item: String,
    #[serde(default = "default_one_u32")]
    pub count: u32,
}

/// Slot-based inventory with stacking, equipment auto-bound to `boneSocket`s, and optional initial loot table (`v3.2.0`, `GAP-RPG2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InventoryComponent {
    pub database: String,
    #[serde(default = "default_inventory_capacity")]
    pub capacity: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<InventoryStack>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub equipped: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loot_table: Option<String>,
}

impl Default for InventoryComponent {
    fn default() -> Self {
        Self {
            database: String::new(),
            capacity: default_inventory_capacity(),
            items: Vec::new(),
            equipped: BTreeMap::new(),
            loot_table: None,
        }
    }
}

/// Kind of physical force volume (`v3.2.0`, `GAP-PH1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum ForceVolumeKind {
    Buoyancy,
    #[default]
    Wind,
    Gravity,
    JumpPad,
}

/// Shape of a [`ForceVolumeComponent`] (`v3.2.0`, `GAP-PH1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ForceVolumeShape {
    #[default]
    Box,
    Sphere,
}

/// Deterministic buoyancy, wind, gravity override, or jump-pad volume (`v3.2.0`, `GAP-PH1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ForceVolumeComponent {
    #[serde(default)]
    pub kind: ForceVolumeKind,
    #[serde(default)]
    pub shape: ForceVolumeShape,
    #[serde(default = "default_force_volume_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_three")]
    pub radius: f32,
    #[serde(default = "default_force_vector")]
    pub force: [f32; 3],
    #[serde(default = "default_fluid_density")]
    pub fluid_density: f32,
    #[serde(default = "default_force_drag")]
    pub drag: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_y: Option<f32>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for ForceVolumeComponent {
    fn default() -> Self {
        Self {
            kind: ForceVolumeKind::Wind,
            shape: ForceVolumeShape::Box,
            extents: default_force_volume_extents(),
            radius: 3.0,
            force: default_force_vector(),
            fluid_density: default_fluid_density(),
            drag: default_force_drag(),
            surface_y: None,
            enabled: true,
        }
    }
}

/// Single wheel specification on a deterministic raycast suspension [`VehicleComponent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VehicleWheelSpec {
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default = "default_wheel_rest_length")]
    pub rest_length: f32,
    #[serde(default = "default_wheel_radius")]
    pub radius: f32,
    #[serde(default)]
    pub steerable: bool,
    #[serde(default = "default_true")]
    pub driven: bool,
}

/// Deterministic raycast suspension vehicle controller (`v3.2.0`, `GAP-PH1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VehicleComponent {
    #[serde(default)]
    pub wheels: Vec<VehicleWheelSpec>,
    #[serde(default = "default_suspension_stiffness")]
    pub suspension_stiffness: f32,
    #[serde(default = "default_suspension_damping")]
    pub suspension_damping: f32,
    #[serde(default = "default_vehicle_max_speed")]
    pub max_speed: f32,
    #[serde(default = "default_vehicle_engine_force")]
    pub engine_force: f32,
    #[serde(default = "default_vehicle_brake_force")]
    pub brake_force: f32,
    #[serde(default = "default_vehicle_max_steer_deg")]
    pub max_steer_deg: f32,
    #[serde(default = "default_true")]
    pub driver_controlled: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for VehicleComponent {
    fn default() -> Self {
        Self {
            wheels: vec![
                VehicleWheelSpec {
                    offset: [-0.9, 0.0, -1.2],
                    rest_length: default_wheel_rest_length(),
                    radius: default_wheel_radius(),
                    steerable: true,
                    driven: true,
                },
                VehicleWheelSpec {
                    offset: [0.9, 0.0, -1.2],
                    rest_length: default_wheel_rest_length(),
                    radius: default_wheel_radius(),
                    steerable: true,
                    driven: true,
                },
                VehicleWheelSpec {
                    offset: [-0.9, 0.0, 1.2],
                    rest_length: default_wheel_rest_length(),
                    radius: default_wheel_radius(),
                    steerable: false,
                    driven: true,
                },
                VehicleWheelSpec {
                    offset: [0.9, 0.0, 1.2],
                    rest_length: default_wheel_rest_length(),
                    radius: default_wheel_radius(),
                    steerable: false,
                    driven: true,
                },
            ],
            suspension_stiffness: default_suspension_stiffness(),
            suspension_damping: default_suspension_damping(),
            max_speed: default_vehicle_max_speed(),
            engine_force: default_vehicle_engine_force(),
            brake_force: default_vehicle_brake_force(),
            max_steer_deg: default_vehicle_max_steer_deg(),
            driver_controlled: true,
            enabled: true,
        }
    }
}

/// Fracture-swap destructible prop spawning ChaCha8-scattered shards and optional loot (`v3.2.0`, `GAP-PH1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DestructibleComponent {
    #[serde(default = "default_destructible_hp")]
    pub hp: f32,
    #[serde(default = "default_destructible_hp")]
    pub max_hp: f32,
    #[serde(default = "default_shard_count")]
    pub shard_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_mesh: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_color: Option<String>,
    #[serde(default = "default_shard_impulse")]
    pub shard_impulse: f32,
    #[serde(default = "default_shard_lifetime_s")]
    pub shard_lifetime_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loot_database: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loot_table: Option<String>,
    #[serde(default = "default_foliage_seed")]
    pub seed: u64,
    #[serde(default)]
    pub broken: bool,
}

impl Default for DestructibleComponent {
    fn default() -> Self {
        Self {
            hp: default_destructible_hp(),
            max_hp: default_destructible_hp(),
            shard_count: default_shard_count(),
            shard_mesh: None,
            shard_color: None,
            shard_impulse: default_shard_impulse(),
            shard_lifetime_s: default_shard_lifetime_s(),
            loot_database: None,
            loot_table: None,
            seed: 1,
            broken: false,
        }
    }
}

/// Volume shape for additive sub-scene streaming triggers (`v3.1.0`, `GAP-W3`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum StreamVolumeShape {
    #[default]
    Box,
    Sphere,
}

/// Additive sub-scene / chunk streaming volume loaded deterministically at tick boundaries (`v3.1.0`, `GAP-W3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StreamVolumeComponent {
    #[serde(default)]
    pub shape: StreamVolumeShape,
    #[serde(default = "default_stream_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_stream_radius")]
    pub radius: f32,
    pub sub_scene: String,
    pub prefix: String,
    #[serde(default = "default_stream_load_radius")]
    pub load_radius: f32,
    #[serde(default = "default_stream_unload_radius")]
    pub unload_radius: f32,
    #[serde(default = "default_true")]
    pub auto_stream: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for StreamVolumeComponent {
    fn default() -> Self {
        Self {
            shape: StreamVolumeShape::Box,
            extents: default_stream_extents(),
            radius: default_stream_radius(),
            sub_scene: String::new(),
            prefix: String::new(),
            load_radius: default_stream_load_radius(),
            unload_radius: default_stream_unload_radius(),
            auto_stream: true,
            enabled: true,
        }
    }
}

/// Deterministic 2D sprite sheet flipbook animator (`v3.1.0`, `GAP-2D1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpriteAnimatorComponent {
    pub sheet: String,
    #[serde(default = "default_idle_clip")]
    pub clip: String,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default = "default_true")]
    pub playing: bool,
    #[serde(rename = "loop", default = "default_true")]
    pub looped: bool,
    #[serde(default)]
    pub auto_locomotion: bool,
    #[serde(default)]
    pub flip_x_from_velocity: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_clip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub walk_clip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jump_clip: Option<String>,
}

impl Default for SpriteAnimatorComponent {
    fn default() -> Self {
        Self {
            sheet: String::new(),
            clip: default_idle_clip(),
            speed: default_one(),
            playing: true,
            looped: true,
            auto_locomotion: false,
            flip_x_from_velocity: false,
            idle_clip: None,
            walk_clip: None,
            jump_clip: None,
        }
    }
}

/// Deterministic ribbon/trail VFX component sampled per simulation tick (`v2.6.0`, `GAP-V1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TrailComponent {
    #[serde(default = "default_trail_width_start")]
    pub width_start: f32,
    #[serde(default = "default_trail_width_end")]
    pub width_end: f32,
    #[serde(default = "default_trail_lifetime")]
    pub lifetime_s: f32,
    #[serde(default = "default_trail_min_dist")]
    pub min_vertex_distance: f32,
    #[serde(default = "default_trail_max_points")]
    pub max_points: u32,
    #[serde(default = "default_trail_color_start")]
    pub color_start: String,
    #[serde(default = "default_trail_color_end")]
    pub color_end: String,
    #[serde(default = "default_true")]
    pub emitting: bool,
}

impl Default for TrailComponent {
    fn default() -> Self {
        Self {
            width_start: default_trail_width_start(),
            width_end: default_trail_width_end(),
            lifetime_s: default_trail_lifetime(),
            min_vertex_distance: default_trail_min_dist(),
            max_points: default_trail_max_points(),
            color_start: default_trail_color_start(),
            color_end: default_trail_color_end(),
            emitting: true,
        }
    }
}

/// Bounding shape for a localized volumetric fog volume (`v2.6.0`, `GAP-V1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FogVolumeShape {
    #[default]
    Box,
    Sphere,
}

/// Localized volumetric fog/mist volume rendered outside `StateDigest` (`v2.6.0`, `GAP-V1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FogVolumeComponent {
    #[serde(default)]
    pub shape: FogVolumeShape,
    #[serde(default = "default_fog_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_fog_radius")]
    pub radius: f32,
    #[serde(default = "default_fog_density")]
    pub density: f32,
    #[serde(default = "default_fog_color")]
    pub color: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emission: Option<String>,
    #[serde(default = "default_fog_falloff")]
    pub falloff: f32,
    #[serde(default)]
    pub height_fade: f32,
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for FogVolumeComponent {
    fn default() -> Self {
        Self {
            shape: FogVolumeShape::Box,
            extents: default_fog_extents(),
            radius: default_fog_radius(),
            density: default_fog_density(),
            color: default_fog_color(),
            emission: None,
            falloff: default_fog_falloff(),
            height_fade: 0.0,
            priority: 0,
            enabled: true,
        }
    }
}

/// Declarative Behavior Tree component attached to an AI entity (`v2.7.0`, `GAP-AI1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BehaviorComponent {
    pub tree: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_bt_tick_interval")]
    pub tick_interval_ticks: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub blackboard_overrides: BTreeMap<String, crate::behavior::BlackboardValue>,
}

impl Default for BehaviorComponent {
    fn default() -> Self {
        Self {
            tree: String::new(),
            enabled: true,
            tick_interval_ticks: 1,
            blackboard_overrides: BTreeMap::new(),
        }
    }
}

/// Bounding shape for a dynamic carving [`NavObstacleComponent`] (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum NavObstacleShape {
    #[default]
    Box,
    Cylinder,
}

/// Runtime-toggleable navigation obstacle that carves out walkability cells (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NavObstacleComponent {
    #[serde(default)]
    pub shape: NavObstacleShape,
    #[serde(default = "default_nav_obs_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_one")]
    pub radius: f32,
    #[serde(default = "default_two")]
    pub height: f32,
    #[serde(default = "default_true")]
    pub carve: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for NavObstacleComponent {
    fn default() -> Self {
        Self {
            shape: NavObstacleShape::Box,
            extents: default_nav_obs_extents(),
            radius: 1.0,
            height: 2.0,
            carve: true,
            enabled: true,
        }
    }
}

/// Traversal kind for an off-mesh [`NavLinkComponent`] (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum NavLinkKind {
    #[default]
    Jump,
    Drop,
    Portal,
}

/// Off-mesh navigation connection bridging separated ledges, gaps, or portals (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NavLinkComponent {
    #[serde(default)]
    pub start: [f32; 3],
    #[serde(default = "default_nav_link_end")]
    pub end: [f32; 3],
    #[serde(default)]
    pub kind: NavLinkKind,
    #[serde(default = "default_true")]
    pub bidirectional: bool,
    #[serde(default = "default_one")]
    pub cost: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for NavLinkComponent {
    fn default() -> Self {
        Self {
            start: [0.0, 0.0, 0.0],
            end: default_nav_link_end(),
            kind: NavLinkKind::Jump,
            bidirectional: true,
            cost: 1.0,
            enabled: true,
        }
    }
}

/// Influence shape for a weighted [`NavCostZoneComponent`] (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum NavCostZoneShape {
    #[default]
    Box,
    Sphere,
}

/// Area cost multiplier steering A* around hazards or rough terrain (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NavCostZoneComponent {
    #[serde(default)]
    pub shape: NavCostZoneShape,
    #[serde(default = "default_cost_zone_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_three")]
    pub radius: f32,
    #[serde(default = "default_cost_multiplier")]
    pub cost_multiplier: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for NavCostZoneComponent {
    fn default() -> Self {
        Self {
            shape: NavCostZoneShape::Box,
            extents: default_cost_zone_extents(),
            radius: 3.0,
            cost_multiplier: default_cost_multiplier(),
            enabled: true,
        }
    }
}

/// Reusable Catmull-Rom or cubic Bezier path spline (`v2.7.0`, `GAP-W1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SplineComponent {
    #[serde(default)]
    pub kind: crate::spline::SplineKind,
    #[serde(default)]
    pub points: Vec<[f32; 3]>,
    #[serde(default)]
    pub closed: bool,
    #[serde(default)]
    pub world_space: bool,
    #[serde(default = "default_spline_samples")]
    pub samples_per_segment: u32,
}

impl Default for SplineComponent {
    fn default() -> Self {
        Self {
            kind: crate::spline::SplineKind::CatmullRom,
            points: vec![[-2.0, 0.0, 0.0], [0.0, 0.0, -2.0], [2.0, 0.0, 0.0]],
            closed: false,
            world_space: false,
            samples_per_segment: default_spline_samples(),
        }
    }
}

/// Scatter distribution shape for [`FoliageScatterComponent`] (`v2.7.0`, `GAP-W1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FoliageAreaShape {
    #[default]
    Box,
    Disc,
    Spline,
    Terrain,
}

/// Deterministic ChaCha8-seeded GPU-instanced foliage scatter volume (`v2.7.0`, `GAP-W1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FoliageScatterComponent {
    pub asset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default)]
    pub area_shape: FoliageAreaShape,
    #[serde(default = "default_foliage_extents")]
    pub extents: [f32; 2],
    #[serde(default = "default_foliage_radius")]
    pub radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spline_entity: Option<String>,
    #[serde(default = "default_foliage_spline_width")]
    pub spline_width: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain_entity: Option<String>,
    #[serde(default = "default_foliage_count")]
    pub count: u32,
    #[serde(default = "default_foliage_min_spacing")]
    pub min_spacing: f32,
    #[serde(default = "default_foliage_slope_range")]
    pub slope_range_deg: [f32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_range: Option<[f32; 2]>,
    #[serde(default = "default_foliage_scale_range")]
    pub scale_range: [f32; 2],
    #[serde(default = "default_true")]
    pub random_yaw: bool,
    #[serde(default)]
    pub cast_shadow: bool,
    #[serde(default = "default_foliage_seed")]
    pub seed: u64,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for FoliageScatterComponent {
    fn default() -> Self {
        Self {
            asset: "builtin:box".to_string(),
            material: None,
            color: Some("#22c55e".to_string()),
            area_shape: FoliageAreaShape::Box,
            extents: default_foliage_extents(),
            radius: default_foliage_radius(),
            spline_entity: None,
            spline_width: default_foliage_spline_width(),
            terrain_entity: None,
            count: default_foliage_count(),
            min_spacing: default_foliage_min_spacing(),
            slope_range_deg: default_foliage_slope_range(),
            height_range: None,
            scale_range: default_foliage_scale_range(),
            random_yaw: true,
            cast_shadow: false,
            seed: default_foliage_seed(),
            enabled: true,
        }
    }
}

/// Declarative localized Dialogue & Quest/Flag Graph component (`v3.0.0`, `GAP-N1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DialogueComponent {
    pub graph: String,
    #[serde(default)]
    pub auto_start: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for DialogueComponent {
    fn default() -> Self {
        Self {
            graph: String::new(),
            auto_start: false,
            enabled: true,
        }
    }
}

/// Camera rig tracking mode for [`VirtualCameraComponent`] (`v3.0.0`, `GAP-C1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum VirtualCameraMode {
    #[default]
    Follow,
    Orbit,
    Rail,
    Dolly,
}

/// Interpolation curve used when blending between virtual cameras (`v3.0.0`, `GAP-C1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum CameraBlendCurve {
    Linear,
    #[default]
    Cubic,
    EaseInOut,
}

/// Priority-ranked virtual camera rig with smooth blending, deadzone, and look-ahead (`v3.0.0`, `GAP-C1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VirtualCameraComponent {
    #[serde(default)]
    pub mode: VirtualCameraMode,
    #[serde(default = "default_vcam_priority")]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default = "default_vcam_offset")]
    pub offset: [f32; 3],
    #[serde(default = "default_vcam_target_offset")]
    pub target_offset: [f32; 3],
    #[serde(default = "default_vcam_distance")]
    pub distance: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ortho_size: Option<f32>,
    #[serde(default)]
    pub deadzone: [f32; 2],
    #[serde(default)]
    pub look_ahead: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rail_spline: Option<String>,
    #[serde(default)]
    pub rail_progress: f32,
    #[serde(default)]
    pub blend_curve: CameraBlendCurve,
    #[serde(default = "default_vcam_blend_duration")]
    pub blend_duration_s: f32,
}

impl Default for VirtualCameraComponent {
    fn default() -> Self {
        Self {
            mode: VirtualCameraMode::Follow,
            priority: default_vcam_priority(),
            enabled: true,
            target: None,
            offset: default_vcam_offset(),
            target_offset: default_vcam_target_offset(),
            distance: default_vcam_distance(),
            fov: None,
            ortho_size: None,
            deadzone: [0.0, 0.0],
            look_ahead: 0.0,
            rail_spline: None,
            rail_progress: 0.0,
            blend_curve: CameraBlendCurve::Cubic,
            blend_duration_s: default_vcam_blend_duration(),
        }
    }
}

/// Skeletal socket attachment pinning an entity to a live glTF bone transform (`v3.0.0`, `GAP-G4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BoneSocketComponent {
    pub target_entity: String,
    pub bone: String,
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default)]
    pub rotation_euler_deg: [f32; 3],
    #[serde(default = "default_scale_one")]
    pub scale: [f32; 3],
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for BoneSocketComponent {
    fn default() -> Self {
        Self {
            target_entity: String::new(),
            bone: "hand_r".to_string(),
            offset: [0.0; 3],
            rotation_euler_deg: [0.0; 3],
            scale: default_scale_one(),
            enabled: true,
        }
    }
}

/// Reverb acoustics preset for spatial [`AudioZoneComponent`] volumes and DSP buses (`v2.5.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ReverbPreset {
    #[default]
    Off,
    Room,
    Hall,
    Cavern,
    Sanctum,
    Cathedral,
}

/// Volume shape for a spatial [`AudioZoneComponent`] (`v2.5.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum AudioZoneShape {
    #[default]
    Sphere,
    Box,
}

/// Spatial audio DSP zone blending reverb, low/high-pass filters, and bus ducking from listener position (`v2.5.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AudioZoneComponent {
    #[serde(default)]
    pub shape: AudioZoneShape,
    #[serde(default = "default_audio_zone_radius")]
    pub radius: f32,
    #[serde(default = "default_probe_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_probe_blend")]
    pub blend_distance: f32,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub reverb_preset: ReverbPreset,
    #[serde(default)]
    pub reverb_wet: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_pass_hz: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_pass_hz: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bus_ducking_db: Option<f32>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for AudioZoneComponent {
    fn default() -> Self {
        Self {
            shape: AudioZoneShape::Sphere,
            radius: 8.0,
            extents: [6.0, 6.0, 6.0],
            blend_distance: 1.5,
            priority: 0,
            reverb_preset: ReverbPreset::Off,
            reverb_wet: 0.0,
            low_pass_hz: None,
            high_pass_hz: None,
            bus_ducking_db: None,
            enabled: true,
        }
    }
}

/// Synchronization mode when an adaptive music stem transitions from silent to active (`v3.4.0`, `GAP-6`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveStemSyncMode {
    #[default]
    Continuous,
    RestartOnActive,
}

fn is_default_stem_sync_mode(m: &AdaptiveStemSyncMode) -> bool {
    *m == AdaptiveStemSyncMode::Continuous
}

/// Single synchronized stem inside an [`AdaptiveMusicComponent`] (`v2.5.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdaptiveMusicStem {
    pub name: String,
    pub asset: String,
    #[serde(default)]
    pub states: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "is_default_stem_sync_mode")]
    pub sync_mode: AdaptiveStemSyncMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_start_s: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_end_s: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_start_sample: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_end_sample: Option<u64>,
}

/// Beat-quantized adaptive music controller crossfading synchronized stems by game state (`v2.5.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdaptiveMusicComponent {
    #[serde(default = "default_music_bus")]
    pub bus: AudioBus,
    #[serde(default = "default_music_bpm")]
    pub bpm: f32,
    #[serde(default = "default_beats_per_bar")]
    pub beats_per_bar: u32,
    #[serde(default = "default_crossfade_beats")]
    pub crossfade_beats: f32,
    #[serde(default = "default_music_state")]
    pub active_state: String,
    #[serde(default = "default_true")]
    pub playing: bool,
    #[serde(default = "default_one")]
    pub volume: f32,
    #[serde(default)]
    pub stems: Vec<AdaptiveMusicStem>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub persistent: bool,
}

impl Default for AdaptiveMusicComponent {
    fn default() -> Self {
        Self {
            bus: AudioBus::Music,
            bpm: 120.0,
            beats_per_bar: 4,
            crossfade_beats: 2.0,
            active_state: "explore".to_string(),
            playing: true,
            volume: 1.0,
            stems: Vec::new(),
            persistent: false,
        }
    }
}

/// Deterministic timeline sequencer player referencing a `*.seq.json` asset (`v2.4.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SequencerComponent {
    pub sequence: String,
    #[serde(default = "default_true")]
    pub playing: bool,
    #[serde(rename = "loop", default)]
    pub looped: bool,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default)]
    pub start_time_s: f32,
}

/// Declarative 2-bone analytical IK chain (with 1-bone fallback when `midJoint` is omitted) (`v2.3.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct IkChainSpec {
    pub name: String,
    pub root_joint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mid_joint: Option<String>,
    pub tip_joint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip_offset: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_vector: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<[f32; 3]>,
    #[serde(default = "default_one")]
    pub weight: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnimatorComponent {
    #[serde(default = "default_idle_clip")]
    pub clip: String,
    #[serde(default = "default_true")]
    pub playing: bool,
    #[serde(rename = "loop", default = "default_true")]
    pub looped: bool,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default = "default_blend_s")]
    pub blend_s: f32,
    #[serde(default = "default_true")]
    pub auto_locomotion: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_speed_threshold: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ik_chains: Vec<IkChainSpec>,
}

/// Oriented projected decal stamped onto scene geometry via depth reconstruction (`v2.3.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DecalComponent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<String>,
    #[serde(default = "default_white_hex")]
    pub color: String,
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f32>,
    #[serde(default = "default_decal_angle_fade")]
    pub normal_angle_fade_deg: f32,
    #[serde(default)]
    pub sort_order: i32,
}

/// Influence volume shape for a localized reflection probe (`v2.3.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ReflectionProbeShape {
    #[default]
    Box,
    Sphere,
}

/// Localized cubemap reflection probe volume blending over global IBL (`v2.3.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReflectionProbeComponent {
    #[serde(default)]
    pub shape: ReflectionProbeShape,
    #[serde(default = "default_probe_extents")]
    pub extents: [f32; 3],
    #[serde(default = "default_probe_radius")]
    pub radius: f32,
    #[serde(default = "default_probe_blend")]
    pub blend_distance: f32,
    #[serde(default = "default_one")]
    pub intensity: f32,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub preset: crate::scene::IblPreset,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<String>,
    #[serde(default = "default_true")]
    pub box_projection: bool,
    #[serde(default)]
    pub rotation_deg: f32,
    #[serde(default = "default_probe_resolution")]
    pub resolution: u32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum NavAgentMode {
    Patrol,
    Chase,
    Flee,
    Wander,
    Idle,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NavAgentComponent {
    pub mode: NavAgentMode,
    #[serde(default = "default_nav_speed")]
    pub speed: f32,
    #[serde(default = "default_nav_radius")]
    pub radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default)]
    pub waypoints: Vec<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggro_range: Option<f32>,
    #[serde(default = "default_stop_distance")]
    pub stop_distance: f32,
    #[serde(default = "default_true")]
    pub loop_patrol: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
pub enum TerrainOp {
    Fbm {
        octaves: u32,
        frequency: f32,
        amplitude: f32,
        lacunarity: f32,
        gain: f32,
    },
    RaiseLower {
        x: f32,
        z: f32,
        radius: f32,
        delta: f32,
        falloff: f32,
    },
    #[serde(rename_all = "camelCase")]
    Flatten {
        x: f32,
        z: f32,
        radius: f32,
        target_height: f32,
        blend: f32,
    },
    Smooth {
        iterations: u32,
        x: f32,
        z: f32,
        radius: f32,
    },
    #[serde(rename_all = "camelCase")]
    PathCarve {
        points: Vec<[f32; 2]>,
        width: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_height: Option<f32>,
        blend: f32,
    },
    Terrace {
        steps: u32,
        blend: f32,
    },
    Clamp {
        min: f32,
        max: f32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TerrainComponent {
    pub width: u32,
    pub depth: u32,
    pub size: [f32; 2],
    #[serde(default = "default_one")]
    pub height_scale: f32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub ops: Vec<TerrainOp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mid_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_color: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub splat_layers: Vec<TerrainSplatLayer>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub triplanar_enabled: bool,
    #[serde(
        default = "default_triplanar_slope_deg",
        skip_serializing_if = "is_default_triplanar_slope_deg"
    )]
    pub triplanar_slope_threshold_deg: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub splat_ops: Vec<TerrainSplatBrushOp>,
}

impl Default for TerrainComponent {
    fn default() -> Self {
        Self {
            width: 17,
            depth: 17,
            size: [16.0, 16.0],
            height_scale: 1.0,
            seed: 0,
            ops: Vec::new(),
            low_color: None,
            mid_color: None,
            high_color: None,
            splat_layers: Vec::new(),
            triplanar_enabled: false,
            triplanar_slope_threshold_deg: default_triplanar_slope_deg(),
            splat_ops: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VfxEmitterComponent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(default = "default_vfx_rate")]
    pub rate: f32,
    #[serde(default)]
    pub burst: u32,
    #[serde(default = "default_vfx_lifetime")]
    pub lifetime_s: [f32; 2],
    #[serde(default = "default_vfx_speed")]
    pub speed: [f32; 2],
    #[serde(default = "default_vfx_size")]
    pub size: [f32; 2],
    #[serde(default = "default_vfx_gravity")]
    pub gravity: f32,
    #[serde(default = "default_vfx_spread_deg")]
    pub spread_deg: f32,
    #[serde(default = "default_vfx_color_start")]
    pub color_start: String,
    #[serde(default = "default_vfx_color_end")]
    pub color_end: String,
    #[serde(default = "default_vfx_max_particles")]
    pub max_particles: u32,
    #[serde(rename = "loop", default = "default_true")]
    pub looped: bool,
    #[serde(default = "default_true")]
    pub playing: bool,
    #[serde(default)]
    pub seed: u64,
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
            Self::Animator(_) => "animator",
            Self::NavAgent(_) => "navAgent",
            Self::Terrain(_) => "terrain",
            Self::Vfx(_) => "vfx",
            Self::Light2d(_) => "light2d",
            Self::Parallax2d(_) => "parallax2d",
            Self::Joint(_) => "joint",
            Self::Decal(_) => "decal",
            Self::ReflectionProbe(_) => "reflectionProbe",
            Self::Sequencer(_) => "sequencer",
            Self::AudioZone(_) => "audioZone",
            Self::AdaptiveMusic(_) => "adaptiveMusic",
            Self::Trail(_) => "trail",
            Self::FogVolume(_) => "fogVolume",
            Self::Behavior(_) => "behavior",
            Self::NavObstacle(_) => "navObstacle",
            Self::NavLink(_) => "navLink",
            Self::NavCostZone(_) => "navCostZone",
            Self::Spline(_) => "spline",
            Self::Foliage(_) => "foliage",
            Self::Dialogue(_) => "dialogue",
            Self::VirtualCamera(_) => "virtualCamera",
            Self::BoneSocket(_) => "boneSocket",
            Self::StreamVolume(_) => "streamVolume",
            Self::SpriteAnimator(_) => "spriteAnimator",
            Self::Stats(_) => "stats",
            Self::Hitbox(_) => "hitbox",
            Self::Hurtbox(_) => "hurtbox",
            Self::Inventory(_) => "inventory",
            Self::ForceVolume(_) => "forceVolume",
            Self::Vehicle(_) => "vehicle",
            Self::Destructible(_) => "destructible",
            Self::GpuParticles(_) => "gpuParticles",
            Self::PostFxVolume(_) => "postFxVolume",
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
            Self::Animator(c) => serde_json::to_value(c),
            Self::NavAgent(c) => serde_json::to_value(c),
            Self::Terrain(c) => serde_json::to_value(c),
            Self::Vfx(c) => serde_json::to_value(c),
            Self::Light2d(c) => serde_json::to_value(c),
            Self::Parallax2d(c) => serde_json::to_value(c),
            Self::Joint(c) => serde_json::to_value(c),
            Self::Decal(c) => serde_json::to_value(c),
            Self::ReflectionProbe(c) => serde_json::to_value(c),
            Self::Sequencer(c) => serde_json::to_value(c),
            Self::AudioZone(c) => serde_json::to_value(c),
            Self::AdaptiveMusic(c) => serde_json::to_value(c),
            Self::Trail(c) => serde_json::to_value(c),
            Self::FogVolume(c) => serde_json::to_value(c),
            Self::Behavior(c) => serde_json::to_value(c),
            Self::NavObstacle(c) => serde_json::to_value(c),
            Self::NavLink(c) => serde_json::to_value(c),
            Self::NavCostZone(c) => serde_json::to_value(c),
            Self::Spline(c) => serde_json::to_value(c),
            Self::Foliage(c) => serde_json::to_value(c),
            Self::Dialogue(c) => serde_json::to_value(c),
            Self::VirtualCamera(c) => serde_json::to_value(c),
            Self::BoneSocket(c) => serde_json::to_value(c),
            Self::StreamVolume(c) => serde_json::to_value(c),
            Self::SpriteAnimator(c) => serde_json::to_value(c),
            Self::Stats(c) => serde_json::to_value(c),
            Self::Hitbox(c) => serde_json::to_value(c),
            Self::Hurtbox(c) => serde_json::to_value(c),
            Self::Inventory(c) => serde_json::to_value(c),
            Self::ForceVolume(c) => serde_json::to_value(c),
            Self::Vehicle(c) => serde_json::to_value(c),
            Self::Destructible(c) => serde_json::to_value(c),
            Self::GpuParticles(c) => serde_json::to_value(c),
            Self::PostFxVolume(c) => serde_json::to_value(c),
        }
        .expect("component serialization cannot fail")
    }
}

fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

fn default_stream_extents() -> [f32; 3] {
    [6.0, 4.0, 6.0]
}

fn default_stream_radius() -> f32 {
    6.0
}

fn default_stream_load_radius() -> f32 {
    8.0
}

fn default_stream_unload_radius() -> f32 {
    14.0
}

fn default_one_u32() -> u32 {
    1
}

fn default_hundred() -> f32 {
    100.0
}

fn default_neutral_team() -> String {
    "neutral".to_string()
}

fn default_hit_reaction_strength() -> f32 {
    0.6
}

fn default_camera_shake_on_hit() -> f32 {
    0.25
}

fn default_combat_box_extents() -> [f32; 3] {
    [0.6, 0.6, 0.6]
}

fn default_hurtbox_extents() -> [f32; 3] {
    [0.5, 0.9, 0.5]
}

fn default_combat_box_radius() -> f32 {
    0.6
}

fn default_hitbox_damage() -> f32 {
    10.0
}

fn default_hitbox_knockback() -> [f32; 3] {
    [0.0, 1.5, -4.0]
}

fn default_iframes_s() -> f32 {
    0.35
}

fn default_inventory_capacity() -> u32 {
    24
}

fn default_force_volume_extents() -> [f32; 3] {
    [3.0, 2.0, 3.0]
}

fn default_force_vector() -> [f32; 3] {
    [0.0, 12.0, 0.0]
}

fn default_fluid_density() -> f32 {
    1.2
}

fn default_force_drag() -> f32 {
    0.25
}

fn default_wheel_rest_length() -> f32 {
    0.6
}

fn default_wheel_radius() -> f32 {
    0.35
}

fn default_suspension_stiffness() -> f32 {
    28.0
}

fn default_suspension_damping() -> f32 {
    4.5
}

fn default_vehicle_max_speed() -> f32 {
    14.0
}

fn default_vehicle_engine_force() -> f32 {
    18.0
}

fn default_vehicle_brake_force() -> f32 {
    20.0
}

fn default_vehicle_max_steer_deg() -> f32 {
    28.0
}

fn default_destructible_hp() -> f32 {
    30.0
}

fn default_shard_count() -> u32 {
    6
}

fn default_shard_impulse() -> f32 {
    5.0
}

fn default_shard_lifetime_s() -> f32 {
    3.0
}

fn default_outline_color() -> String {
    "#38bdf8".to_string()
}

fn default_outline_width_px() -> f32 {
    2.5
}

fn default_gpu_particle_count() -> u32 {
    16384
}

fn default_gpu_particle_bounds() -> [f32; 3] {
    [12.0, 8.0, 12.0]
}

fn default_gpu_particle_velocity() -> [f32; 3] {
    [0.0, 0.8, 0.0]
}

fn default_gpu_particle_gravity() -> f32 {
    -0.25
}

fn default_gpu_particle_turb_strength() -> f32 {
    1.2
}

fn default_gpu_particle_turb_freq() -> f32 {
    0.35
}

fn default_gpu_particle_size_range() -> [f32; 2] {
    [0.06, 0.16]
}

fn default_gpu_particle_lifetime_range() -> [f32; 2] {
    [2.0, 5.0]
}

fn default_gpu_particle_color_start() -> String {
    "#fde047cc".to_string()
}

fn default_gpu_particle_color_end() -> String {
    "#f9731600".to_string()
}

fn default_gpu_particle_soft_fade() -> f32 {
    0.5
}

fn default_gpu_particle_bounce() -> f32 {
    0.35
}

fn default_postfx_extents() -> [f32; 3] {
    [8.0, 5.0, 8.0]
}

fn default_postfx_radius() -> f32 {
    8.0
}

fn default_postfx_blend() -> f32 {
    2.5
}

fn default_splat_color() -> String {
    "#64748b".to_string()
}

fn default_splat_roughness() -> f32 {
    0.82
}

fn default_splat_metallic() -> f32 {
    0.04
}

fn default_splat_uv_scale() -> f32 {
    6.0
}

fn default_splat_falloff() -> f32 {
    1.5
}

fn default_triplanar_slope_deg() -> f32 {
    32.0
}

fn is_default_triplanar_slope_deg(v: &f32) -> bool {
    (*v - 32.0).abs() < 1e-5
}

fn default_collision_layer() -> u32 {
    1
}

fn is_default_collision_layer(v: &u32) -> bool {
    *v == 1
}

fn default_collision_mask() -> u32 {
    u32::MAX
}

fn is_default_collision_mask(v: &u32) -> bool {
    *v == u32::MAX
}

fn default_light2d_radius() -> f32 {
    6.0
}

fn default_parallax_scale() -> [f32; 2] {
    [1.0, 1.0]
}

fn default_white_hex() -> String {
    "#ffffff".to_string()
}

fn default_decal_angle_fade() -> f32 {
    75.0
}

fn default_probe_extents() -> [f32; 3] {
    [6.0, 6.0, 6.0]
}

fn default_probe_radius() -> f32 {
    6.0
}

fn default_probe_blend() -> f32 {
    1.5
}

fn default_audio_zone_radius() -> f32 {
    8.0
}

fn default_trail_width_start() -> f32 {
    0.35
}

fn default_trail_width_end() -> f32 {
    0.02
}

fn default_trail_lifetime() -> f32 {
    0.45
}

fn default_trail_min_dist() -> f32 {
    0.08
}

fn default_trail_max_points() -> u32 {
    48
}

fn default_trail_color_start() -> String {
    "#38bdf8cc".to_string()
}

fn default_trail_color_end() -> String {
    "#38bdf800".to_string()
}

fn default_fog_extents() -> [f32; 3] {
    [6.0, 3.0, 6.0]
}

fn default_fog_radius() -> f32 {
    6.0
}

fn default_fog_density() -> f32 {
    0.18
}

fn default_fog_color() -> String {
    "#94b8d8".to_string()
}

fn default_fog_falloff() -> f32 {
    0.35
}

fn default_bt_tick_interval() -> u32 {
    1
}

fn default_nav_obs_extents() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_two() -> f32 {
    2.0
}

fn default_three() -> f32 {
    3.0
}

fn default_nav_link_end() -> [f32; 3] {
    [2.0, 0.0, 0.0]
}

fn default_cost_zone_extents() -> [f32; 3] {
    [3.0, 2.0, 3.0]
}

fn default_cost_multiplier() -> f32 {
    2.5
}

fn default_spline_samples() -> u32 {
    12
}

fn default_foliage_extents() -> [f32; 2] {
    [8.0, 8.0]
}

fn default_foliage_radius() -> f32 {
    8.0
}

fn default_foliage_spline_width() -> f32 {
    1.5
}

fn default_foliage_count() -> u32 {
    120
}

fn default_foliage_min_spacing() -> f32 {
    0.45
}

fn default_foliage_slope_range() -> [f32; 2] {
    [0.0, 35.0]
}

fn default_foliage_scale_range() -> [f32; 2] {
    [0.8, 1.3]
}

fn default_foliage_seed() -> u64 {
    1
}

fn default_vcam_priority() -> i32 {
    10
}

fn default_vcam_offset() -> [f32; 3] {
    [0.0, 2.5, 6.5]
}

fn default_vcam_target_offset() -> [f32; 3] {
    [0.0, 1.2, 0.0]
}

fn default_vcam_distance() -> f32 {
    7.0
}

fn default_vcam_blend_duration() -> f32 {
    0.45
}

fn default_scale_one() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_music_bus() -> AudioBus {
    AudioBus::Music
}

fn default_music_bpm() -> f32 {
    120.0
}

fn default_beats_per_bar() -> u32 {
    4
}

fn default_crossfade_beats() -> f32 {
    2.0
}

fn default_music_state() -> String {
    "explore".to_string()
}

fn default_probe_resolution() -> u32 {
    64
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

fn default_idle_clip() -> String {
    "idle".to_string()
}

fn default_blend_s() -> f32 {
    0.15
}

fn default_nav_speed() -> f32 {
    3.5
}

fn default_nav_radius() -> f32 {
    0.45
}

fn default_stop_distance() -> f32 {
    0.6
}

fn default_vfx_rate() -> f32 {
    12.0
}

fn default_vfx_lifetime() -> [f32; 2] {
    [0.5, 1.2]
}

fn default_vfx_speed() -> [f32; 2] {
    [0.8, 2.2]
}

fn default_vfx_size() -> [f32; 2] {
    [0.18, 0.04]
}

fn default_vfx_gravity() -> f32 {
    -2.0
}

fn default_vfx_spread_deg() -> f32 {
    35.0
}

fn default_vfx_color_start() -> String {
    "#fde047".to_string()
}

fn default_vfx_color_end() -> String {
    "#f9731600".to_string()
}

fn default_vfx_max_particles() -> u32 {
    128
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_scene_json;

    #[test]
    fn r2_camera_and_controller_fields_backward_compat_and_roundtrip() {
        // Legacy scene JSON without new R2 camera/controller fields must deserialize cleanly
        // and omit the new None fields on serialization.
        let legacy_json = r#"{
            "schemaVersion": 1,
            "meta": { "name": "Legacy R2 Compat", "space": "3d" },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "components": {
                        "camera": {
                            "kind": "third-person",
                            "primary": true,
                            "target": "player",
                            "distance": 6.0
                        }
                    }
                },
                {
                    "id": "player",
                    "name": "Player",
                    "components": {
                        "controller": {
                            "kind": "character3d",
                            "speed": 6.0,
                            "jump": 7.0
                        }
                    }
                }
            ]
        }"#;
        let doc = parse_scene_json(legacy_json).expect("legacy scene parses");
        match doc.entities[0].components.get("camera").unwrap() {
            Component::Camera(c) => {
                assert_eq!(c.kind, CameraKind::ThirdPerson);
                assert_eq!(c.mouse_sensitivity, None);
                assert_eq!(c.min_pitch_deg, None);
                assert_eq!(c.max_pitch_deg, None);
                assert_eq!(c.orbit_yaw_deg, None);
                assert_eq!(c.orbit_pitch_deg, None);
                assert_eq!(c.lock_cursor, None);
            }
            other => panic!("unexpected component: {other:?}"),
        }
        match doc.entities[1].components.get("controller").unwrap() {
            Component::Controller(ctrl) => {
                assert_eq!(ctrl.kind, ControllerKind::Character3d);
                assert_eq!(ctrl.turn_speed_deg, None);
                assert_eq!(ctrl.face_movement, None);
                assert_eq!(ctrl.movement_space, None);
            }
            other => panic!("unexpected component: {other:?}"),
        }

        let legacy_out = doc.to_canonical_json().expect("serialize legacy");
        for absent in [
            "mouseSensitivity",
            "minPitchDeg",
            "maxPitchDeg",
            "orbitYawDeg",
            "orbitPitchDeg",
            "lockCursor",
            "turnSpeedDeg",
            "faceMovement",
            "movementSpace",
        ] {
            assert!(
                !legacy_out.contains(absent),
                "unexpected key {absent} in legacy serialized output"
            );
        }

        // Modern scene JSON with all new R2 fields roundtrips cleanly.
        let modern_json = r#"{
            "schemaVersion": 1,
            "meta": { "name": "Modern R2", "space": "3d" },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "components": {
                        "camera": {
                            "kind": "third-person",
                            "primary": true,
                            "target": "player",
                            "distance": 5.5,
                            "mouseSensitivity": 0.2,
                            "minPitchDeg": -45.0,
                            "maxPitchDeg": 70.0,
                            "orbitYawDeg": 15.0,
                            "orbitPitchDeg": 22.0,
                            "lockCursor": true
                        }
                    }
                },
                {
                    "id": "player",
                    "name": "Player",
                    "components": {
                        "controller": {
                            "kind": "character3d",
                            "speed": 6.5,
                            "jump": 7.5,
                            "turnSpeedDeg": 540.0,
                            "faceMovement": true,
                            "movementSpace": "camera_relative"
                        }
                    }
                }
            ]
        }"#;
        let modern_doc = parse_scene_json(modern_json).expect("modern scene parses");
        match modern_doc.entities[0].components.get("camera").unwrap() {
            Component::Camera(c) => {
                assert_eq!(c.mouse_sensitivity, Some(0.2));
                assert_eq!(c.min_pitch_deg, Some(-45.0));
                assert_eq!(c.max_pitch_deg, Some(70.0));
                assert_eq!(c.orbit_yaw_deg, Some(15.0));
                assert_eq!(c.orbit_pitch_deg, Some(22.0));
                assert_eq!(c.lock_cursor, Some(true));
            }
            other => panic!("unexpected component: {other:?}"),
        }
        match modern_doc.entities[1].components.get("controller").unwrap() {
            Component::Controller(ctrl) => {
                assert_eq!(ctrl.turn_speed_deg, Some(540.0));
                assert_eq!(ctrl.face_movement, Some(true));
                assert_eq!(ctrl.movement_space, Some(MovementSpace::CameraRelative));
            }
            other => panic!("unexpected component: {other:?}"),
        }
        let rt = parse_scene_json(&modern_doc.to_canonical_json().unwrap()).unwrap();
        assert_eq!(rt, modern_doc);

        // MovementSpace snake_case variants roundtrip.
        for (variant, expected) in [
            (MovementSpace::Auto, "\"auto\""),
            (MovementSpace::CameraRelative, "\"camera_relative\""),
            (MovementSpace::World, "\"world\""),
        ] {
            assert_eq!(serde_json::to_string(&variant).unwrap(), expected);
            assert_eq!(
                serde_json::from_str::<MovementSpace>(expected).unwrap(),
                variant
            );
        }

        // Unknown / snake_case component field rejection remains enforced.
        let bad_cam = r#"{
            "schemaVersion": 1,
            "meta": { "name": "BadCam", "space": "3d" },
            "entities": [{ "id": "c", "name": "C", "components": { "camera": { "kind": "fixed", "mouse_sensitivity": 0.2 } } }]
        }"#;
        assert!(parse_scene_json(bad_cam).is_err());

        let bad_ctrl = r#"{
            "schemaVersion": 1,
            "meta": { "name": "BadCtrl", "space": "3d" },
            "entities": [{ "id": "p", "name": "P", "components": { "controller": { "kind": "character3d", "speed": 5.0, "face_movement": true } } }]
        }"#;
        assert!(parse_scene_json(bad_ctrl).is_err());

        // Default implementations work cleanly.
        let def_cam = CameraComponent::default();
        assert_eq!(def_cam.kind, CameraKind::Fixed);
        assert_eq!(def_cam.mouse_sensitivity, None);
        let def_ctrl = ControllerComponent::default();
        assert_eq!(def_ctrl.kind, ControllerKind::Character3d);
        assert_eq!(def_ctrl.movement_space, None);
    }
}
