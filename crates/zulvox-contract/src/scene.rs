use std::collections::BTreeMap;
use std::fmt;

use schemars::JsonSchema;
use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::components::Component;
use crate::manifest::{InputMapConfig, ProjectManifest};
use crate::ui::UiDocument;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SceneSpace {
    #[serde(rename = "3d")]
    ThreeD,
    #[serde(rename = "2d")]
    TwoD,
}

impl SceneSpace {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThreeD => "3d",
            Self::TwoD => "2d",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum AssetKind {
    Mesh,
    Texture,
    Audio,
    Font,
    Material,
    Terrain,
    Prefab,
    Vfx,
    Shader,
    Tileset,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AssetDecl {
    pub kind: AssetKind,
    pub path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Bounds3 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FogConfig {
    pub color: String,
    pub density: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EnvironmentConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_intensity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog: Option<FogConfig>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SceneBudgets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_entities: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_dynamic_bodies: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_triangles: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SceneMeta {
    pub name: String,
    pub space: SceneSpace,
    /// Optional per-scene simulation tick rate override (`1..=240` Hz).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Bounds3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravity: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<EnvironmentConfig>,
    #[serde(default)]
    pub strings: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<InputMapConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budgets: Option<SceneBudgets>,
}

/// Entity transform in right-handed metres (`+X` right, `+Y` up, `-Z` forward).
/// Rotation is a unit quaternion `[x, y, z, w]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TransformDoc {
    #[serde(default)]
    pub position: [f32; 3],
    #[serde(default = "identity_quat")]
    pub rotation: [f32; 4],
    #[serde(default = "unit_scale")]
    pub scale: [f32; 3],
}

impl Default for TransformDoc {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: identity_quat(),
            scale: unit_scale(),
        }
    }
}

fn identity_quat() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

fn unit_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Map of component kind name -> strongly typed `Component`.
/// Serializes cleanly as `{ "camera": { ... }, "transform": ... }` without double-wrapping.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ComponentMap(pub BTreeMap<String, Component>);

impl ComponentMap {
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    pub fn insert(&mut self, comp: Component) -> Option<Component> {
        let key = comp.kind_name().to_string();
        self.0.insert(key, comp)
    }

    pub fn get(&self, key: &str) -> Option<&Component> {
        self.0.get(key)
    }

    pub fn remove(&mut self, key: &str) -> Option<Component> {
        self.0.remove(key)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &Component)> {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for ComponentMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, &v.inner_value())?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for ComponentMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ComponentMapVisitor;

        impl<'de> Visitor<'de> for ComponentMapVisitor {
            type Value = ComponentMap;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of component names to typed component objects")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut access: M) -> Result<Self::Value, M::Error> {
                let mut out = BTreeMap::new();
                while let Some((key, val)) = access.next_entry::<String, serde_json::Value>()? {
                    let comp = Component::from_key_value(&key, val)
                        .map_err(|e| serde::de::Error::custom(format!("component '{key}': {e}")))?;
                    out.insert(key, comp);
                }
                Ok(ComponentMap(out))
            }
        }

        deserializer.deserialize_map(ComponentMapVisitor)
    }
}

impl JsonSchema for ComponentMap {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("ComponentMap")
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        BTreeMap::<String, Component>::json_schema(generator)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EntityDoc {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefab: Option<String>,
    #[serde(default)]
    pub transform: TransformDoc,
    #[serde(default)]
    pub components: ComponentMap,
}

impl EntityDoc {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            parent: None,
            tags: Vec::new(),
            layer: None,
            prefab: None,
            transform: TransformDoc::default(),
            components: ComponentMap::new(),
        }
    }

    pub fn with_position(mut self, position: [f32; 3]) -> Self {
        self.transform.position = position;
        self
    }

    pub fn with_component(mut self, component: Component) -> Self {
        self.components.insert(component);
        self
    }

    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }
}

/// Canonical `*.scene.json` document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SceneDocument {
    pub schema_version: u32,
    pub meta: SceneMeta,
    #[serde(default)]
    pub assets: BTreeMap<String, AssetDecl>,
    #[serde(default)]
    pub entities: Vec<EntityDoc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui: Option<UiDocument>,
}

impl SceneDocument {
    pub fn entity(&self, id: &str) -> Option<&EntityDoc> {
        self.entities.iter().find(|e| e.id == id)
    }

    pub fn entity_mut(&mut self, id: &str) -> Option<&mut EntityDoc> {
        self.entities.iter_mut().find(|e| e.id == id)
    }

    /// Returns the effective simulation tick rate (scene override -> manifest -> default 60 Hz).
    pub fn effective_tick_rate(&self, manifest: Option<&ProjectManifest>) -> u32 {
        self.meta
            .tick_rate
            .or_else(|| manifest.map(|m| m.physics.tick_rate))
            .unwrap_or(crate::manifest::DEFAULT_TICK_RATE)
    }

    /// Returns the effective gravity vector (scene override -> manifest -> space default).
    pub fn effective_gravity(&self, manifest: Option<&ProjectManifest>) -> [f32; 3] {
        self.meta
            .gravity
            .or_else(|| manifest.map(|m| m.physics.gravity))
            .unwrap_or(match self.meta.space {
                SceneSpace::ThreeD => [0.0, -9.81, 0.0],
                SceneSpace::TwoD => [0.0, -18.0, 0.0],
            })
    }

    /// Canonical pretty JSON serialization with deterministic key ordering.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Parses a `ProjectManifest` strictly (rejects unknown fields and invalid types).
pub fn parse_manifest_json(input: &str) -> Result<ProjectManifest, serde_json::Error> {
    serde_json::from_str(input)
}

/// Parses a `SceneDocument` strictly (rejects unknown fields, unknown components, and invalid types).
pub fn parse_scene_json(input: &str) -> Result<SceneDocument, serde_json::Error> {
    serde_json::from_str(input)
}
