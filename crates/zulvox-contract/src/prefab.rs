//! Canonical reusable prefab documents (`*.prefab.json`) and deterministic instantiation.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::canonical_zero_f32;
use crate::components::Component;
use crate::scene::{AssetDecl, EntityDoc};

/// Reusable multi-entity subtree persisted as `*.prefab.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PrefabDocument {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub assets: BTreeMap<String, AssetDecl>,
    #[serde(default)]
    pub entities: Vec<EntityDoc>,
}

/// Output of instantiating a [`PrefabDocument`] into scene-ready assets and entities.
#[derive(Debug, Clone, PartialEq)]
pub struct InstantiatedPrefab {
    pub assets: BTreeMap<String, AssetDecl>,
    pub entities: Vec<EntityDoc>,
}

/// Parses a `PrefabDocument` strictly (rejects unknown fields and invalid types).
pub fn parse_prefab_json(raw: &str) -> Result<PrefabDocument, serde_json::Error> {
    serde_json::from_str(raw)
}

/// Instantiates a prefab at the requested world transform with ID prefixing, parent/target
/// remapping, provenance tagging (`entity.prefab`), and optional component/property overrides.
///
/// Override keys support:
/// - `"name"` / `"color"` shorthand on the root entity
/// - `"componentKey"` on the root entity (JSON objects merge into existing component fields)
/// - `"localId.name"` / `"localId.color"` / `"localId.componentKey"` for any prefab entity
pub fn instantiate_prefab(
    prefab: &PrefabDocument,
    instance_prefix: &str,
    position: [f32; 3],
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
    overrides: Option<&BTreeMap<String, serde_json::Value>>,
    prefab_rel_path: Option<&str>,
) -> InstantiatedPrefab {
    if prefab.entities.is_empty() {
        return InstantiatedPrefab {
            assets: prefab.assets.clone(),
            entities: Vec::new(),
        };
    }

    let inst_rot = quat_normalize(rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]));
    let inst_scale = scale.unwrap_or([1.0, 1.0, 1.0]);
    let root_pivot = prefab.entities[0].transform.position;

    let mut id_map: BTreeMap<String, String> = BTreeMap::new();
    let mut orig_ids: Vec<String> = Vec::with_capacity(prefab.entities.len());
    for (idx, ent) in prefab.entities.iter().enumerate() {
        let new_id = if idx == 0 {
            instance_prefix.to_string()
        } else {
            format!("{instance_prefix}__{}", ent.id)
        };
        orig_ids.push(ent.id.clone());
        id_map.insert(ent.id.clone(), new_id);
    }

    let mut entities: Vec<EntityDoc> = Vec::with_capacity(prefab.entities.len());
    for (idx, src) in prefab.entities.iter().enumerate() {
        let mut ent = src.clone();
        ent.id = id_map
            .get(&src.id)
            .cloned()
            .unwrap_or_else(|| src.id.clone());
        ent.prefab = prefab_rel_path.map(ToOwned::to_owned);

        if idx == 0 {
            ent.transform.position = clean_vec3(position);
        } else {
            ent.parent = src
                .parent
                .as_ref()
                .map(|p| id_map.get(p).cloned().unwrap_or_else(|| p.clone()));
            let rel = [
                src.transform.position[0] - root_pivot[0],
                src.transform.position[1] - root_pivot[1],
                src.transform.position[2] - root_pivot[2],
            ];
            let scaled = [
                rel[0] * inst_scale[0],
                rel[1] * inst_scale[1],
                rel[2] * inst_scale[2],
            ];
            let rotated = quat_rotate_vec3(inst_rot, scaled);
            ent.transform.position = clean_vec3([
                position[0] + rotated[0],
                position[1] + rotated[1],
                position[2] + rotated[2],
            ]);
        }

        ent.transform.rotation =
            clean_quat(quat_normalize(quat_mul(inst_rot, src.transform.rotation)));
        ent.transform.scale = clean_vec3([
            src.transform.scale[0] * inst_scale[0],
            src.transform.scale[1] * inst_scale[1],
            src.transform.scale[2] * inst_scale[2],
        ]);

        if let Some(Component::Camera(cam)) = ent.components.0.get_mut("camera")
            && let Some(ref target) = cam.target
            && let Some(mapped) = id_map.get(target)
        {
            cam.target = Some(mapped.clone());
        }
        if let Some(Component::NavAgent(nav)) = ent.components.0.get_mut("navAgent")
            && let Some(ref target) = nav.target
            && let Some(mapped) = id_map.get(target)
        {
            nav.target = Some(mapped.clone());
        }
        if let Some(Component::Joint(joint)) = ent.components.0.get_mut("joint")
            && let Some(mapped) = id_map.get(&joint.target_entity)
        {
            joint.target_entity = mapped.clone();
        }

        entities.push(ent);
    }

    if let Some(map) = overrides {
        for (raw_key, val) in map {
            let (target_idx, field_key) = if let Some((local_id, rest)) = raw_key.split_once('.') {
                match orig_ids.iter().position(|id| id == local_id) {
                    Some(idx) => (idx, rest),
                    None => continue,
                }
            } else {
                (0, raw_key.as_str())
            };
            apply_override(&mut entities[target_idx], field_key, val);
        }
    }

    InstantiatedPrefab {
        assets: prefab.assets.clone(),
        entities,
    }
}

fn apply_override(ent: &mut EntityDoc, key: &str, val: &serde_json::Value) {
    match key {
        "name" => {
            if let Some(s) = val.as_str() {
                ent.name = s.to_string();
            }
        }
        "color" => {
            if let Some(s) = val.as_str() {
                if let Some(Component::Mesh(m)) = ent.components.0.get_mut("mesh") {
                    m.color = Some(s.to_string());
                } else if let Some(Component::Sprite(sp)) = ent.components.0.get_mut("sprite") {
                    sp.color = Some(s.to_string());
                } else if let Some(Component::Light(l)) = ent.components.0.get_mut("light") {
                    l.color = s.to_string();
                }
            }
        }
        comp_key => {
            if let Some(existing) = ent.components.0.get(comp_key) {
                let mut merged = existing.inner_value();
                if let (Some(base_obj), Some(patch_obj)) = (merged.as_object_mut(), val.as_object())
                {
                    for (k, v) in patch_obj {
                        base_obj.insert(k.clone(), v.clone());
                    }
                    if let Ok(updated) = Component::from_key_value(comp_key, merged) {
                        ent.components.0.insert(comp_key.to_string(), updated);
                    }
                } else if let Ok(updated) = Component::from_key_value(comp_key, val.clone()) {
                    ent.components.0.insert(comp_key.to_string(), updated);
                }
            } else if let Ok(inserted) = Component::from_key_value(comp_key, val.clone()) {
                ent.components.0.insert(comp_key.to_string(), inserted);
            }
        }
    }
}

#[inline]
fn clean_vec3(v: [f32; 3]) -> [f32; 3] {
    [
        canonical_zero_f32(v[0]),
        canonical_zero_f32(v[1]),
        canonical_zero_f32(v[2]),
    ]
}

#[inline]
fn clean_quat(q: [f32; 4]) -> [f32; 4] {
    [
        canonical_zero_f32(q[0]),
        canonical_zero_f32(q[1]),
        canonical_zero_f32(q[2]),
        canonical_zero_f32(q[3]),
    ]
}

#[inline]
fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
fn quat_rotate_vec3(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    ]
}
