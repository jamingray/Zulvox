//! Reusable PBR material asset document (`*.mat.json`, `v2.6.0`, `GAP-M1`).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::components::AlphaMode;

fn default_schema_version() -> u32 {
    crate::SCHEMA_VERSION
}

/// Reusable PBR material template stored as `assets/**/*.mat.json` (`"kind": "material"`).
///
/// Inline fields on [`crate::MeshComponent`] override the corresponding fields from the
/// referenced material asset (and `shaderParams` merges template keys with inline overrides).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaterialDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default, alias = "color", skip_serializing_if = "Option::is_none")]
    pub base_color: Option<String>,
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
    pub shader: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shader_params: BTreeMap<String, [f32; 4]>,
}

impl Default for MaterialDocument {
    fn default() -> Self {
        Self {
            schema_version: crate::SCHEMA_VERSION,
            id: "material".to_string(),
            name: "Material".to_string(),
            base_color: Some("#ffffff".to_string()),
            metallic: Some(0.0),
            roughness: Some(0.5),
            normal_scale: None,
            emissive: None,
            emissive_strength: None,
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            shader: None,
            shader_params: BTreeMap::new(),
        }
    }
}

/// Parses a canonical `*.mat.json` material asset document.
pub fn parse_material_json(input: &str) -> Result<MaterialDocument, serde_json::Error> {
    serde_json::from_str(input)
}
