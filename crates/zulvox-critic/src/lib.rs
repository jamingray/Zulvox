//! Zulvox critic: deterministic static validation rules (M0+).
//!
//! Dynamic playtesting (`critic.play`) and UI Critic (`critic.check_ui`) land in M4.

pub mod shader_critic;
pub mod static_rules;
pub mod ui_critic;

use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use zulvox_contract::{ProjectManifest, RuleSeverity};

pub use shader_critic::{ShaderCheckReport, validate_wgsl_source};
pub use static_rules::{validate_graphics_settings, validate_prefab, validate_scene};
pub use ui_critic::{
    resolve_ui_validation_config, validate_scene_ui, validate_scene_ui_with_project, validate_ui,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct Finding {
    pub code: String,
    pub severity: RuleSeverity,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub remediation: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ValidationReport {
    pub ok: bool,
    pub errors: usize,
    pub warnings: usize,
    pub infos: usize,
    pub findings: Vec<Finding>,
}

impl ValidationReport {
    pub fn from_findings(findings: Vec<Finding>) -> Self {
        let mut errors = 0;
        let mut warnings = 0;
        let mut infos = 0;
        for f in &findings {
            match f.severity {
                RuleSeverity::Error => errors += 1,
                RuleSeverity::Warning => warnings += 1,
                RuleSeverity::Info => infos += 1,
            }
        }
        Self {
            ok: errors == 0,
            errors,
            warnings,
            infos,
            findings,
        }
    }

    pub fn has_code(&self, code: &str) -> bool {
        self.findings.iter().any(|f| f.code == code)
    }
}

/// Validates a raw JSON scene string, turning parse failures into a `schema-shape` finding.
pub fn validate_scene_json(
    raw: &str,
    project_root: Option<&Path>,
    manifest: Option<&ProjectManifest>,
) -> ValidationReport {
    match zulvox_contract::parse_scene_json(raw) {
        Ok(doc) => validate_scene(&doc, project_root, manifest),
        Err(err) => ValidationReport::from_findings(vec![Finding {
            code: "schema-shape".to_string(),
            severity: RuleSeverity::Error,
            message: format!("schema-shape: {err}"),
            entity_id: None,
            path: None,
            remediation: zulvox_contract::find_rule("schema-shape")
                .map(|r| r.remediation.to_string())
                .unwrap_or_default(),
        }]),
    }
}
