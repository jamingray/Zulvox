//! UI critic bridge wrapping `zulvox_ui::audit_ui_layout` into canonical [`ValidationReport`]s.

use std::collections::BTreeMap;

use zulvox_contract::{SceneDocument, UiDocument};
use zulvox_ui::{DEFAULT_VIEWPORTS, audit_ui_layout};

use crate::{Finding, ValidationReport};

/// Validates a standalone [`UiDocument`] across `viewports` and returns a [`ValidationReport`].
pub fn validate_ui(
    doc: &UiDocument,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    viewports: &[(f32, f32)],
) -> ValidationReport {
    let findings = audit_ui_layout(doc, strings, bindings, viewports)
        .into_iter()
        .map(|f| Finding {
            code: f.code,
            severity: f.severity,
            message: f.message,
            entity_id: f.node_id,
            path: Some(format!("/ui/{}", f.viewport)),
            remediation: f.remediation,
        })
        .collect();
    ValidationReport::from_findings(findings)
}

/// Validates `scene.ui` (if present) using `scene.meta.strings` and `viewports` (defaulting to [`DEFAULT_VIEWPORTS`]).
pub fn validate_scene_ui(
    scene: &SceneDocument,
    bindings: &BTreeMap<String, String>,
    viewports: Option<&[(f32, f32)]>,
) -> ValidationReport {
    let Some(ref ui) = scene.ui else {
        return ValidationReport::from_findings(Vec::new());
    };
    validate_ui(
        ui,
        &scene.meta.strings,
        bindings,
        viewports.unwrap_or(DEFAULT_VIEWPORTS),
    )
}
