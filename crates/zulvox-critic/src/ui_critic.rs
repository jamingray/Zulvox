//! UI critic bridge wrapping `zulvox_ui::audit_ui_layout` into canonical [`ValidationReport`]s.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use zulvox_contract::{
    Component, ProjectManifest, RuleSeverity, SceneDocument, UiDocument, UiNode, find_rule,
    is_builtin_ui_action,
};
use zulvox_ui::{
    DEFAULT_VIEWPORTS, UiLayoutOptions, audit_ui_layout, audit_ui_layout_with_options,
};

use crate::{Finding, ValidationReport};

/// Resolves UI validation viewports and sample `{binding}` values from `manifest`.
///
/// When `manifest.ui.validationViewports` is omitted or empty, uses `DEFAULT_VIEWPORTS` plus
/// `manifest.window.{width,height}` (when distinct and `>= 64`).
pub fn resolve_ui_validation_config(
    manifest: Option<&ProjectManifest>,
) -> (Vec<(f32, f32)>, BTreeMap<String, String>) {
    let mut viewports: Vec<(f32, f32)> = Vec::new();
    let mut sample_bindings = BTreeMap::new();
    if let Some(m) = manifest {
        if let Some(ref ui_cfg) = m.ui {
            sample_bindings = ui_cfg.sample_bindings.clone();
            if let Some(ref explicit) = ui_cfg.validation_viewports
                && !explicit.is_empty()
            {
                for &[w, h] in explicit {
                    if w >= 64 && h >= 64 {
                        let vp = (w as f32, h as f32);
                        if !viewports
                            .iter()
                            .any(|&(vw, vh)| (vw - vp.0).abs() < 0.5 && (vh - vp.1).abs() < 0.5)
                        {
                            viewports.push(vp);
                        }
                    }
                }
            }
        }
        if viewports.is_empty() {
            viewports = DEFAULT_VIEWPORTS.to_vec();
            let win_vp = (m.window.width as f32, m.window.height as f32);
            if m.window.width >= 64
                && m.window.height >= 64
                && !viewports
                    .iter()
                    .any(|&(vw, vh)| (vw - win_vp.0).abs() < 0.5 && (vh - win_vp.1).abs() < 0.5)
            {
                viewports.push(win_vp);
            }
        }
    } else {
        viewports = DEFAULT_VIEWPORTS.to_vec();
    }
    (viewports, sample_bindings)
}

fn collect_visible_actions(node: &UiNode, parent_visible: bool, out: &mut Vec<(String, String)>) {
    let eff_visible =
        parent_visible && node.visible && node.style.display.as_deref() != Some("none");
    if !eff_visible {
        return;
    }
    if let Some(ref act) = node.action
        && !act.is_empty()
    {
        out.push((node.id.clone(), act.clone()));
    }
    for child in &node.children {
        collect_visible_actions(child, eff_visible, out);
    }
}

fn check_unhandled_ui_actions(
    scene: &SceneDocument,
    ui: &UiDocument,
    project_root: &Path,
    out: &mut Vec<Finding>,
) {
    let mut actions = Vec::new();
    collect_visible_actions(&ui.root, true, &mut actions);
    let custom_actions: Vec<(String, String)> = actions
        .into_iter()
        .filter(|(_, act)| !is_builtin_ui_action(act))
        .collect();
    if custom_actions.is_empty() {
        return;
    }

    let mut script_paths = BTreeSet::new();
    for ent in &scene.entities {
        if let Some(Component::Script(sc)) = ent.components.get("script") {
            let rel = sc.module.replace('\\', "/");
            let clean = rel.strip_prefix("./").unwrap_or(&rel);
            script_paths.insert(clean.to_string());
        }
    }

    let mut combined_src = String::new();
    for rel in script_paths {
        let full = project_root.join(&rel);
        if let Ok(src) = fs::read_to_string(full) {
            combined_src.push_str(&src);
            combined_src.push('\n');
        }
    }

    let handles_generic_ui_click =
        combined_src.contains("\"ui-click\"") || combined_src.contains("'ui-click'");
    if handles_generic_ui_click {
        return;
    }

    let rule = find_rule("ui-unhandled-action");
    let severity = rule.map(|r| r.severity).unwrap_or(RuleSeverity::Warning);
    let remediation = rule.map(|r| r.remediation).unwrap_or("").to_string();

    for (node_id, act) in custom_actions {
        if !combined_src.contains(&act) {
            out.push(Finding {
                code: "ui-unhandled-action".to_string(),
                severity,
                message: format!(
                    "ui-unhandled-action: node '{node_id}' uses custom action '{act}', which is neither a built-in UI action nor referenced (or handled via \"ui-click\") in scene scripts"
                ),
                entity_id: Some(node_id),
                path: Some("/ui/actions".to_string()),
                remediation: remediation.clone(),
            });
        }
    }
}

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

/// Validates `scene.ui` using project-configured `validationViewports` and `sampleBindings`,
/// plus emits `ui-unhandled-action` warnings for custom actions unreferenced by scene scripts.
pub fn validate_scene_ui_with_project(
    scene: &SceneDocument,
    manifest: Option<&ProjectManifest>,
    project_root: Option<&Path>,
    extra_bindings: &BTreeMap<String, String>,
    explicit_viewports: Option<&[(f32, f32)]>,
) -> ValidationReport {
    let Some(ref ui) = scene.ui else {
        return ValidationReport::from_findings(Vec::new());
    };
    let (default_vps, mut merged_bindings) = resolve_ui_validation_config(manifest);
    for (k, v) in extra_bindings {
        merged_bindings.insert(k.clone(), v.clone());
    }
    let vps = explicit_viewports.unwrap_or(&default_vps);
    let default_font_asset = manifest
        .and_then(|m| m.ui.as_ref())
        .and_then(|u| u.default_font_asset.as_deref());
    let layout_opts = UiLayoutOptions {
        default_font_asset,
        font_metrics: None,
    };
    let mut findings: Vec<Finding> =
        audit_ui_layout_with_options(ui, &scene.meta.strings, &merged_bindings, vps, &layout_opts)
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
    if let Some(root) = project_root {
        check_unhandled_ui_actions(scene, ui, root, &mut findings);
    }
    ValidationReport::from_findings(findings)
}
