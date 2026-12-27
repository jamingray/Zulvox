//! Deterministic keyboard & gamepad focus navigation graph for any `UiDocument` (`v2.4.0`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use zulvox_contract::{SettingsDocument, UiNodeKind};

use crate::layout::{ComputedUiNode, UiLayoutResult};

/// Key under [`SettingsDocument::custom`] storing [`AccessibilitySettings`] without breaking
/// the `v3.4.0` contract freeze.
pub const SETTINGS_ACCESSIBILITY_KEY: &str = "accessibility";

fn default_focus_ring_visible() -> bool {
    true
}

/// Persistent UI accessibility preferences stored under `SettingsDocument.custom["accessibility"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AccessibilitySettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_scale_override: Option<f32>,
    #[serde(default)]
    pub high_contrast: bool,
    #[serde(default)]
    pub reduced_motion: bool,
    #[serde(default = "default_focus_ring_visible")]
    pub focus_ring_visible: bool,
}

impl Default for AccessibilitySettings {
    fn default() -> Self {
        Self {
            ui_scale_override: None,
            high_contrast: false,
            reduced_motion: false,
            focus_ring_visible: true,
        }
    }
}

impl AccessibilitySettings {
    /// Clamps `ui_scale_override` to `[0.5, 4.0]` when finite and positive, or clears invalid values.
    pub fn normalized(mut self) -> Self {
        self.ui_scale_override = self
            .ui_scale_override
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(|s| s.clamp(0.5, 4.0));
        self
    }

    /// Reads [`AccessibilitySettings`] from `doc.custom["accessibility"]`, falling back to
    /// `doc.ui_scale` if `ui_scale_override` is unset.
    pub fn from_settings_doc(doc: &SettingsDocument) -> Self {
        let mut parsed = doc
            .custom
            .get(SETTINGS_ACCESSIBILITY_KEY)
            .map(|v| {
                let ui_scale_override = v
                    .get("uiScaleOverride")
                    .and_then(|s| s.as_f64())
                    .map(|f| f as f32);
                let high_contrast = v
                    .get("highContrast")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                let reduced_motion = v
                    .get("reducedMotion")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                let focus_ring_visible = v
                    .get("focusRingVisible")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(true);
                Self {
                    ui_scale_override,
                    high_contrast,
                    reduced_motion,
                    focus_ring_visible,
                }
            })
            .unwrap_or_default()
            .normalized();
        if parsed.ui_scale_override.is_none()
            && let Some(s) = doc.ui_scale
            && s.is_finite()
            && s > 0.0
        {
            parsed.ui_scale_override = Some(s.clamp(0.5, 4.0));
        }
        parsed
    }

    /// Writes normalized [`AccessibilitySettings`] into `doc.custom["accessibility"]`.
    pub fn apply_to_settings_doc(&self, doc: &mut SettingsDocument) {
        let norm = self.clone().normalized();
        let scale_json = match norm.ui_scale_override {
            Some(s) => format!("{s}"),
            None => "null".to_string(),
        };
        let json = format!(
            "{{\"uiScaleOverride\":{scale_json},\"highContrast\":{},\"reducedMotion\":{},\"focusRingVisible\":{}}}",
            norm.high_contrast, norm.reduced_motion, norm.focus_ring_visible
        );
        if let Ok(val) = crate::text::parse_json_via_serde(&json) {
            doc.custom
                .insert(SETTINGS_ACCESSIBILITY_KEY.to_string(), val);
        }
        if let Some(scale) = norm.ui_scale_override {
            doc.ui_scale = Some(scale);
        }
    }
}

/// Cardinal or tab-order UI focus navigation direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UiFocusNavDir {
    Up,
    Down,
    Left,
    Right,
    Next,
    Prev,
}

/// Active focus state held by a window or runtime UI controller.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiFocusState {
    pub focused_id: Option<String>,
    pub active_text_input_id: Option<String>,
    pub open_dropdown_id: Option<String>,
}

/// Returns `true` when `node` participates in keyboard/gamepad focus navigation by default.
pub fn is_node_focusable(node: &ComputedUiNode) -> bool {
    if !node.visible {
        return false;
    }
    if let Some(explicit) = node.focusable {
        return explicit;
    }
    matches!(
        node.kind,
        UiNodeKind::Button
            | UiNodeKind::Slider
            | UiNodeKind::Toggle
            | UiNodeKind::Dropdown
            | UiNodeKind::TextInput
    ) || node.action.is_some()
}

/// Collects all visible focusable nodes from `layout` in deterministic document order.
pub fn focusable_nodes(layout: &UiLayoutResult) -> Vec<&ComputedUiNode> {
    layout
        .nodes
        .iter()
        .filter(|n| is_node_focusable(n))
        .collect()
}

fn center(n: &ComputedUiNode) -> (f32, f32) {
    (n.x + n.width * 0.5, n.y + n.height * 0.5)
}

/// Moves focus from `current_id` in direction `dir`, honoring explicit `focusNeighbors` first,
/// then geometric directional scoring (for `Up`/`Down`/`Left`/`Right`) or document-order wrap (`Next`/`Prev`).
pub fn move_focus(
    layout: &UiLayoutResult,
    current_id: Option<&str>,
    dir: UiFocusNavDir,
) -> Option<String> {
    let focusables = focusable_nodes(layout);
    if focusables.is_empty() {
        return None;
    }
    let valid_ids: BTreeSet<&str> = focusables.iter().map(|n| n.id.as_str()).collect();

    let Some(cur_id) = current_id.filter(|id| valid_ids.contains(*id)) else {
        return Some(match dir {
            UiFocusNavDir::Prev | UiFocusNavDir::Up | UiFocusNavDir::Left => {
                focusables.last()?.id.clone()
            }
            UiFocusNavDir::Next | UiFocusNavDir::Down | UiFocusNavDir::Right => {
                focusables.first()?.id.clone()
            }
        });
    };

    let cur_idx = focusables.iter().position(|n| n.id == cur_id)?;
    let cur = focusables[cur_idx];

    // 1. Honor explicit focusNeighbors overrides when pointing to a visible focusable node.
    if let Some(ref nb) = cur.focus_neighbors {
        let explicit = match dir {
            UiFocusNavDir::Up => nb.up.as_deref(),
            UiFocusNavDir::Down => nb.down.as_deref(),
            UiFocusNavDir::Left => nb.left.as_deref(),
            UiFocusNavDir::Right => nb.right.as_deref(),
            UiFocusNavDir::Next => nb.next.as_deref(),
            UiFocusNavDir::Prev => nb.prev.as_deref(),
        };
        if let Some(target) = explicit.filter(|id| valid_ids.contains(*id)) {
            return Some(target.to_string());
        }
    }

    // 2. Document-order cycling for Tab / Shift+Tab.
    match dir {
        UiFocusNavDir::Next => {
            return Some(focusables[(cur_idx + 1) % focusables.len()].id.clone());
        }
        UiFocusNavDir::Prev => {
            let prev = (cur_idx + focusables.len() - 1) % focusables.len();
            return Some(focusables[prev].id.clone());
        }
        _ => {}
    }

    // 3. Geometric directional scoring (primary axis distance + 2.5x cross-axis penalty).
    let (cx, cy) = center(cur);
    let mut best: Option<(&str, f32)> = None;
    for cand in &focusables {
        if cand.id == cur.id {
            continue;
        }
        let (tx, ty) = center(cand);
        let dx = tx - cx;
        let dy = ty - cy;
        let (primary, cross) = match dir {
            UiFocusNavDir::Right if dx > 1.0 => (dx, dy.abs()),
            UiFocusNavDir::Left if dx < -1.0 => (-dx, dy.abs()),
            UiFocusNavDir::Down if dy > 1.0 => (dy, dx.abs()),
            UiFocusNavDir::Up if dy < -1.0 => (-dy, dx.abs()),
            _ => continue,
        };
        let score = primary + cross * 2.5;
        if best.is_none_or(|(_, best_score)| score < best_score - 1e-4) {
            best = Some((cand.id.as_str(), score));
        }
    }

    if let Some((id, _)) = best {
        return Some(id.to_string());
    }

    // Wrap fallback keeps D-pad/arrow navigation responsive on linear lists.
    Some(cur.id.clone())
}
