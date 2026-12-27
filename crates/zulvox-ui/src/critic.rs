//! Deterministic UI layout, localization, hit-target, overflow, and WCAG contrast auditor.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use zulvox_contract::{RuleSeverity, StringsCatalog, UiDocument, UiNode, UiNodeKind, find_rule};

use crate::layout::{
    UiLayoutOptions, contrast_ratio, effective_font_size, effective_padding,
    layout_ui_with_options, measure_text_lines_with_options, parse_hex_rgba,
    resolve_node_style_color, resolve_node_text, resolve_node_visible,
};

/// Default logical viewport sizes audited by the UI critic.
pub const DEFAULT_VIEWPORTS: &[(f32, f32)] = &[(1280.0, 720.0), (1920.0, 1080.0), (800.0, 600.0)];

const DEFAULT_BACKGROUND_RGBA: [f32; 4] = [0.06, 0.08, 0.12, 1.0];
const DEFAULT_FOREGROUND_RGBA: [f32; 4] = [0.95, 0.96, 0.98, 1.0];

/// Single rule finding emitted by [`audit_ui_layout`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiAuditFinding {
    pub code: String,
    pub severity: RuleSeverity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    pub viewport: String,
    pub message: String,
    pub remediation: String,
}

struct NodeMeta<'a> {
    node: &'a UiNode,
    parent_idx: Option<usize>,
    effective_visible: bool,
    effective_bg: [f32; 4],
    resolved_text: Option<String>,
}

fn push_finding(
    out: &mut Vec<UiAuditFinding>,
    code: &str,
    node_id: Option<&str>,
    viewport: &str,
    message: impl Into<String>,
) {
    let meta = find_rule(code);
    let severity = meta.map(|m| m.severity).unwrap_or(RuleSeverity::Error);
    let remediation = meta.map(|m| m.remediation).unwrap_or("").to_string();
    let msg = message.into();
    out.push(UiAuditFinding {
        code: code.to_string(),
        severity,
        node_id: node_id.map(ToOwned::to_owned),
        viewport: viewport.to_string(),
        message: format!("{code}: {msg}"),
        remediation,
    });
}

fn composite_over(fg: [f32; 4], bg: [f32; 4]) -> [f32; 4] {
    let a = fg[3].clamp(0.0, 1.0);
    if a >= 1.0 {
        return fg;
    }
    let out_a = a + bg[3] * (1.0 - a);
    if out_a <= 1e-6 {
        return bg;
    }
    [
        (fg[0] * a + bg[0] * bg[3] * (1.0 - a)) / out_a,
        (fg[1] * a + bg[1] * bg[3] * (1.0 - a)) / out_a,
        (fg[2] * a + bg[2] * bg[3] * (1.0 - a)) / out_a,
        out_a,
    ]
}

fn collect_meta<'a>(
    node: &'a UiNode,
    parent_idx: Option<usize>,
    parent_visible: bool,
    parent_bg: [f32; 4],
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    out: &mut Vec<NodeMeta<'a>>,
) {
    let effective_visible = resolve_node_visible(node, parent_visible, bindings);
    let bg_str = resolve_node_style_color(
        node,
        "background",
        node.style.background.as_deref(),
        bindings,
    );
    let effective_bg = match bg_str.as_deref().and_then(parse_hex_rgba) {
        Some(bg) => composite_over(bg, parent_bg),
        None => parent_bg,
    };
    let resolved_text = resolve_node_text(node, strings, bindings);
    let idx = out.len();
    out.push(NodeMeta {
        node,
        parent_idx,
        effective_visible,
        effective_bg,
        resolved_text,
    });
    for child in &node.children {
        collect_meta(
            child,
            Some(idx),
            effective_visible,
            effective_bg,
            strings,
            bindings,
            out,
        );
    }
}

fn is_ancestor(metas: &[NodeMeta<'_>], ancestor: usize, mut node: usize) -> bool {
    while let Some(parent) = metas[node].parent_idx {
        if parent == ancestor {
            return true;
        }
        node = parent;
    }
    false
}

/// Replaces `{binding}` template placeholders with realistic sample text for layout audits.
pub fn normalize_template_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('}') else {
            out.push('{');
            out.push_str(after_open);
            return out;
        };
        let key = &after_open[..close];
        let key_lower = key.to_ascii_lowercase();
        if key_lower.contains("timer") || key_lower.contains("time") || key_lower.contains("clock")
        {
            out.push_str("00:00.0");
        } else if key_lower.contains("pct") || key_lower.contains("percent") {
            out.push_str("100%");
        } else if key_lower.contains("speed")
            || key_lower.contains("vel")
            || key_lower.contains("fps")
        {
            out.push_str("99.9");
        } else if key_lower.contains("score")
            || key_lower.contains("count")
            || key_lower.contains("hp")
            || key_lower.contains("cp")
            || key_lower.contains("lap")
            || key_lower.contains("stage")
        {
            out.push_str("99/99");
        } else if key_lower.contains("place") || key_lower.contains("rank") {
            out.push_str("1st");
        } else if key_lower.contains("banner")
            || key_lower.contains("status")
            || key_lower.contains("zone")
            || key_lower.contains("label")
            || key_lower.contains("title")
            || key_lower.contains("msg")
            || key_lower.contains("message")
        {
            out.push_str("Status Text");
        } else {
            out.push_str("000000");
        }
        rest = &after_open[close + 1..];
    }
    out.push_str(rest);
    out
}

fn collect_template_keys_from_str(text: &str, out: &mut BTreeSet<String>) {
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('}') else {
            break;
        };
        let key = &after_open[..close];
        if !key.is_empty() && !key.contains('{') {
            out.insert(key.to_string());
        }
        rest = &after_open[close + 1..];
    }
}

fn collect_template_keys(
    node: &UiNode,
    strings: &BTreeMap<String, String>,
    out: &mut BTreeSet<String>,
) {
    if let Some(txt) = node.bindings.get("text") {
        collect_template_keys_from_str(txt, out);
    } else {
        let raw = node
            .text_key
            .as_ref()
            .and_then(|k| strings.get(k))
            .map(String::as_str)
            .or(node.text.as_deref());
        if let Some(txt) = raw {
            collect_template_keys_from_str(txt, out);
        }
    }
    for child in &node.children {
        collect_template_keys(child, strings, out);
    }
}

fn build_audit_bindings(
    doc: &UiDocument,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut merged = bindings.clone();
    let mut keys = BTreeSet::new();
    collect_template_keys(&doc.root, strings, &mut keys);
    for key in keys {
        merged
            .entry(key.clone())
            .or_insert_with(|| normalize_template_text(&format!("{{{key}}}")));
    }
    merged
}

fn is_overlap_leaf_kind(kind: UiNodeKind) -> bool {
    matches!(
        kind,
        UiNodeKind::Button
            | UiNodeKind::Text
            | UiNodeKind::Badge
            | UiNodeKind::ProgressBar
            | UiNodeKind::Image
            | UiNodeKind::Slider
            | UiNodeKind::Toggle
            | UiNodeKind::Dropdown
            | UiNodeKind::TextInput
    )
}

fn is_interactive_widget_kind(kind: UiNodeKind) -> bool {
    matches!(
        kind,
        UiNodeKind::Button
            | UiNodeKind::Slider
            | UiNodeKind::Toggle
            | UiNodeKind::Dropdown
            | UiNodeKind::TextInput
    )
}

/// Audits a [`UiDocument`] across `viewports` for all registered `ui-*` rules.
pub fn audit_ui_layout(
    doc: &UiDocument,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    viewports: &[(f32, f32)],
) -> Vec<UiAuditFinding> {
    audit_ui_layout_with_options(
        doc,
        strings,
        bindings,
        viewports,
        &UiLayoutOptions::default(),
    )
}

/// Audits a [`UiDocument`] across `viewports` using explicit [`UiLayoutOptions`]
/// (`defaultFontAsset` fallback and custom `UiFontMetrics`).
pub fn audit_ui_layout_with_options(
    doc: &UiDocument,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    viewports: &[(f32, f32)],
    opts: &UiLayoutOptions<'_>,
) -> Vec<UiAuditFinding> {
    let mut findings = Vec::new();
    let audit_bindings = build_audit_bindings(doc, strings, bindings);
    let mut metas = Vec::new();
    collect_meta(
        &doc.root,
        None,
        true,
        DEFAULT_BACKGROUND_RGBA,
        strings,
        &audit_bindings,
        &mut metas,
    );

    // Viewport-independent rules: duplicate IDs, missing text keys, WCAG contrast, widget validity, focus neighbors.
    let mut all_ids = BTreeSet::new();
    for meta in &metas {
        all_ids.insert(meta.node.id.as_str());
    }
    let mut seen_ids = BTreeSet::new();
    for meta in &metas {
        let n = meta.node;
        if !seen_ids.insert(n.id.as_str()) {
            push_finding(
                &mut findings,
                "ui-duplicate-id",
                Some(&n.id),
                "all",
                format!("duplicate UI node id '{}'", n.id),
            );
        }
        // Rule #76: ui-widget-invalid
        match n.kind {
            UiNodeKind::Slider => {
                let mn = n.min.unwrap_or(0.0);
                let mx = n.max.unwrap_or(1.0);
                if !mn.is_finite() || !mx.is_finite() || mn >= mx {
                    push_finding(
                        &mut findings,
                        "ui-widget-invalid",
                        Some(&n.id),
                        "all",
                        format!(
                            "slider '{}' requires finite min < max (got {mn}..{mx})",
                            n.id
                        ),
                    );
                }
                if let Some(step) = n.step
                    && (!step.is_finite() || step <= 0.0)
                {
                    push_finding(
                        &mut findings,
                        "ui-widget-invalid",
                        Some(&n.id),
                        "all",
                        format!("slider '{}' step {step} must be finite and > 0", n.id),
                    );
                }
            }
            UiNodeKind::Dropdown => {
                if n.options.is_empty() {
                    push_finding(
                        &mut findings,
                        "ui-widget-invalid",
                        Some(&n.id),
                        "all",
                        format!("dropdown '{}' requires non-empty options", n.id),
                    );
                } else if let Some(idx) = n.selected_index
                    && idx >= n.options.len()
                {
                    push_finding(
                        &mut findings,
                        "ui-widget-invalid",
                        Some(&n.id),
                        "all",
                        format!(
                            "dropdown '{}' selectedIndex {idx} out of bounds (len={})",
                            n.id,
                            n.options.len()
                        ),
                    );
                }
            }
            UiNodeKind::ScrollView => {
                if let Some(sy) = n.scroll_y
                    && (!sy.is_finite() || sy < 0.0)
                {
                    push_finding(
                        &mut findings,
                        "ui-widget-invalid",
                        Some(&n.id),
                        "all",
                        format!(
                            "scroll-view '{}' scrollY {sy} must be finite and >= 0",
                            n.id
                        ),
                    );
                }
            }
            _ => {}
        }
        // Rule #77: ui-focus-neighbor-invalid
        if let Some(ref nb) = n.focus_neighbors {
            for (dir, target_opt) in [
                ("up", nb.up.as_deref()),
                ("down", nb.down.as_deref()),
                ("left", nb.left.as_deref()),
                ("right", nb.right.as_deref()),
                ("next", nb.next.as_deref()),
                ("prev", nb.prev.as_deref()),
            ] {
                if let Some(tid) = target_opt
                    && !all_ids.contains(tid)
                {
                    push_finding(
                        &mut findings,
                        "ui-focus-neighbor-invalid",
                        Some(&n.id),
                        "all",
                        format!(
                            "node '{}' focusNeighbors.{dir} references missing id '{tid}'",
                            n.id
                        ),
                    );
                }
            }
        }
        if let Some(ref key) = meta.node.text_key
            && !strings.contains_key(key)
        {
            push_finding(
                &mut findings,
                "ui-missing-text-key",
                Some(&meta.node.id),
                "all",
                format!("node '{}' references missing textKey '{key}'", meta.node.id),
            );
        }
        if meta.effective_visible && meta.resolved_text.as_deref().is_some_and(|t| !t.is_empty()) {
            let fg_str = resolve_node_style_color(
                meta.node,
                "color",
                meta.node.style.color.as_deref(),
                &audit_bindings,
            );
            let fg = fg_str
                .as_deref()
                .and_then(parse_hex_rgba)
                .unwrap_or(DEFAULT_FOREGROUND_RGBA);
            let font_size = effective_font_size(&meta.node.style);
            let min_ratio = if font_size >= 24.0 { 3.0 } else { 4.5 };
            let ratio = contrast_ratio(fg, meta.effective_bg);
            if ratio < min_ratio {
                push_finding(
                    &mut findings,
                    "ui-low-contrast",
                    Some(&meta.node.id),
                    "all",
                    format!(
                        "node '{}' contrast ratio {ratio:.2}:1 is below {min_ratio:.1}:1 (fontSize={font_size:.1})",
                        meta.node.id
                    ),
                );
            }
        }
    }

    // Viewport-dependent layout rules.
    for &(vw, vh) in viewports {
        let vp_label = format!("{vw:.0}x{vh:.0}");
        let Ok(layout) = layout_ui_with_options(doc, vw, vh, strings, &audit_bindings, opts) else {
            continue;
        };
        debug_assert_eq!(layout.nodes.len(), metas.len());

        for (idx, cnode) in layout.nodes.iter().enumerate() {
            if !cnode.visible {
                continue;
            }
            let meta = &metas[idx];
            let style = &meta.node.style;

            if cnode.kind != UiNodeKind::Spacer {
                if cnode.width <= 0.5 || cnode.height <= 0.5 {
                    push_finding(
                        &mut findings,
                        "ui-zero-size",
                        Some(&cnode.id),
                        &vp_label,
                        format!(
                            "node '{}' laid out to {:.1}x{:.1}px at {vp_label}",
                            cnode.id, cnode.width, cnode.height
                        ),
                    );
                }
                if cnode.clip_rect.is_none()
                    && (cnode.x < -1.0
                        || cnode.y < -1.0
                        || cnode.x + cnode.width > vw + 1.0
                        || cnode.y + cnode.height > vh + 1.0)
                {
                    push_finding(
                        &mut findings,
                        "ui-offscreen",
                        Some(&cnode.id),
                        &vp_label,
                        format!(
                            "node '{}' rect ({:.1}, {:.1}, {:.1}x{:.1}) extends outside {vp_label}",
                            cnode.id, cnode.x, cnode.y, cnode.width, cnode.height
                        ),
                    );
                }
            }

            if (is_interactive_widget_kind(cnode.kind) || cnode.action.is_some())
                && (cnode.width < 32.0 || cnode.height < 24.0)
            {
                push_finding(
                    &mut findings,
                    "ui-tiny-hit-target",
                    Some(&cnode.id),
                    &vp_label,
                    format!(
                        "interactive node '{}' is {:.1}x{:.1}px (minimum recommended 32x24)",
                        cnode.id, cnode.width, cnode.height
                    ),
                );
            }

            if let Some(ref text) = cnode.text
                && !text.is_empty()
                && !matches!(
                    cnode.kind,
                    UiNodeKind::Toggle | UiNodeKind::Dropdown | UiNodeKind::TextInput
                )
            {
                let pad = effective_padding(style);
                let pad_x = pad[1] + pad[3];
                let pad_y = pad[0] + pad[2];
                let border_2 = cnode.border_width * 2.0;
                let inner_w = (cnode.width - pad_x - border_2).max(0.0);
                let inner_h = (cnode.height - pad_y - border_2).max(0.0);
                let sample_text = text.clone();
                let (tw, th) = measure_text_lines_with_options(
                    &sample_text,
                    cnode.font_size,
                    cnode.font_asset.as_deref(),
                    opts,
                );
                if tw > inner_w + 2.0 || th > inner_h + 2.0 {
                    push_finding(
                        &mut findings,
                        "ui-text-overflow",
                        Some(&cnode.id),
                        &vp_label,
                        format!(
                            "node '{}' text ({tw:.1}x{th:.1}px) overflows inner box ({inner_w:.1}x{inner_h:.1}px)",
                            cnode.id
                        ),
                    );
                }
            }

            if let Some(slice) = style.slice
                && (!meta.node.children.is_empty()
                    || meta.node.text.is_some()
                    || cnode.text.is_some())
                && slice.iter().all(|v| v.is_finite())
            {
                let [t, r, b, l] = [
                    slice[0].max(0.0),
                    slice[1].max(0.0),
                    slice[2].max(0.0),
                    slice[3].max(0.0),
                ];
                let eff_pad = effective_padding(style);
                let pad_too_small = style.slice_insets_content != Some(true)
                    && (eff_pad[0] < t || eff_pad[1] < r || eff_pad[2] < b || eff_pad[3] < l);
                let size_too_small = cnode.width + 0.01 < l + r
                    || cnode.height + 0.01 < t + b
                    || style
                        .width
                        .is_some_and(|w| w.is_finite() && w + 0.01 < l + r)
                    || style
                        .height
                        .is_some_and(|h| h.is_finite() && h + 0.01 < t + b);
                if pad_too_small || size_too_small {
                    push_finding(
                        &mut findings,
                        "ui-slice-overlap",
                        Some(&cnode.id),
                        &vp_label,
                        format!(
                            "node '{}' 9-slice [{t}, {r}, {b}, {l}] overlaps content (padding={:?}, size={:.1}x{:.1}, sliceInsetsContent={})",
                            cnode.id,
                            eff_pad,
                            cnode.width,
                            cnode.height,
                            style.slice_insets_content.unwrap_or(false)
                        ),
                    );
                }
            }
        }

        // Pairwise overlap check between visible non-ancestor/descendant leaf widget nodes.
        for (i, a) in layout.nodes.iter().enumerate() {
            if !a.visible || !is_overlap_leaf_kind(a.kind) || a.width <= 0.0 || a.height <= 0.0 {
                continue;
            }
            for (j, b) in layout.nodes.iter().enumerate().skip(i + 1) {
                if !b.visible || !is_overlap_leaf_kind(b.kind) || b.width <= 0.0 || b.height <= 0.0
                {
                    continue;
                }
                if is_ancestor(&metas, i, j) || is_ancestor(&metas, j, i) {
                    continue;
                }
                let overlap_w = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
                let overlap_h = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
                let clip_allows = match (a.clip_rect, b.clip_rect) {
                    (Some(ca), Some(cb)) => {
                        let ox0 = a.x.max(b.x).max(ca[0]).max(cb[0]);
                        let oy0 = a.y.max(b.y).max(ca[1]).max(cb[1]);
                        let ox1 = (a.x + a.width)
                            .min(b.x + b.width)
                            .min(ca[0] + ca[2])
                            .min(cb[0] + cb[2]);
                        let oy1 = (a.y + a.height)
                            .min(b.y + b.height)
                            .min(ca[1] + ca[3])
                            .min(cb[1] + cb[3]);
                        ox1 - ox0 > 2.0 && oy1 - oy0 > 2.0
                    }
                    _ => true,
                };
                if overlap_w > 2.0 && overlap_h > 2.0 && clip_allows {
                    push_finding(
                        &mut findings,
                        "ui-overlap",
                        Some(&b.id),
                        &vp_label,
                        format!(
                            "nodes '{}' and '{}' overlap by {:.1}x{:.1}px at {vp_label}",
                            a.id, b.id, overlap_w, overlap_h
                        ),
                    );
                }
            }
        }
    }

    findings
}

/// Audits `doc` across every `(locale, strings)` catalog in `locale_catalogs`, tagging each
/// layout/overflow finding with `[locale=<loc>]` so overflowing translated labels are caught
/// per locale across `en`, `es`, RTL Arabic, and CJK catalogs.
pub fn audit_ui_localized_catalogs(
    doc: &UiDocument,
    locale_catalogs: &BTreeMap<String, BTreeMap<String, String>>,
    bindings: &BTreeMap<String, String>,
    viewports: &[(f32, f32)],
    opts: &UiLayoutOptions<'_>,
) -> Vec<UiAuditFinding> {
    let mut out = Vec::new();
    for (locale, strings) in locale_catalogs {
        let mut findings = audit_ui_layout_with_options(doc, strings, bindings, viewports, opts);
        for f in &mut findings {
            f.message = format!("[locale={locale}] {}", f.message);
        }
        out.extend(findings);
    }
    out
}

/// Loads all `strings/<locale>.strings.json` catalogs from `strings_dir`, merges fallback entries
/// from `base_strings`, and audits `doc` for translated text overflow and layout regressions.
pub fn audit_ui_translations_from_dir(
    doc: &UiDocument,
    strings_dir: &Path,
    base_strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    viewports: &[(f32, f32)],
    opts: &UiLayoutOptions<'_>,
) -> Vec<UiAuditFinding> {
    let mut catalogs: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    if let Ok(entries) = std::fs::read_dir(strings_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".strings.json") || !path.is_file() {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(cat) = crate::text::parse_json_via_serde::<StringsCatalog>(&raw)
            {
                let mut merged = base_strings.clone();
                for (k, v) in cat.entries {
                    merged.insert(k, v);
                }
                catalogs.insert(cat.locale, merged);
            }
        }
    }
    if catalogs.is_empty() && !base_strings.is_empty() {
        catalogs.insert("base".to_string(), base_strings.clone());
    }
    audit_ui_localized_catalogs(doc, &catalogs, bindings, viewports, opts)
}

/// Synthesizes deterministic `en`, `es` (pseudo-expanded ~1.4x), `ar` (RTL Arabic), and `ja` (CJK)
/// stress translation catalogs from `base_strings` for UI layout overflow testing.
pub fn build_i18n_stress_catalogs(
    base_strings: &BTreeMap<String, String>,
) -> BTreeMap<String, BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    let mut es_map = BTreeMap::new();
    let mut ar_map = BTreeMap::new();
    let mut cjk_map = BTreeMap::new();

    for (k, v) in base_strings {
        es_map.insert(k.clone(), format!("¡{v} — Configuración!"));
        ar_map.insert(k.clone(), format!("مرحبا بالعالم: {v}"));
        cjk_map.insert(k.clone(), format!("你好世界テスト：{v}"));
    }

    out.insert("en".to_string(), base_strings.clone());
    out.insert("es".to_string(), es_map);
    out.insert("ar".to_string(), ar_map);
    out.insert("cjk".to_string(), cjk_map);
    out
}

/// Audits `doc` across synthetic `en` / `es` / RTL (`ar`) / `cjk` stress translations derived from
/// `base_strings`.
pub fn audit_ui_stress_locales(
    doc: &UiDocument,
    base_strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    viewports: &[(f32, f32)],
    opts: &UiLayoutOptions<'_>,
) -> Vec<UiAuditFinding> {
    let catalogs = build_i18n_stress_catalogs(base_strings);
    audit_ui_localized_catalogs(doc, &catalogs, bindings, viewports, opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_overflow_normalization_replaces_template_tokens() {
        assert_eq!(normalize_template_text("{hud.timer}"), "00:00.0");
        assert_eq!(normalize_template_text("{pct_done}"), "100%");
        assert_eq!(normalize_template_text("{speed_mps}"), "99.9");
        assert_eq!(normalize_template_text("{cp_count}"), "99/99");
        assert_eq!(normalize_template_text("{state.race.place}"), "1st");
        assert_eq!(
            normalize_template_text("{state.race.statusBanner}"),
            "Status Text"
        );
        assert_eq!(normalize_template_text("{unknown}"), "000000");
        assert_eq!(normalize_template_text("plain text"), "plain text");
    }

    #[test]
    fn critic_overflow_uses_proportional_glyph_width() {
        use zulvox_contract::{SCHEMA_VERSION, UiStyle};

        let make_doc = |txt: &str| UiDocument {
            schema_version: SCHEMA_VERSION,
            id: "prop-check".to_string(),
            name: "Prop Check".to_string(),
            root: UiNode {
                id: "root".to_string(),
                kind: UiNodeKind::Container,
                style: UiStyle {
                    display: Some("flex".to_string()),
                    ..UiStyle::default()
                },
                children: vec![UiNode {
                    id: "lbl".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some(txt.to_string()),
                    style: UiStyle {
                        width: Some(36.0),
                        height: Some(24.0),
                        font_size: Some(16.0),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                }],
                ..UiNode::default()
            },
        };
        let empty = BTreeMap::new();
        let narrow_findings =
            audit_ui_layout(&make_doc("iiii"), &empty, &empty, &[(1280.0, 720.0)]);
        assert!(
            !narrow_findings.iter().any(|f| f.code == "ui-text-overflow"),
            "narrow 'iiii' should fit in 36px box: {narrow_findings:?}"
        );
        let wide_findings = audit_ui_layout(&make_doc("WWWW"), &empty, &empty, &[(1280.0, 720.0)]);
        assert!(
            wide_findings.iter().any(|f| f.code == "ui-text-overflow"),
            "wide 'WWWW' should overflow 36px box: {wide_findings:?}"
        );
    }
}
