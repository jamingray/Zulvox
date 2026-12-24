//! Deterministic flexbox UI layout using `taffy`, string/binding resolution,
//! hit testing, and WCAG 2.1 color contrast helpers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use taffy::prelude::*;
use taffy::{AlignItems, Display, FlexDirection, JustifyContent, NodeId, Position, TaffyTree};
use thiserror::Error;
use zulvox_contract::{
    UiDocument, UiFocusNeighbors, UiImageRendering, UiNode, UiNodeKind, UiProgressOrientation,
    UiStyle, UiTransitionSpec,
};

/// Default logical font size when `UiStyle.font_size` is omitted.
pub const DEFAULT_FONT_SIZE: f32 = 16.0;
/// Fallback monospace-equivalent glyph advance width ratio (`font_size * 0.6`).
pub const CHAR_WIDTH_FACTOR: f32 = 0.6;
/// Deterministic line height ratio (`font_size * 1.25`).
pub const LINE_HEIGHT_FACTOR: f32 = 1.25;

/// Proportional `h_advance / units_per_em` metrics for `UBUNTU_LIGHT` across ASCII `0x20..=0x7E`,
/// synchronized 1:1 with `zulvox_render::ui_pass`.
const UBUNTU_LIGHT_ADVANCE_EM: [f32; 95] = [
    0.203390, 0.244425, 0.349688, 0.582516, 0.503122, 0.741302, 0.578055, 0.214095, 0.276539,
    0.276539, 0.421053, 0.503122, 0.219447, 0.251561, 0.219447, 0.320250, 0.503122, 0.503122,
    0.503122, 0.503122, 0.503122, 0.503122, 0.503122, 0.503122, 0.503122, 0.503122, 0.219447,
    0.219447, 0.503122, 0.503122, 0.503122, 0.338983, 0.838537, 0.571811, 0.561998, 0.543265,
    0.626227, 0.495094, 0.463872, 0.586976, 0.617306, 0.221231, 0.434434, 0.534344, 0.447814,
    0.771632, 0.632471, 0.690455, 0.528100, 0.690455, 0.551294, 0.461195, 0.488849, 0.606601,
    0.556646, 0.821588, 0.542373, 0.507583, 0.499554, 0.276539, 0.320250, 0.276539, 0.503122,
    0.437110, 0.335415, 0.454059, 0.520071, 0.410348, 0.520071, 0.488849, 0.335415, 0.511151,
    0.507583, 0.211418, 0.211418, 0.441570, 0.227475, 0.769848, 0.507583, 0.519179, 0.520071,
    0.520071, 0.333631, 0.381802, 0.345227, 0.507583, 0.428189, 0.691347, 0.445138, 0.422837,
    0.405888, 0.284567, 0.233720, 0.284567, 0.503122,
];

/// Returns the proportional advance width (in `em` units, multiply by `font_size`) for `ch`
/// in the embedded `UBUNTU_LIGHT` UI font, with deterministic widths for Latin-1, symbols, and CJK.
pub fn glyph_advance_em(ch: char) -> f32 {
    let code = ch as u32;
    if code < 0x20 {
        return 0.0;
    }
    if (0x20..=0x7E).contains(&code) {
        UBUNTU_LIGHT_ADVANCE_EM[(code - 0x20) as usize]
    } else if (0x2E80..=0x9FFF).contains(&code)
        || (0xAC00..=0xD7AF).contains(&code)
        || (0xF900..=0xFAFF).contains(&code)
        || (0xFF00..=0xFFEF).contains(&code)
    {
        0.95
    } else if matches!(ch, '¡' | '¿') {
        0.28
    } else if matches!(ch, '—' | '–' | '…') {
        0.82
    } else if matches!(ch, '★' | '☆' | '→' | '←' | '↑' | '↓' | '×' | '·' | '•') {
        0.62
    } else if (0x00C0..=0x024F).contains(&code) {
        0.52
    } else {
        UBUNTU_LIGHT_ADVANCE_EM[(b'?' - 0x20) as usize]
    }
}

/// Errors returned by [`layout_ui`].
#[derive(Debug, Error)]
pub enum UiError {
    #[error("invalid viewport dimensions: {width}x{height}")]
    InvalidViewport { width: f32, height: f32 },
    #[error("layout engine error: {0}")]
    Layout(String),
}

/// Flattened, viewport-space computed UI node emitted in pre-order paint traversal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ComputedUiNode {
    pub id: String,
    pub kind: UiNodeKind,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub visible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scroll_y: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_height: Option<f32>,
    /// Active ancestor clip rectangle `[x, y, w, h]` when inside a `ScrollView`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_rect: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focusable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_neighbors: Option<UiFocusNeighbors>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transitions: Vec<UiTransitionSpec>,
    #[serde(default)]
    pub offset_x: f32,
    #[serde(default)]
    pub offset_y: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_anti_alias: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_rendering: Option<UiImageRendering>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segments: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_gap_px: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<UiProgressOrientation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_color: Option<String>,
    pub font_size: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    pub border_width: f32,
    pub border_radius: f32,
    pub opacity: f32,
    pub depth: usize,
}

/// Custom font text measurement hook shared between `UiPass`, `ui_critic`, `zulvox-query`, and `selftest` (`v3.4.0`, `GAP-1`).
pub trait UiFontMetrics {
    /// Returns `(width, height)` in logical pixels for `text` at `font_size` using `font_asset`,
    /// or `None` to fall back to the built-in proportional `UBUNTU_LIGHT` metrics.
    fn measure_text(
        &self,
        text: &str,
        font_size: f32,
        font_asset: Option<&str>,
    ) -> Option<(f32, f32)>;
}

/// Optional layout and font-measurement configuration passed to [`layout_ui_with_options`] (`v3.4.0`, `GAP-1`).
#[derive(Clone, Copy, Default)]
pub struct UiLayoutOptions<'a> {
    pub default_font_asset: Option<&'a str>,
    pub font_metrics: Option<&'a dyn UiFontMetrics>,
}

impl std::fmt::Debug for UiLayoutOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UiLayoutOptions")
            .field("default_font_asset", &self.default_font_asset)
            .field("has_font_metrics", &self.font_metrics.is_some())
            .finish()
    }
}

/// Result of laying out a [`UiDocument`] at a given logical viewport size.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiLayoutResult {
    pub viewport_width: f32,
    pub viewport_height: f32,
    pub doc_id: String,
    pub nodes: Vec<ComputedUiNode>,
}

struct LeafMeasureContext {
    kind: UiNodeKind,
    resolved_text: Option<String>,
    font_size: f32,
    font_asset: Option<String>,
}

struct BuildEntry<'a> {
    node: &'a UiNode,
    taffy_id: NodeId,
    resolved_text: Option<String>,
    resolved_value: Option<f32>,
    resolved_max: Option<f32>,
    resolved_min: Option<f32>,
    resolved_image_asset: Option<String>,
    resolved_font_asset: Option<String>,
    resolved_background: Option<String>,
    resolved_color: Option<String>,
    effective_visible: bool,
    font_size: f32,
    border_width: f32,
    border_radius: f32,
    opacity: f32,
    depth: usize,
    children: Vec<usize>,
}

pub(crate) fn effective_font_size(style: &UiStyle) -> f32 {
    style
        .font_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_FONT_SIZE)
}

pub(crate) fn effective_padding(ui: &UiStyle) -> [f32; 4] {
    let raw_pad = ui.padding.unwrap_or([0.0; 4]);
    let mut pad = [0.0; 4];
    for i in 0..4 {
        pad[i] = if raw_pad[i].is_finite() {
            raw_pad[i].max(0.0)
        } else {
            0.0
        };
    }
    if ui.slice_insets_content == Some(true)
        && let Some(slice) = ui.slice
    {
        for i in 0..4 {
            let s = if slice[i].is_finite() {
                slice[i].max(0.0)
            } else {
                0.0
            };
            pad[i] = pad[i].max(s);
        }
    }
    pad
}

/// Computes the deterministic bounding size `(width, height)` for unwrapped text lines
/// using the proportional `UBUNTU_LIGHT` glyph advance table.
pub fn measure_text_lines(text: &str, font_size: f32) -> (f32, f32) {
    if text.is_empty() {
        return (0.0, 0.0);
    }
    let fs = if font_size.is_finite() && font_size > 0.0 {
        font_size
    } else {
        DEFAULT_FONT_SIZE
    };
    let line_h = fs * LINE_HEIGHT_FACTOR;
    let mut line_count = 0usize;
    let mut max_w = 0.0f32;
    for line in text.split('\n') {
        line_count += 1;
        let line_w: f32 = line.chars().map(|ch| glyph_advance_em(ch) * fs).sum();
        if line_w > max_w {
            max_w = line_w;
        }
    }
    (max_w, line_count as f32 * line_h)
}

/// Measures unwrapped text lines using [`UiLayoutOptions::font_metrics`] when provided,
/// falling back to [`measure_text_lines`].
pub fn measure_text_lines_with_options(
    text: &str,
    font_size: f32,
    font_asset: Option<&str>,
    opts: &UiLayoutOptions<'_>,
) -> (f32, f32) {
    if text.is_empty() {
        return (0.0, 0.0);
    }
    let fs = if font_size.is_finite() && font_size > 0.0 {
        font_size
    } else {
        DEFAULT_FONT_SIZE
    };
    if let Some(metrics) = opts.font_metrics
        && let Some((w, h)) = metrics.measure_text(text, fs, font_asset)
        && w.is_finite()
        && h.is_finite()
    {
        return (w.max(0.0), h.max(0.0));
    }
    measure_text_lines(text, fs)
}

pub(crate) fn resolve_font_asset(style: &UiStyle, opts: &UiLayoutOptions<'_>) -> Option<String> {
    style
        .font_asset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            opts.default_font_asset
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        })
}

pub(crate) fn resolve_node_visible(
    node: &UiNode,
    parent_visible: bool,
    bindings: &BTreeMap<String, String>,
) -> bool {
    let bound_visible = if let Some(tpl) = node.bindings.get("visible") {
        let val = interpolate_bindings(tpl, bindings);
        let trimmed = val.trim();
        if trimmed.eq_ignore_ascii_case("true") || trimmed == "1" {
            true
        } else if trimmed.eq_ignore_ascii_case("false") || trimmed == "0" || trimmed.is_empty() {
            false
        } else {
            node.visible
        }
    } else {
        node.visible
    };
    parent_visible && bound_visible && node.style.display.as_deref() != Some("none")
}

/// Resolves `bindings["text"]`, `text_key` via `strings` (falling back to literal `text`),
/// and substitutes `{key}` placeholders from `bindings`.
pub(crate) fn resolve_node_text(
    node: &UiNode,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
) -> Option<String> {
    if let Some(tpl) = node.bindings.get("text") {
        return Some(interpolate_bindings(tpl, bindings));
    }
    let raw = if let Some(ref key) = node.text_key {
        strings
            .get(key)
            .map(String::as_str)
            .or(node.text.as_deref())
    } else {
        node.text.as_deref()
    }?;
    Some(interpolate_bindings(raw, bindings))
}

pub(crate) fn resolve_bound_f32(
    node: &UiNode,
    key: &str,
    fallback: Option<f32>,
    bindings: &BTreeMap<String, String>,
) -> Option<f32> {
    if let Some(tpl) = node.bindings.get(key) {
        let val = interpolate_bindings(tpl, bindings);
        if let Ok(n) = val.trim().parse::<f32>()
            && n.is_finite()
        {
            return Some(n);
        }
    }
    fallback
}

pub(crate) fn resolve_node_image_asset(
    node: &UiNode,
    bindings: &BTreeMap<String, String>,
) -> Option<String> {
    if let Some(tpl) = node.bindings.get("imageAsset") {
        let val = interpolate_bindings(tpl, bindings);
        if val.trim().is_empty() {
            return None;
        }
        if !(val == *tpl && tpl.starts_with('{') && tpl.ends_with('}')) {
            return Some(val);
        }
    }
    node.image_asset
        .as_deref()
        .map(|raw| interpolate_bindings(raw, bindings))
        .filter(|s| !s.trim().is_empty())
}

pub(crate) fn resolve_node_style_color(
    node: &UiNode,
    binding_key: &str,
    static_val: Option<&str>,
    bindings: &BTreeMap<String, String>,
) -> Option<String> {
    if let Some(tpl) = node.bindings.get(binding_key) {
        let val = interpolate_bindings(tpl, bindings);
        let trimmed = val.trim();
        if !trimmed.is_empty() && !(val == *tpl && tpl.starts_with('{') && tpl.ends_with('}')) {
            return Some(val);
        }
    }
    static_val.map(ToOwned::to_owned)
}

fn interpolate_bindings(template: &str, bindings: &BTreeMap<String, String>) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('}') else {
            out.push('{');
            rest = after_open;
            continue;
        };
        let inner = &after_open[..close];
        if let Some(nested) = inner.find('{') {
            out.push('{');
            rest = &after_open[nested..];
            continue;
        }
        if !inner.is_empty()
            && let Some(val) = bindings.get(inner)
        {
            out.push_str(val);
        } else {
            out.push('{');
            out.push_str(inner);
            out.push('}');
        }
        rest = &after_open[close + 1..];
    }
    out.push_str(rest);
    out
}

fn dimension_from_px_or_pct(px: Option<f32>, pct: Option<f32>, default: Dimension) -> Dimension {
    if let Some(v) = px.filter(|v| v.is_finite()) {
        Dimension::length(v)
    } else if let Some(p) = pct.filter(|p| p.is_finite()) {
        // `widthPct` / `heightPct` are CSS percentages (0..=100); taffy expects 0..=1.
        Dimension::percent(p / 100.0)
    } else {
        default
    }
}

fn inset_length(val: Option<f32>) -> LengthPercentageAuto {
    match val.filter(|v| v.is_finite()) {
        Some(v) => LengthPercentageAuto::length(v),
        None => LengthPercentageAuto::auto(),
    }
}

fn build_taffy_style(
    ui: &UiStyle,
    effective_visible: bool,
    is_root: bool,
    viewport_w: f32,
    viewport_h: f32,
) -> Style {
    let display = if !effective_visible || ui.display.as_deref() == Some("none") {
        Display::None
    } else {
        Display::Flex
    };

    let flex_direction = match ui.direction.as_deref() {
        Some("column") => FlexDirection::Column,
        Some("row") | None => FlexDirection::Row,
        Some(_) => FlexDirection::Row,
    };

    let align_items = match ui.align_items.as_deref() {
        Some("start") | Some("flex-start") => AlignItems::START,
        Some("center") => AlignItems::CENTER,
        Some("end") | Some("flex-end") => AlignItems::END,
        Some("stretch") => AlignItems::STRETCH,
        _ => AlignItems::NORMAL,
    };

    let justify_content = match ui.justify_content.as_deref() {
        Some("start") | Some("flex-start") => JustifyContent::START,
        Some("center") => JustifyContent::CENTER,
        Some("end") | Some("flex-end") => JustifyContent::END,
        Some("space-between") => JustifyContent::SPACE_BETWEEN,
        Some("space-around") => JustifyContent::SPACE_AROUND,
        Some("space-evenly") => JustifyContent::SPACE_EVENLY,
        Some("stretch") => JustifyContent::STRETCH,
        _ => JustifyContent::NORMAL,
    };

    let position = match ui.position.as_deref() {
        Some("absolute") => Position::Absolute,
        _ => Position::Relative,
    };

    let default_w = if is_root {
        Dimension::length(viewport_w)
    } else {
        Dimension::auto()
    };
    let default_h = if is_root {
        Dimension::length(viewport_h)
    } else {
        Dimension::auto()
    };

    let size = Size {
        width: dimension_from_px_or_pct(ui.width, ui.width_pct, default_w),
        height: dimension_from_px_or_pct(ui.height, ui.height_pct, default_h),
    };

    let min_size = Size {
        width: inset_length(ui.min_width),
        height: inset_length(ui.min_height),
    };

    let flex_grow = ui
        .flex_grow
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);

    let pad = effective_padding(ui);
    let padding = Rect {
        top: LengthPercentage::length(pad[0]),
        right: LengthPercentage::length(pad[1]),
        bottom: LengthPercentage::length(pad[2]),
        left: LengthPercentage::length(pad[3]),
    };

    let bw = ui
        .border_width
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    let border = Rect {
        top: LengthPercentage::length(bw),
        right: LengthPercentage::length(bw),
        bottom: LengthPercentage::length(bw),
        left: LengthPercentage::length(bw),
    };

    let gap_px = ui.gap.filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);
    let gap = Size {
        width: LengthPercentage::length(gap_px),
        height: LengthPercentage::length(gap_px),
    };

    Style {
        display,
        position,
        inset: Rect {
            top: inset_length(ui.top),
            right: inset_length(ui.right),
            bottom: inset_length(ui.bottom),
            left: inset_length(ui.left),
        },
        size,
        min_size,
        padding,
        border,
        gap,
        align_items,
        justify_content,
        flex_direction,
        flex_grow,
        ..Style::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tree<'a>(
    tree: &mut TaffyTree<LeafMeasureContext>,
    entries: &mut Vec<BuildEntry<'a>>,
    node: &'a UiNode,
    parent_visible: bool,
    is_root: bool,
    depth: usize,
    viewport_w: f32,
    viewport_h: f32,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    opts: &UiLayoutOptions<'_>,
) -> Result<usize, UiError> {
    let effective_visible = resolve_node_visible(node, parent_visible, bindings);
    let resolved_text = resolve_node_text(node, strings, bindings);
    let resolved_value = resolve_bound_f32(node, "value", node.value, bindings);
    let resolved_max = resolve_bound_f32(node, "max", node.max, bindings);
    let resolved_min = resolve_bound_f32(node, "min", node.min, bindings);
    let resolved_image_asset = resolve_node_image_asset(node, bindings);
    let resolved_font_asset = resolve_font_asset(&node.style, opts);
    let resolved_background = resolve_node_style_color(
        node,
        "background",
        node.style.background.as_deref(),
        bindings,
    );
    let resolved_color =
        resolve_node_style_color(node, "color", node.style.color.as_deref(), bindings);
    let font_size = effective_font_size(&node.style);
    let border_width = node
        .style
        .border_width
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    let border_radius = node
        .style
        .border_radius
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    let opacity = node
        .style
        .opacity
        .filter(|v| v.is_finite())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);

    let entry_idx = entries.len();
    entries.push(BuildEntry {
        node,
        taffy_id: NodeId::from(0usize),
        resolved_text: resolved_text.clone(),
        resolved_value,
        resolved_max,
        resolved_min,
        resolved_image_asset,
        resolved_font_asset: resolved_font_asset.clone(),
        resolved_background,
        resolved_color,
        effective_visible,
        font_size,
        border_width,
        border_radius,
        opacity,
        depth,
        children: Vec::with_capacity(node.children.len()),
    });

    let mut child_entry_indices = Vec::with_capacity(node.children.len());
    let mut child_taffy_ids = Vec::with_capacity(node.children.len());
    for child in &node.children {
        let idx = build_tree(
            tree,
            entries,
            child,
            effective_visible,
            false,
            depth + 1,
            viewport_w,
            viewport_h,
            strings,
            bindings,
            opts,
        )?;
        child_entry_indices.push(idx);
        child_taffy_ids.push(entries[idx].taffy_id);
    }

    let style = build_taffy_style(
        &node.style,
        effective_visible,
        is_root,
        viewport_w,
        viewport_h,
    );
    let taffy_id = if child_taffy_ids.is_empty() {
        tree.new_leaf_with_context(
            style,
            LeafMeasureContext {
                kind: node.kind,
                resolved_text,
                font_size,
                font_asset: resolved_font_asset,
            },
        )
    } else {
        tree.new_with_children(style, &child_taffy_ids)
    }
    .map_err(|e| UiError::Layout(format!("{e}")))?;

    entries[entry_idx].taffy_id = taffy_id;
    entries[entry_idx].children = child_entry_indices;
    Ok(entry_idx)
}

fn intersect_clip(a: Option<[f32; 4]>, b: [f32; 4]) -> [f32; 4] {
    let Some(a) = a else {
        return b;
    };
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = (a[0] + a[2]).min(b[0] + b[2]);
    let y1 = (a[1] + a[3]).min(b[1] + b[3]);
    [x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)]
}

fn collect_layout(
    tree: &TaffyTree<LeafMeasureContext>,
    entries: &[BuildEntry<'_>],
    entry_idx: usize,
    parent_x: f32,
    parent_y: f32,
    parent_clip: Option<[f32; 4]>,
    out: &mut Vec<ComputedUiNode>,
) -> Result<(), UiError> {
    let entry = &entries[entry_idx];
    let layout = tree
        .layout(entry.taffy_id)
        .map_err(|e| UiError::Layout(format!("{e}")))?;
    let abs_x = parent_x + layout.location.x + entry.node.style.offset_x.unwrap_or(0.0);
    let abs_y = parent_y + layout.location.y + entry.node.style.offset_y.unwrap_or(0.0);

    let is_scroll = entry.node.kind == UiNodeKind::ScrollView
        || matches!(
            entry.node.style.overflow_y.as_deref(),
            Some("scroll") | Some("auto")
        );
    let mut content_height: Option<f32> = None;
    let mut scroll_y_val = entry.node.scroll_y;
    let child_clip = if is_scroll {
        let mut max_child_bottom = 0.0_f32;
        for &cid in &entry.children {
            if let Ok(cl) = tree.layout(entries[cid].taffy_id) {
                max_child_bottom = max_child_bottom.max(cl.location.y + cl.size.height);
            }
        }
        let ch = max_child_bottom.max(layout.size.height);
        content_height = Some(ch);
        let max_scroll = (ch - layout.size.height).max(0.0);
        scroll_y_val = Some(entry.node.scroll_y.unwrap_or(0.0).clamp(0.0, max_scroll));
        Some(intersect_clip(
            parent_clip,
            [abs_x, abs_y, layout.size.width, layout.size.height],
        ))
    } else {
        parent_clip
    };

    out.push(ComputedUiNode {
        id: entry.node.id.clone(),
        kind: entry.node.kind,
        x: abs_x,
        y: abs_y,
        width: layout.size.width,
        height: layout.size.height,
        visible: entry.effective_visible,
        text: entry.resolved_text.clone(),
        text_key: entry.node.text_key.clone(),
        action: entry.node.action.clone(),
        value: entry.resolved_value,
        max: entry.resolved_max,
        min: entry.resolved_min,
        step: entry.node.step,
        checked: entry.node.checked,
        options: entry.node.options.clone(),
        selected_index: entry.node.selected_index,
        placeholder: entry.node.placeholder.clone(),
        max_length: entry.node.max_length,
        scroll_y: scroll_y_val,
        content_height,
        clip_rect: parent_clip,
        focusable: entry.node.focusable,
        focus_neighbors: entry.node.focus_neighbors.clone(),
        transitions: entry.node.style.transitions.clone(),
        offset_x: entry.node.style.offset_x.unwrap_or(0.0),
        offset_y: entry.node.style.offset_y.unwrap_or(0.0),
        slice: entry.node.style.slice,
        image_asset: entry.resolved_image_asset.clone(),
        font_asset: entry.resolved_font_asset.clone(),
        font_anti_alias: entry.node.style.font_anti_alias,
        image_rendering: entry.node.style.image_rendering,
        segments: entry.node.segments,
        segment_gap_px: entry.node.segment_gap_px,
        orientation: entry.node.orientation,
        segment_color: entry.node.segment_color.clone(),
        font_size: entry.font_size,
        background: entry.resolved_background.clone(),
        border_color: entry.node.style.border_color.clone(),
        color: entry.resolved_color.clone(),
        border_width: entry.border_width,
        border_radius: entry.border_radius,
        opacity: entry.opacity,
        depth: entry.depth,
    });

    let child_scroll_off = if is_scroll {
        scroll_y_val.unwrap_or(0.0)
    } else {
        0.0
    };
    for &child_idx in &entry.children {
        collect_layout(
            tree,
            entries,
            child_idx,
            abs_x,
            abs_y - child_scroll_off,
            child_clip,
            out,
        )?;
    }
    Ok(())
}

/// Computes absolute flexbox layout rectangles for `doc` at `(viewport_w, viewport_h)`.
///
/// Nodes are returned in pre-order depth traversal so later/deeper nodes paint on top.
pub fn layout_ui(
    doc: &UiDocument,
    viewport_w: f32,
    viewport_h: f32,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
) -> Result<UiLayoutResult, UiError> {
    layout_ui_with_options(
        doc,
        viewport_w,
        viewport_h,
        strings,
        bindings,
        &UiLayoutOptions::default(),
    )
}

/// Computes absolute flexbox layout rectangles for `doc` at `(viewport_w, viewport_h)` using
/// explicit [`UiLayoutOptions`] (`defaultFontAsset` fallback and custom `UiFontMetrics`).
pub fn layout_ui_with_options(
    doc: &UiDocument,
    viewport_w: f32,
    viewport_h: f32,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    opts: &UiLayoutOptions<'_>,
) -> Result<UiLayoutResult, UiError> {
    if !viewport_w.is_finite() || !viewport_h.is_finite() || viewport_w <= 0.0 || viewport_h <= 0.0
    {
        return Err(UiError::InvalidViewport {
            width: viewport_w,
            height: viewport_h,
        });
    }

    let mut tree: TaffyTree<LeafMeasureContext> = TaffyTree::new();
    let mut entries = Vec::new();
    let root_idx = build_tree(
        &mut tree,
        &mut entries,
        &doc.root,
        true,
        true,
        0,
        viewport_w,
        viewport_h,
        strings,
        bindings,
        opts,
    )?;
    let root_taffy = entries[root_idx].taffy_id;

    let available = Size {
        width: AvailableSpace::Definite(viewport_w),
        height: AvailableSpace::Definite(viewport_h),
    };
    tree.compute_layout_with_measure(root_taffy, available, |inputs, _node_id, ctx, style| {
        taffy::compute_leaf_layout(
            inputs,
            style,
            |_calc, _basis| 0.0,
            |known, _avail| {
                let Some(leaf) = ctx else {
                    return Size::ZERO;
                };
                let (tw, th) = match leaf.kind {
                    UiNodeKind::Slider => (140.0, 24.0),
                    UiNodeKind::Toggle => {
                        let (lw, lh) = match leaf.resolved_text.as_deref() {
                            Some(t) => measure_text_lines_with_options(
                                t,
                                leaf.font_size,
                                leaf.font_asset.as_deref(),
                                opts,
                            ),
                            None => (0.0, 0.0),
                        };
                        (40.0 + if lw > 0.0 { 8.0 + lw } else { 0.0 }, lh.max(24.0))
                    }
                    UiNodeKind::Dropdown => (150.0, (leaf.font_size * 1.9).max(28.0)),
                    UiNodeKind::TextInput => (160.0, (leaf.font_size * 1.9).max(28.0)),
                    _ => match leaf.resolved_text.as_deref() {
                        Some(text) => measure_text_lines_with_options(
                            text,
                            leaf.font_size,
                            leaf.font_asset.as_deref(),
                            opts,
                        ),
                        None => (0.0, 0.0),
                    },
                };
                Size {
                    width: known.width.unwrap_or(tw),
                    height: known.height.unwrap_or(th),
                }
            },
        )
    })
    .map_err(|e| UiError::Layout(format!("{e}")))?;

    let mut nodes = Vec::with_capacity(entries.len());
    collect_layout(&tree, &entries, root_idx, 0.0, 0.0, None, &mut nodes)?;

    Ok(UiLayoutResult {
        viewport_width: viewport_w,
        viewport_height: viewport_h,
        doc_id: doc.id.clone(),
        nodes,
    })
}

/// Returns the deepest/topmost visible interactive node containing `(px, py)`.
pub fn hit_test_ui(layout: &UiLayoutResult, px: f32, py: f32) -> Option<&ComputedUiNode> {
    if !px.is_finite() || !py.is_finite() {
        return None;
    }
    layout.nodes.iter().rev().find(|n| {
        let interactive = matches!(
            n.kind,
            UiNodeKind::Button
                | UiNodeKind::Slider
                | UiNodeKind::Toggle
                | UiNodeKind::Dropdown
                | UiNodeKind::TextInput
        ) || n.action.is_some();
        let in_clip = match n.clip_rect {
            Some(c) => px >= c[0] && px <= c[0] + c[2] && py >= c[1] && py <= c[1] + c[3],
            None => true,
        };
        n.visible
            && interactive
            && in_clip
            && n.width > 0.0
            && n.height > 0.0
            && px >= n.x
            && px <= n.x + n.width
            && py >= n.y
            && py <= n.y + n.height
    })
}

/// Parses `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` (case-insensitive) into sRGB `[r, g, b, a]` in `0.0..=1.0`.
pub fn parse_hex_rgba(s: &str) -> Option<[f32; 4]> {
    let hex = s.trim().strip_prefix('#')?;
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let nibble = |b: u8| -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => unreachable!(),
        }
    };
    let bytes = hex.as_bytes();
    let to_f = |v: u8| v as f32 / 255.0;
    match bytes.len() {
        3 => Some([
            to_f(nibble(bytes[0]) * 17),
            to_f(nibble(bytes[1]) * 17),
            to_f(nibble(bytes[2]) * 17),
            1.0,
        ]),
        4 => Some([
            to_f(nibble(bytes[0]) * 17),
            to_f(nibble(bytes[1]) * 17),
            to_f(nibble(bytes[2]) * 17),
            to_f(nibble(bytes[3]) * 17),
        ]),
        6 => Some([
            to_f((nibble(bytes[0]) << 4) | nibble(bytes[1])),
            to_f((nibble(bytes[2]) << 4) | nibble(bytes[3])),
            to_f((nibble(bytes[4]) << 4) | nibble(bytes[5])),
            1.0,
        ]),
        8 => Some([
            to_f((nibble(bytes[0]) << 4) | nibble(bytes[1])),
            to_f((nibble(bytes[2]) << 4) | nibble(bytes[3])),
            to_f((nibble(bytes[4]) << 4) | nibble(bytes[5])),
            to_f((nibble(bytes[6]) << 4) | nibble(bytes[7])),
        ]),
        _ => None,
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * srgb_to_linear(rgb[0])
        + 0.7152 * srgb_to_linear(rgb[1])
        + 0.0722 * srgb_to_linear(rgb[2])
}

/// Computes the WCAG 2.1 contrast ratio `(L1 + 0.05) / (L2 + 0.05)` between sRGB foreground and background colors.
///
/// Semi-transparent foreground colors are alpha-composited over `bg` before luminance computation.
pub fn contrast_ratio(fg: [f32; 4], bg: [f32; 4]) -> f32 {
    let a = fg[3].clamp(0.0, 1.0);
    let eff_fg = [
        fg[0].clamp(0.0, 1.0) * a + bg[0].clamp(0.0, 1.0) * (1.0 - a),
        fg[1].clamp(0.0, 1.0) * a + bg[1].clamp(0.0, 1.0) * (1.0 - a),
        fg[2].clamp(0.0, 1.0) * a + bg[2].clamp(0.0, 1.0) * (1.0 - a),
    ];
    let eff_bg = [
        bg[0].clamp(0.0, 1.0),
        bg[1].clamp(0.0, 1.0),
        bg[2].clamp(0.0, 1.0),
    ];
    let l1 = relative_luminance(eff_fg);
    let l2 = relative_luminance(eff_bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proportional_glyph_metrics_distinguish_narrow_and_wide_text() {
        let (w_narrow, h_narrow) = measure_text_lines("iiii", 20.0);
        let (w_wide, h_wide) = measure_text_lines("WWWW", 20.0);
        assert!(
            w_narrow < w_wide,
            "expected 'iiii' ({w_narrow}) narrower than 'WWWW' ({w_wide})"
        );
        assert!((h_narrow - h_wide).abs() < 1e-4);
        assert!(w_narrow < 25.0);
        assert!(w_wide > 60.0);
        assert_eq!(glyph_advance_em('\t'), 0.0);
        assert!((glyph_advance_em(' ') - 0.203390).abs() < 1e-5);
    }
}
