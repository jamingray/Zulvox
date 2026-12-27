//! Declarative UI tree layout, binding resolution, UI critic, CSS stylesheet parser,
//! and TSX-to-`UiDocument` compiler for Zulvox.

use thiserror::Error;

pub mod critic;
pub mod css;
pub mod focus;
pub mod layout;
pub mod text;
pub mod tsx;

pub use critic::{
    DEFAULT_VIEWPORTS, UiAuditFinding, audit_ui_layout, audit_ui_layout_with_options,
    audit_ui_localized_catalogs, audit_ui_stress_locales, audit_ui_translations_from_dir,
    build_i18n_stress_catalogs,
};
pub use css::{CssRule, CssSelector, Stylesheet, parse_stylesheet, resolve_node_style};
pub use focus::{
    AccessibilitySettings, SETTINGS_ACCESSIBILITY_KEY, UiFocusNavDir, UiFocusState,
    focusable_nodes, is_node_focusable, move_focus,
};
pub use layout::{
    CHAR_WIDTH_FACTOR, ComputedUiNode, DEFAULT_FONT_SIZE, LINE_HEIGHT_FACTOR, UiError,
    UiFontMetrics, UiLayoutOptions, UiLayoutResult, contrast_ratio, hit_test_ui, layout_ui,
    layout_ui_with_options, measure_text_lines, measure_text_lines_with_options, parse_hex_rgba,
};
pub use text::{
    ImeApplyOutcome, ImeEvent, ShapedGlyph, ShapedLine, ShapedText, TextDirection, TextEditState,
    builtin_glyph_advance_em, caret_x_in_shaped_line, clamp_to_grapheme_boundary,
    grapheme_boundaries, grapheme_clusters, grapheme_count, is_arabic_char, is_cjk_or_wide_char,
    next_grapheme, prev_grapheme, shape_and_measure_text, shape_and_measure_text_with_provider,
    shape_arabic_logical,
};
pub use tsx::{ZULVOX_UI_DTS, compile_tsx_ui, render_ui_dts};

/// Errors produced when parsing CSS stylesheets or compiling TSX UI documents.
#[derive(Debug, Error)]
pub enum TsxUiError {
    #[error("CSS syntax error: {0}")]
    CssSyntax(String),
    #[error("TSX syntax error: {0}")]
    TsxSyntax(String),
    #[error("no JSX root element found in TSX source")]
    NoJsxRoot,
    #[error("unknown JSX tag '{tag}'")]
    UnknownTag { tag: String },
    #[error("invalid JSX attribute '{name}' on <{tag}>: {reason}")]
    InvalidAttribute {
        tag: String,
        name: String,
        reason: String,
    },
}
