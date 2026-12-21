//! Declarative UI tree layout, binding resolution, and UI critic for Zulvox (Milestone 4).

pub mod critic;
pub mod layout;

pub use critic::{DEFAULT_VIEWPORTS, UiAuditFinding, audit_ui_layout};
pub use layout::{
    CHAR_WIDTH_FACTOR, ComputedUiNode, DEFAULT_FONT_SIZE, LINE_HEIGHT_FACTOR, UiError,
    UiLayoutResult, contrast_ratio, hit_test_ui, layout_ui, parse_hex_rgba,
};
