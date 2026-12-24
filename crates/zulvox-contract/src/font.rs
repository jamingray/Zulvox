//! Custom and bitmap font manifest contracts (`*.font.json`, `v3.4.0`, `GAP-1`).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_first_char() -> u32 {
    32
}

fn default_char_count() -> u32 {
    95
}

/// Per-glyph pixel metrics and atlas rectangle inside a [`FontDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FontGlyphEntry {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub x_offset: f32,
    #[serde(default)]
    pub y_offset: f32,
    pub x_advance: f32,
}

/// Fixed-cell monospaced bitmap font grid layout inside a [`FontDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BitmapFontGrid {
    pub cell_width: u32,
    pub cell_height: u32,
    pub cols: u32,
    #[serde(default = "default_first_char")]
    pub first_char: u32,
    #[serde(default = "default_char_count")]
    pub char_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advance_px: Option<f32>,
}

/// Canonical `*.font.json` bitmap/atlas font descriptor (`v3.4.0`, `GAP-1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FontDocument {
    pub schema_version: u32,
    /// Texture asset key in `scene.assets` or project-relative image path.
    pub texture: String,
    pub line_height: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_size: Option<f32>,
    #[serde(default)]
    pub anti_alias: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<BitmapFontGrid>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub glyphs: BTreeMap<String, FontGlyphEntry>,
}

/// Parses a `*.font.json` document strictly (rejects unknown fields and invalid types).
pub fn parse_font_json(input: &str) -> Result<FontDocument, serde_json::Error> {
    serde_json::from_str(input)
}
