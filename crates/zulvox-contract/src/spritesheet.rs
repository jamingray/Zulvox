//! Declarative 2D sprite sheet animation & flipbook contract (`*.spritesheet.json`, `v3.1.0`, `GAP-2D1`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_schema_version() -> u32 {
    crate::SCHEMA_VERSION
}

fn default_clip_fps() -> f32 {
    8.0
}

fn default_true() -> bool {
    true
}

/// Pixel-space rectangle selecting a single frame from a sprite sheet atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpriteFrameRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Deterministic event marker emitted when a sprite animation clip reaches `frame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpriteClipEvent {
    pub frame: u32,
    pub event: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// Named flipbook animation clip referencing frame indices in the parent [`SpriteSheetDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpriteAnimClip {
    pub name: String,
    pub frames: Vec<u32>,
    #[serde(default = "default_clip_fps")]
    pub fps: f32,
    #[serde(rename = "loop", default = "default_true")]
    pub looped: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<SpriteClipEvent>,
}

/// Reusable 2D sprite sheet animation document stored under `assets/**/*.spritesheet.json` (`"kind": "spritesheet"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpriteSheetDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    pub texture: String,
    #[serde(default)]
    pub sheet_width: u32,
    #[serde(default)]
    pub sheet_height: u32,
    #[serde(default)]
    pub frame_width: u32,
    #[serde(default)]
    pub frame_height: u32,
    #[serde(default)]
    pub columns: u32,
    #[serde(default)]
    pub rows: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frame_rects: Vec<SpriteFrameRect>,
    #[serde(default)]
    pub clips: Vec<SpriteAnimClip>,
}

impl SpriteSheetDocument {
    /// Returns the total addressable frame count in this sprite sheet.
    pub fn frame_count(&self) -> u32 {
        if !self.frame_rects.is_empty() {
            return self.frame_rects.len() as u32;
        }
        let cols = if self.columns > 0 {
            self.columns
        } else if self.frame_width > 0 && self.sheet_width > 0 {
            self.sheet_width / self.frame_width
        } else {
            0
        };
        let rows = if self.rows > 0 {
            self.rows
        } else if self.frame_height > 0 && self.sheet_height > 0 {
            self.sheet_height / self.frame_height
        } else {
            0
        };
        cols.saturating_mul(rows)
    }

    /// Computes normalized UV bounds `[u0, v0, u1, v1]` in `0..=1` for `frame_idx`.
    /// Uses explicit `frame_rects` when non-empty; otherwise computes grid cell bounds.
    pub fn frame_uv_rect(&self, frame_idx: u32) -> Option<[f32; 4]> {
        if !self.frame_rects.is_empty() {
            let rect = self.frame_rects.get(frame_idx as usize)?;
            if self.sheet_width == 0 || self.sheet_height == 0 || rect.w == 0 || rect.h == 0 {
                return None;
            }
            let sw = self.sheet_width as f32;
            let sh = self.sheet_height as f32;
            let u0 = rect.x as f32 / sw;
            let v0 = rect.y as f32 / sh;
            let u1 = (rect.x + rect.w) as f32 / sw;
            let v1 = (rect.y + rect.h) as f32 / sh;
            return Some([u0, v0, u1, v1]);
        }
        let cols = if self.columns > 0 {
            self.columns
        } else if self.frame_width > 0 && self.sheet_width > 0 {
            self.sheet_width / self.frame_width
        } else {
            return None;
        };
        let rows = if self.rows > 0 {
            self.rows
        } else if self.frame_height > 0 && self.sheet_height > 0 {
            self.sheet_height / self.frame_height
        } else {
            return None;
        };
        if cols == 0 || rows == 0 || frame_idx >= cols.saturating_mul(rows) {
            return None;
        }
        let col = frame_idx % cols;
        let row = frame_idx / cols;
        let inv_w = 1.0 / (cols as f32);
        let inv_h = 1.0 / (rows as f32);
        Some([
            col as f32 * inv_w,
            row as f32 * inv_h,
            (col + 1) as f32 * inv_w,
            (row + 1) as f32 * inv_h,
        ])
    }
}

/// Parses a canonical `*.spritesheet.json` document.
pub fn parse_spritesheet_json(input: &str) -> Result<SpriteSheetDocument, serde_json::Error> {
    serde_json::from_str(input)
}
