//! Interactive 3D Terrain sculpt & 2D TileMap brush painters committing atomic revisions (`v2.4.0`).

use egui::{Align, Layout, RichText, Slider, Ui};
use zulvox_contract::{TerrainComponent, TerrainOp, TerrainSplatBrushOp, TilemapComponent};

use crate::theme::{ACCENT, AMBER, FONT_SM, FONT_XS, GREEN, TEXT_MUTED, toolbar_toggle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewportToolMode {
    SelectGizmo,
    TerrainBrush,
    TilemapBrush,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainBrushKind {
    Raise,
    Lower,
    Flatten,
    Smooth,
    Splat0,
    Splat1,
    Splat2,
    Splat3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PainterState {
    pub tool_mode: ViewportToolMode,
    pub terrain_brush: TerrainBrushKind,
    pub terrain_radius: f32,
    pub terrain_strength: f32,
    pub terrain_flatten_height: f32,
    pub tilemap_layer_index: usize,
    pub tilemap_glyph: char,
    pub tilemap_erase: bool,
}

impl Default for PainterState {
    fn default() -> Self {
        Self {
            tool_mode: ViewportToolMode::SelectGizmo,
            terrain_brush: TerrainBrushKind::Raise,
            terrain_radius: 4.0,
            terrain_strength: 0.6,
            terrain_flatten_height: 0.0,
            tilemap_layer_index: 0,
            tilemap_glyph: '#',
            tilemap_erase: false,
        }
    }
}

/// Appends one atomic procedural sculpt op to `terrain` centered at entity-local `local_xz`.
pub fn apply_terrain_brush_op(
    terrain: &mut TerrainComponent,
    local_xz: [f32; 2],
    state: &PainterState,
) -> bool {
    let radius = state.terrain_radius.clamp(0.5, 64.0);
    let strength = state.terrain_strength.clamp(0.05, 8.0);
    let half_x = (terrain.size[0].max(1.0)) * 0.5;
    let half_z = (terrain.size[1].max(1.0)) * 0.5;
    if local_xz[0].abs() > half_x + radius || local_xz[1].abs() > half_z + radius {
        return false;
    }
    match state.terrain_brush {
        TerrainBrushKind::Splat0
        | TerrainBrushKind::Splat1
        | TerrainBrushKind::Splat2
        | TerrainBrushKind::Splat3 => {
            let layer = match state.terrain_brush {
                TerrainBrushKind::Splat0 => 0,
                TerrainBrushKind::Splat1 => 1,
                TerrainBrushKind::Splat2 => 2,
                TerrainBrushKind::Splat3 => 3,
                _ => 0,
            };
            terrain.splat_ops.push(TerrainSplatBrushOp {
                x: local_xz[0],
                z: local_xz[1],
                radius,
                layer,
                strength: (strength / 4.0).clamp(0.05, 1.0),
                falloff: 1.5,
            });
            return true;
        }
        _ => {}
    }
    let op = match state.terrain_brush {
        TerrainBrushKind::Raise => TerrainOp::RaiseLower {
            x: local_xz[0],
            z: local_xz[1],
            radius,
            delta: strength,
            falloff: 1.5,
        },
        TerrainBrushKind::Lower => TerrainOp::RaiseLower {
            x: local_xz[0],
            z: local_xz[1],
            radius,
            delta: -strength,
            falloff: 1.5,
        },
        TerrainBrushKind::Flatten => TerrainOp::Flatten {
            x: local_xz[0],
            z: local_xz[1],
            radius,
            target_height: state.terrain_flatten_height,
            blend: 0.85,
        },
        TerrainBrushKind::Smooth => TerrainOp::Smooth {
            iterations: 2,
            x: local_xz[0],
            z: local_xz[1],
            radius,
        },
        TerrainBrushKind::Splat0
        | TerrainBrushKind::Splat1
        | TerrainBrushKind::Splat2
        | TerrainBrushKind::Splat3 => unreachable!(),
    };
    terrain.ops.push(op);
    true
}

/// Paints or erases one tile cell in `tilemap.layers[state.tilemap_layer_index]` from entity-local `local_xy`.
/// Rows are indexed top-to-bottom (`row = 0` is top), matching `zulvox-sim` and `zulvox-render`.
pub fn apply_tilemap_brush_cell(
    tilemap: &mut TilemapComponent,
    local_xy: [f32; 2],
    state: &PainterState,
) -> bool {
    let Some(layer) = tilemap.layers.get_mut(state.tilemap_layer_index) else {
        return false;
    };
    if layer.rows.is_empty() {
        return false;
    }
    let cw = tilemap.cell_size[0].max(0.05);
    let ch = tilemap.cell_size[1].max(0.05);
    let rows = layer.rows.len();
    let cols = layer
        .rows
        .iter()
        .map(|r| r.chars().count())
        .max()
        .unwrap_or(0);
    if cols == 0 {
        return false;
    }
    let ox = -(cols as f32 * cw) * 0.5;
    let oy = -(rows as f32 * ch) * 0.5;
    let col_f = ((local_xy[0] - ox) / cw).floor();
    let row_from_bottom = ((local_xy[1] - oy) / ch).floor();
    if col_f < 0.0 || row_from_bottom < 0.0 {
        return false;
    }
    let col = col_f as usize;
    let rb = row_from_bottom as usize;
    if col >= cols || rb >= rows {
        return false;
    }
    let row = rows - 1 - rb;
    let target_ch = if state.tilemap_erase {
        '.'
    } else {
        state.tilemap_glyph
    };
    let mut chars: Vec<char> = layer.rows[row].chars().collect();
    if chars.len() < cols {
        chars.resize(cols, '.');
    }
    if chars[col] == target_ch {
        return false;
    }
    chars[col] = target_ch;
    layer.rows[row] = chars.into_iter().collect();
    true
}

pub fn draw_painter_toolbar(ui: &mut Ui, state: &mut PainterState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Tool:").color(TEXT_MUTED).size(FONT_XS));
        if toolbar_toggle(
            ui,
            "Select",
            state.tool_mode == ViewportToolMode::SelectGizmo,
            ACCENT,
        ) {
            state.tool_mode = ViewportToolMode::SelectGizmo;
        }
        if toolbar_toggle(
            ui,
            "Terrain Brush",
            state.tool_mode == ViewportToolMode::TerrainBrush,
            GREEN,
        ) {
            state.tool_mode = ViewportToolMode::TerrainBrush;
        }
        if toolbar_toggle(
            ui,
            "TileMap Brush",
            state.tool_mode == ViewportToolMode::TilemapBrush,
            AMBER,
        ) {
            state.tool_mode = ViewportToolMode::TilemapBrush;
        }

        match state.tool_mode {
            ViewportToolMode::TerrainBrush => {
                ui.separator();
                for (kind, label) in [
                    (TerrainBrushKind::Raise, "Raise"),
                    (TerrainBrushKind::Lower, "Lower"),
                    (TerrainBrushKind::Flatten, "Flatten"),
                    (TerrainBrushKind::Smooth, "Smooth"),
                    (TerrainBrushKind::Splat0, "Splat 0"),
                    (TerrainBrushKind::Splat1, "Splat 1"),
                    (TerrainBrushKind::Splat2, "Splat 2"),
                    (TerrainBrushKind::Splat3, "Splat 3"),
                ] {
                    if toolbar_toggle(ui, label, state.terrain_brush == kind, GREEN) {
                        state.terrain_brush = kind;
                    }
                }
                ui.add(
                    Slider::new(&mut state.terrain_radius, 0.5..=24.0)
                        .text("R")
                        .fixed_decimals(1),
                );
                ui.add(
                    Slider::new(&mut state.terrain_strength, 0.1..=4.0)
                        .text("Str")
                        .fixed_decimals(2),
                );
            }
            ViewportToolMode::TilemapBrush => {
                ui.separator();
                ui.label(RichText::new("Glyph:").color(TEXT_MUTED).size(FONT_XS));
                for (lbl, g) in [
                    ("#", '#'),
                    ("=", '='),
                    ("T", 'T'),
                    ("B", 'B'),
                    (".", '.'),
                    ("SP", ' '),
                ] {
                    let active = !state.tilemap_erase && state.tilemap_glyph == g;
                    if toolbar_toggle(ui, lbl, active, AMBER) {
                        state.tilemap_erase = false;
                        state.tilemap_glyph = g;
                    }
                }
                if toolbar_toggle(ui, "Erase", state.tilemap_erase, AMBER) {
                    state.tilemap_erase = !state.tilemap_erase;
                }
                ui.label(RichText::new("Layer:").color(TEXT_MUTED).size(FONT_XS));
                ui.add(egui::DragValue::new(&mut state.tilemap_layer_index).range(0..=16));
            }
            ViewportToolMode::SelectGizmo => {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new("Click entity to select | Ctrl+Z/Y Undo/Redo")
                            .color(TEXT_MUTED)
                            .size(FONT_SM),
                    );
                });
            }
        }
    });
}
