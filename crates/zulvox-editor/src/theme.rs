//! Shared studio theme palette, styling helpers, and reusable inspector widgets for Zulvox Editor.

use std::ops::RangeInclusive;

use egui::{Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, Stroke, Ui, Vec2};
use zulvox_contract::RuleSeverity;

// Palette (sRGB exact studio theme).
pub const BG_WINDOW: Color32 = Color32::from_rgb(0x0b, 0x11, 0x20); // #0b1120
pub const BG_PANEL: Color32 = Color32::from_rgb(0x0f, 0x17, 0x2a); // #0f172a
pub const BG_CARD: Color32 = Color32::from_rgb(0x1e, 0x29, 0x3b); // #1e293b
pub const BG_CARD_ALT: Color32 = Color32::from_rgb(0x15, 0x1f, 0x32);
pub const BG_INPUT: Color32 = Color32::from_rgb(0x09, 0x0f, 0x1d);
pub const BORDER: Color32 = Color32::from_rgb(0x33, 0x41, 0x55); // #334155
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x23, 0x30, 0x44);
pub const ACCENT: Color32 = Color32::from_rgb(0x38, 0xbd, 0xf8); // #38bdf8
pub const ACCENT_DIM: Color32 = Color32::from_rgb(0x0c, 0x4a, 0x6e);
pub const AMBER: Color32 = Color32::from_rgb(0xf5, 0x9e, 0x0b); // #f59e0b
pub const GREEN: Color32 = Color32::from_rgb(0x22, 0xc5, 0x5e); // #22c55e
pub const GREEN_BG: Color32 = Color32::from_rgb(0x05, 0x2e, 0x16);
pub const RED: Color32 = Color32::from_rgb(0xef, 0x44, 0x44); // #ef4444
pub const RED_BG: Color32 = Color32::from_rgb(0x45, 0x0a, 0x0a);
pub const YELLOW: Color32 = Color32::from_rgb(0xfa, 0xcc, 0x15); // #facc15
pub const BLUE: Color32 = Color32::from_rgb(0x3b, 0x82, 0xf6); // #3b82f6
pub const PURPLE: Color32 = Color32::from_rgb(0xa8, 0x55, 0xf7);
pub const TEAL: Color32 = Color32::from_rgb(0x2d, 0xd4, 0xbf);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xe2, 0xe8, 0xf0);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x94, 0xa3, 0xb8);
pub const TEXT_DIM: Color32 = Color32::from_rgb(0x64, 0x74, 0x8b);

pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_WINDOW;
    visuals.panel_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_INPUT;
    visuals.faint_bg_color = BG_CARD_ALT;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = ACCENT_DIM;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    visuals.window_stroke = Stroke::new(1.0, BORDER);
    visuals.window_corner_radius = CornerRadius::same(6);

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    visuals.widgets.inactive.bg_fill = BG_CARD;
    visuals.widgets.inactive.weak_bg_fill = BG_CARD;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x27, 0x35, 0x4d);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x27, 0x35, 0x4d);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);

    visuals.widgets.active.bg_fill = ACCENT_DIM;
    visuals.widgets.active.weak_bg_fill = ACCENT_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);

    ctx.set_visuals(visuals);
    ctx.global_style_mut(|style| {
        style.spacing.item_spacing = Vec2::new(6.0, 5.0);
        style.spacing.button_padding = Vec2::new(8.0, 4.0);
        style.spacing.interact_size.y = 22.0;
    });
}

pub fn actor_style(actor: &str) -> (Color32, Color32) {
    if actor.contains("human") || actor.contains("editor") {
        (Color32::from_rgb(0x45, 0x1a, 0x03), AMBER)
    } else if actor.contains("agent") || actor.contains("mcp") {
        (ACCENT_DIM, ACCENT)
    } else {
        (BG_INPUT, TEXT_MUTED)
    }
}

pub fn component_badge(key: &str) -> (&'static str, Color32) {
    match key {
        "camera" => ("CAM", Color32::from_rgb(0x60, 0xa5, 0xfa)),
        "light" => ("LGT", YELLOW),
        "terrain" => ("TER", GREEN),
        "animator" => ("ANM", PURPLE),
        "navAgent" => ("NAV", TEAL),
        "vfx" => ("VFX", Color32::from_rgb(0xfb, 0x92, 0x3c)),
        "script" => ("SCR", Color32::from_rgb(0xf4, 0x72, 0xb6)),
        "hud" => ("UI", ACCENT),
        "mesh" => ("MSH", Color32::from_rgb(0x94, 0xa3, 0xb8)),
        "sprite" => ("SPR", Color32::from_rgb(0x94, 0xa3, 0xb8)),
        "tilemap" => ("MAP", GREEN),
        "collider" => ("COL", Color32::from_rgb(0x34, 0xd3, 0x99)),
        "rigidbody" => ("RB", Color32::from_rgb(0x81, 0x8c, 0xf8)),
        "controller" => ("CTL", ACCENT),
        "audio" => ("AUD", Color32::from_rgb(0xc0, 0x84, 0xfc)),
        "goal" => ("GOL", AMBER),
        "spawn" => ("SPN", Color32::from_rgb(0x4a, 0xde, 0x80)),
        "trigger" => ("TRG", Color32::from_rgb(0xfb, 0xbf, 0x24)),
        _ => ("CMP", TEXT_MUTED),
    }
}

pub fn toolbar_toggle(ui: &mut Ui, label: &str, active: bool, accent: Color32) -> bool {
    let bg = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 44)
    } else {
        BG_CARD
    };
    let stroke = Stroke::new(1.0, if active { accent } else { BORDER });
    let fg = if active { Color32::WHITE } else { TEXT_MUTED };
    ui.add(
        egui::Button::new(RichText::new(label).color(fg).size(11.0))
            .fill(bg)
            .stroke(stroke),
    )
    .clicked()
}

pub fn pill(ui: &mut Ui, text: &str, bg: Color32, border: Color32, fg: Color32) {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(RichText::new(text).color(fg).monospace().size(9.5))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
        });
}

pub fn pill_with_tooltip(
    ui: &mut Ui,
    text: &str,
    bg: Color32,
    border: Color32,
    fg: Color32,
    tooltip: &str,
) {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(RichText::new(text).color(fg).monospace().size(9.5))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
        })
        .response
        .on_hover_text(tooltip);
}

pub fn pill_button(ui: &mut Ui, text: &str, bg: Color32, border: Color32, fg: Color32) -> bool {
    ui.add(
        egui::Button::new(RichText::new(text).color(fg).monospace().size(10.5))
            .fill(bg)
            .stroke(Stroke::new(1.0, border)),
    )
    .clicked()
}

pub fn card_frame(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(BG_CARD_ALT)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui);
        });
}

pub fn vec3_grid_row(ui: &mut Ui, label: &str, vals: &mut [f32; 3], speed: f64) -> bool {
    let mut changed = false;
    ui.label(RichText::new(label).color(TEXT_MUTED).size(10.5));
    let axis_colors = [RED, GREEN, BLUE];
    let axis_names = ["X", "Y", "Z"];
    for i in 0..3 {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.label(
                RichText::new(axis_names[i])
                    .color(axis_colors[i])
                    .strong()
                    .size(10.0),
            );
            if vals[i] == 0.0 {
                vals[i] = 0.0;
            }
            let resp = ui.add_sized(
                Vec2::new(44.0, 19.0),
                egui::DragValue::new(&mut vals[i])
                    .speed(speed)
                    .max_decimals(2),
            );
            changed |= resp.changed();
        });
    }
    ui.end_row();
    changed
}

pub fn finding_row(ui: &mut Ui, code: &str, severity: RuleSeverity, msg: &str) {
    let (tag, bg, col) = match severity {
        RuleSeverity::Error => ("ERR", RED_BG, RED),
        RuleSeverity::Warning => ("WRN", Color32::from_rgb(0x42, 0x20, 0x06), YELLOW),
        RuleSeverity::Info => ("INF", ACCENT_DIM, ACCENT),
    };
    ui.horizontal_wrapped(|ui| {
        pill(ui, tag, bg, col, col);
        ui.label(RichText::new(code).monospace().color(col).size(10.5));
        ui.label(RichText::new(msg).color(TEXT_PRIMARY).size(10.5));
    });
}

/// Parses `#rrggbb` or `#rrggbbaa` into an opaque/alpha `Color32`, falling back to white.
pub fn parse_hex_color32(hex: &str) -> Color32 {
    let s = hex.trim().trim_start_matches('#');
    match s.len() {
        6 => {
            let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(255);
            let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(255);
            let b = u8::from_str_radix(&s[4..6], 16).unwrap_or(255);
            Color32::from_rgb(r, g, b)
        }
        8 => {
            let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(255);
            let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(255);
            let b = u8::from_str_radix(&s[4..6], 16).unwrap_or(255);
            let a = u8::from_str_radix(&s[6..8], 16).unwrap_or(255);
            Color32::from_rgba_unmultiplied(r, g, b, a)
        }
        _ => Color32::WHITE,
    }
}

/// Formats an RGB `Color32` as lowercase `#rrggbb`.
pub fn color32_to_hex(c: Color32) -> String {
    format!("#{:02x}{:02x}{:02x}", c.r(), c.g(), c.b())
}

pub fn hex_color_row(ui: &mut Ui, label: &str, hex: &mut String) -> bool {
    let mut changed = false;
    let mut col = parse_hex_color32(hex);
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).color(TEXT_MUTED).size(10.5));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(hex.as_str())
                    .monospace()
                    .color(TEXT_PRIMARY)
                    .size(10.0),
            );
            if ui.color_edit_button_srgba(&mut col).changed() {
                *hex = color32_to_hex(col);
                changed = true;
            }
        });
    });
    changed
}

pub fn opt_hex_color_row(
    ui: &mut Ui,
    label: &str,
    hex: &mut Option<String>,
    default_hex: &str,
) -> bool {
    let mut changed = false;
    let mut enabled = hex.is_some();
    ui.horizontal(|ui| {
        if ui
            .checkbox(
                &mut enabled,
                RichText::new(label).color(TEXT_MUTED).size(10.5),
            )
            .changed()
        {
            if enabled {
                *hex = Some(default_hex.to_string());
            } else {
                *hex = None;
            }
            changed = true;
        }
        if let Some(val) = hex {
            let mut col = parse_hex_color32(val);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(val.as_str())
                        .monospace()
                        .color(TEXT_PRIMARY)
                        .size(10.0),
                );
                if ui.color_edit_button_srgba(&mut col).changed() {
                    *val = color32_to_hex(col);
                    changed = true;
                }
            });
        }
    });
    changed
}

pub fn slider_f32_row(ui: &mut Ui, label: &str, val: &mut f32, range: RangeInclusive<f32>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add(
            egui::Label::new(RichText::new(label).color(TEXT_MUTED).size(10.5))
                .wrap_mode(egui::TextWrapMode::Extend),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let speed = ((*range.end() - *range.start()).abs() / 200.0).max(0.001) as f64;
            changed |= ui
                .add_sized(
                    Vec2::new(42.0, 18.0),
                    egui::DragValue::new(val)
                        .range(range.clone())
                        .speed(speed)
                        .max_decimals(2),
                )
                .changed();
            let rail_w = (ui.available_width() - 6.0).clamp(32.0, 96.0);
            ui.spacing_mut().slider_width = rail_w;
            changed |= ui
                .add(egui::Slider::new(val, range).show_value(false))
                .changed();
        });
    });
    changed
}

pub fn opt_slider_f32_row(
    ui: &mut Ui,
    label: &str,
    val: &mut Option<f32>,
    default_val: f32,
    range: RangeInclusive<f32>,
) -> bool {
    let mut changed = false;
    let mut enabled = val.is_some();
    ui.horizontal(|ui| {
        if ui
            .checkbox(
                &mut enabled,
                RichText::new(label).color(TEXT_MUTED).size(10.5),
            )
            .changed()
        {
            *val = enabled.then_some(default_val);
            changed = true;
        }
        if let Some(v) = val {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let speed = ((*range.end() - *range.start()).abs() / 200.0).max(0.001) as f64;
                changed |= ui
                    .add_sized(
                        Vec2::new(42.0, 18.0),
                        egui::DragValue::new(v)
                            .range(range.clone())
                            .speed(speed)
                            .max_decimals(2),
                    )
                    .changed();
                let rail_w = (ui.available_width() - 6.0).clamp(32.0, 92.0);
                ui.spacing_mut().slider_width = rail_w;
                changed |= ui
                    .add(egui::Slider::new(v, range).show_value(false))
                    .changed();
            });
        }
    });
    changed
}

pub fn slider_u32_row(ui: &mut Ui, label: &str, val: &mut u32, range: RangeInclusive<u32>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add(
            egui::Label::new(RichText::new(label).color(TEXT_MUTED).size(10.5))
                .wrap_mode(egui::TextWrapMode::Extend),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed |= ui
                .add_sized(
                    Vec2::new(42.0, 18.0),
                    egui::DragValue::new(val).range(range.clone()).speed(0.1),
                )
                .changed();
            let rail_w = (ui.available_width() - 6.0).clamp(32.0, 96.0);
            ui.spacing_mut().slider_width = rail_w;
            changed |= ui
                .add(egui::Slider::new(val, range).show_value(false))
                .changed();
        });
    });
    changed
}
