//! Multi-track Sequence Timeline dock for `*.seq.json` assets (`v3.4.0`, `GAP-E4`).

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use serde_json::{Value, json};

use crate::theme::{
    ACCENT, AMBER, BG_BASE, BG_CARD, BORDER_SUBTLE, FONT_SM, FONT_XS, GREEN, PURPLE, RED, TEAL,
    TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};

#[derive(Debug, Clone)]
pub struct TimelineState {
    pub rel_path: Option<String>,
    pub raw_json: Option<Value>,
    pub duration_s: f32,
    pub playhead_s: f32,
    pub playing: bool,
    pub selected_track: usize,
    pub dirty: bool,
    pub status_msg: Option<(String, bool)>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            rel_path: None,
            raw_json: None,
            duration_s: 4.0,
            playhead_s: 0.0,
            playing: false,
            selected_track: 0,
            dirty: false,
            status_msg: None,
        }
    }
}

impl TimelineState {
    pub fn load_json(&mut self, rel_path: &str, json_text: &str) -> Result<(), String> {
        let val: Value = serde_json::from_str(json_text)
            .map_err(|e| format!("failed to parse sequence '{rel_path}': {e}"))?;
        let duration_s = val
            .get("durationS")
            .and_then(Value::as_f64)
            .unwrap_or(4.0)
            .max(0.1) as f32;
        self.rel_path = Some(rel_path.to_string());
        self.raw_json = Some(val);
        self.duration_s = duration_s;
        self.playhead_s = 0.0;
        self.playing = false;
        self.selected_track = 0;
        self.dirty = false;
        self.status_msg = Some((format!("Loaded {rel_path}"), false));
        Ok(())
    }

    pub fn advance(&mut self, dt_s: f32) {
        if !self.playing || self.raw_json.is_none() {
            return;
        }
        let looping = self
            .raw_json
            .as_ref()
            .and_then(|v| v.get("loop"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        self.playhead_s += dt_s;
        if self.playhead_s >= self.duration_s {
            if looping {
                self.playhead_s %= self.duration_s;
            } else {
                self.playhead_s = self.duration_s;
                self.playing = false;
            }
        }
    }

    pub fn add_keyframe_at_playhead(&mut self) -> Result<usize, String> {
        let Some(raw) = self.raw_json.as_mut() else {
            return Err("no sequence loaded".to_string());
        };
        let tracks = raw
            .get_mut("tracks")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| "sequence missing tracks array".to_string())?;
        if tracks.is_empty() {
            tracks.push(json!({
                "targetEntity": "entity",
                "property": "position",
                "keyframes": []
            }));
            self.selected_track = 0;
        }
        let idx = self.selected_track.min(tracks.len() - 1);
        let prop = tracks[idx]
            .get("property")
            .and_then(Value::as_str)
            .unwrap_or("position")
            .to_string();
        let kfs = tracks[idx]
            .as_object_mut()
            .ok_or_else(|| "track must be object".to_string())?
            .entry("keyframes")
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .ok_or_else(|| "keyframes must be array".to_string())?;

        let sample = if prop == "position" {
            json!({
                "timeS": (self.playhead_s as f64 * 100.0).round() / 100.0,
                "vec3": [0.0, 0.0, 0.0],
                "easing": "linear"
            })
        } else {
            json!({
                "timeS": (self.playhead_s as f64 * 100.0).round() / 100.0,
                "scalar": 1.0,
                "easing": "linear"
            })
        };
        kfs.push(sample);
        kfs.sort_by(|a, b| {
            let ta = a.get("timeS").and_then(Value::as_f64).unwrap_or(0.0);
            let tb = b.get("timeS").and_then(Value::as_f64).unwrap_or(0.0);
            ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
        });
        let count = kfs.len();
        self.dirty = true;
        self.status_msg = Some((format!("Added key @ {:.2}s", self.playhead_s), false));
        Ok(count)
    }

    pub fn delete_nearest_keyframe(&mut self) -> Result<bool, String> {
        let Some(raw) = self.raw_json.as_mut() else {
            return Err("no sequence loaded".to_string());
        };
        let Some(tracks) = raw.get_mut("tracks").and_then(Value::as_array_mut) else {
            return Ok(false);
        };
        if tracks.is_empty() {
            return Ok(false);
        }
        let idx = self.selected_track.min(tracks.len() - 1);
        let Some(kfs) = tracks[idx]
            .get_mut("keyframes")
            .and_then(Value::as_array_mut)
        else {
            return Ok(false);
        };
        if kfs.is_empty() {
            return Ok(false);
        }
        let mut best_i = 0;
        let mut best_d = f32::MAX;
        for (i, kf) in kfs.iter().enumerate() {
            let t = kf.get("timeS").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            let d = (t - self.playhead_s).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        kfs.remove(best_i);
        self.dirty = true;
        self.status_msg = Some((format!("Deleted keyframe #{best_i}"), false));
        Ok(true)
    }

    pub fn serialize_pretty(&self) -> Result<String, String> {
        let Some(raw) = self.raw_json.as_ref() else {
            return Err("no sequence loaded".to_string());
        };
        let mut out = serde_json::to_string_pretty(raw).map_err(|e| format!("{e}"))?;
        out.push('\n');
        Ok(out)
    }

    pub fn draw(&mut self, ui: &mut Ui) -> Option<(String, String)> {
        let mut save_request: Option<(String, String)> = None;
        let mut do_add = false;
        let mut do_del = false;

        ui.horizontal(|ui| {
            if let Some(ref rel) = self.rel_path {
                ui.label(
                    RichText::new(format!("Timeline: {rel}"))
                        .color(TEXT_PRIMARY)
                        .strong()
                        .size(FONT_SM),
                );
                if self.dirty {
                    ui.label(RichText::new("● modified").color(AMBER).size(FONT_XS));
                }
                let play_lbl = if self.playing { "Pause" } else { "Play" };
                if ui.small_button(play_lbl).clicked() {
                    self.playing = !self.playing;
                }
                if ui.small_button("Stop").clicked() {
                    self.playing = false;
                    self.playhead_s = 0.0;
                }
                ui.label(
                    RichText::new(format!("{:.2}s / {:.2}s", self.playhead_s, self.duration_s))
                        .monospace()
                        .color(ACCENT)
                        .size(FONT_XS),
                );
                if ui.small_button("+ Key").clicked() {
                    do_add = true;
                }
                if ui.small_button("- Key").clicked() {
                    do_del = true;
                }
                if ui
                    .small_button(RichText::new("Save").color(GREEN))
                    .clicked()
                    && let Ok(txt) = self.serialize_pretty()
                {
                    save_request = Some((rel.clone(), txt));
                }
            } else {
                ui.label(
                    RichText::new(
                        "Select a .seq.json asset in Assets & Prefabs and click Timeline.",
                    )
                    .color(TEXT_MUTED)
                    .size(FONT_SM),
                );
            }
            if let Some((ref msg, is_err)) = self.status_msg {
                ui.label(
                    RichText::new(msg)
                        .color(if is_err { RED } else { TEXT_DIM })
                        .size(FONT_XS),
                );
            }
        });

        if do_add && let Err(e) = self.add_keyframe_at_playhead() {
            self.status_msg = Some((e, true));
        }
        if do_del && let Err(e) = self.delete_nearest_keyframe() {
            self.status_msg = Some((e, true));
        }

        let Some(ref raw) = self.raw_json else {
            return save_request;
        };

        let tracks = raw
            .get("tracks")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let events = raw
            .get("events")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        let lane_h = 26.0;
        let label_w = 180.0;
        let rows = (tracks.len() + 1).max(2);
        let avail = ui.available_size();
        let size = Vec2::new(avail.x.max(240.0), (rows as f32 * lane_h + 26.0).max(96.0));
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, BG_BASE);
        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );

        let ruler_min_x = rect.min.x + label_w;
        let ruler_w = (rect.max.x - ruler_min_x - 10.0).max(40.0);
        if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
            && pos.x >= ruler_min_x
        {
            let t = ((pos.x - ruler_min_x) / ruler_w).clamp(0.0, 1.0);
            self.playhead_s = t * self.duration_s;
        }

        // Time ruler header.
        let header_rect = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.min.y + 22.0));
        painter.rect_filled(header_rect, CornerRadius::ZERO, BG_CARD);
        painter.text(
            rect.min + Vec2::new(8.0, 11.0),
            egui::Align2::LEFT_CENTER,
            "Track",
            egui::FontId::proportional(10.5),
            TEXT_MUTED,
        );
        let tick_steps = 8;
        for i in 0..=tick_steps {
            let frac = i as f32 / tick_steps as f32;
            let tx = ruler_min_x + frac * ruler_w;
            painter.line_segment(
                [Pos2::new(tx, rect.min.y + 4.0), Pos2::new(tx, rect.max.y)],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 24)),
            );
            painter.text(
                Pos2::new(tx + 2.0, rect.min.y + 11.0),
                egui::Align2::LEFT_CENTER,
                format!("{:.1}s", frac * self.duration_s),
                egui::FontId::monospace(9.0),
                TEXT_DIM,
            );
        }

        // Track lanes.
        for (idx, tr) in tracks.iter().enumerate() {
            let y0 = rect.min.y + 24.0 + idx as f32 * lane_h;
            let lrect = Rect::from_min_max(
                Pos2::new(rect.min.x + 2.0, y0),
                Pos2::new(rect.max.x - 2.0, y0 + lane_h - 2.0),
            );
            if resp.clicked()
                && let Some(pos) = resp.interact_pointer_pos()
                && lrect.contains(pos)
            {
                self.selected_track = idx;
            }
            if idx == self.selected_track {
                painter.rect_filled(
                    lrect,
                    2.0,
                    Color32::from_rgba_unmultiplied(56, 189, 248, 22),
                );
            }
            let tgt = tr
                .get("targetEntity")
                .and_then(Value::as_str)
                .unwrap_or("?");
            let prop = tr.get("property").and_then(Value::as_str).unwrap_or("?");
            painter.text(
                Pos2::new(rect.min.x + 8.0, y0 + lane_h * 0.5 - 1.0),
                egui::Align2::LEFT_CENTER,
                format!("{tgt}.{prop}"),
                egui::FontId::monospace(10.0),
                if idx == self.selected_track {
                    ACCENT
                } else {
                    TEXT_PRIMARY
                },
            );
            if let Some(kfs) = tr.get("keyframes").and_then(Value::as_array) {
                for kf in kfs {
                    let t = kf.get("timeS").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                    let fx = (t / self.duration_s.max(0.01)).clamp(0.0, 1.0);
                    let kx = ruler_min_x + fx * ruler_w;
                    let ky = y0 + lane_h * 0.5 - 1.0;
                    let pts = vec![
                        Pos2::new(kx, ky - 5.0),
                        Pos2::new(kx + 5.0, ky),
                        Pos2::new(kx, ky + 5.0),
                        Pos2::new(kx - 5.0, ky),
                    ];
                    painter.add(egui::Shape::convex_polygon(
                        pts,
                        TEAL,
                        Stroke::new(1.0, Color32::WHITE),
                    ));
                }
            }
        }

        // Events lane.
        let ev_y = rect.min.y + 24.0 + tracks.len() as f32 * lane_h;
        painter.text(
            Pos2::new(rect.min.x + 8.0, ev_y + lane_h * 0.5 - 1.0),
            egui::Align2::LEFT_CENTER,
            "Events",
            egui::FontId::monospace(10.0),
            PURPLE,
        );
        for ev in &events {
            let t = ev.get("timeS").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            let fx = (t / self.duration_s.max(0.01)).clamp(0.0, 1.0);
            let ex = ruler_min_x + fx * ruler_w;
            let ey = ev_y + lane_h * 0.5 - 1.0;
            painter.circle_filled(Pos2::new(ex, ey), 4.0, PURPLE);
            if let Some(name) = ev.get("name").and_then(Value::as_str) {
                painter.text(
                    Pos2::new(ex + 7.0, ey),
                    egui::Align2::LEFT_CENTER,
                    name,
                    egui::FontId::monospace(9.0),
                    PURPLE,
                );
            }
        }

        // Playhead line.
        let ph_x =
            ruler_min_x + (self.playhead_s / self.duration_s.max(0.01)).clamp(0.0, 1.0) * ruler_w;
        painter.line_segment(
            [Pos2::new(ph_x, rect.min.y), Pos2::new(ph_x, rect.max.y)],
            Stroke::new(2.0, AMBER),
        );

        save_request
    }
}
