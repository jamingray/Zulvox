//! Multi-track Sequence Timeline dock for `*.seq.json` assets (`v3.4.0`, `GAP-E4`).

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use serde_json::Value;
use zulvox_contract::{
    SequenceDocument, SequenceEasing, SequenceKeyframe, SequenceTrack, parse_sequence_json,
};
use zulvox_sim::sequence::{SequenceSample, evaluate_sequence_track};
use zulvox_workspace::validate_sequence_asset_doc;

use crate::theme::{
    ACCENT, AMBER, BG_BASE, BG_CARD, BORDER_SUBTLE, FONT_SM, FONT_XS, GREEN, PURPLE, RED, TEAL,
    TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};

#[derive(Debug, Clone)]
pub struct TimelineState {
    pub rel_path: Option<String>,
    pub doc: Option<SequenceDocument>,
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
            doc: None,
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

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len <= 1e-6 || !len.is_finite() {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    }
}

fn is_supported_sequence_property(prop: &str) -> bool {
    matches!(
        prop,
        "position" | "rotation" | "scale" | "visible" | "fov" | "splineProgress"
    )
}

impl TimelineState {
    fn sync_raw_json(&mut self) {
        self.raw_json = self.doc.as_ref().and_then(|d| serde_json::to_value(d).ok());
    }

    pub fn load_json(&mut self, rel_path: &str, json_text: &str) -> Result<(), String> {
        let doc = parse_sequence_json(json_text)
            .map_err(|e| format!("failed to parse sequence '{rel_path}': {e}"))?;
        if !doc.duration_s.is_finite() || doc.duration_s <= 0.0 {
            return Err(format!(
                "sequence '{rel_path}' durationS {} must be finite and > 0",
                doc.duration_s
            ));
        }
        let duration_s = doc.duration_s.max(0.1);
        self.rel_path = Some(rel_path.to_string());
        self.doc = Some(doc);
        self.sync_raw_json();
        self.duration_s = duration_s;
        self.playhead_s = 0.0;
        self.playing = false;
        self.selected_track = 0;
        self.dirty = false;
        self.status_msg = Some((format!("Loaded {rel_path}"), false));
        Ok(())
    }

    /// Reloads canonical JSON from disk while preserving `selected_track` and `playhead_s`
    /// when valid (used after save or undo/redo dock reload).
    pub fn load_json_preserving_state(
        &mut self,
        rel_path: &str,
        json_text: &str,
    ) -> Result<(), String> {
        let prev_track = self.selected_track;
        let prev_playhead = self.playhead_s;
        self.load_json(rel_path, json_text)?;
        if let Some(ref doc) = self.doc {
            self.selected_track = if doc.tracks.is_empty() {
                0
            } else {
                prev_track.min(doc.tracks.len() - 1)
            };
            self.playhead_s = prev_playhead.clamp(0.0, self.duration_s);
        }
        Ok(())
    }

    pub fn advance(&mut self, dt_s: f32) {
        let Some(ref doc) = self.doc else {
            return;
        };
        if !self.playing || !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let looping = doc.looped;
        self.playhead_s += dt_s;
        if self.playhead_s >= self.duration_s {
            if looping {
                self.playhead_s %= self.duration_s.max(1e-4);
            } else {
                self.playhead_s = self.duration_s;
                self.playing = false;
            }
        }
    }

    pub fn add_keyframe_at_playhead(&mut self) -> Result<usize, String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no sequence loaded".to_string());
        };
        if doc.tracks.is_empty() {
            doc.tracks.push(SequenceTrack {
                target_entity: "entity".to_string(),
                property: "position".to_string(),
                spline_entity: None,
                keyframes: Vec::new(),
            });
            self.selected_track = 0;
        }
        let idx = self.selected_track.min(doc.tracks.len() - 1);
        let prop = doc.tracks[idx].property.clone();
        if !is_supported_sequence_property(&prop) {
            return Err(format!("unsupported sequence track property '{prop}'"));
        }

        let sampled = evaluate_sequence_track(&doc.tracks[idx], self.playhead_s);
        let time_s = ((self.playhead_s as f64 * 100.0).round() / 100.0)
            .clamp(0.0, doc.duration_s.max(0.0) as f64) as f32;

        let mut kf = SequenceKeyframe {
            time_s,
            vec3: None,
            quat: None,
            float: None,
            bool_value: None,
            easing: SequenceEasing::Linear,
        };
        match prop.as_str() {
            "position" => {
                kf.vec3 = Some(match sampled {
                    Some(SequenceSample::Vec3(v)) => v,
                    _ => [0.0, 0.0, 0.0],
                });
            }
            "scale" => {
                kf.vec3 = Some(match sampled {
                    Some(SequenceSample::Vec3(v)) => v,
                    _ => [1.0, 1.0, 1.0],
                });
            }
            "rotation" => {
                kf.quat = Some(match sampled {
                    Some(SequenceSample::Quat(q)) => normalize_quat(q),
                    _ => [0.0, 0.0, 0.0, 1.0],
                });
            }
            "fov" => {
                kf.float = Some(match sampled {
                    Some(SequenceSample::Float(f)) => f,
                    _ => 60.0,
                });
            }
            "splineProgress" => {
                kf.float = Some(match sampled {
                    Some(SequenceSample::Float(f)) => f,
                    _ => 0.0,
                });
            }
            "visible" => {
                kf.bool_value = Some(match sampled {
                    Some(SequenceSample::Bool(b)) => b,
                    _ => true,
                });
            }
            _ => unreachable!("checked above"),
        }

        let kfs = &mut doc.tracks[idx].keyframes;
        kfs.push(kf);
        kfs.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        let count = kfs.len();
        self.dirty = true;
        self.status_msg = Some((format!("Added key @ {:.2}s", self.playhead_s), false));
        self.sync_raw_json();
        Ok(count)
    }

    pub fn modify_nearest_keyframe<F>(&mut self, updater: F) -> Result<usize, String>
    where
        F: FnOnce(&str, &mut SequenceKeyframe) -> Result<(), String>,
    {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no sequence loaded".to_string());
        };
        if doc.tracks.is_empty() {
            return Err("sequence has no tracks".to_string());
        }
        let idx = self.selected_track.min(doc.tracks.len() - 1);
        let prop = doc.tracks[idx].property.clone();
        let kfs = &mut doc.tracks[idx].keyframes;
        if kfs.is_empty() {
            return Err("selected track has no keyframes".to_string());
        }
        let mut best_i = 0;
        let mut best_d = f32::MAX;
        for (i, kf) in kfs.iter().enumerate() {
            let d = (kf.time_s - self.playhead_s).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        let mut candidate = kfs[best_i].clone();
        updater(&prop, &mut candidate)?;
        kfs[best_i] = candidate;
        kfs.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        self.dirty = true;
        self.status_msg = Some((format!("Modified keyframe #{best_i}"), false));
        self.sync_raw_json();
        Ok(best_i)
    }

    pub fn delete_nearest_keyframe(&mut self) -> Result<bool, String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no sequence loaded".to_string());
        };
        if doc.tracks.is_empty() {
            return Ok(false);
        }
        let idx = self.selected_track.min(doc.tracks.len() - 1);
        let kfs = &mut doc.tracks[idx].keyframes;
        if kfs.is_empty() {
            return Ok(false);
        }
        let mut best_i = 0;
        let mut best_d = f32::MAX;
        for (i, kf) in kfs.iter().enumerate() {
            let d = (kf.time_s - self.playhead_s).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        kfs.remove(best_i);
        self.dirty = true;
        self.status_msg = Some((format!("Deleted keyframe #{best_i}"), false));
        self.sync_raw_json();
        Ok(true)
    }

    pub fn validate(&self) -> Result<(), String> {
        let Some(doc) = self.doc.as_ref() else {
            return Err("no sequence loaded".to_string());
        };
        let rel = self.rel_path.as_deref().unwrap_or("sequence.seq.json");
        validate_sequence_asset_doc(doc, rel).map_err(|report| {
            report
                .findings
                .iter()
                .map(|f| format!("[{}] {}", f.code, f.message))
                .collect::<Vec<_>>()
                .join("; ")
        })
    }

    pub fn serialize_pretty(&self) -> Result<String, String> {
        let Some(doc) = self.doc.as_ref() else {
            return Err("no sequence loaded".to_string());
        };
        self.validate()?;
        let mut out = serde_json::to_string_pretty(doc).map_err(|e| format!("{e}"))?;
        out.push('\n');
        parse_sequence_json(&out)
            .map_err(|e| format!("sequence round-trip validation failed: {e}"))?;
        Ok(out)
    }

    pub fn draw(&mut self, ui: &mut Ui) -> Option<(String, String)> {
        let mut save_request: Option<(String, String)> = None;
        let mut do_add = false;
        let mut do_del = false;
        let mut do_save = false;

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
                {
                    do_save = true;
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
        if do_save && let Some(ref rel) = self.rel_path {
            match self.serialize_pretty() {
                Ok(txt) => save_request = Some((rel.clone(), txt)),
                Err(e) => self.status_msg = Some((e, true)),
            }
        }

        let Some(ref doc) = self.doc else {
            return save_request;
        };

        let tracks = &doc.tracks;
        let events = &doc.events;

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
            painter.text(
                Pos2::new(rect.min.x + 8.0, y0 + lane_h * 0.5 - 1.0),
                egui::Align2::LEFT_CENTER,
                format!("{}.{}", tr.target_entity, tr.property),
                egui::FontId::monospace(10.0),
                if idx == self.selected_track {
                    ACCENT
                } else {
                    TEXT_PRIMARY
                },
            );
            for kf in &tr.keyframes {
                let fx = (kf.time_s / self.duration_s.max(0.01)).clamp(0.0, 1.0);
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

        // Events lane.
        let ev_y = rect.min.y + 24.0 + tracks.len() as f32 * lane_h;
        painter.text(
            Pos2::new(rect.min.x + 8.0, ev_y + lane_h * 0.5 - 1.0),
            egui::Align2::LEFT_CENTER,
            "Events",
            egui::FontId::monospace(10.0),
            PURPLE,
        );
        for ev in events {
            let fx = (ev.time_s / self.duration_s.max(0.01)).clamp(0.0, 1.0);
            let ex = ruler_min_x + fx * ruler_w;
            let ey = ev_y + lane_h * 0.5 - 1.0;
            painter.circle_filled(Pos2::new(ex, ey), 4.0, PURPLE);
            painter.text(
                Pos2::new(ex + 7.0, ey),
                egui::Align2::LEFT_CENTER,
                &ev.name,
                egui::FontId::monospace(9.0),
                PURPLE,
            );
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
