//! 3D/2D Transform Gizmo projection, `egui::Painter` rendering, hit-testing, and snapped drag math.

use egui::epaint::Shape;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, Vec2};
use glam::{Quat, Vec3};
use zulvox_contract::TransformDoc;
use zulvox_query::{CameraBasisInfo, project_world_point};

const RING_SEGMENTS: usize = 36;
const COLOR_HIGHLIGHT: Color32 = Color32::from_rgb(0xfa, 0xcc, 0x15); // #facc15
const COLOR_HALO: Color32 = Color32::from_rgba_premultiplied(8, 12, 22, 185);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoMode {
    Translate,
    Rotate,
    Scale,
}

impl GizmoMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Translate => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoAxis {
    X,
    Y,
    Z,
}

impl GizmoAxis {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    pub fn direction(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::X => Color32::from_rgb(0xef, 0x44, 0x44), // #ef4444
            Self::Y => Color32::from_rgb(0x22, 0xc5, 0x5e), // #22c55e
            Self::Z => Color32::from_rgb(0x3b, 0x82, 0xf6), // #3b82f6
        }
    }
}

#[derive(Debug, Clone)]
pub struct AxisProjection {
    pub axis: GizmoAxis,
    pub end: Pos2,
    pub label_pos: Pos2,
    pub dir_2d: Vec2,
    pub px_per_meter: f32,
    pub valid: bool,
}

#[derive(Debug, Clone)]
pub struct GizmoGeometry {
    pub visible: bool,
    pub origin: Pos2,
    pub world_origin: Vec3,
    pub world_length: f32,
    pub axes: [AxisProjection; 3],
    pub rings: [(GizmoAxis, Vec<Pos2>); 3],
}

fn project_to_rect(cam: &CameraBasisInfo, point: [f32; 3], viewport: Rect) -> (Pos2, f32, bool) {
    let w = viewport.width().max(1.0).round() as u32;
    let h = viewport.height().max(1.0).round() as u32;
    let (px, py, depth, in_front, _in_bounds) = project_world_point(cam, point, w, h);
    (
        Pos2::new(viewport.min.x + px, viewport.min.y + py),
        depth,
        in_front,
    )
}

fn compute_gizmo_world_length(cam: &CameraBasisInfo, entity_pos: Vec3) -> f32 {
    if cam.projection == "orthographic" {
        (cam.ortho_size * 0.14).clamp(0.6, 5.0)
    } else {
        let eye = Vec3::from_array(cam.eye);
        let dist = eye.distance(entity_pos);
        (dist * 0.17).clamp(0.8, 4.5)
    }
}

pub fn project_gizmo(cam: &CameraBasisInfo, entity_pos: [f32; 3], viewport: Rect) -> GizmoGeometry {
    let world_origin = Vec3::from_array(entity_pos);
    let world_length = compute_gizmo_world_length(cam, world_origin);
    let (origin, _depth, origin_in_front) = project_to_rect(cam, entity_pos, viewport);

    let axes = GizmoAxis::ALL.map(|axis| {
        let end_world = world_origin + axis.direction() * world_length;
        let label_world = world_origin + axis.direction() * (world_length * 1.18);
        let (end, _, end_front) = project_to_rect(cam, end_world.to_array(), viewport);
        let (label_pos, _, _) = project_to_rect(cam, label_world.to_array(), viewport);
        let delta = end - origin;
        let len_px = delta.length();
        let valid = origin_in_front && end_front && len_px > 2.0 && len_px.is_finite();
        let dir_2d = if valid { delta / len_px } else { Vec2::ZERO };
        let px_per_meter = if valid {
            len_px / world_length.max(1e-4)
        } else {
            0.0
        };
        AxisProjection {
            axis,
            end,
            label_pos,
            dir_2d,
            px_per_meter,
            valid,
        }
    });

    let ring_radius = world_length * 0.85;
    let rings = GizmoAxis::ALL.map(|axis| {
        let (u, v) = match axis {
            GizmoAxis::X => (Vec3::Y, Vec3::Z),
            GizmoAxis::Y => (Vec3::X, Vec3::Z),
            GizmoAxis::Z => (Vec3::X, Vec3::Y),
        };
        let mut pts = Vec::with_capacity(RING_SEGMENTS + 1);
        for i in 0..=RING_SEGMENTS {
            let theta = (i as f32 / RING_SEGMENTS as f32) * std::f32::consts::TAU;
            let p = world_origin + (u * theta.cos() + v * theta.sin()) * ring_radius;
            let (screen_pt, _, in_front) = project_to_rect(cam, p.to_array(), viewport);
            if in_front {
                pts.push(screen_pt);
            }
        }
        (axis, pts)
    });

    let visible =
        origin_in_front && viewport.expand(64.0).contains(origin) && axes.iter().any(|a| a.valid);

    GizmoGeometry {
        visible,
        origin,
        world_origin,
        world_length,
        axes,
        rings,
    }
}

fn dist_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-5 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

pub fn pick_gizmo_axis(
    geom: &GizmoGeometry,
    mode: GizmoMode,
    pointer: Pos2,
    hit_radius: f32,
) -> Option<GizmoAxis> {
    if !geom.visible {
        return None;
    }
    let mut best: Option<(GizmoAxis, f32)> = None;

    match mode {
        GizmoMode::Translate | GizmoMode::Scale => {
            for ap in &geom.axes {
                if !ap.valid {
                    continue;
                }
                let d = dist_to_segment(pointer, geom.origin, ap.end).min(pointer.distance(ap.end));
                if d <= hit_radius && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((ap.axis, d));
                }
            }
        }
        GizmoMode::Rotate => {
            for (axis, pts) in &geom.rings {
                if pts.len() < 2 {
                    continue;
                }
                let mut min_d = f32::INFINITY;
                for seg in pts.windows(2) {
                    min_d = min_d.min(dist_to_segment(pointer, seg[0], seg[1]));
                }
                if min_d <= hit_radius && best.is_none_or(|(_, bd)| min_d < bd) {
                    best = Some((*axis, min_d));
                }
            }
        }
    }

    best.map(|(axis, _)| axis)
}

fn snap_value(value: f32, step: f32) -> f32 {
    if step <= 0.0 || !step.is_finite() {
        value
    } else {
        (value / step).round() * step
    }
}

/// Applies a screen-space drag delta along `axis` to `start_transform`.
/// When `snap` is true, snaps translation/scale to `0.25` and rotation to `15°`.
pub fn apply_gizmo_drag(
    start_transform: &TransformDoc,
    mode: GizmoMode,
    axis: GizmoAxis,
    geom: &GizmoGeometry,
    drag_delta: Vec2,
    snap: bool,
) -> TransformDoc {
    let mut out = *start_transform;
    let Some(ap) = geom.axes.iter().find(|a| a.axis == axis) else {
        return out;
    };

    match mode {
        GizmoMode::Translate => {
            if !ap.valid || ap.px_per_meter <= 1e-4 {
                return out;
            }
            let delta_px = drag_delta.dot(ap.dir_2d);
            let mut delta_m = delta_px / ap.px_per_meter;
            if snap {
                delta_m = snap_value(delta_m, 0.25);
            }
            let p = Vec3::from_array(start_transform.position) + axis.direction() * delta_m;
            out.position = [
                (p.x * 1000.0).round() / 1000.0,
                (p.y * 1000.0).round() / 1000.0,
                (p.z * 1000.0).round() / 1000.0,
            ];
        }
        GizmoMode::Rotate => {
            // Tangent screen drag rotates cleanly around the selected world axis.
            let tangent = if ap.valid {
                Vec2::new(-ap.dir_2d.y, ap.dir_2d.x)
            } else {
                Vec2::X
            };
            let drag_px = if drag_delta.dot(tangent).abs() > drag_delta.x.abs() * 0.25 {
                drag_delta.dot(tangent)
            } else {
                drag_delta.x
            };
            let mut angle_deg = drag_px * 0.6;
            if snap {
                angle_deg = snap_value(angle_deg, 15.0);
            }
            let q0 = Quat::from_xyzw(
                start_transform.rotation[0],
                start_transform.rotation[1],
                start_transform.rotation[2],
                start_transform.rotation[3],
            )
            .normalize();
            let dq = Quat::from_axis_angle(axis.direction(), angle_deg.to_radians());
            let q = (dq * q0).normalize();
            out.rotation = [q.x, q.y, q.z, q.w];
        }
        GizmoMode::Scale => {
            if !ap.valid || ap.px_per_meter <= 1e-4 {
                return out;
            }
            let delta_px = drag_delta.dot(ap.dir_2d);
            let mut factor_delta = delta_px / ap.px_per_meter.max(20.0);
            if snap {
                factor_delta = snap_value(factor_delta, 0.25);
            }
            let mut s = start_transform.scale;
            let idx = match axis {
                GizmoAxis::X => 0,
                GizmoAxis::Y => 1,
                GizmoAxis::Z => 2,
            };
            s[idx] = (s[idx] + factor_delta).max(0.05);
            if snap {
                s[idx] = snap_value(s[idx], 0.25).max(0.25);
            }
            out.scale = [
                (s[0] * 1000.0).round() / 1000.0,
                (s[1] * 1000.0).round() / 1000.0,
                (s[2] * 1000.0).round() / 1000.0,
            ];
        }
    }
    out
}

pub fn draw_gizmo(
    painter: &Painter,
    geom: &GizmoGeometry,
    mode: GizmoMode,
    hovered: Option<GizmoAxis>,
    active: Option<GizmoAxis>,
    selected_label: Option<&str>,
) {
    if !geom.visible {
        return;
    }

    match mode {
        GizmoMode::Translate | GizmoMode::Scale => {
            // Subtle halo under shafts for contrast over bright sky/terrain.
            for ap in &geom.axes {
                if !ap.valid {
                    continue;
                }
                painter.line_segment([geom.origin, ap.end], Stroke::new(5.5, COLOR_HALO));
            }
            for ap in &geom.axes {
                if !ap.valid {
                    continue;
                }
                let highlighted = active == Some(ap.axis) || hovered == Some(ap.axis);
                let col = if highlighted {
                    COLOR_HIGHLIGHT
                } else {
                    ap.axis.color()
                };
                let stroke_w = if highlighted { 3.8 } else { 3.0 };
                painter.line_segment([geom.origin, ap.end], Stroke::new(stroke_w, col));

                if mode == GizmoMode::Translate {
                    let perp = Vec2::new(-ap.dir_2d.y, ap.dir_2d.x);
                    let tip = ap.end + ap.dir_2d * 13.0;
                    let base_l = ap.end + perp * 6.0;
                    let base_r = ap.end - perp * 6.0;
                    painter.add(Shape::convex_polygon(
                        vec![tip, base_l, base_r],
                        col,
                        Stroke::new(1.0, COLOR_HALO),
                    ));
                } else {
                    let box_rect = Rect::from_center_size(ap.end, Vec2::splat(11.0));
                    painter.rect_filled(box_rect, 2.0, col);
                    painter.rect_stroke(
                        box_rect,
                        2.0,
                        Stroke::new(1.2, COLOR_HALO),
                        egui::StrokeKind::Outside,
                    );
                }

                // Crisp axis badge label.
                let badge_rect = Rect::from_center_size(ap.label_pos, Vec2::new(16.0, 15.0));
                painter.rect_filled(
                    badge_rect,
                    3.0,
                    Color32::from_rgba_unmultiplied(15, 23, 42, 220),
                );
                painter.rect_stroke(
                    badge_rect,
                    3.0,
                    Stroke::new(1.0, col),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    ap.label_pos,
                    Align2::CENTER_CENTER,
                    ap.axis.label(),
                    FontId::proportional(10.5),
                    col,
                );
            }
        }
        GizmoMode::Rotate => {
            for (axis, pts) in &geom.rings {
                if pts.len() < 2 {
                    continue;
                }
                let highlighted = active == Some(*axis) || hovered == Some(*axis);
                let col = if highlighted {
                    COLOR_HIGHLIGHT
                } else {
                    axis.color()
                };
                for seg in pts.windows(2) {
                    painter.line_segment([seg[0], seg[1]], Stroke::new(4.5, COLOR_HALO));
                }
                for seg in pts.windows(2) {
                    painter.line_segment(
                        [seg[0], seg[1]],
                        Stroke::new(if highlighted { 3.2 } else { 2.4 }, col),
                    );
                }
            }
        }
    }

    // Origin pivot handle.
    painter.circle_filled(geom.origin, 5.5, Color32::from_rgb(0x0f, 0x17, 0x2a));
    painter.circle_stroke(
        geom.origin,
        5.5,
        Stroke::new(2.0, Color32::from_rgb(0xf8, 0xfa, 0xfc)),
    );
    painter.circle_filled(geom.origin, 2.5, Color32::from_rgb(0x38, 0xbd, 0xf8));

    if let Some(label) = selected_label {
        let tag_pos = Pos2::new(geom.origin.x, geom.origin.y + 20.0);
        let galley = painter.layout_no_wrap(
            label.to_string(),
            FontId::monospace(10.5),
            Color32::from_rgb(0xe2, 0xe8, 0xf0),
        );
        let pill = Rect::from_center_size(tag_pos, galley.size() + Vec2::new(12.0, 6.0));
        painter.rect_filled(pill, 4.0, Color32::from_rgba_unmultiplied(11, 17, 32, 230));
        painter.rect_stroke(
            pill,
            4.0,
            Stroke::new(1.0, Color32::from_rgb(0x38, 0xbd, 0xf8)),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            pill.center() - galley.size() * 0.5,
            galley,
            Color32::from_rgb(0xe2, 0xe8, 0xf0),
        );
    }
}
