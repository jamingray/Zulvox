//! Viewport debug wireframe overlays (`Show` dropdown flags, `v3.4.0`, `GAP-E5`).
//!
//! All flags default to `false` so normal screenshots and gameplay views stay spotless.

use egui::{Color32, Painter, Pos2, Rect, Stroke, Ui};
use zulvox_contract::{
    AudioZoneShape, ColliderShape, Component, FogVolumeShape, LightKind, PostFxVolumeShape,
};
use zulvox_query::{CameraBasisInfo, project_world_point};
use zulvox_sim::World;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DebugShowFlags {
    pub colliders: bool,
    pub joints: bool,
    pub navigation: bool,
    pub splines: bool,
    pub volumes: bool,
    pub lights: bool,
    pub bone_sockets: bool,
}

impl DebugShowFlags {
    pub fn any_enabled(&self) -> bool {
        self.colliders
            || self.joints
            || self.navigation
            || self.splines
            || self.volumes
            || self.lights
            || self.bone_sockets
    }

    pub fn draw_dropdown(&mut self, ui: &mut Ui) {
        let count = [
            self.colliders,
            self.joints,
            self.navigation,
            self.splines,
            self.volumes,
            self.lights,
            self.bone_sockets,
        ]
        .into_iter()
        .filter(|b| *b)
        .count();
        let label = if count == 0 {
            "Show".to_string()
        } else {
            format!("Show ({count})")
        };
        ui.menu_button(label, |ui| {
            ui.checkbox(&mut self.colliders, "Colliders");
            ui.checkbox(&mut self.joints, "Joints");
            ui.checkbox(&mut self.navigation, "Navigation");
            ui.checkbox(&mut self.splines, "Splines");
            ui.checkbox(&mut self.volumes, "Volumes (Fog/Audio/PostFX)");
            ui.checkbox(&mut self.lights, "Lights");
            ui.checkbox(&mut self.bone_sockets, "Bone Sockets");
            ui.separator();
            if ui.button("Hide All").clicked() {
                *self = Self::default();
                ui.close();
            }
        });
    }
}

fn proj(cam: &CameraBasisInfo, rect: Rect, pt: [f32; 3]) -> Option<Pos2> {
    let w = rect.width().max(1.0) as u32;
    let h = rect.height().max(1.0) as u32;
    let (sx, sy, _depth, in_front, _on_screen) = project_world_point(cam, pt, w, h);
    if !in_front || !sx.is_finite() || !sy.is_finite() {
        return None;
    }
    Some(Pos2::new(rect.min.x + sx, rect.min.y + sy))
}

fn draw_wire_box(
    painter: &Painter,
    cam: &CameraBasisInfo,
    rect: Rect,
    center: [f32; 3],
    half: [f32; 3],
    stroke: Stroke,
) {
    let [cx, cy, cz] = center;
    let [hx, hy, hz] = half;
    let corners = [
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ];
    let p: Vec<Option<Pos2>> = corners.iter().map(|c| proj(cam, rect, *c)).collect();
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in EDGES {
        if let (Some(pa), Some(pb)) = (p[a], p[b]) {
            painter.line_segment([pa, pb], stroke);
        }
    }
}

fn draw_wire_circle_xz(
    painter: &Painter,
    cam: &CameraBasisInfo,
    rect: Rect,
    center: [f32; 3],
    radius: f32,
    stroke: Stroke,
) {
    const SEG: usize = 16;
    let mut prev: Option<Pos2> = None;
    for i in 0..=SEG {
        let ang = (i as f32 / SEG as f32) * std::f32::consts::TAU;
        let pt = [
            center[0] + ang.cos() * radius,
            center[1],
            center[2] + ang.sin() * radius,
        ];
        let cur = proj(cam, rect, pt);
        if let (Some(a), Some(b)) = (prev, cur) {
            painter.line_segment([a, b], stroke);
        }
        prev = cur;
    }
}

/// Projects and draws enabled viewport debug wireframes over `rect` (strictly read-only).
pub fn draw_debug_wireframes(
    painter: &Painter,
    world: &World,
    cam: &CameraBasisInfo,
    rect: Rect,
    flags: &DebugShowFlags,
) -> usize {
    if !flags.any_enabled() {
        return 0;
    }
    let mut drawn = 0usize;
    let col_green = Stroke::new(1.2, Color32::from_rgb(74, 222, 128));
    let col_trigger = Stroke::new(1.2, Color32::from_rgb(250, 204, 21));
    let col_joint = Stroke::new(1.4, Color32::from_rgb(251, 146, 60));
    let col_nav = Stroke::new(1.3, Color32::from_rgb(56, 189, 248));
    let col_spline = Stroke::new(1.5, Color32::from_rgb(192, 132, 252));
    let col_volume = Stroke::new(1.2, Color32::from_rgb(45, 212, 191));
    let col_light = Stroke::new(1.3, Color32::from_rgb(253, 224, 71));
    let col_socket = Stroke::new(1.5, Color32::from_rgb(244, 114, 182));

    for ent in world.entities.values() {
        let base = ent.world_transform.position;
        let sc = ent.world_transform.scale;
        for comp in ent.components.values() {
            match comp {
                Component::Collider(c) if flags.colliders => {
                    let center = [
                        base[0] + c.center[0],
                        base[1] + c.center[1],
                        base[2] + c.center[2],
                    ];
                    let stroke = if c.is_trigger { col_trigger } else { col_green };
                    match c.shape {
                        ColliderShape::Box | ColliderShape::Rect2d => {
                            let sz = c.size.unwrap_or([1.0, 1.0, 1.0]);
                            let half = [
                                (sz[0] * sc[0]).abs() * 0.5,
                                (sz[1] * sc[1]).abs() * 0.5,
                                (sz[2] * sc[2]).abs() * 0.5,
                            ];
                            draw_wire_box(painter, cam, rect, center, half, stroke);
                        }
                        ColliderShape::Sphere | ColliderShape::Circle2d => {
                            let r = c.radius.unwrap_or(0.5) * sc[0].abs().max(sc[2].abs());
                            draw_wire_circle_xz(painter, cam, rect, center, r, stroke);
                        }
                        ColliderShape::Capsule
                        | ColliderShape::Capsule2d
                        | ColliderShape::Cylinder => {
                            let r = c.radius.unwrap_or(0.4) * sc[0].abs().max(sc[2].abs());
                            let hh = c.height.unwrap_or(1.0) * sc[1].abs() * 0.5;
                            draw_wire_circle_xz(
                                painter,
                                cam,
                                rect,
                                [center[0], center[1] - hh, center[2]],
                                r,
                                stroke,
                            );
                            draw_wire_circle_xz(
                                painter,
                                cam,
                                rect,
                                [center[0], center[1] + hh, center[2]],
                                r,
                                stroke,
                            );
                        }
                        ColliderShape::Trimesh | ColliderShape::Heightfield => {
                            let sz = c.size.unwrap_or([1.0, 1.0, 1.0]);
                            let half = [
                                (sz[0] * sc[0]).abs() * 0.5,
                                (sz[1] * sc[1]).abs() * 0.5,
                                (sz[2] * sc[2]).abs() * 0.5,
                            ];
                            draw_wire_box(painter, cam, rect, center, half, stroke);
                        }
                    }
                    drawn += 1;
                }
                Component::Joint(j) if flags.joints => {
                    let a = [
                        base[0] + j.local_anchor_a[0],
                        base[1] + j.local_anchor_a[1],
                        base[2] + j.local_anchor_a[2],
                    ];
                    if let Some(target) = world.entities.get(&j.target_entity) {
                        let tb = target.world_transform.position;
                        let b = [
                            tb[0] + j.local_anchor_b[0],
                            tb[1] + j.local_anchor_b[1],
                            tb[2] + j.local_anchor_b[2],
                        ];
                        if let (Some(pa), Some(pb)) = (proj(cam, rect, a), proj(cam, rect, b)) {
                            painter.line_segment([pa, pb], col_joint);
                            painter.circle_filled(pa, 3.0, col_joint.color);
                            painter.circle_filled(pb, 3.0, col_joint.color);
                            drawn += 1;
                        }
                    }
                }
                Component::NavAgent(nav) if flags.navigation => {
                    draw_wire_circle_xz(painter, cam, rect, base, nav.radius.max(0.2), col_nav);
                    let mut prev = proj(cam, rect, base);
                    for wp in &nav.waypoints {
                        let cur = proj(cam, rect, *wp);
                        if let (Some(a), Some(b)) = (prev, cur) {
                            painter.line_segment([a, b], col_nav);
                        }
                        if let Some(c) = cur {
                            painter.circle_filled(c, 2.5, col_nav.color);
                        }
                        prev = cur;
                    }
                    drawn += 1;
                }
                Component::Spline(sp) if flags.splines => {
                    let mut prev: Option<Pos2> = None;
                    for pt in &sp.points {
                        let wp = if sp.world_space {
                            *pt
                        } else {
                            [base[0] + pt[0], base[1] + pt[1], base[2] + pt[2]]
                        };
                        let cur = proj(cam, rect, wp);
                        if let (Some(a), Some(b)) = (prev, cur) {
                            painter.line_segment([a, b], col_spline);
                        }
                        if let Some(c) = cur {
                            painter.circle_filled(c, 3.0, col_spline.color);
                        }
                        prev = cur;
                    }
                    if sp.closed
                        && sp.points.len() >= 2
                        && let (Some(first), Some(last)) = (sp.points.first(), sp.points.last())
                    {
                        let p0 = if sp.world_space {
                            *first
                        } else {
                            [base[0] + first[0], base[1] + first[1], base[2] + first[2]]
                        };
                        let p1 = if sp.world_space {
                            *last
                        } else {
                            [base[0] + last[0], base[1] + last[1], base[2] + last[2]]
                        };
                        if let (Some(a), Some(b)) = (proj(cam, rect, p1), proj(cam, rect, p0)) {
                            painter.line_segment([a, b], col_spline);
                        }
                    }
                    drawn += 1;
                }
                Component::FogVolume(fv) if flags.volumes => {
                    match fv.shape {
                        FogVolumeShape::Box => {
                            let h = [
                                fv.extents[0] * 0.5,
                                fv.extents[1] * 0.5,
                                fv.extents[2] * 0.5,
                            ];
                            draw_wire_box(painter, cam, rect, base, h, col_volume);
                        }
                        FogVolumeShape::Sphere => {
                            draw_wire_circle_xz(painter, cam, rect, base, fv.radius, col_volume);
                        }
                    }
                    drawn += 1;
                }
                Component::AudioZone(az) if flags.volumes => {
                    match az.shape {
                        AudioZoneShape::Box => {
                            let h = [
                                az.extents[0] * 0.5,
                                az.extents[1] * 0.5,
                                az.extents[2] * 0.5,
                            ];
                            draw_wire_box(painter, cam, rect, base, h, col_volume);
                        }
                        AudioZoneShape::Sphere => {
                            draw_wire_circle_xz(painter, cam, rect, base, az.radius, col_volume);
                        }
                    }
                    drawn += 1;
                }
                Component::PostFxVolume(pf) if flags.volumes => {
                    if !pf.global {
                        match pf.shape {
                            PostFxVolumeShape::Box => {
                                let h = [
                                    pf.extents[0] * 0.5,
                                    pf.extents[1] * 0.5,
                                    pf.extents[2] * 0.5,
                                ];
                                draw_wire_box(painter, cam, rect, base, h, col_volume);
                            }
                            PostFxVolumeShape::Sphere => {
                                draw_wire_circle_xz(
                                    painter, cam, rect, base, pf.radius, col_volume,
                                );
                            }
                        }
                        drawn += 1;
                    }
                }
                Component::Light(l) if flags.lights => {
                    if let Some(p) = proj(cam, rect, base) {
                        painter.circle_stroke(p, 5.5, col_light);
                    }
                    if matches!(l.kind, LightKind::Point | LightKind::Spot) {
                        draw_wire_circle_xz(
                            painter,
                            cam,
                            rect,
                            base,
                            l.range.unwrap_or(8.0).min(24.0),
                            col_light,
                        );
                    }
                    drawn += 1;
                }
                Component::BoneSocket(bs) if flags.bone_sockets => {
                    if let Some(target) = world.entities.get(&bs.target_entity) {
                        let tb = target.world_transform.position;
                        if let (Some(pa), Some(pb)) = (proj(cam, rect, base), proj(cam, rect, tb)) {
                            painter.line_segment([pa, pb], col_socket);
                            painter.circle_filled(pa, 3.0, col_socket.color);
                            drawn += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    drawn
}
