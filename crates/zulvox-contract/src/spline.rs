//! Deterministic Catmull-Rom & cubic Bezier spline evaluation (`v2.7.0`, `GAP-W1`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::components::SplineComponent;
use crate::{canonical_zero_f32, scrub_f32, scrub_quat, scrub_vec3};

/// Interpolation curve kind used by [`SplineComponent`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SplineKind {
    #[default]
    CatmullRom,
    Bezier,
}

/// Evaluated position, unit tangent, and total arc length along a spline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplineSample {
    pub position: [f32; 3],
    pub tangent: [f32; 3],
    pub length: f32,
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn norm3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq <= 1e-10 || !len_sq.is_finite() {
        return fallback;
    }
    let inv = len_sq.sqrt().recip();
    scrub_vec3([v[0] * inv, v[1] * inv, v[2] * inv]).0
}

fn catmull_rom_point(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], u: f32) -> [f32; 3] {
    let u2 = u * u;
    let u3 = u2 * u;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let a = 2.0 * p1[c];
        let b = -p0[c] + p2[c];
        let cc = 2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c];
        let d = -p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c];
        out[c] = canonical_zero_f32(scrub_f32(0.5 * (a + b * u + cc * u2 + d * u3)).0);
    }
    out
}

fn cubic_bezier_point(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], u: f32) -> [f32; 3] {
    let o = 1.0 - u;
    let w0 = o * o * o;
    let w1 = 3.0 * o * o * u;
    let w2 = 3.0 * o * u * u;
    let w3 = u * u * u;
    scrub_vec3([
        w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
        w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
        w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + w3 * p3[2],
    ])
    .0
}

fn build_lut(
    kind: SplineKind,
    points: &[[f32; 3]],
    closed: bool,
    samples_per_segment: u32,
) -> Option<(Vec<[f32; 3]>, Vec<f32>)> {
    let n = points.len();
    if n < 2 {
        return None;
    }
    let steps = samples_per_segment.clamp(2, 64) as usize;
    let mut pts = Vec::new();
    match kind {
        SplineKind::CatmullRom => {
            let seg_count = if closed { n } else { n - 1 };
            for seg in 0..seg_count {
                let idx = |offset: isize| -> [f32; 3] {
                    if closed {
                        let i = (seg as isize + offset).rem_euclid(n as isize) as usize;
                        points[i]
                    } else {
                        let i = (seg as isize + offset).clamp(0, n as isize - 1) as usize;
                        points[i]
                    }
                };
                let p0 = idx(-1);
                let p1 = idx(0);
                let p2 = idx(1);
                let p3 = idx(2);
                let start = if seg == 0 { 0 } else { 1 };
                for s in start..=steps {
                    let u = s as f32 / steps as f32;
                    pts.push(catmull_rom_point(p0, p1, p2, p3, u));
                }
            }
        }
        SplineKind::Bezier => {
            if n < 4 {
                // Smooth fallback to Catmull-Rom when fewer than 4 control points are supplied.
                return build_lut(SplineKind::CatmullRom, points, closed, samples_per_segment);
            }
            let seg_count = (n - 1) / 3;
            for seg in 0..seg_count {
                let base = seg * 3;
                let (p0, p1, p2, p3) = (
                    points[base],
                    points[base + 1],
                    points[base + 2],
                    points[base + 3],
                );
                let start = if seg == 0 { 0 } else { 1 };
                for s in start..=steps {
                    let u = s as f32 / steps as f32;
                    pts.push(cubic_bezier_point(p0, p1, p2, p3, u));
                }
            }
            if closed
                && let (Some(&last), Some(&first)) = (pts.last(), pts.first())
                && dist3(last, first) > 1e-4
            {
                for s in 1..=steps {
                    let u = s as f32 / steps as f32;
                    pts.push(scrub_vec3(add3(last, mul3(sub3(first, last), u))).0);
                }
            }
        }
    }
    if pts.len() < 2 {
        return None;
    }
    let mut arc = Vec::with_capacity(pts.len());
    arc.push(0.0);
    let mut total = 0.0f32;
    for pair in pts.windows(2) {
        total += dist3(pair[0], pair[1]);
        arc.push(canonical_zero_f32(scrub_f32(total).0));
    }
    Some((pts, arc))
}

/// Evaluates a spline in its local coordinate space using deterministic arc-length parameterization.
///
/// `t_01` wraps modulo `1.0` when `closed == true` and clamps to `[0.0, 1.0]` otherwise.
pub fn evaluate_spline_local(
    kind: SplineKind,
    points: &[[f32; 3]],
    closed: bool,
    samples_per_segment: u32,
    t_01: f32,
) -> Option<SplineSample> {
    let (pts, arc) = build_lut(kind, points, closed, samples_per_segment)?;
    let total_len = *arc.last()?;
    let t_raw = scrub_f32(t_01).0;
    let t = if closed {
        t_raw.rem_euclid(1.0)
    } else {
        t_raw.clamp(0.0, 1.0)
    };
    if total_len <= 1e-6 {
        return Some(SplineSample {
            position: pts[0],
            tangent: [0.0, 0.0, -1.0],
            length: 0.0,
        });
    }
    let target = (t * total_len).clamp(0.0, total_len);
    let mut hi = 1usize;
    while hi + 1 < arc.len() && arc[hi] < target {
        hi += 1;
    }
    let lo = hi - 1;
    let seg_len = (arc[hi] - arc[lo]).max(1e-6);
    let alpha = ((target - arc[lo]) / seg_len).clamp(0.0, 1.0);
    let position = scrub_vec3(add3(pts[lo], mul3(sub3(pts[hi], pts[lo]), alpha))).0;
    let tangent = norm3_or(sub3(pts[hi], pts[lo]), [0.0, 0.0, -1.0]);
    Some(SplineSample {
        position,
        tangent,
        length: canonical_zero_f32(total_len),
    })
}

fn rotate_by_quat(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [qx, qy, qz, qw] = scrub_quat(q).0;
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    scrub_vec3([
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    ])
    .0
}

/// Evaluates a [`SplineComponent`] in world space using the owning entity's world transform
/// (or unchanged control points when `comp.world_space == true`).
pub fn sample_spline_world(
    comp: &SplineComponent,
    entity_pos: [f32; 3],
    entity_rot: [f32; 4],
    entity_scale: [f32; 3],
    t_01: f32,
) -> Option<SplineSample> {
    let local = evaluate_spline_local(
        comp.kind,
        &comp.points,
        comp.closed,
        comp.samples_per_segment,
        t_01,
    )?;
    if comp.world_space {
        return Some(local);
    }
    let scaled = [
        local.position[0] * entity_scale[0],
        local.position[1] * entity_scale[1],
        local.position[2] * entity_scale[2],
    ];
    let rotated = rotate_by_quat(entity_rot, scaled);
    let pos = scrub_vec3(add3(entity_pos, rotated)).0;
    let st = [
        local.tangent[0] * entity_scale[0],
        local.tangent[1] * entity_scale[1],
        local.tangent[2] * entity_scale[2],
    ];
    let tan = norm3_or(rotate_by_quat(entity_rot, st), [0.0, 0.0, -1.0]);
    let avg_scale = (entity_scale[0].abs() + entity_scale[1].abs() + entity_scale[2].abs()) / 3.0;
    Some(SplineSample {
        position: pos,
        tangent: tan,
        length: canonical_zero_f32(scrub_f32(local.length * avg_scale).0),
    })
}
