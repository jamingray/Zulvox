//! Deterministic skeletal pose evaluation, blending, and CPU linear-blend skinning.

use glam::{Mat4, Quat, Vec3};
use zulvox_contract::AnimatorComponent;

use crate::loader::{AnimChannel, ChannelPath, SkinnedAsset};

/// Local TRS pose for one skeleton joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointPose {
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
}

/// Complete array of local joint poses aligned with `SkinnedAsset::joints`.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinPose {
    pub locals: Vec<JointPose>,
}

fn normalize_quat_safe(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq > 1e-12 && len_sq.is_finite() {
        q * len_sq.sqrt().recip()
    } else {
        Quat::IDENTITY
    }
}

fn shortest_arc_slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let qa = normalize_quat_safe(a);
    let mut qb = normalize_quat_safe(b);
    if qa.dot(qb) < 0.0 {
        qb = -qb;
    }
    normalize_quat_safe(qa.slerp(qb, t))
}

/// Returns the rest pose of `asset` from its joints' local transforms.
pub fn rest_pose(asset: &SkinnedAsset) -> SkinPose {
    let locals = asset
        .joints
        .iter()
        .map(|j| JointPose {
            t: Vec3::from_array(j.rest_translation),
            r: normalize_quat_safe(Quat::from_xyzw(
                j.rest_rotation[0],
                j.rest_rotation[1],
                j.rest_rotation[2],
                j.rest_rotation[3],
            )),
            s: Vec3::from_array(j.rest_scale),
        })
        .collect();
    SkinPose { locals }
}

fn sample_channel(ch: &AnimChannel, t_sample: f32) -> ([f32; 4], [f32; 4], f32, bool) {
    let len = ch.times.len();
    if len == 1 || t_sample <= ch.times[0] {
        return (ch.values[0], ch.values[0], 0.0, true);
    }
    if t_sample >= ch.times[len - 1] {
        let last = ch.values[len - 1];
        return (last, last, 0.0, true);
    }
    let idx = ch.times.partition_point(|&tk| tk <= t_sample);
    let i1 = idx.clamp(1, len - 1);
    let i0 = i1 - 1;
    if ch.step {
        return (ch.values[i0], ch.values[i0], 0.0, true);
    }
    let dt = ch.times[i1] - ch.times[i0];
    let alpha = if dt > 1e-8 {
        ((t_sample - ch.times[i0]) / dt).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (ch.values[i0], ch.values[i1], alpha, false)
}

/// Evaluates `clip_name` at `time_s`, falling back cleanly to the rest pose if missing.
pub fn evaluate_clip(asset: &SkinnedAsset, clip_name: &str, time_s: f32, looped: bool) -> SkinPose {
    let mut pose = rest_pose(asset);
    let Some(clip) = asset.clips.get(clip_name) else {
        return pose;
    };

    let t_clean = if time_s.is_finite() { time_s } else { 0.0 };
    let t_sample = if clip.duration_s <= 0.0 {
        0.0
    } else if looped {
        t_clean.rem_euclid(clip.duration_s)
    } else {
        t_clean.clamp(0.0, clip.duration_s)
    };

    for ch in &clip.channels {
        if ch.joint_idx >= pose.locals.len()
            || ch.times.is_empty()
            || ch.times.len() != ch.values.len()
        {
            continue;
        }
        let (v0, v1, alpha, exact) = sample_channel(ch, t_sample);
        let jp = &mut pose.locals[ch.joint_idx];
        match ch.path {
            ChannelPath::Translation => {
                let a = Vec3::new(v0[0], v0[1], v0[2]);
                jp.t = if exact {
                    a
                } else {
                    a.lerp(Vec3::new(v1[0], v1[1], v1[2]), alpha)
                };
            }
            ChannelPath::Rotation => {
                let a = normalize_quat_safe(Quat::from_xyzw(v0[0], v0[1], v0[2], v0[3]));
                jp.r = if exact {
                    a
                } else {
                    shortest_arc_slerp(a, Quat::from_xyzw(v1[0], v1[1], v1[2], v1[3]), alpha)
                };
            }
            ChannelPath::Scale => {
                let a = Vec3::new(v0[0], v0[1], v0[2]);
                jp.s = if exact {
                    a
                } else {
                    a.lerp(Vec3::new(v1[0], v1[1], v1[2]), alpha)
                };
            }
        }
    }

    pose
}

/// Evaluates the clip configured by an [`AnimatorComponent`] at scene time `time_s`.
pub fn evaluate_animator(
    asset: &SkinnedAsset,
    animator: &AnimatorComponent,
    time_s: f32,
) -> SkinPose {
    let scaled_t = if animator.playing && animator.speed.is_finite() {
        time_s * animator.speed
    } else {
        0.0
    };
    evaluate_clip(asset, &animator.clip, scaled_t, animator.looped)
}

/// Blends pose `a` toward pose `b` by `factor` clamped to `[0.0, 1.0]`.
pub fn blend_poses(a: &SkinPose, b: &SkinPose, factor: f32) -> SkinPose {
    let f = if factor.is_finite() {
        factor.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let count = a.locals.len().max(b.locals.len());
    let mut locals = Vec::with_capacity(count);
    for i in 0..count {
        match (a.locals.get(i), b.locals.get(i)) {
            (Some(ja), Some(jb)) => locals.push(JointPose {
                t: ja.t.lerp(jb.t, f),
                r: shortest_arc_slerp(ja.r, jb.r, f),
                s: ja.s.lerp(jb.s, f),
            }),
            (Some(ja), None) => locals.push(*ja),
            (None, Some(jb)) => locals.push(*jb),
            (None, None) => unreachable!(),
        }
    }
    SkinPose { locals }
}

fn resolve_global_matrix(
    idx: usize,
    asset: &SkinnedAsset,
    local_mats: &[Mat4],
    globals: &mut [Option<Mat4>],
    visiting: &mut [bool],
) -> Mat4 {
    if let Some(m) = globals[idx] {
        return m;
    }
    if visiting[idx] {
        return local_mats[idx];
    }
    visiting[idx] = true;
    let m = if let Some(parent_idx) = asset.joints[idx].parent {
        if parent_idx < local_mats.len() {
            let parent_m = resolve_global_matrix(parent_idx, asset, local_mats, globals, visiting);
            parent_m * local_mats[idx]
        } else {
            local_mats[idx]
        }
    } else {
        local_mats[idx]
    };
    visiting[idx] = false;
    globals[idx] = Some(m);
    m
}

/// Performs CPU 4-bone linear-blend skinning and returns `(position, unit_normal)` per vertex.
pub fn skin_mesh_vertices(asset: &SkinnedAsset, pose: &SkinPose) -> Vec<([f32; 3], [f32; 3])> {
    let joint_count = asset.joints.len();
    if joint_count == 0 {
        return asset
            .vertices
            .iter()
            .map(|v| {
                let n = Vec3::from_array(v.normal)
                    .try_normalize()
                    .unwrap_or(Vec3::Y)
                    .to_array();
                (v.pos, n)
            })
            .collect();
    }

    let local_mats: Vec<Mat4> = asset
        .joints
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let jp = pose.locals.get(i).copied().unwrap_or(JointPose {
                t: Vec3::from_array(j.rest_translation),
                r: normalize_quat_safe(Quat::from_xyzw(
                    j.rest_rotation[0],
                    j.rest_rotation[1],
                    j.rest_rotation[2],
                    j.rest_rotation[3],
                )),
                s: Vec3::from_array(j.rest_scale),
            });
            Mat4::from_scale_rotation_translation(jp.s, normalize_quat_safe(jp.r), jp.t)
        })
        .collect();

    let mut globals = vec![None; joint_count];
    let mut visiting = vec![false; joint_count];
    let mut skin_mats = Vec::with_capacity(joint_count);
    for (i, joint) in asset.joints.iter().enumerate() {
        let g = resolve_global_matrix(i, asset, &local_mats, &mut globals, &mut visiting);
        let ibm = Mat4::from_cols_array_2d(&joint.inverse_bind);
        skin_mats.push(g * ibm);
    }

    let mut out = Vec::with_capacity(asset.vertices.len());
    for v in &asset.vertices {
        let p = Vec3::from_array(v.pos);
        let n = Vec3::from_array(v.normal);
        let mut skinned_p = Vec3::ZERO;
        let mut skinned_n = Vec3::ZERO;
        let mut weight_sum = 0.0_f32;
        for k in 0..4 {
            let w = v.weights[k];
            if w <= 0.0 || !w.is_finite() {
                continue;
            }
            let ji = (v.joints[k] as usize).min(joint_count - 1);
            let m = skin_mats[ji];
            skinned_p += m.transform_point3(p) * w;
            skinned_n += m.transform_vector3(n) * w;
            weight_sum += w;
        }
        if weight_sum <= 1e-6 {
            skinned_p = p;
            skinned_n = n;
        }
        let n_unit = skinned_n
            .try_normalize()
            .unwrap_or_else(|| n.try_normalize().unwrap_or(Vec3::Y));
        out.push((skinned_p.to_array(), n_unit.to_array()));
    }
    out
}
