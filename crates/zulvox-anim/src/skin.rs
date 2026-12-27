//! Deterministic skeletal pose evaluation, blending, and CPU linear-blend skinning.

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use zulvox_contract::AnimatorComponent;

use crate::loader::{AnimChannel, ChannelInterpolation, ChannelPath, SkinnedAsset};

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

enum SampledValue {
    Exact([f32; 4]),
    Linear {
        v0: [f32; 4],
        v1: [f32; 4],
        alpha: f32,
    },
    Cubic {
        interp: [f32; 4],
    },
}

#[inline]
fn hermite_cubic(
    v0: [f32; 4],
    b0: [f32; 4],
    v1: [f32; 4],
    a1: [f32; 4],
    s: f32,
    dt: f32,
) -> [f32; 4] {
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    [
        h00 * v0[0] + dt * h10 * b0[0] + h01 * v1[0] + dt * h11 * a1[0],
        h00 * v0[1] + dt * h10 * b0[1] + h01 * v1[1] + dt * h11 * a1[1],
        h00 * v0[2] + dt * h10 * b0[2] + h01 * v1[2] + dt * h11 * a1[2],
        h00 * v0[3] + dt * h10 * b0[3] + h01 * v1[3] + dt * h11 * a1[3],
    ]
}

fn sample_channel(ch: &AnimChannel, t_sample: f32) -> SampledValue {
    let len = ch.times.len();
    if len == 1 || t_sample <= ch.times[0] {
        return SampledValue::Exact(ch.values[0]);
    }
    if t_sample >= ch.times[len - 1] {
        return SampledValue::Exact(ch.values[len - 1]);
    }
    let idx = ch.times.partition_point(|&tk| tk <= t_sample);
    let i1 = idx.clamp(1, len - 1);
    let i0 = i1 - 1;
    if ch.step || ch.interpolation == ChannelInterpolation::Step {
        return SampledValue::Exact(ch.values[i0]);
    }
    let dt = ch.times[i1] - ch.times[i0];
    if dt <= 1e-8 {
        return SampledValue::Exact(ch.values[i0]);
    }
    let alpha = ((t_sample - ch.times[i0]) / dt).clamp(0.0, 1.0);
    if ch.interpolation == ChannelInterpolation::CubicSpline
        && ch.in_tangents.len() == len
        && ch.out_tangents.len() == len
    {
        let interp = hermite_cubic(
            ch.values[i0],
            ch.out_tangents[i0],
            ch.values[i1],
            ch.in_tangents[i1],
            alpha,
            dt,
        );
        return SampledValue::Cubic { interp };
    }
    SampledValue::Linear {
        v0: ch.values[i0],
        v1: ch.values[i1],
        alpha,
    }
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
        let sampled = sample_channel(ch, t_sample);
        let jp = &mut pose.locals[ch.joint_idx];
        match ch.path {
            ChannelPath::Translation => match sampled {
                SampledValue::Exact(v0) => jp.t = Vec3::new(v0[0], v0[1], v0[2]),
                SampledValue::Linear { v0, v1, alpha } => {
                    jp.t =
                        Vec3::new(v0[0], v0[1], v0[2]).lerp(Vec3::new(v1[0], v1[1], v1[2]), alpha);
                }
                SampledValue::Cubic { interp } => {
                    jp.t = Vec3::new(interp[0], interp[1], interp[2]);
                }
            },
            ChannelPath::Rotation => match sampled {
                SampledValue::Exact(v0) => {
                    jp.r = normalize_quat_safe(Quat::from_xyzw(v0[0], v0[1], v0[2], v0[3]));
                }
                SampledValue::Linear { v0, v1, alpha } => {
                    let a = normalize_quat_safe(Quat::from_xyzw(v0[0], v0[1], v0[2], v0[3]));
                    jp.r =
                        shortest_arc_slerp(a, Quat::from_xyzw(v1[0], v1[1], v1[2], v1[3]), alpha);
                }
                SampledValue::Cubic { interp } => {
                    jp.r = normalize_quat_safe(Quat::from_xyzw(
                        interp[0], interp[1], interp[2], interp[3],
                    ));
                }
            },
            ChannelPath::Scale => match sampled {
                SampledValue::Exact(v0) => jp.s = Vec3::new(v0[0], v0[1], v0[2]),
                SampledValue::Linear { v0, v1, alpha } => {
                    jp.s =
                        Vec3::new(v0[0], v0[1], v0[2]).lerp(Vec3::new(v1[0], v1[1], v1[2]), alpha);
                }
                SampledValue::Cubic { interp } => {
                    jp.s = Vec3::new(interp[0], interp[1], interp[2]);
                }
            },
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

/// Deterministic damped impulse hit-reaction state (`v3.0.0`, `GAP-G4`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HitReactionState {
    pub impulse: [f32; 3],
    pub elapsed_s: f32,
    pub duration_s: f32,
}

/// Resolves a skeleton joint index by exact name, with ergonomic aliases for procedural 7-joint rigs.
pub fn resolve_joint_index(asset: &SkinnedAsset, bone_name: &str) -> Option<usize> {
    if let Some(i) = asset.joints.iter().position(|j| j.name == bone_name) {
        return Some(i);
    }
    let alias = match bone_name {
        "hand_r" => "arm_r",
        "hand_l" => "arm_l",
        "back" | "chest" | "spine" => "torso",
        "foot_l" => "leg_l",
        "foot_r" => "leg_r",
        _ => return None,
    };
    asset.joints.iter().position(|j| j.name == alias)
}

/// Computes parent-to-child model-space world matrices for every joint in `asset`.
pub fn compute_joint_world_matrices(asset: &SkinnedAsset, pose: &SkinPose) -> Vec<Mat4> {
    let n = asset.joints.len();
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
    let mut globals = vec![None; n];
    let mut visiting = vec![false; n];
    (0..n)
        .map(|i| resolve_global_matrix(i, asset, &local_mats, &mut globals, &mut visiting))
        .collect()
}

/// Returns the model-space transform matrix of `bone_name` (supporting procedural rig aliases).
pub fn joint_world_transform(
    asset: &SkinnedAsset,
    pose: &SkinPose,
    bone_name: &str,
) -> Option<Mat4> {
    let idx = resolve_joint_index(asset, bone_name)?;
    let mats = compute_joint_world_matrices(asset, pose);
    mats.get(idx).copied()
}

/// Applies a deterministic damped impulse hit-reaction recoil to `torso` (or `root`/`head`).
pub fn apply_hit_reaction(asset: &SkinnedAsset, pose: &mut SkinPose, reaction: &HitReactionState) {
    if reaction.duration_s <= 0.0 || !reaction.duration_s.is_finite() {
        return;
    }
    let u = (reaction.elapsed_s / reaction.duration_s).clamp(0.0, 1.0);
    if u >= 1.0 || u <= 0.0 {
        return;
    }
    let Some(idx) = resolve_joint_index(asset, "torso")
        .or_else(|| resolve_joint_index(asset, "root"))
        .or_else(|| resolve_joint_index(asset, "head"))
    else {
        return;
    };
    let amp = (-6.0 * u).exp() * (std::f32::consts::PI * u).sin() * 1.8;
    let imp = Vec3::from_array(reaction.impulse);
    let pitch = (imp.z * 0.65 * amp).clamp(-0.6, 0.6);
    let roll = (-imp.x * 0.65 * amp).clamp(-0.6, 0.6);
    let delta_rot = Quat::from_euler(glam::EulerRot::XYZ, pitch, 0.0, roll);
    if let Some(jp) = pose.locals.get_mut(idx) {
        jp.r = normalize_quat_safe(delta_rot * jp.r);
        jp.t += Vec3::new(imp.x * 0.08 * amp, imp.y * 0.05 * amp, imp.z * 0.08 * amp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::load_skinned_glb_bytes;
    use crate::rigged_gen::{RiggedCharacterSpec, generate_rigged_character_glb};

    #[test]
    fn v30_joint_world_transform_and_hit_reaction() {
        let glb = generate_rigged_character_glb(&RiggedCharacterSpec::preset("hero", 7))
            .expect("generate hero glb");
        let asset = load_skinned_glb_bytes(&glb).expect("load skinned hero");

        assert!(resolve_joint_index(&asset, "hand_r").is_some());
        let p0 = evaluate_clip(&asset, "walk", 0.0, true);
        let p1 = evaluate_clip(&asset, "walk", 0.35, true);
        let m0 = joint_world_transform(&asset, &p0, "hand_r").expect("hand_r at t=0");
        let m1 = joint_world_transform(&asset, &p1, "hand_r").expect("hand_r at t=0.35");
        let (_, _, t0) = m0.to_scale_rotation_translation();
        let (_, _, t1) = m1.to_scale_rotation_translation();
        assert!(
            (t1 - t0).length() > 0.01,
            "expected hand_r to move in walk clip"
        );

        let mut hit_pose = p0.clone();
        let torso_idx = resolve_joint_index(&asset, "torso").expect("torso");
        apply_hit_reaction(
            &asset,
            &mut hit_pose,
            &HitReactionState {
                impulse: [0.0, 0.0, -1.0],
                elapsed_s: 0.08,
                duration_s: 0.35,
            },
        );
        assert_ne!(hit_pose.locals[torso_idx].r, p0.locals[torso_idx].r);

        let mut done_pose = p0.clone();
        apply_hit_reaction(
            &asset,
            &mut done_pose,
            &HitReactionState {
                impulse: [0.0, 0.0, -1.0],
                elapsed_s: 0.35,
                duration_s: 0.35,
            },
        );
        assert_eq!(done_pose.locals[torso_idx].r, p0.locals[torso_idx].r);
    }
}
