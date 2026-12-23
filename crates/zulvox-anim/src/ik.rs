//! Analytical 2-bone IK solver with 1-bone `tipOffset` fallback (`v2.3.0`).

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use zulvox_contract::IkChainSpec;

use crate::loader::SkinnedAsset;
use crate::skin::{JointPose, SkinPose};

/// Runtime script/simulation override for an [`IkChainSpec`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IkTargetOverride {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_vector: Option<[f32; 3]>,
}

fn find_joint(asset: &SkinnedAsset, name: &str) -> Option<usize> {
    asset.joints.iter().position(|j| j.name == name)
}

fn safe_norm(v: Vec3, fallback: Vec3) -> Vec3 {
    v.try_normalize().unwrap_or(fallback)
}

fn safe_quat(q: Quat) -> Quat {
    let l2 = q.length_squared();
    if l2 > 1e-12 && l2.is_finite() {
        q * l2.sqrt().recip()
    } else {
        Quat::IDENTITY
    }
}

fn slerp_shortest(a: Quat, b: Quat, t: f32) -> Quat {
    let qa = safe_quat(a);
    let mut qb = safe_quat(b);
    if qa.dot(qb) < 0.0 {
        qb = -qb;
    }
    safe_quat(qa.slerp(qb, t.clamp(0.0, 1.0)))
}

fn compute_global_mats(asset: &SkinnedAsset, pose: &SkinPose) -> Vec<Mat4> {
    let n = asset.joints.len();
    let locals: Vec<Mat4> = asset
        .joints
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let jp = pose.locals.get(i).copied().unwrap_or(JointPose {
                t: Vec3::from_array(j.rest_translation),
                r: safe_quat(Quat::from_xyzw(
                    j.rest_rotation[0],
                    j.rest_rotation[1],
                    j.rest_rotation[2],
                    j.rest_rotation[3],
                )),
                s: Vec3::from_array(j.rest_scale),
            });
            Mat4::from_scale_rotation_translation(jp.s, safe_quat(jp.r), jp.t)
        })
        .collect();

    fn resolve(
        i: usize,
        asset: &SkinnedAsset,
        locals: &[Mat4],
        out: &mut [Option<Mat4>],
        vis: &mut [bool],
    ) -> Mat4 {
        if let Some(m) = out[i] {
            return m;
        }
        if vis[i] {
            return locals[i];
        }
        vis[i] = true;
        let m = match asset.joints[i].parent {
            Some(p) if p < locals.len() => resolve(p, asset, locals, out, vis) * locals[i],
            _ => locals[i],
        };
        vis[i] = false;
        out[i] = Some(m);
        m
    }

    let mut out = vec![None; n];
    let mut vis = vec![false; n];
    (0..n)
        .map(|i| resolve(i, asset, &locals, &mut out, &mut vis))
        .collect()
}

fn quat_from_global_mat(m: Mat4) -> Quat {
    let (_, r, _) = m.to_scale_rotation_translation();
    safe_quat(r)
}

fn rotation_between_unit(from: Vec3, to: Vec3) -> Quat {
    let a = safe_norm(from, Vec3::Y);
    let b = safe_norm(to, Vec3::Y);
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if dot > 0.999_99 {
        return Quat::IDENTITY;
    }
    if dot < -0.999_99 {
        let perp = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        return Quat::from_axis_angle(safe_norm(a.cross(perp), Vec3::Z), std::f32::consts::PI);
    }
    safe_quat(Quat::from_rotation_arc(a, b))
}

/// Applies analytical 2-bone IK (or 1-bone `tipOffset` fallback) onto `pose`.
///
/// Returns `true` if the chain was active and modified `pose`.
pub fn solve_two_bone_ik(
    asset: &SkinnedAsset,
    pose: &mut SkinPose,
    entity_world_mat: Mat4,
    chain: &IkChainSpec,
    override_opt: Option<&IkTargetOverride>,
) -> bool {
    let enabled = override_opt
        .and_then(|o| o.enabled)
        .unwrap_or(chain.enabled);
    if !enabled {
        return false;
    }
    let weight = override_opt
        .and_then(|o| o.weight)
        .unwrap_or(chain.weight);
    if !weight.is_finite() || weight <= 1e-4 {
        return false;
    }
    let w = weight.clamp(0.0, 1.0);
    let Some(world_target) = override_opt
        .and_then(|o| o.target)
        .or(chain.target)
    else {
        return false;
    };
    if !world_target.iter().all(|c| c.is_finite()) {
        return false;
    }
    let inv_world = entity_world_mat.inverse();
    let local_target = inv_world.transform_point3(Vec3::from_array(world_target));
    let pole_local = override_opt
        .and_then(|o| o.pole_vector)
        .or(chain.pole_vector)
        .map(Vec3::from_array)
        .unwrap_or(Vec3::Z);

    let Some(root_idx) = find_joint(asset, &chain.root_joint) else {
        return false;
    };
    let Some(tip_idx) = find_joint(asset, &chain.tip_joint) else {
        return false;
    };

    // Full 3-joint analytical 2-bone solver.
    if let Some(ref mid_name) = chain.mid_joint
        && let Some(mid_idx) = find_joint(asset, mid_name)
    {
        let globals = compute_global_mats(asset, pose);
        let root_pos = globals[root_idx].w_axis.truncate();
        let mid_pos = globals[mid_idx].w_axis.truncate();
        let tip_pos = globals[tip_idx].w_axis.truncate();
        let l1 = (mid_pos - root_pos).length();
        let l2 = (tip_pos - mid_pos).length();
        if l1 <= 1e-5 || l2 <= 1e-5 {
            return false;
        }
        let to_target = local_target - root_pos;
        let raw_dist = to_target.length();
        let min_d = (l1 - l2).abs() + 1e-4;
        let max_d = (l1 + l2) - 1e-4;
        let d = raw_dist.clamp(min_d, max_d);
        let dir = safe_norm(to_target, Vec3::NEG_Y);

        // Law of cosines for upper-bone angle relative to target axis.
        let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

        // Build orthonormal bend frame using pole vector.
        let mut bend_dir = pole_local - root_pos;
        bend_dir -= dir * bend_dir.dot(dir);
        if bend_dir.length_squared() < 1e-6 {
            let fallback = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            bend_dir = fallback - dir * fallback.dot(dir);
        }
        let bend_unit = safe_norm(bend_dir, Vec3::Z);

        let desired_mid = root_pos + (dir * cos_a + bend_unit * sin_a) * l1;
        let desired_tip = root_pos + dir * d;

        // Rotate root joint so its upper limb aligns with desired_mid.
        let orig_root_g = quat_from_global_mat(globals[root_idx]);
        let root_parent_g = asset.joints[root_idx]
            .parent
            .filter(|&p| p < globals.len())
            .map(|p| quat_from_global_mat(globals[p]))
            .unwrap_or(Quat::IDENTITY);
        let delta_root = rotation_between_unit(mid_pos - root_pos, desired_mid - root_pos);
        let new_root_g = safe_quat(delta_root * orig_root_g);
        let target_root_local = safe_quat(root_parent_g.inverse() * new_root_g);
        pose.locals[root_idx].r = slerp_shortest(pose.locals[root_idx].r, target_root_local, w);

        // Recompute globals after root rotation to solve knee/mid bone exactly.
        let globals2 = compute_global_mats(asset, pose);
        let mid_pos2 = globals2[mid_idx].w_axis.truncate();
        let tip_pos2 = globals2[tip_idx].w_axis.truncate();
        let orig_mid_g = quat_from_global_mat(globals2[mid_idx]);
        let mid_parent_g = asset.joints[mid_idx]
            .parent
            .filter(|&p| p < globals2.len())
            .map(|p| quat_from_global_mat(globals2[p]))
            .unwrap_or(Quat::IDENTITY);
        let delta_mid = rotation_between_unit(tip_pos2 - mid_pos2, desired_tip - mid_pos2);
        let new_mid_g = safe_quat(delta_mid * orig_mid_g);
        let target_mid_local = safe_quat(mid_parent_g.inverse() * new_mid_g);
        pose.locals[mid_idx].r = slerp_shortest(pose.locals[mid_idx].r, target_mid_local, w);
        return true;
    }

    // 1-bone / 2-joint fallback (e.g. 7-joint procedural humanoid leg_l/leg_r with tipOffset).
    let globals = compute_global_mats(asset, pose);
    let root_pos = globals[root_idx].w_axis.truncate();
    let tip_offset = chain.tip_offset.map(Vec3::from_array).unwrap_or(Vec3::ZERO);
    let curr_tip = globals[tip_idx].transform_point3(tip_offset);
    let curr_vec = curr_tip - root_pos;
    let want_vec = local_target - root_pos;
    if curr_vec.length_squared() < 1e-6 || want_vec.length_squared() < 1e-6 {
        return false;
    }
    let full_delta = rotation_between_unit(curr_vec, want_vec);
    let (axis, angle) = full_delta.to_axis_angle();
    let clamped_angle = angle.clamp(-60.0_f32.to_radians(), 60.0_f32.to_radians());
    let delta = Quat::from_axis_angle(axis, clamped_angle);

    let orig_g = quat_from_global_mat(globals[root_idx]);
    let parent_g = asset.joints[root_idx]
        .parent
        .filter(|&p| p < globals.len())
        .map(|p| quat_from_global_mat(globals[p]))
        .unwrap_or(Quat::IDENTITY);
    let new_local = safe_quat(parent_g.inverse() * safe_quat(delta * orig_g));
    pose.locals[root_idx].r = slerp_shortest(pose.locals[root_idx].r, new_local, w);
    true
}
