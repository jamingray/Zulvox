//! Deterministic Force Volumes, Raycast Suspension Vehicles & Destructibles (`v3.2.0`, `GAP-PH1`).

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    DestructibleComponent, ForceVolumeComponent, ForceVolumeKind, ForceVolumeShape,
    VehicleComponent,
};

/// Snapshotted runtime state for a raycast suspension [`VehicleComponent`] (`0xAB`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VehicleRuntimeState {
    pub throttle: f32,
    pub steer: f32,
    pub brake: f32,
    pub speed: f32,
    pub grounded_wheels: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wheel_compressions: Vec<f32>,
}

impl VehicleRuntimeState {
    pub fn from_component(c: &VehicleComponent) -> Self {
        Self {
            throttle: 0.0,
            steer: 0.0,
            brake: 0.0,
            speed: 0.0,
            grounded_wheels: 0,
            wheel_compressions: vec![0.0; c.wheels.len()],
        }
    }
}

/// Snapshotted runtime state for a fracture-swap [`DestructibleComponent`] (`0xAB`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DestructibleRuntimeState {
    pub hp: f32,
    pub max_hp: f32,
    pub broken: bool,
}

impl DestructibleRuntimeState {
    pub fn from_component(c: &DestructibleComponent) -> Self {
        Self {
            hp: c.hp.max(0.0),
            max_hp: c.max_hp.max(0.001),
            broken: c.broken,
        }
    }
}

/// Returns `true` when world position `p` lies inside the force volume centered at `vol_pos`.
pub fn point_in_force_volume(p: [f32; 3], vol_pos: [f32; 3], fv: &ForceVolumeComponent) -> bool {
    if !fv.enabled {
        return false;
    }
    let dx = p[0] - vol_pos[0];
    let dy = p[1] - vol_pos[1];
    let dz = p[2] - vol_pos[2];
    match fv.shape {
        ForceVolumeShape::Box => {
            dx.abs() <= fv.extents[0] && dy.abs() <= fv.extents[1] && dz.abs() <= fv.extents[2]
        }
        ForceVolumeShape::Sphere => dx * dx + dy * dy + dz * dz <= fv.radius * fv.radius,
    }
}

/// Computes velocity delta `[dvx, dvy, dvz]` for a body inside `fv` over tick step `dt`.
pub fn force_volume_delta_v(
    body_pos: [f32; 3],
    body_vel: [f32; 3],
    vol_pos: [f32; 3],
    fv: &ForceVolumeComponent,
    dt: f32,
    is_jump_pad_trigger: bool,
) -> ([f32; 3], bool) {
    let mut dv = [0.0f32; 3];
    let mut jump_pad_fired = false;
    match fv.kind {
        ForceVolumeKind::Wind | ForceVolumeKind::Gravity => {
            dv[0] = fv.force[0] * dt;
            dv[1] = fv.force[1] * dt;
            dv[2] = fv.force[2] * dt;
        }
        ForceVolumeKind::Buoyancy => {
            let surface = fv.surface_y.unwrap_or(vol_pos[1] + fv.extents[1]);
            let depth = (surface - body_pos[1]).max(0.0);
            let submerge = (depth / 1.5).clamp(0.0, 2.0);
            let up = fv.fluid_density * submerge * 14.0 + fv.force[1];
            dv[0] = fv.force[0] * dt;
            dv[1] = up * dt;
            dv[2] = fv.force[2] * dt;
        }
        ForceVolumeKind::JumpPad => {
            if is_jump_pad_trigger {
                dv = fv.force;
                jump_pad_fired = true;
            }
        }
    }
    if fv.drag > 0.0 && fv.kind != ForceVolumeKind::JumpPad {
        let damp = (1.0 - (fv.drag * dt).clamp(0.0, 0.95)) - 1.0;
        dv[0] += body_vel[0] * damp;
        dv[1] += body_vel[1] * damp;
        dv[2] += body_vel[2] * damp;
    }
    (dv, jump_pad_fired)
}

/// Computes deterministic yaw angle (radians) from a unit quaternion `[x, y, z, w]`.
pub fn quat_yaw(q: [f32; 4]) -> f32 {
    let siny_cosp = 2.0 * (q[3] * q[1] + q[0] * q[2]);
    let cosy_cosp = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]);
    siny_cosp.atan2(cosy_cosp)
}

/// Builds a pure Y-axis rotation quaternion `[0, sin(yaw/2), 0, cos(yaw/2)]`.
pub fn yaw_to_quat(yaw: f32) -> [f32; 4] {
    let half = yaw * 0.5;
    [0.0, half.sin(), 0.0, half.cos()]
}
