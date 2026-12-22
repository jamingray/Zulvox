use glam::{Mat4, Quat, Vec3};
use zulvox_contract::TransformDoc;
use zulvox_query::{
    CameraBasisInfo, CameraOverride, project_world_point, resolve_camera_basis,
    resolve_camera_basis_for_player, world_ray_from_pixel,
};
use zulvox_sim::World;

#[derive(Debug, Clone)]
pub struct ResolvedCamera {
    pub basis: CameraBasisInfo,
    pub view: Mat4,
    pub proj: Mat4,
    pub view_proj: Mat4,
    pub forward: Vec3,
    /// When pixel-snapping an orthographic 2D camera, the world-space step equal to 1 screen pixel
    /// so followed sprites, tilemaps, and camera snap in lockstep with zero relative shake.
    pub snap_step: Option<f32>,
}

/// Linearly interpolates position/scale and shortest-arc slerps rotation between ticks.
pub fn interpolate_transform(
    prev: &TransformDoc,
    curr: &TransformDoc,
    alpha: f32,
) -> (Vec3, Quat, Vec3) {
    let t = alpha.clamp(0.0, 1.0);
    let p0 = Vec3::from_array(prev.position);
    let p1 = Vec3::from_array(curr.position);
    let s0 = Vec3::from_array(prev.scale);
    let s1 = Vec3::from_array(curr.scale);
    let q0 = Quat::from_xyzw(
        prev.rotation[0],
        prev.rotation[1],
        prev.rotation[2],
        prev.rotation[3],
    )
    .normalize();
    let mut q1 = Quat::from_xyzw(
        curr.rotation[0],
        curr.rotation[1],
        curr.rotation[2],
        curr.rotation[3],
    )
    .normalize();
    if q0.dot(q1) < 0.0 {
        q1 = -q1;
    }
    let pos = p0.lerp(p1, t);
    let rot = q0.slerp(q1, t).normalize();
    let scale = s0.lerp(s1, t);
    (pos, rot, scale)
}

/// Builds the full WebGPU `[0, 1]` right-handed view-projection camera from `World`.
pub fn resolve_camera(
    world: &World,
    width: u32,
    height: u32,
    alpha: f32,
    override_cam: Option<&CameraOverride>,
) -> ResolvedCamera {
    let basis = resolve_camera_basis(world, alpha, override_cam);
    build_resolved_camera(basis, width, height)
}

/// Builds the WebGPU `[0, 1]` right-handed camera for a specific split-screen `player_index`.
pub fn resolve_camera_for_player(
    world: &World,
    width: u32,
    height: u32,
    alpha: f32,
    player_index: u8,
) -> ResolvedCamera {
    let basis = resolve_camera_basis_for_player(world, alpha, player_index);
    build_resolved_camera(basis, width, height)
}

fn build_resolved_camera(mut basis: CameraBasisInfo, width: u32, height: u32) -> ResolvedCamera {
    let snap_step = if basis.projection == "orthographic" && basis.pixel_snap {
        let step = (basis.ortho_size / (height.max(1) as f32)).max(1e-6);
        basis.eye[0] = (basis.eye[0] / step).round() * step;
        basis.eye[1] = (basis.eye[1] / step).round() * step;
        basis.target[0] = (basis.target[0] / step).round() * step;
        basis.target[1] = (basis.target[1] / step).round() * step;
        Some(step)
    } else {
        None
    };
    let eye = Vec3::from_array(basis.eye);
    let target = Vec3::from_array(basis.target);
    let up = Vec3::from_array(basis.up);
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let view = glam::camera::rh::view::look_at_mat4(eye, target, up);
    let proj = if basis.projection == "orthographic" {
        let half_h = basis.ortho_size * 0.5;
        let half_w = half_h * aspect;
        glam::camera::rh::proj::directx::orthographic(
            -half_w, half_w, -half_h, half_h, basis.near, basis.far,
        )
    } else {
        glam::camera::rh::proj::directx::perspective(
            basis.fov_deg.to_radians(),
            aspect,
            basis.near,
            basis.far,
        )
    };
    let forward = (target - eye).normalize_or(Vec3::NEG_Z);
    ResolvedCamera {
        basis,
        view,
        proj,
        view_proj: proj * view,
        forward,
        snap_step,
    }
}

pub fn project_point(
    cam: &ResolvedCamera,
    point: [f32; 3],
    width: u32,
    height: u32,
) -> (f32, f32, f32, bool, bool) {
    project_world_point(&cam.basis, point, width, height)
}

pub fn pixel_ray(
    cam: &ResolvedCamera,
    px: f32,
    py: f32,
    width: u32,
    height: u32,
) -> ([f32; 3], [f32; 3]) {
    world_ray_from_pixel(&cam.basis, px, py, width, height)
}
