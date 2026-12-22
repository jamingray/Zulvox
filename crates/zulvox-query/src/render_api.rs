//! GPU-free rendering, camera projection, and `/inspect` perception contracts for `zulvox-query`.
//!
//! Keeps `zulvox-query` completely free of `wgpu`/`winit`/`gltf`/`image` dependencies while
//! allowing `zulvox-render` to plug into served workers via `RenderBackend`.

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    CameraKind, CameraProjection, Component, GraphicsCapabilities, GraphicsSettings,
    SplitScreenConfig,
};
use zulvox_sim::World;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraOverride {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ortho_size: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderFrameRequest {
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub alpha: Option<f32>,
    #[serde(default)]
    pub camera: Option<CameraOverride>,
    #[serde(default)]
    pub save_path: Option<String>,
    #[serde(default)]
    pub include_base64: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_screen: Option<SplitScreenConfig>,
}

#[derive(Debug, Clone)]
pub struct RenderedFrame {
    pub png_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub tick: u64,
    pub stamp: String,
    pub adapter: String,
    pub backend: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectRequest {
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub alpha: Option<f32>,
    #[serde(default)]
    pub camera: Option<CameraOverride>,
    #[serde(default)]
    pub focus: Vec<String>,
    #[serde(default)]
    pub pick: Option<[u32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VisibleEntityMetrics {
    pub id: String,
    pub pixel_count: u32,
    pub screen_fraction: f32,
    pub bbox_px: [u32; 4],
    pub center_px: [u32; 2],
    pub min_depth_m: f32,
    pub mean_depth_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusEntityAudit {
    pub id: String,
    pub present: bool,
    pub alive: bool,
    pub visible: bool,
    pub in_frustum: bool,
    pub occluded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occluder_id: Option<String>,
    pub screen_fraction: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projected_px: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_gap_m: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToneStats {
    pub mean_luma: f32,
    pub dark_fraction: f32,
    pub bright_fraction: f32,
    pub is_flat_black: bool,
    pub is_flat_color: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PixelPick {
    pub x: u32,
    pub y: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_m: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_pos: Option<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectReport {
    pub width: u32,
    pub height: u32,
    pub tick: u64,
    pub camera_eye: [f32; 3],
    pub camera_target: [f32; 3],
    pub projection: String,
    pub sky_fraction: f32,
    pub visible_count: usize,
    pub top_visible: Vec<VisibleEntityMetrics>,
    pub focus: Vec<FocusEntityAudit>,
    pub tone: ToneStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_pick: Option<PixelPick>,
    pub warnings: Vec<String>,
}

pub trait RenderBackend: Send + Sync {
    fn render_png(&self, world: &World, req: &RenderFrameRequest) -> Result<RenderedFrame, String>;
    fn inspect(&self, world: &World, req: &InspectRequest) -> Result<InspectReport, String>;
    fn adapter_info(&self) -> (String, String);

    fn graphics_capabilities(&self) -> Option<GraphicsCapabilities> {
        None
    }

    fn graphics_settings(&self) -> Option<GraphicsSettings> {
        None
    }

    fn set_graphics_settings(
        &self,
        _settings: Option<GraphicsSettings>,
    ) -> Result<GraphicsCapabilities, String> {
        Err("graphics settings unsupported by this backend".to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraBasisInfo {
    pub entity_id: Option<String>,
    pub projection: String,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_deg: f32,
    pub ortho_size: f32,
    pub near: f32,
    pub far: f32,
    pub pixels_per_unit: f32,
    pub pixel_snap: bool,
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f32; 3]) -> [f32; 3] {
    let len = dot3(a, a).sqrt();
    if len <= 1e-6 || !len.is_finite() {
        [0.0, 0.0, -1.0]
    } else {
        scale3(a, 1.0 / len)
    }
}

fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[0], q[1], q[2]];
    let qw = q[3];
    let t = scale3(cross3(qv, v), 2.0);
    add3(v, add3(scale3(t, qw), cross3(qv, t)))
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Resolves the active camera basis in pure Rust math (shared logically with `zulvox-render`).
pub fn resolve_camera_basis(
    world: &World,
    alpha: f32,
    override_cam: Option<&CameraOverride>,
) -> CameraBasisInfo {
    let a = alpha.clamp(0.0, 1.0);
    if let Some(ov) = override_cam {
        let proj = if ov.ortho_size.is_some() {
            "orthographic"
        } else {
            "perspective"
        };
        return CameraBasisInfo {
            entity_id: None,
            projection: proj.to_string(),
            eye: ov.eye,
            target: ov.target,
            up: [0.0, 1.0, 0.0],
            fov_deg: ov.fov_deg.unwrap_or(60.0),
            ortho_size: ov.ortho_size.unwrap_or(12.0),
            near: 0.1,
            far: 500.0,
            pixels_per_unit: 16.0,
            pixel_snap: false,
        };
    }

    let primary = world
        .entities
        .values()
        .find_map(|e| match e.components.get("camera") {
            Some(Component::Camera(c)) if c.primary && e.alive => Some((e, c)),
            _ => None,
        })
        .or_else(|| {
            world
                .entities
                .values()
                .find_map(|e| match e.components.get("camera") {
                    Some(Component::Camera(c)) if e.alive => Some((e, c)),
                    _ => None,
                })
        });

    let Some((cam_ent, cam)) = primary else {
        return CameraBasisInfo {
            entity_id: None,
            projection: "perspective".to_string(),
            eye: [0.0, 5.0, 10.0],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 60.0,
            ortho_size: 12.0,
            near: 0.1,
            far: 500.0,
            pixels_per_unit: 16.0,
            pixel_snap: false,
        };
    };

    build_camera_basis_from_entity(world, cam_ent, cam, a)
}

/// Resolves the camera basis for a specific split-screen `player_index` (`0..=3`).
///
/// Prefers an alive `CameraComponent` with `player_index == Some(player_index)`.
/// Falls back to `resolve_camera_basis` for player `0`, and for players `> 0` synthesizes
/// a follow camera behind the alive `ControllerComponent` owned by that player.
pub fn resolve_camera_basis_for_player(
    world: &World,
    alpha: f32,
    player_index: u8,
) -> CameraBasisInfo {
    let a = alpha.clamp(0.0, 1.0);
    if let Some((cam_ent, cam)) =
        world
            .entities
            .values()
            .find_map(|e| match e.components.get("camera") {
                Some(Component::Camera(c)) if e.alive && c.player_index == Some(player_index) => {
                    Some((e, c))
                }
                _ => None,
            })
    {
        return build_camera_basis_from_entity(world, cam_ent, cam, a);
    }

    if player_index == 0 {
        return resolve_camera_basis(world, a, None);
    }

    let base = resolve_camera_basis(world, a, None);
    if let Some(player_ent) = world.entities.values().find(|e| {
        e.alive
            && matches!(
                e.components.get("controller"),
                Some(Component::Controller(ctrl)) if ctrl.player_index == Some(player_index)
            )
    }) {
        let tp = lerp3(
            player_ent.prev_transform.position,
            player_ent.transform.position,
            a,
        );
        let dist = 9.0_f32;
        let is_ortho = base.projection == "orthographic";
        return CameraBasisInfo {
            entity_id: Some(format!("__split_cam_p{}", player_index + 1)),
            projection: base.projection,
            eye: if is_ortho {
                [tp[0], tp[1], base.eye[2].max(5.0)]
            } else {
                [tp[0], tp[1] + dist * 0.55, tp[2] + dist * 0.95]
            },
            target: if is_ortho { [tp[0], tp[1], 0.0] } else { tp },
            up: [0.0, 1.0, 0.0],
            fov_deg: base.fov_deg,
            ortho_size: base.ortho_size,
            near: base.near,
            far: base.far,
            pixels_per_unit: base.pixels_per_unit,
            pixel_snap: base.pixel_snap,
        };
    }

    base
}

fn build_camera_basis_from_entity(
    world: &World,
    cam_ent: &zulvox_sim::EntityState,
    cam: &zulvox_contract::CameraComponent,
    a: f32,
) -> CameraBasisInfo {
    let cam_pos = lerp3(
        cam_ent.prev_transform.position,
        cam_ent.transform.position,
        a,
    );
    let target_pos = cam
        .target
        .as_deref()
        .and_then(|tid| world.entities.get(tid))
        .map(|te| lerp3(te.prev_transform.position, te.transform.position, a));

    let projection = match (cam.kind, cam.projection) {
        (CameraKind::Ortho2d, _) | (_, CameraProjection::Orthographic) => "orthographic",
        _ => "perspective",
    };
    let ppu = cam.pixels_per_unit.unwrap_or(16.0).max(1.0);
    let pixel_snap = cam.pixel_snap.unwrap_or(false);

    let (mut eye, mut target) = match cam.kind {
        CameraKind::Ortho2d => {
            let center = target_pos.unwrap_or([cam_pos[0], cam_pos[1], 0.0]);
            let ex = center[0];
            let ey = center[1];
            ([ex, ey, cam_pos[2].max(5.0)], [ex, ey, 0.0])
        }
        CameraKind::Follow | CameraKind::ThirdPerson | CameraKind::Orbit => {
            if let Some(tp) = target_pos {
                let dist = cam.distance.unwrap_or(10.0).max(1.0);
                // Frame gently above and behind the target looking down toward player + forward path.
                ([tp[0], tp[1] + dist * 0.55, tp[2] + dist * 0.95], tp)
            } else {
                let fwd = quat_rotate(cam_ent.transform.rotation, [0.0, 0.0, -1.0]);
                (cam_pos, add3(cam_pos, fwd))
            }
        }
        CameraKind::FirstPerson => {
            let fwd = quat_rotate(cam_ent.transform.rotation, [0.0, 0.0, -1.0]);
            (cam_pos, add3(cam_pos, fwd))
        }
        CameraKind::Fixed => {
            if let Some(tp) = target_pos {
                (cam_pos, tp)
            } else {
                let fwd = quat_rotate(cam_ent.transform.rotation, [0.0, 0.0, -1.0]);
                (cam_pos, add3(cam_pos, fwd))
            }
        }
    };

    if sub3(target, eye).iter().map(|v| v * v).sum::<f32>() < 1e-6 {
        target = add3(eye, [0.0, 0.0, -1.0]);
    }
    if projection == "orthographic" && cam.kind != CameraKind::Ortho2d {
        eye = [eye[0], eye[1], eye[2].max(5.0)];
    }

    CameraBasisInfo {
        entity_id: Some(cam_ent.id.clone()),
        projection: projection.to_string(),
        eye,
        target,
        up: [0.0, 1.0, 0.0],
        fov_deg: cam.fov.unwrap_or(60.0),
        ortho_size: cam.ortho_size.unwrap_or(12.0),
        near: cam.near.unwrap_or(0.1).max(0.01),
        far: cam.far.unwrap_or(500.0).max(1.0),
        pixels_per_unit: ppu,
        pixel_snap,
    }
}

/// Pure-math projection of a world point to pixel coordinates `[px, py, viewDepth, inFront, inBounds]`.
pub fn project_world_point(
    cam: &CameraBasisInfo,
    point: [f32; 3],
    width: u32,
    height: u32,
) -> (f32, f32, f32, bool, bool) {
    let fwd = norm3(sub3(cam.target, cam.eye));
    let right = norm3(cross3(fwd, cam.up));
    let up = cross3(right, fwd);
    let rel = sub3(point, cam.eye);
    let vx = dot3(rel, right);
    let vy = dot3(rel, up);
    let vz = dot3(rel, fwd);
    let aspect = (width as f32) / (height.max(1) as f32);

    let (ndc_x, ndc_y, in_front) = if cam.projection == "orthographic" {
        let half_h = cam.ortho_size * 0.5;
        let half_w = half_h * aspect;
        (vx / half_w, vy / half_h, vz >= cam.near && vz <= cam.far)
    } else {
        let tan_half = (cam.fov_deg.to_radians() * 0.5).tan().max(1e-4);
        if vz <= cam.near {
            (0.0, 0.0, false)
        } else {
            (vx / (vz * tan_half * aspect), vy / (vz * tan_half), true)
        }
    };

    let px = (ndc_x * 0.5 + 0.5) * (width as f32);
    let py = (0.5 - ndc_y * 0.5) * (height as f32);
    let in_bounds = in_front
        && px >= 0.0
        && px < (width as f32)
        && py >= 0.0
        && py < (height as f32)
        && vz <= cam.far;
    (px, py, vz, in_front, in_bounds)
}

/// Pure-math world ray originating from pixel `(px, py)` through `cam`.
pub fn world_ray_from_pixel(
    cam: &CameraBasisInfo,
    px: f32,
    py: f32,
    width: u32,
    height: u32,
) -> ([f32; 3], [f32; 3]) {
    let fwd = norm3(sub3(cam.target, cam.eye));
    let right = norm3(cross3(fwd, cam.up));
    let up = cross3(right, fwd);
    let aspect = (width as f32) / (height.max(1) as f32);
    let ndc_x = (px / (width.max(1) as f32)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (py / (height.max(1) as f32)) * 2.0;

    if cam.projection == "orthographic" {
        let half_h = cam.ortho_size * 0.5;
        let half_w = half_h * aspect;
        let origin = add3(
            cam.eye,
            add3(scale3(right, ndc_x * half_w), scale3(up, ndc_y * half_h)),
        );
        (origin, fwd)
    } else {
        let tan_half = (cam.fov_deg.to_radians() * 0.5).tan().max(1e-4);
        let dir = norm3(add3(
            fwd,
            add3(
                scale3(right, ndc_x * tan_half * aspect),
                scale3(up, ndc_y * tan_half),
            ),
        ));
        (cam.eye, dir)
    }
}
