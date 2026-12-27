//! GPU-free rendering, camera projection, and `/inspect` perception contracts for `zulvox-query`.
//!
//! Keeps `zulvox-query` completely free of `wgpu`/`winit`/`gltf`/`image` dependencies while
//! allowing `zulvox-render` to plug into served workers via `RenderBackend`.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    CameraKind, CameraProjection, Component, GraphicsCapabilities, GraphicsSettings,
    SplitScreenConfig,
};
use zulvox_profiler::FrameSample;
use zulvox_sim::{EntityState, ExtractedFrameData, World};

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_height: Option<u32>,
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
    /// Optional logical UI scale factor override (`0.5..=4.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_scale: Option<f32>,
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
    pub frame_id: u64,
    pub state_revision: u64,
    pub content_revision: String,
    pub frame_sample: Option<FrameSample>,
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
    #[serde(default)]
    pub frame_id: u64,
    #[serde(default)]
    pub state_revision: u64,
    #[serde(default)]
    pub content_revision: String,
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

    fn supports_extracted_rendering(&self) -> bool {
        false
    }

    fn render_png_extracted(
        &self,
        _extracted: Arc<ExtractedFrameData>,
        _req: &RenderFrameRequest,
    ) -> Result<RenderedFrame, String> {
        Err("render_png_extracted unsupported by this backend".to_string())
    }

    fn inspect_extracted(
        &self,
        _extracted: Arc<ExtractedFrameData>,
        _req: &InspectRequest,
    ) -> Result<InspectReport, String> {
        Err("inspect_extracted unsupported by this backend".to_string())
    }

    fn take_last_frame_sample(&self) -> Option<FrameSample> {
        None
    }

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

fn norm_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len <= 1e-6 || !len.is_finite() {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        let inv = 1.0 / len;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    }
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    norm_quat([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ])
}

/// Resolves an entity's interpolated world TRS `(position, rotation, scale)` by walking its
/// `parent` hierarchy with cycle protection.
pub fn resolve_entity_world_transform(
    world: &World,
    id: &str,
    alpha: f32,
) -> Option<([f32; 3], [f32; 4], [f32; 3])> {
    resolve_entity_world_transform_in(&world.entities, id, alpha)
}

fn resolve_entity_world_transform_in(
    entities: &BTreeMap<String, EntityState>,
    id: &str,
    alpha: f32,
) -> Option<([f32; 3], [f32; 4], [f32; 3])> {
    let a = alpha.clamp(0.0, 1.0);
    let mut chain: Vec<&str> = Vec::with_capacity(8);
    let mut cur = id;
    while let Some(ent) = entities.get(cur) {
        if chain.contains(&cur) {
            break;
        }
        chain.push(cur);
        match ent.parent.as_deref() {
            Some(pid) if !pid.is_empty() && entities.contains_key(pid) => cur = pid,
            _ => break,
        }
    }
    if chain.is_empty() {
        return None;
    }
    let mut pos = [0.0_f32; 3];
    let mut rot = [0.0_f32, 0.0, 0.0, 1.0];
    let mut scale = [1.0_f32; 3];
    for eid in chain.into_iter().rev() {
        let ent = entities.get(eid)?;
        let lp = lerp3(ent.prev_transform.position, ent.transform.position, a);
        let lr = slerp_quat(ent.prev_transform.rotation, ent.transform.rotation, a);
        let ls = lerp3(ent.prev_transform.scale, ent.transform.scale, a);
        let scaled = [lp[0] * scale[0], lp[1] * scale[1], lp[2] * scale[2]];
        pos = add3(pos, quat_rotate(rot, scaled));
        rot = quat_mul(rot, lr);
        scale = [scale[0] * ls[0], scale[1] * ls[1], scale[2] * ls[2]];
    }
    Some((pos, rot, scale))
}

fn quat_from_yxz(yaw: f32, pitch: f32) -> [f32; 4] {
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sx, cx) = (pitch * 0.5).sin_cos();
    norm_quat([cy * sx, sy * cx, -sy * sx, cy * cx])
}

fn yaw_only_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let fwd = quat_rotate(norm_quat(q), [0.0, 0.0, -1.0]);
    let len_xz = (fwd[0] * fwd[0] + fwd[2] * fwd[2]).sqrt();
    if len_xz <= 1e-4 {
        return v;
    }
    let yaw = (-fwd[0]).atan2(-fwd[2]);
    let (s, c) = yaw.sin_cos();
    [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c]
}

fn slerp_quat(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let qa = norm_quat(a);
    let mut qb = norm_quat(b);
    let mut dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if dot < 0.0 {
        qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
        dot = -dot;
    }
    let dot = dot.clamp(-1.0, 1.0);
    if dot > 0.9995 {
        return norm_quat([
            qa[0] + (qb[0] - qa[0]) * t,
            qa[1] + (qb[1] - qa[1]) * t,
            qa[2] + (qb[2] - qa[2]) * t,
            qa[3] + (qb[3] - qa[3]) * t,
        ]);
    }
    let theta_0 = dot.acos();
    let theta = theta_0 * t;
    let sin_theta_0 = theta_0.sin();
    let s0 = (theta_0 - theta).sin() / sin_theta_0;
    let s1 = theta.sin() / sin_theta_0;
    norm_quat([
        qa[0] * s0 + qb[0] * s1,
        qa[1] * s0 + qb[1] * s1,
        qa[2] * s0 + qb[2] * s1,
        qa[3] * s0 + qb[3] * s1,
    ])
}

struct CameraWorldView<'a> {
    entities: &'a BTreeMap<String, EntityState>,
    camera_rig: &'a zulvox_sim::CameraRigState,
    world: Option<&'a World>,
    extracted: Option<&'a ExtractedFrameData>,
}

impl<'a> CameraWorldView<'a> {
    fn from_world(world: &'a World) -> Self {
        Self {
            entities: &world.entities,
            camera_rig: &world.camera_rig,
            world: Some(world),
            extracted: None,
        }
    }

    fn from_extracted(extracted: &'a ExtractedFrameData) -> Self {
        Self {
            entities: &extracted.entities,
            camera_rig: &extracted.camera_rig,
            world: None,
            extracted: Some(extracted),
        }
    }

    fn camera_orbit_angles(&self, id: &str) -> Option<[f32; 2]> {
        if let Some(w) = self.world {
            w.camera_orbit_angles(id)
        } else if let Some(ex) = self.extracted {
            ex.camera_orbit_angles(id)
        } else {
            None
        }
    }

    fn vcam_rail_position(&self, vcid: &str, spline_id: &str, progress: f32) -> Option<[f32; 3]> {
        if let Some(w) = self.world {
            w.sample_spline_world(spline_id, progress)
                .map(|s| s.position)
        } else if let Some(ex) = self.extracted {
            ex.spline_samples_for_vcams.get(vcid).copied()
        } else {
            None
        }
    }

    fn camera_pullback_hit_distance(
        &self,
        cam_id: &str,
        look_at: [f32; 3],
        dir: [f32; 3],
        full_dist: f32,
        exclude: Option<&str>,
    ) -> Option<f32> {
        if let Some(w) = self.world {
            w.raycast_solid(look_at, dir, full_dist, exclude)
                .map(|h| h.distance)
        } else if let Some(ex) = self.extracted {
            ex.camera_pullback_hits.get(cam_id).copied()
        } else {
            None
        }
    }
}

/// Resolves the active camera basis in pure Rust math (shared logically with `zulvox-render`).
pub fn resolve_camera_basis(
    world: &World,
    alpha: f32,
    override_cam: Option<&CameraOverride>,
) -> CameraBasisInfo {
    resolve_camera_basis_in(&CameraWorldView::from_world(world), alpha, override_cam)
}

/// Resolves the active camera basis from an immutable [`ExtractedFrameData`] snapshot.
pub fn resolve_camera_basis_extracted(
    extracted: &ExtractedFrameData,
    alpha: f32,
    override_cam: Option<&CameraOverride>,
) -> CameraBasisInfo {
    resolve_camera_basis_in(
        &CameraWorldView::from_extracted(extracted),
        alpha,
        override_cam,
    )
}

fn resolve_camera_basis_in(
    view: &CameraWorldView<'_>,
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

    let primary = view
        .entities
        .values()
        .find_map(|e| match e.components.get("camera") {
            Some(Component::Camera(c)) if c.primary && e.alive => Some((e, c)),
            _ => None,
        })
        .or_else(|| {
            view.entities
                .values()
                .find_map(|e| match e.components.get("camera") {
                    Some(Component::Camera(c)) if e.alive => Some((e, c)),
                    _ => None,
                })
        });

    let base_cam = if let Some((cam_ent, cam)) = primary {
        build_camera_basis_from_entity_in(view, cam_ent, cam, a)
    } else {
        CameraBasisInfo {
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
        }
    };

    // Resolve highest-priority enabled virtual camera (outside `StateDigest`).
    let mut best_vcam: Option<(i32, &str)> = None;
    for (eid, ent) in view.entities {
        if !ent.alive {
            continue;
        }
        if let Some(Component::VirtualCamera(vc)) = ent.components.get("virtualCamera") {
            let enabled = view
                .camera_rig
                .enabled_overrides
                .get(eid)
                .copied()
                .unwrap_or(vc.enabled);
            if !enabled {
                continue;
            }
            let prio = view
                .camera_rig
                .priority_overrides
                .get(eid)
                .copied()
                .unwrap_or(vc.priority);
            if best_vcam.is_none_or(|(bp, bid)| prio > bp || (prio == bp && eid.as_str() < bid)) {
                best_vcam = Some((prio, eid.as_str()));
            }
        }
    }

    let mut result = if let Some((_, vcid)) = best_vcam {
        let cur = build_vcam_basis_in(view, vcid, &base_cam, a);
        let dur = view.camera_rig.blend_duration_s;
        if dur > 1e-4
            && view.camera_rig.blend_elapsed_s < dur
            && let Some(prev_id) = view.camera_rig.prev_vcam.as_deref()
            && prev_id != vcid
        {
            let prev = if view
                .entities
                .get(prev_id)
                .is_some_and(|e| e.alive && e.components.contains_key("virtualCamera"))
            {
                build_vcam_basis_in(view, prev_id, &base_cam, a)
            } else {
                base_cam.clone()
            };
            let u = (view.camera_rig.blend_elapsed_s / dur).clamp(0.0, 1.0);
            let t = match view.camera_rig.blend_curve {
                zulvox_contract::CameraBlendCurve::Linear => u,
                zulvox_contract::CameraBlendCurve::Cubic => 1.0 - (1.0 - u).powi(3),
                zulvox_contract::CameraBlendCurve::EaseInOut => u * u * (3.0 - 2.0 * u),
            };
            CameraBasisInfo {
                entity_id: cur.entity_id,
                projection: cur.projection,
                eye: lerp3(prev.eye, cur.eye, t),
                target: lerp3(prev.target, cur.target, t),
                up: cur.up,
                fov_deg: prev.fov_deg + (cur.fov_deg - prev.fov_deg) * t,
                ortho_size: prev.ortho_size + (cur.ortho_size - prev.ortho_size) * t,
                near: cur.near,
                far: cur.far,
                pixels_per_unit: cur.pixels_per_unit,
                pixel_snap: cur.pixel_snap,
            }
        } else {
            cur
        }
    } else {
        base_cam
    };

    // Apply deterministic harmonic trauma shake (outside `StateDigest`).
    let trauma = view.camera_rig.shake_trauma;
    if trauma > 1e-4 {
        let amp = trauma * trauma * view.camera_rig.shake_max_offset.max(0.05);
        let tt = view.camera_rig.shake_time_s * 37.0;
        let ox = (tt * 1.13).sin() * amp;
        let oy = (tt * 1.71 + 1.2).sin() * amp * 0.8;
        let oz = if result.projection == "orthographic" {
            0.0
        } else {
            (tt * 0.97 + 2.4).cos() * amp * 0.35
        };
        result.eye = add3(result.eye, [ox, oy, oz]);
        result.target = add3(result.target, [ox * 0.5, oy * 0.5, 0.0]);
    }
    result
}

fn build_vcam_basis_in(
    view: &CameraWorldView<'_>,
    vcid: &str,
    base: &CameraBasisInfo,
    a: f32,
) -> CameraBasisInfo {
    let Some(ent) = view.entities.get(vcid) else {
        return base.clone();
    };
    let Some(Component::VirtualCamera(vc)) = ent.components.get("virtualCamera") else {
        return base.clone();
    };
    let (vpos, vrot, _) = resolve_entity_world_transform_in(view.entities, vcid, a).unwrap_or((
        ent.world_transform.position,
        ent.world_transform.rotation,
        ent.world_transform.scale,
    ));
    let target_ent = vc.target.as_deref().and_then(|tid| view.entities.get(tid));
    let (tgt_base, tgt_vel) = if let Some(te) = target_ent {
        let tp = resolve_entity_world_transform_in(view.entities, &te.id, a)
            .map(|(p, _, _)| p)
            .unwrap_or(te.world_transform.position);
        (tp, te.linear_velocity)
    } else {
        (vpos, [0.0, 0.0, 0.0])
    };
    let mut look = add3(tgt_base, vc.target_offset);
    if vc.look_ahead.abs() > 1e-4 {
        look = add3(look, scale3(tgt_vel, vc.look_ahead));
    }
    let eye = match vc.mode {
        zulvox_contract::VirtualCameraMode::Rail => {
            if let Some(se_id) = vc.rail_spline.as_deref()
                && let Some(pos) = view.vcam_rail_position(vcid, se_id, vc.rail_progress)
            {
                add3(pos, vc.offset)
            } else {
                add3(look, vc.offset)
            }
        }
        zulvox_contract::VirtualCameraMode::Orbit => {
            let dir = quat_rotate(vrot, [0.0, 0.0, 1.0]);
            add3(look, scale3(dir, vc.distance.max(0.5)))
        }
        zulvox_contract::VirtualCameraMode::Dolly => {
            let off_len = dot3(vc.offset, vc.offset).sqrt();
            if off_len > 1e-4 {
                add3(look, scale3(vc.offset, vc.distance.max(0.5) / off_len))
            } else {
                add3(look, [0.0, 0.0, vc.distance.max(0.5)])
            }
        }
        zulvox_contract::VirtualCameraMode::Follow => {
            let mut desired = add3(look, vc.offset);
            if vc.deadzone[0] > 0.0 {
                let dx = tgt_base[0] - vpos[0];
                if dx.abs() < vc.deadzone[0] {
                    desired[0] = vpos[0] + vc.offset[0];
                }
            }
            if vc.deadzone[1] > 0.0 {
                let dy = tgt_base[1] - vpos[1];
                if dy.abs() < vc.deadzone[1] {
                    desired[1] = vpos[1] + vc.offset[1];
                }
            }
            desired
        }
    };
    let mut out_eye = eye;
    if base.projection == "orthographic" && vc.ortho_size.is_some() {
        out_eye[2] = out_eye[2].max(5.0);
    }
    CameraBasisInfo {
        entity_id: Some(vcid.to_string()),
        projection: if vc.ortho_size.is_some() {
            "orthographic".to_string()
        } else {
            base.projection.clone()
        },
        eye: out_eye,
        target: look,
        up: [0.0, 1.0, 0.0],
        fov_deg: vc.fov.unwrap_or(base.fov_deg),
        ortho_size: vc.ortho_size.unwrap_or(base.ortho_size),
        near: base.near,
        far: base.far,
        pixels_per_unit: base.pixels_per_unit,
        pixel_snap: base.pixel_snap,
    }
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
    resolve_camera_basis_for_player_in(&CameraWorldView::from_world(world), alpha, player_index)
}

/// Resolves the camera basis for a specific split-screen `player_index` from [`ExtractedFrameData`].
pub fn resolve_camera_basis_for_player_extracted(
    extracted: &ExtractedFrameData,
    alpha: f32,
    player_index: u8,
) -> CameraBasisInfo {
    resolve_camera_basis_for_player_in(
        &CameraWorldView::from_extracted(extracted),
        alpha,
        player_index,
    )
}

fn resolve_camera_basis_for_player_in(
    view: &CameraWorldView<'_>,
    alpha: f32,
    player_index: u8,
) -> CameraBasisInfo {
    let a = alpha.clamp(0.0, 1.0);
    if let Some((cam_ent, cam)) =
        view.entities
            .values()
            .find_map(|e| match e.components.get("camera") {
                Some(Component::Camera(c)) if e.alive && c.player_index == Some(player_index) => {
                    Some((e, c))
                }
                _ => None,
            })
    {
        return build_camera_basis_from_entity_in(view, cam_ent, cam, a);
    }

    if player_index == 0 {
        return resolve_camera_basis_in(view, a, None);
    }

    let base = resolve_camera_basis_in(view, a, None);
    if let Some(player_ent) = view.entities.values().find(|e| {
        e.alive
            && matches!(
                e.components.get("controller"),
                Some(Component::Controller(ctrl)) if ctrl.player_index == Some(player_index)
            )
    }) {
        let tp = resolve_entity_world_transform_in(view.entities, &player_ent.id, a)
            .map(|(p, _, _)| p)
            .unwrap_or_else(|| {
                lerp3(
                    player_ent.prev_transform.position,
                    player_ent.transform.position,
                    a,
                )
            });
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

fn build_camera_basis_from_entity_in(
    view: &CameraWorldView<'_>,
    cam_ent: &zulvox_sim::EntityState,
    cam: &zulvox_contract::CameraComponent,
    a: f32,
) -> CameraBasisInfo {
    let (cam_pos, cam_rot, _) = resolve_entity_world_transform_in(view.entities, &cam_ent.id, a)
        .unwrap_or_else(|| {
            (
                lerp3(
                    cam_ent.prev_transform.position,
                    cam_ent.transform.position,
                    a,
                ),
                slerp_quat(
                    cam_ent.prev_transform.rotation,
                    cam_ent.transform.rotation,
                    a,
                ),
                lerp3(cam_ent.prev_transform.scale, cam_ent.transform.scale, a),
            )
        });
    let target_world = cam
        .target
        .as_deref()
        .and_then(|tid| resolve_entity_world_transform_in(view.entities, tid, a));

    let projection = match (cam.kind, cam.projection) {
        (CameraKind::Ortho2d, _) | (_, CameraProjection::Orthographic) => "orthographic",
        _ => "perspective",
    };
    let ppu = cam.pixels_per_unit.unwrap_or(16.0).max(1.0);
    let pixel_snap = cam.pixel_snap.unwrap_or(false);

    let (mut eye, mut target) = match cam.kind {
        CameraKind::Ortho2d => {
            let center = target_world
                .map(|(tp, _, _)| tp)
                .unwrap_or([cam_pos[0], cam_pos[1], 0.0]);
            let ex = center[0];
            let ey = center[1];
            ([ex, ey, cam_pos[2].max(5.0)], [ex, ey, 0.0])
        }
        CameraKind::Follow | CameraKind::ThirdPerson | CameraKind::Orbit => {
            if let Some((tp, t_rot, _)) = target_world {
                let look_at = add3(tp, cam.target_offset.unwrap_or([0.0, 0.0, 0.0]));
                let dist = cam.distance.unwrap_or(10.0).max(1.0);
                let cr = norm_quat(cam_rot);
                let is_cam_rotated = (1.0 - cr[3].abs()) > 1e-4;
                let mut desired_eye =
                    if let Some([yaw, pitch]) = view.camera_orbit_angles(&cam_ent.id) {
                        let orbit_rot = quat_from_yxz(yaw, -pitch);
                        add3(look_at, quat_rotate(orbit_rot, [0.0, 0.0, dist]))
                    } else if is_cam_rotated {
                        add3(look_at, quat_rotate(cr, [0.0, 0.0, dist]))
                    } else if cam.kind == CameraKind::ThirdPerson {
                        add3(
                            look_at,
                            yaw_only_rotate(t_rot, [0.0, dist * 0.55, dist * 0.95]),
                        )
                    } else {
                        [
                            look_at[0],
                            look_at[1] + dist * 0.55,
                            look_at[2] + dist * 0.95,
                        ]
                    };
                let do_pullback = cam.collision_pullback.unwrap_or(matches!(
                    cam.kind,
                    CameraKind::ThirdPerson | CameraKind::Orbit
                ));
                if do_pullback {
                    let delta = sub3(desired_eye, look_at);
                    let full_dist = dot3(delta, delta).sqrt();
                    if full_dist > 1e-3 {
                        let dir = scale3(delta, 1.0 / full_dist);
                        let margin = cam.collision_margin.unwrap_or(0.25).max(0.0);
                        if let Some(hit_dist) = view.camera_pullback_hit_distance(
                            &cam_ent.id,
                            look_at,
                            dir,
                            full_dist,
                            cam.target.as_deref(),
                        ) && hit_dist < full_dist
                        {
                            let clamped = (hit_dist - margin).max(0.35).min(full_dist);
                            desired_eye = add3(look_at, scale3(dir, clamped));
                        }
                    }
                }
                (desired_eye, look_at)
            } else {
                let rot = if let Some([yaw, pitch]) = view.camera_orbit_angles(&cam_ent.id) {
                    quat_from_yxz(yaw, -pitch)
                } else {
                    cam_rot
                };
                let fwd = quat_rotate(rot, [0.0, 0.0, -1.0]);
                (cam_pos, add3(cam_pos, fwd))
            }
        }
        CameraKind::FirstPerson => {
            let eye = if let Some((tp, _, _)) = target_world {
                if let Some(off) = cam.target_offset {
                    add3(tp, off)
                } else if cam_ent.parent.as_deref() == cam.target.as_deref() {
                    cam_pos
                } else {
                    tp
                }
            } else {
                cam_pos
            };
            let rot = if let Some([yaw, pitch]) = view.camera_orbit_angles(&cam_ent.id) {
                quat_from_yxz(yaw, pitch)
            } else {
                cam_rot
            };
            let fwd = quat_rotate(rot, [0.0, 0.0, -1.0]);
            (eye, add3(eye, fwd))
        }
        CameraKind::Fixed => {
            if let Some((tp, _, _)) = target_world {
                (
                    cam_pos,
                    add3(tp, cam.target_offset.unwrap_or([0.0, 0.0, 0.0])),
                )
            } else {
                let fwd = quat_rotate(cam_rot, [0.0, 0.0, -1.0]);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn third_person_and_orbit_camera_respect_rotation_target_offset_and_wall_pullback() {
        let q_90 = [
            0.0_f32,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        let raw = serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "CamTest", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "target",
                    "name": "Target",
                    "transform": { "position": [0.0, 1.0, 0.0], "rotation": q_90, "scale": [1.0, 1.0, 1.0] },
                    "components": {}
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "camera": {
                            "kind": "third-person",
                            "primary": true,
                            "target": "target",
                            "distance": 10.0,
                            "targetOffset": [0.0, 1.5, 0.0]
                        }
                    }
                },
                {
                    "id": "wall",
                    "name": "Wall",
                    "transform": { "position": [4.0, 4.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "collider": { "shape": "box", "size": [1.0, 8.0, 6.0] },
                        "rigidbody": { "kind": "static" }
                    }
                }
            ]
        });
        let scene = zulvox_contract::parse_scene_json(&raw.to_string()).unwrap();
        let world = World::from_scene(scene, None, 1);
        let basis = resolve_camera_basis(&world, 1.0, None);
        assert!(
            (basis.target[1] - 2.5).abs() < 1e-4,
            "expected targetOffset applied: {:?}",
            basis.target
        );
        // Rotated target yaw places camera toward -X/+X instead of pure +Z, and wall at x=-4 pulls it closer.
        assert!(
            basis.eye[0].abs() > 1.0,
            "expected yaw-rotated ThirdPerson eye: {:?}",
            basis.eye
        );
        let dx = basis.eye[0] - basis.target[0];
        let dy = basis.eye[1] - basis.target[1];
        let dz = basis.eye[2] - basis.target[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        assert!(
            dist < 8.0,
            "expected wall pullback to shorten distance from ~11m, got {dist}"
        );

        // Explicit camera rotation overrides target yaw.
        let mut world2 = World::from_scene(
            zulvox_contract::parse_scene_json(
                &serde_json::json!({
                    "schemaVersion": 1,
                    "meta": { "name": "OrbitTest", "space": "3d" },
                    "assets": {},
                    "entities": [
                        { "id": "t", "name": "T", "components": {} },
                        {
                            "id": "c",
                            "name": "C",
                            "transform": { "position": [0.0, 0.0, 0.0], "rotation": q_90, "scale": [1.0, 1.0, 1.0] },
                            "components": { "camera": { "kind": "orbit", "primary": true, "target": "t", "distance": 6.0 } }
                        }
                    ]
                })
                .to_string(),
            )
            .unwrap(),
            None,
            1,
        );
        let orb = resolve_camera_basis(&world2, 1.0, None);
        assert!(
            (orb.eye[0] - 6.0).abs() < 0.05,
            "expected +X orbit eye, got {:?}",
            orb.eye
        );
        assert!(
            orb.eye[2].abs() < 0.05,
            "expected z≈0 orbit eye, got {:?}",
            orb.eye
        );
        let _ = &mut world2;
    }

    #[test]
    fn third_person_orbit_angles_and_first_person_target_offset() {
        // ThirdPerson with runtime orbit angles orbits around target independent of target rotation.
        let q_180 = [0.0_f32, 1.0, 0.0, 0.0];
        let raw_tp = serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "TpOrbit", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "player",
                    "name": "Player",
                    "transform": { "position": [0.0, 1.0, 0.0], "rotation": q_180, "scale": [1.0, 1.0, 1.0] },
                    "components": {}
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "components": {
                        "camera": {
                            "kind": "third-person",
                            "primary": true,
                            "target": "player",
                            "distance": 8.0,
                            "targetOffset": [0.0, 1.5, 0.0]
                        }
                    }
                }
            ]
        });
        let mut world_tp = World::from_scene(
            zulvox_contract::parse_scene_json(&raw_tp.to_string()).unwrap(),
            None,
            1,
        );
        // Yaw = -90 deg (camera sits at -X looking +X), pitch = 0 deg.
        world_tp.set_camera_orbit_angles("cam", -std::f32::consts::FRAC_PI_2, 0.0);
        let basis_tp = resolve_camera_basis(&world_tp, 1.0, None);
        assert!((basis_tp.target[1] - 2.5).abs() < 1e-4);
        assert!(
            (basis_tp.eye[0] - (-8.0)).abs() < 0.05,
            "expected -X eye, got {:?}",
            basis_tp.eye
        );
        assert!(
            basis_tp.eye[2].abs() < 0.05,
            "expected z≈0 eye, got {:?}",
            basis_tp.eye
        );

        // FirstPerson with target + targetOffset places eye at target + offset and looks along orbit angles.
        let raw_fp = serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "FpTarget", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "player",
                    "name": "Player",
                    "transform": { "position": [3.0, 1.0, -2.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {}
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "components": {
                        "camera": {
                            "kind": "first-person",
                            "primary": true,
                            "target": "player",
                            "targetOffset": [0.0, 1.6, 0.0],
                            "orbitYawDeg": -90.0,
                            "orbitPitchDeg": 0.0
                        }
                    }
                }
            ]
        });
        let world_fp = World::from_scene(
            zulvox_contract::parse_scene_json(&raw_fp.to_string()).unwrap(),
            None,
            1,
        );
        let basis_fp = resolve_camera_basis(&world_fp, 1.0, None);
        assert!((basis_fp.eye[0] - 3.0).abs() < 1e-4);
        assert!((basis_fp.eye[1] - 2.6).abs() < 1e-4);
        assert!((basis_fp.eye[2] - (-2.0)).abs() < 1e-4);
        // -90 deg yaw looks toward +X.
        let fwd_x = basis_fp.target[0] - basis_fp.eye[0];
        let fwd_z = basis_fp.target[2] - basis_fp.eye[2];
        assert!(
            fwd_x > 0.9 && fwd_z.abs() < 0.05,
            "expected +X look dir, got ({fwd_x}, {fwd_z})"
        );
    }
}
