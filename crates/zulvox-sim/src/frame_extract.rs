//! Single-extraction immutable presentation snapshot (`ExtractedFrameData`) for `R1`.
//!
//! Extracted once per presented frame under a brief [`World`] lock so GPU command encoding,
//! readbacks, and PNG compression never hold the simulation lock or re-query live `World` state.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use zulvox_contract::{
    AnimGraphDocument, AssetDecl, CameraKind, Component, EnvironmentConfig, ProjectUiConfig,
    SceneSpace, SplitScreenConfig, SpriteSheetDocument, TransformDoc, UiDocument,
};
use zulvox_terrain::HeightfieldGrid;
use zulvox_vfx::VfxSystem;

use crate::world::{CameraRigState, EntityState, SpriteRenderOverride, World};

/// Immutable per-frame presentation snapshot extracted once from [`World`] under a brief lock.
#[derive(Debug, Clone)]
pub struct ExtractedFrameData {
    pub frame_id: u64,
    pub captured_tick: u64,
    pub state_revision: u64,
    pub content_revision: String,
    pub stamp: String,
    pub alpha: f32,
    pub tick_rate: u32,
    pub sim_time: f64,
    pub fixed_dt: f32,
    pub scene_generation: u64,
    pub space: SceneSpace,
    pub render_profile: Option<String>,
    pub environment: Option<EnvironmentConfig>,
    pub assets: BTreeMap<String, AssetDecl>,
    pub strings: BTreeMap<String, String>,
    pub split_screen: Option<SplitScreenConfig>,
    pub ui_doc: Option<UiDocument>,
    pub ui_bindings: BTreeMap<String, String>,
    pub ui_config: ProjectUiConfig,
    pub ui_scale_override: Option<f32>,
    pub manifest_render_width: Option<u32>,
    pub manifest_render_height: Option<u32>,
    pub entities: BTreeMap<String, EntityState>,
    pub sprite_overrides: BTreeMap<String, SpriteRenderOverride>,
    pub anim_graphs: BTreeMap<String, AnimGraphDocument>,
    pub spritesheets: BTreeMap<String, SpriteSheetDocument>,
    pub terrain_grids: BTreeMap<String, Arc<HeightfieldGrid>>,
    pub vfx: VfxSystem,
    pub camera_rig: CameraRigState,
    pub camera_orbit: BTreeMap<String, [f32; 2]>,
    pub camera_pullback_hits: BTreeMap<String, f32>,
    pub controller_ground_hits: BTreeMap<String, f32>,
    pub spline_samples_for_vcams: BTreeMap<String, [f32; 3]>,
    pub cpu_extract_us: u64,
}

impl ExtractedFrameData {
    pub fn anim_graph(&self, key: &str) -> Option<&AnimGraphDocument> {
        self.anim_graphs.get(key)
    }

    pub fn camera_orbit_angles(&self, id: &str) -> Option<[f32; 2]> {
        self.camera_orbit.get(id).copied()
    }
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[0], q[1], q[2]];
    let qw = q[3];
    let t = scale3(cross3(qv, v), 2.0);
    add3(v, add3(scale3(t, qw), cross3(qv, t)))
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

fn resolve_world_trs(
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

fn clone_render_entity(ent: &EntityState) -> EntityState {
    EntityState {
        id: ent.id.clone(),
        name: ent.name.clone(),
        parent: ent.parent.clone(),
        tags: ent.tags.clone(),
        alive: ent.alive,
        visible: ent.visible,
        collider_enabled: ent.collider_enabled,
        prev_transform: ent.prev_transform,
        transform: ent.transform,
        prev_world_transform: ent.prev_world_transform,
        world_transform: ent.world_transform,
        linear_velocity: ent.linear_velocity,
        grounded: ent.grounded,
        components: ent.components.clone(),
        script_state: BTreeMap::new(),
        anim_clip: ent.anim_clip.clone(),
        anim_time: ent.anim_time,
        anim_playing: ent.anim_playing,
        anim_prev_clip: ent.anim_prev_clip.clone(),
        anim_prev_time: ent.anim_prev_time,
        anim_blend_elapsed: ent.anim_blend_elapsed,
        anim_blend_duration: ent.anim_blend_duration,
        anim_loop_override: ent.anim_loop_override,
        anim_auto_override: ent.anim_auto_override,
        anim_speed_override: ent.anim_speed_override,
        joint_enabled: ent.joint_enabled,
        joint_motor_target: ent.joint_motor_target,
        anim_graph_state: ent.anim_graph_state.clone(),
        ik_overrides: ent.ik_overrides.clone(),
        ground_entity: ent.ground_entity.clone(),
        sequence_state: None,
        behavior_state: None,
        hit_reaction: ent.hit_reaction,
        persistent: ent.persistent,
        sprite_anim_state: ent.sprite_anim_state.clone(),
        coyote_timer_s: ent.coyote_timer_s,
        jump_buffer_timer_s: ent.jump_buffer_timer_s,
        stats_state: None,
        combat_state: None,
        inventory_state: None,
        vehicle_state: None,
        destructible_state: None,
        shard_ttl_s: ent.shard_ttl_s,
    }
}

fn apply_default_font_recursive(node: &mut zulvox_contract::UiNode, default_font: &str) {
    if node
        .style
        .font_asset
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        node.style.font_asset = Some(default_font.to_string());
    }
    for child in &mut node.children {
        apply_default_font_recursive(child, default_font);
    }
}

pub(crate) fn extract_world_frame_data(
    world: &World,
    alpha: f32,
    frame_id: u64,
) -> Arc<ExtractedFrameData> {
    let t0 = Instant::now();
    let a = alpha.clamp(0.0, 1.0);

    let mut entities = BTreeMap::new();
    let mut camera_pullback_hits = BTreeMap::new();
    let mut controller_ground_hits = BTreeMap::new();
    let mut spline_samples_for_vcams = BTreeMap::new();

    for (eid, ent) in &world.entities {
        entities.insert(eid.clone(), clone_render_entity(ent));
        if !ent.alive {
            continue;
        }
        if ent.components.contains_key("controller")
            && let Some(hit) = world.raycast_solid(
                ent.world_transform.position,
                [0.0, -1.0, 0.0],
                40.0,
                Some(eid),
            )
        {
            controller_ground_hits.insert(eid.clone(), hit.distance);
        }
        if let Some(Component::VirtualCamera(vc)) = ent.components.get("virtualCamera")
            && let Some(se_id) = vc.rail_spline.as_deref()
            && let Some(sample) = world.sample_spline_world(se_id, vc.rail_progress)
        {
            spline_samples_for_vcams.insert(eid.clone(), sample.position);
        }
        if let Some(Component::Camera(cam)) = ent.components.get("camera")
            && matches!(
                cam.kind,
                CameraKind::Follow | CameraKind::ThirdPerson | CameraKind::Orbit
            )
            && cam.collision_pullback.unwrap_or(matches!(
                cam.kind,
                CameraKind::ThirdPerson | CameraKind::Orbit
            ))
            && let Some(target_id) = cam.target.as_deref()
            && let Some((tp, t_rot, _)) = resolve_world_trs(&world.entities, target_id, a)
        {
            let (_, cam_rot, _) = resolve_world_trs(&world.entities, eid, a).unwrap_or_else(|| {
                (
                    lerp3(ent.prev_transform.position, ent.transform.position, a),
                    slerp_quat(ent.prev_transform.rotation, ent.transform.rotation, a),
                    lerp3(ent.prev_transform.scale, ent.transform.scale, a),
                )
            });
            let look_at = add3(tp, cam.target_offset.unwrap_or([0.0, 0.0, 0.0]));
            let dist = cam.distance.unwrap_or(10.0).max(1.0);
            let cr = norm_quat(cam_rot);
            let is_cam_rotated = (1.0 - cr[3].abs()) > 1e-4;
            let desired_eye = if let Some([yaw, pitch]) = world.camera_orbit_angles(eid) {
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
            let delta = sub3(desired_eye, look_at);
            let full_dist = dot3(delta, delta).sqrt();
            if full_dist > 1e-3 {
                let dir = scale3(delta, 1.0 / full_dist);
                if let Some(hit) = world.raycast_solid(look_at, dir, full_dist, Some(target_id)) {
                    camera_pullback_hits.insert(eid.clone(), hit.distance);
                }
            }
        }
    }

    let mut terrain_grids: BTreeMap<String, Arc<HeightfieldGrid>> = BTreeMap::new();
    for (id, prep) in &world.prepared_terrains {
        terrain_grids.insert(id.clone(), Arc::clone(&prep.grid));
    }
    for (id, grid) in &world.terrain_grids {
        terrain_grids
            .entry(id.clone())
            .or_insert_with(|| Arc::new(grid.clone()));
    }

    let ui_doc = world.scene.ui.as_ref().map(|raw| {
        let mut doc = world.apply_ui_overrides(raw);
        if let Some(ref df) = world.ui_config.default_font_asset
            && !df.trim().is_empty()
        {
            apply_default_font_recursive(&mut doc.root, df);
        }
        doc
    });
    let ui_bindings = if ui_doc.is_some() {
        world.ui_bindings()
    } else {
        BTreeMap::new()
    };

    let vfx = if world.vfx.total_particles() > 0 || world.vfx.total_trail_points() > 0 {
        world.vfx.clone()
    } else {
        VfxSystem::default()
    };

    let cpu_extract_us = (t0.elapsed().as_micros().min(u64::MAX as u128) as u64).max(1);

    Arc::new(ExtractedFrameData {
        frame_id,
        captured_tick: world.clock.tick,
        state_revision: world.state_revision,
        content_revision: world.content_revision().to_string(),
        stamp: world.stamp(),
        alpha: a,
        tick_rate: world.clock.tick_rate,
        sim_time: world.clock.sim_time,
        fixed_dt: world.clock.fixed_dt as f32,
        scene_generation: world.scene_generation,
        space: world.scene.meta.space,
        render_profile: world.render_profile.clone(),
        environment: world.scene.meta.environment.clone(),
        assets: world.scene.assets.clone(),
        strings: world.scene.meta.strings.clone(),
        split_screen: world
            .scene
            .meta
            .multiplayer
            .as_ref()
            .and_then(|m| m.split_screen.clone()),
        ui_doc,
        ui_bindings,
        ui_config: world.ui_config.clone(),
        ui_scale_override: world.ui_scale_override,
        manifest_render_width: world.manifest_render_width,
        manifest_render_height: world.manifest_render_height,
        entities,
        sprite_overrides: world.sprite_overrides.clone(),
        anim_graphs: world.anim_graphs.clone(),
        spritesheets: world.spritesheets.clone(),
        terrain_grids,
        vfx,
        camera_rig: world.camera_rig.clone(),
        camera_orbit: world.camera_orbit.clone(),
        camera_pullback_hits,
        controller_ground_hits,
        spline_samples_for_vcams,
        cpu_extract_us,
    })
}

/// Helper to interpolate an entity's world TRS inside `ExtractedFrameData` (avoiding unused warnings).
pub fn extracted_entity_world_transform_at(
    entities: &BTreeMap<String, EntityState>,
    id: &str,
    alpha: f32,
) -> Option<TransformDoc> {
    let (position, rotation, scale) = resolve_world_trs(entities, id, alpha)?;
    Some(TransformDoc {
        position,
        rotation,
        scale,
    })
}
