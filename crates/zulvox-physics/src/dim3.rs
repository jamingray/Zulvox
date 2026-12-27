use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use rapier3d::control::{
    CharacterAutostep, CharacterCollision, CharacterLength, KinematicCharacterController,
};
use rapier3d::dynamics::{
    CCDSolver, FixedJointBuilder, GenericJoint, ImpulseJointHandle, ImpulseJointSet,
    IntegrationParameters, IslandManager, JointAxis, LockedAxes, MultibodyJointSet,
    PrismaticJointBuilder, RevoluteJointBuilder, RigidBodyBuilder, RigidBodyHandle, RigidBodySet,
    SoftBodySet, SpringJointBuilder,
};
use rapier3d::geometry::{
    ActiveCollisionTypes, Array2, BroadPhaseBvh, ColliderBuilder, ColliderHandle, ColliderSet,
    CollisionEvent, Group, HeightFieldFlags, InteractionGroups, InteractionTestMode, NarrowPhase,
    Ray, SharedShape,
};
use rapier3d::glamx::Quat;
use rapier3d::math::{AngVector, Pose3, Vec3};
use rapier3d::pipeline::{ActiveEvents, EventHandler, PhysicsPipeline, QueryFilter};
use serde::{Deserialize, Serialize};
use zulvox_contract::{
    ColliderComponent, ColliderShape, ControllerComponent, JointComponent, JointKind,
    RigidBodyComponent, RigidBodyKind, TerrainComponent, TransformDoc,
};

use crate::{
    BodyPoseState, CharacterStepResult, ContactEventKind, PhysicsContactEvent, RaycastHit,
};

struct CollectingEventHandler {
    events: Mutex<Vec<CollisionEvent>>,
}

impl CollectingEventHandler {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }

    fn drain(&self) -> Vec<CollisionEvent> {
        let mut g = self.events.lock().expect("event handler lock poisoned");
        std::mem::take(&mut *g)
    }
}

impl EventHandler for CollectingEventHandler {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        event: CollisionEvent,
        _contact_pair: Option<&rapier3d::geometry::ContactPair>,
    ) {
        self.events.lock().expect("event handler lock").push(event);
    }

    fn handle_contact_force_event(
        &self,
        _dt: f32,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _contact_pair: &rapier3d::geometry::ContactPair,
        _total_force_magnitude: f32,
    ) {
    }

    fn handle_soft_body_tear_event(
        &self,
        _soft_bodies: &SoftBodySet,
        _event: &rapier3d::dynamics::SoftBodyTearEvent,
    ) {
    }
}

fn default_true_bool() -> bool {
    true
}

#[derive(Clone)]
pub struct Physics3DLocalSnapshot {
    gravity: [f32; 3],
    integration_parameters: IntegrationParameters,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    entity_bodies: BTreeMap<String, RigidBodyHandle>,
    entity_colliders: BTreeMap<String, ColliderHandle>,
    collider_to_entity: BTreeMap<String, String>,
    entity_joints: BTreeMap<String, (ImpulseJointHandle, JointKind)>,
    character_ids: BTreeSet<String>,
    last_grounded: BTreeMap<String, bool>,
    query_pipeline_dirty: bool,
    structural_query_dirty: bool,
    dirty_query_colliders: Vec<ColliderHandle>,
    handle_lookup: Vec<Option<(u32, String)>>,
}

#[derive(Serialize, Deserialize)]
pub struct Physics3D {
    gravity: [f32; 3],
    integration_parameters: IntegrationParameters,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    #[serde(skip)]
    pipeline: PhysicsPipeline,
    entity_bodies: BTreeMap<String, RigidBodyHandle>,
    entity_colliders: BTreeMap<String, ColliderHandle>,
    collider_to_entity: BTreeMap<String, String>,
    #[serde(default)]
    entity_joints: BTreeMap<String, (ImpulseJointHandle, JointKind)>,
    character_ids: BTreeSet<String>,
    last_grounded: BTreeMap<String, bool>,
    #[serde(default = "default_true_bool")]
    query_pipeline_dirty: bool,
    #[serde(default = "default_true_bool")]
    structural_query_dirty: bool,
    #[serde(default)]
    dirty_query_colliders: Vec<ColliderHandle>,
    #[serde(skip)]
    handle_lookup: Vec<Option<(u32, String)>>,
}

fn handle_key(h: ColliderHandle) -> String {
    let (idx, gen_id) = h.into_raw_parts();
    format!("{idx}:{gen_id}")
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    let clean = if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    };
    out.extend_from_slice(&clean.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn pose_from_transform(t: &TransformDoc) -> Pose3 {
    let p = Vec3::new(t.position[0], t.position[1], t.position[2]);
    let q = Quat::from_xyzw(t.rotation[0], t.rotation[1], t.rotation[2], t.rotation[3]).normalize();
    Pose3::from_parts(p, q)
}

fn build_collider(col: &ColliderComponent, scale: [f32; 3]) -> ColliderBuilder {
    let sx = scale[0].abs().max(0.001);
    let sy = scale[1].abs().max(0.001);
    let sz = scale[2].abs().max(0.001);
    let mut builder = match col.shape {
        ColliderShape::Box => {
            let s = col.size.unwrap_or([1.0, 1.0, 1.0]);
            ColliderBuilder::cuboid(s[0] * sx * 0.5, s[1] * sy * 0.5, s[2] * sz * 0.5)
        }
        ColliderShape::Sphere => {
            let r = col.radius.unwrap_or(0.5) * sx.max(sy).max(sz);
            ColliderBuilder::ball(r)
        }
        ColliderShape::Capsule => {
            let r = col.radius.unwrap_or(0.4) * sx.max(sz);
            let total_h = col.height.unwrap_or(1.8) * sy;
            let half_seg = ((total_h - 2.0 * r) * 0.5).max(0.01);
            ColliderBuilder::capsule_y(half_seg, r)
        }
        ColliderShape::Cylinder => {
            let r = col.radius.unwrap_or(0.5) * sx.max(sz);
            let half_h = (col.height.unwrap_or(1.0) * sy * 0.5).max(0.01);
            ColliderBuilder::cylinder(half_h, r)
        }
        _ => ColliderBuilder::cuboid(0.5 * sx, 0.5 * sy, 0.5 * sz),
    };
    builder = builder
        .translation(Vec3::new(col.center[0], col.center[1], col.center[2]))
        .sensor(col.is_trigger)
        .collision_groups(InteractionGroups::new(
            Group::from_bits_truncate(col.collision_layer),
            Group::from_bits_truncate(col.collision_mask),
            InteractionTestMode::And,
        ))
        .active_collision_types(
            ActiveCollisionTypes::default()
                | ActiveCollisionTypes::KINEMATIC_FIXED
                | ActiveCollisionTypes::KINEMATIC_KINEMATIC,
        )
        .active_events(ActiveEvents::COLLISION_EVENTS);
    if let Some(f) = col.friction {
        builder = builder.friction(f);
    }
    if let Some(r) = col.restitution {
        builder = builder.restitution(r);
    }
    builder
}

struct PlannedCharacterMove3D {
    res: CharacterStepResult,
    next_pose: Pose3,
    controller: KinematicCharacterController,
    shape: SharedShape,
    char_groups: InteractionGroups,
    bh: RigidBodyHandle,
    dt: f32,
    collisions: Vec<CharacterCollision>,
}

impl Physics3D {
    pub fn new(gravity: [f32; 3]) -> Self {
        Self {
            gravity,
            integration_parameters: IntegrationParameters::default(),
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            pipeline: PhysicsPipeline::new(),
            entity_bodies: BTreeMap::new(),
            entity_colliders: BTreeMap::new(),
            collider_to_entity: BTreeMap::new(),
            entity_joints: BTreeMap::new(),
            character_ids: BTreeSet::new(),
            last_grounded: BTreeMap::new(),
            query_pipeline_dirty: false,
            structural_query_dirty: false,
            dirty_query_colliders: Vec::new(),
            handle_lookup: Vec::new(),
        }
    }

    fn set_handle_lookup(&mut self, ch: ColliderHandle, id: &str) {
        let (idx, gen_id) = ch.into_raw_parts();
        let idx = idx as usize;
        if idx >= self.handle_lookup.len() {
            self.handle_lookup.resize_with(idx + 1, || None);
        }
        self.handle_lookup[idx] = Some((gen_id, id.to_string()));
    }

    fn clear_handle_lookup(&mut self, ch: ColliderHandle) {
        let (idx, gen_id) = ch.into_raw_parts();
        if let Some(Some((g, _))) = self.handle_lookup.get(idx as usize)
            && *g == gen_id
        {
            self.handle_lookup[idx as usize] = None;
        }
    }

    fn ensure_handle_lookup(&mut self) {
        if self.handle_lookup.is_empty() && !self.entity_colliders.is_empty() {
            for (id, &ch) in &self.entity_colliders {
                let (idx, gen_id) = ch.into_raw_parts();
                let idx = idx as usize;
                if idx >= self.handle_lookup.len() {
                    self.handle_lookup.resize_with(idx + 1, || None);
                }
                self.handle_lookup[idx] = Some((gen_id, id.clone()));
            }
        }
    }

    #[inline]
    fn lookup_collider_entity(&self, ch: ColliderHandle) -> Option<&str> {
        let (idx, gen_id) = ch.into_raw_parts();
        if !self.handle_lookup.is_empty() {
            return match self.handle_lookup.get(idx as usize) {
                Some(Some((g, id))) if *g == gen_id => Some(id.as_str()),
                _ => None,
            };
        }
        self.collider_to_entity
            .get(&handle_key(ch))
            .map(String::as_str)
    }

    pub fn set_gravity(&mut self, gravity: [f32; 3]) {
        let gx = if gravity[0].is_finite() {
            gravity[0]
        } else {
            0.0
        };
        let gy = if gravity[1].is_finite() {
            gravity[1]
        } else {
            0.0
        };
        let gz = if gravity[2].is_finite() {
            gravity[2]
        } else {
            0.0
        };
        if (self.gravity[0] - gx).abs() > 1e-6
            || (self.gravity[1] - gy).abs() > 1e-6
            || (self.gravity[2] - gz).abs() > 1e-6
        {
            self.gravity = [gx, gy, gz];
            for (_, body) in self.bodies.iter_mut() {
                if body.is_dynamic() {
                    body.wake_up(true);
                }
            }
        }
    }

    pub fn gravity(&self) -> [f32; 3] {
        self.gravity
    }

    pub fn has_joint(&self, id: &str) -> bool {
        self.entity_joints
            .get(id)
            .is_some_and(|(jh, _)| self.impulse_joints.contains(*jh))
    }

    pub fn upsert_entity(
        &mut self,
        id: &str,
        transform: &TransformDoc,
        rb: Option<&RigidBodyComponent>,
        col: Option<&ColliderComponent>,
        ctrl: Option<&ControllerComponent>,
    ) {
        self.remove_entity(id);

        if rb.is_none() && col.is_none() && ctrl.is_none() {
            return;
        }

        let pose = pose_from_transform(transform);
        let is_character = ctrl.is_some();

        let body_handle = if let Some(rb) = rb {
            let mut b = match rb.kind {
                RigidBodyKind::Static => RigidBodyBuilder::fixed(),
                RigidBodyKind::Dynamic => RigidBodyBuilder::dynamic(),
                RigidBodyKind::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            };
            b = b
                .pose(pose)
                .gravity_scale(rb.gravity_scale)
                .ccd_enabled(rb.ccd);
            if let Some(m) = rb.mass {
                b = b.additional_mass(m);
            }
            if let Some(lock) = rb.lock_axes {
                let mut flags = LockedAxes::empty();
                if lock.translation_x {
                    flags |= LockedAxes::TRANSLATION_LOCKED_X;
                }
                if lock.translation_y {
                    flags |= LockedAxes::TRANSLATION_LOCKED_Y;
                }
                if lock.translation_z {
                    flags |= LockedAxes::TRANSLATION_LOCKED_Z;
                }
                if lock.rotation_x {
                    flags |= LockedAxes::ROTATION_LOCKED_X;
                }
                if lock.rotation_y {
                    flags |= LockedAxes::ROTATION_LOCKED_Y;
                }
                if lock.rotation_z {
                    flags |= LockedAxes::ROTATION_LOCKED_Z;
                }
                b = b.locked_axes(flags);
            }
            let h = self.bodies.insert(b.build());
            self.entity_bodies.insert(id.to_string(), h);
            Some(h)
        } else if is_character {
            let b = RigidBodyBuilder::kinematic_position_based()
                .pose(pose)
                .build();
            let h = self.bodies.insert(b);
            self.entity_bodies.insert(id.to_string(), h);
            self.character_ids.insert(id.to_string());
            Some(h)
        } else {
            None
        };

        if let Some(col) = col {
            let mut cb = build_collider(col, transform.scale);
            if let Some(r) = rb.and_then(|r| r.restitution)
                && col.restitution.is_none()
            {
                cb = cb.restitution(r);
            }
            if let Some(f) = rb.and_then(|r| r.friction)
                && col.friction.is_none()
            {
                cb = cb.friction(f);
            }
            let ch = if let Some(bh) = body_handle {
                self.colliders
                    .insert_with_parent(cb.build(), bh, &mut self.bodies)
            } else {
                let rotated_center =
                    pose.rotation * Vec3::new(col.center[0], col.center[1], col.center[2]);
                let world_pose =
                    Pose3::from_parts(pose.translation + rotated_center, pose.rotation);
                cb = cb.position(world_pose);
                self.colliders.insert(cb.build())
            };
            self.entity_colliders.insert(id.to_string(), ch);
            self.collider_to_entity
                .insert(handle_key(ch), id.to_string());
            self.set_handle_lookup(ch, id);
        }
        self.query_pipeline_dirty = true;
        self.structural_query_dirty = true;
    }

    /// Inserts or replaces a static terrain heightfield rigidbody/collider for `id`.
    ///
    /// Rapier 3D `HeightField` indexes `heights[(row, col)]` with `row` advancing along `+Z`
    /// (`0..depth`) and `col` advancing along `+X` (`0..width`), matching `HeightfieldGrid`.
    pub fn add_terrain_entity(
        &mut self,
        id: &str,
        transform: &TransformDoc,
        terrain: &TerrainComponent,
    ) {
        let grid = zulvox_terrain::evaluate_terrain(terrain);
        self.add_heightfield_entity(id, transform, &grid);
    }

    /// Inserts or replaces a static terrain heightfield rigidbody/collider from a shared
    /// [`zulvox_terrain::HeightfieldGrid`] without re-evaluating terrain noise.
    pub fn add_heightfield_entity(
        &mut self,
        id: &str,
        transform: &TransformDoc,
        grid: &zulvox_terrain::HeightfieldGrid,
    ) {
        self.remove_entity(id);

        let nrows = grid.depth as usize;
        let ncols = grid.width as usize;
        if nrows < 2 || ncols < 2 {
            return;
        }

        let sx = transform.scale[0].abs().max(0.001);
        let sy = transform.scale[1].abs().max(0.001);
        let sz = transform.scale[2].abs().max(0.001);

        let heights = Array2::from_fn(nrows, ncols, |row_z, col_x| {
            let h = grid.height_at(col_x as u32, row_z as u32);
            if h.is_finite() { h } else { 0.0 }
        });
        let scale = Vec3::new(
            (grid.size[0] * sx).max(0.001),
            sy,
            (grid.size[1] * sz).max(0.001),
        );

        let pose = pose_from_transform(transform);
        let bh = self
            .bodies
            .insert(RigidBodyBuilder::fixed().pose(pose).build());
        self.entity_bodies.insert(id.to_string(), bh);

        let cb = ColliderBuilder::heightfield_with_flags(
            heights,
            scale,
            HeightFieldFlags::FIX_INTERNAL_EDGES,
        )
        .friction(0.8)
        .restitution(0.0)
        .active_collision_types(
            ActiveCollisionTypes::default()
                | ActiveCollisionTypes::KINEMATIC_FIXED
                | ActiveCollisionTypes::KINEMATIC_KINEMATIC,
        )
        .active_events(ActiveEvents::COLLISION_EVENTS);

        let ch = self
            .colliders
            .insert_with_parent(cb.build(), bh, &mut self.bodies);
        self.entity_colliders.insert(id.to_string(), ch);
        self.collider_to_entity
            .insert(handle_key(ch), id.to_string());
        self.set_handle_lookup(ch, id);
        self.query_pipeline_dirty = true;
        self.structural_query_dirty = true;

        self.sync_query_pipeline();
    }

    /// Inserts or replaces a static terrain heightfield rigidbody/collider from a shared
    /// [`zulvox_terrain::PreparedTerrain`] (extracting world pose & scale from `world_matrix`).
    #[allow(dead_code)]
    pub fn add_prepared_terrain_entity(
        &mut self,
        id: &str,
        prepared: &zulvox_terrain::PreparedTerrain,
    ) {
        let m = prepared.world_matrix;
        let col0 = Vec3::new(m[0][0], m[0][1], m[0][2]);
        let col1 = Vec3::new(m[1][0], m[1][1], m[1][2]);
        let col2 = Vec3::new(m[2][0], m[2][1], m[2][2]);
        let sx = col0.length().max(0.001);
        let sy = col1.length().max(0.001);
        let sz = col2.length().max(0.001);
        let rot_mat = rapier3d::glamx::Mat3::from_cols(col0 / sx, col1 / sy, col2 / sz);
        let q = Quat::from_mat3(&rot_mat).normalize();
        let t = TransformDoc {
            position: [m[3][0], m[3][1], m[3][2]],
            rotation: [q.x, q.y, q.z, q.w],
            scale: [sx, sy, sz],
        };
        self.add_heightfield_entity(id, &t, &prepared.grid);
    }

    pub fn remove_entity(&mut self, id: &str) {
        self.ensure_handle_lookup();
        self.character_ids.remove(id);
        self.last_grounded.remove(id);
        self.remove_joint(id);
        if let Some(ch) = self.entity_colliders.remove(id) {
            self.clear_handle_lookup(ch);
            self.collider_to_entity.remove(&handle_key(ch));
            self.colliders.remove(
                ch,
                &mut self.islands,
                &mut self.bodies,
                &mut self.soft_bodies,
                true,
            );
            self.query_pipeline_dirty = true;
            self.structural_query_dirty = true;
        }
        if let Some(bh) = self.entity_bodies.remove(id) {
            self.bodies.remove(
                bh,
                &mut self.islands,
                &mut self.colliders,
                &mut self.impulse_joints,
                &mut self.multibody_joints,
                &mut self.soft_bodies,
                true,
            );
            self.entity_joints
                .retain(|_, (jh, _)| self.impulse_joints.contains(*jh));
            self.query_pipeline_dirty = true;
            self.structural_query_dirty = true;
        }
    }

    pub fn upsert_joint(&mut self, id: &str, joint: &JointComponent) -> bool {
        self.remove_joint(id);
        if id == joint.target_entity {
            return false;
        }
        let Some(&bh1) = self.entity_bodies.get(id) else {
            return false;
        };
        let Some(&bh2) = self.entity_bodies.get(&joint.target_entity) else {
            return false;
        };
        let a1 = Vec3::new(
            joint.local_anchor_a[0],
            joint.local_anchor_a[1],
            joint.local_anchor_a[2],
        );
        let a2 = Vec3::new(
            joint.local_anchor_b[0],
            joint.local_anchor_b[1],
            joint.local_anchor_b[2],
        );
        let mut data: GenericJoint = match joint.kind {
            JointKind::Fixed => FixedJointBuilder::new()
                .local_anchor1(a1)
                .local_anchor2(a2)
                .contacts_enabled(joint.contacts_enabled)
                .build()
                .into(),
            JointKind::Hinge => {
                let raw = joint.axis.unwrap_or([0.0, 1.0, 0.0]);
                let axis = Vec3::new(raw[0], raw[1], raw[2]).normalize_or(Vec3::Y);
                let mut b = RevoluteJointBuilder::new(axis)
                    .local_anchor1(a1)
                    .local_anchor2(a2)
                    .contacts_enabled(joint.contacts_enabled);
                if let Some(lim) = joint.limits {
                    b = b.limits(lim);
                }
                if let Some(pos) = joint.motor_target_position {
                    b = b.motor_position(
                        pos,
                        joint.motor_stiffness.unwrap_or(40.0),
                        joint.motor_damping.unwrap_or(6.0),
                    );
                } else if let Some(vel) = joint.motor_target_velocity {
                    b = b.motor_velocity(vel, joint.motor_damping.unwrap_or(10.0));
                }
                if let Some(mf) = joint.motor_max_force {
                    b = b.motor_max_force(mf);
                }
                b.build().into()
            }
            JointKind::Slider => {
                let raw = joint.axis.unwrap_or([1.0, 0.0, 0.0]);
                let axis = Vec3::new(raw[0], raw[1], raw[2]).normalize_or(Vec3::X);
                let mut b = PrismaticJointBuilder::new(axis)
                    .local_anchor1(a1)
                    .local_anchor2(a2)
                    .contacts_enabled(joint.contacts_enabled);
                if let Some(lim) = joint.limits {
                    b = b.limits(lim);
                }
                if let Some(pos) = joint.motor_target_position {
                    b = b.motor_position(
                        pos,
                        joint.motor_stiffness.unwrap_or(40.0),
                        joint.motor_damping.unwrap_or(6.0),
                    );
                } else if let Some(vel) = joint.motor_target_velocity {
                    b = b.motor_velocity(vel, joint.motor_damping.unwrap_or(10.0));
                }
                if let Some(mf) = joint.motor_max_force {
                    b = b.motor_max_force(mf);
                }
                b.build().into()
            }
            JointKind::Spring => {
                let rest = joint.rest_length.unwrap_or_else(|| {
                    let p1 = self
                        .bodies
                        .get(bh1)
                        .map(|b| *b.position() * a1)
                        .unwrap_or(a1);
                    let p2 = self
                        .bodies
                        .get(bh2)
                        .map(|b| *b.position() * a2)
                        .unwrap_or(a2);
                    p1.distance(p2).max(0.01)
                });
                SpringJointBuilder::new(
                    rest.max(0.0),
                    joint.stiffness.unwrap_or(20.0),
                    joint.damping.unwrap_or(2.0),
                )
                .local_anchor1(a1)
                .local_anchor2(a2)
                .contacts_enabled(joint.contacts_enabled)
                .build()
                .into()
            }
        };
        data.set_enabled(joint.enabled);
        let jh = self.impulse_joints.insert(bh1, bh2, data, true);
        self.entity_joints.insert(id.to_string(), (jh, joint.kind));
        true
    }

    pub fn remove_joint(&mut self, id: &str) -> bool {
        if let Some((jh, _)) = self.entity_joints.remove(id) {
            return self.impulse_joints.remove(jh, true).is_some();
        }
        false
    }

    pub fn set_joint_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(&(jh, _)) = self.entity_joints.get(id) else {
            return false;
        };
        let Some(j) = self.impulse_joints.get_mut(jh, true) else {
            return false;
        };
        j.data.set_enabled(enabled);
        let (b1, b2) = (j.body1(), j.body2());
        if let Some(b) = self.bodies.get_mut(b1) {
            b.wake_up(true);
        }
        if let Some(b) = self.bodies.get_mut(b2) {
            b.wake_up(true);
        }
        true
    }

    pub fn set_joint_motor(
        &mut self,
        id: &str,
        target_vel: f32,
        max_force: Option<f32>,
        damping: Option<f32>,
    ) -> bool {
        let Some(&(jh, kind)) = self.entity_joints.get(id) else {
            return false;
        };
        let axis = match kind {
            JointKind::Hinge => JointAxis::AngX,
            JointKind::Slider => JointAxis::LinX,
            _ => return false,
        };
        let Some(j) = self.impulse_joints.get_mut(jh, true) else {
            return false;
        };
        j.data
            .set_motor_velocity(axis, target_vel, damping.unwrap_or(10.0));
        if let Some(mf) = max_force {
            j.data.set_motor_max_force(axis, mf.max(0.0));
        }
        let (b1, b2) = (j.body1(), j.body2());
        if let Some(b) = self.bodies.get_mut(b1) {
            b.wake_up(true);
        }
        if let Some(b) = self.bodies.get_mut(b2) {
            b.wake_up(true);
        }
        true
    }

    pub fn set_joint_motor_position(
        &mut self,
        id: &str,
        target_pos: f32,
        stiffness: Option<f32>,
        damping: Option<f32>,
        max_force: Option<f32>,
    ) -> bool {
        let Some(&(jh, kind)) = self.entity_joints.get(id) else {
            return false;
        };
        let axis = match kind {
            JointKind::Hinge => JointAxis::AngX,
            JointKind::Slider => JointAxis::LinX,
            _ => return false,
        };
        let Some(j) = self.impulse_joints.get_mut(jh, true) else {
            return false;
        };
        j.data.set_motor_position(
            axis,
            target_pos,
            stiffness.unwrap_or(40.0).max(0.0),
            damping.unwrap_or(6.0).max(0.0),
        );
        if let Some(mf) = max_force {
            j.data.set_motor_max_force(axis, mf.max(0.0));
        }
        let (b1, b2) = (j.body1(), j.body2());
        if let Some(b) = self.bodies.get_mut(b1) {
            b.wake_up(true);
        }
        if let Some(b) = self.bodies.get_mut(b2) {
            b.wake_up(true);
        }
        true
    }

    pub fn set_collision_groups(&mut self, id: &str, layer: u32, mask: u32) -> bool {
        let Some(&ch) = self.entity_colliders.get(id) else {
            return false;
        };
        let Some(col) = self.colliders.get_mut(ch) else {
            return false;
        };
        col.set_collision_groups(InteractionGroups::new(
            Group::from_bits_truncate(layer),
            Group::from_bits_truncate(mask),
            InteractionTestMode::And,
        ));
        self.query_pipeline_dirty = true;
        self.structural_query_dirty = true;
        true
    }

    pub fn collider_layer(&self, id: &str) -> Option<u32> {
        let &ch = self.entity_colliders.get(id)?;
        Some(
            self.colliders
                .get(ch)?
                .collision_groups()
                .memberships
                .bits(),
        )
    }

    pub fn set_pose(&mut self, id: &str, position: [f32; 3], rotation: [f32; 4]) {
        let p = Vec3::new(position[0], position[1], position[2]);
        let q = Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]).normalize();
        let pose = Pose3::from_parts(p, q);
        if let Some(&bh) = self.entity_bodies.get(id)
            && let Some(body) = self.bodies.get_mut(bh)
        {
            if body.is_kinematic() {
                body.set_next_kinematic_position(pose);
            }
            body.set_position(pose, true);
            body.set_linvel(Vec3::ZERO, true);
            body.set_angvel(Vec3::ZERO, true);
        }
        if let Some(&ch) = self.entity_colliders.get(id)
            && let Some(col) = self.colliders.get_mut(ch)
        {
            let world_pose = col
                .position_wrt_parent()
                .map(|rel| pose * *rel)
                .unwrap_or(pose);
            col.set_position(world_pose);
            self.dirty_query_colliders.push(ch);
        }
        self.query_pipeline_dirty = true;
    }

    #[allow(dead_code)]
    pub fn set_body_rotation(&mut self, id: &str, rot: [f32; 4]) -> bool {
        let Some(&bh) = self.entity_bodies.get(id) else {
            return false;
        };
        let Some(body) = self.bodies.get_mut(bh) else {
            return false;
        };
        let q = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
        let q = if q.length_squared() > 1e-12 && q.is_finite() {
            q.normalize()
        } else {
            Quat::IDENTITY
        };
        let mut pose = *body.position();
        pose.rotation = q;
        if body.is_kinematic() {
            body.set_next_kinematic_position(pose);
        }
        body.set_position(pose, true);
        if let Some(&ch) = self.entity_colliders.get(id)
            && let Some(col) = self.colliders.get_mut(ch)
        {
            let world_pose = col
                .position_wrt_parent()
                .map(|rel| pose * *rel)
                .unwrap_or(pose);
            col.set_position(world_pose);
            self.dirty_query_colliders.push(ch);
        }
        self.query_pipeline_dirty = true;
        true
    }

    pub fn set_collider_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(&ch) = self.entity_colliders.get(id) else {
            return false;
        };
        let Some(col) = self.colliders.get_mut(ch) else {
            return false;
        };
        col.set_enabled(enabled);
        if enabled {
            let aabb = col.compute_broad_phase_aabb(&self.integration_parameters, &self.bodies);
            if aabb.mins.is_finite() && aabb.maxs.is_finite() {
                self.broad_phase
                    .set_aabb(&self.integration_parameters, ch, aabb);
            }
        }
        true
    }

    pub fn set_sensor(&mut self, id: &str, is_sensor: bool) -> bool {
        let Some(&ch) = self.entity_colliders.get(id) else {
            return false;
        };
        let Some(col) = self.colliders.get_mut(ch) else {
            return false;
        };
        col.set_sensor(is_sensor);
        self.query_pipeline_dirty = true;
        self.structural_query_dirty = true;
        true
    }

    pub fn set_linear_velocity(&mut self, id: &str, velocity: [f32; 3]) -> bool {
        let Some(&bh) = self.entity_bodies.get(id) else {
            return false;
        };
        let Some(body) = self.bodies.get_mut(bh) else {
            return false;
        };
        body.set_linvel(Vec3::new(velocity[0], velocity[1], velocity[2]), true);
        true
    }

    pub fn apply_impulse(&mut self, id: &str, impulse: [f32; 3]) -> bool {
        let Some(&bh) = self.entity_bodies.get(id) else {
            return false;
        };
        let Some(body) = self.bodies.get_mut(bh) else {
            return false;
        };
        if !body.is_dynamic() {
            return false;
        }
        body.apply_impulse(Vec3::new(impulse[0], impulse[1], impulse[2]), true);
        true
    }

    pub fn move_character(
        &mut self,
        id: &str,
        desired_delta: [f32; 3],
        dt: f32,
        step_height: f32,
        slope_limit_deg: f32,
    ) -> Option<CharacterStepResult> {
        let planned =
            self.evaluate_character_move(id, desired_delta, dt, step_height, slope_limit_deg)?;
        let res = planned.res.clone();
        self.apply_character_collision_impulse(&planned);
        self.apply_character_pose(id, &planned, None);
        Some(res)
    }

    pub fn move_characters_batch(
        &mut self,
        requests: &[crate::CharacterMoveRequest<'_>],
    ) -> BTreeMap<String, CharacterStepResult> {
        if requests.is_empty() {
            return BTreeMap::new();
        }
        self.ensure_handle_lookup();
        if self.query_pipeline_dirty {
            self.sync_query_pipeline();
        }
        let mut planned = BTreeMap::new();
        for req in requests {
            if let Some(pm) = self.evaluate_character_move(
                req.id,
                req.desired_delta,
                req.dt,
                req.step_height,
                req.slope_limit_deg,
            ) {
                planned.insert(req.id.to_string(), (pm, req.rotation));
            }
        }

        // Accumulate dynamic-body collision impulses against identical pre-batch body velocities
        // and poses so controller entity ID ordering cannot bias push outcomes.
        let any_impulses = planned
            .values()
            .any(|(pm, _)| pm.dt > 0.0 && !pm.collisions.is_empty());
        if any_impulses && self.bodies.iter().any(|(_, b)| b.is_dynamic()) {
            let base_dyn: Vec<(RigidBodyHandle, Vec3, AngVector)> = self
                .bodies
                .iter()
                .filter(|(_, b)| b.is_dynamic())
                .map(|(h, b)| (h, b.linvel(), b.angvel()))
                .collect();

            let mut accum: Vec<([f64; 3], [f64; 3], bool)> =
                vec![([0.0; 3], [0.0; 3], false); base_dyn.len()];
            for (pm, _) in planned.values() {
                if pm.dt <= 0.0 || pm.collisions.is_empty() {
                    continue;
                }
                for &(h, lv, av) in &base_dyn {
                    if let Some(b) = self.bodies.get_mut(h) {
                        b.set_linvel(lv, false);
                        b.set_angvel(av, false);
                    }
                }
                self.apply_character_collision_impulse(pm);
                for (idx, &(h, lv, av)) in base_dyn.iter().enumerate() {
                    if let Some(b) = self.bodies.get(h) {
                        let dlv = b.linvel() - lv;
                        let dav = b.angvel() - av;
                        if dlv != Vec3::ZERO || dav != AngVector::ZERO {
                            accum[idx].0[0] += dlv.x as f64;
                            accum[idx].0[1] += dlv.y as f64;
                            accum[idx].0[2] += dlv.z as f64;
                            accum[idx].1[0] += dav.x as f64;
                            accum[idx].1[1] += dav.y as f64;
                            accum[idx].1[2] += dav.z as f64;
                            accum[idx].2 = true;
                        }
                    }
                }
            }
            for (idx, &(h, lv, av)) in base_dyn.iter().enumerate() {
                if let Some(b) = self.bodies.get_mut(h) {
                    let (dlv, dav, touched) = accum[idx];
                    if touched {
                        b.set_linvel(
                            Vec3::new(
                                lv.x + dlv[0] as f32,
                                lv.y + dlv[1] as f32,
                                lv.z + dlv[2] as f32,
                            ),
                            true,
                        );
                        b.set_angvel(
                            AngVector::new(
                                av.x + dav[0] as f32,
                                av.y + dav[1] as f32,
                                av.z + dav[2] as f32,
                            ),
                            true,
                        );
                    } else {
                        b.set_linvel(lv, false);
                        b.set_angvel(av, false);
                    }
                }
            }
        }

        let mut results = BTreeMap::new();
        let any_moved = !planned.is_empty();
        for (id, (pm, rot_override)) in planned {
            self.apply_character_pose(&id, &pm, rot_override);
            results.insert(id, pm.res);
        }
        if any_moved {
            self.query_pipeline_dirty = true;
        }
        results
    }

    fn evaluate_character_move(
        &self,
        id: &str,
        desired_delta: [f32; 3],
        dt: f32,
        step_height: f32,
        slope_limit_deg: f32,
    ) -> Option<PlannedCharacterMove3D> {
        let bh = *self.entity_bodies.get(id)?;
        let ch = *self.entity_colliders.get(id)?;

        let col = self.colliders.get(ch)?;
        let shape_clone = col.shared_shape().clone();
        let char_pos = *col.position();
        let char_groups = col.collision_groups();
        let body_pos = *self.bodies.get(bh)?.position();

        let controller = KinematicCharacterController {
            offset: CharacterLength::Absolute(0.02),
            normal_nudge_factor: 1.0e-3,
            max_slope_climb_angle: slope_limit_deg.to_radians(),
            min_slope_slide_angle: (slope_limit_deg * 0.6).to_radians(),
            autostep: Some(CharacterAutostep {
                max_height: CharacterLength::Absolute(step_height.max(0.0)),
                min_width: CharacterLength::Absolute(0.15),
                include_dynamic_bodies: false,
            }),
            snap_to_ground: Some(CharacterLength::Absolute(0.2)),
            ..KinematicCharacterController::default()
        };

        let enabled_pred =
            |_h: ColliderHandle, col: &rapier3d::geometry::Collider| col.is_enabled();
        let filter = QueryFilter::default()
            .exclude_rigid_body(bh)
            .exclude_sensors()
            .groups(char_groups)
            .predicate(&enabled_pred);
        let qp = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            filter,
        );

        let desired = Vec3::new(desired_delta[0], desired_delta[1], desired_delta[2]);
        let mut ground_normal = None;
        let mut ground_entity = None;
        let mut collisions = Vec::new();
        let movement =
            controller.move_shape(dt, &qp, shape_clone.as_ref(), &char_pos, desired, |c| {
                if c.hit.normal1.y > 0.5 {
                    let n = c.hit.normal1;
                    ground_normal = Some([n.x, n.y, n.z]);
                    ground_entity = self.lookup_collider_entity(c.handle).map(str::to_string);
                }
                collisions.push(c);
            });

        let new_body_pos = body_pos.translation + movement.translation;
        let mut next_pose = body_pos;
        next_pose.translation = new_body_pos;

        let inv_dt = if dt > 0.0 { 1.0 / dt } else { 0.0 };
        let v = movement.translation * inv_dt;

        Some(PlannedCharacterMove3D {
            res: CharacterStepResult {
                position: [new_body_pos.x, new_body_pos.y, new_body_pos.z],
                velocity: [v.x, v.y, v.z],
                grounded: movement.grounded,
                ground_normal,
                ground_entity: if movement.grounded {
                    ground_entity
                } else {
                    None
                },
            },
            next_pose,
            controller,
            shape: shape_clone,
            char_groups,
            bh,
            dt,
            collisions,
        })
    }

    fn apply_character_collision_impulse(&mut self, planned: &PlannedCharacterMove3D) {
        if planned.dt > 0.0 && !planned.collisions.is_empty() {
            let enabled_pred =
                |_h: ColliderHandle, col: &rapier3d::geometry::Collider| col.is_enabled();
            let filter = QueryFilter::default()
                .exclude_rigid_body(planned.bh)
                .exclude_sensors()
                .groups(planned.char_groups)
                .predicate(&enabled_pred);
            let mut qp_mut = self.broad_phase.as_query_pipeline_mut(
                self.narrow_phase.query_dispatcher(),
                &mut self.bodies,
                &mut self.colliders,
                filter,
            );
            planned.controller.solve_character_collision_impulses(
                planned.dt,
                &mut qp_mut,
                planned.shape.as_ref(),
                60.0,
                &planned.collisions,
            );
        }
    }

    fn apply_character_pose(
        &mut self,
        id: &str,
        planned: &PlannedCharacterMove3D,
        rotation_override: Option<[f32; 4]>,
    ) {
        let mut next_pose = planned.next_pose;
        if let Some(rot) = rotation_override {
            let q = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
            next_pose.rotation = if q.length_squared() > 1e-12 && q.is_finite() {
                q.normalize()
            } else {
                Quat::IDENTITY
            };
        }
        if let Some(&bh) = self.entity_bodies.get(id)
            && let Some(body) = self.bodies.get_mut(bh)
        {
            body.set_next_kinematic_position(next_pose);
            body.set_position(next_pose, true);
        }
        if let Some(&ch) = self.entity_colliders.get(id)
            && let Some(col) = self.colliders.get_mut(ch)
        {
            let world_pose = col
                .position_wrt_parent()
                .map(|rel| next_pose * *rel)
                .unwrap_or(next_pose);
            col.set_position(world_pose);
            self.dirty_query_colliders.push(ch);
        }
        if let Some(slot) = self.last_grounded.get_mut(id) {
            *slot = planned.res.grounded;
        } else {
            self.last_grounded
                .insert(id.to_string(), planned.res.grounded);
        }
    }

    pub fn step(&mut self, dt: f32) -> Vec<PhysicsContactEvent> {
        self.ensure_handle_lookup();
        self.integration_parameters.dt = dt;
        let gravity = Vec3::new(self.gravity[0], self.gravity[1], self.gravity[2]);
        let handler = CollectingEventHandler::new();

        self.pipeline.step(
            gravity,
            &self.integration_parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &handler,
        );
        self.query_pipeline_dirty = false;
        self.structural_query_dirty = false;
        self.dirty_query_colliders.clear();

        let mut out = Vec::new();
        for ev in handler.drain() {
            let (kind, h1, h2, flags) = match ev {
                CollisionEvent::Started(a, b, f) => (ContactEventKind::Start, a, b, f),
                CollisionEvent::Stopped(a, b, f) => (ContactEventKind::End, a, b, f),
            };
            let Some(ea) = self.lookup_collider_entity(h1) else {
                continue;
            };
            let Some(eb) = self.lookup_collider_entity(h2) else {
                continue;
            };
            let (a, b) = if ea <= eb {
                (ea.to_string(), eb.to_string())
            } else {
                (eb.to_string(), ea.to_string())
            };
            out.push(PhysicsContactEvent {
                kind,
                entity_a: a,
                entity_b: b,
                is_sensor: flags.contains(rapier3d::geometry::CollisionEventFlags::SENSOR),
            });
        }
        out.sort();
        out
    }

    pub fn read_all_poses(&self) -> Vec<(String, BodyPoseState)> {
        let mut out = Vec::with_capacity(self.entity_bodies.len());
        for (id, &bh) in &self.entity_bodies {
            if let Some(body) = self.bodies.get(bh) {
                let pose = body.position();
                let lv = body.linvel();
                let q = pose.rotation;
                out.push((
                    id.clone(),
                    BodyPoseState {
                        position: [pose.translation.x, pose.translation.y, pose.translation.z],
                        rotation: [q.x, q.y, q.z, q.w],
                        linear_velocity: [lv.x, lv.y, lv.z],
                        grounded: *self.last_grounded.get(id).unwrap_or(&false),
                    },
                ));
            }
        }
        out
    }

    pub fn active_contacts(&self) -> Vec<PhysicsContactEvent> {
        let mut out = Vec::new();
        for (id, &ch) in &self.entity_colliders {
            if self.colliders.get(ch).is_some_and(|c| !c.is_enabled()) {
                continue;
            }
            for pair in self.narrow_phase.intersection_pairs_with(ch) {
                if !pair.2 {
                    continue;
                }
                let other_h = if pair.0 == ch { pair.1 } else { pair.0 };
                if self.colliders.get(other_h).is_some_and(|c| !c.is_enabled()) {
                    continue;
                }
                let Some(other_id) = self.lookup_collider_entity(other_h) else {
                    continue;
                };
                if id.as_str() > other_id {
                    continue;
                }
                out.push(PhysicsContactEvent {
                    kind: ContactEventKind::Start,
                    entity_a: id.clone(),
                    entity_b: other_id.to_string(),
                    is_sensor: true,
                });
            }
            for pair in self.narrow_phase.contact_pairs_with(ch) {
                if !pair.has_any_active_contact() {
                    continue;
                }
                let other_h = if pair.collider1 == ch {
                    pair.collider2
                } else {
                    pair.collider1
                };
                if self.colliders.get(other_h).is_some_and(|c| !c.is_enabled()) {
                    continue;
                }
                let Some(other_id) = self.lookup_collider_entity(other_h) else {
                    continue;
                };
                if id.as_str() > other_id {
                    continue;
                }
                out.push(PhysicsContactEvent {
                    kind: ContactEventKind::Start,
                    entity_a: id.clone(),
                    entity_b: other_id.to_string(),
                    is_sensor: false,
                });
            }
        }
        out.sort();
        out.dedup();
        out
    }

    pub fn sync_query_pipeline(&mut self) {
        self.ensure_handle_lookup();
        if !self.query_pipeline_dirty {
            return;
        }
        if !self.structural_query_dirty {
            for ch in self.dirty_query_colliders.drain(..) {
                if let Some(col) = self.colliders.get(ch)
                    && col.is_enabled()
                {
                    let aabb =
                        col.compute_broad_phase_aabb(&self.integration_parameters, &self.bodies);
                    if aabb.mins.is_finite() && aabb.maxs.is_finite() {
                        self.broad_phase
                            .set_aabb(&self.integration_parameters, ch, aabb);
                    }
                }
            }
            self.query_pipeline_dirty = false;
            return;
        }
        self.dirty_query_colliders.clear();
        // Update broad-phase BVH leaves only (never run CollisionPipeline::step or wake
        // islands here, as mutating islands/narrow_phase outside PhysicsPipeline::step
        // corrupts island contact links when colliders are disabled or removed mid-tick).
        for (ch, col) in self.colliders.iter() {
            if col.is_enabled() {
                let aabb = col.compute_broad_phase_aabb(&self.integration_parameters, &self.bodies);
                if aabb.mins.is_finite() && aabb.maxs.is_finite() {
                    self.broad_phase
                        .set_aabb(&self.integration_parameters, ch, aabb);
                }
            }
        }
        self.query_pipeline_dirty = false;
        self.structural_query_dirty = false;
    }

    #[allow(dead_code)]
    pub fn raycast(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
    ) -> Option<RaycastHit> {
        self.raycast_impl(from, dir, max_dist, exclude_entity, false, None)
    }

    pub fn raycast_with_mask(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
        layer_mask: Option<u32>,
    ) -> Option<RaycastHit> {
        self.raycast_impl(from, dir, max_dist, exclude_entity, false, layer_mask)
    }

    #[allow(dead_code)]
    pub fn raycast_solid(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
    ) -> Option<RaycastHit> {
        self.raycast_impl(from, dir, max_dist, exclude_entity, true, None)
    }

    pub fn raycast_solid_with_mask(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
        layer_mask: Option<u32>,
    ) -> Option<RaycastHit> {
        self.raycast_impl(from, dir, max_dist, exclude_entity, true, layer_mask)
    }

    fn raycast_impl(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
        exclude_sensors: bool,
        layer_mask: Option<u32>,
    ) -> Option<RaycastHit> {
        let d = Vec3::new(dir[0], dir[1], dir[2]);
        let d_len = d.length();
        if d_len <= 1e-6 || !d_len.is_finite() {
            return None;
        }
        let d_norm = d / d_len;
        let ray = Ray::new(Vec3::new(from[0], from[1], from[2]), d_norm);
        let enabled_pred = |_h: ColliderHandle, col: &rapier3d::geometry::Collider| {
            col.is_enabled()
                && layer_mask.is_none_or(|m| (col.collision_groups().memberships.bits() & m) != 0)
        };
        let mut filter = QueryFilter::default().predicate(&enabled_pred);
        if exclude_sensors {
            filter = filter.exclude_sensors();
        }
        if let Some(ex) = exclude_entity
            && let Some(&ch) = self.entity_colliders.get(ex)
        {
            filter = filter.exclude_collider(ch);
        }
        let qp = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            filter,
        );
        let (ch, hit) = qp.cast_ray_and_get_normal(&ray, max_dist, true)?;
        let entity_id = self.lookup_collider_entity(ch)?.to_string();
        let pt = ray.point_at(hit.time_of_impact);
        let is_sensor = self.colliders.get(ch).is_some_and(|c| c.is_sensor());
        Some(RaycastHit {
            entity_id,
            distance: hit.time_of_impact,
            point: [pt.x, pt.y, pt.z],
            normal: [hit.normal.x, hit.normal.y, hit.normal.z],
            is_sensor,
        })
    }

    pub fn authoritative_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(b"PHYS3D");
        push_f32(&mut out, self.gravity[0]);
        push_f32(&mut out, self.gravity[1]);
        push_f32(&mut out, self.gravity[2]);
        push_f32(&mut out, self.integration_parameters.dt);

        out.extend_from_slice(&(self.last_grounded.len() as u64).to_le_bytes());
        for (id, &g) in &self.last_grounded {
            push_str(&mut out, id);
            out.push(u8::from(g));
        }

        out.extend_from_slice(&(self.character_ids.len() as u64).to_le_bytes());
        for id in &self.character_ids {
            push_str(&mut out, id);
        }

        out.extend_from_slice(&(self.entity_bodies.len() as u64).to_le_bytes());
        for (id, &bh) in &self.entity_bodies {
            push_str(&mut out, id);
            if let Some(body) = self.bodies.get(bh) {
                out.push(1);
                let bt = if body.is_fixed() {
                    0u8
                } else if body.is_dynamic() {
                    1u8
                } else {
                    2u8
                };
                out.push(bt);
                let pose = body.position();
                push_f32(&mut out, pose.translation.x);
                push_f32(&mut out, pose.translation.y);
                push_f32(&mut out, pose.translation.z);
                let q = pose.rotation;
                for c in [q.x, q.y, q.z, q.w] {
                    push_f32(&mut out, c);
                }
                let lv = body.linvel();
                push_f32(&mut out, lv.x);
                push_f32(&mut out, lv.y);
                push_f32(&mut out, lv.z);
                let av = body.angvel();
                push_f32(&mut out, av.x);
                push_f32(&mut out, av.y);
                push_f32(&mut out, av.z);
                push_f32(&mut out, body.gravity_scale());
                push_f32(&mut out, body.linear_damping());
                push_f32(&mut out, body.angular_damping());
                out.push(u8::from(body.is_sleeping()));
                out.push(u8::from(body.is_ccd_enabled()));
                out.extend_from_slice(&body.locked_axes().bits().to_le_bytes());
                push_f32(&mut out, body.mass());
            } else {
                out.push(0);
            }
        }

        out.extend_from_slice(&(self.entity_colliders.len() as u64).to_le_bytes());
        for (id, &ch) in &self.entity_colliders {
            push_str(&mut out, id);
            if let Some(col) = self.colliders.get(ch) {
                out.push(1);
                out.push(u8::from(col.is_enabled()));
                out.push(u8::from(col.is_sensor()));
                let cg = col.collision_groups();
                out.extend_from_slice(&cg.memberships.bits().to_le_bytes());
                out.extend_from_slice(&cg.filter.bits().to_le_bytes());
                out.push(cg.test_mode as u8);
                let sg = col.solver_groups();
                out.extend_from_slice(&sg.memberships.bits().to_le_bytes());
                out.extend_from_slice(&sg.filter.bits().to_le_bytes());
                out.push(sg.test_mode as u8);
                push_f32(&mut out, col.friction());
                push_f32(&mut out, col.restitution());
                let pose = col.position();
                push_f32(&mut out, pose.translation.x);
                push_f32(&mut out, pose.translation.y);
                push_f32(&mut out, pose.translation.z);
                let q = pose.rotation;
                for c in [q.x, q.y, q.z, q.w] {
                    push_f32(&mut out, c);
                }
            } else {
                out.push(0);
            }
        }

        out.extend_from_slice(&(self.entity_joints.len() as u64).to_le_bytes());
        for (id, &(jh, kind)) in &self.entity_joints {
            push_str(&mut out, id);
            out.push(kind as u8);
            if let Some(j) = self.impulse_joints.get(jh) {
                out.push(1);
                out.push(u8::from(j.data.is_enabled()));
                out.push(u8::from(j.data.contacts_enabled));
                out.extend_from_slice(&j.data.locked_axes.bits().to_le_bytes());
                out.extend_from_slice(&j.data.limit_axes.bits().to_le_bytes());
                out.extend_from_slice(&j.data.motor_axes.bits().to_le_bytes());
                let a1 = j.data.local_anchor1();
                let a2 = j.data.local_anchor2();
                push_f32(&mut out, a1.x);
                push_f32(&mut out, a1.y);
                push_f32(&mut out, a1.z);
                push_f32(&mut out, a2.x);
                push_f32(&mut out, a2.y);
                push_f32(&mut out, a2.z);
                for axis in [
                    JointAxis::LinX,
                    JointAxis::LinY,
                    JointAxis::LinZ,
                    JointAxis::AngX,
                    JointAxis::AngY,
                    JointAxis::AngZ,
                ] {
                    if let Some(lim) = j.data.limits(axis) {
                        out.push(1);
                        push_f32(&mut out, lim.min);
                        push_f32(&mut out, lim.max);
                    } else {
                        out.push(0);
                    }
                    if let Some(mot) = j.data.motor(axis) {
                        out.push(1);
                        push_f32(&mut out, mot.target_vel);
                        push_f32(&mut out, mot.target_pos);
                        push_f32(&mut out, mot.stiffness);
                        push_f32(&mut out, mot.damping);
                        push_f32(&mut out, mot.max_force);
                    } else {
                        out.push(0);
                    }
                }
            } else {
                out.push(0);
            }
        }

        let contacts = self.active_contacts();
        out.extend_from_slice(&(contacts.len() as u64).to_le_bytes());
        for c in contacts {
            push_str(&mut out, &c.entity_a);
            push_str(&mut out, &c.entity_b);
            out.push(u8::from(c.is_sensor));
        }

        out
    }

    pub fn capture_local_snapshot(&self) -> Physics3DLocalSnapshot {
        Physics3DLocalSnapshot {
            gravity: self.gravity,
            integration_parameters: self.integration_parameters,
            islands: self.islands.clone(),
            broad_phase: self.broad_phase.clone(),
            narrow_phase: self.narrow_phase.clone(),
            bodies: self.bodies.clone(),
            colliders: self.colliders.clone(),
            impulse_joints: self.impulse_joints.clone(),
            multibody_joints: self.multibody_joints.clone(),
            soft_bodies: self.soft_bodies.clone(),
            ccd_solver: self.ccd_solver.clone(),
            entity_bodies: self.entity_bodies.clone(),
            entity_colliders: self.entity_colliders.clone(),
            collider_to_entity: self.collider_to_entity.clone(),
            entity_joints: self.entity_joints.clone(),
            character_ids: self.character_ids.clone(),
            last_grounded: self.last_grounded.clone(),
            query_pipeline_dirty: self.query_pipeline_dirty,
            structural_query_dirty: self.structural_query_dirty,
            dirty_query_colliders: self.dirty_query_colliders.clone(),
            handle_lookup: self.handle_lookup.clone(),
        }
    }

    pub fn capture_local_snapshot_into(&self, dst: &mut Physics3DLocalSnapshot) {
        dst.gravity = self.gravity;
        dst.integration_parameters = self.integration_parameters;
        dst.islands.clone_from(&self.islands);
        dst.broad_phase.clone_from(&self.broad_phase);
        dst.narrow_phase.clone_from(&self.narrow_phase);
        dst.bodies.clone_from(&self.bodies);
        dst.colliders.clone_from(&self.colliders);
        dst.impulse_joints.clone_from(&self.impulse_joints);
        dst.multibody_joints.clone_from(&self.multibody_joints);
        dst.soft_bodies.clone_from(&self.soft_bodies);
        dst.ccd_solver.clone_from(&self.ccd_solver);
        dst.entity_bodies.clone_from(&self.entity_bodies);
        dst.entity_colliders.clone_from(&self.entity_colliders);
        dst.collider_to_entity.clone_from(&self.collider_to_entity);
        dst.entity_joints.clone_from(&self.entity_joints);
        dst.character_ids.clone_from(&self.character_ids);
        dst.last_grounded.clone_from(&self.last_grounded);
        dst.query_pipeline_dirty = self.query_pipeline_dirty;
        dst.structural_query_dirty = self.structural_query_dirty;
        dst.dirty_query_colliders
            .clone_from(&self.dirty_query_colliders);
        dst.handle_lookup.clone_from(&self.handle_lookup);
    }

    pub fn restore_local_snapshot(&mut self, snap: &Physics3DLocalSnapshot) {
        self.gravity = snap.gravity;
        self.integration_parameters = snap.integration_parameters;
        self.islands.clone_from(&snap.islands);
        self.broad_phase.clone_from(&snap.broad_phase);
        self.narrow_phase.clone_from(&snap.narrow_phase);
        self.bodies.clone_from(&snap.bodies);
        self.colliders.clone_from(&snap.colliders);
        self.impulse_joints.clone_from(&snap.impulse_joints);
        self.multibody_joints.clone_from(&snap.multibody_joints);
        self.soft_bodies.clone_from(&snap.soft_bodies);
        self.ccd_solver.clone_from(&snap.ccd_solver);
        self.entity_bodies.clone_from(&snap.entity_bodies);
        self.entity_colliders.clone_from(&snap.entity_colliders);
        self.collider_to_entity.clone_from(&snap.collider_to_entity);
        self.entity_joints.clone_from(&snap.entity_joints);
        self.character_ids.clone_from(&snap.character_ids);
        self.last_grounded.clone_from(&snap.last_grounded);
        self.query_pipeline_dirty = snap.query_pipeline_dirty;
        self.structural_query_dirty = snap.structural_query_dirty;
        self.dirty_query_colliders
            .clone_from(&snap.dirty_query_colliders);
        self.handle_lookup.clone_from(&snap.handle_lookup);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zulvox_contract::ControllerKind;

    fn make_floor_and_offset_character() -> Physics3D {
        let mut phys = Physics3D::new([0.0, -9.81, 0.0]);
        phys.upsert_entity(
            "floor",
            &TransformDoc {
                position: [0.0, -0.5, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            },
            Some(&RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: Some(0.8),
                restitution: Some(0.0),
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }),
            Some(&ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([20.0, 1.0, 20.0]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: Some(0.8),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            }),
            None,
        );
        phys.upsert_entity(
            "player",
            &TransformDoc {
                position: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            },
            None,
            Some(&ColliderComponent {
                shape: ColliderShape::Capsule,
                size: None,
                radius: Some(0.35),
                height: Some(1.76),
                center: [0.0, 0.88, 0.0],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }),
            Some(&ControllerComponent {
                kind: ControllerKind::Character3d,
                speed: 5.0,
                jump: 6.0,
                step_height: Some(0.35),
                slope_limit_deg: Some(45.0),
                ..ControllerComponent::default()
            }),
        );
        phys.sync_query_pipeline();
        phys
    }

    #[test]
    fn z21_character_with_collider_center_offset_stays_on_floor_for_60_ticks() {
        let mut phys = make_floor_and_offset_character();
        let dt = 1.0 / 60.0;
        let mut vy = 0.0_f32;
        let mut grounded = false;
        let mut last = None;
        for _ in 0..60 {
            if grounded && vy < 0.0 {
                vy = -0.5;
            } else {
                vy = (vy - 9.81 * dt).max(-40.0);
            }
            let res = phys
                .move_character("player", [0.0, vy * dt, 0.0], dt, 0.35, 45.0)
                .expect("character step succeeds");
            phys.step(dt);
            grounded = res.grounded;
            if grounded && vy < 0.0 {
                vy = 0.0;
            }
            last = Some(res);
        }
        let res = last.unwrap();
        assert!(res.grounded, "character should be grounded on floor");
        assert!(
            res.position[1].abs() < 0.05,
            "expected |position.y| < 0.05 with collider.center=[0,0.88,0], got {}",
            res.position[1]
        );
        let body_pose = phys
            .read_all_poses()
            .into_iter()
            .find(|(id, _)| id == "player")
            .unwrap()
            .1;
        assert!(
            body_pose.position[1].abs() < 0.05,
            "expected body pose y < 0.05, got {}",
            body_pose.position[1]
        );
    }

    #[test]
    fn set_body_rotation_persists_across_move_character_and_read_all_poses() {
        let mut phys = make_floor_and_offset_character();
        let half = std::f32::consts::FRAC_PI_4; // 90 deg yaw
        let target_rot = [0.0, half.sin(), 0.0, half.cos()];
        assert!(phys.set_body_rotation("player", target_rot));

        let dt = 1.0 / 60.0;
        phys.move_character("player", [0.05, -0.02, -0.05], dt, 0.35, 45.0)
            .expect("move_character succeeds");
        phys.step(dt);

        let pose = phys
            .read_all_poses()
            .into_iter()
            .find(|(id, _)| id == "player")
            .unwrap()
            .1;
        let dot = (pose.rotation[0] * target_rot[0]
            + pose.rotation[1] * target_rot[1]
            + pose.rotation[2] * target_rot[2]
            + pose.rotation[3] * target_rot[3])
            .abs();
        assert!(
            (dot - 1.0).abs() < 1e-4,
            "expected rotation {:?} preserved, got {:?}",
            target_rot,
            pose.rotation
        );
    }

    #[test]
    fn remove_target_entity_cleans_owner_joint_in_3d() {
        let mut phys = Physics3D::new([0.0, -9.81, 0.0]);
        let t_a = TransformDoc {
            position: [0.0, 2.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        };
        let t_b = TransformDoc {
            position: [1.0, 2.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        };
        let dyn_rb = RigidBodyComponent {
            kind: RigidBodyKind::Dynamic,
            mass: None,
            friction: None,
            restitution: None,
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        };
        phys.upsert_entity("a", &t_a, Some(&dyn_rb), None, None);
        phys.upsert_entity("b", &t_b, Some(&dyn_rb), None, None);
        let joint = JointComponent {
            kind: JointKind::Fixed,
            target_entity: "b".to_string(),
            local_anchor_a: [0.0; 3],
            local_anchor_b: [0.0; 3],
            axis: None,
            limits: None,
            motor_target_velocity: None,
            motor_target_position: None,
            motor_stiffness: None,
            motor_damping: None,
            motor_max_force: None,
            rest_length: None,
            stiffness: None,
            damping: None,
            contacts_enabled: false,
            enabled: true,
        };
        assert!(phys.upsert_joint("a", &joint));
        assert!(phys.has_joint("a"));
        phys.remove_entity("b");
        assert!(!phys.has_joint("a"));
    }

    #[test]
    fn g5_prepared_terrain_matches_rapier_raycast_when_translated_rotated_scaled() {
        let mut phys = Physics3D::new([0.0, -9.81, 0.0]);
        let comp = TerrainComponent {
            width: 17,
            depth: 17,
            size: [16.0, 16.0],
            height_scale: 1.5,
            seed: 42,
            low_color: None,
            mid_color: None,
            high_color: None,
            splat_layers: Vec::new(),
            splat_ops: Vec::new(),
            triplanar_enabled: false,
            triplanar_slope_threshold_deg: 35.0,
            ops: vec![zulvox_contract::TerrainOp::Fbm {
                octaves: 3,
                frequency: 0.15,
                amplitude: 2.0,
                lacunarity: 2.0,
                gain: 0.5,
            }],
        };
        let angle = 41.0_f32.to_radians();
        let parent = TransformDoc {
            position: [10.0, 2.5, -6.0],
            rotation: [0.0, (angle * 0.5).sin(), 0.0, (angle * 0.5).cos()],
            scale: [1.5, 1.5, 1.5],
        };
        let local = TransformDoc {
            position: [2.0, -0.5, 1.0],
            rotation: [0.0, (0.3_f32).sin(), 0.0, (0.3_f32).cos()],
            scale: [1.0, 1.2, 1.0],
        };
        let grid = std::sync::Arc::new(zulvox_terrain::evaluate_terrain(&comp));
        let prepared =
            zulvox_terrain::PreparedTerrain::from_parent_and_local(grid, &parent, &local);
        phys.add_prepared_terrain_entity("terrain_main", &prepared);

        for lx in [-5.2_f32, -1.7, 0.35, 2.9, 5.4] {
            for lz in [-4.8_f32, -1.1, 1.8, 4.6] {
                let m = prepared.world_matrix;
                let wx = m[0][0] * lx + m[2][0] * lz + m[3][0];
                let wz = m[0][2] * lx + m[2][2] * lz + m[3][2];
                let expected_y = prepared
                    .sample_world_height(wx, wz)
                    .expect("prepared sample hits");
                let hit = phys
                    .raycast([wx, 100.0, wz], [0.0, -1.0, 0.0], 200.0, None)
                    .expect("rapier heightfield raycast hits");
                assert_eq!(hit.entity_id, "terrain_main");
                assert!(
                    (hit.point[1] - expected_y).abs() < 1e-3,
                    "raycast vs PreparedTerrain mismatch at ({wx}, {wz}): rapier={}, prepared={expected_y}",
                    hit.point[1]
                );
            }
        }
    }
}
