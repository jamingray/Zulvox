use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::dynamics::{
    CCDSolver, ImpulseJointSet, IntegrationParameters, IslandManager, LockedAxes,
    MultibodyJointSet, RigidBodyBuilder, RigidBodyHandle, RigidBodySet, SoftBodySet,
};
use rapier3d::geometry::{
    ActiveCollisionTypes, Array2, BroadPhaseBvh, ColliderBuilder, ColliderHandle, ColliderSet,
    CollisionEvent, HeightFieldFlags, NarrowPhase, Ray,
};
use rapier3d::glamx::Quat;
use rapier3d::math::{Pose3, Vec3};
use rapier3d::pipeline::{ActiveEvents, EventHandler, PhysicsPipeline, QueryFilter};
use serde::{Deserialize, Serialize};
use zulvox_contract::{
    ColliderComponent, ColliderShape, ControllerComponent, RigidBodyComponent, RigidBodyKind,
    TerrainComponent, TransformDoc,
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
    character_ids: BTreeSet<String>,
    last_grounded: BTreeMap<String, bool>,
}

fn handle_key(h: ColliderHandle) -> String {
    let (idx, gen_id) = h.into_raw_parts();
    format!("{idx}:{gen_id}")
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
            character_ids: BTreeSet::new(),
            last_grounded: BTreeMap::new(),
        }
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
                cb = cb.position(pose);
                self.colliders.insert(cb.build())
            };
            self.entity_colliders.insert(id.to_string(), ch);
            self.collider_to_entity
                .insert(handle_key(ch), id.to_string());
        }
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
        self.remove_entity(id);

        let grid = zulvox_terrain::evaluate_terrain(terrain);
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

        self.broad_phase.update(
            &self.integration_parameters,
            &self.colliders,
            &self.bodies,
            &[ch],
            &[],
            &mut Vec::new(),
        );
    }

    pub fn remove_entity(&mut self, id: &str) {
        self.character_ids.remove(id);
        self.last_grounded.remove(id);
        if let Some(ch) = self.entity_colliders.remove(id) {
            self.collider_to_entity.remove(&handle_key(ch));
            self.colliders.remove(
                ch,
                &mut self.islands,
                &mut self.bodies,
                &mut self.soft_bodies,
                true,
            );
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
        }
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
        }
    }

    pub fn set_collider_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(&ch) = self.entity_colliders.get(id) else {
            return false;
        };
        let Some(col) = self.colliders.get_mut(ch) else {
            return false;
        };
        col.set_enabled(enabled);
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
        let bh = *self.entity_bodies.get(id)?;
        let ch = *self.entity_colliders.get(id)?;

        // Sync broadphase before querying so newly placed colliders participate immediately.
        let modified: Vec<ColliderHandle> = self.entity_colliders.values().copied().collect();
        self.broad_phase.update(
            &self.integration_parameters,
            &self.colliders,
            &self.bodies,
            &modified,
            &[],
            &mut Vec::new(),
        );

        let (shape_clone, char_pos) = {
            let col = self.colliders.get(ch)?;
            (col.shared_shape().clone(), *col.position())
        };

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
            .predicate(&enabled_pred);
        let qp = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            filter,
        );

        let desired = Vec3::new(desired_delta[0], desired_delta[1], desired_delta[2]);
        let mut ground_normal = None;
        let movement =
            controller.move_shape(dt, &qp, shape_clone.as_ref(), &char_pos, desired, |c| {
                if c.hit.normal1.y > 0.5 {
                    let n = c.hit.normal1;
                    ground_normal = Some([n.x, n.y, n.z]);
                }
            });

        let new_pos = char_pos.translation + movement.translation;
        let body = self.bodies.get_mut(bh)?;
        let mut next_pose = *body.position();
        next_pose.translation = new_pos;
        body.set_next_kinematic_position(next_pose);
        body.set_position(next_pose, true);

        self.last_grounded.insert(id.to_string(), movement.grounded);

        let inv_dt = if dt > 0.0 { 1.0 / dt } else { 0.0 };
        let v = movement.translation * inv_dt;

        Some(CharacterStepResult {
            position: [new_pos.x, new_pos.y, new_pos.z],
            velocity: [v.x, v.y, v.z],
            grounded: movement.grounded,
            ground_normal,
        })
    }

    pub fn step(&mut self, dt: f32) -> Vec<PhysicsContactEvent> {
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

        let mut out = Vec::new();
        for ev in handler.drain() {
            let (kind, h1, h2, flags) = match ev {
                CollisionEvent::Started(a, b, f) => (ContactEventKind::Start, a, b, f),
                CollisionEvent::Stopped(a, b, f) => (ContactEventKind::End, a, b, f),
            };
            let Some(ea) = self.collider_to_entity.get(&handle_key(h1)) else {
                continue;
            };
            let Some(eb) = self.collider_to_entity.get(&handle_key(h2)) else {
                continue;
            };
            let (a, b) = if ea <= eb {
                (ea.clone(), eb.clone())
            } else {
                (eb.clone(), ea.clone())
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
                let Some(other_id) = self.collider_to_entity.get(&handle_key(other_h)) else {
                    continue;
                };
                if id.as_str() > other_id.as_str() {
                    continue;
                }
                out.push(PhysicsContactEvent {
                    kind: ContactEventKind::Start,
                    entity_a: id.clone(),
                    entity_b: other_id.clone(),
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
                let Some(other_id) = self.collider_to_entity.get(&handle_key(other_h)) else {
                    continue;
                };
                if id.as_str() > other_id.as_str() {
                    continue;
                }
                out.push(PhysicsContactEvent {
                    kind: ContactEventKind::Start,
                    entity_a: id.clone(),
                    entity_b: other_id.clone(),
                    is_sensor: false,
                });
            }
        }
        out.sort();
        out.dedup();
        out
    }

    pub fn raycast(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
    ) -> Option<RaycastHit> {
        let d = Vec3::new(dir[0], dir[1], dir[2]);
        let d_len = d.length();
        if d_len <= 1e-6 || !d_len.is_finite() {
            return None;
        }
        let d_norm = d / d_len;
        let ray = Ray::new(Vec3::new(from[0], from[1], from[2]), d_norm);
        let enabled_pred =
            |_h: ColliderHandle, col: &rapier3d::geometry::Collider| col.is_enabled();
        let mut filter = QueryFilter::default().predicate(&enabled_pred);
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
        let entity_id = self.collider_to_entity.get(&handle_key(ch))?.clone();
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
}
