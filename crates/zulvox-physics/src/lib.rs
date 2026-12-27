//! Unified deterministic 3D (`rapier3d`) and 2D (`rapier2d`) physics wrapper for Zulvox.
//!
//! Both backends compile with `enhanced-determinism` and `serde-serialize`.
//! Entity-to-handle mappings use `BTreeMap` exclusively so iteration order is always deterministic.

mod dim2;
mod dim3;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use zulvox_contract::{
    ColliderComponent, ControllerComponent, JointComponent, RigidBodyComponent, SceneDocument,
    SceneSpace, TerrainComponent, TransformDoc,
};

#[derive(Debug, Error)]
pub enum PhysicsError {
    #[error("physics snapshot serialization error: {0}")]
    Snapshot(String),
    #[error("dimension mismatch: {0}")]
    DimensionMismatch(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ContactEventKind {
    Start,
    End,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhysicsContactEvent {
    pub kind: ContactEventKind,
    pub entity_a: String,
    pub entity_b: String,
    pub is_sensor: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RaycastHit {
    pub entity_id: String,
    pub distance: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub is_sensor: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BodyPoseState {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub linear_velocity: [f32; 3],
    pub grounded: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CharacterStepResult {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub grounded: bool,
    pub ground_normal: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_entity: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct CharacterMoveRequest<'a> {
    pub id: &'a str,
    pub desired_delta: [f32; 3],
    pub dt: f32,
    pub step_height: f32,
    pub slope_limit_deg: f32,
    pub rotation: Option<[f32; 4]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsSnapshot {
    pub space: SceneSpace,
    pub payload_json: String,
}

enum PhysicsInner {
    Dim3(Box<dim3::Physics3D>),
    Dim2(Box<dim2::Physics2D>),
}

/// Unified deterministic physics world dispatching to `rapier3d` or `rapier2d`.
pub struct PhysicsWorld {
    inner: PhysicsInner,
}

impl PhysicsWorld {
    pub fn new(space: SceneSpace, gravity: [f32; 3]) -> Self {
        match space {
            SceneSpace::ThreeD => Self {
                inner: PhysicsInner::Dim3(Box::new(dim3::Physics3D::new(gravity))),
            },
            SceneSpace::TwoD => Self {
                inner: PhysicsInner::Dim2(Box::new(dim2::Physics2D::new([gravity[0], gravity[1]]))),
            },
        }
    }

    pub fn space(&self) -> SceneSpace {
        match self.inner {
            PhysicsInner::Dim3(_) => SceneSpace::ThreeD,
            PhysicsInner::Dim2(_) => SceneSpace::TwoD,
        }
    }

    pub fn set_gravity(&mut self, gravity: [f32; 3]) {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_gravity(gravity),
            PhysicsInner::Dim2(p) => p.set_gravity([gravity[0], gravity[1]]),
        }
    }

    pub fn gravity(&self) -> [f32; 3] {
        match &self.inner {
            PhysicsInner::Dim3(p) => p.gravity(),
            PhysicsInner::Dim2(p) => {
                let g = p.gravity();
                [g[0], g[1], 0.0]
            }
        }
    }

    pub fn has_joint(&self, id: &str) -> bool {
        match &self.inner {
            PhysicsInner::Dim3(p) => p.has_joint(id),
            PhysicsInner::Dim2(p) => p.has_joint(id),
        }
    }

    /// Populates physics bodies and colliders from a `SceneDocument` in deterministic sorted ID order.
    pub fn build_from_scene(scene: &SceneDocument, gravity: [f32; 3]) -> Self {
        let mut world = Self::new(scene.meta.space, gravity);
        let mut ids: Vec<&str> = scene.entities.iter().map(|e| e.id.as_str()).collect();
        ids.sort_unstable();
        for &id in &ids {
            if let Some(ent) = scene.entity(id) {
                let rb = ent.components.get("rigidbody").and_then(|c| match c {
                    zulvox_contract::Component::RigidBody(r) => Some(r),
                    _ => None,
                });
                let col = ent.components.get("collider").and_then(|c| match c {
                    zulvox_contract::Component::Collider(c) => Some(c),
                    _ => None,
                });
                let ctrl = ent.components.get("controller").and_then(|c| match c {
                    zulvox_contract::Component::Controller(c) => Some(c),
                    _ => None,
                });
                let terrain = ent.components.get("terrain").and_then(|c| match c {
                    zulvox_contract::Component::Terrain(t) => Some(t),
                    _ => None,
                });
                if let Some(t) = terrain
                    && scene.meta.space == SceneSpace::ThreeD
                {
                    world.add_terrain_entity(id, &ent.transform, t);
                } else {
                    world.upsert_entity(id, &ent.transform, rb, col, ctrl);
                }
            }
        }
        // Second pass: insert deterministic impulse joints after all bodies exist.
        for id in ids {
            if let Some(ent) = scene.entity(id)
                && let Some(zulvox_contract::Component::Joint(j)) = ent.components.get("joint")
            {
                world.upsert_joint(id, j);
            }
        }
        world.sync_query_pipeline();
        world
    }

    /// Synchronizes the broad-phase BVH so newly placed or moved colliders participate in raycasts immediately.
    pub fn sync_query_pipeline(&mut self) {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.sync_query_pipeline(),
            PhysicsInner::Dim2(p) => p.sync_query_pipeline(),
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
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.upsert_entity(id, transform, rb, col, ctrl),
            PhysicsInner::Dim2(p) => p.upsert_entity(id, transform, rb, col, ctrl),
        }
    }

    /// Adds or replaces a static terrain heightfield entity in 3D worlds (no-op in 2D).
    pub fn add_terrain_entity(
        &mut self,
        id: &str,
        transform: &TransformDoc,
        terrain: &TerrainComponent,
    ) {
        if let PhysicsInner::Dim3(p) = &mut self.inner {
            p.add_terrain_entity(id, transform, terrain);
        }
    }

    pub fn remove_entity(&mut self, id: &str) {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.remove_entity(id),
            PhysicsInner::Dim2(p) => p.remove_entity(id),
        }
    }

    pub fn set_pose(&mut self, id: &str, position: [f32; 3], rotation: [f32; 4]) {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_pose(id, position, rotation),
            PhysicsInner::Dim2(p) => p.set_pose(id, position, rotation),
        }
    }

    pub fn set_body_rotation(&mut self, id: &str, rot: [f32; 4]) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_body_rotation(id, rot),
            PhysicsInner::Dim2(p) => p.set_body_rotation(id, rot),
        }
    }

    pub fn set_collider_enabled(&mut self, id: &str, enabled: bool) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_collider_enabled(id, enabled),
            PhysicsInner::Dim2(p) => p.set_collider_enabled(id, enabled),
        }
    }

    pub fn set_sensor(&mut self, id: &str, is_sensor: bool) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_sensor(id, is_sensor),
            PhysicsInner::Dim2(p) => p.set_sensor(id, is_sensor),
        }
    }

    pub fn set_linear_velocity(&mut self, id: &str, velocity: [f32; 3]) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_linear_velocity(id, velocity),
            PhysicsInner::Dim2(p) => p.set_linear_velocity(id, [velocity[0], velocity[1]]),
        }
    }

    pub fn apply_impulse(&mut self, id: &str, impulse: [f32; 3]) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.apply_impulse(id, impulse),
            PhysicsInner::Dim2(p) => p.apply_impulse(id, [impulse[0], impulse[1]]),
        }
    }

    pub fn upsert_joint(&mut self, id: &str, joint: &JointComponent) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.upsert_joint(id, joint),
            PhysicsInner::Dim2(p) => p.upsert_joint(id, joint),
        }
    }

    pub fn remove_joint(&mut self, id: &str) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.remove_joint(id),
            PhysicsInner::Dim2(p) => p.remove_joint(id),
        }
    }

    pub fn set_joint_enabled(&mut self, id: &str, enabled: bool) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_joint_enabled(id, enabled),
            PhysicsInner::Dim2(p) => p.set_joint_enabled(id, enabled),
        }
    }

    pub fn set_joint_motor(
        &mut self,
        id: &str,
        target_vel: f32,
        max_force: Option<f32>,
        damping: Option<f32>,
    ) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_joint_motor(id, target_vel, max_force, damping),
            PhysicsInner::Dim2(p) => p.set_joint_motor(id, target_vel, max_force, damping),
        }
    }

    pub fn set_joint_motor_position(
        &mut self,
        id: &str,
        target_pos: f32,
        stiffness: Option<f32>,
        damping: Option<f32>,
        max_force: Option<f32>,
    ) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => {
                p.set_joint_motor_position(id, target_pos, stiffness, damping, max_force)
            }
            PhysicsInner::Dim2(p) => {
                p.set_joint_motor_position(id, target_pos, stiffness, damping, max_force)
            }
        }
    }

    pub fn set_collision_groups(&mut self, id: &str, layer: u32, mask: u32) -> bool {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.set_collision_groups(id, layer, mask),
            PhysicsInner::Dim2(p) => p.set_collision_groups(id, layer, mask),
        }
    }

    pub fn collider_layer(&self, id: &str) -> Option<u32> {
        match &self.inner {
            PhysicsInner::Dim3(p) => p.collider_layer(id),
            PhysicsInner::Dim2(p) => p.collider_layer(id),
        }
    }

    /// Returns sorted unique entity IDs currently overlapping or contacting `id`.
    pub fn overlaps(&self, id: &str) -> Vec<String> {
        self.overlaps_with_mask(id, None)
    }

    /// Returns sorted unique entity IDs currently overlapping or contacting `id`, optionally filtered by `layer_mask`.
    pub fn overlaps_with_mask(&self, id: &str, layer_mask: Option<u32>) -> Vec<String> {
        let mut out = Vec::new();
        for ev in self.active_contacts() {
            let other = if ev.entity_a == id {
                Some(ev.entity_b)
            } else if ev.entity_b == id {
                Some(ev.entity_a)
            } else {
                None
            };
            if let Some(other_id) = other {
                if let Some(mask) = layer_mask {
                    let hit = self
                        .collider_layer(&other_id)
                        .is_some_and(|layer| (layer & mask) != 0);
                    if !hit {
                        continue;
                    }
                }
                out.push(other_id);
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// Moves a character-controller entity by `desired_delta` using Rapier's kinematic sweep solver.
    pub fn move_character(
        &mut self,
        id: &str,
        desired_delta: [f32; 3],
        dt: f32,
        step_height: f32,
        slope_limit_deg: f32,
    ) -> Option<CharacterStepResult> {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => {
                p.move_character(id, desired_delta, dt, step_height, slope_limit_deg)
            }
            PhysicsInner::Dim2(p) => p.move_character(
                id,
                [desired_delta[0], desired_delta[1]],
                dt,
                step_height,
                slope_limit_deg,
            ),
        }
    }

    /// Evaluates all character sweeps against the consistent pre-controller physics state,
    /// then publishes all resulting body/collider poses in sorted entity ID order.
    pub fn move_characters_batch(
        &mut self,
        requests: &[CharacterMoveRequest<'_>],
    ) -> BTreeMap<String, CharacterStepResult> {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.move_characters_batch(requests),
            PhysicsInner::Dim2(p) => p.move_characters_batch(requests),
        }
    }

    /// Steps the rigidbody/collision pipeline by fixed `dt` seconds and returns sorted events.
    pub fn step(&mut self, dt: f32) -> Vec<PhysicsContactEvent> {
        match &mut self.inner {
            PhysicsInner::Dim3(p) => p.step(dt),
            PhysicsInner::Dim2(p) => p.step(dt),
        }
    }

    /// Reads current pose and velocity of every tracked body in deterministic sorted entity ID order.
    pub fn read_all_poses(&self) -> Vec<(String, BodyPoseState)> {
        match &self.inner {
            PhysicsInner::Dim3(p) => p.read_all_poses(),
            PhysicsInner::Dim2(p) => p.read_all_poses(),
        }
    }

    /// Returns active sensor/contact pairs sorted canonically by `(entity_a, entity_b, is_sensor)`.
    pub fn active_contacts(&self) -> Vec<PhysicsContactEvent> {
        match &self.inner {
            PhysicsInner::Dim3(p) => p.active_contacts(),
            PhysicsInner::Dim2(p) => p.active_contacts(),
        }
    }

    /// Canonical byte representation of all authoritative physics state (gravity, grounded,
    /// characters, bodies, colliders, joints, and active contacts) for `DigestVersion::V2`.
    pub fn authoritative_bytes(&self) -> Vec<u8> {
        match &self.inner {
            PhysicsInner::Dim3(p) => p.authoritative_bytes(),
            PhysicsInner::Dim2(p) => p.authoritative_bytes(),
        }
    }

    /// Deterministic 128-bit hex hash of [`PhysicsWorld::authoritative_bytes`].
    pub fn authoritative_hash(&self) -> String {
        let bytes = self.authoritative_bytes();
        let mut h1: u64 = 0xcbf29ce484222325;
        let mut h2: u64 = 0x9e3779b97f4a7c15;
        for &b in &bytes {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 = h2.wrapping_add(u64::from(b) ^ (h1 >> 17));
            h2 = h2.wrapping_mul(0xff51afd7ed558ccd);
        }
        format!("{h1:016x}{h2:016x}")
    }

    pub fn raycast(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
    ) -> Option<RaycastHit> {
        self.raycast_with_mask(from, dir, max_dist, exclude_entity, None)
    }

    pub fn raycast_with_mask(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
        layer_mask: Option<u32>,
    ) -> Option<RaycastHit> {
        match &self.inner {
            PhysicsInner::Dim3(p) => {
                p.raycast_with_mask(from, dir, max_dist, exclude_entity, layer_mask)
            }
            PhysicsInner::Dim2(p) => p.raycast_with_mask(
                [from[0], from[1]],
                [dir[0], dir[1]],
                max_dist,
                exclude_entity,
                layer_mask,
            ),
        }
    }

    pub fn raycast_solid(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
    ) -> Option<RaycastHit> {
        self.raycast_solid_with_mask(from, dir, max_dist, exclude_entity, None)
    }

    pub fn raycast_solid_with_mask(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: Option<&str>,
        layer_mask: Option<u32>,
    ) -> Option<RaycastHit> {
        match &self.inner {
            PhysicsInner::Dim3(p) => {
                p.raycast_solid_with_mask(from, dir, max_dist, exclude_entity, layer_mask)
            }
            PhysicsInner::Dim2(p) => p.raycast_solid_with_mask(
                [from[0], from[1]],
                [dir[0], dir[1]],
                max_dist,
                exclude_entity,
                layer_mask,
            ),
        }
    }

    pub fn snapshot(&self) -> Result<PhysicsSnapshot, PhysicsError> {
        let (space, payload_json) = match &self.inner {
            PhysicsInner::Dim3(p) => (
                SceneSpace::ThreeD,
                serde_json::to_string(p.as_ref())
                    .map_err(|e| PhysicsError::Snapshot(e.to_string()))?,
            ),
            PhysicsInner::Dim2(p) => (
                SceneSpace::TwoD,
                serde_json::to_string(p.as_ref())
                    .map_err(|e| PhysicsError::Snapshot(e.to_string()))?,
            ),
        };
        Ok(PhysicsSnapshot {
            space,
            payload_json,
        })
    }

    pub fn restore(&mut self, snap: &PhysicsSnapshot) -> Result<(), PhysicsError> {
        match (&mut self.inner, snap.space) {
            (PhysicsInner::Dim3(p), SceneSpace::ThreeD) => {
                let decoded: dim3::Physics3D = serde_json::from_str(&snap.payload_json)
                    .map_err(|e| PhysicsError::Snapshot(e.to_string()))?;
                **p = decoded;
                Ok(())
            }
            (PhysicsInner::Dim2(p), SceneSpace::TwoD) => {
                let decoded: dim2::Physics2D = serde_json::from_str(&snap.payload_json)
                    .map_err(|e| PhysicsError::Snapshot(e.to_string()))?;
                **p = decoded;
                Ok(())
            }
            _ => Err(PhysicsError::DimensionMismatch(
                "physics snapshot space does not match world space".to_string(),
            )),
        }
    }
}
