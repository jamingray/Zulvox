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
    ColliderComponent, ControllerComponent, EntityDoc, JointComponent, RigidBodyComponent,
    SceneDocument, SceneSpace, TerrainComponent, TransformDoc,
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

#[derive(Clone)]
enum LocalPhysicsInner {
    Dim3(Box<dim3::Physics3DLocalSnapshot>),
    Dim2(Box<dim2::Physics2DLocalSnapshot>),
}

/// Typed in-memory physics snapshot for local rollback rings without JSON serialization (`R2.4`).
#[derive(Clone)]
pub struct LocalPhysicsSnapshot {
    inner: LocalPhysicsInner,
}

impl LocalPhysicsSnapshot {
    pub fn space(&self) -> SceneSpace {
        match self.inner {
            LocalPhysicsInner::Dim3(_) => SceneSpace::ThreeD,
            LocalPhysicsInner::Dim2(_) => SceneSpace::TwoD,
        }
    }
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
        // Build a single O(N log N) sorted ID -> EntityDoc index (preserving first-match
        // `SceneDocument::entity` semantics) instead of scanning `scene.entities` linearly twice
        // per entity.
        let mut by_id: BTreeMap<&str, &EntityDoc> = BTreeMap::new();
        for ent in &scene.entities {
            by_id.entry(ent.id.as_str()).or_insert(ent);
        }

        let mut insert_entity = |id: &str, ent: &EntityDoc| {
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
        };

        let mut joints: Vec<(&str, &JointComponent)> = Vec::new();
        if by_id.len() == scene.entities.len() {
            // Fast path: all entity IDs are unique, so `by_id` iteration is already in exact
            // `ids.sort_unstable()` order without extra allocations or lookups.
            for (&id, &ent) in &by_id {
                insert_entity(id, ent);
                if let Some(zulvox_contract::Component::Joint(j)) = ent.components.get("joint") {
                    joints.push((id, j));
                }
            }
        } else {
            // Fallback for synthetic scenes with duplicate entity IDs: preserve exact sorted-ID
            // iteration count and first-match lookup semantics.
            let mut ids: Vec<&str> = scene.entities.iter().map(|e| e.id.as_str()).collect();
            ids.sort_unstable();
            for &id in &ids {
                if let Some(&ent) = by_id.get(id) {
                    insert_entity(id, ent);
                    if let Some(zulvox_contract::Component::Joint(j)) = ent.components.get("joint")
                    {
                        joints.push((id, j));
                    }
                }
            }
        }

        // Second pass: insert deterministic impulse joints after all bodies exist.
        for (id, j) in joints {
            world.upsert_joint(id, j);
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

    /// Adds or replaces a static terrain heightfield entity in 3D worlds from a pre-evaluated
    /// [`zulvox_terrain::HeightfieldGrid`] without re-evaluating terrain noise (no-op in 2D).
    pub fn add_heightfield_entity(
        &mut self,
        id: &str,
        transform: &TransformDoc,
        grid: &zulvox_terrain::HeightfieldGrid,
    ) {
        if let PhysicsInner::Dim3(p) = &mut self.inner {
            p.add_heightfield_entity(id, transform, grid);
        }
    }

    /// Adds or replaces a static terrain heightfield entity in 3D worlds from a shared
    /// [`zulvox_terrain::PreparedTerrain`] (extracting world pose & scale from `world_matrix`;
    /// no-op in 2D).
    pub fn add_prepared_terrain_entity(
        &mut self,
        id: &str,
        prepared: &zulvox_terrain::PreparedTerrain,
    ) {
        if let PhysicsInner::Dim3(p) = &mut self.inner {
            p.add_prepared_terrain_entity(id, prepared);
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

    pub fn capture_local_snapshot(&self) -> LocalPhysicsSnapshot {
        match &self.inner {
            PhysicsInner::Dim3(p) => LocalPhysicsSnapshot {
                inner: LocalPhysicsInner::Dim3(Box::new(p.capture_local_snapshot())),
            },
            PhysicsInner::Dim2(p) => LocalPhysicsSnapshot {
                inner: LocalPhysicsInner::Dim2(Box::new(p.capture_local_snapshot())),
            },
        }
    }

    pub fn capture_local_snapshot_into(&self, dst: &mut LocalPhysicsSnapshot) {
        match (&self.inner, &mut dst.inner) {
            (PhysicsInner::Dim3(p), LocalPhysicsInner::Dim3(d)) => {
                p.capture_local_snapshot_into(d);
            }
            (PhysicsInner::Dim2(p), LocalPhysicsInner::Dim2(d)) => {
                p.capture_local_snapshot_into(d);
            }
            _ => {
                *dst = self.capture_local_snapshot();
            }
        }
    }

    pub fn restore_local_snapshot(
        &mut self,
        snap: &LocalPhysicsSnapshot,
    ) -> Result<(), PhysicsError> {
        match (&mut self.inner, &snap.inner) {
            (PhysicsInner::Dim3(p), LocalPhysicsInner::Dim3(s)) => {
                p.restore_local_snapshot(s);
                Ok(())
            }
            (PhysicsInner::Dim2(p), LocalPhysicsInner::Dim2(s)) => {
                p.restore_local_snapshot(s);
                Ok(())
            }
            _ => Err(PhysicsError::DimensionMismatch(
                "local physics snapshot space does not match world space".to_string(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zulvox_contract::{
        ColliderShape, Component, JointKind, RigidBodyKind, SceneKind, SceneMeta,
    };

    fn reference_build_from_scene_linear(scene: &SceneDocument, gravity: [f32; 3]) -> PhysicsWorld {
        let mut world = PhysicsWorld::new(scene.meta.space, gravity);
        let mut ids: Vec<&str> = scene.entities.iter().map(|e| e.id.as_str()).collect();
        ids.sort_unstable();
        for &id in &ids {
            if let Some(ent) = scene.entity(id) {
                let rb = ent.components.get("rigidbody").and_then(|c| match c {
                    Component::RigidBody(r) => Some(r),
                    _ => None,
                });
                let col = ent.components.get("collider").and_then(|c| match c {
                    Component::Collider(c) => Some(c),
                    _ => None,
                });
                let ctrl = ent.components.get("controller").and_then(|c| match c {
                    Component::Controller(c) => Some(c),
                    _ => None,
                });
                let terrain = ent.components.get("terrain").and_then(|c| match c {
                    Component::Terrain(t) => Some(t),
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
        for id in ids {
            if let Some(ent) = scene.entity(id)
                && let Some(Component::Joint(j)) = ent.components.get("joint")
            {
                world.upsert_joint(id, j);
            }
        }
        world.sync_query_pipeline();
        world
    }

    fn dyn_box(id: &str, pos: [f32; 3]) -> EntityDoc {
        EntityDoc::new(id, id)
            .with_position(pos)
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(2.0),
                friction: Some(0.6),
                restitution: Some(0.1),
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([1.0, 1.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.6),
                restitution: Some(0.1),
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
    }

    fn assert_worlds_identical(a: &mut PhysicsWorld, b: &mut PhysicsWorld, joint_ids: &[&str]) {
        assert_eq!(a.authoritative_bytes(), b.authoritative_bytes());
        assert_eq!(a.authoritative_hash(), b.authoritative_hash());
        assert_eq!(a.read_all_poses(), b.read_all_poses());
        for &jid in joint_ids {
            assert_eq!(a.has_joint(jid), b.has_joint(jid));
        }
        let snap_a = a.snapshot().expect("snapshot a");
        let snap_b = b.snapshot().expect("snapshot b");
        assert_eq!(snap_a.space, snap_b.space);
        assert_eq!(snap_a.payload_json, snap_b.payload_json);

        for _ in 0..10 {
            let ev_a = a.step(1.0 / 60.0);
            let ev_b = b.step(1.0 / 60.0);
            assert_eq!(ev_a, ev_b);
        }
        assert_eq!(a.authoritative_bytes(), b.authoritative_bytes());
        assert_eq!(a.read_all_poses(), b.read_all_poses());
    }

    #[test]
    fn r2_1_build_from_scene_preserves_exact_order_handles_and_bytes_3d_and_2d() {
        let mut scene_3d = SceneDocument {
            schema_version: 1,
            meta: SceneMeta {
                name: "R2_1_3D".to_string(),
                space: SceneSpace::ThreeD,
                scene_kind: SceneKind::Gameplay,
                tick_rate: Some(60),
                bounds: None,
                gravity: Some([0.0, -9.81, 0.0]),
                environment: None,
                strings: BTreeMap::new(),
                input: None,
                budgets: None,
                multiplayer: None,
            },
            assets: BTreeMap::new(),
            entities: vec![
                dyn_box("z_box", [2.0, 3.0, 0.0]).with_component(Component::Joint(
                    JointComponent {
                        kind: JointKind::Hinge,
                        target_entity: "a_anchor".to_string(),
                        local_anchor_a: [0.0, 0.5, 0.0],
                        local_anchor_b: [0.0, -0.5, 0.0],
                        axis: Some([0.0, 0.0, 1.0]),
                        limits: Some([-1.0, 1.0]),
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
                    },
                )),
                EntityDoc::new("m_empty", "Empty").with_position([5.0, 0.0, 0.0]),
                EntityDoc::new("t_terrain", "Terrain").with_component(Component::Terrain(
                    TerrainComponent {
                        width: 5,
                        depth: 5,
                        size: [10.0, 10.0],
                        ..TerrainComponent::default()
                    },
                )),
                EntityDoc::new("a_anchor", "Anchor")
                    .with_position([0.0, 4.0, 0.0])
                    .with_component(Component::RigidBody(RigidBodyComponent {
                        kind: RigidBodyKind::Static,
                        mass: None,
                        friction: Some(0.5),
                        restitution: Some(0.0),
                        ccd: false,
                        lock_axes: None,
                        gravity_scale: 1.0,
                    }))
                    .with_component(Component::Collider(ColliderComponent {
                        shape: ColliderShape::Box,
                        size: Some([1.0, 1.0, 1.0]),
                        radius: None,
                        height: None,
                        center: [0.0; 3],
                        is_trigger: false,
                        friction: Some(0.5),
                        restitution: Some(0.0),
                        collision_layer: 1,
                        collision_mask: u32::MAX,
                    })),
                dyn_box("b_mid", [0.0, 2.0, 0.0]).with_component(Component::Joint(
                    JointComponent {
                        kind: JointKind::Fixed,
                        target_entity: "z_box".to_string(),
                        local_anchor_a: [0.5, 0.0, 0.0],
                        local_anchor_b: [-0.5, 0.0, 0.0],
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
                    },
                )),
            ],
            ui: None,
        };

        let mut opt_3d = PhysicsWorld::build_from_scene(&scene_3d, [0.0, -9.81, 0.0]);
        let mut ref_3d = reference_build_from_scene_linear(&scene_3d, [0.0, -9.81, 0.0]);
        assert!(opt_3d.has_joint("z_box"));
        assert!(opt_3d.has_joint("b_mid"));
        assert_worlds_identical(&mut opt_3d, &mut ref_3d, &["z_box", "b_mid", "a_anchor"]);

        // Duplicate-ID synthetic edge case also matches identically.
        scene_3d.entities.push(dyn_box("b_mid", [99.0, 99.0, 99.0]));
        let mut opt_dup = PhysicsWorld::build_from_scene(&scene_3d, [0.0, -9.81, 0.0]);
        let mut ref_dup = reference_build_from_scene_linear(&scene_3d, [0.0, -9.81, 0.0]);
        assert_worlds_identical(&mut opt_dup, &mut ref_dup, &["z_box", "b_mid", "a_anchor"]);

        // 2D scene parity with unsorted IDs and joints.
        let scene_2d = SceneDocument {
            schema_version: 1,
            meta: SceneMeta {
                name: "R2_1_2D".to_string(),
                space: SceneSpace::TwoD,
                scene_kind: SceneKind::Gameplay,
                tick_rate: Some(60),
                bounds: None,
                gravity: Some([0.0, -9.81, 0.0]),
                environment: None,
                strings: BTreeMap::new(),
                input: None,
                budgets: None,
                multiplayer: None,
            },
            assets: BTreeMap::new(),
            entities: vec![
                dyn_box("z_dyn", [1.0, 3.0, 0.0]).with_component(Component::Joint(
                    JointComponent {
                        kind: JointKind::Hinge,
                        target_entity: "a_floor".to_string(),
                        local_anchor_a: [0.0, 0.5, 0.0],
                        local_anchor_b: [0.0, 0.5, 0.0],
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
                    },
                )),
                EntityDoc::new("a_floor", "Floor")
                    .with_position([0.0, -1.0, 0.0])
                    .with_component(Component::RigidBody(RigidBodyComponent {
                        kind: RigidBodyKind::Static,
                        mass: None,
                        friction: Some(0.5),
                        restitution: Some(0.0),
                        ccd: false,
                        lock_axes: None,
                        gravity_scale: 1.0,
                    }))
                    .with_component(Component::Collider(ColliderComponent {
                        shape: ColliderShape::Box,
                        size: Some([10.0, 1.0, 1.0]),
                        radius: None,
                        height: None,
                        center: [0.0; 3],
                        is_trigger: false,
                        friction: Some(0.5),
                        restitution: Some(0.0),
                        collision_layer: 1,
                        collision_mask: u32::MAX,
                    })),
            ],
            ui: None,
        };
        let mut opt_2d = PhysicsWorld::build_from_scene(&scene_2d, [0.0, -9.81, 0.0]);
        let mut ref_2d = reference_build_from_scene_linear(&scene_2d, [0.0, -9.81, 0.0]);
        assert!(opt_2d.has_joint("z_dyn"));
        assert_worlds_identical(&mut opt_2d, &mut ref_2d, &["z_dyn", "a_floor"]);
    }

    #[test]
    fn r2_1_physics_build_from_scene_scaling_probe() {
        use std::hint::black_box;
        use std::time::Instant;

        let counts: &[usize] = if cfg!(debug_assertions) {
            &[100, 500]
        } else {
            &[100, 1_000, 5_000, 10_000]
        };
        let iters: usize = if cfg!(debug_assertions) { 2 } else { 5 };

        println!(
            "\n=== R2.1 PhysicsWorld::build_from_scene Before/After (release={}, iters={iters}) ===",
            !cfg!(debug_assertions)
        );
        println!("| Entities | Pre-R2.1 linear (ms) | Post-R2.1 BTreeMap (ms) | Speedup |");
        println!("|---:|---:|---:|---:|");

        for &n in counts {
            // Reverse-ordered IDs so linear scan has realistic average/worst-case behavior.
            let mut entities = Vec::with_capacity(n);
            for i in (0..n).rev() {
                let id = format!("e_{i:05}");
                entities.push(EntityDoc::new(id.clone(), id).with_position([
                    (i % 100) as f32 * 0.5,
                    0.0,
                    (i / 100) as f32 * 0.5,
                ]));
            }
            let scene = SceneDocument {
                schema_version: 1,
                meta: SceneMeta {
                    name: format!("Scale_{n}"),
                    space: SceneSpace::ThreeD,
                    scene_kind: SceneKind::Gameplay,
                    tick_rate: Some(60),
                    bounds: None,
                    gravity: Some([0.0, -9.81, 0.0]),
                    environment: None,
                    strings: BTreeMap::new(),
                    input: None,
                    budgets: None,
                    multiplayer: None,
                },
                assets: BTreeMap::new(),
                entities,
                ui: None,
            };

            // Warmup once
            black_box(reference_build_from_scene_linear(&scene, [0.0, -9.81, 0.0]));
            black_box(PhysicsWorld::build_from_scene(&scene, [0.0, -9.81, 0.0]));

            let mut before_ms = Vec::with_capacity(iters);
            let mut after_ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let w = reference_build_from_scene_linear(&scene, [0.0, -9.81, 0.0]);
                black_box(&w);
                drop(w);
                before_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = Instant::now();
                let w = PhysicsWorld::build_from_scene(&scene, [0.0, -9.81, 0.0]);
                black_box(&w);
                drop(w);
                after_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            }
            before_ms.sort_by(f64::total_cmp);
            after_ms.sort_by(f64::total_cmp);
            let b_med = before_ms[before_ms.len() / 2];
            let a_med = after_ms[after_ms.len() / 2];
            let speedup = if a_med > 0.0 { b_med / a_med } else { 0.0 };
            println!("| {n} | {b_med:.3} | {a_med:.3} | {speedup:.2}x |");
            if !cfg!(debug_assertions) && n >= 1_000 {
                assert!(
                    a_med < b_med,
                    "expected R2.1 speedup at {n} entities: before={b_med:.3} ms, after={a_med:.3} ms"
                );
            }
        }
    }

    #[test]
    fn r2_4_local_physics_snapshot_parity_3d_2d_and_dimension_mismatch() {
        for space in [SceneSpace::ThreeD, SceneSpace::TwoD] {
            let mut scene = SceneDocument {
                schema_version: 1,
                meta: SceneMeta {
                    name: "LocalPhysParity".to_string(),
                    space,
                    scene_kind: SceneKind::Gameplay,
                    tick_rate: Some(60),
                    bounds: None,
                    gravity: Some([0.0, -9.81, 0.0]),
                    environment: None,
                    strings: BTreeMap::new(),
                    input: None,
                    budgets: None,
                    multiplayer: None,
                },
                assets: BTreeMap::new(),
                entities: vec![
                    EntityDoc::new("anchor", "Anchor")
                        .with_position([0.0, 4.0, 0.0])
                        .with_component(Component::RigidBody(RigidBodyComponent {
                            kind: RigidBodyKind::Static,
                            mass: None,
                            friction: Some(0.5),
                            restitution: Some(0.0),
                            ccd: false,
                            lock_axes: None,
                            gravity_scale: 1.0,
                        }))
                        .with_component(Component::Collider(ColliderComponent {
                            shape: ColliderShape::Box,
                            size: Some([1.0, 1.0, 1.0]),
                            radius: None,
                            height: None,
                            center: [0.0; 3],
                            is_trigger: false,
                            friction: Some(0.5),
                            restitution: Some(0.0),
                            collision_layer: 1,
                            collision_mask: u32::MAX,
                        })),
                    dyn_box("box_a", [1.5, 3.0, 0.0]).with_component(Component::Joint(
                        JointComponent {
                            kind: JointKind::Hinge,
                            target_entity: "anchor".to_string(),
                            local_anchor_a: [-1.5, 1.0, 0.0],
                            local_anchor_b: [0.0, 0.0, 0.0],
                            axis: Some([0.0, 0.0, 1.0]),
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
                        },
                    )),
                ],
                ui: None,
            };
            if space == SceneSpace::ThreeD {
                scene
                    .entities
                    .push(
                        EntityDoc::new("terrain", "Terrain").with_component(Component::Terrain(
                            TerrainComponent {
                                width: 9,
                                depth: 9,
                                size: [16.0, 16.0],
                                ..TerrainComponent::default()
                            },
                        )),
                    );
            }

            let mut w_json = PhysicsWorld::build_from_scene(&scene, [0.0, -9.81, 0.0]);
            let mut w_local = PhysicsWorld::build_from_scene(&scene, [0.0, -9.81, 0.0]);
            let mut reused_slot = w_local.capture_local_snapshot();

            for _ in 0..10 {
                w_json.step(1.0 / 60.0);
                w_local.step(1.0 / 60.0);
            }
            let json_10 = w_json.snapshot().expect("json snapshot");
            let local_10 = w_local.capture_local_snapshot();
            w_local.capture_local_snapshot_into(&mut reused_slot);

            for _ in 0..15 {
                w_json.step(1.0 / 60.0);
                w_local.step(1.0 / 60.0);
            }

            w_json.restore(&json_10).expect("json restore");
            w_local
                .restore_local_snapshot(&local_10)
                .expect("local restore");
            assert_eq!(w_json.authoritative_bytes(), w_local.authoritative_bytes());
            assert_eq!(w_json.read_all_poses(), w_local.read_all_poses());

            for _ in 0..20 {
                let e_j = w_json.step(1.0 / 60.0);
                let e_l = w_local.step(1.0 / 60.0);
                assert_eq!(e_j, e_l);
            }
            assert_eq!(w_json.authoritative_bytes(), w_local.authoritative_bytes());

            w_local
                .restore_local_snapshot(&reused_slot)
                .expect("reused slot restore");
            for _ in 0..20 {
                w_local.step(1.0 / 60.0);
            }
            assert_eq!(w_json.authoritative_bytes(), w_local.authoritative_bytes());
        }

        // Dimension mismatch must return PhysicsError::DimensionMismatch cleanly.
        let mut w3 = PhysicsWorld::new(SceneSpace::ThreeD, [0.0, -9.81, 0.0]);
        let w2 = PhysicsWorld::new(SceneSpace::TwoD, [0.0, 0.0, 0.0]);
        let snap2 = w2.capture_local_snapshot();
        let err = w3.restore_local_snapshot(&snap2);
        assert!(matches!(err, Err(PhysicsError::DimensionMismatch(_))));
    }
}
