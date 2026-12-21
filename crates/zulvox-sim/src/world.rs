use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use zulvox_contract::{
    Component, ControllerKind, ProjectManifest, SceneDocument, SceneSpace, TransformDoc,
    apply_scene_patch, scrub_quat, scrub_vec3,
};
use zulvox_critic::ValidationReport;
use zulvox_physics::{ContactEventKind, PhysicsSnapshot, PhysicsWorld, RaycastHit};

use crate::digest::{StateDigest, compute_digest};
use crate::replay::{DigestCheckpoint, ReplayFile, ReplayInputEvent};
use crate::rng::DeterministicRng;

const MAX_EVENT_HISTORY: usize = 512;

#[derive(Debug, Error)]
pub enum SimError {
    #[error("physics error: {0}")]
    Physics(#[from] zulvox_physics::PhysicsError),
    #[error("patch error: {0}")]
    Patch(#[from] zulvox_contract::PatchError),
    #[error("entity not found: {0}")]
    EntityNotFound(String),
    #[error("scene validation failed with {0} error(s)")]
    ValidationFailed(usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimClock {
    pub tick: u64,
    pub tick_rate: u32,
    pub fixed_dt: f64,
    pub sim_time: f64,
    pub time_scale: f32,
    pub paused: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EntityState {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub alive: bool,
    /// Previous tick transform for smooth unlocked-FPS render interpolation (M3+).
    pub prev_transform: TransformDoc,
    /// Current authoritative tick transform.
    pub transform: TransformDoc,
    pub linear_velocity: [f32; 3],
    pub grounded: bool,
    pub components: BTreeMap<String, Component>,
    /// Reserved JSON-serializable behaviour state slot (active in M2 QuickJS scripting).
    #[serde(default)]
    pub script_state: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimEvent {
    pub seq: u64,
    pub tick: u64,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default)]
    pub data: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputCommand {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputState {
    pub context: String,
    pub buttons_held: BTreeSet<String>,
    pub buttons_pressed: BTreeSet<String>,
    pub buttons_released: BTreeSet<String>,
    pub axes: BTreeMap<String, [f32; 2]>,
    /// Remaining held ticks for timed button holds (action -> ticks left).
    pub button_timers: BTreeMap<String, u64>,
    /// Remaining held ticks for timed axis holds (action -> ticks left).
    pub axis_timers: BTreeMap<String, u64>,
}

impl InputState {
    pub fn axis(&self, name: &str) -> [f32; 2] {
        self.axes.get(name).copied().unwrap_or([0.0, 0.0])
    }

    pub fn pressed(&self, name: &str) -> bool {
        self.buttons_pressed.contains(name)
    }

    pub fn held(&self, name: &str) -> bool {
        self.buttons_held.contains(name)
    }

    pub fn apply_command(&mut self, cmd: &InputCommand) {
        if let Some(axis) = cmd.axis {
            let clean = [
                if axis[0].is_finite() {
                    axis[0].clamp(-1.0, 1.0)
                } else {
                    0.0
                },
                if axis[1].is_finite() {
                    axis[1].clamp(-1.0, 1.0)
                } else {
                    0.0
                },
            ];
            self.axes.insert(cmd.action.clone(), clean);
            if let Some(frames) = cmd.frames {
                if frames == 0 {
                    self.axes.remove(&cmd.action);
                    self.axis_timers.remove(&cmd.action);
                } else {
                    self.axis_timers.insert(cmd.action.clone(), frames);
                }
            } else {
                self.axis_timers.remove(&cmd.action);
            }
        }
        if let Some(pressed) = cmd.pressed {
            if pressed {
                if !self.buttons_held.contains(&cmd.action) {
                    self.buttons_pressed.insert(cmd.action.clone());
                }
                self.buttons_held.insert(cmd.action.clone());
                if let Some(frames) = cmd.frames {
                    self.button_timers.insert(cmd.action.clone(), frames.max(1));
                } else {
                    self.button_timers.remove(&cmd.action);
                }
            } else {
                if self.buttons_held.remove(&cmd.action) {
                    self.buttons_released.insert(cmd.action.clone());
                }
                self.button_timers.remove(&cmd.action);
            }
        }
    }

    fn end_tick(&mut self) {
        self.buttons_pressed.clear();
        self.buttons_released.clear();

        let expired_btns: Vec<String> = self
            .button_timers
            .iter_mut()
            .filter_map(|(k, rem)| {
                *rem = rem.saturating_sub(1);
                if *rem == 0 { Some(k.clone()) } else { None }
            })
            .collect();
        for k in expired_btns {
            self.button_timers.remove(&k);
            if self.buttons_held.remove(&k) {
                self.buttons_released.insert(k);
            }
        }

        let expired_axes: Vec<String> = self
            .axis_timers
            .iter_mut()
            .filter_map(|(k, rem)| {
                *rem = rem.saturating_sub(1);
                if *rem == 0 { Some(k.clone()) } else { None }
            })
            .collect();
        for k in expired_axes {
            self.axis_timers.remove(&k);
            self.axes.remove(&k);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldSnapshot {
    pub seed: u64,
    pub clock: SimClock,
    pub entities: BTreeMap<String, EntityState>,
    pub input: InputState,
    pub goals_reached: BTreeSet<String>,
    pub fired_triggers: BTreeSet<String>,
    pub player_vertical_vel: BTreeMap<String, f32>,
    pub player_fell_out: BTreeSet<String>,
    pub next_event_seq: u64,
    pub events: Vec<SimEvent>,
    pub state_revision: u64,
    pub nonfinite_scrubbed: u64,
    pub physics: PhysicsSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldSummary {
    pub tick: u64,
    pub tick_rate: u32,
    pub sim_time: f64,
    pub paused: bool,
    pub time_scale: f32,
    pub seed: u64,
    pub space: SceneSpace,
    pub entity_count: usize,
    pub goals_reached: Vec<String>,
    pub stamp: String,
    pub nonfinite_scrubbed: u64,
}

pub struct World {
    pub scene: SceneDocument,
    pub clock: SimClock,
    pub seed: u64,
    pub rng: DeterministicRng,
    pub entities: BTreeMap<String, EntityState>,
    pub physics: PhysicsWorld,
    pub input: InputState,
    pub goals_reached: BTreeSet<String>,
    fired_triggers: BTreeSet<String>,
    player_vertical_vel: BTreeMap<String, f32>,
    player_fell_out: BTreeSet<String>,
    next_event_seq: u64,
    events: VecDeque<SimEvent>,
    pub state_revision: u64,
    pub nonfinite_scrubbed: u64,
    recording: bool,
    recorded_inputs: Vec<ReplayInputEvent>,
    recorded_checkpoints: Vec<DigestCheckpoint>,
}

impl World {
    pub fn from_scene(scene: SceneDocument, manifest: Option<&ProjectManifest>, seed: u64) -> Self {
        let tick_rate = scene.effective_tick_rate(manifest).clamp(1, 240);
        let gravity = scene.effective_gravity(manifest);
        let fixed_dt = 1.0 / (tick_rate as f64);

        let physics = PhysicsWorld::build_from_scene(&scene, gravity);
        let mut entities = BTreeMap::new();
        for ent in &scene.entities {
            entities.insert(
                ent.id.clone(),
                EntityState {
                    id: ent.id.clone(),
                    name: ent.name.clone(),
                    parent: ent.parent.clone(),
                    tags: ent.tags.clone(),
                    alive: true,
                    prev_transform: ent.transform,
                    transform: ent.transform,
                    linear_velocity: [0.0, 0.0, 0.0],
                    grounded: false,
                    components: ent.components.0.clone(),
                    script_state: BTreeMap::new(),
                },
            );
        }

        let default_context = scene
            .meta
            .input
            .as_ref()
            .or_else(|| manifest.map(|m| &m.input))
            .map(|i| i.default_context.clone())
            .unwrap_or_else(|| "gameplay".to_string());

        let mut input = InputState {
            context: default_context,
            ..InputState::default()
        };
        let _ = &mut input;

        Self {
            scene,
            clock: SimClock {
                tick: 0,
                tick_rate,
                fixed_dt,
                sim_time: 0.0,
                time_scale: 1.0,
                paused: false,
            },
            seed,
            rng: DeterministicRng::new(seed),
            entities,
            physics,
            input,
            goals_reached: BTreeSet::new(),
            fired_triggers: BTreeSet::new(),
            player_vertical_vel: BTreeMap::new(),
            player_fell_out: BTreeSet::new(),
            next_event_seq: 1,
            events: VecDeque::with_capacity(MAX_EVENT_HISTORY),
            state_revision: 0,
            nonfinite_scrubbed: 0,
            recording: false,
            recorded_inputs: Vec::new(),
            recorded_checkpoints: Vec::new(),
        }
    }

    pub fn enable_recording(&mut self, on: bool) {
        self.recording = on;
        if on && self.recorded_checkpoints.is_empty() {
            self.recorded_checkpoints.push(DigestCheckpoint {
                tick: self.clock.tick,
                digest: self.digest(),
            });
        }
    }

    pub fn export_replay(&self, scene_name: impl Into<String>) -> ReplayFile {
        ReplayFile {
            format: "zulvox-replay".to_string(),
            version: 1,
            scene_name: scene_name.into(),
            seed: self.seed,
            tick_rate: self.clock.tick_rate,
            total_ticks: self.clock.tick,
            inputs: self.recorded_inputs.clone(),
            checkpoints: self.recorded_checkpoints.clone(),
        }
    }

    pub fn stamp(&self) -> String {
        format!(
            "{}.{}.{}",
            self.state_revision,
            self.clock.tick,
            self.next_event_seq.saturating_sub(1)
        )
    }

    pub fn summary(&self) -> WorldSummary {
        WorldSummary {
            tick: self.clock.tick,
            tick_rate: self.clock.tick_rate,
            sim_time: self.clock.sim_time,
            paused: self.clock.paused,
            time_scale: self.clock.time_scale,
            seed: self.seed,
            space: self.scene.meta.space,
            entity_count: self.entities.len(),
            goals_reached: self.goals_reached.iter().cloned().collect(),
            stamp: self.stamp(),
            nonfinite_scrubbed: self.nonfinite_scrubbed,
        }
    }

    pub fn apply_input(&mut self, cmd: InputCommand) {
        if self.recording {
            self.recorded_inputs.push(ReplayInputEvent {
                tick: self.clock.tick + 1,
                command: cmd.clone(),
            });
        }
        self.input.apply_command(&cmd);
        self.state_revision += 1;
    }

    pub fn emit_event(
        &mut self,
        name: impl Into<String>,
        source: Option<String>,
        target: Option<String>,
        data: serde_json::Value,
    ) {
        let ev = SimEvent {
            seq: self.next_event_seq,
            tick: self.clock.tick,
            name: name.into(),
            source,
            target,
            data,
        };
        self.next_event_seq += 1;
        if self.events.len() >= MAX_EVENT_HISTORY {
            self.events.pop_front();
        }
        self.events.push_back(ev);
    }

    pub fn events_since(&self, after_seq: u64, name: Option<&str>, limit: usize) -> Vec<SimEvent> {
        self.events
            .iter()
            .filter(|e| e.seq > after_seq && name.is_none_or(|n| e.name == n))
            .take(limit)
            .cloned()
            .collect()
    }

    pub fn latest_event_seq(&self) -> u64 {
        self.next_event_seq.saturating_sub(1)
    }

    pub fn teleport(
        &mut self,
        id: &str,
        position: [f32; 3],
        rotation: Option<[f32; 4]>,
    ) -> Result<(), SimError> {
        let ent = self
            .entities
            .get_mut(id)
            .ok_or_else(|| SimError::EntityNotFound(id.to_string()))?;
        let (clean_pos, c1) = scrub_vec3(position);
        let (clean_rot, c2) = scrub_quat(rotation.unwrap_or(ent.transform.rotation));
        self.nonfinite_scrubbed += c1 + c2;
        ent.prev_transform = ent.transform;
        ent.transform.position = clean_pos;
        ent.transform.rotation = clean_rot;
        ent.linear_velocity = [0.0, 0.0, 0.0];
        self.player_vertical_vel.insert(id.to_string(), 0.0);
        self.physics.set_pose(id, clean_pos, clean_rot);
        self.state_revision += 1;
        Ok(())
    }

    pub fn raycast(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude: Option<&str>,
    ) -> Option<RaycastHit> {
        self.physics.raycast(from, dir, max_dist, exclude)
    }

    /// Advances the simulation by exactly one deterministic fixed tick.
    pub fn step_tick(&mut self) {
        // 1. Preserve previous transforms for unlocked-FPS render interpolation (M3+).
        for ent in self.entities.values_mut() {
            ent.prev_transform = ent.transform;
        }

        // 2. Advance fixed tick clock.
        self.clock.tick += 1;
        self.clock.sim_time = (self.clock.tick as f64) * self.clock.fixed_dt;
        let dt = self.clock.fixed_dt as f32;

        // 3. Drive built-in character controllers from InputState (works before M2 scripting).
        let controller_ids: Vec<(String, zulvox_contract::ControllerComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                match e.components.get("controller") {
                    Some(Component::Controller(c)) => Some((id.clone(), c.clone())),
                    _ => None,
                }
            })
            .collect();

        let default_gravity = self.scene.effective_gravity(None)[1].abs();
        let move_axis = self.input.axis("move");
        let jump_pressed = self.input.pressed("jump") || self.input.held("jump");

        for (cid, ctrl) in controller_ids {
            let mut vy = *self.player_vertical_vel.get(&cid).unwrap_or(&0.0);
            let grounded_before = self.entities.get(&cid).is_some_and(|e| e.grounded);
            let grav = ctrl.gravity.unwrap_or(default_gravity);
            let max_fall = ctrl.max_fall_speed.unwrap_or(40.0);
            let step_h = ctrl.step_height.unwrap_or(0.3);
            let slope_deg = ctrl.slope_limit_deg.unwrap_or(45.0);

            let desired_delta = match ctrl.kind {
                ControllerKind::Character3d => {
                    if grounded_before && jump_pressed && ctrl.jump > 0.0 {
                        vy = ctrl.jump;
                    } else if grounded_before && vy < 0.0 {
                        vy = -0.5;
                    } else {
                        vy = (vy - grav * dt).max(-max_fall);
                    }
                    // +Y axis input moves forward along -Z in right-handed 3D.
                    let dx = move_axis[0] * ctrl.speed * dt;
                    let dz = -move_axis[1] * ctrl.speed * dt;
                    [dx, vy * dt, dz]
                }
                ControllerKind::Character2d => {
                    if grounded_before && jump_pressed && ctrl.jump > 0.0 {
                        vy = ctrl.jump;
                    } else if grounded_before && vy < 0.0 {
                        vy = -0.5;
                    } else {
                        vy = (vy - grav * dt).max(-max_fall);
                    }
                    let dx = move_axis[0] * ctrl.speed * dt;
                    [dx, vy * dt, 0.0]
                }
                ControllerKind::Topdown2d => {
                    vy = 0.0;
                    [
                        move_axis[0] * ctrl.speed * dt,
                        move_axis[1] * ctrl.speed * dt,
                        0.0,
                    ]
                }
            };

            if let Some(res) =
                self.physics
                    .move_character(&cid, desired_delta, dt, step_h, slope_deg)
            {
                let (clean_pos, c1) = scrub_vec3(res.position);
                let (clean_vel, c2) = scrub_vec3(res.velocity);
                self.nonfinite_scrubbed += c1 + c2;
                if let Some(ent) = self.entities.get_mut(&cid) {
                    ent.transform.position = clean_pos;
                    ent.linear_velocity = clean_vel;
                    ent.grounded = res.grounded;
                }
                if res.grounded && vy < 0.0 {
                    vy = 0.0;
                }
                self.player_vertical_vel.insert(cid, vy);
            }
        }

        // 4. Step physics pipeline and collect sorted contact/sensor events.
        let physics_events = self.physics.step(dt);

        // 5. Sync body poses back to EntityState (preserving controller-computed velocity).
        for (id, pose) in self.physics.read_all_poses() {
            if let Some(ent) = self.entities.get_mut(&id) {
                let (clean_pos, c1) = scrub_vec3(pose.position);
                let (clean_rot, c2) = scrub_quat(pose.rotation);
                self.nonfinite_scrubbed += c1 + c2;
                ent.transform.position = clean_pos;
                ent.transform.rotation = clean_rot;
                if !ent.components.contains_key("controller") {
                    let (clean_vel, c3) = scrub_vec3(pose.linear_velocity);
                    self.nonfinite_scrubbed += c3;
                    ent.linear_velocity = clean_vel;
                }
                ent.grounded = pose.grounded;
            }
        }

        // 6. Emit contact, trigger, and goal events deterministically.
        for pe in physics_events {
            let ev_name = match pe.kind {
                ContactEventKind::Start if pe.is_sensor => "trigger-enter",
                ContactEventKind::End if pe.is_sensor => "trigger-exit",
                ContactEventKind::Start => "contact-start",
                ContactEventKind::End => "contact-end",
            };
            self.emit_event(
                ev_name,
                Some(pe.entity_a.clone()),
                Some(pe.entity_b.clone()),
                serde_json::json!({ "isSensor": pe.is_sensor }),
            );

            if pe.kind == ContactEventKind::Start {
                self.check_trigger_and_goal(&pe.entity_a, &pe.entity_b);
                self.check_trigger_and_goal(&pe.entity_b, &pe.entity_a);
            }
        }

        // Also check active sensor overlaps so kinematic controllers entering goals always fire.
        let active = self.physics.active_contacts();
        for ac in active {
            if ac.is_sensor {
                self.check_trigger_and_goal(&ac.entity_a, &ac.entity_b);
                self.check_trigger_and_goal(&ac.entity_b, &ac.entity_a);
            }
        }

        // 7. Out-of-bounds fell-out check for player entities.
        if let Some(bounds) = self.scene.meta.bounds {
            let fell_ids: Vec<String> = self
                .entities
                .iter()
                .filter(|(id, e)| {
                    !self.player_fell_out.contains(*id)
                        && e.components.contains_key("controller")
                        && e.transform.position[1] < bounds.min[1]
                })
                .map(|(id, _)| id.clone())
                .collect();
            for fid in fell_ids {
                self.player_fell_out.insert(fid.clone());
                self.emit_event(
                    "fell-out",
                    Some(fid),
                    None,
                    serde_json::json!({ "minY": bounds.min[1] }),
                );
            }
        }

        // 8. Clear per-tick input edge flags and tick timed holds.
        self.input.end_tick();
        self.state_revision += 1;

        // 9. Record per-second checkpoint digest when recording a replay.
        if self.recording && self.clock.tick.is_multiple_of(self.clock.tick_rate as u64) {
            self.recorded_checkpoints.push(DigestCheckpoint {
                tick: self.clock.tick,
                digest: self.digest(),
            });
        }
    }

    fn check_trigger_and_goal(&mut self, trigger_entity_id: &str, other_id: &str) {
        let Some(ent) = self.entities.get(trigger_entity_id) else {
            return;
        };
        let trig = match ent.components.get("trigger") {
            Some(Component::Trigger(t)) => Some(t.clone()),
            _ => None,
        };
        let goal = match ent.components.get("goal") {
            Some(Component::Goal(g)) => Some(g.clone()),
            _ => None,
        };
        let other_is_player = self.entities.get(other_id).is_some_and(|e| {
            e.components.contains_key("controller") || e.tags.iter().any(|t| t == "player")
        });

        if let Some(t) = trig {
            let key = format!("{trigger_entity_id}:{}", t.event);
            let should_fire = !t.once || !self.fired_triggers.contains(&key);
            if should_fire && (other_is_player || goal.is_none()) {
                self.fired_triggers.insert(key);
                self.emit_event(
                    t.event.clone(),
                    Some(trigger_entity_id.to_string()),
                    Some(other_id.to_string()),
                    serde_json::json!({}),
                );
            }
        }

        if let Some(g) = goal
            && other_is_player
            && self.goals_reached.insert(g.id.clone())
        {
            self.emit_event(
                "goal-reached",
                Some(trigger_entity_id.to_string()),
                Some(other_id.to_string()),
                serde_json::json!({ "goalId": g.id }),
            );
        }
    }

    pub fn step_n(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.step_tick();
        }
    }

    pub fn digest(&self) -> StateDigest {
        compute_digest(
            self.seed,
            self.clock.tick,
            &self.entities,
            &self.goals_reached,
        )
    }

    pub fn snapshot(&self) -> Result<WorldSnapshot, SimError> {
        let physics = self.physics.snapshot()?;
        Ok(WorldSnapshot {
            seed: self.seed,
            clock: self.clock.clone(),
            entities: self.entities.clone(),
            input: self.input.clone(),
            goals_reached: self.goals_reached.clone(),
            fired_triggers: self.fired_triggers.clone(),
            player_vertical_vel: self.player_vertical_vel.clone(),
            player_fell_out: self.player_fell_out.clone(),
            next_event_seq: self.next_event_seq,
            events: self.events.iter().cloned().collect(),
            state_revision: self.state_revision,
            nonfinite_scrubbed: self.nonfinite_scrubbed,
            physics,
        })
    }

    pub fn restore(&mut self, snap: &WorldSnapshot) -> Result<(), SimError> {
        self.physics.restore(&snap.physics)?;
        self.seed = snap.seed;
        self.rng = DeterministicRng::new(snap.seed);
        self.clock = snap.clock.clone();
        self.entities = snap.entities.clone();
        self.input = snap.input.clone();
        self.goals_reached = snap.goals_reached.clone();
        self.fired_triggers = snap.fired_triggers.clone();
        self.player_vertical_vel = snap.player_vertical_vel.clone();
        self.player_fell_out = snap.player_fell_out.clone();
        self.next_event_seq = snap.next_event_seq;
        self.events = snap.events.iter().cloned().collect();
        self.state_revision = snap.state_revision;
        self.nonfinite_scrubbed = snap.nonfinite_scrubbed;
        Ok(())
    }

    /// Applies an RFC 6902 patch atomically to the live scene and rebuilds affected physics bodies.
    pub fn apply_live_patch(
        &mut self,
        patch_ops: &serde_json::Value,
    ) -> Result<(serde_json::Value, ValidationReport), SimError> {
        let outcome = apply_scene_patch(&self.scene, patch_ops)?;
        let report = zulvox_critic::validate_scene(&outcome.scene, None, None);
        if !report.ok {
            return Err(SimError::ValidationFailed(report.errors));
        }

        // Sync entities & physics cleanly.
        let mut next_entities = BTreeMap::new();
        for ent in &outcome.scene.entities {
            let prev_t = self
                .entities
                .get(&ent.id)
                .map(|old| old.transform)
                .unwrap_or(ent.transform);
            let script_state = self
                .entities
                .get(&ent.id)
                .map(|old| old.script_state.clone())
                .unwrap_or_default();
            next_entities.insert(
                ent.id.clone(),
                EntityState {
                    id: ent.id.clone(),
                    name: ent.name.clone(),
                    parent: ent.parent.clone(),
                    tags: ent.tags.clone(),
                    alive: true,
                    prev_transform: prev_t,
                    transform: ent.transform,
                    linear_velocity: [0.0, 0.0, 0.0],
                    grounded: false,
                    components: ent.components.0.clone(),
                    script_state,
                },
            );
        }

        let gravity = outcome.scene.effective_gravity(None);
        self.physics = PhysicsWorld::build_from_scene(&outcome.scene, gravity);
        self.entities = next_entities;
        self.scene = outcome.scene;
        self.state_revision += 1;

        Ok((outcome.inverse_patch, report))
    }
}
