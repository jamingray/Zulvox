use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use zulvox_contract::{
    Component, ControllerKind, EntityDoc, ProjectManifest, SceneDocument, SceneSpace, TransformDoc,
    apply_scene_patch, scrub_quat, scrub_vec3,
};
use zulvox_critic::ValidationReport;
use zulvox_physics::{ContactEventKind, PhysicsSnapshot, PhysicsWorld, RaycastHit};

use crate::digest::{StateDigest, compute_digest};
use crate::replay::{DigestCheckpoint, ReplayFile, ReplayInputEvent};
use crate::rng::DeterministicRng;
use crate::script_api::{
    ScriptEngine, ScriptLogEntry, ScriptReloadResult, ScriptRuntimeError, ScriptStats,
};

const MAX_EVENT_HISTORY: usize = 512;
const MAX_SCRIPT_LOGS: usize = 512;
const MAX_SCRIPT_ERRORS: usize = 256;

fn default_true() -> bool {
    true
}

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
    #[error("script error: {0}")]
    Script(String),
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
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default = "default_true")]
    pub collider_enabled: bool,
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
    pub targeted: bool,
    #[serde(default)]
    pub data: serde_json::Value,
}

/// Non-digested side-channel audio cue emitted by scripts, triggers, or engine events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioCue {
    pub seq: u64,
    pub tick: u64,
    pub asset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<[f32; 3]>,
    pub volume: f32,
    pub spatial: bool,
    pub looped: bool,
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
    #[serde(default)]
    pub active_sensor_pairs: BTreeSet<(String, String)>,
    #[serde(default)]
    pub script_initialized: BTreeSet<String>,
    #[serde(default)]
    pub script_disabled_modules: BTreeSet<String>,
    #[serde(default)]
    pub script_rng_draws: BTreeMap<String, u64>,
    #[serde(default)]
    pub next_spawn_seq: u64,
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
    pub active_sensor_pairs: BTreeSet<(String, String)>,
    pub script_initialized: BTreeSet<String>,
    pub script_disabled_modules: BTreeSet<String>,
    pub script_rng_draws: BTreeMap<String, u64>,
    pub next_spawn_seq: u64,
    pub script_logs: VecDeque<ScriptLogEntry>,
    pub script_errors: VecDeque<ScriptRuntimeError>,
    /// Pending audio cues awaiting mixer consumption (intentionally excluded from `StateDigest`).
    pub pending_audio_cues: Vec<AudioCue>,
    next_audio_seq: u64,
    script_engine: Option<Box<dyn ScriptEngine>>,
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
                    visible: true,
                    collider_enabled: true,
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
            active_sensor_pairs: BTreeSet::new(),
            script_initialized: BTreeSet::new(),
            script_disabled_modules: BTreeSet::new(),
            script_rng_draws: BTreeMap::new(),
            next_spawn_seq: 1,
            script_logs: VecDeque::with_capacity(MAX_SCRIPT_LOGS),
            script_errors: VecDeque::with_capacity(MAX_SCRIPT_ERRORS),
            pending_audio_cues: Vec::new(),
            next_audio_seq: 1,
            script_engine: None,
            recording: false,
            recorded_inputs: Vec::new(),
            recorded_checkpoints: Vec::new(),
        }
    }

    /// Attaches a deterministic scripting backend and initializes all scripted entities in the scene.
    pub fn attach_script_engine(
        &mut self,
        mut engine: Box<dyn ScriptEngine>,
    ) -> Result<(), String> {
        engine.init_world(self)?;
        self.script_engine = Some(engine);
        Ok(())
    }

    /// Hot-reloads a script module while preserving `script_state` on every entity.
    pub fn reload_script_module(
        &mut self,
        module_path: &str,
        new_source: Option<&str>,
    ) -> Result<ScriptReloadResult, SimError> {
        let Some(mut engine) = self.script_engine.take() else {
            return Err(SimError::Script(
                "no script engine attached to this world".to_string(),
            ));
        };
        let res = engine.reload_module(self, module_path, new_source);
        self.script_engine = Some(engine);
        Ok(res)
    }

    pub fn script_stats(&self) -> Option<ScriptStats> {
        let mut s = self.script_engine.as_ref()?.stats();
        s.disabled_modules = self.script_disabled_modules.iter().cloned().collect();
        s.active_instances = self
            .entities
            .values()
            .filter(|e| e.alive && e.components.contains_key("script"))
            .count();
        Some(s)
    }

    pub fn push_script_log(&mut self, entry: ScriptLogEntry) {
        if self.script_logs.len() >= MAX_SCRIPT_LOGS {
            self.script_logs.pop_front();
        }
        self.script_logs.push_back(entry);
    }

    pub fn push_script_error(&mut self, err: ScriptRuntimeError) {
        if self.script_errors.len() >= MAX_SCRIPT_ERRORS {
            self.script_errors.pop_front();
        }
        self.script_errors.push_back(err);
    }

    pub fn next_script_random(&mut self, stream_id: &str) -> f64 {
        let draw_idx = self
            .script_rng_draws
            .entry(stream_id.to_string())
            .or_insert(0);
        let idx = *draw_idx;
        *draw_idx += 1;
        self.rng.next_f64(stream_id, self.clock.tick, idx)
    }

    pub fn set_entity_position(&mut self, id: &str, position: [f32; 3]) -> Result<(), SimError> {
        let (clean_pos, scrubbed) = scrub_vec3(position);
        self.nonfinite_scrubbed += scrubbed;
        let rot = {
            let ent = self
                .entities
                .get_mut(id)
                .ok_or_else(|| SimError::EntityNotFound(id.to_string()))?;
            ent.transform.position = clean_pos;
            ent.transform.rotation
        };
        self.physics.set_pose(id, clean_pos, rot);
        self.state_revision += 1;
        Ok(())
    }

    pub fn set_entity_rotation(&mut self, id: &str, rotation: [f32; 4]) -> Result<(), SimError> {
        let (clean_rot, scrubbed) = scrub_quat(rotation);
        self.nonfinite_scrubbed += scrubbed;
        let pos = {
            let ent = self
                .entities
                .get_mut(id)
                .ok_or_else(|| SimError::EntityNotFound(id.to_string()))?;
            ent.transform.rotation = clean_rot;
            ent.transform.position
        };
        self.physics.set_pose(id, pos, clean_rot);
        self.state_revision += 1;
        Ok(())
    }

    pub fn set_entity_scale(&mut self, id: &str, scale: [f32; 3]) -> Result<(), SimError> {
        let (clean_scale, scrubbed) = scrub_vec3(scale);
        self.nonfinite_scrubbed += scrubbed;
        let ent = self
            .entities
            .get_mut(id)
            .ok_or_else(|| SimError::EntityNotFound(id.to_string()))?;
        ent.transform.scale = clean_scale;
        self.state_revision += 1;
        Ok(())
    }

    pub fn set_entity_visible(&mut self, id: &str, visible: bool) -> Result<(), SimError> {
        let ent = self
            .entities
            .get_mut(id)
            .ok_or_else(|| SimError::EntityNotFound(id.to_string()))?;
        ent.visible = visible;
        self.state_revision += 1;
        Ok(())
    }

    pub fn set_collider_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let ok = self.physics.set_collider_enabled(id, enabled);
        if let Some(ent) = self.entities.get_mut(id) {
            ent.collider_enabled = enabled;
            self.state_revision += 1;
            return ok || ent.components.contains_key("collider");
        }
        false
    }

    pub fn set_sensor(&mut self, id: &str, is_sensor: bool) -> bool {
        let ok = self.physics.set_sensor(id, is_sensor);
        if ok
            && let Some(ent) = self.entities.get_mut(id)
            && let Some(Component::Collider(c)) = ent.components.get_mut("collider")
        {
            c.is_trigger = is_sensor;
            self.state_revision += 1;
        }
        ok
    }

    pub fn set_linear_velocity(&mut self, id: &str, vel: [f32; 3]) -> bool {
        let (clean_vel, scrubbed) = scrub_vec3(vel);
        self.nonfinite_scrubbed += scrubbed;
        let ok = self.physics.set_linear_velocity(id, clean_vel);
        if ok && let Some(ent) = self.entities.get_mut(id) {
            ent.linear_velocity = clean_vel;
            self.state_revision += 1;
        }
        ok
    }

    pub fn apply_impulse(&mut self, id: &str, impulse: [f32; 3]) -> bool {
        let (clean_imp, scrubbed) = scrub_vec3(impulse);
        self.nonfinite_scrubbed += scrubbed;
        let ok = self.physics.apply_impulse(id, clean_imp);
        if ok {
            self.state_revision += 1;
        }
        ok
    }

    pub fn overlaps(&self, id: &str) -> Vec<String> {
        self.physics.overlaps(id)
    }

    pub fn reach_goal(
        &mut self,
        goal_id: &str,
        source: Option<String>,
        target: Option<String>,
    ) -> bool {
        if self.goals_reached.insert(goal_id.to_string()) {
            self.emit_event(
                "goal-reached",
                source,
                target,
                serde_json::json!({ "goalId": goal_id }),
            );
            self.state_revision += 1;
            true
        } else {
            false
        }
    }

    pub fn spawn_entity(&mut self, mut doc: EntityDoc) -> Result<String, SimError> {
        if doc.id.trim().is_empty() || self.entities.contains_key(&doc.id) {
            let seq = self.next_spawn_seq;
            self.next_spawn_seq += 1;
            doc.id = format!("spawn_{seq}");
        }
        let (clean_pos, c1) = scrub_vec3(doc.transform.position);
        let (clean_rot, c2) = scrub_quat(doc.transform.rotation);
        let (clean_scale, c3) = scrub_vec3(doc.transform.scale);
        self.nonfinite_scrubbed += c1 + c2 + c3;
        doc.transform = TransformDoc {
            position: clean_pos,
            rotation: clean_rot,
            scale: clean_scale,
        };

        let rb = doc.components.get("rigidbody").and_then(|c| match c {
            Component::RigidBody(r) => Some(r),
            _ => None,
        });
        let col = doc.components.get("collider").and_then(|c| match c {
            Component::Collider(c) => Some(c),
            _ => None,
        });
        let ctrl = doc.components.get("controller").and_then(|c| match c {
            Component::Controller(c) => Some(c),
            _ => None,
        });
        self.physics
            .upsert_entity(&doc.id, &doc.transform, rb, col, ctrl);

        let id = doc.id.clone();
        self.entities.insert(
            id.clone(),
            EntityState {
                id: id.clone(),
                name: doc.name,
                parent: doc.parent,
                tags: doc.tags,
                alive: true,
                visible: true,
                collider_enabled: true,
                prev_transform: doc.transform,
                transform: doc.transform,
                linear_velocity: [0.0, 0.0, 0.0],
                grounded: false,
                components: doc.components.0,
                script_state: BTreeMap::new(),
            },
        );
        self.state_revision += 1;
        Ok(id)
    }

    pub fn despawn_entity(&mut self, id: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if !ent.alive {
            return false;
        }
        ent.alive = false;
        ent.visible = false;
        ent.collider_enabled = false;
        self.physics.remove_entity(id);
        self.script_initialized.remove(id);
        self.active_sensor_pairs.retain(|(a, b)| a != id && b != id);
        if let Some(mut engine) = self.script_engine.take() {
            engine.on_entity_despawned(self, id);
            self.script_engine = Some(engine);
        }
        self.state_revision += 1;
        true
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
        self.push_event(name, source, target, false, data);
    }

    pub fn emit_targeted_event(
        &mut self,
        name: impl Into<String>,
        source: Option<String>,
        target: String,
        data: serde_json::Value,
    ) {
        self.push_event(name, source, Some(target), true, data);
    }

    pub fn play_sound(
        &mut self,
        asset: impl Into<String>,
        position: Option<[f32; 3]>,
        volume: f32,
        spatial: bool,
        looped: bool,
    ) -> u64 {
        let seq = self.next_audio_seq;
        self.next_audio_seq += 1;
        let clean_pos = position.map(|p| scrub_vec3(p).0);
        let clean_vol = if volume.is_finite() {
            volume.max(0.0)
        } else {
            0.0
        };
        self.pending_audio_cues.push(AudioCue {
            seq,
            tick: self.clock.tick,
            asset: asset.into(),
            position: clean_pos,
            volume: clean_vol,
            spatial,
            looped,
        });
        seq
    }

    pub fn drain_audio_cues(&mut self) -> Vec<AudioCue> {
        std::mem::take(&mut self.pending_audio_cues)
    }

    pub fn ui_bindings(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        out.insert("tick".to_string(), self.clock.tick.to_string());
        out.insert("tickRate".to_string(), self.clock.tick_rate.to_string());
        out.insert(
            "goalsReached".to_string(),
            self.goals_reached.len().to_string(),
        );
        let goals_total = self
            .entities
            .values()
            .filter(|e| e.components.contains_key("goal"))
            .count();
        out.insert("goalsTotal".to_string(), goals_total.to_string());
        out.insert("paused".to_string(), self.clock.paused.to_string());
        out.insert(
            "space".to_string(),
            self.scene.meta.space.as_str().to_string(),
        );
        for (id, ent) in &self.entities {
            for (key, val) in &ent.script_state {
                let rendered = match val {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                out.insert(format!("state.{id}.{key}"), rendered);
            }
        }
        out
    }

    fn push_event(
        &mut self,
        name: impl Into<String>,
        source: Option<String>,
        target: Option<String>,
        targeted: bool,
        data: serde_json::Value,
    ) {
        let name = name.into();
        if name == "audio-play"
            && let Some(asset) = data
                .get("asset")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        {
            let position = data
                .get("position")
                .and_then(|v| v.as_array())
                .and_then(|arr| {
                    if arr.len() == 3 {
                        Some([
                            arr[0].as_f64()? as f32,
                            arr[1].as_f64()? as f32,
                            arr[2].as_f64()? as f32,
                        ])
                    } else {
                        None
                    }
                });
            let volume = data
                .get("volume")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(1.0);
            let spatial = data
                .get("spatial")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let looped = data.get("loop").and_then(|v| v.as_bool()).unwrap_or(false);
            self.play_sound(asset, position, volume, spatial, looped);
        }
        let ev = SimEvent {
            seq: self.next_event_seq,
            tick: self.clock.tick,
            name,
            source,
            target,
            targeted,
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
        self.script_rng_draws.clear();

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
        let events_before = self.latest_event_seq();
        let mut entered_sensors_this_tick: BTreeSet<(String, String)> = BTreeSet::new();
        let mut exited_sensors_this_tick: BTreeSet<(String, String)> = BTreeSet::new();
        for pe in physics_events {
            let pair = if pe.entity_a <= pe.entity_b {
                (pe.entity_a.clone(), pe.entity_b.clone())
            } else {
                (pe.entity_b.clone(), pe.entity_a.clone())
            };
            let ev_name = match pe.kind {
                ContactEventKind::Start if pe.is_sensor => {
                    entered_sensors_this_tick.insert(pair);
                    "trigger-enter"
                }
                ContactEventKind::End if pe.is_sensor => {
                    exited_sensors_this_tick.insert(pair);
                    "trigger-exit"
                }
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

        // Diff active sensor pairs so kinematic controllers entering/exiting sensors always emit transitions.
        let active = self.physics.active_contacts();
        let mut current_sensors: BTreeSet<(String, String)> = BTreeSet::new();
        for ac in active {
            if ac.is_sensor {
                let pair = if ac.entity_a <= ac.entity_b {
                    (ac.entity_a.clone(), ac.entity_b.clone())
                } else {
                    (ac.entity_b.clone(), ac.entity_a.clone())
                };
                current_sensors.insert(pair);
                self.check_trigger_and_goal(&ac.entity_a, &ac.entity_b);
                self.check_trigger_and_goal(&ac.entity_b, &ac.entity_a);
            }
        }
        let newly_entered: Vec<(String, String)> = current_sensors
            .difference(&self.active_sensor_pairs)
            .cloned()
            .collect();
        for pair in newly_entered {
            if !entered_sensors_this_tick.contains(&pair) {
                self.emit_event(
                    "trigger-enter",
                    Some(pair.0.clone()),
                    Some(pair.1.clone()),
                    serde_json::json!({ "isSensor": true }),
                );
            }
        }
        let newly_exited: Vec<(String, String)> = self
            .active_sensor_pairs
            .difference(&current_sensors)
            .cloned()
            .collect();
        for pair in newly_exited {
            if !exited_sensors_this_tick.contains(&pair) {
                self.emit_event(
                    "trigger-exit",
                    Some(pair.0.clone()),
                    Some(pair.1.clone()),
                    serde_json::json!({ "isSensor": true }),
                );
            }
        }
        self.active_sensor_pairs = current_sensors;

        // 7. Out-of-bounds fell-out check for player entities.
        if let Some(bounds) = self.scene.meta.bounds {
            let fell_ids: Vec<String> = self
                .entities
                .iter()
                .filter(|(id, e)| {
                    e.alive
                        && !self.player_fell_out.contains(*id)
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

        // 7b. Run deterministic gameplay scripts (M2 QuickJS engine) via take-and-restore.
        let tick_events = self.events_since(events_before, None, MAX_EVENT_HISTORY);
        if let Some(mut engine) = self.script_engine.take() {
            engine.step_scripts(self, dt, &tick_events);
            self.script_engine = Some(engine);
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
            active_sensor_pairs: self.active_sensor_pairs.clone(),
            script_initialized: self.script_initialized.clone(),
            script_disabled_modules: self.script_disabled_modules.clone(),
            script_rng_draws: self.script_rng_draws.clone(),
            next_spawn_seq: self.next_spawn_seq,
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
        self.active_sensor_pairs = snap.active_sensor_pairs.clone();
        self.script_initialized = snap.script_initialized.clone();
        self.script_disabled_modules = snap.script_disabled_modules.clone();
        self.script_rng_draws = snap.script_rng_draws.clone();
        self.next_spawn_seq = snap.next_spawn_seq;
        if let Some(mut engine) = self.script_engine.take() {
            let res = engine.on_world_restored(self);
            self.script_engine = Some(engine);
            res.map_err(SimError::Script)?;
        }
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
            let prev_vis = self
                .entities
                .get(&ent.id)
                .map(|old| old.visible)
                .unwrap_or(true);
            let prev_col = self
                .entities
                .get(&ent.id)
                .map(|old| old.collider_enabled)
                .unwrap_or(true);
            next_entities.insert(
                ent.id.clone(),
                EntityState {
                    id: ent.id.clone(),
                    name: ent.name.clone(),
                    parent: ent.parent.clone(),
                    tags: ent.tags.clone(),
                    alive: true,
                    visible: prev_vis,
                    collider_enabled: prev_col,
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
