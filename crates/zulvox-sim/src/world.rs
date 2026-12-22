use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use zulvox_contract::{
    Bounds3, ColliderShape, Component, ControllerKind, EntityDoc, GraphicsCapabilities,
    GraphicsQualityPreset, GraphicsSettings, LowLatencyMode, NavAgentMode, PresentMode,
    ProjectManifest, RayTracingMode, RigidBodyKind, SceneDocument, SceneSpace, ShadowQuality,
    TransformDoc, UpscalerMode, UpscalerQuality, apply_scene_patch, canonical_zero_f32, scrub_quat,
    scrub_vec3,
};
use zulvox_critic::ValidationReport;
use zulvox_nav::{
    NavAgentState, NavGrid, NavObstacle, NavPathResult, compute_agent_steering, find_path,
};
use zulvox_physics::{ContactEventKind, PhysicsSnapshot, PhysicsWorld, RaycastHit};
use zulvox_profiler::{
    DEFAULT_RING_CAPACITY, FlightRecorder, ProfileSummary, ProfileWhyReport, TickSample,
};
use zulvox_terrain::HeightfieldGrid;
use zulvox_vfx::{VfxSummary, VfxSystem};

use crate::digest::{StateDigest, compute_digest_with_vfx};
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_clip: Option<String>,
    #[serde(default)]
    pub anim_time: f32,
    #[serde(default)]
    pub anim_playing: bool,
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

/// Non-digested graphics presentation command queued by scripts for the active renderer/window.
#[derive(Debug, Clone, PartialEq)]
pub enum GraphicsCommand {
    SetPreset(GraphicsQualityPreset),
    Apply(GraphicsSettings),
    Save,
    Reset,
    OpenOverlay,
    CloseOverlay,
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

/// Non-digested multiplayer/network status surfaced to UI bindings and window titles.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NetUiStatus {
    pub mode: String,
    pub local_player: u8,
    pub player_count: u8,
    pub connected_peers: u8,
    pub ping_ms: u32,
    pub rollbacks: u64,
    pub confirmed_tick: u64,
    pub desyncs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldSnapshot {
    pub seed: u64,
    pub clock: SimClock,
    pub entities: BTreeMap<String, EntityState>,
    pub input: InputState,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub player_inputs: BTreeMap<u8, InputState>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vfx: Option<VfxSystem>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nav_agent_states: BTreeMap<String, NavAgentState>,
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
    pub vfx: VfxSystem,
    pub terrain_grids: BTreeMap<String, HeightfieldGrid>,
    pub nav_grid: Option<NavGrid>,
    nav_agent_states: BTreeMap<String, NavAgentState>,
    pub input: InputState,
    /// Per-player input states for players `1..=3` (player `0` lives in `input` for compatibility).
    pub player_inputs: BTreeMap<u8, InputState>,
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
    /// Non-digested live graphics settings synchronized from the renderer/window.
    graphics_state: GraphicsSettings,
    /// Non-digested GPU/DXR/Streamline capabilities synchronized from the renderer/window.
    graphics_capabilities: Option<GraphicsCapabilities>,
    /// Pending graphics UI/settings commands awaiting renderer consumption (excluded from `WorldSnapshot` and `StateDigest`).
    pending_graphics_commands: Vec<GraphicsCommand>,
    /// Non-digested tick flight recorder (intentionally excluded from `WorldSnapshot` and `StateDigest`).
    pub profiler: FlightRecorder,
    /// Non-digested networking status (intentionally excluded from `WorldSnapshot` and `StateDigest`).
    net_status: Option<NetUiStatus>,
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
        let mut terrain_grids = BTreeMap::new();
        let mut vfx = VfxSystem::new();
        let mut has_nav_agent = false;
        let mut max_nav_radius = 0.0_f32;

        for ent in &scene.entities {
            let (anim_clip, anim_playing) = match ent.components.get("animator") {
                Some(Component::Animator(a)) => (Some(a.clip.clone()), a.playing),
                _ => (None, false),
            };
            if scene.meta.space == SceneSpace::ThreeD
                && let Some(Component::Terrain(tc)) = ent.components.get("terrain")
            {
                terrain_grids.insert(ent.id.clone(), zulvox_terrain::evaluate_terrain(tc));
            }
            if let Some(Component::Vfx(vc)) = ent.components.get("vfx") {
                vfx.register_emitter(&ent.id, ent.transform.position, vc);
            }
            if let Some(Component::NavAgent(nav)) = ent.components.get("navAgent") {
                has_nav_agent = true;
                let r = if nav.radius.is_finite() {
                    nav.radius.max(0.0)
                } else {
                    0.45
                };
                max_nav_radius = max_nav_radius.max(r);
            }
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
                    anim_clip,
                    anim_time: 0.0,
                    anim_playing,
                },
            );
        }

        let nav_grid = if has_nav_agent {
            let radius = if max_nav_radius > 0.0 {
                max_nav_radius
            } else {
                0.45
            };
            Some(build_nav_grid(&scene, &entities, &terrain_grids, radius))
        } else {
            None
        };

        let default_context = scene
            .meta
            .input
            .as_ref()
            .or_else(|| manifest.map(|m| &m.input))
            .map(|i| i.default_context.clone())
            .unwrap_or_else(|| "gameplay".to_string());

        let input = InputState {
            context: default_context,
            ..InputState::default()
        };

        let mut profiler = FlightRecorder::new(DEFAULT_RING_CAPACITY);
        profiler.set_budget_ms(1000.0 / tick_rate as f64);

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
            vfx,
            terrain_grids,
            nav_grid,
            nav_agent_states: BTreeMap::new(),
            input,
            player_inputs: BTreeMap::new(),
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
            graphics_state: GraphicsSettings::default(),
            graphics_capabilities: None,
            pending_graphics_commands: Vec::new(),
            profiler,
            net_status: None,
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
            self.nav_grid = None;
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

        let (anim_clip, anim_playing) = match doc.components.get("animator") {
            Some(Component::Animator(a)) => (Some(a.clip.clone()), a.playing),
            _ => (None, false),
        };
        if let Some(Component::Vfx(vc)) = doc.components.get("vfx") {
            self.vfx
                .register_emitter(&doc.id, doc.transform.position, vc);
        }
        if self.scene.meta.space == SceneSpace::ThreeD
            && let Some(Component::Terrain(tc)) = doc.components.get("terrain")
        {
            self.terrain_grids
                .insert(doc.id.clone(), zulvox_terrain::evaluate_terrain(tc));
        }
        if doc.components.contains_key("collider") || doc.components.contains_key("terrain") {
            self.nav_grid = None;
        }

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
                anim_clip,
                anim_time: 0.0,
                anim_playing,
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
        self.vfx.remove_emitter(id);
        self.nav_agent_states.remove(id);
        self.nav_grid = None;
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
        self.apply_player_input(0, cmd);
    }

    /// Reads the input state for `player_index` (`0` maps to `self.input`).
    pub fn player_input(&self, player_index: u8) -> &InputState {
        if player_index == 0 {
            &self.input
        } else {
            static EMPTY: std::sync::OnceLock<InputState> = std::sync::OnceLock::new();
            self.player_inputs
                .get(&player_index)
                .unwrap_or_else(|| EMPTY.get_or_init(InputState::default))
        }
    }

    /// Mutably accesses the input state for `player_index` (`0` maps to `self.input`).
    pub fn player_input_mut(&mut self, player_index: u8) -> &mut InputState {
        if player_index == 0 {
            &mut self.input
        } else {
            let default_ctx = self.input.context.clone();
            self.player_inputs
                .entry(player_index)
                .or_insert_with(|| InputState {
                    context: default_ctx,
                    ..InputState::default()
                })
        }
    }

    /// Applies an input command to `player_index` (`0` maps to `self.input` for single-player parity).
    pub fn apply_player_input(&mut self, player_index: u8, cmd: InputCommand) {
        if self.recording {
            self.recorded_inputs.push(ReplayInputEvent {
                tick: self.clock.tick + 1,
                command: cmd.clone(),
                player_index: if player_index == 0 {
                    None
                } else {
                    Some(player_index)
                },
            });
        }
        self.player_input_mut(player_index).apply_command(&cmd);
        self.state_revision += 1;
    }

    /// Replaces the input state for `player_index` (used by deterministic rollback networking).
    pub fn set_player_input_state(&mut self, player_index: u8, state: InputState) {
        if player_index == 0 {
            self.input = state;
        } else {
            self.player_inputs.insert(player_index, state);
        }
    }

    /// Returns the number of configured/active players in this scene (`1..=4`).
    pub fn active_player_count(&self) -> u8 {
        if let Some(ref mp) = self.scene.meta.multiplayer {
            return mp.max_players.clamp(1, 4);
        }
        let max_idx = self
            .entities
            .values()
            .filter(|e| e.alive)
            .filter_map(|e| match e.components.get("controller") {
                Some(Component::Controller(c)) => c.player_index,
                _ => None,
            })
            .max()
            .unwrap_or(0);
        (max_idx + 1).clamp(1, 4)
    }

    pub fn sync_net_status(&mut self, status: Option<NetUiStatus>) {
        self.net_status = status;
    }

    pub fn net_status(&self) -> Option<&NetUiStatus> {
        self.net_status.as_ref()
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

    pub fn sync_graphics_presentation(
        &mut self,
        settings: GraphicsSettings,
        caps: Option<GraphicsCapabilities>,
    ) {
        self.graphics_state = settings;
        self.graphics_capabilities = caps;
    }

    pub fn graphics_settings(&self) -> &GraphicsSettings {
        &self.graphics_state
    }

    pub fn graphics_capabilities(&self) -> Option<&GraphicsCapabilities> {
        self.graphics_capabilities.as_ref()
    }

    pub fn enqueue_graphics_command(&mut self, cmd: GraphicsCommand) {
        match &cmd {
            GraphicsCommand::SetPreset(preset) => {
                let present_mode = self.graphics_state.present_mode;
                let mut next = GraphicsSettings::from_preset(*preset);
                next.present_mode = present_mode;
                self.graphics_state = next;
            }
            GraphicsCommand::Apply(settings) => {
                self.graphics_state = settings.clone();
            }
            GraphicsCommand::Reset => {
                self.graphics_state = GraphicsSettings::default();
            }
            GraphicsCommand::Save
            | GraphicsCommand::OpenOverlay
            | GraphicsCommand::CloseOverlay => {}
        }
        self.pending_graphics_commands.push(cmd);
    }

    pub fn drain_graphics_commands(&mut self) -> Vec<GraphicsCommand> {
        std::mem::take(&mut self.pending_graphics_commands)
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
        let gs = &self.graphics_state;
        out.insert(
            "graphics.preset".to_string(),
            fmt_graphics_preset(gs.quality_preset).to_string(),
        );
        out.insert(
            "graphics.upscaler".to_string(),
            fmt_upscaler_mode(gs.upscaler).to_string(),
        );
        out.insert(
            "graphics.upscalerQuality".to_string(),
            fmt_upscaler_quality(gs.upscaler_quality).to_string(),
        );
        out.insert(
            "graphics.rayTracing".to_string(),
            fmt_ray_tracing_mode(gs.ray_tracing).to_string(),
        );
        out.insert(
            "graphics.shadowQuality".to_string(),
            fmt_shadow_quality(gs.shadow_quality).to_string(),
        );
        out.insert("graphics.ssao".to_string(), fmt_bool(gs.ssao).to_string());
        out.insert("graphics.ssr".to_string(), fmt_bool(gs.ssr).to_string());
        out.insert("graphics.bloom".to_string(), fmt_bool(gs.bloom).to_string());
        out.insert(
            "graphics.clouds".to_string(),
            fmt_bool(gs.volumetric_clouds).to_string(),
        );
        out.insert("graphics.ocean".to_string(), fmt_bool(gs.ocean).to_string());
        out.insert("graphics.dof".to_string(), fmt_bool(gs.dof).to_string());
        out.insert(
            "graphics.motionBlur".to_string(),
            fmt_bool(gs.motion_blur).to_string(),
        );
        out.insert(
            "graphics.lowLatency".to_string(),
            fmt_low_latency_mode(gs.low_latency).to_string(),
        );
        out.insert(
            "graphics.frameGen".to_string(),
            fmt_bool(gs.frame_gen).to_string(),
        );
        out.insert(
            "graphics.presentMode".to_string(),
            fmt_present_mode(gs.present_mode).to_string(),
        );
        let caps = self.graphics_capabilities.as_ref();
        out.insert(
            "graphics.dxrSupported".to_string(),
            fmt_bool(caps.is_some_and(|c| c.dxr_inline_rt)).to_string(),
        );
        out.insert(
            "graphics.adapter".to_string(),
            caps.map_or("Unknown", |c| c.adapter.as_str()).to_string(),
        );
        out.insert(
            "graphics.activeRayTracing".to_string(),
            caps.map_or("Off", |c| c.active_ray_tracing.as_str())
                .to_string(),
        );
        out.insert(
            "graphics.activeUpscaler".to_string(),
            caps.map_or("Off", |c| c.active_upscaler.as_str())
                .to_string(),
        );
        out.insert(
            "players.count".to_string(),
            self.active_player_count().to_string(),
        );
        if let Some(ref ns) = self.net_status {
            out.insert("net.mode".to_string(), ns.mode.clone());
            out.insert("net.localPlayer".to_string(), ns.local_player.to_string());
            out.insert("net.players".to_string(), ns.player_count.to_string());
            out.insert("net.pingMs".to_string(), ns.ping_ms.to_string());
            out.insert("net.rollbacks".to_string(), ns.rollbacks.to_string());
            out.insert(
                "net.confirmedTick".to_string(),
                ns.confirmed_tick.to_string(),
            );
            out.insert("net.desyncs".to_string(), ns.desyncs.to_string());
        }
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
        if name == "vfx-burst" {
            let pos = data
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
                })
                .or_else(|| {
                    target
                        .as_deref()
                        .or(source.as_deref())
                        .and_then(|id| self.entities.get(id))
                        .map(|e| e.transform.position)
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            let preset = data
                .get("preset")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let count = data
                .get("count")
                .and_then(|v| v.as_u64())
                .map(|c| c.min(4096) as u32)
                .unwrap_or(24);
            let seed = data
                .get("seed")
                .and_then(|v| v.as_u64())
                .unwrap_or(self.seed ^ self.next_event_seq);
            let burst_id = data
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("burst_{}", self.next_event_seq));
            self.vfx
                .trigger_burst(&burst_id, pos, None, preset, count, seed);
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

    /// Samples the highest alive 3D terrain surface at world `(x, z)`, accounting for each
    /// terrain entity's `transform.position` and `transform.scale`.
    pub fn sample_terrain_height(&self, x: f32, z: f32) -> Option<f32> {
        if self.scene.meta.space != SceneSpace::ThreeD || self.terrain_grids.is_empty() {
            return None;
        }
        if !x.is_finite() || !z.is_finite() {
            return None;
        }
        let mut best: Option<f32> = None;
        for (id, grid) in &self.terrain_grids {
            let Some(ent) = self.entities.get(id) else {
                continue;
            };
            if !ent.alive {
                continue;
            }
            let sx = ent.transform.scale[0].abs().max(0.001);
            let sy = ent.transform.scale[1].abs().max(0.001);
            let sz = ent.transform.scale[2].abs().max(0.001);
            let lx = (x - ent.transform.position[0]) / sx;
            let lz = (z - ent.transform.position[2]) / sz;
            let half_x = grid.size[0] * 0.5;
            let half_z = grid.size[1] * 0.5;
            if lx >= -half_x - 1e-4
                && lx <= half_x + 1e-4
                && lz >= -half_z - 1e-4
                && lz <= half_z + 1e-4
            {
                let h = ent.transform.position[1] + grid.sample_height(lx, lz) * sy;
                if h.is_finite() {
                    best = Some(best.map_or(h, |cur| cur.max(h)));
                }
            }
        }
        best
    }

    /// Ensures a navigation grid is built (lazily if absent) and returns a shared reference to it.
    pub fn ensure_nav_grid(&mut self, radius: f32) -> &NavGrid {
        if self.nav_grid.is_none() {
            let clean_r = if radius.is_finite() {
                radius.max(0.0)
            } else {
                0.45
            };
            self.nav_grid = Some(build_nav_grid(
                &self.scene,
                &self.entities,
                &self.terrain_grids,
                clean_r,
            ));
        }
        self.nav_grid.as_ref().expect("nav_grid was just built")
    }

    /// Computes a deterministic A* navigation path between `from` and `to`, lazily building the
    /// scene `NavGrid` if needed.
    pub fn find_nav_path(&mut self, from: [f32; 3], to: [f32; 3], radius: f32) -> NavPathResult {
        let grid = self.ensure_nav_grid(radius);
        find_path(grid, from, to)
    }

    /// Returns a diagnostic summary and canonical digest of active particle emitters.
    pub fn vfx_summary(&self) -> VfxSummary {
        self.vfx.summary()
    }

    /// Returns `(clip, time_s, playing)` for an entity with an active animator state.
    pub fn anim_info(&self, id: &str) -> Option<(String, f32, bool)> {
        let ent = self.entities.get(id)?;
        Some((ent.anim_clip.clone()?, ent.anim_time, ent.anim_playing))
    }

    /// Returns aggregate timing and count statistics from the non-digested flight recorder.
    pub fn profile_summary(&self) -> ProfileSummary {
        self.profiler.summary()
    }

    /// Diagnoses dominant subsystems contributing to tick budget usage or spikes.
    pub fn profile_why(&self, budget_ms: Option<f64>) -> ProfileWhyReport {
        self.profiler.why(budget_ms)
    }

    /// Exports recorded tick timings in Chrome Trace Event format for Perfetto UI.
    pub fn profile_trace(&self) -> serde_json::Value {
        self.profiler.export_trace_json()
    }

    /// Clears recorded profiler samples without affecting simulation state or digests.
    pub fn reset_profiler(&mut self) {
        self.profiler.clear();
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
        let tick_start = std::time::Instant::now();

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
        let t_physics = std::time::Instant::now();
        let controller_ids: Vec<(String, zulvox_contract::ControllerComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive || e.components.contains_key("navAgent") {
                    return None;
                }
                match e.components.get("controller") {
                    Some(Component::Controller(c)) => Some((id.clone(), c.clone())),
                    _ => None,
                }
            })
            .collect();

        let default_gravity = self.scene.effective_gravity(None)[1].abs();

        for (cid, ctrl) in controller_ids {
            let pidx = ctrl.player_index.unwrap_or(0);
            let pin = self.player_input(pidx);
            let move_axis = pin.axis("move");
            let jump_pressed = pin.pressed("jump") || pin.held("jump");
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
        let physics_us = t_physics.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 5b. Step deterministic NavAgent entities (only runs when at least one NavAgent is alive).
        let t_nav = std::time::Instant::now();
        let nav_agents: Vec<(String, zulvox_contract::NavAgentComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                match e.components.get("navAgent") {
                    Some(Component::NavAgent(nav)) => Some((id.clone(), nav.clone())),
                    _ => None,
                }
            })
            .collect();

        if !nav_agents.is_empty() {
            let max_r = nav_agents
                .iter()
                .map(|(_, n)| {
                    if n.radius.is_finite() {
                        n.radius.max(0.0)
                    } else {
                        0.45
                    }
                })
                .fold(0.0_f32, f32::max);
            if self.nav_grid.is_none() {
                let r = if max_r > 0.0 { max_r } else { 0.45 };
                self.nav_grid = Some(build_nav_grid(
                    &self.scene,
                    &self.entities,
                    &self.terrain_grids,
                    r,
                ));
            }
            let fallback_player_pos = self
                .entities
                .values()
                .find(|e| {
                    e.alive
                        && matches!(
                            e.components.get("spawn"),
                            Some(Component::Spawn(sp)) if sp.for_kind == "player"
                        )
                })
                .or_else(|| {
                    self.entities.values().find(|e| {
                        e.alive
                            && e.components.contains_key("controller")
                            && !e.components.contains_key("navAgent")
                    })
                })
                .map(|e| e.transform.position);

            for (nid, nav) in nav_agents {
                let Some(agent_pos) = self.entities.get(&nid).map(|e| e.transform.position) else {
                    continue;
                };
                let target_pos = if let Some(ref tid) = nav.target {
                    self.entities
                        .get(tid)
                        .filter(|e| e.alive)
                        .map(|e| e.transform.position)
                } else if matches!(nav.mode, NavAgentMode::Chase | NavAgentMode::Flee) {
                    fallback_player_pos
                } else {
                    None
                };

                let steer = {
                    let grid = self.nav_grid.as_ref().expect("nav_grid initialized");
                    let state = self.nav_agent_states.entry(nid.clone()).or_default();
                    compute_agent_steering(
                        agent_pos,
                        &nav,
                        state,
                        target_pos,
                        grid,
                        self.clock.tick,
                    )
                };

                let (clean_vel, c_vel) = scrub_vec3(steer.velocity);
                self.nonfinite_scrubbed += c_vel;
                let ctrl_opt =
                    self.entities
                        .get(&nid)
                        .and_then(|e| match e.components.get("controller") {
                            Some(Component::Controller(c)) => Some(c.clone()),
                            _ => None,
                        });

                if let Some(ctrl) = ctrl_opt {
                    let mut vy = *self.player_vertical_vel.get(&nid).unwrap_or(&0.0);
                    let grounded_before = self.entities.get(&nid).is_some_and(|e| e.grounded);
                    let grav = ctrl.gravity.unwrap_or(default_gravity);
                    let max_fall = ctrl.max_fall_speed.unwrap_or(40.0);
                    let step_h = ctrl.step_height.unwrap_or(0.3);
                    let slope_deg = ctrl.slope_limit_deg.unwrap_or(45.0);
                    let desired_delta = match ctrl.kind {
                        ControllerKind::Character3d => {
                            if grounded_before && vy < 0.0 {
                                vy = -0.5;
                            } else {
                                vy = (vy - grav * dt).max(-max_fall);
                            }
                            [clean_vel[0] * dt, vy * dt, clean_vel[2] * dt]
                        }
                        ControllerKind::Character2d => {
                            if grounded_before && vy < 0.0 {
                                vy = -0.5;
                            } else {
                                vy = (vy - grav * dt).max(-max_fall);
                            }
                            [clean_vel[0] * dt, vy * dt, 0.0]
                        }
                        ControllerKind::Topdown2d => {
                            vy = 0.0;
                            [clean_vel[0] * dt, clean_vel[1] * dt, 0.0]
                        }
                    };
                    if let Some(res) =
                        self.physics
                            .move_character(&nid, desired_delta, dt, step_h, slope_deg)
                    {
                        let (clean_pos, c1) = scrub_vec3(res.position);
                        let (res_vel, c2) = scrub_vec3(res.velocity);
                        self.nonfinite_scrubbed += c1 + c2;
                        let rot_opt = steer.facing_yaw.map(|yaw| {
                            scrub_quat([0.0, (yaw * 0.5).sin(), 0.0, (yaw * 0.5).cos()]).0
                        });
                        if let Some(ent) = self.entities.get_mut(&nid) {
                            ent.transform.position = clean_pos;
                            if let Some(rot) = rot_opt {
                                ent.transform.rotation = rot;
                            }
                            ent.linear_velocity = res_vel;
                            ent.grounded = res.grounded;
                        }
                        if let Some(rot) = rot_opt {
                            self.physics.set_pose(&nid, clean_pos, rot);
                        }
                        if res.grounded && vy < 0.0 {
                            vy = 0.0;
                        }
                        self.player_vertical_vel.insert(nid, vy);
                    }
                } else {
                    let mut next_pos = [
                        agent_pos[0] + clean_vel[0] * dt,
                        agent_pos[1] + clean_vel[1] * dt,
                        agent_pos[2] + clean_vel[2] * dt,
                    ];
                    if self.scene.meta.space == SceneSpace::ThreeD
                        && let Some(gy) = self.sample_terrain_height(next_pos[0], next_pos[2])
                    {
                        next_pos[1] = gy;
                    }
                    let (clean_pos, c_pos) = scrub_vec3(next_pos);
                    self.nonfinite_scrubbed += c_pos;
                    let mut sync_physics = false;
                    let mut sync_rot = [0.0, 0.0, 0.0, 1.0];
                    if let Some(ent) = self.entities.get_mut(&nid) {
                        ent.transform.position = clean_pos;
                        if let Some(yaw) = steer.facing_yaw {
                            let (clean_rot, c_rot) =
                                scrub_quat([0.0, (yaw * 0.5).sin(), 0.0, (yaw * 0.5).cos()]);
                            self.nonfinite_scrubbed += c_rot;
                            ent.transform.rotation = clean_rot;
                        }
                        ent.linear_velocity = clean_vel;
                        sync_rot = ent.transform.rotation;
                        sync_physics = ent.components.contains_key("collider")
                            || ent.components.contains_key("rigidbody");
                    }
                    if sync_physics {
                        self.physics.set_pose(&nid, clean_pos, sync_rot);
                    }
                }
            }
        }
        let nav_us = t_nav.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 5c. Step deterministic Animator clip selection and playback time.
        let t_anim = std::time::Instant::now();
        let space = self.scene.meta.space;
        for ent in self.entities.values_mut() {
            if !ent.alive {
                continue;
            }
            let Some(Component::Animator(anim)) = ent.components.get("animator") else {
                continue;
            };
            let next_clip = if anim.auto_locomotion {
                let ctrl_kind = match ent.components.get("controller") {
                    Some(Component::Controller(c)) => Some(c.kind),
                    _ => None,
                };
                let horiz_speed = match (space, ctrl_kind) {
                    (SceneSpace::ThreeD, _) => ent.linear_velocity[0].hypot(ent.linear_velocity[2]),
                    (SceneSpace::TwoD, Some(ControllerKind::Topdown2d)) => {
                        ent.linear_velocity[0].hypot(ent.linear_velocity[1])
                    }
                    (SceneSpace::TwoD, _) => ent.linear_velocity[0].abs(),
                };
                if ctrl_kind.is_some()
                    && !matches!(ctrl_kind, Some(ControllerKind::Topdown2d))
                    && !ent.grounded
                    && ent.linear_velocity[1].abs() > 0.2
                {
                    "jump".to_string()
                } else if horiz_speed > 0.25 {
                    "walk".to_string()
                } else {
                    "idle".to_string()
                }
            } else {
                ent.anim_clip.clone().unwrap_or_else(|| anim.clip.clone())
            };

            if ent.anim_clip.as_deref() != Some(next_clip.as_str()) {
                ent.anim_clip = Some(next_clip);
                ent.anim_time = 0.0;
            } else if ent.anim_playing {
                let next_t = ent.anim_time + dt * anim.speed;
                ent.anim_time = canonical_zero_f32(if next_t.is_finite() {
                    next_t.max(0.0)
                } else {
                    0.0
                });
            }
        }
        let anim_us = t_anim.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 5d. Sync alive VFX emitter poses and step particles (skipped when no emitters exist).
        let t_vfx = std::time::Instant::now();
        if !self.vfx.emitters().is_empty() {
            for (id, ent) in &self.entities {
                if ent.alive && ent.components.contains_key("vfx") {
                    self.vfx.set_emitter_pose(id, ent.transform.position);
                }
            }
            self.vfx.step(dt);
        }
        let vfx_us = t_vfx.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 6. Emit contact, trigger, and goal events deterministically.
        let t_events = std::time::Instant::now();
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
        let contact_count = active.len().min(u32::MAX as usize) as u32;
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
        let events_us = t_events.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 7b. Run deterministic gameplay scripts (M2 QuickJS engine) via take-and-restore.
        let t_scripts = std::time::Instant::now();
        let tick_events = self.events_since(events_before, None, MAX_EVENT_HISTORY);
        if let Some(mut engine) = self.script_engine.take() {
            engine.step_scripts(self, dt, &tick_events);
            self.script_engine = Some(engine);
        }
        let scripts_us = t_scripts.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 8. Clear per-tick input edge flags and tick timed holds.
        self.input.end_tick();
        for pin in self.player_inputs.values_mut() {
            pin.end_tick();
        }
        self.state_revision += 1;

        // 9. Record per-second checkpoint digest when recording a replay.
        if self.recording && self.clock.tick.is_multiple_of(self.clock.tick_rate as u64) {
            self.recorded_checkpoints.push(DigestCheckpoint {
                tick: self.clock.tick,
                digest: self.digest(),
            });
        }

        let mut entity_count = 0u32;
        let mut script_count = 0u32;
        for ent in self.entities.values() {
            if ent.alive {
                entity_count = entity_count.saturating_add(1);
                if ent.components.contains_key("script") {
                    script_count = script_count.saturating_add(1);
                }
            }
        }
        let particle_count = self.vfx.total_particles().min(u32::MAX as usize) as u32;
        let total_us = tick_start.elapsed().as_micros().min(u64::MAX as u128) as u64;
        self.profiler.record(TickSample {
            tick: self.clock.tick,
            total_us,
            physics_us,
            nav_us,
            anim_us,
            vfx_us,
            events_us,
            scripts_us,
            render_us: 0,
            entity_count,
            contact_count,
            particle_count,
            script_count,
            draw_count: 0,
        });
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
        let vfx_hex = if self.vfx.emitters().is_empty() {
            None
        } else {
            Some(self.vfx.digest_hex())
        };
        compute_digest_with_vfx(
            self.seed,
            self.clock.tick,
            &self.entities,
            &self.goals_reached,
            vfx_hex.as_deref(),
        )
    }

    pub fn snapshot(&self) -> Result<WorldSnapshot, SimError> {
        let physics = self.physics.snapshot()?;
        let vfx = if self.vfx.emitters().is_empty() {
            None
        } else {
            Some(self.vfx.clone())
        };
        Ok(WorldSnapshot {
            seed: self.seed,
            clock: self.clock.clone(),
            entities: self.entities.clone(),
            input: self.input.clone(),
            player_inputs: self.player_inputs.clone(),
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
            vfx,
            nav_agent_states: self.nav_agent_states.clone(),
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
        self.player_inputs = snap.player_inputs.clone();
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
        self.vfx = snap.vfx.clone().unwrap_or_default();
        self.nav_agent_states = snap.nav_agent_states.clone();
        self.nav_grid = None;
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
        let mut next_terrain_grids = BTreeMap::new();
        let mut next_vfx = VfxSystem::new();
        let mut has_nav_agent = false;
        let mut max_nav_radius = 0.0_f32;
        for ent in &outcome.scene.entities {
            let old_ent = self.entities.get(&ent.id);
            let prev_t = old_ent.map(|old| old.transform).unwrap_or(ent.transform);
            let script_state = old_ent
                .map(|old| old.script_state.clone())
                .unwrap_or_default();
            let prev_vis = old_ent.map(|old| old.visible).unwrap_or(true);
            let prev_col = old_ent.map(|old| old.collider_enabled).unwrap_or(true);
            let (anim_clip, anim_time, anim_playing) = match ent.components.get("animator") {
                Some(Component::Animator(a)) => match old_ent.and_then(|o| o.anim_clip.as_ref()) {
                    Some(prev_clip) => (
                        Some(prev_clip.clone()),
                        old_ent.map(|o| o.anim_time).unwrap_or(0.0),
                        a.playing,
                    ),
                    None => (Some(a.clip.clone()), 0.0, a.playing),
                },
                _ => (None, 0.0, false),
            };
            if outcome.scene.meta.space == SceneSpace::ThreeD
                && let Some(Component::Terrain(tc)) = ent.components.get("terrain")
            {
                next_terrain_grids.insert(ent.id.clone(), zulvox_terrain::evaluate_terrain(tc));
            }
            if let Some(Component::Vfx(vc)) = ent.components.get("vfx") {
                next_vfx.register_emitter(&ent.id, ent.transform.position, vc);
            }
            if let Some(Component::NavAgent(nav)) = ent.components.get("navAgent") {
                has_nav_agent = true;
                max_nav_radius = max_nav_radius.max(if nav.radius.is_finite() {
                    nav.radius.max(0.0)
                } else {
                    0.45
                });
            }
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
                    anim_clip,
                    anim_time,
                    anim_playing,
                },
            );
        }

        let gravity = outcome.scene.effective_gravity(None);
        self.physics = PhysicsWorld::build_from_scene(&outcome.scene, gravity);
        self.terrain_grids = next_terrain_grids;
        self.vfx = next_vfx;
        self.nav_grid = if has_nav_agent {
            let r = if max_nav_radius > 0.0 {
                max_nav_radius
            } else {
                0.45
            };
            Some(build_nav_grid(
                &outcome.scene,
                &next_entities,
                &self.terrain_grids,
                r,
            ))
        } else {
            None
        };
        self.entities = next_entities;
        self.scene = outcome.scene;
        self.state_revision += 1;

        Ok((outcome.inverse_patch, report))
    }
}

fn fmt_bool(v: bool) -> &'static str {
    if v { "true" } else { "false" }
}

fn fmt_graphics_preset(p: GraphicsQualityPreset) -> &'static str {
    match p {
        GraphicsQualityPreset::Low => "low",
        GraphicsQualityPreset::Medium => "medium",
        GraphicsQualityPreset::High => "high",
        GraphicsQualityPreset::Ultra => "ultra",
        GraphicsQualityPreset::Custom => "custom",
    }
}

fn fmt_upscaler_mode(m: UpscalerMode) -> &'static str {
    match m {
        UpscalerMode::Off => "off",
        UpscalerMode::Tsr => "tsr",
        UpscalerMode::Dlss => "dlss",
    }
}

fn fmt_upscaler_quality(q: UpscalerQuality) -> &'static str {
    match q {
        UpscalerQuality::Performance => "performance",
        UpscalerQuality::Balanced => "balanced",
        UpscalerQuality::Quality => "quality",
        UpscalerQuality::UltraQuality => "ultra_quality",
        UpscalerQuality::Native => "native",
    }
}

fn fmt_ray_tracing_mode(m: RayTracingMode) -> &'static str {
    match m {
        RayTracingMode::Off => "off",
        RayTracingMode::Shadows => "shadows",
        RayTracingMode::Reflections => "reflections",
        RayTracingMode::RtxLighting => "rtx_lighting",
        RayTracingMode::PathTracing => "path_tracing",
    }
}

fn fmt_shadow_quality(q: ShadowQuality) -> &'static str {
    match q {
        ShadowQuality::Off => "off",
        ShadowQuality::Low => "low",
        ShadowQuality::Medium => "medium",
        ShadowQuality::High => "high",
        ShadowQuality::Ultra => "ultra",
    }
}

fn fmt_low_latency_mode(m: LowLatencyMode) -> &'static str {
    match m {
        LowLatencyMode::Off => "off",
        LowLatencyMode::On => "on",
        LowLatencyMode::Boost => "boost",
    }
}

fn fmt_present_mode(m: PresentMode) -> &'static str {
    match m {
        PresentMode::Vsync => "vsync",
        PresentMode::Mailbox => "mailbox",
        PresentMode::Immediate => "immediate",
    }
}

fn quat_to_mat3(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [x, y, z, w] = scrub_quat(q).0;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

fn rotate_vec3(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn rotated_half_extents(m: [[f32; 3]; 3], h: [f32; 3]) -> [f32; 3] {
    [
        m[0][0].abs() * h[0] + m[0][1].abs() * h[1] + m[0][2].abs() * h[2],
        m[1][0].abs() * h[0] + m[1][1].abs() * h[1] + m[1][2].abs() * h[2],
        m[2][0].abs() * h[0] + m[2][1].abs() * h[1] + m[2][2].abs() * h[2],
    ]
}

fn build_nav_grid(
    scene: &SceneDocument,
    entities: &BTreeMap<String, EntityState>,
    terrain_grids: &BTreeMap<String, HeightfieldGrid>,
    agent_radius: f32,
) -> NavGrid {
    const MAX_GRID_SIDE: f32 = 160.0;
    const BASE_CELL_SIZE: f32 = 0.5;
    const MAX_SLOPE_DEG: f32 = 40.0;

    let space = scene.meta.space;
    let player_spawn_y = entities
        .values()
        .find(|e| {
            e.alive
                && matches!(
                    e.components.get("spawn"),
                    Some(Component::Spawn(sp)) if sp.for_kind == "player"
                )
        })
        .or_else(|| {
            entities
                .values()
                .find(|e| e.alive && e.components.contains_key("controller"))
        })
        .map(|e| e.transform.position[1])
        .unwrap_or(0.5);

    let mut obstacles = Vec::new();
    let mut ground_footprints: Vec<[f32; 4]> = Vec::new();
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut expand_bounds = |p: [f32; 3]| {
        for axis in 0..3 {
            if p[axis].is_finite() {
                bmin[axis] = bmin[axis].min(p[axis]);
                bmax[axis] = bmax[axis].max(p[axis]);
            }
        }
    };

    for ent in entities.values() {
        if !ent.alive {
            continue;
        }
        expand_bounds(ent.transform.position);
        let sx = ent.transform.scale[0].abs().max(0.001);
        let sy = ent.transform.scale[1].abs().max(0.001);
        let sz = ent.transform.scale[2].abs().max(0.001);

        if let Some(grid) = terrain_grids.get(&ent.id) {
            let hx = grid.size[0] * sx * 0.5;
            let hz = grid.size[1] * sz * 0.5;
            let tx0 = ent.transform.position[0] - hx;
            let tx1 = ent.transform.position[0] + hx;
            let tz0 = ent.transform.position[2] - hz;
            let tz1 = ent.transform.position[2] + hz;
            ground_footprints.push([tx0, tx1, tz0, tz1]);
            expand_bounds([tx0, ent.transform.position[1], tz0]);
            expand_bounds([tx1, ent.transform.position[1], tz1]);
        }

        if !ent.collider_enabled {
            continue;
        }
        let Some(Component::Collider(col)) = ent.components.get("collider") else {
            continue;
        };
        if col.is_trigger {
            continue;
        }
        if ent.components.contains_key("controller")
            || ent.components.contains_key("navAgent")
            || ent.components.contains_key("goal")
            || ent.components.contains_key("terrain")
        {
            continue;
        }
        if matches!(
            ent.components.get("rigidbody"),
            Some(Component::RigidBody(rb)) if rb.kind == RigidBodyKind::Dynamic
        ) {
            continue;
        }

        let local_half = match col.shape {
            ColliderShape::Box => {
                let s = col.size.unwrap_or([1.0, 1.0, 1.0]);
                [s[0] * sx * 0.5, s[1] * sy * 0.5, s[2] * sz * 0.5]
            }
            ColliderShape::Rect2d => {
                let s = col.size.unwrap_or([1.0, 1.0, 1.0]);
                [s[0] * sx * 0.5, s[1] * sy * 0.5, 0.2]
            }
            ColliderShape::Cylinder => {
                let r = col.radius.unwrap_or(0.5) * sx.max(sz);
                let h = col.height.unwrap_or(1.0) * sy * 0.5;
                [r, h, r]
            }
            ColliderShape::Sphere => {
                let r = col.radius.unwrap_or(0.5) * sx.max(sy).max(sz);
                [r, r, r]
            }
            ColliderShape::Circle2d => {
                let r = col.radius.unwrap_or(0.5) * sx.max(sy);
                [r, r, 0.2]
            }
            _ => continue,
        };

        let rot_m = quat_to_mat3(ent.transform.rotation);
        let offset = rotate_vec3(rot_m, col.center);
        let center = [
            ent.transform.position[0] + offset[0],
            ent.transform.position[1] + offset[1],
            ent.transform.position[2] + offset[2],
        ];
        let ext = rotated_half_extents(rot_m, local_half);
        let min = [center[0] - ext[0], center[1] - ext[1], center[2] - ext[2]];
        let max = [center[0] + ext[0], center[1] + ext[1], center[2] + ext[2]];
        expand_bounds(min);
        expand_bounds(max);

        if space == SceneSpace::ThreeD
            && ent.tags.iter().any(|t| t == "ground" || t == "floor")
            && max[1] <= player_spawn_y
        {
            ground_footprints.push([min[0], max[0], min[2], max[2]]);
            continue;
        }
        obstacles.push(NavObstacle::new(min, max));
    }

    let bounds = scene.meta.bounds.unwrap_or_else(|| {
        if bmin[0].is_finite() {
            Bounds3 {
                min: [bmin[0] - 2.0, bmin[1] - 2.0, bmin[2] - 2.0],
                max: [bmax[0] + 2.0, bmax[1] + 2.0, bmax[2] + 2.0],
            }
        } else {
            Bounds3 {
                min: [-16.0, -4.0, -16.0],
                max: [16.0, 8.0, 16.0],
            }
        }
    });

    let span_u = match space {
        SceneSpace::ThreeD => (bounds.max[0] - bounds.min[0]).abs(),
        SceneSpace::TwoD => (bounds.max[0] - bounds.min[0]).abs(),
    };
    let span_v = match space {
        SceneSpace::ThreeD => (bounds.max[2] - bounds.min[2]).abs(),
        SceneSpace::TwoD => (bounds.max[1] - bounds.min[1]).abs(),
    };
    let cell_size = (span_u.max(span_v) / MAX_GRID_SIDE).max(BASE_CELL_SIZE);

    let primary_terrain = if space == SceneSpace::ThreeD {
        terrain_grids.iter().find_map(|(id, grid)| {
            let ent = entities.get(id)?;
            if !ent.alive {
                return None;
            }
            Some((ent.transform.position, ent.transform.scale, grid))
        })
    } else {
        None
    };

    let identity_terrain = primary_terrain.filter(|(pos, scale, _)| {
        pos[0].abs() <= 1e-5
            && pos[1].abs() <= 1e-5
            && pos[2].abs() <= 1e-5
            && (scale[0] - 1.0).abs() <= 1e-5
            && (scale[1] - 1.0).abs() <= 1e-5
            && (scale[2] - 1.0).abs() <= 1e-5
    });

    let mut grid = NavGrid::build(
        space,
        &bounds,
        cell_size,
        agent_radius,
        &obstacles,
        identity_terrain.map(|(_, _, g)| g),
        MAX_SLOPE_DEG,
    );

    if let Some((pos, scale, tf)) = primary_terrain
        && identity_terrain.is_none()
    {
        let sx = scale[0].abs().max(0.001);
        let sy = scale[1].abs().max(0.001);
        let sz = scale[2].abs().max(0.001);
        let eps = grid.cell_size.max(0.05);
        for row in 0..grid.rows {
            let z = grid.origin[1] + (row as f32 + 0.5) * grid.cell_size;
            for col in 0..grid.cols {
                let x = grid.origin[0] + (col as f32 + 0.5) * grid.cell_size;
                let lx = (x - pos[0]) / sx;
                let lz = (z - pos[2]) / sz;
                let h = pos[1] + tf.sample_height(lx, lz) * sy;
                let dhdx = (tf.sample_height(lx + eps / sx, lz)
                    - tf.sample_height(lx - eps / sx, lz))
                    * sy
                    / (2.0 * eps);
                let dhdz = (tf.sample_height(lx, lz + eps / sz)
                    - tf.sample_height(lx, lz - eps / sz))
                    * sy
                    / (2.0 * eps);
                let ny = 1.0 / (dhdx * dhdx + 1.0 + dhdz * dhdz).sqrt();
                let slope = ny.clamp(-1.0, 1.0).acos().to_degrees();
                let idx = grid.index(col, row);
                grid.heights[idx] = canonical_zero_f32(if h.is_finite() { h } else { 0.0 });
                if slope > MAX_SLOPE_DEG {
                    grid.walkable[idx] = false;
                }
            }
        }
    }

    // In 3D scenes with explicit ground/terrain slabs, keep empty void outside those
    // footprints unwalkable so A* never routes agents off the edge of floating arenas.
    if space == SceneSpace::ThreeD && !ground_footprints.is_empty() {
        for row in 0..grid.rows {
            let z = grid.origin[1] + (row as f32 + 0.5) * grid.cell_size;
            for col in 0..grid.cols {
                let idx = grid.index(col, row);
                if !grid.walkable[idx] {
                    continue;
                }
                let x = grid.origin[0] + (col as f32 + 0.5) * grid.cell_size;
                let on_ground = ground_footprints
                    .iter()
                    .any(|fp| x >= fp[0] && x <= fp[1] && z >= fp[2] && z <= fp[3]);
                if !on_ground {
                    grid.walkable[idx] = false;
                }
            }
        }
    }

    grid
}
