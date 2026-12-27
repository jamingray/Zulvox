use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zulvox_contract::storage::{
    DEFAULT_APPLICATION_ID, StoragePaths, atomic_replace_file, migrate_save_slot_doc,
    validate_slot_name,
};
use zulvox_contract::{
    AssetKind, AudioAttenuation, AudioBus, AudioZoneShape, Bounds3, CameraComponent, CameraKind,
    ColliderShape, Component, ControllerKind, EntityDoc, GraphicsCapabilities,
    GraphicsQualityPreset, GraphicsSettings, LowLatencyMode, MovementSpace, NavAgentMode,
    PresentMode, ProjectManifest, ProjectUiConfig, RayTracingMode, ReverbPreset, RigidBodyKind,
    SCHEMA_VERSION, SaveSlotDocument, SceneDocument, SceneSpace, ShadowQuality, TransformDoc,
    UpscalerMode, UpscalerQuality, WindowMode, apply_scene_patch, canonical_zero_f32, scrub_quat,
    scrub_vec3,
};
use zulvox_critic::ValidationReport;
use zulvox_nav::agent::compute_agent_steering_with_id;
use zulvox_nav::{
    NavAgentState, NavGrid, NavObstacle, NavPathResult, NavSpan, NavSurface, find_path,
};
use zulvox_physics::{ContactEventKind, PhysicsSnapshot, PhysicsWorld, RaycastHit};
use zulvox_profiler::{
    DEFAULT_RING_CAPACITY, FlightRecorder, ProfileSummary, ProfileWhyReport, TickSample,
};
use zulvox_terrain::HeightfieldGrid;
use zulvox_vfx::{VfxSummary, VfxSystem};

use crate::digest::{DigestVersion, StateDigest, compute_digest_v2, compute_digest_with_dialogue};
use crate::effects::{ConfirmedAchievement, EffectConfirmationMode, EffectKey, IrreversibleEffect};
use crate::lifecycle::{self, LiveEditClassification, LivePatchOutcome, RestartReason};
use crate::replay::{DigestCheckpoint, ReplayCommandEvent, ReplayFile, ReplayInputEvent};
use crate::rng::DeterministicRng;
use crate::script_api::{
    ScriptEngine, ScriptEngineFactory, ScriptLogEntry, ScriptReloadResult, ScriptRuntimeError,
    ScriptStats,
};
use crate::snapshot_envelope::{
    AssetRefDigest, CachedSnapshotEnvelope, SNAPSHOT_VERSION_V2, SessionSnapshotConfig,
    SubsceneSnapshotRecord, compute_asset_refs, compute_content_revision,
    default_legacy_snapshot_version, opt_arc_scene_serde, verify_snapshot_before_restore,
};

const MAX_EVENT_HISTORY: usize = 512;
const MAX_SCRIPT_LOGS: usize = 512;
const MAX_SCRIPT_ERRORS: usize = 256;
pub const DEFAULT_TOMBSTONE_RETENTION_TICKS: u64 = 64;
pub const MAX_HEADLESS_QUEUE_LEN: usize = 1024;

fn default_tombstone_retention_ticks() -> u64 {
    DEFAULT_TOMBSTONE_RETENTION_TICKS
}

fn push_bounded<T>(queue: &mut Vec<T>, item: T, max_len: usize) {
    if max_len == 0 {
        return;
    }
    if queue.len() >= max_len {
        let excess = queue.len() + 1 - max_len;
        queue.drain(0..excess);
    }
    queue.push(item);
}

/// Compact tombstone retained briefly after dead entity cleanup for rollback/lookup (`SIM3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeadEntityTombstone {
    pub tick_died: u64,
}

fn default_true() -> bool {
    true
}

fn is_zero_vec2(v: &[f32; 2]) -> bool {
    v[0] == 0.0 && v[1] == 0.0
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

fn normalize_scene_path(raw: &str) -> String {
    raw.trim().replace('\\', "/")
}

fn collect_scene_files(
    root: &std::path::Path,
    dir: &std::path::Path,
    out: &mut Vec<(String, PathBuf)>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_scene_files(root, &p, out);
        } else if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.ends_with(".scene.json")
            && let Ok(rel) = p.strip_prefix(root)
        {
            let norm = rel.to_string_lossy().replace('\\', "/");
            out.push((norm, p));
        }
    }
}

fn aabb_point_distance(center: [f32; 3], half_extents: [f32; 3], p: [f32; 3]) -> f32 {
    let dx = (p[0] - center[0]).abs() - half_extents[0].max(0.0);
    let dy = (p[1] - center[1]).abs() - half_extents[1].max(0.0);
    let dz = (p[2] - center[2]).abs() - half_extents[2].max(0.0);
    let ox = dx.max(0.0);
    let oy = dy.max(0.0);
    let oz = dz.max(0.0);
    (ox * ox + oy * oy + oz * oz).sqrt()
}

#[derive(Debug, Error)]
pub enum SimError {
    #[error("physics error: {0}")]
    Physics(#[from] zulvox_physics::PhysicsError),
    #[error("patch error: {0}")]
    Patch(#[from] zulvox_contract::PatchError),
    #[error("entity not found: {0}")]
    EntityNotFound(String),
    #[error("entity already exists: {0}")]
    EntityAlreadyExists(String),
    #[error("scene validation failed with {0} error(s)")]
    ValidationFailed(usize),
    #[error("script error: {0}")]
    Script(String),
    #[error("unsupported live mutation (restart required): {0:?}")]
    UnsupportedLiveMutation(RestartReason),
    #[error("incompatible snapshot: {0}")]
    IncompatibleSnapshot(String),
    #[error("missing snapshot content: {0}")]
    ContentMissing(String),
    #[error("snapshot rejected: {0}")]
    SnapshotRejected(String),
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
    #[serde(default, skip_serializing_if = "is_false")]
    pub simulation_paused: bool,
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
    /// Current authoritative tick transform (local to `parent` if set).
    pub transform: TransformDoc,
    /// Previous tick composed world transform (not included in `StateDigest`).
    #[serde(default)]
    pub prev_world_transform: TransformDoc,
    /// Current composed world transform (not included in `StateDigest`).
    #[serde(default)]
    pub world_transform: TransformDoc,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_prev_clip: Option<String>,
    #[serde(default)]
    pub anim_prev_time: f32,
    #[serde(default)]
    pub anim_blend_elapsed: f32,
    #[serde(default)]
    pub anim_blend_duration: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_loop_override: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_auto_override: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_speed_override: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_motor_target: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_graph_state: Option<zulvox_anim::AnimGraphState>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ik_overrides: BTreeMap<String, zulvox_anim::IkTargetOverride>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_entity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence_state: Option<crate::sequence::SequenceRuntimeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behavior_state: Option<crate::behavior::BehaviorRuntimeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_reaction: Option<zulvox_anim::HitReactionState>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub persistent: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite_anim_state: Option<crate::spritesheet::SpriteAnimRuntimeState>,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub coyote_timer_s: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub jump_buffer_timer_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats_state: Option<crate::combat::StatsRuntimeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combat_state: Option<crate::combat::CombatRuntimeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inventory_state: Option<crate::inventory::InventoryRuntimeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vehicle_state: Option<crate::vehicle_destructible::VehicleRuntimeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destructible_state: Option<crate::vehicle_destructible::DestructibleRuntimeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_ttl_s: Option<f32>,
}

pub(crate) fn init_v32_states(
    components: &BTreeMap<String, Component>,
) -> (
    Option<crate::combat::StatsRuntimeState>,
    Option<crate::combat::CombatRuntimeState>,
    Option<crate::inventory::InventoryRuntimeState>,
    Option<crate::vehicle_destructible::VehicleRuntimeState>,
    Option<crate::vehicle_destructible::DestructibleRuntimeState>,
) {
    let stats_state = components.get("stats").and_then(|c| match c {
        Component::Stats(s) => Some(crate::combat::StatsRuntimeState::from_component(s)),
        _ => None,
    });
    let combat_state = if components.contains_key("hurtbox") || components.contains_key("hitbox") {
        Some(crate::combat::CombatRuntimeState::default())
    } else {
        None
    };
    let inventory_state = components.get("inventory").and_then(|c| match c {
        Component::Inventory(i) => Some(crate::inventory::InventoryRuntimeState::from_component(i)),
        _ => None,
    });
    let vehicle_state = components.get("vehicle").and_then(|c| match c {
        Component::Vehicle(v) => {
            Some(crate::vehicle_destructible::VehicleRuntimeState::from_component(v))
        }
        _ => None,
    });
    let destructible_state = components.get("destructible").and_then(|c| match c {
        Component::Destructible(d) => {
            Some(crate::vehicle_destructible::DestructibleRuntimeState::from_component(d))
        }
        _ => None,
    });
    (
        stats_state,
        combat_state,
        inventory_state,
        vehicle_state,
        destructible_state,
    )
}

/// Deterministic pending scene transition applied at tick boundary (`v3.1.0`, `GAP-W2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingSceneTransition {
    pub scene_path: String,
    pub fade_s: f32,
}

/// Presentation-only fade overlay for scene transitions (`v3.1.0`, strictly outside `StateDigest`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SceneTransitionOverlay {
    pub active: bool,
    pub elapsed_s: f32,
    pub duration_s: f32,
    pub alpha: f32,
    pub target_scene: Option<String>,
}

/// Presentation-only gamepad rumble request (`v3.1.0`, strictly outside `StateDigest`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RumbleCommand {
    pub player_index: u8,
    pub low_freq: f32,
    pub high_freq: f32,
    pub duration_ms: u32,
}

/// Presentation-only virtual camera rig state (`v3.0.0`, strictly outside `StateDigest`).
#[derive(Debug, Clone, Default)]
pub struct CameraRigState {
    pub priority_overrides: BTreeMap<String, i32>,
    pub enabled_overrides: BTreeMap<String, bool>,
    pub active_vcam: Option<String>,
    pub prev_vcam: Option<String>,
    pub blend_elapsed_s: f32,
    pub blend_duration_s: f32,
    pub blend_curve: zulvox_contract::CameraBlendCurve,
    pub shake_trauma: f32,
    pub shake_decay_per_s: f32,
    pub shake_max_offset: f32,
    pub shake_time_s: f32,
}

/// Non-digested runtime overrides for interactive UI widgets (`slider`, `toggle`, `dropdown`, `text-input`, `scroll-view`, and `ctx.ui`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiRuntimeOverrides {
    pub values: BTreeMap<String, f32>,
    pub checked: BTreeMap<String, bool>,
    pub selected_index: BTreeMap<String, usize>,
    pub texts: BTreeMap<String, String>,
    pub scroll_y: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub visible: BTreeMap<String, bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub image_assets: BTreeMap<String, Option<String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub style_patches: BTreeMap<String, zulvox_contract::UiStyle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_node: Option<Option<String>>,
}

/// Non-digested per-entity runtime sprite presentation overrides (`v3.4.0`, strictly outside `StateDigest`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpriteRenderOverride {
    pub asset: Option<Option<String>>,
    pub sheet: Option<String>,
    pub flip_x: Option<bool>,
    pub flip_y: Option<bool>,
    pub color: Option<Option<String>>,
    pub opacity: Option<f32>,
    pub palette_lut: Option<Option<String>>,
    pub visible: Option<bool>,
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
    #[serde(default)]
    pub bus: AudioBus,
    #[serde(default)]
    pub attenuation: AudioAttenuation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_distance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolloff: Option<f32>,
}

/// Non-digested graphics presentation command queued by scripts for the active renderer/window.
#[derive(Debug, Clone, PartialEq)]
pub enum GraphicsCommand {
    SetPreset(GraphicsQualityPreset),
    Apply(GraphicsSettings),
    SetUiScale(Option<f32>),
    SetWindowMode(WindowMode),
    SetWindowResolution {
        width: u32,
        height: u32,
    },
    SetRenderResolution {
        width: Option<u32>,
        height: Option<u32>,
    },
    Save,
    Reset,
    OpenOverlay,
    CloseOverlay,
}

/// Non-digested audio DSP or adaptive music command queued by scripts (`v2.5.0`, outside `StateDigest`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum AudioDspCommand {
    SetMusicState {
        state: String,
    },
    SetBusFilter {
        bus: AudioBus,
        low_pass_hz: Option<f32>,
        high_pass_hz: Option<f32>,
    },
    SetBusReverb {
        bus: AudioBus,
        preset: ReverbPreset,
        wet: f32,
    },
    SetBusDucking {
        source_bus: AudioBus,
        target_bus: AudioBus,
        duck_gain: f32,
        attack_ms: f32,
        release_ms: f32,
        threshold: f32,
    },
    PlayMusic {
        asset: String,
        bus: AudioBus,
        volume: f32,
        looped: bool,
        loop_start_s: Option<f32>,
        loop_end_s: Option<f32>,
        persistent: bool,
    },
    StopBus {
        bus: AudioBus,
    },
    RestartStem {
        stem: String,
    },
}

/// Effective blended audio zone DSP parameters resolved at a listener position (`v2.5.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResolvedAudioZone {
    pub reverb_preset: ReverbPreset,
    pub reverb_wet: f32,
    pub low_pass_hz: Option<f32>,
    pub high_pass_hz: Option<f32>,
    pub bus_ducking_db: Option<f32>,
    pub weight: f32,
}

/// Summary returned after dispatching a UI node click through `World::dispatch_ui_click`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiClickOutcome {
    pub node_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    pub builtin_handled: bool,
    pub reset_performed: bool,
    pub overlay_open: bool,
    pub paused: bool,
}

/// Summary returned by [`World::load_project_content`] (`S2`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContentLoadReport {
    pub anim_graphs_loaded: usize,
    pub anim_clip_durations_loaded: usize,
    pub sequences_loaded: usize,
    pub behavior_trees_loaded: usize,
    pub dialogues_loaded: usize,
    pub spritesheets_loaded: usize,
    pub item_databases_loaded: usize,
    pub scenes_loaded: usize,
}

/// Unified host configuration for building a deterministic [`World`] session (`S1` + `S2`).
#[derive(Clone, Default)]
pub struct SessionBuildConfig {
    pub project_root: Option<PathBuf>,
    pub storage_paths: Option<StoragePaths>,
    pub save_disk_enabled: bool,
    pub script_engine_factory: Option<Arc<dyn ScriptEngineFactory>>,
    pub active_scene_path: Option<String>,
    pub seed: Option<u64>,
}

/// Builds a [`World`] with shared content loading, storage layout, and script factory capability.
pub fn build_session_world(
    scene: SceneDocument,
    manifest: Option<&ProjectManifest>,
    config: SessionBuildConfig,
) -> Result<(World, ContentLoadReport), String> {
    let seed = config.seed.unwrap_or(1);
    let mut world = World::from_scene(scene, manifest, seed);
    if let Some(ref active) = config.active_scene_path {
        world.set_active_scene_path(active);
    }
    if let Some(paths) = config.storage_paths {
        world.set_storage_paths(paths, config.save_disk_enabled);
    } else {
        world.save_disk_enabled = config.save_disk_enabled;
    }
    let report = if let Some(ref root) = config.project_root {
        world.load_project_content(root)?
    } else {
        ContentLoadReport::default()
    };
    if let Some(factory) = config.script_engine_factory {
        world.set_script_engine_factory(factory);
        if world.needs_scripts() {
            world.ensure_script_engine()?;
        }
    }
    Ok((world, report))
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
    /// Unclamped per-tick raw mouse pixel delta accumulated from `"look_delta"` commands.
    #[serde(default, skip_serializing_if = "is_zero_vec2")]
    pub look_delta: [f32; 2],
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
        if cmd.action == "look_delta"
            && let Some(axis) = cmd.axis
        {
            let dx = if axis[0].is_finite() { axis[0] } else { 0.0 };
            let dy = if axis[1].is_finite() { axis[1] } else { 0.0 };
            self.look_delta[0] += dx;
            self.look_delta[1] += dy;
            return;
        }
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
        self.look_delta = [0.0, 0.0];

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

/// Lobby peer slot tracked on [`NetLobbyState`] (strictly outside `StateDigest`, `v3.4.0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NetLobbyPeer {
    pub slot_id: u8,
    pub player_index: Option<u8>,
    pub name: String,
    pub ready: bool,
}

/// Non-digested multiplayer lobby state surfaced to UI bindings and `/net/lobby` (`v3.4.0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NetLobbyState {
    pub mode: String,
    pub addr: Option<String>,
    pub room_code: String,
    pub ready: bool,
    pub spectators: u8,
    pub players: Vec<NetLobbyPeer>,
    pub allow_late_join: bool,
}

impl Default for NetLobbyState {
    fn default() -> Self {
        Self {
            mode: "offline".to_string(),
            addr: None,
            room_code: "DEFAULT".to_string(),
            ready: false,
            spectators: 0,
            players: Vec::new(),
            allow_late_join: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldSnapshot {
    #[serde(default = "default_legacy_snapshot_version")]
    pub snapshot_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_revision: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "opt_arc_scene_serde"
    )]
    pub active_scene: Option<Arc<SceneDocument>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub subscene_instances: BTreeMap<String, SubsceneSnapshotRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_config: Option<SessionSnapshotConfig>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub asset_refs: BTreeMap<String, AssetRefDigest>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub in_memory_saves: BTreeMap<String, SaveSlotDocument>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_script_event_seq: Option<u64>,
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub camera_orbit: BTreeMap<String, [f32; 2]>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub script_rotated_entities: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub prev_kinematic_pos: BTreeMap<String, [f32; 3]>,
    #[serde(default)]
    pub dialogue_state: crate::dialogue::DialogueRuntimeState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_scene_path: Option<String>,
    #[serde(default)]
    pub scene_generation: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub loaded_sub_scenes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_scene_transition: Option<PendingSceneTransition>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_hold_ticks: BTreeMap<u8, BTreeMap<String, u32>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_last_press_tick: BTreeMap<u8, BTreeMap<String, u64>>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub input_triggered: BTreeSet<(u8, String)>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub input_just_triggered: BTreeSet<(u8, String)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_context_stack: Vec<String>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub paused_ticks: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dead_tombstones: BTreeMap<String, DeadEntityTombstone>,
    #[serde(default = "default_tombstone_retention_ticks")]
    pub tombstone_retention_ticks: u64,
    #[serde(default)]
    pub next_effect_seq: u64,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub unlocked_achievements: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub speculative_deleted_saves: BTreeSet<String>,
    pub physics: PhysicsSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldSummary {
    pub tick: u64,
    pub tick_rate: u32,
    pub sim_time: f64,
    pub paused: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub simulation_paused: bool,
    pub time_scale: f32,
    pub seed: u64,
    pub space: SceneSpace,
    pub entity_count: usize,
    pub goals_reached: Vec<String>,
    pub stamp: String,
    pub nonfinite_scrubbed: u64,
}

#[derive(Default)]
struct RestoredCatalogs {
    anim_graphs: BTreeMap<String, zulvox_contract::AnimGraphDocument>,
    anim_clip_durations: BTreeMap<String, BTreeMap<String, f32>>,
    sequences: BTreeMap<String, zulvox_contract::SequenceDocument>,
    behavior_trees: BTreeMap<String, zulvox_contract::BehaviorTreeDocument>,
    dialogues: BTreeMap<String, zulvox_contract::DialogueDocument>,
    spritesheets: BTreeMap<String, zulvox_contract::SpriteSheetDocument>,
    item_databases: BTreeMap<String, zulvox_contract::ItemDatabaseDocument>,
}

pub struct World {
    pub scene: SceneDocument,
    /// Render profile declared by `zulvox.project.json` (e.g. `"standard"`, `"pbr"`, `"hd"`).
    pub render_profile: Option<String>,
    pub clock: SimClock,
    pub seed: u64,
    pub rng: DeterministicRng,
    pub entities: BTreeMap<String, EntityState>,
    pub physics: PhysicsWorld,
    pub vfx: VfxSystem,
    pub terrain_grids: BTreeMap<String, HeightfieldGrid>,
    pub nav_grid: Option<NavGrid>,
    pub(crate) nav_agent_states: BTreeMap<String, NavAgentState>,
    pub(crate) camera_orbit: BTreeMap<String, [f32; 2]>,
    pub(crate) script_rotated_entities: BTreeSet<String>,
    pub(crate) in_script_step: bool,
    pub input: InputState,
    /// Per-player input states for players `1..=3` (player `0` lives in `input` for compatibility).
    pub player_inputs: BTreeMap<u8, InputState>,
    pub goals_reached: BTreeSet<String>,
    pub(crate) fired_triggers: BTreeSet<String>,
    pub(crate) player_vertical_vel: BTreeMap<String, f32>,
    pub(crate) player_fell_out: BTreeSet<String>,
    pub(crate) next_event_seq: u64,
    pub(crate) last_script_event_seq: u64,
    pub(crate) events: VecDeque<SimEvent>,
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
    /// Non-digested project UI scaling/validation config from `zulvox.project.json`.
    pub ui_config: ProjectUiConfig,
    /// Non-digested state tracking whether the built-in graphics settings overlay is open.
    pub builtin_overlay_open: bool,
    /// Non-digested pause state captured immediately before opening the built-in overlay.
    pub was_paused_before_overlay: bool,
    /// Non-digested user UI scale override (`None` = Auto / follow DPI or `ui.scaleMode`).
    pub ui_scale_override: Option<f32>,
    /// Non-digested window presentation mode (from `manifest.window.window_mode`, default `Windowed`).
    pub window_mode: WindowMode,
    /// Non-digested window width in logical pixels (from `manifest.window.width`, default `1280`).
    pub window_width: u32,
    /// Non-digested window height in logical pixels (from `manifest.window.height`, default `720`).
    pub window_height: u32,
    /// Non-digested manifest default internal render width (`manifest.window.render_width`).
    pub manifest_render_width: Option<u32>,
    /// Non-digested manifest default internal render height (`manifest.window.render_height`).
    pub manifest_render_height: Option<u32>,
    /// Non-digested tick-0 snapshot used by `ui-reset` and `POST /reset`.
    initial_snapshot: Option<WorldSnapshot>,
    /// Pending graphics UI/settings commands awaiting renderer consumption (excluded from `WorldSnapshot` and `StateDigest`).
    pending_graphics_commands: Vec<GraphicsCommand>,
    /// Non-digested tick flight recorder (intentionally excluded from `WorldSnapshot` and `StateDigest`).
    pub profiler: FlightRecorder,
    /// Non-digested networking status (intentionally excluded from `WorldSnapshot` and `StateDigest`).
    net_status: Option<NetUiStatus>,
    /// Non-digested multiplayer lobby state (strictly excluded from `WorldSnapshot` and `StateDigest`, `v3.4.0`).
    net_lobby: NetLobbyState,
    /// In-memory gameplay save slots written via script `ctx.save` (excluded from `StateDigest`).
    pub in_memory_saves: BTreeMap<String, SaveSlotDocument>,
    /// Optional project root directory for syncing `ctx.save` slots to `.zulvox/saves/`.
    pub project_root: Option<PathBuf>,
    /// When true and `project_root` is set, `ctx.save` persists slots atomically to disk.
    pub save_disk_enabled: bool,
    /// Loaded `*.anim.json` animation state machines keyed by asset key or relative path (excluded from `StateDigest`).
    pub anim_graphs: BTreeMap<String, zulvox_contract::AnimGraphDocument>,
    /// Optional per-asset clip duration tables keyed by asset key (populated from `.glb` or host).
    pub anim_clip_durations: BTreeMap<String, BTreeMap<String, f32>>,
    /// Loaded `*.seq.json` deterministic timeline sequences keyed by asset key.
    pub sequences: BTreeMap<String, zulvox_contract::SequenceDocument>,
    /// Loaded `*.bt.json` deterministic behavior trees keyed by asset key.
    pub behavior_trees: BTreeMap<String, zulvox_contract::BehaviorTreeDocument>,
    /// Loaded `*.dialogue.json` localized dialogue & quest graphs keyed by asset key.
    pub dialogues: BTreeMap<String, zulvox_contract::DialogueDocument>,
    /// Snapshotted dialogue & quest/flag runtime state (hashed under `0xA5` only when active/non-empty).
    pub dialogue_state: crate::dialogue::DialogueRuntimeState,
    /// Presentation-only virtual camera rig & trauma shake state (strictly outside `StateDigest`).
    pub camera_rig: CameraRigState,
    /// Last-seen world positions of carving `navObstacle` entities for automatic grid invalidation.
    pub(crate) prev_nav_obstacle_pos: BTreeMap<String, [f32; 3]>,
    /// Previous-tick world positions of kinematic rigidbodies for moving-platform carry.
    pub(crate) prev_kinematic_pos: BTreeMap<String, [f32; 3]>,
    /// Non-digested interactive UI widget value overrides (`v2.4.0`).
    pub ui_overrides: UiRuntimeOverrides,
    /// Non-digested per-entity runtime sprite overrides (`v3.4.0`, strictly outside `StateDigest`).
    pub sprite_overrides: BTreeMap<String, SpriteRenderOverride>,
    /// Stacked input contexts (`push_input_context` / `pop_input_context`, `v3.4.0`).
    pub input_context_stack: Vec<String>,
    /// Effective input map config cached from `scene.meta.input` or manifest default.
    input_map: Option<zulvox_contract::InputMapConfig>,
    /// Manifest-level input map fallback for scene transitions when target scene omits `meta.input`.
    manifest_input_map: Option<zulvox_contract::InputMapConfig>,
    /// Accumulated ticks spent with `clock.simulation_paused == true` so `sim_time` freezes cleanly.
    pub(crate) paused_ticks: u64,
    /// Pending audio bus volume updates queued by `ui-audio-bus:*` widgets (outside `StateDigest`).
    pending_audio_bus_volumes: Vec<(AudioBus, f32)>,
    /// Pending audio DSP and adaptive music commands queued by scripts (outside `StateDigest`).
    pending_audio_dsp_commands: Vec<AudioDspCommand>,
    /// Normalized relative path of the currently loaded scene (`v3.1.0`, `GAP-W2`).
    pub active_scene_path: Option<String>,
    /// Monotonic counter incremented on every scene transition (`v3.1.0`, `GAP-W2`).
    pub scene_generation: u64,
    /// Active additive sub-scenes mapped by prefix -> normalized scene path (`v3.1.0`, `GAP-W3`).
    pub loaded_sub_scenes: BTreeMap<String, String>,
    /// Cached project scenes mapped by normalized relative path (`v3.1.0`, `GAP-W2`).
    pub scene_catalog: BTreeMap<String, SceneDocument>,
    /// Loaded `*.spritesheet.json` flipbooks keyed by asset key (`v3.1.0`, `GAP-2D1`).
    pub spritesheets: BTreeMap<String, zulvox_contract::SpriteSheetDocument>,
    /// Loaded `*.items.json` item & loot databases keyed by asset key (`v3.2.0`, `GAP-RPG2`).
    pub item_databases: BTreeMap<String, zulvox_contract::ItemDatabaseDocument>,
    /// Pending tick-boundary scene transition (`v3.1.0`, `GAP-W2`).
    pub pending_scene_transition: Option<PendingSceneTransition>,
    /// Presentation-only fade overlay for scene transitions (outside `StateDigest`).
    pub transition_overlay: SceneTransitionOverlay,
    /// Presentation-only queued haptic rumble requests (outside `StateDigest`).
    rumble_queue: Vec<RumbleCommand>,
    /// Non-digested user key rebinding overrides (`action -> [keyCode, ...]`).
    pub input_rebind_overrides: BTreeMap<String, Vec<String>>,
    /// Non-digested action currently awaiting key press capture in the window runtime.
    pub pending_rebind_action: Option<String>,
    /// Snapshotted enhanced-input hold tick counters (`player_index -> action -> ticks`).
    pub(crate) input_hold_ticks: BTreeMap<u8, BTreeMap<String, u32>>,
    /// Snapshotted tick index of last press edge for double-tap evaluation.
    pub(crate) input_last_press_tick: BTreeMap<u8, BTreeMap<String, u64>>,
    /// Snapshotted actions whose enhanced trigger condition is active this tick.
    pub(crate) input_triggered: BTreeSet<(u8, String)>,
    /// Manifest-level physics gravity fallback for scene transitions and live patches (`S2`).
    manifest_gravity: Option<[f32; 3]>,
    /// Optional three-tier durable storage layout for saves (`W3`).
    storage_paths: Option<StoragePaths>,
    /// Snapshotted actions whose enhanced trigger fired on the rising edge this tick.
    pub(crate) input_just_triggered: BTreeSet<(u8, String)>,
    pub(crate) script_engine: Option<Box<dyn ScriptEngine>>,
    script_engine_factory: Option<Arc<dyn ScriptEngineFactory>>,
    recording: bool,
    recording_digest_version: DigestVersion,
    replay_tick: u64,
    recorded_inputs: Vec<ReplayInputEvent>,
    recorded_commands: Vec<ReplayCommandEvent>,
    recorded_checkpoints: Vec<DigestCheckpoint>,
    unrecorded_net_inputs: bool,
    initial_replay_scene_path: Option<String>,
    initial_replay_content_hash: Option<String>,
    in_ui_click_command: bool,
    last_transition_error: Option<String>,
    pending_live_patches: VecDeque<serde_json::Value>,
    pub(crate) subscene_owned_asset_keys: BTreeMap<String, Vec<String>>,
    pub(crate) subscene_instances: BTreeMap<String, SubsceneSnapshotRecord>,
    pub(crate) resource_refcounts: BTreeMap<(&'static str, String), BTreeSet<String>>,
    pub dead_tombstones: BTreeMap<String, DeadEntityTombstone>,
    pub tombstone_retention_ticks: u64,
    cached_envelope: Arc<CachedSnapshotEnvelope>,
    envelope_dirty: bool,
    effect_confirmation_mode: EffectConfirmationMode,
    pending_effects: BTreeMap<EffectKey, IrreversibleEffect>,
    confirmed_effect_keys: BTreeSet<EffectKey>,
    confirmed_achievements: Vec<ConfirmedAchievement>,
    unlocked_achievements: BTreeSet<String>,
    speculative_deleted_saves: BTreeSet<String>,
    next_effect_seq: u64,
    next_achievement_seq: u64,
}

impl World {
    pub fn from_scene(scene: SceneDocument, manifest: Option<&ProjectManifest>, seed: u64) -> Self {
        let tick_rate = scene.effective_tick_rate(manifest).clamp(1, 240);
        let manifest_gravity = manifest.map(|m| m.physics.gravity);
        let gravity = scene.effective_gravity(manifest);
        let fixed_dt = 1.0 / (tick_rate as f64);

        let space = scene.meta.space;
        let physics = PhysicsWorld::new(space, gravity);
        let entities = BTreeMap::new();
        let terrain_grids = BTreeMap::new();
        let vfx = VfxSystem::new();
        let camera_orbit = BTreeMap::new();

        let manifest_input_map = manifest.map(|m| m.input.clone());
        let input_map = scene
            .meta
            .input
            .clone()
            .or_else(|| manifest_input_map.clone());
        let default_context = input_map
            .as_ref()
            .map(|i| i.default_context.clone())
            .unwrap_or_else(|| "gameplay".to_string());

        let input = InputState {
            context: default_context,
            ..InputState::default()
        };

        let mut profiler = FlightRecorder::new(DEFAULT_RING_CAPACITY);
        profiler.set_budget_ms(1000.0 / tick_rate as f64);

        let initial_net_lobby = NetLobbyState {
            room_code: scene
                .meta
                .multiplayer
                .as_ref()
                .or_else(|| manifest.and_then(|m| m.multiplayer.as_ref()))
                .and_then(|mp| mp.lobby.as_ref())
                .and_then(|l| l.room_code.clone())
                .unwrap_or_else(|| "DEFAULT".to_string()),
            allow_late_join: scene
                .meta
                .multiplayer
                .as_ref()
                .or_else(|| manifest.and_then(|m| m.multiplayer.as_ref()))
                .and_then(|mp| mp.lobby.as_ref())
                .is_none_or(|l| l.allow_late_join),
            ..NetLobbyState::default()
        };

        let mut resource_refcounts = BTreeMap::new();
        lifecycle::sync_main_resource_refcounts(
            &mut resource_refcounts,
            &scene.assets,
            &BTreeMap::new(),
        );
        let ui_config = manifest.and_then(|m| m.ui.clone()).unwrap_or_default();
        let render_profile = manifest.map(|m| m.render.profile.clone());
        let initial_session_cfg = SessionSnapshotConfig {
            manifest_gravity,
            manifest_input_map: manifest_input_map.clone(),
            render_profile: render_profile.clone(),
            ui_config: ui_config.clone(),
        };
        let initial_scene_arc = Arc::new(scene.clone());
        let initial_subscene_instances = BTreeMap::new();
        let initial_asset_refs =
            compute_asset_refs(&initial_scene_arc, &initial_subscene_instances, None);
        let initial_content_rev = compute_content_revision(
            &initial_scene_arc,
            &initial_subscene_instances,
            Some(&initial_session_cfg),
            &initial_asset_refs,
        );
        let cached_envelope = Arc::new(CachedSnapshotEnvelope {
            active_scene: initial_scene_arc,
            subscene_instances: initial_subscene_instances.clone(),
            session_config: initial_session_cfg,
            asset_refs: initial_asset_refs,
            content_revision: initial_content_rev,
        });

        let mut world = Self {
            ui_config,
            scene,
            render_profile,
            clock: SimClock {
                tick: 0,
                tick_rate,
                fixed_dt,
                sim_time: 0.0,
                time_scale: 1.0,
                paused: false,
                simulation_paused: false,
            },
            seed,
            rng: DeterministicRng::new(seed),
            entities,
            physics,
            vfx,
            terrain_grids,
            nav_grid: None,
            nav_agent_states: BTreeMap::new(),
            camera_orbit,
            script_rotated_entities: BTreeSet::new(),
            in_script_step: false,
            input,
            player_inputs: BTreeMap::new(),
            goals_reached: BTreeSet::new(),
            fired_triggers: BTreeSet::new(),
            player_vertical_vel: BTreeMap::new(),
            player_fell_out: BTreeSet::new(),
            next_event_seq: 1,
            last_script_event_seq: 0,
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
            builtin_overlay_open: false,
            was_paused_before_overlay: false,
            ui_scale_override: None,
            window_mode: manifest.map_or(WindowMode::Windowed, |m| m.window.window_mode),
            window_width: manifest.map_or(1280, |m| m.window.width),
            window_height: manifest.map_or(720, |m| m.window.height),
            manifest_render_width: manifest.and_then(|m| m.window.render_width),
            manifest_render_height: manifest.and_then(|m| m.window.render_height),
            initial_snapshot: None,
            pending_graphics_commands: Vec::new(),
            profiler,
            net_status: None,
            net_lobby: initial_net_lobby,
            in_memory_saves: BTreeMap::new(),
            project_root: None,
            save_disk_enabled: false,
            anim_graphs: BTreeMap::new(),
            anim_clip_durations: BTreeMap::new(),
            sequences: BTreeMap::new(),
            behavior_trees: BTreeMap::new(),
            dialogues: BTreeMap::new(),
            dialogue_state: crate::dialogue::DialogueRuntimeState::default(),
            camera_rig: CameraRigState::default(),
            prev_nav_obstacle_pos: BTreeMap::new(),
            prev_kinematic_pos: BTreeMap::new(),
            ui_overrides: UiRuntimeOverrides::default(),
            sprite_overrides: BTreeMap::new(),
            input_context_stack: Vec::new(),
            input_map,
            manifest_input_map,
            paused_ticks: 0,
            pending_audio_bus_volumes: Vec::new(),
            pending_audio_dsp_commands: Vec::new(),
            active_scene_path: None,
            scene_generation: 0,
            loaded_sub_scenes: BTreeMap::new(),
            scene_catalog: BTreeMap::new(),
            spritesheets: BTreeMap::new(),
            item_databases: BTreeMap::new(),
            pending_scene_transition: None,
            transition_overlay: SceneTransitionOverlay::default(),
            rumble_queue: Vec::new(),
            input_rebind_overrides: BTreeMap::new(),
            pending_rebind_action: None,
            input_hold_ticks: BTreeMap::new(),
            input_last_press_tick: BTreeMap::new(),
            input_triggered: BTreeSet::new(),
            input_just_triggered: BTreeSet::new(),
            manifest_gravity,
            storage_paths: None,
            script_engine: None,
            script_engine_factory: None,
            recording: false,
            recording_digest_version: DigestVersion::V2,
            replay_tick: 0,
            recorded_inputs: Vec::new(),
            recorded_commands: Vec::new(),
            recorded_checkpoints: Vec::new(),
            unrecorded_net_inputs: false,
            initial_replay_scene_path: None,
            initial_replay_content_hash: None,
            in_ui_click_command: false,
            last_transition_error: None,
            pending_live_patches: VecDeque::new(),
            subscene_owned_asset_keys: BTreeMap::new(),
            subscene_instances: initial_subscene_instances,
            resource_refcounts,
            dead_tombstones: BTreeMap::new(),
            tombstone_retention_ticks: DEFAULT_TOMBSTONE_RETENTION_TICKS,
            cached_envelope,
            envelope_dirty: false,
            effect_confirmation_mode: EffectConfirmationMode::Immediate,
            pending_effects: BTreeMap::new(),
            confirmed_effect_keys: BTreeSet::new(),
            confirmed_achievements: Vec::new(),
            unlocked_achievements: BTreeSet::new(),
            speculative_deleted_saves: BTreeSet::new(),
            next_effect_seq: 1,
            next_achievement_seq: 1,
        };

        // Shared two-pass entity construction in deterministic sorted entity ID order.
        let mut sorted_docs: Vec<EntityDoc> = world.scene.entities.clone();
        sorted_docs.sort_by(|a, b| a.id.cmp(&b.id));
        let mut sorted_ids = Vec::with_capacity(sorted_docs.len());
        let mut has_nav_agent = false;
        let mut max_nav_radius = 0.0_f32;
        for doc in &sorted_docs {
            if let Some(Component::NavAgent(nav)) = doc.components.get("navAgent") {
                has_nav_agent = true;
                let r = if nav.radius.is_finite() {
                    nav.radius.max(0.0)
                } else {
                    0.45
                };
                max_nav_radius = max_nav_radius.max(r);
            }
            let st = lifecycle::construct_entity_pass1(&mut world, doc, space);
            sorted_ids.push(doc.id.clone());
            world.entities.insert(doc.id.clone(), st);
        }
        lifecycle::resolve_entity_links_pass2(&mut world, &sorted_ids, true, false);
        if has_nav_agent {
            let radius = if max_nav_radius > 0.0 {
                max_nav_radius
            } else {
                0.45
            };
            world.nav_grid = Some(build_nav_grid(
                &world.scene,
                &world.entities,
                &world.terrain_grids,
                radius,
            ));
        }
        world
    }

    /// Attaches a deterministic scripting backend and initializes all scripted entities in the scene.
    pub fn attach_script_engine(
        &mut self,
        mut engine: Box<dyn ScriptEngine>,
    ) -> Result<(), String> {
        self.in_script_step = true;
        let res = engine.init_world(self);
        self.in_script_step = false;
        res?;
        self.script_engine = Some(engine);
        self.refresh_world_transforms();
        Ok(())
    }

    /// Registers a `ScriptEngineFactory` capability so transitions from script-free scenes
    /// into scripted scenes can instantiate a script engine lazily (`S1`).
    pub fn set_script_engine_factory(&mut self, factory: Arc<dyn ScriptEngineFactory>) {
        self.script_engine_factory = Some(factory);
    }

    /// Returns `true` if any alive entity in this world currently carries a `script` component.
    pub fn needs_scripts(&self) -> bool {
        self.entities
            .values()
            .any(|e| e.alive && e.components.contains_key("script"))
    }

    /// Ensures a `ScriptEngine` is attached using the configured `ScriptEngineFactory` (`S1`).
    pub fn ensure_script_engine(&mut self) -> Result<(), String> {
        if self.script_engine.is_some() {
            return Ok(());
        }
        let Some(ref factory) = self.script_engine_factory else {
            return Err("no ScriptEngineFactory configured on World".to_string());
        };
        let engine = factory.create_engine(self.project_root.as_deref())?;
        self.attach_script_engine(engine)
    }

    /// Returns the diagnostic message from the most recent failed scene transition, if any.
    pub fn last_transition_error(&self) -> Option<&str> {
        self.last_transition_error.as_deref()
    }

    /// Returns the effective gravity vector (`scene.meta.gravity` -> `manifest_gravity` -> space default).
    pub fn effective_gravity(&self) -> [f32; 3] {
        self.scene
            .meta
            .gravity
            .or(self.manifest_gravity)
            .unwrap_or(match self.scene.meta.space {
                SceneSpace::ThreeD => [0.0, -9.81, 0.0],
                SceneSpace::TwoD => [0.0, -18.0, 0.0],
            })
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

    /// Recomputes `world_transform` for every entity using cycle-safe parent-child composition
    /// and pushes world poses to physics for non-dynamic, non-controller parented colliders.
    pub fn refresh_world_transforms(&mut self) {
        self.refresh_world_transforms_inner(false);
    }

    pub(crate) fn refresh_world_transforms_inner(&mut self, sync_prev: bool) {
        let computed: BTreeMap<String, TransformDoc> = self
            .entities
            .keys()
            .map(|id| {
                (
                    id.clone(),
                    resolve_world_transform_in_map(&self.entities, id, false),
                )
            })
            .collect();
        let computed_prev: Option<BTreeMap<String, TransformDoc>> = if sync_prev {
            Some(
                self.entities
                    .keys()
                    .map(|id| {
                        (
                            id.clone(),
                            resolve_world_transform_in_map(&self.entities, id, true),
                        )
                    })
                    .collect(),
            )
        } else {
            None
        };
        let mut any_pushed = false;
        for (id, wt) in computed {
            if let Some(ent) = self.entities.get_mut(&id) {
                ent.world_transform = wt;
                if let Some(ref prev_map) = computed_prev
                    && let Some(&pwt) = prev_map.get(&id)
                {
                    ent.prev_world_transform = pwt;
                }
                let is_dynamic = matches!(
                    ent.components.get("rigidbody"),
                    Some(Component::RigidBody(rb)) if rb.kind == RigidBodyKind::Dynamic
                );
                let is_controller = ent.components.contains_key("controller");
                let has_phys = ent.components.contains_key("collider")
                    || ent.components.contains_key("rigidbody");
                if ent.parent.is_some() && has_phys && !is_dynamic && !is_controller {
                    self.physics.set_pose(&id, wt.position, wt.rotation);
                    any_pushed = true;
                }
            }
        }
        if any_pushed {
            self.physics.sync_query_pipeline();
        }
    }

    /// Configures durable per-user save storage paths independently of `project_root` (`W3`).
    pub fn set_storage_paths(&mut self, paths: StoragePaths, disk_enabled: bool) {
        self.storage_paths = Some(paths);
        self.save_disk_enabled = disk_enabled;
    }

    /// Loads all declared scene assets (`animgraph`, `sequence`, `behavior`, `dialogue`,
    /// `spritesheet`, `items`, skinned mesh clip durations) and project `scenes/**/*.scene.json`
    /// from `root`, completely independent of save-root configuration (`S2`).
    ///
    /// Returns structured errors if any declared asset or scene file fails to read or parse.
    pub fn load_project_content(&mut self, root: &Path) -> Result<ContentLoadReport, String> {
        let mut report = ContentLoadReport::default();
        self.project_root = Some(root.to_path_buf());

        let mut new_anim_graphs = Vec::new();
        let mut new_clip_durations = Vec::new();
        let mut new_sequences = Vec::new();
        let mut new_behavior_trees = Vec::new();
        let mut new_dialogues = Vec::new();
        let mut new_spritesheets = Vec::new();
        let mut new_item_databases = Vec::new();

        for (key, decl) in &self.scene.assets {
            let rel = decl.path.replace('\\', "/");
            if rel.contains("..") || Path::new(&rel).is_absolute() {
                return Err(format!(
                    "invalid asset path '{}' for {:?} asset '{}'",
                    decl.path, decl.kind, key
                ));
            }
            let full = root.join(&rel);
            match decl.kind {
                zulvox_contract::AssetKind::AnimGraph => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        format!(
                            "failed to read animgraph asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    let doc = zulvox_contract::parse_anim_graph_json(&text).map_err(|e| {
                        format!(
                            "failed to parse animgraph asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    new_anim_graphs.push((key.clone(), doc));
                }
                zulvox_contract::AssetKind::Mesh => {
                    if full.is_file() && zulvox_anim::is_skinned_gltf(&full) {
                        let asset = zulvox_anim::load_skinned_gltf(&full).map_err(|e| {
                            format!(
                                "failed to load skinned mesh '{key}' at '{}': {e}",
                                decl.path
                            )
                        })?;
                        let durs: BTreeMap<String, f32> = asset
                            .clips
                            .iter()
                            .map(|(k, c)| (k.clone(), c.duration_s))
                            .collect();
                        new_clip_durations.push((key.clone(), durs));
                    }
                }
                zulvox_contract::AssetKind::Sequence => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        format!(
                            "failed to read sequence asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    let doc = zulvox_contract::parse_sequence_json(&text).map_err(|e| {
                        format!(
                            "failed to parse sequence asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    new_sequences.push((key.clone(), doc));
                }
                zulvox_contract::AssetKind::Behavior => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        format!(
                            "failed to read behavior asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    let doc = zulvox_contract::parse_behavior_tree_json(&text).map_err(|e| {
                        format!(
                            "failed to parse behavior asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    new_behavior_trees.push((key.clone(), doc));
                }
                zulvox_contract::AssetKind::Dialogue => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        format!(
                            "failed to read dialogue asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    let doc = zulvox_contract::parse_dialogue_json(&text).map_err(|e| {
                        format!(
                            "failed to parse dialogue asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    new_dialogues.push((key.clone(), doc));
                }
                zulvox_contract::AssetKind::SpriteSheet => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        format!(
                            "failed to read spritesheet asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    let doc = zulvox_contract::parse_spritesheet_json(&text).map_err(|e| {
                        format!(
                            "failed to parse spritesheet asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    new_spritesheets.push((key.clone(), doc));
                }
                zulvox_contract::AssetKind::Items => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        format!("failed to read items asset '{key}' at '{}': {e}", decl.path)
                    })?;
                    let doc = zulvox_contract::parse_items_json(&text).map_err(|e| {
                        format!(
                            "failed to parse items asset '{key}' at '{}': {e}",
                            decl.path
                        )
                    })?;
                    new_item_databases.push((key.clone(), doc));
                }
                _ => {}
            }
        }

        let mut seen_extra_graphs = BTreeSet::new();
        for (eid, ent) in &self.entities {
            if let Some(Component::Animator(a)) = ent.components.get("animator")
                && let Some(ref gpath) = a.graph
                && !self.anim_graphs.contains_key(gpath)
                && !new_anim_graphs.iter().any(|(k, _)| k == gpath)
                && seen_extra_graphs.insert(gpath.clone())
            {
                let rel = gpath.replace('\\', "/");
                if rel.contains("..") || Path::new(&rel).is_absolute() {
                    return Err(format!(
                        "invalid animator.graph path '{gpath}' on entity '{eid}'"
                    ));
                }
                let full = root.join(&rel);
                let text = fs::read_to_string(&full).map_err(|e| {
                    format!("failed to read animator.graph '{gpath}' on entity '{eid}': {e}")
                })?;
                let doc = zulvox_contract::parse_anim_graph_json(&text).map_err(|e| {
                    format!("failed to parse animator.graph '{gpath}' on entity '{eid}': {e}")
                })?;
                new_anim_graphs.push((gpath.clone(), doc));
            }
        }

        let mut scene_files = Vec::new();
        collect_scene_files(root, &root.join("scenes"), &mut scene_files);
        let mut new_scenes = Vec::with_capacity(scene_files.len());
        for (rel, full_path) in scene_files {
            let text = fs::read_to_string(&full_path)
                .map_err(|e| format!("failed to read scene '{rel}': {e}"))?;
            let doc = zulvox_contract::parse_scene_json(&text)
                .map_err(|e| format!("failed to parse scene '{rel}': {e}"))?;
            new_scenes.push((rel, doc));
        }

        for (k, d) in new_anim_graphs {
            self.anim_graphs.insert(k, d);
            report.anim_graphs_loaded += 1;
        }
        for (k, d) in new_clip_durations {
            self.anim_clip_durations.insert(k, d);
            report.anim_clip_durations_loaded += 1;
        }
        for (k, d) in new_sequences {
            self.sequences.insert(k, d);
            report.sequences_loaded += 1;
        }
        for (k, d) in new_behavior_trees {
            self.behavior_trees.insert(k, d);
            report.behavior_trees_loaded += 1;
        }
        for (k, d) in new_dialogues {
            self.dialogues.insert(k, d);
            report.dialogues_loaded += 1;
        }
        if self.dialogue_state.active_dialogue.is_none() {
            let auto_id = self
                .entities
                .values()
                .find_map(|e| match e.components.get("dialogue") {
                    Some(Component::Dialogue(d)) if e.alive && d.enabled && d.auto_start => {
                        Some(d.graph.clone())
                    }
                    _ => None,
                });
            if let Some(gid) = auto_id {
                self.dialogue_start(&gid);
            }
        }
        for (k, d) in new_spritesheets {
            self.register_spritesheet(k, d);
            report.spritesheets_loaded += 1;
        }
        for (k, d) in new_item_databases {
            self.register_item_database(k, d);
            report.item_databases_loaded += 1;
        }
        for (rel, doc) in new_scenes {
            self.scene_catalog.insert(rel, doc);
            report.scenes_loaded += 1;
        }
        self.refresh_snapshot_envelope_cache();

        Ok(report)
    }

    pub fn set_project_save_root(&mut self, root: Option<PathBuf>, disk_enabled: bool) {
        if let Some(ref r) = root {
            self.load_anim_graphs_from_root(r);
            self.load_sequences_from_root(r);
            self.load_behavior_trees_from_root(r);
            self.load_dialogues_from_root(r);
            self.load_spritesheets_from_root(r);
            self.load_item_databases_from_root(r);
            self.load_scene_catalog_from_root(r);
            let app_id = r
                .join("zulvox.project.json")
                .is_file()
                .then(|| fs::read_to_string(r.join("zulvox.project.json")).ok())
                .flatten()
                .and_then(|raw| zulvox_contract::parse_manifest_json(&raw).ok())
                .map(|m| m.application.id)
                .filter(|id| zulvox_contract::storage::validate_application_id(id).is_ok())
                .unwrap_or_else(|| DEFAULT_APPLICATION_ID.to_string());
            self.storage_paths = StoragePaths::for_dev_project(r, &app_id, None).ok();
        } else {
            self.storage_paths = None;
        }
        self.project_root = root;
        self.save_disk_enabled = disk_enabled;
        self.refresh_snapshot_envelope_cache();
    }

    pub fn set_active_scene_path(&mut self, path: impl Into<String>) {
        self.active_scene_path = Some(normalize_scene_path(&path.into()));
    }

    pub fn register_scene(&mut self, rel_path: impl Into<String>, doc: SceneDocument) {
        self.scene_catalog
            .insert(normalize_scene_path(&rel_path.into()), doc);
    }

    pub fn register_spritesheet(&mut self, key: String, doc: zulvox_contract::SpriteSheetDocument) {
        for ent in self.entities.values_mut() {
            if let Some(Component::SpriteAnimator(sa)) = ent.components.get("spriteAnimator")
                && sa.sheet == key
            {
                ent.sprite_anim_state =
                    Some(crate::spritesheet::init_sprite_anim_state(sa, Some(&doc)));
            }
        }
        self.spritesheets.insert(key, doc);
    }

    /// Loads `spritesheet` (`*.spritesheet.json`) assets declared in `scene.assets` from `root`.
    pub fn load_spritesheets_from_root(&mut self, root: &std::path::Path) {
        let mut loaded = Vec::new();
        for (key, decl) in &self.scene.assets {
            if decl.kind == zulvox_contract::AssetKind::SpriteSheet {
                let path = root.join(&decl.path);
                if let Ok(text) = fs::read_to_string(&path)
                    && let Ok(doc) = zulvox_contract::parse_spritesheet_json(&text)
                {
                    loaded.push((key.clone(), doc));
                }
            }
        }
        for (k, d) in loaded {
            self.register_spritesheet(k, d);
        }
    }

    /// Registers an [`ItemDatabaseDocument`](zulvox_contract::ItemDatabaseDocument) and syncs
    /// equipment sockets and optional initial loot rolls for entities referencing `key` (`v3.2.0`).
    pub fn register_item_database(
        &mut self,
        key: String,
        doc: zulvox_contract::ItemDatabaseDocument,
    ) {
        self.item_databases.insert(key.clone(), doc);
        let owners: Vec<(String, Option<String>)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                let inv = e.inventory_state.as_ref()?;
                if inv.database != key {
                    return None;
                }
                let table = match e.components.get("inventory") {
                    Some(Component::Inventory(c)) if inv.items.is_empty() => c.loot_table.clone(),
                    _ => None,
                };
                Some((id.clone(), table))
            })
            .collect();
        for (eid, initial_table) in owners {
            if let Some(table_id) = initial_table {
                self.inventory_roll_loot(&eid, &table_id, 0);
            }
            self.sync_equipment_sockets(&eid);
        }
    }

    /// Loads `items` (`*.items.json`) assets declared in `scene.assets` from `root`.
    pub fn load_item_databases_from_root(&mut self, root: &std::path::Path) {
        let mut loaded = Vec::new();
        for (key, decl) in &self.scene.assets {
            if decl.kind == zulvox_contract::AssetKind::Items {
                let path = root.join(&decl.path);
                if let Ok(text) = fs::read_to_string(&path)
                    && let Ok(doc) = zulvox_contract::parse_items_json(&text)
                {
                    loaded.push((key.clone(), doc));
                }
            }
        }
        for (k, d) in loaded {
            self.register_item_database(k, d);
        }
    }

    fn primary_inventory_owner(&self) -> Option<String> {
        if self
            .entities
            .get("player")
            .is_some_and(|e| e.alive && e.inventory_state.is_some())
        {
            return Some("player".to_string());
        }
        self.entities
            .iter()
            .find_map(|(id, e)| (e.alive && e.inventory_state.is_some()).then_some(id.clone()))
    }

    fn primary_stats_owner(&self) -> Option<String> {
        if self
            .entities
            .get("player")
            .is_some_and(|e| e.alive && e.stats_state.is_some())
        {
            return Some("player".to_string());
        }
        self.entities
            .iter()
            .find_map(|(id, e)| (e.alive && e.stats_state.is_some()).then_some(id.clone()))
    }

    fn inventory_item_counts_map(&self, owner: &str) -> BTreeMap<String, u32> {
        let mut counts = BTreeMap::new();
        if let Some(inv) = self
            .entities
            .get(owner)
            .and_then(|e| e.inventory_state.as_ref())
        {
            for stack in &inv.items {
                *counts.entry(stack.item.clone()).or_insert(0) += stack.count;
            }
        }
        counts
    }

    /// Synchronizes `{owner_id}::equip_{slot}` `BoneSocket` attachment entities for equipped gear.
    pub fn sync_equipment_sockets(&mut self, owner_id: &str) {
        let Some((db_key, equipped)) = self
            .entities
            .get(owner_id)
            .and_then(|e| e.inventory_state.as_ref())
            .map(|i| (i.database.clone(), i.equipped.clone()))
        else {
            return;
        };
        let prefix = format!("{owner_id}::equip_");
        let existing_keys: Vec<String> = self
            .entities
            .keys()
            .filter(|k| k.starts_with(&prefix))
            .cloned()
            .collect();
        let mut desired: BTreeMap<String, zulvox_contract::EntityDoc> = BTreeMap::new();
        if let Some(db) = self.item_databases.get(&db_key) {
            for (slot, item_id) in &equipped {
                let Some(def) = db.items.iter().find(|i| &i.id == item_id) else {
                    continue;
                };
                if def.mesh_asset.is_none() && def.sprite_asset.is_none() {
                    continue;
                }
                let eq_id = format!("{prefix}{slot}");
                let mut doc = EntityDoc::new(&eq_id, format!("Equip {slot}")).with_component(
                    Component::BoneSocket(zulvox_contract::BoneSocketComponent {
                        target_entity: owner_id.to_string(),
                        bone: slot.clone(),
                        offset: [0.0; 3],
                        rotation_euler_deg: [0.0; 3],
                        scale: [0.35, 0.35, 0.35],
                        enabled: true,
                    }),
                );
                if let Some(ref mesh) = def.mesh_asset {
                    doc = doc.with_component(Component::Mesh(zulvox_contract::MeshComponent {
                        asset: mesh.clone(),
                        material: None,
                        color: Some("#fbbf24".to_string()),
                        cast_shadow: true,
                        receive_shadow: true,
                        shader: None,
                        shader_params: BTreeMap::new(),
                        albedo_map: None,
                        normal_map: None,
                        metallic_roughness_map: None,
                        emissive_map: None,
                        ao_map: None,
                        metallic: None,
                        roughness: None,
                        normal_scale: None,
                        emissive: Some("#f59e0b".to_string()),
                        emissive_strength: Some(1.6),
                        alpha_mode: None,
                        alpha_cutoff: None,
                        opacity: None,
                        transmission: None,
                        ior: None,
                        double_sided: None,
                        outline: None,
                    }));
                } else if let Some(ref spr) = def.sprite_asset {
                    doc = doc.with_component(Component::Sprite(zulvox_contract::SpriteComponent {
                        asset: Some(spr.clone()),
                        color: None,
                        size: [0.5, 0.5],
                        pixels_per_unit: None,
                        anchor: [0.5, 0.5],
                        sort_layer: 0,
                        order: 0,
                        flip_x: false,
                        flip_y: false,
                        opacity: 1.0,
                        visible: true,
                        normal_map: None,
                        lit: false,
                        occluder: false,
                        outline: None,
                        ..Default::default()
                    }));
                }
                desired.insert(eq_id, doc);
            }
        }
        for old_id in existing_keys {
            if !desired.contains_key(&old_id) {
                let _ = self.despawn_entity(&old_id);
            }
        }
        for (eq_id, doc) in desired {
            if let Some(ent) = self.entities.get_mut(&eq_id) {
                ent.alive = true;
                ent.visible = true;
                ent.components = doc.components.0;
            } else {
                let _ = self.spawn_entity(doc);
            }
        }
    }

    pub fn combat_get_stats_json(&self, id: &str) -> Option<String> {
        let st = self.entities.get(id)?.stats_state.as_ref()?;
        serde_json::to_string(st).ok()
    }

    pub fn combat_get_stat(&self, id: &str, key: &str) -> Option<f32> {
        let ent = self.entities.get(id)?;
        let st = ent.stats_state.as_ref()?;
        let eq_bonus = ent
            .inventory_state
            .as_ref()
            .map(|inv| inv.stat_bonus(key, self.item_databases.get(&inv.database)))
            .unwrap_or(0.0);
        Some(st.effective_stat(key, eq_bonus))
    }

    pub fn combat_apply_damage(
        &mut self,
        id: &str,
        amount: f32,
        knockback: Option<[f32; 3]>,
        hit_id: Option<&str>,
        effect: Option<&zulvox_contract::StatusEffectSpec>,
    ) -> bool {
        if !amount.is_finite() || amount < 0.0 {
            return false;
        }
        let Some((dmg_mult, i_frames_s, hr_str, shake_str, died, applied_dmg)) = (|| {
            let ent = self.entities.get_mut(id)?;
            if !ent.alive {
                return None;
            }
            let (dmg_mult, i_frames_s) = match ent.components.get("hurtbox") {
                Some(Component::Hurtbox(hb)) if hb.enabled => (hb.damage_multiplier, hb.i_frames_s),
                Some(Component::Hurtbox(_)) => return None,
                _ => (1.0, 0.0),
            };
            let cb = ent
                .combat_state
                .get_or_insert_with(crate::combat::CombatRuntimeState::default);
            if cb.i_frame_timer_s > 0.0 {
                return None;
            }
            if let Some(hid) = hit_id
                && !hid.is_empty()
                && !cb.record_hit(hid)
            {
                return None;
            }
            let applied_dmg = (amount * dmg_mult).max(0.0);
            let mut died = false;
            let mut hr_str = 0.0f32;
            let mut shake_str = 0.0f32;
            if let Some(ref mut st) = ent.stats_state {
                st.hp = (st.hp - applied_dmg).max(0.0);
                died = st.hp <= 0.0;
                hr_str = st.hit_reaction_strength;
                shake_str = st.camera_shake_on_hit;
                if let Some(eff) = effect {
                    st.apply_effect(eff);
                }
            }
            if i_frames_s > 0.0 {
                cb.i_frame_timer_s = i_frames_s;
            }
            Some((dmg_mult, i_frames_s, hr_str, shake_str, died, applied_dmg))
        })() else {
            return false;
        };
        let _ = (dmg_mult, i_frames_s);
        if let Some(kb) = knockback {
            let clean_kb = scrub_vec3(kb).0;
            if self
                .entities
                .get(id)
                .is_some_and(|e| e.components.contains_key("controller"))
            {
                if let Some(ent) = self.entities.get_mut(id) {
                    ent.linear_velocity[0] += clean_kb[0];
                    ent.linear_velocity[1] += clean_kb[1];
                    ent.linear_velocity[2] += clean_kb[2];
                }
                let cur_vy = self.player_vertical_vel.get(id).copied().unwrap_or(0.0);
                self.player_vertical_vel
                    .insert(id.to_string(), cur_vy + clean_kb[1]);
            } else {
                let _ = self.physics.apply_impulse(id, clean_kb);
            }
            if hr_str > 0.0 {
                let imp = [
                    clean_kb[0] * hr_str * 0.25,
                    clean_kb[1] * hr_str * 0.25,
                    clean_kb[2] * hr_str * 0.25,
                ];
                let _ = self.trigger_hit_reaction(id, imp, 0.3);
            }
        } else if hr_str > 0.0 {
            let _ = self.trigger_hit_reaction(id, [0.0, 0.0, -hr_str], 0.3);
        }
        if shake_str > 0.0 {
            let _ = self.camera_shake(shake_str, 0.25);
        }
        self.emit_event(
            "combat-hit",
            None,
            Some(id.to_string()),
            serde_json::json!({ "damage": applied_dmg, "hitId": hit_id }),
        );
        if died {
            let destroy = self
                .entities
                .get(id)
                .and_then(|e| e.stats_state.as_ref())
                .is_some_and(|s| s.destroy_on_zero_hp);
            self.emit_event(
                "entity-died",
                None,
                Some(id.to_string()),
                serde_json::json!({ "entityId": id }),
            );
            if destroy {
                let _ = self.despawn_entity(id);
            }
        }
        self.state_revision += 1;
        true
    }

    pub fn combat_heal(&mut self, id: &str, amount: f32) -> bool {
        if !amount.is_finite() || amount < 0.0 {
            return false;
        }
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut st) = ent.stats_state else {
            return false;
        };
        st.hp = (st.hp + amount).clamp(0.0, st.max_hp.max(0.0));
        self.state_revision += 1;
        true
    }

    pub fn combat_apply_effect(
        &mut self,
        id: &str,
        spec: &zulvox_contract::StatusEffectSpec,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut st) = ent.stats_state else {
            return false;
        };
        st.apply_effect(spec);
        self.state_revision += 1;
        true
    }

    pub fn combat_set_hitbox_active(&mut self, id: &str, active: bool) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if let Some(Component::Hitbox(hb)) = ent.components.get_mut("hitbox") {
            hb.active = active;
            self.state_revision += 1;
            return true;
        }
        false
    }

    pub fn force_volume_set_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if let Some(Component::ForceVolume(fv)) = ent.components.get_mut("forceVolume") {
            fv.enabled = enabled;
            self.state_revision += 1;
            return true;
        }
        false
    }

    pub fn inventory_add(&mut self, id: &str, item_id: &str, count: u32) -> u32 {
        let db_key = match self
            .entities
            .get(id)
            .and_then(|e| e.inventory_state.as_ref())
        {
            Some(inv) => inv.database.clone(),
            None => return 0,
        };
        let db = self.item_databases.get(&db_key).cloned();
        let added = match self
            .entities
            .get_mut(id)
            .and_then(|e| e.inventory_state.as_mut())
        {
            Some(inv) => inv.add(item_id, count, db.as_ref()),
            None => return 0,
        };
        if added > 0 {
            self.emit_event(
                "inventory-added",
                None,
                Some(id.to_string()),
                serde_json::json!({ "item": item_id, "count": added }),
            );
            self.state_revision += 1;
        }
        added
    }

    pub fn inventory_remove(&mut self, id: &str, item_id: &str, count: u32) -> u32 {
        let removed = match self
            .entities
            .get_mut(id)
            .and_then(|e| e.inventory_state.as_mut())
        {
            Some(inv) => inv.remove(item_id, count),
            None => return 0,
        };
        if removed > 0 {
            self.emit_event(
                "inventory-removed",
                None,
                Some(id.to_string()),
                serde_json::json!({ "item": item_id, "count": removed }),
            );
            self.state_revision += 1;
        }
        removed
    }

    pub fn inventory_count(&self, id: &str, item_id: &str) -> u32 {
        self.entities
            .get(id)
            .and_then(|e| e.inventory_state.as_ref())
            .map(|inv| inv.count(item_id))
            .unwrap_or(0)
    }

    pub fn inventory_equip(&mut self, id: &str, slot: &str, item_id: &str) -> bool {
        if slot.trim().is_empty() || item_id.trim().is_empty() {
            return false;
        }
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut inv) = ent.inventory_state else {
            return false;
        };
        inv.equipped.insert(slot.to_string(), item_id.to_string());
        self.sync_equipment_sockets(id);
        self.state_revision += 1;
        true
    }

    pub fn inventory_unequip(&mut self, id: &str, slot: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut inv) = ent.inventory_state else {
            return false;
        };
        let removed = inv.equipped.remove(slot).is_some();
        if removed {
            self.sync_equipment_sockets(id);
            self.state_revision += 1;
        }
        removed
    }

    pub fn inventory_roll_loot(
        &mut self,
        id: &str,
        table_id: &str,
        seed_offset: u64,
    ) -> Vec<zulvox_contract::InventoryStack> {
        let db_key = match self
            .entities
            .get(id)
            .and_then(|e| e.inventory_state.as_ref())
        {
            Some(inv) => inv.database.clone(),
            None => return Vec::new(),
        };
        let Some(db) = self.item_databases.get(&db_key).cloned() else {
            return Vec::new();
        };
        let rolled = crate::inventory::roll_loot_table(
            &db,
            table_id,
            &self.rng,
            &format!("loot:{id}:{table_id}"),
            self.clock.tick.wrapping_add(seed_offset),
        );
        if let Some(inv) = self
            .entities
            .get_mut(id)
            .and_then(|e| e.inventory_state.as_mut())
        {
            for st in &rolled {
                inv.add(&st.item, st.count, Some(&db));
            }
        }
        if !rolled.is_empty() {
            self.state_revision += 1;
        }
        rolled
    }

    pub fn inventory_list_json(&self, id: &str) -> String {
        let items = self
            .entities
            .get(id)
            .and_then(|e| e.inventory_state.as_ref())
            .map(|inv| inv.items.as_slice())
            .unwrap_or(&[]);
        serde_json::to_string(items).unwrap_or_else(|_| "[]".to_string())
    }

    pub fn vehicle_set_controls(
        &mut self,
        id: &str,
        throttle: f32,
        steer: f32,
        brake: f32,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut vs) = ent.vehicle_state else {
            return false;
        };
        vs.throttle = if throttle.is_finite() {
            throttle.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        vs.steer = if steer.is_finite() {
            steer.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        vs.brake = if brake.is_finite() {
            brake.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.state_revision += 1;
        true
    }

    pub fn vehicle_state_json(&self, id: &str) -> Option<String> {
        let vs = self.entities.get(id)?.vehicle_state.as_ref()?;
        serde_json::to_string(vs).ok()
    }

    pub fn destructible_damage(&mut self, id: &str, amount: f32) -> bool {
        if !amount.is_finite() || amount < 0.0 {
            return false;
        }
        let should_shatter = {
            let Some(ent) = self.entities.get_mut(id) else {
                return false;
            };
            if !ent.alive {
                return false;
            }
            let Some(ref mut ds) = ent.destructible_state else {
                return false;
            };
            if ds.broken {
                return false;
            }
            ds.hp = (ds.hp - amount).max(0.0);
            if ds.hp <= 0.0 {
                ds.broken = true;
                true
            } else {
                false
            }
        };
        if should_shatter {
            self.shatter_destructible(id);
        }
        self.state_revision += 1;
        true
    }

    fn shatter_destructible(&mut self, id: &str) {
        let Some((pos, comp)) =
            self.entities
                .get(id)
                .and_then(|e| match e.components.get("destructible") {
                    Some(Component::Destructible(d)) => {
                        Some((e.world_transform.position, d.clone()))
                    }
                    _ => None,
                })
        else {
            return;
        };
        if let Some(ent) = self.entities.get_mut(id) {
            ent.visible = false;
            ent.collider_enabled = false;
        }
        let _ = self.physics.set_collider_enabled(id, false);
        let shard_asset = comp
            .shard_mesh
            .clone()
            .unwrap_or_else(|| "builtin:box".to_string());
        let shard_color = comp
            .shard_color
            .clone()
            .unwrap_or_else(|| "#94a3b8".to_string());
        let count = comp.shard_count.min(32);
        let shard_rng = DeterministicRng::new(self.seed ^ comp.seed);
        for i in 0..count {
            let angle = (i as f32 / count.max(1) as f32) * std::f32::consts::TAU
                + shard_rng.next_f32(&format!("shard:{id}:{i}"), self.clock.tick, 0) * 0.6;
            let elev =
                0.55 + shard_rng.next_f32(&format!("shard:{id}:{i}"), self.clock.tick, 1) * 0.6;
            let vx = angle.cos() * comp.shard_impulse;
            let vy = elev * comp.shard_impulse;
            let vz = angle.sin() * comp.shard_impulse;
            let shard_id = format!("{id}::shard_{i}");
            let mut sdoc = EntityDoc::new(&shard_id, format!("Shard {i}")).with_position([
                pos[0] + angle.cos() * 0.15,
                pos[1] + 0.15,
                pos[2] + angle.sin() * 0.15,
            ]);
            sdoc.transform.scale = [0.22, 0.22, 0.22];
            if self.scene.meta.space == SceneSpace::TwoD {
                sdoc = sdoc.with_component(Component::Sprite(zulvox_contract::SpriteComponent {
                    asset: None,
                    color: Some(shard_color.clone()),
                    size: [0.24, 0.24],
                    pixels_per_unit: None,
                    anchor: [0.5, 0.5],
                    sort_layer: 0,
                    order: 0,
                    flip_x: false,
                    flip_y: false,
                    opacity: 1.0,
                    visible: true,
                    normal_map: None,
                    lit: false,
                    occluder: false,
                    outline: None,
                    ..Default::default()
                }));
            } else {
                sdoc = sdoc.with_component(Component::Mesh(zulvox_contract::MeshComponent {
                    asset: shard_asset.clone(),
                    material: None,
                    color: Some(shard_color.clone()),
                    cast_shadow: true,
                    receive_shadow: true,
                    shader: None,
                    shader_params: BTreeMap::new(),
                    albedo_map: None,
                    normal_map: None,
                    metallic_roughness_map: None,
                    emissive_map: None,
                    ao_map: None,
                    metallic: None,
                    roughness: None,
                    normal_scale: None,
                    emissive: None,
                    emissive_strength: None,
                    alpha_mode: None,
                    alpha_cutoff: None,
                    opacity: None,
                    transmission: None,
                    ior: None,
                    double_sided: None,
                    outline: None,
                }));
            }
            if self.spawn_entity(sdoc).is_ok()
                && let Some(se) = self.entities.get_mut(&shard_id)
            {
                se.linear_velocity = [
                    vx,
                    vy,
                    if self.scene.meta.space == SceneSpace::TwoD {
                        0.0
                    } else {
                        vz
                    },
                ];
                se.shard_ttl_s = Some(comp.shard_lifetime_s.max(0.25));
            }
        }
        let mut drops = Vec::new();
        if let (Some(db_key), Some(table_id)) =
            (comp.loot_database.as_ref(), comp.loot_table.as_ref())
            && let Some(db) = self.item_databases.get(db_key).cloned()
        {
            drops = crate::inventory::roll_loot_table(
                &db,
                table_id,
                &shard_rng,
                &format!("drop:{id}"),
                self.clock.tick,
            );
            if let Some(owner) = self.primary_inventory_owner()
                && let Some(inv) = self
                    .entities
                    .get_mut(&owner)
                    .and_then(|e| e.inventory_state.as_mut())
            {
                for st in &drops {
                    inv.add(&st.item, st.count, Some(&db));
                }
            }
        }
        self.emit_event(
            "destructible-broken",
            Some(id.to_string()),
            None,
            serde_json::json!({ "entityId": id, "shards": count, "loot": drops }),
        );
    }

    fn step_force_volumes(&mut self, dt: f32) {
        let volumes: Vec<(String, [f32; 3], zulvox_contract::ForceVolumeComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                match e.components.get("forceVolume") {
                    Some(Component::ForceVolume(fv)) if fv.enabled => {
                        Some((id.clone(), e.world_transform.position, fv.clone()))
                    }
                    _ => None,
                }
            })
            .collect();
        if volumes.is_empty() {
            return;
        }
        let targets: Vec<(String, [f32; 3], [f32; 3], bool)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive || e.components.contains_key("forceVolume") {
                    return None;
                }
                let is_ctrl = e.components.contains_key("controller");
                let is_dyn = matches!(
                    e.components.get("rigidbody"),
                    Some(Component::RigidBody(rb)) if rb.kind == zulvox_contract::RigidBodyKind::Dynamic
                );
                if !is_ctrl && !is_dyn {
                    return None;
                }
                Some((id.clone(), e.world_transform.position, e.linear_velocity, is_ctrl))
            })
            .collect();
        let mut jump_events = Vec::new();
        for (vid, vpos, fv) in &volumes {
            for (tid, tpos, tvel, is_ctrl) in &targets {
                if !crate::vehicle_destructible::point_in_force_volume(*tpos, *vpos, fv) {
                    continue;
                }
                let jp_ready = fv.kind == zulvox_contract::ForceVolumeKind::JumpPad
                    && tvel[1] < fv.force[1] * 0.5;
                let (dv, fired) = crate::vehicle_destructible::force_volume_delta_v(
                    *tpos, *tvel, *vpos, fv, dt, jp_ready,
                );
                if *is_ctrl {
                    if let Some(ent) = self.entities.get_mut(tid) {
                        ent.linear_velocity[0] += dv[0];
                        ent.linear_velocity[1] += dv[1];
                        ent.linear_velocity[2] += dv[2];
                        ent.transform.position[0] += dv[0] * dt;
                        ent.transform.position[1] += dv[1] * dt;
                        ent.transform.position[2] += dv[2] * dt;
                    }
                    let vy = self.player_vertical_vel.get(tid).copied().unwrap_or(0.0);
                    self.player_vertical_vel.insert(tid.clone(), vy + dv[1]);
                } else {
                    let next_vel = [tvel[0] + dv[0], tvel[1] + dv[1], tvel[2] + dv[2]];
                    let _ = self.physics.set_linear_velocity(tid, next_vel);
                    if let Some(ent) = self.entities.get_mut(tid) {
                        ent.linear_velocity = next_vel;
                    }
                }
                if fired {
                    jump_events.push((vid.clone(), tid.clone()));
                }
            }
        }
        for (vid, tid) in jump_events {
            self.emit_event(
                "force-volume-impulse",
                Some(vid),
                Some(tid),
                serde_json::json!({}),
            );
        }
    }

    fn step_vehicles(&mut self, dt: f32) {
        let veh_ids: Vec<(String, zulvox_contract::VehicleComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                match e.components.get("vehicle") {
                    Some(Component::Vehicle(v)) if v.enabled => Some((id.clone(), v.clone())),
                    _ => None,
                }
            })
            .collect();
        for (vid, cfg) in veh_ids {
            let (mut pos, rot, mut throttle, mut steer, mut brake, mut speed) = {
                let Some(ent) = self.entities.get(&vid) else {
                    continue;
                };
                let vs = ent.vehicle_state.as_ref();
                (
                    ent.transform.position,
                    ent.transform.rotation,
                    vs.map(|s| s.throttle).unwrap_or(0.0),
                    vs.map(|s| s.steer).unwrap_or(0.0),
                    vs.map(|s| s.brake).unwrap_or(0.0),
                    vs.map(|s| s.speed).unwrap_or(0.0),
                )
            };
            if cfg.driver_controlled {
                let mv = if self.is_action_allowed_in_context("move") {
                    self.player_input(0).axis("move")
                } else {
                    [0.0, 0.0]
                };
                if mv[0].abs() > 1e-4 || mv[1].abs() > 1e-4 {
                    throttle = mv[1].clamp(-1.0, 1.0);
                    steer = mv[0].clamp(-1.0, 1.0);
                    brake = 0.0;
                }
            }
            let mut yaw = crate::vehicle_destructible::quat_yaw(rot);
            let mut grounded_wheels = 0u32;
            let mut avg_ground_y = 0.0f32;
            let mut compressions = vec![0.0f32; cfg.wheels.len()];
            let sin_y = yaw.sin();
            let cos_y = yaw.cos();
            for (wi, w) in cfg.wheels.iter().enumerate() {
                let wx = pos[0] + w.offset[0] * cos_y + w.offset[2] * sin_y;
                let wy = pos[1] + w.offset[1];
                let wz = pos[2] - w.offset[0] * sin_y + w.offset[2] * cos_y;
                let max_d = (w.rest_length + w.radius).max(0.05);
                if let Some(hit) =
                    self.physics
                        .raycast_solid([wx, wy, wz], [0.0, -1.0, 0.0], max_d, Some(&vid))
                {
                    let comp = ((max_d - hit.distance) / max_d).clamp(0.0, 1.0);
                    compressions[wi] = comp;
                    avg_ground_y += hit.point[1] + w.rest_length + w.radius;
                    grounded_wheels += 1;
                }
            }
            if grounded_wheels > 0 {
                let target_y = avg_ground_y / grounded_wheels as f32;
                let err = target_y - pos[1];
                pos[1] += err * (cfg.suspension_stiffness * 0.08 * dt).clamp(0.0, 0.6);
            }
            let accel = throttle * cfg.engine_force - speed.signum() * brake * cfg.brake_force;
            speed = (speed + accel * dt).clamp(-cfg.max_speed * 0.5, cfg.max_speed);
            if throttle.abs() < 1e-3 && brake < 1e-3 {
                speed *= (1.0 - 2.5 * dt).max(0.0);
            }
            let steer_rad = steer * cfg.max_steer_deg.to_radians();
            yaw += steer_rad * (speed / cfg.max_speed.max(1.0)) * dt * 2.4;
            let fwd = [-yaw.sin(), 0.0, -yaw.cos()];
            let vel = [fwd[0] * speed, 0.0, fwd[2] * speed];
            pos[0] += vel[0] * dt;
            pos[2] += vel[2] * dt;
            let next_rot = crate::vehicle_destructible::yaw_to_quat(yaw);
            self.physics.set_pose(&vid, pos, next_rot);
            if let Some(ent) = self.entities.get_mut(&vid) {
                ent.transform.position = pos;
                ent.transform.rotation = next_rot;
                ent.linear_velocity = vel;
                ent.grounded = grounded_wheels > 0;
                ent.vehicle_state = Some(crate::vehicle_destructible::VehicleRuntimeState {
                    throttle,
                    steer,
                    brake,
                    speed,
                    grounded_wheels,
                    wheel_compressions: compressions,
                });
            }
        }
    }

    fn step_combat_and_destructibles(&mut self, dt: f32) {
        let mut died_ids = Vec::new();
        let mut expired_shard_ids = Vec::new();
        let all_ids: Vec<String> = self.entities.keys().cloned().collect();
        for id in &all_ids {
            let Some(ent) = self.entities.get_mut(id) else {
                continue;
            };
            if !ent.alive {
                continue;
            }
            if let Some(ref mut ttl) = ent.shard_ttl_s {
                ent.linear_velocity[1] -= 9.81 * dt;
                ent.transform.position[0] += ent.linear_velocity[0] * dt;
                ent.transform.position[1] += ent.linear_velocity[1] * dt;
                ent.transform.position[2] += ent.linear_velocity[2] * dt;
                *ttl -= dt;
                if *ttl <= 0.0 {
                    expired_shard_ids.push(id.clone());
                }
                continue;
            }
            if let Some(ref mut cb) = ent.combat_state
                && cb.i_frame_timer_s > 0.0
            {
                cb.i_frame_timer_s = (cb.i_frame_timer_s - dt).max(0.0);
            }
            if let Some(ref mut st) = ent.stats_state
                && !st.active_effects.is_empty()
            {
                let (_, died) = st.step_effects(dt);
                if died && st.destroy_on_zero_hp {
                    died_ids.push(id.clone());
                }
            }
        }
        for sid in expired_shard_ids {
            let _ = self.despawn_entity(&sid);
        }
        for did in died_ids {
            self.emit_event(
                "entity-died",
                None,
                Some(did.clone()),
                serde_json::json!({ "entityId": did }),
            );
            let _ = self.despawn_entity(&did);
        }

        let hitboxes: Vec<(String, [f32; 3], zulvox_contract::HitboxComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                match e.components.get("hitbox") {
                    Some(Component::Hitbox(hb)) if hb.active => {
                        Some((id.clone(), e.world_transform.position, hb.clone()))
                    }
                    _ => None,
                }
            })
            .collect();
        if hitboxes.is_empty() {
            return;
        }
        let hurtboxes: Vec<(String, [f32; 3], zulvox_contract::HurtboxComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                match e.components.get("hurtbox") {
                    Some(Component::Hurtbox(hb)) if hb.enabled => {
                        Some((id.clone(), e.world_transform.position, hb.clone()))
                    }
                    _ => None,
                }
            })
            .collect();
        let destructibles: Vec<(String, [f32; 3])> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                let ds = e.destructible_state.as_ref()?;
                (!ds.broken).then_some((id.clone(), e.world_transform.position))
            })
            .collect();

        let mut pending_hits = Vec::new();
        let mut pending_destr = Vec::new();
        for (aid, apos, hb) in &hitboxes {
            for (did, dpos, hurt) in &hurtboxes {
                if aid == did || !crate::combat::can_hit(hb, hurt) {
                    continue;
                }
                if crate::combat::combat_volumes_overlap(
                    *apos,
                    hb.shape,
                    hb.extents,
                    hb.radius,
                    hb.offset,
                    *dpos,
                    hurt.shape,
                    hurt.extents,
                    hurt.radius,
                    hurt.offset,
                ) {
                    pending_hits.push((
                        did.clone(),
                        hb.damage,
                        hb.knockback,
                        hb.hit_id.clone(),
                        hb.status_effect.clone(),
                    ));
                }
            }
            for (did, dpos) in &destructibles {
                if aid == did {
                    continue;
                }
                if crate::combat::combat_volumes_overlap(
                    *apos,
                    hb.shape,
                    hb.extents,
                    hb.radius,
                    hb.offset,
                    *dpos,
                    zulvox_contract::CombatBoxShape::Box,
                    [0.6, 0.6, 0.6],
                    0.6,
                    [0.0; 3],
                ) {
                    pending_destr.push((did.clone(), hb.damage));
                }
            }
        }
        for (did, dmg, kb, hid, eff) in pending_hits {
            let _ = self.combat_apply_damage(&did, dmg, Some(kb), hid.as_deref(), eff.as_ref());
        }
        for (did, dmg) in pending_destr {
            let _ = self.destructible_damage(&did, dmg);
        }
    }

    /// Scans `root/scenes/**/*.scene.json` and registers parsed scenes in `self.scene_catalog`.
    pub fn load_scene_catalog_from_root(&mut self, root: &std::path::Path) {
        let mut files = Vec::new();
        collect_scene_files(root, &root.join("scenes"), &mut files);
        for (rel, full_path) in files {
            if let Ok(text) = fs::read_to_string(&full_path)
                && let Ok(doc) = zulvox_contract::parse_scene_json(&text)
            {
                self.scene_catalog.insert(rel, doc);
            }
        }
    }

    fn resolve_scene_doc(&mut self, scene_path: &str) -> Result<(String, SceneDocument), String> {
        let norm = normalize_scene_path(scene_path);
        if norm.is_empty() || norm.contains("..") || norm.starts_with('/') || norm.contains(':') {
            return Err(format!("invalid scene path: {scene_path}"));
        }
        if let Some(doc) = self.scene_catalog.get(&norm) {
            return Ok((norm, doc.clone()));
        }
        if let Some(ref root) = self.project_root {
            let full = root.join(&norm);
            let text = fs::read_to_string(&full)
                .map_err(|e| format!("failed to read scene '{norm}': {e}"))?;
            let doc = zulvox_contract::parse_scene_json(&text)
                .map_err(|e| format!("failed to parse scene '{norm}': {e}"))?;
            self.scene_catalog.insert(norm.clone(), doc.clone());
            return Ok((norm, doc));
        }
        Err(format!("scene not found in catalog: {norm}"))
    }

    /// Queues a deterministic multi-scene transition executed at the next tick boundary (`v3.1.0`, `GAP-W2`).
    pub fn queue_scene_transition(&mut self, scene_path: &str, fade_s: f32) -> bool {
        let norm = normalize_scene_path(scene_path);
        if norm.is_empty() || norm.contains("..") || norm.starts_with('/') || norm.contains(':') {
            return false;
        }
        let exists = self.scene_catalog.contains_key(&norm)
            || self
                .project_root
                .as_ref()
                .is_some_and(|r| r.join(&norm).is_file());
        if !exists {
            return false;
        }
        let dur = if fade_s.is_finite() {
            fade_s.max(0.0)
        } else {
            0.0
        };
        self.pending_scene_transition = Some(PendingSceneTransition {
            scene_path: norm.clone(),
            fade_s: dur,
        });
        if dur > 0.0 {
            self.transition_overlay = SceneTransitionOverlay {
                active: true,
                elapsed_s: 0.0,
                duration_s: dur,
                alpha: 1.0,
                target_scene: Some(norm.clone()),
            };
        }
        if self.recording && !self.in_script_step && !self.in_ui_click_command {
            self.recorded_commands
                .push(ReplayCommandEvent::SceneTransition {
                    tick: self.replay_tick,
                    scene_path: norm,
                });
        }
        true
    }

    fn parse_transition_failure_tags(err: &str) -> (Option<String>, Option<String>) {
        fn extract_quoted(haystack: &str, key: &str) -> Option<String> {
            let marker = format!("{key} '");
            let start = haystack.find(&marker)? + marker.len();
            let rest = &haystack[start..];
            let end = rest.find('\'')?;
            Some(rest[..end].to_string())
        }
        (extract_quoted(err, "module"), extract_quoted(err, "entity"))
    }

    fn fail_scene_transition(
        &mut self,
        scene: &str,
        module: Option<String>,
        entity: Option<String>,
        error: String,
    ) {
        let (parsed_mod, parsed_ent) = Self::parse_transition_failure_tags(&error);
        let mod_val = module.or(parsed_mod);
        let ent_val = entity.or(parsed_ent);
        let rev = self.state_revision;
        self.transition_overlay = SceneTransitionOverlay::default();
        self.last_transition_error = Some(error.clone());
        self.emit_event(
            "scene-transition-failed",
            Some("world".to_string()),
            None,
            serde_json::json!({
                "scene": scene,
                "module": mod_val,
                "entity": ent_val,
                "revision": rev,
                "error": error,
            }),
        );
    }

    /// Immediately executes a queued scene transition if one is pending.
    pub fn flush_pending_scene_transition(&mut self) -> bool {
        self.apply_pending_scene_transition()
    }

    fn apply_pending_scene_transition(&mut self) -> bool {
        let Some(req) = self.pending_scene_transition.take() else {
            return false;
        };
        let (norm_path, target_doc) = match self.resolve_scene_doc(&req.scene_path) {
            Ok(pair) => pair,
            Err(err) => {
                self.fail_scene_transition(&req.scene_path, None, None, err);
                return false;
            }
        };
        let carried: BTreeMap<String, EntityState> = self
            .entities
            .iter()
            .filter(|(_, e)| e.alive && e.persistent && !lifecycle::is_equipment_socket_id(&e.id))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let carried_ids: BTreeSet<String> = carried.keys().cloned().collect();

        let gravity = target_doc
            .meta
            .gravity
            .or(self.manifest_gravity)
            .unwrap_or_else(|| target_doc.effective_gravity(None));
        let next_physics = PhysicsWorld::new(target_doc.meta.space, gravity);
        let next_entities = BTreeMap::new();
        let next_terrain_grids = BTreeMap::new();
        let next_vfx = VfxSystem::new();
        let next_camera_orbit = BTreeMap::new();

        let next_input_map = target_doc
            .meta
            .input
            .clone()
            .or_else(|| self.manifest_input_map.clone());
        let default_ctx = next_input_map
            .as_ref()
            .map(|i| i.default_context.clone())
            .unwrap_or_else(|| "gameplay".to_string());
        let mut next_input = self.input.clone();
        next_input.context = default_ctx.clone();
        let mut next_player_inputs = self.player_inputs.clone();
        for pin in next_player_inputs.values_mut() {
            pin.context = default_ctx.clone();
        }
        let mut next_clock = self.clock.clone();
        next_clock.simulation_paused = false;

        let mut next_resource_refcounts = BTreeMap::new();
        lifecycle::sync_main_resource_refcounts(
            &mut next_resource_refcounts,
            &target_doc.assets,
            &BTreeMap::new(),
        );

        let target_space = target_doc.meta.space;
        let mut candidate = World {
            scene: target_doc,
            render_profile: self.render_profile.clone(),
            clock: next_clock,
            seed: self.seed,
            rng: self.rng.clone(),
            entities: next_entities,
            physics: next_physics,
            vfx: next_vfx,
            terrain_grids: next_terrain_grids,
            nav_grid: None,
            nav_agent_states: BTreeMap::new(),
            camera_orbit: next_camera_orbit,
            script_rotated_entities: BTreeSet::new(),
            in_script_step: false,
            input: next_input,
            player_inputs: next_player_inputs,
            goals_reached: self.goals_reached.clone(),
            fired_triggers: BTreeSet::new(),
            player_vertical_vel: BTreeMap::new(),
            player_fell_out: BTreeSet::new(),
            next_event_seq: self.next_event_seq,
            last_script_event_seq: self.last_script_event_seq,
            events: self.events.clone(),
            state_revision: self.state_revision,
            nonfinite_scrubbed: self.nonfinite_scrubbed,
            active_sensor_pairs: BTreeSet::new(),
            script_initialized: self
                .script_initialized
                .iter()
                .filter(|id| carried_ids.contains(*id))
                .cloned()
                .collect(),
            script_disabled_modules: self.script_disabled_modules.clone(),
            script_rng_draws: self.script_rng_draws.clone(),
            next_spawn_seq: self.next_spawn_seq,
            script_logs: self.script_logs.clone(),
            script_errors: self.script_errors.clone(),
            pending_audio_cues: self.pending_audio_cues.clone(),
            next_audio_seq: self.next_audio_seq,
            graphics_state: self.graphics_state.clone(),
            graphics_capabilities: self.graphics_capabilities.clone(),
            ui_config: self.ui_config.clone(),
            builtin_overlay_open: self.builtin_overlay_open,
            was_paused_before_overlay: self.was_paused_before_overlay,
            ui_scale_override: self.ui_scale_override,
            window_mode: self.window_mode,
            window_width: self.window_width,
            window_height: self.window_height,
            manifest_render_width: self.manifest_render_width,
            manifest_render_height: self.manifest_render_height,
            initial_snapshot: self.initial_snapshot.clone(),
            pending_graphics_commands: self.pending_graphics_commands.clone(),
            profiler: FlightRecorder::new(DEFAULT_RING_CAPACITY),
            net_status: self.net_status.clone(),
            net_lobby: self.net_lobby.clone(),
            in_memory_saves: self.in_memory_saves.clone(),
            project_root: self.project_root.clone(),
            save_disk_enabled: self.save_disk_enabled,
            anim_graphs: self.anim_graphs.clone(),
            anim_clip_durations: self.anim_clip_durations.clone(),
            sequences: self.sequences.clone(),
            behavior_trees: self.behavior_trees.clone(),
            dialogues: self.dialogues.clone(),
            dialogue_state: self.dialogue_state.clone(),
            camera_rig: self.camera_rig.clone(),
            prev_nav_obstacle_pos: BTreeMap::new(),
            prev_kinematic_pos: BTreeMap::new(),
            ui_overrides: UiRuntimeOverrides::default(),
            sprite_overrides: BTreeMap::new(),
            input_context_stack: Vec::new(),
            input_map: next_input_map,
            manifest_input_map: self.manifest_input_map.clone(),
            paused_ticks: self.paused_ticks,
            pending_audio_bus_volumes: self.pending_audio_bus_volumes.clone(),
            pending_audio_dsp_commands: self.pending_audio_dsp_commands.clone(),
            active_scene_path: Some(norm_path.clone()),
            scene_generation: self.scene_generation.saturating_add(1),
            loaded_sub_scenes: BTreeMap::new(),
            scene_catalog: self.scene_catalog.clone(),
            spritesheets: self.spritesheets.clone(),
            item_databases: self.item_databases.clone(),
            pending_scene_transition: None,
            transition_overlay: self.transition_overlay.clone(),
            rumble_queue: self.rumble_queue.clone(),
            input_rebind_overrides: self.input_rebind_overrides.clone(),
            pending_rebind_action: self.pending_rebind_action.clone(),
            input_hold_ticks: self.input_hold_ticks.clone(),
            input_last_press_tick: self.input_last_press_tick.clone(),
            input_triggered: self.input_triggered.clone(),
            input_just_triggered: self.input_just_triggered.clone(),
            manifest_gravity: self.manifest_gravity,
            storage_paths: self.storage_paths.clone(),
            script_engine: None,
            script_engine_factory: None,
            recording: false,
            recording_digest_version: self.recording_digest_version,
            replay_tick: 0,
            recorded_inputs: Vec::new(),
            recorded_commands: Vec::new(),
            recorded_checkpoints: Vec::new(),
            unrecorded_net_inputs: false,
            initial_replay_scene_path: None,
            initial_replay_content_hash: None,
            in_ui_click_command: false,
            last_transition_error: None,
            pending_live_patches: VecDeque::new(),
            subscene_owned_asset_keys: BTreeMap::new(),
            subscene_instances: BTreeMap::new(),
            resource_refcounts: next_resource_refcounts,
            dead_tombstones: BTreeMap::new(),
            tombstone_retention_ticks: self.tombstone_retention_ticks,
            cached_envelope: Arc::clone(&self.cached_envelope),
            envelope_dirty: true,
            effect_confirmation_mode: self.effect_confirmation_mode,
            pending_effects: self.pending_effects.clone(),
            confirmed_effect_keys: self.confirmed_effect_keys.clone(),
            confirmed_achievements: self.confirmed_achievements.clone(),
            unlocked_achievements: self.unlocked_achievements.clone(),
            speculative_deleted_saves: self.speculative_deleted_saves.clone(),
            next_effect_seq: self.next_effect_seq,
            next_achievement_seq: self.next_achievement_seq,
        };

        if let Some(root) = candidate.project_root.clone() {
            candidate.load_anim_graphs_from_root(&root);
            candidate.load_sequences_from_root(&root);
            candidate.load_behavior_trees_from_root(&root);
            candidate.load_dialogues_from_root(&root);
            candidate.load_spritesheets_from_root(&root);
            candidate.load_item_databases_from_root(&root);
        }

        // Shared Pass 1 over target scene entities in sorted ID order + standalone carried persistent entities.
        let mut sorted_target_docs: Vec<EntityDoc> = candidate.scene.entities.clone();
        sorted_target_docs.sort_by(|a, b| a.id.cmp(&b.id));
        let mut all_ids = Vec::new();
        let mut has_nav_agent = false;
        let mut max_nav_radius = 0.0_f32;
        for doc in &sorted_target_docs {
            if let Some(Component::NavAgent(nav)) = doc.components.get("navAgent") {
                has_nav_agent = true;
                max_nav_radius = max_nav_radius.max(if nav.radius.is_finite() {
                    nav.radius.max(0.0)
                } else {
                    0.45
                });
            }
            let mut st = lifecycle::construct_entity_pass1(&mut candidate, doc, target_space);
            if let Some(prev) = carried.get(&doc.id) {
                lifecycle::carry_persistent_entity_into_target(&mut st, prev);
            }
            all_ids.push(doc.id.clone());
            candidate.entities.insert(doc.id.clone(), st);
        }
        for (cid, mut cent) in carried {
            if !candidate.entities.contains_key(&cid) {
                lifecycle::prepare_standalone_persistent_entity(&mut cent);
                if let Some(Component::NavAgent(nav)) = cent.components.get("navAgent") {
                    has_nav_agent = true;
                    max_nav_radius = max_nav_radius.max(if nav.radius.is_finite() {
                        nav.radius.max(0.0)
                    } else {
                        0.45
                    });
                }
                lifecycle::upsert_entity_physics_and_subsystems(
                    &mut candidate,
                    &cid,
                    &cent.transform,
                    &cent.components,
                    target_space,
                    true,
                );
                all_ids.push(cid.clone());
                candidate.entities.insert(cid, cent);
            }
        }

        // Shared Pass 2: resolve local refs & upsert joints after all bodies exist, then rebuild equipment sockets.
        lifecycle::resolve_entity_links_pass2(&mut candidate, &all_ids, true, false);
        for cid in &carried_ids {
            if candidate
                .entities
                .get(cid)
                .is_some_and(|e| e.inventory_state.is_some())
            {
                candidate.sync_equipment_sockets(cid);
            }
        }
        candidate.refresh_world_transforms_inner(true);
        candidate.nav_grid = if has_nav_agent {
            Some(build_nav_grid(
                &candidate.scene,
                &candidate.entities,
                &candidate.terrain_grids,
                if max_nav_radius > 0.0 {
                    max_nav_radius
                } else {
                    0.45
                },
            ))
        } else {
            None
        };

        let needs_scripts = candidate.needs_scripts();
        let mut engine_opt = self.script_engine.take();
        let mut created_fresh = false;
        if engine_opt.is_none() && needs_scripts {
            match self.script_engine_factory.as_ref() {
                Some(factory) => match factory.create_engine(self.project_root.as_deref()) {
                    Ok(eng) => {
                        engine_opt = Some(eng);
                        created_fresh = true;
                    }
                    Err(err) => {
                        self.fail_scene_transition(&norm_path, None, None, err);
                        return false;
                    }
                },
                None => {
                    self.fail_scene_transition(
                        &norm_path,
                        None,
                        None,
                        format!(
                            "scene '{norm_path}' requires scripting, but no ScriptEngine or ScriptEngineFactory is configured"
                        ),
                    );
                    return false;
                }
            }
        }

        if let Some(mut engine) = engine_opt {
            if let Err(err) = engine.prepare_scene_modules(&candidate, &candidate.scene) {
                if !created_fresh {
                    self.script_engine = Some(engine);
                }
                self.fail_scene_transition(&norm_path, None, None, err);
                return false;
            }
            candidate.in_script_step = true;
            let script_res = engine.init_transition_world(&mut candidate);
            candidate.in_script_step = false;
            if let Err(err) = script_res {
                if !created_fresh {
                    self.script_engine = Some(engine);
                }
                self.fail_scene_transition(&norm_path, None, None, err);
                return false;
            }
            candidate.refresh_world_transforms_inner(true);
            candidate.script_engine = Some(engine);
        }

        // Commit staged candidate atomically into `self`, preserving host profiler/recording/factory state.
        self.scene = candidate.scene;
        self.clock = candidate.clock;
        self.rng = candidate.rng;
        self.entities = candidate.entities;
        self.physics = candidate.physics;
        self.vfx = candidate.vfx;
        self.terrain_grids = candidate.terrain_grids;
        self.nav_grid = candidate.nav_grid;
        self.nav_agent_states = candidate.nav_agent_states;
        self.camera_orbit = candidate.camera_orbit;
        self.script_rotated_entities = candidate.script_rotated_entities;
        self.input = candidate.input;
        self.player_inputs = candidate.player_inputs;
        self.goals_reached = candidate.goals_reached;
        self.fired_triggers = candidate.fired_triggers;
        self.player_vertical_vel = candidate.player_vertical_vel;
        self.player_fell_out = candidate.player_fell_out;
        self.next_event_seq = candidate.next_event_seq;
        self.last_script_event_seq = candidate.last_script_event_seq;
        self.events = candidate.events;
        self.nonfinite_scrubbed = candidate.nonfinite_scrubbed;
        self.active_sensor_pairs = candidate.active_sensor_pairs;
        self.script_initialized = candidate.script_initialized;
        self.script_disabled_modules = candidate.script_disabled_modules;
        self.script_rng_draws = candidate.script_rng_draws;
        self.next_spawn_seq = candidate.next_spawn_seq;
        self.script_logs = candidate.script_logs;
        self.script_errors = candidate.script_errors;
        self.pending_audio_cues = candidate.pending_audio_cues;
        self.next_audio_seq = candidate.next_audio_seq;
        self.pending_graphics_commands = candidate.pending_graphics_commands;
        self.in_memory_saves = candidate.in_memory_saves;
        self.anim_graphs = candidate.anim_graphs;
        self.anim_clip_durations = candidate.anim_clip_durations;
        self.sequences = candidate.sequences;
        self.behavior_trees = candidate.behavior_trees;
        self.dialogues = candidate.dialogues;
        self.dialogue_state = candidate.dialogue_state;
        self.prev_nav_obstacle_pos = candidate.prev_nav_obstacle_pos;
        self.prev_kinematic_pos = candidate.prev_kinematic_pos;
        self.ui_overrides = candidate.ui_overrides;
        self.sprite_overrides = candidate.sprite_overrides;
        self.input_context_stack = candidate.input_context_stack;
        self.input_map = candidate.input_map;
        self.pending_audio_bus_volumes = candidate.pending_audio_bus_volumes;
        self.pending_audio_dsp_commands = candidate.pending_audio_dsp_commands;
        self.active_scene_path = candidate.active_scene_path;
        self.scene_generation = candidate.scene_generation;
        self.loaded_sub_scenes = candidate.loaded_sub_scenes;
        self.subscene_owned_asset_keys = candidate.subscene_owned_asset_keys;
        self.subscene_instances = candidate.subscene_instances;
        self.resource_refcounts = candidate.resource_refcounts;
        self.dead_tombstones = candidate.dead_tombstones;
        self.tombstone_retention_ticks = candidate.tombstone_retention_ticks;
        self.scene_catalog = candidate.scene_catalog;
        self.spritesheets = candidate.spritesheets;
        self.item_databases = candidate.item_databases;
        self.script_engine = candidate.script_engine;
        self.last_transition_error = None;
        self.refresh_snapshot_envelope_cache();

        let scene_gen = self.scene_generation;
        self.emit_event(
            "scene-loaded",
            Some("world".to_string()),
            None,
            serde_json::json!({ "scene": norm_path, "generation": scene_gen }),
        );
        self.state_revision += 1;
        true
    }

    /// Additively loads a sub-scene with deterministic `<prefix>::<id>` entity & asset namespacing,
    /// resource-level refcounting, two-pass construction, nav invalidation, and atomic script rollback (`S3`).
    pub fn load_sub_scene(&mut self, sub_scene_path: &str, prefix: &str) -> Result<usize, String> {
        let pfx = prefix.trim();
        if pfx.is_empty() || pfx.contains("::") {
            return Err(format!("invalid sub-scene prefix: '{prefix}'"));
        }
        if self.loaded_sub_scenes.contains_key(pfx) {
            return Ok(0);
        }
        let (norm_path, raw_sub_doc) = self.resolve_scene_doc(sub_scene_path)?;
        let sub_doc = lifecycle::namespace_subscene_doc(&raw_sub_doc, pfx);
        let sub_has_scripts = sub_doc
            .entities
            .iter()
            .any(|e| e.components.contains_key("script"));

        // Prepare scripts upfront before mutating world state.
        let mut engine_opt = if sub_has_scripts {
            self.script_engine.take()
        } else {
            None
        };
        let mut created_fresh = false;
        if sub_has_scripts && engine_opt.is_none() {
            let Some(ref factory) = self.script_engine_factory else {
                return Err(format!(
                    "sub-scene '{norm_path}' requires scripting, but no ScriptEngine or ScriptEngineFactory is configured"
                ));
            };
            engine_opt = Some(factory.create_engine(self.project_root.as_deref())?);
            created_fresh = true;
        }
        if let Some(ref mut engine) = engine_opt
            && let Err(err) = engine.prepare_scene_modules(self, &sub_doc)
        {
            if !created_fresh {
                self.script_engine = engine_opt;
            }
            return Err(err);
        }

        let prev_nav_grid = self.nav_grid.take();
        let prev_state_rev = self.state_revision;
        let prev_nonfinite = self.nonfinite_scrubbed;
        let prev_script_initialized = self.script_initialized.clone();

        // Register namespaced asset keys and increment resource-level refcounts for `pfx`.
        let mut owned_keys = Vec::new();
        for (ns_key, decl) in &sub_doc.assets {
            if !self.scene.assets.contains_key(ns_key) {
                self.scene.assets.insert(ns_key.clone(), decl.clone());
                owned_keys.push(ns_key.clone());
            }
            lifecycle::add_resource_ref(&mut self.resource_refcounts, decl, pfx);
        }
        self.subscene_owned_asset_keys
            .insert(pfx.to_string(), owned_keys.clone());

        if let Some(root) = self.project_root.clone() {
            lifecycle::load_asset_keys_from_root(self, &root, &owned_keys);
        }

        // Pass 1: build entities, physics bodies, and 3D terrains in sorted ID order.
        let space = self.scene.meta.space;
        let mut sorted_docs = sub_doc.entities.clone();
        sorted_docs.sort_by(|a, b| a.id.cmp(&b.id));
        let mut added_ids = Vec::new();
        for doc in &sorted_docs {
            if self.entities.contains_key(&doc.id) {
                continue;
            }
            let st = lifecycle::construct_entity_pass1(self, doc, space);
            added_ids.push(doc.id.clone());
            self.entities.insert(doc.id.clone(), st);
        }

        // Pass 2: resolve local references, upsert joints after all bodies exist, and invalidate nav_grid.
        lifecycle::resolve_entity_links_pass2(self, &added_ids, true, true);
        self.nav_grid = None;
        self.loaded_sub_scenes
            .insert(pfx.to_string(), norm_path.clone());
        self.subscene_instances.insert(
            pfx.to_string(),
            SubsceneSnapshotRecord {
                path: norm_path.clone(),
                scene: Arc::new(raw_sub_doc),
            },
        );
        self.envelope_dirty = true;

        if let Some(mut engine) = engine_opt {
            self.in_script_step = true;
            let script_res = engine.init_transition_world(self);
            self.in_script_step = false;
            if let Err(err) = script_res {
                // Roll back the staged sub-scene atomically.
                for id in &added_ids {
                    lifecycle::teardown_entity_resources(self, id);
                    self.entities.remove(id);
                }
                for id in &added_ids {
                    engine.on_entity_despawned(self, id);
                }
                self.script_initialized = prev_script_initialized;
                lifecycle::remove_owned_asset_keys(self, &owned_keys);
                lifecycle::remove_resource_scope(&mut self.resource_refcounts, pfx);
                self.subscene_owned_asset_keys.remove(pfx);
                if self.subscene_instances.remove(pfx).is_some() {
                    self.envelope_dirty = true;
                }
                self.loaded_sub_scenes.remove(pfx);
                self.nav_grid = prev_nav_grid;
                self.state_revision = prev_state_rev;
                self.nonfinite_scrubbed = prev_nonfinite;
                self.refresh_world_transforms_inner(true);
                self.refresh_snapshot_envelope_cache();
                if !created_fresh {
                    self.script_engine = Some(engine);
                }
                return Err(err);
            }
            self.refresh_world_transforms_inner(true);
            self.script_engine = Some(engine);
        }

        self.refresh_snapshot_envelope_cache();
        let added = added_ids.len();
        self.emit_event(
            "subscene-loaded",
            Some("world".to_string()),
            None,
            serde_json::json!({ "prefix": pfx, "scene": norm_path, "count": added }),
        );
        self.state_revision += 1;
        Ok(added)
    }

    /// Removes all entities, physics/VFX/terrain/nav/script registrations, and unreferenced assets
    /// belonging to an additively loaded sub-scene prefix (`S3`).
    pub fn unload_sub_scene(&mut self, prefix: &str) -> usize {
        let pfx = prefix.trim();
        let needle = format!("{pfx}::");
        let to_remove: Vec<String> = self
            .entities
            .keys()
            .filter(|id| id.starts_with(&needle))
            .cloned()
            .collect();
        for id in &to_remove {
            lifecycle::teardown_entity_resources(self, id);
            self.entities.remove(id);
        }
        if let Some(owned_keys) = self.subscene_owned_asset_keys.remove(pfx) {
            lifecycle::remove_owned_asset_keys(self, &owned_keys);
        }
        if self.subscene_instances.remove(pfx).is_some() {
            self.envelope_dirty = true;
        }
        lifecycle::remove_resource_scope(&mut self.resource_refcounts, pfx);
        let was_loaded = self.loaded_sub_scenes.remove(pfx).is_some();
        if was_loaded || !to_remove.is_empty() {
            self.nav_grid = None;
            self.refresh_world_transforms_inner(false);
            self.refresh_snapshot_envelope_cache();
            self.emit_event(
                "subscene-unloaded",
                Some("world".to_string()),
                None,
                serde_json::json!({ "prefix": pfx, "count": to_remove.len() }),
            );
            self.state_revision += 1;
        }
        to_remove.len()
    }

    fn evaluate_stream_volumes(&mut self) {
        let Some(player_pos) = self.entities.values().find_map(|e| {
            (e.alive
                && (e.components.contains_key("controller")
                    || e.tags.iter().any(|t| t == "player")))
            .then_some(e.world_transform.position)
        }) else {
            return;
        };
        let volumes: Vec<(String, [f32; 3], zulvox_contract::StreamVolumeComponent)> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                if !e.alive {
                    return None;
                }
                match e.components.get("streamVolume") {
                    Some(Component::StreamVolume(sv)) if sv.enabled && sv.auto_stream => {
                        Some((id.clone(), e.world_transform.position, sv.clone()))
                    }
                    _ => None,
                }
            })
            .collect();
        for (_vid, vpos, sv) in volumes {
            let d = match sv.shape {
                zulvox_contract::StreamVolumeShape::Box => aabb_point_distance(
                    vpos,
                    [
                        sv.extents[0] * 0.5,
                        sv.extents[1] * 0.5,
                        sv.extents[2] * 0.5,
                    ],
                    player_pos,
                ),
                zulvox_contract::StreamVolumeShape::Sphere => {
                    let dx = player_pos[0] - vpos[0];
                    let dy = player_pos[1] - vpos[1];
                    let dz = player_pos[2] - vpos[2];
                    ((dx * dx + dy * dy + dz * dz).sqrt() - sv.radius.max(0.0)).max(0.0)
                }
            };
            let loaded = self.loaded_sub_scenes.contains_key(&sv.prefix);
            if !loaded && d <= sv.load_radius {
                let _ = self.load_sub_scene(&sv.sub_scene, &sv.prefix);
            } else if loaded && d > sv.unload_radius {
                self.unload_sub_scene(&sv.prefix);
            }
        }
    }

    pub fn sprite_anim_play(
        &mut self,
        id: &str,
        clip: &str,
        restart: bool,
        looped: Option<bool>,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(Component::SpriteAnimator(comp)) = ent.components.get("spriteAnimator") else {
            return false;
        };
        let sheet_key = comp.sheet.clone();
        let Some(sheet) = self.spritesheets.get(&sheet_key) else {
            return false;
        };
        let Some(clip_doc) = sheet.clips.iter().find(|c| c.name == clip) else {
            return false;
        };
        let st = ent
            .sprite_anim_state
            .get_or_insert_with(|| crate::spritesheet::init_sprite_anim_state(comp, Some(sheet)));
        if st.clip != clip || restart {
            st.clip = clip.to_string();
            st.frame_index = 0;
            st.elapsed_s = 0.0;
            if let Some(&sf) = clip_doc.frames.first() {
                st.sheet_frame = sf;
                if let Some(uv) = sheet.frame_uv_rect(sf) {
                    st.uv_rect = uv;
                }
            }
        }
        if let Some(l) = looped {
            st.looped = l;
        }
        st.playing = true;
        true
    }

    pub fn sprite_anim_stop(&mut self, id: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut st) = ent.sprite_anim_state else {
            return false;
        };
        st.playing = false;
        true
    }

    pub fn sprite_anim_set_speed(&mut self, id: &str, speed: f32) -> bool {
        if !speed.is_finite() {
            return false;
        }
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut st) = ent.sprite_anim_state else {
            return false;
        };
        st.speed = canonical_zero_f32(speed.max(0.0));
        true
    }

    pub fn sprite_anim_current_clip(&self, id: &str) -> Option<&str> {
        self.entities
            .get(id)
            .and_then(|e| e.sprite_anim_state.as_ref())
            .map(|s| s.clip.as_str())
    }

    pub fn sprite_anim_current_frame(&self, id: &str) -> Option<u32> {
        self.entities
            .get(id)
            .and_then(|e| e.sprite_anim_state.as_ref())
            .map(|s| s.frame_index)
    }

    fn evaluate_action_triggers(&mut self, dt: f32) {
        self.input_just_triggered.clear();
        let Some(ref input_cfg) = self.input_map else {
            self.input_triggered.clear();
            return;
        };
        if input_cfg.action_triggers.is_empty() {
            self.input_triggered.clear();
            return;
        }
        let triggers = input_cfg.action_triggers.clone();
        let mut player_indices = vec![0u8];
        for &p in self.player_inputs.keys() {
            if p != 0 {
                player_indices.push(p);
            }
        }
        let cur_tick = self.clock.tick;
        for pidx in player_indices {
            for (action, trig) in &triggers {
                let key = (pidx, action.clone());
                let (pressed, held) = {
                    let pin = self.player_input(pidx);
                    (pin.pressed(action), pin.held(action))
                };
                let was_triggered = self.input_triggered.contains(&key);
                let active = match trig.kind {
                    zulvox_contract::InputTriggerKind::Press => pressed,
                    zulvox_contract::InputTriggerKind::Hold => {
                        let ticks = if held || pressed {
                            let e = self
                                .input_hold_ticks
                                .entry(pidx)
                                .or_default()
                                .entry(action.clone())
                                .or_insert(0);
                            *e = e.saturating_add(1);
                            *e
                        } else {
                            if let Some(map) = self.input_hold_ticks.get_mut(&pidx) {
                                map.remove(action);
                                if map.is_empty() {
                                    self.input_hold_ticks.remove(&pidx);
                                }
                            }
                            0
                        };
                        let need_s = trig.hold_s.unwrap_or(0.35).max(0.0);
                        (ticks as f32) * dt + 1e-6 >= need_s && ticks > 0
                    }
                    zulvox_contract::InputTriggerKind::DoubleTap => {
                        let win_s = trig.window_s.unwrap_or(0.3).max(0.0);
                        let win_ticks = (win_s / dt.max(1e-4)).ceil() as u64;
                        if pressed {
                            let player_map = self.input_last_press_tick.entry(pidx).or_default();
                            if let Some(prev) = player_map.insert(action.clone(), cur_tick)
                                && cur_tick.saturating_sub(prev) <= win_ticks.max(1)
                            {
                                player_map.remove(action);
                                if player_map.is_empty() {
                                    self.input_last_press_tick.remove(&pidx);
                                }
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    zulvox_contract::InputTriggerKind::Chord => {
                        let other_held = trig.chord_with.as_deref().is_some_and(|other| {
                            let pin = self.player_input(pidx);
                            pin.held(other) || pin.pressed(other)
                        });
                        (pressed || held) && other_held
                    }
                };
                if active {
                    self.input_triggered.insert(key.clone());
                    if !was_triggered {
                        self.input_just_triggered.insert(key);
                    }
                } else {
                    self.input_triggered.remove(&key);
                }
            }
        }
    }

    pub fn input_is_triggered(&self, player_index: u8, action: &str) -> bool {
        self.is_action_allowed_in_context(action)
            && self
                .input_triggered
                .contains(&(player_index, action.to_string()))
    }

    pub fn input_just_triggered(&self, player_index: u8, action: &str) -> bool {
        self.is_action_allowed_in_context(action)
            && self
                .input_just_triggered
                .contains(&(player_index, action.to_string()))
    }

    /// Sets modal simulation pause (`clock.simulation_paused`) without halting tick progression for `runWhilePaused` scripts.
    pub fn set_simulation_paused(&mut self, paused: bool) {
        self.clock.simulation_paused = paused;
        self.state_revision += 1;
    }

    /// Returns whether modal simulation pause is currently active.
    pub fn simulation_paused(&self) -> bool {
        self.clock.simulation_paused
    }

    /// Pushes the current input context onto `input_context_stack` and activates `context` (`v3.4.0`, `GAP-7`).
    pub fn push_input_context(&mut self, context: &str) {
        let next = context.trim();
        if next.is_empty() {
            return;
        }
        self.input_context_stack.push(self.input.context.clone());
        self.input.context = next.to_string();
        for pin in self.player_inputs.values_mut() {
            pin.context = next.to_string();
        }
        self.state_revision += 1;
    }

    /// Pops the previous input context from `input_context_stack` and restores it (`v3.4.0`, `GAP-7`).
    pub fn pop_input_context(&mut self) -> Option<String> {
        let prev = self.input_context_stack.pop()?;
        self.input.context = prev.clone();
        for pin in self.player_inputs.values_mut() {
            pin.context = prev.clone();
        }
        self.state_revision += 1;
        Some(prev)
    }

    /// Returns `true` if `action` is permitted in the current stacked input context (`v3.4.0`, `GAP-7`).
    ///
    /// When `input_context_stack` is empty, all actions pass for 100% backward compatibility.
    /// When `input_context_stack` is non-empty:
    /// - if `input_map.contexts` declares the active context, only actions declared in that context pass;
    /// - if the active context is undeclared, an empty allowed set applies (masking gameplay actions).
    pub fn is_action_allowed_in_context(&self, action: &str) -> bool {
        if self.input_context_stack.is_empty() {
            return true;
        }
        match self
            .input_map
            .as_ref()
            .and_then(|m| m.contexts.get(&self.input.context))
        {
            Some(actions) => actions.contains_key(action),
            None => false,
        }
    }

    /// Queues a non-digested controller rumble pulse (`v3.1.0`, `GAP-I1`).
    pub fn queue_rumble(
        &mut self,
        player_index: u8,
        low_freq: f32,
        high_freq: f32,
        duration_ms: u32,
    ) {
        let low = if low_freq.is_finite() {
            low_freq.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high = if high_freq.is_finite() {
            high_freq.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if duration_ms == 0 || (low == 0.0 && high == 0.0) {
            return;
        }
        let cmd = RumbleCommand {
            player_index,
            low_freq: low,
            high_freq: high,
            duration_ms,
        };
        match self.effect_confirmation_mode {
            EffectConfirmationMode::Immediate => {
                push_bounded(&mut self.rumble_queue, cmd, MAX_HEADLESS_QUEUE_LEN);
            }
            EffectConfirmationMode::SpeculativeRollback => {
                let key = self.alloc_effect_key(format!("haptic:{player_index}"));
                self.enqueue_speculative_effect(key, IrreversibleEffect::Haptic { command: cmd });
            }
        }
    }

    pub fn drain_rumble_commands(&mut self) -> Vec<RumbleCommand> {
        std::mem::take(&mut self.rumble_queue)
    }

    pub fn set_input_binding(&mut self, action: &str, keys: Vec<String>) -> bool {
        let act = action.trim();
        if act.is_empty() || keys.is_empty() || keys.iter().any(|k| k.trim().is_empty()) {
            return false;
        }
        self.input_rebind_overrides.insert(
            act.to_string(),
            keys.into_iter().map(|k| k.trim().to_string()).collect(),
        );
        true
    }

    pub fn get_input_bindings(&self) -> BTreeMap<String, Vec<String>> {
        self.input_rebind_overrides.clone()
    }

    pub fn reset_input_bindings(&mut self) {
        self.input_rebind_overrides.clear();
    }

    /// Loads `sequence` (`*.seq.json`) assets declared in `scene.assets` from `root`.
    pub fn load_sequences_from_root(&mut self, root: &std::path::Path) {
        for (key, decl) in &self.scene.assets {
            if decl.kind == zulvox_contract::AssetKind::Sequence {
                let path = root.join(&decl.path);
                if let Ok(text) = fs::read_to_string(&path)
                    && let Ok(doc) = zulvox_contract::parse_sequence_json(&text)
                {
                    self.sequences.insert(key.clone(), doc);
                }
            }
        }
    }

    pub fn register_sequence(&mut self, key: String, doc: zulvox_contract::SequenceDocument) {
        self.sequences.insert(key, doc);
    }

    /// Loads `behavior` (`*.bt.json`) assets declared in `scene.assets` from `root`.
    pub fn load_behavior_trees_from_root(&mut self, root: &std::path::Path) {
        for (key, decl) in &self.scene.assets {
            if decl.kind == zulvox_contract::AssetKind::Behavior {
                let path = root.join(&decl.path);
                if let Ok(text) = fs::read_to_string(&path)
                    && let Ok(doc) = zulvox_contract::parse_behavior_tree_json(&text)
                {
                    self.behavior_trees.insert(key.clone(), doc);
                }
            }
        }
    }

    pub fn register_behavior_tree(
        &mut self,
        key: String,
        doc: zulvox_contract::BehaviorTreeDocument,
    ) {
        self.behavior_trees.insert(key, doc);
    }

    /// Loads `dialogue` (`*.dialogue.json`) assets declared in `scene.assets` from `root`.
    pub fn load_dialogues_from_root(&mut self, root: &std::path::Path) {
        for (key, decl) in &self.scene.assets {
            if decl.kind == zulvox_contract::AssetKind::Dialogue {
                let path = root.join(&decl.path);
                if let Ok(text) = fs::read_to_string(&path)
                    && let Ok(doc) = zulvox_contract::parse_dialogue_json(&text)
                {
                    self.dialogues.insert(key.clone(), doc);
                }
            }
        }
        if self.dialogue_state.active_dialogue.is_none() {
            let auto_id = self
                .entities
                .values()
                .find_map(|e| match e.components.get("dialogue") {
                    Some(Component::Dialogue(d)) if e.alive && d.enabled && d.auto_start => {
                        Some(d.graph.clone())
                    }
                    _ => None,
                });
            if let Some(gid) = auto_id {
                self.dialogue_start(&gid);
            }
        }
    }

    pub fn register_dialogue(&mut self, key: String, doc: zulvox_contract::DialogueDocument) {
        self.dialogues.insert(key, doc);
    }

    fn apply_dialogue_effects(&mut self, effects: &[zulvox_contract::DialogueEffect]) {
        let mut emit_list = Vec::new();
        for eff in effects {
            match eff {
                zulvox_contract::DialogueEffect::SetFlag { key, value } => {
                    self.dialogue_state.flags.insert(key.clone(), *value);
                }
                zulvox_contract::DialogueEffect::SetCounter { key, value } => {
                    self.dialogue_state.counters.insert(key.clone(), *value);
                }
                zulvox_contract::DialogueEffect::AddCounter { key, delta } => {
                    let cur = self.dialogue_state.counters.entry(key.clone()).or_insert(0);
                    *cur = cur.saturating_add(*delta);
                }
                zulvox_contract::DialogueEffect::GiveItem { item, count } => {
                    if let Some(owner) = self.primary_inventory_owner() {
                        let _ = self.inventory_add(&owner, item, *count);
                    }
                }
                zulvox_contract::DialogueEffect::TakeItem { item, count } => {
                    if let Some(owner) = self.primary_inventory_owner() {
                        let _ = self.inventory_remove(&owner, item, *count);
                    }
                }
                zulvox_contract::DialogueEffect::EmitEvent {
                    event,
                    target_entity,
                    data,
                } => {
                    emit_list.push((
                        event.clone(),
                        target_entity.clone(),
                        data.clone().unwrap_or_else(|| serde_json::json!({})),
                    ));
                }
            }
        }
        for (name, target, data) in emit_list {
            self.emit_event(name, Some("dialogue".to_string()), target, data);
        }
    }

    pub fn dialogue_start(&mut self, id: &str) -> bool {
        let (entry_id, entry_effects) = match self.dialogues.get(id) {
            Some(doc) => {
                let effs = doc
                    .nodes
                    .iter()
                    .find(|n| n.id == doc.entry_node)
                    .map(|n| n.effects.clone())
                    .unwrap_or_default();
                (doc.entry_node.clone(), effs)
            }
            None => return false,
        };
        self.dialogue_state.active_dialogue = Some(id.to_string());
        self.dialogue_state.active_node = Some(entry_id.clone());
        self.dialogue_state
            .visited_nodes
            .insert(format!("{id}:{entry_id}"));
        self.apply_dialogue_effects(&entry_effects);
        self.emit_event(
            "dialogue-start",
            Some("dialogue".to_string()),
            None,
            serde_json::json!({ "dialogueId": id, "nodeId": entry_id }),
        );
        self.state_revision += 1;
        true
    }

    pub fn dialogue_advance(&mut self) -> bool {
        let (Some(dlg_id), Some(node_id)) = (
            self.dialogue_state.active_dialogue.clone(),
            self.dialogue_state.active_node.clone(),
        ) else {
            return false;
        };
        let (next_id, is_end, next_effects) = match self.dialogues.get(&dlg_id) {
            Some(doc) => {
                let Some(node) = doc.nodes.iter().find(|n| n.id == node_id) else {
                    self.dialogue_stop();
                    return false;
                };
                if node.end || node.next.is_none() {
                    (None, true, Vec::new())
                } else {
                    let nxt = node.next.clone().unwrap();
                    let effs = doc
                        .nodes
                        .iter()
                        .find(|n| n.id == nxt)
                        .map(|n| n.effects.clone())
                        .unwrap_or_default();
                    (Some(nxt), false, effs)
                }
            }
            None => return false,
        };
        if is_end {
            self.dialogue_stop();
            return true;
        }
        let nxt = next_id.unwrap();
        self.dialogue_state.active_node = Some(nxt.clone());
        self.dialogue_state
            .visited_nodes
            .insert(format!("{dlg_id}:{nxt}"));
        self.apply_dialogue_effects(&next_effects);
        self.state_revision += 1;
        true
    }

    pub fn dialogue_choose(&mut self, choice_idx: usize) -> bool {
        let (Some(dlg_id), Some(node_id)) = (
            self.dialogue_state.active_dialogue.clone(),
            self.dialogue_state.active_node.clone(),
        ) else {
            return false;
        };
        let item_counts = self
            .primary_inventory_owner()
            .map(|oid| self.inventory_item_counts_map(&oid));
        let (choice_effects, next_id, next_effects) = {
            let Some(doc) = self.dialogues.get(&dlg_id) else {
                return false;
            };
            let Some(node) = doc.nodes.iter().find(|n| n.id == node_id) else {
                return false;
            };
            let available: Vec<_> = node
                .choices
                .iter()
                .filter(|ch| {
                    ch.condition.as_ref().is_none_or(|c| {
                        crate::dialogue::eval_dialogue_condition_with_inventory(
                            c,
                            &self.dialogue_state.flags,
                            &self.dialogue_state.counters,
                            item_counts.as_ref(),
                        )
                    })
                })
                .collect();
            let Some(choice) = available.get(choice_idx) else {
                return false;
            };
            let next_effs = choice
                .next
                .as_deref()
                .and_then(|nid| doc.nodes.iter().find(|n| n.id == nid))
                .map(|n| n.effects.clone())
                .unwrap_or_default();
            (choice.effects.clone(), choice.next.clone(), next_effs)
        };
        self.apply_dialogue_effects(&choice_effects);
        if let Some(nxt) = next_id {
            self.dialogue_state.active_node = Some(nxt.clone());
            self.dialogue_state
                .visited_nodes
                .insert(format!("{dlg_id}:{nxt}"));
            self.apply_dialogue_effects(&next_effects);
        } else {
            self.dialogue_stop();
        }
        self.state_revision += 1;
        true
    }

    pub fn dialogue_stop(&mut self) {
        self.dialogue_state.active_dialogue = None;
        self.dialogue_state.active_node = None;
        self.state_revision += 1;
    }

    pub fn dialogue_flag(&self, key: &str) -> bool {
        self.dialogue_state.flags.get(key).copied().unwrap_or(false)
    }

    pub fn dialogue_set_flag(&mut self, key: &str, value: bool) {
        self.dialogue_state.flags.insert(key.to_string(), value);
        self.state_revision += 1;
    }

    pub fn dialogue_counter(&self, key: &str) -> i32 {
        self.dialogue_state.counters.get(key).copied().unwrap_or(0)
    }

    pub fn dialogue_set_counter(&mut self, key: &str, value: i32) {
        self.dialogue_state.counters.insert(key.to_string(), value);
        self.state_revision += 1;
    }

    pub fn dialogue_add_counter(&mut self, key: &str, delta: i32) -> i32 {
        let cur = self
            .dialogue_state
            .counters
            .entry(key.to_string())
            .or_insert(0);
        *cur = cur.saturating_add(delta);
        let out = *cur;
        self.state_revision += 1;
        out
    }

    /// Sets priority override for a `virtualCamera` entity (strictly outside `StateDigest`).
    pub fn camera_set_priority(&mut self, id: &str, priority: i32) -> bool {
        if !self
            .entities
            .get(id)
            .is_some_and(|e| e.components.contains_key("virtualCamera"))
        {
            return false;
        }
        self.camera_rig
            .priority_overrides
            .insert(id.to_string(), priority);
        true
    }

    /// Enables or disables a `virtualCamera` entity (strictly outside `StateDigest`).
    pub fn camera_set_enabled(&mut self, id: &str, enabled: bool) -> bool {
        if !self
            .entities
            .get(id)
            .is_some_and(|e| e.components.contains_key("virtualCamera"))
        {
            return false;
        }
        self.camera_rig
            .enabled_overrides
            .insert(id.to_string(), enabled);
        true
    }

    /// Promotes `id` to be the active `virtualCamera` with smooth cross-camera blending (outside `StateDigest`).
    pub fn camera_activate(&mut self, id: &str) -> bool {
        let Some(Component::VirtualCamera(vc)) = self
            .entities
            .get(id)
            .and_then(|e| e.components.get("virtualCamera"))
        else {
            return false;
        };
        let top_p = self
            .entities
            .iter()
            .filter_map(|(eid, e)| match e.components.get("virtualCamera") {
                Some(Component::VirtualCamera(c)) if e.alive => Some(
                    self.camera_rig
                        .priority_overrides
                        .get(eid)
                        .copied()
                        .unwrap_or(c.priority),
                ),
                _ => None,
            })
            .max()
            .unwrap_or(vc.priority);
        let target_p = top_p.saturating_add(1);
        let prev = self.camera_rig.active_vcam.clone();
        let dur = vc.blend_duration_s.max(0.0);
        let curve = vc.blend_curve;
        self.camera_rig
            .enabled_overrides
            .insert(id.to_string(), true);
        self.camera_rig
            .priority_overrides
            .insert(id.to_string(), target_p);
        if prev.as_deref() != Some(id) {
            self.camera_rig.prev_vcam = prev;
            self.camera_rig.active_vcam = Some(id.to_string());
            self.camera_rig.blend_elapsed_s = 0.0;
            self.camera_rig.blend_duration_s = dur;
            self.camera_rig.blend_curve = curve;
        }
        true
    }

    /// Adds trauma-based camera shake (strictly outside `StateDigest`).
    pub fn camera_shake(&mut self, trauma: f32, duration_s: f32) -> bool {
        if !trauma.is_finite() || trauma <= 0.0 {
            return false;
        }
        let dur = if duration_s.is_finite() && duration_s > 0.01 {
            duration_s
        } else {
            0.35
        };
        let added = trauma.clamp(0.0, 1.0);
        self.camera_rig.shake_trauma = (self.camera_rig.shake_trauma + added).min(1.0);
        self.camera_rig.shake_decay_per_s = self.camera_rig.shake_trauma / dur;
        self.camera_rig.shake_max_offset = 0.45;
        true
    }

    pub fn active_virtual_camera_id(&self) -> Option<&str> {
        self.camera_rig.active_vcam.as_deref()
    }

    /// Triggers a deterministic damped impulse hit-reaction on a rigged entity (`v3.0.0`, `GAP-G4`).
    pub fn trigger_hit_reaction(&mut self, id: &str, impulse: [f32; 3], duration_s: f32) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if !ent.alive {
            return false;
        }
        let clean_imp = [
            if impulse[0].is_finite() {
                impulse[0]
            } else {
                0.0
            },
            if impulse[1].is_finite() {
                impulse[1]
            } else {
                0.0
            },
            if impulse[2].is_finite() {
                impulse[2]
            } else {
                0.0
            },
        ];
        let dur = if duration_s.is_finite() && duration_s > 0.01 {
            duration_s
        } else {
            0.35
        };
        ent.hit_reaction = Some(zulvox_anim::HitReactionState {
            impulse: clean_imp,
            elapsed_s: 0.0,
            duration_s: dur,
        });
        self.state_revision += 1;
        true
    }

    /// Reads a blackboard entry on an entity carrying a `BehaviorComponent`.
    pub fn ai_get_blackboard(
        &self,
        id: &str,
        key: &str,
    ) -> Option<zulvox_contract::BlackboardValue> {
        self.entities
            .get(id)?
            .behavior_state
            .as_ref()?
            .blackboard
            .get(key)
            .cloned()
    }

    /// Sets a blackboard entry deterministically on an entity carrying a `BehaviorComponent`.
    pub fn ai_set_blackboard(
        &mut self,
        id: &str,
        key: &str,
        value: zulvox_contract::BlackboardValue,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut bt) = ent.behavior_state else {
            return false;
        };
        bt.blackboard.insert(key.to_string(), value.scrubbed());
        self.state_revision += 1;
        true
    }

    /// Returns the currently running behavior tree node ID for `id`, if any.
    pub fn ai_running_node(&self, id: &str) -> Option<String> {
        self.entities
            .get(id)?
            .behavior_state
            .as_ref()?
            .running_node
            .clone()
    }

    /// Resets an entity's behavior tree timers and blackboard back to document defaults.
    pub fn ai_reset_tree(&mut self, id: &str) -> bool {
        let tree_id = match self
            .entities
            .get(id)
            .and_then(|e| e.behavior_state.as_ref())
        {
            Some(bt) => bt.tree_id.clone(),
            None => return false,
        };
        let doc = self.behavior_trees.get(&tree_id).cloned();
        if let Some(ent) = self.entities.get_mut(id)
            && let Some(ref mut bt) = ent.behavior_state
        {
            bt.reset(doc.as_ref());
            self.state_revision += 1;
            return true;
        }
        false
    }

    /// Enables or disables behavior tree ticking on `id`.
    pub fn ai_set_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut bt) = ent.behavior_state else {
            return false;
        };
        bt.enabled = enabled;
        if let Some(Component::Behavior(bc)) = ent.components.get_mut("behavior") {
            bc.enabled = enabled;
        }
        self.state_revision += 1;
        true
    }

    /// Enables or disables a dynamic carving `navObstacle` and invalidates the cached `NavGrid`.
    pub fn set_nav_obstacle_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(Component::NavObstacle(no)) = ent.components.get_mut("navObstacle") else {
            return false;
        };
        no.enabled = enabled;
        self.nav_grid = None;
        self.state_revision += 1;
        true
    }

    /// Enables or disables an off-mesh `navLink` and invalidates the cached `NavGrid`.
    pub fn set_nav_link_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(Component::NavLink(nl)) = ent.components.get_mut("navLink") else {
            return false;
        };
        nl.enabled = enabled;
        self.nav_grid = None;
        self.state_revision += 1;
        true
    }

    /// Evaluates a `spline` component in world space at normalized arc-length `t_01`.
    pub fn sample_spline_world(
        &self,
        id: &str,
        t_01: f32,
    ) -> Option<zulvox_contract::SplineSample> {
        let ent = self.entities.get(id)?;
        let Some(Component::Spline(sp)) = ent.components.get("spline") else {
            return None;
        };
        let wt = &ent.world_transform;
        zulvox_contract::sample_spline_world(sp, wt.position, wt.rotation, wt.scale, t_01)
    }

    pub fn sequence_play(&mut self, id: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut st) = ent.sequence_state else {
            return false;
        };
        st.playing = true;
        true
    }

    pub fn sequence_pause(&mut self, id: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(ref mut st) = ent.sequence_state else {
            return false;
        };
        st.playing = false;
        true
    }

    pub fn sequence_stop(&mut self, id: &str) -> bool {
        let seq_id = {
            let Some(ent) = self.entities.get_mut(id) else {
                return false;
            };
            let Some(ref mut st) = ent.sequence_state else {
                return false;
            };
            st.playing = false;
            st.time_s = 0.0;
            st.last_fired_time_s = -1.0;
            st.sequence_id.clone()
        };
        if let Some(doc) = self.sequences.get(&seq_id).cloned() {
            let samples = crate::sequence::sample_sequence_at(&doc, 0.0);
            self.apply_sequence_samples(&samples);
        }
        true
    }

    pub fn sequence_seek(&mut self, id: &str, time_s: f32) -> bool {
        if !time_s.is_finite() {
            return false;
        }
        let (seq_id, clamped_t) = {
            let Some(ent) = self.entities.get_mut(id) else {
                return false;
            };
            let Some(ref mut st) = ent.sequence_state else {
                return false;
            };
            let dur = self
                .sequences
                .get(&st.sequence_id)
                .map(|d| d.duration_s.max(0.0))
                .unwrap_or(f32::MAX);
            let t = time_s.clamp(0.0, dur);
            st.time_s = canonical_zero_f32(t);
            st.last_fired_time_s = st.time_s;
            (st.sequence_id.clone(), st.time_s)
        };
        if let Some(doc) = self.sequences.get(&seq_id).cloned() {
            let samples = crate::sequence::sample_sequence_at(&doc, clamped_t);
            self.apply_sequence_samples(&samples);
        }
        true
    }

    pub fn sequence_time(&self, id: &str) -> Option<f32> {
        self.entities
            .get(id)?
            .sequence_state
            .as_ref()
            .map(|s| s.time_s)
    }

    pub fn sequence_is_playing(&self, id: &str) -> Option<bool> {
        self.entities
            .get(id)?
            .sequence_state
            .as_ref()
            .map(|s| s.playing)
    }

    fn apply_sequence_samples(
        &mut self,
        samples: &[(String, String, crate::sequence::SequenceSample)],
    ) {
        let mut any_tx = false;
        for (target_id, prop, sample) in samples {
            let Some(ent) = self.entities.get_mut(target_id) else {
                continue;
            };
            if !ent.alive {
                continue;
            }
            let mut sync_physics = false;
            match (prop.as_str(), sample) {
                ("position", crate::sequence::SequenceSample::Vec3(v)) => {
                    ent.transform.position = *v;
                    sync_physics = true;
                    any_tx = true;
                }
                ("rotation", crate::sequence::SequenceSample::Quat(q)) => {
                    ent.transform.rotation = *q;
                    sync_physics = true;
                    any_tx = true;
                }
                ("scale", crate::sequence::SequenceSample::Vec3(s)) => {
                    ent.transform.scale = *s;
                    any_tx = true;
                }
                ("visible", crate::sequence::SequenceSample::Bool(vis)) => {
                    ent.visible = *vis;
                }
                ("fov", crate::sequence::SequenceSample::Float(fov)) => {
                    if let Some(Component::Camera(cam)) = ent.components.get_mut("camera") {
                        cam.fov = Some(*fov);
                    }
                }
                _ => {}
            }
            if sync_physics
                && (ent.components.contains_key("collider")
                    || ent.components.contains_key("rigidbody"))
            {
                let pos = ent.transform.position;
                let rot = ent.transform.rotation;
                self.physics.set_pose(target_id, pos, rot);
            }
        }
        if any_tx {
            self.refresh_world_transforms_inner(false);
        }
    }

    /// Loads any `animgraph` assets declared in `scene.assets` (or entity `animator.graph` paths) from `root`.
    pub fn load_anim_graphs_from_root(&mut self, root: &std::path::Path) {
        for (key, decl) in &self.scene.assets {
            if decl.kind == zulvox_contract::AssetKind::AnimGraph {
                let path = root.join(&decl.path);
                if let Ok(text) = fs::read_to_string(&path)
                    && let Ok(doc) = zulvox_contract::parse_anim_graph_json(&text)
                {
                    self.anim_graphs.insert(key.clone(), doc);
                }
            } else if decl.kind == zulvox_contract::AssetKind::Mesh {
                let path = root.join(&decl.path);
                if path.is_file()
                    && zulvox_anim::is_skinned_gltf(&path)
                    && let Ok(asset) = zulvox_anim::load_skinned_gltf(&path)
                {
                    let durs: BTreeMap<String, f32> = asset
                        .clips
                        .iter()
                        .map(|(k, c)| (k.clone(), c.duration_s))
                        .collect();
                    self.anim_clip_durations.insert(key.clone(), durs);
                }
            }
        }
        let extra_paths: Vec<String> = self
            .entities
            .values()
            .filter_map(|e| match e.components.get("animator") {
                Some(Component::Animator(a)) => a.graph.clone(),
                _ => None,
            })
            .filter(|k| !self.anim_graphs.contains_key(k))
            .collect();
        for gpath in extra_paths {
            let full = root.join(&gpath);
            if let Ok(text) = fs::read_to_string(&full)
                && let Ok(doc) = zulvox_contract::parse_anim_graph_json(&text)
            {
                self.anim_graphs.insert(gpath, doc);
            }
        }
    }

    /// Registers an [`zulvox_contract::AnimGraphDocument`] programmatically under `key`.
    pub fn register_anim_graph(
        &mut self,
        key: impl Into<String>,
        graph: zulvox_contract::AnimGraphDocument,
    ) {
        self.anim_graphs.insert(key.into(), graph);
    }

    /// Returns a loaded animation graph document by asset key or path.
    pub fn anim_graph(&self, key: &str) -> Option<&zulvox_contract::AnimGraphDocument> {
        self.anim_graphs.get(key)
    }

    /// Returns the active animation graph state name for `id`, falling back to `anim_clip`.
    pub fn anim_state_name(&self, id: &str) -> Option<String> {
        let ent = self.entities.get(id)?;
        ent.anim_graph_state
            .as_ref()
            .map(|gs| gs.current_state.clone())
            .or_else(|| ent.anim_clip.clone())
    }

    fn ensure_entity_anim_graph_state(&mut self, id: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if ent.anim_graph_state.is_some() {
            return true;
        }
        let Some(Component::Animator(anim)) = ent.components.get("animator") else {
            return false;
        };
        let Some(ref gkey) = anim.graph else {
            return false;
        };
        let Some(graph) = self.anim_graphs.get(gkey) else {
            return false;
        };
        ent.anim_graph_state = Some(zulvox_anim::AnimGraphState::from_graph(graph));
        true
    }

    /// Sets a float parameter on an entity's animation graph.
    pub fn set_anim_param_float(&mut self, id: &str, name: &str, value: f32) -> bool {
        if !self.ensure_entity_anim_graph_state(id) {
            return false;
        }
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if let Some(ref mut gs) = ent.anim_graph_state {
            gs.set_float(name, value);
            self.state_revision += 1;
            return true;
        }
        false
    }

    /// Sets a bool parameter on an entity's animation graph.
    pub fn set_anim_param_bool(&mut self, id: &str, name: &str, value: bool) -> bool {
        if !self.ensure_entity_anim_graph_state(id) {
            return false;
        }
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if let Some(ref mut gs) = ent.anim_graph_state {
            gs.set_bool(name, value);
            self.state_revision += 1;
            return true;
        }
        false
    }

    /// Reads a parameter value from an entity's animation graph.
    pub fn get_anim_param(&self, id: &str, name: &str) -> Option<zulvox_anim::AnimParamValue> {
        self.entities
            .get(id)?
            .anim_graph_state
            .as_ref()?
            .params
            .get(name)
            .copied()
    }

    /// Sets a world-space target override (and optional blend weight) for an entity IK chain.
    pub fn set_ik_target(
        &mut self,
        id: &str,
        chain: &str,
        target: [f32; 3],
        weight: Option<f32>,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if !ent.alive || chain.trim().is_empty() {
            return false;
        }
        let (clean_t, scrubbed) = scrub_vec3(target);
        self.nonfinite_scrubbed += scrubbed;
        let entry = ent.ik_overrides.entry(chain.to_string()).or_default();
        entry.target = Some(clean_t);
        entry.enabled = Some(true);
        if let Some(w) = weight
            && w.is_finite()
        {
            entry.weight = Some(w.clamp(0.0, 1.0));
        }
        self.state_revision += 1;
        true
    }

    /// Clears the target override on an entity IK chain.
    pub fn clear_ik_target(&mut self, id: &str, chain: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let removed = ent.ik_overrides.remove(chain).is_some();
        if removed {
            self.state_revision += 1;
        }
        removed
    }

    /// Sets the blend weight (`0..=1`) for an entity IK chain.
    pub fn set_ik_weight(&mut self, id: &str, chain: &str, weight: f32) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if !ent.alive || chain.trim().is_empty() || !weight.is_finite() {
            return false;
        }
        let entry = ent.ik_overrides.entry(chain.to_string()).or_default();
        entry.weight = Some(weight.clamp(0.0, 1.0));
        self.state_revision += 1;
        true
    }

    fn resolve_saves_dir(&self) -> Option<PathBuf> {
        if let Some(ref paths) = self.storage_paths {
            return Some(paths.saves_dir());
        }
        self.project_root
            .as_ref()
            .map(|root| root.join(".zulvox").join("saves"))
    }

    fn resolve_save_slot_path(&self, slot: &str) -> Result<Option<PathBuf>, String> {
        validate_slot_name(slot).map_err(|e| e.to_string())?;
        if let Some(ref paths) = self.storage_paths {
            return paths
                .save_slot_path(slot)
                .map(Some)
                .map_err(|e| e.to_string());
        }
        Ok(self.project_root.as_ref().map(|root| {
            root.join(".zulvox")
                .join("saves")
                .join(format!("{slot}.save.json"))
        }))
    }

    fn parse_save_slot_bytes(bytes: &[u8]) -> Result<SaveSlotDocument, String> {
        let mut doc: SaveSlotDocument =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid save slot schema: {e}"))?;
        migrate_save_slot_doc(&mut doc);
        Ok(doc)
    }

    fn read_save_slot_with_backup(path: &Path) -> Result<Option<SaveSlotDocument>, String> {
        let bak = StoragePaths::backup_path(path);
        let primary_err = match fs::read(path) {
            Ok(bytes) => match Self::parse_save_slot_bytes(&bytes) {
                Ok(doc) => return Ok(Some(doc)),
                Err(err) => err,
            },
            Err(err) => {
                if err.kind() == std::io::ErrorKind::NotFound && !bak.is_file() {
                    return Ok(None);
                }
                err.to_string()
            }
        };

        if !bak.is_file() {
            return Err(format!(
                "save file '{}' is corrupt or unreadable ({primary_err}); backup unavailable",
                path.display()
            ));
        }

        match fs::read(&bak) {
            Ok(bak_bytes) => match Self::parse_save_slot_bytes(&bak_bytes) {
                Ok(doc) => Ok(Some(doc)),
                Err(bak_err) => Err(format!(
                    "save file '{}' failed ({primary_err}) and backup '{}' also failed ({bak_err})",
                    path.display(),
                    bak.display()
                )),
            },
            Err(err) => Err(format!(
                "save file '{}' failed ({primary_err}) and backup '{}' could not be read ({err})",
                path.display(),
                bak.display()
            )),
        }
    }

    fn write_save_slot_durable_with_backup(path: &Path, bytes: &[u8]) -> Result<(), String> {
        let bak = StoragePaths::backup_path(path);
        if path.is_file()
            && let Ok(existing) = fs::read(path)
            && Self::parse_save_slot_bytes(&existing).is_ok()
        {
            atomic_replace_file(&bak, &existing).map_err(|e| e.to_string())?;
        }
        atomic_replace_file(path, bytes).map_err(|e| e.to_string())
    }

    pub fn save_list(&self) -> Vec<SaveSlotDocument> {
        let mut merged: BTreeMap<String, SaveSlotDocument> = BTreeMap::new();
        if self.save_disk_enabled
            && let Some(dir) = self.resolve_saves_dir()
            && let Ok(rd) = fs::read_dir(dir)
        {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.is_file()
                    && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                    && fname.ends_with(".save.json")
                    && let Ok(Some(doc)) = Self::read_save_slot_with_backup(&path)
                    && !self.speculative_deleted_saves.contains(&doc.slot)
                {
                    merged.insert(doc.slot.clone(), doc);
                }
            }
        }
        for (slot, doc) in &self.in_memory_saves {
            merged.insert(slot.clone(), doc.clone());
        }
        merged.into_values().collect()
    }

    /// Strict variant of [`World::save_list`] that propagates disk IO/corruption errors (`W3`).
    pub fn save_list_checked(&self) -> Result<Vec<SaveSlotDocument>, String> {
        let mut merged: BTreeMap<String, SaveSlotDocument> = BTreeMap::new();
        if self.save_disk_enabled
            && let Some(dir) = self.resolve_saves_dir()
            && dir.is_dir()
        {
            let rd = fs::read_dir(&dir).map_err(|e| e.to_string())?;
            for entry_res in rd {
                let entry = entry_res.map_err(|e| e.to_string())?;
                let path = entry.path();
                if path.is_file()
                    && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                    && fname.ends_with(".save.json")
                    && let Some(doc) = Self::read_save_slot_with_backup(&path)?
                    && !self.speculative_deleted_saves.contains(&doc.slot)
                {
                    merged.insert(doc.slot.clone(), doc);
                }
            }
        }
        for (slot, doc) in &self.in_memory_saves {
            merged.insert(slot.clone(), doc.clone());
        }
        Ok(merged.into_values().collect())
    }

    pub fn save_read(&self, slot: &str) -> Result<Option<(SaveSlotDocument, bool)>, String> {
        validate_slot_name(slot).map_err(|e| e.to_string())?;
        if let Some(doc) = self.in_memory_saves.get(slot) {
            return Ok(Some((doc.clone(), doc.verify_checksum())));
        }
        if self.speculative_deleted_saves.contains(slot) {
            return Ok(None);
        }
        if self.save_disk_enabled
            && let Some(path) = self.resolve_save_slot_path(slot)?
            && let Some(doc) = Self::read_save_slot_with_backup(&path)?
        {
            let valid = doc.verify_checksum();
            return Ok(Some((doc, valid)));
        }
        Ok(None)
    }

    pub fn save_write(
        &mut self,
        slot: &str,
        data: BTreeMap<String, serde_json::Value>,
    ) -> Result<SaveSlotDocument, String> {
        validate_slot_name(slot).map_err(|e| e.to_string())?;
        let player_position = self
            .entities
            .values()
            .find(|e| {
                e.alive
                    && (e.components.contains_key("controller")
                        || e.tags.iter().any(|t| t == "player"))
            })
            .map(|e| e.world_transform.position);
        let timestamp_unix_s = if self.save_disk_enabled
            && self.effect_confirmation_mode == EffectConfirmationMode::Immediate
        {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        } else {
            0
        };
        let mut doc = SaveSlotDocument {
            schema_version: SCHEMA_VERSION,
            slot: slot.to_string(),
            scene: self.scene.meta.name.clone(),
            tick: self.clock.tick,
            seed: self.seed,
            timestamp_unix_s,
            goals_reached: self.goals_reached.iter().cloned().collect(),
            player_position,
            data,
            state_digest: Some(self.digest().overall),
            checksum: String::new(),
        };
        doc.checksum = doc.compute_checksum();
        self.speculative_deleted_saves.remove(slot);
        match self.effect_confirmation_mode {
            EffectConfirmationMode::Immediate => {
                if self.save_disk_enabled
                    && let Some(path) = self.resolve_save_slot_path(slot)?
                {
                    let json = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
                    Self::write_save_slot_durable_with_backup(
                        &path,
                        format!("{json}\n").as_bytes(),
                    )?;
                }
            }
            EffectConfirmationMode::SpeculativeRollback => {
                let key = self.alloc_effect_key(format!("save:{slot}"));
                self.enqueue_speculative_effect(
                    key,
                    IrreversibleEffect::SaveWrite {
                        slot: slot.to_string(),
                        document: doc.clone(),
                    },
                );
            }
        }
        self.in_memory_saves.insert(slot.to_string(), doc.clone());
        Ok(doc)
    }

    pub fn save_delete(&mut self, slot: &str) -> Result<bool, String> {
        validate_slot_name(slot).map_err(|e| e.to_string())?;
        let mut removed = self.in_memory_saves.remove(slot).is_some();
        match self.effect_confirmation_mode {
            EffectConfirmationMode::Immediate => {
                if self.save_disk_enabled
                    && let Some(path) = self.resolve_save_slot_path(slot)?
                {
                    if path.is_file() {
                        fs::remove_file(&path).map_err(|e| e.to_string())?;
                        removed = true;
                    }
                    let bak = StoragePaths::backup_path(&path);
                    if bak.is_file() {
                        fs::remove_file(&bak).map_err(|e| e.to_string())?;
                        removed = true;
                    }
                }
            }
            EffectConfirmationMode::SpeculativeRollback => {
                if self.save_disk_enabled
                    && let Some(path) = self.resolve_save_slot_path(slot)?
                {
                    let bak = StoragePaths::backup_path(&path);
                    if !self.speculative_deleted_saves.contains(slot)
                        && (path.is_file() || bak.is_file())
                    {
                        removed = true;
                    }
                }
                self.speculative_deleted_saves.insert(slot.to_string());
                let key = self.alloc_effect_key(format!("save:{slot}"));
                self.enqueue_speculative_effect(
                    key,
                    IrreversibleEffect::SaveDelete {
                        slot: slot.to_string(),
                    },
                );
            }
        }
        Ok(removed)
    }

    pub fn play_anim(
        &mut self,
        id: &str,
        clip: &str,
        looped: Option<bool>,
        speed: Option<f32>,
        blend_s: Option<f32>,
        restart: bool,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        if !ent.alive || clip.trim().is_empty() {
            return false;
        }
        let default_blend = match ent.components.get("animator") {
            Some(Component::Animator(a)) => a.blend_s,
            _ => 0.15,
        };
        let changed = ent.anim_clip.as_deref() != Some(clip);
        if changed || restart {
            if changed {
                ent.anim_prev_clip = ent.anim_clip.clone();
                ent.anim_prev_time = ent.anim_time;
                ent.anim_blend_elapsed = 0.0;
                ent.anim_blend_duration = blend_s.unwrap_or(default_blend).max(0.0);
            }
            ent.anim_clip = Some(clip.to_string());
            ent.anim_time = 0.0;
        }
        if let Some(l) = looped {
            ent.anim_loop_override = Some(l);
        }
        if let Some(s) = speed
            && s.is_finite()
        {
            ent.anim_speed_override = Some(s.max(0.0));
        }
        ent.anim_auto_override = Some(false);
        ent.anim_playing = true;
        self.state_revision += 1;
        true
    }

    pub fn stop_anim(&mut self, id: &str) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        ent.anim_playing = false;
        self.state_revision += 1;
        true
    }

    pub fn set_auto_locomotion(&mut self, id: &str, enabled: bool) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        ent.anim_auto_override = Some(enabled);
        if enabled {
            ent.anim_loop_override = None;
            ent.anim_speed_override = None;
            ent.anim_playing = true;
        }
        self.state_revision += 1;
        true
    }

    pub fn set_entity_position(&mut self, id: &str, position: [f32; 3]) -> Result<(), SimError> {
        let (clean_pos, scrubbed) = scrub_vec3(position);
        self.nonfinite_scrubbed += scrubbed;
        let (rot, has_parent) = {
            let ent = self
                .entities
                .get_mut(id)
                .ok_or_else(|| SimError::EntityNotFound(id.to_string()))?;
            ent.transform.position = clean_pos;
            (ent.transform.rotation, ent.parent.is_some())
        };
        if !has_parent {
            self.physics.set_pose(id, clean_pos, rot);
        }
        self.refresh_world_transforms();
        self.state_revision += 1;
        Ok(())
    }

    pub fn set_entity_rotation(&mut self, id: &str, rotation: [f32; 4]) -> Result<(), SimError> {
        let (clean_rot, scrubbed) = scrub_quat(rotation);
        self.nonfinite_scrubbed += scrubbed;
        let has_parent = {
            let ent = self
                .entities
                .get_mut(id)
                .ok_or_else(|| SimError::EntityNotFound(id.to_string()))?;
            ent.transform.rotation = clean_rot;
            ent.parent.is_some()
        };
        if !has_parent {
            self.physics.set_body_rotation(id, clean_rot);
        }
        self.camera_orbit.remove(id);
        if self.in_script_step {
            self.script_rotated_entities.insert(id.to_string());
        }
        self.refresh_world_transforms();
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
        self.refresh_world_transforms();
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

    /// Updates an entity's `mesh.material` asset reference (`None` clears it) (`v2.6.0`).
    pub fn set_entity_material(&mut self, id: &str, material_key: Option<String>) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        let Some(Component::Mesh(mesh)) = ent.components.get_mut("mesh") else {
            return false;
        };
        mesh.material = material_key.and_then(|k| {
            let trimmed = k.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        self.state_revision += 1;
        true
    }

    /// Enables or disables emission on an entity's deterministic ribbon trail (`v2.6.0`).
    pub fn set_trail_emitting(&mut self, id: &str, emitting: bool) -> bool {
        let ok = self.vfx.set_trail_emitting(id, emitting);
        if ok {
            if let Some(ent) = self.entities.get_mut(id)
                && let Some(Component::Trail(tc)) = ent.components.get_mut("trail")
            {
                tc.emitting = emitting;
            }
            self.state_revision += 1;
        }
        ok
    }

    /// Clears all sampled ribbon trail vertices on an entity (`v2.6.0`).
    pub fn clear_trail(&mut self, id: &str) -> bool {
        let ok = self.vfx.clear_trail(id);
        if ok {
            self.state_revision += 1;
        }
        ok
    }

    /// Sets runtime sprite texture and optional spritesheet override strictly outside `StateDigest` (`v3.4.0`, `GAP-4`).
    pub fn set_sprite_asset(
        &mut self,
        id: &str,
        texture_key: Option<String>,
        sheet_key: Option<String>,
    ) -> bool {
        let Some(ent) = self.entities.get(id) else {
            return false;
        };
        if !ent.alive || !ent.components.contains_key("sprite") {
            return false;
        }
        let ov = self.sprite_overrides.entry(id.to_string()).or_default();
        ov.asset = Some(texture_key.and_then(|k| {
            let trimmed = k.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }));
        ov.sheet = sheet_key.and_then(|k| {
            let trimmed = k.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        true
    }

    /// Sets runtime sprite flip overrides strictly outside `StateDigest` (`v3.4.0`, `GAP-4`).
    pub fn set_sprite_flip(&mut self, id: &str, flip_x: bool, flip_y: Option<bool>) -> bool {
        let Some(ent) = self.entities.get(id) else {
            return false;
        };
        if !ent.alive || !ent.components.contains_key("sprite") {
            return false;
        }
        let ov = self.sprite_overrides.entry(id.to_string()).or_default();
        ov.flip_x = Some(flip_x);
        if let Some(fy) = flip_y {
            ov.flip_y = Some(fy);
        }
        true
    }

    /// Sets runtime sprite color tint (validated hex) and optional opacity outside `StateDigest` (`v3.4.0`, `GAP-4`).
    pub fn set_sprite_color(&mut self, id: &str, hex: &str, opacity: Option<f32>) -> bool {
        let trimmed = hex.trim();
        if !is_valid_hex_color(trimmed) {
            return false;
        }
        if let Some(op) = opacity
            && !op.is_finite()
        {
            return false;
        }
        let Some(ent) = self.entities.get(id) else {
            return false;
        };
        if !ent.alive || !ent.components.contains_key("sprite") {
            return false;
        }
        let ov = self.sprite_overrides.entry(id.to_string()).or_default();
        ov.color = Some(Some(trimmed.to_string()));
        if let Some(op) = opacity {
            ov.opacity = Some(op.clamp(0.0, 1.0));
        }
        true
    }

    /// Sets runtime 1D palette LUT override strictly outside `StateDigest` (`v3.4.0`, `GAP-4`).
    pub fn set_sprite_palette(&mut self, id: &str, palette_asset_key: Option<String>) -> bool {
        let Some(ent) = self.entities.get(id) else {
            return false;
        };
        if !ent.alive || !ent.components.contains_key("sprite") {
            return false;
        }
        let ov = self.sprite_overrides.entry(id.to_string()).or_default();
        ov.palette_lut = Some(palette_asset_key.and_then(|k| {
            let trimmed = k.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }));
        true
    }

    /// Sets runtime `sprite.visible` override strictly outside `StateDigest` (`v3.4.0`, `GAP-10`).
    pub fn set_sprite_visible(&mut self, id: &str, visible: bool) -> bool {
        let Some(ent) = self.entities.get(id) else {
            return false;
        };
        if !ent.alive || !ent.components.contains_key("sprite") {
            return false;
        }
        let ov = self.sprite_overrides.entry(id.to_string()).or_default();
        ov.visible = Some(visible);
        true
    }

    /// Returns effective sprite visibility (`sprite_overrides.visible` -> `sprite.visible`), or `None` if no sprite.
    pub fn effective_sprite_visible(&self, id: &str) -> Option<bool> {
        let ent = self.entities.get(id)?;
        let Component::Sprite(sp) = ent.components.get("sprite")? else {
            return None;
        };
        Some(
            self.sprite_overrides
                .get(id)
                .and_then(|o| o.visible)
                .unwrap_or(sp.visible),
        )
    }

    /// Returns effective entity visibility (`alive && entity.visible && sprite_visible`) (`v3.4.0`, `GAP-9`/`GAP-10`).
    pub fn effective_entity_visible(&self, id: &str) -> Option<bool> {
        let ent = self.entities.get(id)?;
        let sprite_vis = self.effective_sprite_visible(id).unwrap_or(true);
        Some(ent.alive && ent.visible && sprite_vis)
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

    pub fn overlaps_with_mask(&self, id: &str, layer_mask: Option<u32>) -> Vec<String> {
        self.physics.overlaps_with_mask(id, layer_mask)
    }

    pub fn set_collision_groups(&mut self, id: &str, layer: u32, mask: u32) -> bool {
        let ok = self.physics.set_collision_groups(id, layer, mask);
        if ok
            && let Some(ent) = self.entities.get_mut(id)
            && let Some(Component::Collider(c)) = ent.components.get_mut("collider")
        {
            c.collision_layer = layer;
            c.collision_mask = mask;
            self.state_revision += 1;
        }
        ok
    }

    pub fn set_joint_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let ok = self.physics.set_joint_enabled(id, enabled);
        if ok && let Some(ent) = self.entities.get_mut(id) {
            ent.joint_enabled = Some(enabled);
            if let Some(Component::Joint(j)) = ent.components.get_mut("joint") {
                j.enabled = enabled;
            }
            self.state_revision += 1;
        }
        ok
    }

    pub fn set_joint_motor(
        &mut self,
        id: &str,
        target_vel: f32,
        max_force: Option<f32>,
        damping: Option<f32>,
    ) -> bool {
        let (clean_vel, s1) = zulvox_contract::scrub_f32(target_vel);
        self.nonfinite_scrubbed += u64::from(s1);
        let clean_mf = max_force.map(|v| {
            let (cv, s) = zulvox_contract::scrub_f32(v);
            self.nonfinite_scrubbed += u64::from(s);
            cv
        });
        let clean_damp = damping.map(|v| {
            let (cv, s) = zulvox_contract::scrub_f32(v);
            self.nonfinite_scrubbed += u64::from(s);
            cv
        });
        let ok = self
            .physics
            .set_joint_motor(id, clean_vel, clean_mf, clean_damp);
        if ok && let Some(ent) = self.entities.get_mut(id) {
            ent.joint_motor_target = Some(clean_vel);
            if let Some(Component::Joint(j)) = ent.components.get_mut("joint") {
                j.motor_target_velocity = Some(clean_vel);
                j.motor_target_position = None;
                if let Some(mf) = clean_mf {
                    j.motor_max_force = Some(mf);
                }
                if let Some(d) = clean_damp {
                    j.motor_damping = Some(d);
                }
            }
            self.state_revision += 1;
        }
        ok
    }

    pub fn set_joint_motor_position(
        &mut self,
        id: &str,
        target_pos: f32,
        stiffness: Option<f32>,
        damping: Option<f32>,
        max_force: Option<f32>,
    ) -> bool {
        let (clean_pos, s1) = zulvox_contract::scrub_f32(target_pos);
        self.nonfinite_scrubbed += u64::from(s1);
        let clean_stiff = stiffness.map(|v| {
            let (cv, s) = zulvox_contract::scrub_f32(v);
            self.nonfinite_scrubbed += u64::from(s);
            cv
        });
        let clean_damp = damping.map(|v| {
            let (cv, s) = zulvox_contract::scrub_f32(v);
            self.nonfinite_scrubbed += u64::from(s);
            cv
        });
        let clean_mf = max_force.map(|v| {
            let (cv, s) = zulvox_contract::scrub_f32(v);
            self.nonfinite_scrubbed += u64::from(s);
            cv
        });
        let ok =
            self.physics
                .set_joint_motor_position(id, clean_pos, clean_stiff, clean_damp, clean_mf);
        if ok && let Some(ent) = self.entities.get_mut(id) {
            ent.joint_motor_target = Some(clean_pos);
            if let Some(Component::Joint(j)) = ent.components.get_mut("joint") {
                j.motor_target_position = Some(clean_pos);
                if let Some(st) = clean_stiff {
                    j.motor_stiffness = Some(st);
                }
                if let Some(d) = clean_damp {
                    j.motor_damping = Some(d);
                }
                if let Some(mf) = clean_mf {
                    j.motor_max_force = Some(mf);
                }
            }
            self.state_revision += 1;
        }
        ok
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
        if doc.id.trim().is_empty() {
            loop {
                let seq = self.next_spawn_seq;
                self.next_spawn_seq += 1;
                let cand = format!("spawn_{seq}");
                if !self.entities.contains_key(&cand) {
                    doc.id = cand;
                    break;
                }
            }
        } else if self.entities.contains_key(&doc.id) {
            return Err(SimError::EntityAlreadyExists(doc.id));
        }

        let id = doc.id.clone();
        self.dead_tombstones.remove(&id);
        let space = self.scene.meta.space;
        let ent_state = lifecycle::construct_entity_pass1(self, &doc, space);
        self.entities.insert(id.clone(), ent_state);
        lifecycle::resolve_entity_links_pass2(self, std::slice::from_ref(&id), true, false);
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
        lifecycle::teardown_entity_resources(self, id);
        self.state_revision += 1;
        true
    }

    pub fn set_tombstone_retention_ticks(&mut self, ticks: u64) {
        self.tombstone_retention_ticks = ticks;
    }

    pub fn tombstone_retention_ticks(&self) -> u64 {
        self.tombstone_retention_ticks
    }

    pub fn dead_tombstones(&self) -> &BTreeMap<String, DeadEntityTombstone> {
        &self.dead_tombstones
    }

    pub fn is_entity_dead_or_tombstoned(&self, id: &str) -> bool {
        self.entities.get(id).is_some_and(|e| !e.alive) || self.dead_tombstones.contains_key(id)
    }

    fn cleanup_dead_barrier(&mut self) {
        let dead_ids: Vec<String> = self
            .entities
            .iter()
            .filter(|(_, ent)| !ent.alive)
            .map(|(id, _)| id.clone())
            .collect();
        for id in dead_ids {
            lifecycle::teardown_entity_resources(self, &id);
            self.entities.remove(&id);
            if self.tombstone_retention_ticks > 0 {
                self.dead_tombstones.insert(
                    id,
                    DeadEntityTombstone {
                        tick_died: self.clock.tick,
                    },
                );
            }
        }
        let tick = self.clock.tick;
        let retention = self.tombstone_retention_ticks;
        self.dead_tombstones
            .retain(|_, ts| tick.saturating_sub(ts.tick_died) < retention);
        self.fired_triggers.retain(|k| {
            let mut has_colon = false;
            for (pos, _) in k.match_indices(':') {
                has_colon = true;
                let prefix = &k[..pos];
                if self.entities.contains_key(prefix) || self.dead_tombstones.contains_key(prefix) {
                    return true;
                }
            }
            !has_colon
        });
        self.active_sensor_pairs.retain(|(a, b)| {
            self.entities.get(a).is_some_and(|e| e.alive)
                && self.entities.get(b).is_some_and(|e| e.alive)
        });
    }

    pub fn set_recording_digest_version(&mut self, version: DigestVersion) {
        self.recording_digest_version = version;
    }

    pub fn recording_digest_version(&self) -> DigestVersion {
        self.recording_digest_version
    }

    pub fn enable_recording(&mut self, on: bool) {
        self.recording = on;
        if on {
            if self.recorded_checkpoints.is_empty() {
                self.replay_tick = self.clock.tick;
                self.initial_replay_scene_path = self.active_scene_path.clone();
                self.initial_replay_content_hash = Some(self.replay_content_hash());
                self.recorded_checkpoints.push(DigestCheckpoint {
                    tick: self.replay_tick,
                    digest: self.digest_with_version(self.recording_digest_version),
                });
            } else if self.initial_replay_content_hash.is_none() {
                self.initial_replay_scene_path = self.active_scene_path.clone();
                self.initial_replay_content_hash = Some(self.replay_content_hash());
            }
        }
    }

    /// Returns `true` when deterministic replay recording is enabled on this world (`D4`).
    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Marks that this world stepped with unrecorded networked rollback inputs (`D4`).
    pub fn mark_unrecorded_net_inputs(&mut self) {
        self.unrecorded_net_inputs = true;
    }

    /// Computes a deterministic SHA-256 content fingerprint of the active scene & input config (`D4`).
    pub fn replay_content_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update((self.scene.meta.name.len() as u64).to_le_bytes());
        h.update(self.scene.meta.name.as_bytes());
        let space = self.scene.meta.space.as_str();
        h.update((space.len() as u64).to_le_bytes());
        h.update(space.as_bytes());
        h.update(self.clock.tick_rate.to_le_bytes());
        for g in self.effective_gravity() {
            let c = canonical_zero_f32(if g.is_finite() { g } else { 0.0 });
            h.update(c.to_le_bytes());
        }
        let assets_json = serde_json::to_string(&self.scene.assets).unwrap_or_default();
        h.update((assets_json.len() as u64).to_le_bytes());
        h.update(assets_json.as_bytes());
        let entities_json = serde_json::to_string(&self.scene.entities).unwrap_or_default();
        h.update((entities_json.len() as u64).to_le_bytes());
        h.update(entities_json.as_bytes());
        let input_json = serde_json::to_string(&self.input_map).unwrap_or_default();
        h.update((input_json.len() as u64).to_le_bytes());
        h.update(input_json.as_bytes());
        hex::encode(h.finalize())
    }

    fn update_checkpoint_at_current_replay_tick(&mut self) {
        if self.recording
            && self
                .recorded_checkpoints
                .last()
                .is_some_and(|c| c.tick == self.replay_tick)
        {
            let digest = self.digest_with_version(self.recording_digest_version);
            if let Some(last) = self.recorded_checkpoints.last_mut() {
                last.digest = digest;
            }
        }
    }

    pub fn export_replay(&self, scene_name: impl Into<String>) -> ReplayFile {
        let total_ticks = if self.recording || self.replay_tick > 0 {
            self.replay_tick
        } else {
            self.clock.tick
        };
        let final_digest = self.digest_with_version(self.recording_digest_version);
        let mut checkpoints = self.recorded_checkpoints.clone();
        if let Some(last) = checkpoints.last_mut()
            && last.tick == total_ticks
        {
            last.digest = final_digest.clone();
        } else {
            checkpoints.push(DigestCheckpoint {
                tick: total_ticks,
                digest: final_digest.clone(),
            });
        }
        ReplayFile {
            format: "zulvox-replay".to_string(),
            version: 2,
            scene_name: scene_name.into(),
            seed: self.seed,
            tick_rate: self.clock.tick_rate,
            total_ticks,
            inputs: self.recorded_inputs.clone(),
            checkpoints,
            scene_path: self
                .initial_replay_scene_path
                .clone()
                .or_else(|| self.active_scene_path.clone()),
            content_hash: Some(
                self.initial_replay_content_hash
                    .clone()
                    .unwrap_or_else(|| self.replay_content_hash()),
            ),
            final_digest: Some(final_digest),
            commands: self.recorded_commands.clone(),
            unrecorded_net_inputs: self.unrecorded_net_inputs,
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
            simulation_paused: self.clock.simulation_paused,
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
                tick: self.replay_tick + 1,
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

    /// Reads the accumulated raw pixel look delta for `player_index` in the current tick.
    pub fn player_look_delta(&self, player_index: u8) -> [f32; 2] {
        self.player_input(player_index).look_delta
    }

    /// Accumulates raw mouse pixel look delta for `player_index` without clamping to `[-1, 1]`.
    pub fn apply_player_look_delta(&mut self, player_index: u8, dx: f32, dy: f32) {
        self.apply_player_input(
            player_index,
            InputCommand {
                action: "look_delta".to_string(),
                pressed: None,
                axis: Some([dx, dy]),
                frames: None,
            },
        );
    }

    /// Returns runtime camera orbit `[yaw_rad, pitch_rad]` if driven by look input or `orbit_yaw_deg`/`orbit_pitch_deg`.
    pub fn camera_orbit_angles(&self, entity_id: &str) -> Option<[f32; 2]> {
        self.camera_orbit.get(entity_id).copied()
    }

    /// Sets runtime camera orbit angles `[yaw_rad, pitch_rad]` for `entity_id`.
    pub fn set_camera_orbit_angles(&mut self, entity_id: &str, yaw_rad: f32, pitch_rad: f32) {
        let yaw = canonical_zero_f32(if yaw_rad.is_finite() {
            wrap_angle_rad(yaw_rad)
        } else {
            0.0
        });
        let pitch = canonical_zero_f32(if pitch_rad.is_finite() {
            pitch_rad
        } else {
            0.0
        });
        self.camera_orbit
            .insert(entity_id.to_string(), [yaw, pitch]);
        self.state_revision += 1;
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

    pub fn net_lobby(&self) -> &NetLobbyState {
        &self.net_lobby
    }

    /// Applies a built-in `ui-net-*` lobby action strictly outside `StateDigest` (`v3.4.0`).
    pub fn apply_net_lobby_action(&mut self, action: &str) -> Result<NetLobbyState, String> {
        if action == "ui-net-host" {
            self.net_lobby.mode = "hosting".to_string();
            self.net_lobby.addr = Some("0.0.0.0:7800".to_string());
            self.net_lobby.ready = true;
            self.net_lobby.spectators = 0;
            self.net_lobby.players = vec![NetLobbyPeer {
                slot_id: 0,
                player_index: Some(0),
                name: "Host".to_string(),
                ready: true,
            }];
            Ok(self.net_lobby.clone())
        } else if let Some(raw_addr) = action.strip_prefix("ui-net-join:") {
            let trimmed = raw_addr.trim();
            if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
                return Err(format!("invalid ui-net-join address '{raw_addr}'"));
            }
            if let Some(target) = trimmed.strip_prefix("spectator:") {
                if target.is_empty() {
                    return Err("spectator join address must not be empty".to_string());
                }
                self.net_lobby.mode = "spectating".to_string();
                self.net_lobby.addr = Some(target.to_string());
                self.net_lobby.ready = true;
                self.net_lobby.spectators = self.net_lobby.spectators.saturating_add(1);
            } else {
                self.net_lobby.mode = "joined".to_string();
                self.net_lobby.addr = Some(trimmed.to_string());
                self.net_lobby.ready = false;
                if self.net_lobby.players.is_empty() {
                    self.net_lobby.players.push(NetLobbyPeer {
                        slot_id: 1,
                        player_index: Some(1),
                        name: "Guest".to_string(),
                        ready: false,
                    });
                }
            }
            Ok(self.net_lobby.clone())
        } else if action == "ui-net-ready" {
            if self.net_lobby.mode != "offline" {
                self.net_lobby.ready = !self.net_lobby.ready;
                if let Some(first) = self.net_lobby.players.last_mut() {
                    first.ready = self.net_lobby.ready;
                }
            }
            Ok(self.net_lobby.clone())
        } else if action == "ui-net-leave" {
            self.net_lobby.mode = "offline".to_string();
            self.net_lobby.addr = None;
            self.net_lobby.ready = false;
            self.net_lobby.spectators = 0;
            self.net_lobby.players.clear();
            Ok(self.net_lobby.clone())
        } else {
            Err(format!("unknown net lobby action '{action}'"))
        }
    }

    /// Evaluates a sandboxed debug/REPL expression via the attached `ScriptEngine` (outside `StateDigest`, `v3.4.0`).
    pub fn eval_debug_expr(&mut self, expr: &str) -> Result<String, String> {
        let Some(mut engine) = self.script_engine.take() else {
            return Err("no script engine attached".to_string());
        };
        let res = engine.eval_debug(self, expr);
        self.script_engine = Some(engine);
        res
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
        self.play_sound_with_options(
            asset,
            position,
            volume,
            spatial,
            looped,
            AudioBus::Sfx,
            AudioAttenuation::Linear,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn play_sound_with_options(
        &mut self,
        asset: impl Into<String>,
        position: Option<[f32; 3]>,
        volume: f32,
        spatial: bool,
        looped: bool,
        bus: AudioBus,
        attenuation: AudioAttenuation,
        ref_distance: Option<f32>,
        rolloff: Option<f32>,
    ) -> u64 {
        let seq = self.next_audio_seq;
        self.next_audio_seq += 1;
        let clean_pos = position.map(|p| scrub_vec3(p).0);
        let clean_vol = if volume.is_finite() {
            volume.max(0.0)
        } else {
            0.0
        };
        let clean_ref = ref_distance.filter(|v| v.is_finite() && *v > 0.0);
        let clean_rolloff = rolloff.filter(|v| v.is_finite() && *v >= 0.0);
        let asset_name = asset.into();
        let cue = AudioCue {
            seq,
            tick: self.clock.tick,
            asset: asset_name.clone(),
            position: clean_pos,
            volume: clean_vol,
            spatial,
            looped,
            bus,
            attenuation,
            ref_distance: clean_ref,
            rolloff: clean_rolloff,
        };
        match self.effect_confirmation_mode {
            EffectConfirmationMode::Immediate => {
                push_bounded(&mut self.pending_audio_cues, cue, MAX_HEADLESS_QUEUE_LEN);
            }
            EffectConfirmationMode::SpeculativeRollback => {
                let key = self.alloc_effect_key(format!("audio:{asset_name}"));
                self.enqueue_speculative_effect(key, IrreversibleEffect::AudioCue { cue });
            }
        }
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

    pub fn sync_display_presentation(&mut self, window_mode: WindowMode, width: u32, height: u32) {
        self.window_mode = window_mode;
        self.window_width = width;
        self.window_height = height;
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
                self.ui_scale_override = None;
            }
            GraphicsCommand::SetUiScale(scale) => {
                self.ui_scale_override = scale.filter(|v| v.is_finite()).map(|v| v.clamp(0.5, 4.0));
            }
            GraphicsCommand::SetWindowMode(mode) => {
                self.window_mode = *mode;
            }
            GraphicsCommand::SetWindowResolution { width, height } => {
                self.window_width = (*width).clamp(64, 7680);
                self.window_height = (*height).clamp(64, 4320);
            }
            GraphicsCommand::SetRenderResolution { width, height } => {
                let (rw, rh) = match (width, height) {
                    (Some(w), Some(h)) => (Some((*w).clamp(64, 7680)), Some((*h).clamp(64, 4320))),
                    _ => (None, None),
                };
                self.graphics_state.render_width = rw;
                self.graphics_state.render_height = rh;
                self.graphics_state.sync_quality_preset();
            }
            GraphicsCommand::OpenOverlay => {
                self.builtin_overlay_open = true;
            }
            GraphicsCommand::CloseOverlay => {
                self.builtin_overlay_open = false;
            }
            GraphicsCommand::Save => {}
        }
        push_bounded(
            &mut self.pending_graphics_commands,
            cmd,
            MAX_HEADLESS_QUEUE_LEN,
        );
    }

    /// Captures the current world state as the reset baseline for `ui-reset` and `POST /reset`.
    pub fn capture_initial_snapshot(&mut self) -> Result<(), SimError> {
        self.initial_snapshot = Some(self.snapshot()?);
        Ok(())
    }

    pub fn has_initial_snapshot(&self) -> bool {
        self.initial_snapshot.is_some()
    }

    pub fn initial_snapshot(&self) -> Option<&WorldSnapshot> {
        self.initial_snapshot.as_ref()
    }

    /// Restores `snap`, clears `paused` and `builtin_overlay_open`, and invokes script `onReset(ctx)`.
    ///
    /// Unlike raw `World::restore` (which stays pure for deterministic rollback networking), this
    /// helper implements explicit player-facing gameplay restart semantics.
    pub fn reset_to_snapshot(&mut self, snap: &WorldSnapshot) -> Result<(), SimError> {
        let preserved_saves = if self.effect_confirmation_mode == EffectConfirmationMode::Immediate
        {
            Some(self.in_memory_saves.clone())
        } else {
            None
        };
        self.restore(snap)?;
        if let Some(saves) = preserved_saves {
            for (slot, doc) in saves {
                self.in_memory_saves.entry(slot).or_insert(doc);
            }
        }
        self.clock.paused = false;
        self.clock.simulation_paused = false;
        self.builtin_overlay_open = false;
        self.ui_overrides = UiRuntimeOverrides::default();
        self.sprite_overrides.clear();
        if let Some(mut engine) = self.script_engine.take() {
            self.in_script_step = true;
            let res = engine.on_world_reset(self);
            self.in_script_step = false;
            self.script_engine = Some(engine);
            res.map_err(SimError::Script)?;
        }
        self.refresh_world_transforms();
        Ok(())
    }

    /// Resets the world to the captured initial snapshot if present.
    pub fn reset_to_initial(&mut self) -> Result<bool, SimError> {
        let Some(snap) = self.initial_snapshot.clone() else {
            return Ok(false);
        };
        self.reset_to_snapshot(&snap)?;
        if self.recording && !self.in_ui_click_command {
            self.recorded_commands.push(ReplayCommandEvent::Reset {
                tick: self.replay_tick,
            });
            self.update_checkpoint_at_current_replay_tick();
        }
        Ok(true)
    }

    /// Dispatches a UI node click through the single canonical path shared by `window.rs`,
    /// Query API `POST /ui/click`, and `selftest` `{ "uiClick": "<nodeId>" }` steps.
    pub fn dispatch_ui_click(&mut self, node_id: &str, action: Option<&str>) -> UiClickOutcome {
        if self.recording {
            self.recorded_commands.push(ReplayCommandEvent::UiClick {
                tick: self.replay_tick,
                node_id: node_id.to_string(),
                action: action.map(ToOwned::to_owned),
            });
        }
        let prev_in_ui = self.in_ui_click_command;
        self.in_ui_click_command = true;
        self.emit_event(
            "ui-click",
            Some("ui".to_string()),
            Some(node_id.to_string()),
            serde_json::json!({ "nodeId": node_id, "action": action }),
        );
        let mut builtin_handled = false;
        let mut reset_performed = false;
        if let Some(act) = action {
            self.emit_event(
                act.to_string(),
                Some("ui".to_string()),
                Some(node_id.to_string()),
                serde_json::json!({ "nodeId": node_id }),
            );
            match act {
                "ui-toggle-pause" => {
                    self.clock.paused = !self.clock.paused;
                    builtin_handled = true;
                }
                "ui-reset" => {
                    if self.reset_to_initial().unwrap_or(false) {
                        reset_performed = true;
                        builtin_handled = true;
                    }
                }
                "ui-open-graphics-settings" => {
                    if !self.builtin_overlay_open {
                        self.was_paused_before_overlay = self.clock.paused;
                    }
                    self.builtin_overlay_open = true;
                    self.clock.paused = true;
                    self.enqueue_graphics_command(GraphicsCommand::OpenOverlay);
                    builtin_handled = true;
                }
                "ui-close-graphics-settings" => {
                    self.builtin_overlay_open = false;
                    if !self.was_paused_before_overlay {
                        self.clock.paused = false;
                    }
                    self.enqueue_graphics_command(GraphicsCommand::CloseOverlay);
                    builtin_handled = true;
                }
                "ui-graphics-save" => {
                    self.enqueue_graphics_command(GraphicsCommand::Save);
                    builtin_handled = true;
                }
                "ui-graphics-reset" => {
                    let keep_pm = self.graphics_state.present_mode;
                    self.graphics_state = GraphicsSettings {
                        present_mode: keep_pm,
                        ..GraphicsSettings::default()
                    };
                    self.ui_scale_override = None;
                    self.enqueue_graphics_command(GraphicsCommand::Reset);
                    builtin_handled = true;
                }
                _ => {
                    if let Some(preset_s) = act.strip_prefix("ui-graphics-preset:") {
                        let preset = match preset_s {
                            "low" => Some(GraphicsQualityPreset::Low),
                            "medium" => Some(GraphicsQualityPreset::Medium),
                            "high" => Some(GraphicsQualityPreset::High),
                            "ultra" => Some(GraphicsQualityPreset::Ultra),
                            _ => None,
                        };
                        if let Some(p) = preset {
                            self.enqueue_graphics_command(GraphicsCommand::SetPreset(p));
                            builtin_handled = true;
                        }
                    } else if let Some(rt_s) = act.strip_prefix("ui-graphics-rt:") {
                        let rt = match rt_s {
                            "off" => Some(RayTracingMode::Off),
                            "shadows" => Some(RayTracingMode::Shadows),
                            "reflections" => Some(RayTracingMode::Reflections),
                            "rtx_lighting" => Some(RayTracingMode::RtxLighting),
                            "path_tracing" => Some(RayTracingMode::PathTracing),
                            _ => None,
                        };
                        if let Some(r) = rt {
                            let mut next = self.graphics_state.clone();
                            next.ray_tracing = r;
                            next.quality_preset = GraphicsQualityPreset::Custom;
                            self.enqueue_graphics_command(GraphicsCommand::Apply(next));
                            builtin_handled = true;
                        }
                    } else if let Some(up_s) = act.strip_prefix("ui-graphics-upscaler:") {
                        let up = match up_s {
                            "off" => Some(UpscalerMode::Off),
                            "tsr" => Some(UpscalerMode::Tsr),
                            "dlss" => Some(UpscalerMode::Dlss),
                            _ => None,
                        };
                        if let Some(u) = up {
                            let mut next = self.graphics_state.clone();
                            next.upscaler = u;
                            next.quality_preset = GraphicsQualityPreset::Custom;
                            self.enqueue_graphics_command(GraphicsCommand::Apply(next));
                            builtin_handled = true;
                        }
                    } else if let Some(scale_s) = act.strip_prefix("ui-graphics-ui-scale:") {
                        if scale_s == "auto" {
                            self.enqueue_graphics_command(GraphicsCommand::SetUiScale(None));
                            builtin_handled = true;
                        } else if let Ok(val) = scale_s.parse::<f32>()
                            && val.is_finite()
                            && (0.5..=4.0).contains(&val)
                        {
                            self.enqueue_graphics_command(GraphicsCommand::SetUiScale(Some(val)));
                            builtin_handled = true;
                        }
                    } else if let Some(mode_s) = act.strip_prefix("ui-graphics-window-mode:") {
                        let mode = match mode_s {
                            "windowed" => Some(WindowMode::Windowed),
                            "windowed_fullscreen" | "borderless_fullscreen" => {
                                Some(WindowMode::WindowedFullscreen)
                            }
                            "fullscreen" => Some(WindowMode::Fullscreen),
                            _ => None,
                        };
                        if let Some(m) = mode {
                            self.enqueue_graphics_command(GraphicsCommand::SetWindowMode(m));
                            builtin_handled = true;
                        }
                    } else if let Some(res_s) = act.strip_prefix("ui-graphics-resolution:") {
                        if let Some((w, h)) = parse_strict_res_pair(res_s) {
                            self.enqueue_graphics_command(GraphicsCommand::SetWindowResolution {
                                width: w,
                                height: h,
                            });
                            builtin_handled = true;
                        }
                    } else if let Some(res_s) = act.strip_prefix("ui-graphics-render-res:") {
                        if res_s == "auto" {
                            self.enqueue_graphics_command(GraphicsCommand::SetRenderResolution {
                                width: None,
                                height: None,
                            });
                            builtin_handled = true;
                        } else if let Some((w, h)) = parse_strict_res_pair(res_s) {
                            self.enqueue_graphics_command(GraphicsCommand::SetRenderResolution {
                                width: Some(w),
                                height: Some(h),
                            });
                            builtin_handled = true;
                        }
                    } else if act == "ui-dialogue-advance" {
                        self.dialogue_advance();
                        builtin_handled = true;
                    } else if act == "ui-dialogue-close" {
                        self.dialogue_stop();
                        builtin_handled = true;
                    } else if let Some(idx_s) = act.strip_prefix("ui-dialogue-choose:")
                        && let Ok(ci) = idx_s.parse::<usize>()
                    {
                        self.dialogue_choose(ci);
                        builtin_handled = true;
                    } else if let Some(rest) = act.strip_prefix("ui-audio-bus:")
                        && let Some((bus_s, val_s)) = rest.split_once(':')
                        && let Some(bus) = parse_audio_bus_str(bus_s)
                        && let Ok(v) = val_s.parse::<f32>()
                        && v.is_finite()
                    {
                        push_bounded(
                            &mut self.pending_audio_bus_volumes,
                            (bus, v.clamp(0.0, 1.0)),
                            MAX_HEADLESS_QUEUE_LEN,
                        );
                        builtin_handled = true;
                    } else if let Some(scene_rel) = act.strip_prefix("ui-scene-load:") {
                        if self.queue_scene_transition(scene_rel, 0.25) {
                            builtin_handled = true;
                        }
                    } else if let Some(bind_act) = act.strip_prefix("ui-input-rebind:") {
                        let trimmed = bind_act.trim();
                        if !trimmed.is_empty() {
                            self.pending_rebind_action = Some(trimmed.to_string());
                            builtin_handled = true;
                        }
                    } else if act == "ui-input-rebind-reset" {
                        self.reset_input_bindings();
                        self.pending_rebind_action = None;
                        builtin_handled = true;
                    } else if act == "ui-net-host"
                        || act == "ui-net-ready"
                        || act == "ui-net-leave"
                        || act.starts_with("ui-net-join:")
                    {
                        if self.apply_net_lobby_action(act).is_ok() {
                            builtin_handled = true;
                        }
                    }
                }
            }
        }
        self.in_ui_click_command = prev_in_ui;
        self.update_checkpoint_at_current_replay_tick();
        UiClickOutcome {
            node_id: node_id.to_string(),
            action: action.map(ToOwned::to_owned),
            builtin_handled,
            reset_performed,
            overlay_open: self.builtin_overlay_open,
            paused: self.clock.paused,
        }
    }

    /// Dispatches a value change from an interactive widget (`slider`, `toggle`, `dropdown`, `text-input`, `scroll-view`).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_ui_widget_change(
        &mut self,
        node_id: &str,
        action: Option<&str>,
        value: Option<f32>,
        checked: Option<bool>,
        selected_index: Option<usize>,
        option: Option<&str>,
        text: Option<&str>,
    ) {
        if let Some(v) = value
            && v.is_finite()
        {
            self.ui_overrides.values.insert(node_id.to_string(), v);
        }
        if let Some(c) = checked {
            self.ui_overrides.checked.insert(node_id.to_string(), c);
        }
        if let Some(idx) = selected_index {
            self.ui_overrides
                .selected_index
                .insert(node_id.to_string(), idx);
        }
        if let Some(t) = text {
            self.ui_overrides
                .texts
                .insert(node_id.to_string(), t.to_string());
        }
        let mut payload = serde_json::Map::new();
        payload.insert("nodeId".to_string(), serde_json::json!(node_id));
        payload.insert("action".to_string(), serde_json::json!(action));
        if let Some(v) = value {
            payload.insert("value".to_string(), serde_json::json!(v));
        }
        if let Some(c) = checked {
            payload.insert("checked".to_string(), serde_json::json!(c));
        }
        if let Some(idx) = selected_index {
            payload.insert("selectedIndex".to_string(), serde_json::json!(idx));
        }
        if let Some(o) = option {
            payload.insert("option".to_string(), serde_json::json!(o));
        }
        if let Some(t) = text {
            payload.insert("text".to_string(), serde_json::json!(t));
        }
        let payload_val = serde_json::Value::Object(payload);
        self.emit_event(
            "ui-change",
            Some("ui".to_string()),
            Some(node_id.to_string()),
            payload_val.clone(),
        );
        if let Some(act) = action {
            if let Some(bus_s) = act.strip_prefix("ui-audio-bus:")
                && let Some(bus) = parse_audio_bus_str(bus_s)
                && let Some(v) = value
                && v.is_finite()
            {
                push_bounded(
                    &mut self.pending_audio_bus_volumes,
                    (bus, v.clamp(0.0, 1.0)),
                    MAX_HEADLESS_QUEUE_LEN,
                );
            } else if act == "ui-graphics-window-mode"
                && let Some(opt) = option
            {
                let mode = match opt.to_ascii_lowercase().as_str() {
                    "windowed" => Some(WindowMode::Windowed),
                    "borderless" | "windowed_fullscreen" | "borderless_fullscreen" => {
                        Some(WindowMode::WindowedFullscreen)
                    }
                    "fullscreen" => Some(WindowMode::Fullscreen),
                    _ => None,
                };
                if let Some(m) = mode {
                    self.enqueue_graphics_command(GraphicsCommand::SetWindowMode(m));
                }
            } else {
                self.emit_event(
                    act.to_string(),
                    Some("ui".to_string()),
                    Some(node_id.to_string()),
                    payload_val,
                );
            }
        }
    }

    pub fn drain_audio_bus_volumes(&mut self) -> Vec<(AudioBus, f32)> {
        std::mem::take(&mut self.pending_audio_bus_volumes)
    }

    /// Queues a non-digested audio DSP or adaptive music command for the active audio backend.
    pub fn enqueue_audio_dsp_command(&mut self, cmd: AudioDspCommand) {
        match self.effect_confirmation_mode {
            EffectConfirmationMode::Immediate => {
                push_bounded(
                    &mut self.pending_audio_dsp_commands,
                    cmd,
                    MAX_HEADLESS_QUEUE_LEN,
                );
            }
            EffectConfirmationMode::SpeculativeRollback => {
                let key = self.alloc_effect_key("audio_dsp");
                self.enqueue_speculative_effect(key, IrreversibleEffect::AudioDsp { command: cmd });
            }
        }
    }

    /// Drains all pending audio DSP and adaptive music commands.
    pub fn drain_audio_dsp_commands(&mut self) -> Vec<AudioDspCommand> {
        std::mem::take(&mut self.pending_audio_dsp_commands)
    }

    /// Evaluates active spatial `audioZone` components at `listener_pos` without affecting `StateDigest`.
    /// Picks the enabled zone with the highest `(priority, weight)` after smooth falloff blending.
    pub fn evaluate_audio_zone(&self, listener_pos: [f32; 3]) -> ResolvedAudioZone {
        let mut best: Option<(i32, f32, ResolvedAudioZone)> = None;
        for ent in self.entities.values() {
            if !ent.alive {
                continue;
            }
            let Some(Component::AudioZone(z)) = ent.components.get("audioZone") else {
                continue;
            };
            if !z.enabled {
                continue;
            }
            let p = ent.transform.position;
            let dx = listener_pos[0] - p[0];
            let dy = listener_pos[1] - p[1];
            let dz = listener_pos[2] - p[2];
            let signed_dist = match z.shape {
                AudioZoneShape::Sphere => (dx * dx + dy * dy + dz * dz).sqrt() - z.radius.max(0.0),
                AudioZoneShape::Box => {
                    let qx = dx.abs() - z.extents[0].max(0.0);
                    let qy = dy.abs() - z.extents[1].max(0.0);
                    let qz = dz.abs() - z.extents[2].max(0.0);
                    let ox = qx.max(0.0);
                    let oy = qy.max(0.0);
                    let oz = qz.max(0.0);
                    let outside = (ox * ox + oy * oy + oz * oz).sqrt();
                    let inside = qx.max(qy.max(qz)).min(0.0);
                    outside + inside
                }
            };
            let blend = z.blend_distance.max(0.0);
            let weight = if signed_dist <= 0.0 {
                1.0
            } else if blend <= 1e-4 || signed_dist >= blend {
                0.0
            } else {
                let t = (1.0 - signed_dist / blend).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            if weight <= 0.0 {
                continue;
            }
            let resolved = ResolvedAudioZone {
                reverb_preset: z.reverb_preset,
                reverb_wet: (z.reverb_wet.clamp(0.0, 1.0)) * weight,
                low_pass_hz: z.low_pass_hz.map(|hz| {
                    let hz = hz.clamp(20.0, 20_000.0);
                    hz + (20_000.0 - hz) * (1.0 - weight)
                }),
                high_pass_hz: z.high_pass_hz.map(|hz| {
                    let hz = hz.clamp(20.0, 20_000.0);
                    20.0 + (hz - 20.0) * weight
                }),
                bus_ducking_db: z.bus_ducking_db.map(|db| db * weight),
                weight,
            };
            let replace = match best {
                None => true,
                Some((bp, bw, _)) => z.priority > bp || (z.priority == bp && weight > bw),
            };
            if replace {
                best = Some((z.priority, weight, resolved));
            }
        }
        best.map(|(_, _, r)| r).unwrap_or_default()
    }

    /// Returns `true` if `node_id` exists in the active scene's `UiDocument` (`v3.4.0`, `GAP-2`).
    pub fn ui_exists(&self, node_id: &str) -> bool {
        self.scene
            .ui
            .as_ref()
            .is_some_and(|doc| find_ui_node(&doc.root, node_id).is_some())
    }

    /// Sets a runtime visibility override for `node_id` outside `StateDigest` (`v3.4.0`, `GAP-2`).
    pub fn ui_set_visible(&mut self, node_id: &str, visible: bool) -> bool {
        if !self.ui_exists(node_id) {
            return false;
        }
        self.ui_overrides
            .visible
            .insert(node_id.to_string(), visible);
        true
    }

    /// Sets a runtime text override for `node_id` outside `StateDigest` (`v3.4.0`, `GAP-2`).
    pub fn ui_set_text(&mut self, node_id: &str, text: String) -> bool {
        if !self.ui_exists(node_id) {
            return false;
        }
        self.ui_overrides.texts.insert(node_id.to_string(), text);
        true
    }

    /// Sets a runtime `imageAsset` override for `node_id` outside `StateDigest` (`v3.4.0`, `GAP-2`).
    pub fn ui_set_image(&mut self, node_id: &str, image_asset: Option<String>) -> bool {
        if !self.ui_exists(node_id) {
            return false;
        }
        let clean = image_asset.and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        self.ui_overrides
            .image_assets
            .insert(node_id.to_string(), clean);
        true
    }

    /// Sets a runtime numeric `value` override for `node_id` outside `StateDigest` (`v3.4.0`, `GAP-2`).
    pub fn ui_set_value(&mut self, node_id: &str, value: f32) -> bool {
        if !value.is_finite() || !self.ui_exists(node_id) {
            return false;
        }
        self.ui_overrides.values.insert(node_id.to_string(), value);
        true
    }

    /// Merges a runtime `UiStyle` patch onto `node_id` outside `StateDigest` (`v3.4.0`, `GAP-2`).
    pub fn ui_set_style(&mut self, node_id: &str, patch: zulvox_contract::UiStyle) -> bool {
        if !self.ui_exists(node_id) {
            return false;
        }
        let dst = self
            .ui_overrides
            .style_patches
            .entry(node_id.to_string())
            .or_default();
        merge_ui_style(dst, &patch);
        true
    }

    /// Requests keyboard/gamepad UI focus on `node_id` (or clears focus when `None`) outside `StateDigest` (`v3.4.0`, `GAP-2`).
    pub fn ui_focus(&mut self, node_id: Option<&str>) -> bool {
        if let Some(id) = node_id
            && !self.ui_exists(id)
        {
            return false;
        }
        self.ui_overrides.focused_node = Some(node_id.map(ToOwned::to_owned));
        true
    }

    /// Drains any pending `ctx.ui.focus(...)` request for the window/renderer runtime (`v3.4.0`, `GAP-2`).
    pub fn take_pending_ui_focus(&mut self) -> Option<Option<String>> {
        self.ui_overrides.focused_node.take()
    }

    /// Clones `doc` with live non-digested widget value overrides applied for layout and rendering.
    ///
    /// Precedence: runtime `ctx.ui` overrides > `node.bindings` > static JSON properties.
    pub fn apply_ui_overrides(
        &self,
        doc: &zulvox_contract::UiDocument,
    ) -> zulvox_contract::UiDocument {
        fn patch_node(
            n: &mut zulvox_contract::UiNode,
            ov: &UiRuntimeOverrides,
            default_font: Option<&str>,
        ) {
            if let Some(&vis) = ov.visible.get(&n.id) {
                n.visible = vis;
                n.bindings.remove("visible");
            }
            if let Some(&v) = ov.values.get(&n.id) {
                n.value = Some(v);
                n.bindings.remove("value");
            }
            if let Some(&c) = ov.checked.get(&n.id) {
                n.checked = Some(c);
            }
            if let Some(&idx) = ov.selected_index.get(&n.id)
                && idx < n.options.len()
            {
                n.selected_index = Some(idx);
            }
            if let Some(t) = ov.texts.get(&n.id) {
                n.text = Some(t.clone());
                n.bindings.remove("text");
            }
            if let Some(img_opt) = ov.image_assets.get(&n.id) {
                n.image_asset = img_opt.clone();
                n.bindings.remove("imageAsset");
            }
            if let Some(&sy) = ov.scroll_y.get(&n.id) {
                n.scroll_y = Some(sy);
            }
            if let Some(patch) = ov.style_patches.get(&n.id) {
                merge_ui_style(&mut n.style, patch);
                if patch.color.is_some() {
                    n.bindings.remove("color");
                }
                if patch.background.is_some() {
                    n.bindings.remove("background");
                }
            }
            if n.style.font_asset.is_none()
                && let Some(df) = default_font
            {
                n.style.font_asset = Some(df.to_string());
            }
            for child in &mut n.children {
                patch_node(child, ov, default_font);
            }
        }
        let default_font = self
            .ui_config
            .default_font_asset
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let mut out = doc.clone();
        patch_node(&mut out.root, &self.ui_overrides, default_font);
        out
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
        out.insert(
            "graphics.windowMode".to_string(),
            fmt_window_mode(self.window_mode).to_string(),
        );
        out.insert(
            "graphics.windowWidth".to_string(),
            self.window_width.to_string(),
        );
        out.insert(
            "graphics.windowHeight".to_string(),
            self.window_height.to_string(),
        );
        let effective_render_res = match (gs.render_width, gs.render_height) {
            (Some(w), Some(h)) => Some((w, h)),
            _ => match (self.manifest_render_width, self.manifest_render_height) {
                (Some(w), Some(h)) => Some((w, h)),
                _ => None,
            },
        };
        let (rw_str, rh_str, rres_str) = match effective_render_res {
            Some((w, h)) => (w.to_string(), h.to_string(), format!("{w}x{h}")),
            None => ("auto".to_string(), "auto".to_string(), "auto".to_string()),
        };
        out.insert("graphics.renderWidth".to_string(), rw_str);
        out.insert("graphics.renderHeight".to_string(), rh_str);
        out.insert("graphics.renderResolution".to_string(), rres_str);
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
        out.insert("net.mode".to_string(), self.net_lobby.mode.clone());
        out.insert(
            "net.addr".to_string(),
            self.net_lobby
                .addr
                .clone()
                .unwrap_or_else(|| "none".to_string()),
        );
        out.insert("net.ready".to_string(), self.net_lobby.ready.to_string());
        out.insert(
            "net.players".to_string(),
            self.net_lobby.players.len().to_string(),
        );
        out.insert(
            "net.spectators".to_string(),
            self.net_lobby.spectators.to_string(),
        );
        out.insert("net.room".to_string(), self.net_lobby.room_code.clone());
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
        for (nid, v) in &self.ui_overrides.values {
            out.insert(format!("ui.{nid}.value"), format!("{v:.2}"));
        }
        for (nid, c) in &self.ui_overrides.checked {
            out.insert(format!("ui.{nid}.checked"), c.to_string());
        }
        for (nid, t) in &self.ui_overrides.texts {
            out.insert(format!("ui.{nid}.text"), t.clone());
        }
        let active_dlg = self
            .dialogue_state
            .active_dialogue
            .as_deref()
            .and_then(|did| {
                let doc = self.dialogues.get(did)?;
                let nid = self.dialogue_state.active_node.as_deref()?;
                doc.nodes.iter().find(|n| n.id == nid)
            });
        out.insert(
            "dialogue.active".to_string(),
            active_dlg.is_some().to_string(),
        );
        if let Some(node) = active_dlg {
            let resolve = |raw: &str| {
                let k = raw.strip_prefix('@').unwrap_or(raw);
                self.scene
                    .meta
                    .strings
                    .get(k)
                    .cloned()
                    .unwrap_or_else(|| k.to_string())
            };
            out.insert("dialogue.nodeId".to_string(), node.id.clone());
            out.insert("dialogue.speaker".to_string(), resolve(&node.speaker_key));
            out.insert("dialogue.line".to_string(), resolve(&node.line_key));
            let dlg_item_counts = self
                .primary_inventory_owner()
                .map(|oid| self.inventory_item_counts_map(&oid));
            let avail: Vec<_> = node
                .choices
                .iter()
                .filter(|ch| {
                    ch.condition.as_ref().is_none_or(|c| {
                        crate::dialogue::eval_dialogue_condition_with_inventory(
                            c,
                            &self.dialogue_state.flags,
                            &self.dialogue_state.counters,
                            dlg_item_counts.as_ref(),
                        )
                    })
                })
                .collect();
            out.insert("dialogue.choiceCount".to_string(), avail.len().to_string());
            for (ci, ch) in avail.iter().take(4).enumerate() {
                out.insert(format!("dialogue.choice{ci}"), resolve(&ch.text_key));
            }
        } else {
            out.insert("dialogue.nodeId".to_string(), String::new());
            out.insert("dialogue.speaker".to_string(), String::new());
            out.insert("dialogue.line".to_string(), String::new());
            out.insert("dialogue.choiceCount".to_string(), "0".to_string());
        }
        for (k, v) in &self.dialogue_state.flags {
            out.insert(format!("quest.{k}"), v.to_string());
        }
        for (k, v) in &self.dialogue_state.counters {
            out.insert(format!("counter.{k}"), v.to_string());
        }
        out.insert(
            "scene.active".to_string(),
            self.active_scene_path.clone().unwrap_or_default(),
        );
        out.insert(
            "input.rebinding".to_string(),
            self.pending_rebind_action.clone().unwrap_or_default(),
        );
        if let Some(ref icfg) = self.scene.meta.input {
            for ctx_map in icfg.contexts.values() {
                for (act, decl) in ctx_map {
                    let keys = self.input_rebind_overrides.get(act).unwrap_or(&decl.keys);
                    out.insert(format!("input.bind.{act}"), keys.join(","));
                }
            }
        }
        for (act, keys) in &self.input_rebind_overrides {
            out.insert(format!("input.bind.{act}"), keys.join(","));
        }
        if let Some(oid) = self.primary_stats_owner()
            && let Some(st) = self.entities.get(&oid).and_then(|e| e.stats_state.as_ref())
        {
            out.insert("stats.hp".to_string(), format!("{:.0}", st.hp));
            out.insert("stats.maxHp".to_string(), format!("{:.0}", st.max_hp));
            out.insert("stats.stamina".to_string(), format!("{:.0}", st.stamina));
            out.insert(
                "stats.maxStamina".to_string(),
                format!("{:.0}", st.max_stamina),
            );
            out.insert("stats.mana".to_string(), format!("{:.0}", st.mana));
            out.insert("stats.maxMana".to_string(), format!("{:.0}", st.max_mana));
            out.insert("stats.team".to_string(), st.team.clone());
            for (k, v) in &st.attributes {
                out.insert(format!("stats.{k}"), format!("{v:.0}"));
            }
        }
        for (eid, ent) in &self.entities {
            if let Some(ref st) = ent.stats_state {
                out.insert(format!("stats.{eid}.hp"), format!("{:.0}", st.hp));
                out.insert(format!("stats.{eid}.maxHp"), format!("{:.0}", st.max_hp));
            }
        }
        if let Some(oid) = self.primary_inventory_owner()
            && let Some(inv) = self
                .entities
                .get(&oid)
                .and_then(|e| e.inventory_state.as_ref())
        {
            out.insert("inventory.count".to_string(), inv.total_count().to_string());
            out.insert("inventory.slots".to_string(), inv.items.len().to_string());
            for stack in &inv.items {
                out.insert(
                    format!("inventory.item.{}", stack.item),
                    inv.count(&stack.item).to_string(),
                );
            }
            for (slot, item_id) in &inv.equipped {
                out.insert(format!("inventory.equipped.{slot}"), item_id.clone());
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
            let bus = data
                .get("bus")
                .and_then(|v| serde_json::from_value::<AudioBus>(v.clone()).ok())
                .unwrap_or(AudioBus::Sfx);
            let attenuation = data
                .get("attenuation")
                .and_then(|v| serde_json::from_value::<AudioAttenuation>(v.clone()).ok())
                .unwrap_or(AudioAttenuation::Linear);
            let ref_distance = data
                .get("refDistance")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);
            let rolloff = data
                .get("rolloff")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);
            self.play_sound_with_options(
                asset,
                position,
                volume,
                spatial,
                looped,
                bus,
                attenuation,
                ref_distance,
                rolloff,
            );
        }
        if name == "achievement-unlock"
            && let Some(ach_id) = data
                .get("id")
                .and_then(|v| v.as_str())
                .or(target.as_deref())
                .filter(|s| !s.trim().is_empty())
        {
            self.unlock_achievement(ach_id, data.clone());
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
        ent.prev_world_transform = ent.world_transform;
        ent.transform.position = clean_pos;
        ent.transform.rotation = clean_rot;
        ent.linear_velocity = [0.0, 0.0, 0.0];
        let has_parent = ent.parent.is_some();
        self.player_vertical_vel.insert(id.to_string(), 0.0);
        if !has_parent {
            self.physics.set_pose(id, clean_pos, clean_rot);
        }
        self.refresh_world_transforms();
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

    pub fn raycast_with_mask(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude: Option<&str>,
        layer_mask: Option<u32>,
    ) -> Option<RaycastHit> {
        self.physics
            .raycast_with_mask(from, dir, max_dist, exclude, layer_mask)
    }

    /// Raycast excluding sensor/trigger colliders so grounding and camera probes ignore triggers.
    pub fn raycast_solid(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude: Option<&str>,
    ) -> Option<RaycastHit> {
        self.physics.raycast_solid(from, dir, max_dist, exclude)
    }

    pub fn raycast_solid_with_mask(
        &self,
        from: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude: Option<&str>,
        layer_mask: Option<u32>,
    ) -> Option<RaycastHit> {
        self.physics
            .raycast_solid_with_mask(from, dir, max_dist, exclude, layer_mask)
    }

    /// Advances the simulation by exactly one deterministic fixed tick.
    pub fn step_tick(&mut self) {
        let tick_start = std::time::Instant::now();

        // 0. Apply any queued between-tick live patches and pending scene transition before advancing simulation.
        while let Some(patch_ops) = self.pending_live_patches.pop_front() {
            let _ = self.apply_live_patch_detailed_inner(&patch_ops, true);
        }
        if self.pending_scene_transition.is_some() {
            self.apply_pending_scene_transition();
        }
        if self.transition_overlay.active {
            let dt_ov = self.clock.fixed_dt as f32;
            self.transition_overlay.elapsed_s += dt_ov;
            let dur = self.transition_overlay.duration_s.max(1e-4);
            let t = (self.transition_overlay.elapsed_s / dur).clamp(0.0, 1.0);
            self.transition_overlay.alpha = 1.0 - t;
            if t >= 1.0 {
                self.transition_overlay.active = false;
                self.transition_overlay.alpha = 0.0;
                self.transition_overlay.target_scene = None;
            }
        }

        // 1. Preserve previous transforms for unlocked-FPS render interpolation (M3+).
        for ent in self.entities.values_mut() {
            ent.prev_transform = ent.transform;
            ent.prev_world_transform = ent.world_transform;
        }
        self.script_rng_draws.clear();

        // 2. Advance fixed tick clock.
        self.clock.tick += 1;
        if self.recording {
            self.replay_tick += 1;
        }
        let dt = self.clock.fixed_dt as f32;

        if self.clock.simulation_paused {
            self.paused_ticks = self.paused_ticks.saturating_add(1);

            // 2a. Evaluate enhanced input triggers while paused.
            self.evaluate_action_triggers(dt);

            // 7b. Run only scripts with `run_while_paused == true`.
            let t_scripts = std::time::Instant::now();
            let tick_events =
                self.events_since(self.last_script_event_seq, None, MAX_EVENT_HISTORY);
            if let Some(mut engine) = self.script_engine.take() {
                self.script_rotated_entities.clear();
                self.in_script_step = true;
                engine.step_scripts(self, dt, &tick_events);
                self.in_script_step = false;
                self.script_engine = Some(engine);
            } else {
                self.script_rotated_entities.clear();
            }
            self.last_script_event_seq = self.latest_event_seq();
            self.refresh_world_transforms();
            self.cleanup_dead_barrier();
            let scripts_us = t_scripts.elapsed().as_micros().min(u64::MAX as u128) as u64;

            // 8. Clear per-tick input edge flags and tick timed holds.
            self.input.end_tick();
            for pin in self.player_inputs.values_mut() {
                pin.end_tick();
            }
            self.state_revision += 1;

            // 9. Record per-second checkpoint digest when recording a replay.
            if self.recording && self.replay_tick.is_multiple_of(self.clock.tick_rate as u64) {
                self.recorded_checkpoints.push(DigestCheckpoint {
                    tick: self.replay_tick,
                    digest: self.digest_with_version(self.recording_digest_version),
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
                physics_us: 0,
                nav_us: 0,
                anim_us: 0,
                vfx_us: 0,
                events_us: 0,
                scripts_us,
                render_us: 0,
                entity_count,
                contact_count: 0,
                particle_count,
                script_count,
                draw_count: 0,
            });
            return;
        }

        let active_ticks = self.clock.tick.saturating_sub(self.paused_ticks);
        self.clock.sim_time = (active_ticks as f64) * self.clock.fixed_dt;

        // 2a. Evaluate enhanced input triggers (Hold / DoubleTap / Chord) deterministically.
        self.evaluate_action_triggers(dt);

        // 2b. Step active FirstPerson / ThirdPerson / Orbit / Follow cameras from look input.
        self.step_cameras(dt);

        // 2c. Advance deterministic Sequencer tracks BEFORE character controllers and record kinematic deltas.
        let mut kinematic_deltas: BTreeMap<String, [f32; 3]> = BTreeMap::new();
        let seq_ids: Vec<String> = self
            .entities
            .iter()
            .filter_map(|(id, e)| (e.alive && e.sequence_state.is_some()).then_some(id.clone()))
            .collect();
        if !seq_ids.is_empty() {
            let mut all_events = Vec::new();
            let mut all_samples = Vec::new();
            for sid in seq_ids {
                let res = {
                    let Some(ent) = self.entities.get_mut(&sid) else {
                        continue;
                    };
                    let Some(ref mut st) = ent.sequence_state else {
                        continue;
                    };
                    let Some(doc) = self.sequences.get(&st.sequence_id) else {
                        continue;
                    };
                    let (samples, events) = crate::sequence::step_sequence(st, doc, dt);
                    let spline_refs: Vec<Option<String>> = doc
                        .tracks
                        .iter()
                        .map(|tr| {
                            if tr.property == "splineProgress" {
                                tr.spline_entity.clone()
                            } else {
                                None
                            }
                        })
                        .collect();
                    (samples, events, spline_refs)
                };
                let (samples, events, spline_refs) = res;
                for (ti, (tgt, prop, samp)) in samples.into_iter().enumerate() {
                    if prop == "splineProgress"
                        && let crate::sequence::SequenceSample::Float(t01) = samp
                        && let Some(Some(spline_id)) = spline_refs.get(ti)
                        && let Some(sp_sample) = self.sample_spline_world(spline_id, t01)
                    {
                        all_samples.push((
                            tgt,
                            "position".to_string(),
                            crate::sequence::SequenceSample::Vec3(sp_sample.position),
                        ));
                    } else {
                        all_samples.push((tgt, prop, samp));
                    }
                }
                for ev in events {
                    all_events.push((sid.clone(), ev));
                }
            }
            if !all_samples.is_empty() {
                self.apply_sequence_samples(&all_samples);
            }
            for (sid, ev) in all_events {
                self.emit_event(
                    ev.name,
                    Some(sid),
                    ev.target_entity,
                    ev.data.unwrap_or_else(|| serde_json::json!({})),
                );
            }
        }
        for (eid, ent) in &self.entities {
            if !ent.alive {
                continue;
            }
            let is_kinematic = matches!(
                ent.components.get("rigidbody"),
                Some(Component::RigidBody(rb)) if rb.kind == zulvox_contract::RigidBodyKind::Kinematic
            );
            if is_kinematic {
                let prev = self
                    .prev_kinematic_pos
                    .get(eid)
                    .copied()
                    .unwrap_or(ent.prev_transform.position);
                let dx = ent.transform.position[0] - prev[0];
                let dy = ent.transform.position[1] - prev[1];
                let dz = ent.transform.position[2] - prev[2];
                if dx.abs() > 1e-6 || dy.abs() > 1e-6 || dz.abs() > 1e-6 {
                    kinematic_deltas.insert(eid.clone(), [dx, dy, dz]);
                }
            }
        }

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

        let default_gravity = self.effective_gravity()[1].abs();

        struct PlannedControllerStep {
            cid: String,
            desired_delta: [f32; 3],
            step_h: f32,
            slope_deg: f32,
            facing_rot_to_apply: Option<[f32; 4]>,
            vy: f32,
            coyote_t: f32,
            buffer_t: f32,
        }
        let mut planned_controllers: Vec<PlannedControllerStep> =
            Vec::with_capacity(controller_ids.len());

        for (cid, ctrl) in controller_ids {
            let pidx = ctrl.player_index.unwrap_or(0);
            let active_cam = self.active_camera_for_player(pidx);
            let active_cam_kind = active_cam.as_ref().map(|(_, c)| c.kind);
            let allow_move = self.is_action_allowed_in_context("move");
            let allow_jump = self.is_action_allowed_in_context("jump");
            let pin = self.player_input(pidx);
            let move_axis = if allow_move {
                pin.axis("move")
            } else {
                [0.0, 0.0]
            };
            let jump_edge = allow_jump && pin.pressed("jump");
            let jump_pressed = jump_edge || (allow_jump && pin.held("jump"));
            let mut vy = *self.player_vertical_vel.get(&cid).unwrap_or(&0.0);
            let grounded_before = self.entities.get(&cid).is_some_and(|e| e.grounded);
            let grav = ctrl.gravity.unwrap_or(default_gravity);
            let max_fall = ctrl.max_fall_speed.unwrap_or(40.0);
            let step_h = ctrl.step_height.unwrap_or(0.3);
            let slope_deg = ctrl.slope_limit_deg.unwrap_or(45.0);
            let use_feel = ctrl.coyote_time_s > 0.0 || ctrl.jump_buffer_s > 0.0;
            let (mut coyote_t, mut buffer_t) = self
                .entities
                .get(&cid)
                .map(|e| (e.coyote_timer_s, e.jump_buffer_timer_s))
                .unwrap_or((0.0, 0.0));
            let should_jump = if !use_feel {
                coyote_t = 0.0;
                buffer_t = 0.0;
                grounded_before && jump_pressed && ctrl.jump > 0.0
            } else {
                if grounded_before {
                    coyote_t = ctrl.coyote_time_s.max(0.0);
                } else {
                    coyote_t = (coyote_t - dt).max(0.0);
                }
                if jump_edge {
                    buffer_t = ctrl.jump_buffer_s.max(0.0);
                } else {
                    buffer_t = (buffer_t - dt).max(0.0);
                }
                let can_coyote = grounded_before || coyote_t > 0.0;
                let has_jump_req = buffer_t > 0.0 || (ctrl.jump_buffer_s <= 0.0 && jump_pressed);
                let fire = ctrl.jump > 0.0 && can_coyote && has_jump_req;
                if fire {
                    coyote_t = 0.0;
                    buffer_t = 0.0;
                }
                fire
            };

            let mut facing_rot_to_apply: Option<[f32; 4]> = None;
            let mut desired_delta = match ctrl.kind {
                ControllerKind::Character3d => {
                    if should_jump {
                        vy = ctrl.jump;
                    } else if grounded_before && vy < 0.0 {
                        vy = -0.5;
                    } else {
                        vy = (vy - grav * dt).max(-max_fall);
                    }
                    let raw_mx = if move_axis[0].is_finite() {
                        move_axis[0]
                    } else {
                        0.0
                    };
                    let raw_my = if move_axis[1].is_finite() {
                        move_axis[1]
                    } else {
                        0.0
                    };
                    let raw_mag = raw_mx.hypot(raw_my);
                    let (mx, my) = if raw_mag > 1.0 {
                        (raw_mx / raw_mag, raw_my / raw_mag)
                    } else {
                        (raw_mx, raw_my)
                    };

                    let eff_space = match ctrl.movement_space.unwrap_or(MovementSpace::Auto) {
                        MovementSpace::Auto => {
                            if matches!(
                                active_cam_kind,
                                Some(
                                    CameraKind::FirstPerson
                                        | CameraKind::ThirdPerson
                                        | CameraKind::Orbit
                                        | CameraKind::Follow
                                )
                            ) {
                                MovementSpace::CameraRelative
                            } else {
                                MovementSpace::World
                            }
                        }
                        other => other,
                    };

                    let (move_dir_x, move_dir_z) = match eff_space {
                        MovementSpace::CameraRelative => {
                            let cam_yaw = active_cam
                                .as_ref()
                                .map(|(cam_id, cam)| self.camera_yaw_for(cam_id, cam))
                                .unwrap_or(0.0);
                            let (s, c) = cam_yaw.sin_cos();
                            let fwd_xz = [-s, -c];
                            let right_xz = [c, -s];
                            (
                                right_xz[0] * mx + fwd_xz[0] * my,
                                right_xz[1] * mx + fwd_xz[1] * my,
                            )
                        }
                        MovementSpace::World | MovementSpace::Auto => (mx, -my),
                    };

                    let should_face_movement = ctrl.face_movement.unwrap_or(matches!(
                        active_cam_kind,
                        Some(CameraKind::ThirdPerson | CameraKind::Orbit)
                    ));
                    if should_face_movement
                        && raw_mag > 0.05
                        && !self.script_rotated_entities.contains(&cid)
                    {
                        if let Some((ref cam_id, ref cam)) = active_cam
                            && cam.kind == CameraKind::ThirdPerson
                            && !self.camera_orbit.contains_key(cam_id)
                        {
                            let init_orb = self.initial_camera_orbit_for(cam_id, cam);
                            self.camera_orbit.insert(
                                cam_id.clone(),
                                [
                                    canonical_zero_f32(init_orb[0]),
                                    canonical_zero_f32(init_orb[1]),
                                ],
                            );
                        }
                        let target_yaw = (-move_dir_x).atan2(-move_dir_z);
                        let cur_yaw = self
                            .entities
                            .get(&cid)
                            .map(|e| yaw_from_quat(e.transform.rotation))
                            .unwrap_or(0.0);
                        let mut diff = target_yaw - cur_yaw;
                        while diff > std::f32::consts::PI {
                            diff -= std::f32::consts::TAU;
                        }
                        while diff < -std::f32::consts::PI {
                            diff += std::f32::consts::TAU;
                        }
                        let max_step =
                            ctrl.turn_speed_deg.unwrap_or(720.0).max(0.0).to_radians() * dt;
                        let next_yaw = if diff.abs() <= max_step {
                            target_yaw
                        } else {
                            cur_yaw + diff.signum() * max_step
                        };
                        facing_rot_to_apply = Some(
                            scrub_quat([0.0, (next_yaw * 0.5).sin(), 0.0, (next_yaw * 0.5).cos()])
                                .0,
                        );
                    }

                    let dx = move_dir_x * ctrl.speed * dt;
                    let dz = move_dir_z * ctrl.speed * dt;
                    [dx, vy * dt, dz]
                }
                ControllerKind::Character2d => {
                    if should_jump {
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

            if grounded_before
                && ctrl.carry_on_moving_platforms
                && let Some(ref plat_id) = self
                    .entities
                    .get(&cid)
                    .and_then(|e| e.ground_entity.clone())
                && let Some(plat_delta) = kinematic_deltas.get(plat_id)
            {
                desired_delta[0] += plat_delta[0];
                desired_delta[1] += plat_delta[1];
                desired_delta[2] += plat_delta[2];
            }

            planned_controllers.push(PlannedControllerStep {
                cid,
                desired_delta,
                step_h,
                slope_deg,
                facing_rot_to_apply,
                vy,
                coyote_t,
                buffer_t,
            });
        }

        if !planned_controllers.is_empty() {
            let requests: Vec<zulvox_physics::CharacterMoveRequest<'_>> = planned_controllers
                .iter()
                .map(|p| zulvox_physics::CharacterMoveRequest {
                    id: &p.cid,
                    desired_delta: p.desired_delta,
                    dt,
                    step_height: p.step_h,
                    slope_limit_deg: p.slope_deg,
                    rotation: p.facing_rot_to_apply,
                })
                .collect();
            let step_results = self.physics.move_characters_batch(&requests);
            for mut p in planned_controllers {
                if let Some(res) = step_results.get(&p.cid) {
                    let (clean_pos, c1) = scrub_vec3(res.position);
                    let (clean_vel, c2) = scrub_vec3(res.velocity);
                    self.nonfinite_scrubbed += c1 + c2;
                    if let Some(ent) = self.entities.get_mut(&p.cid) {
                        ent.transform.position = clean_pos;
                        if let Some(rot) = p.facing_rot_to_apply {
                            ent.transform.rotation = rot;
                        }
                        ent.linear_velocity = clean_vel;
                        ent.grounded = res.grounded;
                        ent.ground_entity = res.ground_entity.clone();
                        ent.coyote_timer_s = canonical_zero_f32(p.coyote_t);
                        ent.jump_buffer_timer_s = canonical_zero_f32(p.buffer_t);
                    }
                    if res.grounded && p.vy < 0.0 {
                        p.vy = 0.0;
                    }
                    self.player_vertical_vel.insert(p.cid, p.vy);
                }
            }
        }

        // 4. Step physics pipeline and collect sorted contact/sensor events.
        self.step_force_volumes(dt);
        self.step_vehicles(dt);
        let physics_events = self.physics.step(dt);

        // Record current kinematic positions for next tick's moving-platform carry delta.
        self.prev_kinematic_pos.clear();
        for (eid, ent) in &self.entities {
            if ent.alive
                && matches!(
                    ent.components.get("rigidbody"),
                    Some(Component::RigidBody(rb)) if rb.kind == zulvox_contract::RigidBodyKind::Kinematic
                )
            {
                self.prev_kinematic_pos
                    .insert(eid.clone(), ent.transform.position);
            }
        }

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
        self.refresh_world_transforms();
        self.sync_first_person_camera_positions();
        let physics_us = t_physics.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 5a-nav. Invalidate NavGrid if any carving navObstacle moved > 0.05 m, then tick Behavior Trees.
        let mut obs_moved = false;
        for (eid, ent) in &self.entities {
            if !ent.alive {
                continue;
            }
            if let Some(Component::NavObstacle(no)) = ent.components.get("navObstacle")
                && no.enabled
                && no.carve
            {
                let cur = ent.world_transform.position;
                if let Some(&prev) = self.prev_nav_obstacle_pos.get(eid) {
                    let dx = cur[0] - prev[0];
                    let dy = cur[1] - prev[1];
                    let dz = cur[2] - prev[2];
                    if dx * dx + dy * dy + dz * dz > 0.05 * 0.05 {
                        obs_moved = true;
                        self.prev_nav_obstacle_pos.insert(eid.clone(), cur);
                    }
                } else {
                    self.prev_nav_obstacle_pos.insert(eid.clone(), cur);
                }
            }
        }
        if obs_moved {
            self.nav_grid = None;
        }
        let bt_ids: Vec<String> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                let bt = e.behavior_state.as_ref()?;
                (e.alive
                    && bt.enabled
                    && self
                        .clock
                        .tick
                        .is_multiple_of(bt.tick_interval_ticks.max(1) as u64))
                .then_some(id.clone())
            })
            .collect();
        if !bt_ids.is_empty() {
            let sim_time_s = self.clock.tick as f32 * dt;
            let entity_positions: BTreeMap<String, [f32; 3]> = self
                .entities
                .iter()
                .filter(|(_, e)| e.alive)
                .map(|(k, e)| (k.clone(), e.world_transform.position))
                .collect();
            let mut bt_events: Vec<(String, crate::behavior::BtFiredEvent)> = Vec::new();
            let mut bt_moves: Vec<(String, crate::behavior::BtMoveGoal)> = Vec::new();
            for bid in bt_ids {
                let res = {
                    let Some(ent) = self.entities.get_mut(&bid) else {
                        continue;
                    };
                    let epos = ent.world_transform.position;
                    let Some(ref mut bt_state) = ent.behavior_state else {
                        continue;
                    };
                    let Some(doc) = self.behavior_trees.get(&bt_state.tree_id) else {
                        continue;
                    };
                    let interval_dt = dt * (bt_state.tick_interval_ticks.max(1) as f32);
                    crate::behavior::tick_behavior_tree(
                        bt_state,
                        doc,
                        epos,
                        &entity_positions,
                        interval_dt,
                        sim_time_s,
                    )
                };
                for ev in res.1 {
                    bt_events.push((bid.clone(), ev));
                }
                if let Some(mg) = res.2 {
                    bt_moves.push((bid, mg));
                }
            }
            if !bt_moves.is_empty() {
                if self.nav_grid.is_none() {
                    self.nav_grid = Some(build_nav_grid(
                        &self.scene,
                        &self.entities,
                        &self.terrain_grids,
                        0.45,
                    ));
                }
                for (bid, mg) in bt_moves {
                    let Some(cur_pos) = self.entities.get(&bid).map(|e| e.world_transform.position)
                    else {
                        continue;
                    };
                    let grid = self.nav_grid.as_ref().expect("nav_grid built");
                    let path = zulvox_nav::find_path(grid, cur_pos, mg.target);
                    let next_pt = path
                        .waypoints
                        .iter()
                        .copied()
                        .find(|wp| {
                            let dx = wp[0] - cur_pos[0];
                            let dz = wp[2] - cur_pos[2];
                            let dy = wp[1] - cur_pos[1];
                            (dx * dx + dy * dy + dz * dz).sqrt() > 0.25
                        })
                        .unwrap_or(mg.target);
                    let dx = next_pt[0] - cur_pos[0];
                    let dy = if self.scene.meta.space == SceneSpace::TwoD {
                        next_pt[1] - cur_pos[1]
                    } else {
                        0.0
                    };
                    let dz = if self.scene.meta.space == SceneSpace::ThreeD {
                        next_pt[2] - cur_pos[2]
                    } else {
                        0.0
                    };
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    let speed = mg.speed.unwrap_or(3.0).max(0.0);
                    if dist <= mg.stop_distance {
                        if let Some(ent) = self.entities.get_mut(&bid)
                            && let Some(ref mut bt) = ent.behavior_state
                        {
                            bt.move_arrived_node = Some(mg.node_id);
                        }
                    } else if dist > 1e-4 && speed > 0.0 {
                        let step = (speed * dt).min(dist);
                        let next_pos = [
                            cur_pos[0] + dx / dist * step,
                            cur_pos[1] + dy / dist * step,
                            cur_pos[2] + dz / dist * step,
                        ];
                        if let Some(ent) = self.entities.get_mut(&bid) {
                            ent.transform.position = next_pos;
                            ent.world_transform.position = next_pos;
                        }
                    }
                }
            }
            for (bid, ev) in bt_events {
                self.emit_event(ev.name, Some(bid), ev.target_entity, ev.data);
            }
        }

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
                .map(|e| e.world_transform.position);

            for (nid, nav) in nav_agents {
                let Some(agent_pos) = self.entities.get(&nid).map(|e| e.world_transform.position)
                else {
                    continue;
                };
                let target_pos = if let Some(ref tid) = nav.target {
                    self.entities
                        .get(tid)
                        .filter(|e| e.alive)
                        .map(|e| e.world_transform.position)
                } else if matches!(nav.mode, NavAgentMode::Chase | NavAgentMode::Flee) {
                    fallback_player_pos
                } else {
                    None
                };

                let steer = {
                    let grid = self.nav_grid.as_ref().expect("nav_grid initialized");
                    let state = self.nav_agent_states.entry(nid.clone()).or_default();
                    compute_agent_steering_with_id(
                        agent_pos,
                        &nav,
                        state,
                        target_pos,
                        grid,
                        self.clock.tick,
                        Some(&nid),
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

        // 5c. Step deterministic Animator clip selection / AnimGraph state machines and playback time.
        let t_anim = std::time::Instant::now();
        let space = self.scene.meta.space;
        let mut pending_anim_events: Vec<(String, zulvox_anim::FiredAnimEvent)> = Vec::new();
        for (eid, ent) in &mut self.entities {
            if !ent.alive {
                continue;
            }
            let Some(Component::Animator(anim)) = ent.components.get("animator") else {
                continue;
            };
            let auto_loco = ent.anim_auto_override.unwrap_or(anim.auto_locomotion);
            let eff_speed = ent.anim_speed_override.unwrap_or(anim.speed);

            if let Some(ref gkey) = anim.graph
                && let Some(graph) = self.anim_graphs.get(gkey)
            {
                let gs = ent
                    .anim_graph_state
                    .get_or_insert_with(|| zulvox_anim::AnimGraphState::from_graph(graph));
                if auto_loco {
                    let ctrl_kind = match ent.components.get("controller") {
                        Some(Component::Controller(c)) => Some(c.kind),
                        _ => None,
                    };
                    let horiz_speed = match (space, ctrl_kind) {
                        (SceneSpace::ThreeD, _) => {
                            ent.linear_velocity[0].hypot(ent.linear_velocity[2])
                        }
                        (SceneSpace::TwoD, Some(ControllerKind::Topdown2d)) => {
                            ent.linear_velocity[0].hypot(ent.linear_velocity[1])
                        }
                        (SceneSpace::TwoD, _) => ent.linear_velocity[0].abs(),
                    };
                    if matches!(
                        graph.parameters.get("speed"),
                        Some(zulvox_contract::AnimParamDef::Float { .. })
                    ) {
                        gs.set_float("speed", horiz_speed);
                    }
                    if matches!(
                        graph.parameters.get("grounded"),
                        Some(zulvox_contract::AnimParamDef::Bool { .. })
                    ) {
                        gs.set_bool("grounded", ent.grounded);
                    }
                    if matches!(
                        graph.parameters.get("velY"),
                        Some(zulvox_contract::AnimParamDef::Float { .. })
                    ) {
                        gs.set_float("velY", ent.linear_velocity[1]);
                    }
                }
                if ent.anim_playing {
                    let mesh_asset = match ent.components.get("mesh") {
                        Some(Component::Mesh(m)) => Some(m.asset.as_str()),
                        _ => None,
                    };
                    let empty_durs = BTreeMap::new();
                    let durs = mesh_asset
                        .and_then(|mk| self.anim_clip_durations.get(mk))
                        .unwrap_or(&empty_durs);
                    let fired = zulvox_anim::step_anim_graph(graph, gs, dt * eff_speed, durs);
                    for ev in fired {
                        pending_anim_events.push((eid.clone(), ev));
                    }
                }
                ent.anim_clip = Some(gs.current_state.clone());
                ent.anim_time = canonical_zero_f32(gs.state_time_s);
                ent.anim_prev_clip = gs.prev_state.clone();
                ent.anim_prev_time = canonical_zero_f32(gs.prev_time_s);
                ent.anim_blend_elapsed = gs.crossfade_elapsed;
                ent.anim_blend_duration = gs.crossfade_duration;
                continue;
            }

            let next_clip = if auto_loco {
                let (ctrl_kind, ctrl_speed) = match ent.components.get("controller") {
                    Some(Component::Controller(c)) => (Some(c.kind), Some(c.speed)),
                    _ => (None, None),
                };
                let horiz_speed = match (space, ctrl_kind) {
                    (SceneSpace::ThreeD, _) => ent.linear_velocity[0].hypot(ent.linear_velocity[2]),
                    (SceneSpace::TwoD, Some(ControllerKind::Topdown2d)) => {
                        ent.linear_velocity[0].hypot(ent.linear_velocity[1])
                    }
                    (SceneSpace::TwoD, _) => ent.linear_velocity[0].abs(),
                };
                let run_thresh = anim
                    .run_speed_threshold
                    .unwrap_or_else(|| ctrl_speed.map(|s| s * 0.65).unwrap_or(4.5));
                if ctrl_kind.is_some()
                    && !matches!(ctrl_kind, Some(ControllerKind::Topdown2d))
                    && !ent.grounded
                    && ent.linear_velocity[1].abs() > 0.2
                {
                    "jump".to_string()
                } else if horiz_speed > run_thresh {
                    "run".to_string()
                } else if horiz_speed > 0.25 {
                    "walk".to_string()
                } else {
                    "idle".to_string()
                }
            } else {
                ent.anim_clip.clone().unwrap_or_else(|| anim.clip.clone())
            };

            if ent.anim_clip.as_deref() != Some(next_clip.as_str()) {
                ent.anim_prev_clip = ent.anim_clip.clone();
                ent.anim_prev_time = ent.anim_time;
                ent.anim_blend_elapsed = 0.0;
                ent.anim_blend_duration = anim.blend_s.max(0.0);
                ent.anim_clip = Some(next_clip);
                ent.anim_time = 0.0;
            } else if ent.anim_playing {
                let next_t = ent.anim_time + dt * eff_speed;
                ent.anim_time = canonical_zero_f32(if next_t.is_finite() {
                    next_t.max(0.0)
                } else {
                    0.0
                });
                if ent.anim_blend_duration > 0.0 && ent.anim_prev_clip.is_some() {
                    ent.anim_blend_elapsed =
                        (ent.anim_blend_elapsed + dt).min(ent.anim_blend_duration);
                    if ent.anim_blend_elapsed >= ent.anim_blend_duration {
                        ent.anim_prev_clip = None;
                    }
                }
            }
        }
        for (eid, ev) in pending_anim_events {
            let mut payload = serde_json::json!({
                "state": ev.state,
                "timeNorm": ev.time_norm,
            });
            if let (Some(obj), Some(serde_json::Value::Object(extra))) =
                (payload.as_object_mut(), ev.data)
            {
                for (k, v) in extra {
                    obj.insert(k, v);
                }
            }
            self.emit_event(&ev.name, Some(eid), None, payload);
        }
        // Step deterministic 2D sprite sheet flipbooks (`v3.1.0`, `GAP-2D1`).
        let mut pending_sprite_events = Vec::new();
        let sprite_ids: Vec<String> = self
            .entities
            .iter()
            .filter_map(|(id, e)| {
                (e.alive && e.components.contains_key("spriteAnimator")).then_some(id.clone())
            })
            .collect();
        for sid in sprite_ids {
            let Some(ent) = self.entities.get_mut(&sid) else {
                continue;
            };
            let Some(Component::SpriteAnimator(comp)) =
                ent.components.get("spriteAnimator").cloned()
            else {
                continue;
            };
            let Some(sheet) = self.spritesheets.get(&comp.sheet) else {
                continue;
            };
            let vel = ent.linear_velocity;
            let grd = ent.grounded;
            let st = ent.sprite_anim_state.get_or_insert_with(|| {
                crate::spritesheet::init_sprite_anim_state(&comp, Some(sheet))
            });
            let evs = crate::spritesheet::step_sprite_animator(st, &comp, sheet, dt, vel, grd);
            for ev in evs {
                pending_sprite_events.push((sid.clone(), ev));
            }
        }
        for (sid, ev) in pending_sprite_events {
            let mut payload = serde_json::json!({ "frame": ev.frame });
            if let (Some(obj), Some(serde_json::Value::Object(extra))) =
                (payload.as_object_mut(), ev.data)
            {
                for (k, v) in extra {
                    obj.insert(k, v);
                }
            }
            self.emit_event(&ev.event, Some(sid), None, payload);
        }
        let anim_us = t_anim.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 5d. Sync alive VFX emitter poses, ribbon trail poses, and step particles.
        let t_vfx = std::time::Instant::now();
        if !self.vfx.emitters().is_empty() {
            for (id, ent) in &self.entities {
                if ent.alive && ent.components.contains_key("vfx") {
                    self.vfx.set_emitter_pose(id, ent.world_transform.position);
                }
            }
            self.vfx.step(dt);
        }
        if !self.vfx.trails().is_empty() {
            for (id, ent) in &self.entities {
                if ent.alive && ent.components.contains_key("trail") {
                    self.vfx
                        .step_trail_pose(id, ent.world_transform.position, dt);
                }
            }
        }
        // Advance deterministic impulse hit-reactions (`v3.0.0`, `GAP-G4`).
        self.step_combat_and_destructibles(dt);
        for ent in self.entities.values_mut() {
            if let Some(ref mut hr) = ent.hit_reaction {
                hr.elapsed_s += dt;
                if hr.elapsed_s >= hr.duration_s {
                    ent.hit_reaction = None;
                }
            }
        }
        // Advance presentation-only virtual camera rig & trauma shake (strictly outside `StateDigest`).
        {
            let mut best_vcam: Option<(i32, String, f32, zulvox_contract::CameraBlendCurve)> = None;
            for (id, ent) in &self.entities {
                if !ent.alive {
                    continue;
                }
                if let Some(Component::VirtualCamera(vc)) = ent.components.get("virtualCamera") {
                    let enabled = self
                        .camera_rig
                        .enabled_overrides
                        .get(id)
                        .copied()
                        .unwrap_or(vc.enabled);
                    if !enabled {
                        continue;
                    }
                    let prio = self
                        .camera_rig
                        .priority_overrides
                        .get(id)
                        .copied()
                        .unwrap_or(vc.priority);
                    if best_vcam
                        .as_ref()
                        .is_none_or(|(bp, bid, _, _)| prio > *bp || (prio == *bp && id < bid))
                    {
                        best_vcam = Some((
                            prio,
                            id.clone(),
                            vc.blend_duration_s.max(0.0),
                            vc.blend_curve,
                        ));
                    }
                }
            }
            let next_id = best_vcam.as_ref().map(|(_, id, _, _)| id.clone());
            if next_id != self.camera_rig.active_vcam {
                self.camera_rig.prev_vcam = self.camera_rig.active_vcam.clone();
                self.camera_rig.active_vcam = next_id;
                if let Some((_, _, dur, curve)) = best_vcam {
                    self.camera_rig.blend_elapsed_s = 0.0;
                    self.camera_rig.blend_duration_s = dur;
                    self.camera_rig.blend_curve = curve;
                }
            }
            if self.camera_rig.blend_duration_s > 0.0
                && self.camera_rig.blend_elapsed_s < self.camera_rig.blend_duration_s
            {
                self.camera_rig.blend_elapsed_s =
                    (self.camera_rig.blend_elapsed_s + dt).min(self.camera_rig.blend_duration_s);
            }
            if self.camera_rig.shake_trauma > 0.0 {
                self.camera_rig.shake_time_s += dt;
                self.camera_rig.shake_trauma = (self.camera_rig.shake_trauma
                    - self.camera_rig.shake_decay_per_s * dt)
                    .max(0.0);
            }
        }
        let vfx_us = t_vfx.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 6. Emit contact, trigger, and goal events deterministically.
        let t_events = std::time::Instant::now();
        let mut entered_sensors_this_tick: BTreeSet<(String, String)> = BTreeSet::new();
        let mut exited_sensors_this_tick: BTreeSet<(String, String)> = BTreeSet::new();
        let mut solid_contact_starts_this_tick: Vec<(String, String)> = Vec::new();
        for pe in physics_events {
            let pair = if pe.entity_a <= pe.entity_b {
                (pe.entity_a.clone(), pe.entity_b.clone())
            } else {
                (pe.entity_b.clone(), pe.entity_a.clone())
            };
            let ev_name = match pe.kind {
                ContactEventKind::Start if pe.is_sensor => {
                    if !entered_sensors_this_tick.insert(pair) {
                        continue;
                    }
                    "trigger-enter"
                }
                ContactEventKind::End if pe.is_sensor => {
                    if !exited_sensors_this_tick.insert(pair) {
                        continue;
                    }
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

            if pe.kind == ContactEventKind::Start && !pe.is_sensor {
                solid_contact_starts_this_tick.push((pe.entity_a, pe.entity_b));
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
            }
        }
        let mut trigger_enter_pairs: BTreeSet<(String, String)> = entered_sensors_this_tick.clone();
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
            trigger_enter_pairs.insert(pair);
        }
        for (a, b) in solid_contact_starts_this_tick {
            self.check_trigger_and_goal(&a, &b);
            self.check_trigger_and_goal(&b, &a);
        }
        for (a, b) in trigger_enter_pairs {
            self.check_trigger_and_goal(&a, &b);
            self.check_trigger_and_goal(&b, &a);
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

        // 7a. Evaluate automatic sub-scene streaming volumes (`v3.1.0`, `GAP-W3`).
        if self
            .entities
            .values()
            .any(|e| e.alive && e.components.contains_key("streamVolume"))
        {
            self.evaluate_stream_volumes();
        }

        // 7b. Run deterministic gameplay scripts (M2 QuickJS engine) via take-and-restore.
        let t_scripts = std::time::Instant::now();
        let tick_events = self.events_since(self.last_script_event_seq, None, MAX_EVENT_HISTORY);
        if let Some(mut engine) = self.script_engine.take() {
            self.script_rotated_entities.clear();
            self.in_script_step = true;
            engine.step_scripts(self, dt, &tick_events);
            self.in_script_step = false;
            self.script_engine = Some(engine);
        } else {
            self.script_rotated_entities.clear();
        }
        self.last_script_event_seq = self.latest_event_seq();
        self.refresh_world_transforms();
        self.cleanup_dead_barrier();
        let scripts_us = t_scripts.elapsed().as_micros().min(u64::MAX as u128) as u64;

        // 8. Clear per-tick input edge flags and tick timed holds.
        self.input.end_tick();
        for pin in self.player_inputs.values_mut() {
            pin.end_tick();
        }
        self.state_revision += 1;

        // 9. Record per-second checkpoint digest when recording a replay.
        if self.recording && self.replay_tick.is_multiple_of(self.clock.tick_rate as u64) {
            self.recorded_checkpoints.push(DigestCheckpoint {
                tick: self.replay_tick,
                digest: self.digest_with_version(self.recording_digest_version),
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

        let handled_by_goal =
            goal.is_some() && trig.as_ref().is_some_and(|t| t.event == "goal-reached");

        if let Some(t) = trig
            && !handled_by_goal
        {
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
        let vfx_hex = if self.vfx.emitters().is_empty() && self.vfx.trails().is_empty() {
            None
        } else {
            Some(self.vfx.digest_hex())
        };
        compute_digest_with_dialogue(
            self.seed,
            self.clock.tick,
            &self.entities,
            &self.goals_reached,
            vfx_hex.as_deref(),
            Some(&self.dialogue_state),
        )
    }

    pub fn digest_v2(&self) -> StateDigest {
        compute_digest_v2(self)
    }

    pub fn digest_with_version(&self, version: DigestVersion) -> StateDigest {
        match version {
            DigestVersion::V1 => self.digest(),
            DigestVersion::V2 => self.digest_v2(),
        }
    }

    pub fn set_effect_confirmation_mode(&mut self, mode: EffectConfirmationMode) {
        self.effect_confirmation_mode = mode;
    }

    pub fn effect_confirmation_mode(&self) -> EffectConfirmationMode {
        self.effect_confirmation_mode
    }

    pub fn pending_effects(&self) -> &BTreeMap<EffectKey, IrreversibleEffect> {
        &self.pending_effects
    }

    fn alloc_effect_key(&mut self, source: impl Into<String>) -> EffectKey {
        let seq = self.next_effect_seq;
        self.next_effect_seq += 1;
        EffectKey {
            tick: self.clock.tick,
            source: source.into(),
            sequence: seq,
        }
    }

    fn enqueue_speculative_effect(&mut self, key: EffectKey, effect: IrreversibleEffect) {
        if self.confirmed_effect_keys.contains(&key) {
            return;
        }
        self.pending_effects.insert(key, effect);
    }

    /// Discards any buffered speculative effects produced after `restore_tick` (`D3`).
    pub fn discard_speculative_effects_after(&mut self, restore_tick: u64) -> usize {
        let before = self.pending_effects.len();
        self.pending_effects.retain(|k, _| k.tick <= restore_tick);
        before - self.pending_effects.len()
    }

    /// Commits all buffered irreversible effects up to `confirmed_tick`, deduplicated by `EffectKey` (`D3`).
    pub fn confirm_effects_up_to(&mut self, confirmed_tick: u64) -> usize {
        let ready_keys: Vec<EffectKey> = self
            .pending_effects
            .keys()
            .filter(|k| k.tick <= confirmed_tick)
            .cloned()
            .collect();
        let mut committed = 0usize;
        for key in ready_keys {
            let Some(effect) = self.pending_effects.remove(&key) else {
                continue;
            };
            if !self.confirmed_effect_keys.insert(key.clone()) {
                continue;
            }
            committed += 1;
            self.commit_irreversible_effect(key.tick, effect);
        }
        let prune_before = confirmed_tick.saturating_sub(self.tombstone_retention_ticks.max(64));
        self.confirmed_effect_keys
            .retain(|k| k.tick >= prune_before);
        committed
    }

    fn commit_irreversible_effect(&mut self, tick: u64, effect: IrreversibleEffect) {
        match effect {
            IrreversibleEffect::SaveWrite { slot, document } => {
                self.speculative_deleted_saves.remove(&slot);
                if self.save_disk_enabled
                    && let Ok(Some(path)) = self.resolve_save_slot_path(&slot)
                    && let Ok(json) = serde_json::to_string_pretty(&document)
                {
                    let _ = Self::write_save_slot_durable_with_backup(
                        &path,
                        format!("{json}\n").as_bytes(),
                    );
                }
            }
            IrreversibleEffect::SaveDelete { slot } => {
                self.speculative_deleted_saves.remove(&slot);
                if self.save_disk_enabled
                    && let Ok(Some(path)) = self.resolve_save_slot_path(&slot)
                {
                    if path.is_file() {
                        let _ = fs::remove_file(&path);
                    }
                    let bak = StoragePaths::backup_path(&path);
                    if bak.is_file() {
                        let _ = fs::remove_file(&bak);
                    }
                }
            }
            IrreversibleEffect::AchievementUnlock { id, data } => {
                let seq = self.next_achievement_seq;
                self.next_achievement_seq += 1;
                push_bounded(
                    &mut self.confirmed_achievements,
                    ConfirmedAchievement {
                        seq,
                        tick,
                        id,
                        data,
                    },
                    MAX_HEADLESS_QUEUE_LEN,
                );
            }
            IrreversibleEffect::AudioCue { cue } => {
                push_bounded(&mut self.pending_audio_cues, cue, MAX_HEADLESS_QUEUE_LEN);
            }
            IrreversibleEffect::AudioDsp { command } => {
                push_bounded(
                    &mut self.pending_audio_dsp_commands,
                    command,
                    MAX_HEADLESS_QUEUE_LEN,
                );
            }
            IrreversibleEffect::Haptic { command } => {
                push_bounded(&mut self.rumble_queue, command, MAX_HEADLESS_QUEUE_LEN);
            }
        }
    }

    /// Unlocks an achievement deterministically (immediately in `Immediate` mode, or buffered until
    /// `confirm_effects_up_to` in `SpeculativeRollback` mode) (`D3`).
    pub fn unlock_achievement(&mut self, id: &str, data: serde_json::Value) -> bool {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return false;
        }
        if !self.unlocked_achievements.insert(trimmed.to_string()) {
            return false;
        }
        let clean_id = trimmed.to_string();
        match self.effect_confirmation_mode {
            EffectConfirmationMode::Immediate => {
                let seq = self.next_achievement_seq;
                self.next_achievement_seq += 1;
                push_bounded(
                    &mut self.confirmed_achievements,
                    ConfirmedAchievement {
                        seq,
                        tick: self.clock.tick,
                        id: clean_id,
                        data,
                    },
                    MAX_HEADLESS_QUEUE_LEN,
                );
            }
            EffectConfirmationMode::SpeculativeRollback => {
                let key = self.alloc_effect_key(format!("achievement:{clean_id}"));
                self.enqueue_speculative_effect(
                    key,
                    IrreversibleEffect::AchievementUnlock { id: clean_id, data },
                );
            }
        }
        true
    }

    /// Drains only confirmed achievement unlocks (`D3`).
    pub fn drain_confirmed_achievements(&mut self) -> Vec<ConfirmedAchievement> {
        std::mem::take(&mut self.confirmed_achievements)
    }

    fn current_session_snapshot_config(&self) -> SessionSnapshotConfig {
        SessionSnapshotConfig {
            manifest_gravity: self.manifest_gravity,
            manifest_input_map: self.manifest_input_map.clone(),
            render_profile: self.render_profile.clone(),
            ui_config: self.ui_config.clone(),
        }
    }

    pub(crate) fn refresh_snapshot_envelope_cache(&mut self) {
        let active_scene = Arc::new(self.scene.clone());
        let subscene_instances = self.subscene_instances.clone();
        let session_config = self.current_session_snapshot_config();
        let asset_refs = compute_asset_refs(
            &active_scene,
            &subscene_instances,
            self.project_root.as_deref(),
        );
        let content_revision = compute_content_revision(
            &active_scene,
            &subscene_instances,
            Some(&session_config),
            &asset_refs,
        );
        self.cached_envelope = Arc::new(CachedSnapshotEnvelope {
            active_scene,
            subscene_instances,
            session_config,
            asset_refs,
            content_revision,
        });
        self.envelope_dirty = false;
    }

    pub fn subscene_instances(&self) -> &BTreeMap<String, SubsceneSnapshotRecord> {
        &self.subscene_instances
    }

    pub fn content_revision(&self) -> &str {
        &self.cached_envelope.content_revision
    }

    pub fn snapshot(&self) -> Result<WorldSnapshot, SimError> {
        let physics = self.physics.snapshot()?;
        let vfx = if self.vfx.emitters().is_empty() && self.vfx.trails().is_empty() {
            None
        } else {
            Some(self.vfx.clone())
        };
        let (active_scene, subscene_instances, session_config, asset_refs, content_revision) =
            if !self.envelope_dirty {
                (
                    Arc::clone(&self.cached_envelope.active_scene),
                    self.cached_envelope.subscene_instances.clone(),
                    self.cached_envelope.session_config.clone(),
                    self.cached_envelope.asset_refs.clone(),
                    self.cached_envelope.content_revision.clone(),
                )
            } else {
                let cur_session_cfg = self.current_session_snapshot_config();
                let active_scene = Arc::new(self.scene.clone());
                let subscene_instances = self.subscene_instances.clone();
                let asset_refs = compute_asset_refs(
                    &active_scene,
                    &subscene_instances,
                    self.project_root.as_deref(),
                );
                let content_revision = compute_content_revision(
                    &active_scene,
                    &subscene_instances,
                    Some(&cur_session_cfg),
                    &asset_refs,
                );
                (
                    active_scene,
                    subscene_instances,
                    cur_session_cfg,
                    asset_refs,
                    content_revision,
                )
            };

        Ok(WorldSnapshot {
            snapshot_version: SNAPSHOT_VERSION_V2,
            content_revision: Some(content_revision),
            active_scene: Some(active_scene),
            subscene_instances,
            session_config: Some(session_config),
            asset_refs,
            in_memory_saves: self.in_memory_saves.clone(),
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
            last_script_event_seq: Some(self.last_script_event_seq),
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
            camera_orbit: self.camera_orbit.clone(),
            script_rotated_entities: self.script_rotated_entities.clone(),
            prev_kinematic_pos: self.prev_kinematic_pos.clone(),
            dialogue_state: self.dialogue_state.clone(),
            active_scene_path: self.active_scene_path.clone(),
            scene_generation: self.scene_generation,
            loaded_sub_scenes: self.loaded_sub_scenes.clone(),
            pending_scene_transition: self.pending_scene_transition.clone(),
            input_hold_ticks: self.input_hold_ticks.clone(),
            input_last_press_tick: self.input_last_press_tick.clone(),
            input_triggered: self.input_triggered.clone(),
            input_just_triggered: self.input_just_triggered.clone(),
            input_context_stack: self.input_context_stack.clone(),
            paused_ticks: self.paused_ticks,
            dead_tombstones: self.dead_tombstones.clone(),
            tombstone_retention_ticks: self.tombstone_retention_ticks,
            next_effect_seq: self.next_effect_seq,
            unlocked_achievements: self.unlocked_achievements.clone(),
            speculative_deleted_saves: self.speculative_deleted_saves.clone(),
            physics,
        })
    }

    fn load_catalogs_for_restore(
        root: &Path,
        scene: &SceneDocument,
        entities: &BTreeMap<String, EntityState>,
    ) -> Result<RestoredCatalogs, SimError> {
        let mut out = RestoredCatalogs::default();
        for (key, decl) in &scene.assets {
            let rel = lifecycle::normalize_asset_path(&decl.path);
            if crate::snapshot_envelope::is_builtin_or_virtual_asset_path(&rel) {
                continue;
            }
            if rel.is_empty() || rel.contains("..") || Path::new(&rel).is_absolute() {
                return Err(SimError::IncompatibleSnapshot(format!(
                    "invalid asset path '{}' for {:?} asset '{key}'",
                    decl.path, decl.kind
                )));
            }
            let full = root.join(&rel);
            match decl.kind {
                AssetKind::AnimGraph => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        SimError::ContentMissing(format!(
                            "failed to read animgraph asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    let doc = zulvox_contract::parse_anim_graph_json(&text).map_err(|e| {
                        SimError::IncompatibleSnapshot(format!(
                            "failed to parse animgraph asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    out.anim_graphs.insert(key.clone(), doc);
                }
                AssetKind::Mesh => {
                    if !full.is_file() {
                        return Err(SimError::ContentMissing(format!(
                            "missing mesh asset '{key}' at '{}'",
                            decl.path
                        )));
                    }
                    if zulvox_anim::is_skinned_gltf(&full) {
                        let asset = zulvox_anim::load_skinned_gltf(&full).map_err(|e| {
                            SimError::IncompatibleSnapshot(format!(
                                "failed to load skinned mesh '{key}' at '{}': {e}",
                                decl.path
                            ))
                        })?;
                        let durs: BTreeMap<String, f32> = asset
                            .clips
                            .iter()
                            .map(|(k, c)| (k.clone(), c.duration_s))
                            .collect();
                        out.anim_clip_durations.insert(key.clone(), durs);
                    }
                }
                AssetKind::Sequence => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        SimError::ContentMissing(format!(
                            "failed to read sequence asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    let doc = zulvox_contract::parse_sequence_json(&text).map_err(|e| {
                        SimError::IncompatibleSnapshot(format!(
                            "failed to parse sequence asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    out.sequences.insert(key.clone(), doc);
                }
                AssetKind::Behavior => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        SimError::ContentMissing(format!(
                            "failed to read behavior asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    let doc = zulvox_contract::parse_behavior_tree_json(&text).map_err(|e| {
                        SimError::IncompatibleSnapshot(format!(
                            "failed to parse behavior asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    out.behavior_trees.insert(key.clone(), doc);
                }
                AssetKind::Dialogue => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        SimError::ContentMissing(format!(
                            "failed to read dialogue asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    let doc = zulvox_contract::parse_dialogue_json(&text).map_err(|e| {
                        SimError::IncompatibleSnapshot(format!(
                            "failed to parse dialogue asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    out.dialogues.insert(key.clone(), doc);
                }
                AssetKind::SpriteSheet => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        SimError::ContentMissing(format!(
                            "failed to read spritesheet asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    let doc = zulvox_contract::parse_spritesheet_json(&text).map_err(|e| {
                        SimError::IncompatibleSnapshot(format!(
                            "failed to parse spritesheet asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    out.spritesheets.insert(key.clone(), doc);
                }
                AssetKind::Items => {
                    let text = fs::read_to_string(&full).map_err(|e| {
                        SimError::ContentMissing(format!(
                            "failed to read items asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    let doc = zulvox_contract::parse_items_json(&text).map_err(|e| {
                        SimError::IncompatibleSnapshot(format!(
                            "failed to parse items asset '{key}' at '{}': {e}",
                            decl.path
                        ))
                    })?;
                    out.item_databases.insert(key.clone(), doc);
                }
                _ => {}
            }
        }
        let mut seen_extra_graphs = BTreeSet::new();
        for (eid, ent) in entities {
            if !ent.alive {
                continue;
            }
            if let Some(Component::Animator(a)) = ent.components.get("animator")
                && let Some(ref gpath) = a.graph
                && !out.anim_graphs.contains_key(gpath)
                && seen_extra_graphs.insert(gpath.clone())
            {
                let rel = lifecycle::normalize_asset_path(gpath);
                if rel.is_empty() || rel.contains("..") || Path::new(&rel).is_absolute() {
                    return Err(SimError::IncompatibleSnapshot(format!(
                        "invalid animator.graph path '{gpath}' on entity '{eid}'"
                    )));
                }
                let full = root.join(&rel);
                let text = fs::read_to_string(&full).map_err(|e| {
                    SimError::ContentMissing(format!(
                        "failed to read animator.graph '{gpath}' on entity '{eid}': {e}"
                    ))
                })?;
                let doc = zulvox_contract::parse_anim_graph_json(&text).map_err(|e| {
                    SimError::IncompatibleSnapshot(format!(
                        "failed to parse animator.graph '{gpath}' on entity '{eid}': {e}"
                    ))
                })?;
                out.anim_graphs.insert(gpath.clone(), doc);
            }
        }
        Ok(out)
    }

    pub fn restore(&mut self, snap: &WorldSnapshot) -> Result<(), SimError> {
        verify_snapshot_before_restore(snap, self.scene.meta.space, self.project_root.as_deref())?;

        let is_v2 = snap.snapshot_version >= SNAPSHOT_VERSION_V2;
        let mut candidate_scene: SceneDocument = if is_v2 {
            snap.active_scene
                .as_deref()
                .expect("verified active_scene")
                .clone()
        } else {
            self.scene.clone()
        };
        let candidate_session_cfg: SessionSnapshotConfig = if is_v2 {
            snap.session_config
                .clone()
                .unwrap_or_else(|| self.current_session_snapshot_config())
        } else {
            self.current_session_snapshot_config()
        };
        let candidate_gravity = candidate_scene
            .meta
            .gravity
            .or(candidate_session_cfg.manifest_gravity)
            .unwrap_or_else(|| candidate_scene.effective_gravity(None));

        let mut candidate_physics =
            PhysicsWorld::new(candidate_scene.meta.space, candidate_gravity);
        candidate_physics.restore(&snap.physics)?;

        let mut candidate_terrain_grids = BTreeMap::new();
        if candidate_scene.meta.space == SceneSpace::ThreeD {
            for (id, ent) in &snap.entities {
                if ent.alive
                    && let Some(Component::Terrain(tc)) = ent.components.get("terrain")
                {
                    candidate_terrain_grids
                        .insert(id.clone(), zulvox_terrain::evaluate_terrain(tc));
                }
            }
        }

        let candidate_input_map = candidate_scene
            .meta
            .input
            .clone()
            .or_else(|| candidate_session_cfg.manifest_input_map.clone());

        let candidate_subscene_instances = if is_v2 {
            snap.subscene_instances.clone()
        } else {
            BTreeMap::new()
        };

        let mut candidate_subscene_owned_asset_keys: BTreeMap<String, Vec<String>> =
            BTreeMap::new();
        let mut all_subscene_keys: BTreeSet<String> = BTreeSet::new();
        let mut candidate_resource_refcounts: BTreeMap<(&'static str, String), BTreeSet<String>> =
            BTreeMap::new();
        for (pfx, sub_rec) in &candidate_subscene_instances {
            let pfx_tag = format!("{pfx}::");
            let mut owned = Vec::new();
            for (k, decl) in &sub_rec.scene.assets {
                let ns_key = if k.starts_with(&pfx_tag) {
                    k.clone()
                } else {
                    format!("{pfx_tag}{k}")
                };
                candidate_scene
                    .assets
                    .entry(ns_key.clone())
                    .or_insert_with(|| decl.clone());
                all_subscene_keys.insert(ns_key.clone());
                owned.push(ns_key);
                lifecycle::add_resource_ref(&mut candidate_resource_refcounts, decl, pfx);
            }
            candidate_subscene_owned_asset_keys.insert(pfx.clone(), owned);
        }
        for (k, decl) in &candidate_scene.assets {
            if !all_subscene_keys.contains(k) {
                lifecycle::add_resource_ref(&mut candidate_resource_refcounts, decl, "__main__");
            }
        }

        let catalogs = if let Some(ref root) = self.project_root {
            Self::load_catalogs_for_restore(root, &candidate_scene, &snap.entities)?
        } else {
            RestoredCatalogs {
                anim_graphs: self.anim_graphs.clone(),
                anim_clip_durations: self.anim_clip_durations.clone(),
                sequences: self.sequences.clone(),
                behavior_trees: self.behavior_trees.clone(),
                dialogues: self.dialogues.clone(),
                spritesheets: self.spritesheets.clone(),
                item_databases: self.item_databases.clone(),
            }
        };

        let mut has_nav_agent = false;
        let mut max_nav_radius = 0.0_f32;
        for ent in snap.entities.values() {
            if ent.alive
                && let Some(Component::NavAgent(nav)) = ent.components.get("navAgent")
            {
                has_nav_agent = true;
                let r = if nav.radius.is_finite() {
                    nav.radius.max(0.0)
                } else {
                    0.45
                };
                max_nav_radius = max_nav_radius.max(r);
            }
        }
        let candidate_nav_grid = if has_nav_agent {
            let radius = if max_nav_radius > 0.0 {
                max_nav_radius
            } else {
                0.45
            };
            Some(build_nav_grid(
                &candidate_scene,
                &snap.entities,
                &candidate_terrain_grids,
                radius,
            ))
        } else {
            None
        };

        let mut candidate_prev_nav_obstacle_pos = BTreeMap::new();
        for (eid, ent) in &snap.entities {
            if ent.alive
                && let Some(Component::NavObstacle(no)) = ent.components.get("navObstacle")
                && no.enabled
                && no.carve
            {
                candidate_prev_nav_obstacle_pos.insert(eid.clone(), ent.world_transform.position);
            }
        }

        let candidate_in_memory_saves = if is_v2 {
            snap.in_memory_saves.clone()
        } else {
            self.in_memory_saves.clone()
        };

        let candidate_scene_arc = Arc::new(candidate_scene.clone());
        let candidate_asset_refs = compute_asset_refs(
            &candidate_scene_arc,
            &candidate_subscene_instances,
            self.project_root.as_deref(),
        );
        let candidate_content_rev = compute_content_revision(
            &candidate_scene_arc,
            &candidate_subscene_instances,
            Some(&candidate_session_cfg),
            &candidate_asset_refs,
        );
        let candidate_cached_envelope = Arc::new(CachedSnapshotEnvelope {
            active_scene: candidate_scene_arc,
            subscene_instances: candidate_subscene_instances.clone(),
            session_config: candidate_session_cfg.clone(),
            asset_refs: candidate_asset_refs,
            content_revision: candidate_content_rev,
        });

        let mut candidate = World {
            scene: candidate_scene,
            render_profile: candidate_session_cfg.render_profile.clone(),
            clock: snap.clock.clone(),
            seed: snap.seed,
            rng: DeterministicRng::new(snap.seed),
            entities: snap.entities.clone(),
            physics: candidate_physics,
            vfx: snap.vfx.clone().unwrap_or_default(),
            terrain_grids: candidate_terrain_grids,
            nav_grid: candidate_nav_grid,
            nav_agent_states: snap.nav_agent_states.clone(),
            camera_orbit: snap.camera_orbit.clone(),
            script_rotated_entities: snap.script_rotated_entities.clone(),
            in_script_step: false,
            input: snap.input.clone(),
            player_inputs: snap.player_inputs.clone(),
            goals_reached: snap.goals_reached.clone(),
            fired_triggers: snap.fired_triggers.clone(),
            player_vertical_vel: snap.player_vertical_vel.clone(),
            player_fell_out: snap.player_fell_out.clone(),
            next_event_seq: snap.next_event_seq,
            last_script_event_seq: snap
                .last_script_event_seq
                .unwrap_or_else(|| snap.next_event_seq.saturating_sub(1)),
            events: snap.events.iter().cloned().collect(),
            state_revision: snap.state_revision,
            nonfinite_scrubbed: snap.nonfinite_scrubbed,
            active_sensor_pairs: snap.active_sensor_pairs.clone(),
            script_initialized: snap.script_initialized.clone(),
            script_disabled_modules: snap.script_disabled_modules.clone(),
            script_rng_draws: snap.script_rng_draws.clone(),
            next_spawn_seq: snap.next_spawn_seq.max(1),
            script_logs: self.script_logs.clone(),
            script_errors: self.script_errors.clone(),
            pending_audio_cues: self.pending_audio_cues.clone(),
            next_audio_seq: self.next_audio_seq,
            graphics_state: self.graphics_state.clone(),
            graphics_capabilities: self.graphics_capabilities.clone(),
            ui_config: candidate_session_cfg.ui_config.clone(),
            builtin_overlay_open: self.builtin_overlay_open,
            was_paused_before_overlay: self.was_paused_before_overlay,
            ui_scale_override: self.ui_scale_override,
            window_mode: self.window_mode,
            window_width: self.window_width,
            window_height: self.window_height,
            manifest_render_width: self.manifest_render_width,
            manifest_render_height: self.manifest_render_height,
            initial_snapshot: None,
            pending_graphics_commands: self.pending_graphics_commands.clone(),
            profiler: FlightRecorder::new(0),
            net_status: self.net_status.clone(),
            net_lobby: self.net_lobby.clone(),
            in_memory_saves: candidate_in_memory_saves,
            project_root: self.project_root.clone(),
            save_disk_enabled: self.save_disk_enabled,
            anim_graphs: catalogs.anim_graphs,
            anim_clip_durations: catalogs.anim_clip_durations,
            sequences: catalogs.sequences,
            behavior_trees: catalogs.behavior_trees,
            dialogues: catalogs.dialogues,
            dialogue_state: snap.dialogue_state.clone(),
            camera_rig: self.camera_rig.clone(),
            prev_nav_obstacle_pos: candidate_prev_nav_obstacle_pos,
            prev_kinematic_pos: snap.prev_kinematic_pos.clone(),
            ui_overrides: self.ui_overrides.clone(),
            sprite_overrides: self.sprite_overrides.clone(),
            input_context_stack: snap.input_context_stack.clone(),
            input_map: candidate_input_map,
            manifest_input_map: candidate_session_cfg.manifest_input_map.clone(),
            paused_ticks: snap.paused_ticks,
            pending_audio_bus_volumes: self.pending_audio_bus_volumes.clone(),
            pending_audio_dsp_commands: self.pending_audio_dsp_commands.clone(),
            active_scene_path: snap.active_scene_path.clone(),
            scene_generation: snap.scene_generation,
            loaded_sub_scenes: snap.loaded_sub_scenes.clone(),
            scene_catalog: self.scene_catalog.clone(),
            spritesheets: catalogs.spritesheets,
            item_databases: catalogs.item_databases,
            pending_scene_transition: snap.pending_scene_transition.clone(),
            transition_overlay: self.transition_overlay.clone(),
            rumble_queue: self.rumble_queue.clone(),
            input_rebind_overrides: self.input_rebind_overrides.clone(),
            pending_rebind_action: self.pending_rebind_action.clone(),
            input_hold_ticks: snap.input_hold_ticks.clone(),
            input_last_press_tick: snap.input_last_press_tick.clone(),
            input_triggered: snap.input_triggered.clone(),
            input_just_triggered: snap.input_just_triggered.clone(),
            manifest_gravity: candidate_session_cfg.manifest_gravity,
            storage_paths: self.storage_paths.clone(),
            script_engine: None,
            script_engine_factory: None,
            recording: false,
            recording_digest_version: self.recording_digest_version,
            replay_tick: 0,
            recorded_inputs: Vec::new(),
            recorded_commands: Vec::new(),
            recorded_checkpoints: Vec::new(),
            unrecorded_net_inputs: false,
            initial_replay_scene_path: None,
            initial_replay_content_hash: None,
            in_ui_click_command: false,
            last_transition_error: None,
            pending_live_patches: VecDeque::new(),
            subscene_owned_asset_keys: candidate_subscene_owned_asset_keys,
            subscene_instances: candidate_subscene_instances,
            resource_refcounts: candidate_resource_refcounts,
            dead_tombstones: snap.dead_tombstones.clone(),
            tombstone_retention_ticks: snap.tombstone_retention_ticks,
            cached_envelope: candidate_cached_envelope,
            envelope_dirty: false,
            effect_confirmation_mode: self.effect_confirmation_mode,
            pending_effects: self.pending_effects.clone(),
            confirmed_effect_keys: self.confirmed_effect_keys.clone(),
            confirmed_achievements: self.confirmed_achievements.clone(),
            unlocked_achievements: snap.unlocked_achievements.clone(),
            speculative_deleted_saves: snap.speculative_deleted_saves.clone(),
            next_effect_seq: snap.next_effect_seq.max(1),
            next_achievement_seq: self.next_achievement_seq,
        };
        candidate.refresh_world_transforms_inner(true);

        let mut engine_opt = self.script_engine.take();
        let mut created_fresh = false;
        if engine_opt.is_none()
            && candidate.needs_scripts()
            && let Some(ref factory) = self.script_engine_factory
        {
            match factory.create_engine(self.project_root.as_deref()) {
                Ok(eng) => {
                    engine_opt = Some(eng);
                    created_fresh = true;
                }
                Err(err) => return Err(SimError::Script(err)),
            }
        }
        if let Some(mut engine) = engine_opt {
            let mut check_scene = candidate.scene.clone();
            let existing_ids: BTreeSet<String> =
                check_scene.entities.iter().map(|e| e.id.clone()).collect();
            for (eid, ent) in &candidate.entities {
                if ent.alive && !existing_ids.contains(eid) && ent.components.contains_key("script")
                {
                    let mut doc = EntityDoc::new(eid.clone(), ent.name.clone());
                    doc.components.0 = ent.components.clone();
                    check_scene.entities.push(doc);
                }
            }
            if let Err(err) = engine.prepare_scene_modules(&candidate, &check_scene) {
                if !created_fresh {
                    self.script_engine = Some(engine);
                }
                return Err(SimError::Script(err));
            }
            if let Err(err) = engine.on_world_restored(&mut candidate) {
                if !created_fresh {
                    self.script_engine = Some(engine);
                }
                return Err(SimError::Script(err));
            }
            candidate.script_engine = Some(engine);
        }

        // Atomic commit into `self`.
        self.scene = candidate.scene;
        self.render_profile = candidate.render_profile;
        self.ui_config = candidate.ui_config;
        self.manifest_gravity = candidate.manifest_gravity;
        self.manifest_input_map = candidate.manifest_input_map;
        self.input_map = candidate.input_map;
        self.seed = candidate.seed;
        self.rng = candidate.rng;
        self.clock = candidate.clock;
        self.entities = candidate.entities;
        self.physics = candidate.physics;
        self.vfx = candidate.vfx;
        self.terrain_grids = candidate.terrain_grids;
        self.nav_grid = candidate.nav_grid;
        self.prev_nav_obstacle_pos = candidate.prev_nav_obstacle_pos;
        self.input = candidate.input;
        self.player_inputs = candidate.player_inputs;
        self.goals_reached = candidate.goals_reached;
        self.fired_triggers = candidate.fired_triggers;
        self.player_vertical_vel = candidate.player_vertical_vel;
        self.player_fell_out = candidate.player_fell_out;
        self.next_event_seq = candidate.next_event_seq;
        self.last_script_event_seq = candidate.last_script_event_seq;
        self.events = candidate.events;
        self.state_revision = candidate.state_revision;
        self.nonfinite_scrubbed = candidate.nonfinite_scrubbed;
        self.active_sensor_pairs = candidate.active_sensor_pairs;
        self.script_initialized = candidate.script_initialized;
        self.script_disabled_modules = candidate.script_disabled_modules;
        self.script_rng_draws = candidate.script_rng_draws;
        self.next_spawn_seq = candidate.next_spawn_seq;
        self.nav_agent_states = candidate.nav_agent_states;
        self.camera_orbit = candidate.camera_orbit;
        self.script_rotated_entities = candidate.script_rotated_entities;
        self.prev_kinematic_pos = candidate.prev_kinematic_pos;
        self.dialogue_state = candidate.dialogue_state;
        self.active_scene_path = candidate.active_scene_path;
        self.scene_generation = candidate.scene_generation;
        self.loaded_sub_scenes = candidate.loaded_sub_scenes;
        self.pending_scene_transition = candidate.pending_scene_transition;
        self.input_hold_ticks = candidate.input_hold_ticks;
        self.input_last_press_tick = candidate.input_last_press_tick;
        self.input_triggered = candidate.input_triggered;
        self.input_just_triggered = candidate.input_just_triggered;
        self.input_context_stack = candidate.input_context_stack;
        self.paused_ticks = candidate.paused_ticks;
        self.dead_tombstones = candidate.dead_tombstones;
        self.tombstone_retention_ticks = candidate.tombstone_retention_ticks;
        self.in_memory_saves = candidate.in_memory_saves;
        self.anim_graphs = candidate.anim_graphs;
        self.anim_clip_durations = candidate.anim_clip_durations;
        self.sequences = candidate.sequences;
        self.behavior_trees = candidate.behavior_trees;
        self.dialogues = candidate.dialogues;
        self.spritesheets = candidate.spritesheets;
        self.item_databases = candidate.item_databases;
        self.subscene_owned_asset_keys = candidate.subscene_owned_asset_keys;
        self.subscene_instances = candidate.subscene_instances;
        self.resource_refcounts = candidate.resource_refcounts;
        self.cached_envelope = candidate.cached_envelope;
        self.envelope_dirty = candidate.envelope_dirty;
        self.script_engine = candidate.script_engine;
        self.unlocked_achievements = candidate.unlocked_achievements;
        self.speculative_deleted_saves = candidate.speculative_deleted_saves;
        self.next_effect_seq = candidate.next_effect_seq;
        self.discard_speculative_effects_after(snap.clock.tick);
        self.pending_live_patches.clear();
        Ok(())
    }

    pub fn resource_refcounts(&self) -> &BTreeMap<(&'static str, String), BTreeSet<String>> {
        &self.resource_refcounts
    }

    pub fn resource_refcount(&self, kind: AssetKind, path: &str) -> usize {
        let key = (
            lifecycle::asset_kind_tag(kind),
            lifecycle::normalize_asset_path(path),
        );
        self.resource_refcounts.get(&key).map_or(0, BTreeSet::len)
    }

    pub fn pending_live_patch_count(&self) -> usize {
        self.pending_live_patches.len()
    }

    /// Validates and classifies an RFC 6902 patch against the active scene without mutating world state (`S3`).
    pub fn classify_live_patch(
        &self,
        patch_ops: &serde_json::Value,
    ) -> Result<LiveEditClassification, SimError> {
        let outcome = apply_scene_patch(&self.scene, patch_ops)?;
        let classification = lifecycle::classify_live_patch(&self.scene, &outcome.scene, patch_ops);
        if matches!(
            classification,
            LiveEditClassification::UnsupportedLiveMutation { .. }
        ) {
            return Ok(classification);
        }
        let report = zulvox_critic::validate_scene(&outcome.scene, None, None);
        if !report.ok {
            return Err(SimError::ValidationFailed(report.errors));
        }
        Ok(classification)
    }

    /// Validates and classifies an RFC 6902 live patch upfront and queues it for deterministic
    /// application at the next between-tick boundary (`step_tick` step `0.`) (`S3`).
    pub fn queue_live_patch(
        &mut self,
        patch_ops: serde_json::Value,
    ) -> Result<LivePatchOutcome, SimError> {
        let mut staged_scene = self.scene.clone();
        for pending_ops in &self.pending_live_patches {
            staged_scene = apply_scene_patch(&staged_scene, pending_ops)?.scene;
        }
        let outcome = apply_scene_patch(&staged_scene, &patch_ops)?;
        let classification =
            lifecycle::classify_live_patch(&staged_scene, &outcome.scene, &patch_ops);
        if let LiveEditClassification::UnsupportedLiveMutation { reason, .. } = &classification {
            return Err(SimError::UnsupportedLiveMutation(reason.clone()));
        }
        let report = zulvox_critic::validate_scene(&outcome.scene, None, None);
        if !report.ok {
            return Err(SimError::ValidationFailed(report.errors));
        }
        self.pending_live_patches.push_back(patch_ops);
        Ok(LivePatchOutcome {
            classification,
            inverse_patch: outcome.inverse_patch,
            validation: report,
            state_revision: self.state_revision,
            applied_between_ticks: true,
        })
    }

    /// Applies an RFC 6902 patch atomically to the live scene, preserving unaffected running gameplay
    /// state and rejecting unsupported root/structural mutations with `SimError::UnsupportedLiveMutation`.
    pub fn apply_live_patch(
        &mut self,
        patch_ops: &serde_json::Value,
    ) -> Result<(serde_json::Value, ValidationReport), SimError> {
        let detailed = self.apply_live_patch_detailed(patch_ops)?;
        Ok((detailed.inverse_patch, detailed.validation))
    }

    /// Applies an RFC 6902 patch atomically and returns the full [`LivePatchOutcome`] (`S3`).
    ///
    /// If invoked while `in_script_step == true`, the patch is validated/classified upfront and
    /// queued for deterministic between-tick execution instead of mutating mid-tick.
    pub fn apply_live_patch_detailed(
        &mut self,
        patch_ops: &serde_json::Value,
    ) -> Result<LivePatchOutcome, SimError> {
        if self.in_script_step {
            return self.queue_live_patch(patch_ops.clone());
        }
        self.apply_live_patch_detailed_inner(patch_ops, false)
    }

    fn apply_live_patch_detailed_inner(
        &mut self,
        patch_ops: &serde_json::Value,
        applied_between_ticks: bool,
    ) -> Result<LivePatchOutcome, SimError> {
        let outcome = apply_scene_patch(&self.scene, patch_ops)?;
        let classification = lifecycle::classify_live_patch(&self.scene, &outcome.scene, patch_ops);
        if let LiveEditClassification::UnsupportedLiveMutation { reason, .. } = &classification {
            return Err(SimError::UnsupportedLiveMutation(reason.clone()));
        }
        let report = zulvox_critic::validate_scene(&outcome.scene, None, None);
        if !report.ok {
            return Err(SimError::ValidationFailed(report.errors));
        }

        match &classification {
            LiveEditClassification::UnsupportedLiveMutation { reason, .. } => {
                return Err(SimError::UnsupportedLiveMutation(reason.clone()));
            }
            LiveEditClassification::PresentationOnly {
                affected_entities, ..
            } => {
                let new_by_id: BTreeMap<String, EntityDoc> = outcome
                    .scene
                    .entities
                    .iter()
                    .map(|e| (e.id.clone(), e.clone()))
                    .collect();
                for id in affected_entities {
                    if let (Some(ent), Some(new_doc)) =
                        (self.entities.get_mut(id), new_by_id.get(id))
                        && ent.alive
                    {
                        lifecycle::apply_presentation_entity_update(ent, new_doc);
                    }
                }
                self.scene = outcome.scene;
                self.envelope_dirty = true;
                lifecycle::sync_main_resource_refcounts(
                    &mut self.resource_refcounts,
                    &self.scene.assets,
                    &self.subscene_owned_asset_keys,
                );
                self.refresh_snapshot_envelope_cache();
                self.state_revision += 1;
            }
            LiveEditClassification::PatchableSimulation {
                added_entities,
                removed_entities,
                modified_entities,
                ..
            } => {
                let old_by_id: BTreeMap<String, EntityDoc> = self
                    .scene
                    .entities
                    .iter()
                    .map(|e| (e.id.clone(), e.clone()))
                    .collect();
                let new_by_id: BTreeMap<String, EntityDoc> = outcome
                    .scene
                    .entities
                    .iter()
                    .map(|e| (e.id.clone(), e.clone()))
                    .collect();

                // Prepare any added/changed script modules atomically before mutating world state.
                let mut prepared_new_engine: Option<Box<dyn ScriptEngine>> = None;
                let has_script_changes = added_entities.iter().any(|id| {
                    new_by_id
                        .get(id)
                        .is_some_and(|d| d.components.contains_key("script"))
                }) || modified_entities.iter().any(|id| {
                    let old_mod = old_by_id
                        .get(id)
                        .and_then(|o| o.components.get("script"))
                        .and_then(|c| match c {
                            Component::Script(s) => Some(s.module.as_str()),
                            _ => None,
                        });
                    let new_mod = new_by_id
                        .get(id)
                        .and_then(|d| d.components.get("script"))
                        .and_then(|c| match c {
                            Component::Script(s) => Some(s.module.as_str()),
                            _ => None,
                        });
                    new_mod.is_some()
                        && (old_mod != new_mod || !self.script_initialized.contains(id))
                });
                if has_script_changes {
                    if let Some(mut engine) = self.script_engine.take() {
                        let prep_res = engine.prepare_scene_modules(self, &outcome.scene);
                        self.script_engine = Some(engine);
                        prep_res.map_err(SimError::Script)?;
                    } else if let Some(ref factory) = self.script_engine_factory {
                        let mut engine = factory
                            .create_engine(self.project_root.as_deref())
                            .map_err(SimError::Script)?;
                        engine
                            .prepare_scene_modules(self, &outcome.scene)
                            .map_err(SimError::Script)?;
                        prepared_new_engine = Some(engine);
                    }
                }

                let old_eff_gravity = self.effective_gravity();
                let new_eff_gravity = outcome
                    .scene
                    .meta
                    .gravity
                    .or(self.manifest_gravity)
                    .unwrap_or(match outcome.scene.meta.space {
                        SceneSpace::ThreeD => [0.0, -9.81, 0.0],
                        SceneSpace::TwoD => [0.0, -18.0, 0.0],
                    });
                if old_eff_gravity != new_eff_gravity {
                    self.physics.set_gravity(new_eff_gravity);
                }
                if self.scene.meta.input != outcome.scene.meta.input {
                    self.input_map = outcome
                        .scene
                        .meta
                        .input
                        .clone()
                        .or_else(|| self.manifest_input_map.clone());
                }
                if self.scene.meta.bounds != outcome.scene.meta.bounds {
                    self.nav_grid = None;
                }

                let changed_asset_keys: Vec<String> = outcome
                    .scene
                    .assets
                    .iter()
                    .filter(|(k, decl)| self.scene.assets.get(*k) != Some(*decl))
                    .map(|(k, _)| k.clone())
                    .collect();
                let removed_asset_keys: Vec<String> = self
                    .scene
                    .assets
                    .keys()
                    .filter(|k| !outcome.scene.assets.contains_key(*k))
                    .cloned()
                    .collect();

                for id in removed_entities {
                    lifecycle::teardown_entity_resources(self, id);
                    self.script_initialized.remove(id);
                    self.entities.remove(id);
                }

                let space = outcome.scene.meta.space;
                let mut touched_ids = BTreeSet::new();
                let mut added_new_ids = Vec::new();
                for id in added_entities {
                    if let Some(new_doc) = new_by_id.get(id) {
                        self.dead_tombstones.remove(id);
                        if self.entities.contains_key(id) {
                            self.reconcile_modified_entity(None, new_doc, space);
                        } else {
                            let st = lifecycle::construct_entity_pass1(self, new_doc, space);
                            self.entities.insert(id.clone(), st);
                            added_new_ids.push(id.clone());
                        }
                        touched_ids.insert(id.clone());
                    }
                }
                for id in modified_entities {
                    if let (Some(old_doc), Some(new_doc)) = (old_by_id.get(id), new_by_id.get(id)) {
                        self.reconcile_modified_entity(Some(old_doc), new_doc, space);
                        touched_ids.insert(id.clone());
                    }
                }

                // Also re-link any joint whose target_entity was rebuilt in Pass 1.
                let dependent_joint_ids: Vec<String> = self
                    .entities
                    .iter()
                    .filter_map(|(id, ent)| {
                        if !ent.alive {
                            return None;
                        }
                        if let Some(Component::Joint(j)) = ent.components.get("joint")
                            && touched_ids.contains(&j.target_entity)
                        {
                            return Some(id.clone());
                        }
                        None
                    })
                    .collect();
                for jid in dependent_joint_ids {
                    touched_ids.insert(jid);
                }

                self.scene = outcome.scene;
                self.envelope_dirty = true;
                lifecycle::remove_owned_asset_keys(self, &removed_asset_keys);
                lifecycle::sync_main_resource_refcounts(
                    &mut self.resource_refcounts,
                    &self.scene.assets,
                    &self.subscene_owned_asset_keys,
                );
                if let Some(root) = self.project_root.clone()
                    && !changed_asset_keys.is_empty()
                {
                    lifecycle::load_asset_keys_from_root(self, &root, &changed_asset_keys);
                }

                let pass2_ids: Vec<String> = touched_ids.into_iter().collect();
                lifecycle::resolve_entity_links_pass2(self, &pass2_ids, false, false);
                for id in &added_new_ids {
                    if let Some(ent) = self.entities.get_mut(id) {
                        ent.prev_world_transform = ent.world_transform;
                    }
                }

                let needs_script_init = pass2_ids.iter().any(|id| {
                    self.entities.get(id).is_some_and(|e| {
                        e.alive
                            && e.components.contains_key("script")
                            && !self.script_initialized.contains(id)
                    })
                });
                if let Some(mut engine) = prepared_new_engine {
                    if needs_script_init {
                        self.in_script_step = true;
                        let init_res = engine.init_world(self);
                        self.in_script_step = false;
                        self.script_engine = Some(engine);
                        init_res.map_err(SimError::Script)?;
                    } else {
                        self.script_engine = Some(engine);
                    }
                } else if needs_script_init && let Some(mut engine) = self.script_engine.take() {
                    self.in_script_step = true;
                    let init_res = engine.init_world(self);
                    self.in_script_step = false;
                    self.script_engine = Some(engine);
                    init_res.map_err(SimError::Script)?;
                }

                self.state_revision += 1;
                self.refresh_snapshot_envelope_cache();
            }
        }

        if self.recording {
            self.recorded_commands
                .push(ReplayCommandEvent::LivePatchRevision {
                    tick: self.replay_tick,
                    state_revision: self.state_revision,
                    patch_ops: patch_ops.clone(),
                    classification: Some(classification.clone()),
                });
            self.update_checkpoint_at_current_replay_tick();
        }

        Ok(LivePatchOutcome {
            classification,
            inverse_patch: outcome.inverse_patch,
            validation: report,
            state_revision: self.state_revision,
            applied_between_ticks,
        })
    }

    fn reconcile_modified_entity(
        &mut self,
        old_doc: Option<&EntityDoc>,
        new_doc: &EntityDoc,
        space: SceneSpace,
    ) {
        let Some(alive) = self.entities.get(&new_doc.id).map(|e| e.alive) else {
            return;
        };
        if !alive {
            return;
        }

        let transform_changed = old_doc.is_none_or(|o| o.transform != new_doc.transform);
        let comp_changed =
            |k: &str| old_doc.is_none_or(|o| o.components.get(k) != new_doc.components.get(k));
        let physics_changed = comp_changed("rigidbody")
            || comp_changed("collider")
            || comp_changed("controller")
            || comp_changed("terrain");
        let nav_changed = old_doc.is_none_or(|o| {
            lifecycle::entity_affects_nav(&o.components.0)
                || lifecycle::entity_affects_nav(&new_doc.components.0)
        }) && (transform_changed
            || comp_changed("collider")
            || comp_changed("terrain")
            || comp_changed("navObstacle")
            || comp_changed("navLink")
            || comp_changed("navCostZone"));

        let clean_transform_opt = if transform_changed {
            let (clean_pos, c1) = scrub_vec3(new_doc.transform.position);
            let (clean_rot, c2) = scrub_quat(new_doc.transform.rotation);
            let (clean_scale, c3) = scrub_vec3(new_doc.transform.scale);
            self.nonfinite_scrubbed += c1 + c2 + c3;
            Some(TransformDoc {
                position: clean_pos,
                rotation: clean_rot,
                scale: clean_scale,
            })
        } else {
            None
        };

        let prev_script_module: Option<String> = self
            .entities
            .get(&new_doc.id)
            .and_then(|e| e.components.get("script"))
            .and_then(|c| match c {
                Component::Script(s) => Some(s.module.clone()),
                _ => None,
            });
        let next_script_module: Option<&str> =
            new_doc.components.get("script").and_then(|c| match c {
                Component::Script(s) => Some(s.module.as_str()),
                _ => None,
            });
        let script_reset =
            next_script_module.is_none() || prev_script_module.as_deref() != next_script_module;
        if script_reset {
            self.script_initialized.remove(&new_doc.id);
        }

        let spritesheets_ref = &self.spritesheets;
        let (live_transform, live_vel, live_col_enabled) = {
            let ent = self
                .entities
                .get_mut(&new_doc.id)
                .expect("checked entity exists");
            ent.name = new_doc.name.clone();
            ent.tags = new_doc.tags.clone();
            ent.parent = new_doc.parent.clone();
            ent.persistent = new_doc.persistent;
            if let Some(ct) = clean_transform_opt {
                ent.prev_transform = ent.transform;
                ent.transform = ct;
            }
            ent.components = new_doc.components.0.clone();
            if script_reset {
                ent.script_state.clear();
            }

            if !new_doc.components.contains_key("stats") {
                ent.stats_state = None;
            } else if comp_changed("stats") {
                ent.stats_state = init_v32_states(&new_doc.components.0).0;
            }
            if !new_doc.components.contains_key("hurtbox")
                && !new_doc.components.contains_key("hitbox")
            {
                ent.combat_state = None;
            } else if ent.combat_state.is_none() {
                ent.combat_state = Some(crate::combat::CombatRuntimeState::default());
            }
            if !new_doc.components.contains_key("inventory") {
                ent.inventory_state = None;
            } else if comp_changed("inventory") {
                ent.inventory_state = init_v32_states(&new_doc.components.0).2;
            }
            if !new_doc.components.contains_key("vehicle") {
                ent.vehicle_state = None;
            } else if comp_changed("vehicle") {
                ent.vehicle_state = init_v32_states(&new_doc.components.0).3;
            }
            if !new_doc.components.contains_key("destructible") {
                ent.destructible_state = None;
            } else if comp_changed("destructible") {
                ent.destructible_state = init_v32_states(&new_doc.components.0).4;
            }
            if !new_doc.components.contains_key("joint") {
                ent.joint_enabled = None;
                ent.joint_motor_target = None;
            }
            if !new_doc.components.contains_key("sequencer") {
                ent.sequence_state = None;
            } else if comp_changed("sequencer") {
                ent.sequence_state = new_doc.components.get("sequencer").and_then(|c| match c {
                    Component::Sequencer(sq) => Some(crate::sequence::SequenceRuntimeState::new(
                        sq.sequence.clone(),
                        sq.start_time_s,
                        sq.playing,
                        sq.looped,
                        sq.speed,
                    )),
                    _ => None,
                });
            }
            if !new_doc.components.contains_key("behavior") {
                ent.behavior_state = None;
            } else if comp_changed("behavior") {
                ent.behavior_state = new_doc.components.get("behavior").and_then(|c| match c {
                    Component::Behavior(bh) => Some(crate::behavior::BehaviorRuntimeState::new(
                        bh.tree.clone(),
                        bh.enabled,
                        bh.tick_interval_ticks,
                        &bh.blackboard_overrides,
                    )),
                    _ => None,
                });
            }
            if !new_doc.components.contains_key("animator") {
                ent.anim_clip = None;
                ent.anim_playing = false;
            } else if comp_changed("animator")
                && let Some(Component::Animator(a)) = new_doc.components.get("animator")
            {
                ent.anim_clip = Some(a.clip.clone());
                ent.anim_playing = a.playing;
            }
            if !new_doc.components.contains_key("spriteAnimator") {
                ent.sprite_anim_state = None;
            } else if comp_changed("spriteAnimator") {
                ent.sprite_anim_state =
                    new_doc
                        .components
                        .get("spriteAnimator")
                        .and_then(|c| match c {
                            Component::SpriteAnimator(sa) => {
                                Some(crate::spritesheet::init_sprite_anim_state(
                                    sa,
                                    spritesheets_ref.get(&sa.sheet),
                                ))
                            }
                            _ => None,
                        });
            }

            (ent.transform, ent.linear_velocity, ent.collider_enabled)
        };

        if !new_doc.components.contains_key("joint") {
            let _ = self.physics.remove_joint(&new_doc.id);
        }
        if !new_doc.components.contains_key("vfx") {
            self.vfx.remove_emitter(&new_doc.id);
        } else if comp_changed("vfx")
            && let Some(Component::Vfx(vc)) = new_doc.components.get("vfx")
        {
            self.vfx
                .register_emitter(&new_doc.id, live_transform.position, vc);
        }
        if !new_doc.components.contains_key("trail") {
            self.vfx.remove_trail(&new_doc.id);
        } else if comp_changed("trail")
            && let Some(Component::Trail(tc)) = new_doc.components.get("trail")
        {
            self.vfx
                .register_trail(&new_doc.id, live_transform.position, tc);
        }
        if !new_doc.components.contains_key("camera") {
            self.camera_orbit.remove(&new_doc.id);
        } else if comp_changed("camera")
            && let Some(Component::Camera(cam)) = new_doc.components.get("camera")
            && (cam.orbit_yaw_deg.is_some() || cam.orbit_pitch_deg.is_some())
        {
            let (min_p, max_p) = camera_pitch_limits(cam);
            let default_p = if cam.kind == CameraKind::FirstPerson {
                0.0
            } else {
                22.0
            };
            let yaw = canonical_zero_f32(cam.orbit_yaw_deg.unwrap_or(0.0).to_radians());
            let pitch = canonical_zero_f32(
                cam.orbit_pitch_deg
                    .unwrap_or(default_p)
                    .to_radians()
                    .clamp(min_p, max_p),
            );
            self.camera_orbit.insert(new_doc.id.clone(), [yaw, pitch]);
        }

        if physics_changed {
            lifecycle::upsert_entity_physics_and_subsystems(
                self,
                &new_doc.id,
                &live_transform,
                &new_doc.components.0,
                space,
                false,
            );
            if !transform_changed && live_vel != [0.0, 0.0, 0.0] {
                let _ = self.physics.set_linear_velocity(&new_doc.id, live_vel);
            }
            if !live_col_enabled {
                let _ = self.physics.set_collider_enabled(&new_doc.id, false);
            }
        } else if transform_changed && new_doc.parent.is_none() {
            self.physics.set_pose(
                &new_doc.id,
                live_transform.position,
                live_transform.rotation,
            );
        }

        if nav_changed {
            self.nav_grid = None;
        }
    }

    fn active_camera_for_player(&self, player_index: u8) -> Option<(String, CameraComponent)> {
        let by_player = self
            .entities
            .values()
            .find_map(|e| match e.components.get("camera") {
                Some(Component::Camera(c)) if e.alive && c.player_index == Some(player_index) => {
                    Some((e.id.clone(), c.clone()))
                }
                _ => None,
            });
        if by_player.is_some() || player_index != 0 {
            return by_player;
        }
        self.entities
            .values()
            .find_map(|e| match e.components.get("camera") {
                Some(Component::Camera(c)) if e.alive && c.primary => {
                    Some((e.id.clone(), c.clone()))
                }
                _ => None,
            })
            .or_else(|| {
                self.entities
                    .values()
                    .find_map(|e| match e.components.get("camera") {
                        Some(Component::Camera(c)) if e.alive => Some((e.id.clone(), c.clone())),
                        _ => None,
                    })
            })
    }

    fn initial_camera_orbit_for(&self, cam_id: &str, cam: &CameraComponent) -> [f32; 2] {
        let (min_p, max_p) = camera_pitch_limits(cam);
        if cam.orbit_yaw_deg.is_some() || cam.orbit_pitch_deg.is_some() {
            let default_p = if cam.kind == CameraKind::FirstPerson {
                0.0
            } else {
                22.0
            };
            let yaw = wrap_angle_rad(cam.orbit_yaw_deg.unwrap_or(0.0).to_radians());
            let pitch = cam
                .orbit_pitch_deg
                .unwrap_or(default_p)
                .to_radians()
                .clamp(min_p, max_p);
            return [yaw, pitch];
        }
        if cam.kind == CameraKind::FirstPerson {
            let (yaw, pitch) = self
                .entities
                .get(cam_id)
                .map(|e| quat_to_yxz(e.world_transform.rotation))
                .unwrap_or((0.0, 0.0));
            return [wrap_angle_rad(yaw), pitch.clamp(min_p, max_p)];
        }
        if let Some(cam_ent) = self.entities.get(cam_id) {
            let cr = hier_quat_norm(cam_ent.transform.rotation);
            if (1.0 - cr[3].abs()) > 1e-4 {
                let (yaw, neg_pitch) = quat_to_yxz(cr);
                return [wrap_angle_rad(yaw), (-neg_pitch).clamp(min_p, max_p)];
            }
        }
        let init_yaw = if cam.kind == CameraKind::ThirdPerson {
            cam.target
                .as_deref()
                .and_then(|tid| self.entities.get(tid))
                .filter(|e| e.alive)
                .map(|e| yaw_from_quat(e.world_transform.rotation))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let init_pitch = 22.0_f32.to_radians().clamp(min_p, max_p);
        [wrap_angle_rad(init_yaw), init_pitch]
    }

    fn camera_yaw_for(&self, cam_id: &str, cam: &CameraComponent) -> f32 {
        if let Some([yaw, _]) = self.camera_orbit.get(cam_id) {
            return *yaw;
        }
        if let Some(cam_ent) = self.entities.get(cam_id) {
            let cr = hier_quat_norm(cam_ent.world_transform.rotation);
            if cam.kind == CameraKind::FirstPerson || (1.0 - cr[3].abs()) > 1e-4 {
                return yaw_from_quat(cr);
            }
        }
        if cam.kind == CameraKind::ThirdPerson
            && let Some(tid) = cam.target.as_deref()
            && let Some(t_ent) = self.entities.get(tid)
            && t_ent.alive
        {
            return yaw_from_quat(t_ent.world_transform.rotation);
        }
        0.0
    }

    fn step_cameras(&mut self, dt: f32) {
        let has_primary_or_indexed = self.entities.values().any(|e| {
            e.alive
                && matches!(
                    e.components.get("camera"),
                    Some(Component::Camera(c)) if c.primary || c.player_index.is_some()
                )
        });
        let cams: Vec<(String, CameraComponent)> = if has_primary_or_indexed {
            self.entities
                .values()
                .filter_map(|e| match e.components.get("camera") {
                    Some(Component::Camera(c))
                        if e.alive
                            && (c.primary || c.player_index.is_some())
                            && matches!(
                                c.kind,
                                CameraKind::FirstPerson
                                    | CameraKind::ThirdPerson
                                    | CameraKind::Orbit
                                    | CameraKind::Follow
                            ) =>
                    {
                        Some((e.id.clone(), c.clone()))
                    }
                    _ => None,
                })
                .collect()
        } else {
            self.entities
                .values()
                .find_map(|e| match e.components.get("camera") {
                    Some(Component::Camera(c)) if e.alive => Some((e.id.clone(), c.clone())),
                    _ => None,
                })
                .into_iter()
                .filter(|(_, c)| {
                    matches!(
                        c.kind,
                        CameraKind::FirstPerson
                            | CameraKind::ThirdPerson
                            | CameraKind::Orbit
                            | CameraKind::Follow
                    )
                })
                .collect()
        };

        let mut any_transform_changed = false;
        for (cam_id, cam) in cams {
            let pidx = cam.player_index.unwrap_or(0);
            let allow_look = self.is_action_allowed_in_context("look");
            let pin = self.player_input(pidx);
            let delta_px = if allow_look {
                pin.look_delta
            } else {
                [0.0, 0.0]
            };
            let look_axis = if allow_look {
                pin.axis("look")
            } else {
                [0.0, 0.0]
            };
            let sens = cam.mouse_sensitivity.unwrap_or(0.15).max(0.0);
            let yaw_delta_deg = if delta_px[0].abs() > 1e-6 {
                -delta_px[0] * sens
            } else {
                -look_axis[0] * 140.0 * dt
            };
            let pitch_input_deg = if delta_px[1].abs() > 1e-6 {
                delta_px[1] * sens
            } else {
                look_axis[1] * 140.0 * dt
            };
            let has_look = yaw_delta_deg.abs() > 1e-6 || pitch_input_deg.abs() > 1e-6;
            if !has_look {
                continue;
            }

            let [mut yaw, mut pitch] = self
                .camera_orbit
                .get(&cam_id)
                .copied()
                .unwrap_or_else(|| self.initial_camera_orbit_for(&cam_id, &cam));
            let (min_p, max_p) = camera_pitch_limits(&cam);
            yaw = wrap_angle_rad(yaw + yaw_delta_deg.to_radians());
            pitch = match cam.kind {
                CameraKind::FirstPerson => {
                    (pitch - pitch_input_deg.to_radians()).clamp(min_p, max_p)
                }
                CameraKind::ThirdPerson | CameraKind::Orbit | CameraKind::Follow => {
                    (pitch + pitch_input_deg.to_radians()).clamp(min_p, max_p)
                }
                _ => pitch,
            };
            let clean_yaw = canonical_zero_f32(yaw);
            let clean_pitch = canonical_zero_f32(pitch);
            self.camera_orbit
                .insert(cam_id.clone(), [clean_yaw, clean_pitch]);

            if cam.kind == CameraKind::FirstPerson {
                let cam_rot = scrub_quat(quat_from_yxz(clean_yaw, clean_pitch)).0;
                if let Some(cam_ent) = self.entities.get_mut(&cam_id) {
                    cam_ent.transform.rotation = cam_rot;
                    any_transform_changed = true;
                }
                if let Some(ref tid) = cam.target
                    && !self.script_rotated_entities.contains(tid)
                {
                    let update_target = self.entities.get(tid).is_some_and(|t| {
                        t.alive
                            && t.parent.is_none()
                            && matches!(
                                t.components.get("controller"),
                                Some(Component::Controller(c)) if c.kind == ControllerKind::Character3d
                            )
                    });
                    if update_target {
                        let target_rot = scrub_quat(quat_from_yxz(clean_yaw, 0.0)).0;
                        if let Some(t_ent) = self.entities.get_mut(tid) {
                            t_ent.transform.rotation = target_rot;
                        }
                        self.physics.set_body_rotation(tid, target_rot);
                        any_transform_changed = true;
                    }
                }
            }
        }

        if any_transform_changed {
            self.refresh_world_transforms();
        }
    }

    fn sync_first_person_camera_positions(&mut self) {
        let updates: Vec<(String, [f32; 3])> = self
            .entities
            .values()
            .filter_map(|e| {
                if !e.alive || e.parent.is_some() {
                    return None;
                }
                let Some(Component::Camera(cam)) = e.components.get("camera") else {
                    return None;
                };
                if cam.kind != CameraKind::FirstPerson {
                    return None;
                }
                let tid = cam.target.as_deref()?;
                let target_ent = self.entities.get(tid).filter(|t| t.alive)?;
                let off = cam.target_offset.unwrap_or([0.0, 0.0, 0.0]);
                let tp = target_ent.world_transform.position;
                Some((
                    e.id.clone(),
                    [tp[0] + off[0], tp[1] + off[1], tp[2] + off[2]],
                ))
            })
            .collect();
        if updates.is_empty() {
            return;
        }
        for (cam_id, pos) in updates {
            let (clean_pos, scrubbed) = scrub_vec3(pos);
            self.nonfinite_scrubbed += scrubbed;
            if let Some(ent) = self.entities.get_mut(&cam_id) {
                ent.transform.position = clean_pos;
            }
        }
        self.refresh_world_transforms();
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

fn fmt_window_mode(m: WindowMode) -> &'static str {
    match m {
        WindowMode::Windowed => "windowed",
        WindowMode::WindowedFullscreen => "windowed_fullscreen",
        WindowMode::Fullscreen => "fullscreen",
    }
}

fn parse_strict_res_pair(raw: &str) -> Option<(u32, u32)> {
    let (w_str, h_str) = raw.split_once('x')?;
    if w_str.is_empty()
        || h_str.is_empty()
        || !w_str.bytes().all(|b| b.is_ascii_digit())
        || !h_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let w = w_str.parse::<u32>().ok()?;
    let h = h_str.parse::<u32>().ok()?;
    if (64..=7680).contains(&w) && (64..=4320).contains(&h) {
        Some((w, h))
    } else {
        None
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

fn hier_quat_norm(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = len_sq.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn hier_quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    hier_quat_norm([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ])
}

fn hier_quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let m = quat_to_mat3(q);
    rotate_vec3(m, v)
}

fn resolve_world_transform_in_map(
    entities: &BTreeMap<String, EntityState>,
    id: &str,
    use_prev: bool,
) -> TransformDoc {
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
    let mut pos = [0.0_f32; 3];
    let mut rot = [0.0_f32, 0.0, 0.0, 1.0];
    let mut scale = [1.0_f32; 3];
    for eid in chain.into_iter().rev() {
        let Some(ent) = entities.get(eid) else {
            break;
        };
        let local = if use_prev {
            ent.prev_transform
        } else {
            ent.transform
        };
        let scaled = [
            local.position[0] * scale[0],
            local.position[1] * scale[1],
            local.position[2] * scale[2],
        ];
        let rotated = hier_quat_rotate(rot, scaled);
        pos = [
            pos[0] + rotated[0],
            pos[1] + rotated[1],
            pos[2] + rotated[2],
        ];
        rot = hier_quat_mul(rot, hier_quat_norm(local.rotation));
        scale = [
            scale[0] * local.scale[0],
            scale[1] * local.scale[1],
            scale[2] * local.scale[2],
        ];
    }
    TransformDoc {
        position: pos,
        rotation: rot,
        scale,
    }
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
    const AGENT_HEIGHT_M: f32 = 1.75;

    let space = scene.meta.space;
    let mut obstacles = Vec::new();
    let mut surfaces = Vec::new();
    let mut nav_links = Vec::new();
    let mut cost_zones = Vec::new();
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
        expand_bounds(ent.world_transform.position);
        let sx = ent.world_transform.scale[0].abs().max(0.001);
        let sy = ent.world_transform.scale[1].abs().max(0.001);
        let sz = ent.world_transform.scale[2].abs().max(0.001);

        if let Some(grid) = terrain_grids.get(&ent.id) {
            let hx = grid.size[0] * sx * 0.5;
            let hz = grid.size[1] * sz * 0.5;
            let tx0 = ent.world_transform.position[0] - hx;
            let tx1 = ent.world_transform.position[0] + hx;
            let tz0 = ent.world_transform.position[2] - hz;
            let tz1 = ent.world_transform.position[2] + hz;
            expand_bounds([tx0, ent.world_transform.position[1], tz0]);
            expand_bounds([tx1, ent.world_transform.position[1], tz1]);
        }

        if let Some(Component::NavObstacle(no)) = ent.components.get("navObstacle")
            && no.enabled
            && no.carve
        {
            let p = ent.world_transform.position;
            let (hx, hy, hz) = match no.shape {
                zulvox_contract::NavObstacleShape::Box => (
                    no.extents[0].abs() * sx,
                    no.extents[1].abs() * sy,
                    no.extents[2].abs() * sz,
                ),
                zulvox_contract::NavObstacleShape::Cylinder => {
                    let r = no.radius.abs() * sx.max(sz);
                    (r, no.height.abs() * sy * 0.5, r)
                }
            };
            let min = [p[0] - hx, p[1] - hy, p[2] - hz];
            let max = [p[0] + hx, p[1] + hy, p[2] + hz];
            expand_bounds(min);
            expand_bounds(max);
            obstacles.push(NavObstacle::new(min, max));
        }
        if let Some(Component::NavLink(nl)) = ent.components.get("navLink")
            && nl.enabled
        {
            expand_bounds(nl.start);
            expand_bounds(nl.end);
            nav_links.push(zulvox_nav::NavOffMeshLink {
                start: nl.start,
                end: nl.end,
                cost: nl.cost.max(0.05),
                bidirectional: nl.bidirectional,
            });
        }
        if let Some(Component::NavCostZone(nc)) = ent.components.get("navCostZone")
            && nc.enabled
        {
            let p = ent.world_transform.position;
            let hx = nc.extents[0].abs() * sx;
            let hy = nc.extents[1].abs() * sy;
            let hz = nc.extents[2].abs() * sz;
            let r = nc.radius.abs() * sx.max(sy).max(sz);
            cost_zones.push(zulvox_nav::NavCostZone {
                min: [p[0] - hx, p[1] - hy, p[2] - hz],
                max: [p[0] + hx, p[1] + hy, p[2] + hz],
                is_sphere: nc.shape == zulvox_contract::NavCostZoneShape::Sphere,
                center: p,
                radius: r,
                cost_multiplier: nc.cost_multiplier.max(0.05),
            });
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

        let rot_m = quat_to_mat3(ent.world_transform.rotation);
        let offset = rotate_vec3(rot_m, col.center);
        let center = [
            ent.world_transform.position[0] + offset[0],
            ent.world_transform.position[1] + offset[1],
            ent.world_transform.position[2] + offset[2],
        ];
        let ext = rotated_half_extents(rot_m, local_half);
        let min = [center[0] - ext[0], center[1] - ext[1], center[2] - ext[2]];
        let max = [center[0] + ext[0], center[1] + ext[1], center[2] + ext[2]];
        expand_bounds(min);
        expand_bounds(max);

        let is_walkable_surface =
            space == SceneSpace::ThreeD && max[0] - min[0] >= 0.25 && max[2] - min[2] >= 0.25;
        if is_walkable_surface {
            surfaces.push(NavSurface::new(min, max));
            let obs_max_y = max[1] - 0.05;
            if obs_max_y > min[1] {
                obstacles.push(NavObstacle::new(min, [max[0], obs_max_y, max[2]]));
            }
        } else {
            obstacles.push(NavObstacle::new(min, max));
        }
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
            Some((
                ent.world_transform.position,
                ent.world_transform.scale,
                grid,
            ))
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

    if space == SceneSpace::TwoD {
        let mut grid = NavGrid::build(
            space,
            &bounds,
            cell_size,
            agent_radius,
            &obstacles,
            None,
            MAX_SLOPE_DEG,
        );
        grid.apply_cost_zones(&cost_zones);
        grid.set_links(nav_links);
        return grid;
    }

    let mut grid = NavGrid::build_3d_layered(
        &bounds,
        cell_size,
        agent_radius,
        AGENT_HEIGHT_M,
        &surfaces,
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
                if slope <= MAX_SLOPE_DEG && h.is_finite() {
                    let y = canonical_zero_f32(h);
                    let blocked = obstacles.iter().any(|obs| {
                        let ox0 = obs.min[0].min(obs.max[0]) - agent_radius;
                        let ox1 = obs.min[0].max(obs.max[0]) + agent_radius;
                        let oz0 = obs.min[2].min(obs.max[2]) - agent_radius;
                        let oz1 = obs.min[2].max(obs.max[2]) + agent_radius;
                        let oy0 = obs.min[1].min(obs.max[1]);
                        let oy1 = obs.min[1].max(obs.max[1]);
                        x >= ox0
                            && x <= ox1
                            && z >= oz0
                            && z <= oz1
                            && oy1 > y + 0.45
                            && oy0 < y + AGENT_HEIGHT_M
                    });
                    if !blocked {
                        let idx = grid.index(col, row);
                        let cell_spans = &mut grid.layers[idx];
                        if !cell_spans.iter().any(|s| (s.y - y).abs() <= 0.20) {
                            cell_spans.push(NavSpan {
                                y,
                                clearance_top: canonical_zero_f32(y + 100.0),
                            });
                            cell_spans.sort_by(|a, b| a.y.total_cmp(&b.y));
                        }
                    }
                }
            }
        }
        grid.sync_summary_from_layers();
    }

    grid.apply_cost_zones(&cost_zones);
    grid.set_links(nav_links);
    grid
}

pub(crate) fn camera_pitch_limits(cam: &CameraComponent) -> (f32, f32) {
    let (def_min, def_max) = match cam.kind {
        CameraKind::FirstPerson => (-80.0_f32, 80.0_f32),
        _ => (-55.0_f32, 75.0_f32),
    };
    let a = cam.min_pitch_deg.unwrap_or(def_min).to_radians();
    let b = cam.max_pitch_deg.unwrap_or(def_max).to_radians();
    if a <= b { (a, b) } else { (b, a) }
}

fn wrap_angle_rad(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

pub(crate) fn quat_from_yxz(yaw: f32, pitch: f32) -> [f32; 4] {
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sx, cx) = (pitch * 0.5).sin_cos();
    hier_quat_norm([cy * sx, sy * cx, -sy * sx, cy * cx])
}

fn quat_to_yxz(q: [f32; 4]) -> (f32, f32) {
    let fwd = hier_quat_rotate(q, [0.0, 0.0, -1.0]);
    let pitch = fwd[1].clamp(-1.0, 1.0).asin();
    let len_xz = fwd[0].hypot(fwd[2]);
    let yaw = if len_xz > 1e-4 {
        (-fwd[0]).atan2(-fwd[2])
    } else {
        0.0
    };
    (yaw, pitch)
}

fn yaw_from_quat(q: [f32; 4]) -> f32 {
    quat_to_yxz(q).0
}

fn parse_audio_bus_str(s: &str) -> Option<AudioBus> {
    match s.to_ascii_lowercase().as_str() {
        "master" => Some(AudioBus::Master),
        "music" => Some(AudioBus::Music),
        "sfx" => Some(AudioBus::Sfx),
        "ambient" => Some(AudioBus::Ambient),
        "ui" => Some(AudioBus::Ui),
        _ => None,
    }
}

fn find_ui_node<'a>(
    node: &'a zulvox_contract::UiNode,
    id: &str,
) -> Option<&'a zulvox_contract::UiNode> {
    if node.id == id {
        return Some(node);
    }
    for child in &node.children {
        if let Some(found) = find_ui_node(child, id) {
            return Some(found);
        }
    }
    None
}

fn merge_ui_style(dst: &mut zulvox_contract::UiStyle, patch: &zulvox_contract::UiStyle) {
    if let Some(ref v) = patch.display {
        dst.display = Some(v.clone());
    }
    if let Some(ref v) = patch.direction {
        dst.direction = Some(v.clone());
    }
    if let Some(ref v) = patch.align_items {
        dst.align_items = Some(v.clone());
    }
    if let Some(ref v) = patch.justify_content {
        dst.justify_content = Some(v.clone());
    }
    if let Some(ref v) = patch.position {
        dst.position = Some(v.clone());
    }
    if let Some(v) = patch.top
        && v.is_finite()
    {
        dst.top = Some(v);
    }
    if let Some(v) = patch.right
        && v.is_finite()
    {
        dst.right = Some(v);
    }
    if let Some(v) = patch.bottom
        && v.is_finite()
    {
        dst.bottom = Some(v);
    }
    if let Some(v) = patch.left
        && v.is_finite()
    {
        dst.left = Some(v);
    }
    if let Some(v) = patch.width
        && v.is_finite()
    {
        dst.width = Some(v);
    }
    if let Some(v) = patch.height
        && v.is_finite()
    {
        dst.height = Some(v);
    }
    if let Some(v) = patch.min_width
        && v.is_finite()
    {
        dst.min_width = Some(v);
    }
    if let Some(v) = patch.min_height
        && v.is_finite()
    {
        dst.min_height = Some(v);
    }
    if let Some(v) = patch.width_pct
        && v.is_finite()
    {
        dst.width_pct = Some(v);
    }
    if let Some(v) = patch.height_pct
        && v.is_finite()
    {
        dst.height_pct = Some(v);
    }
    if let Some(v) = patch.flex_grow
        && v.is_finite()
    {
        dst.flex_grow = Some(v);
    }
    if let Some(v) = patch.padding
        && v.iter().all(|x| x.is_finite())
    {
        dst.padding = Some(v);
    }
    if let Some(v) = patch.gap
        && v.is_finite()
    {
        dst.gap = Some(v);
    }
    if let Some(ref v) = patch.background {
        dst.background = Some(v.clone());
    }
    if let Some(ref v) = patch.border_color {
        dst.border_color = Some(v.clone());
    }
    if let Some(ref v) = patch.color {
        dst.color = Some(v.clone());
    }
    if let Some(v) = patch.border_width
        && v.is_finite()
    {
        dst.border_width = Some(v);
    }
    if let Some(v) = patch.border_radius
        && v.is_finite()
    {
        dst.border_radius = Some(v);
    }
    if let Some(v) = patch.font_size
        && v.is_finite()
    {
        dst.font_size = Some(v);
    }
    if let Some(v) = patch.opacity
        && v.is_finite()
    {
        dst.opacity = Some(v);
    }
    if let Some(ref v) = patch.overflow_y {
        dst.overflow_y = Some(v.clone());
    }
    if !patch.transitions.is_empty() {
        dst.transitions = patch.transitions.clone();
    }
    if let Some(v) = patch.offset_x
        && v.is_finite()
    {
        dst.offset_x = Some(v);
    }
    if let Some(v) = patch.offset_y
        && v.is_finite()
    {
        dst.offset_y = Some(v);
    }
    if let Some(v) = patch.slice
        && v.iter().all(|x| x.is_finite())
    {
        dst.slice = Some(v);
    }
    if let Some(ref v) = patch.font_asset {
        dst.font_asset = Some(v.clone());
    }
    if let Some(v) = patch.font_anti_alias {
        dst.font_anti_alias = Some(v);
    }
    if let Some(v) = patch.image_rendering {
        dst.image_rendering = Some(v);
    }
    if let Some(v) = patch.slice_insets_content {
        dst.slice_insets_content = Some(v);
    }
}

fn is_valid_hex_color(s: &str) -> bool {
    let Some(hex) = s.strip_prefix('#') else {
        return false;
    };
    matches!(hex.len(), 3 | 4 | 6 | 8) && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_hierarchy_composes_transforms_and_guards_cycles() {
        let raw = serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "Hier", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "parent",
                    "name": "Parent",
                    "transform": {
                        "position": [10.0, 2.0, 0.0],
                        "rotation": [0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2],
                        "scale": [2.0, 1.0, 2.0]
                    },
                    "components": {}
                },
                {
                    "id": "child",
                    "name": "Child",
                    "parent": "parent",
                    "transform": {
                        "position": [0.0, 0.0, 1.0],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                        "scale": [1.0, 3.0, 1.0]
                    },
                    "components": {}
                }
            ]
        });
        let scene = zulvox_contract::parse_scene_json(&raw.to_string()).unwrap();
        let mut world = World::from_scene(scene, None, 1);
        let cw = world.entities["child"].world_transform;
        // Parent rotates +90deg Y so local +Z (0,0,2 scaled) maps to +X (2,0,0).
        assert!(
            (cw.position[0] - 12.0).abs() < 1e-3,
            "got {:?}",
            cw.position
        );
        assert!((cw.position[1] - 2.0).abs() < 1e-3, "got {:?}", cw.position);
        assert!(cw.position[2].abs() < 1e-3, "got {:?}", cw.position);
        assert!((cw.scale[1] - 3.0).abs() < 1e-3, "got {:?}", cw.scale);

        // Moving parent updates child world transform.
        world
            .set_entity_position("parent", [20.0, 2.0, 0.0])
            .unwrap();
        assert!((world.entities["child"].world_transform.position[0] - 22.0).abs() < 1e-3);

        // Cycle must terminate cleanly without hanging.
        world.entities.get_mut("parent").unwrap().parent = Some("child".to_string());
        world.refresh_world_transforms();
    }

    #[test]
    fn animator_run_selection_crossfade_and_save_slots() {
        let raw = serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "AnimSave", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "hero",
                    "name": "Hero",
                    "components": {
                        "controller": { "kind": "character3d", "speed": 6.0, "jump": 6.0 },
                        "animator": { "clip": "idle", "playing": true, "autoLocomotion": true, "blendS": 0.2 },
                        "collider": { "shape": "capsule", "radius": 0.4, "height": 1.8 }
                    }
                }
            ]
        });
        let scene = zulvox_contract::parse_scene_json(&raw.to_string()).unwrap();
        let mut world = World::from_scene(scene, None, 42);
        world.entities.get_mut("hero").unwrap().grounded = true;
        world.entities.get_mut("hero").unwrap().linear_velocity = [5.0, 0.0, 0.0];
        world.input.axes.insert("move".to_string(), [1.0, 0.0]);
        world.step_tick();
        let h = &world.entities["hero"];
        assert_eq!(h.anim_clip.as_deref(), Some("run"));
        assert_eq!(h.anim_prev_clip.as_deref(), Some("idle"));
        assert!((h.anim_blend_duration - 0.2).abs() < 1e-4);

        assert!(world.play_anim("hero", "wave", Some(false), Some(2.0), Some(0.1), true));
        assert_eq!(world.entities["hero"].anim_clip.as_deref(), Some("wave"));
        assert_eq!(world.entities["hero"].anim_auto_override, Some(false));
        assert!(world.stop_anim("hero"));
        assert!(!world.entities["hero"].anim_playing);

        // Save slots round-trip and reject invalid names.
        assert!(world.save_write("../escape", BTreeMap::new()).is_err());
        let mut data = BTreeMap::new();
        data.insert("score".to_string(), serde_json::json!(9001));
        let doc = world.save_write("slot_1", data).unwrap();
        assert!(doc.verify_checksum());
        let (read_doc, valid) = world.save_read("slot_1").unwrap().unwrap();
        assert!(valid);
        assert_eq!(read_doc.data["score"], serde_json::json!(9001));
        assert_eq!(world.save_list().len(), 1);
        assert!(world.save_delete("slot_1").unwrap());
        assert!(world.save_read("slot_1").unwrap().is_none());
    }
}
