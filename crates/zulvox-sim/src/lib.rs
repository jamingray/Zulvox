//! Deterministic fixed-tick simulation core for Zulvox.
//!
//! Stores both `prev_transform` and `transform` on every entity so M3+ rendering
//! can run at unlocked refresh rates (60/120/144/240+ FPS) via interpolation
//! while simulation stays bit-exact at the configured `meta.tickRate` (1..=240 Hz).

pub mod behavior;
pub mod combat;
pub mod dialogue;
pub mod digest;
pub mod effects;
pub mod frame_extract;
pub mod inventory;
pub mod lifecycle;
pub mod nav_cache;
pub mod replay;
pub mod rng;
pub mod script_api;
pub mod sequence;
pub mod snapshot_envelope;
pub mod spritesheet;
pub mod terrain_sync;
pub mod vehicle_destructible;
pub mod world;

pub use behavior::{BehaviorRuntimeState, BtFiredEvent, BtMoveGoal, BtStatus, tick_behavior_tree};
pub use combat::{
    ActiveStatusEffect, CombatRuntimeState, StatsRuntimeState, can_hit, combat_volumes_overlap,
};
pub use dialogue::{
    DialogueRuntimeState, eval_dialogue_condition, eval_dialogue_condition_with_inventory,
};
pub use digest::{
    DigestVersion, StateDigest, SubsystemDigests, compute_digest, compute_digest_v2,
    compute_digest_with_dialogue, compute_digest_with_vfx,
};
pub use effects::{ConfirmedAchievement, EffectConfirmationMode, EffectKey, IrreversibleEffect};
pub use frame_extract::{ExtractedFrameData, extracted_entity_world_transform_at};
pub use inventory::{InventoryRuntimeState, roll_loot_table};
pub use lifecycle::{
    ComponentPersistencePolicy, LiveEditClassification, LivePatchOutcome, RestartReason,
};
pub use replay::{
    DigestCheckpoint, ReplayCommandEvent, ReplayFile, ReplayInputEvent, ReplayVerifyResult,
    ReplayVerifyStatus, verify_replay, verify_replay_world,
};
pub use rng::DeterministicRng;
pub use script_api::{
    ScriptEngine, ScriptEngineFactory, ScriptLogEntry, ScriptReloadResult, ScriptRuntimeError,
    ScriptStats,
};
pub use sequence::{
    FiredSequenceEvent, SequenceRuntimeState, SequenceSample, evaluate_sequence_track,
    sample_sequence_at, step_sequence,
};
pub use snapshot_envelope::{
    AssetRefDigest, SNAPSHOT_VERSION_V1, SNAPSHOT_VERSION_V2, SessionSnapshotConfig,
    SubsceneSnapshotRecord, compute_asset_refs, compute_content_revision,
};
pub use spritesheet::{
    FiredSpriteAnimEvent, SpriteAnimRuntimeState, init_sprite_anim_state,
    resolve_sprite_uv_and_flip, step_sprite_animator,
};
pub use vehicle_destructible::{
    DestructibleRuntimeState, VehicleRuntimeState, force_volume_delta_v, point_in_force_volume,
    quat_yaw, yaw_to_quat,
};
pub use world::{
    AudioCue, AudioDspCommand, CameraRigState, ContentLoadReport, EntityState, GraphicsCommand,
    InputCommand, InputState, NetLobbyPeer, NetLobbyState, NetUiStatus, PendingSceneTransition,
    ResolvedAudioZone, RumbleCommand, SceneTransitionOverlay, SessionBuildConfig, SimClock,
    SimError, SimEvent, SpriteRenderOverride, UiClickOutcome, UiRuntimeOverrides, World,
    WorldSnapshot, WorldSummary, build_session_world,
};
pub use zulvox_anim::{
    AnimGraphState, AnimParamValue, FiredAnimEvent, HitReactionState, IkTargetOverride,
};
pub use zulvox_profiler as profiler;
pub use zulvox_profiler::{
    DEFAULT_BUDGET_MS, DEFAULT_REGRESSION_THRESHOLD_PCT, DEFAULT_RING_CAPACITY, FlightRecorder,
    FrameSample, MeasurementState, MetricDiff, ProfileDiffReport, ProfileSummary, ProfileWhyReport,
    SubsystemDiff, SubsystemStat, TickSample, WhyCause, diff_profiles,
};
