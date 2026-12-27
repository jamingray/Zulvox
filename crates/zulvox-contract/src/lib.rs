//! Canonical single-source-of-truth contract for the Zulvox game engine.
//!
//! All project manifests, scene documents, interleaved 3D + 2D components,
//! RFC 6902 patching with inverse patches, rule metadata, self-documentation
//! (`explain.*`), and starter project templates live here.

pub mod anim_graph;
pub mod asset_gen;
pub mod behavior;
pub mod components;
pub mod dialogue;
pub mod explain;
pub mod font;
pub mod freeze;
pub mod items;
pub mod manifest;
pub mod material;
pub mod patch;
pub mod persistence;
pub mod prefab;
pub mod rules;
pub mod scene;
pub mod sequence;
pub mod shader;
pub mod spline;
pub mod spritesheet;
pub mod storage;
pub mod templates;
pub mod ui;

pub use anim_graph::{
    AnimBlendTree, AnimCondition, AnimConditionOp, AnimEventMarker, AnimGraphDocument,
    AnimParamDef, AnimStateDef, AnimTransitionDef, BlendChild1D, BlendChild2D,
    parse_anim_graph_json,
};
pub use asset_gen::{
    AssetGenHooksConfig, AssetGenKind, AssetGenProviderConfig, AssetGenRequest, AssetGenResult,
    DEFAULT_PROCGEN_PROVIDER_ID,
};
pub use behavior::{
    BehaviorTreeDocument, BlackboardValue, BtCompareOp, BtNode, parse_behavior_tree_json,
};
pub use components::{
    AdaptiveMusicComponent, AdaptiveMusicStem, AdaptiveStemSyncMode, AlphaMode, AnimatorComponent,
    AudioAttenuation, AudioBus, AudioComponent, AudioZoneComponent, AudioZoneShape, BUILTIN_ASSETS,
    BehaviorComponent, BoneSocketComponent, CameraBlendCurve, CameraComponent, CameraKind,
    CameraProjection, ColliderComponent, ColliderShape, CombatBoxShape, Component,
    ControllerComponent, ControllerKind, DecalComponent, DestructibleComponent, DialogueComponent,
    FogVolumeComponent, FogVolumeShape, FoliageAreaShape, FoliageScatterComponent,
    ForceVolumeComponent, ForceVolumeKind, ForceVolumeShape, GoalComponent, GpuParticlePreset,
    GpuParticlesComponent, HitboxComponent, HudComponent, HurtboxComponent, IkChainSpec,
    InventoryComponent, InventoryStack, JointComponent, JointKind, Light2dComponent, Light2dKind,
    LightComponent, LightKind, LockAxes, MeshComponent, MovementSpace, NavAgentComponent,
    NavAgentMode, NavCostZoneComponent, NavCostZoneShape, NavLinkComponent, NavLinkKind,
    NavObstacleComponent, NavObstacleShape, OutlineConfig, Parallax2dComponent,
    PostFxVolumeComponent, PostFxVolumeShape, ReflectionProbeComponent, ReflectionProbeShape,
    ReverbPreset, RigidBodyComponent, RigidBodyKind, ScriptComponent, SequencerComponent,
    SpawnComponent, SplineComponent, SpriteAnimatorComponent, SpriteComponent, StatsComponent,
    StatusEffectOp, StatusEffectSpec, StreamVolumeComponent, StreamVolumeShape, TerrainComponent,
    TerrainOp, TerrainSplatBrushOp, TerrainSplatLayer, TilemapComponent, TilemapLayer,
    TrailComponent, TriggerComponent, VehicleComponent, VehicleWheelSpec, VfxEmitterComponent,
    VirtualCameraComponent, VirtualCameraMode, is_builtin_asset,
};
pub use dialogue::{
    DialogueChoice, DialogueCompareOp, DialogueCondition, DialogueDocument, DialogueEffect,
    DialogueNode, DialogueValue, parse_dialogue_json,
};
pub use explain::{
    ComponentFieldMeta, ComponentMeta, ExplainHit, component_meta, list_components,
    render_for_ai_markdown, search_explain,
};
pub use font::{BitmapFontGrid, FontDocument, FontGlyphEntry, parse_font_json};
pub use freeze::{
    ContractFreezeSnapshot, ExtendedContractFreezeSnapshot, build_contract_freeze_snapshot,
    build_extended_contract_freeze_snapshot, contract_freeze_sha256,
    extended_contract_freeze_sha256,
};
pub use items::{ItemDatabaseDocument, ItemDef, LootEntry, LootTableDef, parse_items_json};
pub use manifest::{
    ApplicationMeta, BuiltinGraphicsOverlayMode, DEFAULT_TICK_RATE, DistributionConfig,
    InputActionDecl, InputActionKind, InputActionTrigger, InputMapConfig, InputTriggerKind,
    MAX_TICK_RATE, MIN_TICK_RATE, MobileOrientation, PresentMode, ProjectKind, ProjectManifest,
    ProjectPhysicsConfig, ProjectRenderConfig, ProjectUiConfig, ProjectWindowConfig, UiScaleMode,
    WebBackendPreference, WindowMode, default_input_map_2d, default_input_map_3d,
};
pub use material::{MaterialDocument, parse_material_json};
pub use patch::{PatchError, PatchOutcome, apply_scene_patch, compute_inverse_patch};
pub use persistence::{
    AntiAliasingMode, GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings,
    LowLatencyMode, RayTracingMode, SaveSlotDocument, SettingsDocument, ShadowQuality,
    StringsAuditReport, StringsCatalog, UpscalerMode, UpscalerQuality, resolve_string,
};
pub use prefab::{InstantiatedPrefab, PrefabDocument, instantiate_prefab, parse_prefab_json};
pub use rules::{RuleMeta, RuleSeverity, all_rules, find_rule};
pub use scene::{
    AssetDecl, AssetKind, BloomConfig, Bounds3, DeferredConfig, DofConfig, DxrConfig, EntityDoc,
    EnvironmentConfig, FogConfig, IblConfig, IblPreset, MotionBlurConfig, MultiplayerConfig,
    NetLobbyConfig, OceanConfig, PostFxConfig, RtGiConfig, SceneBudgets, SceneDocument, SceneKind,
    SceneMeta, SceneSpace, ShadowConfig, SplitScreenConfig, SplitScreenLayout, SsaoConfig,
    SsrConfig, TransformDoc, VirtualGeometryConfig, VolumetricCloudsConfig, parse_manifest_json,
    parse_scene_json,
};
pub use sequence::{
    SequenceDocument, SequenceEasing, SequenceEventMarker, SequenceKeyframe, SequenceTrack,
    parse_sequence_json,
};
pub use shader::{
    SURFACE_INPUT_WGSL, ShaderTemplateMeta, compose_custom_pbr_wgsl, list_shader_templates,
    pack_shader_params, render_shader_wgsl_docs, shader_template_source,
};
pub use spline::{SplineKind, SplineSample, evaluate_spline_local, sample_spline_world};
pub use spritesheet::{
    SpriteAnimClip, SpriteClipEvent, SpriteFrameRect, SpriteSheetDocument, parse_spritesheet_json,
};
pub use templates::{GeneratedProject, ProjectTemplate, generate_template};
pub use ui::{
    BUILTIN_RUNTIME_EVENTS, BUILTIN_UI_ACTIONS, BuiltinUiActionMeta, RuntimeEventMeta, UiDocument,
    UiFocusNeighbors, UiImageRendering, UiNode, UiNodeKind, UiProgressOrientation, UiStyle,
    UiTransitionSpec, is_builtin_ui_action,
};

/// Current canonical schema version for manifests and scenes.
pub const SCHEMA_VERSION: u32 = 1;

/// Engine contract version.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Query API semantic version.
pub const QUERY_API_VERSION: &str = "1.0.0";

/// Frozen canonical contract semantic version.
pub const CONTRACT_FROZEN_VERSION: &str = "3.4.0";

/// Supported Model Context Protocol (MCP) specification revision.
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Scrubs non-finite float values (`NaN`, `±Infinity`) to `0.0`, returning `(value, was_scrubbed)`.
#[inline]
pub fn scrub_f32(v: f32) -> (f32, bool) {
    if v.is_finite() {
        (canonical_zero_f32(v), false)
    } else {
        (0.0, true)
    }
}

/// Canonicalizes `-0.0` to `+0.0` so bit-exact state digests never vary on signed zero.
#[inline]
pub fn canonical_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Scrubs a 3-vector of `f32`, returning the scrubbed array and count of scrubbed components.
#[inline]
pub fn scrub_vec3(v: [f32; 3]) -> ([f32; 3], u64) {
    let mut out = [0.0; 3];
    let mut count = 0;
    for i in 0..3 {
        let (val, bad) = scrub_f32(v[i]);
        out[i] = val;
        if bad {
            count += 1;
        }
    }
    (out, count)
}

/// Scrubs a quaternion `[x, y, z, w]`, falling back to identity if non-finite or zero-length.
#[inline]
pub fn scrub_quat(q: [f32; 4]) -> ([f32; 4], u64) {
    let mut out = [0.0; 4];
    let mut count = 0;
    for i in 0..4 {
        let (val, bad) = scrub_f32(q[i]);
        out[i] = val;
        if bad {
            count += 1;
        }
    }
    let len_sq = out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3];
    if len_sq <= 1e-12 || !len_sq.is_finite() {
        ([0.0, 0.0, 0.0, 1.0], count.max(1))
    } else {
        (out, count)
    }
}
