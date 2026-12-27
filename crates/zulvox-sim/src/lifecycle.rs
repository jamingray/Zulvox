use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    AssetDecl, AssetKind, CameraComponent, CameraKind, Component, EntityDoc, SceneDocument,
    SceneSpace, TransformDoc, canonical_zero_f32, scrub_quat, scrub_vec3,
};
use zulvox_critic::ValidationReport;

use crate::world::{EntityState, World, camera_pitch_limits, init_v32_states, quat_from_yxz};

/// Reason why a live-edit patch cannot be applied without restarting the session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RestartReason {
    SpaceChanged { from: SceneSpace, to: SceneSpace },
    TickRateChanged { from: Option<u32>, to: Option<u32> },
    MultiplayerConfigChanged,
    UnsupportedRootField { pointer: String },
}

/// Classification of an RFC 6902 live-edit patch against the running scene.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum LiveEditClassification {
    PresentationOnly {
        affected_entities: Vec<String>,
        changed_paths: Vec<String>,
    },
    PatchableSimulation {
        added_entities: Vec<String>,
        removed_entities: Vec<String>,
        modified_entities: Vec<String>,
        changed_paths: Vec<String>,
    },
    UnsupportedLiveMutation {
        reason: RestartReason,
        changed_paths: Vec<String>,
    },
}

/// Detailed result of validating, classifying, and applying (or queueing) a live-edit patch.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LivePatchOutcome {
    pub classification: LiveEditClassification,
    pub inverse_patch: serde_json::Value,
    pub validation: ValidationReport,
    pub state_revision: u64,
    pub applied_between_ticks: bool,
}

/// Explicit per-component persistence policy applied when carrying an entity across scene transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentPersistencePolicy {
    /// Preserved across transitions when the entity persists (and target retains the owning capability).
    CarryAuthoritative,
    /// Rebuilt deterministically from carried authoritative state after Pass 2 (e.g. `{id}::equip_*` sockets).
    RebuildDerived,
    /// Reset at scene boundaries (velocities, grounding, timers, i-frames, hit dedupe).
    ResetTransient,
}

pub fn normalize_asset_path(path: &str) -> String {
    path.trim().replace('\\', "/")
}

/// Extracts unique RFC 6902 pointer paths referenced by a patch document.
pub fn extract_patch_paths(patch_ops: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    if let Some(ops) = patch_ops.as_array() {
        for op in ops {
            if let Some(p) = op.get("path").and_then(|v| v.as_str())
                && seen.insert(p.to_string())
            {
                out.push(p.to_string());
            }
            if let Some(p) = op.get("from").and_then(|v| v.as_str())
                && seen.insert(p.to_string())
            {
                out.push(p.to_string());
            }
        }
    }
    out
}

pub fn is_presentation_only_asset_kind(kind: AssetKind) -> bool {
    matches!(
        kind,
        AssetKind::Texture
            | AssetKind::Material
            | AssetKind::Mesh
            | AssetKind::Shader
            | AssetKind::Font
            | AssetKind::Lut
            | AssetKind::Vfx
            | AssetKind::Audio
    )
}

fn camera_sim_fields_equal(a: &CameraComponent, b: &CameraComponent) -> bool {
    a.kind == b.kind
        && a.target == b.target
        && a.player_index == b.player_index
        && a.orbit_yaw_deg == b.orbit_yaw_deg
        && a.orbit_pitch_deg == b.orbit_pitch_deg
}

pub fn is_presentation_only_component(
    key: &str,
    old_comp: Option<&Component>,
    new_comp: Option<&Component>,
) -> bool {
    match key {
        "mesh" | "sprite" | "light" | "light2d" | "decal" | "fogVolume" | "postFxVolume"
        | "reflectionProbe" | "gpuParticles" | "foliage" | "parallax2d" | "hud" | "audio"
        | "audioZone" | "adaptiveMusic" | "virtualCamera" => true,
        "camera" => match (old_comp, new_comp) {
            (Some(Component::Camera(a)), Some(Component::Camera(b))) => {
                camera_sim_fields_equal(a, b)
            }
            _ => false,
        },
        _ => false,
    }
}

/// Classifies a validated live-edit patch by comparing `current_scene` and `next_scene` by stable entity ID.
pub fn classify_live_patch(
    current_scene: &SceneDocument,
    next_scene: &SceneDocument,
    patch_ops: &serde_json::Value,
) -> LiveEditClassification {
    let changed_paths = extract_patch_paths(patch_ops);

    if current_scene.meta.space != next_scene.meta.space {
        return LiveEditClassification::UnsupportedLiveMutation {
            reason: RestartReason::SpaceChanged {
                from: current_scene.meta.space,
                to: next_scene.meta.space,
            },
            changed_paths,
        };
    }
    if current_scene.meta.tick_rate != next_scene.meta.tick_rate {
        return LiveEditClassification::UnsupportedLiveMutation {
            reason: RestartReason::TickRateChanged {
                from: current_scene.meta.tick_rate,
                to: next_scene.meta.tick_rate,
            },
            changed_paths,
        };
    }
    if current_scene.meta.multiplayer != next_scene.meta.multiplayer {
        return LiveEditClassification::UnsupportedLiveMutation {
            reason: RestartReason::MultiplayerConfigChanged,
            changed_paths,
        };
    }
    if current_scene.schema_version != next_scene.schema_version {
        return LiveEditClassification::UnsupportedLiveMutation {
            reason: RestartReason::UnsupportedRootField {
                pointer: "/schemaVersion".to_string(),
            },
            changed_paths,
        };
    }
    for p in &changed_paths {
        let valid_root = p.is_empty()
            || p == "/meta"
            || p.starts_with("/meta/")
            || p == "/assets"
            || p.starts_with("/assets/")
            || p == "/entities"
            || p.starts_with("/entities/")
            || p == "/ui"
            || p.starts_with("/ui/");
        if !valid_root {
            return LiveEditClassification::UnsupportedLiveMutation {
                reason: RestartReason::UnsupportedRootField { pointer: p.clone() },
                changed_paths,
            };
        }
    }

    let old_by_id: BTreeMap<&str, &EntityDoc> = current_scene
        .entities
        .iter()
        .map(|e| (e.id.as_str(), e))
        .collect();
    let new_by_id: BTreeMap<&str, &EntityDoc> = next_scene
        .entities
        .iter()
        .map(|e| (e.id.as_str(), e))
        .collect();

    let mut added_entities = Vec::new();
    let mut removed_entities = Vec::new();
    let mut modified_entities = Vec::new();
    let mut any_sim_entity_modified = false;

    for id in new_by_id.keys() {
        if !old_by_id.contains_key(id) {
            added_entities.push((*id).to_string());
        }
    }
    for id in old_by_id.keys() {
        if !new_by_id.contains_key(id) {
            removed_entities.push((*id).to_string());
        }
    }
    for (id, old_ent) in &old_by_id {
        if let Some(new_ent) = new_by_id.get(id)
            && old_ent != new_ent
        {
            modified_entities.push((*id).to_string());
            if entity_diff_affects_simulation(old_ent, new_ent) {
                any_sim_entity_modified = true;
            }
        }
    }

    let sim_meta_changed = current_scene.meta.gravity != next_scene.meta.gravity
        || current_scene.meta.bounds != next_scene.meta.bounds
        || current_scene.meta.input != next_scene.meta.input;

    let mut sim_asset_changed = false;
    let all_asset_keys: BTreeSet<&str> = current_scene
        .assets
        .keys()
        .chain(next_scene.assets.keys())
        .map(|s| s.as_str())
        .collect();
    for k in all_asset_keys {
        let old_a = current_scene.assets.get(k);
        let new_a = next_scene.assets.get(k);
        if old_a != new_a {
            let old_pres = old_a.is_none_or(|a| is_presentation_only_asset_kind(a.kind));
            let new_pres = new_a.is_none_or(|a| is_presentation_only_asset_kind(a.kind));
            if !old_pres || !new_pres {
                sim_asset_changed = true;
                break;
            }
        }
    }

    if !added_entities.is_empty()
        || !removed_entities.is_empty()
        || any_sim_entity_modified
        || sim_meta_changed
        || sim_asset_changed
    {
        LiveEditClassification::PatchableSimulation {
            added_entities,
            removed_entities,
            modified_entities,
            changed_paths,
        }
    } else {
        LiveEditClassification::PresentationOnly {
            affected_entities: modified_entities,
            changed_paths,
        }
    }
}

fn entity_diff_affects_simulation(old_ent: &EntityDoc, new_ent: &EntityDoc) -> bool {
    if old_ent.transform != new_ent.transform
        || old_ent.parent != new_ent.parent
        || old_ent.persistent != new_ent.persistent
    {
        return true;
    }
    let all_keys: BTreeSet<&str> = old_ent
        .components
        .0
        .keys()
        .chain(new_ent.components.0.keys())
        .map(|k| k.as_str())
        .collect();
    for key in all_keys {
        let oc = old_ent.components.0.get(key);
        let nc = new_ent.components.0.get(key);
        if oc != nc && !is_presentation_only_component(key, oc, nc) {
            return true;
        }
    }
    false
}

/// Applies presentation-only field updates from `new_ent` onto a live `EntityState` without
/// touching simulation transforms, velocities, timers, `alive`, or simulation components.
pub(crate) fn apply_presentation_entity_update(ent: &mut EntityState, new_ent: &EntityDoc) {
    ent.name = new_ent.name.clone();
    ent.tags = new_ent.tags.clone();
    let existing_pres_keys: Vec<String> = ent
        .components
        .keys()
        .filter(|k| {
            is_presentation_only_component(
                k,
                ent.components.get(k.as_str()),
                new_ent.components.0.get(k.as_str()),
            )
        })
        .cloned()
        .collect();
    for k in existing_pres_keys {
        if !new_ent.components.0.contains_key(&k) {
            ent.components.remove(&k);
        }
    }
    for (k, v) in &new_ent.components.0 {
        if is_presentation_only_component(k, ent.components.get(k), Some(v)) {
            ent.components.insert(k.clone(), v.clone());
        }
    }
}

/// Namespaces entity IDs, local entity references, asset keys, and local asset references
/// for an additively loaded sub-scene under `prefix`.
pub fn namespace_subscene_doc(sub_doc: &SceneDocument, prefix: &str) -> SceneDocument {
    let pfx_tag = format!("{prefix}::");
    let local_entity_ids: BTreeSet<String> =
        sub_doc.entities.iter().map(|e| e.id.clone()).collect();
    let local_asset_keys: BTreeSet<String> = sub_doc.assets.keys().cloned().collect();

    let remap_entity_ref = |r: &str| -> String {
        if !r.starts_with(&pfx_tag) && local_entity_ids.contains(r) {
            format!("{pfx_tag}{r}")
        } else {
            r.to_string()
        }
    };
    let remap_opt_entity_ref = |opt: &mut Option<String>| {
        if let Some(val) = opt.as_mut() {
            *val = remap_entity_ref(val);
        }
    };
    let remap_asset_ref = |r: &str| -> String {
        if !r.starts_with(&pfx_tag) && local_asset_keys.contains(r) {
            format!("{pfx_tag}{r}")
        } else {
            r.to_string()
        }
    };
    let remap_opt_asset_ref = |opt: &mut Option<String>| {
        if let Some(val) = opt.as_mut() {
            *val = remap_asset_ref(val);
        }
    };

    let mut out = sub_doc.clone();
    let mut new_assets = BTreeMap::new();
    for (k, decl) in &sub_doc.assets {
        let ns_key = if k.starts_with(&pfx_tag) {
            k.clone()
        } else {
            format!("{pfx_tag}{k}")
        };
        new_assets.insert(ns_key, decl.clone());
    }
    out.assets = new_assets;

    for ent in &mut out.entities {
        if !ent.id.starts_with(&pfx_tag) {
            ent.id = format!("{pfx_tag}{}", ent.id);
        }
        remap_opt_entity_ref(&mut ent.parent);
        remap_opt_asset_ref(&mut ent.prefab);

        for comp in ent.components.0.values_mut() {
            match comp {
                Component::Joint(j) => {
                    j.target_entity = remap_entity_ref(&j.target_entity);
                }
                Component::Camera(c) => {
                    remap_opt_entity_ref(&mut c.target);
                }
                Component::VirtualCamera(vc) => {
                    remap_opt_entity_ref(&mut vc.target);
                    remap_opt_entity_ref(&mut vc.rail_spline);
                }
                Component::BoneSocket(bs) => {
                    bs.target_entity = remap_entity_ref(&bs.target_entity);
                }
                Component::NavAgent(na) => {
                    remap_opt_entity_ref(&mut na.target);
                }
                Component::Foliage(fs) => {
                    fs.asset = remap_asset_ref(&fs.asset);
                    remap_opt_asset_ref(&mut fs.material);
                    remap_opt_entity_ref(&mut fs.spline_entity);
                    remap_opt_entity_ref(&mut fs.terrain_entity);
                }
                Component::Mesh(m) => {
                    m.asset = remap_asset_ref(&m.asset);
                    remap_opt_asset_ref(&mut m.material);
                    remap_opt_asset_ref(&mut m.shader);
                    remap_opt_asset_ref(&mut m.albedo_map);
                    remap_opt_asset_ref(&mut m.normal_map);
                    remap_opt_asset_ref(&mut m.metallic_roughness_map);
                    remap_opt_asset_ref(&mut m.emissive_map);
                    remap_opt_asset_ref(&mut m.ao_map);
                }
                Component::Sprite(s) => {
                    remap_opt_asset_ref(&mut s.asset);
                    remap_opt_asset_ref(&mut s.normal_map);
                    remap_opt_asset_ref(&mut s.shader);
                    remap_opt_asset_ref(&mut s.palette_lut);
                }
                Component::Tilemap(tm) => {
                    tm.tileset = remap_asset_ref(&tm.tileset);
                    remap_opt_asset_ref(&mut tm.normal_tileset);
                }
                Component::Animator(a) => {
                    remap_opt_asset_ref(&mut a.graph);
                }
                Component::SpriteAnimator(sa) => {
                    sa.sheet = remap_asset_ref(&sa.sheet);
                }
                Component::Sequencer(sq) => {
                    sq.sequence = remap_asset_ref(&sq.sequence);
                }
                Component::Behavior(bh) => {
                    bh.tree = remap_asset_ref(&bh.tree);
                }
                Component::Dialogue(d) => {
                    d.graph = remap_asset_ref(&d.graph);
                }
                Component::Inventory(inv) => {
                    inv.database = remap_asset_ref(&inv.database);
                }
                Component::Destructible(d) => {
                    remap_opt_asset_ref(&mut d.shard_mesh);
                    remap_opt_asset_ref(&mut d.loot_database);
                }
                Component::Terrain(t) => {
                    for layer in &mut t.splat_layers {
                        remap_opt_asset_ref(&mut layer.albedo_map);
                        remap_opt_asset_ref(&mut layer.normal_map);
                    }
                }
                Component::Decal(dc) => {
                    remap_opt_asset_ref(&mut dc.texture);
                }
                Component::GpuParticles(gp) => {
                    remap_opt_asset_ref(&mut gp.texture);
                }
                Component::PostFxVolume(pf) => {
                    remap_opt_asset_ref(&mut pf.lut_asset);
                }
                Component::Audio(au) => {
                    au.asset = remap_asset_ref(&au.asset);
                }
                Component::AdaptiveMusic(am) => {
                    for stem in &mut am.stems {
                        stem.asset = remap_asset_ref(&stem.asset);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

pub(crate) fn asset_kind_tag(kind: AssetKind) -> &'static str {
    match kind {
        AssetKind::Mesh => "mesh",
        AssetKind::Texture => "texture",
        AssetKind::Audio => "audio",
        AssetKind::Font => "font",
        AssetKind::Material => "material",
        AssetKind::Terrain => "terrain",
        AssetKind::Prefab => "prefab",
        AssetKind::Vfx => "vfx",
        AssetKind::Shader => "shader",
        AssetKind::Tileset => "tileset",
        AssetKind::AnimGraph => "animgraph",
        AssetKind::Sequence => "sequence",
        AssetKind::Behavior => "behavior",
        AssetKind::Dialogue => "dialogue",
        AssetKind::SpriteSheet => "spritesheet",
        AssetKind::Items => "items",
        AssetKind::Lut => "lut",
    }
}

/// Registers an asset declaration under `owner_scope` (`"__main__"` or subscene `prefix`).
pub(crate) fn add_resource_ref(
    refcounts: &mut BTreeMap<(&'static str, String), BTreeSet<String>>,
    decl: &AssetDecl,
    owner_scope: &str,
) {
    let key = (asset_kind_tag(decl.kind), normalize_asset_path(&decl.path));
    refcounts
        .entry(key)
        .or_default()
        .insert(owner_scope.to_string());
}

/// Removes `owner_scope` from resource refcounts and prunes any resource whose refcount hits 0.
pub(crate) fn remove_resource_scope(
    refcounts: &mut BTreeMap<(&'static str, String), BTreeSet<String>>,
    owner_scope: &str,
) {
    refcounts.retain(|_, owners| {
        owners.remove(owner_scope);
        !owners.is_empty()
    });
}

/// Rebuilds the `"__main__"` entries in `resource_refcounts` from `scene.assets`,
/// excluding keys owned by active sub-scene instances.
pub(crate) fn sync_main_resource_refcounts(
    refcounts: &mut BTreeMap<(&'static str, String), BTreeSet<String>>,
    assets: &BTreeMap<String, AssetDecl>,
    subscene_owned_asset_keys: &BTreeMap<String, Vec<String>>,
) {
    remove_resource_scope(refcounts, "__main__");
    let subscene_keys: BTreeSet<&str> = subscene_owned_asset_keys
        .values()
        .flat_map(|keys| keys.iter().map(String::as_str))
        .collect();
    for (key, decl) in assets {
        if !subscene_keys.contains(key.as_str()) {
            add_resource_ref(refcounts, decl, "__main__");
        }
    }
}

/// Pass 1 entity construction: sanitizes transform, registers terrain/VFX/physics body/collider/controller,
/// and returns the initialized `EntityState`.
pub(crate) fn construct_entity_pass1(
    world: &mut World,
    doc: &EntityDoc,
    space: SceneSpace,
) -> EntityState {
    let (clean_pos, c1) = scrub_vec3(doc.transform.position);
    let (clean_rot, c2) = scrub_quat(doc.transform.rotation);
    let (clean_scale, c3) = scrub_vec3(doc.transform.scale);
    world.nonfinite_scrubbed += c1 + c2 + c3;
    let mut local_transform = TransformDoc {
        position: clean_pos,
        rotation: clean_rot,
        scale: clean_scale,
    };

    let (anim_clip, anim_playing) = match doc.components.get("animator") {
        Some(Component::Animator(a)) => (Some(a.clip.clone()), a.playing),
        _ => (None, false),
    };
    if let Some(Component::Camera(cam)) = doc.components.get("camera")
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
        world.camera_orbit.insert(doc.id.clone(), [yaw, pitch]);
        if cam.kind == CameraKind::FirstPerson {
            local_transform.rotation = scrub_quat(quat_from_yxz(yaw, pitch)).0;
        }
    }

    upsert_entity_physics_and_subsystems(
        world,
        &doc.id,
        &local_transform,
        &doc.components.0,
        space,
        true,
    );

    let sa_state = doc.components.get("spriteAnimator").and_then(|c| match c {
        Component::SpriteAnimator(sa) => Some(crate::spritesheet::init_sprite_anim_state(
            sa,
            world.spritesheets.get(&sa.sheet),
        )),
        _ => None,
    });
    let (stats_state, combat_state, inventory_state, vehicle_state, destructible_state) =
        init_v32_states(&doc.components.0);

    EntityState {
        id: doc.id.clone(),
        name: doc.name.clone(),
        parent: doc.parent.clone(),
        tags: doc.tags.clone(),
        alive: true,
        visible: true,
        collider_enabled: true,
        prev_transform: local_transform,
        transform: local_transform,
        prev_world_transform: local_transform,
        world_transform: local_transform,
        linear_velocity: [0.0, 0.0, 0.0],
        grounded: false,
        components: doc.components.0.clone(),
        script_state: BTreeMap::new(),
        anim_clip,
        anim_time: 0.0,
        anim_playing,
        anim_prev_clip: None,
        anim_prev_time: 0.0,
        anim_blend_elapsed: 0.0,
        anim_blend_duration: 0.0,
        anim_loop_override: None,
        anim_auto_override: None,
        anim_speed_override: None,
        joint_enabled: doc.components.get("joint").and_then(|c| match c {
            Component::Joint(j) => Some(j.enabled),
            _ => None,
        }),
        joint_motor_target: doc.components.get("joint").and_then(|c| match c {
            Component::Joint(j) => j.motor_target_position.or(j.motor_target_velocity),
            _ => None,
        }),
        anim_graph_state: None,
        ik_overrides: BTreeMap::new(),
        ground_entity: None,
        sequence_state: doc.components.get("sequencer").and_then(|c| match c {
            Component::Sequencer(sq) => Some(crate::sequence::SequenceRuntimeState::new(
                sq.sequence.clone(),
                sq.start_time_s,
                sq.playing,
                sq.looped,
                sq.speed,
            )),
            _ => None,
        }),
        behavior_state: doc.components.get("behavior").and_then(|c| match c {
            Component::Behavior(bh) => Some(crate::behavior::BehaviorRuntimeState::new(
                bh.tree.clone(),
                bh.enabled,
                bh.tick_interval_ticks,
                &bh.blackboard_overrides,
            )),
            _ => None,
        }),
        hit_reaction: None,
        persistent: doc.persistent,
        sprite_anim_state: sa_state,
        coyote_timer_s: 0.0,
        jump_buffer_timer_s: 0.0,
        stats_state,
        combat_state,
        inventory_state,
        vehicle_state,
        destructible_state,
        shard_ttl_s: None,
    }
}

/// Registers physics body/collider/controller/terrain and VFX emitters/trails for Pass 1.
pub(crate) fn upsert_entity_physics_and_subsystems(
    world: &mut World,
    id: &str,
    transform: &TransformDoc,
    components: &BTreeMap<String, Component>,
    space: SceneSpace,
    register_vfx: bool,
) {
    let rb = components.get("rigidbody").and_then(|c| match c {
        Component::RigidBody(r) => Some(r),
        _ => None,
    });
    let col = components.get("collider").and_then(|c| match c {
        Component::Collider(c) => Some(c),
        _ => None,
    });
    let ctrl = components.get("controller").and_then(|c| match c {
        Component::Controller(c) => Some(c),
        _ => None,
    });
    let terrain = components.get("terrain").and_then(|c| match c {
        Component::Terrain(t) => Some(t),
        _ => None,
    });

    if let Some(tc) = terrain
        && space == SceneSpace::ThreeD
    {
        crate::terrain_sync::prepare_terrain_entity(world, id, transform, tc);
    } else {
        crate::terrain_sync::remove_terrain_entity(world, id);
        world.physics.upsert_entity(id, transform, rb, col, ctrl);
    }

    if register_vfx {
        if let Some(Component::Vfx(vc)) = components.get("vfx") {
            world.vfx.register_emitter(id, transform.position, vc);
        }
        if let Some(Component::Trail(tc)) = components.get("trail") {
            world.vfx.register_trail(id, transform.position, tc);
        }
    }
}

pub(crate) fn entity_affects_nav(components: &BTreeMap<String, Component>) -> bool {
    components.contains_key("collider")
        || components.contains_key("terrain")
        || components.contains_key("navObstacle")
        || components.contains_key("navLink")
        || components.contains_key("navCostZone")
}

pub(crate) fn entity_affects_static_nav(components: &BTreeMap<String, Component>) -> bool {
    if components.contains_key("terrain")
        || components.contains_key("navObstacle")
        || components.contains_key("navLink")
        || components.contains_key("navCostZone")
    {
        return true;
    }
    if components.contains_key("collider") {
        let is_actor = components.contains_key("controller") || components.contains_key("navAgent");
        let is_dynamic = matches!(
            components.get("rigidbody"),
            Some(Component::RigidBody(rb)) if rb.kind == zulvox_contract::RigidBodyKind::Dynamic
        );
        return !is_actor && !is_dynamic;
    }
    false
}

/// Pass 2 entity linking: resolves local references, upserts joints after all Pass 1 bodies exist,
/// refreshes composed world transforms, syncs the physics query pipeline, and invalidates `nav_grid` when needed.
pub(crate) fn resolve_entity_links_pass2(
    world: &mut World,
    ids: &[String],
    sync_prev_transforms: bool,
    invalidate_nav: bool,
) {
    let mut sorted_ids = ids.to_vec();
    sorted_ids.sort();
    let mut nav_dirty = invalidate_nav;

    for id in &sorted_ids {
        let Some(ent) = world.entities.get(id) else {
            continue;
        };
        if !ent.alive {
            continue;
        }
        if entity_affects_nav(&ent.components) {
            nav_dirty = true;
        }
        let joint_opt = match ent.components.get("joint") {
            Some(Component::Joint(j)) => Some(j.clone()),
            _ => None,
        };
        if let Some(j) = joint_opt {
            let target_alive = world
                .entities
                .get(&j.target_entity)
                .is_some_and(|te| te.alive);
            if target_alive {
                world.physics.upsert_joint(id, &j);
            }
            if let Some(ent_mut) = world.entities.get_mut(id) {
                ent_mut.joint_enabled = Some(j.enabled);
                ent_mut.joint_motor_target = j.motor_target_position.or(j.motor_target_velocity);
            }
        }
    }

    if world.all_transforms_dirty {
        world.refresh_world_transforms_inner(sync_prev_transforms);
    } else {
        for id in &sorted_ids {
            world.dirty_transforms.insert(id.clone());
            if sync_prev_transforms {
                world.dirty_prev_transforms.insert(id.clone());
            }
        }
        world.refresh_world_transforms_inner(false);
    }
    world.physics.sync_query_pipeline();
    if nav_dirty {
        world.invalidate_nav();
    }
}

/// Shared teardown cleaning physics (owner & target joints), VFX, terrain, nav, camera, sensor pairs,
/// triggers, and script registrations for `id`.
pub(crate) fn teardown_entity_resources(world: &mut World, id: &str) {
    let had_nav = world
        .entities
        .get(id)
        .is_some_and(|e| entity_affects_nav(&e.components));

    world.physics.remove_entity(id);
    world.vfx.remove_emitter(id);
    world.vfx.remove_trail(id);
    crate::terrain_sync::remove_terrain_entity(world, id);
    world.nav_agent_states.remove(id);
    world.nav_cache.remove_agent(id);
    world.camera_orbit.remove(id);
    world.script_rotated_entities.remove(id);
    world.sprite_overrides.remove(id);
    world.prev_nav_obstacle_pos.remove(id);
    world.prev_kinematic_pos.remove(id);
    world.player_vertical_vel.remove(id);
    world.player_fell_out.remove(id);
    world.script_initialized.remove(id);
    world
        .active_sensor_pairs
        .retain(|(a, b)| a != id && b != id);
    let prefix = format!("{id}:");
    world.fired_triggers.retain(|k| {
        if !k.starts_with(&prefix) {
            return true;
        }
        k.match_indices(':').any(|(pos, _)| {
            let candidate = &k[..pos];
            candidate != id && world.entities.contains_key(candidate)
        })
    });

    world.camera_rig.priority_overrides.remove(id);
    world.camera_rig.enabled_overrides.remove(id);
    if world.camera_rig.active_vcam.as_deref() == Some(id) {
        world.camera_rig.active_vcam = None;
    }
    if world.camera_rig.prev_vcam.as_deref() == Some(id) {
        world.camera_rig.prev_vcam = None;
    }

    world.active_indices.remove_active(id);

    for cid in &world.active_indices.controllers {
        if let Some(other) = world.entities.get_mut(cid)
            && other.ground_entity.as_deref() == Some(id)
        {
            other.ground_entity = None;
        }
    }

    if had_nav {
        world.invalidate_nav();
    }

    if let Some(mut engine) = world.script_engine.take() {
        engine.on_entity_despawned(world, id);
        world.script_engine = Some(engine);
    }
}

/// Applies the explicit per-component persistence policy when carrying `prev` into a transition target entity.
///
/// - `script_state`: `CarryAuthoritative`
/// - `stats_state`: `CarryAuthoritative` when target has `stats` (or entity is absent from target scene)
/// - `combat_state`: `CarryAuthoritative` with `i_frame_timer_s = 0.0` and cleared `hit_dedupe`
/// - `inventory_state`: `CarryAuthoritative` when target has `inventory`; `{id}::equip_*` sockets `RebuildDerived`
/// - motion / grounding / timers / hit_reaction / shard_ttl: `ResetTransient`
pub(crate) fn carry_persistent_entity_into_target(
    target_ent: &mut EntityState,
    prev: &EntityState,
) {
    target_ent.persistent = true;
    target_ent.script_state = prev.script_state.clone();

    if target_ent.components.contains_key("stats") {
        if let Some(ref prev_stats) = prev.stats_state {
            target_ent.stats_state = Some(prev_stats.clone());
        }
    } else {
        target_ent.stats_state = None;
    }

    if target_ent.components.contains_key("hurtbox") || target_ent.components.contains_key("hitbox")
    {
        if let Some(mut cb) = prev.combat_state.clone() {
            cb.i_frame_timer_s = 0.0;
            cb.clear_hit_dedupe();
            target_ent.combat_state = Some(cb);
        }
    } else {
        target_ent.combat_state = None;
    }

    if target_ent.components.contains_key("inventory") {
        if let Some(ref prev_inv) = prev.inventory_state {
            target_ent.inventory_state = Some(prev_inv.clone());
        }
    } else {
        target_ent.inventory_state = None;
    }

    target_ent.linear_velocity = [0.0, 0.0, 0.0];
    target_ent.grounded = false;
    target_ent.ground_entity = None;
    target_ent.coyote_timer_s = 0.0;
    target_ent.jump_buffer_timer_s = 0.0;
    target_ent.hit_reaction = None;
    target_ent.shard_ttl_s = None;
}

/// Prepares a standalone carried persistent entity (whose ID is absent from the target scene)
/// by resetting transient per-frame fields and preserving authoritative RPG/script states.
pub(crate) fn prepare_standalone_persistent_entity(ent: &mut EntityState) {
    ent.prev_transform = ent.transform;
    ent.prev_world_transform = ent.world_transform;
    ent.linear_velocity = [0.0, 0.0, 0.0];
    ent.grounded = false;
    ent.ground_entity = None;
    ent.coyote_timer_s = 0.0;
    ent.jump_buffer_timer_s = 0.0;
    ent.hit_reaction = None;
    ent.shard_ttl_s = None;
    if let Some(ref mut cb) = ent.combat_state {
        cb.i_frame_timer_s = 0.0;
        cb.clear_hit_dedupe();
    }
}

/// Returns `true` if `id` is a transient equipment socket entity (`{owner}::equip_{slot}`).
pub(crate) fn is_equipment_socket_id(id: &str) -> bool {
    id.contains("::equip_")
}

/// Loads declared catalog assets for the specified `keys` from `root` into `world`.
pub(crate) fn load_asset_keys_from_root(world: &mut World, root: &Path, keys: &[String]) {
    for key in keys {
        let Some(decl) = world.scene.assets.get(key).cloned() else {
            continue;
        };
        let rel = decl.path.replace('\\', "/");
        if rel.contains("..") || Path::new(&rel).is_absolute() {
            continue;
        }
        let full = root.join(&rel);
        match decl.kind {
            AssetKind::AnimGraph => {
                if let Ok(text) = fs::read_to_string(&full)
                    && let Ok(doc) = zulvox_contract::parse_anim_graph_json(&text)
                {
                    world.anim_graphs.insert(key.clone(), doc);
                }
            }
            AssetKind::Mesh => {
                if full.is_file()
                    && zulvox_anim::is_skinned_gltf(&full)
                    && let Ok(asset) = zulvox_anim::load_skinned_gltf(&full)
                {
                    let durs: BTreeMap<String, f32> = asset
                        .clips
                        .iter()
                        .map(|(k, c)| (k.clone(), c.duration_s))
                        .collect();
                    world.anim_clip_durations.insert(key.clone(), durs);
                }
            }
            AssetKind::Sequence => {
                if let Ok(text) = fs::read_to_string(&full)
                    && let Ok(doc) = zulvox_contract::parse_sequence_json(&text)
                {
                    world.sequences.insert(key.clone(), doc);
                }
            }
            AssetKind::Behavior => {
                if let Ok(text) = fs::read_to_string(&full)
                    && let Ok(doc) = zulvox_contract::parse_behavior_tree_json(&text)
                {
                    world.behavior_trees.insert(key.clone(), doc);
                }
            }
            AssetKind::Dialogue => {
                if let Ok(text) = fs::read_to_string(&full)
                    && let Ok(doc) = zulvox_contract::parse_dialogue_json(&text)
                {
                    world.dialogues.insert(key.clone(), doc);
                }
            }
            AssetKind::SpriteSheet => {
                if let Ok(text) = fs::read_to_string(&full)
                    && let Ok(doc) = zulvox_contract::parse_spritesheet_json(&text)
                {
                    world.register_spritesheet(key.clone(), doc);
                }
            }
            AssetKind::Items => {
                if let Ok(text) = fs::read_to_string(&full)
                    && let Ok(doc) = zulvox_contract::parse_items_json(&text)
                {
                    world.register_item_database(key.clone(), doc);
                }
            }
            _ => {}
        }
    }
}

/// Removes a list of asset keys from `world.scene.assets` and all derived per-key asset catalogs.
pub(crate) fn remove_owned_asset_keys(world: &mut World, keys: &[String]) {
    for key in keys {
        world.scene.assets.remove(key);
        world.anim_graphs.remove(key);
        world.anim_clip_durations.remove(key);
        world.sequences.remove(key);
        world.behavior_trees.remove(key);
        world.dialogues.remove(key);
        world.spritesheets.remove(key);
        world.item_databases.remove(key);
    }
}
