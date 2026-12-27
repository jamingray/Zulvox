use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use zulvox_contract::storage::StoragePaths;
use zulvox_contract::{
    AssetDecl, AssetKind, BehaviorComponent, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, EntityDoc, InputActionTrigger, InputTriggerKind,
    ProjectManifest, ProjectPhysicsConfig, ProjectTemplate, RigidBodyComponent, RigidBodyKind,
    SceneDocument, SceneKind, SceneMeta, SceneSpace, ScriptComponent, generate_template,
};
use zulvox_sim::{
    InputCommand, ReplayCommandEvent, ReplayFile, ReplayInputEvent, ReplayVerifyStatus,
    ScriptEngine, ScriptEngineFactory, ScriptReloadResult, ScriptStats, SessionBuildConfig,
    SimEvent, World, build_session_world, verify_replay, verify_replay_world,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MockFactory;

impl ScriptEngineFactory for MockFactory {
    fn create_engine(&self, _project_root: Option<&Path>) -> Result<Box<dyn ScriptEngine>, String> {
        Ok(Box::new(MockScriptEngine {
            fail_on_prepare: false,
            fail_on_entity_init: Some("bad_ent".to_string()),
        }))
    }
}

struct MockScriptEngine {
    fail_on_prepare: bool,
    fail_on_entity_init: Option<String>,
}

impl ScriptEngine for MockScriptEngine {
    fn init_world(&mut self, world: &mut World) -> Result<(), String> {
        for (id, ent) in &mut world.entities {
            if ent.alive && ent.components.contains_key("script") {
                ent.script_state.insert("mockInit".to_string(), json!(true));
                world.script_initialized.insert(id.clone());
            }
        }
        Ok(())
    }

    fn prepare_scene_modules(
        &mut self,
        _world: &World,
        target_scene: &SceneDocument,
    ) -> Result<(), String> {
        if self.fail_on_prepare {
            return Err(format!(
                "scene '{}' module 'scripts/bad.ts': prepare failed",
                target_scene.meta.name
            ));
        }
        Ok(())
    }

    fn init_transition_world(&mut self, world: &mut World) -> Result<(), String> {
        let mut sorted: Vec<String> = world
            .entities
            .iter()
            .filter(|(_, e)| e.alive && e.components.contains_key("script"))
            .map(|(id, _)| id.clone())
            .collect();
        sorted.sort();
        for id in sorted {
            if self.fail_on_entity_init.as_deref() == Some(id.as_str()) {
                return Err(format!(
                    "scene '{}' entity '{id}' module 'scripts/{id}.ts' init failed: boom",
                    world.scene.meta.name
                ));
            }
            if let Some(ent) = world.entities.get_mut(&id) {
                ent.script_state.insert("mockInit".to_string(), json!(true));
                world.script_initialized.insert(id);
            }
        }
        Ok(())
    }

    fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
        for ent in world.entities.values_mut() {
            if ent.alive && ent.components.contains_key("script") {
                let prev = ent
                    .script_state
                    .get("steps")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                ent.script_state
                    .insert("steps".to_string(), json!(prev + 1));
            }
        }
    }

    fn on_entity_despawned(&mut self, _world: &mut World, _entity_id: &str) {}

    fn reload_module(
        &mut self,
        _world: &mut World,
        module_path: &str,
        _new_source: Option<&str>,
    ) -> ScriptReloadResult {
        ScriptReloadResult {
            ok: true,
            module: module_path.to_string(),
            reloaded_entities: Vec::new(),
            preserved_state_count: 0,
            errors: Vec::new(),
        }
    }

    fn on_world_restored(&mut self, _world: &mut World) -> Result<(), String> {
        Ok(())
    }

    fn stats(&self) -> ScriptStats {
        ScriptStats::default()
    }
}

fn minimal_3d_scene(name: &str, gravity: Option<[f32; 3]>) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity,
            environment: None,
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new("floor", "Floor")
                .with_position([0.0, -0.5, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Static,
                    mass: None,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    ccd: false,
                    lock_axes: None,
                    gravity_scale: 1.0,
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([30.0, 1.0, 30.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new("hero", "Hero")
                .with_position([0.0, 2.0, 0.0])
                .with_tag("player")
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.4),
                    height: Some(1.6),
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.0),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ControllerKind::Character3d,
                    speed: 6.0,
                    jump: 6.0,
                    gravity: None,
                    max_fall_speed: Some(40.0),
                    accel: None,
                    decel: None,
                    step_height: Some(0.3),
                    slope_limit_deg: Some(45.0),
                    player_index: None,
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: true,
                    coyote_time_s: 0.0,
                    jump_buffer_s: 0.0,
                })),
        ],
        ui: Default::default(),
    }
}

#[test]
fn s1_script_free_to_scripted_transition_and_atomic_failure_rollback() {
    let title = minimal_3d_scene("Title", None);
    let mut good_level = minimal_3d_scene("Level1", None);
    good_level.entities.push(
        EntityDoc::new("good_ent", "Good").with_component(Component::Script(ScriptComponent {
            module: "scripts/good.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );
    let mut bad_level = minimal_3d_scene("BrokenLevel", None);
    bad_level.entities.push(
        EntityDoc::new("aaa_ent", "First").with_component(Component::Script(ScriptComponent {
            module: "scripts/first.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );
    bad_level.entities.push(
        EntityDoc::new("bad_ent", "Second").with_component(Component::Script(ScriptComponent {
            module: "scripts/bad_ent.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );

    let mut world = World::from_scene(title, None, 1);
    world.set_script_engine_factory(Arc::new(MockFactory));
    world.register_scene("scenes/level1.scene.json", good_level);
    world.register_scene("scenes/broken.scene.json", bad_level);

    // 1. Transition from script-free scene to scripted scene lazily instantiates engine.
    assert!(world.script_stats().is_none());
    assert!(world.queue_scene_transition("scenes/level1.scene.json", 0.0));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "Level1");
    assert!(world.script_stats().is_some());
    assert_eq!(
        world.entities["good_ent"].script_state.get("mockInit"),
        Some(&json!(true))
    );
    assert_eq!(
        world.entities["good_ent"].script_state.get("steps"),
        Some(&json!(1))
    );

    // 2. Failing on entity 2 in target scene preserves Level1 intact and emits scene-transition-failed.
    let pre_digest = world.digest();
    let pre_gen = world.scene_generation;
    assert!(world.queue_scene_transition("scenes/broken.scene.json", 0.5));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "Level1");
    assert_eq!(world.scene_generation, pre_gen);
    assert!(!world.transition_overlay.active);
    assert!(
        world
            .last_transition_error()
            .is_some_and(|e| e.contains("bad_ent") && e.contains("scripts/bad_ent.ts"))
    );
    let failed_ev = world
        .events_since(0, Some("scene-transition-failed"), 16)
        .pop()
        .expect("scene-transition-failed emitted");
    assert_eq!(failed_ev.data["scene"], json!("scenes/broken.scene.json"));
    assert_eq!(failed_ev.data["entity"], json!("bad_ent"));
    assert_eq!(failed_ev.data["module"], json!("scripts/bad_ent.ts"));
    assert!(failed_ev.data["revision"].is_u64());
    // Prior scene kept stepping cleanly on that tick.
    assert_eq!(
        world.entities["good_ent"].script_state.get("steps"),
        Some(&json!(2))
    );
    assert_eq!(world.digest().goals, pre_digest.goals);
}

#[test]
fn s2_load_project_content_independent_of_save_root_and_reports_invalid_assets() {
    let tmp = TempDir::new("zulvox-s2-content");
    let root = tmp.path();
    fs::create_dir_all(root.join("assets")).unwrap();
    fs::create_dir_all(root.join("scenes")).unwrap();

    fs::write(
        root.join("assets/guard.bt.json"),
        json!({
            "schemaVersion": 1,
            "id": "guard_bt",
            "name": "Guard BT",
            "root": { "kind": "wait", "id": "w1", "durationS": 0.5 }
        })
        .to_string(),
    )
    .unwrap();

    let mut scene = minimal_3d_scene("Main", None);
    scene.assets.insert(
        "guard_bt".to_string(),
        AssetDecl {
            kind: AssetKind::Behavior,
            path: "assets/guard.bt.json".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("guard", "Guard").with_component(Component::Behavior(BehaviorComponent {
            tree: "guard_bt".to_string(),
            enabled: true,
            tick_interval_ticks: 1,
            blackboard_overrides: BTreeMap::new(),
        })),
    );
    let secondary = minimal_3d_scene("Secondary", None);
    fs::write(
        root.join("scenes/secondary.scene.json"),
        serde_json::to_string_pretty(&secondary).unwrap(),
    )
    .unwrap();

    let (mut w_mem, rep_mem) = build_session_world(
        scene.clone(),
        None,
        SessionBuildConfig {
            project_root: Some(root.to_path_buf()),
            storage_paths: None,
            save_disk_enabled: false,
            script_engine_factory: None,
            active_scene_path: Some("scenes/main.scene.json".to_string()),
            seed: Some(77),
        },
    )
    .expect("load content without save disk");

    let storage = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.test",
        Some("p1"),
        root,
        None,
        &root.join("userdata"),
    )
    .unwrap();
    let (mut w_disk, rep_disk) = build_session_world(
        scene.clone(),
        None,
        SessionBuildConfig {
            project_root: Some(root.to_path_buf()),
            storage_paths: Some(storage),
            save_disk_enabled: true,
            script_engine_factory: None,
            active_scene_path: Some("scenes/main.scene.json".to_string()),
            seed: Some(77),
        },
    )
    .expect("load content with save disk");

    assert_eq!(rep_mem, rep_disk);
    assert_eq!(rep_mem.behavior_trees_loaded, 1);
    assert_eq!(rep_mem.scenes_loaded, 1);
    assert!(!w_mem.save_disk_enabled);
    assert!(w_disk.save_disk_enabled);
    w_mem.step_n(10);
    w_disk.step_n(10);
    assert_eq!(w_mem.digest(), w_disk.digest());

    // Missing declared asset returns a structured error naming asset key & path.
    let mut bad_scene = scene;
    bad_scene.assets.insert(
        "missing_dlg".to_string(),
        AssetDecl {
            kind: AssetKind::Dialogue,
            path: "assets/missing.dialogue.json".to_string(),
        },
    );
    let mut bad_world = World::from_scene(bad_scene, None, 1);
    let err = bad_world.load_project_content(root).unwrap_err();
    assert!(err.contains("missing_dlg"), "got: {err}");
    assert!(err.contains("assets/missing.dialogue.json"), "got: {err}");

    // Corrupt secondary scene JSON returns a structured error naming scene path.
    fs::write(root.join("scenes/broken.scene.json"), "{ not valid json").unwrap();
    let mut clean_world = World::from_scene(minimal_3d_scene("Main", None), None, 1);
    let err2 = clean_world.load_project_content(root).unwrap_err();
    assert!(err2.contains("scenes/broken.scene.json"), "got: {err2}");
}

#[test]
fn s2_manifest_gravity_and_hold_trigger_persist_across_transition_and_live_patch() {
    let mut manifest = ProjectManifest::new(
        "GravityHold",
        zulvox_contract::ProjectKind::ThreeD,
        "scenes/main.scene.json",
    );
    manifest.physics = ProjectPhysicsConfig {
        gravity: [0.0, -30.0, 0.0],
        tick_rate: 60,
    };
    manifest.input.action_triggers.insert(
        "charge".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Hold,
            hold_s: Some(0.05),
            window_s: None,
            chord_with: None,
        },
    );

    let mut scene_a = minimal_3d_scene("A", None);
    // Elevate hero so gravity affects vertical velocity cleanly across transitions & live patches.
    scene_a.entities[1].transform.position = [0.0, 20.0, 0.0];
    let mut scene_b = generate_template(ProjectTemplate::ThreeDStarter, "B").scene;
    scene_b.meta.gravity = None;
    scene_b.meta.input = None;
    if let Some(player) = scene_b
        .entities
        .iter_mut()
        .find(|e| e.id == "player" || e.components.contains_key("controller"))
    {
        player.transform.position = [0.0, 20.0, 0.0];
    }

    // Reference world with explicit scene gravity = -30 and explicit scene input map.
    let mut expected_scene_b = scene_b.clone();
    expected_scene_b.meta.gravity = Some([0.0, -30.0, 0.0]);
    expected_scene_b.meta.input = Some(manifest.input.clone());

    let mut world = World::from_scene(scene_a, Some(&manifest), 5);
    world.register_scene("scenes/b.scene.json", scene_b);

    // Hold trigger works on initial scene from manifest.input.
    world.apply_input(InputCommand {
        action: "charge".to_string(),
        pressed: Some(true),
        axis: None,
        frames: Some(10),
    });
    world.step_n(4);
    assert!(world.input_is_triggered(0, "charge"));

    // Transition to scene B (which omits meta.gravity & meta.input): manifest gravity & hold trigger must remain active.
    assert!(world.queue_scene_transition("scenes/b.scene.json", 0.0));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "B Main");
    assert_eq!(world.effective_gravity(), [0.0, -30.0, 0.0]);

    // Compare falling velocity in scene B against reference world with explicit -30 gravity.
    // Note: the tick that executed apply_pending_scene_transition also stepped 1 physics tick in scene B.
    let mut ref_world = World::from_scene(expected_scene_b, None, 5);
    world.step_n(5);
    ref_world.step_n(6);
    assert!(
        (world.entities["player"].transform.position[1]
            - ref_world.entities["player"].transform.position[1])
            .abs()
            < 1e-4
    );

    // Live patch that does not set meta.gravity preserves manifest gravity and hold triggers.
    let patch = json!([{ "op": "replace", "path": "/meta/name", "value": "B_Patched" }]);
    world.apply_live_patch(&patch).unwrap();
    assert_eq!(world.effective_gravity(), [0.0, -30.0, 0.0]);
    world.apply_input(InputCommand {
        action: "charge".to_string(),
        pressed: Some(true),
        axis: None,
        frames: Some(10),
    });
    world.step_n(5);
    assert!(world.input_is_triggered(0, "charge"));
}

#[test]
fn w3_world_save_storage_routes_through_contract_storage_with_backup_and_migration() {
    let tmp = TempDir::new("zulvox-w3-sim-save");
    let ro_dir = tmp.path().join("content");
    let user_base = tmp.path().join("userdata");
    fs::create_dir_all(&ro_dir).unwrap();

    let paths = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.simtest",
        Some("slot_user"),
        &ro_dir,
        None,
        &user_base,
    )
    .unwrap();

    let mut world = World::from_scene(minimal_3d_scene("SaveWorld", None), None, 9);
    world.project_root = Some(ro_dir.clone());
    world.set_storage_paths(paths.clone(), true);

    let mut d1 = BTreeMap::new();
    d1.insert("level".to_string(), json!(1));
    world.save_write("slot_1", d1).unwrap();

    let mut d2 = BTreeMap::new();
    d2.insert("level".to_string(), json!(2));
    world.save_write("slot_1", d2).unwrap();

    // Content dir must stay untouched; save + backup live under user_data_dir.
    assert!(!ro_dir.join(".zulvox").exists());
    let slot_path = paths.save_slot_path("slot_1").unwrap();
    let bak_path = StoragePaths::backup_path(&slot_path);
    assert!(slot_path.is_file());
    assert!(bak_path.is_file());

    // Corrupt primary save file -> fresh World recovers cleanly from `.bak`.
    fs::write(&slot_path, "{ truncated").unwrap();
    let mut reader = World::from_scene(minimal_3d_scene("SaveWorld", None), None, 9);
    reader.set_storage_paths(paths.clone(), true);
    let (recovered, valid) = reader.save_read("slot_1").unwrap().unwrap();
    assert!(valid);
    assert_eq!(recovered.data["level"], json!(1));
    assert_eq!(reader.save_list_checked().unwrap().len(), 1);

    // Corrupt both primary & backup -> explicit error (not Ok(None)).
    fs::write(&bak_path, "").unwrap();
    assert!(reader.save_read("slot_1").is_err());
    assert!(reader.save_list_checked().is_err());

    // Legacy schema_version == 0 slot with empty checksum migrates on read.
    let legacy_slot = json!({
        "schemaVersion": 0,
        "slot": "legacy",
        "scene": "SaveWorld",
        "tick": 10,
        "seed": 9,
        "timestampUnixS": 0,
        "goalsReached": [],
        "playerPosition": null,
        "data": { "gold": 50 },
        "stateDigest": null,
        "checksum": ""
    });
    fs::write(
        paths.save_slot_path("legacy").unwrap(),
        legacy_slot.to_string(),
    )
    .unwrap();
    let (migrated, mig_valid) = reader.save_read("legacy").unwrap().unwrap();
    assert!(mig_valid);
    assert_eq!(migrated.schema_version, zulvox_contract::SCHEMA_VERSION);
    assert_eq!(migrated.data["gold"], json!(50));

    // Delete removes both primary & backup.
    assert!(reader.save_delete("slot_1").unwrap());
    assert!(!slot_path.exists());
    assert!(!bak_path.exists());
}

#[test]
fn d4_replay_closure_exact_tick_counts_post_checkpoint_tamper_and_commands() {
    let base_scene = minimal_3d_scene("ReplayTest", None);

    // 1. Exact verification across 0, 1, 17, 59, 60, 61 ticks.
    for ticks in [0u64, 1, 17, 59, 60, 61] {
        let mut w = World::from_scene(base_scene.clone(), None, 42);
        w.set_active_scene_path("scenes/main.scene.json");
        w.enable_recording(true);
        if ticks > 1 {
            w.apply_input(InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(ticks),
            });
        }
        w.step_n(ticks);
        let replay = w.export_replay("ReplayTest");
        assert_eq!(replay.version, 2);
        assert_eq!(replay.total_ticks, ticks);
        assert_eq!(replay.checkpoints.last().map(|c| c.tick), Some(ticks));
        assert!(replay.final_digest.is_some());

        let mut verify_w = World::from_scene(base_scene.clone(), None, 42);
        verify_w.set_active_scene_path("scenes/main.scene.json");
        let res = verify_replay_world(&mut verify_w, &replay);
        assert!(res.ok, "ticks={ticks} failed: {res:?}");
        assert_eq!(res.status, ReplayVerifyStatus::Valid);
    }

    // 2. Post-checkpoint movement tampering on 61-tick replay is caught at tick 61.
    let mut w61 = World::from_scene(base_scene.clone(), None, 42);
    w61.enable_recording(true);
    w61.step_n(60);
    // Movement happens ONLY after the tick-60 checkpoint.
    w61.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(1),
    });
    w61.step_tick();
    let mut tampered61 = w61.export_replay("ReplayTest");
    // Tamper the movement input after tick 60.
    tampered61.inputs[0].command.axis = Some([-1.0, 0.0]);
    let div_res = verify_replay(base_scene.clone(), None, &tampered61);
    assert!(!div_res.ok);
    assert_eq!(div_res.status, ReplayVerifyStatus::Diverged);
    assert_eq!(div_res.diverged_tick, Some(61));
    assert_eq!(div_res.diverged_subsystem.as_deref(), Some("transforms"));
    assert_eq!(div_res.diverged_entity.as_deref(), Some("hero"));
    assert_eq!(div_res.diverged_field.as_deref(), Some("transform"));
    assert!(div_res.diagnostic.is_some());

    // 3. Pre-step & v2 validation rejects malformed replays.
    let valid_replay = w61.export_replay("ReplayTest");

    // Wrong format
    let mut bad_fmt = valid_replay.clone();
    bad_fmt.format = "other".to_string();
    assert_eq!(
        verify_replay(base_scene.clone(), None, &bad_fmt).status,
        ReplayVerifyStatus::Invalid
    );

    // Unsupported version
    let mut bad_ver = valid_replay.clone();
    bad_ver.version = 9;
    assert_eq!(
        verify_replay(base_scene.clone(), None, &bad_ver).status,
        ReplayVerifyStatus::Invalid
    );

    // Tick rate out of range
    let mut bad_rate = valid_replay.clone();
    bad_rate.tick_rate = 0;
    assert_eq!(
        verify_replay(base_scene.clone(), None, &bad_rate).status,
        ReplayVerifyStatus::Invalid
    );

    // Wrong scene_path on world
    let mut w_wrong_path = World::from_scene(base_scene.clone(), None, 42);
    w_wrong_path.set_active_scene_path("scenes/other.scene.json");
    let mut rp_with_path = valid_replay.clone();
    rp_with_path.scene_path = Some("scenes/main.scene.json".to_string());
    assert_eq!(
        verify_replay_world(&mut w_wrong_path, &rp_with_path).status,
        ReplayVerifyStatus::Invalid
    );

    // Wrong content_hash
    let mut mod_scene = base_scene.clone();
    mod_scene.entities[1].transform.position[0] = 5.0;
    assert_eq!(
        verify_replay(mod_scene, None, &valid_replay).status,
        ReplayVerifyStatus::Invalid
    );

    // Unclosed v2 replay (checkpoint missing at total_ticks)
    let mut unclosed = valid_replay.clone();
    unclosed.checkpoints.pop();
    assert_eq!(
        verify_replay(base_scene.clone(), None, &unclosed).status,
        ReplayVerifyStatus::Invalid
    );

    // Unsorted / out-of-range inputs & player_index >= 4
    let mut unsorted = valid_replay.clone();
    unsorted.inputs.push(ReplayInputEvent {
        tick: 10,
        command: InputCommand {
            action: "jump".to_string(),
            pressed: Some(true),
            axis: None,
            frames: None,
        },
        player_index: None,
    });
    assert_eq!(
        verify_replay(base_scene.clone(), None, &unsorted).status,
        ReplayVerifyStatus::Invalid
    );

    let mut bad_player = valid_replay.clone();
    bad_player.inputs[0].player_index = Some(4);
    assert_eq!(
        verify_replay(base_scene.clone(), None, &bad_player).status,
        ReplayVerifyStatus::Invalid
    );

    // unrecorded_net_inputs == true
    let mut unrec = valid_replay.clone();
    unrec.unrecorded_net_inputs = true;
    assert_eq!(
        verify_replay(base_scene.clone(), None, &unrec).status,
        ReplayVerifyStatus::Invalid
    );

    // 4. Legacy v1 policy: Valid when closing checkpoint covers total_ticks, PartiallyVerifiedLegacy otherwise.
    let v1_valid = ReplayFile {
        format: "zulvox-replay".to_string(),
        version: 1,
        scene_name: "ReplayTest".to_string(),
        seed: 42,
        tick_rate: 60,
        total_ticks: 61,
        inputs: valid_replay.inputs.clone(),
        checkpoints: valid_replay.checkpoints.clone(),
        scene_path: None,
        content_hash: None,
        final_digest: None,
        commands: Vec::new(),
        unrecorded_net_inputs: false,
    };
    let r_v1_ok = verify_replay(base_scene.clone(), None, &v1_valid);
    assert!(r_v1_ok.ok);
    assert_eq!(r_v1_ok.status, ReplayVerifyStatus::Valid);

    let mut v1_partial = v1_valid;
    v1_partial.checkpoints.pop(); // ends at tick 60 < 61
    let r_v1_part = verify_replay(base_scene.clone(), None, &v1_partial);
    assert!(!r_v1_part.ok);
    assert_eq!(
        r_v1_part.status,
        ReplayVerifyStatus::PartiallyVerifiedLegacy
    );

    // 5. UI click + ui-reset + direct Reset command recording and replay.
    let mut w_cmd = World::from_scene(base_scene.clone(), None, 42);
    w_cmd.capture_initial_snapshot().unwrap();
    w_cmd.enable_recording(true);
    w_cmd.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(20),
    });
    w_cmd.step_n(20);
    let moved_x = w_cmd.entities["hero"].transform.position[0];
    assert!(moved_x > 0.5);

    // Trigger ui-reset via canonical dispatch_ui_click, then move again and directly reset_to_initial.
    let click_out = w_cmd.dispatch_ui_click("btn_reset", Some("ui-reset"));
    assert!(click_out.reset_performed);
    w_cmd.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([-1.0, 0.0]),
        frames: Some(15),
    });
    w_cmd.step_n(15);
    assert!(w_cmd.reset_to_initial().unwrap());
    w_cmd.step_n(5);

    let cmd_replay = w_cmd.export_replay("ReplayTest");
    assert!(cmd_replay.commands.iter().any(|c| matches!(
        c,
        ReplayCommandEvent::UiClick { node_id, action: Some(a), .. } if node_id == "btn_reset" && a == "ui-reset"
    )));
    assert!(
        cmd_replay
            .commands
            .iter()
            .any(|c| matches!(c, ReplayCommandEvent::Reset { .. }))
    );
    let cmd_res = verify_replay(base_scene, None, &cmd_replay);
    assert!(cmd_res.ok, "command replay failed: {cmd_res:?}");
    assert_eq!(cmd_res.status, ReplayVerifyStatus::Valid);
}
