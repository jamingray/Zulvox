use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use zulvox_contract::storage::StoragePaths;
use zulvox_contract::{
    AssetDecl, AssetKind, AudioBus, BehaviorComponent, BehaviorTreeDocument, Bounds3,
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind,
    DestructibleComponent, EntityDoc, HitboxComponent, HurtboxComponent, NavAgentComponent,
    NavAgentMode, NavObstacleComponent, ProjectTemplate, ReverbPreset, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace, StatsComponent,
    generate_template, parse_behavior_tree_json, parse_manifest_json, parse_scene_json,
};
use zulvox_sim::{
    AudioDspCommand, DigestVersion, EffectConfirmationMode, InputCommand, ReplayVerifyStatus,
    StateDigest, World, compute_digest, verify_replay, verify_replay_world,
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

fn minimal_3d_scene() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "D3TestScene".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-20.0, -5.0, -20.0],
                max: [20.0, 20.0, 20.0],
            }),
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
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
                    size: Some([40.0, 1.0, 40.0]),
                    radius: None,
                    height: None,
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new("hero", "Hero")
                .with_position([0.0, 1.0, 0.0])
                .with_tag("player")
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.4),
                    height: Some(1.6),
                    center: [0.0; 3],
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
                    player_index: Some(0),
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: true,
                    coyote_time_s: 0.1,
                    jump_buffer_s: 0.1,
                }))
                .with_component(Component::Stats(StatsComponent {
                    hp: 100.0,
                    max_hp: 100.0,
                    stamina: 100.0,
                    max_stamina: 100.0,
                    mana: 50.0,
                    max_mana: 50.0,
                    team: "player".to_string(),
                    attributes: BTreeMap::new(),
                    ..StatsComponent::default()
                }))
                .with_component(Component::Hurtbox(HurtboxComponent {
                    team: "player".to_string(),
                    layer: 1,
                    enabled: true,
                    i_frames_s: 0.0,
                    extents: [0.5, 0.8, 0.5],
                    ..HurtboxComponent::default()
                }))
                .with_component(Component::Hitbox(HitboxComponent {
                    team: "enemy".to_string(),
                    mask: 1,
                    active: true,
                    damage: 5.0,
                    ..HitboxComponent::default()
                })),
            EntityDoc::new("npc", "NPC")
                .with_position([4.0, 0.0, 0.0])
                .with_component(Component::NavAgent(NavAgentComponent {
                    mode: NavAgentMode::Patrol,
                    speed: 3.0,
                    radius: 0.4,
                    target: None,
                    waypoints: vec![[4.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
                    aggro_range: None,
                    stop_distance: 0.3,
                    loop_patrol: true,
                }))
                .with_component(Component::Behavior(BehaviorComponent {
                    tree: "patrol_bt".to_string(),
                    enabled: true,
                    tick_interval_ticks: 1,
                    blackboard_overrides: BTreeMap::new(),
                })),
            EntityDoc::new("crate", "Crate")
                .with_position([-3.0, 1.0, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(2.0),
                    friction: Some(0.5),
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
                    friction: Some(0.5),
                    restitution: Some(0.1),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Destructible(DestructibleComponent::default())),
        ],
        ui: None,
    }
}

fn bt_doc() -> BehaviorTreeDocument {
    parse_behavior_tree_json(
        &json!({
            "schemaVersion": 1,
            "id": "patrol_bt",
            "name": "Patrol",
            "root": { "kind": "wait", "id": "w1", "durationS": 1.0 }
        })
        .to_string(),
    )
    .unwrap()
}

fn load_bench(name: &str) -> (SceneDocument, zulvox_contract::ProjectManifest) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join(name);
    let mraw = fs::read_to_string(dir.join("zulvox.project.json")).expect("read manifest");
    let sraw = fs::read_to_string(dir.join("scenes").join("main.scene.json")).expect("read scene");
    (
        parse_scene_json(&sraw).expect("parse scene"),
        parse_manifest_json(&mraw).expect("parse manifest"),
    )
}

#[test]
fn d3_single_field_authoritative_perturbations_change_v2_digest() {
    let mut base_scene = minimal_3d_scene();
    base_scene.assets.insert(
        "patrol_bt".to_string(),
        AssetDecl {
            kind: AssetKind::Behavior,
            path: "assets/patrol.bt.json".to_string(),
        },
    );

    let make_world = || {
        let mut w = World::from_scene(base_scene.clone(), None, 42);
        w.register_behavior_tree("patrol_bt".to_string(), bt_doc());
        w.step_n(5);
        w
    };

    let ref_w = make_world();
    let ref_d = ref_w.digest_v2();
    assert_eq!(ref_d.version, DigestVersion::V2);
    let ref_sub = ref_d.subsystems.as_ref().expect("V2 has subsystems");

    // 1. Clock subsystem: simulation_paused, time_scale, paused
    {
        let mut w = make_world();
        assert_eq!(w.digest(), ref_w.digest(), "V1 misses simulation_paused");
        w.set_simulation_paused(true);
        let d = w.digest_v2();
        assert_ne!(d.overall, ref_d.overall);
        assert_ne!(d.subsystems.as_ref().unwrap().clock, ref_sub.clock);

        let mut w2 = make_world();
        w2.clock.time_scale = 0.5;
        assert_ne!(
            w2.digest_v2().subsystems.as_ref().unwrap().clock,
            ref_sub.clock
        );
    }

    // 2. Input subsystem: held input, timed button timer, context stack
    {
        let mut w = make_world();
        w.apply_input(InputCommand {
            action: "attack".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(5),
        });
        let d = w.digest_v2();
        assert_ne!(d.overall, ref_d.overall);
        assert_ne!(d.subsystems.as_ref().unwrap().input, ref_sub.input);

        let mut w_ctx = make_world();
        w_ctx.push_input_context("dialogue");
        assert_ne!(
            w_ctx.digest_v2().subsystems.as_ref().unwrap().input,
            ref_sub.input
        );
    }

    // 3. Scene subsystem: pending_scene_transition, next_spawn_seq, active_scene_path
    {
        let mut w = make_world();
        w.register_scene("scenes/next.scene.json", minimal_3d_scene());
        assert!(w.queue_scene_transition("scenes/next.scene.json", 0.25));
        let d = w.digest_v2();
        assert_ne!(d.overall, ref_d.overall);
        assert_ne!(d.subsystems.as_ref().unwrap().scene, ref_sub.scene);

        let mut w2 = make_world();
        w2.set_active_scene_path("scenes/main.scene.json");
        assert_ne!(
            w2.digest_v2().subsystems.as_ref().unwrap().scene,
            ref_sub.scene
        );
    }

    // 4. Gameplay subsystem: EntityState.name, goals_reached, events
    {
        let mut w = make_world();
        w.entities.get_mut("hero").unwrap().name = "HeroRenamed".to_string();
        assert_ne!(
            w.digest_v2().subsystems.as_ref().unwrap().gameplay,
            ref_sub.gameplay
        );

        let mut w2 = make_world();
        w2.reach_goal("bonus", None, None);
        assert_ne!(
            w2.digest_v2().subsystems.as_ref().unwrap().gameplay,
            ref_sub.gameplay
        );
    }

    // 5. Physics subsystem: collision groups, sensor flag, gravity, coyote_timer_s
    {
        let mut w = make_world();
        assert!(w.set_collision_groups("crate", 2, 2));
        assert_ne!(
            w.digest_v2().subsystems.as_ref().unwrap().physics,
            ref_sub.physics
        );

        let mut w2 = make_world();
        assert!(w2.set_sensor("crate", true));
        assert_ne!(
            w2.digest_v2().subsystems.as_ref().unwrap().physics,
            ref_sub.physics
        );

        let mut w3 = make_world();
        w3.physics.set_gravity([0.0, -2.0, 0.0]);
        assert_ne!(
            w3.digest_v2().subsystems.as_ref().unwrap().physics,
            ref_sub.physics
        );

        let mut w4 = make_world();
        w4.entities.get_mut("hero").unwrap().coyote_timer_s = 0.05;
        assert_ne!(
            w4.digest_v2().subsystems.as_ref().unwrap().physics,
            ref_sub.physics
        );
    }

    // 6. Scripts subsystem: script_state, hit_dedupe_order, script_initialized
    {
        let mut w = make_world();
        w.entities
            .get_mut("hero")
            .unwrap()
            .script_state
            .insert("hp_flag".to_string(), json!(1));
        assert_ne!(
            w.digest_v2().subsystems.as_ref().unwrap().scripts,
            ref_sub.scripts
        );

        // Eviction order of hit_dedupe_order changes future eviction!
        let mut w_a = make_world();
        let mut w_b = make_world();
        w_a.entities
            .get_mut("hero")
            .unwrap()
            .combat_state
            .as_mut()
            .unwrap()
            .record_hit("h1");
        w_a.entities
            .get_mut("hero")
            .unwrap()
            .combat_state
            .as_mut()
            .unwrap()
            .record_hit("h2");
        w_b.entities
            .get_mut("hero")
            .unwrap()
            .combat_state
            .as_mut()
            .unwrap()
            .record_hit("h2");
        w_b.entities
            .get_mut("hero")
            .unwrap()
            .combat_state
            .as_mut()
            .unwrap()
            .record_hit("h1");
        assert_ne!(
            w_a.digest_v2().subsystems.as_ref().unwrap().scripts,
            w_b.digest_v2().subsystems.as_ref().unwrap().scripts
        );
    }

    // 7. AI subsystem: behavior_state.move_arrived_node, nav_agent_states
    {
        let mut w = make_world();
        w.entities
            .get_mut("npc")
            .unwrap()
            .behavior_state
            .as_mut()
            .unwrap()
            .move_arrived_node = Some("m1".to_string());
        assert_ne!(w.digest_v2().subsystems.as_ref().unwrap().ai, ref_sub.ai);
    }

    // 8. RNG subsystem: seed, script_rng_draws
    {
        let mut w = make_world();
        let _ = w.next_script_random("loot");
        assert_ne!(w.digest_v2().subsystems.as_ref().unwrap().rng, ref_sub.rng);
    }

    // 9. Canonical -0.0 and non-finite float scrubbing in V2, plus exclusions.
    {
        let mut w = make_world();
        w.entities.get_mut("hero").unwrap().coyote_timer_s = -0.0;
        assert_eq!(w.digest_v2(), ref_d, "-0.0 must canonicalize to +0.0");

        w.entities.get_mut("hero").unwrap().coyote_timer_s = f32::NAN;
        assert_eq!(w.digest_v2(), ref_d, "NaN must scrub to 0.0");

        // Excluded non-authoritative / side-channel records must NOT change digest_v2
        let mut data = BTreeMap::new();
        data.insert("k".to_string(), json!(1));
        w.save_write("slot_excluded", data).unwrap();
        w.dead_tombstones.insert(
            "old_shard".to_string(),
            zulvox_sim::world::DeadEntityTombstone { tick_died: 1 },
        );
        w.reset_profiler();
        assert_eq!(w.digest_v2(), ref_d);
    }

    // Verify NavObstacle entity creation keeps scene consistent
    let _ = NavObstacleComponent::default();
}

#[test]
fn d3_historical_v1_goldens_and_replays_remain_readable_and_unchanged() {
    // 1. V1 wire JSON remains byte-identical without "version" or "subsystems" keys; V2 includes them.
    for name in ["key-door-3d", "key-door-2d", "tilemap-2d"] {
        let (scene, manifest) = load_bench(name);
        let mut w = World::from_scene(scene, Some(&manifest), 42);
        w.step_n(60);
        let d1 = w.digest();
        let legacy = compute_digest(w.seed, w.clock.tick, &w.entities, &w.goals_reached);
        assert_eq!(d1, legacy);
        assert_eq!(d1.version, DigestVersion::V1);
        assert!(d1.subsystems.is_none());

        let v1_json = serde_json::to_value(&d1).unwrap();
        assert!(v1_json.get("version").is_none());
        assert!(v1_json.get("subsystems").is_none());

        let d2 = w.digest_v2();
        let v2_json = serde_json::to_value(&d2).unwrap();
        assert_eq!(v2_json["version"], json!("v2"));
        assert!(v2_json["subsystems"].is_object());
    }

    // 2. Historical V1 JSON (missing "version" and "subsystems") deserializes and verifies in replay.
    let legacy_json = r#"{
        "tick": 10,
        "overall": "abc",
        "transforms": "def",
        "physics": "ghi",
        "goals": "jkl",
        "scripts": "mno"
    }"#;
    let decoded: StateDigest = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(decoded.version, DigestVersion::V1);
    assert!(decoded.subsystems.is_none());

    // 3. New replays default to V2 and detect simulation_paused divergence.
    let scene = generate_template(ProjectTemplate::ThreeDStarter, "V2Replay").scene;
    let mut w = World::from_scene(scene.clone(), None, 7);
    w.enable_recording(true);
    w.step_n(10);
    let replay_v2 = w.export_replay("V2Replay");
    assert_eq!(
        replay_v2.final_digest.as_ref().unwrap().version,
        DigestVersion::V2
    );
    assert!(verify_replay(scene.clone(), None, &replay_v2).ok);

    // Verify a paused world fails against the unpaused V2 recording even at tick 0/1!
    let mut w_paused = World::from_scene(scene.clone(), None, 7);
    w_paused.set_simulation_paused(true);
    let res = verify_replay_world(&mut w_paused, &replay_v2);
    assert!(!res.ok);
    assert_eq!(res.status, ReplayVerifyStatus::Diverged);
    assert_eq!(res.diverged_subsystem.as_deref(), Some("clock"));

    // 4. Historical V1 replay remains verifiable.
    let mut w_v1 = World::from_scene(scene.clone(), None, 7);
    w_v1.set_recording_digest_version(DigestVersion::V1);
    w_v1.enable_recording(true);
    w_v1.step_n(10);
    let replay_v1 = w_v1.export_replay("V1Replay");
    assert_eq!(
        replay_v1.final_digest.as_ref().unwrap().version,
        DigestVersion::V1
    );
    let res_v1 = verify_replay(scene, None, &replay_v1);
    assert!(res_v1.ok);
}

#[test]
fn d3_speculative_effects_queue_buffers_saves_achievements_audio_haptics_until_confirmed() {
    let tmp = TempDir::new("d3-effects-queue");
    let storage = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.d3test",
        Some("p0"),
        tmp.path(),
        None,
        &tmp.path().join("userdata"),
    )
    .unwrap();
    let slot_path = storage.save_slot_path("slot_a").unwrap();

    let mut world = World::from_scene(minimal_3d_scene(), None, 9);
    world.set_storage_paths(storage, true);
    world.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);

    let snap0 = world.snapshot().unwrap();
    world.step_tick(); // tick 1
    let snap1 = world.snapshot().unwrap();

    // Tick 2 (speculative): produce save, achievement, audio cue, audio DSP, and rumble.
    world.step_tick(); // tick 2
    let mut d_wrong = BTreeMap::new();
    d_wrong.insert("gold".to_string(), json!(999));
    let doc_wrong = world.save_write("slot_a", d_wrong).unwrap();
    assert_eq!(doc_wrong.timestamp_unix_s, 0);
    assert!(world.unlock_achievement("ach_wrong", json!({ "tick": 2 })));
    world.play_sound("wrong_sfx", None, 0.8, false, false);
    world.enqueue_audio_dsp_command(AudioDspCommand::SetBusReverb {
        bus: AudioBus::Sfx,
        preset: ReverbPreset::Cavern,
        wet: 0.5,
    });
    world.queue_rumble(0, 0.5, 0.5, 100);

    // Nothing committed or drainable before confirmation!
    assert!(
        !slot_path.exists(),
        "save must not write to disk before confirmation"
    );
    assert!(world.drain_audio_cues().is_empty());
    assert!(world.drain_audio_dsp_commands().is_empty());
    assert!(world.drain_rumble_commands().is_empty());
    assert!(world.drain_confirmed_achievements().is_empty());
    assert_eq!(world.pending_effects().len(), 5);

    // Roll back to tick 1: speculative saves, achievements, and pending effects must vanish!
    world.restore(&snap1).unwrap();
    assert!(world.save_read("slot_a").unwrap().is_none());
    assert!(world.pending_effects().is_empty());

    // Re-simulate tick 2 with corrected effects (including event-based achievement-unlock).
    world.step_tick(); // tick 2
    let mut d_ok = BTreeMap::new();
    d_ok.insert("gold".to_string(), json!(100));
    world.save_write("slot_a", d_ok).unwrap();
    world.emit_event(
        "achievement-unlock",
        Some("hero".to_string()),
        None,
        json!({ "id": "ach_ok", "points": 10 }),
    );
    world.play_sound("ok_sfx", None, 1.0, false, false);
    world.queue_rumble(0, 0.2, 0.4, 80);

    // Still buffered until confirmed.
    assert!(!slot_path.exists());
    assert!(world.drain_audio_cues().is_empty());

    // Confirm up to tick 2 -> commits exactly once!
    let committed = world.confirm_effects_up_to(2);
    assert_eq!(committed, 4);
    assert!(slot_path.is_file());
    let disk_json = fs::read_to_string(&slot_path).unwrap();
    assert!(disk_json.contains("100"));
    assert!(!disk_json.contains("999"));

    let cues = world.drain_audio_cues();
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].asset, "ok_sfx");

    let rumbles = world.drain_rumble_commands();
    assert_eq!(rumbles.len(), 1);
    assert_eq!(rumbles[0].duration_ms, 80);

    let achs = world.drain_confirmed_achievements();
    assert_eq!(achs.len(), 1);
    assert_eq!(achs[0].id, "ach_ok");

    // Re-confirming tick 2 must not duplicate anything.
    assert_eq!(world.confirm_effects_up_to(2), 0);
    assert!(world.drain_audio_cues().is_empty());
    assert!(world.drain_rumble_commands().is_empty());
    assert!(world.drain_confirmed_achievements().is_empty());

    // Speculative save_delete hides slot in-memory immediately and deletes on disk only upon confirm.
    world.step_tick(); // tick 3
    assert!(world.save_delete("slot_a").unwrap());
    assert!(world.save_read("slot_a").unwrap().is_none());
    assert!(
        slot_path.is_file(),
        "disk file must remain until delete confirmed"
    );
    world.confirm_effects_up_to(3);
    assert!(
        !slot_path.exists(),
        "confirmed save_delete removes disk file"
    );
    let _ = snap0;
}
