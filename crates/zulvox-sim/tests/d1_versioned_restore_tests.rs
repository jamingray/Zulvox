use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::json;
use zulvox_contract::{
    AssetDecl, AssetKind, Bounds3, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, EntityDoc, InputActionDecl, InputActionKind,
    InputMapConfig, NavAgentComponent, NavAgentMode, NavObstacleComponent, ProjectKind,
    ProjectManifest, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, ScriptComponent, SpriteAnimatorComponent, SpriteComponent, parse_scene_json,
};
use zulvox_sim::{
    InputCommand, SNAPSHOT_VERSION_V1, SNAPSHOT_VERSION_V2, ScriptEngine, ScriptEngineFactory,
    ScriptReloadResult, ScriptStats, SimError, SimEvent, World, WorldSnapshot,
};

struct DeterministicSceneLogicEngine {
    reset_calls: usize,
    restored_calls: usize,
    fail_on_restore: bool,
}

impl DeterministicSceneLogicEngine {
    fn new(fail_on_restore: bool) -> Self {
        Self {
            reset_calls: 0,
            restored_calls: 0,
            fail_on_restore,
        }
    }
}

impl ScriptEngine for DeterministicSceneLogicEngine {
    fn init_world(&mut self, world: &mut World) -> Result<(), String> {
        let mut ids: Vec<String> = world
            .entities
            .iter()
            .filter(|(_, e)| e.alive && e.components.contains_key("script"))
            .map(|(id, _)| id.clone())
            .collect();
        ids.sort();
        for id in ids {
            if world.script_initialized.insert(id.clone()) {
                let scene_name = world.scene.meta.name.clone();
                if let Some(ent) = world.entities.get_mut(&id) {
                    ent.script_state
                        .insert("scene".to_string(), json!(scene_name));
                    ent.script_state.insert("counter".to_string(), json!(0));
                }
            }
        }
        Ok(())
    }

    fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
        let ids: Vec<String> = world
            .entities
            .iter()
            .filter(|(_, e)| e.alive && e.components.contains_key("script"))
            .map(|(id, _)| id.clone())
            .collect();
        for id in ids {
            let scene_name = world.scene.meta.name.clone();
            let hit = world.raycast([0.0, 1.5, 0.0], [1.0, 0.0, 0.0], 30.0, Some(&id));
            let terrain_h = world.sample_terrain_height(2.0, 2.0);
            let boost_triggered = world.input_is_triggered(0, "boost");
            let cur_count = world
                .entities
                .get(&id)
                .and_then(|e| e.script_state.get("counter"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                + 1;
            if let Some(ent) = world.entities.get_mut(&id) {
                ent.script_state
                    .insert("counter".to_string(), json!(cur_count));
                ent.script_state
                    .insert("scene".to_string(), json!(scene_name.clone()));
                ent.script_state.insert(
                    "hitDist".to_string(),
                    json!(hit.as_ref().map(|h| h.distance)),
                );
                ent.script_state
                    .insert("terrainH".to_string(), json!(terrain_h));
                ent.script_state
                    .insert("boost".to_string(), json!(boost_triggered));
            }
            if cur_count.is_multiple_of(50) {
                world.emit_event(
                    "script-pulse",
                    Some(id.clone()),
                    None,
                    json!({
                        "scene": scene_name,
                        "count": cur_count,
                        "terrainH": terrain_h,
                        "hitEntity": hit.map(|h| h.entity_id),
                    }),
                );
            }
            if id == "director_a" && scene_name == "SceneA" && cur_count == 350 {
                let _ = world.queue_scene_transition("scenes/scene_c.scene.json", 0.0);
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
            reloaded_entities: vec![],
            preserved_state_count: 0,
            errors: vec![],
        }
    }

    fn on_world_restored(&mut self, _world: &mut World) -> Result<(), String> {
        if self.fail_on_restore {
            return Err("simulated script restore failure".to_string());
        }
        self.restored_calls += 1;
        Ok(())
    }

    fn on_world_reset(&mut self, world: &mut World) -> Result<(), String> {
        self.reset_calls += 1;
        if let Some(ent) = world.entities.get_mut("director_a") {
            ent.script_state.insert("wasReset".to_string(), json!(true));
        }
        Ok(())
    }

    fn stats(&self) -> ScriptStats {
        ScriptStats::default()
    }
}

struct TestScriptFactory;

impl ScriptEngineFactory for TestScriptFactory {
    fn create_engine(&self, _project_root: Option<&Path>) -> Result<Box<dyn ScriptEngine>, String> {
        Ok(Box::new(DeterministicSceneLogicEngine::new(false)))
    }
}

fn make_scene_a() -> SceneDocument {
    let mut actions = BTreeMap::new();
    actions.insert(
        "move".to_string(),
        InputActionDecl {
            kind: InputActionKind::Axis2,
            keys: vec![],
            mouse: None,
            gamepad: None,
        },
    );
    actions.insert(
        "boost".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["KeyE".to_string()],
            mouse: None,
            gamepad: None,
        },
    );
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), actions);

    let mut action_triggers = BTreeMap::new();
    action_triggers.insert(
        "boost".to_string(),
        zulvox_contract::InputActionTrigger {
            kind: zulvox_contract::InputTriggerKind::Press,
            hold_s: None,
            window_s: None,
            chord_with: None,
        },
    );

    let mut assets = BTreeMap::new();
    assets.insert(
        "hero_sheet".to_string(),
        AssetDecl {
            kind: AssetKind::SpriteSheet,
            path: "assets/hero.spritesheet.json".to_string(),
        },
    );

    let terrain_comp: zulvox_contract::TerrainComponent = serde_json::from_value(json!({
        "width": 16,
        "depth": 16,
        "size": [32.0, 32.0],
        "heightScale": 4.0,
        "seed": 7,
        "ops": [{ "op": "fbm", "octaves": 3, "frequency": 0.08, "amplitude": 0.6, "lacunarity": 2.0, "gain": 0.5 }]
    }))
    .unwrap();

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "SceneA".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-40.0, -20.0, -40.0],
                max: [40.0, 40.0, 40.0],
            }),
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: Some(InputMapConfig {
                default_context: "gameplay".to_string(),
                contexts,
                action_triggers,
            }),
            budgets: None,
            multiplayer: None,
        },
        assets,
        entities: vec![
            EntityDoc::new("terrain_a", "TerrainA")
                .with_position([0.0, 0.0, 0.0])
                .with_component(Component::Terrain(terrain_comp)),
            EntityDoc::new("wall_a", "WallA")
                .with_position([8.0, 2.0, 0.0])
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
                    size: Some([1.0, 4.0, 4.0]),
                    radius: None,
                    height: None,
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::NavObstacle(NavObstacleComponent {
                    extents: [0.5, 2.0, 2.0],
                    carve: true,
                    enabled: true,
                    ..NavObstacleComponent::default()
                })),
            EntityDoc::new("runner_a", "RunnerA")
                .with_position([0.0, 2.0, 0.0])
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
                    speed: 5.0,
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
                    coyote_time_s: 0.2,
                    jump_buffer_s: 0.2,
                }))
                .with_component(Component::NavAgent(NavAgentComponent {
                    mode: NavAgentMode::Patrol,
                    speed: 3.0,
                    radius: 0.45,
                    target: None,
                    waypoints: vec![[0.0, 1.0, 0.0], [12.0, 1.0, 0.0]],
                    aggro_range: None,
                    stop_distance: 0.5,
                    loop_patrol: true,
                })),
            EntityDoc::new("director_a", "DirectorA")
                .with_position([0.0, 0.0, 0.0])
                .with_component(Component::Script(ScriptComponent {
                    module: "scripts/director_a.ts".to_string(),
                    props: BTreeMap::new(),
                    run_while_paused: false,
                })),
        ],
        ui: None,
    }
}

fn make_scene_b_2d() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "SceneB2D".to_string(),
            space: SceneSpace::TwoD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-30.0, -30.0, -5.0],
                max: [30.0, 30.0, 5.0],
            }),
            gravity: Some([0.0, -18.0, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new("floor_b", "FloorB")
                .with_position([0.0, -2.0, 0.0])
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
                    size: Some([40.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new("crate_b", "CrateB")
                .with_position([0.0, 4.0, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(1.0),
                    friction: Some(0.4),
                    restitution: Some(0.2),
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
                    friction: Some(0.4),
                    restitution: Some(0.2),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
        ],
        ui: None,
    }
}

fn make_scene_c_3d() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "SceneC".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-30.0, -10.0, -30.0],
                max: [30.0, 30.0, 30.0],
            }),
            gravity: Some([0.0, -5.0, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new("beacon_c", "BeaconC")
                .with_position([4.0, 2.0, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(1.0),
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
        ],
        ui: None,
    }
}

#[test]
fn d1_scene_a_to_b_restore_a_matches_uninterrupted_600_ticks() {
    let mut uninterrupted = World::from_scene(make_scene_a(), None, 99);
    uninterrupted.set_active_scene_path("scenes/scene_a.scene.json");
    uninterrupted.register_scene("scenes/scene_a.scene.json", make_scene_a());
    uninterrupted.register_scene("scenes/scene_b.scene.json", make_scene_b_2d());
    uninterrupted.register_scene("scenes/scene_c.scene.json", make_scene_c_3d());
    uninterrupted
        .attach_script_engine(Box::new(DeterministicSceneLogicEngine::new(false)))
        .unwrap();

    let mut restored_world = World::from_scene(make_scene_a(), None, 99);
    restored_world.set_active_scene_path("scenes/scene_a.scene.json");
    restored_world.register_scene("scenes/scene_a.scene.json", make_scene_a());
    restored_world.register_scene("scenes/scene_b.scene.json", make_scene_b_2d());
    restored_world.register_scene("scenes/scene_c.scene.json", make_scene_c_3d());
    restored_world
        .attach_script_engine(Box::new(DeterministicSceneLogicEngine::new(false)))
        .unwrap();

    uninterrupted.step_n(50);
    restored_world.step_n(50);

    let snap_a = restored_world.snapshot().expect("v2 snapshot");
    assert_eq!(snap_a.snapshot_version, SNAPSHOT_VERSION_V2);
    assert!(snap_a.content_revision.is_some());
    assert!(snap_a.active_scene.is_some());
    // O(1) Arc sharing when cloning snapshot for rollback history.
    let snap_a_clone = snap_a.clone();
    assert!(Arc::ptr_eq(
        snap_a.active_scene.as_ref().unwrap(),
        snap_a_clone.active_scene.as_ref().unwrap()
    ));

    // Transition second world A (3D) -> B (2D), mutate saves & step 40 ticks, then restore A!
    assert!(restored_world.queue_scene_transition("scenes/scene_b.scene.json", 0.0));
    restored_world.step_n(40);
    assert_eq!(restored_world.scene.meta.name, "SceneB2D");
    assert_eq!(restored_world.scene.meta.space, SceneSpace::TwoD);
    let mut b_save = BTreeMap::new();
    b_save.insert("leaked".to_string(), json!(true));
    restored_world.save_write("slot_b", b_save).unwrap();

    restored_world
        .restore(&snap_a)
        .expect("restore A from 2D scene B");
    assert_eq!(restored_world.scene.meta.name, "SceneA");
    assert_eq!(restored_world.scene.meta.space, SceneSpace::ThreeD);
    assert!(
        restored_world.save_read("slot_b").unwrap().is_none(),
        "speculative in_memory_saves from B must not leak across restore"
    );

    // Run 600 subsequent ticks on both worlds with inputs, raycasts, nav paths, terrain & script events,
    // including the scripted A -> C transition at counter == 350!
    for step_idx in 0..600u64 {
        if step_idx % 30 == 5 {
            for w in [&mut uninterrupted, &mut restored_world] {
                w.apply_input(InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([0.4, 0.2]),
                    frames: Some(10),
                });
                w.apply_input(InputCommand {
                    action: "boost".to_string(),
                    pressed: Some(true),
                    axis: None,
                    frames: Some(1),
                });
            }
        }
        let seq_before_u = uninterrupted.latest_event_seq();
        let seq_before_r = restored_world.latest_event_seq();
        uninterrupted.step_tick();
        restored_world.step_tick();

        assert_eq!(
            uninterrupted.digest(),
            restored_world.digest(),
            "digest mismatch at subsequent tick {step_idx} (world tick {})",
            uninterrupted.clock.tick
        );
        assert_eq!(
            uninterrupted.scene.meta.name,
            restored_world.scene.meta.name
        );
        assert_eq!(
            uninterrupted.raycast([0.0, 1.5, 0.0], [1.0, 0.0, 0.0], 30.0, Some("runner_a")),
            restored_world.raycast([0.0, 1.5, 0.0], [1.0, 0.0, 0.0], 30.0, Some("runner_a"))
        );
        assert_eq!(
            uninterrupted.sample_terrain_height(2.0, 2.0),
            restored_world.sample_terrain_height(2.0, 2.0)
        );
        assert_eq!(
            uninterrupted.events_since(seq_before_u, None, 64),
            restored_world.events_since(seq_before_r, None, 64)
        );
        if step_idx % 25 == 0 {
            assert_eq!(
                uninterrupted.find_nav_path([0.0, 1.0, 0.0], [12.0, 1.0, 0.0], 0.45),
                restored_world.find_nav_path([0.0, 1.0, 0.0], [12.0, 1.0, 0.0], 0.45)
            );
        }
    }
    assert_eq!(restored_world.scene.meta.name, "SceneC");
}

#[test]
fn d1_cross_dimension_2d_3d_restore_and_reset_to_initial_from_other_scene() {
    let mut w = World::from_scene(make_scene_a(), None, 12);
    w.set_active_scene_path("scenes/scene_a.scene.json");
    w.register_scene("scenes/scene_a.scene.json", make_scene_a());
    w.register_scene("scenes/scene_b.scene.json", make_scene_b_2d());
    w.attach_script_engine(Box::new(DeterministicSceneLogicEngine::new(false)))
        .unwrap();
    w.capture_initial_snapshot().unwrap();
    let initial_digest = w.digest();

    // Transition 3D SceneA -> 2D SceneB
    assert!(w.queue_scene_transition("scenes/scene_b.scene.json", 0.0));
    w.step_n(20);
    assert_eq!(w.scene.meta.space, SceneSpace::TwoD);
    assert_eq!(w.scene.meta.name, "SceneB2D");
    assert!(w.terrain_grids.is_empty());
    let snap_2d = w.snapshot().unwrap();

    // Reset back to initial 3D SceneA from 2D SceneB!
    assert!(w.reset_to_initial().unwrap());
    assert_eq!(w.scene.meta.space, SceneSpace::ThreeD);
    assert_eq!(w.scene.meta.name, "SceneA");
    assert_eq!(w.clock.tick, 0);
    assert!(w.terrain_grids.contains_key("terrain_a"));
    assert_eq!(
        w.entities["director_a"].script_state.get("wasReset"),
        Some(&json!(true))
    );
    // Clearing script reset marker check: core digest matches initial digest.
    assert_eq!(w.digest().transforms, initial_digest.transforms);
    assert_eq!(w.digest().physics, initial_digest.physics);

    // Cross-dimension restore 3D -> 2D!
    w.restore(&snap_2d)
        .expect("restore 2D snapshot into 3D world");
    assert_eq!(w.scene.meta.space, SceneSpace::TwoD);
    assert_eq!(w.scene.meta.name, "SceneB2D");
    assert_eq!(w.clock.tick, 20);
    assert!(w.entities.contains_key("crate_b"));
    assert!(w.terrain_grids.is_empty());
}

#[test]
fn d1_missing_or_incompatible_content_rejects_without_mutating_live_world() {
    let tmp = std::env::temp_dir().join(format!(
        "zulvox-d1-reject-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("assets")).unwrap();
    fs::create_dir_all(tmp.join("scripts")).unwrap();

    let sheet_path = tmp.join("assets/hero.spritesheet.json");
    let sheet_json = serde_json::to_string_pretty(&json!({
        "schemaVersion": 1,
        "id": "hero_sheet",
        "name": "Hero Sheet",
        "texture": "builtin:pixel",
        "sheetWidth": 32,
        "sheetHeight": 16,
        "frameWidth": 16,
        "frameHeight": 16,
        "columns": 2,
        "rows": 1,
        "clips": [{ "name": "idle", "frames": [0], "fps": 4.0, "loop": true }]
    }))
    .unwrap();
    fs::write(&sheet_path, &sheet_json).unwrap();
    let script_path = tmp.join("scripts/director_a.ts");
    fs::write(&script_path, "export function update(ctx: any) {}\n").unwrap();

    let mut world_a = World::from_scene(make_scene_a(), None, 5);
    world_a.load_project_content(&tmp).unwrap();
    world_a.step_n(12);
    let snap_a = world_a.snapshot().unwrap();
    assert_eq!(snap_a.snapshot_version, SNAPSHOT_VERSION_V2);
    assert!(snap_a.asset_refs["hero_sheet"].sha256.is_some());

    // Live world B with project_root set.
    let mut live_b = World::from_scene(make_scene_b_2d(), None, 88);
    live_b.set_project_save_root(Some(tmp.clone()), false);
    live_b.step_n(15);
    let b_digest = live_b.digest();
    let b_tick = live_b.clock.tick;

    // 1. Unsupported snapshot_version (0 and 99).
    let mut bad_ver = snap_a.clone();
    bad_ver.snapshot_version = 99;
    assert!(matches!(
        live_b.restore(&bad_ver),
        Err(SimError::IncompatibleSnapshot(_))
    ));
    bad_ver.snapshot_version = 0;
    assert!(matches!(
        live_b.restore(&bad_ver),
        Err(SimError::IncompatibleSnapshot(_))
    ));

    // 2. Missing active_scene in v2.
    let mut missing_scene = snap_a.clone();
    missing_scene.active_scene = None;
    assert!(matches!(
        live_b.restore(&missing_scene),
        Err(SimError::IncompatibleSnapshot(_))
    ));

    // 3. physics.space != active_scene.meta.space.
    let mut space_mismatch = snap_a.clone();
    space_mismatch.physics.space = SceneSpace::TwoD;
    assert!(matches!(
        live_b.restore(&space_mismatch),
        Err(SimError::IncompatibleSnapshot(_))
    ));

    // 4. Tampered content_revision.
    let mut tampered = snap_a.clone();
    tampered.content_revision = Some("deadbeef".to_string());
    assert!(matches!(
        live_b.restore(&tampered),
        Err(SimError::SnapshotRejected(_))
    ));

    // 5. Missing asset on disk -> ContentMissing.
    fs::remove_file(&sheet_path).unwrap();
    assert!(matches!(
        live_b.restore(&snap_a),
        Err(SimError::ContentMissing(_))
    ));

    // 6. Modified asset hash on disk -> IncompatibleSnapshot.
    fs::write(&sheet_path, "{}").unwrap();
    assert!(matches!(
        live_b.restore(&snap_a),
        Err(SimError::IncompatibleSnapshot(_))
    ));
    fs::write(&sheet_path, &sheet_json).unwrap();

    // 7. Missing script module on disk -> ContentMissing.
    fs::remove_file(&script_path).unwrap();
    assert!(matches!(
        live_b.restore(&snap_a),
        Err(SimError::ContentMissing(_))
    ));
    fs::write(&script_path, "export function update(ctx: any) {}\n").unwrap();

    // 8. Script engine failure on restore leaves prior live world untouched!
    let mut fail_world = World::from_scene(make_scene_b_2d(), None, 88);
    fail_world
        .attach_script_engine(Box::new(DeterministicSceneLogicEngine::new(true)))
        .unwrap();
    fail_world.step_n(15);
    let fail_digest = fail_world.digest();
    assert!(matches!(
        fail_world.restore(&snap_a),
        Err(SimError::Script(_))
    ));
    assert_eq!(fail_world.scene.meta.name, "SceneB2D");
    assert_eq!(fail_world.digest(), fail_digest);

    // Verify live_b is completely untouched across all rejected restores!
    assert_eq!(live_b.clock.tick, b_tick);
    assert_eq!(live_b.digest(), b_digest);
    assert_eq!(live_b.scene.meta.name, "SceneB2D");
    assert_eq!(live_b.scene.meta.space, SceneSpace::TwoD);

    // 9. Legacy v1 JSON snapshot deserializes cleanly with snapshot_version == 1 and restores into matching space!
    let mut v1_val = serde_json::to_value(live_b.snapshot().unwrap()).unwrap();
    let obj = v1_val.as_object_mut().unwrap();
    obj.remove("snapshotVersion");
    obj.remove("contentRevision");
    obj.remove("activeScene");
    obj.remove("subsceneInstances");
    obj.remove("sessionConfig");
    obj.remove("assetRefs");
    obj.remove("inMemorySaves");
    let v1_snap: WorldSnapshot = serde_json::from_value(v1_val).unwrap();
    assert_eq!(v1_snap.snapshot_version, SNAPSHOT_VERSION_V1);
    assert!(v1_snap.active_scene.is_none());
    live_b.step_n(10);
    live_b.restore(&v1_snap).expect("v1 legacy restore");
    assert_eq!(live_b.clock.tick, b_tick);
    assert_eq!(live_b.digest(), b_digest);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn d1_derived_terrain_input_map_nav_catalogs_rebuild_identically() {
    let tmp = std::env::temp_dir().join(format!(
        "zulvox-d1-derived-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("assets")).unwrap();
    fs::create_dir_all(tmp.join("scenes")).unwrap();
    fs::create_dir_all(tmp.join("scripts")).unwrap();

    fs::write(
        tmp.join("assets/hero.spritesheet.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "id": "hero_sheet",
            "name": "Hero Sheet",
            "texture": "builtin:pixel",
            "sheetWidth": 32,
            "sheetHeight": 16,
            "frameWidth": 16,
            "frameHeight": 16,
            "columns": 2,
            "rows": 1,
            "clips": [{ "name": "idle", "frames": [0], "fps": 4.0, "loop": true }]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        tmp.join("assets/items.items.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "id": "items_db",
            "name": "Items DB",
            "items": [{ "id": "potion", "nameKey": "item.potion", "maxStack": 10 }]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        tmp.join("assets/sub.dlg.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "id": "sub_dlg",
            "name": "Sub Dialogue",
            "entryNode": "start",
            "nodes": [{ "id": "start", "speakerKey": "npc.guide", "lineKey": "dlg.hi", "end": true }]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        tmp.join("scripts/director_a.ts"),
        "export function update() {}\n",
    )
    .unwrap();

    let sub_scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "Sub", "space": "3d" },
            "assets": {
                "hero_sheet": { "kind": "spritesheet", "path": "assets/hero.spritesheet.json" },
                "sub_dlg": { "kind": "dialogue", "path": "assets/sub.dlg.json" }
            },
            "entities": [
                {
                    "id": "npc",
                    "name": "Npc",
                    "components": {
                        "sprite": { "asset": "builtin:pixel" },
                        "spriteAnimator": { "sheet": "hero_sheet", "clip": "idle", "playing": true }
                    }
                }
            ]
        }"#,
    )
    .unwrap();
    fs::write(
        tmp.join("scenes/sub.scene.json"),
        serde_json::to_string_pretty(&sub_scene).unwrap(),
    )
    .unwrap();

    let mut scene_a = make_scene_a();
    scene_a.assets.insert(
        "items_db".to_string(),
        AssetDecl {
            kind: AssetKind::Items,
            path: "assets/items.items.json".to_string(),
        },
    );
    scene_a.entities.push(
        EntityDoc::new("hero_sprite", "HeroSprite")
            .with_component(Component::Sprite(SpriteComponent::default()))
            .with_component(Component::SpriteAnimator(SpriteAnimatorComponent {
                sheet: "hero_sheet".to_string(),
                clip: "idle".to_string(),
                playing: true,
                looped: true,
                speed: 1.0,
                ..SpriteAnimatorComponent::default()
            })),
    );

    let mut manifest =
        ProjectManifest::new("DerivedD1", ProjectKind::ThreeD, "scenes/a.scene.json");
    manifest.physics.gravity = [0.0, -12.0, 0.0];
    manifest.render.profile = "hd".to_string();

    let mut world_a = World::from_scene(scene_a, Some(&manifest), 33);
    world_a.set_script_engine_factory(Arc::new(TestScriptFactory));
    world_a.load_project_content(&tmp).unwrap();
    world_a.ensure_script_engine().unwrap();
    world_a
        .load_sub_scene("scenes/sub.scene.json", "s1")
        .unwrap();
    world_a.step_n(15);

    let snap_a = world_a.snapshot().unwrap();
    let expected_h = world_a.sample_terrain_height(1.5, -1.5);
    let expected_nav = world_a.find_nav_path([0.0, 1.0, 0.0], [12.0, 1.0, 0.0], 0.45);
    let expected_digest = world_a.digest();

    // Restore into a World that was running SceneB2D with completely different state & no subscenes.
    let mut world_b = World::from_scene(make_scene_b_2d(), None, 1);
    world_b.set_script_engine_factory(Arc::new(TestScriptFactory));
    world_b.set_project_save_root(Some(tmp.clone()), false);
    world_b.step_n(5);

    world_b.restore(&snap_a).expect("restore into world_b");
    assert_eq!(world_b.digest(), expected_digest);
    assert_eq!(world_b.render_profile.as_deref(), Some("hd"));
    assert_eq!(world_b.sample_terrain_height(1.5, -1.5), expected_h);
    assert_eq!(
        world_b.find_nav_path([0.0, 1.0, 0.0], [12.0, 1.0, 0.0], 0.45),
        expected_nav
    );
    assert!(world_b.spritesheets.contains_key("hero_sheet"));
    assert!(world_b.spritesheets.contains_key("s1::hero_sheet"));
    assert!(world_b.dialogues.contains_key("s1::sub_dlg"));
    assert!(world_b.item_databases.contains_key("items_db"));
    assert!(!world_b.scene.assets.contains_key("s1::s1::hero_sheet"));
    assert_eq!(
        world_b.resource_refcount(AssetKind::SpriteSheet, "assets/hero.spritesheet.json"),
        2
    );

    // Unloading subscene s1 after restore drops s1's refcount & keys while preserving __main__.
    assert_eq!(world_b.unload_sub_scene("s1"), 1);
    assert!(!world_b.spritesheets.contains_key("s1::hero_sheet"));
    assert!(!world_b.dialogues.contains_key("s1::sub_dlg"));
    assert!(world_b.spritesheets.contains_key("hero_sheet"));
    assert_eq!(
        world_b.resource_refcount(AssetKind::SpriteSheet, "assets/hero.spritesheet.json"),
        1
    );

    let _ = fs::remove_dir_all(&tmp);
}
