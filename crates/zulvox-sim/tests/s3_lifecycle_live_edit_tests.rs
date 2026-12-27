use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::json;
use zulvox_contract::{
    AssetDecl, AssetKind, BoneSocketComponent, Bounds3, CameraComponent, CameraKind,
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    FoliageAreaShape, FoliageScatterComponent, GoalComponent, HurtboxComponent, InventoryComponent,
    ItemDatabaseDocument, ItemDef, JointComponent, JointKind, LightComponent, LightKind,
    MeshComponent, NavAgentComponent, NavAgentMode, RigidBodyComponent, RigidBodyKind,
    SceneDocument, SceneKind, SceneMeta, SceneSpace, ScriptComponent, SpawnComponent,
    SplineComponent, StatsComponent, TerrainComponent, VirtualCameraComponent,
};
use zulvox_sim::{
    InputCommand, LiveEditClassification, ReplayCommandEvent, ReplayVerifyStatus, RestartReason,
    ScriptEngine, ScriptEngineFactory, ScriptReloadResult, ScriptStats, SimError, SimEvent, World,
    verify_replay,
};

fn minimal_3d_scene(name: &str) -> SceneDocument {
    let mut strings = BTreeMap::new();
    strings.insert("goal.exit".to_string(), "Reach Exit".to_string());
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-50.0, -20.0, -50.0],
                max: [50.0, 50.0, 50.0],
            }),
            gravity: None,
            environment: None,
            strings,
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
                    center: [0.0, 0.0, 0.0],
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
                    coyote_time_s: 0.25,
                    jump_buffer_s: 0.25,
                }))
                .with_component(Component::Mesh(MeshComponent::default())),
            EntityDoc::new("cam", "Camera")
                .with_position([0.0, 4.0, 8.0])
                .with_component(Component::Camera(CameraComponent {
                    kind: CameraKind::ThirdPerson,
                    primary: true,
                    target: Some("hero".to_string()),
                    ..CameraComponent::default()
                })),
            EntityDoc::new("goal", "Goal")
                .with_position([15.0, 1.0, 0.0])
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([1.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0; 3],
                    is_trigger: true,
                    friction: None,
                    restitution: None,
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Goal(GoalComponent {
                    id: "exit".to_string(),
                    label_key: "goal.exit".to_string(),
                    order: None,
                })),
            EntityDoc::new("sun", "Sun")
                .with_position([0.0, 12.0, 0.0])
                .with_component(Component::Light(LightComponent {
                    kind: LightKind::Directional,
                    color: "#ffffff".to_string(),
                    intensity: 2.0,
                    range: None,
                    angle_deg: None,
                    cast_shadow: false,
                })),
            EntityDoc::new("player_spawn", "Spawn")
                .with_position([0.0, 1.0, 0.0])
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(0),
                })),
        ],
        ui: Default::default(),
    }
}

fn dynamic_box(id: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, id)
        .with_position(pos)
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Dynamic,
            mass: Some(2.0),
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
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.5),
            restitution: Some(0.0),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Mesh(MeshComponent::default()))
}

struct MockS3Factory {
    fail_on_entity_init: Option<String>,
}

impl ScriptEngineFactory for MockS3Factory {
    fn create_engine(&self, _project_root: Option<&Path>) -> Result<Box<dyn ScriptEngine>, String> {
        Ok(Box::new(MockS3ScriptEngine {
            fail_on_entity_init: self.fail_on_entity_init.clone(),
            patch_on_tick: None,
            patch_queued_outcome_applied_between_ticks: false,
        }))
    }
}

struct MockS3ScriptEngine {
    fail_on_entity_init: Option<String>,
    patch_on_tick: Option<(u64, serde_json::Value)>,
    patch_queued_outcome_applied_between_ticks: bool,
}

impl ScriptEngine for MockS3ScriptEngine {
    fn init_world(&mut self, world: &mut World) -> Result<(), String> {
        let mut sorted: Vec<String> = world
            .entities
            .iter()
            .filter(|(id, e)| {
                e.alive
                    && e.components.contains_key("script")
                    && !world.script_initialized.contains(*id)
            })
            .map(|(id, _)| id.clone())
            .collect();
        sorted.sort();
        for id in sorted {
            if self.fail_on_entity_init.as_deref() == Some(id.as_str()) {
                return Err(format!("entity '{id}' init failed"));
            }
            if let Some(ent) = world.entities.get_mut(&id) {
                ent.script_state.insert("inited".to_string(), json!(true));
                world.script_initialized.insert(id);
            }
        }
        Ok(())
    }

    fn init_transition_world(&mut self, world: &mut World) -> Result<(), String> {
        self.init_world(world)
    }

    fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
        if let Some((target_tick, patch)) = self.patch_on_tick.as_ref()
            && world.clock.tick == *target_tick
        {
            let outcome = world
                .apply_live_patch_detailed(patch)
                .expect("mid-tick live patch queues cleanly");
            self.patch_queued_outcome_applied_between_ticks = outcome.applied_between_ticks;
        }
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

#[test]
fn s3_metadata_live_edit_preserves_gameplay_state_and_runtime_spawns() {
    let mut scene = minimal_3d_scene("OriginalName");
    scene.entities.push(dynamic_box("crate_a", [2.0, 5.0, 0.0]));
    scene.entities.push(
        EntityDoc::new("dead_enemy", "Enemy")
            .with_position([-4.0, 1.0, 0.0])
            .with_component(Component::Mesh(MeshComponent::default())),
    );

    let mut world = World::from_scene(scene, None, 7);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.5]),
        frames: Some(25),
    });
    world.step_n(20);
    assert!(world.despawn_entity("dead_enemy"));
    world
        .spawn_entity(
            EntityDoc::new("runtime_orb", "RuntimeOrb")
                .with_position([4.0, 3.0, 1.0])
                .with_component(Component::Mesh(MeshComponent::default())),
        )
        .unwrap();
    world.entities.get_mut("hero").unwrap().coyote_timer_s = 0.12;

    let hero_pos_before = world.entities["hero"].transform.position;
    let hero_vel_before = world.entities["hero"].linear_velocity;
    let crate_pos_before = world.entities["crate_a"].transform.position;
    let crate_vel_before = world.entities["crate_a"].linear_velocity;
    assert!(hero_pos_before[0] > 0.5);
    assert!(crate_vel_before[1] < -0.5);

    let pre_digest = world.digest();

    // Entities in `scene`: 0=floor, 1=hero, 2=cam, 3=goal, 4=sun, 5=player_spawn, 6=crate_a, 7=dead_enemy
    let patch = json!([
        { "op": "replace", "path": "/meta/name", "value": "RenamedLiveScene" },
        { "op": "add", "path": "/entities/1/components/mesh/color", "value": "#38bdf8" },
        { "op": "replace", "path": "/entities/7/name", "value": "StillDeadEnemy" }
    ]);
    let outcome = world.apply_live_patch_detailed(&patch).unwrap();
    assert!(matches!(
        outcome.classification,
        LiveEditClassification::PresentationOnly { .. }
    ));

    assert_eq!(world.scene.meta.name, "RenamedLiveScene");
    assert_eq!(world.entities["hero"].transform.position, hero_pos_before);
    assert_eq!(world.entities["hero"].linear_velocity, hero_vel_before);
    assert!((world.entities["hero"].coyote_timer_s - 0.12).abs() < 1e-6);
    assert_eq!(
        world.entities["crate_a"].transform.position,
        crate_pos_before
    );
    assert_eq!(world.entities["crate_a"].linear_velocity, crate_vel_before);
    assert!(
        !world.entities["dead_enemy"].alive,
        "dead entity must stay dead"
    );
    assert!(
        world.entities.contains_key("runtime_orb"),
        "runtime spawn preserved"
    );
    assert_eq!(world.digest().transforms, pre_digest.transforms);
    assert_eq!(world.digest().physics, pre_digest.physics);
}

#[test]
fn s3_patchable_live_edit_updates_target_without_resetting_peers() {
    let mut scene = minimal_3d_scene("Patchable");
    scene.entities.push(dynamic_box("crate_a", [2.0, 8.0, 0.0]));
    scene
        .entities
        .push(dynamic_box("crate_b", [-2.0, 8.0, 0.0]));
    scene.entities.push(
        EntityDoc::new("temp_joint", "TempJoint")
            .with_position([2.0, 10.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([0.5, 0.5, 0.5]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Fixed,
                target_entity: "crate_a".to_string(),
                local_anchor_a: [0.0; 3],
                local_anchor_b: [0.0; 3],
                axis: None,
                limits: None,
                motor_target_velocity: None,
                motor_target_position: None,
                motor_stiffness: None,
                motor_damping: None,
                motor_max_force: None,
                rest_length: None,
                stiffness: None,
                damping: None,
                contacts_enabled: false,
                enabled: true,
            }))
            .with_component(Component::Stats(StatsComponent::default())),
    );

    let mut world = World::from_scene(scene, None, 11);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(20),
    });
    world.step_n(15);
    world
        .spawn_entity(EntityDoc::new("runtime_spark", "Spark").with_position([5.0, 2.0, 5.0]))
        .unwrap();

    let hero_pos_before = world.entities["hero"].transform.position;
    let crate_b_pos_before = world.entities["crate_b"].transform.position;
    let crate_b_vel_before = world.entities["crate_b"].linear_velocity;
    assert!(world.physics.has_joint("temp_joint"));

    // Patch gravity, move crate_a, remove joint + stats from temp_joint, and add new_prop.
    // Entities in `scene`: 0=floor, 1=hero, 2=cam, 3=goal, 4=sun, 5=player_spawn, 6=crate_a, 7=crate_b, 8=temp_joint
    let patch = json!([
        { "op": "add", "path": "/meta/gravity", "value": [0.0, -25.0, 0.0] },
        { "op": "replace", "path": "/entities/6/transform/position", "value": [6.0, 4.0, 0.0] },
        { "op": "remove", "path": "/entities/8/components/joint" },
        { "op": "remove", "path": "/entities/8/components/stats" },
        {
            "op": "add",
            "path": "/entities/-",
            "value": {
                "id": "new_prop",
                "name": "NewProp",
                "transform": { "position": [-6.0, 1.0, 0.0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] },
                "components": {
                    "collider": { "shape": "box", "size": [1.0, 2.0, 1.0] }
                }
            }
        }
    ]);
    let outcome = world.apply_live_patch_detailed(&patch).unwrap();
    assert!(matches!(
        outcome.classification,
        LiveEditClassification::PatchableSimulation { .. }
    ));

    // Unaffected entities & runtime spawns preserved.
    assert_eq!(world.entities["hero"].transform.position, hero_pos_before);
    assert_eq!(
        world.entities["crate_b"].transform.position,
        crate_b_pos_before
    );
    assert_eq!(
        world.entities["crate_b"].linear_velocity,
        crate_b_vel_before
    );
    assert!(world.entities.contains_key("runtime_spark"));

    // Target updates & component removals applied.
    assert_eq!(world.physics.gravity(), [0.0, -25.0, 0.0]);
    assert_eq!(
        world.entities["crate_a"].transform.position,
        [6.0, 4.0, 0.0]
    );
    assert!(!world.physics.has_joint("temp_joint"));
    assert!(world.entities["temp_joint"].joint_enabled.is_none());
    assert!(world.entities["temp_joint"].stats_state.is_none());
    assert!(world.entities.contains_key("new_prop"));
    let ray = world.raycast([-6.0, 5.0, 0.0], [0.0, -1.0, 0.0], 10.0, None);
    let floor_ray = world.raycast([0.0, 5.0, 0.0], [0.0, -1.0, 0.0], 10.0, None);
    assert_eq!(
        ray.as_ref().map(|r| r.entity_id.as_str()),
        Some("new_prop"),
        "ray={ray:?}, floor_ray={floor_ray:?}"
    );

    // Removing an entity via live patch cleans up all resources.
    let rem_patch = json!([{ "op": "remove", "path": "/entities/9" }]);
    world.apply_live_patch_detailed(&rem_patch).unwrap();
    assert!(!world.entities.contains_key("new_prop"));
    let ray_after = world.raycast([-6.0, 5.0, 0.0], [0.0, -1.0, 0.0], 10.0, None);
    assert_ne!(ray_after.map(|r| r.entity_id).as_deref(), Some("new_prop"));
}

#[test]
fn s3_unsupported_live_mutation_returns_restart_reason_without_reset() {
    let scene = minimal_3d_scene("RestartCheck");
    let mut world = World::from_scene(scene, None, 13);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(15),
    });
    world.step_n(15);
    world
        .spawn_entity(EntityDoc::new("runtime_keep", "Keep"))
        .unwrap();

    let pre_pos = world.entities["hero"].transform.position;
    let pre_rev = world.state_revision;
    let pre_digest = world.digest();

    let err_space = world
        .apply_live_patch_detailed(
            &json!([{ "op": "replace", "path": "/meta/space", "value": "2d" }]),
        )
        .unwrap_err();
    assert!(matches!(
        err_space,
        SimError::UnsupportedLiveMutation(RestartReason::SpaceChanged {
            from: SceneSpace::ThreeD,
            to: SceneSpace::TwoD
        })
    ));

    let err_tick = world
        .apply_live_patch_detailed(
            &json!([{ "op": "replace", "path": "/meta/tickRate", "value": 120 }]),
        )
        .unwrap_err();
    assert!(matches!(
        err_tick,
        SimError::UnsupportedLiveMutation(RestartReason::TickRateChanged {
            from: Some(60),
            to: Some(120)
        })
    ));

    let err_mp = world
        .apply_live_patch_detailed(
            &json!([{ "op": "add", "path": "/meta/multiplayer", "value": { "maxPlayers": 4 } }]),
        )
        .unwrap_err();
    assert!(matches!(
        err_mp,
        SimError::UnsupportedLiveMutation(RestartReason::MultiplayerConfigChanged)
    ));

    assert_eq!(world.scene.meta.space, SceneSpace::ThreeD);
    assert_eq!(world.scene.meta.tick_rate, Some(60));
    assert_eq!(world.entities["hero"].transform.position, pre_pos);
    assert!(world.entities.contains_key("runtime_keep"));
    assert_eq!(world.state_revision, pre_rev);
    assert_eq!(world.digest(), pre_digest);
}

#[test]
fn s3_live_patch_records_replay_revision_and_applies_between_ticks() {
    // 1. Mid-script-step call queues and applies once at the next between-tick boundary.
    let mut script_scene = minimal_3d_scene("ScriptQueue");
    script_scene
        .entities
        .push(
            EntityDoc::new("driver", "Driver").with_component(Component::Script(ScriptComponent {
                module: "scripts/driver.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
        );
    let mut w_script = World::from_scene(script_scene, None, 19);
    let engine = MockS3ScriptEngine {
        fail_on_entity_init: None,
        patch_on_tick: Some((
            1,
            json!([{ "op": "replace", "path": "/meta/name", "value": "PatchedBetweenTicks" }]),
        )),
        patch_queued_outcome_applied_between_ticks: false,
    };
    w_script.attach_script_engine(Box::new(engine)).unwrap();
    w_script.step_tick(); // tick 1 queues patch during step_scripts
    assert_eq!(w_script.pending_live_patch_count(), 1);
    assert_eq!(w_script.scene.meta.name, "ScriptQueue");
    w_script.step_tick(); // tick 2 flushes at step 0 before advancing
    assert_eq!(w_script.pending_live_patch_count(), 0);
    assert_eq!(w_script.scene.meta.name, "PatchedBetweenTicks");

    // 2. Recording + replay verification of LivePatchRevision commands.
    let mut base_scene = minimal_3d_scene("ReplayPatch");
    base_scene
        .entities
        .push(dynamic_box("crate_a", [3.0, 5.0, 0.0]));

    let mut w_rec = World::from_scene(base_scene.clone(), None, 42);
    w_rec.enable_recording(true);
    w_rec.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(20),
    });
    w_rec.step_n(10);

    w_rec
        .queue_live_patch(json!([
            { "op": "add", "path": "/meta/gravity", "value": [0.0, -2.0, 0.0] },
            {
                "op": "add",
                "path": "/entities/-",
                "value": {
                    "id": "wall",
                    "name": "Wall",
                    "transform": { "position": [4.0, 1.0, 0.0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] },
                    "components": { "collider": { "shape": "box", "size": [1.0, 2.0, 4.0] } }
                }
            }
        ]))
        .unwrap();
    w_rec.step_tick(); // flushes queued patch at tick 10 boundary, then steps tick 11
    w_rec
        .apply_live_patch_detailed(
            &json!([{ "op": "replace", "path": "/meta/name", "value": "ReplayPatchRenamed" }]),
        )
        .unwrap();
    w_rec.step_n(15);

    let replay = w_rec.export_replay("ReplayPatch");
    assert!(
        replay
            .commands
            .iter()
            .filter(|c| matches!(c, ReplayCommandEvent::LivePatchRevision { .. }))
            .count()
            >= 2
    );

    let res = verify_replay(base_scene, None, &replay);
    assert!(res.ok, "replay verification failed: {res:?}");
    assert_eq!(res.status, ReplayVerifyStatus::Valid);
}

fn build_subscene_template(mat_path: &str) -> SceneDocument {
    let mut doc = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "SubChunk".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: None,
            environment: None,
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: Vec::new(),
        ui: None,
    };
    doc.assets.insert(
        "crate_mat".to_string(),
        AssetDecl {
            kind: AssetKind::Material,
            path: mat_path.to_string(),
        },
    );
    doc.assets.insert(
        "shared_items".to_string(),
        AssetDecl {
            kind: AssetKind::Items,
            path: "assets/shared.items.json".to_string(),
        },
    );

    // Note: "hinge_child" is placed BEFORE "hinge_anchor" to exercise two-pass joint & parent resolution.
    doc.entities.push(
        EntityDoc::new("hinge_child", "HingeChild")
            .with_position([0.0, 2.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(1.0),
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([0.5, 0.5, 0.5]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Fixed,
                target_entity: "hinge_anchor".to_string(),
                local_anchor_a: [0.0; 3],
                local_anchor_b: [0.0; 3],
                axis: None,
                limits: None,
                motor_target_velocity: None,
                motor_target_position: None,
                motor_stiffness: None,
                motor_damping: None,
                motor_max_force: None,
                rest_length: None,
                stiffness: None,
                damping: None,
                contacts_enabled: false,
                enabled: true,
            }))
            .with_component(Component::Mesh(MeshComponent {
                asset: "builtin:box".to_string(),
                material: Some("crate_mat".to_string()),
                ..MeshComponent::default()
            }))
            .with_component(Component::Inventory(InventoryComponent {
                database: "shared_items".to_string(),
                ..InventoryComponent::default()
            })),
    );
    let mut anchor = EntityDoc::new("hinge_anchor", "HingeAnchor")
        .with_position([0.0, 3.0, 0.0])
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Static,
            mass: None,
            friction: None,
            restitution: None,
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Box,
            size: Some([0.5, 0.5, 0.5]),
            radius: None,
            height: None,
            center: [0.0; 3],
            is_trigger: false,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }));
    anchor.parent = None;
    doc.entities.push(anchor);

    let mut child_socket = EntityDoc::new("socket_item", "Socket").with_component(
        Component::BoneSocket(BoneSocketComponent {
            target_entity: "hinge_child".to_string(),
            bone: "hand_r".to_string(),
            offset: [0.0; 3],
            rotation_euler_deg: [0.0; 3],
            scale: [1.0, 1.0, 1.0],
            enabled: true,
        }),
    );
    child_socket.parent = Some("hinge_child".to_string());
    doc.entities.push(child_socket);

    doc.entities.push(
        EntityDoc::new("ground", "Terrain")
            .with_position([0.0, 0.5, 0.0])
            .with_component(Component::Terrain(TerrainComponent {
                width: 9,
                depth: 9,
                size: [12.0, 12.0],
                height_scale: 1.0,
                seed: 5,
                ops: Vec::new(),
                low_color: None,
                mid_color: None,
                high_color: None,
                splat_layers: Vec::new(),
                triplanar_enabled: false,
                triplanar_slope_threshold_deg: 32.0,
                splat_ops: Vec::new(),
            })),
    );
    doc.entities.push(
        EntityDoc::new("rail", "Rail")
            .with_component(Component::Spline(SplineComponent::default())),
    );
    doc.entities.push(
        EntityDoc::new("sub_cam", "SubCam").with_component(Component::Camera(CameraComponent {
            kind: CameraKind::ThirdPerson,
            target: Some("hinge_child".to_string()),
            ..CameraComponent::default()
        })),
    );
    doc.entities
        .push(
            EntityDoc::new("sub_vcam", "SubVCam").with_component(Component::VirtualCamera(
                VirtualCameraComponent {
                    target: Some("hinge_child".to_string()),
                    rail_spline: Some("rail".to_string()),
                    ..VirtualCameraComponent::default()
                },
            )),
        );
    doc.entities.push(
        EntityDoc::new("foliage", "Foliage").with_component(Component::Foliage(
            FoliageScatterComponent {
                area_shape: FoliageAreaShape::Terrain,
                spline_entity: Some("rail".to_string()),
                terrain_entity: Some("ground".to_string()),
                material: Some("crate_mat".to_string()),
                ..FoliageScatterComponent::default()
            },
        )),
    );
    doc.entities.push(
        EntityDoc::new("guard", "Guard")
            .with_position([1.0, 1.0, 1.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Chase,
                speed: 3.0,
                radius: 0.45,
                target: Some("hinge_child".to_string()),
                waypoints: Vec::new(),
                aggro_range: None,
                stop_distance: 0.6,
                loop_patrol: true,
            }))
            .with_component(Component::Script(ScriptComponent {
                module: "scripts/guard.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
    );
    doc
}

#[test]
fn s3_two_pass_subscene_duplicates_joints_terrain_cameras_and_refcounted_assets() {
    let mut main_scene = minimal_3d_scene("MainSub");
    main_scene.assets.insert(
        "main_items".to_string(),
        AssetDecl {
            kind: AssetKind::Items,
            path: "assets/shared.items.json".to_string(),
        },
    );

    let sub_a = build_subscene_template("assets/mat_a.json");
    let sub_b = build_subscene_template("assets/mat_b.json");
    let mut sub_bad = build_subscene_template("assets/mat_bad.json");
    sub_bad.entities.push(
        EntityDoc::new("broken_guard", "BrokenGuard").with_component(Component::Script(
            ScriptComponent {
                module: "scripts/broken.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            },
        )),
    );

    let mut world = World::from_scene(main_scene, None, 99);
    world.set_script_engine_factory(Arc::new(MockS3Factory {
        fail_on_entity_init: Some("zone_bad::broken_guard".to_string()),
    }));
    world.register_scene("scenes/chunk_a.scene.json", sub_a);
    world.register_scene("scenes/chunk_b.scene.json", sub_b);
    world.register_scene("scenes/chunk_bad.scene.json", sub_bad);

    let _ = world.ensure_nav_grid(0.45);
    assert!(world.nav_grid.is_some());

    // Load two copies with identical local names and different materials.
    let count_a = world
        .load_sub_scene("scenes/chunk_a.scene.json", "zone_a")
        .unwrap();
    let count_b = world
        .load_sub_scene("scenes/chunk_b.scene.json", "zone_b")
        .unwrap();
    assert_eq!(count_a, 9);
    assert_eq!(count_b, 9);
    assert!(
        world.nav_grid.is_none(),
        "nav_grid invalidated on subscene load"
    );

    // Verify all local entity & asset refs remapped cleanly for both copies.
    for (pfx, mat_path) in [
        ("zone_a", "assets/mat_a.json"),
        ("zone_b", "assets/mat_b.json"),
    ] {
        let child_id = format!("{pfx}::hinge_child");
        let anchor_id = format!("{pfx}::hinge_anchor");
        let mat_key = format!("{pfx}::crate_mat");
        let items_key = format!("{pfx}::shared_items");

        assert!(
            world.physics.has_joint(&child_id),
            "joint missing for {child_id}"
        );
        match world.entities[&child_id].components.get("joint").unwrap() {
            Component::Joint(j) => assert_eq!(j.target_entity, anchor_id),
            other => panic!("unexpected joint: {other:?}"),
        }
        match world.entities[&child_id].components.get("mesh").unwrap() {
            Component::Mesh(m) => assert_eq!(m.material.as_deref(), Some(mat_key.as_str())),
            other => panic!("unexpected mesh: {other:?}"),
        }
        match world.entities[&child_id]
            .components
            .get("inventory")
            .unwrap()
        {
            Component::Inventory(inv) => assert_eq!(inv.database, items_key),
            other => panic!("unexpected inventory: {other:?}"),
        }
        assert_eq!(world.scene.assets[&mat_key].path, mat_path);
        match world.entities[&format!("{pfx}::sub_cam")]
            .components
            .get("camera")
            .unwrap()
        {
            Component::Camera(c) => assert_eq!(c.target.as_deref(), Some(child_id.as_str())),
            _ => panic!("expected camera"),
        }
        match world.entities[&format!("{pfx}::sub_vcam")]
            .components
            .get("virtualCamera")
            .unwrap()
        {
            Component::VirtualCamera(vc) => {
                assert_eq!(vc.target.as_deref(), Some(child_id.as_str()));
                assert_eq!(
                    vc.rail_spline.as_deref(),
                    Some(format!("{pfx}::rail").as_str())
                );
            }
            _ => panic!("expected virtualCamera"),
        }
        match world.entities[&format!("{pfx}::socket_item")]
            .components
            .get("boneSocket")
            .unwrap()
        {
            Component::BoneSocket(bs) => assert_eq!(bs.target_entity, child_id),
            _ => panic!("expected boneSocket"),
        }
        match world.entities[&format!("{pfx}::guard")]
            .components
            .get("navAgent")
            .unwrap()
        {
            Component::NavAgent(na) => assert_eq!(na.target.as_deref(), Some(child_id.as_str())),
            _ => panic!("expected navAgent"),
        }
        match world.entities[&format!("{pfx}::foliage")]
            .components
            .get("foliage")
            .unwrap()
        {
            Component::Foliage(fs) => {
                assert_eq!(
                    fs.spline_entity.as_deref(),
                    Some(format!("{pfx}::rail").as_str())
                );
                assert_eq!(
                    fs.terrain_entity.as_deref(),
                    Some(format!("{pfx}::ground").as_str())
                );
                assert_eq!(fs.material.as_deref(), Some(mat_key.as_str()));
            }
            _ => panic!("expected foliage"),
        }
        assert!(world.terrain_grids.contains_key(&format!("{pfx}::ground")));
        assert!(world.script_initialized.contains(&format!("{pfx}::guard")));
    }

    // Subscene 3D terrains participate in physics raycasts.
    let terrain_hit = world.raycast([3.0, 5.0, 3.0], [0.0, -1.0, 0.0], 10.0, None);
    assert!(
        terrain_hit
            .as_ref()
            .is_some_and(|h| h.entity_id == "zone_a::ground" || h.entity_id == "zone_b::ground"),
        "expected terrain hit, got {terrain_hit:?}"
    );

    // Resource refcounts track shared vs per-copy materials cleanly.
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/mat_a.json"),
        1
    );
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/mat_b.json"),
        1
    );
    assert_eq!(
        world.resource_refcount(AssetKind::Items, "assets/shared.items.json"),
        3
    );

    // Atomic rollback if a subscene fails script init.
    assert!(
        world
            .load_sub_scene("scenes/chunk_bad.scene.json", "zone_bad")
            .is_err()
    );
    assert!(!world.loaded_sub_scenes.contains_key("zone_bad"));
    assert!(!world.entities.keys().any(|k| k.starts_with("zone_bad::")));
    assert!(!world.scene.assets.contains_key("zone_bad::crate_mat"));
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/mat_bad.json"),
        0
    );
    assert_eq!(
        world.resource_refcount(AssetKind::Items, "assets/shared.items.json"),
        3
    );

    // Unload zone_a independently; zone_b remains intact.
    let _ = world.ensure_nav_grid(0.45);
    assert_eq!(world.unload_sub_scene("zone_a"), 9);
    assert!(
        world.nav_grid.is_none(),
        "nav_grid invalidated on subscene unload"
    );
    assert!(!world.entities.keys().any(|k| k.starts_with("zone_a::")));
    assert!(!world.physics.has_joint("zone_a::hinge_child"));
    assert!(!world.terrain_grids.contains_key("zone_a::ground"));
    assert!(!world.script_initialized.contains("zone_a::guard"));
    assert!(!world.scene.assets.contains_key("zone_a::crate_mat"));
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/mat_a.json"),
        0
    );
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/mat_b.json"),
        1
    );
    assert_eq!(
        world.resource_refcount(AssetKind::Items, "assets/shared.items.json"),
        2
    );

    // zone_b is unaffected.
    assert!(world.physics.has_joint("zone_b::hinge_child"));
    assert!(world.terrain_grids.contains_key("zone_b::ground"));
    assert!(world.script_initialized.contains("zone_b::guard"));
    assert!(world.scene.assets.contains_key("zone_b::crate_mat"));

    // Target-side joint cleanup: despawning zone_b::hinge_anchor removes zone_b::hinge_child's joint.
    assert!(world.despawn_entity("zone_b::hinge_anchor"));
    assert!(!world.physics.has_joint("zone_b::hinge_child"));

    assert_eq!(world.unload_sub_scene("zone_b"), 9);
    assert!(!world.entities.keys().any(|k| k.starts_with("zone_b::")));
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/mat_b.json"),
        0
    );
    assert_eq!(
        world.resource_refcount(AssetKind::Items, "assets/shared.items.json"),
        1
    );
}

#[test]
fn s3_component_persistence_damage_equipment_checkpoints_across_transitions() {
    let mut scene_a = minimal_3d_scene("SceneA");
    scene_a.entities[1].persistent = true;
    scene_a.entities[1]
        .components
        .insert(Component::Stats(StatsComponent::default()));
    scene_a.entities[1]
        .components
        .insert(Component::Hurtbox(HurtboxComponent::default()));
    scene_a.entities[1]
        .components
        .insert(Component::Inventory(InventoryComponent {
            database: "rpg_items".to_string(),
            capacity: 12,
            items: Vec::new(),
            equipped: BTreeMap::new(),
            loot_table: None,
        }));

    let mut scene_b = minimal_3d_scene("SceneB");
    scene_b.entities[1].persistent = true;
    scene_b.entities[1].transform.position = [12.0, 2.0, -3.0];
    scene_b.entities[1]
        .components
        .insert(Component::Stats(StatsComponent::default()));
    scene_b.entities[1]
        .components
        .insert(Component::Hurtbox(HurtboxComponent::default()));
    scene_b.entities[1]
        .components
        .insert(Component::Inventory(InventoryComponent {
            database: "rpg_items".to_string(),
            capacity: 12,
            items: Vec::new(),
            equipped: BTreeMap::new(),
            loot_table: None,
        }));

    // Scene C omits "hero" entirely so standalone persistent carry-over + equipment socket rebuild is exercised.
    let mut scene_c = minimal_3d_scene("SceneC");
    scene_c.entities.retain(|e| e.id != "hero");

    let item_db = ItemDatabaseDocument {
        schema_version: 1,
        id: "rpg_items".to_string(),
        name: "RPG Items".to_string(),
        items: vec![
            ItemDef {
                id: "potion".to_string(),
                name_key: "item.potion".to_string(),
                description_key: None,
                stackable: true,
                max_stack: 10,
                equip_slot: None,
                mesh_asset: None,
                sprite_asset: None,
                stat_modifiers: BTreeMap::new(),
                tags: Vec::new(),
            },
            ItemDef {
                id: "iron_sword".to_string(),
                name_key: "item.iron_sword".to_string(),
                description_key: None,
                stackable: false,
                max_stack: 1,
                equip_slot: Some("hand_r".to_string()),
                mesh_asset: Some("builtin:box".to_string()),
                sprite_asset: None,
                stat_modifiers: BTreeMap::new(),
                tags: Vec::new(),
            },
        ],
        loot_tables: Vec::new(),
    };

    let mut world = World::from_scene(scene_a, None, 31);
    world.register_item_database("rpg_items".to_string(), item_db);
    world.register_scene("scenes/b.scene.json", scene_b);
    world.register_scene("scenes/c.scene.json", scene_c);

    // Apply damage, add inventory, equip sword, set script_state, and record checkpoint + dialogue flags.
    assert!(world.combat_apply_damage("hero", 35.0, None, Some("hit_1"), None));
    assert!((world.entities["hero"].stats_state.as_ref().unwrap().hp - 65.0).abs() < 1e-4);
    assert!(
        world.entities["hero"]
            .combat_state
            .as_ref()
            .unwrap()
            .i_frame_timer_s
            > 0.0
    );
    assert_eq!(world.inventory_add("hero", "potion", 2), 2);
    assert_eq!(world.inventory_add("hero", "iron_sword", 1), 1);
    assert!(world.inventory_equip("hero", "hand_r", "iron_sword"));
    assert!(world.entities.contains_key("hero::equip_hand_r"));
    world
        .entities
        .get_mut("hero")
        .unwrap()
        .script_state
        .insert("questStage".to_string(), json!(4));
    assert!(world.reach_goal("checkpoint_1", None, None));
    world
        .dialogue_state
        .flags
        .insert("met_elder".to_string(), true);

    // Transition A -> B (where hero exists in target scene).
    assert!(world.queue_scene_transition("scenes/b.scene.json", 0.0));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "SceneB");

    let hero_b = &world.entities["hero"];
    assert_eq!(
        hero_b.transform.position[0], 12.0,
        "target scene spawn position applies"
    );
    assert!((hero_b.stats_state.as_ref().unwrap().hp - 65.0).abs() < 1e-4);
    assert_eq!(world.inventory_count("hero", "potion"), 2);
    assert_eq!(
        hero_b
            .inventory_state
            .as_ref()
            .unwrap()
            .equipped
            .get("hand_r")
            .map(String::as_str),
        Some("iron_sword")
    );
    assert_eq!(hero_b.script_state.get("questStage"), Some(&json!(4)));
    assert_eq!(hero_b.combat_state.as_ref().unwrap().i_frame_timer_s, 0.0);
    assert!(hero_b.combat_state.as_ref().unwrap().hit_dedupe.is_empty());
    assert!(world.entities.contains_key("hero::equip_hand_r"));
    assert!(world.goals_reached.contains("checkpoint_1"));
    assert_eq!(world.dialogue_state.flags.get("met_elder"), Some(&true));

    // Transition B -> C (where hero is absent from target scene).
    assert!(world.queue_scene_transition("scenes/c.scene.json", 0.0));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "SceneC");
    assert!(world.entities.contains_key("hero"));
    assert!((world.entities["hero"].stats_state.as_ref().unwrap().hp - 65.0).abs() < 1e-4);
    assert_eq!(world.inventory_count("hero", "potion"), 2);
    assert!(world.entities.contains_key("hero::equip_hand_r"));
    assert!(world.goals_reached.contains("checkpoint_1"));
    assert_eq!(world.dialogue_state.flags.get("met_elder"), Some(&true));
}
