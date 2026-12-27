use std::collections::BTreeMap;

use serde_json::json;
use zulvox_contract::{
    AssetDecl, AssetKind, Bounds3, CameraComponent, CameraKind, ColliderComponent, ColliderShape,
    Component, ControllerComponent, ControllerKind, EntityDoc, GoalComponent, HurtboxComponent,
    LightComponent, LightKind, MeshComponent, RigidBodyComponent, RigidBodyKind, SceneDocument,
    SceneKind, SceneMeta, SceneSpace, ScriptComponent, SpawnComponent, StatsComponent,
    TriggerComponent,
};
use zulvox_sim::combat::MAX_HIT_DEDUPE_PER_ENTITY;
use zulvox_sim::{InputCommand, ScriptEngine, ScriptReloadResult, ScriptStats, SimEvent, World};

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
            gravity: Some([0.0, -9.81, 0.0]),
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
                    player_index: None,
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: true,
                    coyote_time_s: 0.2,
                    jump_buffer_s: 0.2,
                })),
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
        ui: None,
    }
}

fn dynamic_box(id: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, id)
        .with_position(pos)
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
        }))
}

#[test]
fn s3_b1_live_patch_leaks_subscene_resource_refcounts() {
    let main = minimal_3d_scene("Main");
    let mut sub = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "Sub".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: None,
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new("prop", "Prop").with_component(Component::Mesh(MeshComponent {
                asset: "builtin:box".to_string(),
                material: Some("sub_mat".to_string()),
                ..MeshComponent::default()
            })),
        ],
        ui: None,
    };
    sub.assets.insert(
        "sub_mat".to_string(),
        AssetDecl {
            kind: AssetKind::Material,
            path: "assets/exclusive_sub.mat.json".to_string(),
        },
    );

    let mut world = World::from_scene(main, None, 1);
    world.register_scene("scenes/sub.scene.json", sub);
    assert_eq!(
        world.load_sub_scene("scenes/sub.scene.json", "s1").unwrap(),
        1
    );
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/exclusive_sub.mat.json"),
        1
    );

    world
        .apply_live_patch_detailed(&json!([
            { "op": "replace", "path": "/meta/name", "value": "MainPatched" }
        ]))
        .unwrap();

    assert_eq!(world.unload_sub_scene("s1"), 1);
    assert_eq!(
        world.resource_refcount(AssetKind::Material, "assets/exclusive_sub.mat.json"),
        0,
        "live patch while subscene loaded must not leak __main__ ownership of subscene assets"
    );
}

#[test]
fn s3_b2_persistent_transition_clears_hit_dedupe_order() {
    let mut scene_a = minimal_3d_scene("SceneA");
    scene_a.entities[1].persistent = true;
    scene_a.entities[1].components.0.insert(
        "hurtbox".to_string(),
        Component::Hurtbox(HurtboxComponent {
            enabled: true,
            team: "player".to_string(),
            layer: 1,
            damage_multiplier: 1.0,
            i_frames_s: 0.0,
            ..Default::default()
        }),
    );
    scene_a.entities[1].components.0.insert(
        "stats".to_string(),
        Component::Stats(StatsComponent::default()),
    );

    let mut scene_b = minimal_3d_scene("SceneB");
    scene_b.entities[1].persistent = true;
    scene_b.entities[1].components.0.insert(
        "hurtbox".to_string(),
        Component::Hurtbox(HurtboxComponent {
            enabled: true,
            team: "player".to_string(),
            layer: 1,
            damage_multiplier: 1.0,
            i_frames_s: 0.0,
            ..Default::default()
        }),
    );
    scene_b.entities[1].components.0.insert(
        "stats".to_string(),
        Component::Stats(StatsComponent::default()),
    );

    let mut world = World::from_scene(scene_a, None, 1);
    world.register_scene("scenes/b.scene.json", scene_b);

    for i in 0..MAX_HIT_DEDUPE_PER_ENTITY {
        assert!(world.combat_apply_damage("hero", 0.5, None, Some(&format!("h_{i}")), None));
    }

    assert!(world.queue_scene_transition("scenes/b.scene.json", 0.0));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "SceneB");

    assert!(world.combat_apply_damage("hero", 1.0, None, Some("h_1"), None));
    assert!(world.combat_apply_damage("hero", 1.0, None, Some("new_hit"), None));
    assert!(
        !world.combat_apply_damage("hero", 1.0, None, Some("h_1"), None),
        "stale hit_dedupe_order from Scene A must not evict 'h_1' after only 1 subsequent hit"
    );
}

#[test]
fn s3_b3_live_patch_readd_tombstoned_entity_clears_tombstone() {
    let mut scene = minimal_3d_scene("ReaddTombstone");
    scene.entities.push(dynamic_box("box_1", [3.0, 2.0, 0.0]));

    let mut world = World::from_scene(scene, None, 1);
    world.step_tick();
    assert!(world.despawn_entity("box_1"));
    world.step_tick();
    assert!(world.is_entity_dead_or_tombstoned("box_1"));

    world
        .apply_live_patch_detailed(&json!([
            { "op": "remove", "path": "/entities/6" }
        ]))
        .unwrap();
    world
        .apply_live_patch_detailed(&json!([
            {
                "op": "add",
                "path": "/entities/-",
                "value": {
                    "id": "box_1",
                    "name": "Box1Reborn",
                    "transform": { "position": [3.0, 4.0, 0.0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] },
                    "components": { "collider": { "shape": "box", "size": [1.0, 1.0, 1.0] } }
                }
            }
        ]))
        .unwrap();

    assert!(world.entities["box_1"].alive);
    assert!(
        !world.is_entity_dead_or_tombstoned("box_1"),
        "re-adding an entity via live patch must clear its dead tombstone"
    );
}

#[test]
fn s3_b4_despawn_dynamic_body_before_first_step_does_not_panic_3d_and_2d() {
    for space in [SceneSpace::ThreeD, SceneSpace::TwoD] {
        let mut scene = minimal_3d_scene("DespawnAtTick0");
        scene.meta.space = space;
        scene.entities.push(dynamic_box("box_1", [3.0, 2.0, 0.0]));

        let mut world = World::from_scene(scene, None, 1);
        assert!(world.despawn_entity("box_1"));
        world.step_tick();
    }
}

#[test]
fn s3_b5_live_patch_changing_script_module_reinitializes() {
    struct TrackEngine;
    impl ScriptEngine for TrackEngine {
        fn init_world(&mut self, world: &mut World) -> Result<(), String> {
            for (id, ent) in &mut world.entities {
                if ent.alive
                    && ent.components.contains_key("script")
                    && world.script_initialized.insert(id.clone())
                    && let Some(Component::Script(sc)) = ent.components.get("script")
                {
                    ent.script_state
                        .insert("module".to_string(), json!(sc.module));
                }
            }
            Ok(())
        }
        fn step_scripts(&mut self, world: &mut World, _dt: f32, _events: &[SimEvent]) {
            for ent in world.entities.values_mut() {
                if ent.alive
                    && let Some(Component::Script(sc)) = ent.components.get("script")
                {
                    ent.script_state
                        .insert("stepped".to_string(), json!(sc.module));
                }
            }
        }
        fn on_entity_despawned(&mut self, _world: &mut World, _id: &str) {}
        fn reload_module(
            &mut self,
            _world: &mut World,
            m: &str,
            _s: Option<&str>,
        ) -> ScriptReloadResult {
            ScriptReloadResult {
                ok: true,
                module: m.to_string(),
                reloaded_entities: vec![],
                preserved_state_count: 0,
                errors: vec![],
            }
        }
        fn on_world_restored(&mut self, _world: &mut World) -> Result<(), String> {
            Ok(())
        }
        fn stats(&self) -> ScriptStats {
            ScriptStats::default()
        }
    }

    let mut scene = minimal_3d_scene("ScriptChange");
    scene.entities.push(
        EntityDoc::new("actor", "Actor").with_component(Component::Script(ScriptComponent {
            module: "scripts/v1.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );
    let mut world = World::from_scene(scene, None, 1);
    world.attach_script_engine(Box::new(TrackEngine)).unwrap();
    assert_eq!(
        world.entities["actor"].script_state["module"],
        json!("scripts/v1.ts")
    );

    world
        .apply_live_patch_detailed(&json!([
            { "op": "replace", "path": "/entities/6/components/script/module", "value": "scripts/v2.ts" }
        ]))
        .unwrap();
    world.step_tick();
    assert_eq!(
        world.entities["actor"].script_state["module"],
        json!("scripts/v2.ts"),
        "changing script module via live patch must re-run init for the new module"
    );
}

#[test]
fn s3_b6_two_queued_live_patches_compose_before_tick() {
    let scene = minimal_3d_scene("TwoQueued");
    let mut world = World::from_scene(scene, None, 1);
    world
        .queue_live_patch(json!([
            {
                "op": "add",
                "path": "/entities/-",
                "value": { "id": "added_1", "name": "Added1" }
            }
        ]))
        .unwrap();
    let res = world.queue_live_patch(json!([
        { "op": "replace", "path": "/entities/6/name", "value": "RenamedAdded1" }
    ]));
    assert!(
        res.is_ok(),
        "second queued live patch should compose against first queued patch, got: {res:?}"
    );
    world.step_tick();
    assert_eq!(world.entities["added_1"].name, "RenamedAdded1");
}

#[test]
fn sim3_b1_colon_in_trigger_event_name_survives_cleanup_barrier() {
    let mut scene = minimal_3d_scene("ColonTrigger");
    scene.entities.push(
        EntityDoc::new("trig", "Trig")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([1.5, 2.0, 1.5]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: true,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Trigger(TriggerComponent {
                event: "door:open".to_string(),
                once: true,
            })),
    );
    let mut world = World::from_scene(scene, None, 1);
    world.step_n(2);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(30),
    });
    world.step_n(30);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([-1.0, 0.0]),
        frames: Some(30),
    });
    world.step_n(30);

    let fired_count = world.events_since(0, Some("door:open"), 64).len();
    assert_eq!(
        fired_count, 1,
        "once:true trigger with ':' in event name must fire at most once even on re-entry, fired {fired_count} times"
    );
}
