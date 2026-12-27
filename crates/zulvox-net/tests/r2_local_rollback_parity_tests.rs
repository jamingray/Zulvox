//! M9.4 (`R2.4`) parity and ring-buffer verification tests:
//! verifies exact `StateDigest` parity and physics continuation between
//! typed `LocalRollbackState` restore and portable `WorldSnapshot` restore
//! across 2D, 3D, joints, terrain, scripts, and multi-tick rollback bursts.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use serde_json::json;
use zulvox_contract::{
    Bounds3, ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind,
    EntityDoc, JointComponent, JointKind, MultiplayerConfig, RigidBodyComponent, RigidBodyKind,
    SceneDocument, SceneKind, SceneMeta, SceneSpace, SpawnComponent, TerrainComponent, TerrainOp,
};
use zulvox_net::{
    BTN_ACTION1, BTN_JUMP, NetCondition, NetSimConfig, PlayerFrameInput, RollbackConfig,
    RollbackSession, SimulatedNetHub, StepOutcome, deterministic_player_input,
    encode_snapshot_chunks, run_net_simulation,
};
use zulvox_sim::{
    DigestVersion, EffectConfirmationMode, ScriptEngine, ScriptReloadResult, ScriptStats, SimEvent,
    World,
};

fn make_3d_joints_terrain_scene() -> SceneDocument {
    let mut entities = vec![
        EntityDoc::new("terrain", "Terrain")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::Terrain(TerrainComponent {
                width: 17,
                depth: 17,
                size: [32.0, 32.0],
                height_scale: 1.0,
                seed: 1337,
                ops: vec![
                    TerrainOp::Fbm {
                        octaves: 3,
                        frequency: 0.12,
                        amplitude: 1.2,
                        lacunarity: 2.0,
                        gain: 0.5,
                    },
                    TerrainOp::RaiseLower {
                        x: 0.0,
                        z: 0.0,
                        radius: 6.0,
                        delta: -0.4,
                        falloff: 1.2,
                    },
                ],
                ..TerrainComponent::default()
            })),
        EntityDoc::new("anchor", "Anchor")
            .with_position([2.5, 4.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: Some(0.5),
                restitution: Some(0.1),
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([0.8, 0.8, 0.8]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.5),
                restitution: Some(0.1),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
        EntityDoc::new("pendulum", "Pendulum")
            .with_position([3.8, 3.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(2.5),
                friction: Some(0.4),
                restitution: Some(0.2),
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Sphere,
                size: None,
                radius: Some(0.45),
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.4),
                restitution: Some(0.2),
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Hinge,
                target_entity: "anchor".to_string(),
                local_anchor_a: [-1.3, 1.0, 0.0],
                local_anchor_b: [0.0, 0.0, 0.0],
                axis: Some([0.0, 0.0, 1.0]),
                limits: Some([-1.5, 1.5]),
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
            })),
        EntityDoc::new("follower_box", "FollowerBox")
            .with_position([3.8, 2.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(1.0),
                friction: Some(0.5),
                restitution: Some(0.1),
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
                friction: Some(0.5),
                restitution: Some(0.1),
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Fixed,
                target_entity: "pendulum".to_string(),
                local_anchor_a: [0.0, 0.5, 0.0],
                local_anchor_b: [0.0, -0.5, 0.0],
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
            })),
    ];

    for p in 0..2u8 {
        entities.push(
            EntityDoc::new(format!("p{p}"), format!("Player{p}"))
                .with_position([(p as f32 - 0.5) * 3.0, 2.5, 0.0])
                .with_tag("player")
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(p),
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.38),
                    height: Some(1.5),
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.0),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ControllerKind::Character3d,
                    speed: 5.5,
                    jump: 6.5,
                    gravity: None,
                    max_fall_speed: Some(35.0),
                    accel: None,
                    decel: None,
                    step_height: Some(0.35),
                    slope_limit_deg: Some(50.0),
                    player_index: Some(p),
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: false,
                    coyote_time_s: 0.0,
                    jump_buffer_s: 0.0,
                })),
        );
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "R2_4_3D_Terrain_Joints".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-20.0, -10.0, -20.0],
                max: [20.0, 20.0, 20.0],
            }),
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 2,
                max_rollback_frames: 12,
                input_delay_frames: 2,
                desync_check_interval: 15,
                input_redundancy: 8,
                split_screen: None,
                lobby: None,
            }),
        },
        assets: BTreeMap::new(),
        entities,
        ui: None,
    }
}

fn make_2d_joints_controller_scene() -> SceneDocument {
    let mut entities = vec![
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -2.5, 0.0])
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
                size: Some([30.0, 1.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.8),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
        EntityDoc::new("anchor2d", "Anchor2D")
            .with_position([2.0, 2.0, 0.0])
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
                size: Some([0.6, 0.6, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.5),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
        EntityDoc::new("bob2d", "Bob2D")
            .with_position([3.2, 1.5, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(1.5),
                friction: Some(0.3),
                restitution: Some(0.2),
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Sphere,
                size: None,
                radius: Some(0.35),
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.3),
                restitution: Some(0.2),
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Hinge,
                target_entity: "anchor2d".to_string(),
                local_anchor_a: [-1.2, 0.5, 0.0],
                local_anchor_b: [0.0, 0.0, 0.0],
                axis: Some([0.0, 0.0, 1.0]),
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
            })),
    ];

    for p in 0..2u8 {
        entities.push(
            EntityDoc::new(format!("p{p}"), format!("Player2D_{p}"))
                .with_position([(p as f32 - 0.5) * 2.5, 0.5, 0.0])
                .with_tag("player")
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(p),
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.35),
                    height: Some(1.2),
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.0),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ControllerKind::Character2d,
                    speed: 5.0,
                    jump: 8.0,
                    gravity: None,
                    max_fall_speed: Some(30.0),
                    accel: None,
                    decel: None,
                    step_height: Some(0.25),
                    slope_limit_deg: Some(45.0),
                    player_index: Some(p),
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: false,
                    coyote_time_s: 0.0,
                    jump_buffer_s: 0.0,
                })),
        );
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "R2_4_2D_Joints".to_string(),
            space: SceneSpace::TwoD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -18.0, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 2,
                max_rollback_frames: 12,
                input_delay_frames: 2,
                desync_check_interval: 15,
                input_redundancy: 8,
                split_screen: None,
                lobby: None,
            }),
        },
        assets: BTreeMap::new(),
        entities,
        ui: None,
    }
}

struct ParityScriptEngine {
    restored_calls: usize,
}

impl ParityScriptEngine {
    fn new() -> Self {
        Self { restored_calls: 0 }
    }
}

impl ScriptEngine for ParityScriptEngine {
    fn init_world(&mut self, world: &mut World) -> Result<(), String> {
        world.script_initialized.insert("p0".to_string());
        if let Some(ent) = world.entities.get_mut("p0") {
            ent.script_state.insert("score".to_string(), json!(0));
        }
        Ok(())
    }

    fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
        let tick = world.clock.tick;
        let jump_held = world.player_input(0).held("jump");
        let draw = world.rng.next_f32("parity_script", tick, 0);
        let cur = world
            .entities
            .get("p0")
            .and_then(|e| e.script_state.get("score"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let next_score = cur + if jump_held { 10 } else { 1 };
        if let Some(ent) = world.entities.get_mut("p0") {
            ent.script_state
                .insert("score".to_string(), json!(next_score));
            ent.script_state.insert("rngDraw".to_string(), json!(draw));
        }
        if tick == 4 && jump_held {
            let mut slot = BTreeMap::new();
            slot.insert("score".to_string(), json!(next_score));
            let _ = world.save_write("parity_slot", slot);
            world.unlock_achievement("jump_tick4", json!({ "tick": tick }));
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
        self.restored_calls += 1;
        Ok(())
    }

    fn stats(&self) -> ScriptStats {
        ScriptStats::default()
    }
}

fn drive_inputs(world: &mut World, prev: &mut [PlayerFrameInput; 2], tick: u64, seed: u64) {
    for p in 0..2u8 {
        let inp = deterministic_player_input(p, tick, seed);
        inp.apply_to_input_state(&prev[p as usize], world.player_input_mut(p));
        prev[p as usize] = inp;
    }
}

#[test]
fn r2_4_local_vs_json_restore_parity_3d_joints_and_terrain() {
    let scene = make_3d_joints_terrain_scene();
    let mut world_json = World::from_scene(scene.clone(), None, 7);
    let mut world_local = World::from_scene(scene, None, 7);

    let mut prev_a = [PlayerFrameInput::idle(), PlayerFrameInput::idle()];
    let mut prev_b = [PlayerFrameInput::idle(), PlayerFrameInput::idle()];

    // Warm up a reusable LocalRollbackState slot on tick 3, then overwrite it at tick 15.
    let mut local_reused = None;
    let mut json_snap_15 = None;
    let mut local_snap_15 = None;

    for t in 1..=30u64 {
        drive_inputs(&mut world_json, &mut prev_a, t, 7);
        drive_inputs(&mut world_local, &mut prev_b, t, 7);
        world_json.step_tick();
        world_local.step_tick();

        if t == 3 {
            local_reused = Some(world_local.capture_local_rollback_state());
        }
        if t == 15 {
            json_snap_15 = Some(world_json.snapshot().expect("json snapshot 15"));
            local_snap_15 = Some(world_local.capture_local_rollback_state());
            if let Some(ref mut slot) = local_reused {
                world_local.capture_local_rollback_state_into(slot);
            }
        }
    }

    let json_15 = json_snap_15.expect("json snap 15");
    let local_15 = local_snap_15.expect("local snap 15");
    let reused_15 = local_reused.expect("reused snap 15");

    // Diverge both worlds with extra ticks & altered inputs before restoring tick 15.
    for _t in 31..=40u64 {
        let alt = PlayerFrameInput::from_move_and_buttons([0.8, -0.7], BTN_JUMP | BTN_ACTION1);
        alt.apply_to_input_state(&prev_a[0], world_json.player_input_mut(0));
        alt.apply_to_input_state(&prev_b[0], world_local.player_input_mut(0));
        prev_a[0] = alt.clone();
        prev_b[0] = alt;
        world_json.step_tick();
        world_local.step_tick();
    }

    let mut world_reused = World::from_scene(make_3d_joints_terrain_scene(), None, 7);

    world_json.restore(&json_15).expect("json restore 15");
    world_local
        .restore_local_rollback_state(&local_15)
        .expect("local restore 15");
    world_reused
        .restore_local_rollback_state(&reused_15)
        .expect("reused local restore 15");

    assert_eq!(world_json.digest_v2(), world_local.digest_v2());
    assert_eq!(world_json.digest_v2(), world_reused.digest_v2());
    assert_eq!(world_json.digest(), world_local.digest());
    assert_eq!(
        world_json.physics.authoritative_bytes(),
        world_local.physics.authoritative_bytes()
    );
    assert_eq!(
        world_json.physics.authoritative_bytes(),
        world_reused.physics.authoritative_bytes()
    );
    assert_eq!(
        world_json.sample_terrain_height(2.5, -1.5),
        world_local.sample_terrain_height(2.5, -1.5)
    );

    prev_a = [
        PlayerFrameInput::from_input_state(world_json.player_input(0)),
        PlayerFrameInput::from_input_state(world_json.player_input(1)),
    ];
    prev_b = [
        PlayerFrameInput::from_input_state(world_local.player_input(0)),
        PlayerFrameInput::from_input_state(world_local.player_input(1)),
    ];
    let mut prev_c = prev_b.clone();

    for t in 16..=60u64 {
        drive_inputs(&mut world_json, &mut prev_a, t, 99);
        drive_inputs(&mut world_local, &mut prev_b, t, 99);
        drive_inputs(&mut world_reused, &mut prev_c, t, 99);
        world_json.step_tick();
        world_local.step_tick();
        world_reused.step_tick();
        assert_eq!(
            world_json.digest_v2(),
            world_local.digest_v2(),
            "3D digest_v2 mismatch at tick {t}"
        );
        assert_eq!(
            world_json.digest_v2(),
            world_reused.digest_v2(),
            "3D reused digest_v2 mismatch at tick {t}"
        );
        assert_eq!(
            world_json.physics.authoritative_bytes(),
            world_local.physics.authoritative_bytes(),
            "3D physics authoritative_bytes mismatch at tick {t}"
        );
    }
}

#[test]
fn r2_4_local_vs_json_restore_parity_2d_joints_and_controllers() {
    let scene = make_2d_joints_controller_scene();
    let mut world_json = World::from_scene(scene.clone(), None, 11);
    let mut world_local = World::from_scene(scene, None, 11);

    let mut prev_a = [PlayerFrameInput::idle(), PlayerFrameInput::idle()];
    let mut prev_b = [PlayerFrameInput::idle(), PlayerFrameInput::idle()];

    let mut json_snap_20 = None;
    let mut local_snap_20 = None;
    for t in 1..=32u64 {
        drive_inputs(&mut world_json, &mut prev_a, t, 11);
        drive_inputs(&mut world_local, &mut prev_b, t, 11);
        world_json.step_tick();
        world_local.step_tick();
        if t == 20 {
            json_snap_20 = Some(world_json.snapshot().expect("2d json snap 20"));
            local_snap_20 = Some(world_local.capture_local_rollback_state());
        }
    }

    world_json
        .restore(json_snap_20.as_ref().unwrap())
        .expect("2d json restore");
    world_local
        .restore_local_rollback_state(local_snap_20.as_ref().unwrap())
        .expect("2d local restore");

    assert_eq!(world_json.digest_v2(), world_local.digest_v2());
    assert_eq!(
        world_json.physics.authoritative_bytes(),
        world_local.physics.authoritative_bytes()
    );

    prev_a = [
        PlayerFrameInput::from_input_state(world_json.player_input(0)),
        PlayerFrameInput::from_input_state(world_json.player_input(1)),
    ];
    prev_b = [
        PlayerFrameInput::from_input_state(world_local.player_input(0)),
        PlayerFrameInput::from_input_state(world_local.player_input(1)),
    ];
    for t in 21..=60u64 {
        drive_inputs(&mut world_json, &mut prev_a, t, 55);
        drive_inputs(&mut world_local, &mut prev_b, t, 55);
        world_json.step_tick();
        world_local.step_tick();
        assert_eq!(
            world_json.digest_v2(),
            world_local.digest_v2(),
            "2D digest_v2 mismatch at tick {t}"
        );
        assert_eq!(
            world_json.physics.authoritative_bytes(),
            world_local.physics.authoritative_bytes(),
            "2D physics authoritative_bytes mismatch at tick {t}"
        );
    }
}

#[test]
fn r2_4_local_vs_json_restore_parity_scripts_and_effects() {
    let scene = make_3d_joints_terrain_scene();
    let mut world_json = World::from_scene(scene.clone(), None, 3);
    let mut world_local = World::from_scene(scene, None, 3);
    world_json.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
    world_local.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
    world_json
        .attach_script_engine(Box::new(ParityScriptEngine::new()))
        .expect("attach script json");
    world_local
        .attach_script_engine(Box::new(ParityScriptEngine::new()))
        .expect("attach script local");

    let jump = PlayerFrameInput::from_move_and_buttons([0.4, 0.0], BTN_JUMP);
    let mut prev_a = PlayerFrameInput::idle();
    let mut prev_b = PlayerFrameInput::idle();
    let mut json_snap_3 = None;
    let mut local_snap_3 = None;

    for t in 1..=8u64 {
        let inp = if t >= 4 {
            jump.clone()
        } else {
            PlayerFrameInput::idle()
        };
        inp.apply_to_input_state(&prev_a, world_json.player_input_mut(0));
        inp.apply_to_input_state(&prev_b, world_local.player_input_mut(0));
        prev_a = inp.clone();
        prev_b = inp;
        world_json.step_tick();
        world_local.step_tick();
        if t == 3 {
            json_snap_3 = Some(world_json.snapshot().expect("script json snap 3"));
            local_snap_3 = Some(world_local.capture_local_rollback_state());
        }
    }

    world_json
        .restore(json_snap_3.as_ref().unwrap())
        .expect("script json restore 3");
    world_local
        .restore_local_rollback_state(local_snap_3.as_ref().unwrap())
        .expect("script local restore 3");
    assert_eq!(world_json.digest_v2(), world_local.digest_v2());

    prev_a = PlayerFrameInput::from_input_state(world_json.player_input(0));
    prev_b = PlayerFrameInput::from_input_state(world_local.player_input(0));
    for t in 4..=16u64 {
        let inp = if t % 2 == 0 {
            jump.clone()
        } else {
            PlayerFrameInput::idle()
        };
        inp.apply_to_input_state(&prev_a, world_json.player_input_mut(0));
        inp.apply_to_input_state(&prev_b, world_local.player_input_mut(0));
        prev_a = inp.clone();
        prev_b = inp;
        world_json.step_tick();
        world_local.step_tick();
        assert_eq!(
            world_json.digest_v2(),
            world_local.digest_v2(),
            "scripted digest_v2 mismatch at tick {t}"
        );
    }
    world_json.confirm_effects_up_to(16);
    world_local.confirm_effects_up_to(16);
    assert_eq!(world_json.in_memory_saves, world_local.in_memory_saves);
    assert_eq!(
        world_json.drain_confirmed_achievements(),
        world_local.drain_confirmed_achievements()
    );
}

#[test]
fn r2_4_multi_tick_rollback_burst_matches_reference_and_portable_late_join() {
    for (label, scene) in [
        ("3d_terrain_joints", make_3d_joints_terrain_scene()),
        ("2d_joints", make_2d_joints_controller_scene()),
    ] {
        let cfg = NetSimConfig {
            players: 2,
            ticks: 180,
            seed: 42,
            latency_ticks: 4,
            jitter_ticks: 2,
            packet_loss_pct: 25.0,
            reorder_pct: 30.0,
            input_delay_frames: 2,
            max_rollback_frames: 14,
            desync_check_interval: 15,
            input_redundancy: 12,
            inject_desync_tick: None,
        };
        let rep = run_net_simulation(&scene, None, &cfg, &|_| Ok(())).expect(label);
        assert!(rep.ok, "{label} net sim failed: {rep:?}");
        assert!(
            rep.all_peers_match_reference,
            "{label} peers diverged from reference"
        );
        assert!(
            rep.total_rollbacks > 0,
            "{label} expected multi-tick rollbacks under burst loss"
        );

        // Verify portable WorldSnapshot late-join / spectator restore matches RollbackSession peers.
        let hub = SimulatedNetHub::new(
            777,
            NetCondition {
                latency_ticks: 2,
                jitter_ticks: 1,
                packet_loss_pct: 15.0,
                reorder_pct: 20.0,
                duplicate_pct: 0.0,
            },
        );
        let mut w0 = World::from_scene(scene.clone(), None, 42);
        let mut w1 = World::from_scene(scene.clone(), None, 42);
        let rcfg0 = RollbackConfig {
            player_count: 2,
            local_player: 0,
            max_rollback_frames: 12,
            input_delay_frames: 2,
            desync_check_interval: 15,
            input_redundancy: 10,
        };
        let rcfg1 = RollbackConfig {
            local_player: 1,
            ..rcfg0.clone()
        };
        let mut s0 = RollbackSession::new(rcfg0.clone(), hub.peer(0), &w0).expect("s0");
        let mut s1 = RollbackSession::new(rcfg1, hub.peer(1), &w1).expect("s1");

        for step in 0..80u64 {
            hub.deliver_ready(step);
            if s0.current_tick() < 40 {
                let i0 = deterministic_player_input(0, s0.current_tick() + 1, 42);
                let _ = s0.advance_tick(&mut w0, i0).expect("s0 adv");
            } else {
                let _ = s0.pump_catchup(&mut w0).expect("s0 pump");
            }
            if s1.current_tick() < 40 {
                let i1 = deterministic_player_input(1, s1.current_tick() + 1, 42);
                let _ = s1.advance_tick(&mut w1, i1).expect("s1 adv");
            } else {
                let _ = s1.pump_catchup(&mut w1).expect("s1 pump");
            }
            if s0.confirmed_tick() >= 40 && s1.confirmed_tick() >= 40 {
                break;
            }
        }
        assert_eq!(w0.digest_v2(), w1.digest_v2());

        // Portable WorldSnapshot chunks from w0 -> spectator RollbackSession using local ring.
        let chunks = encode_snapshot_chunks(1, &w0).expect("encode portable chunks");
        assert!(!chunks.is_empty());
        let portable_snap = w0.snapshot().expect("portable snap");
        let mut w_spec = World::from_scene(scene, None, 1);
        let spec_sess = RollbackSession::from_snapshot_with_digest_version(
            rcfg0,
            hub.peer(2),
            portable_snap,
            &mut w_spec,
            true,
            DigestVersion::V2,
        )
        .expect("spectator from portable snapshot");
        assert_eq!(spec_sess.current_tick(), w0.clock.tick);
        assert_eq!(w_spec.digest_v2(), w0.digest_v2());
    }
}

#[test]
fn r2_4_local_rollback_ring_wraparound_and_timing_probe() {
    let scene = make_3d_joints_terrain_scene();
    let hub = SimulatedNetHub::new(1234, NetCondition::default());
    let mut w0 = World::from_scene(scene.clone(), None, 1);
    let mut w1 = World::from_scene(scene, None, 1);
    let cfg0 = RollbackConfig {
        player_count: 2,
        local_player: 0,
        max_rollback_frames: 8,
        input_delay_frames: 2,
        desync_check_interval: 30,
        input_redundancy: 6,
    };
    let cfg1 = RollbackConfig {
        local_player: 1,
        ..cfg0.clone()
    };
    let mut s0 = RollbackSession::new(cfg0, hub.peer(0), &w0).expect("s0");
    let mut s1 = RollbackSession::new(cfg1, hub.peer(1), &w1).expect("s1");

    // Step 160 ticks so the preallocated ring wraps around multiple times.
    let mut saw_advanced = 0u64;
    for step in 0..160u64 {
        hub.deliver_ready(step);
        let i0 = deterministic_player_input(0, s0.current_tick() + 1, 1);
        let i1 = deterministic_player_input(1, s1.current_tick() + 1, 1);
        if matches!(
            s0.advance_tick(&mut w0, i0).expect("adv0"),
            StepOutcome::Advanced { .. }
        ) {
            saw_advanced += 1;
        }
        let _ = s1.advance_tick(&mut w1, i1).expect("adv1");
    }
    let _ = s0.pump_catchup(&mut w0).expect("pump0");
    let _ = s1.pump_catchup(&mut w1).expect("pump1");
    assert!(saw_advanced >= 150);
    assert_eq!(w0.digest_v2(), w1.digest_v2());

    // Measure local typed capture/restore vs portable JSON snapshot/restore on the 3D scene.
    let iters = if cfg!(debug_assertions) { 10 } else { 100 };
    let mut local_slot = w0.capture_local_rollback_state();
    let t_local_cap = Instant::now();
    for _ in 0..iters {
        w0.capture_local_rollback_state_into(&mut local_slot);
    }
    let local_cap_us = t_local_cap.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_local_rest = Instant::now();
    for _ in 0..iters {
        w0.restore_local_rollback_state(&local_slot)
            .expect("local restore");
    }
    let local_rest_us = t_local_rest.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let json_snap = w0.snapshot().expect("json snap");
    let t_json_cap = Instant::now();
    for _ in 0..iters {
        let s = w0.snapshot().expect("json snap");
        std::hint::black_box(s);
    }
    let json_cap_us = t_json_cap.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_json_rest = Instant::now();
    for _ in 0..iters {
        w0.restore(&json_snap).expect("json restore");
    }
    let json_rest_us = t_json_rest.elapsed().as_secs_f64() * 1e6 / iters as f64;

    println!(
        "R2.4 3D+Terrain+Joints snapshot/restore ({iters} iters, release={}): local_cap={local_cap_us:.1} us vs json_cap={json_cap_us:.1} us ({:.2}x) | local_restore={local_rest_us:.1} us vs json_restore={json_rest_us:.1} us ({:.2}x)",
        !cfg!(debug_assertions),
        json_cap_us / local_cap_us.max(0.01),
        json_rest_us / local_rest_us.max(0.01),
    );
    let _ = BTreeSet::<String>::new();
}
