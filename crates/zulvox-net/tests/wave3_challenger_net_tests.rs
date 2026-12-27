use std::sync::{Arc, Mutex};
use std::time::Duration;

use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    MultiplayerConfig, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, SpawnComponent,
};
use zulvox_net::{
    BTN_ACTION1, BTN_JUMP, CoordinatorState, DisconnectReason, PlayerFrameInput, RuntimeTier,
    SessionCoordinator, SessionCoordinatorConfig,
};
use zulvox_sim::{ScriptEngine, ScriptReloadResult, ScriptStats, SimEvent, World};

fn challenger_net_scene(players: u8) -> SceneDocument {
    let mut entities = vec![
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
    ];
    for i in 0..players {
        entities.push(
            EntityDoc::new(format!("p{i}"), format!("P{i}"))
                .with_position([(i as f32) * 2.5, 1.0, 0.0])
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(i),
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.4),
                    height: Some(1.6),
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: None,
                    restitution: None,
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ControllerKind::Character3d,
                    speed: 6.0,
                    jump: 7.0,
                    gravity: None,
                    max_fall_speed: Some(40.0),
                    accel: None,
                    decel: None,
                    step_height: Some(0.3),
                    slope_limit_deg: Some(45.0),
                    player_index: Some(i),
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: true,
                    coyote_time_s: 0.0,
                    jump_buffer_s: 0.0,
                })),
        );
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "N2Challenger".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: players.clamp(1, 4),
                max_rollback_frames: 16,
                input_delay_frames: 2,
                desync_check_interval: 10,
                input_redundancy: 8,
                split_screen: None,
                lobby: None,
            }),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

fn pump(coords: &mut [(&mut SessionCoordinator, &mut World)], rounds: usize, now_ms: &mut u64) {
    for _ in 0..rounds {
        *now_ms += 4;
        for (c, w) in coords.iter_mut() {
            c.poll(w, *now_ms).expect("poll");
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn n2_challenger_late_join_while_holding_immediate_release_and_web_tier_reject() {
    let scene = challenger_net_scene(2);
    let seed = 555u64;
    let mut w0 = World::from_scene(scene.clone(), None, seed);
    let mut w1 = World::from_scene(scene.clone(), None, seed);
    let mut w_web = World::from_scene(scene, None, seed);

    struct EdgeProbe {
        releases: Arc<Mutex<Vec<u64>>>,
    }
    impl ScriptEngine for EdgeProbe {
        fn init_world(&mut self, _world: &mut World) -> Result<(), String> {
            Ok(())
        }
        fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
            if world.player_input(0).buttons_released.contains("action1") {
                self.releases.lock().unwrap().push(world.clock.tick);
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

    let host_rel = Arc::new(Mutex::new(Vec::new()));
    let join_rel = Arc::new(Mutex::new(Vec::new()));
    w0.attach_script_engine(Box::new(EdgeProbe {
        releases: Arc::clone(&host_rel),
    }))
    .unwrap();
    w1.attach_script_engine(Box::new(EdgeProbe {
        releases: Arc::clone(&join_rel),
    }))
    .unwrap();

    let mut c0 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "CHALL-N2".to_string(),
        local_name: "Host".to_string(),
        max_players: 2,
        allow_late_join: true,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        desync_check_interval: 10,
        ..SessionCoordinatorConfig::default()
    });
    let host_addr = c0.host("127.0.0.1:0", &w0).unwrap();
    c0.start_match(&mut w0).unwrap();

    // 1. Web JS tier trying to join native Rapier rollback as a player must be rejected!
    let mut c_web = SessionCoordinator::new(SessionCoordinatorConfig {
        local_name: "Browser".to_string(),
        runtime_tier: RuntimeTier::WebJsApprox,
        ..SessionCoordinatorConfig::default()
    });
    c_web.join("127.0.0.1:0", host_addr, &w_web, false).unwrap();
    let mut now_ms = 50u64;
    pump(
        &mut [(&mut c0, &mut w0), (&mut c_web, &mut w_web)],
        15,
        &mut now_ms,
    );
    assert!(
        matches!(
            c_web.state(),
            CoordinatorState::Disconnected {
                reason: DisconnectReason::IncompatibleRuntimeTier(_)
            }
        ),
        "web-js player must be rejected from native rollback, got {:?}",
        c_web.state()
    );

    // 2. Host holds BTN_ACTION1 + BTN_JUMP across ticks 5..=18, then peer 1 late-joins at tick 18.
    let held = PlayerFrameInput::from_move_and_buttons([0.25, 0.0], BTN_ACTION1 | BTN_JUMP);
    for t in 1..=18u64 {
        now_ms += 16;
        let inp = if t >= 5 {
            held.clone()
        } else {
            PlayerFrameInput::idle()
        };
        let _ = c0.step_tick(&mut w0, inp, now_ms).unwrap();
    }
    assert!(w0.player_input(0).held("action1"));

    let mut c1 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "CHALL-N2".to_string(),
        local_name: "Joiner".to_string(),
        max_players: 2,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        desync_check_interval: 10,
        ..SessionCoordinatorConfig::default()
    });
    c1.join("127.0.0.1:0", host_addr, &w1, false).unwrap();
    pump(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        25,
        &mut now_ms,
    );
    assert_eq!(*c1.state(), CoordinatorState::Playing);
    assert_eq!(c1.rollback_session().unwrap().current_tick(), 18);
    assert!(w1.player_input(0).held("action1"));

    // Immediately on tick 19 (first tick after join!), Host releases BTN_ACTION1 while keeping BTN_JUMP held.
    // With delay=2, release edge must fire on tick 21 on BOTH host and late-joiner.
    let released_action1 = PlayerFrameInput::from_move_and_buttons([0.25, 0.0], BTN_JUMP);
    for _ in 19..=45u64 {
        now_ms += 16;
        if c0.rollback_session().unwrap().current_tick() < 45 {
            let _ = c0.step_tick(&mut w0, released_action1.clone(), now_ms);
        } else {
            let _ = c0.pump_catchup(&mut w0, now_ms);
        }
        if c1.rollback_session().unwrap().current_tick() < 45 {
            let _ = c1.step_tick(&mut w1, PlayerFrameInput::idle(), now_ms);
        } else {
            let _ = c1.pump_catchup(&mut w1, now_ms);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    for _ in 0..20 {
        now_ms += 16;
        let _ = c0.pump_catchup(&mut w0, now_ms);
        let _ = c1.pump_catchup(&mut w1, now_ms);
        std::thread::sleep(Duration::from_millis(1));
    }

    assert!(host_rel.lock().unwrap().contains(&21));
    assert!(join_rel.lock().unwrap().contains(&21));
    assert!(!w1.player_input(0).held("action1"));
    assert!(w1.player_input(0).held("jump"));
    assert_eq!(
        c0.rollback_session().unwrap().digest_at(45),
        c1.rollback_session().unwrap().digest_at(45)
    );
}

#[test]
fn n2_challenger_late_join_when_release_already_queued_in_delayed_window() {
    let scene = challenger_net_scene(2);
    let seed = 888u64;
    let mut w0 = World::from_scene(scene.clone(), None, seed);
    let mut w1 = World::from_scene(scene, None, seed);

    struct EdgeProbe {
        releases: Arc<Mutex<Vec<u64>>>,
    }
    impl ScriptEngine for EdgeProbe {
        fn init_world(&mut self, _world: &mut World) -> Result<(), String> {
            Ok(())
        }
        fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
            if world.player_input(0).buttons_released.contains("action1") {
                self.releases.lock().unwrap().push(world.clock.tick);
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

    let host_rel = Arc::new(Mutex::new(Vec::new()));
    let join_rel = Arc::new(Mutex::new(Vec::new()));
    w0.attach_script_engine(Box::new(EdgeProbe {
        releases: Arc::clone(&host_rel),
    }))
    .unwrap();
    w1.attach_script_engine(Box::new(EdgeProbe {
        releases: Arc::clone(&join_rel),
    }))
    .unwrap();

    let mut c0 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "CHALL-WIN".to_string(),
        local_name: "Host".to_string(),
        max_players: 2,
        allow_late_join: true,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        desync_check_interval: 10,
        ..SessionCoordinatorConfig::default()
    });
    let host_addr = c0.host("127.0.0.1:0", &w0).unwrap();
    c0.start_match(&mut w0).unwrap();

    let mut now_ms = 50u64;
    let held = PlayerFrameInput::from_move_and_buttons([0.0, 0.0], BTN_ACTION1);
    for t in 1..=17u64 {
        now_ms += 16;
        let inp = if t >= 5 {
            held.clone()
        } else {
            PlayerFrameInput::idle()
        };
        let _ = c0.step_tick(&mut w0, inp, now_ms).unwrap();
    }
    // On tick 18 (join tick!), Host releases BTN_ACTION1 -> queued in delayed window for tick 20!
    now_ms += 16;
    let _ = c0
        .step_tick(&mut w0, PlayerFrameInput::idle(), now_ms)
        .unwrap();
    assert!(w0.player_input(0).held("action1"));

    let mut c1 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "CHALL-WIN".to_string(),
        local_name: "Joiner".to_string(),
        max_players: 2,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        desync_check_interval: 10,
        ..SessionCoordinatorConfig::default()
    });
    c1.join("127.0.0.1:0", host_addr, &w1, false).unwrap();
    pump(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        25,
        &mut now_ms,
    );
    assert_eq!(c1.rollback_session().unwrap().current_tick(), 18);

    for _ in 19..=40u64 {
        now_ms += 16;
        if c0.rollback_session().unwrap().current_tick() < 40 {
            let _ = c0.step_tick(&mut w0, PlayerFrameInput::idle(), now_ms);
        } else {
            let _ = c0.pump_catchup(&mut w0, now_ms);
        }
        if c1.rollback_session().unwrap().current_tick() < 40 {
            let _ = c1.step_tick(&mut w1, PlayerFrameInput::idle(), now_ms);
        } else {
            let _ = c1.pump_catchup(&mut w1, now_ms);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    for _ in 0..20 {
        now_ms += 16;
        let _ = c0.pump_catchup(&mut w0, now_ms);
        let _ = c1.pump_catchup(&mut w1, now_ms);
        std::thread::sleep(Duration::from_millis(1));
    }

    assert!(
        host_rel.lock().unwrap().contains(&20),
        "host missing release at tick 20: {:?}",
        host_rel.lock().unwrap()
    );
    assert!(
        join_rel.lock().unwrap().contains(&20),
        "joiner missing release at tick 20: {:?}",
        join_rel.lock().unwrap()
    );
    assert_eq!(
        c0.rollback_session().unwrap().digest_at(40),
        c1.rollback_session().unwrap().digest_at(40)
    );
}
