use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    MultiplayerConfig, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, SpawnComponent,
};
use zulvox_net::{
    BTN_ACTION1, BTN_JUMP, CatchingUpPhase, CoordinatorEvent, CoordinatorState, DisconnectReason,
    JoiningPhase, LobbyPhase, NetCondition, NetError, NetPacket, NetTransport, PlayerFrameInput,
    RollbackConfig, RollbackSession, RuntimeTier, SessionCoordinator, SessionCoordinatorConfig,
    SessionManifestCompat, deterministic_player_input, encode_snapshot_chunks,
};
use zulvox_sim::{ScriptEngine, ScriptReloadResult, ScriptStats, SimEvent, World};

fn n2_arena_scene(players: u8) -> SceneDocument {
    let mut entities = vec![
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -0.5, 0.0])
            .with_tag("ground")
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
        let x = (i as f32 - (players as f32 - 1.0) * 0.5) * 3.0;
        entities.push(
            EntityDoc::new(format!("p{i}"), format!("Player {}", i + 1))
                .with_position([x, 1.0, 0.0])
                .with_tag("player")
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
                    friction: Some(0.0),
                    restitution: Some(0.0),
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
            name: "N2SessionArena".to_string(),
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
                desync_check_interval: 15,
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

fn pump_all(coords: &mut [(&mut SessionCoordinator, &mut World)], rounds: usize, now_ms: &mut u64) {
    for _ in 0..rounds {
        *now_ms += 4;
        for (c, w) in coords.iter_mut() {
            c.poll(w, *now_ms).expect("poll");
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn n2_full_lifecycle_discover_join_ready_start_play_with_faults_and_leave() {
    let scene = n2_arena_scene(3);
    let seed = 101u64;

    let mut w0 = World::from_scene(scene.clone(), None, seed);
    let mut w1 = World::from_scene(scene.clone(), None, seed);
    let mut w2 = World::from_scene(scene, None, seed);

    let mut c0 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "M10-ALPHA".to_string(),
        local_name: "Host".to_string(),
        max_players: 3,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        input_redundancy: 10,
        desync_check_interval: 15,
        ..SessionCoordinatorConfig::default()
    });
    assert_eq!(*c0.state(), CoordinatorState::Idle);

    let host_addr = c0.host("127.0.0.1:0", &w0).expect("host bind");
    assert_eq!(*c0.state(), CoordinatorState::Hosting);

    // Client 1 discovers the host over UDP LAN discovery before joining.
    let mut c1 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "M10-ALPHA".to_string(),
        local_name: "Peer1".to_string(),
        max_players: 3,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        input_redundancy: 10,
        desync_check_interval: 15,
        ..SessionCoordinatorConfig::default()
    });
    let disc_addr = c1
        .start_discovery("127.0.0.1:0".parse().unwrap())
        .expect("discovery bind");
    assert_eq!(*c1.state(), CoordinatorState::Discovering);
    c0.enable_discovery_beacon(disc_addr, "N2SessionArena")
        .expect("beacon");
    c0.announce_lobby().expect("announce");
    std::thread::sleep(Duration::from_millis(10));
    let found = c1.poll_discovery();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].room_code, "M10-ALPHA");
    let discovered_host: SocketAddr = found[0].host_addr.parse().unwrap();
    assert_eq!(discovered_host, host_addr);

    c0.open_lobby().expect("open lobby");
    assert_eq!(
        *c0.state(),
        CoordinatorState::Lobby {
            phase: LobbyPhase::ReadySync
        }
    );

    let mut c2 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "M10-ALPHA".to_string(),
        local_name: "Peer2".to_string(),
        max_players: 3,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        input_redundancy: 10,
        desync_check_interval: 15,
        ..SessionCoordinatorConfig::default()
    });

    c1.join("127.0.0.1:0", host_addr, &w1, false)
        .expect("c1 join");
    assert_eq!(
        *c1.state(),
        CoordinatorState::Joining {
            phase: JoiningPhase::NegotiatingManifest
        }
    );
    c2.join("127.0.0.1:0", host_addr, &w2, false)
        .expect("c2 join");

    let mut now_ms = 10u64;
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1), (&mut c2, &mut w2)],
        20,
        &mut now_ms,
    );

    assert_eq!(
        *c1.state(),
        CoordinatorState::Lobby {
            phase: LobbyPhase::ReadySync
        }
    );
    assert_eq!(
        *c2.state(),
        CoordinatorState::Lobby {
            phase: LobbyPhase::ReadySync
        }
    );
    assert_eq!(c1.local_player_index(), Some(1));
    assert_eq!(c2.local_player_index(), Some(2));
    assert!(!c0.can_start(), "cannot start before clients ready");

    c1.set_ready(true).expect("c1 ready");
    c2.set_ready(true).expect("c2 ready");
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1), (&mut c2, &mut w2)],
        15,
        &mut now_ms,
    );
    assert!(c0.can_start(), "host should be ready to start");

    c0.start_match(&mut w0).expect("start match");
    assert_eq!(*c0.state(), CoordinatorState::Playing);
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1), (&mut c2, &mut w2)],
        20,
        &mut now_ms,
    );
    assert_eq!(*c1.state(), CoordinatorState::Playing);
    assert_eq!(*c2.state(), CoordinatorState::Playing);

    // Enable real UDP packet loss + reorder + latency during active play.
    let fault = NetCondition {
        latency_ticks: 1,
        jitter_ticks: 1,
        packet_loss_pct: 12.0,
        reorder_pct: 20.0,
        duplicate_pct: 5.0,
    };
    c0.set_net_condition(11, fault, 60);
    c1.set_net_condition(22, fault, 60);
    c2.set_net_condition(33, fault, 60);

    let target_ticks = 90u64;
    for step in 0..260u64 {
        now_ms += 16;
        if c0.rollback_session().unwrap().current_tick() < target_ticks {
            let t = c0.rollback_session().unwrap().current_tick() + 1;
            let _ = c0.step_tick(&mut w0, deterministic_player_input(0, t, seed), now_ms);
        } else {
            let _ = c0.pump_catchup(&mut w0, now_ms);
        }
        if c1.rollback_session().unwrap().current_tick() < target_ticks {
            let t = c1.rollback_session().unwrap().current_tick() + 1;
            let _ = c1.step_tick(&mut w1, deterministic_player_input(1, t, seed), now_ms);
        } else {
            let _ = c1.pump_catchup(&mut w1, now_ms);
        }
        if c2.rollback_session().unwrap().current_tick() < target_ticks {
            let t = c2.rollback_session().unwrap().current_tick() + 1;
            let _ = c2.step_tick(&mut w2, deterministic_player_input(2, t, seed), now_ms);
        } else {
            let _ = c2.pump_catchup(&mut w2, now_ms);
        }

        if step > 10
            && c0.rollback_session().unwrap().confirmed_tick() >= target_ticks
            && c1.rollback_session().unwrap().confirmed_tick() >= target_ticks
            && c2.rollback_session().unwrap().confirmed_tick() >= target_ticks
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    c0.clear_net_condition();
    c1.clear_net_condition();
    c2.clear_net_condition();
    for _ in 0..20 {
        now_ms += 16;
        let _ = c0.pump_catchup(&mut w0, now_ms);
        let _ = c1.pump_catchup(&mut w1, now_ms);
        let _ = c2.pump_catchup(&mut w2, now_ms);
        std::thread::sleep(Duration::from_millis(1));
    }

    let d0 = c0.rollback_session().unwrap().digest_at(target_ticks);
    let d1 = c1.rollback_session().unwrap().digest_at(target_ticks);
    let d2 = c2.rollback_session().unwrap().digest_at(target_ticks);
    assert!(d0.is_some());
    assert_eq!(d0, d1, "peer 1 digest must match host");
    assert_eq!(d0, d2, "peer 2 digest must match host");
    assert!(c0.rollback_session().unwrap().desync_reports().is_empty());

    // Graceful leave by Peer 2 notifies Host and updates lobby.
    let _ = c0.drain_events();
    c2.leave(DisconnectReason::LocalLeave).expect("c2 leave");
    assert_eq!(
        *c2.state(),
        CoordinatorState::Disconnected {
            reason: DisconnectReason::LocalLeave
        }
    );
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        15,
        &mut now_ms,
    );
    let host_evs = c0.drain_events();
    assert!(
        host_evs.iter().any(|e| matches!(
            e,
            CoordinatorEvent::PeerLeft {
                player_index: Some(2),
                ..
            }
        )),
        "host must observe PeerLeft for player 2: {host_evs:?}"
    );
    assert_eq!(c0.lobby().unwrap().players_connected(), 2);

    // Host closing notifies Peer 1.
    c0.leave(DisconnectReason::HostClosed).expect("host close");
    pump_all(&mut [(&mut c1, &mut w1)], 15, &mut now_ms);
    assert_eq!(
        *c1.state(),
        CoordinatorState::Disconnected {
            reason: DisconnectReason::HostClosed
        }
    );
}

#[test]
fn n2_late_join_transfers_held_buttons_and_delayed_window_emitting_release_edge() {
    let scene = n2_arena_scene(2);
    let seed = 77u64;
    let mut w0 = World::from_scene(scene.clone(), None, seed);
    let mut w1 = World::from_scene(scene, None, seed);

    struct ReleaseProbe(Arc<Mutex<Vec<u64>>>);
    impl ScriptEngine for ReleaseProbe {
        fn init_world(&mut self, _world: &mut World) -> Result<(), String> {
            Ok(())
        }
        fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
            if world.player_input(0).buttons_released.contains("jump") {
                self.0.lock().unwrap().push(world.clock.tick);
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

    let host_releases = Arc::new(Mutex::new(Vec::new()));
    let joiner_releases = Arc::new(Mutex::new(Vec::new()));
    w0.attach_script_engine(Box::new(ReleaseProbe(Arc::clone(&host_releases))))
        .unwrap();
    w1.attach_script_engine(Box::new(ReleaseProbe(Arc::clone(&joiner_releases))))
        .unwrap();

    let mut c0 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "LATEJOIN".to_string(),
        local_name: "Host".to_string(),
        max_players: 2,
        allow_late_join: true,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        desync_check_interval: 10,
        ..SessionCoordinatorConfig::default()
    });
    let host_addr = c0.host("127.0.0.1:0", &w0).expect("host");
    c0.start_match(&mut w0).expect("solo start");
    assert_eq!(*c0.state(), CoordinatorState::Playing);

    // Advance 25 ticks; hold BTN_JUMP + BTN_ACTION1 from tick 10..=25 so buttons are held across join
    // and queued inside the input_delay_frames = 2 window (ticks 26 and 27)!
    let mut now_ms = 100u64;
    let held_input = PlayerFrameInput::from_move_and_buttons([0.5, 0.0], BTN_JUMP | BTN_ACTION1);
    for t in 1..=25u64 {
        now_ms += 16;
        let inp = if t >= 10 {
            held_input.clone()
        } else {
            PlayerFrameInput::idle()
        };
        let _ = c0.step_tick(&mut w0, inp, now_ms).expect("host step");
    }
    assert!(w0.player_input(0).held("jump"));
    assert!(w0.player_input(0).held("action1"));

    // Late-join Peer 1 while buttons are held across the join boundary!
    let mut c1 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "LATEJOIN".to_string(),
        local_name: "LateJoiner".to_string(),
        max_players: 2,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        desync_check_interval: 10,
        ..SessionCoordinatorConfig::default()
    });
    c1.join("127.0.0.1:0", host_addr, &w1, false)
        .expect("late join");
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        30,
        &mut now_ms,
    );

    assert_eq!(*c1.state(), CoordinatorState::Playing);
    assert_eq!(c1.local_player_index(), Some(1));
    assert_eq!(
        c1.rollback_session().unwrap().current_tick(),
        25,
        "late joiner must install snapshot at tick 25"
    );
    assert!(
        w1.player_input(0).held("jump"),
        "late joiner must preserve host's held jump button at join tick"
    );
    assert!(
        w1.player_input(0).held("action1"),
        "late joiner must preserve host's held action1 button at join tick"
    );

    // On tick 26, Host RELEASES BTN_JUMP while keeping BTN_ACTION1 held!
    // With input_delay_frames=2, that release takes effect at tick 28 (26 + 2).
    let only_action1 = PlayerFrameInput::from_move_and_buttons([0.5, 0.0], BTN_ACTION1);
    let p1_move = PlayerFrameInput::from_move_and_buttons([-0.5, 0.0], 0);

    for _ in 26..=60u64 {
        now_ms += 16;
        if c0.rollback_session().unwrap().current_tick() < 60 {
            let _ = c0.step_tick(&mut w0, only_action1.clone(), now_ms);
        } else {
            let _ = c0.pump_catchup(&mut w0, now_ms);
        }
        if c1.rollback_session().unwrap().current_tick() < 60 {
            let _ = c1.step_tick(&mut w1, p1_move.clone(), now_ms);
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

    let host_rel = host_releases.lock().unwrap().clone();
    let joiner_rel = joiner_releases.lock().unwrap().clone();
    assert!(
        host_rel.contains(&28),
        "host should emit jump release edge at tick 28, got {host_rel:?}"
    );
    assert!(
        joiner_rel.contains(&28),
        "late-joiner must emit jump release edge at exact tick 28 across join, got {joiner_rel:?}"
    );
    assert!(!w1.player_input(0).held("jump"));
    assert!(w1.player_input(0).held("action1"));
    assert_eq!(
        c0.rollback_session().unwrap().digest_at(60),
        c1.rollback_session().unwrap().digest_at(60),
        "host and late-joiner must converge to identical StateDigest after held-button release"
    );
}

#[test]
fn n2_spectator_joins_mid_match_via_catching_up_and_converges() {
    let scene = n2_arena_scene(2);
    let seed = 303u64;
    let mut w0 = World::from_scene(scene.clone(), None, seed);
    let mut w1 = World::from_scene(scene.clone(), None, seed);
    let mut ws = World::from_scene(scene, None, seed);

    let mut c0 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "SPEC".to_string(),
        max_players: 2,
        input_delay_frames: 1,
        max_rollback_frames: 12,
        ..SessionCoordinatorConfig::default()
    });
    let mut c1 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "SPEC".to_string(),
        max_players: 2,
        input_delay_frames: 1,
        max_rollback_frames: 12,
        ..SessionCoordinatorConfig::default()
    });
    let host_addr = c0.host("127.0.0.1:0", &w0).unwrap();
    c1.join("127.0.0.1:0", host_addr, &w1, false).unwrap();

    let mut now_ms = 10u64;
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        15,
        &mut now_ms,
    );
    c1.set_ready(true).unwrap();
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        10,
        &mut now_ms,
    );
    c0.start_match(&mut w0).unwrap();
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        15,
        &mut now_ms,
    );

    // Play 20 ticks before spectator joins.
    for _ in 1..=20u64 {
        now_ms += 16;
        let t0 = c0.rollback_session().unwrap().current_tick() + 1;
        let t1 = c1.rollback_session().unwrap().current_tick() + 1;
        let _ = c0.step_tick(&mut w0, deterministic_player_input(0, t0, seed), now_ms);
        let _ = c1.step_tick(&mut w1, deterministic_player_input(1, t1, seed), now_ms);
        std::thread::sleep(Duration::from_millis(1));
    }
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1)],
        10,
        &mut now_ms,
    );

    // Spectator joins mid-match.
    let mut cs = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "SPEC".to_string(),
        local_name: "Watcher".to_string(),
        max_players: 2,
        input_delay_frames: 1,
        max_rollback_frames: 12,
        ..SessionCoordinatorConfig::default()
    });
    cs.join("127.0.0.1:0", host_addr, &ws, true).unwrap();
    pump_all(
        &mut [(&mut c0, &mut w0), (&mut c1, &mut w1), (&mut cs, &mut ws)],
        30,
        &mut now_ms,
    );
    assert_eq!(*cs.state(), CoordinatorState::Spectating);
    assert!(cs.is_spectator());
    let cs_evs = cs.drain_events();
    assert!(
        cs_evs.iter().any(|e| matches!(
            e,
            CoordinatorEvent::StateChanged(CoordinatorState::CatchingUp {
                phase: CatchingUpPhase::SnapshotInstall
            })
        )),
        "spectator must transition through CatchingUp(SnapshotInstall): {cs_evs:?}"
    );

    // Continue through tick 60.
    for _ in 0..90u64 {
        now_ms += 16;
        if c0.rollback_session().unwrap().current_tick() < 60 {
            let t = c0.rollback_session().unwrap().current_tick() + 1;
            let _ = c0.step_tick(&mut w0, deterministic_player_input(0, t, seed), now_ms);
        } else {
            let _ = c0.pump_catchup(&mut w0, now_ms);
        }
        if c1.rollback_session().unwrap().current_tick() < 60 {
            let t = c1.rollback_session().unwrap().current_tick() + 1;
            let _ = c1.step_tick(&mut w1, deterministic_player_input(1, t, seed), now_ms);
        } else {
            let _ = c1.pump_catchup(&mut w1, now_ms);
        }
        if cs.rollback_session().unwrap().current_tick() < 60 {
            let _ = cs.step_tick(&mut ws, PlayerFrameInput::idle(), now_ms);
        } else {
            let _ = cs.pump_catchup(&mut ws, now_ms);
        }
        if c0.rollback_session().unwrap().confirmed_tick() >= 60
            && c1.rollback_session().unwrap().confirmed_tick() >= 60
            && cs.rollback_session().unwrap().confirmed_tick() >= 60
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    let d0 = c0.rollback_session().unwrap().digest_at(60);
    let d1 = c1.rollback_session().unwrap().digest_at(60);
    let ds = cs.rollback_session().unwrap().digest_at(60);
    assert!(d0.is_some());
    assert_eq!(d0, d1);
    assert_eq!(d0, ds, "spectator must converge to exact host digest");
}

#[test]
fn n2_manifest_mismatch_and_web_js_runtime_tier_boundary_enforced() {
    let scene = n2_arena_scene(2);
    let mut w0 = World::from_scene(scene.clone(), None, 1);

    let mut c0 = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "BOUNDARY".to_string(),
        runtime_tier: RuntimeTier::NativeRapier,
        ..SessionCoordinatorConfig::default()
    });
    let host_addr = c0.host("127.0.0.1:0", &w0).unwrap();

    // 1. Tick rate mismatch -> ManifestMismatch
    let mut w_bad_hz = World::from_scene(scene.clone(), None, 1);
    w_bad_hz.clock.tick_rate = 30;
    let mut c_bad_hz = SessionCoordinator::new(SessionCoordinatorConfig::default());
    c_bad_hz
        .join("127.0.0.1:0", host_addr, &w_bad_hz, false)
        .unwrap();

    // 2. Scene digest mismatch -> ManifestMismatch
    let mut other_scene = scene.clone();
    other_scene
        .entities
        .push(EntityDoc::new("extra_box", "Extra"));
    let w_bad_scene = World::from_scene(other_scene, None, 1);
    let mut c_bad_scene = SessionCoordinator::new(SessionCoordinatorConfig::default());
    c_bad_scene
        .join("127.0.0.1:0", host_addr, &w_bad_scene, false)
        .unwrap();

    // 3. Contract version mismatch -> ManifestMismatch
    let mut bad_contract_manifest = SessionManifestCompat::from_world(
        &w0,
        RuntimeTier::NativeRapier,
        zulvox_sim::DigestVersion::V2,
    );
    bad_contract_manifest.contract_version = "2.9.0".to_string();
    let mut c_bad_contract = SessionCoordinator::new(SessionCoordinatorConfig::default());
    c_bad_contract
        .join_with_manifest("127.0.0.1:0", host_addr, bad_contract_manifest, false)
        .unwrap();

    // 4. WebJsApprox attempting deterministic native rollback -> IncompatibleRuntimeTier
    let mut c_web_player = SessionCoordinator::new(SessionCoordinatorConfig {
        local_name: "WebPlayer".to_string(),
        runtime_tier: RuntimeTier::WebJsApprox,
        ..SessionCoordinatorConfig::default()
    });
    c_web_player
        .join("127.0.0.1:0", host_addr, &w0, false)
        .unwrap();

    // 5. WebJsApprox requesting read-only spectate/relay state -> ALLOWED!
    let mut c_web_spec = SessionCoordinator::new(SessionCoordinatorConfig {
        local_name: "WebSpectator".to_string(),
        runtime_tier: RuntimeTier::WebJsApprox,
        ..SessionCoordinatorConfig::default()
    });
    c_web_spec
        .join("127.0.0.1:0", host_addr, &w0, true)
        .unwrap();

    let mut now_ms = 10u64;
    let mut w_bad_scene_mut = w_bad_scene;
    let mut w_bad_contract = World::from_scene(scene.clone(), None, 1);
    let mut w_web_player = World::from_scene(scene.clone(), None, 1);
    let mut w_web_spec = World::from_scene(scene, None, 1);
    pump_all(
        &mut [
            (&mut c0, &mut w0),
            (&mut c_bad_hz, &mut w_bad_hz),
            (&mut c_bad_scene, &mut w_bad_scene_mut),
            (&mut c_bad_contract, &mut w_bad_contract),
            (&mut c_web_player, &mut w_web_player),
            (&mut c_web_spec, &mut w_web_spec),
        ],
        20,
        &mut now_ms,
    );

    assert!(
        matches!(
            c_bad_hz.state(),
            CoordinatorState::Disconnected {
                reason: DisconnectReason::ManifestMismatch(_)
            }
        ),
        "expected ManifestMismatch for tick_rate, got {:?}",
        c_bad_hz.state()
    );
    assert!(
        matches!(
            c_bad_scene.state(),
            CoordinatorState::Disconnected {
                reason: DisconnectReason::ManifestMismatch(_)
            }
        ),
        "expected ManifestMismatch for scene_digest, got {:?}",
        c_bad_scene.state()
    );
    assert!(
        matches!(
            c_bad_contract.state(),
            CoordinatorState::Disconnected {
                reason: DisconnectReason::ManifestMismatch(_)
            }
        ),
        "expected ManifestMismatch for contract_version, got {:?}",
        c_bad_contract.state()
    );
    match c_web_player.state() {
        CoordinatorState::Disconnected {
            reason: DisconnectReason::IncompatibleRuntimeTier(msg),
        } => {
            assert!(
                msg.contains("web-js cannot join native Rapier rollback"),
                "unexpected diagnostic message: {msg}"
            );
        }
        other => panic!("expected IncompatibleRuntimeTier, got {other:?}"),
    }
    assert_eq!(
        *c_web_spec.state(),
        CoordinatorState::Lobby {
            phase: LobbyPhase::ReadySync
        },
        "web-js read-only spectator should be allowed into lobby/spectating"
    );
}

#[test]
fn n2_world_ui_lobby_commands_defer_to_confirmed_coordinator_state() {
    let scene = n2_arena_scene(2);
    let mut w_host = World::from_scene(scene.clone(), None, 5);
    let mut w_client = World::from_scene(scene, None, 5);

    w_host.set_net_coordinator_attached(true);
    w_client.set_net_coordinator_attached(true);

    // UI action emits command WITHOUT optimistic local-only mutation!
    w_host.apply_net_lobby_action("ui-net-host").unwrap();
    assert_eq!(
        w_host.net_lobby().mode,
        "offline",
        "World.net_lobby must NOT optimistically mutate when coordinator is attached"
    );

    let mut c_host = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "UI-SYNC".to_string(),
        max_players: 2,
        ..SessionCoordinatorConfig::default()
    });
    let mut now_ms = 10u64;
    c_host
        .process_world_commands(&mut w_host, "127.0.0.1:0", now_ms)
        .unwrap();
    assert_eq!(w_host.net_lobby().mode, "hosting");
    assert_eq!(w_host.net_lobby().session_state.as_deref(), Some("hosting"));
    let host_addr = c_host.local_addr().unwrap();

    // Client triggers ui-net-join:<addr> -> no optimistic mutation until JoinAccept arrives.
    w_client
        .apply_net_lobby_action(&format!("ui-net-join:{host_addr}"))
        .unwrap();
    assert_eq!(w_client.net_lobby().mode, "offline");

    let mut c_client = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "UI-SYNC".to_string(),
        local_name: "UiGuest".to_string(),
        max_players: 2,
        ..SessionCoordinatorConfig::default()
    });
    c_client
        .process_world_commands(&mut w_client, "127.0.0.1:0", now_ms)
        .unwrap();
    assert_eq!(w_client.net_lobby().mode, "joining");

    for _ in 0..20 {
        now_ms += 5;
        c_host
            .process_world_commands(&mut w_host, "127.0.0.1:0", now_ms)
            .unwrap();
        c_client
            .process_world_commands(&mut w_client, "127.0.0.1:0", now_ms)
            .unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(w_client.net_lobby().mode, "joined");
    assert_eq!(
        w_client.net_lobby().session_state.as_deref(),
        Some("lobby:ready_sync")
    );
    assert!(!w_client.net_lobby().ready);

    // Toggle ready via UI action -> confirmed by host LobbyState!
    w_client.apply_net_lobby_action("ui-net-ready").unwrap();
    assert!(
        !w_client.net_lobby().ready,
        "ready must stay false until coordinator confirms"
    );
    for _ in 0..20 {
        now_ms += 5;
        c_client
            .process_world_commands(&mut w_client, "127.0.0.1:0", now_ms)
            .unwrap();
        c_host
            .process_world_commands(&mut w_host, "127.0.0.1:0", now_ms)
            .unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(w_client.net_lobby().ready);

    // Leave via UI action -> confirmed disconnected.
    w_client.apply_net_lobby_action("ui-net-leave").unwrap();
    c_client
        .process_world_commands(&mut w_client, "127.0.0.1:0", now_ms)
        .unwrap();
    assert_eq!(w_client.net_lobby().mode, "disconnected");
}

#[test]
fn n2_peer_timeout_and_rollback_session_handles_lobby_disconnect_snapshot_packets() {
    let scene = n2_arena_scene(2);
    let mut w = World::from_scene(scene.clone(), None, 9);

    // 1. Coordinator timeout during Joining(NegotiatingManifest).
    let mut c_timeout = SessionCoordinator::new(SessionCoordinatorConfig {
        peer_timeout_ms: 40,
        ..SessionCoordinatorConfig::default()
    });
    let dead_addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
    c_timeout.join("127.0.0.1:0", dead_addr, &w, false).unwrap();
    c_timeout.poll(&mut w, 100).unwrap();
    assert!(matches!(
        c_timeout.state(),
        CoordinatorState::Disconnected {
            reason: DisconnectReason::PeerTimedOut(_)
        }
    ));

    // 2. RollbackSession directly processes LobbyState, Disconnect, and SnapshotChunk instead of ignoring them.
    #[derive(Default, Clone)]
    struct VecTx(Arc<Mutex<VecDeque<(u8, NetPacket)>>>);
    impl NetTransport for VecTx {
        fn send_to(&mut self, _peer: u8, _pkt: &NetPacket) -> Result<(), NetError> {
            Ok(())
        }
        fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
            self.0.lock().unwrap().drain(..).collect()
        }
        fn packets_sent(&self) -> u64 {
            0
        }
        fn packets_received(&self) -> u64 {
            0
        }
    }

    let tx = VecTx::default();
    let mut sess = RollbackSession::new(
        RollbackConfig {
            player_count: 2,
            local_player: 0,
            ..RollbackConfig::default()
        },
        tx.clone(),
        &w,
    )
    .unwrap();

    let mut snap_world = World::from_scene(scene, None, 9);
    snap_world.step_n(5);
    let chunks = encode_snapshot_chunks(99, &snap_world).unwrap();
    {
        let mut q = tx.0.lock().unwrap();
        q.push_back((
            1,
            NetPacket::LobbyState {
                room_code: "TEST".to_string(),
                slots: vec![],
                started: true,
            },
        ));
        q.push_back((1, NetPacket::Disconnect { player_index: 1 }));
        for c in chunks {
            q.push_back((1, c));
        }
    }
    sess.poll_network(50);
    assert!(sess.disconnected_peers().contains(&1));
    assert_eq!(sess.drain_lobby_states().len(), 1);
    assert!(!sess.drain_snapshot_chunks().is_empty());
    assert_eq!(sess.drain_assembled_snapshots().len(), 1);
}

#[test]
fn n2_multi_process_udp_session_4_processes_converge() {
    if std::env::var("ZULVOX_N2_CHILD_ROLE").is_ok() {
        run_multiprocess_child();
        return;
    }

    let exe = std::env::current_exe().expect("current exe");
    let mut host_child = Command::new(&exe)
        .arg("--exact")
        .arg("n2_multi_process_udp_session_4_processes_converge")
        .arg("--nocapture")
        .env("ZULVOX_N2_CHILD_ROLE", "host")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn host child");

    let host_stdout = host_child.stdout.take().unwrap();
    let mut host_reader = BufReader::new(host_stdout);
    let mut host_addr_line = String::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    let host_addr = loop {
        assert!(Instant::now() < deadline, "timed out waiting for host addr");
        host_addr_line.clear();
        let n = host_reader.read_line(&mut host_addr_line).unwrap();
        if n == 0 {
            panic!("host exited prematurely");
        }
        if let Some(addr) = host_addr_line.trim().strip_prefix("HOST_ADDR=") {
            break addr.to_string();
        }
    };

    let mut children = Vec::new();
    for role in ["join", "join", "spectate"] {
        let child = Command::new(&exe)
            .arg("--exact")
            .arg("n2_multi_process_udp_session_4_processes_converge")
            .arg("--nocapture")
            .env("ZULVOX_N2_CHILD_ROLE", role)
            .env("ZULVOX_N2_HOST_ADDR", &host_addr)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn peer child");
        children.push((role, child));
    }

    let mut digests = Vec::new();
    // Drain rest of host stdout.
    let mut host_rest = String::new();
    std::io::Read::read_to_string(&mut host_reader, &mut host_rest).unwrap();
    let host_status = host_child.wait().unwrap();
    assert!(host_status.success(), "host process failed: {host_rest}");
    let host_digest = host_rest
        .lines()
        .find_map(|l| l.strip_prefix("FINAL_DIGEST="))
        .expect("host FINAL_DIGEST")
        .to_string();
    digests.push(("host", host_digest.clone()));

    for (role, child) in children {
        let out = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "child {role} failed:\nstdout: {stdout}\nstderr: {stderr}"
        );
        let d = stdout
            .lines()
            .find_map(|l| l.strip_prefix("FINAL_DIGEST="))
            .unwrap_or_else(|| panic!("missing FINAL_DIGEST from {role}: {stdout}"))
            .to_string();
        digests.push((role, d));
    }

    assert_eq!(digests.len(), 4);
    for (role, d) in &digests {
        assert_eq!(
            d, &host_digest,
            "multi-process {role} digest {d} != host {host_digest}"
        );
    }
}

fn run_multiprocess_child() {
    use std::io::Write as _;
    let role = std::env::var("ZULVOX_N2_CHILD_ROLE").unwrap();
    let scene = n2_arena_scene(3);
    let seed = 4242u64;
    let target_ticks = 60u64;
    let mut world = World::from_scene(scene, None, seed);

    let mut coord = SessionCoordinator::new(SessionCoordinatorConfig {
        room_code: "MULTI-PROC".to_string(),
        local_name: format!("Proc-{role}"),
        max_players: 3,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        desync_check_interval: 15,
        peer_timeout_ms: 8_000,
        ..SessionCoordinatorConfig::default()
    });

    if role == "host" {
        let addr = coord.host("127.0.0.1:0", &world).unwrap();
        coord.open_lobby().unwrap();
        println!("HOST_ADDR={addr}");
        std::io::stdout().flush().unwrap();
    } else {
        let host_addr: SocketAddr = std::env::var("ZULVOX_N2_HOST_ADDR")
            .unwrap()
            .parse()
            .unwrap();
        let spectate = role == "spectate";
        coord
            .join("127.0.0.1:0", host_addr, &world, spectate)
            .unwrap();
    }

    let start = Instant::now();
    let mut sent_ready = false;
    let mut started = false;
    while start.elapsed() < Duration::from_secs(12) {
        let now_ms = start.elapsed().as_millis() as u64;
        coord.poll(&mut world, now_ms).unwrap();

        if role != "host" && !sent_ready && matches!(coord.state(), CoordinatorState::Lobby { .. })
        {
            coord.set_ready(true).unwrap();
            sent_ready = true;
        }
        if role == "host"
            && !started
            && coord
                .lobby()
                .is_some_and(|l| l.players_connected() == 3 && l.spectators_connected() == 1)
            && coord.can_start()
        {
            coord.start_match(&mut world).unwrap();
            started = true;
        }

        if matches!(
            coord.state(),
            CoordinatorState::Playing | CoordinatorState::Spectating
        ) {
            let cur = coord.rollback_session().unwrap().current_tick();
            if cur < target_ticks {
                let inp = match coord.local_player_index() {
                    Some(p) => deterministic_player_input(p, cur + 1, seed),
                    None => PlayerFrameInput::idle(),
                };
                let _ = coord.step_tick(&mut world, inp, now_ms).unwrap();
            } else {
                coord.pump_catchup(&mut world, now_ms).unwrap();
                if coord.rollback_session().unwrap().confirmed_tick() >= target_ticks {
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    for _ in 0..20 {
        let now_ms = start.elapsed().as_millis() as u64;
        coord.pump_catchup(&mut world, now_ms).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }

    let rb = coord.rollback_session().expect("rollback session active");
    assert_eq!(rb.confirmed_tick(), target_ticks);
    assert!(rb.desync_reports().is_empty());
    let digest = rb.digest_at(target_ticks).unwrap();
    println!("FINAL_DIGEST={digest}");
    std::io::stdout().flush().unwrap();
}
