use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, EntityDoc, MultiplayerConfig, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace, SpawnComponent,
};
use zulvox_net::{
    LanDiscoveryBeacon, LanDiscoveryScanner, LobbySession, NetPacket, NetSimConfig,
    PlayerFrameInput, decode_packet, encode_packet, run_late_join_and_spectator_verification,
    run_net_simulation, run_udp_loopback_verification,
};

fn mp_arena_scene(players: u8) -> SceneDocument {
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
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: Some(0.8),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
        EntityDoc::new("cam_p1", "Camera P1")
            .with_position([0.0, 6.0, 12.0])
            .with_component(Component::Camera(CameraComponent {
                kind: CameraKind::Follow,
                projection: CameraProjection::Perspective,
                fov: Some(60.0),
                ortho_size: None,
                pixels_per_unit: None,
                pixel_snap: None,
                primary: true,
                target: Some("p0".to_string()),
                distance: Some(8.0),
                near: Some(0.1),
                far: Some(500.0),
                player_index: Some(0),
                target_offset: None,
                collision_pullback: None,
                collision_margin: None,
                mouse_sensitivity: None,
                min_pitch_deg: None,
                max_pitch_deg: None,
                orbit_yaw_deg: None,
                orbit_pitch_deg: None,
                lock_cursor: None,
            })),
    ];

    for i in 0..players {
        let x = (i as f32 - (players as f32 - 1.0) * 0.5) * 3.5;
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
            name: "NetArena".to_string(),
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
                max_players: players,
                max_rollback_frames: 12,
                input_delay_frames: 2,
                desync_check_interval: 30,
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

#[test]
fn packet_codec_roundtrip_and_magic_validation() {
    let pkt = NetPacket::InputBundle {
        player_index: 1,
        start_tick: 42,
        inputs: vec![
            PlayerFrameInput::from_move_and_buttons([0.5, -0.75], 1),
            PlayerFrameInput::from_move_and_buttons([0.0, 1.0], 0),
        ],
        ack_tick: 40,
    };
    let bytes = encode_packet(&pkt).expect("encode packet");
    let decoded = decode_packet(&bytes).expect("decode packet");
    assert_eq!(decoded, pkt);
    assert!(decode_packet(b"BAD!").is_err());
}

#[test]
fn two_peer_rollback_converges_with_latency() {
    let scene = mp_arena_scene(2);
    let cfg = NetSimConfig {
        players: 2,
        ticks: 180,
        latency_ticks: 3,
        jitter_ticks: 0,
        packet_loss_pct: 0.0,
        reorder_pct: 0.0,
        ..NetSimConfig::default()
    };
    let report = run_net_simulation(&scene, None, &cfg, &|_| Ok(())).expect("net sim");
    assert!(report.ok, "report failed: {report:?}");
    assert!(report.all_peers_match_reference);
    assert!(report.desync_reports.is_empty());
}

#[test]
fn two_peer_rollback_converges_under_loss_jitter_and_reorder() {
    let scene = mp_arena_scene(2);
    let cfg = NetSimConfig {
        players: 2,
        ticks: 180,
        latency_ticks: 4,
        jitter_ticks: 2,
        packet_loss_pct: 15.0,
        reorder_pct: 20.0,
        input_delay_frames: 2,
        max_rollback_frames: 16,
        input_redundancy: 10,
        ..NetSimConfig::default()
    };
    let report = run_net_simulation(&scene, None, &cfg, &|_| Ok(())).expect("harsh net sim");
    assert!(report.ok, "harsh net sim failed: {report:?}");
    assert!(report.all_peers_match_reference);
    assert!(
        report.total_rollbacks > 0,
        "expected rollbacks under harsh latency/loss: {report:?}"
    );
    assert!(report.desync_reports.is_empty());
}

#[test]
fn four_peer_rollback_converges_to_exact_reference() {
    let scene = mp_arena_scene(4);
    let cfg = NetSimConfig {
        players: 4,
        ticks: 150,
        latency_ticks: 3,
        jitter_ticks: 1,
        packet_loss_pct: 10.0,
        reorder_pct: 15.0,
        input_delay_frames: 2,
        max_rollback_frames: 14,
        input_redundancy: 8,
        ..NetSimConfig::default()
    };
    let report = run_net_simulation(&scene, None, &cfg, &|_| Ok(())).expect("4p net sim");
    assert!(report.ok, "4p net sim failed: {report:?}");
    assert!(report.all_peers_match_reference);
    assert_eq!(report.peers.len(), 4);
    assert!(report.desync_reports.is_empty());
}

#[test]
fn desync_injection_is_detected_by_statedigest_checksums() {
    let scene = mp_arena_scene(2);
    let cfg = NetSimConfig {
        players: 2,
        ticks: 120,
        latency_ticks: 2,
        jitter_ticks: 0,
        packet_loss_pct: 0.0,
        reorder_pct: 0.0,
        desync_check_interval: 15,
        inject_desync_tick: Some(40),
        ..NetSimConfig::default()
    };
    let report = run_net_simulation(&scene, None, &cfg, &|_| Ok(())).expect("desync sim");
    assert!(!report.ok, "expected desync failure, got: {report:?}");
    assert!(
        !report.desync_reports.is_empty(),
        "expected StateDigest desync report: {report:?}"
    );
}

#[test]
fn udp_loopback_two_peer_rollback_converges() {
    let scene = mp_arena_scene(2);
    let report = run_udp_loopback_verification(&scene, None, 90, 7, &|_| Ok(()))
        .expect("udp loopback verification");
    assert!(report.ok, "udp loopback failed: {report:?}");
    assert!(report.all_peers_match_reference);
    assert_eq!(report.transport, "udp-loopback");
    assert!(report.peers[0].packets_sent > 0);
    assert!(report.peers[1].packets_received > 0);
}

#[test]
fn v34_lobby_slots_and_lan_discovery_beacon_scanner() {
    let mut lobby = LobbySession::new("OBSERVE-42", "Host", 2, 2, true);
    assert_eq!(lobby.players_connected(), 1);
    assert_eq!(lobby.spectators_connected(), 0);
    assert!(lobby.can_start());

    let p1 = lobby.join("Guest", false).expect("join player 2");
    assert_eq!(p1.player_index, Some(1));
    assert!(!p1.ready);
    assert!(!lobby.can_start());
    assert!(lobby.join("Overflow", false).is_err());

    let spec = lobby.join("Watcher", true).expect("join spectator");
    assert_eq!(spec.player_index, None);
    assert_eq!(lobby.spectators_connected(), 1);
    assert!(lobby.set_ready(p1.slot_id, true));
    assert!(lobby.can_start());

    let pkt = lobby.to_packet();
    let encoded = encode_packet(&pkt).expect("encode LobbyState");
    assert_eq!(decode_packet(&encoded).expect("decode LobbyState"), pkt);

    let mut scanner = LanDiscoveryScanner::bind("127.0.0.1:0".parse().unwrap()).expect("scanner");
    let target = scanner.local_addr().expect("scanner addr");
    let beacon = LanDiscoveryBeacon::bind_for_target(target).expect("beacon");
    beacon
        .announce(&lobby, "127.0.0.1:7800", "observatory")
        .expect("announce");
    std::thread::sleep(std::time::Duration::from_millis(10));
    let found = scanner.poll();
    assert_eq!(found.len(), 1, "expected 1 discovered lobby, got {found:?}");
    assert_eq!(found[0].room_code, "OBSERVE-42");
    assert_eq!(found[0].host_addr, "127.0.0.1:7800");
    assert_eq!(found[0].players_connected, 2);
    assert_eq!(found[0].spectators, 1);
    assert!(found[0].allow_late_join);

    assert!(lobby.leave(spec.slot_id));
    assert_eq!(lobby.spectators_connected(), 0);
}

#[test]
fn v34_chunked_late_join_and_spectator_converge_to_exact_digest() {
    let scene = mp_arena_scene(2);
    let report = run_late_join_and_spectator_verification(&scene, None, 13, 30, 90)
        .expect("late-join and spectator verification");
    assert!(report.ok, "late-join report failed: {report:?}");
    assert!(report.chunks_transferred >= 1);
    assert_eq!(report.desyncs, 0);
    assert_eq!(report.host_digest, report.peer1_digest);
    assert_eq!(report.host_digest, report.late_joiner_digest);
    assert_eq!(report.host_digest, report.spectator_digest);
}
