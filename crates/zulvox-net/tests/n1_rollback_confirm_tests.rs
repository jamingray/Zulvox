use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, EntityDoc, MultiplayerConfig, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace, SpawnComponent,
};
use zulvox_net::rollback::MAX_RESEND_HISTORY_TICKS;
use zulvox_net::{
    BTN_JUMP, NetError, NetPacket, NetTransport, PlayerFrameInput, RollbackConfig, RollbackSession,
    StepOutcome, deterministic_player_input,
};
use zulvox_sim::World;

fn test_scene(players: u8) -> SceneDocument {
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
        EntityDoc::new("cam", "Camera")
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
            name: "N1ProbeArena".to_string(),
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
                max_rollback_frames: 8,
                input_delay_frames: 0,
                desync_check_interval: 30,
                input_redundancy: 4,
                split_screen: None,
                lobby: None,
            }),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

#[derive(Default, Clone)]
struct ManualTransportState {
    inbox: VecDeque<(u8, NetPacket)>,
    outbox: Vec<(u8, NetPacket)>,
    sent: u64,
    received: u64,
}

#[derive(Clone, Default)]
struct ManualTransport {
    inner: Arc<Mutex<ManualTransportState>>,
}

impl ManualTransport {
    fn push_incoming(&self, from_peer: u8, pkt: NetPacket) {
        self.inner.lock().unwrap().inbox.push_back((from_peer, pkt));
    }

    fn drain_outbox(&self) -> Vec<(u8, NetPacket)> {
        std::mem::take(&mut self.inner.lock().unwrap().outbox)
    }
}

impl NetTransport for ManualTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError> {
        let mut g = self.inner.lock().unwrap();
        g.outbox.push((peer_id, packet.clone()));
        g.sent += 1;
        Ok(())
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        let mut g = self.inner.lock().unwrap();
        let out: Vec<_> = g.inbox.drain(..).collect();
        g.received += out.len() as u64;
        out
    }

    fn packets_sent(&self) -> u64 {
        self.inner.lock().unwrap().sent
    }

    fn packets_received(&self) -> u64 {
        self.inner.lock().unwrap().received
    }
}

#[test]
fn two_frame_late_matching_idle_inputs_confirm_and_preserve_target_input_without_pump_catchup() {
    let scene = test_scene(2);
    let mut world = World::from_scene(scene.clone(), None, 7);
    let tx = ManualTransport::default();

    let cfg = RollbackConfig {
        player_count: 2,
        local_player: 0,
        max_rollback_frames: 2,
        input_delay_frames: 0,
        desync_check_interval: 0,
        input_redundancy: 4,
    };
    let mut session = RollbackSession::new(cfg, tx.clone(), &world).expect("session");

    // Step 2 silent ticks (Peer 1 has sent nothing yet).
    let out1 = session
        .advance_tick(&mut world, PlayerFrameInput::idle())
        .expect("tick 1");
    assert_eq!(
        out1,
        StepOutcome::Advanced {
            tick: 1,
            rolled_back: false,
            resim_ticks: 0,
        }
    );
    assert_eq!(session.confirmed_tick(), 0);

    let out2 = session
        .advance_tick(&mut world, PlayerFrameInput::idle())
        .expect("tick 2");
    assert_eq!(
        out2,
        StepOutcome::Advanced {
            tick: 2,
            rolled_back: false,
            resim_ticks: 0,
        }
    );
    assert_eq!(session.confirmed_tick(), 0);

    // 3rd call while silent hits the 2-frame prediction window limit -> WaitingForRemote.
    // The local input selected for target_tick=3 MUST be preserved across subsequent stall retries.
    let distinct_t3 = PlayerFrameInput::from_move_and_buttons([1.0, 0.0], BTN_JUMP);
    let stall1 = session
        .advance_tick(&mut world, distinct_t3.clone())
        .expect("stall 1");
    assert_eq!(
        stall1,
        StepOutcome::WaitingForRemote {
            current_tick: 2,
            confirmed_tick: 0,
        }
    );
    assert_eq!(session.current_tick(), 2);

    // Retry while still stalled with a DIFFERENT input (idle); tick 3 must keep `distinct_t3`.
    let stall2 = session
        .advance_tick(&mut world, PlayerFrameInput::idle())
        .expect("stall 2");
    assert_eq!(
        stall2,
        StepOutcome::WaitingForRemote {
            current_tick: 2,
            confirmed_tick: 0,
        }
    );
    assert_eq!(session.current_tick(), 2);
    assert_eq!(session.stall_ticks_waiting(), 2);

    // Deliver 2 matching idle inputs from Peer 1 for ticks 1 and 2 (zero mispredictions!).
    tx.push_incoming(
        1,
        NetPacket::InputBundle {
            player_index: 1,
            start_tick: 1,
            inputs: vec![PlayerFrameInput::idle(), PlayerFrameInput::idle()],
            ack_tick: 0,
        },
    );

    // Next advance_tick (NO pump_catchup!) must advance confirmed_tick to 2 BEFORE the window check,
    // unblock immediately, and step tick 3 using the preserved `distinct_t3` input.
    let _ = tx.drain_outbox();
    let out3 = session
        .advance_tick(&mut world, PlayerFrameInput::idle())
        .expect("unblock tick 3");
    assert_eq!(
        out3,
        StepOutcome::Advanced {
            tick: 3,
            rolled_back: false,
            resim_ticks: 0,
        }
    );
    assert_eq!(session.current_tick(), 3);
    assert_eq!(session.confirmed_tick(), 2);
    assert_eq!(session.stall_ticks_waiting(), 0);

    // Verify outbound bundle still contains `distinct_t3` for tick 3 (not overwritten by idle).
    let sent = tx.drain_outbox();
    let sent_t3 = sent.iter().find_map(|(_, pkt)| match pkt {
        NetPacket::InputBundle {
            start_tick, inputs, ..
        } if *start_tick <= 3 && *start_tick + inputs.len() as u64 > 3 => {
            Some(inputs[(3 - *start_tick) as usize].clone())
        }
        _ => None,
    });
    assert_eq!(sent_t3, Some(distinct_t3.clone()));

    // Verify simulation at tick 3 applied `distinct_t3` for player 0.
    let mut ref_world = World::from_scene(scene, None, 7);
    for t in 1..=3 {
        let p0 = if t == 3 {
            distinct_t3.clone()
        } else {
            PlayerFrameInput::idle()
        };
        let prev = if t == 4 {
            distinct_t3.clone()
        } else {
            PlayerFrameInput::idle()
        };
        p0.apply_to_input_state(&prev, ref_world.player_input_mut(0));
        PlayerFrameInput::idle()
            .apply_to_input_state(&PlayerFrameInput::idle(), ref_world.player_input_mut(1));
        ref_world.step_tick();
    }
    assert_eq!(world.digest().overall, ref_world.digest().overall);
}

#[test]
fn packet_loss_exceeding_input_redundancy_recovers_via_ack_tick_gap_repair() {
    let scene = test_scene(2);
    let mut w0 = World::from_scene(scene.clone(), None, 11);
    let mut w1 = World::from_scene(scene.clone(), None, 11);
    let tx0 = ManualTransport::default();
    let tx1 = ManualTransport::default();

    // Very small input_redundancy (2) and max_rollback_frames (4):
    // In the buggy engine, once confirmed_tick > 16, pruning would delete ticks <= 4
    // and flush_redundancy would only send the last 2 ticks!
    let cfg0 = RollbackConfig {
        player_count: 2,
        local_player: 0,
        max_rollback_frames: 4,
        input_delay_frames: 0,
        desync_check_interval: 0,
        input_redundancy: 2,
    };
    let cfg1 = RollbackConfig {
        local_player: 1,
        max_rollback_frames: 24,
        ..cfg0.clone()
    };
    let mut s0 = RollbackSession::new(cfg0, tx0.clone(), &w0).expect("s0");
    let mut s1 = RollbackSession::new(cfg1, tx1.clone(), &w1).expect("s1");

    // Step ticks 1..=2 with normal bidirectional delivery so Peer 1 acks tick 2.
    for t in 1..=2 {
        let i0 = deterministic_player_input(0, t, 11);
        let i1 = deterministic_player_input(1, t, 11);
        assert!(matches!(
            s0.advance_tick(&mut w0, i0).expect("s0"),
            StepOutcome::Advanced { .. }
        ));
        assert!(matches!(
            s1.advance_tick(&mut w1, i1).expect("s1"),
            StepOutcome::Advanced { .. }
        ));
        for (_, pkt) in tx0.drain_outbox() {
            tx1.push_incoming(0, pkt);
        }
        for (_, pkt) in tx1.drain_outbox() {
            tx0.push_incoming(1, pkt);
        }
    }
    s0.pump_catchup(&mut w0).expect("p0 catchup");
    s1.pump_catchup(&mut w1).expect("p1 catchup");
    // Drain one more round so s0 receives s1's ack_tick == 2.
    for (_, pkt) in tx1.drain_outbox() {
        tx0.push_incoming(1, pkt);
    }
    s0.poll_network(0);
    assert_eq!(s0.remote_ack_tick(1), Some(2));
    assert_eq!(s1.confirmed_tick(), 2);

    // Now drop ALL packets from Peer 0 -> Peer 1 for ticks 3..=20 (18 ticks >> input_redundancy=2),
    // while Peer 1 -> Peer 0 packets continue arriving (so Peer 0's confirmed_tick reaches 19!).
    for t in 3..=20u64 {
        let i0 = deterministic_player_input(0, t, 11);
        let i1 = deterministic_player_input(1, t, 11);
        let _ = s0.advance_tick(&mut w0, i0).expect("s0");
        let _ = s1.advance_tick(&mut w1, i1).expect("s1");

        // Drop Peer 0 -> Peer 1 during outage!
        let _ = tx0.drain_outbox();
        // Deliver Peer 1 -> Peer 0.
        for (_, pkt) in tx1.drain_outbox() {
            tx0.push_incoming(1, pkt);
        }
    }
    s0.poll_network(0);
    assert!(
        s0.confirmed_tick() >= 18,
        "expected Peer 0 confirmed_tick >= 18, got {}",
        s0.confirmed_tick()
    );
    assert_eq!(s0.remote_ack_tick(1), Some(2));

    // Restore link: Peer 0 flushes redundancy starting from min_remote_ack + 1 == 3!
    let _ = tx0.drain_outbox();
    s0.flush_redundancy();
    let repaired = tx0.drain_outbox();
    let repair_bundle = repaired
        .iter()
        .find_map(|(_, pkt)| match pkt {
            NetPacket::InputBundle {
                start_tick, inputs, ..
            } => Some((*start_tick, inputs.len())),
            _ => None,
        })
        .expect("repair bundle");
    assert_eq!(
        repair_bundle.0, 3,
        "must repair from min_remote_ack + 1 (tick 3)"
    );
    assert!(repair_bundle.1 >= 18, "must include ticks 3..=20");

    for (_, pkt) in repaired {
        tx1.push_incoming(0, pkt);
    }

    // Finish stepping Peer 1 up to tick 20 and catch up both peers.
    for step in 0..32 {
        if s1.current_tick() < 20 {
            let i1 = deterministic_player_input(1, s1.current_tick() + 1, 11);
            let _ = s1.advance_tick(&mut w1, i1).expect("s1 finish");
        } else {
            let _ = s1.pump_catchup(&mut w1).expect("s1 catchup");
        }
        for (_, pkt) in tx0.drain_outbox() {
            tx1.push_incoming(0, pkt);
        }
        for (_, pkt) in tx1.drain_outbox() {
            tx0.push_incoming(1, pkt);
        }
        let _ = s0.pump_catchup(&mut w0).expect("s0 catchup");
        if s0.confirmed_tick() >= 20 && s1.confirmed_tick() >= 20 && step > 2 {
            break;
        }
    }

    assert_eq!(s0.confirmed_tick(), 20);
    assert_eq!(s1.confirmed_tick(), 20);
    assert_eq!(
        s0.digest_at(20),
        s1.digest_at(20),
        "Peer 1 must converge identically after ack_tick gap repair"
    );
}

#[test]
fn unrecoverable_gap_triggers_resync_required_and_stall_timeout_triggers_peer_timed_out() {
    let scene = test_scene(2);

    // Case A: Gap exceeding MAX_RESEND_HISTORY_TICKS via stale ack_tick -> ResyncRequired.
    {
        let mut w0 = World::from_scene(scene.clone(), None, 5);
        let tx0 = ManualTransport::default();
        let cfg = RollbackConfig {
            player_count: 2,
            local_player: 0,
            max_rollback_frames: 8,
            input_delay_frames: 0,
            desync_check_interval: 0,
            input_redundancy: 4,
        };
        let mut s0 = RollbackSession::new(cfg, tx0.clone(), &w0).expect("s0");

        let mut got_resync = None;
        for t in 1..=(MAX_RESEND_HISTORY_TICKS + 10) {
            // Peer 1 keeps sending its inputs so Peer 0 never stalls on Peer 1's inputs,
            // but Peer 1's ack_tick remains stuck at 0 (Peer 1 dropped all of Peer 0's packets).
            tx0.push_incoming(
                1,
                NetPacket::InputBundle {
                    player_index: 1,
                    start_tick: t,
                    inputs: vec![PlayerFrameInput::idle()],
                    ack_tick: 0,
                },
            );
            let out = s0
                .advance_tick(&mut w0, deterministic_player_input(0, t, 5))
                .expect("advance");
            if let StepOutcome::ResyncRequired {
                missing_from_tick, ..
            } = out
            {
                got_resync = Some(missing_from_tick);
                break;
            }
        }
        assert_eq!(
            got_resync,
            Some(1),
            "expected ResyncRequired when remote ack lags > MAX_RESEND_HISTORY_TICKS"
        );
    }

    // Case B: Remote peer jumps ahead by > MAX_RESEND_HISTORY_TICKS -> ResyncRequired.
    {
        let mut w0 = World::from_scene(scene.clone(), None, 5);
        let tx0 = ManualTransport::default();
        let cfg = RollbackConfig {
            player_count: 2,
            local_player: 0,
            max_rollback_frames: 8,
            input_delay_frames: 0,
            desync_check_interval: 0,
            input_redundancy: 4,
        };
        let mut s0 = RollbackSession::new(cfg, tx0.clone(), &w0).expect("s0");
        tx0.push_incoming(
            1,
            NetPacket::InputBundle {
                player_index: 1,
                start_tick: MAX_RESEND_HISTORY_TICKS + 5,
                inputs: vec![PlayerFrameInput::idle()],
                ack_tick: 0,
            },
        );
        let out = s0
            .advance_tick(&mut w0, PlayerFrameInput::idle())
            .expect("advance");
        assert!(
            matches!(
                out,
                StepOutcome::ResyncRequired {
                    missing_from_tick: 1,
                    ..
                }
            ),
            "expected ResyncRequired on >256 tick remote jump, got {out:?}"
        );
    }

    // Case C: Silent peer reaches configurable max_stall_ticks -> PeerTimedOut + wall-clock last_heard_ms.
    {
        let mut w0 = World::from_scene(scene, None, 5);
        let tx0 = ManualTransport::default();
        let cfg = RollbackConfig {
            player_count: 2,
            local_player: 0,
            max_rollback_frames: 2,
            input_delay_frames: 0,
            desync_check_interval: 0,
            input_redundancy: 4,
        };
        let mut s0 = RollbackSession::new(cfg, tx0.clone(), &w0)
            .expect("s0")
            .with_max_stall_ticks(4);

        // Advance 2 prediction ticks.
        assert!(matches!(
            s0.advance_tick_at(&mut w0, PlayerFrameInput::idle(), 100)
                .unwrap(),
            StepOutcome::Advanced { tick: 1, .. }
        ));
        assert!(matches!(
            s0.advance_tick_at(&mut w0, PlayerFrameInput::idle(), 116)
                .unwrap(),
            StepOutcome::Advanced { tick: 2, .. }
        ));

        // 3 WaitingForRemote ticks, then 4th returns PeerTimedOut.
        for ms in [132u64, 148, 164] {
            assert!(matches!(
                s0.advance_tick_at(&mut w0, PlayerFrameInput::idle(), ms)
                    .unwrap(),
                StepOutcome::WaitingForRemote {
                    current_tick: 2,
                    confirmed_tick: 0
                }
            ));
        }
        let timed_out = s0
            .advance_tick_at(&mut w0, PlayerFrameInput::idle(), 180)
            .unwrap();
        assert_eq!(
            timed_out,
            StepOutcome::PeerTimedOut {
                current_tick: 2,
                confirmed_tick: 0,
                missing_peers: vec![1],
            }
        );

        // When peer 1 sends inputs at now_ms = 5000, last_heard_ms updates and stall recovers.
        tx0.push_incoming(
            1,
            NetPacket::InputBundle {
                player_index: 1,
                start_tick: 1,
                inputs: vec![PlayerFrameInput::idle(), PlayerFrameInput::idle()],
                ack_tick: 0,
            },
        );
        let recovered = s0
            .advance_tick_at(&mut w0, PlayerFrameInput::idle(), 5000)
            .unwrap();
        assert!(matches!(recovered, StepOutcome::Advanced { tick: 3, .. }));
        assert_eq!(s0.last_heard_ms(1), Some(5000));
        assert_eq!(s0.stall_ticks_waiting(), 0);
    }
}

#[test]
fn four_peer_asymmetric_delay_and_disconnect_reconnect_converge() {
    let scene = test_scene(4);
    let seed = 99u64;
    let total_ticks = 80u64;

    // Build single-world reference digest with input_delay = 1.
    let mut ref_world = World::from_scene(scene.clone(), None, seed);
    let mut ref_prev = [
        PlayerFrameInput::idle(),
        PlayerFrameInput::idle(),
        PlayerFrameInput::idle(),
        PlayerFrameInput::idle(),
    ];
    for t in 1..=total_ticks {
        for p in 0..4u8 {
            let cur = if t <= 1 {
                PlayerFrameInput::idle()
            } else {
                deterministic_player_input(p, t - 1, seed)
            };
            cur.apply_to_input_state(&ref_prev[p as usize], ref_world.player_input_mut(p));
            ref_prev[p as usize] = cur;
        }
        ref_world.step_tick();
    }
    let expected_digest = ref_world.digest_v2().overall;

    let mut worlds: Vec<World> = (0..4)
        .map(|_| World::from_scene(scene.clone(), None, seed))
        .collect();
    let txs: Vec<ManualTransport> = (0..4).map(|_| ManualTransport::default()).collect();
    let mut sessions: Vec<RollbackSession<ManualTransport>> = (0..4u8)
        .map(|p| {
            RollbackSession::new(
                RollbackConfig {
                    player_count: 4,
                    local_player: p,
                    max_rollback_frames: 12,
                    input_delay_frames: 1,
                    desync_check_interval: 20,
                    input_redundancy: 3,
                },
                txs[p as usize].clone(),
                &worlds[p as usize],
            )
            .unwrap()
            .with_max_stall_ticks(60)
        })
        .collect();

    // Asymmetric link delays per (from, to) pair in ticks.
    let link_delay = |from: u8, to: u8| -> u64 {
        match (from, to) {
            (0, 1) | (1, 0) => 1,
            (0, 2) | (2, 0) => 3,
            (0, 3) | (3, 0) => 4,
            (1, 2) | (2, 1) => 2,
            (1, 3) | (3, 1) => 3,
            _ => 2,
        }
    };

    // Queued packets scheduled for delivery at step `deliver_at`.
    let mut in_flight: BTreeMap<u64, Vec<(u8, u8, NetPacket)>> = BTreeMap::new();
    let mut peer2_offline = false;
    let mut peer2_sent_disconnect = false;

    let max_steps = 200u64;
    for step in 0..max_steps {
        if let Some(due) = in_flight.remove(&step) {
            for (from, to, pkt) in due {
                if peer2_offline && (from == 2 || to == 2) {
                    continue;
                }
                txs[to as usize].push_incoming(from, pkt);
            }
        }

        // Peer 2 disconnects between step 24..34, then reconnects at step 34.
        if step == 24 {
            peer2_offline = true;
            if !peer2_sent_disconnect {
                peer2_sent_disconnect = true;
                for to in [0u8, 1, 3] {
                    txs[to as usize].push_incoming(2, NetPacket::Disconnect { player_index: 2 });
                }
            }
        }
        if step == 34 {
            peer2_offline = false;
            for to in [0u8, 1, 3] {
                txs[to as usize].push_incoming(
                    2,
                    NetPacket::Handshake {
                        player_index: 2,
                        player_count: 4,
                        tick_rate: 60,
                        seed,
                    },
                );
            }
        }

        for p in 0..4usize {
            if p == 2 && peer2_offline {
                continue;
            }
            let cur_t = sessions[p].current_tick();
            if cur_t < total_ticks {
                let inp = deterministic_player_input(p as u8, cur_t + 1, seed);
                let out = sessions[p]
                    .advance_tick_at(&mut worlds[p], inp, step * 16)
                    .expect("advance_tick_at");
                assert!(
                    !matches!(
                        out,
                        StepOutcome::ResyncRequired { .. } | StepOutcome::PeerTimedOut { .. }
                    ),
                    "unexpected terminal error on peer {p} at step {step}: {out:?}"
                );
            } else {
                let _ = sessions[p].pump_catchup(&mut worlds[p]).expect("catchup");
            }

            if p == 2 && peer2_offline {
                let _ = txs[p].drain_outbox();
            } else {
                for (to, pkt) in txs[p].drain_outbox() {
                    if peer2_offline && to == 2 {
                        continue;
                    }
                    let d = link_delay(p as u8, to);
                    in_flight
                        .entry(step + d)
                        .or_default()
                        .push((p as u8, to, pkt));
                }
            }
        }

        if step == 26 {
            assert!(
                sessions[0].disconnected_peers().contains(&2),
                "peer 0 should track peer 2 disconnect"
            );
        }
        if step == 36 {
            assert!(
                !sessions[0].disconnected_peers().contains(&2),
                "peer 0 should clear peer 2 disconnect upon reconnect"
            );
        }

        if sessions.iter().all(|s| s.confirmed_tick() >= total_ticks) {
            break;
        }
    }

    // Drain any trailing checksums.
    for extra in 0..16u64 {
        let step = max_steps + extra;
        if let Some(due) = in_flight.remove(&step) {
            for (from, to, pkt) in due {
                txs[to as usize].push_incoming(from, pkt);
            }
        }
        for p in 0..4usize {
            let _ = sessions[p].pump_catchup(&mut worlds[p]).expect("drain");
            for (to, pkt) in txs[p].drain_outbox() {
                in_flight
                    .entry(step + 1)
                    .or_default()
                    .push((p as u8, to, pkt));
            }
        }
    }

    for (p, sess) in sessions.iter().enumerate() {
        assert_eq!(
            sess.confirmed_tick(),
            total_ticks,
            "peer {p} confirmed_tick"
        );
        assert_eq!(
            sess.digest_at(total_ticks),
            Some(expected_digest.as_str()),
            "peer {p} diverged from reference"
        );
        assert!(
            sess.desync_reports().is_empty(),
            "peer {p} unexpected desync: {:?}",
            sess.desync_reports()
        );
    }
}
