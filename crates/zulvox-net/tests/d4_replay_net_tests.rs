use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    MultiplayerConfig, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, SpawnComponent,
};
use zulvox_net::{
    NetError, NetPacket, NetTransport, PlayerFrameInput, RollbackConfig, RollbackSession,
};
use zulvox_sim::{ReplayVerifyStatus, World, verify_replay, verify_replay_world};

struct NullTransport;

impl NetTransport for NullTransport {
    fn send_to(&mut self, _peer: u8, _pkt: &NetPacket) -> Result<(), NetError> {
        Ok(())
    }
    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        Vec::new()
    }
    fn packets_sent(&self) -> u64 {
        0
    }
    fn packets_received(&self) -> u64 {
        0
    }
}

struct PairedTransport {
    local: u8,
    inbox: Arc<Mutex<BTreeMap<u8, VecDeque<(u8, NetPacket)>>>>,
    sent: u64,
    recvd: u64,
}

impl PairedTransport {
    fn pair() -> (Self, Self) {
        let map = Arc::new(Mutex::new(BTreeMap::from([
            (0, VecDeque::new()),
            (1, VecDeque::new()),
        ])));
        (
            Self {
                local: 0,
                inbox: Arc::clone(&map),
                sent: 0,
                recvd: 0,
            },
            Self {
                local: 1,
                inbox: map,
                sent: 0,
                recvd: 0,
            },
        )
    }
}

impl NetTransport for PairedTransport {
    fn send_to(&mut self, peer: u8, pkt: &NetPacket) -> Result<(), NetError> {
        self.sent += 1;
        if let Ok(mut guard) = self.inbox.lock()
            && let Some(q) = guard.get_mut(&peer)
        {
            q.push_back((self.local, pkt.clone()));
        }
        Ok(())
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        let mut out = Vec::new();
        if let Ok(mut guard) = self.inbox.lock()
            && let Some(q) = guard.get_mut(&self.local)
        {
            while let Some(item) = q.pop_front() {
                self.recvd += 1;
                out.push(item);
            }
        }
        out
    }

    fn packets_sent(&self) -> u64 {
        self.sent
    }

    fn packets_received(&self) -> u64 {
        self.recvd
    }
}

fn net_scene() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "NetReplayScene".to_string(),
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
                max_players: 2,
                max_rollback_frames: 8,
                input_delay_frames: 2,
                desync_check_interval: 30,
                input_redundancy: 6,
                split_screen: None,
                lobby: None,
            }),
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
            EntityDoc::new("p0", "P0")
                .with_position([-2.0, 1.0, 0.0])
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(0),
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
                    coyote_time_s: 0.0,
                    jump_buffer_s: 0.0,
                })),
            EntityDoc::new("p1", "P1")
                .with_position([2.0, 1.0, 0.0])
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(1),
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
                    jump: 6.0,
                    gravity: None,
                    max_fall_speed: Some(40.0),
                    accel: None,
                    decel: None,
                    step_height: Some(0.3),
                    slope_limit_deg: Some(45.0),
                    player_index: Some(1),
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
fn d4_recording_during_networked_rollback_marks_unrecorded_net_inputs_and_is_rejected() {
    let scene = net_scene();
    let (t0, t1) = PairedTransport::pair();
    let mut w0 = World::from_scene(scene.clone(), None, 77);
    let mut w1 = World::from_scene(scene.clone(), None, 77);

    w0.enable_recording(true);

    let mut s0 = RollbackSession::new(
        RollbackConfig {
            player_count: 2,
            local_player: 0,
            ..RollbackConfig::default()
        },
        t0,
        &w0,
    )
    .unwrap();
    let mut s1 = RollbackSession::new(
        RollbackConfig {
            player_count: 2,
            local_player: 1,
            ..RollbackConfig::default()
        },
        t1,
        &w1,
    )
    .unwrap();

    for t in 1..=10u64 {
        let inp0 = PlayerFrameInput::from_move_and_buttons([1.0, 0.0], 0);
        let inp1 = PlayerFrameInput::from_move_and_buttons([-1.0, 0.0], 0);
        s0.advance_tick_at(&mut w0, inp0, t * 16).unwrap();
        s1.advance_tick_at(&mut w1, inp1, t * 16).unwrap();
    }

    let exported = w0.export_replay("NetReplayScene");
    assert!(
        exported.unrecorded_net_inputs,
        "rollback session must mark unrecorded_net_inputs when recording is enabled"
    );

    let res = verify_replay(scene.clone(), None, &exported);
    assert!(!res.ok);
    assert_eq!(res.status, ReplayVerifyStatus::Invalid);

    let mut fresh = World::from_scene(scene, None, 77);
    let res2 = verify_replay_world(&mut fresh, &exported);
    assert!(!res2.ok);
    assert_eq!(res2.status, ReplayVerifyStatus::Invalid);
    assert!(
        res2.diagnostic
            .as_deref()
            .is_some_and(|d| d.contains("unrecorded network"))
    );
    let _ = NullTransport;
}
