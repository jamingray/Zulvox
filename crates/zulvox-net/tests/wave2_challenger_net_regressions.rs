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
use zulvox_sim::{DigestVersion, World};

#[derive(Default, Clone)]
struct LoopbackMemTransport {
    inbox: Arc<Mutex<VecDeque<(u8, NetPacket)>>>,
    outbox: Arc<Mutex<Vec<(u8, NetPacket)>>>,
}

impl NetTransport for LoopbackMemTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError> {
        self.outbox.lock().unwrap().push((peer_id, packet.clone()));
        Ok(())
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        self.inbox.lock().unwrap().drain(..).collect()
    }

    fn packets_sent(&self) -> u64 {
        0
    }

    fn packets_received(&self) -> u64 {
        0
    }
}

fn mp_scene() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "RegressionNet".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 2,
                max_rollback_frames: 8,
                input_delay_frames: 0,
                desync_check_interval: 2,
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
                    center: [0.0; 3],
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
                    player_index: Some(0),
                    ..ControllerComponent::default()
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
                    player_index: Some(1),
                    ..ControllerComponent::default()
                })),
        ],
        ui: None,
    }
}

#[test]
fn d3_b1_rollback_session_new_defaults_to_v2_and_detects_paused_desync() {
    let scene = mp_scene();
    let mut w0 = World::from_scene(scene.clone(), None, 5);
    let mut w1 = World::from_scene(scene, None, 5);
    let tx0 = LoopbackMemTransport::default();
    let tx1 = LoopbackMemTransport::default();

    let cfg0 = RollbackConfig {
        player_count: 2,
        local_player: 0,
        max_rollback_frames: 8,
        input_delay_frames: 0,
        desync_check_interval: 2,
        input_redundancy: 4,
    };
    let cfg1 = RollbackConfig {
        local_player: 1,
        ..cfg0.clone()
    };

    let mut s0 = RollbackSession::new(cfg0, tx0.clone(), &w0).unwrap();
    let mut s1 = RollbackSession::new(cfg1, tx1.clone(), &w1).unwrap();

    assert_eq!(
        s0.digest_version(),
        DigestVersion::V2,
        "SPEC.md requires RollbackSession::new to default to DigestVersion::V2"
    );

    w1.set_simulation_paused(true);
    for t in 1..=2u64 {
        let _ = s0
            .advance_tick_at(&mut w0, PlayerFrameInput::idle(), t * 16)
            .unwrap();
        let _ = s1
            .advance_tick_at(&mut w1, PlayerFrameInput::idle(), t * 16)
            .unwrap();
        for (_, pkt) in tx0.outbox.lock().unwrap().drain(..) {
            tx1.inbox.lock().unwrap().push_back((0, pkt));
        }
        for (_, pkt) in tx1.outbox.lock().unwrap().drain(..) {
            tx0.inbox.lock().unwrap().push_back((1, pkt));
        }
    }
    for _ in 0..3 {
        let _ = s0.pump_catchup(&mut w0).unwrap();
        let _ = s1.pump_catchup(&mut w1).unwrap();
        for (_, pkt) in tx0.outbox.lock().unwrap().drain(..) {
            tx1.inbox.lock().unwrap().push_back((0, pkt));
        }
        for (_, pkt) in tx1.outbox.lock().unwrap().drain(..) {
            tx0.inbox.lock().unwrap().push_back((1, pkt));
        }
    }
    assert!(
        !s0.desync_reports().is_empty(),
        "default RollbackSession::new must detect simulation_paused desync"
    );
}
