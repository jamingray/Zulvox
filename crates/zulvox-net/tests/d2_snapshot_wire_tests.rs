use std::collections::BTreeMap;

use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    InputActionDecl, InputActionKind, InputActionTrigger, InputMapConfig, InputTriggerKind,
    MultiplayerConfig, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, SpawnComponent,
};
use zulvox_net::{NetError, NetPacket, SnapshotAssembler, encode_snapshot_chunks};
use zulvox_sim::{InputCommand, World};

fn make_d2_four_player_scene(extra_props: usize) -> SceneDocument {
    let mut combat_actions = BTreeMap::new();
    for (name, key) in [
        ("charge", "KeyE"),
        ("dash", "KeyQ"),
        ("guard", "ShiftLeft"),
        ("parry", "KeyF"),
    ] {
        combat_actions.insert(
            name.to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec![key.to_string()],
                mouse: None,
                gamepad: None,
            },
        );
    }
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), combat_actions.clone());
    contexts.insert("combat".to_string(), combat_actions);

    let mut action_triggers = BTreeMap::new();
    action_triggers.insert(
        "charge".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Hold,
            hold_s: Some(0.10), // 6 ticks at 60 Hz
            window_s: None,
            chord_with: None,
        },
    );
    action_triggers.insert(
        "dash".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::DoubleTap,
            hold_s: None,
            window_s: Some(0.30),
            chord_with: None,
        },
    );
    action_triggers.insert(
        "parry".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Chord,
            hold_s: None,
            window_s: None,
            chord_with: Some("guard".to_string()),
        },
    );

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
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: Some(0.8),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    ];

    for i in 0..4u8 {
        entities.push(
            EntityDoc::new(format!("p{i}"), format!("Player {i}"))
                .with_position([i as f32 * 2.0, 1.0, 0.0])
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
                    speed: 5.0,
                    jump: 6.0,
                    player_index: Some(i),
                    ..ControllerComponent::default()
                })),
        );
    }

    for k in 0..extra_props {
        entities.push(
            EntityDoc::new(format!("prop_extra_{k:03}"), format!("Prop {k}"))
                .with_position([10.0 + k as f32, 0.5, 10.0])
                .with_tag("prop"),
        );
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "D2Wire".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: Some(InputMapConfig {
                default_context: "gameplay".to_string(),
                contexts,
                action_triggers,
            }),
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 4,
                ..MultiplayerConfig::default()
            }),
        },
        assets: BTreeMap::new(),
        entities,
        ui: None,
    }
}

fn setup_active_enhanced_input_world(extra_props: usize) -> World {
    let mut world = World::from_scene(make_d2_four_player_scene(extra_props), None, 77);
    world.push_input_context("combat");
    // Player 0: mid-hold on "charge" (4 ticks of 6 needed), and active chord guard+parry.
    world.apply_player_input(
        0,
        InputCommand {
            action: "charge".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(8),
        },
    );
    world.apply_player_input(
        0,
        InputCommand {
            action: "guard".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(4),
        },
    );
    world.apply_player_input(
        0,
        InputCommand {
            action: "parry".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(2),
        },
    );
    // Players 1..=3: first tap of "dash" (populates input_last_press_tick) and holds on "charge".
    for p in 1..=3u8 {
        world.apply_player_input(
            p,
            InputCommand {
                action: "dash".to_string(),
                pressed: Some(true),
                axis: None,
                frames: Some(1),
            },
        );
        world.apply_player_input(
            p,
            InputCommand {
                action: "charge".to_string(),
                pressed: Some(true),
                axis: None,
                frames: Some(8),
            },
        );
    }
    world.step_n(4);
    world
}

#[test]
fn d2_encode_snapshot_chunks_and_assembler_reordered_repeated_mismatched() {
    let mut world = setup_active_enhanced_input_world(200);
    let snap = world.snapshot().expect("snapshot succeeds");
    assert!(
        !snap.input_hold_ticks.is_empty(),
        "expected active input_hold_ticks across players"
    );
    assert!(
        !snap.input_last_press_tick.is_empty(),
        "expected active input_last_press_tick across players"
    );
    assert_eq!(snap.input_context_stack, vec!["gameplay".to_string()]);

    let packets = encode_snapshot_chunks(42, &world).expect("encode_snapshot_chunks must succeed");
    assert!(
        packets.len() >= 2,
        "expected multi-chunk snapshot for 200 extra props, got {} chunk(s)",
        packets.len()
    );

    // 1. Reorder chunks (reverse order) + repeat identical chunk + inject mismatched chunk metadata/payload.
    let mut asm = SnapshotAssembler::default();
    let total = packets.len();

    // Push last chunk first.
    let NetPacket::SnapshotChunk {
        transfer_id,
        tick,
        digest_overall,
        chunk_index,
        total_chunks,
        data_b64,
    } = packets[total - 1].clone()
    else {
        panic!("expected SnapshotChunk");
    };
    assert!(
        asm.push_chunk(
            transfer_id,
            tick,
            digest_overall.clone(),
            chunk_index,
            total_chunks,
            &data_b64
        )
        .unwrap()
        .is_none()
    );

    // Repeating identical chunk is idempotent.
    assert!(
        asm.push_chunk(
            transfer_id,
            tick,
            digest_overall.clone(),
            chunk_index,
            total_chunks,
            &data_b64
        )
        .unwrap()
        .is_none()
    );

    // Mismatched tick, total_chunks, digest_overall, and payload on active transfer_id must fail with Codec.
    let err_tick = asm.push_chunk(
        transfer_id,
        tick + 1,
        digest_overall.clone(),
        0,
        total_chunks,
        &data_b64,
    );
    assert!(matches!(err_tick, Err(NetError::Codec(_))));

    let err_total = asm.push_chunk(
        transfer_id,
        tick,
        digest_overall.clone(),
        0,
        total_chunks + 1,
        &data_b64,
    );
    assert!(matches!(err_total, Err(NetError::Codec(_))));

    let err_digest = asm.push_chunk(
        transfer_id,
        tick,
        "wrong_digest".to_string(),
        0,
        total_chunks,
        &data_b64,
    );
    assert!(matches!(err_digest, Err(NetError::Codec(_))));

    let err_payload = asm.push_chunk(
        transfer_id,
        tick,
        digest_overall.clone(),
        chunk_index,
        total_chunks,
        "AQID",
    );
    assert!(matches!(err_payload, Err(NetError::Codec(_))));

    // Push remaining chunks in reverse order; final chunk completes assembly cleanly.
    let mut assembled = None;
    for pkt in packets[..total - 1].iter().rev() {
        let NetPacket::SnapshotChunk {
            transfer_id,
            tick,
            digest_overall,
            chunk_index,
            total_chunks,
            data_b64,
        } = pkt.clone()
        else {
            panic!("expected SnapshotChunk");
        };
        let res = asm
            .push_chunk(
                transfer_id,
                tick,
                digest_overall,
                chunk_index,
                total_chunks,
                &data_b64,
            )
            .expect("valid reordered chunk");
        if res.is_some() {
            assembled = res;
        }
    }

    let (rt_tick, rt_digest, rt_snap) = assembled.expect("snapshot assembled");
    assert_eq!(rt_tick, world.clock.tick);
    assert_eq!(rt_digest, world.digest_v2().overall);

    // 2. Restore assembled snapshot into a fresh World and compare future trigger edges + digests.
    let mut restored = World::from_scene(make_d2_four_player_scene(200), None, 1);
    restored.restore(&rt_snap).expect("restore assembled snap");
    assert_eq!(restored.digest().overall, world.digest().overall);
    assert_eq!(restored.input_context_stack, vec!["gameplay".to_string()]);

    // Complete second tap of "dash" for players 1..=3 and advance 2 more ticks so "charge" hold reaches 6 ticks.
    for w in [&mut world, &mut restored] {
        for p in 1..=3u8 {
            w.apply_player_input(
                p,
                InputCommand {
                    action: "dash".to_string(),
                    pressed: Some(true),
                    axis: None,
                    frames: Some(1),
                },
            );
        }
        w.step_tick();
        for p in 0..=3u8 {
            assert_eq!(
                w.input_just_triggered(p, "dash"),
                p >= 1,
                "player {p} dash double-tap"
            );
            assert!(
                !w.input_is_triggered(p, "charge"),
                "player {p} charge not yet 6 ticks at tick 5"
            );
        }
        w.step_tick();
        for p in 0..=3u8 {
            assert!(
                w.input_just_triggered(p, "charge"),
                "player {p} charge rising edge at tick 6"
            );
            assert!(w.input_is_triggered(p, "charge"));
        }
        assert_eq!(w.pop_input_context(), Some("gameplay".to_string()));
    }

    assert_eq!(restored.digest().overall, world.digest().overall);
}
