use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, EntityDoc, MultiplayerConfig, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneMeta, SceneSpace, SpawnComponent,
};
use zulvox_sim::{InputCommand, ReplayFile, ReplayInputEvent, World, verify_replay};

fn make_mp_scene(player_count: u8) -> SceneDocument {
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

    for i in 0..player_count {
        let x = (i as f32 - (player_count as f32 - 1.0) * 0.5) * 4.0;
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
            name: "MP Arena Test".to_string(),
            space: SceneSpace::ThreeD,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: player_count,
                ..MultiplayerConfig::default()
            }),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

#[test]
fn multiplayer_inputs_drive_players_independently_and_snapshot_roundtrips() {
    let scene = make_mp_scene(4);
    let mut world = World::from_scene(scene.clone(), None, 42);
    assert_eq!(world.active_player_count(), 4);

    // Move P0 +X, P1 -X, P2 forward (-Z), P3 backward (+Z).
    world.apply_player_input(
        0,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([1.0, 0.0]),
            frames: Some(30),
        },
    );
    world.apply_player_input(
        1,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([-1.0, 0.0]),
            frames: Some(30),
        },
    );
    world.apply_player_input(
        2,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([0.0, 1.0]),
            frames: Some(30),
        },
    );
    world.apply_player_input(
        3,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([0.0, -1.0]),
            frames: Some(30),
        },
    );

    world.step_n(15);
    let snap = world.snapshot().expect("snapshot mid-movement");
    assert_eq!(snap.player_inputs.len(), 3);
    world.step_n(15);
    let full_digest = world.digest();

    let p0_start = -6.0;
    let p1_start = -2.0;
    let p0 = world.entities["p0"].transform.position;
    let p1 = world.entities["p1"].transform.position;
    let p2 = world.entities["p2"].transform.position;
    let p3 = world.entities["p3"].transform.position;
    assert!(p0[0] > p0_start + 1.5, "p0 should move +X: {p0:?}");
    assert!(p1[0] < p1_start - 1.5, "p1 should move -X: {p1:?}");
    assert!(p2[2] < -1.5, "p2 should move -Z: {p2:?}");
    assert!(p3[2] > 1.5, "p3 should move +Z: {p3:?}");

    // Restore mid-movement snapshot and re-simulate the remaining 15 ticks.
    world.restore(&snap).expect("restore snapshot");
    world.step_n(15);
    assert_eq!(world.digest().overall, full_digest.overall);

    // Replay verification preserves per-player inputs cleanly.
    let replay = ReplayFile {
        format: "zulvox-replay".to_string(),
        version: 1,
        scene_name: "mp-arena".to_string(),
        seed: 42,
        tick_rate: 60,
        total_ticks: 30,
        inputs: vec![
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([1.0, 0.0]),
                    frames: Some(30),
                },
                player_index: None,
            },
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([-1.0, 0.0]),
                    frames: Some(30),
                },
                player_index: Some(1),
            },
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([0.0, 1.0]),
                    frames: Some(30),
                },
                player_index: Some(2),
            },
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([0.0, -1.0]),
                    frames: Some(30),
                },
                player_index: Some(3),
            },
        ],
        checkpoints: vec![zulvox_sim::DigestCheckpoint {
            tick: 30,
            digest: full_digest,
        }],
    };
    let verify = verify_replay(scene, None, &replay);
    assert!(verify.ok, "multiplayer replay verify failed: {verify:?}");
}
