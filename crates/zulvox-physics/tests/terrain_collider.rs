use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, EntityDoc, RigidBodyComponent, RigidBodyKind,
    SceneDocument, SceneKind, SceneMeta, SceneSpace, TerrainComponent, TerrainOp, TransformDoc,
};
use zulvox_physics::PhysicsWorld;
use zulvox_terrain::evaluate_terrain;

fn asymmetric_terrain() -> TerrainComponent {
    TerrainComponent {
        // Intentionally non-square width/depth and size to catch any X/Z transpose bugs.
        width: 21,
        depth: 17,
        size: [20.0, 16.0],
        height_scale: 1.0,
        seed: 7,
        ops: vec![
            // Distinct tall hill in (+X, -Z) quadrant
            TerrainOp::RaiseLower {
                x: 4.0,
                z: -3.0,
                radius: 4.5,
                delta: 5.5,
                falloff: 1.5,
            },
            // Distinct lower hill in (-X, +Z) quadrant
            TerrainOp::RaiseLower {
                x: -5.0,
                z: 4.0,
                radius: 4.0,
                delta: 2.8,
                falloff: 1.5,
            },
            // Subtle basin at center
            TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 2.5,
                delta: -1.2,
                falloff: 1.2,
            },
        ],
        low_color: None,
        mid_color: None,
        high_color: None,
        splat_layers: vec![],
        triplanar_enabled: false,
        triplanar_slope_threshold_deg: 32.0,
        splat_ops: vec![],
    }
}

#[test]
fn heightfield_raycast_matches_asymmetric_terrain_and_dynamic_sphere_settles() {
    let terrain = asymmetric_terrain();
    let grid = evaluate_terrain(&terrain);
    assert!(
        grid.sample_height(4.0, -3.0) > 4.5,
        "tall hill expected at (+4, -3)"
    );
    assert!(
        grid.sample_height(-4.0, 3.0) < 3.0,
        "opposite corner must be lower"
    );

    let mut world = PhysicsWorld::new(SceneSpace::ThreeD, [0.0, -9.81, 0.0]);
    world.add_terrain_entity("terrain", &TransformDoc::default(), &terrain);

    let sample_points: &[[f32; 2]] = &[
        [4.0, -3.0],
        [3.2, -2.1],
        [5.5, -4.0],
        [-5.0, 4.0],
        [-4.2, 3.3],
        [-6.5, 4.5],
        [0.0, 0.0],
        [0.7, -0.4],
        [-8.0, -6.0],
        [8.15, 5.85],
        [1.5, 2.5],
        [-2.5, -3.5],
    ];

    for &[x, z] in sample_points {
        let expected_y = grid.sample_height(x, z);
        let hit = world
            .raycast([x, 20.0, z], [0.0, -1.0, 0.0], 40.0, None)
            .unwrap_or_else(|| panic!("raycast at ({x}, {z}) missed terrain"));
        assert_eq!(hit.entity_id, "terrain");
        assert!(
            (hit.point[1] - expected_y).abs() < 0.05,
            "at ({x}, {z}): raycast hit y={} vs grid.sample_height={expected_y}",
            hit.point[1]
        );
        assert!(hit.normal[1] > 0.0, "terrain normal must face +Y");
    }

    // Drop a dynamic sphere above the (+4, -3) hillside and verify it settles on the surface.
    let drop_x = 4.0;
    let drop_z = -3.0;
    let radius = 0.5;
    let ground_y = grid.sample_height(drop_x, drop_z);
    world.upsert_entity(
        "ball",
        &TransformDoc {
            position: [drop_x, ground_y + 4.0, drop_z],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        },
        Some(&RigidBodyComponent {
            kind: RigidBodyKind::Dynamic,
            mass: Some(1.0),
            friction: Some(0.9),
            restitution: Some(0.05),
            ccd: true,
            lock_axes: None,
            gravity_scale: 1.0,
        }),
        Some(&ColliderComponent {
            shape: ColliderShape::Sphere,
            size: None,
            radius: Some(radius),
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.9),
            restitution: Some(0.05),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }),
        None,
    );

    for _ in 0..240 {
        world.step(1.0 / 60.0);
    }

    let ball_pose = world
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "ball")
        .expect("ball body must exist")
        .1;
    let local_ground = grid.sample_height(ball_pose.position[0], ball_pose.position[2]);
    assert!(
        ball_pose.position[1] >= local_ground + radius - 0.08
            && ball_pose.position[1] <= local_ground + radius + 0.2,
        "ball should rest on terrain (ball_y={}, local_ground={local_ground}, r={radius})",
        ball_pose.position[1]
    );
}

#[test]
fn build_from_scene_registers_terrain_and_supports_character_controller() {
    let terrain = asymmetric_terrain();
    let grid = evaluate_terrain(&terrain);

    let scene = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "TerrainScene".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: Default::default(),
        ui: None,
        entities: vec![
            EntityDoc::new("ground", "Ground").with_component(Component::Terrain(terrain)),
            EntityDoc::new("hero", "Hero")
                .with_position([4.0, grid.sample_height(4.0, -3.0) + 1.0, -3.0])
                .with_component(Component::Controller(
                    zulvox_contract::ControllerComponent {
                        kind: zulvox_contract::ControllerKind::Character3d,
                        speed: 5.0,
                        jump: 6.0,
                        gravity: None,
                        max_fall_speed: None,
                        accel: None,
                        decel: None,
                        step_height: Some(0.4),
                        slope_limit_deg: Some(50.0),
                        player_index: None,
                        turn_speed_deg: None,
                        face_movement: None,
                        movement_space: None,
                        carry_on_moving_platforms: true,
                        coyote_time_s: 0.0,
                        jump_buffer_s: 0.0,
                    },
                ))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.35),
                    height: Some(1.6),
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: None,
                    restitution: None,
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
        ],
    };

    let mut world = PhysicsWorld::build_from_scene(&scene, [0.0, -9.81, 0.0]);
    let hit = world
        .raycast([4.0, 15.0, -3.0], [0.0, -1.0, 0.0], 30.0, Some("hero"))
        .expect("raycast should hit terrain built from scene");
    assert_eq!(hit.entity_id, "ground");
    assert!((hit.point[1] - grid.sample_height(4.0, -3.0)).abs() < 0.05);

    let step = world
        .move_character("hero", [0.0, -0.35, 0.0], 1.0 / 60.0, 0.4, 50.0)
        .expect("move_character should succeed");
    assert!(step.grounded, "character should land cleanly on terrain");
}
