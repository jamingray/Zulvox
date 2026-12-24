use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, EntityDoc, JointComponent, JointKind,
    ProjectTemplate, RigidBodyComponent, RigidBodyKind, generate_template,
};
use zulvox_physics::PhysicsWorld;

fn static_rb() -> RigidBodyComponent {
    RigidBodyComponent {
        kind: RigidBodyKind::Static,
        mass: None,
        friction: Some(0.6),
        restitution: Some(0.0),
        ccd: false,
        lock_axes: None,
        gravity_scale: 1.0,
    }
}

fn dynamic_rb(mass: f32, gravity_scale: f32) -> RigidBodyComponent {
    RigidBodyComponent {
        kind: RigidBodyKind::Dynamic,
        mass: Some(mass),
        friction: Some(0.6),
        restitution: Some(0.0),
        ccd: false,
        lock_axes: None,
        gravity_scale,
    }
}

fn box_col(size: [f32; 3], layer: u32, mask: u32, is_trigger: bool) -> ColliderComponent {
    ColliderComponent {
        shape: ColliderShape::Box,
        size: Some(size),
        radius: None,
        height: None,
        center: [0.0; 3],
        is_trigger,
        friction: Some(0.6),
        restitution: Some(0.0),
        collision_layer: layer,
        collision_mask: mask,
    }
}

fn rect_col(size: [f32; 2], layer: u32, mask: u32, is_trigger: bool) -> ColliderComponent {
    ColliderComponent {
        shape: ColliderShape::Rect2d,
        size: Some([size[0], size[1], 1.0]),
        radius: None,
        height: None,
        center: [0.0; 3],
        is_trigger,
        friction: Some(0.6),
        restitution: Some(0.0),
        collision_layer: layer,
        collision_mask: mask,
    }
}

#[test]
fn collision_layers_filter_contacts_raycasts_and_character_3d() {
    let mut s = generate_template(ProjectTemplate::ThreeDStarter, "Layers3D").scene;
    // Wall on layer 2 (mask 2): blocks default player? No, player is layer 1 / mask u32::MAX.
    // Because test mode is And, wall mask=2 rejects player layer=1!
    s.entities.push(
        EntityDoc::new("ghost_wall", "GhostWall")
            .with_position([0.0, 1.0, -2.0])
            .with_component(Component::RigidBody(static_rb()))
            .with_component(Component::Collider(box_col([4.0, 3.0, 0.5], 2, 2, false))),
    );
    // Raycast-only sensor orb on layer 8 with collisionMask = 0 sitting behind ghost_wall.
    s.entities.push(
        EntityDoc::new("sensor_orb", "SensorOrb")
            .with_position([0.0, 1.0, -5.0])
            .with_component(Component::Collider(box_col([1.5, 1.5, 1.5], 8, 0, true))),
    );

    let mut pw = PhysicsWorld::build_from_scene(&s, [0.0, -9.81, 0.0]);
    pw.step(1.0 / 60.0);

    // Unmasked ray hits ghost_wall first; mask=8 ray ignores ghost_wall and hits sensor_orb even though sensor mask=0!
    let hit_all = pw
        .raycast([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], 20.0, Some("player"))
        .expect("unmasked hit");
    assert_eq!(hit_all.entity_id, "ghost_wall");

    let hit_orb = pw
        .raycast_with_mask(
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            20.0,
            Some("player"),
            Some(8),
        )
        .expect("mask=8 hit");
    assert_eq!(hit_orb.entity_id, "sensor_orb");

    // Player (layer 1) walks straight through ghost_wall (layer 2, mask 2).
    for _ in 0..45 {
        pw.move_character("player", [0.0, 0.0, -0.1], 1.0 / 60.0, 0.35, 45.0);
        pw.step(1.0 / 60.0);
    }
    let z = pw
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "player")
        .unwrap()
        .1
        .position[2];
    assert!(
        z < -3.5,
        "player should pass through layer-2 wall, got z={z}"
    );

    // Flipping ghost_wall back to mask u32::MAX allows raycast mask 2 to still match and blocks overlaps on other mask.
    assert!(pw.set_collision_groups("ghost_wall", 2, u32::MAX));
    assert_eq!(pw.collider_layer("ghost_wall"), Some(2));
}

#[test]
fn joints_3d_all_kinds_motors_and_snapshot_determinism() {
    let mut s = generate_template(ProjectTemplate::ThreeDEmpty, "Joints3D").scene;
    s.entities.push(
        EntityDoc::new("post", "Post")
            .with_position([0.0, 2.0, 0.0])
            .with_component(Component::RigidBody(static_rb()))
            .with_component(Component::Collider(box_col([0.4, 2.0, 0.4], 4, 4, false))),
    );
    s.entities.push(
        EntityDoc::new("gate", "Gate")
            .with_position([1.0, 2.0, 0.0])
            .with_component(Component::RigidBody(dynamic_rb(2.0, 0.0)))
            .with_component(Component::Collider(box_col([2.0, 1.5, 0.2], 4, 4, false)))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Hinge,
                target_entity: "post".to_string(),
                local_anchor_a: [-1.0, 0.0, 0.0],
                local_anchor_b: [0.0, 0.0, 0.0],
                axis: Some([0.0, 1.0, 0.0]),
                limits: Some([0.0, 1.55]),
                motor_target_velocity: None,
                motor_target_position: None,
                motor_stiffness: None,
                motor_damping: None,
                motor_max_force: Some(120.0),
                rest_length: None,
                stiffness: None,
                damping: None,
                contacts_enabled: false,
                enabled: true,
            })),
    );
    s.entities.push(
        EntityDoc::new("anchor_s", "SliderAnchor")
            .with_position([5.0, 2.0, 0.0])
            .with_component(Component::RigidBody(static_rb())),
    );
    s.entities.push(
        EntityDoc::new("slider", "Slider")
            .with_position([5.0, 2.0, 0.0])
            .with_component(Component::RigidBody(dynamic_rb(1.0, 0.0)))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Slider,
                target_entity: "anchor_s".to_string(),
                local_anchor_a: [0.0; 3],
                local_anchor_b: [0.0; 3],
                axis: Some([1.0, 0.0, 0.0]),
                limits: Some([-2.0, 2.0]),
                motor_target_velocity: Some(2.0),
                motor_target_position: None,
                motor_stiffness: None,
                motor_damping: Some(10.0),
                motor_max_force: Some(50.0),
                rest_length: None,
                stiffness: None,
                damping: None,
                contacts_enabled: false,
                enabled: true,
            })),
    );
    s.entities.push(
        EntityDoc::new("fixed_child", "FixedChild")
            .with_position([0.0, 4.0, 0.0])
            .with_component(Component::RigidBody(dynamic_rb(1.0, 1.0)))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Fixed,
                target_entity: "post".to_string(),
                local_anchor_a: [0.0, -2.0, 0.0],
                local_anchor_b: [0.0, 0.0, 0.0],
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
    );
    s.entities.push(
        EntityDoc::new("spring_bob", "SpringBob")
            .with_position([-5.0, 0.0, 0.0])
            .with_component(Component::RigidBody(dynamic_rb(1.0, 1.0)))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Spring,
                target_entity: "post".to_string(),
                local_anchor_a: [0.0; 3],
                local_anchor_b: [-5.0, 0.0, 0.0],
                axis: None,
                limits: None,
                motor_target_velocity: None,
                motor_target_position: None,
                motor_stiffness: None,
                motor_damping: None,
                motor_max_force: None,
                rest_length: Some(1.5),
                stiffness: Some(30.0),
                damping: Some(3.0),
                contacts_enabled: false,
                enabled: true,
            })),
    );

    let mut pw = PhysicsWorld::build_from_scene(&s, [0.0, -9.81, 0.0]);
    assert!(pw.set_joint_motor_position("gate", 1.2, Some(60.0), Some(8.0), Some(150.0)));
    for _ in 0..30 {
        pw.step(1.0 / 60.0);
    }
    let snap = pw.snapshot().expect("snapshot succeeds");

    for _ in 0..60 {
        pw.step(1.0 / 60.0);
    }
    let poses_a = pw.read_all_poses();
    let slider_x = poses_a
        .iter()
        .find(|(id, _)| id == "slider")
        .unwrap()
        .1
        .position[0];
    let gate_rot = poses_a
        .iter()
        .find(|(id, _)| id == "gate")
        .unwrap()
        .1
        .rotation;
    let fixed_y = poses_a
        .iter()
        .find(|(id, _)| id == "fixed_child")
        .unwrap()
        .1
        .position[1];
    assert!(
        (slider_x - 5.0).abs() > 0.5,
        "slider should move along X axis toward joint limit (got {slider_x})"
    );
    assert!(
        gate_rot[1].abs() > 0.1,
        "hinged gate should rotate around Y, got {gate_rot:?}"
    );
    assert!(
        (fixed_y - 4.0).abs() < 0.05,
        "fixed child should remain pinned at y=4, got {fixed_y}"
    );

    // Restore snapshot and replay exact same 60 ticks -> bit-exact match.
    pw.restore(&snap).expect("restore succeeds");
    for _ in 0..60 {
        pw.step(1.0 / 60.0);
    }
    let poses_b = pw.read_all_poses();
    assert_eq!(poses_a, poses_b, "joint snapshot/restore must be bit-exact");

    // Disabling fixed joint allows fixed_child to fall under gravity.
    assert!(pw.set_joint_enabled("fixed_child", false));
    for _ in 0..30 {
        pw.step(1.0 / 60.0);
    }
    let fell_y = pw
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "fixed_child")
        .unwrap()
        .1
        .position[1];
    assert!(
        fell_y < 3.5,
        "disabled fixed joint must let body fall, got {fell_y}"
    );
}

#[test]
fn joints_and_layers_2d_snapshot_determinism() {
    let mut s = generate_template(ProjectTemplate::TwoDEmpty, "Joints2D").scene;
    s.entities.push(
        EntityDoc::new("anchor", "Anchor")
            .with_position([0.0, 5.0, 0.0])
            .with_component(Component::RigidBody(static_rb()))
            .with_component(Component::Collider(rect_col([0.5, 0.5], 4, 4, false))),
    );
    s.entities.push(
        EntityDoc::new("bob", "Bob")
            .with_position([1.5, 5.0, 0.0])
            .with_component(Component::RigidBody(dynamic_rb(1.0, 1.0)))
            .with_component(Component::Collider(rect_col([0.6, 0.6], 4, 4, false)))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Hinge,
                target_entity: "anchor".to_string(),
                local_anchor_a: [-1.5, 0.0, 0.0],
                local_anchor_b: [0.0, 0.0, 0.0],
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
    );
    s.entities.push(
        EntityDoc::new("target_sensor", "TargetSensor")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Collider(rect_col([1.0, 1.0], 8, 0, true))),
    );

    let mut pw = PhysicsWorld::build_from_scene(&s, [0.0, -18.0, 0.0]);
    let hit = pw
        .raycast_with_mask([0.0, 3.0, 0.0], [0.0, -1.0, 0.0], 10.0, None, Some(8))
        .expect("2D masked ray hits layer-8 sensor");
    assert_eq!(hit.entity_id, "target_sensor");

    for _ in 0..15 {
        pw.step(1.0 / 60.0);
    }
    let snap = pw.snapshot().unwrap();
    for _ in 0..45 {
        pw.step(1.0 / 60.0);
    }
    let a = pw.read_all_poses();
    let bob_pos = a.iter().find(|(id, _)| id == "bob").unwrap().1.position;
    let dist = (bob_pos[0] * bob_pos[0] + (bob_pos[1] - 5.0) * (bob_pos[1] - 5.0)).sqrt();
    assert!(
        (dist - 1.5).abs() < 0.25,
        "2D pendulum bob should swing around radius 1.5, got dist={dist}, pos={bob_pos:?}"
    );
    pw.restore(&snap).unwrap();
    for _ in 0..45 {
        pw.step(1.0 / 60.0);
    }
    assert_eq!(
        a,
        pw.read_all_poses(),
        "2D joint snapshot/restore must be bit-exact"
    );
}
