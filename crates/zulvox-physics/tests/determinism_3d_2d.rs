use zulvox_contract::{ProjectTemplate, generate_template};
use zulvox_physics::PhysicsWorld;

#[test]
fn raycast_and_character_controller_work_in_3d_and_2d() {
    // 3D
    let s3 = generate_template(ProjectTemplate::ThreeDStarter, "Phys3D").scene;
    let mut p3 = PhysicsWorld::build_from_scene(&s3, [0.0, -9.81, 0.0]);
    p3.step(1.0 / 60.0);
    let hit3 = p3
        .raycast([0.0, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0, Some("player"))
        .expect("3D raycast hits floor");
    assert_eq!(hit3.entity_id, "floor");
    let step3 = p3
        .move_character("player", [0.0, -0.1, -0.2], 1.0 / 60.0, 0.35, 45.0)
        .expect("3D move");
    assert!(step3.position[2] < 0.0);

    // 2D
    let s2 = generate_template(ProjectTemplate::TwoDStarter, "Phys2D").scene;
    let mut p2 = PhysicsWorld::build_from_scene(&s2, [0.0, -18.0, 0.0]);
    p2.step(1.0 / 60.0);
    let hit2 = p2
        .raycast([0.0, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0, Some("player"))
        .expect("2D raycast hits floor");
    assert_eq!(hit2.entity_id, "floor");
    let step2 = p2
        .move_character("player", [0.2, -0.1, 0.0], 1.0 / 60.0, 0.25, 45.0)
        .expect("2D move");
    assert!(step2.position[0] > 0.0);
}

#[test]
fn disabled_collider_unblocks_raycast_and_character_in_3d_and_2d() {
    use zulvox_contract::{
        ColliderComponent, ColliderShape, Component, EntityDoc, RigidBodyComponent, RigidBodyKind,
    };

    // 3D: wall/door at z = -2.0 blocks player moving along -Z until disabled.
    let mut s3 = generate_template(ProjectTemplate::ThreeDStarter, "Door3D").scene;
    s3.entities.push(
        EntityDoc::new("door", "Door")
            .with_position([0.0, 1.0, -2.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: Some(0.5),
                restitution: Some(0.0),
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([4.0, 3.0, 0.8]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: Some(0.5),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    let mut p3 = PhysicsWorld::build_from_scene(&s3, [0.0, -9.81, 0.0]);
    p3.step(1.0 / 60.0);
    let hit_before3 = p3
        .raycast([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], 10.0, Some("player"))
        .expect("3D ray hits door");
    assert_eq!(hit_before3.entity_id, "door");
    for _ in 0..40 {
        p3.move_character("player", [0.0, 0.0, -0.1], 1.0 / 60.0, 0.35, 45.0);
        p3.step(1.0 / 60.0);
    }
    let blocked_z = p3
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "player")
        .unwrap()
        .1
        .position[2];
    assert!(
        blocked_z > -1.8,
        "expected 3D door to block player, got z={blocked_z}"
    );

    assert!(p3.set_collider_enabled("door", false));
    assert!(
        p3.raycast([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], 10.0, Some("player"))
            .is_none_or(|h| h.entity_id != "door"),
        "disabled 3D door must not block raycast"
    );
    for _ in 0..40 {
        p3.move_character("player", [0.0, 0.0, -0.1], 1.0 / 60.0, 0.35, 45.0);
        p3.step(1.0 / 60.0);
    }
    let passed_z = p3
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "player")
        .unwrap()
        .1
        .position[2];
    assert!(
        passed_z < -3.0,
        "expected player to walk through disabled 3D door, got z={passed_z}"
    );

    // 2D: wall/door at x = 2.0 blocks player moving along +X until disabled.
    // Remove `crate_01` from TwoDStarter (at x=2.5) so it doesn't rest on the floor directly behind the door.
    let mut s2 = generate_template(ProjectTemplate::TwoDStarter, "Door2D").scene;
    s2.entities.retain(|e| e.id != "crate_01");
    s2.entities.push(
        EntityDoc::new("door", "Door")
            .with_position([2.0, 1.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: Some(0.5),
                restitution: Some(0.0),
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Rect2d,
                size: Some([0.8, 3.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: Some(0.5),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    let mut p2 = PhysicsWorld::build_from_scene(&s2, [0.0, -18.0, 0.0]);
    p2.step(1.0 / 60.0);
    let hit_before2 = p2
        .raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, Some("player"))
        .expect("2D ray hits door");
    assert_eq!(hit_before2.entity_id, "door");
    for _ in 0..40 {
        p2.move_character("player", [0.1, 0.0, 0.0], 1.0 / 60.0, 0.25, 45.0);
        p2.step(1.0 / 60.0);
    }
    let blocked_x = p2
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "player")
        .unwrap()
        .1
        .position[0];
    assert!(
        blocked_x < 1.8,
        "expected 2D door to block player, got x={blocked_x}"
    );

    assert!(p2.set_collider_enabled("door", false));
    assert!(
        p2.raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, Some("player"))
            .is_none_or(|h| h.entity_id != "door"),
        "disabled 2D door must not block raycast"
    );
    for _ in 0..40 {
        p2.move_character("player", [0.1, 0.0, 0.0], 1.0 / 60.0, 0.25, 45.0);
        p2.step(1.0 / 60.0);
    }
    let passed_x = p2
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "player")
        .unwrap()
        .1
        .position[0];
    assert!(
        passed_x > 3.0,
        "expected player to walk through disabled 2D door, got x={passed_x}"
    );
}

#[test]
fn dynamic_bodies_do_not_fall_through_floor_during_character_steps_2d_and_3d() {
    let s2 = generate_template(ProjectTemplate::TwoDStarter, "CrateFloor2D").scene;
    let mut p2 = PhysicsWorld::build_from_scene(&s2, [0.0, -18.0, 0.0]);
    for _ in 0..60 {
        p2.move_character("player", [0.05, 0.0, 0.0], 1.0 / 60.0, 0.25, 45.0);
        p2.step(1.0 / 60.0);
    }
    let crate_2d = p2
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "crate_01")
        .expect("2D crate exists")
        .1;
    assert!(
        crate_2d.position[1] > 0.3 && crate_2d.position[1] < 0.7,
        "2D dynamic crate should rest on floor (~0.5), got {:?}",
        crate_2d.position
    );

    let s3 = generate_template(ProjectTemplate::ThreeDStarter, "CrateFloor3D").scene;
    let mut p3 = PhysicsWorld::build_from_scene(&s3, [0.0, -9.81, 0.0]);
    for _ in 0..60 {
        p3.move_character("player", [0.0, 0.0, -0.05], 1.0 / 60.0, 0.35, 45.0);
        p3.step(1.0 / 60.0);
    }
    let crate_3d = p3
        .read_all_poses()
        .into_iter()
        .find(|(id, _)| id == "crate_01")
        .expect("3D crate exists")
        .1;
    assert!(
        crate_3d.position[1] > 0.3 && crate_3d.position[1] < 0.7,
        "3D dynamic crate should rest on floor (~0.5), got {:?}",
        crate_3d.position
    );
}
