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
