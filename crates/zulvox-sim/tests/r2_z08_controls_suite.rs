use zulvox_contract::{
    Bounds3, CameraComponent, CameraKind, CameraProjection, ColliderComponent, ColliderShape,
    Component, ControllerComponent, ControllerKind, EntityDoc, MovementSpace, NavAgentComponent,
    NavAgentMode, ProjectTemplate, RigidBodyComponent, RigidBodyKind, SceneDocument,
    generate_template,
};
use zulvox_sim::script_api::{ScriptEngine, ScriptReloadResult, ScriptStats};
use zulvox_sim::{InputCommand, SimEvent, World};

fn yaw_from_quat(q: [f32; 4]) -> f32 {
    // Rotate [0, 0, -1] by unit quaternion q.
    let [qx, qy, qz, qw] = q;
    let tx = 2.0 * (-qy);
    let ty = 2.0 * qx;
    let fx = qw * tx + qy * 0.0 - qz * ty;
    let fz = -1.0 + qw * 0.0 + qx * ty - qy * tx;
    (-fx).atan2(-fz)
}

fn angle_diff(a: f32, b: f32) -> f32 {
    let mut d = a - b;
    while d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    }
    while d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    d
}

fn make_3d_control_scene(cam_kind: CameraKind) -> SceneDocument {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Controls Test").scene;
    scene
        .entities
        .retain(|e| e.id != "crate_01" && e.id != "goal_finish");
    if let Some(cam) = scene.entity_mut("main_camera") {
        cam.components.insert(Component::Camera(CameraComponent {
            kind: cam_kind,
            projection: CameraProjection::Perspective,
            fov: Some(60.0),
            primary: true,
            target: Some("player".to_string()),
            distance: Some(8.0),
            near: Some(0.1),
            far: Some(500.0),
            target_offset: Some([0.0, 1.5, 0.0]),
            mouse_sensitivity: Some(0.2),
            ..CameraComponent::default()
        }));
    }
    if let Some(player) = scene.entity_mut("player") {
        player.transform.position = [0.0, 1.0, 0.0];
        player
            .components
            .insert(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character3d,
                speed: 6.0,
                jump: 7.0,
                gravity: Some(18.0),
                step_height: Some(0.3),
                slope_limit_deg: Some(45.0),
                ..ControllerComponent::default()
            }));
    }
    scene
}

#[test]
fn first_person_mouse_look_clamped_pitch_and_camera_relative_strafing() {
    let mut scene = make_3d_control_scene(CameraKind::FirstPerson);
    if let Some(cam) = scene.entity_mut("main_camera")
        && let Some(Component::Camera(c)) = cam.components.0.get_mut("camera")
    {
        c.min_pitch_deg = Some(-75.0);
        c.max_pitch_deg = Some(75.0);
    }

    let mut world = World::from_scene(scene, None, 10);
    world.step_n(20); // Settle on floor.

    // Mouse moves right (+450 px * 0.2 = 90 deg right -> -90 deg yaw) and far up (-1000 px -> clamp +75 deg).
    world.apply_player_look_delta(0, 450.0, -1000.0);
    world.step_tick();

    let orbit = world
        .camera_orbit_angles("main_camera")
        .expect("fp orbit angles");
    assert!(
        angle_diff(orbit[0], -std::f32::consts::FRAC_PI_2).abs() < 1e-3,
        "expected yaw -90deg, got {}",
        orbit[0].to_degrees()
    );
    assert!(
        (orbit[1] - 75.0_f32.to_radians()).abs() < 1e-3,
        "expected clamped pitch +75deg, got {}",
        orbit[1].to_degrees()
    );

    // Player capsule stays upright (zero X/Z tilt) while matching yaw.
    let p_rot = world.entities["player"].transform.rotation;
    assert!(
        p_rot[0].abs() < 1e-4 && p_rot[2].abs() < 1e-4,
        "capsule tilted: {p_rot:?}"
    );
    assert!(
        angle_diff(yaw_from_quat(p_rot), -std::f32::consts::FRAC_PI_2).abs() < 1e-2,
        "expected player yaw -90deg, got {}",
        yaw_from_quat(p_rot).to_degrees()
    );

    // Camera position follows player + targetOffset.
    let p_pos = world.entities["player"].transform.position;
    let c_pos = world.entities["main_camera"].transform.position;
    assert!((c_pos[0] - p_pos[0]).abs() < 1e-4);
    assert!((c_pos[1] - (p_pos[1] + 1.5)).abs() < 1e-4);
    assert!((c_pos[2] - p_pos[2]).abs() < 1e-4);

    // Pressing W (move = [0, 1]) moves forward along camera's +X look direction.
    let start_pos = world.entities["player"].transform.position;
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(20),
    });
    world.step_n(20);
    let after_w = world.entities["player"].transform.position;
    assert!(
        after_w[0] > start_pos[0] + 1.5 && (after_w[2] - start_pos[2]).abs() < 0.1,
        "expected +X forward move, got start={start_pos:?} after={after_w:?}"
    );

    // Pressing D (move = [1, 0]) strafes right (+Z when looking +X).
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(20),
    });
    world.step_n(20);
    let after_d = world.entities["player"].transform.position;
    assert!(
        after_d[2] > after_w[2] + 1.5 && (after_d[0] - after_w[0]).abs() < 0.1,
        "expected +Z strafe, got before={after_w:?} after={after_d:?}"
    );
}

#[test]
fn third_person_mouse_orbit_camera_relative_and_smooth_character_turn() {
    let scene = make_3d_control_scene(CameraKind::ThirdPerson);
    let mut world = World::from_scene(scene, None, 22);
    world.step_n(20);

    // Orbit camera 90 deg right (+450 px * 0.2 = 90 deg) and +10 deg pitch.
    world.apply_player_look_delta(0, 450.0, 50.0);
    world.step_tick();

    let orb1 = world.camera_orbit_angles("main_camera").expect("tp orbit");
    assert!(
        angle_diff(orb1[0], -std::f32::consts::FRAC_PI_2).abs() < 1e-3,
        "expected camera yaw -90deg, got {}",
        orb1[0].to_degrees()
    );
    assert!(
        (orb1[1] - 32.0_f32.to_radians()).abs() < 1e-2,
        "expected 22+10=32deg pitch, got {}",
        orb1[1].to_degrees()
    );

    // Character should NOT have rotated just from orbiting camera.
    let yaw_idle = yaw_from_quat(world.entities["player"].transform.rotation);
    assert!(
        yaw_idle.abs() < 1e-3,
        "player rotated on camera orbit: {yaw_idle}"
    );

    // Press W: moves toward +X (camera forward) and smoothly faces +X (-90 deg yaw).
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(25),
    });
    world.step_n(25);
    let p_after_w = world.entities["player"].transform.position;
    let yaw_after_w = yaw_from_quat(world.entities["player"].transform.rotation);
    assert!(
        p_after_w[0] > 1.5,
        "expected +X movement, got {p_after_w:?}"
    );
    assert!(
        angle_diff(yaw_after_w, -std::f32::consts::FRAC_PI_2).abs() < 0.05,
        "expected character facing +X (-90deg), got {}",
        yaw_after_w.to_degrees()
    );

    // Press S: turns 180 deg to face -X (+90 deg yaw, toward camera!) WITHOUT rotating camera backwards.
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, -1.0]),
        frames: Some(30),
    });
    world.step_n(30);
    let p_after_s = world.entities["player"].transform.position;
    let yaw_after_s = yaw_from_quat(world.entities["player"].transform.rotation);
    let orb_after_s = world.camera_orbit_angles("main_camera").expect("tp orbit");
    assert!(
        p_after_s[0] < p_after_w[0] - 1.5,
        "expected -X movement, got {p_after_s:?}"
    );
    assert!(
        angle_diff(yaw_after_s, std::f32::consts::FRAC_PI_2).abs() < 0.05,
        "expected character facing -X (+90deg), got {}",
        yaw_after_s.to_degrees()
    );
    assert!(
        angle_diff(orb_after_s[0], -std::f32::consts::FRAC_PI_2).abs() < 1e-3,
        "camera yaw should NOT snap behind character on S: {}",
        orb_after_s[0].to_degrees()
    );

    // Without prior mouse look on a fresh ThirdPerson world, pressing S turns character 180 deg
    // toward +Z while camera locks at yaw 0 instead of swinging behind character's back.
    let mut fresh = World::from_scene(make_3d_control_scene(CameraKind::ThirdPerson), None, 99);
    fresh.step_n(15);
    fresh.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, -1.0]),
        frames: Some(30),
    });
    fresh.step_n(30);
    let fresh_yaw = yaw_from_quat(fresh.entities["player"].transform.rotation);
    let fresh_orb = fresh
        .camera_orbit_angles("main_camera")
        .expect("locked orbit");
    assert!(angle_diff(fresh_yaw, std::f32::consts::PI).abs() < 0.05);
    assert!(
        fresh_orb[0].abs() < 1e-3,
        "camera yaw must stay 0: {}",
        fresh_orb[0]
    );
}

#[test]
fn fixed_camera_preserves_world_movement_and_no_auto_turn() {
    let scene = make_3d_control_scene(CameraKind::Fixed);
    let mut world = World::from_scene(scene, None, 5);
    world.step_n(10);

    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(15),
    });
    world.step_n(15);
    assert!(world.entities["player"].transform.position[0] > 1.0);
    assert!(
        yaw_from_quat(world.entities["player"].transform.rotation).abs() < 1e-4,
        "Fixed camera should not auto-rotate Character3d"
    );
    assert!(world.camera_orbit_angles("main_camera").is_none());

    // Explicit MovementSpace::World overrides CameraRelative even under ThirdPerson.
    let mut scene2 = make_3d_control_scene(CameraKind::ThirdPerson);
    if let Some(p) = scene2.entity_mut("player")
        && let Some(Component::Controller(c)) = p.components.0.get_mut("controller")
    {
        c.movement_space = Some(MovementSpace::World);
        c.face_movement = Some(false);
    }
    let mut w2 = World::from_scene(scene2, None, 6);
    w2.apply_player_look_delta(0, 450.0, 0.0);
    w2.step_tick();
    w2.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(15),
    });
    w2.step_n(15);
    // World forward is -Z regardless of -90 deg camera yaw.
    assert!(w2.entities["player"].transform.position[2] < -1.0);
    assert!(yaw_from_quat(w2.entities["player"].transform.rotation).abs() < 1e-4);
}

struct MockRotateScriptEngine {
    rot: [f32; 4],
}

impl ScriptEngine for MockRotateScriptEngine {
    fn init_world(&mut self, _world: &mut World) -> Result<(), String> {
        Ok(())
    }

    fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
        let _ = world.set_entity_rotation("player", self.rot);
    }

    fn on_entity_despawned(&mut self, _world: &mut World, _entity_id: &str) {}

    fn reload_module(
        &mut self,
        _world: &mut World,
        module_path: &str,
        _new_source: Option<&str>,
    ) -> ScriptReloadResult {
        ScriptReloadResult {
            ok: true,
            module: module_path.to_string(),
            reloaded_entities: vec![],
            preserved_state_count: 0,
            errors: vec![],
        }
    }

    fn on_world_restored(&mut self, _world: &mut World) -> Result<(), String> {
        Ok(())
    }

    fn stats(&self) -> ScriptStats {
        ScriptStats::default()
    }
}

#[test]
fn set_entity_rotation_persists_across_step_tick_and_script_step() {
    let q_90 = [
        0.0_f32,
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    let q_180 = [0.0_f32, 1.0, 0.0, 0.0];

    let mut world = World::from_scene(make_3d_control_scene(CameraKind::ThirdPerson), None, 77);
    world.set_entity_rotation("player", q_90).unwrap();
    world.step_n(10);
    assert!(
        angle_diff(
            yaw_from_quat(world.entities["player"].transform.rotation),
            std::f32::consts::FRAC_PI_2
        )
        .abs()
            < 1e-3
    );

    // Setting rotation on camera clears camera_orbit override cleanly.
    world.apply_player_look_delta(0, 120.0, 0.0);
    world.step_tick();
    assert!(world.camera_orbit_angles("main_camera").is_some());
    world.set_entity_rotation("main_camera", q_90).unwrap();
    assert!(world.camera_orbit_angles("main_camera").is_none());

    // Script-driven set_entity_rotation wins over face_movement across subsequent ticks.
    world
        .attach_script_engine(Box::new(MockRotateScriptEngine { rot: q_180 }))
        .unwrap();
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(15),
    });
    world.step_n(15);
    assert!(
        angle_diff(
            yaw_from_quat(world.entities["player"].transform.rotation),
            std::f32::consts::PI
        )
        .abs()
            < 1e-3
    );
}

#[test]
fn z08_walkable_narrow_bridges_and_platform_top_surfaces() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Z08 Sim Nav").scene;
    scene.meta.bounds = Some(Bounds3 {
        min: [-12.0, -4.0, -12.0],
        max: [12.0, 10.0, 12.0],
    });
    scene
        .entities
        .retain(|e| e.id != "crate_01" && e.id != "goal_finish");

    // Add a 1.0m tall walkable box platform from z=-2 to z=+2 (top y = 1.0).
    scene.entities.push(
        EntityDoc::new("platform", "Platform")
            .with_position([0.0, 0.5, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([4.0, 1.0, 4.0]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    // Add a 0.40m narrow bridge connecting platform (z=-2) to another platform (z=-6) at top y = 1.0.
    scene.entities.push(
        EntityDoc::new("narrow_bridge", "Narrow Bridge")
            .with_position([0.0, 0.9, -4.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([0.40, 0.20, 4.0]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    scene.entities.push(
        EntityDoc::new("far_platform", "Far Platform")
            .with_position([0.0, 0.5, -8.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([4.0, 1.0, 4.0]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    scene.entities.push(
        EntityDoc::new("npc", "NPC")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 3.0,
                radius: 0.3,
                target: None,
                waypoints: vec![[0.0, 1.0, 0.0], [0.0, 1.0, -8.0]],
                aggro_range: None,
                stop_distance: 0.3,
                loop_patrol: false,
            })),
    );

    let mut world = World::from_scene(scene, None, 1);
    let path = world.find_nav_path([0.0, 1.0, 0.0], [0.0, 1.0, -8.0], 0.3);
    assert!(
        path.found,
        "expected path across platform top + 0.40m narrow bridge, got {path:?}"
    );
    assert!(
        path.waypoints.iter().all(|w| (w[1] - 1.0).abs() < 0.25),
        "expected elevated y=1.0 waypoints, got {:?}",
        path.waypoints
    );
}

#[test]
fn world_snapshot_roundtrips_camera_orbit_and_omits_when_empty() {
    let mut world = World::from_scene(make_3d_control_scene(CameraKind::ThirdPerson), None, 11);
    let empty_snap = world.snapshot().unwrap();
    let empty_json = serde_json::to_value(&empty_snap).unwrap();
    assert!(empty_json.get("cameraOrbit").is_none());

    world.apply_player_look_delta(0, 180.0, -60.0);
    world.step_tick();
    let expected = world.camera_orbit_angles("main_camera").unwrap();
    let snap = world.snapshot().unwrap();
    let snap_json = serde_json::to_string(&snap).unwrap();
    let snap_rt: zulvox_sim::WorldSnapshot = serde_json::from_str(&snap_json).unwrap();

    let mut restored = World::from_scene(make_3d_control_scene(CameraKind::ThirdPerson), None, 99);
    restored.restore(&snap_rt).unwrap();
    assert_eq!(restored.camera_orbit_angles("main_camera"), Some(expected));
}

#[test]
fn world_snapshot_roundtrips_script_rotated_entities_and_omits_when_empty() {
    let q_180 = [0.0_f32, 1.0, 0.0, 0.0];
    let mut world = World::from_scene(make_3d_control_scene(CameraKind::ThirdPerson), None, 31);
    let empty_snap = world.snapshot().unwrap();
    let empty_json = serde_json::to_value(&empty_snap).unwrap();
    assert!(empty_json.get("scriptRotatedEntities").is_none());

    // Step 1 tick with MockRotateScriptEngine so script_rotated_entities contains "player" at end of tick.
    world
        .attach_script_engine(Box::new(MockRotateScriptEngine { rot: q_180 }))
        .unwrap();
    world.step_tick();
    let snap = world.snapshot().unwrap();
    assert!(snap.script_rotated_entities.contains("player"));
    let snap_json = serde_json::to_string(&snap).unwrap();
    let snap_rt: zulvox_sim::WorldSnapshot = serde_json::from_str(&snap_json).unwrap();
    assert!(snap_rt.script_rotated_entities.contains("player"));

    // Restore on a fresh world without script engine, and verify tick N+1 preserves script_rotated_entities
    // (skipping face_movement on the restored tick before script step clears it).
    let mut restored = World::from_scene(make_3d_control_scene(CameraKind::ThirdPerson), None, 99);
    restored.restore(&snap_rt).unwrap();
    restored.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(1),
    });
    restored.step_tick();
    assert!(
        angle_diff(
            yaw_from_quat(restored.entities["player"].transform.rotation),
            std::f32::consts::PI
        )
        .abs()
            < 1e-3,
        "restored tick must honor script_rotated_entities from snapshot"
    );
}
