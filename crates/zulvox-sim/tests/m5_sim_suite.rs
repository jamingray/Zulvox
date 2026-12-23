use std::path::PathBuf;

use zulvox_contract::{
    AnimatorComponent, Bounds3, ColliderComponent, ColliderShape, Component, ControllerComponent,
    ControllerKind, EntityDoc, LightComponent, LightKind, NavAgentComponent, NavAgentMode,
    ProjectTemplate, RigidBodyComponent, RigidBodyKind, SceneDocument, SpawnComponent,
    TerrainComponent, TerrainOp, VfxEmitterComponent, generate_template, parse_manifest_json,
    parse_scene_json,
};
use zulvox_sim::{InputCommand, World, compute_digest};

fn bench_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join(name)
}

fn load_bench(name: &str) -> (SceneDocument, zulvox_contract::ProjectManifest) {
    let dir = bench_dir(name);
    let mraw = std::fs::read_to_string(dir.join("zulvox.project.json")).expect("read manifest");
    let sraw =
        std::fs::read_to_string(dir.join("scenes").join("main.scene.json")).expect("read scene");
    (
        parse_scene_json(&sraw).expect("parse scene"),
        parse_manifest_json(&mraw).expect("parse manifest"),
    )
}

fn terrain_test_scene(offset: [f32; 3]) -> SceneDocument {
    let mut s = generate_template(ProjectTemplate::ThreeDStarter, "Terrain Sim").scene;
    s.meta.bounds = Some(Bounds3 {
        min: [-30.0, -10.0, -30.0],
        max: [30.0, 20.0, 30.0],
    });
    // Replace flat floor with sculpted terrain containing a gentle central hill.
    s.entities.retain(|e| e.id != "floor" && e.id != "ground");
    s.entities.push(
        EntityDoc::new("terrain", "Terrain")
            .with_position(offset)
            .with_component(Component::Terrain(TerrainComponent {
                width: 25,
                depth: 25,
                size: [24.0, 24.0],
                height_scale: 1.0,
                seed: 19,
                ops: vec![TerrainOp::RaiseLower {
                    x: 0.0,
                    z: 0.0,
                    radius: 7.0,
                    delta: 2.0,
                    falloff: 1.0,
                }],
                low_color: None,
                mid_color: None,
                high_color: None,
                splat_layers: vec![],
                triplanar_enabled: false,
                triplanar_slope_threshold_deg: 32.0,
                splat_ops: vec![],
            })),
    );
    if let Some(p) = s.entity_mut("player") {
        p.transform.position = [offset[0], offset[1] + 3.2, offset[2]];
        p.components
            .insert(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character3d,
                speed: 5.0,
                jump: 7.5,
                gravity: Some(18.0),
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
            }));
    }
    s
}

#[test]
fn terrain_height_sampling_and_walking_respect_offset() {
    let offset = [2.0, 1.5, -1.0];
    let scene = terrain_test_scene(offset);
    let mut world = World::from_scene(scene, None, 42);

    let peak_h = world
        .sample_terrain_height(offset[0], offset[2])
        .expect("terrain height at peak");
    let edge_h = world
        .sample_terrain_height(offset[0] + 10.0, offset[2] + 10.0)
        .expect("terrain height at edge");
    assert!(
        peak_h > edge_h + 1.5,
        "expected hill peak ({peak_h}) > edge ({edge_h}) + 1.5"
    );
    assert!((edge_h - offset[1]).abs() < 0.05);
    assert!(world.sample_terrain_height(99.0, 99.0).is_none());

    // Settle player onto peak and walk off slope.
    world.step_n(45);
    let settled = &world.entities["player"];
    assert!(settled.grounded, "player should settle on terrain");
    let y_on_peak = settled.transform.position[1];

    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(90),
    });
    world.step_n(90);
    let moved = &world.entities["player"];
    assert!(moved.transform.position[0] > offset[0] + 4.0);
    assert!(
        moved.transform.position[1] < y_on_peak - 0.8,
        "expected player to descend hill from {y_on_peak} to {}",
        moved.transform.position[1]
    );
}

#[test]
fn nav_agent_patrol_and_chase_and_lazy_nav_path() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Nav Sim").scene;
    scene.meta.bounds = Some(Bounds3 {
        min: [-20.0, -5.0, -20.0],
        max: [20.0, 10.0, 20.0],
    });
    // Add wall obstacle between patrol/chase agents and player.
    scene.entities.push(
        EntityDoc::new("wall", "Wall")
            .with_position([0.0, 1.5, -2.0])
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
                size: Some([6.0, 3.0, 0.8]),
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
    // Patrol NPC with Animator
    scene.entities.push(
        EntityDoc::new("patroller", "Patroller")
            .with_position([-6.0, 0.0, 2.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 4.0,
                radius: 0.4,
                target: None,
                waypoints: vec![[-6.0, 0.0, 2.0], [-2.0, 0.0, 2.0]],
                aggro_range: None,
                stop_distance: 0.4,
                loop_patrol: true,
            }))
            .with_component(Component::Animator(AnimatorComponent {
                clip: "idle".to_string(),
                playing: true,
                looped: true,
                speed: 1.0,
                blend_s: 0.1,
                auto_locomotion: true,
                run_speed_threshold: None,
                graph: None,
                ik_chains: Vec::new(),
            })),
    );
    // Chase NPC targeting player
    scene.entities.push(
        EntityDoc::new("chaser", "Chaser")
            .with_position([0.0, 0.0, -5.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Chase,
                speed: 4.0,
                radius: 0.4,
                target: Some("player".to_string()),
                waypoints: vec![],
                aggro_range: Some(15.0),
                stop_distance: 0.5,
                loop_patrol: false,
            })),
    );
    if let Some(p) = scene.entity_mut("player") {
        p.transform.position = [0.0, 1.0, 1.5];
    }

    let mut world = World::from_scene(scene, None, 7);
    assert!(
        world.nav_grid.is_some(),
        "nav_grid should build when NavAgent exists"
    );

    let start_chase_dist = {
        let a = world.entities["chaser"].transform.position;
        let p = world.entities["player"].transform.position;
        (a[0] - p[0]).hypot(a[2] - p[2])
    };

    world.step_n(90);

    // Patroller should have moved, rotated yaw, and switched animator to "walk".
    let pat = &world.entities["patroller"];
    assert!((pat.transform.position[0] - (-6.0)).abs() > 0.5);
    assert_eq!(pat.anim_clip.as_deref(), Some("walk"));
    let qlen = (pat.transform.rotation[0].powi(2)
        + pat.transform.rotation[1].powi(2)
        + pat.transform.rotation[2].powi(2)
        + pat.transform.rotation[3].powi(2))
    .sqrt();
    assert!((qlen - 1.0).abs() < 1e-3);

    // Chaser should have navigated around the wall and closed distance to player.
    let ch = &world.entities["chaser"];
    let pl = &world.entities["player"];
    let end_chase_dist = (ch.transform.position[0] - pl.transform.position[0])
        .hypot(ch.transform.position[2] - pl.transform.position[2]);
    assert!(
        end_chase_dist < start_chase_dist - 1.0,
        "expected chaser to close distance from {start_chase_dist} to {end_chase_dist}"
    );

    // Lazy find_nav_path works on a scene with NO NavAgent entities.
    let plain = generate_template(ProjectTemplate::ThreeDStarter, "Plain").scene;
    let mut plain_world = World::from_scene(plain, None, 1);
    assert!(plain_world.nav_grid.is_none());
    let path = plain_world.find_nav_path([-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], 0.4);
    assert!(path.found);
    assert!(!path.waypoints.is_empty());
    assert!(plain_world.nav_grid.is_some());
}

#[test]
fn animator_auto_locomotion_idle_walk_jump() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Anim Sim").scene;
    if let Some(p) = scene.entity_mut("player") {
        p.components.insert(Component::Animator(AnimatorComponent {
            clip: "idle".to_string(),
            playing: true,
            looped: true,
            speed: 1.0,
            blend_s: 0.15,
            auto_locomotion: true,
            run_speed_threshold: None,
            graph: None,
            ik_chains: Vec::new(),
        }));
        p.components
            .insert(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character3d,
                speed: 6.0,
                jump: 8.0,
                gravity: Some(18.0),
                max_fall_speed: None,
                accel: None,
                decel: None,
                step_height: Some(0.3),
                slope_limit_deg: Some(45.0),
                player_index: None,
                turn_speed_deg: None,
                face_movement: None,
                movement_space: None,
                carry_on_moving_platforms: true,
                coyote_time_s: 0.0,
                jump_buffer_s: 0.0,
            }));
    }

    let mut world = World::from_scene(scene, None, 9);
    // Settle into idle.
    world.step_n(20);
    let (clip_idle, time_idle, playing) = world.anim_info("player").expect("anim_info");
    assert_eq!(clip_idle, "idle");
    assert!(playing);
    assert!(time_idle > 0.1);

    // Walk forward at half speed.
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.5, 0.0]),
        frames: Some(20),
    });
    world.step_n(10);
    let (clip_walk, time_walk, _) = world.anim_info("player").expect("anim_info");
    assert_eq!(clip_walk, "walk");
    assert!(time_walk > 0.0);

    // Run forward at full speed (> 65% of controller speed).
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(20),
    });
    world.step_n(10);
    let (clip_run, time_run, _) = world.anim_info("player").expect("anim_info");
    assert_eq!(clip_run, "run");
    assert!(time_run > 0.0);

    // Jump into air.
    world.apply_input(InputCommand {
        action: "jump".to_string(),
        pressed: Some(true),
        axis: None,
        frames: Some(2),
    });
    world.step_n(3);
    let (clip_jump, _, _) = world.anim_info("player").expect("anim_info");
    assert_eq!(clip_jump, "jump");
}

#[test]
fn vfx_step_burst_event_and_snapshot_restore() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "VFX Sim").scene;
    scene.entities.push(
        EntityDoc::new("campfire", "Campfire")
            .with_position([1.0, 0.5, -1.0])
            .with_component(Component::Vfx(VfxEmitterComponent {
                preset: Some("fire".to_string()),
                rate: 30.0,
                burst: 8,
                lifetime_s: [0.4, 0.9],
                speed: [0.8, 2.0],
                size: [0.25, 0.05],
                gravity: 1.8,
                spread_deg: 25.0,
                color_start: "#fef08a".to_string(),
                color_end: "#dc262600".to_string(),
                max_particles: 128,
                looped: true,
                playing: true,
                seed: 123,
            })),
    );

    let mut world = World::from_scene(scene.clone(), None, 55);
    assert_eq!(world.vfx_summary().emitter_count, 1);
    assert_eq!(world.vfx_summary().total_particles, 8);

    world.step_n(20);
    let after_20 = world.vfx_summary();
    assert!(after_20.total_particles > 8);

    // Trigger burst via event system.
    world.emit_event(
        "vfx-burst",
        None,
        None,
        serde_json::json!({
            "position": [0.0, 1.0, 0.0],
            "preset": "sparks",
            "count": 20,
            "seed": 777
        }),
    );
    assert_eq!(world.vfx_summary().emitter_count, 2);
    assert_eq!(
        world.vfx_summary().total_particles,
        after_20.total_particles + 20
    );

    let snap = world.snapshot().expect("snapshot with vfx");
    assert!(snap.vfx.is_some());
    let snap_json = serde_json::to_string(&snap).expect("serialize snapshot");
    let snap_rt: zulvox_sim::WorldSnapshot =
        serde_json::from_str(&snap_json).expect("deserialize snapshot");

    world.step_n(30);
    let expected_digest = world.digest();

    let mut restored = World::from_scene(scene, None, 999);
    restored.restore(&snap_rt).expect("restore snapshot");
    restored.step_n(30);
    assert_eq!(restored.digest(), expected_digest);
}

#[test]
fn m2_m3_m4_benchmarks_preserve_exact_legacy_digest() {
    for name in ["key-door-3d", "key-door-2d", "tilemap-2d"] {
        let (scene, manifest) = load_bench(name);
        let mut w1 = World::from_scene(scene.clone(), Some(&manifest), 42);
        let mut w2 = World::from_scene(scene, Some(&manifest), 42);

        assert!(w1.vfx.emitters().is_empty(), "{name} should have no vfx");
        assert!(w1.nav_grid.is_none(), "{name} should have no nav_grid");
        assert!(
            w1.entities.values().all(|e| e.anim_clip.is_none()),
            "{name} should have no anim_clip"
        );

        w1.step_n(60);
        w2.step_n(60);

        let d1 = w1.digest();
        let legacy = compute_digest(w1.seed, w1.clock.tick, &w1.entities, &w1.goals_reached);
        assert_eq!(
            d1, legacy,
            "{name} digest must match pure legacy compute_digest"
        );
        assert_eq!(d1, w2.digest(), "{name} digest must be deterministic");

        // Snapshot should omit vfx and navAgentStates when empty.
        let snap = w1.snapshot().expect("snapshot");
        assert!(snap.vfx.is_none());
        let snap_val = serde_json::to_value(&snap).expect("snap to json");
        assert!(snap_val.get("vfx").is_none());
        assert!(snap_val.get("navAgentStates").is_none());
    }
    // Suppress unused imports in case helper stays minimal.
    let _ = (
        LightComponent {
            kind: LightKind::Directional,
            color: "#ffffff".to_string(),
            intensity: 1.0,
            range: None,
            angle_deg: None,
            cast_shadow: false,
        },
        SpawnComponent {
            for_kind: "player".to_string(),
            player_index: None,
        },
    );
}
