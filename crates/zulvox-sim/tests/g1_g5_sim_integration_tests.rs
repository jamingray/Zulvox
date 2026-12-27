//! Sim-level integration tests for `G1` (clearance-class nav caching & automatic replanning
//! on `nav_revision` advances) and `G5` (translated, Y-rotated, scaled, parented, and subscene
//! terrain parity across `World::sample_terrain_height`, physics raycast, and nav height).

use std::collections::BTreeMap;

use zulvox_contract::{
    Bounds3, ColliderComponent, ColliderShape, Component, EntityDoc, NavAgentComponent,
    NavAgentMode, NavObstacleComponent, NavObstacleShape, RigidBodyComponent, RigidBodyKind,
    SceneDocument, SceneKind, SceneMeta, SceneSpace, TerrainComponent, TerrainOp,
};
use zulvox_sim::World;
use zulvox_sim::nav_cache::quantize_clearance_mm;

fn base_3d_scene(name: &str, bounds: Bounds3) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(bounds),
            gravity: None,
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: Vec::new(),
        ui: None,
    }
}

fn static_box(id: &str, pos: [f32; 3], size: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, id)
        .with_position(pos)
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
            size: Some(size),
            radius: None,
            height: None,
            center: [0.0; 3],
            is_trigger: false,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
}

fn y_quat(angle_deg: f32) -> [f32; 4] {
    let half = angle_deg.to_radians() * 0.5;
    [0.0, half.sin(), 0.0, half.cos()]
}

fn sample_terrain_component() -> TerrainComponent {
    TerrainComponent {
        width: 17,
        depth: 17,
        size: [16.0, 16.0],
        height_scale: 1.5,
        seed: 77,
        low_color: None,
        mid_color: None,
        high_color: None,
        splat_layers: Vec::new(),
        splat_ops: Vec::new(),
        triplanar_enabled: false,
        triplanar_slope_threshold_deg: 35.0,
        ops: vec![
            TerrainOp::Fbm {
                octaves: 3,
                frequency: 0.12,
                amplitude: 1.6,
                lacunarity: 2.0,
                gain: 0.5,
            },
            TerrainOp::RaiseLower {
                x: 2.0,
                z: -1.5,
                radius: 4.0,
                delta: 1.2,
                falloff: 1.5,
            },
        ],
    }
}

#[test]
fn g1_clearance_class_caching_by_radius_and_order_independence() {
    // Wall along x=0 with a 1.3m gap (z in [-0.65, +0.65]) between wall_north and wall_south.
    // - Small agent (r=0.25m, 250mm) fits through the 1.3m gap cleanly.
    // - Large agent (r=0.80m, 800mm) is blocked by the 1.3m gap and must fail direct path or route around.
    let bounds = Bounds3 {
        min: [-8.0, -1.0, -8.0],
        max: [8.0, 4.0, 8.0],
    };
    let mut scene = base_3d_scene("G1Clearance", bounds);
    // Floor deck covering [-8, 8] x [-8, 8]
    scene
        .entities
        .push(static_box("floor", [0.0, -0.5, 0.0], [16.0, 1.0, 16.0]));
    // North wall: z from +0.65 to +8.0 -> center z = 4.325, size_z = 7.35
    scene
        .entities
        .push(static_box("wall_n", [0.0, 1.0, 4.325], [1.0, 2.0, 7.35]));
    // South wall: z from -8.0 to -0.65 -> center z = -4.325, size_z = 7.35
    scene
        .entities
        .push(static_box("wall_s", [0.0, 1.0, -4.325], [1.0, 2.0, 7.35]));
    scene.entities.push(
        EntityDoc::new("small_agent", "SmallAgent")
            .with_position([-4.0, 0.0, 0.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 4.0,
                radius: 0.25,
                target: None,
                waypoints: vec![[4.0, 0.0, 0.0]],
                aggro_range: None,
                stop_distance: 0.3,
                loop_patrol: false,
            })),
    );
    scene.entities.push(
        EntityDoc::new("large_agent", "LargeAgent")
            .with_position([-4.0, 0.0, 0.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 4.0,
                radius: 0.80,
                target: None,
                waypoints: vec![[4.0, 0.0, 0.0]],
                aggro_range: None,
                stop_distance: 0.3,
                loop_patrol: false,
            })),
    );

    let mut w_small_first = World::from_scene(scene.clone(), None, 1);
    let mut w_large_first = World::from_scene(scene, None, 1);

    // Query in opposite orders on two worlds.
    let p_small_a = w_small_first.find_nav_path([-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], 0.25);
    let p_large_a = w_small_first.find_nav_path([-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], 0.80);

    let p_large_b = w_large_first.find_nav_path([-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], 0.80);
    let p_small_b = w_large_first.find_nav_path([-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], 0.25);

    assert!(p_small_a.found, "0.25m agent should fit through 1.3m gap");
    assert!(!p_large_a.found, "0.80m agent must be blocked by 1.3m gap");
    assert_eq!(p_small_a, p_small_b);
    assert_eq!(p_large_a, p_large_b);

    // Both clearance classes remain cached simultaneously under quantized clearance_mm keys.
    assert!(
        w_small_first
            .nav_cache
            .nav_grids
            .contains_key(&quantize_clearance_mm(0.25))
    );
    assert!(
        w_small_first
            .nav_cache
            .nav_grids
            .contains_key(&quantize_clearance_mm(0.80))
    );
    assert_eq!(w_small_first.nav_cache.nav_grids.len(), 2);

    // Step simulation: small_agent advances across x=0 toward +4.0 while large_agent stays blocked.
    w_small_first.step_n(90);
    assert!(
        w_small_first.entities["small_agent"].transform.position[0] > -1.5,
        "small_agent should move through the gap, got {:?}",
        w_small_first.entities["small_agent"].transform.position
    );
    assert!(
        w_small_first.entities["large_agent"].transform.position[0] < -3.5,
        "large_agent should stay on the left side, got {:?}",
        w_small_first.entities["large_agent"].transform.position
    );
}

#[test]
fn g1_automatic_replanning_on_carving_subscene_unload_and_snapshot_parity() {
    let bounds = Bounds3 {
        min: [-10.0, -1.0, -10.0],
        max: [10.0, 4.0, 10.0],
    };
    let mut main_scene = base_3d_scene("G1Replan", bounds);
    main_scene
        .entities
        .push(static_box("floor", [0.0, -0.5, 0.0], [20.0, 1.0, 20.0]));
    main_scene.entities.push(
        EntityDoc::new("guard", "Guard")
            .with_position([-5.0, 0.0, 0.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 4.0,
                radius: 0.35,
                target: None,
                waypoints: vec![[5.0, 0.0, 0.0]],
                aggro_range: None,
                stop_distance: 0.3,
                loop_patrol: false,
            })),
    );
    // Dynamic carving obstacle initially parked off the path at z=6.0.
    main_scene.entities.push(
        EntityDoc::new("gate", "Gate")
            .with_position([0.0, 0.5, 6.0])
            .with_component(Component::NavObstacle(NavObstacleComponent {
                shape: NavObstacleShape::Box,
                extents: [0.5, 1.5, 2.0],
                radius: 0.5,
                height: 2.0,
                carve: true,
                enabled: true,
            })),
    );

    // Subscene holding a wide barrier across x=0, z in [-5, 5].
    let mut gate_sub = base_3d_scene("BarrierSub", bounds);
    gate_sub
        .entities
        .push(static_box("barrier", [0.0, 1.0, 0.0], [1.0, 2.0, 8.0]));

    let mut world = World::from_scene(main_scene.clone(), None, 19);
    world.register_scene("scenes/barrier.scene.json", gate_sub);

    // Step 1 tick: agent plans straight path along z=0 at rev_initial.
    world.step_tick();
    let rev0 = world.nav_revision();
    assert_eq!(
        world.nav_cache.planned_nav_revisions.get("guard").copied(),
        Some(rev0)
    );
    let straight_path = world.nav_agent_state("guard").unwrap().cached_path.clone();
    assert!(!straight_path.is_empty());

    // Move the carving obstacle onto z=0 -> bumps nav_revision and causes immediate replan around it!
    world.set_entity_position("gate", [0.0, 0.5, 0.0]).unwrap();
    let rev1 = world.nav_revision();
    assert!(rev1 > rev0, "carving move must bump nav_revision");
    world.step_tick();
    assert_eq!(
        world.nav_cache.planned_nav_revisions.get("guard").copied(),
        Some(rev1)
    );
    let detour_path = world.nav_agent_state("guard").unwrap().cached_path.clone();
    assert!(
        detour_path.iter().any(|p| p[2].abs() > 1.5),
        "agent must replan detour around moved carving obstacle, got {detour_path:?}"
    );

    // Snapshot & restore parity mid-run: reset guard back to x=-5, disable gate, load subscene barrier.
    world.set_nav_obstacle_enabled("gate", false);
    let rev2 = world.nav_revision();
    assert!(rev2 > rev1);
    assert_eq!(
        world
            .load_sub_scene("scenes/barrier.scene.json", "blk")
            .unwrap(),
        1
    );
    let rev3 = world.nav_revision();
    assert!(rev3 > rev2, "load_sub_scene must bump nav_revision");

    world.step_tick();
    assert_eq!(
        world.nav_cache.planned_nav_revisions.get("guard").copied(),
        Some(rev3)
    );
    let subscene_detour = world.nav_agent_state("guard").unwrap().cached_path.clone();
    assert!(
        subscene_detour.iter().any(|p| p[2].abs() > 3.5),
        "agent must detour around loaded subscene barrier, got {subscene_detour:?}"
    );

    // Take snapshot while subscene barrier is active, then compare world vs restored on unload_sub_scene!
    let snap = world.snapshot().unwrap();
    let mut restored = World::from_scene(main_scene, None, 19);
    restored.restore(&snap).unwrap();
    assert_eq!(restored.nav_revision(), world.nav_revision());
    assert_eq!(
        restored.nav_cache.planned_nav_revisions,
        world.nav_cache.planned_nav_revisions
    );
    assert_eq!(restored.digest_v2(), world.digest_v2());

    // Unloading the subscene bumps nav_revision and causes both worlds to replan the direct path identically!
    assert_eq!(world.unload_sub_scene("blk"), 1);
    assert_eq!(restored.unload_sub_scene("blk"), 1);
    assert!(world.nav_revision() > rev3);
    assert_eq!(world.nav_revision(), restored.nav_revision());

    world.step_n(5);
    restored.step_n(5);
    let direct_again = &world.nav_agent_state("guard").unwrap().cached_path;
    assert!(
        direct_again.iter().all(|p| p[2].abs() < 1.5),
        "after subscene unload agent should replan direct path, got {direct_again:?}"
    );
    assert_eq!(world.digest(), restored.digest());
    assert_eq!(world.digest_v2(), restored.digest_v2());
}

#[test]
fn g5_transformed_parented_and_subscene_terrain_parity() {
    let bounds = Bounds3 {
        min: [-20.0, -10.0, -20.0],
        max: [20.0, 20.0, 20.0],
    };
    let mut main_scene = base_3d_scene("G5TerrainParity", bounds);

    // Parent entity translated and Y-rotated by 25 degrees.
    let mut parent = EntityDoc::new("terrain_parent", "Parent").with_position([3.0, 1.2, -2.0]);
    parent.transform.rotation = y_quat(25.0);
    main_scene.entities.push(parent);

    // Child terrain also translated, Y-rotated by +15 deg (total +40 deg), and scaled.
    let mut terrain_ent = EntityDoc::new("hill_terrain", "Hill")
        .with_position([1.5, 0.4, 1.0])
        .with_component(Component::Terrain(sample_terrain_component()));
    terrain_ent.parent = Some("terrain_parent".to_string());
    terrain_ent.transform.rotation = y_quat(15.0);
    terrain_ent.transform.scale = [1.2, 1.5, 0.9];
    main_scene.entities.push(terrain_ent);

    let mut world = World::from_scene(main_scene, None, 3);
    let mut nav_grid = world.ensure_nav_grid(0.45).clone();

    // Check parity across sample points inside the parented, translated, Y-rotated, scaled terrain:
    // World::sample_terrain_height == physics downward raycast == nav grid cell height.
    let mut checked = 0usize;
    for row in 0..nav_grid.rows {
        for col in 0..nav_grid.cols {
            let cell_world = nav_grid.cell_to_world((col, row));
            let Some(sampled_h) = world.sample_terrain_height(cell_world[0], cell_world[2]) else {
                continue;
            };
            let hit = world
                .raycast(
                    [cell_world[0], 30.0, cell_world[2]],
                    [0.0, -1.0, 0.0],
                    60.0,
                    None,
                )
                .unwrap_or_else(|| {
                    panic!(
                        "physics raycast missed terrain at ({}, {})",
                        cell_world[0], cell_world[2]
                    )
                });
            assert_eq!(hit.entity_id, "hill_terrain");
            assert!(
                (hit.point[1] - sampled_h).abs() < 1e-3,
                "physics vs sample_terrain_height mismatch at ({}, {}): ray={} sample={}",
                cell_world[0],
                cell_world[2],
                hit.point[1],
                sampled_h
            );

            let idx = nav_grid.index(col, row);
            if nav_grid.walkable[idx] {
                let nav_h = nav_grid.heights[idx];
                assert!(
                    (nav_h - sampled_h).abs() < 1e-3,
                    "nav height vs sample_terrain_height mismatch at ({}, {}): nav={} sample={}",
                    cell_world[0],
                    cell_world[2],
                    nav_h,
                    sampled_h
                );
                checked += 1;
            }
        }
    }
    assert!(
        checked > 50,
        "expected >50 walkable terrain cells checked, got {checked}"
    );

    // Moving the parent entity updates PreparedTerrain, Rapier heightfield, and bumps nav_revision!
    let rev_before_move = world.nav_revision();
    world
        .set_entity_position("terrain_parent", [5.0, 2.5, -1.0])
        .unwrap();
    let rev_after_move = world.nav_revision();
    assert!(rev_after_move > rev_before_move);
    let moved_sample = world.sample_terrain_height(5.5, 0.0).unwrap();
    let moved_hit = world
        .raycast([5.5, 30.0, 0.0], [0.0, -1.0, 0.0], 60.0, None)
        .unwrap();
    assert!((moved_hit.point[1] - moved_sample).abs() < 1e-3);

    // Additively load a subscene with its own translated + Y-rotated terrain far to the +X/+Z side.
    let mut sub_scene = base_3d_scene("SubTerrain", bounds);
    let mut sub_terrain = EntityDoc::new("mesa", "Mesa")
        .with_position([12.0, 4.0, 12.0])
        .with_component(Component::Terrain(TerrainComponent {
            width: 9,
            depth: 9,
            size: [8.0, 8.0],
            height_scale: 1.0,
            seed: 5,
            low_color: None,
            mid_color: None,
            high_color: None,
            splat_layers: Vec::new(),
            splat_ops: Vec::new(),
            triplanar_enabled: false,
            triplanar_slope_threshold_deg: 35.0,
            ops: vec![TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 3.0,
                delta: 1.0,
                falloff: 1.0,
            }],
        }));
    sub_terrain.transform.rotation = y_quat(30.0);
    sub_scene.entities.push(sub_terrain);
    world.register_scene("scenes/mesa.scene.json", sub_scene);

    assert_eq!(
        world
            .load_sub_scene("scenes/mesa.scene.json", "ext")
            .unwrap(),
        1
    );
    assert!(world.nav_revision() > rev_after_move);
    assert!(world.prepared_terrain("ext::mesa").is_some());
    assert!(world.terrain_grids.contains_key("ext::mesa"));

    let sub_h = world.sample_terrain_height(12.25, 12.25).unwrap();
    let sub_hit = world
        .raycast([12.25, 30.0, 12.25], [0.0, -1.0, 0.0], 60.0, None)
        .unwrap();
    assert_eq!(sub_hit.entity_id, "ext::mesa");
    assert!((sub_hit.point[1] - sub_h).abs() < 1e-3);

    nav_grid = world.ensure_nav_grid(0.45).clone();
    let cell = nav_grid.world_to_cell([12.25, 0.0, 12.25]).unwrap();
    let cell_w = nav_grid.cell_to_world(cell);
    let cell_h = world.sample_terrain_height(cell_w[0], cell_w[2]).unwrap();
    let idx = nav_grid.index(cell.0, cell.1);
    assert!(nav_grid.walkable[idx]);
    assert!(
        (nav_grid.heights[idx] - cell_h).abs() < 1e-3,
        "subscene terrain nav height {} != sample {}",
        nav_grid.heights[idx],
        cell_h
    );

    // Unload cleans up subscene terrain physics & PreparedTerrain and bumps nav_revision.
    let rev_before_unload = world.nav_revision();
    assert_eq!(world.unload_sub_scene("ext"), 1);
    assert!(world.nav_revision() > rev_before_unload);
    assert!(world.prepared_terrain("ext::mesa").is_none());
    assert!(world.sample_terrain_height(12.25, 12.25).is_none());
}
