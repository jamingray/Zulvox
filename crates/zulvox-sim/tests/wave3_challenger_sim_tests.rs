use std::collections::BTreeMap;

use zulvox_contract::{
    Bounds3, ColliderComponent, ColliderShape, CombatBoxShape, Component, DestructibleComponent,
    EntityDoc, HitboxComponent, HurtboxComponent, InventoryComponent, ItemDatabaseDocument,
    NavAgentComponent, NavAgentMode, NavObstacleComponent, NavObstacleShape, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace, StatsComponent, StatusEffectOp,
    StatusEffectSpec, TerrainComponent, TerrainOp, parse_items_json,
};
use zulvox_sim::World;

fn base_3d_scene(name: &str, tick_rate: u32, bounds: Bounds3) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(tick_rate),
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

fn challenger_item_db() -> ItemDatabaseDocument {
    parse_items_json(
        r##"{
            "schemaVersion": 1,
            "id": "challenger_db",
            "name": "Challenger Items",
            "items": [
                {
                    "id": "rune_blade",
                    "nameKey": "@item.rune_blade",
                    "stackable": true,
                    "maxStack": 3,
                    "equipSlot": "hand_r",
                    "meshAsset": "builtin:box",
                    "statModifiers": { "attack": 12.5 }
                },
                {
                    "id": "buckler",
                    "nameKey": "@item.buckler",
                    "stackable": false,
                    "maxStack": 1,
                    "equipSlot": "hand_l",
                    "meshAsset": "builtin:sphere",
                    "statModifiers": { "defense": 6.0 }
                }
            ]
        }"##,
    )
    .expect("parse item db")
}

#[test]
fn g1_challenger_mid_path_carving_replan_and_clearance_inversion() {
    let bounds = Bounds3 {
        min: [-10.0, -1.0, -10.0],
        max: [10.0, 4.0, 10.0],
    };
    let mut scene = base_3d_scene("G1ChallengerMidPath", 60, bounds);
    scene
        .entities
        .push(static_box("floor", [0.0, -0.5, 0.0], [20.0, 1.0, 20.0]));
    // Corridor wall with 1.1m gap at x = -2.0, z in [-0.55, 0.55].
    scene
        .entities
        .push(static_box("wall_n", [-2.0, 1.0, 5.275], [0.6, 2.0, 9.45]));
    scene
        .entities
        .push(static_box("wall_s", [-2.0, 1.0, -5.275], [0.6, 2.0, 9.45]));

    scene.entities.push(
        EntityDoc::new("small_runner", "SmallRunner")
            .with_position([-6.0, 0.0, 0.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 4.0,
                radius: 0.20,
                target: None,
                waypoints: vec![[6.0, 0.0, 0.0]],
                aggro_range: None,
                stop_distance: 0.3,
                loop_patrol: false,
            })),
    );
    scene.entities.push(
        EntityDoc::new("wide_tank", "WideTank")
            .with_position([-6.0, 0.0, 0.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 4.0,
                radius: 0.85,
                target: None,
                waypoints: vec![[6.0, 0.0, 0.0]],
                aggro_range: None,
                stop_distance: 0.3,
                loop_patrol: false,
            })),
    );
    // Dynamic carving obstacle initially parked away at [2.0, 0.5, 7.0].
    scene.entities.push(
        EntityDoc::new("carver", "Carver")
            .with_position([2.0, 0.5, 7.0])
            .with_component(Component::NavObstacle(NavObstacleComponent {
                shape: NavObstacleShape::Box,
                extents: [0.6, 1.5, 2.2],
                radius: 0.6,
                height: 2.0,
                carve: true,
                enabled: true,
            })),
    );

    let mut world = World::from_scene(scene, None, 31);
    // Pre-query large radius first to test clearance inversion resistance.
    assert!(
        !world
            .find_nav_path([-6.0, 0.0, 0.0], [6.0, 0.0, 0.0], 0.85)
            .found
    );
    assert!(
        world
            .find_nav_path([-6.0, 0.0, 0.0], [6.0, 0.0, 0.0], 0.20)
            .found
    );

    // Let small_runner advance through the gap past x=-1.0 toward x=6.0.
    world.step_n(90);
    let runner_x_mid = world.entities["small_runner"].transform.position[0];
    assert!(
        runner_x_mid > -1.0 && runner_x_mid < 1.5,
        "expected small_runner mid-path between -1.0 and 1.5, got x={runner_x_mid}"
    );
    assert!(
        world.entities["wide_tank"].transform.position[0] < -5.0,
        "wide_tank must remain blocked by 1.1m gap"
    );

    // Drop the carving obstacle directly ahead of small_runner at [2.5, 0.5, 0.0]!
    let rev_before = world.nav_revision();
    world
        .set_entity_position("carver", [2.5, 0.5, 0.0])
        .unwrap();
    let rev_after = world.nav_revision();
    assert!(rev_after > rev_before);

    world.step_tick();
    assert_eq!(
        world
            .nav_cache
            .planned_nav_revisions
            .get("small_runner")
            .copied(),
        Some(rev_after)
    );
    let replanned = world
        .nav_agent_state("small_runner")
        .unwrap()
        .cached_path
        .clone();
    assert!(
        replanned.iter().any(|p| p[2].abs() > 1.8),
        "mid-path carving obstacle must trigger detour around z=0, got {replanned:?}"
    );

    // Step until small_runner finishes reaching goal [6.0, 0.0, 0.0]
    world.step_n(200);
    let final_pos = world.entities["small_runner"].transform.position;
    let dist_to_goal = ((final_pos[0] - 6.0).powi(2) + final_pos[2].powi(2)).sqrt();
    assert!(
        dist_to_goal < 0.7,
        "small_runner should reach goal around carving obstacle, final_pos={final_pos:?}"
    );
}

#[test]
fn g2_challenger_equip_combat_subtick_dot_nonunit_destructible_and_rollback_parity() {
    let bounds = Bounds3 {
        min: [-20.0, -5.0, -20.0],
        max: [20.0, 20.0, 20.0],
    };
    let mut scene = base_3d_scene("G2Challenger", 10, bounds); // dt = 0.1s

    scene.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::Stats(StatsComponent {
                hp: 100.0,
                max_hp: 100.0,
                team: "player".to_string(),
                attributes: [("attack".to_string(), 5.0)].into_iter().collect(),
                ..Default::default()
            }))
            .with_component(Component::Inventory(InventoryComponent {
                database: "challenger_db".to_string(),
                capacity: 4,
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("target", "Target")
            .with_position([10.0, 0.0, 0.0])
            .with_component(Component::Stats(StatsComponent {
                hp: 100.0,
                max_hp: 100.0,
                team: "enemy".to_string(),
                ..Default::default()
            }))
            .with_component(Component::Hurtbox(HurtboxComponent {
                team: "enemy".to_string(),
                i_frames_s: 0.0,
                ..Default::default()
            })),
    );
    for aid in ["slasher_1", "slasher_2"] {
        scene.entities.push(
            EntityDoc::new(aid, aid)
                .with_position([10.0, 0.0, 0.0])
                .with_component(Component::Hitbox(HitboxComponent {
                    team: "player".to_string(),
                    damage: 14.0,
                    hit_id: Some("slash".to_string()),
                    active: true,
                    ..Default::default()
                })),
        );
    }

    // Authored non-unit destructible collider volume:
    // Positioned at x = 0.0, ColliderShape::Box size = [1.0, 1.0, 1.0], entity scale = [4.0, 2.0, 2.0]
    // -> world half-extents = [2.0, 1.0, 1.0].
    // Hitter at x = 2.4 with hitbox half-extent 0.5 reaches [1.9, 2.9], overlapping [ -2.0, +2.0 ]!
    // Unit scale [1,1,1] would have half-extent [0.5, 0.5, 0.5] and MISS!
    let mut non_unit_crate = EntityDoc::new("wide_crate", "WideCrate")
        .with_position([0.0, 0.0, -6.0])
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Box,
            size: Some([1.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0; 3],
            is_trigger: true,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Destructible(DestructibleComponent {
            hp: 10.0,
            max_hp: 10.0,
            shard_count: 0,
            ..Default::default()
        }));
    non_unit_crate.transform.scale = [4.0, 2.0, 2.0];
    scene.entities.push(non_unit_crate);

    scene.entities.push(
        EntityDoc::new("crate_hitter", "CrateHitter")
            .with_position([2.4, 0.0, -6.0])
            .with_component(Component::Hitbox(HitboxComponent {
                shape: CombatBoxShape::Box,
                extents: [0.5, 0.5, 0.5],
                damage: 15.0,
                active: true,
                ..Default::default()
            })),
    );

    let mut world = World::from_scene(scene.clone(), None, 77);
    world.register_item_database("challenger_db".to_string(), challenger_item_db());

    // 1. Unowned equip & wrong slot rejected.
    assert!(!world.inventory_equip("hero", "hand_r", "rune_blade"));
    assert!(!world.entities.contains_key("hero::equip_hand_r"));
    assert_eq!(world.inventory_add("hero", "buckler", 1), 1);
    assert!(!world.inventory_equip("hero", "hand_r", "buckler"));

    // 2. Equip owned item -> spawns socket & boosts stat.
    assert_eq!(world.inventory_add("hero", "rune_blade", 1), 1);
    assert!(world.inventory_equip("hero", "hand_r", "rune_blade"));
    assert!(world.entities.contains_key("hero::equip_hand_r"));
    assert!((world.combat_get_stat("hero", "attack").unwrap() - 17.5).abs() < 1e-5);

    // 3. Apply sub-tick DoT: 0.1 tick remaining -> 0.01s at dt=0.1s, value=100/s -> -1.0 HP.
    assert!(world.combat_apply_effect(
        "hero",
        &StatusEffectSpec {
            id: "tiny_dot".to_string(),
            stat: "hp".to_string(),
            op: StatusEffectOp::Dot,
            value: 100.0,
            duration_s: 0.01,
            tick_interval_s: None,
        },
    ));

    // Capture local rollback state AND portable JSON snapshot before stepping!
    let rb_state = world.capture_local_rollback_state();
    let json_snap = world.snapshot().unwrap();

    // Step 1 tick:
    // - sub-tick DoT deals 1.0 HP (100 -> 99) and expires
    // - both slashers with identical "slash" hitId hit target (100 -> 72)
    // - non-unit destructible collider breaks
    world.step_tick();
    assert!(
        (world.combat_get_stat("hero", "hp").unwrap() - 99.0).abs() < 1e-5,
        "0.1-tick DoT must pro-rate to -1.0 HP (got {})",
        world.combat_get_stat("hero", "hp").unwrap()
    );
    assert!(
        (world.combat_get_stat("target", "hp").unwrap() - 72.0).abs() < 1e-5,
        "two attackers with identical 'slash' hitId must both deal 14 damage -> 72 HP"
    );
    assert!(
        world.entities["wide_crate"]
            .destructible_state
            .as_ref()
            .unwrap()
            .broken,
        "non-unit scaled collider destructible should overlap crate_hitter"
    );

    // 4. Last-stack removal clears socket entity & stat bonus.
    assert_eq!(world.inventory_remove("hero", "rune_blade", 1), 1);
    assert!(!world.entities["hero::equip_hand_r"].alive);
    assert!((world.combat_get_stat("hero", "attack").unwrap() - 5.0).abs() < 1e-5);

    // 5. Rollback restore parity: restore local rollback state vs restore JSON snapshot,
    // replay the exact same operations, and verify identical V1 & V2 digests!
    let mut w_local = World::from_scene(scene.clone(), None, 77);
    w_local.register_item_database("challenger_db".to_string(), challenger_item_db());
    w_local.restore_local_rollback_state(&rb_state).unwrap();

    let mut w_json = World::from_scene(scene, None, 77);
    w_json.register_item_database("challenger_db".to_string(), challenger_item_db());
    w_json.restore(&json_snap).unwrap();

    assert_eq!(w_local.digest(), w_json.digest());
    assert_eq!(w_local.digest_v2(), w_json.digest_v2());

    w_local.step_tick();
    w_json.step_tick();
    assert_eq!(w_local.inventory_remove("hero", "rune_blade", 1), 1);
    assert_eq!(w_json.inventory_remove("hero", "rune_blade", 1), 1);
    w_local.step_tick();
    w_json.step_tick();

    assert_eq!(w_local.digest(), w_json.digest());
    assert_eq!(w_local.digest_v2(), w_json.digest_v2());
}

#[test]
fn g5_challenger_translated_y_rotated_parented_subscene_terrain_parity() {
    let bounds = Bounds3 {
        min: [-24.0, -10.0, -24.0],
        max: [24.0, 24.0, 24.0],
    };
    let mut main_scene = base_3d_scene("G5ChallengerTerrain", 60, bounds);

    let mut grand = EntityDoc::new("grand", "Grand").with_position([-2.0, 0.5, 1.5]);
    grand.transform.rotation = y_quat(18.0);
    main_scene.entities.push(grand);

    let mut parent = EntityDoc::new("parent", "Parent").with_position([1.5, 0.8, -1.0]);
    parent.parent = Some("grand".to_string());
    parent.transform.rotation = y_quat(19.0); // total 37 deg Y-rotation
    main_scene.entities.push(parent);

    let mut terrain_ent = EntityDoc::new("ridge", "Ridge")
        .with_position([0.5, 0.2, 0.5])
        .with_component(Component::Terrain(TerrainComponent {
            width: 15,
            depth: 15,
            size: [14.0, 14.0],
            height_scale: 1.4,
            seed: 91,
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
                    frequency: 0.14,
                    amplitude: 1.4,
                    lacunarity: 2.0,
                    gain: 0.5,
                },
                TerrainOp::RaiseLower {
                    x: -1.5,
                    z: 2.0,
                    radius: 3.5,
                    delta: 1.1,
                    falloff: 1.4,
                },
            ],
        }));
    terrain_ent.parent = Some("parent".to_string());
    terrain_ent.transform.scale = [1.1, 1.3, 0.95];
    main_scene.entities.push(terrain_ent);

    // Subscene with translated + Y-rotated terrain
    let mut sub_scene = base_3d_scene("SubPlateau", 60, bounds);
    let mut sub_parent = EntityDoc::new("sub_rig", "SubRig").with_position([14.0, 3.0, -12.0]);
    sub_parent.transform.rotation = y_quat(-33.0);
    sub_scene.entities.push(sub_parent);

    let mut sub_terrain = EntityDoc::new("plateau", "Plateau")
        .with_position([0.5, 0.4, -0.5])
        .with_component(Component::Terrain(TerrainComponent {
            width: 9,
            depth: 9,
            size: [8.0, 8.0],
            height_scale: 1.0,
            seed: 12,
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
                delta: 1.2,
                falloff: 1.2,
            }],
        }));
    sub_terrain.parent = Some("sub_rig".to_string());
    sub_terrain.transform.rotation = y_quat(12.0);
    sub_scene.entities.push(sub_terrain);

    let mut world = World::from_scene(main_scene, None, 13);
    world.register_scene("scenes/sub_plateau.scene.json", sub_scene);
    assert_eq!(
        world
            .load_sub_scene("scenes/sub_plateau.scene.json", "sub")
            .unwrap(),
        2
    );

    let nav_grid = world.ensure_nav_grid(0.4).clone();
    let mut main_checked = 0usize;
    let mut sub_checked = 0usize;

    for row in 0..nav_grid.rows {
        for col in 0..nav_grid.cols {
            let cw = nav_grid.cell_to_world((col, row));
            let Some(sample_h) = world.sample_terrain_height(cw[0], cw[2]) else {
                continue;
            };
            let hit = world
                .raycast([cw[0], 30.0, cw[2]], [0.0, -1.0, 0.0], 60.0, None)
                .unwrap_or_else(|| panic!("raycast missed terrain at ({}, {})", cw[0], cw[2]));
            assert!(
                (hit.point[1] - sample_h).abs() < 1e-3,
                "raycast {} != sample_terrain_height {} at ({}, {})",
                hit.point[1],
                sample_h,
                cw[0],
                cw[2]
            );
            let idx = nav_grid.index(col, row);
            if nav_grid.walkable[idx] {
                assert!(
                    (nav_grid.heights[idx] - sample_h).abs() < 1e-3,
                    "nav height {} != sample_terrain_height {} at ({}, {})",
                    nav_grid.heights[idx],
                    sample_h,
                    cw[0],
                    cw[2]
                );
                if hit.entity_id == "ridge" {
                    main_checked += 1;
                } else if hit.entity_id == "sub::plateau" {
                    sub_checked += 1;
                }
            }
        }
    }

    assert!(
        main_checked > 40,
        "expected >40 main terrain cells checked, got {main_checked}"
    );
    assert!(
        sub_checked > 15,
        "expected >15 subscene terrain cells checked, got {sub_checked}"
    );
}
