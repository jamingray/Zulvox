use std::collections::BTreeMap;
use std::path::PathBuf;

use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    MultiplayerConfig, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, parse_scene_json,
};
use zulvox_sim::{InputCommand, World};

fn permute_indices(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur: Vec<usize> = (0..n).collect();
    fn heap(k: usize, arr: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if k == 1 {
            out.push(arr.clone());
            return;
        }
        heap(k - 1, arr, out);
        for i in 0..(k - 1) {
            if k.is_multiple_of(2) {
                arr.swap(i, k - 1);
            } else {
                arr.swap(0, k - 1);
            }
            heap(k - 1, arr, out);
        }
    }
    heap(n, &mut cur, &mut out);
    out
}

fn bench_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join(name)
}

#[test]
fn sim1_flush_dynamic_crate_on_static_floor_does_not_fall_through_3d_and_2d() {
    // 3D: floor top at y = 0.0, dynamic crate bottom flush at y = 0.0 (center y = 0.5, height = 1.0).
    let scene_3d = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "FlushCrate3D".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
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
            EntityDoc::new("crate_flush", "Crate")
                .with_position([0.0, 0.5, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(2.0),
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    ccd: false,
                    lock_axes: None,
                    gravity_scale: 1.0,
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([1.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
        ],
        ui: None,
    };

    let mut w3 = World::from_scene(scene_3d, None, 7);
    w3.step_n(20);
    let y3 = w3.entities["crate_flush"].transform.position[1];
    assert!(
        y3 > 0.45 && y3 < 0.55,
        "3D flush dynamic crate fell through static floor: y={y3}"
    );

    // 2D equivalent: floor top at y = 0.0, dynamic crate bottom flush at y = 0.0.
    let scene_2d = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "FlushCrate2D".to_string(),
            space: SceneSpace::TwoD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -18.0, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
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
                    shape: ColliderShape::Rect2d,
                    size: Some([40.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new("crate_flush", "Crate")
                .with_position([0.0, 0.5, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(2.0),
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    ccd: false,
                    lock_axes: None,
                    gravity_scale: 1.0,
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Rect2d,
                    size: Some([1.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
        ],
        ui: None,
    };

    let mut w2 = World::from_scene(scene_2d, None, 7);
    w2.step_n(20);
    let y2 = w2.entities["crate_flush"].transform.position[1];
    assert!(
        y2 > 0.45 && y2 < 0.55,
        "2D flush dynamic crate fell through static floor: y={y2}"
    );
}

#[test]
fn sim1_splitscreen_arena_3d_24_permutations_with_all_players_moving_are_invariant() {
    let arena_dir = bench_dir("splitscreen-arena-3d");
    let raw = std::fs::read_to_string(arena_dir.join("scenes/arena.scene.json"))
        .expect("read arena.scene.json");
    let base_scene = parse_scene_json(&raw).expect("parse arena.scene.json");
    let base_names = ["alpha", "beta", "gamma", "delta"];

    let mut ref_p_pos: Option<[[f32; 3]; 4]> = None;
    let mut ref_crate_l: Option<[f32; 3]> = None;
    let mut ref_crate_r: Option<[f32; 3]> = None;

    for perm in permute_indices(4) {
        let names = [
            base_names[perm[0]],
            base_names[perm[1]],
            base_names[perm[2]],
            base_names[perm[3]],
        ];
        let mut scene = base_scene.clone();
        scene.entities.retain(|e| e.id != "arena_controller");

        let orig_ids = ["player_1", "player_2", "player_3", "player_4"];
        let cam_ids = ["cam_p1", "cam_p2", "cam_p3", "cam_p4"];
        for i in 0..4 {
            if let Some(ent) = scene.entities.iter_mut().find(|e| e.id == orig_ids[i]) {
                ent.id = names[i].to_string();
            }
            if let Some(cam) = scene.entities.iter_mut().find(|e| e.id == cam_ids[i])
                && let Some(Component::Camera(c)) = cam.components.0.get_mut("camera")
            {
                c.target = Some(names[i].to_string());
            }
        }

        let mut world = World::from_scene(scene, None, 42);
        world.step_n(10);

        for (pidx, axis) in [
            (0u8, [0.65_f32, 0.76]),
            (1u8, [-0.65, 0.76]),
            (2u8, [1.0, 0.1]),
            (3u8, [-1.0, -0.1]),
        ] {
            world.apply_player_input(
                pidx,
                InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some(axis),
                    frames: Some(60),
                },
            );
        }
        world.step_n(80);

        assert_eq!(world.events_since(0, Some("goal-reached"), 32).len(), 1);
        let cur_p = [
            world.entities[names[0]].transform.position,
            world.entities[names[1]].transform.position,
            world.entities[names[2]].transform.position,
            world.entities[names[3]].transform.position,
        ];
        let cur_cl = world.entities["crate_left"].transform.position;
        let cur_cr = world.entities["crate_right"].transform.position;

        if let Some(exp) = ref_p_pos {
            for slot in 0..4 {
                for c in 0..3 {
                    assert!(
                        (cur_p[slot][c] - exp[slot][c]).abs() < 1e-4,
                        "perm {names:?} slot {slot} pos {:?} != {:?}",
                        cur_p[slot],
                        exp[slot]
                    );
                }
            }
            for c in 0..3 {
                assert!(
                    (cur_cl[c] - ref_crate_l.unwrap()[c]).abs() < 1e-4,
                    "perm {names:?} crate_left {cur_cl:?} != {:?}",
                    ref_crate_l
                );
                assert!(
                    (cur_cr[c] - ref_crate_r.unwrap()[c]).abs() < 1e-4,
                    "perm {names:?} crate_right {cur_cr:?} != {:?}",
                    ref_crate_r
                );
            }
        } else {
            ref_p_pos = Some(cur_p);
            ref_crate_l = Some(cur_cl);
            ref_crate_r = Some(cur_cr);
        }
    }
}

#[test]
fn sim1_dual_controllers_pushing_same_dynamic_crate_are_id_order_invariant_3d_and_2d() {
    let make_3d = |id0: &str, id1: &str| SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "DualPush3D".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 2,
                ..MultiplayerConfig::default()
            }),
        },
        assets: BTreeMap::new(),
        entities: vec![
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
            EntityDoc::new("shared_crate", "Crate")
                .with_position([0.0, 0.55, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(2.0),
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    ccd: false,
                    lock_axes: None,
                    gravity_scale: 1.0,
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([1.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new(id0, "P0")
                .with_position([-1.5, 0.85, 0.0])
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
                    jump: 6.0,
                    player_index: Some(0),
                    ..ControllerComponent::default()
                })),
            EntityDoc::new(id1, "P1")
                .with_position([0.0, 0.85, 1.5])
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
                    jump: 6.0,
                    player_index: Some(1),
                    ..ControllerComponent::default()
                })),
        ],
        ui: None,
    };

    let run_3d = |id0: &str, id1: &str| {
        let mut w = World::from_scene(make_3d(id0, id1), None, 7);
        w.step_n(10);
        w.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(40),
            },
        );
        w.apply_player_input(
            1,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([0.0, 1.0]),
                frames: Some(40),
            },
        );
        w.step_n(40);
        (
            w.entities["shared_crate"].transform.position,
            w.entities[id0].transform.position,
            w.entities[id1].transform.position,
        )
    };

    let (c3_ab, p03_ab, p13_ab) = run_3d("alpha", "beta");
    let (c3_ba, p03_ba, p13_ba) = run_3d("beta", "alpha");
    for c in 0..3 {
        assert!(
            (c3_ab[c] - c3_ba[c]).abs() < 1e-4,
            "3D dual-push crate pos depends on controller ID order: ab={c3_ab:?} ba={c3_ba:?}"
        );
        assert!(
            (p03_ab[c] - p03_ba[c]).abs() < 1e-4,
            "3D dual-push p0 pos depends on controller ID order: ab={p03_ab:?} ba={p03_ba:?}"
        );
        assert!(
            (p13_ab[c] - p13_ba[c]).abs() < 1e-4,
            "3D dual-push p1 pos depends on controller ID order: ab={p13_ab:?} ba={p13_ba:?}"
        );
    }

    let make_2d = |id0: &str, id1: &str| SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "DualPush2D".to_string(),
            space: SceneSpace::TwoD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -18.0, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 2,
                ..MultiplayerConfig::default()
            }),
        },
        assets: BTreeMap::new(),
        entities: vec![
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
                    shape: ColliderShape::Rect2d,
                    size: Some([40.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new("shared_crate", "Crate")
                .with_position([0.0, 0.55, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(2.0),
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    ccd: false,
                    lock_axes: None,
                    gravity_scale: 1.0,
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Rect2d,
                    size: Some([1.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: false,
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new(id0, "P0")
                .with_position([-1.5, 0.9, 0.0])
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule2d,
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
                    kind: ControllerKind::Character2d,
                    speed: 6.0,
                    jump: 6.0,
                    player_index: Some(0),
                    ..ControllerComponent::default()
                })),
            EntityDoc::new(id1, "P1")
                .with_position([1.5, 0.9, 0.0])
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule2d,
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
                    kind: ControllerKind::Character2d,
                    speed: 6.0,
                    jump: 6.0,
                    player_index: Some(1),
                    ..ControllerComponent::default()
                })),
        ],
        ui: None,
    };

    let run_2d = |id0: &str, id1: &str| {
        let mut w = World::from_scene(make_2d(id0, id1), None, 7);
        w.step_n(10);
        w.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(40),
            },
        );
        w.apply_player_input(
            1,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([-1.0, 0.0]),
                frames: Some(40),
            },
        );
        w.step_n(40);
        (
            w.entities["shared_crate"].transform.position,
            w.entities[id0].transform.position,
            w.entities[id1].transform.position,
        )
    };

    let (c2_ab, p02_ab, p12_ab) = run_2d("alpha", "beta");
    let (c2_ba, p02_ba, p12_ba) = run_2d("beta", "alpha");
    for c in 0..3 {
        assert!(
            (c2_ab[c] - c2_ba[c]).abs() < 1e-4,
            "2D dual-push crate pos depends on controller ID order: ab={c2_ab:?} ba={c2_ba:?}"
        );
        assert!(
            (p02_ab[c] - p02_ba[c]).abs() < 1e-4,
            "2D dual-push p0 pos depends on controller ID order: ab={p02_ab:?} ba={p02_ba:?}"
        );
        assert!(
            (p12_ab[c] - p12_ba[c]).abs() < 1e-4,
            "2D dual-push p1 pos depends on controller ID order: ab={p12_ab:?} ba={p12_ba:?}"
        );
    }
}
