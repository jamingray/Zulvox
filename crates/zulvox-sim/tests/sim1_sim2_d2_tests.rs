use std::collections::BTreeMap;

use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    GoalComponent, InputActionDecl, InputActionKind, InputActionTrigger, InputMapConfig,
    InputTriggerKind, MultiplayerConfig, RigidBodyComponent, RigidBodyKind, SceneDocument,
    SceneKind, SceneMeta, SceneSpace, SpawnComponent, TriggerComponent,
};
use zulvox_sim::{InputCommand, SimError, World, WorldSnapshot};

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

fn make_perm_scene_3d(id_for_slot: &[&str; 4]) -> SceneDocument {
    let mut entities = vec![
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
        EntityDoc::new("goal_beacon", "Goal Beacon")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Sphere,
                size: None,
                radius: Some(1.1),
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: true,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Trigger(TriggerComponent {
                event: "goal-reached".to_string(),
                once: true,
            }))
            .with_component(Component::Goal(GoalComponent {
                id: "center_goal".to_string(),
                label_key: "goal.center".to_string(),
                order: Some(1),
            })),
    ];

    let spawns: [[f32; 3]; 4] = [
        [-3.6, 0.95, 4.2],
        [3.6, 0.95, 4.2],
        [-5.8, 0.95, -0.5],
        [5.8, 0.95, -0.5],
    ];
    for slot in 0..4usize {
        let id = id_for_slot[slot];
        entities.push(
            EntityDoc::new(id, format!("Player {slot}"))
                .with_position(spawns[slot])
                .with_tag("player")
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(slot as u8),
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
                    speed: 6.5,
                    jump: 7.5,
                    step_height: Some(0.35),
                    slope_limit_deg: Some(45.0),
                    player_index: Some(slot as u8),
                    ..ControllerComponent::default()
                })),
        );
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "Perm3D".to_string(),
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
                max_players: 4,
                ..MultiplayerConfig::default()
            }),
        },
        assets: BTreeMap::new(),
        entities,
        ui: None,
    }
}

fn make_perm_scene_2d(id_for_slot: &[&str; 4]) -> SceneDocument {
    let mut entities = vec![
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
        EntityDoc::new("goal_beacon", "Goal Beacon")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Circle2d,
                size: None,
                radius: Some(1.0),
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: true,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Trigger(TriggerComponent {
                event: "goal-reached".to_string(),
                once: true,
            }))
            .with_component(Component::Goal(GoalComponent {
                id: "center_goal_2d".to_string(),
                label_key: "goal.center".to_string(),
                order: Some(1),
            })),
    ];

    let spawns: [[f32; 3]; 4] = [
        [-3.5, 0.9, 0.0],
        [3.5, 0.9, 0.0],
        [-6.0, 0.9, 0.0],
        [6.0, 0.9, 0.0],
    ];
    for slot in 0..4usize {
        let id = id_for_slot[slot];
        entities.push(
            EntityDoc::new(id, format!("Player {slot}"))
                .with_position(spawns[slot])
                .with_tag("player")
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(slot as u8),
                }))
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
                    speed: 6.5,
                    jump: 7.5,
                    step_height: Some(0.25),
                    slope_limit_deg: Some(45.0),
                    player_index: Some(slot as u8),
                    ..ControllerComponent::default()
                })),
        );
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "Perm2D".to_string(),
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
                max_players: 4,
                ..MultiplayerConfig::default()
            }),
        },
        assets: BTreeMap::new(),
        entities,
        ui: None,
    }
}

#[test]
fn sim1_3d_all_24_controller_id_permutations_and_snapshot_restore_are_invariant() {
    let base_names = ["alpha", "beta", "gamma", "delta"];
    let mut reference_pos: Option<[f32; 3]> = None;

    for perm in permute_indices(4) {
        let names = [
            base_names[perm[0]],
            base_names[perm[1]],
            base_names[perm[2]],
            base_names[perm[3]],
        ];
        let mover_id = names[0];
        let mut world = World::from_scene(make_perm_scene_3d(&names), None, 7);
        world.step_n(10);
        world.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([0.65, 0.76]),
                frames: Some(30),
            },
        );
        world.step_n(30);
        let mid_snap = world.snapshot().expect("mid snapshot");
        world.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([0.65, 0.76]),
                frames: Some(30),
            },
        );
        world.step_n(30);
        world.step_n(20);

        assert_eq!(
            world.goals_reached.iter().cloned().collect::<Vec<_>>(),
            vec!["center_goal".to_string()],
            "perm {names:?} failed goal"
        );
        let goal_evs = world.events_since(0, Some("goal-reached"), 32);
        assert_eq!(
            goal_evs.len(),
            1,
            "perm {names:?} emitted {} goal-reached events",
            goal_evs.len()
        );
        assert_eq!(goal_evs[0].data["goalId"], "center_goal");
        let enter_evs = world.events_since(0, Some("trigger-enter"), 32);
        assert_eq!(
            enter_evs.len(),
            1,
            "perm {names:?} expected 1 trigger-enter, got {enter_evs:?}"
        );

        let pos = world.entities[mover_id].transform.position;
        if let Some(exp) = reference_pos {
            for c in 0..3 {
                assert!(
                    (pos[c] - exp[c]).abs() < 1e-4,
                    "perm {names:?} mover pos {pos:?} differed from {exp:?}"
                );
            }
        } else {
            reference_pos = Some(pos);
        }

        // Snapshot restore reproduces identical final digest and goal event.
        let full_digest = world.digest().overall;
        let mut restored = World::from_scene(make_perm_scene_3d(&names), None, 99);
        restored.restore(&mid_snap).expect("restore mid_snap");
        restored.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([0.65, 0.76]),
                frames: Some(30),
            },
        );
        restored.step_n(30);
        restored.step_n(20);
        assert_eq!(restored.digest().overall, full_digest);
    }
}

#[test]
fn sim1_2d_all_24_controller_id_permutations_and_snapshot_restore_are_invariant() {
    let base_names = ["alpha", "beta", "gamma", "delta"];
    let mut reference_pos: Option<[f32; 3]> = None;

    for perm in permute_indices(4) {
        let names = [
            base_names[perm[0]],
            base_names[perm[1]],
            base_names[perm[2]],
            base_names[perm[3]],
        ];
        let mover_id = names[0];
        let mut world = World::from_scene(make_perm_scene_2d(&names), None, 7);
        world.step_n(10);
        world.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(25),
            },
        );
        world.step_n(25);
        let mid_snap = world.snapshot().expect("mid snapshot 2d");
        world.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(25),
            },
        );
        world.step_n(25);
        world.step_n(15);

        assert_eq!(
            world.goals_reached.iter().cloned().collect::<Vec<_>>(),
            vec!["center_goal_2d".to_string()],
            "2D perm {names:?} failed goal"
        );
        let goal_evs = world.events_since(0, Some("goal-reached"), 32);
        assert_eq!(
            goal_evs.len(),
            1,
            "2D perm {names:?} emitted {} goal-reached events",
            goal_evs.len()
        );
        assert_eq!(goal_evs[0].data["goalId"], "center_goal_2d");

        let pos = world.entities[mover_id].transform.position;
        if let Some(exp) = reference_pos {
            for c in 0..3 {
                assert!(
                    (pos[c] - exp[c]).abs() < 1e-4,
                    "2D perm {names:?} mover pos {pos:?} differed from {exp:?}"
                );
            }
        } else {
            reference_pos = Some(pos);
        }

        let full_digest = world.digest().overall;
        let mut restored = World::from_scene(make_perm_scene_2d(&names), None, 99);
        restored.restore(&mid_snap).expect("restore 2D mid_snap");
        restored.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(25),
            },
        );
        restored.step_n(25);
        restored.step_n(15);
        assert_eq!(restored.digest().overall, full_digest);
    }
}

#[test]
fn sim1_trigger_enter_stay_exit_once_and_goal_dedup_symmetry() {
    let scene = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "TriggerLifecycle".to_string(),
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
            EntityDoc::new("player", "Player")
                .with_position([-3.0, 0.9, 0.0])
                .with_tag("player")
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
                    ..ControllerComponent::default()
                })),
            EntityDoc::new("zone_repeat", "Repeat Zone")
                .with_position([0.0, 1.0, 0.0])
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([1.5, 2.0, 2.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: true,
                    friction: None,
                    restitution: None,
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Trigger(TriggerComponent {
                    event: "zone-pulse".to_string(),
                    once: false,
                })),
            EntityDoc::new("zone_once", "Once Zone")
                .with_position([0.0, 1.0, 0.0])
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([1.5, 2.0, 2.0]),
                    radius: None,
                    height: None,
                    center: [0.0, 0.0, 0.0],
                    is_trigger: true,
                    friction: None,
                    restitution: None,
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Trigger(TriggerComponent {
                    event: "zone-first".to_string(),
                    once: true,
                }))
                .with_component(Component::Goal(GoalComponent {
                    id: "g_once".to_string(),
                    label_key: "goal.once".to_string(),
                    order: Some(1),
                })),
        ],
        ui: None,
    };

    let mut world = World::from_scene(scene, None, 1);
    world.step_n(5);

    // Move into both overlapping triggers (at x=0) and stay inside for several ticks.
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(30),
    });
    world.step_n(30); // reaches x=0 (~30*0.1=3.0 -> at x=0)
    // Stay inside for 10 idle ticks.
    world.step_n(10);

    let enters_1 = world.events_since(0, Some("trigger-enter"), 64);
    let pulses_1 = world.events_since(0, Some("zone-pulse"), 64);
    let firsts_1 = world.events_since(0, Some("zone-first"), 64);
    let goals_1 = world.events_since(0, Some("goal-reached"), 64);
    assert_eq!(
        enters_1.len(),
        2,
        "one trigger-enter per sensor on first entry"
    );
    assert_eq!(
        pulses_1.len(),
        1,
        "once=false trigger must fire ONCE on enter, not every stay tick: {pulses_1:?}"
    );
    assert_eq!(firsts_1.len(), 1);
    assert_eq!(goals_1.len(), 1);
    assert_eq!(goals_1[0].data["goalId"], "g_once");

    let seq_before_exit = world.latest_event_seq();
    // Walk out past x = +3.0.
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(30),
    });
    world.step_n(30);
    let exits_1 = world.events_since(seq_before_exit, Some("trigger-exit"), 64);
    assert_eq!(exits_1.len(), 2, "one trigger-exit per sensor on exit");

    let seq_before_reenter = world.latest_event_seq();
    // Walk back into sensors at x = 0.0.
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([-1.0, 0.0]),
        frames: Some(30),
    });
    world.step_n(30);
    let enters_2 = world.events_since(seq_before_reenter, Some("trigger-enter"), 64);
    let pulses_2 = world.events_since(seq_before_reenter, Some("zone-pulse"), 64);
    let firsts_2 = world.events_since(seq_before_reenter, Some("zone-first"), 64);
    let goals_2 = world.events_since(seq_before_reenter, Some("goal-reached"), 64);
    assert_eq!(enters_2.len(), 2);
    assert_eq!(pulses_2.len(), 1, "once=false fires again on re-enter");
    assert_eq!(firsts_2.len(), 0, "once=true must NOT fire on re-enter");
    assert_eq!(goals_2.len(), 0, "goal must NOT emit again on re-enter");
}

#[test]
fn sim2_sparse_spawn_collision_avoidance_duplicate_rejection_and_rollback() {
    let scene = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "Sim2Spawn".to_string(),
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
            EntityDoc::new("spawn_1", "PreExisting1").with_position([1.0, 2.0, 3.0]),
            EntityDoc::new("spawn_3", "PreExisting3").with_position([4.0, 5.0, 6.0]),
            EntityDoc::new("spawn_4", "PreExisting4").with_position([7.0, 8.0, 9.0]),
        ],
        ui: None,
    };

    let mut world = World::from_scene(scene, None, 1);

    // Unnamed spawns skip occupied spawn_1, spawn_3, spawn_4.
    let a = world
        .spawn_entity(EntityDoc::new("", "AnonA").with_position([0.0, 0.0, 0.0]))
        .expect("anon A");
    assert_eq!(a, "spawn_2");
    assert_eq!(world.entities["spawn_1"].name, "PreExisting1");
    assert_eq!(
        world.entities["spawn_1"].transform.position,
        [1.0, 2.0, 3.0]
    );

    let snap_after_a = world.snapshot().expect("snapshot after A");

    let b = world
        .spawn_entity(EntityDoc::new("   ", "AnonB").with_position([0.0, 1.0, 0.0]))
        .expect("anon B");
    assert_eq!(b, "spawn_5");
    assert_eq!(world.entities["spawn_3"].name, "PreExisting3");
    assert_eq!(world.entities["spawn_4"].name, "PreExisting4");

    // Duplicate non-empty ID must be rejected without mutating existing entity.
    let dup_err = world.spawn_entity(
        EntityDoc::new("spawn_1", "Overwriter")
            .with_position([99.0, 99.0, 99.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([1.0, 1.0, 1.0]),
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
    assert!(
        matches!(dup_err, Err(SimError::EntityAlreadyExists(ref id)) if id == "spawn_1"),
        "expected EntityAlreadyExists(\"spawn_1\"), got {dup_err:?}"
    );
    assert_eq!(world.entities["spawn_1"].name, "PreExisting1");
    assert_eq!(
        world.entities["spawn_1"].transform.position,
        [1.0, 2.0, 3.0]
    );
    assert!(world.entities["spawn_1"].components.is_empty());

    // Despawn spawn_2, spawn next -> allocates spawn_6 (monotonic next_spawn_seq).
    assert!(world.despawn_entity("spawn_2"));
    let c = world
        .spawn_entity(EntityDoc::new("", "AnonC"))
        .expect("anon C");
    assert_eq!(c, "spawn_6");

    // Rollback to snap_after_a restores next_spawn_seq=3 (so next unnamed skips 3,4 -> spawn_5).
    world.restore(&snap_after_a).expect("restore snap_after_a");
    assert!(world.entities["spawn_2"].alive);
    assert!(!world.entities.contains_key("spawn_5"));
    let b_again = world
        .spawn_entity(EntityDoc::new("", "AnonBAgain"))
        .expect("anon B again");
    assert_eq!(b_again, "spawn_5");
}

#[test]
fn d2_enhanced_input_json_snapshot_roundtrip_and_trigger_edges() {
    let mut combat_actions = BTreeMap::new();
    for (name, key) in [
        ("charge", "KeyE"),
        ("dash", "KeyQ"),
        ("guard", "ShiftLeft"),
        ("parry", "KeyF"),
    ] {
        combat_actions.insert(
            name.to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec![key.to_string()],
                mouse: None,
                gamepad: None,
            },
        );
    }
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), combat_actions.clone());
    contexts.insert("combat".to_string(), combat_actions);

    let mut action_triggers = BTreeMap::new();
    action_triggers.insert(
        "charge".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Hold,
            hold_s: Some(0.10),
            window_s: None,
            chord_with: None,
        },
    );
    action_triggers.insert(
        "dash".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::DoubleTap,
            hold_s: None,
            window_s: Some(0.30),
            chord_with: None,
        },
    );
    action_triggers.insert(
        "parry".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Chord,
            hold_s: None,
            window_s: None,
            chord_with: Some("guard".to_string()),
        },
    );

    let scene = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "D2Json".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: Some(InputMapConfig {
                default_context: "gameplay".to_string(),
                contexts,
                action_triggers,
            }),
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 4,
                ..MultiplayerConfig::default()
            }),
        },
        assets: BTreeMap::new(),
        entities: vec![],
        ui: None,
    };

    let mut world = World::from_scene(scene.clone(), None, 55);
    world.push_input_context("combat");
    for p in 0..=3u8 {
        world.apply_player_input(
            p,
            InputCommand {
                action: "charge".to_string(),
                pressed: Some(true),
                axis: None,
                frames: Some(8),
            },
        );
        world.apply_player_input(
            p,
            InputCommand {
                action: "dash".to_string(),
                pressed: Some(true),
                axis: None,
                frames: Some(1),
            },
        );
    }
    world.apply_player_input(
        0,
        InputCommand {
            action: "guard".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(6),
        },
    );
    world.apply_player_input(
        0,
        InputCommand {
            action: "parry".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(6),
        },
    );
    world.step_n(4);

    let snap = world.snapshot().expect("snapshot");
    let json_val = serde_json::to_value(&snap).expect("serialize WorldSnapshot to JSON Value");
    assert_eq!(json_val["inputHoldTicks"]["0"]["charge"], 4);
    assert_eq!(json_val["inputHoldTicks"]["3"]["charge"], 4);
    assert_eq!(json_val["inputLastPressTick"]["0"]["dash"], 1);
    assert_eq!(json_val["inputLastPressTick"]["3"]["dash"], 1);
    assert_eq!(
        json_val["inputContextStack"],
        serde_json::json!(["gameplay"])
    );

    let json_str = serde_json::to_string(&snap).expect("serialize WorldSnapshot to JSON string");
    let decoded: WorldSnapshot =
        serde_json::from_str(&json_str).expect("deserialize WorldSnapshot");

    let mut restored = World::from_scene(scene, None, 1);
    restored.restore(&decoded).expect("restore decoded");
    assert!(restored.input_is_triggered(0, "parry"));
    assert!(!restored.input_just_triggered(0, "parry"));

    // Legacy snapshot compatibility: missing inputHoldTicks / inputLastPressTick deserialize empty.
    let mut legacy_val = json_val.clone();
    legacy_val.as_object_mut().unwrap().remove("inputHoldTicks");
    legacy_val
        .as_object_mut()
        .unwrap()
        .remove("inputLastPressTick");
    let legacy_snap: WorldSnapshot =
        serde_json::from_value(legacy_val).expect("legacy snapshot without hold/tap fields");
    assert!(legacy_snap.input_hold_ticks.is_empty());
    assert!(legacy_snap.input_last_press_tick.is_empty());

    // Advance both worlds to verify trigger edges match cleanly after restore.
    for w in [&mut world, &mut restored] {
        w.apply_player_input(
            2,
            InputCommand {
                action: "dash".to_string(),
                pressed: Some(true),
                axis: None,
                frames: Some(1),
            },
        );
        w.step_tick();
        assert!(w.input_just_triggered(2, "dash"));
        assert!(!w.input_just_triggered(1, "dash"));
        w.step_tick();
        for p in 0..=3u8 {
            assert!(w.input_just_triggered(p, "charge"));
        }
    }
    assert_eq!(restored.digest().overall, world.digest().overall);
}

#[test]
fn sim1_2d_starter_player_pushes_dynamic_crate_and_reaches_goal() {
    let scene = zulvox_contract::generate_template(
        zulvox_contract::ProjectTemplate::TwoDStarter,
        "PushCrate2D",
    )
    .scene;
    let mut world = World::from_scene(scene, None, 7);
    world.apply_player_input(
        0,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([1.0, 0.0]),
            frames: Some(90),
        },
    );
    world.step_n(90);
    assert!(
        world.goals_reached.contains("finish"),
        "expected player to push crate_01 and reach finish, goals={:?}, player={:?}, crate={:?}",
        world.goals_reached,
        world.entities["player"].transform.position,
        world.entities["crate_01"].transform.position,
    );
    assert!(
        world.entities["crate_01"].transform.position[1] > 0.2,
        "crate_01 must rest on floor, not fall through: {:?}",
        world.entities["crate_01"].transform.position
    );
}
