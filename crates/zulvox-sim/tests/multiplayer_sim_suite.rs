use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, EntityDoc, MultiplayerConfig, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneMeta, SceneSpace, SpawnComponent,
};
use zulvox_sim::{InputCommand, ReplayFile, ReplayInputEvent, World, verify_replay};

fn make_mp_scene(player_count: u8) -> SceneDocument {
    let mut entities = vec![
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -0.5, 0.0])
            .with_tag("ground")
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
        EntityDoc::new("cam_p1", "Camera P1")
            .with_position([0.0, 6.0, 12.0])
            .with_component(Component::Camera(CameraComponent {
                kind: CameraKind::Follow,
                projection: CameraProjection::Perspective,
                fov: Some(60.0),
                ortho_size: None,
                pixels_per_unit: None,
                pixel_snap: None,
                primary: true,
                target: Some("p0".to_string()),
                distance: Some(8.0),
                near: Some(0.1),
                far: Some(500.0),
                player_index: Some(0),
                target_offset: None,
                collision_pullback: None,
                collision_margin: None,
                mouse_sensitivity: None,
                min_pitch_deg: None,
                max_pitch_deg: None,
                orbit_yaw_deg: None,
                orbit_pitch_deg: None,
                lock_cursor: None,
            })),
    ];

    for i in 0..player_count {
        let x = (i as f32 - (player_count as f32 - 1.0) * 0.5) * 4.0;
        entities.push(
            EntityDoc::new(format!("p{i}"), format!("Player {}", i + 1))
                .with_position([x, 1.0, 0.0])
                .with_tag("player")
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(i),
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
                    speed: 6.0,
                    jump: 7.0,
                    gravity: None,
                    max_fall_speed: Some(40.0),
                    accel: None,
                    decel: None,
                    step_height: Some(0.3),
                    slope_limit_deg: Some(45.0),
                    player_index: Some(i),
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: true,
                    coyote_time_s: 0.0,
                    jump_buffer_s: 0.0,
                })),
        );
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "MP Arena Test".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: Default::default(),
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: player_count,
                ..MultiplayerConfig::default()
            }),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

#[test]
fn multiplayer_inputs_drive_players_independently_and_snapshot_roundtrips() {
    let scene = make_mp_scene(4);
    let mut world = World::from_scene(scene.clone(), None, 42);
    assert_eq!(world.active_player_count(), 4);

    // Move P0 +X, P1 -X, P2 forward (-Z), P3 backward (+Z).
    world.apply_player_input(
        0,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([1.0, 0.0]),
            frames: Some(30),
        },
    );
    world.apply_player_input(
        1,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([-1.0, 0.0]),
            frames: Some(30),
        },
    );
    world.apply_player_input(
        2,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([0.0, 1.0]),
            frames: Some(30),
        },
    );
    world.apply_player_input(
        3,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([0.0, -1.0]),
            frames: Some(30),
        },
    );

    world.step_n(15);
    let snap = world.snapshot().expect("snapshot mid-movement");
    assert_eq!(snap.player_inputs.len(), 3);
    world.step_n(15);
    let full_digest = world.digest();

    let p0_start = -6.0;
    let p1_start = -2.0;
    let p0 = world.entities["p0"].transform.position;
    let p1 = world.entities["p1"].transform.position;
    let p2 = world.entities["p2"].transform.position;
    let p3 = world.entities["p3"].transform.position;
    assert!(p0[0] > p0_start + 1.5, "p0 should move +X: {p0:?}");
    assert!(p1[0] < p1_start - 1.5, "p1 should move -X: {p1:?}");
    assert!(p2[2] < -1.5, "p2 should move -Z: {p2:?}");
    assert!(p3[2] > 1.5, "p3 should move +Z: {p3:?}");

    // Restore mid-movement snapshot and re-simulate the remaining 15 ticks.
    world.restore(&snap).expect("restore snapshot");
    world.step_n(15);
    assert_eq!(world.digest().overall, full_digest.overall);

    // Replay verification preserves per-player inputs cleanly.
    let replay = ReplayFile {
        format: "zulvox-replay".to_string(),
        version: 1,
        scene_name: "mp-arena".to_string(),
        seed: 42,
        tick_rate: 60,
        total_ticks: 30,
        inputs: vec![
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([1.0, 0.0]),
                    frames: Some(30),
                },
                player_index: None,
            },
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([-1.0, 0.0]),
                    frames: Some(30),
                },
                player_index: Some(1),
            },
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([0.0, 1.0]),
                    frames: Some(30),
                },
                player_index: Some(2),
            },
            ReplayInputEvent {
                tick: 1,
                command: InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([0.0, -1.0]),
                    frames: Some(30),
                },
                player_index: Some(3),
            },
        ],
        checkpoints: vec![zulvox_sim::DigestCheckpoint {
            tick: 30,
            digest: full_digest,
        }],
        scene_path: None,
        content_hash: None,
        final_digest: None,
        commands: Vec::new(),
        unrecorded_net_inputs: false,
    };
    let verify = verify_replay(scene, None, &replay);
    assert!(verify.ok, "multiplayer replay verify failed: {verify:?}");
}

#[test]
fn v34_ui_overrides_sprites_and_pause_leave_digest_invariant() {
    use zulvox_contract::{
        ProjectKind, ProjectManifest, ProjectUiConfig, SpriteComponent, UiDocument, UiNode,
        UiNodeKind, UiStyle,
    };

    let mut manifest = ProjectManifest::new("V34Sim", ProjectKind::TwoD, "scenes/a.scene.json");
    manifest.ui = Some(ProjectUiConfig {
        default_font_asset: Some("pixel_font".to_string()),
        ..Default::default()
    });

    let mut scene = zulvox_contract::parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "SceneA", "space": "2d", "tickRate": 60 },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    scene.entities.push(
        EntityDoc::new("hero", "Hero").with_component(Component::Sprite(SpriteComponent {
            asset: Some("hero_tex".to_string()),
            visible: false,
            ..Default::default()
        })),
    );
    let mut hud_label = UiNode {
        id: "hud_label".to_string(),
        kind: UiNodeKind::Text,
        text: Some("Static".to_string()),
        ..Default::default()
    };
    hud_label
        .bindings
        .insert("text".to_string(), "{state.hero.label}".to_string());
    hud_label
        .bindings
        .insert("visible".to_string(), "{state.hero.show}".to_string());
    hud_label
        .bindings
        .insert("color".to_string(), "{state.hero.color}".to_string());
    let mut hp_bar = UiNode {
        id: "hp_bar".to_string(),
        kind: UiNodeKind::ProgressBar,
        value: Some(1.0),
        ..Default::default()
    };
    hp_bar
        .bindings
        .insert("value".to_string(), "{state.hero.hp}".to_string());
    hp_bar
        .bindings
        .insert("imageAsset".to_string(), "{state.hero.barImg}".to_string());
    scene.ui = Some(UiDocument {
        schema_version: 1,
        id: "hud".to_string(),
        name: "HUD".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            children: vec![hud_label, hp_bar],
            ..Default::default()
        },
    });

    let next_scene = zulvox_contract::parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": {
                "name": "SceneB",
                "space": "2d",
                "tickRate": 60,
                "input": { "defaultContext": "menu_root", "contexts": {} }
            },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();

    let mut w_base = World::from_scene(scene.clone(), Some(&manifest), 11);
    let mut w = World::from_scene(scene, Some(&manifest), 11);
    w.register_scene("scenes/b.scene.json", next_scene);

    // GAP-2 UI overrides
    assert!(w.ui_exists("hud_label"));
    assert!(!w.ui_exists("missing_node"));
    assert!(w.ui_set_visible("hud_label", false));
    assert!(w.ui_set_text("hud_label", "Override".to_string()));
    assert!(w.ui_set_image("hp_bar", Some("bar_custom".to_string())));
    assert!(w.ui_set_value("hp_bar", 0.42));
    assert!(!w.ui_set_value("hp_bar", f32::NAN));
    assert!(w.ui_set_style(
        "hud_label",
        UiStyle {
            color: Some("#ef4444".to_string()),
            font_size: Some(24.0),
            ..Default::default()
        }
    ));
    assert!(w.ui_focus(Some("hp_bar")));
    assert!(!w.ui_focus(Some("nope")));
    assert_eq!(w.take_pending_ui_focus(), Some(Some("hp_bar".to_string())));
    assert_eq!(w.take_pending_ui_focus(), None);

    let eff = w.apply_ui_overrides(w.scene.ui.as_ref().unwrap());
    let eff_label = &eff.root.children[0];
    let eff_bar = &eff.root.children[1];
    assert!(!eff_label.visible);
    assert_eq!(eff_label.text.as_deref(), Some("Override"));
    assert_eq!(eff_label.style.color.as_deref(), Some("#ef4444"));
    assert_eq!(eff_label.style.font_size, Some(24.0));
    assert_eq!(eff_label.style.font_asset.as_deref(), Some("pixel_font"));
    assert!(
        eff_label.bindings.is_empty(),
        "overridden bindings must be removed"
    );
    assert_eq!(eff_bar.value, Some(0.42));
    assert_eq!(eff_bar.image_asset.as_deref(), Some("bar_custom"));
    assert!(eff_bar.bindings.is_empty());

    // GAP-4 & GAP-10 Sprite overrides
    assert_eq!(w.effective_sprite_visible("hero"), Some(false));
    assert_eq!(w.effective_entity_visible("hero"), Some(false));
    assert!(w.set_sprite_asset(
        "hero",
        Some("hero_alt".to_string()),
        Some("hero_sheet".to_string())
    ));
    assert!(w.set_sprite_flip("hero", true, Some(false)));
    assert!(!w.set_sprite_color("hero", "not-hex", None));
    assert!(w.set_sprite_color("hero", "#38bdf8", Some(0.75)));
    assert!(w.set_sprite_palette("hero", Some("ice_lut".to_string())));
    assert!(w.set_sprite_visible("hero", true));
    assert_eq!(w.effective_sprite_visible("hero"), Some(true));
    assert_eq!(w.effective_entity_visible("hero"), Some(true));
    let ov = &w.sprite_overrides["hero"];
    assert_eq!(ov.asset, Some(Some("hero_alt".to_string())));
    assert_eq!(ov.sheet.as_deref(), Some("hero_sheet"));
    assert_eq!(ov.flip_x, Some(true));
    assert_eq!(ov.flip_y, Some(false));
    assert_eq!(ov.color, Some(Some("#38bdf8".to_string())));
    assert_eq!(ov.opacity, Some(0.75));
    assert_eq!(ov.palette_lut, Some(Some("ice_lut".to_string())));

    // StateDigest must remain bit-exact invariant.
    assert_eq!(w.digest(), w_base.digest());
    w.step_n(5);
    w_base.step_n(5);
    assert_eq!(w.digest(), w_base.digest());

    // Scene transition resets simulation_paused, input_context_stack, input.context, ui_overrides, sprite_overrides.
    w.set_simulation_paused(true);
    w.push_input_context("pause_menu");
    assert_eq!(w.summary().simulation_paused, true);
    assert!(w.queue_scene_transition("scenes/b.scene.json", 0.0));
    w.step_tick();
    assert!(!w.simulation_paused());
    assert!(w.input_context_stack.is_empty());
    assert_eq!(w.input.context, "menu_root");
    assert!(w.ui_overrides.texts.is_empty());
    assert!(w.sprite_overrides.is_empty());
}

#[test]
fn v34_modal_pause_and_input_context_stack_freeze_and_mask() {
    use zulvox_contract::{
        InputActionDecl, InputActionKind, InputMapConfig, ProjectKind, ProjectManifest,
    };

    let mut manifest =
        ProjectManifest::new("PauseTest", ProjectKind::TwoD, "scenes/main.scene.json");
    let mut gameplay = std::collections::BTreeMap::new();
    gameplay.insert(
        "move".to_string(),
        InputActionDecl {
            kind: InputActionKind::Axis2,
            keys: vec!["ArrowLeft".to_string(), "ArrowRight".to_string()],
            mouse: None,
            gamepad: None,
        },
    );
    gameplay.insert(
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string()],
            mouse: None,
            gamepad: None,
        },
    );
    let mut ui_only = std::collections::BTreeMap::new();
    ui_only.insert(
        "confirm".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Enter".to_string()],
            mouse: None,
            gamepad: None,
        },
    );
    let mut contexts = std::collections::BTreeMap::new();
    contexts.insert("gameplay".to_string(), gameplay);
    contexts.insert("ui_modal".to_string(), ui_only);
    manifest.input = InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts,
        action_triggers: Default::default(),
    };

    let mut scene = zulvox_contract::parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "Pause2D", "space": "2d", "tickRate": 60 },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    scene.entities.push(
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -2.0, 0.0])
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
                shape: ColliderShape::Rect2d,
                size: Some([40.0, 1.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    scene.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Capsule2d,
                size: None,
                radius: Some(0.3),
                height: Some(1.0),
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character2d,
                speed: 6.0,
                jump: 8.0,
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("crate", "Crate")
            .with_position([3.0, 4.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(1.0),
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Rect2d,
                size: Some([1.0, 1.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );

    let mut w = World::from_scene(scene, Some(&manifest), 77);
    w.step_n(10);
    let sim_t_before_pause = w.clock.sim_time;
    let tick_before_pause = w.clock.tick;
    let hero_pos_paused = w.entities["hero"].transform.position;
    let crate_pos_paused = w.entities["crate"].transform.position;

    // Pause simulation for 30 ticks while sending movement input: physics & sim_time stay frozen.
    w.set_simulation_paused(true);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(30),
    });
    w.step_n(30);
    assert_eq!(w.clock.tick, tick_before_pause + 30);
    assert_eq!(w.clock.sim_time, sim_t_before_pause);
    assert_eq!(w.entities["hero"].transform.position, hero_pos_paused);
    assert_eq!(w.entities["crate"].transform.position, crate_pos_paused);

    // Unpause and verify sim_time advances smoothly by 1 tick without jumping 30 ticks.
    w.set_simulation_paused(false);
    w.step_tick();
    assert!((w.clock.sim_time - (sim_t_before_pause + w.clock.fixed_dt)).abs() < 1e-9);

    // Push declared context `ui_modal` -> "confirm" allowed, "move"/"jump" masked.
    w.push_input_context("ui_modal");
    assert!(!w.is_action_allowed_in_context("move"));
    assert!(!w.is_action_allowed_in_context("jump"));
    assert!(w.is_action_allowed_in_context("confirm"));

    let x_before_mask = w.entities["hero"].transform.position[0];
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(20),
    });
    w.step_n(15);
    assert!(
        (w.entities["hero"].transform.position[0] - x_before_mask).abs() < 1e-4,
        "move must be masked while ui_modal is pushed"
    );

    // Undeclared context also masks all gameplay actions.
    w.push_input_context("undeclared_overlay");
    assert!(!w.is_action_allowed_in_context("confirm"));
    assert!(!w.is_action_allowed_in_context("move"));

    // Snapshot preserves input_context_stack & paused_ticks.
    let snap = w.snapshot().unwrap();
    assert_eq!(snap.input_context_stack, vec!["gameplay", "ui_modal"]);
    assert_eq!(snap.paused_ticks, 30);

    // Pop twice back to gameplay and verify movement resumes.
    assert_eq!(w.pop_input_context().as_deref(), Some("ui_modal"));
    assert_eq!(w.pop_input_context().as_deref(), Some("gameplay"));
    assert!(w.input_context_stack.is_empty());
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(15),
    });
    w.step_n(15);
    assert!(
        w.entities["hero"].transform.position[0] > x_before_mask + 0.5,
        "hero should move after popping back to gameplay"
    );

    // Restore snapshot and confirm stack is restored.
    w.restore(&snap).unwrap();
    assert_eq!(w.input.context, "undeclared_overlay");
    assert_eq!(w.input_context_stack, vec!["gameplay", "ui_modal"]);

    // Vehicle driver_controlled input also respects input_context_stack masking.
    let mut veh_scene = zulvox_contract::parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "VehMask", "space": "3d", "tickRate": 60 },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    veh_scene.entities.push(
        EntityDoc::new("kart", "Kart")
            .with_position([0.0, 0.5, 0.0])
            .with_component(Component::Vehicle(zulvox_contract::VehicleComponent {
                driver_controlled: true,
                ..Default::default()
            })),
    );
    let mut vw = World::from_scene(veh_scene, Some(&manifest), 13);
    vw.push_input_context("ui_modal");
    vw.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.5, 1.0]),
        frames: Some(10),
    });
    vw.step_n(5);
    assert_eq!(
        vw.entities["kart"].vehicle_state.as_ref().unwrap().throttle,
        0.0
    );
    assert_eq!(
        vw.entities["kart"].vehicle_state.as_ref().unwrap().steer,
        0.0
    );
    vw.pop_input_context();
    vw.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.5, 1.0]),
        frames: Some(5),
    });
    vw.step_n(2);
    assert_eq!(
        vw.entities["kart"].vehicle_state.as_ref().unwrap().throttle,
        1.0
    );
    assert_eq!(
        vw.entities["kart"].vehicle_state.as_ref().unwrap().steer,
        0.5
    );
}
