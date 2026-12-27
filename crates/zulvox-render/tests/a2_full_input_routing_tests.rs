use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use zulvox_contract::{
    InputActionDecl, InputActionKind, InputMapConfig, SettingsDocument, parse_scene_json,
};
use zulvox_render::{
    GamepadBackend, GamepadSnapshot, InputDeviceId, InputRouter, InputRoutingSettings,
    MockGamepadBackend, SETTINGS_INPUT_ROUTING_KEY, StepClock, WindowsXInputBackend, XINPUT_A,
    XINPUT_B, XINPUT_DPAD_RIGHT, XINPUT_X, XINPUT_Y, apply_radial_deadzone,
};
use zulvox_sim::World;

fn multi_action_input_map() -> InputMapConfig {
    let mut gameplay = BTreeMap::new();
    gameplay.insert(
        "move".to_string(),
        InputActionDecl {
            kind: InputActionKind::Axis2,
            keys: vec![
                "KeyW".to_string(),
                "KeyA".to_string(),
                "KeyS".to_string(),
                "KeyD".to_string(),
            ],
            mouse: None,
            gamepad: Some("left-stick".to_string()),
        },
    );
    gameplay.insert(
        "look".to_string(),
        InputActionDecl {
            kind: InputActionKind::Axis2,
            keys: vec![],
            mouse: Some("delta".to_string()),
            gamepad: Some("right-stick".to_string()),
        },
    );
    gameplay.insert(
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string(), "KeyK".to_string()],
            mouse: None,
            gamepad: Some("south".to_string()),
        },
    );
    gameplay.insert(
        "shoot".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["KeyJ".to_string()],
            mouse: None,
            gamepad: Some("west".to_string()),
        },
    );
    gameplay.insert(
        "dodge".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["ShiftLeft".to_string()],
            mouse: None,
            gamepad: Some("east".to_string()),
        },
    );
    gameplay.insert(
        "interact".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["KeyE".to_string()],
            mouse: None,
            gamepad: Some("north".to_string()),
        },
    );

    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), gameplay);
    InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts,
        action_triggers: BTreeMap::new(),
    }
}

fn empty_world(tick_rate: u32) -> World {
    let json = serde_json::json!({
        "schemaVersion": 1,
        "meta": { "name": "A2FullRoutingTest", "space": "3d", "tickRate": tick_rate },
        "entities": []
    });
    World::from_scene(parse_scene_json(&json.to_string()).expect("parse"), None, 1)
}

#[test]
fn multi_controller_routes_independent_split_screen_players() {
    let input_map = multi_action_input_map();
    let mut world = empty_world(60);
    let mut backend = MockGamepadBackend::new();
    let mut router = InputRouter::new("gameplay".to_string(), InputRoutingSettings::default(), 4);

    // 4 simultaneous controllers driving players 0..=3 independently.
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_A,
            thumb_lx: 32767,
            thumb_ly: 0,
            ..Default::default()
        }),
    );
    backend.set_slot(
        1,
        Some(GamepadSnapshot {
            buttons: XINPUT_X,
            thumb_lx: -32767,
            thumb_ly: 0,
            thumb_rx: 0,
            thumb_ry: 32767,
            ..Default::default()
        }),
    );
    backend.set_slot(
        2,
        Some(GamepadSnapshot {
            buttons: XINPUT_B,
            thumb_lx: 0,
            thumb_ly: 32767,
            ..Default::default()
        }),
    );
    backend.set_slot(
        3,
        Some(GamepadSnapshot {
            buttons: XINPUT_Y | XINPUT_DPAD_RIGHT,
            ..Default::default()
        }),
    );

    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);

    assert!(world.player_input(0).held("jump"));
    assert!(!world.player_input(0).held("shoot"));
    assert!((world.player_input(0).axis("move")[0] - 1.0).abs() < 1e-3);

    assert!(world.player_input(1).held("shoot"));
    assert!(!world.player_input(1).held("jump"));
    assert!((world.player_input(1).axis("move")[0] + 1.0).abs() < 1e-3);
    assert!((world.player_input(1).axis("look")[1] - 1.0).abs() < 1e-3);

    assert!(world.player_input(2).held("dodge"));
    assert!((world.player_input(2).axis("move")[1] - 1.0).abs() < 1e-3);

    assert!(world.player_input(3).held("interact"));
    assert!((world.player_input(3).axis("move")[0] - 1.0).abs() < 1e-3);

    // Keyboard -> Player 0 and Pad 0 -> Player 1 split-screen setup.
    let mut cfg = InputRoutingSettings::default();
    cfg.device_assignments
        .insert(InputDeviceId::KeyboardMouse, 0);
    cfg.device_assignments.insert(InputDeviceId::Gamepad(0), 1);
    router.apply_settings(cfg, Some(&mut world), &input_map, false, &mut backend);

    backend.slots = [None; 4];
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_X,
            thumb_ly: -32767,
            ..Default::default()
        }),
    );
    router.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    router.handle_key_event(&input_map, "KeyD", true, Some(&mut world), false);
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);

    assert!(world.player_input(0).held("jump"));
    assert!(!world.player_input(0).held("shoot"));
    assert!((world.player_input(0).axis("move")[0] - 1.0).abs() < 1e-3);

    assert!(world.player_input(1).held("shoot"));
    assert!(!world.player_input(1).held("jump"));
    assert!((world.player_input(1).axis("move")[1] + 1.0).abs() < 1e-3);
}

#[test]
fn shared_keyboard_and_gamepad_refcounting_prevents_premature_release() {
    let input_map = multi_action_input_map();
    let mut world = empty_world(60);
    let mut backend = MockGamepadBackend::new();
    let mut router = InputRouter::new("gameplay".to_string(), InputRoutingSettings::default(), 1);

    // Keyboard Space + Gamepad 0 A both feed Player 0 "jump".
    router.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_A,
            ..Default::default()
        }),
    );
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert_eq!(router.action_source_count(0, "jump"), 2);
    assert!(world.player_input(0).held("jump"));

    // Release keyboard Space while gamepad A stays held -> jump remains held, no release edge!
    router.handle_key_event(&input_map, "Space", false, Some(&mut world), false);
    assert_eq!(router.action_source_count(0, "jump"), 1);
    assert!(world.player_input(0).held("jump"));
    assert!(!world.player_input(0).buttons_released.contains("jump"));

    // Release gamepad A -> now jump releases.
    backend.set_slot(0, Some(GamepadSnapshot::default()));
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert_eq!(router.action_source_count(0, "jump"), 0);
    assert!(!world.player_input(0).held("jump"));
    assert!(world.player_input(0).buttons_released.contains("jump"));

    world.step_tick();

    // Reverse order: gamepad first, then keyboard, release gamepad -> remains held.
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_A,
            ..Default::default()
        }),
    );
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    router.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    assert_eq!(router.action_source_count(0, "jump"), 2);

    backend.set_slot(0, Some(GamepadSnapshot::default()));
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert_eq!(router.action_source_count(0, "jump"), 1);
    assert!(world.player_input(0).held("jump"));

    router.handle_key_event(&input_map, "Space", false, Some(&mut world), false);
    assert!(!world.player_input(0).held("jump"));
}

#[test]
fn configurable_deadzone_trigger_inversion_and_settings_custom_roundtrip() {
    // Radial scaled deadzone verification.
    let inside = apply_radial_deadzone(8000, 0, 0.30);
    assert_eq!(
        inside,
        [0.0, 0.0],
        "magnitude ~0.244 must be inside 0.30 deadzone"
    );

    // 0.65 raw along +X with 0.30 deadzone => (0.65 - 0.30) / (1.0 - 0.30) = 0.50.
    let raw_65 = (0.65 * 32767.0) as i16;
    let outside = apply_radial_deadzone(raw_65, 0, 0.30);
    assert!((outside[0] - 0.5).abs() < 0.01, "got {outside:?}");
    assert!(outside[1].abs() < 1e-5);

    // Build custom settings and round-trip through SettingsDocument.custom + input_bindings.
    let mut routing = InputRoutingSettings {
        stick_deadzone: 0.35,
        trigger_threshold: 0.60,
        invert_move_x: true,
        invert_move_y: false,
        invert_look_x: false,
        invert_look_y: true,
        ..Default::default()
    };
    routing
        .keyboard_bindings
        .insert("jump".to_string(), vec!["KeyZ".to_string()]);
    routing
        .gamepad_bindings
        .insert("shoot".to_string(), "right-trigger".to_string());
    routing
        .device_assignments
        .insert(InputDeviceId::Gamepad(0), 1);
    routing
        .device_assignments
        .insert(InputDeviceId::Gamepad(1), 0);

    let mut settings_doc = SettingsDocument::default();
    routing.apply_to_settings_document(&mut settings_doc);
    assert!(settings_doc.custom.contains_key(SETTINGS_INPUT_ROUTING_KEY));
    assert_eq!(
        settings_doc.input_bindings.get("jump"),
        Some(&vec!["KeyZ".to_string()])
    );

    let json = serde_json::to_string(&settings_doc).expect("serialize SettingsDocument");
    let reloaded_doc: SettingsDocument =
        serde_json::from_str(&json).expect("deserialize SettingsDocument");
    let reloaded_routing = InputRoutingSettings::from_settings_document(&reloaded_doc);
    assert!((reloaded_routing.stick_deadzone - 0.35).abs() < 1e-6);
    assert!((reloaded_routing.trigger_threshold - 0.60).abs() < 1e-6);
    assert!(reloaded_routing.invert_move_x);
    assert!(reloaded_routing.invert_look_y);
    assert_eq!(
        reloaded_routing
            .gamepad_bindings
            .get("shoot")
            .map(String::as_str),
        Some("right-trigger")
    );
    assert_eq!(
        reloaded_routing
            .device_assignments
            .get(&InputDeviceId::Gamepad(0)),
        Some(&1)
    );

    let input_map = multi_action_input_map();
    let mut world = empty_world(60);
    let mut backend = MockGamepadBackend::new();
    let mut router = InputRouter::from_settings("gameplay".to_string(), &reloaded_doc, 2);

    // Remapped keyboard jump ("KeyZ") + inverted move X on keyboard -> Player 0.
    router.handle_key_event(&input_map, "KeyZ", true, Some(&mut world), false);
    router.handle_key_event(&input_map, "KeyD", true, Some(&mut world), false);
    assert!(world.player_input(0).held("jump"));
    assert!(
        (world.player_input(0).axis("move")[0] + 1.0).abs() < 1e-4,
        "invert_move_x should flip +D to -1.0"
    );

    // Trigger below threshold (100/255 = 0.39 < 0.60) does not fire remapped "shoot";
    // above threshold (200/255 = 0.78 >= 0.60) fires on Player 1 (since Pad 0 -> Player 1).
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            right_trigger: 100,
            thumb_ry: 32767,
            ..Default::default()
        }),
    );
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert!(!world.player_input(1).held("shoot"));
    assert!(
        (world.player_input(1).axis("look")[1] + 1.0).abs() < 1e-4,
        "invert_look_y should flip +RY to -1.0"
    );

    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            right_trigger: 200,
            ..Default::default()
        }),
    );
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert!(world.player_input(1).held("shoot"));
}

#[test]
fn device_unplug_and_player_swap_reconcile_cleanly_without_stuck_buttons() {
    let input_map = multi_action_input_map();
    let mut world = empty_world(60);
    let mut backend = MockGamepadBackend::new();
    let mut router = InputRouter::new("gameplay".to_string(), InputRoutingSettings::default(), 2);

    // Player 0 holds keyboard "jump" AND Pad 0 "jump" + "shoot" + stick + rumble.
    // Player 1 holds Pad 1 "shoot" + stick.
    router.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_A | XINPUT_X,
            thumb_lx: 32767,
            ..Default::default()
        }),
    );
    backend.set_slot(
        1,
        Some(GamepadSnapshot {
            buttons: XINPUT_X,
            thumb_lx: -32767,
            ..Default::default()
        }),
    );
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    world.queue_rumble(0, 0.9, 0.5, 500);
    router.update_rumble(&mut world, 0.0, &mut backend);
    assert_eq!(backend.current_rumble(0), (0.9, 0.5));

    // Unplug Pad 0:
    // - Player 0's "shoot" must release (Pad 0 was the only source)
    // - Player 0's "jump" must remain held (keyboard Space still holds it!)
    // - Player 0's move axis zeroes
    // - Pad 0's rumble zeroes
    // - Player 1's Pad 1 "shoot" and move axis stay completely untouched!
    backend.disconnect_slot(0);
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);

    assert!(!world.player_input(0).held("shoot"));
    assert!(world.player_input(0).buttons_released.contains("shoot"));
    assert!(world.player_input(0).held("jump"));
    assert_eq!(world.player_input(0).axis("move"), [0.0, 0.0]);
    assert_eq!(backend.current_rumble(0), (0.0, 0.0));
    assert!(router.active_rumble(0).is_none());

    assert!(world.player_input(1).held("shoot"));
    assert!((world.player_input(1).axis("move")[0] + 1.0).abs() < 1e-3);

    // Reconnect Pad 0 with held dodge (XINPUT_B), then swap Pad 0 <-> Pad 1.
    world.step_tick();
    router.handle_key_event(&input_map, "Space", false, Some(&mut world), false);
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_B,
            thumb_lx: 32767,
            ..Default::default()
        }),
    );
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert!(world.player_input(0).held("dodge"));
    assert!(world.player_input(1).held("shoot"));

    router.swap_device_players(
        InputDeviceId::Gamepad(0),
        InputDeviceId::Gamepad(1),
        Some(&mut world),
        &input_map,
        false,
        &mut backend,
    );
    // Neither player has stuck buttons or axes immediately after swap.
    assert!(!world.player_input(0).held("dodge"));
    assert!(!world.player_input(1).held("shoot"));
    assert_eq!(world.player_input(0).axis("move"), [0.0, 0.0]);
    assert_eq!(world.player_input(1).axis("move"), [0.0, 0.0]);

    // Next poll routes Pad 0 -> Player 1 and Pad 1 -> Player 0 cleanly.
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert!(world.player_input(1).held("dodge"));
    assert!((world.player_input(1).axis("move")[0] - 1.0).abs() < 1e-3);
    assert!(world.player_input(0).held("shoot"));
    assert!((world.player_input(0).axis("move")[0] + 1.0).abs() < 1e-3);
}

#[test]
fn rumble_routing_duration_expiration_and_focus_loss_zeroing() {
    let input_map = multi_action_input_map();
    let mut world = empty_world(60);
    let mut backend = MockGamepadBackend::new();
    let mut cfg = InputRoutingSettings::default();
    // Route Player 0 -> Pad 1, Player 1 -> Pad 0 to prove player_index -> assigned slot routing.
    cfg.device_assignments.insert(InputDeviceId::Gamepad(0), 1);
    cfg.device_assignments.insert(InputDeviceId::Gamepad(1), 0);

    let mut router = InputRouter::new("gameplay".to_string(), cfg, 2);
    backend.set_slot(0, Some(GamepadSnapshot::default()));
    backend.set_slot(1, Some(GamepadSnapshot::default()));
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);

    world.queue_rumble(0, 0.75, 0.25, 200);
    world.queue_rumble(1, 0.40, 0.90, 500);
    router.update_rumble(&mut world, 0.0, &mut backend);

    // Player 0 routed to slot 1; Player 1 routed to slot 0.
    assert_eq!(backend.current_rumble(1), (0.75, 0.25));
    assert_eq!(backend.current_rumble(0), (0.40, 0.90));

    // Advance 120ms -> both remain active.
    router.update_rumble(&mut world, 0.12, &mut backend);
    assert_eq!(backend.current_rumble(1), (0.75, 0.25));
    assert_eq!(backend.current_rumble(0), (0.40, 0.90));

    // Advance another 100ms (220ms total) -> slot 1 (200ms) expires to zero, slot 0 stays active.
    router.update_rumble(&mut world, 0.10, &mut backend);
    assert_eq!(backend.current_rumble(1), (0.0, 0.0));
    assert!(router.active_rumble(1).is_none());
    assert_eq!(backend.current_rumble(0), (0.40, 0.90));
    assert!(router.active_rumble(0).is_some());

    // Focus loss zeroes remaining active rumble immediately.
    router.set_window_focused(false, Some(&mut world), false, &mut backend);
    assert_eq!(backend.current_rumble(0), (0.0, 0.0));
    assert!(router.active_rumble(0).is_none());

    // Queued rumble while unfocused or while overlay is open stays zeroed.
    world.queue_rumble(1, 1.0, 1.0, 500);
    router.update_rumble(&mut world, 0.016, &mut backend);
    assert_eq!(backend.current_rumble(0), (0.0, 0.0));

    router.set_window_focused(true, Some(&mut world), false, &mut backend);
    router.set_overlay_open(true, Some(&mut world), false, &mut backend);
    world.queue_rumble(0, 1.0, 1.0, 500);
    router.update_rumble(&mut world, 0.016, &mut backend);
    assert_eq!(backend.current_rumble(1), (0.0, 0.0));
}

#[test]
fn step_clock_supports_1_3_60_240_hz_and_drops_hard_pause_time() {
    let t0 = Instant::now();

    for (hz, frame_count, expected_min_ticks) in [(1u32, 65u64, 1u64), (3, 25, 1), (60, 10, 9)] {
        let mut world = empty_world(hz);
        let fixed_dt = world.clock.fixed_dt;
        let mut clock = StepClock::new_at(t0);
        assert!(
            clock.max_accum_s(fixed_dt) >= (fixed_dt * 4.0).max(0.25) - 1e-9,
            "{hz} Hz accumulator cap must not starve"
        );
        for i in 1..=frame_count {
            let now = t0 + Duration::from_nanos(i * 16_700_000);
            clock.begin_frame(now, false, false, fixed_dt);
            clock.step_ticks(fixed_dt, || world.step_tick());
        }
        assert!(
            world.clock.tick >= expected_min_ticks,
            "{hz} Hz expected >= {expected_min_ticks} ticks, got {}",
            world.clock.tick
        );
    }

    // 240 Hz catch-up cap bounds burst to max_catchup_ticks (4).
    let mut world_240 = empty_world(240);
    let dt_240 = world_240.clock.fixed_dt;
    let mut clock_240 = StepClock::new_at(t0);
    clock_240.advance_dt(0.10, false, false, dt_240);
    let ran = clock_240.step_ticks(dt_240, || world_240.step_tick());
    assert_eq!(ran, 4);
    assert_eq!(world_240.clock.tick, 4);
    assert!(clock_240.accum_s <= dt_240 * 2.0 + 1e-9);

    // 30-second hard pause drops wall time and prevents catch-up burst on resume.
    let mut world_pause = empty_world(60);
    let dt_60 = world_pause.clock.fixed_dt;
    let mut clock_pause = StepClock::new_at(t0);
    clock_pause.begin_frame(t0 + Duration::from_secs(30), true, false, dt_60);
    assert_eq!(clock_pause.accum_s, 0.0);
    clock_pause.begin_frame(t0 + Duration::from_secs(60), false, false, dt_60);
    let burst = clock_pause.step_ticks(dt_60, || world_pause.step_tick());
    assert_eq!(burst, 0);
}

#[test]
fn windows_xinput_backend_polls_without_panic() {
    let mut backend = WindowsXInputBackend::new();
    let slots = backend.poll_slots();
    assert_eq!(slots.len(), 4);
    backend.set_rumble(0, 0.0, 0.0);
}
