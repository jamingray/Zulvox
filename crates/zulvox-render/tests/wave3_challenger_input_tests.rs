use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use zulvox_contract::{InputActionDecl, InputActionKind, InputMapConfig, parse_scene_json};
use zulvox_render::{
    GamepadSnapshot, InputDeviceId, InputRouter, InputRoutingSettings, MockGamepadBackend,
    StepClock, XINPUT_A, XINPUT_X,
};
use zulvox_sim::World;

fn splitscreen_input_map() -> InputMapConfig {
    let mut gameplay = BTreeMap::new();
    gameplay.insert(
        "move".to_string(),
        InputActionDecl {
            kind: InputActionKind::Axis2,
            keys: vec!["KeyW".into(), "KeyA".into(), "KeyS".into(), "KeyD".into()],
            mouse: None,
            gamepad: Some("left-stick".into()),
        },
    );
    gameplay.insert(
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".into()],
            mouse: None,
            gamepad: Some("south".into()),
        },
    );
    gameplay.insert(
        "fire".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["KeyJ".into()],
            mouse: None,
            gamepad: Some("west".into()),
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
        "meta": { "name": "A2Challenger", "space": "3d", "tickRate": tick_rate },
        "entities": []
    });
    World::from_scene(parse_scene_json(&json.to_string()).expect("parse"), None, 1)
}

#[test]
fn a2_challenger_two_controllers_shared_hold_focus_loss_rumble_and_1hz_clock() {
    let input_map = splitscreen_input_map();
    let mut world = empty_world(60);
    let mut backend = MockGamepadBackend::new();

    let mut cfg = InputRoutingSettings::default();
    cfg.device_assignments
        .insert(InputDeviceId::KeyboardMouse, 0);
    cfg.device_assignments.insert(InputDeviceId::Gamepad(0), 0);
    cfg.device_assignments.insert(InputDeviceId::Gamepad(1), 1);

    let mut router = InputRouter::new("gameplay".to_string(), cfg, 2);

    // Two controllers active on splitscreen + shared key/pad hold on Player 0.
    router.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_A,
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

    assert!(world.player_input(0).held("jump"));
    assert!((world.player_input(0).axis("move")[0] - 1.0).abs() < 1e-3);
    assert!(world.player_input(1).held("fire"));
    assert!((world.player_input(1).axis("move")[0] + 1.0).abs() < 1e-3);

    // Release keyboard Space while Pad 0 A remains held -> Player 0 jump must stay held!
    router.handle_key_event(&input_map, "Space", false, Some(&mut world), false);
    assert!(world.player_input(0).held("jump"));
    assert!(!world.player_input(0).buttons_released.contains("jump"));

    // Release Pad 0 A -> jump releases cleanly.
    backend.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: 0,
            thumb_lx: 32767,
            ..Default::default()
        }),
    );
    router.poll_gamepads(&input_map, &mut world, &mut backend, false, false);
    assert!(!world.player_input(0).held("jump"));
    assert!(world.player_input(0).buttons_released.contains("jump"));

    // Start rumble on both controllers, then lose focus -> both must immediately zero!
    world.queue_rumble(0, 0.8, 0.6, 500);
    world.queue_rumble(1, 0.5, 0.9, 500);
    router.update_rumble(&mut world, 0.0, &mut backend);
    assert_eq!(backend.current_rumble(0), (0.8, 0.6));
    assert_eq!(backend.current_rumble(1), (0.5, 0.9));

    router.set_window_focused(false, Some(&mut world), false, &mut backend);
    assert_eq!(backend.current_rumble(0), (0.0, 0.0));
    assert_eq!(backend.current_rumble(1), (0.0, 0.0));
    assert!(router.active_rumble(0).is_none());
    assert!(router.active_rumble(1).is_none());

    // 1 Hz StepClock driven by 16.7ms frames must accumulate past 0.25s and fire ticks at 1 Hz!
    let mut w_1hz = empty_world(1);
    let fixed_dt = w_1hz.clock.fixed_dt;
    assert!((fixed_dt - 1.0).abs() < 1e-6);
    let t0 = Instant::now();
    let mut clock = StepClock::new_at(t0);
    for i in 1..=125u64 {
        let now = t0 + Duration::from_nanos(i * 16_700_000);
        clock.begin_frame(now, false, false, fixed_dt);
        clock.step_ticks(fixed_dt, || w_1hz.step_tick());
    }
    // 125 * 16.7ms = 2.0875s => 2 full ticks at 1 Hz
    assert_eq!(w_1hz.clock.tick, 2);
}
