use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use winit::event::Ime;
use winit::keyboard::{KeyCode, ModifiersState};
use zulvox_contract::{
    InputActionDecl, InputActionKind, InputMapConfig, SCHEMA_VERSION, SettingsDocument, UiDocument,
    UiNode, UiNodeKind, UiStyle, parse_scene_json,
};
use zulvox_net::{CoordinatorState, DisconnectReason};
use zulvox_query::RenderFrameRequest;
use zulvox_render::graphics_ui::{
    OverlayKey, OverlayOutcome, OverlayPage, apply_graphics_overlay_action,
    apply_graphics_overlay_key, build_settings_overlay_doc, graphics_settings_from_scene,
};
use zulvox_render::window::{
    NetWindowConfig, NetWindowMode, WindowRunOptions, WindowRuntimeCore,
    apply_custom_ui_graphics_action, resolve_initial_overlay_state,
};
use zulvox_render::{
    GamepadBackend, GamepadSnapshot, InputDeviceId, InputRoutingSettings, MockGamepadBackend,
    WgpuRenderer, XINPUT_A, XINPUT_X,
};
use zulvox_sim::World;
use zulvox_sim::world::NetSessionCommand;
use zulvox_ui::AccessibilitySettings;

#[derive(Clone, Default)]
struct SharedMockGamepad {
    inner: Arc<Mutex<MockGamepadBackend>>,
}

impl SharedMockGamepad {
    fn new() -> Self {
        Self::default()
    }

    fn set_slot(&self, slot: u8, snap: Option<GamepadSnapshot>) {
        self.inner.lock().unwrap().set_slot(slot, snap);
    }

    fn disconnect_slot(&self, slot: u8) {
        self.inner.lock().unwrap().disconnect_slot(slot);
    }

    fn current_rumble(&self, slot: u8) -> (f32, f32) {
        self.inner.lock().unwrap().current_rumble(slot)
    }
}

impl GamepadBackend for SharedMockGamepad {
    fn poll_slots(&mut self) -> [Option<GamepadSnapshot>; 4] {
        self.inner.lock().unwrap().poll_slots()
    }

    fn set_rumble(&mut self, slot: u8, left_motor: f32, right_motor: f32) {
        self.inner
            .lock()
            .unwrap()
            .set_rumble(slot, left_motor, right_motor);
    }
}

fn test_input_map() -> InputMapConfig {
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
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string()],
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

    let mut menu = BTreeMap::new();
    menu.insert(
        "confirm".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Enter".to_string()],
            mouse: None,
            gamepad: Some("south".to_string()),
        },
    );

    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), gameplay);
    contexts.insert("menu".to_string(), menu);
    InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts,
        action_triggers: BTreeMap::new(),
    }
}

fn empty_world(tick_rate: u32, ui: Option<UiDocument>) -> World {
    let mut scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "M10WindowTest", "space": "3d", "tickRate": tick_rate },
            "entities": []
        })
        .to_string(),
    )
    .expect("parse scene");
    scene.ui = ui;
    World::from_scene(scene, None, 42)
}

fn make_core(
    world: &mut World,
    settings_doc: SettingsDocument,
    opts: WindowRunOptions,
    backend: Box<dyn GamepadBackend>,
    now: Instant,
) -> WindowRuntimeCore {
    let gfx = graphics_settings_from_scene(&world.scene);
    let (overlay_state, _) =
        resolve_initial_overlay_state(world, gfx, &settings_doc, true, true, &opts);
    WindowRuntimeCore::new(
        world,
        None,
        test_input_map(),
        settings_doc,
        overlay_state,
        &opts,
        backend,
        now,
    )
    .expect("init WindowRuntimeCore")
}

#[test]
fn window_core_a2_multi_controller_rumble_unplug_focus_loss_and_settings_refresh() {
    let t0 = Instant::now();
    let mut world = empty_world(60, None);
    let mut routing = InputRoutingSettings {
        stick_deadzone: 0.25,
        ..Default::default()
    };
    routing
        .device_assignments
        .insert(InputDeviceId::KeyboardMouse, 0);
    routing
        .device_assignments
        .insert(InputDeviceId::Gamepad(0), 0);
    routing
        .device_assignments
        .insert(InputDeviceId::Gamepad(1), 1);

    let mut settings_doc = SettingsDocument::default();
    routing.apply_to_settings_document(&mut settings_doc);

    let mock = SharedMockGamepad::new();
    let mut core = make_core(
        &mut world,
        settings_doc,
        WindowRunOptions::default(),
        Box::new(mock.clone()),
        t0,
    );

    // 2 controllers connected + shared keyboard/gamepad hold on Player 0 "jump".
    mock.set_slot(
        0,
        Some(GamepadSnapshot {
            buttons: XINPUT_A | XINPUT_X,
            thumb_lx: 32767,
            ..Default::default()
        }),
    );
    mock.set_slot(
        1,
        Some(GamepadSnapshot {
            buttons: XINPUT_X,
            thumb_lx: -32767,
            ..Default::default()
        }),
    );
    core.input_router
        .handle_key_event(&core.input_map, "Space", true, Some(&mut world), false);
    core.step_simulation_frame(&mut world, t0 + Duration::from_millis(16), 0.016, false);

    assert!(world.player_input(0).held("jump"));
    assert!(world.player_input(0).held("shoot"));
    assert!((world.player_input(0).axis("move")[0] - 1.0).abs() < 1e-3);
    assert!(world.player_input(1).held("shoot"));
    assert!((world.player_input(1).axis("move")[0] + 1.0).abs() < 1e-3);

    // Release keyboard Space while Pad 0 A remains held -> Player 0 "jump" stays held.
    core.input_router
        .handle_key_event(&core.input_map, "Space", false, Some(&mut world), false);
    assert!(world.player_input(0).held("jump"));
    assert_eq!(core.input_router.action_source_count(0, "jump"), 1);

    // Queue active rumble for both players -> routed to slots 0 and 1.
    world.queue_rumble(0, 0.8, 0.4, 150);
    world.queue_rumble(1, 0.3, 0.9, 500);
    core.step_simulation_frame(&mut world, t0 + Duration::from_millis(32), 0.016, false);
    assert_eq!(mock.current_rumble(0), (0.8, 0.4));
    assert_eq!(mock.current_rumble(1), (0.3, 0.9));

    // Unplug Pad 0: releases Player 0 jump/shoot & zeroes slot 0 rumble, leaves Pad 1 untouched.
    mock.disconnect_slot(0);
    core.step_simulation_frame(&mut world, t0 + Duration::from_millis(48), 0.016, false);
    assert!(!world.player_input(0).held("jump"));
    assert!(!world.player_input(0).held("shoot"));
    assert_eq!(world.player_input(0).axis("move"), [0.0, 0.0]);
    assert_eq!(mock.current_rumble(0), (0.0, 0.0));
    assert!(world.player_input(1).held("shoot"));
    assert_eq!(mock.current_rumble(1), (0.3, 0.9));

    // Focus loss zeroes remaining active rumble (slot 1) and releases held actions.
    core.input_router.set_window_focused(
        false,
        Some(&mut world),
        false,
        core.gamepad_backend.as_mut(),
    );
    assert_eq!(mock.current_rumble(1), (0.0, 0.0));
    assert!(!world.player_input(1).held("shoot"));
    assert_eq!(world.player_input(1).axis("move"), [0.0, 0.0]);

    // Regain focus, switch input context, and apply updated settings cleanly.
    core.input_router.set_window_focused(
        true,
        Some(&mut world),
        false,
        core.gamepad_backend.as_mut(),
    );
    world.input.context = "menu".to_string();
    core.overlay_state.input_routing.stick_deadzone = 0.50;
    core.apply_settings(&mut world);
    core.step_simulation_frame(&mut world, t0 + Duration::from_millis(64), 0.016, false);
    assert_eq!(core.input_router.active_input_context, "menu");
    assert!((core.input_router.config.stick_deadzone - 0.50).abs() < 1e-6);

    // Pad 1 at 40% deflection must be filtered out by new 0.50 deadzone.
    mock.set_slot(
        1,
        Some(GamepadSnapshot {
            buttons: XINPUT_A,
            thumb_lx: (0.40 * 32767.0) as i16,
            ..Default::default()
        }),
    );
    core.step_simulation_frame(&mut world, t0 + Duration::from_millis(80), 0.016, false);
    assert_eq!(world.player_input(1).axis("move"), [0.0, 0.0]);
    assert!(
        world.player_input(1).held("confirm"),
        "menu context maps south button to confirm"
    );
}

#[test]
fn window_core_step_clock_supports_1_3_60_240_hz_and_pause_resume_no_burst() {
    for (hz, step_ms, total_frames, expected_min_ticks) in
        [(1u32, 100u64, 12u64, 1u64), (3, 50, 8, 1), (60, 17, 10, 9)]
    {
        let t0 = Instant::now();
        let mut world = empty_world(hz, None);
        let mut core = make_core(
            &mut world,
            SettingsDocument::default(),
            WindowRunOptions::default(),
            Box::new(MockGamepadBackend::new()),
            t0,
        );
        for i in 1..=total_frames {
            let now = t0 + Duration::from_millis(i * step_ms);
            core.step_simulation_frame(&mut world, now, step_ms as f64 / 1000.0, false);
        }
        assert!(
            world.clock.tick >= expected_min_ticks,
            "{hz} Hz expected >= {expected_min_ticks} ticks, got {}",
            world.clock.tick
        );
    }

    // 240 Hz caps catch-up burst per frame cleanly and hard pause drops elapsed wall time.
    let t0 = Instant::now();
    let mut world_240 = empty_world(240, None);
    let mut core_240 = make_core(
        &mut world_240,
        SettingsDocument::default(),
        WindowRunOptions::default(),
        Box::new(MockGamepadBackend::new()),
        t0,
    );
    core_240.step_simulation_frame(&mut world_240, t0 + Duration::from_millis(100), 0.1, false);
    assert_eq!(world_240.clock.tick, 4, "240 Hz catch-up cap is 4 ticks");

    // 30-second pause -> resume produces zero catchup burst.
    world_240.clock.paused = true;
    core_240.step_simulation_frame(&mut world_240, t0 + Duration::from_secs(30), 0.016, false);
    assert_eq!(world_240.clock.tick, 4);
    world_240.clock.paused = false;
    core_240.step_simulation_frame(&mut world_240, t0 + Duration::from_secs(60), 0.016, false);
    assert_eq!(world_240.clock.tick, 4);
}

#[test]
fn window_core_a4_grapheme_editing_ime_and_accessibility_sync_to_ui_pass() {
    let ui_doc = UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "m10_a4_ui".to_string(),
        name: "M10 A4 UI".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(640.0),
                height: Some(360.0),
                ..UiStyle::default()
            },
            children: vec![
                UiNode {
                    id: "txt_name".to_string(),
                    kind: UiNodeKind::TextInput,
                    text: Some(String::new()),
                    max_length: Some(12),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(20.0),
                        width: Some(280.0),
                        height: Some(40.0),
                        font_size: Some(20.0),
                        background: Some("#334155ff".to_string()),
                        color: Some("#64748bff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "btn_ok".to_string(),
                    kind: UiNodeKind::Button,
                    text: Some("OK".to_string()),
                    action: Some("ok".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(80.0),
                        width: Some(100.0),
                        height: Some(36.0),
                        font_size: Some(16.0),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
            ],
            ..UiNode::default()
        },
    };

    let mut settings_doc = SettingsDocument::default();
    let a11y_init = AccessibilitySettings {
        ui_scale_override: Some(1.5),
        high_contrast: true,
        reduced_motion: true,
        focus_ring_visible: true,
    };
    a11y_init.apply_to_settings_doc(&mut settings_doc);

    let mut world = empty_world(60, Some(ui_doc));
    let mut core = make_core(
        &mut world,
        settings_doc,
        WindowRunOptions::default(),
        Box::new(MockGamepadBackend::new()),
        Instant::now(),
    );

    assert!(core.overlay_state.accessibility.high_contrast);
    assert!(core.overlay_state.accessibility.reduced_motion);
    assert!(core.overlay_state.accessibility.focus_ring_visible);
    assert_eq!(core.overlay_state.ui_scale, Some(1.5));

    // Focus TextInput and insert grapheme clusters ("e\u{0301}" + ZWJ "👨‍👩‍👧‍👦")
    core.ui_focus.focused_id = Some("txt_name".to_string());
    core.ui_focus.active_text_input_id = Some("txt_name".to_string());
    core.text_input_mgr.ensure_state("txt_name", "");

    let (c1, _) =
        core.handle_text_input_key(&mut world, KeyCode::KeyE, Some("e\u{0301}"), 640.0, 360.0);
    assert!(c1);
    let (c2, _) = core.handle_text_input_key(&mut world, KeyCode::Space, Some("👨‍👩‍👧‍👦"), 640.0, 360.0);
    assert!(c2);
    assert_eq!(
        world.ui_overrides.texts.get("txt_name").map(String::as_str),
        Some("e\u{0301}👨‍👩‍👧‍👦")
    );

    // Backspace deletes the entire ZWJ emoji cluster atomically, leaving "e\u{0301}".
    let (c3, _) = core.handle_text_input_key(&mut world, KeyCode::Backspace, None, 640.0, 360.0);
    assert!(c3);
    assert_eq!(
        world.ui_overrides.texts.get("txt_name").map(String::as_str),
        Some("e\u{0301}")
    );

    // Home -> Shift+Right selects the whole "e\u{0301}" cluster -> Delete clears it cleanly.
    let _ = core.handle_text_input_key(&mut world, KeyCode::Home, None, 640.0, 360.0);
    core.modifiers = ModifiersState::SHIFT;
    let _ = core.handle_text_input_key(&mut world, KeyCode::ArrowRight, None, 640.0, 360.0);
    core.modifiers = ModifiersState::empty();
    let _ = core.handle_text_input_key(&mut world, KeyCode::Delete, None, 640.0, 360.0);
    assert_eq!(
        world.ui_overrides.texts.get("txt_name").map(String::as_str),
        Some("")
    );

    // IME Preedit -> Commit flow
    let (ime_pre, _) = core.handle_ime_event(
        &mut world,
        &Ime::Preedit("nihon".to_string(), Some((0, 5))),
        640.0,
        360.0,
    );
    assert!(ime_pre);
    assert_eq!(
        core.text_input_mgr
            .get("txt_name")
            .and_then(|s| s.preedit.as_deref()),
        Some("nihon")
    );
    let (ime_com, _) =
        core.handle_ime_event(&mut world, &Ime::Commit("日本".to_string()), 640.0, 360.0);
    assert!(ime_com);
    assert_eq!(
        world.ui_overrides.texts.get("txt_name").map(String::as_str),
        Some("日本")
    );

    // Toggle overlay page to Accessibility & Input, flip High Contrast, persist to SettingsDocument.custom
    let mut dummy_caps = zulvox_contract::GraphicsCapabilities {
        adapter: "Mock".to_string(),
        backend: "Mock".to_string(),
        vendor_id: 0,
        vendor_name: "Mock".to_string(),
        is_nvidia: false,
        dxr_inline_rt: false,
        streamline_interposer: false,
        streamline_bridge_compiled: false,
        dlss_sr_available: false,
        dlss_rr_available: false,
        dlss_fg_available: false,
        reflex_sdk_available: false,
        active_upscaler: "Off".to_string(),
        active_ray_tracing: "Off".to_string(),
        active_low_latency: "Off".to_string(),
        active_frame_gen: "Off".to_string(),
        notes: vec![],
    };
    core.overlay_state.open = true;
    assert_eq!(
        apply_graphics_overlay_action(&mut core.overlay_state, &dummy_caps, "gfx-page-a11y"),
        OverlayOutcome::None
    );
    assert_eq!(core.overlay_state.page, OverlayPage::AccessibilityInput);
    let a11y_doc = build_settings_overlay_doc(&core.overlay_state, &dummy_caps);
    let a11y_json = serde_json::to_string(&a11y_doc).unwrap();
    assert!(a11y_json.contains("ACCESSIBILITY & INPUT ROUTING"));
    assert!(a11y_json.contains("Stick Deadzone"));

    // Custom UI action updates deadzone and accessibility; persists cleanly to SettingsDocument.custom
    assert_eq!(
        apply_custom_ui_graphics_action(&mut core.overlay_state, "ui-input-deadzone:0.35"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(
        apply_graphics_overlay_key(&mut core.overlay_state, &dummy_caps, OverlayKey::Right),
        OverlayOutcome::Changed
    );
    core.overlay_state.open = false;
    core.overlay_state
        .apply_to_settings_document(&mut core.settings_doc);
    let serialized = serde_json::to_string(&core.settings_doc).expect("serialize v3.4.0 settings");
    let roundtrip: SettingsDocument =
        serde_json::from_str(&serialized).expect("deserialize v3.4.0 settings");
    assert!(!AccessibilitySettings::from_settings_doc(&roundtrip).high_contrast);
    assert!(
        (InputRoutingSettings::from_settings_document(&roundtrip).stick_deadzone - 0.35).abs()
            < 1e-6
    );

    // Re-enable high contrast and sync to offscreen WgpuRenderer -> UiPass if GPU is available.
    core.overlay_state.accessibility.high_contrast = true;
    let _ = core.handle_ime_event(
        &mut world,
        &Ime::Preedit("kanji".to_string(), Some((0, 5))),
        640.0,
        360.0,
    );
    dummy_caps.adapter = "Offscreen".to_string();
    if let Ok(mut renderer) = WgpuRenderer::new_offscreen(None) {
        core.sync_ui_pass(&mut renderer, 0.016);
        let frame = renderer
            .render_png(
                &world,
                &RenderFrameRequest {
                    width: Some(640),
                    height: Some(360),
                    ..Default::default()
                },
            )
            .expect("render offscreen PNG with synced TextEditState & AccessibilitySettings");
        assert!(!frame.png_bytes.is_empty());
    }
}

#[test]
fn window_core_n2_session_coordinator_ui_lobby_and_cli_step_loop() {
    // 1. UI-driven lobby: ui-net-host -> ui-net-join -> ui-net-ready -> StartMatch -> step -> ui-net-leave
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "N2WindowSync",
            "space": "3d",
            "tickRate": 60,
            "multiplayer": { "maxPlayers": 2 }
        },
        "entities": [
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.5, 0.0] },
                "components": {
                    "rigidbody": { "kind": "static" },
                    "collider": { "shape": "box", "size": [40.0, 1.0, 40.0] }
                }
            },
            {
                "id": "p0",
                "name": "Player 1",
                "transform": { "position": [0.0, 1.0, 0.0] },
                "components": {
                    "collider": { "shape": "capsule", "radius": 0.4, "height": 1.6 },
                    "controller": { "kind": "character3d", "speed": 6.0, "jump": 7.0, "playerIndex": 0 }
                }
            },
            {
                "id": "p1",
                "name": "Player 2",
                "transform": { "position": [2.0, 1.0, 0.0] },
                "components": {
                    "collider": { "shape": "capsule", "radius": 0.4, "height": 1.6 },
                    "controller": { "kind": "character3d", "speed": 6.0, "jump": 7.0, "playerIndex": 1 }
                }
            }
        ]
    })
    .to_string();

    let t0 = Instant::now();
    let mut w_host = World::from_scene(parse_scene_json(&scene_json).unwrap(), None, 7);
    let mut w_client = World::from_scene(parse_scene_json(&scene_json).unwrap(), None, 7);

    let mut host_core = make_core(
        &mut w_host,
        SettingsDocument::default(),
        WindowRunOptions::default(),
        Box::new(MockGamepadBackend::new()),
        t0,
    );
    host_core.net.default_bind_addr = "127.0.0.1:0".to_string();
    let mut client_core = make_core(
        &mut w_client,
        SettingsDocument::default(),
        WindowRunOptions::default(),
        Box::new(MockGamepadBackend::new()),
        t0,
    );
    client_core.net.default_bind_addr = "127.0.0.1:0".to_string();

    w_host.apply_net_lobby_action("ui-net-host").unwrap();
    assert_eq!(w_host.net_lobby().mode, "offline");
    host_core.step_simulation_frame(&mut w_host, t0 + Duration::from_millis(5), 0.005, false);
    assert_eq!(*host_core.net.state(), CoordinatorState::Hosting);
    assert_eq!(w_host.net_lobby().mode, "hosting");
    let host_addr = host_core.net.coordinator.local_addr().unwrap();

    w_client
        .apply_net_lobby_action(&format!("ui-net-join:{host_addr}"))
        .unwrap();
    for i in 1..=20u64 {
        let now = t0 + Duration::from_millis(5 + i * 5);
        client_core.step_simulation_frame(&mut w_client, now, 0.005, false);
        host_core.step_simulation_frame(&mut w_host, now, 0.005, false);
        std::thread::sleep(Duration::from_millis(1));
        if matches!(client_core.net.state(), CoordinatorState::Lobby { .. })
            && matches!(host_core.net.state(), CoordinatorState::Lobby { .. })
        {
            break;
        }
    }
    assert!(matches!(
        client_core.net.state(),
        CoordinatorState::Lobby { .. }
    ));

    w_client.apply_net_lobby_action("ui-net-ready").unwrap();
    for i in 1..=20u64 {
        let now = t0 + Duration::from_millis(120 + i * 5);
        client_core.step_simulation_frame(&mut w_client, now, 0.005, false);
        host_core.step_simulation_frame(&mut w_host, now, 0.005, false);
        std::thread::sleep(Duration::from_millis(1));
        if host_core.net.coordinator.can_start() {
            break;
        }
    }
    assert!(host_core.net.coordinator.can_start());

    w_host.queue_net_session_command(NetSessionCommand::StartMatch);
    for i in 1..=20u64 {
        let now = t0 + Duration::from_millis(240 + i * 5);
        host_core.step_simulation_frame(&mut w_host, now, 0.005, false);
        client_core.step_simulation_frame(&mut w_client, now, 0.005, false);
        std::thread::sleep(Duration::from_millis(1));
        if host_core.net.is_match_active() && client_core.net.is_match_active() {
            break;
        }
    }
    assert_eq!(*host_core.net.state(), CoordinatorState::Playing);
    assert_eq!(*client_core.net.state(), CoordinatorState::Playing);

    // Hold KeyD on host and advance simulated frames at 60 Hz through SessionCoordinator.
    host_core.input_router.handle_key_event(
        &host_core.input_map,
        "KeyD",
        true,
        Some(&mut w_host),
        true,
    );
    for i in 1..=10u64 {
        let now = t0 + Duration::from_millis(350 + i * 17);
        host_core.step_simulation_frame(&mut w_host, now, 0.017, false);
        client_core.step_simulation_frame(&mut w_client, now, 0.017, false);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(w_host.clock.tick >= 4);
    assert!(w_client.clock.tick >= 2);
    assert!(
        w_host.entities.get("p0").unwrap().transform.position[0] > 0.01,
        "host local input must drive p0 through SessionCoordinator"
    );

    // Graceful leave via ui-net-leave.
    w_client.apply_net_lobby_action("ui-net-leave").unwrap();
    client_core.step_simulation_frame(&mut w_client, t0 + Duration::from_millis(600), 0.016, false);
    assert_eq!(
        *client_core.net.state(),
        CoordinatorState::Disconnected {
            reason: DisconnectReason::LocalLeave
        }
    );

    // 2. CLI NetWindowConfig auto-ready / auto-start path (mirrors zulvox-player --net-host / --net-join)
    let t1 = Instant::now();
    let mut cli_host_world = World::from_scene(parse_scene_json(&scene_json).unwrap(), None, 9);
    let mut cli_join_world = World::from_scene(parse_scene_json(&scene_json).unwrap(), None, 9);

    let host_opts = WindowRunOptions {
        net: Some(NetWindowConfig {
            mode: NetWindowMode::Host {
                bind_addr: "127.0.0.1:0".to_string(),
                players: 2,
            },
            input_delay_frames: 1,
            max_rollback_frames: 8,
            desync_check_interval: 30,
            input_redundancy: 4,
        }),
        ..Default::default()
    };
    let mut cli_host = make_core(
        &mut cli_host_world,
        SettingsDocument::default(),
        host_opts,
        Box::new(MockGamepadBackend::new()),
        t1,
    );
    let cli_host_addr = cli_host.net.coordinator.local_addr().unwrap();

    let join_opts = WindowRunOptions {
        net: Some(NetWindowConfig {
            mode: NetWindowMode::Join {
                bind_addr: "127.0.0.1:0".to_string(),
                peer_addr: cli_host_addr.to_string(),
                local_player: 1,
                players: 2,
            },
            input_delay_frames: 1,
            max_rollback_frames: 8,
            desync_check_interval: 30,
            input_redundancy: 4,
        }),
        ..Default::default()
    };
    let mut cli_join = make_core(
        &mut cli_join_world,
        SettingsDocument::default(),
        join_opts,
        Box::new(MockGamepadBackend::new()),
        t1,
    );

    for i in 1..=30u64 {
        let now = t1 + Duration::from_millis(i * 10);
        cli_join.step_simulation_frame(&mut cli_join_world, now, 0.010, false);
        cli_host.step_simulation_frame(&mut cli_host_world, now, 0.010, false);
        std::thread::sleep(Duration::from_millis(1));
        if cli_host.net.is_match_active() && cli_join.net.is_match_active() {
            break;
        }
    }
    assert_eq!(*cli_host.net.state(), CoordinatorState::Playing);
    assert_eq!(*cli_join.net.state(), CoordinatorState::Playing);
}
