use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use zulvox_contract::{InputActionDecl, InputActionKind, InputMapConfig, parse_scene_json};
use zulvox_net::{
    NetError, NetPacket, NetTransport, PlayerFrameInput, RollbackConfig, RollbackSession,
};
use zulvox_render::window::{
    FrameClockAccumulator, MAX_TICKS_PER_FRAME, NetStepState, WindowInputState, step_net_session,
};
use zulvox_sim::World;

fn platformer_input_map() -> InputMapConfig {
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
        "meta": { "name": "A2Test", "space": "3d", "tickRate": tick_rate },
        "entities": []
    });
    World::from_scene(parse_scene_json(&json.to_string()).expect("parse"), None, 1)
}

#[derive(Default, Clone)]
struct MockNetTransport {
    inbox: Arc<Mutex<VecDeque<(u8, NetPacket)>>>,
    outbox: Arc<Mutex<Vec<(u8, NetPacket)>>>,
}

impl NetTransport for MockNetTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError> {
        self.outbox.lock().unwrap().push((peer_id, packet.clone()));
        Ok(())
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        self.inbox.lock().unwrap().drain(..).collect()
    }
}

#[test]
fn thirty_second_hard_pause_resumes_with_zero_catchup_burst() {
    let mut world = empty_world(60);
    let fixed_dt = world.clock.fixed_dt;
    let t0 = Instant::now();
    let mut clock = FrameClockAccumulator::new_at(t0);

    // Run 4 frames at ~16.7ms each -> 4 ticks.
    for i in 1..=4 {
        let now = t0 + Duration::from_nanos(i * 16_700_000);
        clock.begin_frame(now, false, false, fixed_dt);
        while clock.accum_s >= fixed_dt {
            world.step_tick();
            clock.accum_s -= fixed_dt;
        }
    }
    let tick_before_pause = world.clock.tick;
    assert_eq!(tick_before_pause, 4);

    // Enter hard pause and let 30 seconds elapse (both across paused frames and a long jump).
    world.clock.paused = true;
    let t_pause = t0 + Duration::from_millis(100);
    clock.begin_frame(t_pause, true, false, fixed_dt);
    assert_eq!(clock.accum_s, 0.0);

    // Simulate 30 seconds passing while paused.
    let t_resume = t_pause + Duration::from_secs(30);
    clock.begin_frame(t_resume, true, false, fixed_dt);
    assert_eq!(clock.accum_s, 0.0);
    assert_eq!(world.clock.tick, tick_before_pause);

    // Unpause right before the next frame (even if another 30s elapsed right at unpause).
    world.clock.paused = false;
    let t_first_active = t_resume + Duration::from_secs(30);
    clock.begin_frame(t_first_active, false, false, fixed_dt);
    let mut burst_ticks = 0u32;
    while burst_ticks < MAX_TICKS_PER_FRAME && clock.accum_s >= fixed_dt {
        world.step_tick();
        clock.accum_s -= fixed_dt;
        burst_ticks += 1;
    }
    assert_eq!(burst_ticks, 0, "resume frame must have zero catch-up burst");
    assert_eq!(world.clock.tick, tick_before_pause);

    // Next normal 16.7ms frame resumes single-tick stepping cleanly.
    let t_next = t_first_active + Duration::from_nanos(16_700_000);
    clock.begin_frame(t_next, false, false, fixed_dt);
    let mut stepped = 0u32;
    while stepped < MAX_TICKS_PER_FRAME && clock.accum_s >= fixed_dt {
        world.step_tick();
        clock.accum_s -= fixed_dt;
        stepped += 1;
    }
    assert_eq!(stepped, 1);
    assert_eq!(world.clock.tick, tick_before_pause + 1);
}

#[test]
fn modal_simulation_paused_still_advances_fixed_ticks_while_freezing_sim_time() {
    let mut world = empty_world(60);
    world.set_simulation_paused(true);
    let fixed_dt = world.clock.fixed_dt;
    let t0 = Instant::now();
    let mut clock = FrameClockAccumulator::new_at(t0);

    // Modal simulation_paused is NOT a hard pause (`world.clock.paused == false`).
    let hard_paused = world.clock.paused;
    assert!(!hard_paused);

    for i in 1..=3 {
        let now = t0 + Duration::from_nanos(i * 16_700_000);
        clock.begin_frame(now, hard_paused, false, fixed_dt);
        while clock.accum_s >= fixed_dt {
            world.step_tick();
            clock.accum_s -= fixed_dt;
        }
    }
    assert_eq!(world.clock.tick, 3);
    assert_eq!(world.clock.sim_time, 0.0);
}

#[test]
fn catchup_cap_limits_burst_without_starving_low_hz_fixed_ticks() {
    // 1 Hz session stepped at 60 FPS render cadence must accrue to 1.0s and step!
    let mut world_1hz = empty_world(1);
    let dt_1hz = world_1hz.clock.fixed_dt;
    assert!((dt_1hz - 1.0).abs() < 1e-6);
    let t0 = Instant::now();
    let mut clock_1hz = FrameClockAccumulator::new_at(t0);
    for i in 1..=65 {
        let now = t0 + Duration::from_nanos(i * 16_700_000);
        clock_1hz.begin_frame(now, false, false, dt_1hz);
        while clock_1hz.accum_s >= dt_1hz {
            world_1hz.step_tick();
            clock_1hz.accum_s -= dt_1hz;
        }
    }
    assert_eq!(world_1hz.clock.tick, 1, "1 Hz fixed tick must not starve");

    // 3 Hz session stepped at 60 FPS render cadence.
    let mut world_3hz = empty_world(3);
    let dt_3hz = world_3hz.clock.fixed_dt;
    let mut clock_3hz = FrameClockAccumulator::new_at(t0);
    for i in 1..=25 {
        let now = t0 + Duration::from_nanos(i * 16_700_000);
        clock_3hz.begin_frame(now, false, false, dt_3hz);
        while clock_3hz.accum_s >= dt_3hz {
            world_3hz.step_tick();
            clock_3hz.accum_s -= dt_3hz;
        }
    }
    assert_eq!(world_3hz.clock.tick, 1, "3 Hz fixed tick must not starve");

    // 60 Hz catch-up cap: even if accum_s starts with 20 frames worth of time, at most MAX_TICKS_PER_FRAME run.
    let mut world_60hz = empty_world(60);
    let dt_60hz = world_60hz.clock.fixed_dt;
    let mut clock_60hz = FrameClockAccumulator::new_at(t0);
    clock_60hz.accum_s = dt_60hz * 20.0;
    let mut ticks = 0u32;
    while ticks < MAX_TICKS_PER_FRAME && clock_60hz.accum_s >= dt_60hz {
        world_60hz.step_tick();
        clock_60hz.accum_s -= dt_60hz;
        ticks += 1;
    }
    clock_60hz.clamp_after_cap(dt_60hz, ticks);
    assert_eq!(ticks, MAX_TICKS_PER_FRAME);
    assert!(clock_60hz.accum_s <= dt_60hz * 2.0 + 1e-9);
}

#[test]
fn focus_loss_and_overlay_toggle_clear_all_held_keys_gamepad_and_net_inputs() {
    let input_map = platformer_input_map();
    let mut world = empty_world(60);
    let mut state = WindowInputState::new("gameplay".to_string(), BTreeMap::new(), 1);

    // Hold keyboard move + jump, gamepad shoot + stick, RMB + look delta.
    state.handle_key_event(&input_map, "KeyD", true, Some(&mut world), false);
    state.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    state.apply_gamepad_state(&input_map, 0x4000, [0.5, -0.25], &mut world, false);
    state.rmb_held = true;
    state.pending_look_delta = [48.0, -16.0];

    assert!(world.player_input(0).held("jump"));
    assert!(world.player_input(0).held("shoot"));
    assert_ne!(world.player_input(0).axis("move"), [0.0, 0.0]);
    let net_before = state.sample_local_net_input(&input_map);
    assert_ne!(net_before, PlayerFrameInput::idle());

    // Simulate WindowEvent::Focused(false) reconciliation.
    state.set_window_focused(false, &mut world, false);
    assert!(!state.window_focused);

    assert!(state.pressed_keys.is_empty());
    assert!(state.active_key_actions.is_empty());
    assert_eq!(state.prev_gamepad_buttons, 0);
    assert!(state.active_gamepad_actions.is_empty());
    assert_eq!(state.last_gamepad_move, [0.0, 0.0]);
    assert_eq!(state.prev_gamepad_move, [0.0, 0.0]);
    assert!(!state.rmb_held);
    assert_eq!(state.pending_look_delta, [0.0, 0.0]);

    assert!(!world.player_input(0).held("jump"));
    assert!(!world.player_input(0).held("shoot"));
    assert!(world.player_input(0).buttons_released.contains("jump"));
    assert!(world.player_input(0).buttons_released.contains("shoot"));
    assert_eq!(world.player_input(0).axis("move"), [0.0, 0.0]);
    assert_eq!(world.player_input(0).axis("look"), [0.0, 0.0]);
    assert_eq!(
        state.sample_local_net_input(&input_map),
        PlayerFrameInput::idle()
    );

    // While unfocused, gamepad polling must be ignored without re-applying XInput state.
    state.apply_gamepad_state(&input_map, 0x4000, [0.9, -0.5], &mut world, false);
    assert!(!world.player_input(0).held("shoot"));
    assert_eq!(world.player_input(0).axis("move"), [0.0, 0.0]);
    assert_eq!(state.prev_gamepad_buttons, 0);
    assert_eq!(state.last_gamepad_move, [0.0, 0.0]);

    // Regaining focus resets gamepad tracking and re-enables gamepad input.
    state.set_window_focused(true, &mut world, false);
    assert!(state.window_focused);
    assert_eq!(state.prev_gamepad_buttons, 0);
    assert_eq!(state.last_gamepad_move, [0.0, 0.0]);

    // Also verify networked mode reconciliation clears sample_local_net_input().
    state.handle_key_event(&input_map, "KeyW", true, Some(&mut world), true);
    state.handle_key_event(&input_map, "Space", true, Some(&mut world), true);
    assert_ne!(
        state.sample_local_net_input(&input_map),
        PlayerFrameInput::idle()
    );
    state.reconcile_inputs(&mut world, true);
    assert_eq!(
        state.sample_local_net_input(&input_map),
        PlayerFrameInput::idle()
    );
}

#[test]
fn keyboard_and_gamepad_simultaneous_hold_respects_remaining_source_on_release() {
    let input_map = platformer_input_map();
    let mut world = empty_world(60);
    let mut state = WindowInputState::new("gameplay".to_string(), BTreeMap::new(), 1);

    // 1) Hold Space (kb) AND A/south (0x1000, gamepad), both mapped to "jump".
    state.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    assert!(world.player_input(0).held("jump"));
    state.apply_gamepad_state(&input_map, 0x1000, [0.0, 0.0], &mut world, false);
    assert!(world.player_input(0).held("jump"));

    // Release keyboard Space while gamepad A is still held -> "jump" MUST remain held!
    state.handle_key_event(&input_map, "Space", false, Some(&mut world), false);
    assert!(
        world.player_input(0).held("jump"),
        "releasing keyboard key must not release action still held on gamepad"
    );
    assert!(state.is_action_held(0, "jump"));

    // Release gamepad A -> now "jump" must release!
    state.apply_gamepad_state(&input_map, 0x0000, [0.0, 0.0], &mut world, false);
    assert!(!world.player_input(0).held("jump"));
    assert!(!state.is_action_held(0, "jump"));

    world.step_tick();

    // 2) Reverse order: hold gamepad A, then Space; release gamepad A -> "jump" stays held.
    state.apply_gamepad_state(&input_map, 0x1000, [0.0, 0.0], &mut world, false);
    state.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    assert!(world.player_input(0).held("jump"));

    state.apply_gamepad_state(&input_map, 0x0000, [0.0, 0.0], &mut world, false);
    assert!(
        world.player_input(0).held("jump"),
        "releasing gamepad button must not release action still held on keyboard"
    );

    state.handle_key_event(&input_map, "Space", false, Some(&mut world), false);
    assert!(!world.player_input(0).held("jump"));

    world.step_tick();

    // 3) Multiple keyboard keys mapped to the same action ("Space" + "KeyK" -> "jump").
    state.handle_key_event(&input_map, "Space", true, Some(&mut world), false);
    state.handle_key_event(&input_map, "KeyK", true, Some(&mut world), false);
    state.handle_key_event(&input_map, "Space", false, Some(&mut world), false);
    assert!(
        world.player_input(0).held("jump"),
        "releasing Space while KeyK is held must keep jump held"
    );
    state.handle_key_event(&input_map, "KeyK", false, Some(&mut world), false);
    assert!(!world.player_input(0).held("jump"));
}

#[test]
fn step_net_session_handles_waiting_without_dropping_dt_and_surfaces_timeout() {
    let mut world = empty_world(60);
    let fixed_dt = world.clock.fixed_dt;
    let tx = MockNetTransport::default();
    let cfg = RollbackConfig {
        player_count: 2,
        local_player: 0,
        max_rollback_frames: 2,
        input_delay_frames: 0,
        desync_check_interval: 0,
        input_redundancy: 4,
    };
    let mut sess = RollbackSession::new(cfg, tx.clone(), &world)
        .expect("session")
        .with_max_stall_ticks(3);
    let t0 = Instant::now();
    let mut clock = FrameClockAccumulator::new_at(t0);
    let mut net_state = NetStepState::new_at(t0);

    // 2 ticks advance normally.
    clock.accum_s = fixed_dt * 2.0;
    assert!(step_net_session(
        &mut sess,
        &mut world,
        PlayerFrameInput::idle(),
        16,
        &mut net_state,
        &mut clock,
        fixed_dt,
    ));
    clock.accum_s -= fixed_dt;
    assert!(step_net_session(
        &mut sess,
        &mut world,
        PlayerFrameInput::idle(),
        32,
        &mut net_state,
        &mut clock,
        fixed_dt,
    ));
    clock.accum_s -= fixed_dt;
    assert!(!net_state.net_stalled);

    // 3rd tick stalls (WaitingForRemote): step_net_session returns false and does NOT drop accum_s.
    clock.accum_s = fixed_dt * 1.5;
    assert!(!step_net_session(
        &mut sess,
        &mut world,
        PlayerFrameInput::idle(),
        48,
        &mut net_state,
        &mut clock,
        fixed_dt,
    ));
    assert!(net_state.net_stalled);
    assert!(net_state.net_terminal_error.is_none());
    assert!(
        (clock.accum_s - fixed_dt * 1.5).abs() < 1e-9,
        "WaitingForRemote must not subtract fixed_dt"
    );

    // Deliver remote matching idle inputs -> unblocks cleanly.
    tx.inbox.lock().unwrap().push_back((
        1,
        NetPacket::InputBundle {
            player_index: 1,
            start_tick: 1,
            inputs: vec![PlayerFrameInput::idle(), PlayerFrameInput::idle()],
            ack_tick: 0,
        },
    ));
    assert!(step_net_session(
        &mut sess,
        &mut world,
        PlayerFrameInput::idle(),
        64,
        &mut net_state,
        &mut clock,
        fixed_dt,
    ));
    clock.accum_s -= fixed_dt;
    assert!(!net_state.net_stalled);
    assert!(net_state.net_status_message.is_none());

    // Now silence peer until PeerTimedOut (max_stall_ticks = 3).
    // Currently current_tick = 3, confirmed_tick = 2, so 1 more tick (tick 4) advances,
    // then 3 consecutive stalled calls reach PeerTimedOut.
    assert!(step_net_session(
        &mut sess,
        &mut world,
        PlayerFrameInput::idle(),
        80,
        &mut net_state,
        &mut clock,
        fixed_dt,
    ));
    for ms in [96u64, 112] {
        assert!(!step_net_session(
            &mut sess,
            &mut world,
            PlayerFrameInput::idle(),
            ms,
            &mut net_state,
            &mut clock,
            fixed_dt,
        ));
        assert!(net_state.net_terminal_error.is_none());
    }
    assert!(!step_net_session(
        &mut sess,
        &mut world,
        PlayerFrameInput::idle(),
        128,
        &mut net_state,
        &mut clock,
        fixed_dt,
    ));
    assert!(
        net_state
            .net_terminal_error
            .as_deref()
            .is_some_and(|m| m.contains("timed out")),
        "expected timeout error, got {:?}",
        net_state.net_terminal_error
    );
}
