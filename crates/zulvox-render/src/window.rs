use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use serde_json::json;
use tokio::sync::Mutex;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::monitor::{MonitorHandle, VideoModeHandle};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowAttributes, WindowId};
use zulvox_audio::{
    AdaptiveMusicController, AdaptiveStemState, AdaptiveStemSyncMode, AudioAttenuation,
    AudioBackend, AudioBus, AudioClip, AudioPlayOptions, AudioStreamSource, BusDspConfig,
    CpalAudioBackend, Listener, PlayRequest, ReverbPreset, SidechainDuckConfig, load_audio_file,
    preset_spec, synthesize,
};
use zulvox_contract::storage::StoragePaths;
use zulvox_contract::{
    BuiltinGraphicsOverlayMode, CameraComponent, CameraKind, Component, GraphicsCapabilities,
    GraphicsQualityPreset, GraphicsSettings, InputMapConfig, LowLatencyMode, PresentMode,
    ProjectUiConfig, RayTracingMode, SettingsDocument, SplitScreenConfig, UiNodeKind, UpscalerMode,
    WindowMode,
};
use zulvox_net::{
    BTN_INTERACT, BTN_JUMP, NetTransport, PlayerFrameInput, RollbackConfig, RollbackSession,
    StepOutcome, UdpTransport,
};
use zulvox_sim::{AudioDspCommand, GraphicsCommand, InputCommand, ResolvedAudioZone, World};
use zulvox_ui::{
    UiFocusNavDir, UiFocusState, UiLayoutOptions, UiLayoutResult, hit_test_ui, layout_ui,
    layout_ui_with_options, move_focus,
};

use crate::ui_pass::UiFontLibrary;

use crate::camera::resolve_camera;
use crate::graphics_ui::{
    GraphicsOverlayState, OverlayKey, OverlayOutcome, apply_graphics_overlay_action,
    apply_graphics_overlay_key, build_settings_overlay_doc, compute_effective_ui_scale,
    graphics_settings_from_scene_with_profile, load_project_settings_with_presence,
    load_settings_from_storage, save_project_settings, save_settings_to_storage,
};
use crate::renderer::{RenderError, WgpuRenderer};
use crate::streamline::{
    SL_REFLEX_MARKER_PRESENT_END, SL_REFLEX_MARKER_PRESENT_START,
    SL_REFLEX_MARKER_RENDERSUBMIT_END, SL_REFLEX_MARKER_RENDERSUBMIT_START,
    SL_REFLEX_MARKER_SIMULATION_END, SL_REFLEX_MARKER_SIMULATION_START, StreamlineSwapchain,
};

pub const MAX_TICKS_PER_FRAME: u32 = 8;

/// Fixed-timestep frame accumulator that drops wall time during hard pause
/// (`w.clock.paused || overlay_open || terminal_net_error`), prevents stall bursts,
/// caps catch-up ticks at [`MAX_TICKS_PER_FRAME`], and avoids starving low-Hz (`1..=3` Hz) ticks.
#[derive(Debug, Clone)]
pub struct FrameClockAccumulator {
    pub accum_s: f64,
    pub last_frame: Instant,
    pub was_hard_paused: bool,
}

impl FrameClockAccumulator {
    pub fn new_at(now: Instant) -> Self {
        Self {
            accum_s: 0.0,
            last_frame: now,
            was_hard_paused: false,
        }
    }

    pub fn reset(&mut self, now: Instant) {
        self.accum_s = 0.0;
        self.last_frame = now;
    }

    pub fn begin_frame(
        &mut self,
        now: Instant,
        hard_paused: bool,
        net_stalled: bool,
        fixed_dt: f64,
    ) -> f64 {
        let raw_dt = now.saturating_duration_since(self.last_frame).as_secs_f64();
        self.last_frame = now;
        if hard_paused {
            self.accum_s = 0.0;
            self.was_hard_paused = true;
            return 0.0;
        }
        if self.was_hard_paused {
            self.was_hard_paused = false;
            self.accum_s = 0.0;
            return 0.0;
        }
        if net_stalled {
            self.accum_s = self.accum_s.min(fixed_dt);
            return 0.0;
        }
        let dt = raw_dt.min(fixed_dt.max(0.1));
        self.accum_s = (self.accum_s + dt).min(fixed_dt * MAX_TICKS_PER_FRAME as f64);
        dt
    }

    pub fn clamp_on_net_stall(&mut self, fixed_dt: f64) {
        self.accum_s = self.accum_s.min(fixed_dt * 2.0);
    }

    pub fn clamp_after_cap(&mut self, fixed_dt: f64, ticks_run: u32) {
        if ticks_run >= MAX_TICKS_PER_FRAME {
            self.accum_s = self.accum_s.min(fixed_dt * 2.0);
        }
    }
}

#[derive(Debug, Clone)]
pub struct NetStepState {
    pub net_stalled: bool,
    pub net_status_message: Option<String>,
    pub net_terminal_error: Option<String>,
    pub session_started_at: Instant,
}

impl NetStepState {
    pub fn new_at(now: Instant) -> Self {
        Self {
            net_stalled: false,
            net_status_message: None,
            net_terminal_error: None,
            session_started_at: now,
        }
    }
}

/// Steps one networked rollback tick and handles every [`StepOutcome`] / [`zulvox_net::NetError`]
/// explicitly. Returns `true` if a simulation tick advanced (and `fixed_dt` should be subtracted).
pub fn step_net_session<T: NetTransport>(
    sess: &mut RollbackSession<T>,
    world: &mut World,
    local_inp: PlayerFrameInput,
    now_ms: u64,
    state: &mut NetStepState,
    clock: &mut FrameClockAccumulator,
    fixed_dt: f64,
) -> bool {
    let prev_stalled = state.net_stalled;
    let prev_msg = state.net_status_message.clone();
    let res = sess.advance_tick_at(world, local_inp, now_ms);
    world.sync_net_status(Some(sess.ui_status()));
    match res {
        Ok(StepOutcome::Advanced { .. }) => {
            state.net_stalled = false;
            state.net_status_message = None;
            if prev_stalled {
                world.emit_event(
                    "net-status",
                    Some("net".to_string()),
                    None,
                    json!({ "state": "connected" }),
                );
            }
            true
        }
        Ok(StepOutcome::WaitingForRemote {
            current_tick,
            confirmed_tick,
        }) => {
            state.net_stalled = true;
            let msg = format!(
                "Waiting for remote peers (tick {current_tick}, confirmed {confirmed_tick})"
            );
            state.net_status_message = Some(msg.clone());
            if !prev_stalled || prev_msg.as_deref() != Some(msg.as_str()) {
                tracing::info!("{msg}");
                world.emit_event(
                    "net-status",
                    Some("net".to_string()),
                    None,
                    json!({
                        "state": "waiting",
                        "currentTick": current_tick,
                        "confirmedTick": confirmed_tick,
                        "message": msg,
                    }),
                );
            }
            clock.clamp_on_net_stall(fixed_dt);
            false
        }
        Ok(StepOutcome::ResyncRequired {
            current_tick,
            confirmed_tick,
            missing_from_tick,
            reason,
        }) => {
            state.net_stalled = true;
            let msg = format!(
                "Network resync required from tick {missing_from_tick} (cur={current_tick}, conf={confirmed_tick}): {reason}"
            );
            tracing::warn!("{msg}");
            state.net_status_message = Some(msg.clone());
            state.net_terminal_error = Some(msg.clone());
            clock.accum_s = 0.0;
            if prev_msg.as_deref() != Some(msg.as_str()) {
                world.emit_event(
                    "net-status",
                    Some("net".to_string()),
                    None,
                    json!({
                        "state": "resync_required",
                        "currentTick": current_tick,
                        "confirmedTick": confirmed_tick,
                        "missingFromTick": missing_from_tick,
                        "message": msg,
                    }),
                );
            }
            false
        }
        Ok(StepOutcome::PeerTimedOut {
            current_tick,
            confirmed_tick,
            missing_peers,
        }) => {
            state.net_stalled = true;
            let msg = format!(
                "Network peer timed out (missing={missing_peers:?}, cur={current_tick}, conf={confirmed_tick})"
            );
            tracing::warn!("{msg}");
            state.net_status_message = Some(msg.clone());
            state.net_terminal_error = Some(msg.clone());
            clock.accum_s = 0.0;
            if prev_msg.as_deref() != Some(msg.as_str()) {
                world.emit_event(
                    "net-status",
                    Some("net".to_string()),
                    None,
                    json!({
                        "state": "peer_timed_out",
                        "currentTick": current_tick,
                        "confirmedTick": confirmed_tick,
                        "missingPeers": missing_peers,
                        "message": msg,
                    }),
                );
            }
            false
        }
        Err(err) => {
            state.net_stalled = true;
            let msg = format!("Network rollback error: {err}");
            tracing::error!("{msg}");
            state.net_status_message = Some(msg.clone());
            state.net_terminal_error = Some(msg.clone());
            clock.accum_s = 0.0;
            if prev_msg.as_deref() != Some(msg.as_str()) {
                world.emit_event(
                    "net-status",
                    Some("net".to_string()),
                    None,
                    json!({
                        "state": "error",
                        "message": msg,
                    }),
                );
            }
            false
        }
    }
}

/// Reconcilable window input state with per-action keyboard + gamepad source refcounting.
#[derive(Debug, Clone)]
pub struct WindowInputState {
    pub window_focused: bool,
    pub pressed_keys: BTreeSet<String>,
    pub active_key_actions: BTreeMap<String, (u8, String)>,
    pub input_rebind_overrides: BTreeMap<String, Vec<String>>,
    pub prev_gamepad_buttons: u16,
    pub prev_gamepad_move: [f32; 2],
    pub last_gamepad_move: [f32; 2],
    pub active_gamepad_actions: BTreeMap<u16, String>,
    kb_action_sources: BTreeMap<(u8, String), BTreeSet<String>>,
    gp_action_sources: BTreeMap<(u8, String), BTreeSet<u16>>,
    pub rmb_held: bool,
    pub pending_look_delta: [f64; 2],
    pub active_input_context: String,
    pub local_split_players: u8,
}

impl Default for WindowInputState {
    fn default() -> Self {
        Self {
            window_focused: true,
            pressed_keys: BTreeSet::new(),
            active_key_actions: BTreeMap::new(),
            input_rebind_overrides: BTreeMap::new(),
            prev_gamepad_buttons: 0,
            prev_gamepad_move: [0.0, 0.0],
            last_gamepad_move: [0.0, 0.0],
            active_gamepad_actions: BTreeMap::new(),
            kb_action_sources: BTreeMap::new(),
            gp_action_sources: BTreeMap::new(),
            rmb_held: false,
            pending_look_delta: [0.0, 0.0],
            active_input_context: String::new(),
            local_split_players: 1,
        }
    }
}

impl WindowInputState {
    pub fn new(
        active_input_context: String,
        input_rebind_overrides: BTreeMap<String, Vec<String>>,
        local_split_players: u8,
    ) -> Self {
        Self {
            active_input_context,
            input_rebind_overrides,
            local_split_players: local_split_players.clamp(1, 4),
            ..Self::default()
        }
    }

    fn source_count(&self, player: u8, action: &str) -> usize {
        let key = (player, action.to_string());
        let kb = self.kb_action_sources.get(&key).map_or(0, BTreeSet::len);
        let gp = self.gp_action_sources.get(&key).map_or(0, BTreeSet::len);
        kb + gp
    }

    fn add_kb_source(&mut self, player: u8, action: &str, key_name: &str) -> bool {
        let before = self.source_count(player, action);
        self.kb_action_sources
            .entry((player, action.to_string()))
            .or_default()
            .insert(key_name.to_string());
        before == 0 && self.source_count(player, action) > 0
    }

    fn remove_kb_source(&mut self, player: u8, action: &str, key_name: &str) -> bool {
        let key = (player, action.to_string());
        if let Some(set) = self.kb_action_sources.get_mut(&key) {
            set.remove(key_name);
            if set.is_empty() {
                self.kb_action_sources.remove(&key);
            }
        }
        self.source_count(player, action) == 0
    }

    fn add_gp_source(&mut self, player: u8, action: &str, mask: u16) -> bool {
        let before = self.source_count(player, action);
        self.gp_action_sources
            .entry((player, action.to_string()))
            .or_default()
            .insert(mask);
        before == 0 && self.source_count(player, action) > 0
    }

    fn remove_gp_source(&mut self, player: u8, action: &str, mask: u16) -> bool {
        let key = (player, action.to_string());
        if let Some(set) = self.gp_action_sources.get_mut(&key) {
            set.remove(&mask);
            if set.is_empty() {
                self.gp_action_sources.remove(&key);
            }
        }
        self.source_count(player, action) == 0
    }

    pub fn is_action_held(&self, player: u8, action: &str) -> bool {
        self.source_count(player, action) > 0
    }

    pub fn map_button_action(&self, input_map: &InputMapConfig, key_name: &str) -> Option<String> {
        resolve_button_action(
            input_map,
            &self.active_input_context,
            &self.input_rebind_overrides,
            key_name,
        )
    }

    pub fn map_player_button_action(
        &self,
        input_map: &InputMapConfig,
        net_active: bool,
        key_name: &str,
    ) -> Option<(u8, String)> {
        if self.local_split_players <= 1 || net_active {
            return self.map_button_action(input_map, key_name).map(|a| (0, a));
        }
        match key_name {
            "Space" => Some((0, "jump".to_string())),
            "KeyE" => Some((0, "interact".to_string())),
            "Enter" | "ShiftRight" => Some((1, "jump".to_string())),
            "Slash" | "ControlRight" => Some((1, "interact".to_string())),
            "KeyU" => Some((2, "jump".to_string())),
            "KeyO" => Some((2, "interact".to_string())),
            "Numpad0" => Some((3, "jump".to_string())),
            "NumpadEnter" => Some((3, "interact".to_string())),
            _ => None,
        }
    }

    pub fn local_move_axis(
        &self,
        input_map: &InputMapConfig,
        net_active: bool,
        player_index: u8,
    ) -> [f32; 2] {
        if self.local_split_players <= 1 || net_active {
            let mut x = 0.0_f32;
            let mut y = 0.0_f32;
            let arrow_right_unbound = self.map_button_action(input_map, "ArrowRight").is_none();
            let arrow_left_unbound = self.map_button_action(input_map, "ArrowLeft").is_none();
            let arrow_up_unbound = self.map_button_action(input_map, "ArrowUp").is_none();
            let arrow_down_unbound = self.map_button_action(input_map, "ArrowDown").is_none();
            if self.pressed_keys.contains("KeyD")
                || (arrow_right_unbound && self.pressed_keys.contains("ArrowRight"))
            {
                x += 1.0;
            }
            if self.pressed_keys.contains("KeyA")
                || (arrow_left_unbound && self.pressed_keys.contains("ArrowLeft"))
            {
                x -= 1.0;
            }
            if self.pressed_keys.contains("KeyW")
                || (arrow_up_unbound && self.pressed_keys.contains("ArrowUp"))
            {
                y += 1.0;
            }
            if self.pressed_keys.contains("KeyS")
                || (arrow_down_unbound && self.pressed_keys.contains("ArrowDown"))
            {
                y -= 1.0;
            }
            return [x, y];
        }

        let (up, down, left, right) = match player_index {
            0 => ("KeyW", "KeyS", "KeyA", "KeyD"),
            1 => ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"),
            2 => ("KeyI", "KeyK", "KeyJ", "KeyL"),
            _ => ("Numpad8", "Numpad5", "Numpad4", "Numpad6"),
        };
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        if self.pressed_keys.contains(right) {
            x += 1.0;
        }
        if self.pressed_keys.contains(left) {
            x -= 1.0;
        }
        if self.pressed_keys.contains(up) {
            y += 1.0;
        }
        if self.pressed_keys.contains(down) {
            y -= 1.0;
        }
        [x, y]
    }

    pub fn sample_local_net_input(&self, input_map: &InputMapConfig) -> PlayerFrameInput {
        let mv = self.local_move_axis(input_map, true, 0);
        let mut btns = 0u16;
        if self.pressed_keys.contains("Space") {
            btns |= BTN_JUMP;
        }
        if self.pressed_keys.contains("KeyE") {
            btns |= BTN_INTERACT;
        }
        PlayerFrameInput::from_move_and_buttons(mv, btns)
    }

    pub fn sync_move_axis(&self, input_map: &InputMapConfig, world: &mut World, net_active: bool) {
        if net_active {
            return;
        }
        if self.local_split_players <= 1 {
            let kb = self.local_move_axis(input_map, false, 0);
            let gp = self.last_gamepad_move;
            let axis = [
                (kb[0] + gp[0]).clamp(-1.0, 1.0),
                (kb[1] + gp[1]).clamp(-1.0, 1.0),
            ];
            world.apply_input(InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some(axis),
                frames: None,
            });
        } else {
            for p in 0..self.local_split_players.min(4) {
                let axis = self.local_move_axis(input_map, false, p);
                world.apply_player_input(
                    p,
                    InputCommand {
                        action: "move".to_string(),
                        pressed: None,
                        axis: Some(axis),
                        frames: None,
                    },
                );
            }
        }
    }

    pub fn handle_key_event(
        &mut self,
        input_map: &InputMapConfig,
        key_name: &str,
        pressed: bool,
        mut world: Option<&mut World>,
        net_active: bool,
    ) {
        if pressed {
            if self.pressed_keys.insert(key_name.to_string())
                && let Some((pidx, action)) =
                    self.map_player_button_action(input_map, net_active, key_name)
                && !net_active
            {
                self.active_key_actions
                    .insert(key_name.to_string(), (pidx, action.clone()));
                if self.add_kb_source(pidx, &action, key_name)
                    && let Some(ref mut w) = world
                {
                    w.apply_player_input(
                        pidx,
                        InputCommand {
                            action,
                            pressed: Some(true),
                            axis: None,
                            frames: None,
                        },
                    );
                }
            }
        } else if self.pressed_keys.remove(key_name)
            && let Some((pidx, action)) = self
                .active_key_actions
                .remove(key_name)
                .or_else(|| self.map_player_button_action(input_map, net_active, key_name))
            && !net_active
            && self.remove_kb_source(pidx, &action, key_name)
            && let Some(ref mut w) = world
        {
            w.apply_player_input(
                pidx,
                InputCommand {
                    action,
                    pressed: Some(false),
                    axis: None,
                    frames: None,
                },
            );
        }
        if let Some(w) = world {
            self.sync_move_axis(input_map, w, net_active);
        }
    }

    pub fn set_window_focused(&mut self, focused: bool, world: &mut World, net_active: bool) {
        self.window_focused = focused;
        if !focused {
            self.reconcile_inputs(world, net_active);
        } else {
            self.prev_gamepad_buttons = 0;
            self.last_gamepad_move = [0.0, 0.0];
            self.prev_gamepad_move = [0.0, 0.0];
        }
    }

    pub fn apply_gamepad_state(
        &mut self,
        input_map: &InputMapConfig,
        curr_buttons: u16,
        gp_move: [f32; 2],
        world: &mut World,
        allow_escape_event: bool,
    ) {
        if !self.window_focused {
            self.prev_gamepad_buttons = 0;
            self.last_gamepad_move = [0.0, 0.0];
            self.prev_gamepad_move = [0.0, 0.0];
            return;
        }
        self.last_gamepad_move = gp_move;
        if gp_move != self.prev_gamepad_move {
            self.prev_gamepad_move = gp_move;
            let kb = self.local_move_axis(input_map, false, 0);
            let combined = [
                (kb[0] + gp_move[0]).clamp(-1.0, 1.0),
                (kb[1] + gp_move[1]).clamp(-1.0, 1.0),
            ];
            world.apply_player_input(
                0,
                InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some(combined),
                    frames: None,
                },
            );
        }
        let changed = self.prev_gamepad_buttons ^ curr_buttons;
        self.prev_gamepad_buttons = curr_buttons;
        if changed != 0 {
            if (changed & XINPUT_BACK) != 0
                && (curr_buttons & XINPUT_BACK) != 0
                && allow_escape_event
            {
                world.emit_event("ui-escape", Some("ui".to_string()), None, json!({}));
            }
            for &(mask, binding_name) in GAMEPAD_BUTTON_BINDINGS {
                if (changed & mask) == 0 {
                    continue;
                }
                if (curr_buttons & mask) != 0 {
                    if let Some(action) = resolve_gamepad_button_action(
                        input_map,
                        &self.active_input_context,
                        binding_name,
                    ) {
                        self.active_gamepad_actions.insert(mask, action.clone());
                        if self.add_gp_source(0, &action, mask) {
                            world.apply_player_input(
                                0,
                                InputCommand {
                                    action,
                                    pressed: Some(true),
                                    axis: None,
                                    frames: None,
                                },
                            );
                        }
                    }
                } else if let Some(action) =
                    self.active_gamepad_actions.remove(&mask).or_else(|| {
                        resolve_gamepad_button_action(
                            input_map,
                            &self.active_input_context,
                            binding_name,
                        )
                    })
                    && self.remove_gp_source(0, &action, mask)
                {
                    world.apply_player_input(
                        0,
                        InputCommand {
                            action,
                            pressed: Some(false),
                            axis: None,
                            frames: None,
                        },
                    );
                }
            }
        }
    }

    /// Clears all held keyboard, gamepad, and mouse-look states and emits `pressed: Some(false)`
    /// plus zeroed `"move"`/`"look"` axes to `world` so no inputs stick across focus loss or overlays.
    pub fn reconcile_inputs(&mut self, world: &mut World, net_active: bool) {
        let mut to_release: BTreeSet<(u8, String)> = BTreeSet::new();
        to_release.extend(self.kb_action_sources.keys().cloned());
        to_release.extend(self.gp_action_sources.keys().cloned());
        for (pidx, action) in self.active_key_actions.values() {
            to_release.insert((*pidx, action.clone()));
        }
        for action in self.active_gamepad_actions.values() {
            to_release.insert((0, action.clone()));
        }

        self.pressed_keys.clear();
        self.active_key_actions.clear();
        self.kb_action_sources.clear();
        self.gp_action_sources.clear();
        self.prev_gamepad_buttons = 0;
        self.active_gamepad_actions.clear();
        self.last_gamepad_move = [0.0, 0.0];
        self.prev_gamepad_move = [0.0, 0.0];
        self.rmb_held = false;
        self.pending_look_delta = [0.0, 0.0];

        if !net_active {
            for (pidx, action) in to_release {
                world.apply_player_input(
                    pidx,
                    InputCommand {
                        action,
                        pressed: Some(false),
                        axis: None,
                        frames: None,
                    },
                );
            }
            for p in 0..self.local_split_players.clamp(1, 4) {
                world.apply_player_input(
                    p,
                    InputCommand {
                        action: "move".to_string(),
                        pressed: None,
                        axis: Some([0.0, 0.0]),
                        frames: None,
                    },
                );
            }
            world.apply_input(InputCommand {
                action: "look".to_string(),
                pressed: None,
                axis: Some([0.0, 0.0]),
                frames: None,
            });
        }
    }
}

#[derive(Debug, Clone)]
pub enum NetWindowMode {
    Host {
        bind_addr: String,
        players: u8,
    },
    Join {
        bind_addr: String,
        peer_addr: String,
        local_player: u8,
        players: u8,
    },
}

#[derive(Debug, Clone)]
pub struct NetWindowConfig {
    pub mode: NetWindowMode,
    pub input_delay_frames: u32,
    pub max_rollback_frames: u32,
    pub desync_check_interval: u64,
    pub input_redundancy: u32,
}

#[derive(Debug, Clone)]
pub struct WindowRunOptions {
    pub present_mode: PresentMode,
    pub fps_cap: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub window_mode: Option<WindowMode>,
    pub resizable: Option<bool>,
    pub render_width: Option<u32>,
    pub render_height: Option<u32>,
    pub title: String,
    pub max_frames: Option<u64>,
    pub graphics_preset: Option<GraphicsQualityPreset>,
    pub initial_graphics: Option<GraphicsSettings>,
    pub open_settings_overlay: bool,
    pub builtin_graphics_overlay: BuiltinGraphicsOverlayMode,
    pub split_screen: Option<SplitScreenConfig>,
    pub net: Option<NetWindowConfig>,
    pub storage_paths: Option<StoragePaths>,
}

impl Default for WindowRunOptions {
    fn default() -> Self {
        Self {
            present_mode: PresentMode::Vsync,
            fps_cap: None,
            width: None,
            height: None,
            window_mode: None,
            resizable: None,
            render_width: None,
            render_height: None,
            title: "Zulvox".to_string(),
            max_frames: None,
            graphics_preset: None,
            initial_graphics: None,
            open_settings_overlay: false,
            builtin_graphics_overlay: BuiltinGraphicsOverlayMode::default(),
            split_screen: None,
            net: None,
            storage_paths: None,
        }
    }
}

/// Loads `settings.json` from durable [`StoragePaths`] when provided, falling back to
/// `<project_root>/settings.json` otherwise.
pub fn load_window_settings_with_presence(
    storage_paths: Option<&StoragePaths>,
    project_root: Option<&Path>,
) -> (SettingsDocument, bool) {
    if let Some(paths) = storage_paths {
        match load_settings_from_storage(paths) {
            Ok(res) => return res,
            Err(err) => {
                tracing::error!(
                    error = %err,
                    path = %paths.settings_path().display(),
                    "failed to load settings.json from StoragePaths"
                );
                return (SettingsDocument::default(), false);
            }
        }
    }
    load_project_settings_with_presence(project_root)
}

/// Saves `doc` durably via [`save_settings_to_storage`] when [`StoragePaths`] is provided,
/// falling back to `<project_root>/settings.json` otherwise.
pub fn save_window_settings(
    storage_paths: Option<&StoragePaths>,
    project_root: Option<&Path>,
    doc: &SettingsDocument,
) -> Result<PathBuf, String> {
    if let Some(paths) = storage_paths {
        return save_settings_to_storage(paths, doc);
    }
    save_project_settings(project_root, doc)
}

fn parse_strict_resolution_pair(raw: &str) -> Option<(u32, u32)> {
    let (w_str, h_str) = raw.split_once('x')?;
    if w_str.is_empty()
        || h_str.is_empty()
        || !w_str.bytes().all(|b| b.is_ascii_digit())
        || !h_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let w = w_str.parse::<u32>().ok()?;
    let h = h_str.parse::<u32>().ok()?;
    if (64..=7680).contains(&w) && (64..=4320).contains(&h) {
        Some((w, h))
    } else {
        None
    }
}

/// Applies a declarative custom-UI graphics action (`ui-open-graphics-settings`,
/// `ui-close-graphics-settings`, `ui-graphics-preset:*`, `ui-graphics-rt:*`,
/// `ui-graphics-upscaler:*`, `ui-graphics-ui-scale:*`, `ui-graphics-window-mode:*`,
/// `ui-graphics-resolution:*`, `ui-graphics-render-res:*`, `ui-graphics-save`, `ui-graphics-reset`).
///
/// Returns `Some(outcome)` when `action` matched a graphics action, or `None` otherwise.
pub fn apply_custom_ui_graphics_action(
    state: &mut GraphicsOverlayState,
    action: &str,
) -> Option<OverlayOutcome> {
    match action {
        "ui-open-graphics-settings" => {
            state.open = true;
            state.status_message = None;
            return Some(OverlayOutcome::None);
        }
        "ui-close-graphics-settings" => {
            state.open = false;
            state.status_message = None;
            return Some(OverlayOutcome::Close);
        }
        "ui-graphics-save" => {
            return Some(OverlayOutcome::Save);
        }
        "ui-graphics-reset" => {
            let keep_pm = state.settings.present_mode;
            state.settings = GraphicsSettings::default();
            state.settings.present_mode = keep_pm;
            state.ui_scale = None;
            state.dirty = true;
            state.status_message = Some("Reset to High preset defaults".to_string());
            return Some(OverlayOutcome::Changed);
        }
        _ => {}
    }

    if let Some(preset_s) = action.strip_prefix("ui-graphics-preset:") {
        let preset = match preset_s {
            "low" => GraphicsQualityPreset::Low,
            "medium" => GraphicsQualityPreset::Medium,
            "high" => GraphicsQualityPreset::High,
            "ultra" => GraphicsQualityPreset::Ultra,
            _ => return None,
        };
        let keep_pm = state.settings.present_mode;
        state.settings = GraphicsSettings::from_preset(preset);
        state.settings.present_mode = keep_pm;
        state.dirty = true;
        return Some(OverlayOutcome::Changed);
    }

    if let Some(rt_s) = action.strip_prefix("ui-graphics-rt:") {
        let rt = match rt_s {
            "off" => RayTracingMode::Off,
            "shadows" => RayTracingMode::Shadows,
            "reflections" => RayTracingMode::Reflections,
            "rtx_lighting" => RayTracingMode::RtxLighting,
            "path_tracing" => RayTracingMode::PathTracing,
            _ => return None,
        };
        state.settings.ray_tracing = rt;
        state.settings.quality_preset = GraphicsQualityPreset::Custom;
        state.dirty = true;
        return Some(OverlayOutcome::Changed);
    }

    if let Some(up_s) = action.strip_prefix("ui-graphics-upscaler:") {
        let up = match up_s {
            "off" => UpscalerMode::Off,
            "tsr" => UpscalerMode::Tsr,
            "dlss" => UpscalerMode::Dlss,
            _ => return None,
        };
        state.settings.upscaler = up;
        state.settings.quality_preset = GraphicsQualityPreset::Custom;
        state.dirty = true;
        return Some(OverlayOutcome::Changed);
    }

    if let Some(scale_s) = action.strip_prefix("ui-graphics-ui-scale:") {
        if scale_s == "auto" {
            state.ui_scale = None;
            state.dirty = true;
            return Some(OverlayOutcome::Changed);
        }
        if let Ok(val) = scale_s.parse::<f32>()
            && val.is_finite()
            && (0.5..=4.0).contains(&val)
        {
            state.ui_scale = Some(val);
            state.dirty = true;
            return Some(OverlayOutcome::Changed);
        }
        return None;
    }

    if let Some(mode_s) = action.strip_prefix("ui-graphics-window-mode:") {
        let mode = match mode_s {
            "windowed" => WindowMode::Windowed,
            "windowed_fullscreen" | "borderless_fullscreen" | "borderless" => {
                WindowMode::WindowedFullscreen
            }
            "fullscreen" => WindowMode::Fullscreen,
            _ => return None,
        };
        state.window_mode = mode;
        state.dirty = true;
        return Some(OverlayOutcome::Changed);
    }

    if let Some(res_s) = action.strip_prefix("ui-graphics-resolution:") {
        let (w, h) = parse_strict_resolution_pair(res_s)?;
        state.window_width = w;
        state.window_height = h;
        state.dirty = true;
        return Some(OverlayOutcome::Changed);
    }

    if let Some(rres_s) = action.strip_prefix("ui-graphics-render-res:") {
        if rres_s == "auto" {
            state.settings.render_width = None;
            state.settings.render_height = None;
            state.settings.sync_quality_preset();
            state.dirty = true;
            return Some(OverlayOutcome::Changed);
        }
        let (rw, rh) = parse_strict_resolution_pair(rres_s)?;
        state.settings.render_width = Some(rw);
        state.settings.render_height = Some(rh);
        state.settings.sync_quality_preset();
        state.dirty = true;
        return Some(OverlayOutcome::Changed);
    }

    None
}

fn key_code_name(code: KeyCode) -> Option<&'static str> {
    match code {
        KeyCode::KeyA => Some("KeyA"),
        KeyCode::KeyB => Some("KeyB"),
        KeyCode::KeyC => Some("KeyC"),
        KeyCode::KeyD => Some("KeyD"),
        KeyCode::KeyE => Some("KeyE"),
        KeyCode::KeyF => Some("KeyF"),
        KeyCode::KeyG => Some("KeyG"),
        KeyCode::KeyH => Some("KeyH"),
        KeyCode::KeyI => Some("KeyI"),
        KeyCode::KeyJ => Some("KeyJ"),
        KeyCode::KeyK => Some("KeyK"),
        KeyCode::KeyL => Some("KeyL"),
        KeyCode::KeyM => Some("KeyM"),
        KeyCode::KeyN => Some("KeyN"),
        KeyCode::KeyO => Some("KeyO"),
        KeyCode::KeyP => Some("KeyP"),
        KeyCode::KeyQ => Some("KeyQ"),
        KeyCode::KeyR => Some("KeyR"),
        KeyCode::KeyS => Some("KeyS"),
        KeyCode::KeyT => Some("KeyT"),
        KeyCode::KeyU => Some("KeyU"),
        KeyCode::KeyV => Some("KeyV"),
        KeyCode::KeyW => Some("KeyW"),
        KeyCode::KeyX => Some("KeyX"),
        KeyCode::KeyY => Some("KeyY"),
        KeyCode::KeyZ => Some("KeyZ"),
        KeyCode::Digit0 => Some("Digit0"),
        KeyCode::Digit1 => Some("Digit1"),
        KeyCode::Digit2 => Some("Digit2"),
        KeyCode::Digit3 => Some("Digit3"),
        KeyCode::Digit4 => Some("Digit4"),
        KeyCode::Digit5 => Some("Digit5"),
        KeyCode::Digit6 => Some("Digit6"),
        KeyCode::Digit7 => Some("Digit7"),
        KeyCode::Digit8 => Some("Digit8"),
        KeyCode::Digit9 => Some("Digit9"),
        KeyCode::Tab => Some("Tab"),
        KeyCode::Backspace => Some("Backspace"),
        KeyCode::Minus => Some("Minus"),
        KeyCode::Equal => Some("Equal"),
        KeyCode::ArrowUp => Some("ArrowUp"),
        KeyCode::ArrowDown => Some("ArrowDown"),
        KeyCode::ArrowLeft => Some("ArrowLeft"),
        KeyCode::ArrowRight => Some("ArrowRight"),
        KeyCode::Space => Some("Space"),
        KeyCode::Enter => Some("Enter"),
        KeyCode::ShiftLeft => Some("ShiftLeft"),
        KeyCode::ShiftRight => Some("ShiftRight"),
        KeyCode::ControlLeft => Some("ControlLeft"),
        KeyCode::ControlRight => Some("ControlRight"),
        KeyCode::Slash => Some("Slash"),
        KeyCode::Numpad8 => Some("Numpad8"),
        KeyCode::Numpad4 => Some("Numpad4"),
        KeyCode::Numpad5 => Some("Numpad5"),
        KeyCode::Numpad6 => Some("Numpad6"),
        KeyCode::Numpad0 => Some("Numpad0"),
        KeyCode::NumpadEnter => Some("NumpadEnter"),
        _ => None,
    }
}

const XINPUT_DPAD_UP: u16 = 0x0001;
const XINPUT_DPAD_DOWN: u16 = 0x0002;
const XINPUT_DPAD_LEFT: u16 = 0x0004;
const XINPUT_DPAD_RIGHT: u16 = 0x0008;
const XINPUT_START: u16 = 0x0010;
const XINPUT_BACK: u16 = 0x0020;
const XINPUT_LEFT_SHOULDER: u16 = 0x0100;
const XINPUT_RIGHT_SHOULDER: u16 = 0x0200;
const XINPUT_A: u16 = 0x1000;
const XINPUT_B: u16 = 0x2000;
const XINPUT_X: u16 = 0x4000;
const XINPUT_Y: u16 = 0x8000;
const XINPUT_LEFT_THUMB_DEADZONE: i32 = 7849;

const GAMEPAD_BUTTON_BINDINGS: &[(u16, &str)] = &[
    (XINPUT_A, "south"),
    (XINPUT_X, "west"),
    (XINPUT_B, "east"),
    (XINPUT_Y, "north"),
    (XINPUT_LEFT_SHOULDER, "left-bumper"),
    (XINPUT_RIGHT_SHOULDER, "right-bumper"),
    (XINPUT_START, "start"),
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct GamepadSnapshot {
    buttons: u16,
    thumb_lx: i16,
    thumb_ly: i16,
}

fn xinput_thumb_axis(raw: i16) -> f32 {
    if (raw as i32).abs() <= XINPUT_LEFT_THUMB_DEADZONE {
        0.0
    } else {
        (raw as f32 / 32767.0).clamp(-1.0, 1.0)
    }
}

fn xinput_move_axis(snap: GamepadSnapshot) -> [f32; 2] {
    let mut x = xinput_thumb_axis(snap.thumb_lx);
    let mut y = xinput_thumb_axis(snap.thumb_ly);
    if (snap.buttons & XINPUT_DPAD_RIGHT) != 0 {
        x += 1.0;
    }
    if (snap.buttons & XINPUT_DPAD_LEFT) != 0 {
        x -= 1.0;
    }
    if (snap.buttons & XINPUT_DPAD_UP) != 0 {
        y += 1.0;
    }
    if (snap.buttons & XINPUT_DPAD_DOWN) != 0 {
        y -= 1.0;
    }
    [x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)]
}

fn resolve_button_action(
    input_map: &InputMapConfig,
    active_context: &str,
    rebind_overrides: &BTreeMap<String, Vec<String>>,
    key_name: &str,
) -> Option<String> {
    let ctx_name = if active_context.is_empty() {
        input_map.default_context.as_str()
    } else {
        active_context
    };
    let ctx = input_map
        .contexts
        .get(ctx_name)
        .or_else(|| input_map.contexts.get(&input_map.default_context))?;
    for (action_name, keys) in rebind_overrides {
        if action_name != "move"
            && ctx.contains_key(action_name)
            && keys.iter().any(|k| k == key_name)
        {
            return Some(action_name.clone());
        }
    }
    for (action_name, decl) in ctx {
        if action_name != "move"
            && !rebind_overrides.contains_key(action_name)
            && decl.keys.iter().any(|k| k == key_name)
        {
            return Some(action_name.clone());
        }
    }
    None
}

fn resolve_gamepad_button_action(
    input_map: &InputMapConfig,
    active_context: &str,
    gamepad_binding: &str,
) -> Option<String> {
    let ctx_name = if active_context.is_empty() {
        input_map.default_context.as_str()
    } else {
        active_context
    };
    let ctx = input_map
        .contexts
        .get(ctx_name)
        .or_else(|| input_map.contexts.get(&input_map.default_context))?;
    for (action_name, decl) in ctx {
        if action_name != "move" && decl.gamepad.as_deref() == Some(gamepad_binding) {
            return Some(action_name.clone());
        }
    }
    None
}

#[cfg(target_os = "windows")]
mod xinput {
    use core::ffi::c_void;
    use std::sync::OnceLock;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct XInputGamepad {
        pub w_buttons: u16,
        pub b_left_trigger: u8,
        pub b_right_trigger: u8,
        pub s_thumb_lx: i16,
        pub s_thumb_ly: i16,
        pub s_thumb_rx: i16,
        pub s_thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct XInputState {
        pub dw_packet_number: u32,
        pub gamepad: XInputGamepad,
    }

    type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }

    static XINPUT_GET_STATE: OnceLock<Option<XInputGetStateFn>> = OnceLock::new();

    fn resolve_xinput_get_state() -> Option<XInputGetStateFn> {
        *XINPUT_GET_STATE.get_or_init(|| unsafe {
            for dll in [
                b"xinput1_4.dll\0".as_slice(),
                b"xinput9_1_0.dll\0".as_slice(),
            ] {
                let h = LoadLibraryA(dll.as_ptr());
                if !h.is_null() {
                    let proc = GetProcAddress(h, b"XInputGetState\0".as_ptr());
                    if !proc.is_null() {
                        return Some(core::mem::transmute::<*mut c_void, XInputGetStateFn>(proc));
                    }
                }
            }
            None
        })
    }

    pub fn poll_first_connected() -> Option<super::GamepadSnapshot> {
        let get_state = resolve_xinput_get_state()?;
        for slot in 0..4u32 {
            let mut state = XInputState::default();
            // SAFETY: `state` is properly aligned and initialized for `XInputGetState`.
            let res = unsafe { get_state(slot, &mut state) };
            if res == 0 {
                return Some(super::GamepadSnapshot {
                    buttons: state.gamepad.w_buttons,
                    thumb_lx: state.gamepad.s_thumb_lx,
                    thumb_ly: state.gamepad.s_thumb_ly,
                });
            }
        }
        None
    }
}

/// Picks the best matching `(width, height, refresh_mhz, bit_depth)` video mode index:
/// exact `(target_w, target_h)` wins, otherwise closest Euclidean squared distance, breaking ties
/// by highest refresh rate and bit depth.
pub fn select_best_video_mode_index(
    modes: &[(u32, u32, u32, u16)],
    target_w: u32,
    target_h: u32,
) -> Option<usize> {
    modes
        .iter()
        .enumerate()
        .min_by_key(|&(idx, &(w, h, refresh_mhz, bit_depth))| {
            let dw = w as i64 - target_w as i64;
            let dh = h as i64 - target_h as i64;
            let dist_sq = dw * dw + dh * dh;
            (
                dist_sq,
                std::cmp::Reverse(refresh_mhz),
                std::cmp::Reverse(bit_depth),
                idx,
            )
        })
        .map(|(idx, _)| idx)
}

/// Selects the best matching exclusive fullscreen video mode on `monitor` for `(target_w, target_h)`.
pub fn select_exclusive_video_mode(
    monitor: &MonitorHandle,
    target_w: u32,
    target_h: u32,
) -> Option<VideoModeHandle> {
    let handles: Vec<VideoModeHandle> = monitor.video_modes().collect();
    if handles.is_empty() {
        return None;
    }
    let summary: Vec<(u32, u32, u32, u16)> = handles
        .iter()
        .map(|m| {
            let s = m.size();
            (
                s.width,
                s.height,
                m.refresh_rate_millihertz(),
                m.bit_depth(),
            )
        })
        .collect();
    let best_idx = select_best_video_mode_index(&summary, target_w, target_h)?;
    handles.into_iter().nth(best_idx)
}

fn pick_present_mode(
    requested: PresentMode,
    caps: &wgpu::SurfaceCapabilities,
) -> wgpu::PresentMode {
    let pref: &[wgpu::PresentMode] = match requested {
        PresentMode::Vsync => &[wgpu::PresentMode::Fifo],
        PresentMode::Mailbox => &[
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::AutoNoVsync,
            wgpu::PresentMode::Fifo,
        ],
        PresentMode::Immediate => &[
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::Fifo,
        ],
    };
    pref.iter()
        .copied()
        .find(|m| caps.present_modes.contains(m))
        .unwrap_or(wgpu::PresentMode::Fifo)
}

fn configure_surface_checked(
    device: &wgpu::Device,
    surface: &wgpu::Surface<'_>,
    config: &wgpu::SurfaceConfiguration,
) -> Result<(), wgpu::Error> {
    if config.width == 0 || config.height == 0 {
        return Ok(());
    }
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    surface.configure(device, config);
    match pollster::block_on(scope.pop()) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Configures a `wgpu::Surface` safely without panicking on DXGI/swapchain errors.
/// If exclusive fullscreen fails, falls back once to borderless fullscreen (`Fullscreen::Borderless`).
/// Returns `true` if a fallback to `WindowMode::WindowedFullscreen` occurred.
fn configure_wgpu_surface_with_fallback(
    window: &Window,
    renderer: &mut WgpuRenderer,
    surface: &wgpu::Surface<'_>,
    config: &mut wgpu::SurfaceConfiguration,
    configured: &mut bool,
    applied_mode: WindowMode,
) -> bool {
    if config.width == 0 || config.height == 0 {
        *configured = false;
        return false;
    }
    let _ = renderer.notify_streamline_resize_pre(Some(surface), config.width, config.height);
    match configure_surface_checked(&renderer.device, surface, config) {
        Ok(()) => {
            *configured = true;
            false
        }
        Err(err) => {
            *configured = false;
            tracing::warn!(
                mode = ?applied_mode,
                width = config.width,
                height = config.height,
                error = %err,
                "Surface::configure failed"
            );
            if applied_mode == WindowMode::Fullscreen {
                let monitor = window
                    .current_monitor()
                    .or_else(|| window.primary_monitor())
                    .or_else(|| window.available_monitors().next());
                window.set_fullscreen(Some(Fullscreen::Borderless(monitor)));
                let sz = window.inner_size();
                config.width = sz.width.max(1);
                config.height = sz.height.max(1);
                let _ = renderer.notify_streamline_resize_pre(
                    Some(surface),
                    config.width,
                    config.height,
                );
                match configure_surface_checked(&renderer.device, surface, config) {
                    Ok(()) => {
                        *configured = true;
                        tracing::warn!(
                            width = config.width,
                            height = config.height,
                            "Fell back from exclusive fullscreen to borderless fullscreen"
                        );
                    }
                    Err(fb_err) => {
                        *configured = false;
                        tracing::warn!(
                            error = %fb_err,
                            "Borderless fullscreen fallback Surface::configure also failed"
                        );
                    }
                }
                return true;
            }
            false
        }
    }
}

enum WindowSurfaceBackend {
    Wgpu {
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        configured: bool,
    },
    Streamline {
        swapchain: StreamlineSwapchain,
        final_tex: wgpu::Texture,
        final_view: wgpu::TextureView,
        hudless_tex: wgpu::Texture,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    },
}

struct WindowGpu {
    window: Arc<Window>,
    backend: WindowSurfaceBackend,
    depth_view: wgpu::TextureView,
    renderer: WgpuRenderer,
}

impl WindowGpu {
    fn dims(&self) -> (u32, u32) {
        match &self.backend {
            WindowSurfaceBackend::Wgpu { config, .. } => {
                (config.width.max(1), config.height.max(1))
            }
            WindowSurfaceBackend::Streamline { width, height, .. } => {
                ((*width).max(1), (*height).max(1))
            }
        }
    }

    fn format(&self) -> wgpu::TextureFormat {
        match &self.backend {
            WindowSurfaceBackend::Wgpu { config, .. } => config.format,
            WindowSurfaceBackend::Streamline { format, .. } => *format,
        }
    }

    fn make_sl_offscreen(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::Texture) {
        let w = width.max(1);
        let h = height.max(1);
        let final_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-sl-final"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let final_view = final_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let hudless_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-sl-hudless"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        (final_tex, final_view, hudless_tex)
    }

    fn recreate_depth(&mut self) {
        let (w, h) = self.dims();
        let tex = self
            .renderer
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-window-depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        self.depth_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    }
}

struct PlayApp {
    world: Arc<Mutex<World>>,
    project_root: Option<PathBuf>,
    input_map: InputMapConfig,
    input_state: WindowInputState,
    opts: WindowRunOptions,
    gpu: Option<WindowGpu>,
    cursor_pos: (f32, f32),
    hovered_ui: Option<String>,
    active_ui: Option<String>,
    ui_focus: UiFocusState,
    ui_font_lib: UiFontLibrary,
    dragging_slider_id: Option<String>,
    overlay_state: GraphicsOverlayState,
    overlay_hovered: Option<String>,
    overlay_active: Option<String>,
    settings_doc: SettingsDocument,
    caps_cache: Option<GraphicsCapabilities>,
    was_paused_before_overlay: bool,
    surface_caps: Option<wgpu::SurfaceCapabilities>,
    audio: Arc<dyn AudioBackend>,
    audio_clips: BTreeMap<String, Arc<AudioClip>>,
    event_clips: BTreeMap<String, Arc<AudioClip>>,
    manual_bus_dsp: BTreeMap<AudioBus, BusDspConfig>,
    last_audio_zone: Option<ResolvedAudioZone>,
    last_scene_generation: u64,
    persistent_autoplay_assets: BTreeSet<String>,
    active_adaptive_stem_assets: Vec<String>,
    last_event_seq: u64,
    step_clock: FrameClockAccumulator,
    fps_timer: Instant,
    fps_frames: u32,
    total_rendered: u64,
    init_error: Option<RenderError>,
    net_session: Option<RollbackSession<UdpTransport>>,
    net_step_state: NetStepState,
    mouse_policy: CameraMousePolicy,
    mouse_look_captured: bool,
    window_focused: bool,
    window_scale_factor: f64,
    ui_config: ProjectUiConfig,
    effective_resizable: bool,
    applied_window_mode: WindowMode,
    applied_window_size: (u32, u32),
    pending_windowed_size: Option<(u32, u32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CameraMousePolicy {
    mouse_look_enabled: bool,
    auto_capture_on_start: bool,
    capture_on_click: bool,
}

fn resolve_camera_mouse_policy(
    primary_cam: Option<&CameraComponent>,
    has_look_action: bool,
) -> CameraMousePolicy {
    match primary_cam.map(|c| (c.kind, c.lock_cursor)) {
        Some((CameraKind::FirstPerson, lock)) => CameraMousePolicy {
            mouse_look_enabled: true,
            auto_capture_on_start: lock.unwrap_or(true),
            capture_on_click: lock.unwrap_or(true),
        },
        Some((CameraKind::ThirdPerson | CameraKind::Orbit | CameraKind::Follow, lock)) => {
            CameraMousePolicy {
                mouse_look_enabled: true,
                auto_capture_on_start: false,
                capture_on_click: lock.unwrap_or(true),
            }
        }
        Some((_, lock)) => CameraMousePolicy {
            mouse_look_enabled: has_look_action || lock == Some(true),
            auto_capture_on_start: lock == Some(true),
            capture_on_click: lock == Some(true),
        },
        None => CameraMousePolicy {
            mouse_look_enabled: has_look_action,
            auto_capture_on_start: false,
            capture_on_click: false,
        },
    }
}

fn submit_look_delta_to_world(w: &mut World, pending_look_delta: &mut [f64; 2]) -> bool {
    const MOUSE_PX_PER_UNIT: f64 = 120.0;
    let [dx, dy] = *pending_look_delta;
    *pending_look_delta = [0.0, 0.0];
    if dx.abs() <= 1e-6 && dy.abs() <= 1e-6 {
        return false;
    }
    w.apply_input(InputCommand {
        action: "look_delta".to_string(),
        pressed: None,
        axis: Some([dx as f32, dy as f32]),
        frames: None,
    });
    let lx = (dx / MOUSE_PX_PER_UNIT).clamp(-1.0, 1.0) as f32;
    let ly = (dy / MOUSE_PX_PER_UNIT).clamp(-1.0, 1.0) as f32;
    w.apply_input(InputCommand {
        action: "look".to_string(),
        pressed: None,
        axis: Some([lx, ly]),
        frames: None,
    });
    true
}

fn load_audio_clip(
    project_root: Option<&Path>,
    cache: &mut BTreeMap<String, Arc<AudioClip>>,
    asset_key: &str,
    resolved_rel_path: Option<&str>,
) -> Option<Arc<AudioClip>> {
    if let Some(cached) = cache.get(asset_key) {
        return Some(Arc::clone(cached));
    }
    let rel = resolved_rel_path.unwrap_or(asset_key);
    let loaded = project_root
        .and_then(|root| {
            let full = root.join(rel);
            full.is_file()
                .then(|| load_audio_file(&full).ok())
                .flatten()
        })
        .or_else(|| {
            let preset_name = asset_key.strip_prefix("preset:").unwrap_or(asset_key);
            preset_spec(preset_name, 1).map(|spec| synthesize(&spec))
        })
        .map(Arc::new)?;
    cache.insert(asset_key.to_string(), Arc::clone(&loaded));
    Some(loaded)
}

fn build_event_fallback_clips() -> BTreeMap<String, Arc<AudioClip>> {
    let mut clips = BTreeMap::new();
    for (event_name, preset, seed) in [
        ("key-collected", "pickup", 1u64),
        ("door-unlocked", "unlock", 2u64),
        ("goal-reached", "goal", 3u64),
        ("ui-click", "click", 4u64),
    ] {
        if let Some(spec) = preset_spec(preset, seed) {
            clips.insert(event_name.to_string(), Arc::new(synthesize(&spec)));
        }
    }
    clips
}

struct AutoplayAudio {
    asset: String,
    resolved_path: Option<String>,
    position: Option<[f32; 3]>,
    volume: f32,
    spatial: bool,
    looped: bool,
    max_distance: f32,
    bus: AudioBus,
    attenuation: AudioAttenuation,
    ref_distance: Option<f32>,
    rolloff: Option<f32>,
    loop_start_s: Option<f32>,
    loop_end_s: Option<f32>,
    loop_start_sample: Option<u64>,
    loop_end_sample: Option<u64>,
    persistent: bool,
}

struct AdaptiveStemInit {
    name: String,
    asset: String,
    resolved_path: Option<String>,
    states: BTreeMap<String, f32>,
    sync_mode: AdaptiveStemSyncMode,
    loop_start_s: Option<f32>,
    loop_end_s: Option<f32>,
    loop_start_sample: Option<u64>,
    loop_end_sample: Option<u64>,
}

fn layout_world_ui(
    world: &World,
    vw: f32,
    vh: f32,
    font_lib: &UiFontLibrary,
) -> Option<UiLayoutResult> {
    font_lib.sync_assets(&world.scene.assets);
    let raw_doc = world.scene.ui.as_ref()?;
    let doc = world.apply_ui_overrides(raw_doc);
    let bindings = world.ui_bindings();
    let opts = UiLayoutOptions {
        default_font_asset: world.ui_config.default_font_asset.as_deref(),
        font_metrics: Some(font_lib),
    };
    layout_ui_with_options(&doc, vw, vh, &world.scene.meta.strings, &bindings, &opts).ok()
}

impl PlayApp {
    fn effective_ui_scale(&self) -> f32 {
        let phys_h = self
            .gpu
            .as_ref()
            .map(|g| g.dims().1)
            .unwrap_or(self.overlay_state.window_height.max(1));
        compute_effective_ui_scale(
            phys_h,
            self.window_scale_factor,
            &self.ui_config,
            self.overlay_state.ui_scale,
        )
    }

    fn sync_ui_scale(&mut self) {
        let scale = self.effective_ui_scale();
        let changed = (self.overlay_state.effective_ui_scale - scale).abs() > 1e-4;
        self.overlay_state.effective_ui_scale = scale;
        if let Some(ref mut gpu) = self.gpu {
            gpu.renderer.ui_scale = scale;
        }
        {
            let mut w = self.world.blocking_lock();
            w.ui_scale_override = self.overlay_state.ui_scale;
        }
        if changed && self.overlay_state.open {
            self.refresh_overlay_doc();
        }
    }

    fn logical_viewport_and_cursor(&self) -> Option<(f32, f32, f32, f32)> {
        let gpu = self.gpu.as_ref()?;
        let (w, h) = gpu.dims();
        let scale = self.effective_ui_scale().max(0.5);
        let vw = (w as f32 / scale).max(1.0);
        let vh = (h as f32 / scale).max(1.0);
        let (cx, cy) = (self.cursor_pos.0 / scale, self.cursor_pos.1 / scale);
        Some((vw, vh, cx, cy))
    }

    fn set_mouse_look_captured(&mut self, captured: bool) {
        let can_capture =
            self.mouse_policy.capture_on_click || self.mouse_policy.auto_capture_on_start;
        let want = captured && can_capture && !self.overlay_state.open;
        if want == self.mouse_look_captured {
            self.input_state.pending_look_delta = [0.0, 0.0];
            return;
        }
        self.mouse_look_captured = want;
        self.input_state.pending_look_delta = [0.0, 0.0];
        if let Some(ref gpu) = self.gpu {
            if want {
                let _ = gpu
                    .window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| gpu.window.set_cursor_grab(CursorGrabMode::Confined));
                gpu.window.set_cursor_visible(false);
                self.hovered_ui = None;
                self.active_ui = None;
            } else {
                let _ = gpu.window.set_cursor_grab(CursorGrabMode::None);
                gpu.window.set_cursor_visible(true);
            }
        }
        let mut w = self.world.blocking_lock();
        w.emit_event(
            "mouse-look-state",
            Some("window".to_string()),
            None,
            json!({ "captured": want }),
        );
    }

    fn sync_audio_on_startup(&mut self) {
        self.audio.set_master_volume(self.settings_doc.audio_master);
        self.audio.set_muted(self.settings_doc.audio_muted);
        if let Some(v) = self.settings_doc.audio_music {
            self.audio.set_bus_volume(AudioBus::Music, v);
        }
        if let Some(v) = self.settings_doc.audio_sfx {
            self.audio.set_bus_volume(AudioBus::Sfx, v);
        }
        if let Some(v) = self.settings_doc.audio_ambient {
            self.audio.set_bus_volume(AudioBus::Ambient, v);
        }
        if let Some(v) = self.settings_doc.audio_ui {
            self.audio.set_bus_volume(AudioBus::Ui, v);
        }
        self.sync_scene_audio(false);
    }

    fn sync_scene_audio(&mut self, is_scene_transition: bool) {
        let autoplay_items: Vec<AutoplayAudio> = {
            let w = self.world.blocking_lock();
            w.entities
                .values()
                .filter_map(|ent| match ent.components.get("audio") {
                    Some(Component::Audio(a)) if ent.alive && a.autoplay => Some(AutoplayAudio {
                        asset: a.asset.clone(),
                        resolved_path: w.scene.assets.get(&a.asset).map(|d| d.path.clone()),
                        position: Some(ent.transform.position),
                        volume: a.volume,
                        spatial: a.spatial,
                        looped: a.looped,
                        max_distance: a.range.unwrap_or(20.0),
                        bus: a.bus,
                        attenuation: a.attenuation,
                        ref_distance: a.ref_distance,
                        rolloff: a.rolloff,
                        loop_start_s: a.loop_start_s,
                        loop_end_s: a.loop_end_s,
                        loop_start_sample: a.loop_start_sample,
                        loop_end_sample: a.loop_end_sample,
                        persistent: a.persistent,
                    }),
                    _ => None,
                })
                .collect()
        };
        for item in autoplay_items {
            if is_scene_transition
                && item.persistent
                && self.persistent_autoplay_assets.contains(&item.asset)
            {
                continue;
            }
            if let Some(clip) = load_audio_clip(
                self.project_root.as_deref(),
                &mut self.audio_clips,
                &item.asset,
                item.resolved_path.as_deref(),
            ) {
                if item.persistent {
                    self.persistent_autoplay_assets.insert(item.asset.clone());
                }
                self.audio.play_with_options(
                    PlayRequest {
                        clip,
                        label: item.asset,
                        position: item.position,
                        volume: item.volume,
                        spatial: item.spatial,
                        looped: item.looped,
                        max_distance: item.max_distance,
                    },
                    AudioPlayOptions {
                        bus: item.bus,
                        attenuation: item.attenuation,
                        ref_distance: item.ref_distance.unwrap_or(1.0),
                        rolloff: item.rolloff.unwrap_or(1.0),
                        loop_start_s: item.loop_start_s,
                        loop_end_s: item.loop_end_s,
                        loop_start_sample: item.loop_start_sample,
                        loop_end_sample: item.loop_end_sample,
                        persistent: item.persistent,
                    },
                );
            }
        }
        let adaptive_init = {
            let w = self.world.blocking_lock();
            w.entities
                .values()
                .find_map(|ent| match ent.components.get("adaptiveMusic") {
                    Some(Component::AdaptiveMusic(am))
                        if ent.alive && am.playing && !am.stems.is_empty() =>
                    {
                        let stems: Vec<AdaptiveStemInit> = am
                            .stems
                            .iter()
                            .map(|s| AdaptiveStemInit {
                                name: s.name.clone(),
                                asset: s.asset.clone(),
                                resolved_path: w.scene.assets.get(&s.asset).map(|d| d.path.clone()),
                                states: s.states.clone(),
                                sync_mode: s.sync_mode,
                                loop_start_s: s.loop_start_s,
                                loop_end_s: s.loop_end_s,
                                loop_start_sample: s.loop_start_sample,
                                loop_end_sample: s.loop_end_sample,
                            })
                            .collect();
                        Some((
                            am.bus,
                            am.bpm,
                            am.beats_per_bar,
                            am.crossfade_beats,
                            am.volume,
                            am.active_state.clone(),
                            am.persistent,
                            stems,
                        ))
                    }
                    _ => None,
                })
        };
        if let Some((
            bus,
            bpm,
            beats_per_bar,
            crossfade_beats,
            volume,
            initial_state,
            persistent,
            stems,
        )) = adaptive_init
        {
            let stem_assets: Vec<String> = stems.iter().map(|s| s.asset.clone()).collect();
            if is_scene_transition
                && self.audio.status().adaptive_music_state.is_some()
                && self.active_adaptive_stem_assets == stem_assets
            {
                return;
            }
            if is_scene_transition && self.audio.status().adaptive_music_state.is_some() {
                self.audio.stop_bus(bus);
            }
            let mut stem_states = Vec::new();
            for s in stems {
                let rel = s.resolved_path.as_deref().unwrap_or(&s.asset);
                let full_path = self.project_root.as_ref().map(|r| r.join(rel));
                let opts = AudioPlayOptions {
                    bus,
                    loop_start_s: s.loop_start_s,
                    loop_end_s: s.loop_end_s,
                    loop_start_sample: s.loop_start_sample,
                    loop_end_sample: s.loop_end_sample,
                    persistent,
                    ..AudioPlayOptions::default()
                };
                let voice_id = if let Some(ref p) = full_path
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
                    && let Ok(src) = AudioStreamSource::open_wav(p, true)
                {
                    self.audio
                        .play_stream_with_options(src, &s.name, volume, bus, opts)
                } else if let Some(clip) = load_audio_clip(
                    self.project_root.as_deref(),
                    &mut self.audio_clips,
                    &s.asset,
                    s.resolved_path.as_deref(),
                ) {
                    self.audio.play_with_options(
                        PlayRequest {
                            clip,
                            label: s.name.clone(),
                            position: None,
                            volume,
                            spatial: false,
                            looped: true,
                            max_distance: 20.0,
                        },
                        opts,
                    )
                } else {
                    0
                };
                if voice_id != 0 {
                    stem_states.push(AdaptiveStemState {
                        name: s.name,
                        voice_id,
                        states: s.states,
                        sync_mode: s.sync_mode,
                        ..AdaptiveStemState::default()
                    });
                }
            }
            if !stem_states.is_empty() {
                self.active_adaptive_stem_assets = stem_assets;
                let ctrl = AdaptiveMusicController::new(
                    bpm,
                    beats_per_bar,
                    crossfade_beats,
                    volume,
                    initial_state,
                    stem_states,
                )
                .with_persistent(persistent);
                self.audio.set_adaptive_music(Some(ctrl));
            }
        }
    }

    fn apply_window_mode_and_size(&mut self, mode: WindowMode, width: u32, height: u32) {
        let w = width.clamp(64, 7680);
        let h = height.clamp(64, 4320);
        self.overlay_state.window_mode = mode;
        self.overlay_state.window_width = w;
        self.overlay_state.window_height = h;
        {
            let mut world = self.world.blocking_lock();
            world.sync_display_presentation(mode, w, h);
        }
        let Some(ref gpu) = self.gpu else {
            self.applied_window_mode = mode;
            self.applied_window_size = (w, h);
            return;
        };
        let mode_changed = self.applied_window_mode != mode;
        let size_changed = self.applied_window_size != (w, h);
        match mode {
            WindowMode::Windowed => {
                if mode_changed {
                    gpu.window.set_fullscreen(None);
                    gpu.window.set_resizable(self.effective_resizable);
                }
                if mode_changed || size_changed {
                    let _ = gpu.window.request_inner_size(LogicalSize::new(w, h));
                    self.pending_windowed_size = Some((w, h));
                }
            }
            WindowMode::WindowedFullscreen => {
                self.pending_windowed_size = None;
                if mode_changed {
                    let monitor = gpu
                        .window
                        .current_monitor()
                        .or_else(|| gpu.window.primary_monitor())
                        .or_else(|| gpu.window.available_monitors().next());
                    gpu.window
                        .set_fullscreen(Some(Fullscreen::Borderless(monitor)));
                }
            }
            WindowMode::Fullscreen => {
                self.pending_windowed_size = None;
                if mode_changed || size_changed {
                    let monitor = gpu
                        .window
                        .current_monitor()
                        .or_else(|| gpu.window.primary_monitor())
                        .or_else(|| gpu.window.available_monitors().next());
                    let fs = monitor
                        .as_ref()
                        .and_then(|m| {
                            select_exclusive_video_mode(m, w, h).map(Fullscreen::Exclusive)
                        })
                        .unwrap_or(Fullscreen::Borderless(monitor));
                    gpu.window.set_fullscreen(Some(fs));
                }
            }
        }
        self.applied_window_mode = mode;
        self.applied_window_size = (w, h);
    }

    fn build_overlay_doc_for_mode(
        &self,
        caps: &GraphicsCapabilities,
    ) -> Option<zulvox_contract::UiDocument> {
        if self.overlay_state.open
            || self.opts.builtin_graphics_overlay == BuiltinGraphicsOverlayMode::Button
        {
            Some(build_settings_overlay_doc(&self.overlay_state, caps))
        } else {
            None
        }
    }

    fn sync_world_graphics(&self, caps: Option<GraphicsCapabilities>) {
        let mut w = self.world.blocking_lock();
        w.sync_graphics_presentation(self.overlay_state.settings.clone(), caps);
    }

    fn apply_graphics_to_gpu(&mut self, reconfigure_surface: bool) {
        self.sync_ui_scale();
        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        let gfx = self.overlay_state.settings.clone();
        let is_sl_proxy = matches!(gpu.backend, WindowSurfaceBackend::Streamline { .. });
        let fg_cap = gpu.renderer.streamline_status().dlss_fg_supported;
        gpu.renderer
            .set_frame_gen_mvec_enabled(is_sl_proxy && fg_cap && gfx.frame_gen);
        if is_sl_proxy {
            gpu.renderer.set_dlss_fg_proxy_state(
                fg_cap && gfx.frame_gen && !self.overlay_state.open,
                match &gpu.backend {
                    WindowSurfaceBackend::Streamline { swapchain, .. } => swapchain.last_fg_status,
                    WindowSurfaceBackend::Wgpu { .. } => 0,
                },
            );
        }
        let caps = gpu.renderer.set_graphics_settings(Some(gfx.clone()));
        self.caps_cache = Some(caps.clone());
        let doc = self.build_overlay_doc_for_mode(&caps);
        if let Some(ref mut gpu) = self.gpu {
            gpu.renderer.overlay_doc = doc;
            gpu.renderer.overlay_is_modal = self.overlay_state.open;
        }

        let mut fell_back = false;
        if reconfigure_surface
            && let Some(ref mut gpu) = self.gpu
            && let Some(ref scaps) = self.surface_caps
            && let WindowSurfaceBackend::Wgpu {
                surface,
                config,
                configured,
            } = &mut gpu.backend
        {
            let new_pm = pick_present_mode(gfx.present_mode, scaps);
            let new_latency = if gfx.low_latency == LowLatencyMode::Off {
                2
            } else {
                1
            };
            if config.present_mode != new_pm || config.desired_maximum_frame_latency != new_latency
            {
                config.present_mode = new_pm;
                config.desired_maximum_frame_latency = new_latency;
                fell_back = configure_wgpu_surface_with_fallback(
                    &gpu.window,
                    &mut gpu.renderer,
                    surface,
                    config,
                    configured,
                    self.applied_window_mode,
                );
                if *configured {
                    gpu.recreate_depth();
                }
            }
        }
        if fell_back {
            self.applied_window_mode = WindowMode::WindowedFullscreen;
            self.overlay_state.window_mode = WindowMode::WindowedFullscreen;
            let mut w = self.world.blocking_lock();
            w.sync_display_presentation(
                WindowMode::WindowedFullscreen,
                self.overlay_state.window_width,
                self.overlay_state.window_height,
            );
        }
        self.sync_world_graphics(Some(caps));
    }

    fn refresh_overlay_doc(&mut self) {
        let caps = {
            let Some(ref mut gpu) = self.gpu else {
                return;
            };
            self.caps_cache
                .clone()
                .unwrap_or_else(|| gpu.renderer.graphics_capabilities())
        };
        self.caps_cache = Some(caps.clone());
        let doc = self.build_overlay_doc_for_mode(&caps);
        if let Some(ref mut gpu) = self.gpu {
            gpu.renderer.overlay_doc = doc;
            gpu.renderer.overlay_is_modal = self.overlay_state.open;
        }
        self.sync_world_graphics(Some(caps));
    }

    fn persist_graphics_settings(&mut self) {
        self.settings_doc.graphics = Some(self.overlay_state.settings.clone());
        self.settings_doc.present_mode = self.overlay_state.settings.present_mode;
        self.settings_doc.ui_scale = self.overlay_state.ui_scale;
        self.settings_doc.window_mode = self.overlay_state.window_mode;
        self.settings_doc.width = self.overlay_state.window_width;
        self.settings_doc.height = self.overlay_state.window_height;
        match save_window_settings(
            self.opts.storage_paths.as_ref(),
            self.project_root.as_deref(),
            &self.settings_doc,
        ) {
            Ok(path) => {
                self.overlay_state.dirty = false;
                self.overlay_state.status_message = Some(format!("Saved {}", path.display()));
            }
            Err(err) => {
                self.overlay_state.status_message = Some(format!("Save failed: {err}"));
            }
        }
        self.apply_graphics_to_gpu(true);
    }

    fn apply_queued_graphics_commands(&mut self, commands: Vec<GraphicsCommand>) {
        for cmd in commands {
            match cmd {
                GraphicsCommand::SetPreset(preset) => {
                    let keep_pm = self.overlay_state.settings.present_mode;
                    self.overlay_state.settings = GraphicsSettings::from_preset(preset);
                    self.overlay_state.settings.present_mode = keep_pm;
                    self.overlay_state.dirty = true;
                    self.apply_graphics_to_gpu(true);
                }
                GraphicsCommand::Apply(settings) => {
                    self.overlay_state.settings = settings;
                    self.overlay_state.dirty = true;
                    self.apply_graphics_to_gpu(true);
                }
                GraphicsCommand::SetUiScale(scale) => {
                    self.overlay_state.ui_scale = scale;
                    self.overlay_state.dirty = true;
                    self.apply_graphics_to_gpu(false);
                }
                GraphicsCommand::SetWindowMode(mode) => {
                    let (w, h) = (
                        self.overlay_state.window_width,
                        self.overlay_state.window_height,
                    );
                    self.apply_window_mode_and_size(mode, w, h);
                    self.overlay_state.dirty = true;
                    self.refresh_overlay_doc();
                }
                GraphicsCommand::SetWindowResolution { width, height } => {
                    let mode = self.overlay_state.window_mode;
                    self.apply_window_mode_and_size(mode, width, height);
                    self.overlay_state.dirty = true;
                    self.refresh_overlay_doc();
                }
                GraphicsCommand::SetRenderResolution { width, height } => {
                    match (width, height) {
                        (Some(rw), Some(rh)) => {
                            self.overlay_state.settings.render_width = Some(rw.clamp(64, 7680));
                            self.overlay_state.settings.render_height = Some(rh.clamp(64, 4320));
                        }
                        _ => {
                            self.overlay_state.settings.render_width = None;
                            self.overlay_state.settings.render_height = None;
                        }
                    }
                    self.overlay_state.settings.sync_quality_preset();
                    self.overlay_state.dirty = true;
                    self.apply_graphics_to_gpu(false);
                }
                GraphicsCommand::Save => {
                    self.persist_graphics_settings();
                }
                GraphicsCommand::Reset => {
                    let keep_pm = self.overlay_state.settings.present_mode;
                    self.overlay_state.settings = GraphicsSettings::default();
                    self.overlay_state.settings.present_mode = keep_pm;
                    self.overlay_state.ui_scale = None;
                    self.overlay_state.dirty = true;
                    self.overlay_state.status_message =
                        Some("Reset to High preset defaults".to_string());
                    self.apply_graphics_to_gpu(true);
                }
                GraphicsCommand::OpenOverlay => {
                    if self.opts.builtin_graphics_overlay != BuiltinGraphicsOverlayMode::Disabled {
                        self.set_mouse_look_captured(false);
                        self.reconcile_inputs();
                        if !self.overlay_state.open {
                            let mut w = self.world.blocking_lock();
                            self.was_paused_before_overlay = w.clock.paused;
                            w.was_paused_before_overlay = w.clock.paused;
                            w.builtin_overlay_open = true;
                            w.clock.paused = true;
                        }
                        self.overlay_state.open = true;
                        self.overlay_state.status_message = None;
                        self.step_clock.reset(Instant::now());
                        self.refresh_overlay_doc();
                    }
                }
                GraphicsCommand::CloseOverlay => {
                    if self.overlay_state.open {
                        self.overlay_state.open = false;
                        self.overlay_state.status_message = None;
                        self.reconcile_inputs();
                        let mut w = self.world.blocking_lock();
                        w.builtin_overlay_open = false;
                        if !self.was_paused_before_overlay {
                            w.clock.paused = false;
                        }
                        drop(w);
                        self.step_clock.reset(Instant::now());
                        self.overlay_hovered = None;
                        self.overlay_active = None;
                        self.refresh_overlay_doc();
                    }
                }
            }
        }
    }

    fn reconcile_inputs(&mut self) {
        let mut w = self.world.blocking_lock();
        self.input_state
            .reconcile_inputs(&mut w, self.net_session.is_some());
    }

    fn handle_overlay_outcome(&mut self, outcome: OverlayOutcome, event_loop: &ActiveEventLoop) {
        match outcome {
            OverlayOutcome::None => {
                if self.overlay_state.open {
                    self.reconcile_inputs();
                    self.step_clock.reset(Instant::now());
                    let mut w = self.world.blocking_lock();
                    w.builtin_overlay_open = true;
                    if !w.clock.paused {
                        self.was_paused_before_overlay = false;
                        w.was_paused_before_overlay = false;
                        w.clock.paused = true;
                    }
                }
                self.refresh_overlay_doc();
            }
            OverlayOutcome::Close => {
                self.reconcile_inputs();
                {
                    let mut w = self.world.blocking_lock();
                    w.builtin_overlay_open = false;
                    if !self.was_paused_before_overlay {
                        w.clock.paused = false;
                    }
                }
                self.step_clock.reset(Instant::now());
                self.overlay_hovered = None;
                self.overlay_active = None;
                self.refresh_overlay_doc();
            }
            OverlayOutcome::Changed => {
                if self.overlay_state.window_mode != self.applied_window_mode
                    || (
                        self.overlay_state.window_width,
                        self.overlay_state.window_height,
                    ) != self.applied_window_size
                {
                    self.apply_window_mode_and_size(
                        self.overlay_state.window_mode,
                        self.overlay_state.window_width,
                        self.overlay_state.window_height,
                    );
                }
                self.apply_graphics_to_gpu(true);
            }
            OverlayOutcome::Save => {
                self.persist_graphics_settings();
            }
            OverlayOutcome::Quit => {
                event_loop.exit();
            }
        }
    }

    fn hit_test_overlay(&self) -> Option<(String, Option<String>)> {
        let gpu = self.gpu.as_ref()?;
        let doc = gpu.renderer.overlay_doc.as_ref()?;
        let (vw, vh, cx, cy) = self.logical_viewport_and_cursor()?;
        let empty = BTreeMap::new();
        let layout = layout_ui(doc, vw, vh, &empty, &empty).ok()?;
        let hit = hit_test_ui(&layout, cx, cy)?;
        Some((hit.id.clone(), hit.action.clone()))
    }

    fn update_hover_ui(&mut self) {
        let Some((vw, vh, cx, cy)) = self.logical_viewport_and_cursor() else {
            self.hovered_ui = None;
            self.overlay_hovered = None;
            return;
        };
        let Some(ref gpu) = self.gpu else {
            self.hovered_ui = None;
            self.overlay_hovered = None;
            return;
        };
        self.overlay_hovered = gpu.renderer.overlay_doc.as_ref().and_then(|doc| {
            let empty = BTreeMap::new();
            let layout = layout_ui(doc, vw, vh, &empty, &empty).ok()?;
            hit_test_ui(&layout, cx, cy).map(|n| n.id.clone())
        });
        if self.overlay_state.open {
            self.hovered_ui = None;
            return;
        }
        let w = self.world.blocking_lock();
        self.hovered_ui = layout_world_ui(&w, vw, vh, &self.ui_font_lib)
            .and_then(|layout| hit_test_ui(&layout, cx, cy).map(|n| n.id.clone()));
    }

    fn hit_test_cursor(&self) -> Option<(String, Option<String>)> {
        let (vw, vh, cx, cy) = self.logical_viewport_and_cursor()?;
        let w = self.world.blocking_lock();
        let layout = layout_world_ui(&w, vw, vh, &self.ui_font_lib)?;
        let hit = hit_test_ui(&layout, cx, cy)?;
        Some((hit.id.clone(), hit.action.clone()))
    }

    fn hit_test_open_dropdown(&self) -> Option<(String, Option<String>, usize, String)> {
        let open_id = self.ui_focus.open_dropdown_id.as_deref()?;
        let (vw, vh, cx, cy) = self.logical_viewport_and_cursor()?;
        let w = self.world.blocking_lock();
        let layout = layout_world_ui(&w, vw, vh, &self.ui_font_lib)?;
        let dd = layout
            .nodes
            .iter()
            .find(|n| n.id == open_id && n.kind == UiNodeKind::Dropdown)?;
        if dd.options.is_empty() {
            return None;
        }
        let row_h = (dd.font_size * 1.75).max(26.0);
        let popup_h = row_h * dd.options.len() as f32;
        let popup_y = if dd.y + dd.height + popup_h <= vh {
            dd.y + dd.height + 2.0
        } else {
            (dd.y - popup_h - 2.0).max(0.0)
        };
        if cx >= dd.x && cx <= dd.x + dd.width && cy >= popup_y && cy <= popup_y + popup_h {
            let idx = (((cy - popup_y) / row_h).floor() as usize).min(dd.options.len() - 1);
            return Some((
                dd.id.clone(),
                dd.action.clone(),
                idx,
                dd.options[idx].clone(),
            ));
        }
        None
    }

    fn drain_world_audio_bus_volumes(&mut self) {
        let vols = {
            let mut w = self.world.blocking_lock();
            w.drain_audio_bus_volumes()
        };
        for (bus, vol) in vols {
            self.audio.set_bus_volume(bus, vol);
        }
    }

    fn apply_slider_at_cursor(&mut self, slider_id: &str) {
        let Some((vw, vh, cx, _cy)) = self.logical_viewport_and_cursor() else {
            return;
        };
        let (gfx_cmds, audio_vols) = {
            let mut w = self.world.blocking_lock();
            let Some(layout) = layout_world_ui(&w, vw, vh, &self.ui_font_lib) else {
                return;
            };
            let Some(node) = layout.nodes.iter().find(|n| n.id == slider_id) else {
                return;
            };
            let min = node.min.unwrap_or(0.0);
            let max = node.max.unwrap_or(1.0);
            let span = (max - min).max(1e-6);
            let t = ((cx - node.x) / node.width.max(1.0)).clamp(0.0, 1.0);
            let mut val = min + t * span;
            if let Some(step) = node.step
                && step.is_finite()
                && step > 0.0
            {
                val = (min + ((val - min) / step).round() * step).clamp(min, max);
            }
            let action = node.action.clone();
            let id = node.id.clone();
            w.dispatch_ui_widget_change(&id, action.as_deref(), Some(val), None, None, None, None);
            (w.drain_graphics_commands(), w.drain_audio_bus_volumes())
        };
        if !gfx_cmds.is_empty() {
            self.apply_queued_graphics_commands(gfx_cmds);
        }
        for (bus, vol) in audio_vols {
            self.audio.set_bus_volume(bus, vol);
        }
    }

    fn handle_ui_click(
        &mut self,
        node_id: String,
        action: Option<String>,
        event_loop: &ActiveEventLoop,
    ) {
        let (outcome, gfx_cmds, audio_vols, paused_changed) = {
            let mut w = self.world.blocking_lock();
            let prev_paused = w.clock.paused;
            w.was_paused_before_overlay = self.was_paused_before_overlay;
            w.builtin_overlay_open = self.overlay_state.open;
            let outcome = w.dispatch_ui_click(&node_id, action.as_deref());
            self.was_paused_before_overlay = w.was_paused_before_overlay;
            if outcome.reset_performed {
                self.step_clock.reset(Instant::now());
                self.last_event_seq = w.latest_event_seq();
            }
            let gfx_cmds = w.drain_graphics_commands();
            let audio_vols = w.drain_audio_bus_volumes();
            self.input_state.active_input_context = if w.input.context.is_empty() {
                self.input_map.default_context.clone()
            } else {
                w.input.context.clone()
            };
            (outcome, gfx_cmds, audio_vols, w.clock.paused != prev_paused)
        };
        if paused_changed {
            self.step_clock.reset(Instant::now());
        }
        for (bus, vol) in audio_vols {
            self.audio.set_bus_volume(bus, vol);
        }
        if action.as_deref() == Some("ui-input-rebind-reset") {
            self.input_state.input_rebind_overrides.clear();
            self.settings_doc.input_bindings.clear();
            let _ = save_window_settings(
                self.opts.storage_paths.as_ref(),
                self.project_root.as_deref(),
                &self.settings_doc,
            );
        }
        if action.as_deref() == Some("ui-open-graphics-settings") {
            self.set_mouse_look_captured(false);
            self.reconcile_inputs();
        }
        if !gfx_cmds.is_empty() {
            self.apply_queued_graphics_commands(gfx_cmds);
        }
        if let Some(ref act) = action
            && act == "ui-close-graphics-settings"
        {
            self.handle_overlay_outcome(OverlayOutcome::Close, event_loop);
        }
        if outcome.reset_performed
            && let Some(clip) = self.event_clips.get("ui-click")
        {
            self.audio.play_with_options(
                PlayRequest {
                    clip: Arc::clone(clip),
                    label: "ui-click".to_string(),
                    position: None,
                    volume: 0.7,
                    spatial: false,
                    looped: false,
                    max_distance: 20.0,
                },
                AudioPlayOptions {
                    bus: AudioBus::Ui,
                    ..AudioPlayOptions::default()
                },
            );
        }
    }

    fn render_tick(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        if let Some(cap) = self.opts.fps_cap
            && cap > 0
        {
            let target = Duration::from_secs_f64(1.0 / cap as f64);
            let elapsed = now.duration_since(self.step_clock.last_frame);
            if elapsed < target {
                std::thread::sleep(target - elapsed);
            }
        }
        let now = Instant::now();
        let ui_dt_s = now
            .saturating_duration_since(self.step_clock.last_frame)
            .as_secs_f64()
            .min(0.1);
        let frame_dt = ui_dt_s;

        #[cfg(target_os = "windows")]
        let polled_gamepad = if self.window_focused
            && !self.overlay_state.open
            && self.net_session.is_none()
            && self.input_state.local_split_players <= 1
        {
            xinput::poll_first_connected()
        } else {
            None
        };
        #[cfg(not(target_os = "windows"))]
        let polled_gamepad: Option<GamepadSnapshot> = None;

        let (
            alpha,
            tick_rate,
            tick,
            listener,
            new_events,
            cues,
            gfx_cmds,
            audio_vols,
            audio_dsp_cmds,
            audio_zone,
            scene_generation,
            pending_ui_focus,
        ) = {
            let mut w = self.world.blocking_lock();
            self.input_state.active_input_context = if w.input.context.is_empty() {
                self.input_map.default_context.clone()
            } else {
                w.input.context.clone()
            };
            if self.window_focused
                && !self.overlay_state.open
                && self.net_session.is_none()
                && self.input_state.local_split_players <= 1
            {
                let (curr_buttons, gp_move) = match polled_gamepad {
                    Some(snap) => (snap.buttons, xinput_move_axis(snap)),
                    None => (0u16, [0.0, 0.0]),
                };
                self.input_state.apply_gamepad_state(
                    &self.input_map,
                    curr_buttons,
                    gp_move,
                    &mut w,
                    self.opts.builtin_graphics_overlay == BuiltinGraphicsOverlayMode::Disabled,
                );
            }
            let gfx_cmds = w.drain_graphics_commands();
            let audio_vols = w.drain_audio_bus_volumes();
            let _rumble_cmds = w.drain_rumble_commands();
            let fixed_dt = w.clock.fixed_dt;
            let hard_paused = w.clock.paused
                || self.overlay_state.open
                || self.net_step_state.net_terminal_error.is_some();
            let _ = self.step_clock.begin_frame(
                now,
                hard_paused,
                self.net_step_state.net_stalled,
                fixed_dt,
            );
            if !hard_paused {
                let mut applied_look = false;
                if self.mouse_policy.mouse_look_enabled && self.step_clock.accum_s >= fixed_dt {
                    applied_look = submit_look_delta_to_world(
                        &mut w,
                        &mut self.input_state.pending_look_delta,
                    );
                }
                let mut ticks_this_frame = 0u32;
                while ticks_this_frame < MAX_TICKS_PER_FRAME && self.step_clock.accum_s >= fixed_dt
                {
                    if self.net_session.is_some() {
                        let local_inp = self.input_state.sample_local_net_input(&self.input_map);
                        let now_ms = now
                            .saturating_duration_since(self.net_step_state.session_started_at)
                            .as_millis() as u64;
                        if let Some(ref mut net_sess) = self.net_session
                            && !step_net_session(
                                net_sess,
                                &mut w,
                                local_inp,
                                now_ms,
                                &mut self.net_step_state,
                                &mut self.step_clock,
                                fixed_dt,
                            )
                        {
                            break;
                        }
                    } else {
                        w.step_tick();
                    }
                    if applied_look {
                        w.apply_input(InputCommand {
                            action: "look".to_string(),
                            pressed: None,
                            axis: Some([0.0, 0.0]),
                            frames: None,
                        });
                        applied_look = false;
                    }
                    self.step_clock.accum_s -= fixed_dt;
                    ticks_this_frame += 1;
                }
                self.step_clock.clamp_after_cap(fixed_dt, ticks_this_frame);
            }
            self.input_state.active_input_context = if w.input.context.is_empty() {
                self.input_map.default_context.clone()
            } else {
                w.input.context.clone()
            };
            let audio_dsp_cmds: Vec<(AudioDspCommand, Option<String>)> = w
                .drain_audio_dsp_commands()
                .into_iter()
                .map(|cmd| {
                    let resolved = match &cmd {
                        AudioDspCommand::PlayMusic { asset, .. } => {
                            w.scene.assets.get(asset).map(|d| d.path.clone())
                        }
                        _ => None,
                    };
                    (cmd, resolved)
                })
                .collect();
            let scene_generation = w.scene_generation;
            let pending_ui_focus = w.take_pending_ui_focus();
            let alpha = (self.step_clock.accum_s / fixed_dt).clamp(0.0, 1.0) as f32;
            let (vw, vh) = match self.gpu {
                Some(ref gpu) => gpu.dims(),
                None => (
                    self.overlay_state.window_width.max(1),
                    self.overlay_state.window_height.max(1),
                ),
            };
            let cam = resolve_camera(&w, vw, vh, alpha, None);
            let right = cam
                .forward
                .cross(Vec3::from_array(cam.basis.up))
                .normalize_or(Vec3::X);
            let listener = Listener {
                position: cam.basis.eye,
                right: right.to_array(),
            };
            let new_events = w.events_since(self.last_event_seq, None, 256);
            if let Some(last) = new_events.last() {
                self.last_event_seq = last.seq;
            }
            let cues: Vec<(zulvox_sim::AudioCue, Option<String>)> = w
                .drain_audio_cues()
                .into_iter()
                .map(|cue| {
                    let resolved = w.scene.assets.get(&cue.asset).map(|d| d.path.clone());
                    (cue, resolved)
                })
                .collect();
            let audio_zone = w.evaluate_audio_zone(listener.position);
            (
                alpha,
                w.clock.tick_rate,
                w.clock.tick,
                listener,
                new_events,
                cues,
                gfx_cmds,
                audio_vols,
                audio_dsp_cmds,
                audio_zone,
                scene_generation,
                pending_ui_focus,
            )
        };
        if let Some(focus_req) = pending_ui_focus {
            if self.ui_focus.open_dropdown_id != focus_req {
                self.ui_focus.open_dropdown_id = None;
            }
            if self.ui_focus.active_text_input_id != focus_req {
                self.ui_focus.active_text_input_id = None;
            }
            self.ui_focus.focused_id = focus_req;
        }
        if scene_generation != self.last_scene_generation {
            self.last_scene_generation = scene_generation;
            self.audio.stop_non_persistent();
            if self.audio.status().adaptive_music_state.is_none() {
                self.active_adaptive_stem_assets.clear();
            }
            self.sync_scene_audio(true);
        }
        if !gfx_cmds.is_empty() {
            self.apply_queued_graphics_commands(gfx_cmds);
        }
        for (bus, vol) in audio_vols {
            self.audio.set_bus_volume(bus, vol);
        }
        for (cmd, resolved_path) in audio_dsp_cmds {
            match cmd {
                AudioDspCommand::SetMusicState { state } => {
                    self.audio.set_adaptive_music_state(&state);
                }
                AudioDspCommand::SetBusFilter {
                    bus,
                    low_pass_hz,
                    high_pass_hz,
                } => {
                    let entry = self.manual_bus_dsp.entry(bus).or_default();
                    entry.low_pass_hz = low_pass_hz;
                    entry.high_pass_hz = high_pass_hz;
                    self.audio.set_bus_dsp(bus, *entry);
                }
                AudioDspCommand::SetBusReverb { bus, preset, wet } => {
                    let entry = self.manual_bus_dsp.entry(bus).or_default();
                    entry.reverb_preset = preset;
                    entry.reverb_wet = wet;
                    self.audio.set_bus_dsp(bus, *entry);
                }
                AudioDspCommand::SetBusDucking {
                    source_bus,
                    target_bus,
                    duck_gain,
                    attack_ms,
                    release_ms,
                    threshold,
                } => {
                    self.audio.set_sidechain_duck(SidechainDuckConfig {
                        source_bus,
                        target_bus,
                        duck_gain,
                        attack_ms,
                        release_ms,
                        threshold,
                    });
                }
                AudioDspCommand::PlayMusic {
                    asset,
                    bus,
                    volume,
                    looped,
                    loop_start_s,
                    loop_end_s,
                    persistent,
                } => {
                    let rel = resolved_path.as_deref().unwrap_or(&asset);
                    let full_path = self.project_root.as_ref().map(|r| r.join(rel));
                    let opts = AudioPlayOptions {
                        bus,
                        loop_start_s,
                        loop_end_s,
                        persistent,
                        ..AudioPlayOptions::default()
                    };
                    if persistent {
                        self.persistent_autoplay_assets.insert(asset.clone());
                    }
                    if let Some(ref p) = full_path
                        && p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
                        && let Ok(src) = AudioStreamSource::open_wav(p, looped)
                    {
                        self.audio
                            .play_stream_with_options(src, &asset, volume, bus, opts);
                    } else if let Some(clip) = load_audio_clip(
                        self.project_root.as_deref(),
                        &mut self.audio_clips,
                        &asset,
                        resolved_path.as_deref(),
                    ) {
                        self.audio.play_with_options(
                            PlayRequest {
                                clip,
                                label: asset,
                                position: None,
                                volume,
                                spatial: false,
                                looped,
                                max_distance: 20.0,
                            },
                            opts,
                        );
                    }
                }
                AudioDspCommand::StopBus { bus } => {
                    self.audio.stop_bus(bus);
                    if bus == AudioBus::Music {
                        self.persistent_autoplay_assets.clear();
                        self.active_adaptive_stem_assets.clear();
                    }
                }
                AudioDspCommand::RestartStem { stem } => {
                    self.audio.restart_adaptive_stem(&stem);
                }
            }
        }
        let zone_changed = self.last_audio_zone != Some(audio_zone);
        if zone_changed {
            self.last_audio_zone = Some(audio_zone);
            if audio_zone.weight > 0.0 {
                let zone_cfg = BusDspConfig {
                    low_pass_hz: audio_zone.low_pass_hz,
                    high_pass_hz: audio_zone.high_pass_hz,
                    reverb_preset: audio_zone.reverb_preset,
                    reverb_wet: audio_zone.reverb_wet,
                };
                self.audio.set_bus_dsp(AudioBus::Sfx, zone_cfg);
                self.audio.set_bus_dsp(AudioBus::Ambient, zone_cfg);
                if let Some(db) = audio_zone.bus_ducking_db {
                    let gain = 10.0_f32.powf(db / 20.0).clamp(0.0, 1.0);
                    self.audio.set_sidechain_duck(SidechainDuckConfig {
                        source_bus: AudioBus::Sfx,
                        target_bus: AudioBus::Music,
                        duck_gain: gain,
                        ..SidechainDuckConfig::default()
                    });
                }
            } else {
                let sfx_cfg =
                    self.manual_bus_dsp
                        .get(&AudioBus::Sfx)
                        .copied()
                        .unwrap_or(BusDspConfig {
                            reverb_preset: ReverbPreset::Off,
                            ..BusDspConfig::default()
                        });
                let amb_cfg = self
                    .manual_bus_dsp
                    .get(&AudioBus::Ambient)
                    .copied()
                    .unwrap_or(BusDspConfig {
                        reverb_preset: ReverbPreset::Off,
                        ..BusDspConfig::default()
                    });
                self.audio.set_bus_dsp(AudioBus::Sfx, sfx_cfg);
                self.audio.set_bus_dsp(AudioBus::Ambient, amb_cfg);
                self.audio.clear_sidechain_duck(AudioBus::Music);
            }
        }

        self.audio.set_listener(listener);
        for ev in new_events {
            if let Some(clip) = self.event_clips.get(&ev.name) {
                let is_ui = ev.name == "ui-click";
                let volume = if is_ui { 0.7 } else { 0.8 };
                let bus = if is_ui { AudioBus::Ui } else { AudioBus::Sfx };
                self.audio.play_with_options(
                    PlayRequest {
                        clip: Arc::clone(clip),
                        label: ev.name,
                        position: None,
                        volume,
                        spatial: false,
                        looped: false,
                        max_distance: 20.0,
                    },
                    AudioPlayOptions {
                        bus,
                        ..AudioPlayOptions::default()
                    },
                );
            }
        }
        for (cue, resolved_path) in cues {
            if let Some(clip) = load_audio_clip(
                self.project_root.as_deref(),
                &mut self.audio_clips,
                &cue.asset,
                resolved_path.as_deref(),
            ) {
                self.audio.play_with_options(
                    PlayRequest {
                        clip,
                        label: cue.asset,
                        position: cue.position,
                        volume: cue.volume,
                        spatial: cue.spatial,
                        looped: cue.looped,
                        max_distance: 20.0,
                    },
                    AudioPlayOptions {
                        bus: cue.bus,
                        attenuation: cue.attenuation,
                        ref_distance: cue.ref_distance.unwrap_or(1.0),
                        rolloff: cue.rolloff.unwrap_or(1.0),
                        ..AudioPlayOptions::default()
                    },
                );
            }
        }

        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        let frame_id = self.total_rendered;
        gpu.renderer.sync_scene_generation(scene_generation);
        gpu.renderer.pump_streaming(4);
        gpu.renderer.set_external_frame_id(Some(frame_id));
        let fg_cap = gpu.renderer.streamline_status().dlss_fg_supported;
        let want_fg = fg_cap && self.overlay_state.settings.frame_gen && !self.overlay_state.open;
        let is_sl_proxy = matches!(gpu.backend, WindowSurfaceBackend::Streamline { .. });
        gpu.renderer
            .set_frame_gen_mvec_enabled(is_sl_proxy && want_fg);
        if is_sl_proxy && want_fg {
            let min_mode = match self.overlay_state.settings.low_latency {
                LowLatencyMode::Boost => 2,
                _ => 1,
            };
            gpu.renderer.ensure_reflex_for_fg(min_mode);
        }
        if self.overlay_state.settings.low_latency != LowLatencyMode::Off
            || (is_sl_proxy && want_fg)
        {
            let _ = gpu.renderer.reflex_sleep(frame_id);
        }
        let _ = gpu
            .renderer
            .set_reflex_marker(SL_REFLEX_MARKER_SIMULATION_START, frame_id);
        let _ = gpu
            .renderer
            .set_reflex_marker(SL_REFLEX_MARKER_SIMULATION_END, frame_id);
        if self.overlay_state.settings.low_latency == LowLatencyMode::Boost
            && !gpu.renderer.streamline_status().reflex_supported
        {
            let _ = gpu
                .renderer
                .device
                .poll(wgpu::PollType::wait_indefinitely());
        }
        let (surf_w, surf_h) = gpu.dims();
        let surf_fmt = gpu.format();
        match &mut gpu.backend {
            WindowSurfaceBackend::Streamline {
                swapchain,
                final_tex,
                final_view,
                hudless_tex,
                format,
                width,
                height,
            } => {
                gpu.renderer.hovered_ui = self.hovered_ui.clone();
                gpu.renderer.pressed_ui = self.active_ui.clone();
                gpu.renderer.overlay_hovered = self.overlay_hovered.clone();
                gpu.renderer.overlay_pressed = self.overlay_active.clone();
                gpu.renderer.set_ui_focus_state(
                    self.ui_focus.focused_id.clone(),
                    self.ui_focus.open_dropdown_id.clone(),
                    self.ui_focus.active_text_input_id.clone(),
                    frame_dt as f32,
                );
                let _ = gpu
                    .renderer
                    .set_reflex_marker(SL_REFLEX_MARKER_RENDERSUBMIT_START, frame_id);
                let final_state = {
                    let w = self.world.blocking_lock();
                    gpu.renderer.render_to_hudless_and_final(
                        &w,
                        final_tex,
                        final_view,
                        hudless_tex,
                        &gpu.depth_view,
                        *format,
                        *width,
                        *height,
                        alpha,
                    )
                };
                let _ = gpu
                    .renderer
                    .set_reflex_marker(SL_REFLEX_MARKER_RENDERSUBMIT_END, frame_id);
                let guides = gpu.renderer.last_frame_sl_guides();
                let (depth_opt, mvec_opt, mw, mh, d_state, cam_opt) = match guides {
                    Some((d, m, rw, rh, ds, c)) => (Some(d), Some(m), rw, rh, ds, Some(c)),
                    None => (None, None, surf_w, surf_h, 0, None),
                };
                let vsync = self.overlay_state.settings.present_mode == PresentMode::Vsync;
                let _ = gpu
                    .renderer
                    .set_reflex_marker(SL_REFLEX_MARKER_PRESENT_START, frame_id);
                let _ = swapchain.present_frame(
                    &gpu.renderer.queue,
                    frame_id,
                    want_fg,
                    vsync,
                    final_tex,
                    final_state,
                    Some(hudless_tex),
                    None,
                    depth_opt,
                    d_state,
                    mvec_opt,
                    mw,
                    mh,
                    cam_opt.as_ref(),
                );
                let _ = gpu
                    .renderer
                    .set_reflex_marker(SL_REFLEX_MARKER_PRESENT_END, frame_id);
                gpu.renderer
                    .set_dlss_fg_proxy_state(swapchain.fg_enabled, swapchain.last_fg_status);
                let caps = gpu.renderer.graphics_capabilities();
                self.caps_cache = Some(caps);
            }
            WindowSurfaceBackend::Wgpu {
                surface,
                config,
                configured,
            } => {
                if !*configured {
                    let sz = gpu.window.inner_size();
                    if sz.width == 0 || sz.height == 0 {
                        return;
                    }
                    config.width = sz.width;
                    config.height = sz.height;
                    let fell_back = configure_wgpu_surface_with_fallback(
                        &gpu.window,
                        &mut gpu.renderer,
                        surface,
                        config,
                        configured,
                        self.applied_window_mode,
                    );
                    if *configured {
                        let depth_tex =
                            gpu.renderer
                                .device
                                .create_texture(&wgpu::TextureDescriptor {
                                    label: Some("zulvox-window-depth"),
                                    size: wgpu::Extent3d {
                                        width: config.width.max(1),
                                        height: config.height.max(1),
                                        depth_or_array_layers: 1,
                                    },
                                    mip_level_count: 1,
                                    sample_count: 1,
                                    dimension: wgpu::TextureDimension::D2,
                                    format: wgpu::TextureFormat::Depth32Float,
                                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                                        | wgpu::TextureUsages::TEXTURE_BINDING,
                                    view_formats: &[],
                                    texture_binding_view_dimension: None,
                                });
                        gpu.depth_view =
                            depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
                    }
                    if fell_back {
                        self.applied_window_mode = WindowMode::WindowedFullscreen;
                        self.overlay_state.window_mode = WindowMode::WindowedFullscreen;
                        let mut w = self.world.blocking_lock();
                        w.sync_display_presentation(
                            WindowMode::WindowedFullscreen,
                            self.overlay_state.window_width,
                            self.overlay_state.window_height,
                        );
                    }
                    if !*configured {
                        return;
                    }
                }
                let mut need_reconfigure = false;
                let frame_tex = match surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(t) => t,
                    wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                        need_reconfigure = true;
                        t
                    }
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        let fell_back = configure_wgpu_surface_with_fallback(
                            &gpu.window,
                            &mut gpu.renderer,
                            surface,
                            config,
                            configured,
                            self.applied_window_mode,
                        );
                        if *configured {
                            gpu.recreate_depth();
                        }
                        if fell_back {
                            self.applied_window_mode = WindowMode::WindowedFullscreen;
                            self.overlay_state.window_mode = WindowMode::WindowedFullscreen;
                            let mut w = self.world.blocking_lock();
                            w.sync_display_presentation(
                                WindowMode::WindowedFullscreen,
                                self.overlay_state.window_width,
                                self.overlay_state.window_height,
                            );
                        }
                        return;
                    }
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded
                    | wgpu::CurrentSurfaceTexture::Validation => return,
                };
                let view = frame_tex
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                {
                    gpu.renderer.hovered_ui = self.hovered_ui.clone();
                    gpu.renderer.pressed_ui = self.active_ui.clone();
                    gpu.renderer.overlay_hovered = self.overlay_hovered.clone();
                    gpu.renderer.overlay_pressed = self.overlay_active.clone();
                    gpu.renderer.set_ui_focus_state(
                        self.ui_focus.focused_id.clone(),
                        self.ui_focus.open_dropdown_id.clone(),
                        self.ui_focus.active_text_input_id.clone(),
                        frame_dt as f32,
                    );
                    let _ = gpu
                        .renderer
                        .set_reflex_marker(SL_REFLEX_MARKER_RENDERSUBMIT_START, frame_id);
                    let w = self.world.blocking_lock();
                    gpu.renderer.render_to_surface(
                        &w,
                        &view,
                        &gpu.depth_view,
                        surf_fmt,
                        surf_w,
                        surf_h,
                        alpha,
                    );
                    let _ = gpu
                        .renderer
                        .set_reflex_marker(SL_REFLEX_MARKER_RENDERSUBMIT_END, frame_id);
                }
                let _ = gpu
                    .renderer
                    .set_reflex_marker(SL_REFLEX_MARKER_PRESENT_START, frame_id);
                let _ = gpu.renderer.notify_streamline_present_begin(Some(surface));
                gpu.renderer.queue.present(frame_tex);
                let _ = gpu.renderer.notify_streamline_present_end();
                let _ = gpu
                    .renderer
                    .set_reflex_marker(SL_REFLEX_MARKER_PRESENT_END, frame_id);
                if need_reconfigure {
                    let fell_back = configure_wgpu_surface_with_fallback(
                        &gpu.window,
                        &mut gpu.renderer,
                        surface,
                        config,
                        configured,
                        self.applied_window_mode,
                    );
                    if *configured {
                        gpu.recreate_depth();
                    }
                    if fell_back {
                        self.applied_window_mode = WindowMode::WindowedFullscreen;
                        self.overlay_state.window_mode = WindowMode::WindowedFullscreen;
                        let mut w = self.world.blocking_lock();
                        w.sync_display_presentation(
                            WindowMode::WindowedFullscreen,
                            self.overlay_state.window_width,
                            self.overlay_state.window_height,
                        );
                    }
                }
            }
        }
        self.total_rendered += 1;
        self.fps_frames += 1;

        if now.duration_since(self.fps_timer) >= Duration::from_millis(500) {
            let fps = (self.fps_frames as f64) / now.duration_since(self.fps_timer).as_secs_f64();
            let s = &self.overlay_state.settings;
            let st = gpu.renderer.streamline_status();
            let preset = match s.quality_preset {
                GraphicsQualityPreset::Low => "Low",
                GraphicsQualityPreset::Medium => "Medium",
                GraphicsQualityPreset::High => "High",
                GraphicsQualityPreset::Ultra => "Ultra",
                GraphicsQualityPreset::Custom => "Custom",
            };
            let dxr_tag = match s.ray_tracing {
                RayTracingMode::Off => "DXR:Off",
                RayTracingMode::Shadows => "DXR:Shad",
                RayTracingMode::Reflections => "DXR:Refl",
                RayTracingMode::RtxLighting => "DXR:RTX",
                RayTracingMode::PathTracing => {
                    if st.dlss_rr_active {
                        "DXR:PT(DLSS-RR)"
                    } else {
                        "DXR:PT(SVGF)"
                    }
                }
            };
            let res_label = match s.render_width.zip(s.render_height) {
                Some((rw, rh)) => format!("{rw}x{rh}"),
                None => format!("{:.0}%", s.effective_render_scale() * 100.0),
            };
            let up_tag = match s.upscaler {
                UpscalerMode::Off => res_label,
                UpscalerMode::Tsr => format!("TSR {res_label}"),
                UpscalerMode::Dlss => {
                    if st.dlss_rr_active {
                        format!("DLSS-RR {res_label}")
                    } else if st.dlss_sr_active {
                        format!("DLSS {res_label}")
                    } else if st.dlss_sr_supported {
                        format!("DLSS(SDK)/TSR {res_label}")
                    } else {
                        format!("DLSS->TSR {res_label}")
                    }
                }
            };
            let fg_tag = if st.dlss_fg_proxy_active && st.dlss_fg_status == 0 {
                " | DLSS-G 2x"
            } else {
                ""
            };
            let net_tag = if let Some(ref sess) = self.net_session {
                let st = sess.stats();
                let state_suffix = if self.net_step_state.net_terminal_error.is_some() {
                    " [ERR]"
                } else if self.net_step_state.net_stalled {
                    " [WAIT]"
                } else {
                    ""
                };
                format!(
                    " | NET P{}/{} rb:{}{}",
                    sess.config.local_player + 1,
                    sess.config.player_count,
                    st.rollbacks,
                    state_suffix
                )
            } else if self.input_state.local_split_players >= 2 {
                format!(" | Split {}P", self.input_state.local_split_players)
            } else {
                String::new()
            };
            let title = format!(
                "{} — {:.0} FPS | {} | {} | {}{}{} | sim {} Hz (tick {})",
                self.opts.title, fps, preset, dxr_tag, up_tag, fg_tag, net_tag, tick_rate, tick
            );
            gpu.window.set_title(&title);
            self.fps_timer = now;
            self.fps_frames = 0;
        }

        if let Some(max_f) = self.opts.max_frames
            && self.total_rendered >= max_f
        {
            event_loop.exit();
        }
    }
}

impl ApplicationHandler for PlayApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let mut attrs = WindowAttributes::default()
            .with_title(self.opts.title.clone())
            .with_resizable(self.effective_resizable)
            .with_inner_size(LogicalSize::new(
                self.overlay_state.window_width,
                self.overlay_state.window_height,
            ));
        let monitor = event_loop
            .primary_monitor()
            .or_else(|| event_loop.available_monitors().next());
        match self.overlay_state.window_mode {
            WindowMode::Windowed => {}
            WindowMode::WindowedFullscreen => {
                attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(monitor)));
            }
            WindowMode::Fullscreen => {
                let fs = monitor
                    .as_ref()
                    .and_then(|m| {
                        select_exclusive_video_mode(
                            m,
                            self.overlay_state.window_width,
                            self.overlay_state.window_height,
                        )
                        .map(Fullscreen::Exclusive)
                    })
                    .unwrap_or(Fullscreen::Borderless(monitor));
                attrs = attrs.with_fullscreen(Some(fs));
            }
        }
        self.applied_window_mode = self.overlay_state.window_mode;
        self.applied_window_size = (
            self.overlay_state.window_width,
            self.overlay_state.window_height,
        );
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.init_error = Some(RenderError::Surface(e.to_string()));
                event_loop.exit();
                return;
            }
        };

        // Request adapter + initialize WgpuRenderer (and Streamline slInit/slSetD3DDevice)
        // BEFORE creating any swapchain on HWND so StreamlineSwapchain can proxy DXGI cleanly.
        let instance = crate::renderer::create_wgpu_instance();
        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })) {
                Ok(a) => a,
                Err(_) => {
                    let fb_instance = wgpu::Instance::default();
                    match pollster::block_on(fb_instance.request_adapter(
                        &wgpu::RequestAdapterOptions {
                            power_preference: wgpu::PowerPreference::HighPerformance,
                            compatible_surface: None,
                            force_fallback_adapter: false,
                            apply_limit_buckets: false,
                        },
                    )) {
                        Ok(a) => a,
                        Err(_) => {
                            self.init_error = Some(RenderError::NoAdapter);
                            event_loop.exit();
                            return;
                        }
                    }
                }
            };
        let mut renderer =
            match WgpuRenderer::from_adapter(adapter.clone(), self.project_root.clone()) {
                Ok(r) => r,
                Err(e) => {
                    self.init_error = Some(e);
                    event_loop.exit();
                    return;
                }
            };

        renderer.set_async_streaming(true);
        renderer.set_splitscreen_override(self.opts.split_screen.clone());
        let size = window.inner_size();
        let win_w = size.width.max(1);
        let win_h = size.height.max(1);

        let sl_st = renderer.streamline_status();
        let sl_swapchain = if cfg!(all(target_os = "windows", feature = "nvidia-streamline"))
            && (sl_st.dlss_fg_supported || sl_st.dlss_sr_supported || sl_st.dlss_rr_supported)
        {
            #[cfg(target_os = "windows")]
            {
                use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
                if let Ok(wh) = window.window_handle()
                    && let RawWindowHandle::Win32(h) = wh.as_raw()
                {
                    let hwnd = h.hwnd.get() as *mut core::ffi::c_void;
                    // SAFETY: `window` stays alive in `WindowGpu` for the swapchain's lifetime.
                    unsafe {
                        StreamlineSwapchain::create(
                            &instance,
                            &renderer.device,
                            &renderer.queue,
                            hwnd,
                            win_w,
                            win_h,
                        )
                    }
                } else {
                    None
                }
            }
            #[cfg(not(target_os = "windows"))]
            {
                None
            }
        } else {
            None
        };

        let (backend, depth_w, depth_h) = if let Some(swapchain) = sl_swapchain {
            let format = wgpu::TextureFormat::Bgra8UnormSrgb;
            let (final_tex, final_view, hudless_tex) =
                WindowGpu::make_sl_offscreen(&renderer.device, win_w, win_h, format);
            self.surface_caps = None;
            renderer.set_dlss_fg_proxy_state(
                renderer.streamline_status().dlss_fg_supported
                    && self.overlay_state.settings.frame_gen,
                0,
            );
            (
                WindowSurfaceBackend::Streamline {
                    swapchain,
                    final_tex,
                    final_view,
                    hudless_tex,
                    format,
                    width: win_w,
                    height: win_h,
                },
                win_w,
                win_h,
            )
        } else {
            let surface = match instance.create_surface(window.clone()) {
                Ok(s) => s,
                Err(e) => {
                    self.init_error = Some(RenderError::Surface(e.to_string()));
                    event_loop.exit();
                    return;
                }
            };
            let caps = surface.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| f.has_srgb_suffix())
                .unwrap_or(caps.formats[0]);
            let present_mode = pick_present_mode(self.overlay_state.settings.present_mode, &caps);
            let desired_latency = if self.overlay_state.settings.low_latency == LowLatencyMode::Off
            {
                2
            } else {
                1
            };
            let alpha_mode = caps
                .alpha_modes
                .iter()
                .copied()
                .find(|m| *m == wgpu::CompositeAlphaMode::Opaque)
                .unwrap_or(caps.alpha_modes[0]);
            let mut config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Srgb,
                width: win_w,
                height: win_h,
                present_mode,
                alpha_mode,
                view_formats: vec![],
                desired_maximum_frame_latency: desired_latency,
            };
            let mut configured = false;
            let fell_back = configure_wgpu_surface_with_fallback(
                &window,
                &mut renderer,
                &surface,
                &mut config,
                &mut configured,
                self.applied_window_mode,
            );
            if fell_back {
                self.applied_window_mode = WindowMode::WindowedFullscreen;
                self.overlay_state.window_mode = WindowMode::WindowedFullscreen;
                let mut w = self.world.blocking_lock();
                w.sync_display_presentation(
                    WindowMode::WindowedFullscreen,
                    self.overlay_state.window_width,
                    self.overlay_state.window_height,
                );
            }
            let final_w = config.width.max(1);
            let final_h = config.height.max(1);
            self.surface_caps = Some(caps);
            (
                WindowSurfaceBackend::Wgpu {
                    surface,
                    config,
                    configured,
                },
                final_w,
                final_h,
            )
        };

        let depth_tex = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-window-depth"),
            size: wgpu::Extent3d {
                width: depth_w,
                height: depth_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.step_clock.reset(Instant::now());
        self.fps_timer = Instant::now();
        self.window_scale_factor = window.scale_factor();
        self.gpu = Some(WindowGpu {
            window,
            backend,
            depth_view,
            renderer,
        });
        self.sync_ui_scale();
        if self.settings_doc.graphics.is_some()
            || self.opts.initial_graphics.is_some()
            || self.opts.graphics_preset.is_some()
            || (self.opts.render_width.is_some() && self.opts.render_height.is_some())
            || (self.overlay_state.settings.render_width.is_some()
                && self.overlay_state.settings.render_height.is_some())
        {
            self.apply_graphics_to_gpu(false);
        } else {
            self.refresh_overlay_doc();
        }
        if self.overlay_state.open {
            let mut w = self.world.blocking_lock();
            self.was_paused_before_overlay = w.clock.paused;
            w.was_paused_before_overlay = w.clock.paused;
            w.builtin_overlay_open = true;
            w.clock.paused = true;
        } else if self.mouse_policy.auto_capture_on_start {
            self.set_mouse_look_captured(true);
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.window_focused
            && self.mouse_policy.mouse_look_enabled
            && !self.overlay_state.open
            && (self.mouse_look_captured || self.input_state.rmb_held)
        {
            self.input_state.pending_look_delta[0] += dx;
            self.input_state.pending_look_delta[1] += dy;
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(focused) => {
                self.window_focused = focused;
                if !focused {
                    self.set_mouse_look_captured(false);
                } else {
                    self.step_clock.last_frame = Instant::now();
                }
                let net_active = self.net_session.is_some();
                let mut w = self.world.blocking_lock();
                self.input_state
                    .set_window_focused(focused, &mut w, net_active);
            }
            WindowEvent::Resized(new_size) => {
                if self.applied_window_mode == WindowMode::Windowed
                    && let Some((tw, th)) = self.pending_windowed_size.take()
                    && let Some(ref gpu) = self.gpu
                {
                    let target_phys =
                        LogicalSize::new(tw, th).to_physical::<u32>(gpu.window.scale_factor());
                    if new_size.width.abs_diff(target_phys.width) > 1
                        || new_size.height.abs_diff(target_phys.height) > 1
                    {
                        let _ = gpu.window.request_inner_size(LogicalSize::new(tw, th));
                    }
                }
                let mut fell_back = false;
                if let Some(ref mut gpu) = self.gpu
                    && new_size.width > 0
                    && new_size.height > 0
                {
                    let should_recreate_depth = match &mut gpu.backend {
                        WindowSurfaceBackend::Wgpu {
                            surface,
                            config,
                            configured,
                        } => {
                            config.width = new_size.width;
                            config.height = new_size.height;
                            fell_back = configure_wgpu_surface_with_fallback(
                                &gpu.window,
                                &mut gpu.renderer,
                                surface,
                                config,
                                configured,
                                self.applied_window_mode,
                            );
                            *configured
                        }
                        WindowSurfaceBackend::Streamline {
                            swapchain,
                            final_tex,
                            final_view,
                            hudless_tex,
                            format,
                            width,
                            height,
                        } => {
                            if swapchain.resize(new_size.width, new_size.height) {
                                let (ft, fv, ht) = WindowGpu::make_sl_offscreen(
                                    &gpu.renderer.device,
                                    new_size.width,
                                    new_size.height,
                                    *format,
                                );
                                *final_tex = ft;
                                *final_view = fv;
                                *hudless_tex = ht;
                                *width = new_size.width;
                                *height = new_size.height;
                            }
                            true
                        }
                    };
                    if should_recreate_depth {
                        gpu.recreate_depth();
                    }
                }
                if fell_back {
                    self.applied_window_mode = WindowMode::WindowedFullscreen;
                    self.overlay_state.window_mode = WindowMode::WindowedFullscreen;
                    let mut w = self.world.blocking_lock();
                    w.sync_display_presentation(
                        WindowMode::WindowedFullscreen,
                        self.overlay_state.window_width,
                        self.overlay_state.window_height,
                    );
                }
                self.sync_ui_scale();
                self.update_hover_ui();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.window_scale_factor = scale_factor;
                self.sync_ui_scale();
                self.update_hover_ui();
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(ref gpu) = self.gpu {
                    let size = gpu.window.inner_size();
                    let (gw, gh) = gpu.dims();
                    let sx = if size.width > 0 {
                        gw as f32 / size.width as f32
                    } else {
                        1.0
                    };
                    let sy = if size.height > 0 {
                        gh as f32 / size.height as f32
                    } else {
                        1.0
                    };
                    self.cursor_pos = (position.x as f32 * sx, position.y as f32 * sy);
                    if let Some(slider_id) = self.dragging_slider_id.clone() {
                        self.apply_slider_at_cursor(&slider_id);
                    }
                    self.update_hover_ui();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.overlay_state.open || self.mouse_look_captured {
                    return;
                }
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 28.0,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32,
                };
                if dy.abs() < 0.01 {
                    return;
                }
                let Some((vw, vh, cx, cy)) = self.logical_viewport_and_cursor() else {
                    return;
                };
                let mut w = self.world.blocking_lock();
                if let Some(layout) = layout_world_ui(&w, vw, vh, &self.ui_font_lib)
                    && let Some(sv) = layout.nodes.iter().rev().find(|n| {
                        n.kind == UiNodeKind::ScrollView
                            && n.visible
                            && cx >= n.x
                            && cx <= n.x + n.width
                            && cy >= n.y
                            && cy <= n.y + n.height
                    })
                {
                    let sv_id = sv.id.clone();
                    let cur = w
                        .ui_overrides
                        .scroll_y
                        .get(&sv_id)
                        .copied()
                        .or(sv.scroll_y)
                        .unwrap_or(0.0);
                    let next = (cur - dy).max(0.0);
                    w.ui_overrides.scroll_y.insert(sv_id, next);
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => {
                if self.mouse_policy.mouse_look_enabled && !self.overlay_state.open {
                    self.input_state.rmb_held = state == ElementState::Pressed;
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => match state {
                ElementState::Pressed => {
                    if self.mouse_look_captured && !self.overlay_state.open {
                        return;
                    }
                    if let Some((oid, action)) = self.hit_test_overlay()
                        && (self.overlay_state.open || action.is_some())
                    {
                        self.overlay_active = Some(oid);
                        self.active_ui = None;
                    } else if self.overlay_state.open {
                        self.overlay_active = None;
                        self.active_ui = None;
                    } else {
                        self.overlay_active = None;
                        if let Some((dd_id, dd_act, opt_idx, opt_label)) =
                            self.hit_test_open_dropdown()
                        {
                            let gfx_cmds = {
                                let mut w = self.world.blocking_lock();
                                w.dispatch_ui_widget_change(
                                    &dd_id,
                                    dd_act.as_deref(),
                                    None,
                                    None,
                                    Some(opt_idx),
                                    Some(&opt_label),
                                    None,
                                );
                                w.drain_graphics_commands()
                            };
                            if !gfx_cmds.is_empty() {
                                self.apply_queued_graphics_commands(gfx_cmds);
                            }
                            self.drain_world_audio_bus_volumes();
                            self.ui_focus.open_dropdown_id = None;
                            self.ui_focus.focused_id = Some(dd_id);
                            self.active_ui = None;
                            return;
                        }
                        let hit_ui = self.hit_test_cursor();
                        if hit_ui.is_none() {
                            self.ui_focus.open_dropdown_id = None;
                            self.ui_focus.active_text_input_id = None;
                            if self.mouse_policy.capture_on_click {
                                self.set_mouse_look_captured(true);
                                return;
                            }
                            self.active_ui = None;
                            return;
                        }
                        let (hit_id, hit_act) = hit_ui.unwrap();
                        let widget_info = {
                            let Some((vw, vh, _, _)) = self.logical_viewport_and_cursor() else {
                                self.active_ui = Some(hit_id);
                                return;
                            };
                            let w = self.world.blocking_lock();
                            layout_world_ui(&w, vw, vh, &self.ui_font_lib).and_then(|layout| {
                                layout
                                    .nodes
                                    .iter()
                                    .find(|n| n.id == hit_id)
                                    .map(|n| (n.kind, n.checked.unwrap_or(false)))
                            })
                        };
                        if let Some((kind, cur_checked)) = widget_info {
                            self.ui_focus.focused_id = Some(hit_id.clone());
                            if kind != UiNodeKind::Dropdown {
                                self.ui_focus.open_dropdown_id = None;
                            }
                            if kind != UiNodeKind::TextInput {
                                self.ui_focus.active_text_input_id = None;
                            }
                            match kind {
                                UiNodeKind::Slider => {
                                    self.dragging_slider_id = Some(hit_id.clone());
                                    self.active_ui = Some(hit_id.clone());
                                    self.apply_slider_at_cursor(&hit_id);
                                    return;
                                }
                                UiNodeKind::Toggle => {
                                    let gfx_cmds = {
                                        let mut w = self.world.blocking_lock();
                                        w.dispatch_ui_widget_change(
                                            &hit_id,
                                            hit_act.as_deref(),
                                            None,
                                            Some(!cur_checked),
                                            None,
                                            None,
                                            None,
                                        );
                                        w.drain_graphics_commands()
                                    };
                                    if !gfx_cmds.is_empty() {
                                        self.apply_queued_graphics_commands(gfx_cmds);
                                    }
                                    self.drain_world_audio_bus_volumes();
                                    self.active_ui = None;
                                    return;
                                }
                                UiNodeKind::Dropdown => {
                                    if self.ui_focus.open_dropdown_id.as_deref()
                                        == Some(hit_id.as_str())
                                    {
                                        self.ui_focus.open_dropdown_id = None;
                                    } else {
                                        self.ui_focus.open_dropdown_id = Some(hit_id);
                                    }
                                    self.active_ui = None;
                                    return;
                                }
                                UiNodeKind::TextInput => {
                                    self.ui_focus.active_text_input_id = Some(hit_id);
                                    self.active_ui = None;
                                    return;
                                }
                                _ => {}
                            }
                        }
                        self.active_ui = Some(hit_id);
                    }
                }
                ElementState::Released => {
                    self.dragging_slider_id = None;
                    if self.mouse_look_captured && !self.overlay_state.open {
                        self.active_ui = None;
                        self.overlay_active = None;
                        return;
                    }
                    let prev_overlay = self.overlay_active.take();
                    if let Some((oid, Some(action))) = self.hit_test_overlay()
                        && prev_overlay.as_deref() == Some(oid.as_str())
                        && let Some(caps) = self.caps_cache.clone()
                    {
                        let outcome =
                            apply_graphics_overlay_action(&mut self.overlay_state, &caps, &action);
                        self.handle_overlay_outcome(outcome, event_loop);
                        self.update_hover_ui();
                        return;
                    }
                    if self.overlay_state.open {
                        self.active_ui = None;
                        return;
                    }
                    let prev_active = self.active_ui.take();
                    if let Some((node_id, action)) = self.hit_test_cursor()
                        && prev_active.as_deref() == Some(node_id.as_str())
                    {
                        self.handle_ui_click(node_id, action, event_loop);
                        self.update_hover_ui();
                    }
                }
            },
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        let pending_rebind = {
                            let w = self.world.blocking_lock();
                            w.pending_rebind_action.clone()
                        };
                        if let Some(action) = pending_rebind {
                            if code == KeyCode::Escape {
                                let mut w = self.world.blocking_lock();
                                w.pending_rebind_action = None;
                            } else if let Some(key_name) = key_code_name(code) {
                                let map = {
                                    let mut w = self.world.blocking_lock();
                                    w.set_input_binding(&action, vec![key_name.to_string()]);
                                    w.pending_rebind_action = None;
                                    w.get_input_bindings()
                                };
                                self.input_state.input_rebind_overrides = map.clone();
                                self.settings_doc.input_bindings = map;
                                let _ = save_window_settings(
                                    self.opts.storage_paths.as_ref(),
                                    self.project_root.as_deref(),
                                    &self.settings_doc,
                                );
                            }
                            return;
                        }
                        if code == KeyCode::Tab
                            && (self.mouse_policy.capture_on_click
                                || self.mouse_policy.auto_capture_on_start)
                            && !self.overlay_state.open
                            && self.mouse_look_captured
                        {
                            self.set_mouse_look_captured(false);
                            return;
                        }
                        if code == KeyCode::Escape
                            && self.mouse_look_captured
                            && !self.overlay_state.open
                        {
                            self.set_mouse_look_captured(false);
                            self.input_state.rmb_held = false;
                            return;
                        }
                        if !self.overlay_state.open && !self.mouse_look_captured {
                            if let Some(txt_id) = self.ui_focus.active_text_input_id.clone() {
                                if matches!(code, KeyCode::Escape | KeyCode::Enter) {
                                    self.ui_focus.active_text_input_id = None;
                                    return;
                                }
                                let gfx_cmds = {
                                    let mut w = self.world.blocking_lock();
                                    let (cur_text, action, max_len) = if let Some(l) =
                                        layout_world_ui(&w, 1280.0, 720.0, &self.ui_font_lib)
                                    {
                                        l.nodes
                                            .iter()
                                            .find(|n| n.id == txt_id)
                                            .map(|n| {
                                                (
                                                    n.text.clone().unwrap_or_default(),
                                                    n.action.clone(),
                                                    n.max_length,
                                                )
                                            })
                                            .unwrap_or_default()
                                    } else {
                                        (String::new(), None, None)
                                    };
                                    let mut next = cur_text;
                                    let mut changed = false;
                                    if code == KeyCode::Backspace {
                                        if next.pop().is_some() {
                                            changed = true;
                                        }
                                    } else if let Some(ref txt) = event.text {
                                        for ch in txt.chars() {
                                            if !ch.is_control()
                                                && max_len.is_none_or(|m| next.chars().count() < m)
                                            {
                                                next.push(ch);
                                                changed = true;
                                            }
                                        }
                                    }
                                    if changed {
                                        w.dispatch_ui_widget_change(
                                            &txt_id,
                                            action.as_deref(),
                                            None,
                                            None,
                                            None,
                                            None,
                                            Some(&next),
                                        );
                                    }
                                    w.drain_graphics_commands()
                                };
                                if !gfx_cmds.is_empty() {
                                    self.apply_queued_graphics_commands(gfx_cmds);
                                }
                                return;
                            }
                            if code == KeyCode::Tab {
                                let shift = self.input_state.pressed_keys.contains("ShiftLeft")
                                    || self.input_state.pressed_keys.contains("ShiftRight");
                                let dir = if shift {
                                    UiFocusNavDir::Prev
                                } else {
                                    UiFocusNavDir::Next
                                };
                                let next_focus = {
                                    let (vw, vh) = self
                                        .logical_viewport_and_cursor()
                                        .map(|(w, h, _, _)| (w, h))
                                        .unwrap_or((1280.0, 720.0));
                                    let w = self.world.blocking_lock();
                                    layout_world_ui(&w, vw, vh, &self.ui_font_lib).and_then(
                                        |layout| {
                                            move_focus(
                                                &layout,
                                                self.ui_focus.focused_id.as_deref(),
                                                dir,
                                            )
                                        },
                                    )
                                };
                                if next_focus.is_some() {
                                    self.ui_focus.focused_id = next_focus;
                                    self.ui_focus.open_dropdown_id = None;
                                    return;
                                } else if self.mouse_policy.capture_on_click
                                    || self.mouse_policy.auto_capture_on_start
                                {
                                    self.set_mouse_look_captured(true);
                                    return;
                                }
                            } else if let Some(focused_id) = self.ui_focus.focused_id.clone() {
                                if code == KeyCode::Escape {
                                    if self.ui_focus.open_dropdown_id.take().is_some() {
                                        return;
                                    }
                                    self.ui_focus.focused_id = None;
                                    if self.overlay_state.open
                                        || self.opts.builtin_graphics_overlay
                                            != BuiltinGraphicsOverlayMode::Disabled
                                    {
                                        return;
                                    }
                                } else {
                                    let (vw, vh) = self
                                        .logical_viewport_and_cursor()
                                        .map(|(w, h, _, _)| (w, h))
                                        .unwrap_or((1280.0, 720.0));
                                    let nav_res = match code {
                                        KeyCode::ArrowUp => Some(UiFocusNavDir::Up),
                                        KeyCode::ArrowDown => Some(UiFocusNavDir::Down),
                                        KeyCode::ArrowLeft => Some(UiFocusNavDir::Left),
                                        KeyCode::ArrowRight => Some(UiFocusNavDir::Right),
                                        _ => None,
                                    };
                                    if let Some(dir) = nav_res {
                                        let handled = {
                                            let mut w = self.world.blocking_lock();
                                            let mut out_cmds = Vec::new();
                                            let mut out_focus: Option<String> = None;
                                            let mut consumed = false;
                                            if let Some(layout) =
                                                layout_world_ui(&w, vw, vh, &self.ui_font_lib)
                                                && let Some(cur) =
                                                    layout.nodes.iter().find(|n| n.id == focused_id)
                                            {
                                                if cur.kind == UiNodeKind::Slider
                                                    && matches!(
                                                        dir,
                                                        UiFocusNavDir::Left | UiFocusNavDir::Right
                                                    )
                                                {
                                                    let min = cur.min.unwrap_or(0.0);
                                                    let max = cur.max.unwrap_or(1.0);
                                                    let step = cur
                                                        .step
                                                        .filter(|s| s.is_finite() && *s > 0.0)
                                                        .unwrap_or((max - min) * 0.05);
                                                    let cur_val = cur.value.unwrap_or(min);
                                                    let delta = if dir == UiFocusNavDir::Right {
                                                        step
                                                    } else {
                                                        -step
                                                    };
                                                    let next_val =
                                                        (cur_val + delta).clamp(min, max);
                                                    w.dispatch_ui_widget_change(
                                                        &cur.id,
                                                        cur.action.as_deref(),
                                                        Some(next_val),
                                                        None,
                                                        None,
                                                        None,
                                                        None,
                                                    );
                                                    out_cmds = w.drain_graphics_commands();
                                                    consumed = true;
                                                } else if cur.kind == UiNodeKind::Dropdown
                                                    && matches!(
                                                        dir,
                                                        UiFocusNavDir::Up | UiFocusNavDir::Down
                                                    )
                                                    && self.ui_focus.open_dropdown_id.as_deref()
                                                        == Some(cur.id.as_str())
                                                    && !cur.options.is_empty()
                                                {
                                                    let nopt = cur.options.len();
                                                    let idx = cur.selected_index.unwrap_or(0);
                                                    let next_idx = if dir == UiFocusNavDir::Down {
                                                        (idx + 1) % nopt
                                                    } else {
                                                        (idx + nopt - 1) % nopt
                                                    };
                                                    let opt = cur.options[next_idx].clone();
                                                    w.dispatch_ui_widget_change(
                                                        &cur.id,
                                                        cur.action.as_deref(),
                                                        None,
                                                        None,
                                                        Some(next_idx),
                                                        Some(&opt),
                                                        None,
                                                    );
                                                    out_cmds = w.drain_graphics_commands();
                                                    consumed = true;
                                                } else if let Some(next_id) =
                                                    move_focus(&layout, Some(&focused_id), dir)
                                                {
                                                    out_focus = Some(next_id);
                                                    consumed = true;
                                                }
                                            }
                                            (consumed, out_focus, out_cmds)
                                        };
                                        if !handled.2.is_empty() {
                                            self.apply_queued_graphics_commands(handled.2);
                                        }
                                        self.drain_world_audio_bus_volumes();
                                        if let Some(nf) = handled.1 {
                                            self.ui_focus.focused_id = Some(nf);
                                        }
                                        if handled.0 {
                                            return;
                                        }
                                    } else if matches!(code, KeyCode::Enter | KeyCode::Space) {
                                        let activated = {
                                            let w = self.world.blocking_lock();
                                            layout_world_ui(&w, vw, vh, &self.ui_font_lib).and_then(
                                                |layout| {
                                                    layout
                                                        .nodes
                                                        .iter()
                                                        .find(|n| n.id == focused_id)
                                                        .map(|n| {
                                                            (
                                                                n.id.clone(),
                                                                n.kind,
                                                                n.action.clone(),
                                                                n.checked.unwrap_or(false),
                                                            )
                                                        })
                                                },
                                            )
                                        };
                                        if let Some((aid, kind, act, cur_chk)) = activated {
                                            match kind {
                                                UiNodeKind::Button => {
                                                    self.handle_ui_click(aid, act, event_loop);
                                                    return;
                                                }
                                                UiNodeKind::Toggle => {
                                                    let gfx_cmds = {
                                                        let mut w = self.world.blocking_lock();
                                                        w.dispatch_ui_widget_change(
                                                            &aid,
                                                            act.as_deref(),
                                                            None,
                                                            Some(!cur_chk),
                                                            None,
                                                            None,
                                                            None,
                                                        );
                                                        w.drain_graphics_commands()
                                                    };
                                                    if !gfx_cmds.is_empty() {
                                                        self.apply_queued_graphics_commands(
                                                            gfx_cmds,
                                                        );
                                                    }
                                                    self.drain_world_audio_bus_volumes();
                                                    return;
                                                }
                                                UiNodeKind::Dropdown => {
                                                    if self.ui_focus.open_dropdown_id.as_deref()
                                                        == Some(aid.as_str())
                                                    {
                                                        self.ui_focus.open_dropdown_id = None;
                                                    } else {
                                                        self.ui_focus.open_dropdown_id = Some(aid);
                                                    }
                                                    return;
                                                }
                                                UiNodeKind::TextInput => {
                                                    self.ui_focus.active_text_input_id = Some(aid);
                                                    return;
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let overlay_disabled = !self.overlay_state.open
                            && self.opts.builtin_graphics_overlay
                                == BuiltinGraphicsOverlayMode::Disabled;
                        if overlay_disabled && code == KeyCode::Escape {
                            self.set_mouse_look_captured(false);
                            self.reconcile_inputs();
                            let mut w = self.world.blocking_lock();
                            w.emit_event("ui-escape", Some("ui".to_string()), None, json!({}));
                            return;
                        }
                        let overlay_key = match code {
                            KeyCode::F10 if !overlay_disabled => Some(OverlayKey::F10),
                            KeyCode::Escape if !overlay_disabled => Some(OverlayKey::Escape),
                            KeyCode::ArrowUp if self.overlay_state.open => Some(OverlayKey::Up),
                            KeyCode::ArrowDown if self.overlay_state.open => Some(OverlayKey::Down),
                            KeyCode::ArrowLeft if self.overlay_state.open => Some(OverlayKey::Left),
                            KeyCode::ArrowRight if self.overlay_state.open => {
                                Some(OverlayKey::Right)
                            }
                            KeyCode::Enter if self.overlay_state.open => Some(OverlayKey::Enter),
                            _ => None,
                        };
                        if let Some(ok) = overlay_key
                            && let Some(caps) = self.caps_cache.clone()
                        {
                            let was_open = self.overlay_state.open;
                            if !was_open && matches!(ok, OverlayKey::F10 | OverlayKey::Escape) {
                                self.set_mouse_look_captured(false);
                                self.reconcile_inputs();
                                let w = self.world.blocking_lock();
                                self.was_paused_before_overlay = w.clock.paused;
                            }
                            let outcome =
                                apply_graphics_overlay_key(&mut self.overlay_state, &caps, ok);
                            if was_open != self.overlay_state.open {
                                self.reconcile_inputs();
                                self.step_clock.reset(Instant::now());
                            }
                            self.handle_overlay_outcome(outcome, event_loop);
                            self.update_hover_ui();
                            return;
                        }
                    }
                    if self.overlay_state.open {
                        return;
                    }
                    if let Some(name) = key_code_name(code) {
                        let net_active = self.net_session.is_some();
                        let pressed = event.state == ElementState::Pressed;
                        {
                            let mut w = self.world.blocking_lock();
                            self.input_state.handle_key_event(
                                &self.input_map,
                                name,
                                pressed,
                                Some(&mut w),
                                net_active,
                            );
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if self.applied_window_mode == WindowMode::Windowed
                    && let Some((tw, th)) = self.pending_windowed_size.take()
                    && let Some(ref gpu) = self.gpu
                {
                    let target_phys =
                        LogicalSize::new(tw, th).to_physical::<u32>(gpu.window.scale_factor());
                    let cur = gpu.window.inner_size();
                    if cur.width.abs_diff(target_phys.width) > 1
                        || cur.height.abs_diff(target_phys.height) > 1
                    {
                        let _ = gpu.window.request_inner_size(LogicalSize::new(tw, th));
                    }
                }
                self.render_tick(event_loop);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref gpu) = self.gpu {
            gpu.window.request_redraw();
        }
    }
}

/// Resolves initial display presentation (`WindowMode`, display resolution, `resizable`)
/// and [`GraphicsOverlayState`] using strict precedence:
/// - `window_mode`, `width`, `height`: CLI (`opts`) > `settings.json` (when present) > `manifest.window` (`world`)
/// - `resizable`: CLI (`opts`) > `manifest.window.resizable`
/// - `render_width`/`render_height`: CLI (`opts`) > `settings.json` (when `graphics` present) > `opts.initial_graphics` > `world.manifest_render_width/height` > `Auto`
pub fn resolve_initial_overlay_state(
    world: &World,
    scene_graphics: GraphicsSettings,
    settings_doc: &SettingsDocument,
    settings_present: bool,
    manifest_resizable: bool,
    opts: &WindowRunOptions,
) -> (GraphicsOverlayState, bool) {
    let effective_resizable = opts.resizable.unwrap_or(manifest_resizable);
    let effective_mode = opts.window_mode.unwrap_or(if settings_present {
        settings_doc.window_mode
    } else {
        world.window_mode
    });
    let base_w = if settings_present && settings_doc.width >= 64 {
        settings_doc.width
    } else {
        world.window_width
    };
    let base_h = if settings_present && settings_doc.height >= 64 {
        settings_doc.height
    } else {
        world.window_height
    };
    let effective_w = opts.width.unwrap_or(base_w).clamp(64, 7680);
    let effective_h = opts.height.unwrap_or(base_h).clamp(64, 4320);

    let settings_has_graphics = settings_present && settings_doc.graphics.is_some();
    let mut initial_settings = if settings_has_graphics {
        settings_doc.graphics.clone().unwrap()
    } else {
        GraphicsSettings {
            present_mode: opts.present_mode,
            ..scene_graphics
        }
    };
    if let Some(preset) = opts.graphics_preset {
        let pm = initial_settings.present_mode;
        initial_settings = GraphicsSettings::from_preset(preset);
        initial_settings.present_mode = pm;
    }
    if let Some(ref explicit) = opts.initial_graphics {
        initial_settings = explicit.clone();
    }
    if let (Some(rw), Some(rh)) = (opts.render_width, opts.render_height) {
        initial_settings.render_width = Some(rw.clamp(64, 7680));
        initial_settings.render_height = Some(rh.clamp(64, 4320));
        initial_settings.sync_quality_preset();
    } else if !settings_has_graphics
        && opts
            .initial_graphics
            .as_ref()
            .is_none_or(|g| g.render_width.is_none() || g.render_height.is_none())
        && let (Some(mrw), Some(mrh)) = (world.manifest_render_width, world.manifest_render_height)
    {
        initial_settings.render_width = Some(mrw.clamp(64, 7680));
        initial_settings.render_height = Some(mrh.clamp(64, 4320));
        initial_settings.sync_quality_preset();
    }

    let overlay_state = GraphicsOverlayState {
        open: opts.open_settings_overlay,
        settings: initial_settings,
        ui_scale: settings_doc.ui_scale,
        effective_ui_scale: 1.0,
        window_mode: effective_mode,
        window_width: effective_w,
        window_height: effective_h,
        ..GraphicsOverlayState::default()
    };
    (overlay_state, effective_resizable)
}

/// Runs the unlocked-FPS native Play window on the calling (main) thread, interpolating
/// between fixed simulation ticks independently of `meta.tickRate`.
pub fn run_play_window(
    world: Arc<Mutex<World>>,
    project_root: Option<PathBuf>,
    input_map: InputMapConfig,
    opts: WindowRunOptions,
) -> Result<(), RenderError> {
    let event_loop = EventLoop::new().map_err(|e| RenderError::Surface(e.to_string()))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let (
        last_event_seq,
        last_scene_generation,
        scene_graphics,
        ui_config,
        local_split_players,
        net_session,
        primary_cam,
    ) = {
        let mut w = world.blocking_lock();
        let _ = w.capture_initial_snapshot();
        let primary_cam = w
            .scene
            .entities
            .iter()
            .find_map(|e| match e.components.get("camera") {
                Some(Component::Camera(cam)) if cam.primary => Some(cam.clone()),
                _ => None,
            })
            .or_else(|| {
                w.scene
                    .entities
                    .iter()
                    .find_map(|e| match e.components.get("camera") {
                        Some(Component::Camera(cam)) => Some(cam.clone()),
                        _ => None,
                    })
            });
        let split_players = opts
            .split_screen
            .as_ref()
            .filter(|s| s.enabled)
            .map(|s| s.players)
            .or_else(|| {
                w.scene
                    .meta
                    .multiplayer
                    .as_ref()
                    .and_then(|m| m.split_screen.as_ref())
                    .filter(|s| s.enabled)
                    .map(|s| s.players)
            })
            .unwrap_or(1)
            .clamp(1, 4);
        let net_sess = if let Some(ref net_cfg) = opts.net {
            let (bind_addr, local_player, players, peer_opt) = match &net_cfg.mode {
                NetWindowMode::Host { bind_addr, players } => {
                    (bind_addr.as_str(), 0u8, (*players).clamp(1, 4), None)
                }
                NetWindowMode::Join {
                    bind_addr,
                    peer_addr,
                    local_player,
                    players,
                } => (
                    bind_addr.as_str(),
                    (*local_player).min(3),
                    (*players).clamp(1, 4),
                    Some(peer_addr.as_str()),
                ),
            };
            let mut transport =
                UdpTransport::bind(bind_addr).map_err(|e| RenderError::Surface(e.to_string()))?;
            if let Some(peer_s) = peer_opt {
                let addr: std::net::SocketAddr = peer_s
                    .parse()
                    .map_err(|e| RenderError::Surface(format!("invalid --net-join addr: {e}")))?;
                transport.add_peer(0, addr);
            }
            let rcfg = RollbackConfig {
                player_count: players,
                local_player,
                max_rollback_frames: net_cfg.max_rollback_frames.max(1),
                input_delay_frames: net_cfg.input_delay_frames,
                desync_check_interval: net_cfg.desync_check_interval,
                input_redundancy: net_cfg.input_redundancy.max(1),
            };
            let sess = RollbackSession::new(rcfg, transport, &w)
                .map_err(|e| RenderError::Surface(e.to_string()))?;
            w.sync_net_status(Some(sess.ui_status()));
            Some(sess)
        } else {
            None
        };
        (
            w.latest_event_seq(),
            w.scene_generation,
            graphics_settings_from_scene_with_profile(&w.scene, w.render_profile.as_deref()),
            w.ui_config.clone(),
            split_players,
            net_sess,
            primary_cam,
        )
    };
    let has_look_action = input_map
        .contexts
        .get(&input_map.default_context)
        .is_some_and(|ctx| ctx.contains_key("look"));
    let mouse_policy = resolve_camera_mouse_policy(primary_cam.as_ref(), has_look_action);
    let (settings_doc, settings_present) =
        load_window_settings_with_presence(opts.storage_paths.as_ref(), project_root.as_deref());
    let manifest_resizable = project_root
        .as_deref()
        .and_then(|root| std::fs::read_to_string(root.join("zulvox.project.json")).ok())
        .and_then(|raw| zulvox_contract::parse_manifest_json(&raw).ok())
        .map(|m| m.window.resizable)
        .unwrap_or(true);
    let initial_input_context = {
        let mut w = world.blocking_lock();
        let (state, resizable) = resolve_initial_overlay_state(
            &w,
            scene_graphics,
            &settings_doc,
            settings_present,
            manifest_resizable,
            &opts,
        );
        w.sync_display_presentation(state.window_mode, state.window_width, state.window_height);
        w.sync_graphics_presentation(state.settings.clone(), None);
        w.input_rebind_overrides = settings_doc.input_bindings.clone();
        let active_ctx = if w.input.context.is_empty() {
            input_map.default_context.clone()
        } else {
            w.input.context.clone()
        };
        (state, resizable, active_ctx)
    };
    let (overlay_state, effective_resizable, active_input_context) = initial_input_context;
    let effective_mode = overlay_state.window_mode;
    let effective_w = overlay_state.window_width;
    let effective_h = overlay_state.window_height;
    let initial_rebinds = settings_doc.input_bindings.clone();
    let ui_font_lib = UiFontLibrary::new(project_root.clone());
    let mut app = PlayApp {
        world,
        project_root,
        input_map,
        input_state: WindowInputState::new(
            active_input_context,
            initial_rebinds,
            local_split_players,
        ),
        opts,
        gpu: None,
        cursor_pos: (-1.0, -1.0),
        hovered_ui: None,
        active_ui: None,
        ui_focus: UiFocusState::default(),
        ui_font_lib,
        dragging_slider_id: None,
        overlay_state,
        overlay_hovered: None,
        overlay_active: None,
        settings_doc,
        caps_cache: None,
        was_paused_before_overlay: false,
        surface_caps: None,
        audio: CpalAudioBackend::new_or_null(),
        audio_clips: BTreeMap::new(),
        event_clips: build_event_fallback_clips(),
        manual_bus_dsp: BTreeMap::new(),
        last_audio_zone: None,
        last_scene_generation,
        persistent_autoplay_assets: BTreeSet::new(),
        active_adaptive_stem_assets: Vec::new(),
        last_event_seq,
        step_clock: FrameClockAccumulator::new_at(Instant::now()),
        fps_timer: Instant::now(),
        fps_frames: 0,
        total_rendered: 0,
        init_error: None,
        net_session,
        net_step_state: NetStepState::new_at(Instant::now()),
        mouse_policy,
        mouse_look_captured: false,
        window_focused: true,
        window_scale_factor: 1.0,
        ui_config,
        effective_resizable,
        applied_window_mode: effective_mode,
        applied_window_size: (effective_w, effective_h),
        pending_windowed_size: None,
    };
    app.sync_audio_on_startup();
    event_loop
        .run_app(&mut app)
        .map_err(|e| RenderError::Surface(e.to_string()))?;
    if let Some(err) = app.init_error {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zulvox_contract::parse_scene_json;

    #[test]
    fn camera_mouse_policy_matches_camera_kind_and_lock_cursor() {
        let fp_default = CameraComponent {
            kind: CameraKind::FirstPerson,
            ..CameraComponent::default()
        };
        assert_eq!(
            resolve_camera_mouse_policy(Some(&fp_default), false),
            CameraMousePolicy {
                mouse_look_enabled: true,
                auto_capture_on_start: true,
                capture_on_click: true,
            }
        );

        let fp_unlocked = CameraComponent {
            kind: CameraKind::FirstPerson,
            lock_cursor: Some(false),
            ..CameraComponent::default()
        };
        assert_eq!(
            resolve_camera_mouse_policy(Some(&fp_unlocked), true),
            CameraMousePolicy {
                mouse_look_enabled: true,
                auto_capture_on_start: false,
                capture_on_click: false,
            }
        );

        for kind in [
            CameraKind::ThirdPerson,
            CameraKind::Orbit,
            CameraKind::Follow,
        ] {
            let cam = CameraComponent {
                kind,
                ..CameraComponent::default()
            };
            assert_eq!(
                resolve_camera_mouse_policy(Some(&cam), false),
                CameraMousePolicy {
                    mouse_look_enabled: true,
                    auto_capture_on_start: false,
                    capture_on_click: true,
                }
            );
        }

        let fixed = CameraComponent {
            kind: CameraKind::Fixed,
            ..CameraComponent::default()
        };
        assert_eq!(
            resolve_camera_mouse_policy(Some(&fixed), true),
            CameraMousePolicy {
                mouse_look_enabled: true,
                auto_capture_on_start: false,
                capture_on_click: false,
            }
        );
    }

    #[test]
    fn look_delta_submission_emits_both_unclamped_and_normalized_axes_and_resets() {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "LookDeltaTest", "space": "3d" },
            "entities": []
        });
        let mut world =
            World::from_scene(parse_scene_json(&json.to_string()).expect("parse"), None, 1);
        let mut pending = [240.0_f64, -60.0_f64];
        assert!(submit_look_delta_to_world(&mut world, &mut pending));
        assert_eq!(pending, [0.0, 0.0]);
        assert_eq!(world.player_look_delta(0), [240.0, -60.0]);
        assert_eq!(world.player_input(0).axis("look"), [1.0, -0.5]);

        // Subsequent empty delta is a no-op.
        assert!(!submit_look_delta_to_world(&mut world, &mut pending));
    }

    #[test]
    fn key_code_name_maps_all_required_keys() {
        assert_eq!(key_code_name(KeyCode::KeyP), Some("KeyP"));
        assert_eq!(key_code_name(KeyCode::KeyZ), Some("KeyZ"));
        assert_eq!(key_code_name(KeyCode::KeyX), Some("KeyX"));
        assert_eq!(key_code_name(KeyCode::KeyM), Some("KeyM"));
        assert_eq!(key_code_name(KeyCode::KeyB), Some("KeyB"));
        assert_eq!(key_code_name(KeyCode::KeyH), Some("KeyH"));
        assert_eq!(key_code_name(KeyCode::KeyN), Some("KeyN"));
        assert_eq!(key_code_name(KeyCode::KeyT), Some("KeyT"));
        assert_eq!(key_code_name(KeyCode::KeyV), Some("KeyV"));
        assert_eq!(key_code_name(KeyCode::KeyY), Some("KeyY"));
        assert_eq!(key_code_name(KeyCode::Digit0), Some("Digit0"));
        assert_eq!(key_code_name(KeyCode::Digit7), Some("Digit7"));
        assert_eq!(key_code_name(KeyCode::Digit8), Some("Digit8"));
        assert_eq!(key_code_name(KeyCode::Digit9), Some("Digit9"));
        assert_eq!(key_code_name(KeyCode::Backspace), Some("Backspace"));
        assert_eq!(key_code_name(KeyCode::Minus), Some("Minus"));
        assert_eq!(key_code_name(KeyCode::Equal), Some("Equal"));
        assert_eq!(key_code_name(KeyCode::Enter), Some("Enter"));
        assert_eq!(key_code_name(KeyCode::Space), Some("Space"));
        assert_eq!(key_code_name(KeyCode::Tab), Some("Tab"));
        assert_eq!(key_code_name(KeyCode::ArrowUp), Some("ArrowUp"));
        assert_eq!(key_code_name(KeyCode::ArrowDown), Some("ArrowDown"));
        assert_eq!(key_code_name(KeyCode::ArrowLeft), Some("ArrowLeft"));
        assert_eq!(key_code_name(KeyCode::ArrowRight), Some("ArrowRight"));
    }

    fn make_platformer_input_map() -> InputMapConfig {
        use zulvox_contract::{InputActionDecl, InputActionKind};

        let mut gameplay = BTreeMap::new();
        gameplay.insert(
            "move".to_string(),
            InputActionDecl {
                kind: InputActionKind::Axis2,
                keys: vec![
                    "ArrowUp".to_string(),
                    "ArrowDown".to_string(),
                    "ArrowLeft".to_string(),
                    "ArrowRight".to_string(),
                ],
                mouse: None,
                gamepad: Some("left-stick".to_string()),
            },
        );
        gameplay.insert(
            "jump".to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec!["Space".to_string(), "KeyK".to_string(), "KeyX".to_string()],
                mouse: None,
                gamepad: Some("south".to_string()),
            },
        );
        gameplay.insert(
            "shoot".to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec!["KeyJ".to_string(), "KeyZ".to_string()],
                mouse: None,
                gamepad: Some("west".to_string()),
            },
        );
        gameplay.insert(
            "pauseMenu".to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec!["KeyP".to_string(), "Tab".to_string()],
                mouse: None,
                gamepad: Some("start".to_string()),
            },
        );

        let mut pause_menu = BTreeMap::new();
        pause_menu.insert(
            "move".to_string(),
            InputActionDecl {
                kind: InputActionKind::Axis2,
                keys: vec![
                    "ArrowUp".to_string(),
                    "ArrowDown".to_string(),
                    "ArrowLeft".to_string(),
                    "ArrowRight".to_string(),
                ],
                mouse: None,
                gamepad: Some("left-stick".to_string()),
            },
        );
        pause_menu.insert(
            "shoot".to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec!["KeyJ".to_string(), "KeyZ".to_string()],
                mouse: None,
                gamepad: Some("west".to_string()),
            },
        );
        pause_menu.insert(
            "pauseMenu".to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec!["KeyP".to_string(), "Tab".to_string()],
                mouse: None,
                gamepad: Some("start".to_string()),
            },
        );

        let mut contexts = BTreeMap::new();
        contexts.insert("gameplay".to_string(), gameplay);
        contexts.insert("pause_menu".to_string(), pause_menu);
        InputMapConfig {
            default_context: "gameplay".to_string(),
            contexts,
            action_triggers: BTreeMap::new(),
        }
    }

    #[test]
    fn map_button_action_honors_active_input_context() {
        let input_map = make_platformer_input_map();
        let rebinds = BTreeMap::new();

        // In gameplay, jump keys and pauseMenu/shoot keys resolve.
        assert_eq!(
            resolve_button_action(&input_map, "gameplay", &rebinds, "Space").as_deref(),
            Some("jump")
        );
        assert_eq!(
            resolve_button_action(&input_map, "gameplay", &rebinds, "KeyK").as_deref(),
            Some("jump")
        );
        assert_eq!(
            resolve_button_action(&input_map, "gameplay", &rebinds, "KeyX").as_deref(),
            Some("jump")
        );
        assert_eq!(
            resolve_button_action(&input_map, "gameplay", &rebinds, "KeyP").as_deref(),
            Some("pauseMenu")
        );
        assert_eq!(
            resolve_button_action(&input_map, "gameplay", &rebinds, "KeyZ").as_deref(),
            Some("shoot")
        );

        // In pause_menu, jump is omitted so Space/KeyK/KeyX are masked, while pauseMenu/shoot work.
        assert_eq!(
            resolve_button_action(&input_map, "pause_menu", &rebinds, "Space"),
            None
        );
        assert_eq!(
            resolve_button_action(&input_map, "pause_menu", &rebinds, "KeyK"),
            None
        );
        assert_eq!(
            resolve_button_action(&input_map, "pause_menu", &rebinds, "KeyX"),
            None
        );
        assert_eq!(
            resolve_button_action(&input_map, "pause_menu", &rebinds, "KeyP").as_deref(),
            Some("pauseMenu")
        );
        assert_eq!(
            resolve_button_action(&input_map, "pause_menu", &rebinds, "Tab").as_deref(),
            Some("pauseMenu")
        );
        assert_eq!(
            resolve_button_action(&input_map, "pause_menu", &rebinds, "KeyZ").as_deref(),
            Some("shoot")
        );

        // Empty or unknown context falls back to default_context ("gameplay").
        assert_eq!(
            resolve_button_action(&input_map, "", &rebinds, "Space").as_deref(),
            Some("jump")
        );
        assert_eq!(
            resolve_button_action(&input_map, "unknown", &rebinds, "Space").as_deref(),
            Some("jump")
        );

        // Rebind overrides still obey context masking.
        let mut custom_rebinds = BTreeMap::new();
        custom_rebinds.insert("jump".to_string(), vec!["KeyM".to_string()]);
        assert_eq!(
            resolve_button_action(&input_map, "gameplay", &custom_rebinds, "KeyM").as_deref(),
            Some("jump")
        );
        assert_eq!(
            resolve_button_action(&input_map, "pause_menu", &custom_rebinds, "KeyM"),
            None
        );
    }

    #[test]
    fn xinput_mapping_handles_deadzone_dpad_and_buttons() {
        // Inside deadzone (<= 7849) produces zero.
        let dead = xinput_move_axis(GamepadSnapshot {
            buttons: 0,
            thumb_lx: 7849,
            thumb_ly: -7849,
        });
        assert_eq!(dead, [0.0, 0.0]);

        // Above deadzone scales by 32767.0 and clamps to [-1, 1].
        let right_full = xinput_move_axis(GamepadSnapshot {
            buttons: 0,
            thumb_lx: 32767,
            thumb_ly: -32768,
        });
        assert_eq!(right_full, [1.0, -1.0]);

        let half = xinput_move_axis(GamepadSnapshot {
            buttons: 0,
            thumb_lx: 16384,
            thumb_ly: 0,
        });
        assert!((half[0] - (16384.0 / 32767.0)).abs() < 1e-5);
        assert_eq!(half[1], 0.0);

        // D-pad combines cleanly and clamps to [-1, 1].
        let dpad = xinput_move_axis(GamepadSnapshot {
            buttons: XINPUT_DPAD_LEFT | XINPUT_DPAD_UP,
            thumb_lx: -16000,
            thumb_ly: 0,
        });
        assert_eq!(dpad, [-1.0, 1.0]);

        // Gamepad button mapping honors active context.
        let input_map = make_platformer_input_map();
        assert_eq!(
            resolve_gamepad_button_action(&input_map, "gameplay", "south").as_deref(),
            Some("jump")
        );
        assert_eq!(
            resolve_gamepad_button_action(&input_map, "gameplay", "west").as_deref(),
            Some("shoot")
        );
        assert_eq!(
            resolve_gamepad_button_action(&input_map, "gameplay", "start").as_deref(),
            Some("pauseMenu")
        );
        assert_eq!(
            resolve_gamepad_button_action(&input_map, "pause_menu", "south"),
            None
        );
        assert_eq!(
            resolve_gamepad_button_action(&input_map, "pause_menu", "start").as_deref(),
            Some("pauseMenu")
        );
    }

    #[test]
    fn window_settings_prefer_storage_paths_over_read_only_project_root() {
        assert!(WindowRunOptions::default().storage_paths.is_none());

        let base = std::env::temp_dir().join(format!(
            "zulvox_window_storage_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pak_cache_dir = base.join("pak-cache");
        let user_base_dir = base.join("user-data");
        std::fs::create_dir_all(&pak_cache_dir).unwrap();

        let paths = StoragePaths::resolve_with_user_data_base(
            "com.example.windowtest",
            Some("p1"),
            &pak_cache_dir,
            None,
            &user_base_dir,
        )
        .expect("resolve storage paths");

        let mut doc = SettingsDocument::default();
        doc.width = 1600;
        doc.height = 900;
        doc.ui_scale = Some(1.25);

        let saved_path = save_window_settings(Some(&paths), Some(&pak_cache_dir), &doc)
            .expect("save to storage");
        assert_eq!(saved_path, paths.settings_path());
        assert!(
            !pak_cache_dir.join("settings.json").exists(),
            "read-only project_root/pak cache must remain untouched when storage_paths is Some"
        );

        let (loaded, present) =
            load_window_settings_with_presence(Some(&paths), Some(&pak_cache_dir));
        assert!(present);
        assert_eq!(loaded.width, 1600);
        assert_eq!(loaded.height, 900);
        assert_eq!(loaded.ui_scale, Some(1.25));

        // Fallback when storage_paths is None writes to project_root/settings.json.
        let mut fallback_doc = SettingsDocument::default();
        fallback_doc.width = 1280;
        fallback_doc.height = 720;
        let fb_path =
            save_window_settings(None, Some(&pak_cache_dir), &fallback_doc).expect("save fallback");
        assert_eq!(fb_path, pak_cache_dir.join("settings.json"));
        let (fb_loaded, fb_present) =
            load_window_settings_with_presence(None, Some(&pak_cache_dir));
        assert!(fb_present);
        assert_eq!(fb_loaded.width, 1280);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn unfocused_window_ignores_gamepad_polling_and_resets_on_focus_transitions() {
        let input_map = make_platformer_input_map();
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "FocusGamepadTest", "space": "3d" },
            "entities": []
        });
        let mut world =
            World::from_scene(parse_scene_json(&json.to_string()).expect("parse"), None, 1);
        let mut state = WindowInputState::new("gameplay".to_string(), BTreeMap::new(), 1);
        assert!(state.window_focused);

        // Held gamepad button + stick while focused apply to World.
        state.apply_gamepad_state(&input_map, XINPUT_A, [0.75, 0.25], &mut world, false);
        assert!(world.player_input(0).held("jump"));
        assert_eq!(state.prev_gamepad_buttons, XINPUT_A);
        assert_eq!(state.last_gamepad_move, [0.75, 0.25]);

        // Focus loss reconciles held inputs and clears gamepad state.
        state.set_window_focused(false, &mut world, false);
        assert!(!state.window_focused);
        assert!(!world.player_input(0).held("jump"));
        assert_eq!(world.player_input(0).axis("move"), [0.0, 0.0]);
        assert_eq!(state.prev_gamepad_buttons, 0);
        assert_eq!(state.last_gamepad_move, [0.0, 0.0]);

        // Subsequent gamepad polls while unfocused must not re-apply inputs or stick state.
        state.apply_gamepad_state(
            &input_map,
            XINPUT_A | XINPUT_X,
            [1.0, 1.0],
            &mut world,
            false,
        );
        assert!(!world.player_input(0).held("jump"));
        assert!(!world.player_input(0).held("shoot"));
        assert_eq!(world.player_input(0).axis("move"), [0.0, 0.0]);
        assert_eq!(state.prev_gamepad_buttons, 0);
        assert_eq!(state.last_gamepad_move, [0.0, 0.0]);

        // Regaining focus resets prior gamepad state and accepts new inputs cleanly.
        state.set_window_focused(true, &mut world, false);
        assert!(state.window_focused);
        assert_eq!(state.prev_gamepad_buttons, 0);
        assert_eq!(state.last_gamepad_move, [0.0, 0.0]);
        state.apply_gamepad_state(&input_map, XINPUT_X, [0.0, 0.5], &mut world, false);
        assert!(world.player_input(0).held("shoot"));
        assert_eq!(world.player_input(0).axis("move"), [0.0, 0.5]);
    }
}
