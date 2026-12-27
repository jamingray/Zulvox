//! Full per-device input routing, configurable dead zones/bindings, multi-controller polling,
//! rumble routing, and unified [`StepClock`] fixed-timestep policy.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use zulvox_contract::{InputMapConfig, SettingsDocument};
use zulvox_net::{BTN_INTERACT, BTN_JUMP, PlayerFrameInput};
use zulvox_sim::{InputCommand, RumbleCommand, World};

/// Default catch-up tick cap per rendered frame.
pub const DEFAULT_MAX_CATCHUP_TICKS: u32 = 4;

/// Default radial stick dead zone (matches standard XInput left thumb dead zone `7849 / 32767`).
pub const DEFAULT_STICK_DEADZONE: f32 = 7849.0 / 32767.0;

/// Default normalized trigger press threshold (`0.0..=0.99`).
pub const DEFAULT_TRIGGER_THRESHOLD: f32 = 0.25;

/// Key in `SettingsDocument.custom` storing [`InputRoutingSettings`] without mutating frozen `v3.4.0` schemas.
pub const SETTINGS_INPUT_ROUTING_KEY: &str = "inputRouting";

pub const XINPUT_DPAD_UP: u16 = 0x0001;
pub const XINPUT_DPAD_DOWN: u16 = 0x0002;
pub const XINPUT_DPAD_LEFT: u16 = 0x0004;
pub const XINPUT_DPAD_RIGHT: u16 = 0x0008;
pub const XINPUT_START: u16 = 0x0010;
pub const XINPUT_BACK: u16 = 0x0020;
pub const XINPUT_LEFT_THUMB: u16 = 0x0040;
pub const XINPUT_RIGHT_THUMB: u16 = 0x0080;
pub const XINPUT_LEFT_SHOULDER: u16 = 0x0100;
pub const XINPUT_RIGHT_SHOULDER: u16 = 0x0200;
pub const XINPUT_A: u16 = 0x1000;
pub const XINPUT_B: u16 = 0x2000;
pub const XINPUT_X: u16 = 0x4000;
pub const XINPUT_Y: u16 = 0x8000;

/// Canonical XInput digital button to semantic binding name mapping.
pub const GAMEPAD_BUTTON_BINDINGS: &[(u16, &str)] = &[
    (XINPUT_A, "south"),
    (XINPUT_X, "west"),
    (XINPUT_B, "east"),
    (XINPUT_Y, "north"),
    (XINPUT_LEFT_SHOULDER, "left-bumper"),
    (XINPUT_RIGHT_SHOULDER, "right-bumper"),
    (XINPUT_LEFT_THUMB, "left-stick-press"),
    (XINPUT_RIGHT_THUMB, "right-stick-press"),
    (XINPUT_START, "start"),
];

/// Fixed-timestep frame accumulator shared across native Play window and Studio Editor playback.
///
/// Accumulator max clamp is `max(0.25, fixed_dt * max_catchup_ticks)` so low tick rates
/// (`1 Hz` = `1.0s`, `3 Hz` = `0.333s`) accumulate full ticks instead of starving at `0.25s`,
/// while high tick rates (`60 Hz`, `240 Hz`) cap catch-up ticks and hard pauses drop wall time.
#[derive(Debug, Clone)]
pub struct StepClock {
    pub accum_s: f64,
    pub last_frame: Instant,
    pub was_hard_paused: bool,
    pub max_catchup_ticks: u32,
}

impl Default for StepClock {
    fn default() -> Self {
        Self::new()
    }
}

impl StepClock {
    pub fn new() -> Self {
        Self::new_at(Instant::now())
    }

    pub fn new_at(now: Instant) -> Self {
        Self::with_max_catchup_ticks(now, DEFAULT_MAX_CATCHUP_TICKS)
    }

    pub fn with_max_catchup_ticks(now: Instant, max_catchup_ticks: u32) -> Self {
        Self {
            accum_s: 0.0,
            last_frame: now,
            was_hard_paused: false,
            max_catchup_ticks: max_catchup_ticks.max(1),
        }
    }

    pub fn reset(&mut self, now: Instant) {
        self.accum_s = 0.0;
        self.last_frame = now;
        self.was_hard_paused = false;
    }

    /// Maximum accumulator capacity in seconds for `fixed_dt`, ensuring low-Hz ticks (`1..=3 Hz`)
    /// never starve under a `0.25s` ceiling while keeping `60/240 Hz` catch-up bounded.
    pub fn max_accum_s(&self, fixed_dt: f64) -> f64 {
        let fdt = fixed_dt.max(1.0 / 240.0);
        (fdt * self.max_catchup_ticks.max(1) as f64).max(0.25)
    }

    /// Advances the accumulator using wall-clock timestamp `now`.
    pub fn begin_frame(
        &mut self,
        now: Instant,
        hard_paused: bool,
        net_stalled: bool,
        fixed_dt: f64,
    ) -> f64 {
        let raw_dt = now.saturating_duration_since(self.last_frame).as_secs_f64();
        self.last_frame = now;
        self.advance_dt(raw_dt, hard_paused, net_stalled, fixed_dt)
    }

    /// Advances the accumulator by an explicit delta `dt_s` in seconds.
    pub fn advance_dt(
        &mut self,
        dt_s: f64,
        hard_paused: bool,
        net_stalled: bool,
        fixed_dt: f64,
    ) -> f64 {
        let fdt = fixed_dt.max(1.0 / 240.0);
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
            self.accum_s = self.accum_s.min(fdt);
            return 0.0;
        }
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return 0.0;
        }
        let dt = dt_s.min(fdt.max(0.1));
        let max_accum = self.max_accum_s(fdt);
        self.accum_s = (self.accum_s + dt).min(max_accum);
        dt
    }

    /// Executes up to `max_catchup_ticks` fixed ticks while `accum_s >= fixed_dt`.
    pub fn step_ticks<F: FnMut()>(&mut self, fixed_dt: f64, mut on_tick: F) -> u32 {
        let fdt = fixed_dt.max(1.0 / 240.0);
        let cap = self.max_catchup_ticks.max(1);
        let mut ticks = 0u32;
        while ticks < cap && self.accum_s >= fdt {
            on_tick();
            self.accum_s -= fdt;
            ticks += 1;
        }
        self.clamp_after_cap(fdt, ticks);
        ticks
    }

    pub fn clamp_on_net_stall(&mut self, fixed_dt: f64) {
        self.accum_s = self.accum_s.min(fixed_dt.max(1.0 / 240.0) * 2.0);
    }

    pub fn clamp_after_cap(&mut self, fixed_dt: f64, ticks_run: u32) {
        if ticks_run >= self.max_catchup_ticks.max(1) {
            self.accum_s = self.accum_s.min(fixed_dt.max(1.0 / 240.0) * 2.0);
        }
    }
}

/// Raw snapshot of one XInput-compatible controller slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GamepadSnapshot {
    pub buttons: u16,
    pub left_trigger: u8,
    pub right_trigger: u8,
    pub thumb_lx: i16,
    pub thumb_ly: i16,
    pub thumb_rx: i16,
    pub thumb_ry: i16,
}

/// Hardware abstraction for polling up to 4 controller slots and driving rumble motors.
pub trait GamepadBackend {
    fn poll_slots(&mut self) -> [Option<GamepadSnapshot>; 4];
    fn set_rumble(&mut self, slot: u8, left_motor: f32, right_motor: f32);
}

#[cfg(target_os = "windows")]
mod xinput_ffi {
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

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct XInputVibration {
        pub w_left_motor_speed: u16,
        pub w_right_motor_speed: u16,
    }

    type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;
    type XInputSetStateFn = unsafe extern "system" fn(u32, *const XInputVibration) -> u32;

    struct XInputProcs {
        get_state: Option<XInputGetStateFn>,
        set_state: Option<XInputSetStateFn>,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }

    static XINPUT_PROCS: OnceLock<XInputProcs> = OnceLock::new();

    fn procs() -> &'static XInputProcs {
        XINPUT_PROCS.get_or_init(|| unsafe {
            for dll in [c"xinput1_4.dll", c"xinput9_1_0.dll"] {
                let h = LoadLibraryA(dll.as_ptr().cast::<u8>());
                if !h.is_null() {
                    let get_ptr = GetProcAddress(h, c"XInputGetState".as_ptr().cast::<u8>());
                    let set_ptr = GetProcAddress(h, c"XInputSetState".as_ptr().cast::<u8>());
                    let get_state = if get_ptr.is_null() {
                        None
                    } else {
                        Some(core::mem::transmute::<*mut c_void, XInputGetStateFn>(
                            get_ptr,
                        ))
                    };
                    let set_state = if set_ptr.is_null() {
                        None
                    } else {
                        Some(core::mem::transmute::<*mut c_void, XInputSetStateFn>(
                            set_ptr,
                        ))
                    };
                    if get_state.is_some() {
                        return XInputProcs {
                            get_state,
                            set_state,
                        };
                    }
                }
            }
            XInputProcs {
                get_state: None,
                set_state: None,
            }
        })
    }

    pub fn poll_all_slots() -> [Option<super::GamepadSnapshot>; 4] {
        let mut out = [None; 4];
        let Some(get_state) = procs().get_state else {
            return out;
        };
        for (slot, entry) in out.iter_mut().enumerate() {
            let mut state = XInputState::default();
            // SAFETY: `state` is properly aligned and initialized for `XInputGetState`.
            let res = unsafe { get_state(slot as u32, &mut state) };
            if res == 0 {
                *entry = Some(super::GamepadSnapshot {
                    buttons: state.gamepad.w_buttons,
                    left_trigger: state.gamepad.b_left_trigger,
                    right_trigger: state.gamepad.b_right_trigger,
                    thumb_lx: state.gamepad.s_thumb_lx,
                    thumb_ly: state.gamepad.s_thumb_ly,
                    thumb_rx: state.gamepad.s_thumb_rx,
                    thumb_ry: state.gamepad.s_thumb_ry,
                });
            }
        }
        out
    }

    pub fn set_slot_rumble(slot: u8, left_motor: f32, right_motor: f32) {
        if slot >= 4 {
            return;
        }
        let Some(set_state) = procs().set_state else {
            return;
        };
        let to_u16 = |v: f32| -> u16 {
            if v.is_finite() {
                (v.clamp(0.0, 1.0) * 65535.0).round() as u16
            } else {
                0
            }
        };
        let vib = XInputVibration {
            w_left_motor_speed: to_u16(left_motor),
            w_right_motor_speed: to_u16(right_motor),
        };
        // SAFETY: `vib` is a valid stack `XInputVibration` passed by const pointer for the duration of the call.
        let _ = unsafe { set_state(slot as u32, &vib) };
    }
}

/// Real Windows XInput backend polling all 4 slots (`0..4`) and driving `XInputSetState` haptics.
/// On non-Windows platforms this compiles cleanly as a disconnected/no-op backend.
#[derive(Debug, Default)]
pub struct WindowsXInputBackend {
    last_rumble: [(u16, u16); 4],
}

impl WindowsXInputBackend {
    pub fn new() -> Self {
        Self::default()
    }
}

impl GamepadBackend for WindowsXInputBackend {
    fn poll_slots(&mut self) -> [Option<GamepadSnapshot>; 4] {
        #[cfg(target_os = "windows")]
        {
            xinput_ffi::poll_all_slots()
        }
        #[cfg(not(target_os = "windows"))]
        {
            [None; 4]
        }
    }

    fn set_rumble(&mut self, slot: u8, left_motor: f32, right_motor: f32) {
        if slot >= 4 {
            return;
        }
        let to_u16 = |v: f32| -> u16 {
            if v.is_finite() {
                (v.clamp(0.0, 1.0) * 65535.0).round() as u16
            } else {
                0
            }
        };
        let pair = (to_u16(left_motor), to_u16(right_motor));
        if self.last_rumble[slot as usize] == pair && pair != (0, 0) {
            return;
        }
        self.last_rumble[slot as usize] = pair;
        #[cfg(target_os = "windows")]
        {
            xinput_ffi::set_slot_rumble(slot, left_motor, right_motor);
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (left_motor, right_motor);
        }
    }
}

/// Deterministic in-memory gamepad backend for automated multi-controller and rumble tests.
#[derive(Debug, Default, Clone)]
pub struct MockGamepadBackend {
    pub slots: [Option<GamepadSnapshot>; 4],
    pub rumble_state: [(f32, f32); 4],
    pub rumble_history: Vec<(u8, f32, f32)>,
}

impl MockGamepadBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_slot(&mut self, slot: u8, snapshot: Option<GamepadSnapshot>) {
        if let Some(entry) = self.slots.get_mut(slot as usize) {
            *entry = snapshot;
        }
    }

    pub fn disconnect_slot(&mut self, slot: u8) {
        self.set_slot(slot, None);
    }

    pub fn current_rumble(&self, slot: u8) -> (f32, f32) {
        self.rumble_state
            .get(slot as usize)
            .copied()
            .unwrap_or((0.0, 0.0))
    }

    pub fn clear_history(&mut self) {
        self.rumble_history.clear();
    }
}

impl GamepadBackend for MockGamepadBackend {
    fn poll_slots(&mut self) -> [Option<GamepadSnapshot>; 4] {
        self.slots
    }

    fn set_rumble(&mut self, slot: u8, left_motor: f32, right_motor: f32) {
        let Some(entry) = self.rumble_state.get_mut(slot as usize) else {
            return;
        };
        let clean = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let l = clean(left_motor);
        let r = clean(right_motor);
        *entry = (l, r);
        self.rumble_history.push((slot, l, r));
    }
}

/// Physical input device identifier used for per-player routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputDeviceId {
    KeyboardMouse,
    Gamepad(u8),
}

impl InputDeviceId {
    pub fn as_key_str(self) -> &'static str {
        match self {
            Self::KeyboardMouse => "keyboardMouse",
            Self::Gamepad(0) => "gamepad:0",
            Self::Gamepad(1) => "gamepad:1",
            Self::Gamepad(2) => "gamepad:2",
            Self::Gamepad(3) => "gamepad:3",
            Self::Gamepad(_) => "gamepad:invalid",
        }
    }

    pub fn from_key_str(s: &str) -> Option<Self> {
        match s.trim() {
            "keyboardMouse" | "keyboard_mouse" | "keyboard" => Some(Self::KeyboardMouse),
            _ => s
                .trim()
                .strip_prefix("gamepad:")
                .and_then(|rest| rest.parse::<u8>().ok())
                .filter(|&slot| slot < 4)
                .map(Self::Gamepad),
        }
    }
}

impl Serialize for InputDeviceId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_key_str())
    }
}

impl<'de> Deserialize<'de> for InputDeviceId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_key_str(&s)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid InputDeviceId '{s}'")))
    }
}

/// Individual physical input source tracked for per-action reference counting.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputSource {
    Key(String),
    GamepadButton { slot: u8, mask: u16 },
    GamepadTrigger { slot: u8, right: bool },
}

/// Serializable input routing, dead zone, axis inversion, and binding settings stored in
/// `SettingsDocument.custom["inputRouting"]` (plus `SettingsDocument.input_bindings`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputRoutingSettings {
    #[serde(default = "default_stick_deadzone")]
    pub stick_deadzone: f32,
    #[serde(default = "default_trigger_threshold")]
    pub trigger_threshold: f32,
    #[serde(default)]
    pub invert_move_x: bool,
    #[serde(default)]
    pub invert_move_y: bool,
    #[serde(default)]
    pub invert_look_x: bool,
    #[serde(default)]
    pub invert_look_y: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub keyboard_bindings: BTreeMap<String, Vec<String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub gamepad_bindings: BTreeMap<String, String>,
    #[serde(default = "default_device_assignments")]
    pub device_assignments: BTreeMap<InputDeviceId, u8>,
}

fn default_stick_deadzone() -> f32 {
    DEFAULT_STICK_DEADZONE
}

fn default_trigger_threshold() -> f32 {
    DEFAULT_TRIGGER_THRESHOLD
}

pub fn default_device_assignments() -> BTreeMap<InputDeviceId, u8> {
    let mut map = BTreeMap::new();
    map.insert(InputDeviceId::KeyboardMouse, 0);
    for slot in 0..4u8 {
        map.insert(InputDeviceId::Gamepad(slot), slot);
    }
    map
}

impl Default for InputRoutingSettings {
    fn default() -> Self {
        Self {
            stick_deadzone: DEFAULT_STICK_DEADZONE,
            trigger_threshold: DEFAULT_TRIGGER_THRESHOLD,
            invert_move_x: false,
            invert_move_y: false,
            invert_look_x: false,
            invert_look_y: false,
            keyboard_bindings: BTreeMap::new(),
            gamepad_bindings: BTreeMap::new(),
            device_assignments: default_device_assignments(),
        }
    }
}

impl InputRoutingSettings {
    pub fn sanitized(&self) -> Self {
        let mut out = self.clone();
        out.stick_deadzone = if out.stick_deadzone.is_finite() {
            out.stick_deadzone.clamp(0.0, 0.95)
        } else {
            DEFAULT_STICK_DEADZONE
        };
        out.trigger_threshold = if out.trigger_threshold.is_finite() {
            out.trigger_threshold.clamp(0.0, 0.99)
        } else {
            DEFAULT_TRIGGER_THRESHOLD
        };
        out.device_assignments = out
            .device_assignments
            .into_iter()
            .filter_map(|(dev, player)| match dev {
                InputDeviceId::KeyboardMouse => Some((dev, player.min(3))),
                InputDeviceId::Gamepad(s) if s < 4 => Some((dev, player.min(3))),
                InputDeviceId::Gamepad(_) => None,
            })
            .collect();
        out
    }

    /// Reads [`InputRoutingSettings`] from `SettingsDocument.custom["inputRouting"]` and
    /// `SettingsDocument.input_bindings`, falling back cleanly to defaults.
    pub fn from_settings_document(doc: &SettingsDocument) -> Self {
        let mut cfg = doc
            .custom
            .get(SETTINGS_INPUT_ROUTING_KEY)
            .and_then(|v| serde_json::from_value::<InputRoutingSettings>(v.clone()).ok())
            .unwrap_or_default();
        if !doc.input_bindings.is_empty() {
            cfg.keyboard_bindings = doc.input_bindings.clone();
        }
        cfg.sanitized()
    }

    /// Persists [`InputRoutingSettings`] into `SettingsDocument.input_bindings` and
    /// `SettingsDocument.custom["inputRouting"]` without altering the frozen `v3.4.0` schema.
    pub fn apply_to_settings_document(&self, doc: &mut SettingsDocument) {
        let clean = self.sanitized();
        doc.input_bindings = clean.keyboard_bindings.clone();
        let val = serde_json::to_value(&clean)
            .expect("InputRoutingSettings must serialize to JSON value");
        doc.custom
            .insert(SETTINGS_INPUT_ROUTING_KEY.to_string(), val);
    }
}

/// Applies radial scaled dead zone in `[0.0..=0.95]` to raw `i16` thumbstick axes.
pub fn apply_radial_deadzone(raw_x: i16, raw_y: i16, deadzone: f32) -> [f32; 2] {
    let dz = if deadzone.is_finite() {
        deadzone.clamp(0.0, 0.95)
    } else {
        DEFAULT_STICK_DEADZONE
    };
    let x = (raw_x as f32 / 32767.0).clamp(-1.0, 1.0);
    let y = (raw_y as f32 / 32767.0).clamp(-1.0, 1.0);
    let mag = (x * x + y * y).sqrt();
    if !mag.is_finite() || mag <= dz || mag <= 1e-6 {
        return [0.0, 0.0];
    }
    let scaled = ((mag - dz) / (1.0 - dz).max(1e-4)).clamp(0.0, 1.0);
    let nx = (x / mag) * scaled;
    let ny = (y / mag) * scaled;
    [nx.clamp(-1.0, 1.0), ny.clamp(-1.0, 1.0)]
}

/// Normalizes a raw `u8` analog trigger against `threshold` (`0.0..=0.99`).
pub fn trigger_value(raw: u8, threshold: f32) -> f32 {
    let thresh = if threshold.is_finite() {
        threshold.clamp(0.0, 0.99)
    } else {
        DEFAULT_TRIGGER_THRESHOLD
    };
    let norm = raw as f32 / 255.0;
    if raw == 0 || norm < thresh {
        0.0
    } else if thresh <= 1e-6 {
        norm.clamp(0.0, 1.0)
    } else {
        ((norm - thresh) / (1.0 - thresh)).clamp(0.0, 1.0)
    }
}

/// Returns `true` when raw `u8` trigger meets or exceeds `threshold`.
pub fn trigger_pressed(raw: u8, threshold: f32) -> bool {
    let thresh = if threshold.is_finite() {
        threshold.clamp(0.0, 0.99)
    } else {
        DEFAULT_TRIGGER_THRESHOLD
    };
    let norm = raw as f32 / 255.0;
    if thresh <= 1e-6 {
        raw > 0
    } else {
        norm >= thresh
    }
}

/// Resolves a keyboard key name (`"Space"`, `"KeyE"`, ...) to a semantic action in `input_map`.
pub fn resolve_keyboard_action(
    input_map: &InputMapConfig,
    active_context: &str,
    keyboard_overrides: &BTreeMap<String, Vec<String>>,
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
    for (action_name, keys) in keyboard_overrides {
        if action_name != "move"
            && action_name != "look"
            && ctx.contains_key(action_name)
            && keys.iter().any(|k| k == key_name)
        {
            return Some(action_name.clone());
        }
    }
    for (action_name, decl) in ctx {
        if action_name != "move"
            && action_name != "look"
            && !keyboard_overrides.contains_key(action_name)
            && decl.keys.iter().any(|k| k == key_name)
        {
            return Some(action_name.clone());
        }
    }
    None
}

/// Resolves a semantic gamepad binding (`"south"`, `"west"`, `"left-trigger"`, ...) to an action.
pub fn resolve_gamepad_action(
    input_map: &InputMapConfig,
    active_context: &str,
    gamepad_overrides: &BTreeMap<String, String>,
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
    for (action_name, binding) in gamepad_overrides {
        if action_name != "move"
            && action_name != "look"
            && ctx.contains_key(action_name)
            && binding == gamepad_binding
        {
            return Some(action_name.clone());
        }
    }
    for (action_name, decl) in ctx {
        if action_name != "move"
            && action_name != "look"
            && !gamepad_overrides.contains_key(action_name)
            && decl.gamepad.as_deref() == Some(gamepad_binding)
        {
            return Some(action_name.clone());
        }
    }
    None
}

/// Active haptic state tracked per gamepad slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveRumble {
    pub left_motor: f32,
    pub right_motor: f32,
    pub remaining_s: f64,
}

/// Full per-device input router with per-action source refcounting, configurable dead zones/axes,
/// multi-controller polling (`0..4`), device unplug/swap reconciliation, and rumble routing.
#[derive(Debug, Clone)]
pub struct InputRouter {
    pub config: InputRoutingSettings,
    pub active_input_context: String,
    pub window_focused: bool,
    pub overlay_open: bool,
    pub local_split_players: u8,
    pub pressed_keys: BTreeSet<String>,
    pub active_key_actions: BTreeMap<String, (u8, String)>,
    pub action_sources: BTreeMap<(u8, String), BTreeSet<InputSource>>,
    pub connected_slots: [bool; 4],
    prev_slot_buttons: [u16; 4],
    prev_slot_triggers: [[bool; 2]; 4],
    active_slot_button_actions: [BTreeMap<u16, (u8, String)>; 4],
    active_slot_trigger_actions: [[Option<(u8, String)>; 2]; 4],
    slot_move_axes: [[f32; 2]; 4],
    slot_look_axes: [[f32; 2]; 4],
    prev_player_move: [[f32; 2]; 4],
    prev_player_look: [[f32; 2]; 4],
    active_rumble: [Option<ActiveRumble>; 4],
    pub rmb_held: bool,
    pub pending_look_delta: [f64; 2],
}

impl InputRouter {
    pub fn new(
        active_input_context: String,
        config: InputRoutingSettings,
        local_split_players: u8,
    ) -> Self {
        Self {
            config: config.sanitized(),
            active_input_context,
            window_focused: true,
            overlay_open: false,
            local_split_players: local_split_players.clamp(1, 4),
            pressed_keys: BTreeSet::new(),
            active_key_actions: BTreeMap::new(),
            action_sources: BTreeMap::new(),
            connected_slots: [false; 4],
            prev_slot_buttons: [0; 4],
            prev_slot_triggers: [[false; 2]; 4],
            active_slot_button_actions: [
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
            ],
            active_slot_trigger_actions: std::array::from_fn(|_| [None, None]),
            slot_move_axes: [[0.0, 0.0]; 4],
            slot_look_axes: [[0.0, 0.0]; 4],
            prev_player_move: [[0.0, 0.0]; 4],
            prev_player_look: [[0.0, 0.0]; 4],
            active_rumble: [None; 4],
            rmb_held: false,
            pending_look_delta: [0.0, 0.0],
        }
    }

    pub fn from_settings(
        active_input_context: String,
        settings: &SettingsDocument,
        local_split_players: u8,
    ) -> Self {
        Self::new(
            active_input_context,
            InputRoutingSettings::from_settings_document(settings),
            local_split_players,
        )
    }

    pub fn is_suppressed(&self) -> bool {
        !self.window_focused || self.overlay_open
    }

    pub fn device_player(&self, device: InputDeviceId) -> Option<u8> {
        self.config
            .device_assignments
            .get(&device)
            .copied()
            .map(|p| p.min(3))
    }

    pub fn action_source_count(&self, player: u8, action: &str) -> usize {
        self.action_sources
            .get(&(player, action.to_string()))
            .map_or(0, BTreeSet::len)
    }

    pub fn is_action_held(&self, player: u8, action: &str) -> bool {
        self.action_source_count(player, action) > 0
    }

    pub fn active_rumble(&self, slot: u8) -> Option<ActiveRumble> {
        self.active_rumble.get(slot as usize).copied().flatten()
    }

    fn add_source(&mut self, player: u8, action: &str, source: InputSource) -> bool {
        let key = (player, action.to_string());
        let set = self.action_sources.entry(key).or_default();
        let was_empty = set.is_empty();
        set.insert(source);
        was_empty && !set.is_empty()
    }

    fn remove_source(&mut self, player: u8, action: &str, source: &InputSource) -> bool {
        let key = (player, action.to_string());
        let Some(set) = self.action_sources.get_mut(&key) else {
            return false;
        };
        let existed = set.remove(source);
        if set.is_empty() {
            self.action_sources.remove(&key);
            existed
        } else {
            false
        }
    }

    fn release_sources_matching<F>(
        &mut self,
        mut predicate: F,
        mut world: Option<&mut World>,
        net_active: bool,
    ) where
        F: FnMut(&InputSource) -> bool,
    {
        let mut released: Vec<(u8, String)> = Vec::new();
        let keys: Vec<(u8, String)> = self.action_sources.keys().cloned().collect();
        for key in keys {
            if let Some(set) = self.action_sources.get_mut(&key) {
                let before = set.len();
                set.retain(|src| !predicate(src));
                if before > 0 && set.is_empty() {
                    self.action_sources.remove(&key);
                    released.push(key);
                }
            }
        }
        if !net_active && let Some(ref mut w) = world {
            for (pidx, action) in released {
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
        }
    }

    /// Reassigns `device` to `player` (`Some(0..=3)` or `None` to unassign), cleanly releasing
    /// any actions/axes held by `device` on its previous player so no inputs stick.
    pub fn set_device_player(
        &mut self,
        device: InputDeviceId,
        player: Option<u8>,
        mut world: Option<&mut World>,
        input_map: &InputMapConfig,
        net_active: bool,
        backend: &mut dyn GamepadBackend,
    ) {
        self.reconcile_device(device, world.as_deref_mut(), input_map, net_active, backend);
        match (device, player) {
            (InputDeviceId::Gamepad(slot), _) if slot >= 4 => return,
            (_, Some(p)) => {
                self.config.device_assignments.insert(device, p.min(3));
            }
            (_, None) => {
                self.config.device_assignments.remove(&device);
            }
        }
        if let Some(w) = world {
            self.sync_all_player_axes(input_map, w, net_active);
        }
    }

    /// Swaps the player assignments of `a` and `b`, reconciling held inputs cleanly on both devices.
    pub fn swap_device_players(
        &mut self,
        a: InputDeviceId,
        b: InputDeviceId,
        mut world: Option<&mut World>,
        input_map: &InputMapConfig,
        net_active: bool,
        backend: &mut dyn GamepadBackend,
    ) {
        if a == b {
            return;
        }
        self.reconcile_device(a, world.as_deref_mut(), input_map, net_active, backend);
        self.reconcile_device(b, world.as_deref_mut(), input_map, net_active, backend);
        let pa = self.config.device_assignments.get(&a).copied();
        let pb = self.config.device_assignments.get(&b).copied();
        match pb {
            Some(p) => {
                self.config.device_assignments.insert(a, p.min(3));
            }
            None => {
                self.config.device_assignments.remove(&a);
            }
        }
        match pa {
            Some(p) => {
                self.config.device_assignments.insert(b, p.min(3));
            }
            None => {
                self.config.device_assignments.remove(&b);
            }
        }
        if let Some(w) = world {
            self.sync_all_player_axes(input_map, w, net_active);
        }
    }

    fn reconcile_device(
        &mut self,
        device: InputDeviceId,
        mut world: Option<&mut World>,
        input_map: &InputMapConfig,
        net_active: bool,
        backend: &mut dyn GamepadBackend,
    ) {
        match device {
            InputDeviceId::KeyboardMouse => {
                self.pressed_keys.clear();
                self.active_key_actions.clear();
                self.rmb_held = false;
                self.pending_look_delta = [0.0, 0.0];
                self.release_sources_matching(
                    |src| matches!(src, InputSource::Key(_)),
                    world.as_deref_mut(),
                    net_active,
                );
            }
            InputDeviceId::Gamepad(slot) if slot < 4 => {
                let s = slot as usize;
                self.prev_slot_buttons[s] = 0;
                self.prev_slot_triggers[s] = [false, false];
                self.active_slot_button_actions[s].clear();
                self.active_slot_trigger_actions[s] = [None, None];
                self.slot_move_axes[s] = [0.0, 0.0];
                self.slot_look_axes[s] = [0.0, 0.0];
                if self.active_rumble[s].take().is_some() {
                    backend.set_rumble(slot, 0.0, 0.0);
                }
                self.release_sources_matching(
                    |src| {
                        matches!(
                            src,
                            InputSource::GamepadButton { slot: src_slot, .. }
                                | InputSource::GamepadTrigger { slot: src_slot, .. }
                                if *src_slot == slot
                        )
                    },
                    world.as_deref_mut(),
                    net_active,
                );
            }
            InputDeviceId::Gamepad(_) => {}
        }
        if let Some(w) = world {
            self.sync_all_player_axes(input_map, w, net_active);
        }
    }

    pub fn apply_settings(
        &mut self,
        settings: InputRoutingSettings,
        mut world: Option<&mut World>,
        input_map: &InputMapConfig,
        net_active: bool,
        backend: &mut dyn GamepadBackend,
    ) {
        self.reconcile_inputs(world.as_deref_mut(), net_active, backend);
        self.config = settings.sanitized();
        if let Some(w) = world {
            self.sync_all_player_axes(input_map, w, net_active);
        }
    }

    fn keyboard_move_axis(&self, input_map: &InputMapConfig) -> [f32; 2] {
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        let arrow_right_unbound = resolve_keyboard_action(
            input_map,
            &self.active_input_context,
            &self.config.keyboard_bindings,
            "ArrowRight",
        )
        .is_none();
        let arrow_left_unbound = resolve_keyboard_action(
            input_map,
            &self.active_input_context,
            &self.config.keyboard_bindings,
            "ArrowLeft",
        )
        .is_none();
        let arrow_up_unbound = resolve_keyboard_action(
            input_map,
            &self.active_input_context,
            &self.config.keyboard_bindings,
            "ArrowUp",
        )
        .is_none();
        let arrow_down_unbound = resolve_keyboard_action(
            input_map,
            &self.active_input_context,
            &self.config.keyboard_bindings,
            "ArrowDown",
        )
        .is_none();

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
        if self.config.invert_move_x {
            x = -x;
        }
        if self.config.invert_move_y {
            y = -y;
        }
        [x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)]
    }

    fn compute_player_axes(&self, input_map: &InputMapConfig, player: u8) -> ([f32; 2], [f32; 2]) {
        let mut mv = if self.device_player(InputDeviceId::KeyboardMouse) == Some(player) {
            self.keyboard_move_axis(input_map)
        } else {
            [0.0, 0.0]
        };
        let mut lk = [0.0_f32, 0.0_f32];
        for slot in 0..4u8 {
            if self.device_player(InputDeviceId::Gamepad(slot)) == Some(player) {
                let s = slot as usize;
                mv[0] += self.slot_move_axes[s][0];
                mv[1] += self.slot_move_axes[s][1];
                lk[0] += self.slot_look_axes[s][0];
                lk[1] += self.slot_look_axes[s][1];
            }
        }
        (
            [mv[0].clamp(-1.0, 1.0), mv[1].clamp(-1.0, 1.0)],
            [lk[0].clamp(-1.0, 1.0), lk[1].clamp(-1.0, 1.0)],
        )
    }

    fn sync_player_axes(&mut self, input_map: &InputMapConfig, world: &mut World, player: u8) {
        let p = player.min(3) as usize;
        let (mv, lk) = self.compute_player_axes(input_map, player);
        if self.prev_player_move[p] != mv {
            self.prev_player_move[p] = mv;
            world.apply_player_input(
                player,
                InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some(mv),
                    frames: None,
                },
            );
        }
        if self.prev_player_look[p] != lk {
            self.prev_player_look[p] = lk;
            world.apply_player_input(
                player,
                InputCommand {
                    action: "look".to_string(),
                    pressed: None,
                    axis: Some(lk),
                    frames: None,
                },
            );
        }
    }

    pub fn sync_all_player_axes(
        &mut self,
        input_map: &InputMapConfig,
        world: &mut World,
        net_active: bool,
    ) {
        if net_active {
            return;
        }
        for p in 0..4u8 {
            self.sync_player_axes(input_map, world, p);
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
        if self.is_suppressed() && pressed {
            return;
        }
        let kb_player = self.device_player(InputDeviceId::KeyboardMouse);
        if pressed {
            if self.pressed_keys.insert(key_name.to_string())
                && let Some(pidx) = kb_player
                && !net_active
                && let Some(action) = resolve_keyboard_action(
                    input_map,
                    &self.active_input_context,
                    &self.config.keyboard_bindings,
                    key_name,
                )
            {
                self.active_key_actions
                    .insert(key_name.to_string(), (pidx, action.clone()));
                if self.add_source(pidx, &action, InputSource::Key(key_name.to_string()))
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
            && !net_active
            && let Some((pidx, action)) = self.active_key_actions.remove(key_name).or_else(|| {
                let p = kb_player?;
                let act = resolve_keyboard_action(
                    input_map,
                    &self.active_input_context,
                    &self.config.keyboard_bindings,
                    key_name,
                )?;
                Some((p, act))
            })
            && self.remove_source(pidx, &action, &InputSource::Key(key_name.to_string()))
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
        if let (Some(w), Some(pidx)) = (world, kb_player)
            && !net_active
        {
            self.sync_player_axes(input_map, w, pidx);
        }
    }

    fn slot_move_and_look(&self, snap: GamepadSnapshot) -> ([f32; 2], [f32; 2]) {
        let mut ls =
            apply_radial_deadzone(snap.thumb_lx, snap.thumb_ly, self.config.stick_deadzone);
        if (snap.buttons & XINPUT_DPAD_RIGHT) != 0 {
            ls[0] += 1.0;
        }
        if (snap.buttons & XINPUT_DPAD_LEFT) != 0 {
            ls[0] -= 1.0;
        }
        if (snap.buttons & XINPUT_DPAD_UP) != 0 {
            ls[1] += 1.0;
        }
        if (snap.buttons & XINPUT_DPAD_DOWN) != 0 {
            ls[1] -= 1.0;
        }
        if self.config.invert_move_x {
            ls[0] = -ls[0];
        }
        if self.config.invert_move_y {
            ls[1] = -ls[1];
        }

        let mut rs =
            apply_radial_deadzone(snap.thumb_rx, snap.thumb_ry, self.config.stick_deadzone);
        if self.config.invert_look_x {
            rs[0] = -rs[0];
        }
        if self.config.invert_look_y {
            rs[1] = -rs[1];
        }
        (
            [ls[0].clamp(-1.0, 1.0), ls[1].clamp(-1.0, 1.0)],
            [rs[0].clamp(-1.0, 1.0), rs[1].clamp(-1.0, 1.0)],
        )
    }

    /// Polls all 4 gamepad slots from `backend` and routes inputs to assigned players.
    pub fn poll_gamepads(
        &mut self,
        input_map: &InputMapConfig,
        world: &mut World,
        backend: &mut dyn GamepadBackend,
        net_active: bool,
        allow_escape_event: bool,
    ) {
        let slots = backend.poll_slots();
        self.apply_gamepad_slots(
            slots,
            input_map,
            world,
            backend,
            net_active,
            allow_escape_event,
        );
    }

    /// Applies an explicit 4-slot snapshot array (handles unplugging, button edges, triggers, and axes).
    pub fn apply_gamepad_slots(
        &mut self,
        slots: [Option<GamepadSnapshot>; 4],
        input_map: &InputMapConfig,
        world: &mut World,
        backend: &mut dyn GamepadBackend,
        net_active: bool,
        allow_escape_event: bool,
    ) {
        if self.is_suppressed() || net_active {
            for slot in 0..4u8 {
                self.connected_slots[slot as usize] = slots[slot as usize].is_some();
                if self.prev_slot_buttons[slot as usize] != 0
                    || self.prev_slot_triggers[slot as usize] != [false, false]
                    || self.slot_move_axes[slot as usize] != [0.0, 0.0]
                    || self.slot_look_axes[slot as usize] != [0.0, 0.0]
                    || self.active_rumble[slot as usize].is_some()
                {
                    self.reconcile_device(
                        InputDeviceId::Gamepad(slot),
                        Some(world),
                        input_map,
                        net_active,
                        backend,
                    );
                }
            }
            return;
        }

        for (idx, snap_opt) in slots.iter().enumerate() {
            let slot = idx as u8;
            let Some(snap) = snap_opt else {
                // Device unplugged or disconnected: cleanly release only this slot's sources.
                if self.connected_slots[idx]
                    || self.prev_slot_buttons[idx] != 0
                    || self.prev_slot_triggers[idx] != [false, false]
                    || self.slot_move_axes[idx] != [0.0, 0.0]
                    || self.slot_look_axes[idx] != [0.0, 0.0]
                    || self.active_rumble[idx].is_some()
                {
                    self.connected_slots[idx] = false;
                    self.reconcile_device(
                        InputDeviceId::Gamepad(slot),
                        Some(world),
                        input_map,
                        false,
                        backend,
                    );
                }
                continue;
            };

            self.connected_slots[idx] = true;
            let Some(player) = self.device_player(InputDeviceId::Gamepad(slot)) else {
                continue;
            };

            let (mv, lk) = self.slot_move_and_look(*snap);
            self.slot_move_axes[idx] = mv;
            self.slot_look_axes[idx] = lk;

            // Digital buttons
            let changed = self.prev_slot_buttons[idx] ^ snap.buttons;
            self.prev_slot_buttons[idx] = snap.buttons;
            if changed != 0 {
                if (changed & XINPUT_BACK) != 0
                    && (snap.buttons & XINPUT_BACK) != 0
                    && allow_escape_event
                {
                    world.emit_event(
                        "ui-escape",
                        Some("ui".to_string()),
                        None,
                        serde_json::json!({}),
                    );
                }
                for &(mask, binding_name) in GAMEPAD_BUTTON_BINDINGS {
                    if (changed & mask) == 0 {
                        continue;
                    }
                    let src = InputSource::GamepadButton { slot, mask };
                    if (snap.buttons & mask) != 0 {
                        if let Some(action) = resolve_gamepad_action(
                            input_map,
                            &self.active_input_context,
                            &self.config.gamepad_bindings,
                            binding_name,
                        ) {
                            self.active_slot_button_actions[idx]
                                .insert(mask, (player, action.clone()));
                            if self.add_source(player, &action, src) {
                                world.apply_player_input(
                                    player,
                                    InputCommand {
                                        action,
                                        pressed: Some(true),
                                        axis: None,
                                        frames: None,
                                    },
                                );
                            }
                        }
                    } else if let Some((prev_player, action)) = self.active_slot_button_actions[idx]
                        .remove(&mask)
                        .or_else(|| {
                            resolve_gamepad_action(
                                input_map,
                                &self.active_input_context,
                                &self.config.gamepad_bindings,
                                binding_name,
                            )
                            .map(|a| (player, a))
                        })
                        && self.remove_source(prev_player, &action, &src)
                    {
                        world.apply_player_input(
                            prev_player,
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

            // Analog triggers as thresholded digital bindings ("left-trigger", "right-trigger")
            let trig_states = [
                (
                    false,
                    trigger_pressed(snap.left_trigger, self.config.trigger_threshold),
                    "left-trigger",
                ),
                (
                    true,
                    trigger_pressed(snap.right_trigger, self.config.trigger_threshold),
                    "right-trigger",
                ),
            ];
            for (t_idx, (right, is_down, binding_name)) in trig_states.into_iter().enumerate() {
                let was_down = self.prev_slot_triggers[idx][t_idx];
                if was_down == is_down {
                    continue;
                }
                self.prev_slot_triggers[idx][t_idx] = is_down;
                let src = InputSource::GamepadTrigger { slot, right };
                if is_down {
                    if let Some(action) = resolve_gamepad_action(
                        input_map,
                        &self.active_input_context,
                        &self.config.gamepad_bindings,
                        binding_name,
                    ) {
                        self.active_slot_trigger_actions[idx][t_idx] =
                            Some((player, action.clone()));
                        if self.add_source(player, &action, src) {
                            world.apply_player_input(
                                player,
                                InputCommand {
                                    action,
                                    pressed: Some(true),
                                    axis: None,
                                    frames: None,
                                },
                            );
                        }
                    }
                } else if let Some((prev_player, action)) = self.active_slot_trigger_actions[idx]
                    [t_idx]
                    .take()
                    .or_else(|| {
                        resolve_gamepad_action(
                            input_map,
                            &self.active_input_context,
                            &self.config.gamepad_bindings,
                            binding_name,
                        )
                        .map(|a| (player, a))
                    })
                    && self.remove_source(prev_player, &action, &src)
                {
                    world.apply_player_input(
                        prev_player,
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

        self.sync_all_player_axes(input_map, world, false);
    }

    /// Drains `world.drain_rumble_commands()`, advances active duration timers by `dt_s`,
    /// routes commands by `player_index` -> assigned gamepad slot(s), and zeroes motors on
    /// suppression (focus loss / overlay open), disconnect, or timer expiration.
    pub fn update_rumble(
        &mut self,
        world: &mut World,
        dt_s: f64,
        backend: &mut dyn GamepadBackend,
    ) {
        let cmds = world.drain_rumble_commands();
        self.process_rumble_commands(cmds, dt_s, backend);
    }

    pub fn process_rumble_commands(
        &mut self,
        commands: impl IntoIterator<Item = RumbleCommand>,
        dt_s: f64,
        backend: &mut dyn GamepadBackend,
    ) {
        if self.is_suppressed() {
            for _ in commands {}
            for slot in 0..4u8 {
                if self.active_rumble[slot as usize].take().is_some() {
                    backend.set_rumble(slot, 0.0, 0.0);
                }
            }
            return;
        }

        let elapsed = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s
        } else {
            0.0
        };

        for slot in 0..4u8 {
            let idx = slot as usize;
            if let Some(ref mut active) = self.active_rumble[idx] {
                if !self.connected_slots[idx] {
                    self.active_rumble[idx] = None;
                    backend.set_rumble(slot, 0.0, 0.0);
                    continue;
                }
                active.remaining_s -= elapsed;
                if active.remaining_s <= 0.0 {
                    self.active_rumble[idx] = None;
                    backend.set_rumble(slot, 0.0, 0.0);
                }
            }
        }

        for cmd in commands {
            let low = if cmd.low_freq.is_finite() {
                cmd.low_freq.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let high = if cmd.high_freq.is_finite() {
                cmd.high_freq.clamp(0.0, 1.0)
            } else {
                0.0
            };
            for slot in 0..4u8 {
                let idx = slot as usize;
                if !self.connected_slots[idx] {
                    continue;
                }
                if self.device_player(InputDeviceId::Gamepad(slot)) != Some(cmd.player_index) {
                    continue;
                }
                if cmd.duration_ms == 0 || (low == 0.0 && high == 0.0) {
                    if self.active_rumble[idx].take().is_some() {
                        backend.set_rumble(slot, 0.0, 0.0);
                    }
                } else {
                    let duration_s = cmd.duration_ms as f64 / 1000.0;
                    self.active_rumble[idx] = Some(ActiveRumble {
                        left_motor: low,
                        right_motor: high,
                        remaining_s: duration_s,
                    });
                    backend.set_rumble(slot, low, high);
                }
            }
        }
    }

    pub fn set_window_focused(
        &mut self,
        focused: bool,
        world: Option<&mut World>,
        net_active: bool,
        backend: &mut dyn GamepadBackend,
    ) {
        self.window_focused = focused;
        if !focused {
            self.reconcile_inputs(world, net_active, backend);
        } else {
            self.prev_slot_buttons = [0; 4];
            self.prev_slot_triggers = [[false; 2]; 4];
            self.slot_move_axes = [[0.0, 0.0]; 4];
            self.slot_look_axes = [[0.0, 0.0]; 4];
        }
    }

    pub fn set_overlay_open(
        &mut self,
        open: bool,
        world: Option<&mut World>,
        net_active: bool,
        backend: &mut dyn GamepadBackend,
    ) {
        self.overlay_open = open;
        if open {
            self.reconcile_inputs(world, net_active, backend);
        } else {
            self.prev_slot_buttons = [0; 4];
            self.prev_slot_triggers = [[false, false]; 4];
            self.slot_move_axes = [[0.0, 0.0]; 4];
            self.slot_look_axes = [[0.0, 0.0]; 4];
        }
    }

    /// Clears all held keyboard, gamepad, mouse-look, and rumble states cleanly without stuck buttons.
    pub fn reconcile_inputs(
        &mut self,
        mut world: Option<&mut World>,
        net_active: bool,
        backend: &mut dyn GamepadBackend,
    ) {
        let mut to_release: BTreeSet<(u8, String)> = BTreeSet::new();
        to_release.extend(self.action_sources.keys().cloned());
        for (pidx, action) in self.active_key_actions.values() {
            to_release.insert((*pidx, action.clone()));
        }
        for map in &self.active_slot_button_actions {
            for (pidx, action) in map.values() {
                to_release.insert((*pidx, action.clone()));
            }
        }
        for pair in &self.active_slot_trigger_actions {
            for entry in pair.iter().flatten() {
                to_release.insert(entry.clone());
            }
        }

        self.pressed_keys.clear();
        self.active_key_actions.clear();
        self.action_sources.clear();
        self.prev_slot_buttons = [0; 4];
        self.prev_slot_triggers = [[false; 2]; 4];
        for map in &mut self.active_slot_button_actions {
            map.clear();
        }
        self.active_slot_trigger_actions = std::array::from_fn(|_| [None, None]);
        self.slot_move_axes = [[0.0, 0.0]; 4];
        self.slot_look_axes = [[0.0, 0.0]; 4];
        self.prev_player_move = [[0.0, 0.0]; 4];
        self.prev_player_look = [[0.0, 0.0]; 4];
        self.rmb_held = false;
        self.pending_look_delta = [0.0, 0.0];

        for slot in 0..4u8 {
            if self.active_rumble[slot as usize].take().is_some() {
                backend.set_rumble(slot, 0.0, 0.0);
            }
        }

        if !net_active && let Some(ref mut w) = world {
            for (pidx, action) in to_release {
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
            for p in 0..4u8 {
                w.apply_player_input(
                    p,
                    InputCommand {
                        action: "move".to_string(),
                        pressed: None,
                        axis: Some([0.0, 0.0]),
                        frames: None,
                    },
                );
                w.apply_player_input(
                    p,
                    InputCommand {
                        action: "look".to_string(),
                        pressed: None,
                        axis: Some([0.0, 0.0]),
                        frames: None,
                    },
                );
            }
        }
    }

    pub fn sample_local_net_input(&self, input_map: &InputMapConfig) -> PlayerFrameInput {
        let player = self
            .device_player(InputDeviceId::KeyboardMouse)
            .unwrap_or(0);
        let (mv, _) = self.compute_player_axes(input_map, player);
        let mut btns = 0u16;
        if self.pressed_keys.contains("Space") || self.is_action_held(player, "jump") {
            btns |= BTN_JUMP;
        }
        if self.pressed_keys.contains("KeyE") || self.is_action_held(player, "interact") {
            btns |= BTN_INTERACT;
        }
        PlayerFrameInput::from_move_and_buttons(mv, btns)
    }
}
