use serde::{Deserialize, Serialize};
use thiserror::Error;
use zulvox_sim::{InputCommand, InputState};

pub const PACKET_MAGIC: &[u8; 4] = b"ZVNP";
pub const PACKET_VERSION: u16 = 1;
pub const MAX_PACKET_BYTES: usize = 65_536;

pub const BTN_JUMP: u16 = 1 << 0;
pub const BTN_INTERACT: u16 = 1 << 1;
pub const BTN_ACTION1: u16 = 1 << 2;
pub const BTN_ACTION2: u16 = 1 << 3;
pub const BTN_CROUCH: u16 = 1 << 4;
pub const BTN_SPRINT: u16 = 1 << 5;

const BUTTON_TABLE: &[(u16, &str)] = &[
    (BTN_JUMP, "jump"),
    (BTN_INTERACT, "interact"),
    (BTN_ACTION1, "action1"),
    (BTN_ACTION2, "action2"),
    (BTN_CROUCH, "crouch"),
    (BTN_SPRINT, "sprint"),
];

#[derive(Debug, Error)]
pub enum NetError {
    #[error("invalid packet magic header")]
    InvalidMagic,
    #[error("unsupported packet protocol version: {0}")]
    UnsupportedVersion(u16),
    #[error("packet exceeds maximum size ({0} bytes > {MAX_PACKET_BYTES})")]
    PacketTooLarge(usize),
    #[error("packet codec error: {0}")]
    Codec(String),
    #[error("network IO error: {0}")]
    Io(String),
    #[error(
        "rollback overflow: requested tick {target_tick} older than retained snapshot {oldest_snapshot}"
    )]
    RollbackOverflow {
        target_tick: u64,
        oldest_snapshot: u64,
    },
    #[error("invalid multiplayer configuration: {0}")]
    InvalidConfig(String),
    #[error("simulation error: {0}")]
    Sim(String),
}

/// Quantized, compact per-player per-tick input frame (bit-exact across platforms).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayerFrameInput {
    pub move_x_q: i16,
    pub move_y_q: i16,
    pub buttons: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_buttons: Vec<String>,
}

impl PlayerFrameInput {
    pub fn idle() -> Self {
        Self::default()
    }

    pub fn from_move_and_buttons(move_axis: [f32; 2], buttons: u16) -> Self {
        let q = |v: f32| -> i16 {
            let clamped = if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            (clamped * 32767.0).round() as i16
        };
        Self {
            move_x_q: q(move_axis[0]),
            move_y_q: q(move_axis[1]),
            buttons,
            extra_buttons: Vec::new(),
        }
    }

    pub fn move_axis(&self) -> [f32; 2] {
        [
            (self.move_x_q as f32) / 32767.0,
            (self.move_y_q as f32) / 32767.0,
        ]
    }

    pub fn has_button(&self, mask: u16) -> bool {
        (self.buttons & mask) != 0
    }

    /// Applies this frame's authoritative/predicted inputs cleanly onto a player's `InputState`.
    /// Uses `prev` to synthesize deterministic edge flags (`pressed` / `released`) with zero drift.
    pub fn apply_to_input_state(&self, prev: &PlayerFrameInput, target: &mut InputState) {
        let axis = self.move_axis();
        target.apply_command(&InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some(axis),
            frames: None,
        });

        for &(mask, name) in BUTTON_TABLE {
            let cur_down = (self.buttons & mask) != 0;
            let prev_down = (prev.buttons & mask) != 0;
            if cur_down != prev_down || cur_down {
                target.apply_command(&InputCommand {
                    action: name.to_string(),
                    pressed: Some(cur_down),
                    axis: None,
                    frames: None,
                });
            }
        }

        for name in &prev.extra_buttons {
            if !self.extra_buttons.contains(name) {
                target.apply_command(&InputCommand {
                    action: name.clone(),
                    pressed: Some(false),
                    axis: None,
                    frames: None,
                });
            }
        }
        for name in &self.extra_buttons {
            target.apply_command(&InputCommand {
                action: name.clone(),
                pressed: Some(true),
                axis: None,
                frames: None,
            });
        }
    }

    /// Captures a player's current `InputState` into a compact `PlayerFrameInput`.
    pub fn from_input_state(state: &InputState) -> Self {
        let mv = state.axis("move");
        let mut buttons = 0u16;
        for &(mask, name) in BUTTON_TABLE {
            if state.held(name) || state.pressed(name) {
                buttons |= mask;
            }
        }
        let mut extra_buttons = Vec::new();
        for name in &state.buttons_held {
            if !BUTTON_TABLE.iter().any(|(_, n)| *n == name.as_str()) {
                extra_buttons.push(name.clone());
            }
        }
        let mut out = Self::from_move_and_buttons(mv, buttons);
        out.extra_buttons = extra_buttons;
        out
    }
}

/// Slot entry broadcast inside [`NetPacket::LobbyState`] (`player_index: None` = spectator, `v3.4.0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LobbySlotInfo {
    pub slot_id: u8,
    pub player_index: Option<u8>,
    pub name: String,
    pub ready: bool,
    pub connected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NetPacket {
    Handshake {
        player_index: u8,
        player_count: u8,
        tick_rate: u32,
        seed: u64,
    },
    HandshakeAck {
        host_player: u8,
        assigned_player: u8,
        player_count: u8,
        tick_rate: u32,
        seed: u64,
    },
    InputBundle {
        player_index: u8,
        /// Tick corresponding to the first element in `inputs`.
        start_tick: u64,
        /// Redundant contiguous sequence of per-tick inputs.
        inputs: Vec<PlayerFrameInput>,
        /// Sender's latest fully confirmed tick for remote window tracking.
        ack_tick: u64,
    },
    Checksum {
        player_index: u8,
        tick: u64,
        digest_overall: String,
    },
    Ping {
        seq: u64,
        sent_ms: u64,
    },
    Pong {
        seq: u64,
        sent_ms: u64,
    },
    Disconnect {
        player_index: u8,
    },
    /// Broadcast on LAN discovery port (`v3.4.0`, `GAP-N2`).
    LobbyAnnounce {
        room_code: String,
        host_addr: String,
        scene_name: String,
        players_connected: u8,
        max_players: u8,
        spectators: u8,
        allow_late_join: bool,
    },
    LobbyJoin {
        player_name: String,
        spectator: bool,
    },
    LobbyState {
        room_code: String,
        slots: Vec<LobbySlotInfo>,
        started: bool,
    },
    LobbyReady {
        slot_id: u8,
        ready: bool,
    },
    SnapshotRequest {
        requester_id: u32,
        spectator: bool,
    },
    SnapshotChunk {
        transfer_id: u32,
        tick: u64,
        digest_overall: String,
        chunk_index: u16,
        total_chunks: u16,
        data_b64: String,
    },
}

/// Encodes a [`NetPacket`] with the canonical `ZVNP` magic header and version.
pub fn encode_packet(packet: &NetPacket) -> Result<Vec<u8>, NetError> {
    let payload = serde_json::to_vec(packet).map_err(|e| NetError::Codec(e.to_string()))?;
    let total = 6 + payload.len();
    if total > MAX_PACKET_BYTES {
        return Err(NetError::PacketTooLarge(total));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(PACKET_MAGIC);
    out.extend_from_slice(&PACKET_VERSION.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decodes a [`NetPacket`] verifying magic bytes, protocol version, and size limit.
pub fn decode_packet(bytes: &[u8]) -> Result<NetPacket, NetError> {
    if bytes.len() > MAX_PACKET_BYTES {
        return Err(NetError::PacketTooLarge(bytes.len()));
    }
    if bytes.len() < 6 || &bytes[0..4] != PACKET_MAGIC {
        return Err(NetError::InvalidMagic);
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != PACKET_VERSION {
        return Err(NetError::UnsupportedVersion(version));
    }
    serde_json::from_slice(&bytes[6..]).map_err(|e| NetError::Codec(e.to_string()))
}
