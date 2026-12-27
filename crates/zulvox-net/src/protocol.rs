use serde::{Deserialize, Serialize};
use thiserror::Error;
use zulvox_contract::{CONTRACT_FROZEN_VERSION, SceneDocument};
use zulvox_sim::world::{NetHeldInputFrame, NetInputWindowSnapshot};
use zulvox_sim::{DigestVersion, InputCommand, InputState, World};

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
    #[error("manifest mismatch: {0}")]
    ManifestMismatch(String),
    #[error("incompatible runtime tier: {0}")]
    IncompatibleRuntimeTier(String),
    #[error("session join rejected: {0}")]
    JoinRejected(String),
    #[error("session disconnected: {0}")]
    Disconnected(String),
}

/// Authoritative physics/simulation tier of a peer (`DigestVersion::V2` rollback boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum RuntimeTier {
    #[default]
    NativeRapier,
    WebJsApprox,
}

impl RuntimeTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NativeRapier => "native-rapier",
            Self::WebJsApprox => "web-js-approx",
        }
    }
}

fn default_digest_v2() -> DigestVersion {
    DigestVersion::V2
}

/// Deterministic manifest compatibility envelope validated during join handshake (`N2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionManifestCompat {
    pub content_revision: String,
    pub scene_digest: String,
    pub contract_version: String,
    pub tick_rate: u32,
    pub physics_tier: RuntimeTier,
    #[serde(default = "default_digest_v2")]
    pub digest_version: DigestVersion,
}

impl SessionManifestCompat {
    pub fn compute_scene_digest(scene: &SceneDocument) -> String {
        let bytes = serde_json::to_vec(scene).unwrap_or_default();
        sha256_hex(&bytes)
    }

    pub fn from_world(
        world: &World,
        physics_tier: RuntimeTier,
        digest_version: DigestVersion,
    ) -> Self {
        Self {
            content_revision: world.content_revision().to_string(),
            scene_digest: Self::compute_scene_digest(&world.scene),
            contract_version: CONTRACT_FROZEN_VERSION.to_string(),
            tick_rate: world.clock.tick_rate,
            physics_tier,
            digest_version,
        }
    }

    /// Validates that `peer` is compatible to join this session.
    /// Rejects cross-tier rollback (e.g. `WebJsApprox` joining `NativeRapier`) with
    /// `IncompatibleRuntimeTier("web-js cannot join native Rapier rollback")` while optionally
    /// allowing read-only spectators (`spectator == true`) when manifest content matches.
    pub fn validate_peer_join(
        &self,
        peer: &SessionManifestCompat,
        spectator: bool,
    ) -> Result<(), NetError> {
        if !spectator && self.physics_tier != peer.physics_tier {
            return Err(NetError::IncompatibleRuntimeTier(
                "web-js cannot join native Rapier rollback".to_string(),
            ));
        }
        if self.contract_version != peer.contract_version {
            return Err(NetError::ManifestMismatch(format!(
                "contract_version mismatch: host='{}', peer='{}'",
                self.contract_version, peer.contract_version
            )));
        }
        if self.tick_rate != peer.tick_rate {
            return Err(NetError::ManifestMismatch(format!(
                "tick_rate mismatch: host={}, peer={}",
                self.tick_rate, peer.tick_rate
            )));
        }
        if self.scene_digest != peer.scene_digest {
            return Err(NetError::ManifestMismatch(format!(
                "scene_digest mismatch: host='{}', peer='{}'",
                self.scene_digest, peer.scene_digest
            )));
        }
        if self.content_revision != peer.content_revision {
            return Err(NetError::ManifestMismatch(format!(
                "content_revision mismatch: host='{}', peer='{}'",
                self.content_revision, peer.content_revision
            )));
        }
        if !spectator && self.digest_version != peer.digest_version {
            return Err(NetError::ManifestMismatch(format!(
                "digest_version mismatch: host={:?}, peer={:?}",
                self.digest_version, peer.digest_version
            )));
        }
        Ok(())
    }
}

/// Mesh peer endpoint distributed by host during lobby/start sync.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeerEndpoint {
    pub slot_id: u8,
    pub player_index: Option<u8>,
    pub addr: String,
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

    pub fn to_held_frame(&self) -> NetHeldInputFrame {
        NetHeldInputFrame {
            move_x_q: self.move_x_q,
            move_y_q: self.move_y_q,
            buttons: self.buttons,
            extra_buttons: self.extra_buttons.clone(),
        }
    }

    pub fn from_held_frame(frame: &NetHeldInputFrame) -> Self {
        Self {
            move_x_q: frame.move_x_q,
            move_y_q: frame.move_y_q,
            buttons: frame.buttons,
            extra_buttons: frame.extra_buttons.clone(),
        }
    }
}

pub fn build_net_input_window_snapshot(
    base_tick: u64,
    input_delay_frames: u32,
    prev_player_inputs: &std::collections::BTreeMap<u8, PlayerFrameInput>,
    delayed_input_window: &std::collections::BTreeMap<
        u64,
        std::collections::BTreeMap<u8, PlayerFrameInput>,
    >,
) -> NetInputWindowSnapshot {
    NetInputWindowSnapshot {
        base_tick,
        input_delay_frames,
        prev_player_inputs: prev_player_inputs
            .iter()
            .map(|(p, i)| (*p, i.to_held_frame()))
            .collect(),
        delayed_input_window: delayed_input_window
            .iter()
            .map(|(t, m)| (*t, m.iter().map(|(p, i)| (*p, i.to_held_frame())).collect()))
            .collect(),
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
    /// Manifest-negotiated join request sent by a peer to the host (`N2`).
    JoinRequest {
        player_name: String,
        spectator: bool,
        manifest: SessionManifestCompat,
        client_nonce: u64,
    },
    /// Authoritative join acceptance with slot/player assignment and peer mesh endpoints (`N2`).
    JoinAccept {
        room_code: String,
        slot_id: u8,
        assigned_player: Option<u8>,
        player_count: u8,
        max_players: u8,
        tick_rate: u32,
        seed: u64,
        manifest: SessionManifestCompat,
        started: bool,
        current_tick: u64,
        slots: Vec<LobbySlotInfo>,
        peer_endpoints: Vec<PeerEndpoint>,
    },
    /// Deterministic rejection emitted during `Joining(NegotiatingManifest)` (`N2`).
    JoinReject {
        reason_code: String,
        message: String,
    },
    /// Host broadcast transitioning `Lobby(ReadySync) -> Starting -> Playing` (`N2`).
    SessionStart {
        room_code: String,
        player_count: u8,
        tick_rate: u32,
        seed: u64,
        start_tick: u64,
        slots: Vec<LobbySlotInfo>,
        peer_endpoints: Vec<PeerEndpoint>,
    },
    /// Graceful peer leave notification (`N2`).
    LobbyLeave {
        slot_id: u8,
        player_index: Option<u8>,
        reason: String,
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

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    let mut out = String::with_capacity(64);
    for word in state {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}
