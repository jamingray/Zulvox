//! Multiplayer lobby state machine, UDP LAN discovery beacon/scanner, and chunked `WorldSnapshot`
//! transfer for late-join and read-only spectator sessions (`v3.4.0`, `GAP-N2`).

use std::collections::BTreeMap;
use std::net::{SocketAddr, UdpSocket};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use zulvox_sim::{DigestVersion, NetLobbyPeer, NetLobbyState, World, WorldSnapshot};

use crate::protocol::{
    LobbySlotInfo, MAX_PACKET_BYTES, NetError, NetPacket, PlayerFrameInput, decode_packet,
    encode_packet,
};

/// Maximum raw JSON bytes encoded per base64 `SnapshotChunk` (keeps encoded `ZVNP` well under 64 KB).
pub const SNAPSHOT_CHUNK_BYTES: usize = 32_768;

/// Discovered LAN/loopback lobby announcement emitted by [`LanDiscoveryBeacon`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredLobby {
    pub room_code: String,
    pub host_addr: String,
    pub scene_name: String,
    pub players_connected: u8,
    pub max_players: u8,
    pub spectators: u8,
    pub allow_late_join: bool,
    pub source_addr: String,
}

/// Pure-state host/lobby slot manager supporting `1..=4` players and `0..=16` spectators.
#[derive(Debug, Clone)]
pub struct LobbySession {
    pub room_code: String,
    pub max_players: u8,
    pub max_spectators: u8,
    pub allow_late_join: bool,
    pub started: bool,
    slots: Vec<LobbySlotInfo>,
    next_slot_id: u8,
}

impl LobbySession {
    pub fn new(
        room_code: impl Into<String>,
        host_name: impl Into<String>,
        max_players: u8,
        max_spectators: u8,
        allow_late_join: bool,
    ) -> Self {
        let mut s = Self {
            room_code: room_code.into(),
            max_players: max_players.clamp(1, 4),
            max_spectators: max_spectators.min(16),
            allow_late_join,
            started: false,
            slots: Vec::new(),
            next_slot_id: 1,
        };
        s.slots.push(LobbySlotInfo {
            slot_id: 0,
            player_index: Some(0),
            name: host_name.into(),
            ready: true,
            connected: true,
        });
        s
    }

    pub fn slots(&self) -> &[LobbySlotInfo] {
        &self.slots
    }

    pub fn players_connected(&self) -> u8 {
        self.slots
            .iter()
            .filter(|s| s.connected && s.player_index.is_some())
            .count() as u8
    }

    pub fn spectators_connected(&self) -> u8 {
        self.slots
            .iter()
            .filter(|s| s.connected && s.player_index.is_none())
            .count() as u8
    }

    /// Joins as a player (lowest free `player_index` in `0..max_players`) or read-only spectator.
    pub fn join(
        &mut self,
        name: impl Into<String>,
        spectator: bool,
    ) -> Result<LobbySlotInfo, NetError> {
        if self.started && !spectator && !self.allow_late_join {
            return Err(NetError::InvalidConfig(
                "late-join is disabled for this room".to_string(),
            ));
        }
        let assigned_player = if spectator {
            if self.spectators_connected() >= self.max_spectators {
                return Err(NetError::InvalidConfig("spectator slots full".to_string()));
            }
            None
        } else {
            let free = (0..self.max_players).find(|idx| {
                !self
                    .slots
                    .iter()
                    .any(|s| s.connected && s.player_index == Some(*idx))
            });
            match free {
                Some(idx) => Some(idx),
                None => {
                    return Err(NetError::InvalidConfig("player slots full".to_string()));
                }
            }
        };
        let slot_id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.saturating_add(1);
        let slot = LobbySlotInfo {
            slot_id,
            player_index: assigned_player,
            name: name.into(),
            ready: spectator,
            connected: true,
        };
        self.slots.push(slot.clone());
        Ok(slot)
    }

    pub fn set_ready(&mut self, slot_id: u8, ready: bool) -> bool {
        if let Some(s) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            s.ready = ready;
            true
        } else {
            false
        }
    }

    pub fn leave(&mut self, slot_id: u8) -> bool {
        let before = self.slots.len();
        self.slots.retain(|s| s.slot_id != slot_id);
        self.slots.len() != before
    }

    pub fn can_start(&self) -> bool {
        let players: Vec<&LobbySlotInfo> = self
            .slots
            .iter()
            .filter(|s| s.connected && s.player_index.is_some())
            .collect();
        !players.is_empty() && players.iter().all(|s| s.ready)
    }

    pub fn to_packet(&self) -> NetPacket {
        NetPacket::LobbyState {
            room_code: self.room_code.clone(),
            slots: self.slots.clone(),
            started: self.started,
        }
    }

    pub fn slot(&self, slot_id: u8) -> Option<&LobbySlotInfo> {
        self.slots.iter().find(|s| s.slot_id == slot_id)
    }

    pub fn slot_mut(&mut self, slot_id: u8) -> Option<&mut LobbySlotInfo> {
        self.slots.iter_mut().find(|s| s.slot_id == slot_id)
    }

    pub fn slot_by_player(&self, player_index: u8) -> Option<&LobbySlotInfo> {
        self.slots
            .iter()
            .find(|s| s.connected && s.player_index == Some(player_index))
    }

    pub fn set_slot_connected(&mut self, slot_id: u8, connected: bool) -> bool {
        if let Some(s) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            s.connected = connected;
            true
        } else {
            false
        }
    }

    pub fn replace_from_lobby_state(
        &mut self,
        room_code: String,
        slots: Vec<LobbySlotInfo>,
        started: bool,
    ) {
        self.room_code = room_code;
        self.slots = slots;
        self.started = started;
        self.next_slot_id = self
            .slots
            .iter()
            .map(|s| s.slot_id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn to_world_lobby_state(
        &self,
        mode: &str,
        addr: Option<String>,
        local_slot_id: Option<u8>,
        local_player_index: Option<u8>,
        session_state: Option<String>,
        disconnect_reason: Option<String>,
        runtime_tier: Option<String>,
    ) -> NetLobbyState {
        let local_ready = local_slot_id
            .and_then(|sid| self.slot(sid))
            .is_some_and(|s| s.ready);
        let players = self
            .slots
            .iter()
            .filter(|s| s.connected && s.player_index.is_some())
            .map(|s| NetLobbyPeer {
                slot_id: s.slot_id,
                player_index: s.player_index,
                name: s.name.clone(),
                ready: s.ready,
            })
            .collect();
        NetLobbyState {
            mode: mode.to_string(),
            addr,
            room_code: self.room_code.clone(),
            ready: local_ready,
            spectators: self.spectators_connected(),
            players,
            allow_late_join: self.allow_late_join,
            session_state,
            disconnect_reason,
            local_slot_id,
            local_player_index,
            runtime_tier,
            max_players: Some(self.max_players),
        }
    }
}

/// Non-blocking UDP beacon announcing a host lobby on loopback or LAN broadcast (`v3.4.0`).
pub struct LanDiscoveryBeacon {
    socket: UdpSocket,
    target_addr: SocketAddr,
}

impl LanDiscoveryBeacon {
    pub fn bind_for_target(target_addr: SocketAddr) -> Result<Self, NetError> {
        let socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| NetError::Io(e.to_string()))?;
        let _ = socket.set_nonblocking(true);
        let _ = socket.set_broadcast(true);
        Ok(Self {
            socket,
            target_addr,
        })
    }

    pub fn announce(
        &self,
        lobby: &LobbySession,
        host_addr: &str,
        scene_name: &str,
    ) -> Result<usize, NetError> {
        let pkt = NetPacket::LobbyAnnounce {
            room_code: lobby.room_code.clone(),
            host_addr: host_addr.to_string(),
            scene_name: scene_name.to_string(),
            players_connected: lobby.players_connected(),
            max_players: lobby.max_players,
            spectators: lobby.spectators_connected(),
            allow_late_join: lobby.allow_late_join,
        };
        let bytes = encode_packet(&pkt)?;
        self.socket
            .send_to(&bytes, self.target_addr)
            .map_err(|e| NetError::Io(e.to_string()))
    }
}

/// Non-blocking UDP scanner receiving [`NetPacket::LobbyAnnounce`] packets.
pub struct LanDiscoveryScanner {
    socket: UdpSocket,
    discovered: BTreeMap<String, DiscoveredLobby>,
}

impl LanDiscoveryScanner {
    pub fn bind(bind_addr: SocketAddr) -> Result<Self, NetError> {
        let socket = UdpSocket::bind(bind_addr).map_err(|e| NetError::Io(e.to_string()))?;
        socket
            .set_nonblocking(true)
            .map_err(|e| NetError::Io(e.to_string()))?;
        Ok(Self {
            socket,
            discovered: BTreeMap::new(),
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, NetError> {
        self.socket
            .local_addr()
            .map_err(|e| NetError::Io(e.to_string()))
    }

    pub fn poll(&mut self) -> Vec<DiscoveredLobby> {
        let mut buf = vec![0u8; MAX_PACKET_BYTES];
        loop {
            match self.socket.recv_from(&mut buf) {
                Ok((len, src)) => {
                    if let Ok(NetPacket::LobbyAnnounce {
                        room_code,
                        host_addr,
                        scene_name,
                        players_connected,
                        max_players,
                        spectators,
                        allow_late_join,
                    }) = decode_packet(&buf[..len])
                    {
                        let key = format!("{room_code}@{host_addr}");
                        self.discovered.insert(
                            key,
                            DiscoveredLobby {
                                room_code,
                                host_addr,
                                scene_name,
                                players_connected,
                                max_players,
                                spectators,
                                allow_late_join,
                                source_addr: src.to_string(),
                            },
                        );
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        self.discovered.values().cloned().collect()
    }
}

/// Serializes `world.snapshot()` into `<= 32 KB` base64-encoded `SnapshotChunk` packets.
pub fn encode_snapshot_chunks(transfer_id: u32, world: &World) -> Result<Vec<NetPacket>, NetError> {
    encode_snapshot_chunks_with_version(transfer_id, world, DigestVersion::V2)
}

/// Serializes `world.snapshot()` into `<= 32 KB` base64-encoded `SnapshotChunk` packets tagged
/// with the requested [`DigestVersion`].
pub fn encode_snapshot_chunks_with_version(
    transfer_id: u32,
    world: &World,
    version: DigestVersion,
) -> Result<Vec<NetPacket>, NetError> {
    let snap = world.snapshot().map_err(|e| NetError::Sim(e.to_string()))?;
    encode_snapshot_chunks_from_snapshot(
        transfer_id,
        &snap,
        world.digest_with_version(version).overall,
    )
}

/// Serializes an explicit [`WorldSnapshot`] into `<= 32 KB` base64-encoded `SnapshotChunk` packets.
pub fn encode_snapshot_chunks_from_snapshot(
    transfer_id: u32,
    snap: &WorldSnapshot,
    digest_overall: impl Into<String>,
) -> Result<Vec<NetPacket>, NetError> {
    let tick = snap.clock.tick;
    let digest_overall = digest_overall.into();
    let raw = serde_json::to_vec(snap).map_err(|e| NetError::Codec(e.to_string()))?;
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(SNAPSHOT_CHUNK_BYTES).collect()
    };
    let total = u16::try_from(chunks.len()).map_err(|_| NetError::PacketTooLarge(raw.len()))?;
    let b64 = base64::engine::general_purpose::STANDARD;
    Ok(chunks
        .into_iter()
        .enumerate()
        .map(|(idx, slice)| NetPacket::SnapshotChunk {
            transfer_id,
            tick,
            digest_overall: digest_overall.clone(),
            chunk_index: idx as u16,
            total_chunks: total,
            data_b64: b64.encode(slice),
        })
        .collect())
}

mod b64_bytes_serde {
    use base64::Engine as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &Vec<u8>, serializer: S) -> Result<S::Ok, S::Error> {
        let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
        serializer.serialize_str(&encoded)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        let s = String::deserialize(deserializer)?;
        base64::engine::general_purpose::STANDARD
            .decode(&s)
            .map_err(serde::de::Error::custom)
    }
}

/// Complete late-join / spectator catchup bundle transferring serialized `WorldSnapshot` bytes,
/// authoritative `tick`, prior held button states (`prev_player_inputs`), and pending delayed inputs
/// (`delayed_input_window`) so button releases across join emit proper release edges (`N2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JoinSnapshotBundle {
    pub bundle_version: u32,
    pub tick: u64,
    pub digest_overall: String,
    #[serde(with = "b64_bytes_serde")]
    pub snapshot_bytes: Vec<u8>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub delayed_input_window: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub prev_player_inputs: BTreeMap<u8, PlayerFrameInput>,
    pub input_delay_frames: u32,
    pub player_count: u8,
}

impl JoinSnapshotBundle {
    pub fn decode_world_snapshot(&self) -> Result<WorldSnapshot, NetError> {
        serde_json::from_slice(&self.snapshot_bytes).map_err(|e| NetError::Codec(e.to_string()))
    }
}

/// Result produced by [`SnapshotAssembler::push_chunk_or_bundle`].
#[derive(Debug, Clone)]
pub enum AssembledSnapshot {
    WorldSnapshot {
        tick: u64,
        digest_overall: String,
        snapshot: Box<WorldSnapshot>,
    },
    JoinBundle(JoinSnapshotBundle),
}

/// Serializes a [`JoinSnapshotBundle`] into `<= 32 KB` base64-encoded `SnapshotChunk` packets.
pub fn encode_join_bundle_chunks(
    transfer_id: u32,
    bundle: &JoinSnapshotBundle,
) -> Result<Vec<NetPacket>, NetError> {
    let raw = serde_json::to_vec(bundle).map_err(|e| NetError::Codec(e.to_string()))?;
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(SNAPSHOT_CHUNK_BYTES).collect()
    };
    let total = u16::try_from(chunks.len()).map_err(|_| NetError::PacketTooLarge(raw.len()))?;
    let b64 = base64::engine::general_purpose::STANDARD;
    Ok(chunks
        .into_iter()
        .enumerate()
        .map(|(idx, slice)| NetPacket::SnapshotChunk {
            transfer_id,
            tick: bundle.tick,
            digest_overall: bundle.digest_overall.clone(),
            chunk_index: idx as u16,
            total_chunks: total,
            data_b64: b64.encode(slice),
        })
        .collect())
}

struct PendingTransfer {
    tick: u64,
    digest_overall: String,
    total_chunks: u16,
    parts: BTreeMap<u16, Vec<u8>>,
}

/// Reassembles chunked `SnapshotChunk` packets into a verified [`WorldSnapshot`] or [`JoinSnapshotBundle`].
#[derive(Default)]
pub struct SnapshotAssembler {
    transfers: BTreeMap<u32, PendingTransfer>,
}

impl SnapshotAssembler {
    pub fn push_chunk(
        &mut self,
        transfer_id: u32,
        tick: u64,
        digest_overall: String,
        chunk_index: u16,
        total_chunks: u16,
        data_b64: &str,
    ) -> Result<Option<(u64, String, WorldSnapshot)>, NetError> {
        match self.push_chunk_or_bundle(
            transfer_id,
            tick,
            digest_overall,
            chunk_index,
            total_chunks,
            data_b64,
        )? {
            Some(AssembledSnapshot::WorldSnapshot {
                tick,
                digest_overall,
                snapshot,
            }) => Ok(Some((tick, digest_overall, *snapshot))),
            Some(AssembledSnapshot::JoinBundle(bundle)) => {
                let snap = bundle.decode_world_snapshot()?;
                Ok(Some((bundle.tick, bundle.digest_overall, snap)))
            }
            None => Ok(None),
        }
    }

    pub fn push_chunk_or_bundle(
        &mut self,
        transfer_id: u32,
        tick: u64,
        digest_overall: String,
        chunk_index: u16,
        total_chunks: u16,
        data_b64: &str,
    ) -> Result<Option<AssembledSnapshot>, NetError> {
        if total_chunks == 0 || chunk_index >= total_chunks {
            return Err(NetError::Codec(format!(
                "invalid snapshot chunk index {chunk_index}/{total_chunks}"
            )));
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(data_b64)
            .map_err(|e| NetError::Codec(format!("invalid snapshot chunk base64: {e}")))?;
        if let Some(entry) = self.transfers.get_mut(&transfer_id) {
            if entry.tick != tick
                || entry.total_chunks != total_chunks
                || entry.digest_overall != digest_overall
            {
                return Err(NetError::Codec(format!(
                    "snapshot chunk metadata mismatch for transfer {transfer_id}: expected tick={} total={} digest={}, got tick={} total={} digest={}",
                    entry.tick,
                    entry.total_chunks,
                    entry.digest_overall,
                    tick,
                    total_chunks,
                    digest_overall
                )));
            }
            if let Some(existing) = entry.parts.get(&chunk_index) {
                if existing != &decoded {
                    return Err(NetError::Codec(format!(
                        "snapshot chunk {chunk_index} payload mismatch for transfer {transfer_id}"
                    )));
                }
                return Ok(None);
            }
            entry.parts.insert(chunk_index, decoded);
        } else {
            let mut parts = BTreeMap::new();
            parts.insert(chunk_index, decoded);
            self.transfers.insert(
                transfer_id,
                PendingTransfer {
                    tick,
                    digest_overall,
                    total_chunks,
                    parts,
                },
            );
        }
        let complete = self
            .transfers
            .get(&transfer_id)
            .is_some_and(|e| e.parts.len() == e.total_chunks as usize);
        if complete {
            let done = self.transfers.remove(&transfer_id).unwrap();
            let mut joined = Vec::new();
            for i in 0..done.total_chunks {
                let Some(part) = done.parts.get(&i) else {
                    return Err(NetError::Codec("missing snapshot chunk".to_string()));
                };
                joined.extend_from_slice(part);
            }
            if let Ok(bundle) = serde_json::from_slice::<JoinSnapshotBundle>(&joined)
                && bundle.bundle_version >= 1
            {
                return Ok(Some(AssembledSnapshot::JoinBundle(bundle)));
            }
            let snap: WorldSnapshot =
                serde_json::from_slice(&joined).map_err(|e| NetError::Codec(e.to_string()))?;
            Ok(Some(AssembledSnapshot::WorldSnapshot {
                tick: done.tick,
                digest_overall: done.digest_overall,
                snapshot: Box::new(snap),
            }))
        } else {
            Ok(None)
        }
    }
}
