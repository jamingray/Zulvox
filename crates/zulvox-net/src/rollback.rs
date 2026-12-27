use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use zulvox_sim::world::LocalRollbackState;
use zulvox_sim::{DigestVersion, EffectConfirmationMode, NetUiStatus, World, WorldSnapshot};

use crate::lobby::{AssembledSnapshot, JoinSnapshotBundle, SnapshotAssembler};
use crate::protocol::{
    LobbySlotInfo, NetError, NetPacket, PlayerFrameInput, build_net_input_window_snapshot,
};
use crate::transport::NetTransport;

pub const DEFAULT_MAX_STALL_TICKS: u64 = 180;
pub const MAX_RESEND_HISTORY_TICKS: u64 = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RollbackConfig {
    pub player_count: u8,
    pub local_player: u8,
    pub max_rollback_frames: u32,
    pub input_delay_frames: u32,
    pub desync_check_interval: u64,
    pub input_redundancy: u32,
}

impl Default for RollbackConfig {
    fn default() -> Self {
        Self {
            player_count: 2,
            local_player: 0,
            max_rollback_frames: 8,
            input_delay_frames: 2,
            desync_check_interval: 30,
            input_redundancy: 6,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RollbackStats {
    pub current_tick: u64,
    pub confirmed_tick: u64,
    pub rollbacks: u64,
    pub max_rollback_depth: u64,
    pub resimulated_ticks: u64,
    pub predictions: u64,
    pub mispredictions: u64,
    pub stall_frames: u64,
    pub desyncs: u64,
    pub ping_ms: u32,
    pub packets_sent: u64,
    pub packets_received: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesyncReport {
    pub tick: u64,
    pub remote_player: u8,
    pub local_digest: String,
    pub remote_digest: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepOutcome {
    Advanced {
        tick: u64,
        rolled_back: bool,
        resim_ticks: u64,
    },
    WaitingForRemote {
        current_tick: u64,
        confirmed_tick: u64,
    },
    ResyncRequired {
        current_tick: u64,
        confirmed_tick: u64,
        missing_from_tick: u64,
        reason: String,
    },
    PeerTimedOut {
        current_tick: u64,
        confirmed_tick: u64,
        missing_peers: Vec<u8>,
    },
}

struct LocalRollbackRing {
    slots: Vec<Option<LocalRollbackState>>,
    capacity: usize,
}

impl LocalRollbackRing {
    fn new(max_rollback_frames: u32) -> Self {
        let capacity = (max_rollback_frames as usize).saturating_add(32).max(40);
        Self {
            slots: vec![None; capacity],
            capacity,
        }
    }

    #[inline]
    fn slot_index(&self, tick: u64) -> usize {
        (tick as usize) % self.capacity
    }

    fn capture_from_world(&mut self, tick: u64, world: &World) {
        let idx = self.slot_index(tick);
        if let Some(ref mut existing) = self.slots[idx] {
            world.capture_local_rollback_state_into(existing);
        } else {
            self.slots[idx] = Some(world.capture_local_rollback_state());
        }
    }

    fn get(&self, tick: u64) -> Option<&LocalRollbackState> {
        let idx = self.slot_index(tick);
        self.slots[idx].as_ref().filter(|s| s.tick() == tick)
    }

    fn oldest_tick(&self) -> u64 {
        self.slots
            .iter()
            .flatten()
            .map(LocalRollbackState::tick)
            .min()
            .unwrap_or(0)
    }
}

/// Deterministic peer-to-peer rollback engine layered over a preallocated typed
/// `LocalRollbackState` ring buffer and `StateDigest`.
pub struct RollbackSession<T: NetTransport> {
    pub config: RollbackConfig,
    pub transport: T,
    current_tick: u64,
    confirmed_tick: u64,
    /// Preallocated bounded ring of typed `LocalRollbackState` captured after tick `k`.
    snapshots: LocalRollbackRing,
    /// Authoritative/local confirmed inputs: `tick -> player_index -> input`.
    confirmed_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>>,
    /// Inputs actually fed into the simulation for tick `k` (confirmed or predicted).
    applied_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>>,
    /// Cached `StateDigest.overall` at tick `k`.
    digests: BTreeMap<u64, String>,
    /// Pending remote checksums waiting for local confirmation of tick `k`.
    remote_checksums: BTreeMap<(u64, u8), String>,
    /// Latest `ack_tick` received from each remote peer via `NetPacket::InputBundle`.
    remote_ack_tick: BTreeMap<u8, u64>,
    /// Highest tick received from each remote peer via `NetPacket::InputBundle`.
    max_remote_tick: BTreeMap<u8, u64>,
    /// Wall-clock timestamp (`now_ms`) of last packet heard from each remote peer.
    last_heard_ms: BTreeMap<u8, u64>,
    /// Remote peers that sent an explicit `NetPacket::Disconnect` without reconnecting yet.
    disconnected_peers: BTreeSet<u8>,
    /// Consecutive ticks spent stalled waiting on remote input.
    stall_ticks_waiting: u64,
    /// Configurable stall tick threshold before reporting `StepOutcome::PeerTimedOut`.
    max_stall_ticks: u64,
    /// Earliest tick where a newly confirmed remote input disagreed with our applied prediction.
    earliest_misprediction: Option<u64>,
    last_local_target_tick: u64,
    stats: RollbackStats,
    desync_reports: Vec<DesyncReport>,
    connected_peers: u8,
    next_ping_seq: u64,
    spectator: bool,
    digest_version: DigestVersion,
    has_spectators: bool,
    snapshot_assembler: SnapshotAssembler,
    assembled_snapshots: Vec<AssembledSnapshot>,
    pending_control_packets: Vec<(u8, NetPacket)>,
    pending_lobby_states: Vec<(String, Vec<LobbySlotInfo>, bool)>,
    pending_snapshot_chunks: Vec<NetPacket>,
}

impl<T: NetTransport> RollbackSession<T> {
    pub fn new(
        config: RollbackConfig,
        transport: T,
        initial_world: &World,
    ) -> Result<Self, NetError> {
        Self::new_with_digest_version(config, transport, initial_world, DigestVersion::V2)
    }

    pub fn new_with_digest_version(
        config: RollbackConfig,
        transport: T,
        initial_world: &World,
        digest_version: DigestVersion,
    ) -> Result<Self, NetError> {
        if !(1..=4).contains(&config.player_count) {
            return Err(NetError::InvalidConfig(format!(
                "player_count {} must be in 1..=4",
                config.player_count
            )));
        }
        if config.local_player >= config.player_count {
            return Err(NetError::InvalidConfig(format!(
                "local_player {} must be < player_count {}",
                config.local_player, config.player_count
            )));
        }
        if config.max_rollback_frames == 0 {
            return Err(NetError::InvalidConfig(
                "max_rollback_frames must be >= 1".to_string(),
            ));
        }

        let initial_tick = initial_world.clock.tick;
        let d0 = initial_world.digest_with_version(digest_version).overall;

        let mut snapshots = LocalRollbackRing::new(config.max_rollback_frames);
        snapshots.capture_from_world(initial_tick, initial_world);
        let mut digests = BTreeMap::new();
        digests.insert(initial_tick, d0);

        // Seed idle confirmed inputs for the initial input-delay window on every player
        // so all peers agree identically on ticks `1..=input_delay_frames`.
        let mut confirmed_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>> = BTreeMap::new();
        let mut applied_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>> = BTreeMap::new();
        let mut t0_inputs = BTreeMap::new();
        for p in 0..config.player_count {
            t0_inputs.insert(p, PlayerFrameInput::idle());
        }
        applied_inputs.insert(initial_tick, t0_inputs);

        for t in (initial_tick + 1)..=(initial_tick + config.input_delay_frames as u64) {
            let entry = confirmed_inputs.entry(t).or_default();
            for p in 0..config.player_count {
                entry.insert(p, PlayerFrameInput::idle());
            }
        }

        let mut remote_ack_tick = BTreeMap::new();
        for p in 0..config.player_count {
            if p != config.local_player {
                remote_ack_tick.insert(p, initial_tick);
            }
        }
        let last_local_target_tick = initial_tick + config.input_delay_frames as u64;
        Ok(Self {
            config,
            transport,
            current_tick: initial_tick,
            confirmed_tick: initial_tick,
            snapshots,
            confirmed_inputs,
            applied_inputs,
            digests,
            remote_checksums: BTreeMap::new(),
            remote_ack_tick,
            max_remote_tick: BTreeMap::new(),
            last_heard_ms: BTreeMap::new(),
            disconnected_peers: BTreeSet::new(),
            stall_ticks_waiting: 0,
            max_stall_ticks: DEFAULT_MAX_STALL_TICKS,
            earliest_misprediction: None,
            last_local_target_tick,
            stats: RollbackStats::default(),
            desync_reports: Vec::new(),
            connected_peers: 0,
            next_ping_seq: 1,
            spectator: false,
            digest_version,
            has_spectators: false,
            snapshot_assembler: SnapshotAssembler::default(),
            assembled_snapshots: Vec::new(),
            pending_control_packets: Vec::new(),
            pending_lobby_states: Vec::new(),
            pending_snapshot_chunks: Vec::new(),
        })
    }

    /// Creates a rollback session restored mid-match from a `WorldSnapshot` (late-join or read-only spectator, `v3.4.0`).
    pub fn from_snapshot(
        config: RollbackConfig,
        transport: T,
        snapshot: WorldSnapshot,
        world: &mut World,
        spectator: bool,
    ) -> Result<Self, NetError> {
        Self::from_snapshot_with_digest_version(
            config,
            transport,
            snapshot,
            world,
            spectator,
            DigestVersion::V2,
        )
    }

    pub fn from_snapshot_with_digest_version(
        config: RollbackConfig,
        transport: T,
        snapshot: WorldSnapshot,
        world: &mut World,
        spectator: bool,
        digest_version: DigestVersion,
    ) -> Result<Self, NetError> {
        if !(1..=4).contains(&config.player_count) {
            return Err(NetError::InvalidConfig(format!(
                "player_count {} must be in 1..=4",
                config.player_count
            )));
        }
        if !spectator && config.local_player >= config.player_count {
            return Err(NetError::InvalidConfig(format!(
                "local_player {} must be < player_count {}",
                config.local_player, config.player_count
            )));
        }
        world
            .restore(&snapshot)
            .map_err(|e| NetError::Sim(e.to_string()))?;
        world.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
        let base_tick = snapshot.clock.tick;
        let digest = world.digest_with_version(digest_version).overall;
        let mut snapshots = LocalRollbackRing::new(config.max_rollback_frames);
        snapshots.capture_from_world(base_tick, world);
        let mut digests = BTreeMap::new();
        digests.insert(base_tick, digest);
        let mut confirmed_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>> = BTreeMap::new();
        let mut applied_inputs = BTreeMap::new();
        let mut base_map = BTreeMap::new();
        for p in 0..config.player_count {
            base_map.insert(p, PlayerFrameInput::from_input_state(world.player_input(p)));
        }
        let mut last_local_target_tick = base_tick;
        if let Some(ref win) = snapshot.net_input_window
            && win.base_tick == base_tick
        {
            for (&p, frame) in &win.prev_player_inputs {
                base_map.insert(p, PlayerFrameInput::from_held_frame(frame));
            }
            for (&t, map) in &win.delayed_input_window {
                if t > base_tick {
                    let entry = confirmed_inputs.entry(t).or_default();
                    for (&p, frame) in map {
                        entry.insert(p, PlayerFrameInput::from_held_frame(frame));
                    }
                    last_local_target_tick = last_local_target_tick.max(t);
                }
            }
        }
        applied_inputs.insert(base_tick, base_map);

        let mut remote_ack_tick = BTreeMap::new();
        for p in 0..config.player_count {
            if spectator || p != config.local_player {
                remote_ack_tick.insert(p, base_tick);
            }
        }

        Ok(Self {
            config,
            transport,
            current_tick: base_tick,
            confirmed_tick: base_tick,
            snapshots,
            confirmed_inputs,
            applied_inputs,
            digests,
            remote_checksums: BTreeMap::new(),
            remote_ack_tick,
            max_remote_tick: BTreeMap::new(),
            last_heard_ms: BTreeMap::new(),
            disconnected_peers: BTreeSet::new(),
            stall_ticks_waiting: 0,
            max_stall_ticks: DEFAULT_MAX_STALL_TICKS,
            earliest_misprediction: None,
            last_local_target_tick,
            stats: RollbackStats::default(),
            desync_reports: Vec::new(),
            connected_peers: 0,
            next_ping_seq: 1,
            spectator,
            digest_version,
            has_spectators: false,
            snapshot_assembler: SnapshotAssembler::default(),
            assembled_snapshots: Vec::new(),
            pending_control_packets: Vec::new(),
            pending_lobby_states: Vec::new(),
            pending_snapshot_chunks: Vec::new(),
        })
    }

    /// Restores a late-joining peer or spectator from a [`JoinSnapshotBundle`], preserving exact
    /// prior held button states (`prev_player_inputs`) and pending delayed inputs
    /// (`delayed_input_window`) across the join boundary (`N2`).
    pub fn from_join_bundle(
        config: RollbackConfig,
        transport: T,
        bundle: &JoinSnapshotBundle,
        world: &mut World,
        spectator: bool,
        digest_version: DigestVersion,
    ) -> Result<Self, NetError> {
        if !(1..=4).contains(&config.player_count) {
            return Err(NetError::InvalidConfig(format!(
                "player_count {} must be in 1..=4",
                config.player_count
            )));
        }
        if !spectator && config.local_player >= config.player_count {
            return Err(NetError::InvalidConfig(format!(
                "local_player {} must be < player_count {}",
                config.local_player, config.player_count
            )));
        }
        let snapshot = bundle.decode_world_snapshot()?;
        world
            .restore(&snapshot)
            .map_err(|e| NetError::Sim(e.to_string()))?;
        world.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
        let base_tick = bundle.tick;
        let digest = world.digest_with_version(digest_version).overall;
        let mut snapshots = LocalRollbackRing::new(config.max_rollback_frames);
        snapshots.capture_from_world(base_tick, world);
        let mut digests = BTreeMap::new();
        digests.insert(base_tick, digest);

        let mut base_map = BTreeMap::new();
        for p in 0..config.player_count {
            let inp = bundle
                .prev_player_inputs
                .get(&p)
                .cloned()
                .unwrap_or_else(|| PlayerFrameInput::from_input_state(world.player_input(p)));
            base_map.insert(p, inp);
        }
        let mut applied_inputs = BTreeMap::new();
        applied_inputs.insert(base_tick, base_map.clone());

        let mut confirmed_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>> = BTreeMap::new();
        confirmed_inputs.insert(base_tick, base_map);
        for (&t, map) in &bundle.delayed_input_window {
            if t > base_tick {
                let entry = confirmed_inputs.entry(t).or_default();
                for (&p, inp) in map {
                    if p < config.player_count {
                        entry.insert(p, inp.clone());
                    }
                }
            }
        }
        let delay_end = base_tick + config.input_delay_frames as u64;
        if !spectator {
            for t in (base_tick + 1)..=delay_end {
                let entry = confirmed_inputs.entry(t).or_default();
                entry
                    .entry(config.local_player)
                    .or_insert_with(PlayerFrameInput::idle);
            }
        }

        world.set_net_input_window(Some(build_net_input_window_snapshot(
            base_tick,
            config.input_delay_frames,
            &bundle.prev_player_inputs,
            &bundle.delayed_input_window,
        )));

        let mut remote_ack_tick = BTreeMap::new();
        for p in 0..config.player_count {
            if spectator || p != config.local_player {
                remote_ack_tick.insert(p, base_tick);
            }
        }

        Ok(Self {
            config,
            transport,
            current_tick: base_tick,
            confirmed_tick: base_tick,
            snapshots,
            confirmed_inputs,
            applied_inputs,
            digests,
            remote_checksums: BTreeMap::new(),
            remote_ack_tick,
            max_remote_tick: BTreeMap::new(),
            last_heard_ms: BTreeMap::new(),
            disconnected_peers: BTreeSet::new(),
            stall_ticks_waiting: 0,
            max_stall_ticks: DEFAULT_MAX_STALL_TICKS,
            earliest_misprediction: None,
            last_local_target_tick: delay_end,
            stats: RollbackStats::default(),
            desync_reports: Vec::new(),
            connected_peers: 0,
            next_ping_seq: 1,
            spectator,
            digest_version,
            has_spectators: false,
            snapshot_assembler: SnapshotAssembler::default(),
            assembled_snapshots: Vec::new(),
            pending_control_packets: Vec::new(),
            pending_lobby_states: Vec::new(),
            pending_snapshot_chunks: Vec::new(),
        })
    }

    /// Exports a [`JoinSnapshotBundle`] capturing `world`'s snapshot at `current_tick`,
    /// exact prior held inputs (`prev_player_inputs`), and pending delayed inputs (`delayed_input_window`).
    pub fn export_join_bundle(&self, world: &World) -> Result<JoinSnapshotBundle, NetError> {
        let base_tick = self.current_tick;
        let mut prev_player_inputs = BTreeMap::new();
        for p in 0..self.config.player_count {
            let inp = self
                .applied_inputs
                .get(&base_tick)
                .and_then(|m| m.get(&p))
                .cloned()
                .or_else(|| {
                    self.confirmed_inputs
                        .get(&base_tick)
                        .and_then(|m| m.get(&p))
                        .cloned()
                })
                .unwrap_or_else(|| PlayerFrameInput::from_input_state(world.player_input(p)));
            prev_player_inputs.insert(p, inp);
        }

        let mut delayed_input_window = BTreeMap::new();
        for (&t, map) in self.confirmed_inputs.range((base_tick + 1)..) {
            let mut filtered = BTreeMap::new();
            for (&p, inp) in map {
                if p < self.config.player_count {
                    filtered.insert(p, inp.clone());
                }
            }
            if !filtered.is_empty() {
                delayed_input_window.insert(t, filtered);
            }
        }

        let mut snap = world.snapshot().map_err(|e| NetError::Sim(e.to_string()))?;
        snap.net_input_window = Some(build_net_input_window_snapshot(
            base_tick,
            self.config.input_delay_frames,
            &prev_player_inputs,
            &delayed_input_window,
        ));
        let snapshot_bytes =
            serde_json::to_vec(&snap).map_err(|e| NetError::Codec(e.to_string()))?;
        let digest_overall = self
            .digests
            .get(&base_tick)
            .cloned()
            .unwrap_or_else(|| world.digest_with_version(self.digest_version).overall);

        Ok(JoinSnapshotBundle {
            bundle_version: 1,
            tick: base_tick,
            digest_overall,
            snapshot_bytes,
            delayed_input_window,
            prev_player_inputs,
            input_delay_frames: self.config.input_delay_frames,
            player_count: self.config.player_count,
        })
    }

    /// Registers a late-joining player slot at `at_tick`, expanding `player_count` if needed
    /// and seeding the initial delayed-input window for the new player so host and joiner agree.
    pub fn register_late_join_player(&mut self, player_index: u8, at_tick: u64) {
        if player_index >= 4 {
            return;
        }
        if player_index >= self.config.player_count {
            self.config.player_count = player_index + 1;
        }
        self.disconnected_peers.remove(&player_index);
        if player_index != self.config.local_player {
            self.remote_ack_tick.entry(player_index).or_insert(at_tick);
        }
        let base_map = self.applied_inputs.entry(at_tick).or_default();
        base_map
            .entry(player_index)
            .or_insert_with(PlayerFrameInput::idle);
        let delay_end = at_tick + self.config.input_delay_frames as u64;
        for t in (at_tick + 1)..=delay_end {
            let entry = self.confirmed_inputs.entry(t).or_default();
            entry
                .entry(player_index)
                .or_insert_with(PlayerFrameInput::idle);
        }
    }

    pub fn set_has_spectators(&mut self, has_spectators: bool) {
        self.has_spectators = has_spectators;
    }

    pub fn build_local_input_bundle(&self) -> Option<NetPacket> {
        if self.spectator || self.last_local_target_tick == 0 {
            return None;
        }
        let end = self.last_local_target_tick;
        let window = self.config.input_redundancy.max(1) as u64;
        let redundancy_start = end.saturating_sub(window - 1).max(1);
        let min_ack = self.min_remote_ack();
        let ack_start = min_ack.saturating_add(1).max(1);
        let history_floor = end.saturating_sub(MAX_RESEND_HISTORY_TICKS - 1).max(1);
        let start = redundancy_start.min(ack_start).max(history_floor);
        let mut inputs = Vec::with_capacity((end.saturating_sub(start) + 1) as usize);
        for t in start..=end {
            if let Some(inp) = self
                .confirmed_inputs
                .get(&t)
                .and_then(|m| m.get(&self.config.local_player))
            {
                inputs.push(inp.clone());
            } else {
                inputs.push(PlayerFrameInput::idle());
            }
        }
        Some(NetPacket::InputBundle {
            player_index: self.config.local_player,
            start_tick: start,
            inputs,
            ack_tick: self.confirmed_tick,
        })
    }

    pub fn drain_control_packets(&mut self) -> Vec<(u8, NetPacket)> {
        std::mem::take(&mut self.pending_control_packets)
    }

    pub fn drain_lobby_states(&mut self) -> Vec<(String, Vec<LobbySlotInfo>, bool)> {
        std::mem::take(&mut self.pending_lobby_states)
    }

    pub fn drain_snapshot_chunks(&mut self) -> Vec<NetPacket> {
        std::mem::take(&mut self.pending_snapshot_chunks)
    }

    pub fn drain_assembled_snapshots(&mut self) -> Vec<AssembledSnapshot> {
        std::mem::take(&mut self.assembled_snapshots)
    }

    pub fn digest_version(&self) -> DigestVersion {
        self.digest_version
    }

    pub fn set_digest_version(&mut self, digest_version: DigestVersion) {
        self.digest_version = digest_version;
    }

    pub fn with_digest_version(mut self, digest_version: DigestVersion) -> Self {
        self.digest_version = digest_version;
        self
    }

    pub fn is_spectator(&self) -> bool {
        self.spectator
    }

    pub fn current_tick(&self) -> u64 {
        self.current_tick
    }

    pub fn confirmed_tick(&self) -> u64 {
        self.confirmed_tick
    }

    pub fn max_stall_ticks(&self) -> u64 {
        self.max_stall_ticks
    }

    pub fn set_max_stall_ticks(&mut self, ticks: u64) {
        self.max_stall_ticks = ticks.max(1);
    }

    pub fn with_max_stall_ticks(mut self, ticks: u64) -> Self {
        self.max_stall_ticks = ticks.max(1);
        self
    }

    pub fn stall_ticks_waiting(&self) -> u64 {
        self.stall_ticks_waiting
    }

    pub fn remote_ack_tick(&self, peer_id: u8) -> Option<u64> {
        self.remote_ack_tick.get(&peer_id).copied()
    }

    pub fn last_heard_ms(&self, peer_id: u8) -> Option<u64> {
        self.last_heard_ms.get(&peer_id).copied()
    }

    pub fn disconnected_peers(&self) -> &BTreeSet<u8> {
        &self.disconnected_peers
    }

    pub fn stats(&self) -> RollbackStats {
        let mut s = self.stats.clone();
        s.current_tick = self.current_tick;
        s.confirmed_tick = self.confirmed_tick;
        s.packets_sent = self.transport.packets_sent();
        s.packets_received = self.transport.packets_received();
        s
    }

    pub fn desync_reports(&self) -> &[DesyncReport] {
        &self.desync_reports
    }

    pub fn digest_at(&self, tick: u64) -> Option<&str> {
        self.digests.get(&tick).map(String::as_str)
    }

    pub fn ui_status(&self) -> NetUiStatus {
        let mode = if self.spectator {
            "spectator"
        } else if self.config.player_count <= 1 {
            "local"
        } else if self.config.local_player == 0 {
            "host"
        } else {
            "client"
        };
        NetUiStatus {
            mode: mode.to_string(),
            local_player: self.config.local_player,
            player_count: self.config.player_count,
            connected_peers: self.connected_peers,
            ping_ms: self.stats.ping_ms,
            rollbacks: self.stats.rollbacks,
            confirmed_tick: self.confirmed_tick,
            desyncs: self.stats.desyncs,
        }
    }

    /// Sends a lightweight Ping packet to all remote peers.
    pub fn send_ping(&mut self, now_ms: u64) {
        let seq = self.next_ping_seq;
        self.next_ping_seq += 1;
        let pkt = NetPacket::Ping {
            seq,
            sent_ms: now_ms,
        };
        for p in 0..self.config.player_count {
            if p != self.config.local_player {
                let _ = self.transport.send_to(p, &pkt);
            }
        }
    }

    /// Drains incoming packets from the transport and records authoritative remote inputs/checksums.
    pub fn poll_network(&mut self, now_ms: u64) {
        let packets = self.transport.poll_recv();
        let mut seen_remote = std::collections::BTreeSet::new();
        for (from_peer, pkt) in packets {
            match pkt {
                NetPacket::InputBundle {
                    player_index,
                    start_tick,
                    inputs,
                    ack_tick,
                } => {
                    if (!self.spectator && player_index == self.config.local_player)
                        || player_index >= self.config.player_count
                    {
                        continue;
                    }
                    seen_remote.insert(player_index);
                    self.disconnected_peers.remove(&player_index);
                    self.last_heard_ms.insert(player_index, now_ms);
                    let ack_entry = self.remote_ack_tick.entry(player_index).or_insert(0);
                    *ack_entry = (*ack_entry).max(ack_tick);
                    if !inputs.is_empty() {
                        let last_tick = start_tick.saturating_add(inputs.len() as u64 - 1);
                        let max_entry = self.max_remote_tick.entry(player_index).or_insert(0);
                        *max_entry = (*max_entry).max(last_tick);
                    }
                    for (offset, inp) in inputs.into_iter().enumerate() {
                        let tick = start_tick + offset as u64;
                        if tick == 0 || tick <= self.confirmed_tick {
                            continue;
                        }
                        let slot = self.confirmed_inputs.entry(tick).or_default();
                        if slot.contains_key(&player_index) {
                            continue;
                        }
                        slot.insert(player_index, inp.clone());
                        // Check if this remote input disagrees with what we previously predicted & simulated.
                        if tick <= self.current_tick
                            && let Some(applied) = self
                                .applied_inputs
                                .get(&tick)
                                .and_then(|m| m.get(&player_index))
                            && *applied != inp
                        {
                            self.stats.mispredictions += 1;
                            self.earliest_misprediction = Some(
                                self.earliest_misprediction
                                    .map_or(tick, |prev| prev.min(tick)),
                            );
                        }
                    }
                }
                NetPacket::Checksum {
                    player_index,
                    tick,
                    digest_overall,
                } => {
                    if (self.spectator || player_index != self.config.local_player)
                        && player_index < self.config.player_count
                    {
                        seen_remote.insert(player_index);
                        self.disconnected_peers.remove(&player_index);
                        self.last_heard_ms.insert(player_index, now_ms);
                        self.remote_checksums
                            .insert((tick, player_index), digest_overall);
                    }
                }
                NetPacket::Ping { seq, sent_ms } => {
                    self.last_heard_ms.insert(from_peer, now_ms);
                    let _ = self
                        .transport
                        .send_to(from_peer, &NetPacket::Pong { seq, sent_ms });
                }
                NetPacket::Pong { seq: _, sent_ms } => {
                    self.last_heard_ms.insert(from_peer, now_ms);
                    let rtt = now_ms.saturating_sub(sent_ms).min(u32::MAX as u64) as u32;
                    self.stats.ping_ms = rtt;
                }
                NetPacket::Handshake { player_index, .. }
                | NetPacket::HandshakeAck {
                    host_player: player_index,
                    ..
                } => {
                    if (self.spectator || player_index != self.config.local_player)
                        && player_index < self.config.player_count
                    {
                        seen_remote.insert(player_index);
                        self.disconnected_peers.remove(&player_index);
                        self.last_heard_ms.insert(player_index, now_ms);
                    }
                }
                NetPacket::Disconnect { player_index } => {
                    if (self.spectator || player_index != self.config.local_player)
                        && player_index < self.config.player_count
                    {
                        self.disconnected_peers.insert(player_index);
                    }
                    self.pending_control_packets.push((from_peer, pkt));
                }
                NetPacket::LobbyState {
                    ref room_code,
                    ref slots,
                    started,
                } => {
                    self.last_heard_ms.insert(from_peer, now_ms);
                    self.pending_lobby_states
                        .push((room_code.clone(), slots.clone(), started));
                    self.pending_control_packets.push((from_peer, pkt));
                }
                NetPacket::SnapshotChunk {
                    transfer_id,
                    tick,
                    ref digest_overall,
                    chunk_index,
                    total_chunks,
                    ref data_b64,
                } => {
                    self.last_heard_ms.insert(from_peer, now_ms);
                    if let Ok(Some(assembled)) = self.snapshot_assembler.push_chunk_or_bundle(
                        transfer_id,
                        tick,
                        digest_overall.clone(),
                        chunk_index,
                        total_chunks,
                        data_b64,
                    ) {
                        self.assembled_snapshots.push(assembled);
                    }
                    self.pending_snapshot_chunks.push(pkt.clone());
                    self.pending_control_packets.push((from_peer, pkt));
                }
                NetPacket::LobbyLeave {
                    player_index: Some(p),
                    ..
                } => {
                    if (self.spectator || p != self.config.local_player)
                        && p < self.config.player_count
                    {
                        self.disconnected_peers.insert(p);
                    }
                    self.pending_control_packets.push((from_peer, pkt));
                }
                NetPacket::LobbyAnnounce { .. }
                | NetPacket::LobbyJoin { .. }
                | NetPacket::LobbyReady { .. }
                | NetPacket::SnapshotRequest { .. }
                | NetPacket::JoinRequest { .. }
                | NetPacket::JoinAccept { .. }
                | NetPacket::JoinReject { .. }
                | NetPacket::SessionStart { .. }
                | NetPacket::LobbyLeave {
                    player_index: None, ..
                } => {
                    self.last_heard_ms.insert(from_peer, now_ms);
                    self.pending_control_packets.push((from_peer, pkt));
                }
            }
        }
        if !seen_remote.is_empty() {
            self.connected_peers = self.connected_peers.max(seen_remote.len() as u8);
        }
        self.check_pending_checksums();
    }

    fn predict_or_confirm_input(&mut self, tick: u64, player: u8) -> PlayerFrameInput {
        if let Some(conf) = self
            .confirmed_inputs
            .get(&tick)
            .and_then(|m| m.get(&player))
        {
            return conf.clone();
        }
        // Predict by repeating the most recent known input (confirmed or applied) before `tick`.
        self.stats.predictions += 1;
        for back in (0..tick).rev() {
            if let Some(conf) = self
                .confirmed_inputs
                .get(&back)
                .and_then(|m| m.get(&player))
            {
                return conf.clone();
            }
            if let Some(app) = self.applied_inputs.get(&back).and_then(|m| m.get(&player)) {
                return app.clone();
            }
        }
        PlayerFrameInput::idle()
    }

    fn apply_tick_inputs(&mut self, world: &mut World, tick: u64) {
        let mut tick_map = BTreeMap::new();
        for p in 0..self.config.player_count {
            let cur = self.predict_or_confirm_input(tick, p);
            let prev = self
                .applied_inputs
                .get(&tick.saturating_sub(1))
                .and_then(|m| m.get(&p))
                .cloned()
                .unwrap_or_else(PlayerFrameInput::idle);
            cur.apply_to_input_state(&prev, world.player_input_mut(p));
            tick_map.insert(p, cur);
        }
        self.applied_inputs.insert(tick, tick_map);
    }

    /// Re-simulates from the earliest mispredicted tick up to `self.current_tick`.
    pub fn sync_and_rollback(&mut self, world: &mut World) -> Result<u64, NetError> {
        let Some(bad_tick) = self.earliest_misprediction.take() else {
            return Ok(0);
        };
        if bad_tick > self.current_tick {
            return Ok(0);
        }
        let restore_tick = bad_tick.saturating_sub(1);
        let Some(snap) = self.snapshots.get(restore_tick) else {
            return Err(NetError::RollbackOverflow {
                target_tick: restore_tick,
                oldest_snapshot: self.snapshots.oldest_tick(),
            });
        };

        world.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
        world
            .restore_local_rollback_state(snap)
            .map_err(|e| NetError::Sim(e.to_string()))?;
        world.discard_speculative_effects_after(restore_tick);

        let target = self.current_tick;
        let depth = target.saturating_sub(restore_tick);
        for t in bad_tick..=target {
            self.apply_tick_inputs(world, t);
            world.step_tick();
            self.snapshots.capture_from_world(t, world);
            let d = world.digest_with_version(self.digest_version).overall;
            self.digests.insert(t, d);
        }

        self.stats.rollbacks += 1;
        self.stats.max_rollback_depth = self.stats.max_rollback_depth.max(depth);
        self.stats.resimulated_ticks += depth;
        self.advance_confirmed_tick(world);
        Ok(depth)
    }

    fn advance_confirmed_tick(&mut self, world: &mut World) {
        let old_confirmed = self.confirmed_tick;
        let mut next = self.confirmed_tick + 1;
        loop {
            if next > self.current_tick {
                break;
            }
            let all_confirmed = self
                .confirmed_inputs
                .get(&next)
                .is_some_and(|m| (0..self.config.player_count).all(|p| m.contains_key(&p)));
            if !all_confirmed {
                break;
            }
            self.confirmed_tick = next;
            if !self.spectator
                && self.config.desync_check_interval > 0
                && self
                    .confirmed_tick
                    .is_multiple_of(self.config.desync_check_interval)
                && let Some(digest_overall) = self.digests.get(&self.confirmed_tick).cloned()
            {
                let pkt = NetPacket::Checksum {
                    player_index: self.config.local_player,
                    tick: self.confirmed_tick,
                    digest_overall,
                };
                for p in 0..self.config.player_count {
                    if p != self.config.local_player {
                        let _ = self.transport.send_to(p, &pkt);
                    }
                }
            }
            next += 1;
        }
        if self.confirmed_tick > old_confirmed {
            self.stall_ticks_waiting = 0;
        }
        world.confirm_effects_up_to(self.confirmed_tick);
        self.check_pending_checksums();
        self.prune_history();
    }

    fn min_remote_ack(&self) -> u64 {
        if self.spectator || self.config.player_count <= 1 {
            return self.confirmed_tick;
        }
        self.remote_ack_tick
            .values()
            .copied()
            .min()
            .unwrap_or(self.confirmed_tick)
    }

    fn missing_peers_at(&self, tick: u64) -> Vec<u8> {
        let present = self.confirmed_inputs.get(&tick);
        (0..self.config.player_count)
            .filter(|&p| {
                (self.spectator || p != self.config.local_player)
                    && present.is_none_or(|m| !m.contains_key(&p))
            })
            .collect()
    }

    fn check_pending_checksums(&mut self) {
        let confirmed = self.confirmed_tick;
        let ready_keys: Vec<(u64, u8)> = self
            .remote_checksums
            .keys()
            .copied()
            .filter(|(t, _)| *t <= confirmed)
            .collect();
        for key @ (tick, remote_player) in ready_keys {
            if let Some(remote_digest) = self.remote_checksums.remove(&key)
                && let Some(local_digest) = self.digests.get(&tick)
                && *local_digest != remote_digest
            {
                self.stats.desyncs += 1;
                self.desync_reports.push(DesyncReport {
                    tick,
                    remote_player,
                    local_digest: local_digest.clone(),
                    remote_digest,
                });
            }
        }
    }

    fn prune_history(&mut self) {
        // Retain snapshots/inputs behind `min(confirmed_tick, min_remote_ack)` so unacknowledged
        // local inputs remain available for ack-based gap repair, bounded by MAX_RESEND_HISTORY_TICKS.
        let min_ack = self.min_remote_ack();
        let anchor = self.confirmed_tick.min(min_ack);
        let desired_keep_from = anchor.saturating_sub(self.config.max_rollback_frames as u64 + 8);
        let max_retained_floor = self
            .current_tick
            .saturating_sub(MAX_RESEND_HISTORY_TICKS + self.config.max_rollback_frames as u64 + 16);
        let keep_from = desired_keep_from.max(max_retained_floor);
        self.applied_inputs.retain(|&t, _| t >= keep_from);
        self.confirmed_inputs.retain(|&t, _| t >= keep_from);
        // Keep periodic digests slightly longer for delayed checksum packets.
        let keep_digests_from = self.confirmed_tick.saturating_sub(600);
        self.digests.retain(|&t, _| t >= keep_digests_from);
    }

    /// Re-broadcasts unacknowledged local inputs starting from `min_remote_ack + 1`
    /// (or at least the configured `input_redundancy` window), bounded by `MAX_RESEND_HISTORY_TICKS`.
    pub fn flush_redundancy(&mut self) {
        if self.spectator || self.config.player_count <= 1 || self.last_local_target_tick == 0 {
            return;
        }
        let end = self.last_local_target_tick;
        let window = self.config.input_redundancy.max(1) as u64;
        let redundancy_start = end.saturating_sub(window - 1).max(1);
        let min_ack = self.min_remote_ack();
        let ack_start = min_ack.saturating_add(1).max(1);
        let history_floor = end.saturating_sub(MAX_RESEND_HISTORY_TICKS - 1).max(1);
        let start = redundancy_start.min(ack_start).max(history_floor);
        let mut inputs = Vec::with_capacity((end.saturating_sub(start) + 1) as usize);
        for t in start..=end {
            if let Some(inp) = self
                .confirmed_inputs
                .get(&t)
                .and_then(|m| m.get(&self.config.local_player))
            {
                inputs.push(inp.clone());
            } else {
                inputs.push(PlayerFrameInput::idle());
            }
        }
        let pkt = NetPacket::InputBundle {
            player_index: self.config.local_player,
            start_tick: start,
            inputs,
            ack_tick: self.confirmed_tick,
        };
        for p in 0..self.config.player_count {
            if p != self.config.local_player {
                let _ = self.transport.send_to(p, &pkt);
            }
        }
    }

    /// Polls remote packets, rolls back on misprediction, advances confirmed prefix,
    /// queues local input, and steps one tick.
    pub fn advance_tick(
        &mut self,
        world: &mut World,
        local_input: PlayerFrameInput,
    ) -> Result<StepOutcome, NetError> {
        self.advance_tick_at(world, local_input, 0)
    }

    /// Wall-clock-aware variant of [`RollbackSession::advance_tick`].
    pub fn advance_tick_at(
        &mut self,
        world: &mut World,
        local_input: PlayerFrameInput,
        now_ms: u64,
    ) -> Result<StepOutcome, NetError> {
        if world.is_recording() {
            world.mark_unrecorded_net_inputs();
        }
        world.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
        self.poll_network(now_ms);
        let resim_ticks = self.sync_and_rollback(world)?;
        let rolled_back = resim_ticks > 0;
        self.advance_confirmed_tick(world);

        let target_tick = self.current_tick + 1 + self.config.input_delay_frames as u64;
        if !self.spectator {
            self.confirmed_inputs
                .entry(target_tick)
                .or_default()
                .entry(self.config.local_player)
                .or_insert(local_input);
            self.last_local_target_tick = self.last_local_target_tick.max(target_tick);
            self.flush_redundancy();
        }

        if self.config.player_count > 1 {
            let min_ack = self.min_remote_ack();
            if !self.spectator
                && self.last_local_target_tick.saturating_sub(min_ack) > MAX_RESEND_HISTORY_TICKS
            {
                return Ok(StepOutcome::ResyncRequired {
                    current_tick: self.current_tick,
                    confirmed_tick: self.confirmed_tick,
                    missing_from_tick: min_ack + 1,
                    reason: format!(
                        "remote ack {min_ack} fell > {MAX_RESEND_HISTORY_TICKS} ticks behind local target {}",
                        self.last_local_target_tick
                    ),
                });
            }

            let next_unconfirmed = self.confirmed_tick + 1;
            for p in 0..self.config.player_count {
                if !self.spectator && p == self.config.local_player {
                    continue;
                }
                if let Some(&max_recv) = self.max_remote_tick.get(&p)
                    && max_recv.saturating_sub(self.confirmed_tick) > MAX_RESEND_HISTORY_TICKS
                    && self
                        .confirmed_inputs
                        .get(&next_unconfirmed)
                        .is_none_or(|m| !m.contains_key(&p))
                {
                    return Ok(StepOutcome::ResyncRequired {
                        current_tick: self.current_tick,
                        confirmed_tick: self.confirmed_tick,
                        missing_from_tick: next_unconfirmed,
                        reason: format!(
                            "peer {p} input gap from tick {next_unconfirmed} to {max_recv} exceeds {MAX_RESEND_HISTORY_TICKS} ticks"
                        ),
                    });
                }
            }

            if self.current_tick.saturating_sub(self.confirmed_tick) > MAX_RESEND_HISTORY_TICKS {
                return Ok(StepOutcome::ResyncRequired {
                    current_tick: self.current_tick,
                    confirmed_tick: self.confirmed_tick,
                    missing_from_tick: next_unconfirmed,
                    reason: format!(
                        "rollback window {}..={} exceeds {MAX_RESEND_HISTORY_TICKS} ticks",
                        self.confirmed_tick, self.current_tick
                    ),
                });
            }

            // Guard rollback window depth so peers wait gracefully under extreme packet loss.
            if self.current_tick.saturating_sub(self.confirmed_tick)
                >= self.config.max_rollback_frames as u64
            {
                self.stats.stall_frames += 1;
                self.stall_ticks_waiting += 1;
                if self.stall_ticks_waiting >= self.max_stall_ticks {
                    let missing_peers = self.missing_peers_at(next_unconfirmed);
                    return Ok(StepOutcome::PeerTimedOut {
                        current_tick: self.current_tick,
                        confirmed_tick: self.confirmed_tick,
                        missing_peers,
                    });
                }
                return Ok(StepOutcome::WaitingForRemote {
                    current_tick: self.current_tick,
                    confirmed_tick: self.confirmed_tick,
                });
            }
        }

        self.stall_ticks_waiting = 0;

        let next_tick = self.current_tick + 1;
        self.apply_tick_inputs(world, next_tick);
        world.step_tick();
        self.current_tick = next_tick;

        self.snapshots.capture_from_world(next_tick, world);
        let digest = world.digest_with_version(self.digest_version).overall;
        self.digests.insert(next_tick, digest);
        self.advance_confirmed_tick(world);

        Ok(StepOutcome::Advanced {
            tick: next_tick,
            rolled_back,
            resim_ticks,
        })
    }

    /// Catches up confirmation after advancing stops (e.g. end of a finite headless simulation).
    pub fn pump_catchup(&mut self, world: &mut World) -> Result<u64, NetError> {
        world.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
        self.poll_network(0);
        let resim = self.sync_and_rollback(world)?;
        self.advance_confirmed_tick(world);
        self.flush_redundancy();
        Ok(resim)
    }

    /// Injects a persistent deterministic entity-position perturbation at `confirmed_tick`
    /// and re-simulates forward to `current_tick` so subsequent checksums genuinely detect desync.
    pub fn inject_desync_at_confirmed(
        &mut self,
        world: &mut World,
        entity_id: &str,
        offset_x: f32,
    ) -> Result<(), NetError> {
        let base_tick = self.confirmed_tick;
        let Some(snap) = self.snapshots.get(base_tick) else {
            return Ok(());
        };
        world.set_effect_confirmation_mode(EffectConfirmationMode::SpeculativeRollback);
        world
            .restore_local_rollback_state(snap)
            .map_err(|e| NetError::Sim(e.to_string()))?;
        if let Some(ent) = world.entities.get(entity_id) {
            let mut pos = ent.transform.position;
            pos[0] += offset_x;
            world
                .set_entity_position(entity_id, pos)
                .map_err(|e| NetError::Sim(e.to_string()))?;
        }
        self.snapshots.capture_from_world(base_tick, world);
        let d = world.digest_with_version(self.digest_version).overall;
        self.digests.insert(base_tick, d);
        for t in (base_tick + 1)..=self.current_tick {
            self.apply_tick_inputs(world, t);
            world.step_tick();
            self.snapshots.capture_from_world(t, world);
            let dt = world.digest_with_version(self.digest_version).overall;
            self.digests.insert(t, dt);
        }
        Ok(())
    }
}
