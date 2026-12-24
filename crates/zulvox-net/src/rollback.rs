use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zulvox_sim::{NetUiStatus, World, WorldSnapshot};

use crate::protocol::{NetError, NetPacket, PlayerFrameInput};
use crate::transport::NetTransport;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
}

/// Deterministic peer-to-peer rollback engine layered cleanly over `WorldSnapshot` + `StateDigest`.
pub struct RollbackSession<T: NetTransport> {
    pub config: RollbackConfig,
    pub transport: T,
    current_tick: u64,
    confirmed_tick: u64,
    /// Snapshot captured *after* simulating tick `k`. Entry `0` is initial world state.
    snapshots: BTreeMap<u64, WorldSnapshot>,
    /// Authoritative/local confirmed inputs: `tick -> player_index -> input`.
    confirmed_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>>,
    /// Inputs actually fed into the simulation for tick `k` (confirmed or predicted).
    applied_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>>,
    /// Cached `StateDigest.overall` at tick `k`.
    digests: BTreeMap<u64, String>,
    /// Pending remote checksums waiting for local confirmation of tick `k`.
    remote_checksums: BTreeMap<(u64, u8), String>,
    /// Earliest tick where a newly confirmed remote input disagreed with our applied prediction.
    earliest_misprediction: Option<u64>,
    last_local_target_tick: u64,
    stats: RollbackStats,
    desync_reports: Vec<DesyncReport>,
    connected_peers: u8,
    next_ping_seq: u64,
    spectator: bool,
}

impl<T: NetTransport> RollbackSession<T> {
    pub fn new(
        config: RollbackConfig,
        transport: T,
        initial_world: &World,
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

        let snap0 = initial_world
            .snapshot()
            .map_err(|e| NetError::Sim(e.to_string()))?;
        let d0 = initial_world.digest().overall;

        let mut snapshots = BTreeMap::new();
        snapshots.insert(0, snap0);
        let mut digests = BTreeMap::new();
        digests.insert(0, d0);

        // Seed idle confirmed inputs for the initial input-delay window on every player
        // so all peers agree identically on ticks `1..=input_delay_frames`.
        let mut confirmed_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>> = BTreeMap::new();
        let mut applied_inputs: BTreeMap<u64, BTreeMap<u8, PlayerFrameInput>> = BTreeMap::new();
        let mut t0_inputs = BTreeMap::new();
        for p in 0..config.player_count {
            t0_inputs.insert(p, PlayerFrameInput::idle());
        }
        applied_inputs.insert(0, t0_inputs);

        for t in 1..=(config.input_delay_frames as u64) {
            let entry = confirmed_inputs.entry(t).or_default();
            for p in 0..config.player_count {
                entry.insert(p, PlayerFrameInput::idle());
            }
        }

        let last_local_target_tick = initial_world.clock.tick + config.input_delay_frames as u64;
        Ok(Self {
            config,
            transport,
            current_tick: initial_world.clock.tick,
            confirmed_tick: initial_world.clock.tick,
            snapshots,
            confirmed_inputs,
            applied_inputs,
            digests,
            remote_checksums: BTreeMap::new(),
            earliest_misprediction: None,
            last_local_target_tick,
            stats: RollbackStats::default(),
            desync_reports: Vec::new(),
            connected_peers: 0,
            next_ping_seq: 1,
            spectator: false,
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
        let base_tick = snapshot.clock.tick;
        let digest = world.digest().overall;
        let mut snapshots = BTreeMap::new();
        snapshots.insert(base_tick, snapshot);
        let mut digests = BTreeMap::new();
        digests.insert(base_tick, digest);
        let mut applied_inputs = BTreeMap::new();
        let mut base_map = BTreeMap::new();
        for p in 0..config.player_count {
            base_map.insert(p, PlayerFrameInput::idle());
        }
        applied_inputs.insert(base_tick, base_map);

        Ok(Self {
            config,
            transport,
            current_tick: base_tick,
            confirmed_tick: base_tick,
            snapshots,
            confirmed_inputs: BTreeMap::new(),
            applied_inputs,
            digests,
            remote_checksums: BTreeMap::new(),
            earliest_misprediction: None,
            last_local_target_tick: base_tick,
            stats: RollbackStats::default(),
            desync_reports: Vec::new(),
            connected_peers: 0,
            next_ping_seq: 1,
            spectator,
        })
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
                    ack_tick: _,
                } => {
                    if (!self.spectator && player_index == self.config.local_player)
                        || player_index >= self.config.player_count
                    {
                        continue;
                    }
                    seen_remote.insert(player_index);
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
                    if player_index != self.config.local_player {
                        seen_remote.insert(player_index);
                        self.remote_checksums
                            .insert((tick, player_index), digest_overall);
                    }
                }
                NetPacket::Ping { seq, sent_ms } => {
                    let _ = self
                        .transport
                        .send_to(from_peer, &NetPacket::Pong { seq, sent_ms });
                }
                NetPacket::Pong { seq: _, sent_ms } => {
                    let rtt = now_ms.saturating_sub(sent_ms).min(u32::MAX as u64) as u32;
                    self.stats.ping_ms = rtt;
                }
                NetPacket::Handshake { player_index, .. }
                | NetPacket::HandshakeAck {
                    host_player: player_index,
                    ..
                } => {
                    if player_index != self.config.local_player {
                        seen_remote.insert(player_index);
                    }
                }
                NetPacket::Disconnect { .. }
                | NetPacket::LobbyAnnounce { .. }
                | NetPacket::LobbyJoin { .. }
                | NetPacket::LobbyState { .. }
                | NetPacket::LobbyReady { .. }
                | NetPacket::SnapshotRequest { .. }
                | NetPacket::SnapshotChunk { .. } => {}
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
        let Some(snap) = self.snapshots.get(&restore_tick).cloned() else {
            let oldest = self.snapshots.keys().copied().next().unwrap_or(0);
            return Err(NetError::RollbackOverflow {
                target_tick: restore_tick,
                oldest_snapshot: oldest,
            });
        };

        world
            .restore(&snap)
            .map_err(|e| NetError::Sim(e.to_string()))?;

        let target = self.current_tick;
        let depth = target.saturating_sub(restore_tick);
        for t in bad_tick..=target {
            self.apply_tick_inputs(world, t);
            world.step_tick();
            // Suppress duplicated audio cues during deterministic rollback re-simulation.
            let _ = world.drain_audio_cues();
            let s = world.snapshot().map_err(|e| NetError::Sim(e.to_string()))?;
            let d = world.digest().overall;
            self.snapshots.insert(t, s);
            self.digests.insert(t, d);
        }

        self.stats.rollbacks += 1;
        self.stats.max_rollback_depth = self.stats.max_rollback_depth.max(depth);
        self.stats.resimulated_ticks += depth;
        self.advance_confirmed_tick();
        Ok(depth)
    }

    fn advance_confirmed_tick(&mut self) {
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
        self.check_pending_checksums();
        self.prune_history();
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
        // Retain a safety margin behind `confirmed_tick` so checksums/rollbacks always succeed.
        let keep_from = self
            .confirmed_tick
            .saturating_sub(self.config.max_rollback_frames as u64 + 8);
        self.snapshots.retain(|&t, _| t >= keep_from);
        self.applied_inputs.retain(|&t, _| t >= keep_from);
        self.confirmed_inputs.retain(|&t, _| t >= keep_from);
        // Keep periodic digests slightly longer for delayed checksum packets.
        let keep_digests_from = self.confirmed_tick.saturating_sub(600);
        self.digests.retain(|&t, _| t >= keep_digests_from);
    }

    /// Re-broadcasts the latest redundant window of local confirmed inputs to all remote peers.
    pub fn flush_redundancy(&mut self) {
        if self.spectator || self.config.player_count <= 1 || self.last_local_target_tick == 0 {
            return;
        }
        let end = self.last_local_target_tick;
        let window = self.config.input_redundancy.max(1) as u64;
        let start = end.saturating_sub(window - 1).max(1);
        let mut inputs = Vec::new();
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

    /// Polls remote packets, rolls back on misprediction, queues local input, and steps one tick.
    pub fn advance_tick(
        &mut self,
        world: &mut World,
        local_input: PlayerFrameInput,
    ) -> Result<StepOutcome, NetError> {
        self.poll_network(0);
        let resim_ticks = self.sync_and_rollback(world)?;
        let rolled_back = resim_ticks > 0;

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

        // Guard rollback window depth so peers wait gracefully under extreme packet loss.
        if self.config.player_count > 1
            && self.current_tick.saturating_sub(self.confirmed_tick)
                >= self.config.max_rollback_frames as u64
        {
            self.stats.stall_frames += 1;
            return Ok(StepOutcome::WaitingForRemote {
                current_tick: self.current_tick,
                confirmed_tick: self.confirmed_tick,
            });
        }

        let next_tick = self.current_tick + 1;
        self.apply_tick_inputs(world, next_tick);
        world.step_tick();
        self.current_tick = next_tick;

        let snap = world.snapshot().map_err(|e| NetError::Sim(e.to_string()))?;
        let digest = world.digest().overall;
        self.snapshots.insert(next_tick, snap);
        self.digests.insert(next_tick, digest);
        self.advance_confirmed_tick();

        Ok(StepOutcome::Advanced {
            tick: next_tick,
            rolled_back,
            resim_ticks,
        })
    }

    /// Catches up confirmation after advancing stops (e.g. end of a finite headless simulation).
    pub fn pump_catchup(&mut self, world: &mut World) -> Result<u64, NetError> {
        self.poll_network(0);
        self.flush_redundancy();
        let resim = self.sync_and_rollback(world)?;
        self.advance_confirmed_tick();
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
        let Some(snap) = self.snapshots.get(&base_tick).cloned() else {
            return Ok(());
        };
        world
            .restore(&snap)
            .map_err(|e| NetError::Sim(e.to_string()))?;
        if let Some(ent) = world.entities.get(entity_id) {
            let mut pos = ent.transform.position;
            pos[0] += offset_x;
            world
                .set_entity_position(entity_id, pos)
                .map_err(|e| NetError::Sim(e.to_string()))?;
        }
        let corrupted = world.snapshot().map_err(|e| NetError::Sim(e.to_string()))?;
        let d = world.digest().overall;
        self.snapshots.insert(base_tick, corrupted);
        self.digests.insert(base_tick, d);
        for t in (base_tick + 1)..=self.current_tick {
            self.apply_tick_inputs(world, t);
            world.step_tick();
            let _ = world.drain_audio_cues();
            let s = world.snapshot().map_err(|e| NetError::Sim(e.to_string()))?;
            let dt = world.digest().overall;
            self.snapshots.insert(t, s);
            self.digests.insert(t, dt);
        }
        Ok(())
    }
}
