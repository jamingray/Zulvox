//! Live multiplayer session coordinator (`N2`) managing lifecycle state transitions,
//! manifest/runtime-tier negotiation, 1–4 player mesh/relay + spectator topology,
//! chunked `JoinSnapshotBundle` transfer, and `World` UI command/state synchronization.

use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use zulvox_sim::world::NetSessionCommand;
use zulvox_sim::{DigestVersion, NetLobbyState, NetUiStatus, World};

use crate::lobby::{
    AssembledSnapshot, DiscoveredLobby, LanDiscoveryBeacon, LanDiscoveryScanner, LobbySession,
    SnapshotAssembler, encode_join_bundle_chunks,
};
use crate::protocol::{
    LobbySlotInfo, NetError, NetPacket, PeerEndpoint, PlayerFrameInput, RuntimeTier,
    SessionManifestCompat,
};
use crate::rollback::{DesyncReport, RollbackConfig, RollbackSession, StepOutcome};
use crate::transport::{NetCondition, NetTransport, UdpTransport};

/// Joining sub-phase for `CoordinatorState::Joining`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum JoiningPhase {
    NegotiatingManifest,
}

/// Lobby sub-phase for `CoordinatorState::Lobby`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LobbyPhase {
    ReadySync,
}

/// Catching-up sub-phase for `CoordinatorState::CatchingUp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CatchingUpPhase {
    SnapshotInstall,
}

/// Reason a session entered [`CoordinatorState::Disconnected`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", rename_all = "camelCase")]
pub enum DisconnectReason {
    LocalLeave,
    HostClosed,
    ManifestMismatch(String),
    IncompatibleRuntimeTier(String),
    JoinRejected(String),
    PeerTimedOut(String),
    Desync(String),
    NetworkError(String),
}

impl std::fmt::Display for DisconnectReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LocalLeave => write!(f, "local leave"),
            Self::HostClosed => write!(f, "host closed session"),
            Self::ManifestMismatch(d) => write!(f, "manifest mismatch: {d}"),
            Self::IncompatibleRuntimeTier(d) => write!(f, "incompatible runtime tier: {d}"),
            Self::JoinRejected(d) => write!(f, "join rejected: {d}"),
            Self::PeerTimedOut(d) => write!(f, "peer timed out: {d}"),
            Self::Desync(d) => write!(f, "desync detected: {d}"),
            Self::NetworkError(d) => write!(f, "network error: {d}"),
        }
    }
}

/// Full live multiplayer lifecycle state machine (`N2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum CoordinatorState {
    #[default]
    Idle,
    Hosting,
    Discovering,
    Joining {
        phase: JoiningPhase,
    },
    Lobby {
        phase: LobbyPhase,
    },
    Starting,
    Playing,
    CatchingUp {
        phase: CatchingUpPhase,
    },
    Spectating,
    Disconnected {
        reason: DisconnectReason,
    },
}

impl CoordinatorState {
    pub fn as_label(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Hosting => "hosting",
            Self::Discovering => "discovering",
            Self::Joining {
                phase: JoiningPhase::NegotiatingManifest,
            } => "joining:negotiating_manifest",
            Self::Lobby {
                phase: LobbyPhase::ReadySync,
            } => "lobby:ready_sync",
            Self::Starting => "starting",
            Self::Playing => "playing",
            Self::CatchingUp {
                phase: CatchingUpPhase::SnapshotInstall,
            } => "catching_up:snapshot_install",
            Self::Spectating => "spectating",
            Self::Disconnected { .. } => "disconnected",
        }
    }
}

/// Configuration for [`SessionCoordinator`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionCoordinatorConfig {
    pub room_code: String,
    pub local_name: String,
    pub max_players: u8,
    pub max_spectators: u8,
    pub allow_late_join: bool,
    pub runtime_tier: RuntimeTier,
    pub digest_version: DigestVersion,
    pub max_rollback_frames: u32,
    pub input_delay_frames: u32,
    pub desync_check_interval: u64,
    pub input_redundancy: u32,
    pub peer_timeout_ms: u64,
    pub max_stall_ticks: u64,
}

impl Default for SessionCoordinatorConfig {
    fn default() -> Self {
        Self {
            room_code: "DEFAULT".to_string(),
            local_name: "Player".to_string(),
            max_players: 4,
            max_spectators: 8,
            allow_late_join: true,
            runtime_tier: RuntimeTier::NativeRapier,
            digest_version: DigestVersion::V2,
            max_rollback_frames: 12,
            input_delay_frames: 2,
            desync_check_interval: 30,
            input_redundancy: 6,
            peer_timeout_ms: 5_000,
            max_stall_ticks: 180,
        }
    }
}

/// Observable lifecycle events emitted by [`SessionCoordinator::drain_events`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoordinatorEvent {
    StateChanged(CoordinatorState),
    PeerJoined {
        slot_id: u8,
        player_index: Option<u8>,
        name: String,
    },
    PeerLeft {
        slot_id: u8,
        player_index: Option<u8>,
        reason: String,
    },
    Rejected(DisconnectReason),
    MatchStarted {
        player_count: u8,
        start_tick: u64,
    },
    SnapshotInstalled {
        tick: u64,
    },
    PeerTimedOut(Vec<u8>),
    Desync(DesyncReport),
}

#[derive(Default)]
struct LinkQueues {
    inbox: VecDeque<(u8, NetPacket)>,
    outbox: Vec<(u8, NetPacket)>,
    sent: u64,
    received: u64,
}

/// In-process packet queue bridging [`RollbackSession`] to [`SessionCoordinator`]'s UDP socket
/// so control/lobby/snapshot packets and rollback gameplay packets share one port cleanly.
#[derive(Clone, Default)]
pub struct CoordinatorLinkTransport {
    queues: Arc<Mutex<LinkQueues>>,
    local_addr_str: Option<String>,
}

impl CoordinatorLinkTransport {
    fn new(local_addr_str: Option<String>) -> Self {
        Self {
            queues: Arc::new(Mutex::new(LinkQueues::default())),
            local_addr_str,
        }
    }

    fn push_incoming(&self, from_peer: u8, pkt: NetPacket) {
        if let Ok(mut q) = self.queues.lock() {
            q.inbox.push_back((from_peer, pkt));
            q.received += 1;
        }
    }

    fn drain_outbox(&self) -> Vec<(u8, NetPacket)> {
        if let Ok(mut q) = self.queues.lock() {
            std::mem::take(&mut q.outbox)
        } else {
            Vec::new()
        }
    }
}

impl NetTransport for CoordinatorLinkTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError> {
        if let Ok(mut q) = self.queues.lock() {
            q.outbox.push((peer_id, packet.clone()));
            q.sent += 1;
        }
        Ok(())
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        if let Ok(mut q) = self.queues.lock() {
            q.inbox.drain(..).collect()
        } else {
            Vec::new()
        }
    }

    fn local_addr(&self) -> Option<String> {
        self.local_addr_str.clone()
    }

    fn packets_sent(&self) -> u64 {
        self.queues.lock().map_or(0, |q| q.sent)
    }

    fn packets_received(&self) -> u64 {
        self.queues.lock().map_or(0, |q| q.received)
    }
}

struct PendingFaultPacket {
    deliver_at_ms: u64,
    addr: SocketAddr,
    packet: NetPacket,
}

struct FaultInjector {
    rng: ChaCha8Rng,
    condition: NetCondition,
    tick_ms: u64,
    queue: Vec<PendingFaultPacket>,
}

impl FaultInjector {
    fn new(seed: u64, condition: NetCondition, tick_rate: u32) -> Self {
        let tick_ms = (1000 / tick_rate.max(1) as u64).max(1);
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            condition,
            tick_ms,
            queue: Vec::new(),
        }
    }

    fn schedule_send(
        &mut self,
        udp: &mut UdpTransport,
        addr: SocketAddr,
        packet: &NetPacket,
        now_ms: u64,
    ) -> Result<(), NetError> {
        let roll_loss = (self.rng.next_u32() as f32 / u32::MAX as f32) * 100.0;
        if self.condition.packet_loss_pct > 0.0 && roll_loss < self.condition.packet_loss_pct {
            return Ok(());
        }
        let jitter = if self.condition.jitter_ticks > 0 {
            self.rng.next_u64() % (self.condition.jitter_ticks + 1)
        } else {
            0
        };
        let roll_reorder = (self.rng.next_u32() as f32 / u32::MAX as f32) * 100.0;
        let reorder =
            if self.condition.reorder_pct > 0.0 && roll_reorder < self.condition.reorder_pct {
                1 + (self.rng.next_u64() % 3)
            } else {
                0
            };
        let delay_ms = (self.condition.latency_ticks + jitter + reorder) * self.tick_ms;
        if delay_ms == 0 {
            udp.send_to_addr(addr, packet)?;
        } else {
            self.queue.push(PendingFaultPacket {
                deliver_at_ms: now_ms.saturating_add(delay_ms),
                addr,
                packet: packet.clone(),
            });
        }
        let roll_dup = (self.rng.next_u32() as f32 / u32::MAX as f32) * 100.0;
        if self.condition.duplicate_pct > 0.0 && roll_dup < self.condition.duplicate_pct {
            self.queue.push(PendingFaultPacket {
                deliver_at_ms: now_ms.saturating_add(delay_ms + self.tick_ms),
                addr,
                packet: packet.clone(),
            });
        }
        Ok(())
    }

    fn flush(&mut self, udp: &mut UdpTransport, now_ms: u64) -> Result<(), NetError> {
        let mut remaining = Vec::with_capacity(self.queue.len());
        let mut due = Vec::new();
        for item in self.queue.drain(..) {
            if item.deliver_at_ms <= now_ms {
                due.push(item);
            } else {
                remaining.push(item);
            }
        }
        self.queue = remaining;
        for item in due {
            udp.send_to_addr(item.addr, &item.packet)?;
        }
        Ok(())
    }
}

/// Live multiplayer session coordinator managing lifecycle, handshake/manifest validation,
/// slot assignment, late-join held-input snapshot transfer, and rollback stepping (`N2`).
pub struct SessionCoordinator {
    config: SessionCoordinatorConfig,
    state: CoordinatorState,
    state_entered_ms: u64,
    is_host: bool,
    is_spectator: bool,
    udp: Option<UdpTransport>,
    host_addr: Option<SocketAddr>,
    local_slot_id: Option<u8>,
    local_player_index: Option<u8>,
    local_manifest: Option<SessionManifestCompat>,
    lobby: Option<LobbySession>,
    /// Remote peer addresses indexed by `slot_id`.
    peer_addrs: BTreeMap<u8, SocketAddr>,
    addr_to_slot: BTreeMap<SocketAddr, u8>,
    /// Idempotent nonce tracking `(SocketAddr, client_nonce) -> slot_id` on host.
    nonce_to_slot: BTreeMap<(SocketAddr, u64), u8>,
    /// Last heard wall-clock timestamp per remote `slot_id`.
    slot_last_heard_ms: BTreeMap<u8, u64>,
    client_nonce: u64,
    next_transfer_id: u32,
    expected_player_count: u8,
    expected_seed: u64,
    snapshot_assembler: SnapshotAssembler,
    link_transport: Option<CoordinatorLinkTransport>,
    rollback: Option<RollbackSession<CoordinatorLinkTransport>>,
    discovery_beacon: Option<(LanDiscoveryBeacon, String)>,
    discovery_scanner: Option<LanDiscoveryScanner>,
    fault_injector: Option<FaultInjector>,
    events: Vec<CoordinatorEvent>,
    client_world_sync_needed: bool,
}

impl SessionCoordinator {
    pub fn new(config: SessionCoordinatorConfig) -> Self {
        Self {
            config,
            state: CoordinatorState::Idle,
            state_entered_ms: 0,
            is_host: false,
            is_spectator: false,
            udp: None,
            host_addr: None,
            local_slot_id: None,
            local_player_index: None,
            local_manifest: None,
            lobby: None,
            peer_addrs: BTreeMap::new(),
            addr_to_slot: BTreeMap::new(),
            nonce_to_slot: BTreeMap::new(),
            slot_last_heard_ms: BTreeMap::new(),
            client_nonce: 1,
            next_transfer_id: 1,
            expected_player_count: 1,
            expected_seed: 0,
            snapshot_assembler: SnapshotAssembler::default(),
            link_transport: None,
            rollback: None,
            discovery_beacon: None,
            discovery_scanner: None,
            fault_injector: None,
            events: Vec::new(),
            client_world_sync_needed: false,
        }
    }

    pub fn config(&self) -> &SessionCoordinatorConfig {
        &self.config
    }

    pub fn state(&self) -> &CoordinatorState {
        &self.state
    }

    pub fn is_host(&self) -> bool {
        self.is_host
    }

    pub fn is_spectator(&self) -> bool {
        self.is_spectator
    }

    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.udp.as_ref().and_then(UdpTransport::bind_addr)
    }

    pub fn local_slot_id(&self) -> Option<u8> {
        self.local_slot_id
    }

    pub fn local_player_index(&self) -> Option<u8> {
        self.local_player_index
    }

    pub fn lobby(&self) -> Option<&LobbySession> {
        self.lobby.as_ref()
    }

    pub fn rollback_session(&self) -> Option<&RollbackSession<CoordinatorLinkTransport>> {
        self.rollback.as_ref()
    }

    pub fn rollback_session_mut(
        &mut self,
    ) -> Option<&mut RollbackSession<CoordinatorLinkTransport>> {
        self.rollback.as_mut()
    }

    pub fn drain_events(&mut self) -> Vec<CoordinatorEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn set_net_condition(&mut self, seed: u64, condition: NetCondition, tick_rate: u32) {
        self.fault_injector = Some(FaultInjector::new(seed, condition, tick_rate));
    }

    pub fn clear_net_condition(&mut self) {
        self.fault_injector = None;
    }

    fn set_state(&mut self, next: CoordinatorState, now_ms: u64) {
        if self.state != next {
            self.state = next.clone();
            self.state_entered_ms = now_ms;
            self.events.push(CoordinatorEvent::StateChanged(next));
        }
    }

    fn send_packet_to_addr(
        &mut self,
        addr: SocketAddr,
        pkt: &NetPacket,
        now_ms: u64,
        apply_faults: bool,
    ) -> Result<(), NetError> {
        let Some(ref mut udp) = self.udp else {
            return Err(NetError::Disconnected("no active socket".to_string()));
        };
        if apply_faults && let Some(ref mut fi) = self.fault_injector {
            fi.schedule_send(udp, addr, pkt, now_ms)
        } else {
            udp.send_to_addr(addr, pkt)
        }
    }

    /// Starts hosting a live multiplayer session bound to `bind_addr` (`Idle -> Hosting`).
    pub fn host(&mut self, bind_addr: &str, world: &World) -> Result<SocketAddr, NetError> {
        self.reset_session_storage();
        let udp = UdpTransport::bind(bind_addr)?;
        let addr = udp
            .bind_addr()
            .ok_or_else(|| NetError::Io("missing bound UDP address".to_string()))?;
        let manifest = SessionManifestCompat::from_world(
            world,
            self.config.runtime_tier,
            self.config.digest_version,
        );
        let lobby = LobbySession::new(
            self.config.room_code.clone(),
            self.config.local_name.clone(),
            self.config.max_players,
            self.config.max_spectators,
            self.config.allow_late_join,
        );
        self.udp = Some(udp);
        self.host_addr = Some(addr);
        self.is_host = true;
        self.is_spectator = false;
        self.local_slot_id = Some(0);
        self.local_player_index = Some(0);
        self.local_manifest = Some(manifest);
        self.lobby = Some(lobby);
        self.expected_seed = world.seed;
        self.expected_player_count = 1;
        self.set_state(CoordinatorState::Hosting, 0);
        Ok(addr)
    }

    /// Transitions `Hosting -> Lobby(ReadySync)`.
    pub fn open_lobby(&mut self) -> Result<(), NetError> {
        if !self.is_host {
            return Err(NetError::InvalidConfig(
                "only host can open lobby".to_string(),
            ));
        }
        match self.state {
            CoordinatorState::Hosting | CoordinatorState::Lobby { .. } => {
                self.set_state(
                    CoordinatorState::Lobby {
                        phase: LobbyPhase::ReadySync,
                    },
                    self.state_entered_ms,
                );
                Ok(())
            }
            _ => Err(NetError::InvalidConfig(format!(
                "cannot open lobby from state {}",
                self.state.as_label()
            ))),
        }
    }

    pub fn enable_discovery_beacon(
        &mut self,
        target_addr: SocketAddr,
        scene_name: impl Into<String>,
    ) -> Result<(), NetError> {
        let beacon = LanDiscoveryBeacon::bind_for_target(target_addr)?;
        self.discovery_beacon = Some((beacon, scene_name.into()));
        Ok(())
    }

    pub fn announce_lobby(&self) -> Result<(), NetError> {
        let Some((ref beacon, ref scene_name)) = self.discovery_beacon else {
            return Ok(());
        };
        let Some(ref lobby) = self.lobby else {
            return Ok(());
        };
        let host_addr = self
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|| "127.0.0.1:0".to_string());
        beacon.announce(lobby, &host_addr, scene_name)?;
        Ok(())
    }

    /// Enters LAN discovery mode (`Idle -> Discovering`).
    pub fn start_discovery(&mut self, bind_addr: SocketAddr) -> Result<SocketAddr, NetError> {
        let scanner = LanDiscoveryScanner::bind(bind_addr)?;
        let local = scanner.local_addr()?;
        self.discovery_scanner = Some(scanner);
        self.set_state(CoordinatorState::Discovering, 0);
        Ok(local)
    }

    pub fn poll_discovery(&mut self) -> Vec<DiscoveredLobby> {
        if let Some(ref mut scanner) = self.discovery_scanner {
            scanner.poll()
        } else {
            Vec::new()
        }
    }

    /// Initiates a manifest-negotiated join (`Idle | Discovering -> Joining(NegotiatingManifest)`).
    pub fn join(
        &mut self,
        bind_addr: &str,
        host_addr: SocketAddr,
        world: &World,
        spectator: bool,
    ) -> Result<(), NetError> {
        let manifest = SessionManifestCompat::from_world(
            world,
            self.config.runtime_tier,
            self.config.digest_version,
        );
        self.join_with_manifest(bind_addr, host_addr, manifest, spectator)
    }

    /// Initiates a join using an explicit [`SessionManifestCompat`] (useful for testing
    /// `ManifestMismatch` and `RuntimeTier::WebJsApprox` rejection/spectating).
    pub fn join_with_manifest(
        &mut self,
        bind_addr: &str,
        host_addr: SocketAddr,
        manifest: SessionManifestCompat,
        spectator: bool,
    ) -> Result<(), NetError> {
        self.reset_session_storage();
        let mut udp = UdpTransport::bind(bind_addr)?;
        let nonce = self.client_nonce;
        self.client_nonce = self.client_nonce.wrapping_add(1).max(1);
        let req = NetPacket::JoinRequest {
            player_name: self.config.local_name.clone(),
            spectator,
            manifest: manifest.clone(),
            client_nonce: nonce,
        };
        udp.send_to_addr(host_addr, &req)?;
        self.udp = Some(udp);
        self.host_addr = Some(host_addr);
        self.is_host = false;
        self.is_spectator = spectator;
        self.local_manifest = Some(manifest);
        self.set_state(
            CoordinatorState::Joining {
                phase: JoiningPhase::NegotiatingManifest,
            },
            0,
        );
        Ok(())
    }

    pub fn set_ready(&mut self, ready: bool) -> Result<(), NetError> {
        let Some(slot_id) = self.local_slot_id else {
            return Err(NetError::InvalidConfig("no local lobby slot".to_string()));
        };
        if self.is_host {
            if let Some(ref mut lobby) = self.lobby {
                lobby.set_ready(slot_id, ready);
            }
            self.broadcast_lobby_state();
            Ok(())
        } else {
            let Some(host_addr) = self.host_addr else {
                return Err(NetError::Disconnected("missing host addr".to_string()));
            };
            self.send_packet_to_addr(
                host_addr,
                &NetPacket::LobbyReady { slot_id, ready },
                0,
                false,
            )
        }
    }

    pub fn toggle_ready(&mut self) -> Result<bool, NetError> {
        let next = self
            .local_slot_id
            .and_then(|sid| self.lobby.as_ref()?.slot(sid))
            .is_none_or(|s| !s.ready);
        self.set_ready(next)?;
        Ok(next)
    }

    pub fn can_start(&self) -> bool {
        self.is_host && self.lobby.as_ref().is_some_and(LobbySession::can_start)
    }

    /// Host transitions `Hosting | Lobby(ReadySync) -> Starting -> Playing` and launches rollback.
    pub fn start_match(&mut self, world: &mut World) -> Result<(), NetError> {
        if !self.is_host {
            return Err(NetError::InvalidConfig(
                "only host can start match".to_string(),
            ));
        }
        if !self.lobby.as_ref().is_some_and(LobbySession::can_start) {
            return Err(NetError::InvalidConfig(
                if self.lobby.is_none() {
                    "no active lobby"
                } else {
                    "not all connected players are ready"
                }
                .to_string(),
            ));
        }
        self.set_state(CoordinatorState::Starting, 0);

        let (player_count, has_spectators, room_code, slots) = {
            let lobby = self.lobby.as_mut().expect("checked above");
            let pc = lobby.players_connected().clamp(1, 4);
            let specs = lobby.spectators_connected() > 0;
            lobby.started = true;
            (pc, specs, lobby.room_code.clone(), lobby.slots().to_vec())
        };
        let endpoints = self.build_peer_endpoints();
        let tick_rate = world.clock.tick_rate;
        let seed = world.seed;
        let start_tick = world.clock.tick;

        self.expected_player_count = player_count;
        self.expected_seed = seed;

        let start_pkt = NetPacket::SessionStart {
            room_code,
            player_count,
            tick_rate,
            seed,
            start_tick,
            slots,
            peer_endpoints: endpoints,
        };
        let addrs: Vec<SocketAddr> = self.peer_addrs.values().copied().collect();
        for addr in addrs {
            let _ = self.send_packet_to_addr(addr, &start_pkt, 0, false);
        }
        self.broadcast_lobby_state();

        let local_addr_str = self.local_addr().map(|a| a.to_string());
        let link = CoordinatorLinkTransport::new(local_addr_str);
        let rcfg = RollbackConfig {
            player_count,
            local_player: 0,
            max_rollback_frames: self.config.max_rollback_frames.max(1),
            input_delay_frames: self.config.input_delay_frames,
            desync_check_interval: self.config.desync_check_interval,
            input_redundancy: self.config.input_redundancy.max(1),
        };
        let mut sess = RollbackSession::new_with_digest_version(
            rcfg,
            link.clone(),
            world,
            self.config.digest_version,
        )?
        .with_max_stall_ticks(self.config.max_stall_ticks.max(1));
        sess.set_has_spectators(has_spectators);
        self.link_transport = Some(link);
        self.rollback = Some(sess);
        self.set_state(CoordinatorState::Playing, 0);
        self.events.push(CoordinatorEvent::MatchStarted {
            player_count,
            start_tick,
        });
        Ok(())
    }

    /// Gracefully notifies peers and transitions to `Disconnected { reason }`.
    pub fn leave(&mut self, reason: DisconnectReason) -> Result<(), NetError> {
        let slot_id = self.local_slot_id.unwrap_or(0);
        let player_index = self.local_player_index;
        let reason_str = reason.to_string();
        let leave_pkt = NetPacket::LobbyLeave {
            slot_id,
            player_index,
            reason: reason_str,
        };
        let targets: Vec<SocketAddr> = if self.is_host {
            self.peer_addrs.values().copied().collect()
        } else {
            let mut v: Vec<SocketAddr> = self.peer_addrs.values().copied().collect();
            if let Some(h) = self.host_addr
                && !v.contains(&h)
            {
                v.push(h);
            }
            v
        };
        for addr in targets {
            let _ = self.send_packet_to_addr(addr, &leave_pkt, 0, false);
            if let Some(p) = player_index {
                let _ = self.send_packet_to_addr(
                    addr,
                    &NetPacket::Disconnect { player_index: p },
                    0,
                    false,
                );
            }
        }
        self.close_transport_keep_state();
        self.set_state(CoordinatorState::Disconnected { reason }, 0);
        Ok(())
    }

    pub fn reset_to_idle(&mut self) {
        self.reset_session_storage();
        self.set_state(CoordinatorState::Idle, 0);
    }

    fn close_transport_keep_state(&mut self) {
        self.rollback = None;
        self.link_transport = None;
        self.udp = None;
        self.discovery_beacon = None;
        self.discovery_scanner = None;
        self.fault_injector = None;
        self.peer_addrs.clear();
        self.addr_to_slot.clear();
        self.nonce_to_slot.clear();
        self.slot_last_heard_ms.clear();
    }

    fn reset_session_storage(&mut self) {
        self.close_transport_keep_state();
        self.is_host = false;
        self.is_spectator = false;
        self.host_addr = None;
        self.local_slot_id = None;
        self.local_player_index = None;
        self.local_manifest = None;
        self.lobby = None;
        self.snapshot_assembler = SnapshotAssembler::default();
        self.expected_player_count = 1;
        self.expected_seed = 0;
        self.client_world_sync_needed = false;
    }

    fn build_peer_endpoints(&self) -> Vec<PeerEndpoint> {
        let Some(ref lobby) = self.lobby else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for s in lobby.slots() {
            if !s.connected {
                continue;
            }
            let addr = if s.slot_id == 0 {
                self.host_addr.map(|a| a.to_string())
            } else {
                self.peer_addrs.get(&s.slot_id).map(|a| a.to_string())
            };
            if let Some(addr) = addr {
                out.push(PeerEndpoint {
                    slot_id: s.slot_id,
                    player_index: s.player_index,
                    addr,
                });
            }
        }
        out
    }

    fn broadcast_lobby_state(&mut self) {
        let Some(ref lobby) = self.lobby else {
            return;
        };
        let pkt = lobby.to_packet();
        let addrs: Vec<SocketAddr> = self.peer_addrs.values().copied().collect();
        for addr in addrs {
            let _ = self.send_packet_to_addr(addr, &pkt, 0, false);
        }
    }

    fn spectator_addrs(&self) -> Vec<SocketAddr> {
        let Some(ref lobby) = self.lobby else {
            return Vec::new();
        };
        lobby
            .slots()
            .iter()
            .filter(|s| s.connected && s.player_index.is_none() && s.slot_id != 0)
            .filter_map(|s| self.peer_addrs.get(&s.slot_id).copied())
            .collect()
    }

    fn forward_to_spectators(&mut self, pkt: &NetPacket, now_ms: u64) {
        if !self.is_host {
            return;
        }
        let specs = self.spectator_addrs();
        for addr in specs {
            let _ = self.send_packet_to_addr(addr, pkt, now_ms, false);
        }
    }

    /// Flushes `RollbackSession` outbound packets over UDP (with optional fault injection)
    /// and forwards gameplay input bundles to connected spectators.
    fn flush_rollback_outbox(&mut self, now_ms: u64) -> Result<(), NetError> {
        let Some(ref link) = self.link_transport else {
            return Ok(());
        };
        let out = link.drain_outbox();
        let mut to_send: Vec<(SocketAddr, NetPacket)> = Vec::new();
        let mut spectator_forwards: Vec<NetPacket> = Vec::new();

        for (peer_id, pkt) in out {
            if matches!(
                pkt,
                NetPacket::InputBundle { .. } | NetPacket::Checksum { .. }
            ) {
                spectator_forwards.push(pkt.clone());
            }
            if let Some(ref udp) = self.udp
                && let Some(addr) = udp.peer_addr(peer_id)
            {
                to_send.push((addr, pkt));
            } else if !self.is_host
                && let Some(host_addr) = self.host_addr
            {
                // Relay fallback through host if direct peer address is absent.
                to_send.push((host_addr, pkt));
            }
        }

        for (addr, pkt) in to_send {
            self.send_packet_to_addr(addr, &pkt, now_ms, true)?;
        }
        for pkt in spectator_forwards {
            self.forward_to_spectators(&pkt, now_ms);
        }
        if let Some(ref mut fi) = self.fault_injector
            && let Some(ref mut udp) = self.udp
        {
            fi.flush(udp, now_ms)?;
        }
        Ok(())
    }

    /// Polls UDP socket, processes handshake/lobby/snapshot/disconnect packets, feeds rollback
    /// packets to [`RollbackSession`], and checks timeouts.
    pub fn poll(&mut self, world: &mut World, now_ms: u64) -> Result<(), NetError> {
        if let Some(ref mut fi) = self.fault_injector
            && let Some(ref mut udp) = self.udp
        {
            fi.flush(udp, now_ms)?;
        }

        let incoming = if let Some(ref mut udp) = self.udp {
            udp.poll_recv_with_addrs()
        } else {
            return Ok(());
        };

        for (resolved_peer_id, src, pkt) in incoming {
            if let Some(&sid) = self.addr_to_slot.get(&src) {
                self.slot_last_heard_ms.insert(sid, now_ms);
            }
            match pkt {
                NetPacket::JoinRequest {
                    player_name,
                    spectator,
                    manifest,
                    client_nonce,
                } => {
                    if self.is_host {
                        self.handle_host_join_request(
                            src,
                            player_name,
                            spectator,
                            manifest,
                            client_nonce,
                            world,
                            now_ms,
                        )?;
                    }
                }
                NetPacket::JoinAccept {
                    room_code,
                    slot_id,
                    assigned_player,
                    player_count,
                    max_players,
                    tick_rate: _,
                    seed,
                    manifest: _,
                    started,
                    current_tick: _,
                    slots,
                    peer_endpoints,
                } => {
                    if !self.is_host
                        && matches!(
                            self.state,
                            CoordinatorState::Joining {
                                phase: JoiningPhase::NegotiatingManifest
                            }
                        )
                    {
                        self.local_slot_id = Some(slot_id);
                        self.local_player_index = assigned_player;
                        self.expected_player_count = player_count;
                        self.expected_seed = seed;
                        let mut lobby = LobbySession::new(
                            room_code.clone(),
                            self.config.local_name.clone(),
                            max_players,
                            self.config.max_spectators,
                            self.config.allow_late_join,
                        );
                        lobby.replace_from_lobby_state(room_code, slots, started);
                        self.lobby = Some(lobby);
                        self.apply_peer_endpoints(&peer_endpoints);
                        if started {
                            self.set_state(
                                CoordinatorState::CatchingUp {
                                    phase: CatchingUpPhase::SnapshotInstall,
                                },
                                now_ms,
                            );
                            if let Some(host_addr) = self.host_addr {
                                let _ = self.send_packet_to_addr(
                                    host_addr,
                                    &NetPacket::SnapshotRequest {
                                        requester_id: slot_id as u32,
                                        spectator: self.is_spectator,
                                    },
                                    now_ms,
                                    false,
                                );
                            }
                        } else {
                            self.set_state(
                                CoordinatorState::Lobby {
                                    phase: LobbyPhase::ReadySync,
                                },
                                now_ms,
                            );
                        }
                    }
                }
                NetPacket::JoinReject {
                    reason_code,
                    message,
                } => {
                    if !self.is_host
                        && matches!(
                            self.state,
                            CoordinatorState::Joining {
                                phase: JoiningPhase::NegotiatingManifest
                            }
                        )
                    {
                        let reason = match reason_code.as_str() {
                            "incompatible_runtime_tier" => {
                                DisconnectReason::IncompatibleRuntimeTier(message.clone())
                            }
                            "manifest_mismatch" => {
                                DisconnectReason::ManifestMismatch(message.clone())
                            }
                            _ => DisconnectReason::JoinRejected(message.clone()),
                        };
                        self.events.push(CoordinatorEvent::Rejected(reason.clone()));
                        self.close_transport_keep_state();
                        self.set_state(CoordinatorState::Disconnected { reason }, now_ms);
                    }
                }
                NetPacket::LobbyReady { slot_id, ready } => {
                    if self.is_host
                        && let Some(ref mut lobby) = self.lobby
                        && lobby.set_ready(slot_id, ready)
                    {
                        self.broadcast_lobby_state();
                    }
                }
                NetPacket::LobbyState {
                    room_code,
                    slots,
                    started,
                } => {
                    if !self.is_host {
                        let max_p = self
                            .lobby
                            .as_ref()
                            .map_or(self.config.max_players, |l| l.max_players);
                        let mut lobby = self.lobby.take().unwrap_or_else(|| {
                            LobbySession::new(
                                room_code.clone(),
                                self.config.local_name.clone(),
                                max_p,
                                self.config.max_spectators,
                                self.config.allow_late_join,
                            )
                        });
                        lobby.replace_from_lobby_state(room_code, slots, started);
                        let new_player_count = lobby.players_connected().clamp(1, 4);
                        self.expected_player_count =
                            self.expected_player_count.max(new_player_count);
                        self.lobby = Some(lobby);
                        if let Some(ref mut rb) = self.rollback
                            && new_player_count > rb.config.player_count
                        {
                            let at_tick = rb.current_tick();
                            for p in rb.config.player_count..new_player_count {
                                rb.register_late_join_player(p, at_tick);
                            }
                        }
                    }
                }
                NetPacket::SessionStart {
                    room_code,
                    player_count,
                    tick_rate: _,
                    seed,
                    start_tick,
                    slots,
                    peer_endpoints,
                } => {
                    if !self.is_host {
                        self.handle_client_session_start(
                            room_code,
                            player_count,
                            seed,
                            start_tick,
                            slots,
                            peer_endpoints,
                            world,
                            now_ms,
                        )?;
                    }
                }
                NetPacket::SnapshotRequest {
                    requester_id,
                    spectator,
                } => {
                    if self.is_host {
                        self.handle_host_snapshot_request(
                            src,
                            requester_id,
                            spectator,
                            world,
                            now_ms,
                        )?;
                    }
                }
                NetPacket::SnapshotChunk {
                    transfer_id,
                    tick,
                    digest_overall,
                    chunk_index,
                    total_chunks,
                    data_b64,
                } => {
                    if !self.is_host
                        && matches!(
                            self.state,
                            CoordinatorState::CatchingUp {
                                phase: CatchingUpPhase::SnapshotInstall
                            }
                        )
                        && let Some(assembled) = self.snapshot_assembler.push_chunk_or_bundle(
                            transfer_id,
                            tick,
                            digest_overall,
                            chunk_index,
                            total_chunks,
                            &data_b64,
                        )?
                    {
                        self.install_assembled_snapshot(assembled, world, now_ms)?;
                    }
                }
                NetPacket::LobbyLeave {
                    slot_id,
                    player_index,
                    reason,
                } => {
                    if self.is_host {
                        self.handle_host_peer_left(slot_id, player_index, &reason);
                        if let (Some(p), Some(link)) = (player_index, self.link_transport.as_ref())
                        {
                            link.push_incoming(p, NetPacket::Disconnect { player_index: p });
                        }
                    } else if slot_id == 0 || player_index == Some(0) {
                        self.close_transport_keep_state();
                        self.set_state(
                            CoordinatorState::Disconnected {
                                reason: DisconnectReason::HostClosed,
                            },
                            now_ms,
                        );
                    } else {
                        if let Some(ref mut lobby) = self.lobby {
                            lobby.leave(slot_id);
                        }
                        if let (Some(p), Some(link)) = (player_index, self.link_transport.as_ref())
                        {
                            link.push_incoming(p, NetPacket::Disconnect { player_index: p });
                        }
                        self.events.push(CoordinatorEvent::PeerLeft {
                            slot_id,
                            player_index,
                            reason,
                        });
                    }
                }
                NetPacket::Disconnect { player_index } => {
                    if !self.is_host && player_index == 0 {
                        self.close_transport_keep_state();
                        self.set_state(
                            CoordinatorState::Disconnected {
                                reason: DisconnectReason::HostClosed,
                            },
                            now_ms,
                        );
                    } else {
                        if self.is_host {
                            let sid = self
                                .lobby
                                .as_ref()
                                .and_then(|l| l.slot_by_player(player_index))
                                .map(|s| s.slot_id);
                            if let Some(slot_id) = sid {
                                self.handle_host_peer_left(
                                    slot_id,
                                    Some(player_index),
                                    "disconnect",
                                );
                            }
                        }
                        if let Some(ref link) = self.link_transport {
                            link.push_incoming(
                                player_index,
                                NetPacket::Disconnect { player_index },
                            );
                        }
                    }
                }
                NetPacket::Ping { seq, sent_ms } => {
                    let _ = self.send_packet_to_addr(
                        src,
                        &NetPacket::Pong { seq, sent_ms },
                        now_ms,
                        false,
                    );
                }
                NetPacket::Pong { seq, sent_ms } => {
                    if let Some(ref link) = self.link_transport {
                        link.push_incoming(
                            resolved_peer_id.unwrap_or(0),
                            NetPacket::Pong { seq, sent_ms },
                        );
                    }
                }
                pkt @ (NetPacket::InputBundle { .. }
                | NetPacket::Checksum { .. }
                | NetPacket::Handshake { .. }
                | NetPacket::HandshakeAck { .. }) => {
                    let from_peer = resolved_peer_id.unwrap_or(match &pkt {
                        NetPacket::InputBundle { player_index, .. }
                        | NetPacket::Checksum { player_index, .. }
                        | NetPacket::Handshake { player_index, .. } => *player_index,
                        NetPacket::HandshakeAck { host_player, .. } => *host_player,
                        _ => 0,
                    });
                    if self.is_host
                        && matches!(
                            pkt,
                            NetPacket::InputBundle { .. } | NetPacket::Checksum { .. }
                        )
                    {
                        self.forward_to_spectators(&pkt, now_ms);
                    }
                    if let Some(ref link) = self.link_transport {
                        link.push_incoming(from_peer, pkt);
                    }
                }
                NetPacket::LobbyAnnounce { .. } | NetPacket::LobbyJoin { .. } => {}
            }
        }

        // Check coordinator-level timeouts (handshake / catchup / silent peer).
        self.check_timeouts(now_ms);

        if let Some(ref mut rb) = self.rollback {
            rb.poll_network(now_ms);
            for d in rb.desync_reports() {
                self.events.push(CoordinatorEvent::Desync(d.clone()));
            }
        }
        self.flush_rollback_outbox(now_ms)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_host_join_request(
        &mut self,
        src: SocketAddr,
        player_name: String,
        spectator: bool,
        manifest: SessionManifestCompat,
        client_nonce: u64,
        world: &World,
        now_ms: u64,
    ) -> Result<(), NetError> {
        let Some(host_manifest) = self.local_manifest.clone() else {
            return Ok(());
        };
        if let Err(err) = host_manifest.validate_peer_join(&manifest, spectator) {
            let (reason_code, reason_ev) = match &err {
                NetError::IncompatibleRuntimeTier(msg) => (
                    "incompatible_runtime_tier",
                    DisconnectReason::IncompatibleRuntimeTier(msg.clone()),
                ),
                NetError::ManifestMismatch(msg) => (
                    "manifest_mismatch",
                    DisconnectReason::ManifestMismatch(msg.clone()),
                ),
                _ => (
                    "join_rejected",
                    DisconnectReason::JoinRejected(err.to_string()),
                ),
            };
            self.events.push(CoordinatorEvent::Rejected(reason_ev));
            let _ = self.send_packet_to_addr(
                src,
                &NetPacket::JoinReject {
                    reason_code: reason_code.to_string(),
                    message: err.to_string(),
                },
                now_ms,
                false,
            );
            return Ok(());
        }

        // Idempotent handling if same client retries JoinRequest.
        let existing_slot = self.nonce_to_slot.get(&(src, client_nonce)).copied();
        let slot = if let Some(sid) = existing_slot {
            let Some(s) = self.lobby.as_ref().and_then(|l| l.slot(sid)).cloned() else {
                return Ok(());
            };
            s
        } else {
            let join_res = {
                let Some(ref mut lobby) = self.lobby else {
                    return Ok(());
                };
                lobby.join(player_name.clone(), spectator)
            };
            match join_res {
                Ok(slot) => {
                    self.peer_addrs.insert(slot.slot_id, src);
                    self.addr_to_slot.insert(src, slot.slot_id);
                    self.nonce_to_slot.insert((src, client_nonce), slot.slot_id);
                    self.slot_last_heard_ms.insert(slot.slot_id, now_ms);
                    if let (Some(p), Some(ref mut udp)) = (slot.player_index, self.udp.as_mut()) {
                        udp.add_peer(p, src);
                    }
                    self.events.push(CoordinatorEvent::PeerJoined {
                        slot_id: slot.slot_id,
                        player_index: slot.player_index,
                        name: slot.name.clone(),
                    });
                    slot
                }
                Err(err) => {
                    let msg = err.to_string();
                    let reason_code = if msg.contains("late-join is disabled") {
                        "late_join_disabled"
                    } else {
                        "room_full"
                    };
                    self.events
                        .push(CoordinatorEvent::Rejected(DisconnectReason::JoinRejected(
                            msg.clone(),
                        )));
                    let _ = self.send_packet_to_addr(
                        src,
                        &NetPacket::JoinReject {
                            reason_code: reason_code.to_string(),
                            message: msg,
                        },
                        now_ms,
                        false,
                    );
                    return Ok(());
                }
            }
        };

        if matches!(self.state, CoordinatorState::Hosting) {
            self.set_state(
                CoordinatorState::Lobby {
                    phase: LobbyPhase::ReadySync,
                },
                now_ms,
            );
        }

        let Some(ref lobby) = self.lobby else {
            return Ok(());
        };
        let started = lobby.started;
        let player_count = lobby.players_connected().clamp(1, 4);
        let max_players = lobby.max_players;
        let room_code = lobby.room_code.clone();
        let slots = lobby.slots().to_vec();
        let endpoints = self.build_peer_endpoints();

        if let Some(ref mut rb) = self.rollback {
            rb.set_has_spectators(lobby.spectators_connected() > 0);
        }

        let accept = NetPacket::JoinAccept {
            room_code,
            slot_id: slot.slot_id,
            assigned_player: slot.player_index,
            player_count,
            max_players,
            tick_rate: world.clock.tick_rate,
            seed: world.seed,
            manifest: host_manifest,
            started,
            current_tick: world.clock.tick,
            slots,
            peer_endpoints: endpoints,
        };
        self.send_packet_to_addr(src, &accept, now_ms, false)?;
        self.broadcast_lobby_state();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_client_session_start(
        &mut self,
        room_code: String,
        player_count: u8,
        seed: u64,
        start_tick: u64,
        slots: Vec<LobbySlotInfo>,
        peer_endpoints: Vec<PeerEndpoint>,
        world: &mut World,
        now_ms: u64,
    ) -> Result<(), NetError> {
        if matches!(
            self.state,
            CoordinatorState::Playing
                | CoordinatorState::Spectating
                | CoordinatorState::CatchingUp { .. }
        ) {
            return Ok(());
        }
        self.set_state(CoordinatorState::Starting, now_ms);
        self.expected_player_count = player_count.clamp(1, 4);
        self.expected_seed = seed;
        self.apply_peer_endpoints(&peer_endpoints);

        let max_p = self
            .lobby
            .as_ref()
            .map_or(self.config.max_players, |l| l.max_players);
        let mut lobby = self.lobby.take().unwrap_or_else(|| {
            LobbySession::new(
                room_code.clone(),
                self.config.local_name.clone(),
                max_p,
                self.config.max_spectators,
                self.config.allow_late_join,
            )
        });
        lobby.replace_from_lobby_state(room_code, slots, true);
        self.lobby = Some(lobby);

        let local_addr_str = self.local_addr().map(|a| a.to_string());
        let link = CoordinatorLinkTransport::new(local_addr_str);
        let rcfg = RollbackConfig {
            player_count: self.expected_player_count,
            local_player: self.local_player_index.unwrap_or(0),
            max_rollback_frames: self.config.max_rollback_frames.max(1),
            input_delay_frames: self.config.input_delay_frames,
            desync_check_interval: self.config.desync_check_interval,
            input_redundancy: self.config.input_redundancy.max(1),
        };
        let sess = if self.is_spectator {
            let snap = world.snapshot().map_err(|e| NetError::Sim(e.to_string()))?;
            RollbackSession::from_snapshot_with_digest_version(
                rcfg,
                link.clone(),
                snap,
                world,
                true,
                self.config.digest_version,
            )?
            .with_max_stall_ticks(self.config.max_stall_ticks.max(1))
        } else {
            RollbackSession::new_with_digest_version(
                rcfg,
                link.clone(),
                world,
                self.config.digest_version,
            )?
            .with_max_stall_ticks(self.config.max_stall_ticks.max(1))
        };
        self.link_transport = Some(link);
        self.rollback = Some(sess);
        let target_state = if self.is_spectator {
            CoordinatorState::Spectating
        } else {
            CoordinatorState::Playing
        };
        self.set_state(target_state, now_ms);
        self.events.push(CoordinatorEvent::MatchStarted {
            player_count: self.expected_player_count,
            start_tick,
        });
        Ok(())
    }

    fn handle_host_snapshot_request(
        &mut self,
        src: SocketAddr,
        requester_id: u32,
        spectator: bool,
        world: &World,
        now_ms: u64,
    ) -> Result<(), NetError> {
        let Some(ref mut rb) = self.rollback else {
            return Ok(());
        };
        if !spectator {
            let slot_id = self
                .addr_to_slot
                .get(&src)
                .copied()
                .unwrap_or(requester_id as u8);
            if let Some(p) = self
                .lobby
                .as_ref()
                .and_then(|l| l.slot(slot_id))
                .and_then(|s| s.player_index)
            {
                let cur_t = rb.current_tick();
                rb.register_late_join_player(p, cur_t);
                self.expected_player_count = self.expected_player_count.max(rb.config.player_count);
            }
        } else if let Some(ref lobby) = self.lobby {
            rb.set_has_spectators(lobby.spectators_connected() > 0);
        }

        let bundle = rb.export_join_bundle(world)?;
        let transfer_id = self.next_transfer_id;
        self.next_transfer_id = self.next_transfer_id.wrapping_add(1).max(1);
        let chunks = encode_join_bundle_chunks(transfer_id, &bundle)?;
        for chunk in chunks {
            self.send_packet_to_addr(src, &chunk, now_ms, false)?;
        }
        self.broadcast_lobby_state();
        Ok(())
    }

    fn install_assembled_snapshot(
        &mut self,
        assembled: AssembledSnapshot,
        world: &mut World,
        now_ms: u64,
    ) -> Result<(), NetError> {
        let local_addr_str = self.local_addr().map(|a| a.to_string());
        let link = CoordinatorLinkTransport::new(local_addr_str);
        let (tick, sess) = match assembled {
            AssembledSnapshot::JoinBundle(bundle) => {
                let rcfg = RollbackConfig {
                    player_count: bundle
                        .player_count
                        .max(self.expected_player_count)
                        .clamp(1, 4),
                    local_player: self.local_player_index.unwrap_or(0),
                    max_rollback_frames: self.config.max_rollback_frames.max(1),
                    input_delay_frames: bundle.input_delay_frames,
                    desync_check_interval: self.config.desync_check_interval,
                    input_redundancy: self.config.input_redundancy.max(1),
                };
                let s = RollbackSession::from_join_bundle(
                    rcfg,
                    link.clone(),
                    &bundle,
                    world,
                    self.is_spectator,
                    self.config.digest_version,
                )?
                .with_max_stall_ticks(self.config.max_stall_ticks.max(1));
                (bundle.tick, s)
            }
            AssembledSnapshot::WorldSnapshot {
                tick,
                digest_overall: _,
                snapshot,
            } => {
                let rcfg = RollbackConfig {
                    player_count: self.expected_player_count.clamp(1, 4),
                    local_player: self.local_player_index.unwrap_or(0),
                    max_rollback_frames: self.config.max_rollback_frames.max(1),
                    input_delay_frames: self.config.input_delay_frames,
                    desync_check_interval: self.config.desync_check_interval,
                    input_redundancy: self.config.input_redundancy.max(1),
                };
                let s = RollbackSession::from_snapshot_with_digest_version(
                    rcfg,
                    link.clone(),
                    *snapshot,
                    world,
                    self.is_spectator,
                    self.config.digest_version,
                )?
                .with_max_stall_ticks(self.config.max_stall_ticks.max(1));
                (tick, s)
            }
        };
        self.link_transport = Some(link);
        self.rollback = Some(sess);
        self.client_world_sync_needed = true;
        self.events
            .push(CoordinatorEvent::SnapshotInstalled { tick });
        let next_state = if self.is_spectator {
            CoordinatorState::Spectating
        } else {
            CoordinatorState::Playing
        };
        self.set_state(next_state, now_ms);
        Ok(())
    }

    fn apply_peer_endpoints(&mut self, endpoints: &[PeerEndpoint]) {
        let Some(ref mut udp) = self.udp else {
            return;
        };
        for ep in endpoints {
            if Some(ep.slot_id) == self.local_slot_id {
                continue;
            }
            if let Ok(addr) = ep.addr.parse::<SocketAddr>() {
                self.peer_addrs.insert(ep.slot_id, addr);
                self.addr_to_slot.insert(addr, ep.slot_id);
                if let Some(p) = ep.player_index {
                    udp.add_peer(p, addr);
                }
            }
        }
    }

    fn handle_host_peer_left(&mut self, slot_id: u8, player_index: Option<u8>, reason: &str) {
        if let Some(addr) = self.peer_addrs.remove(&slot_id) {
            self.addr_to_slot.remove(&addr);
        }
        self.slot_last_heard_ms.remove(&slot_id);
        if let Some(p) = player_index
            && let Some(ref mut udp) = self.udp
        {
            udp.remove_peer(p);
        }
        if let Some(ref mut lobby) = self.lobby {
            lobby.leave(slot_id);
            let specs = lobby.spectators_connected() > 0;
            if let Some(ref mut rb) = self.rollback {
                rb.set_has_spectators(specs);
            }
        }
        self.events.push(CoordinatorEvent::PeerLeft {
            slot_id,
            player_index,
            reason: reason.to_string(),
        });
        self.broadcast_lobby_state();
    }

    fn check_timeouts(&mut self, now_ms: u64) {
        if self.config.peer_timeout_ms == 0 || now_ms == 0 {
            return;
        }
        if matches!(
            self.state,
            CoordinatorState::Joining { .. } | CoordinatorState::CatchingUp { .. }
        ) && now_ms.saturating_sub(self.state_entered_ms) > self.config.peer_timeout_ms
        {
            let reason = DisconnectReason::PeerTimedOut(format!(
                "timed out after {} ms in state {}",
                now_ms.saturating_sub(self.state_entered_ms),
                self.state.as_label()
            ));
            self.close_transport_keep_state();
            self.set_state(CoordinatorState::Disconnected { reason }, now_ms);
            return;
        }

        if self.is_host
            && matches!(self.state, CoordinatorState::Playing)
            && !self.slot_last_heard_ms.is_empty()
        {
            let expired: Vec<(u8, Option<u8>)> = self
                .slot_last_heard_ms
                .iter()
                .filter_map(|(&sid, &last)| {
                    if sid != 0 && now_ms.saturating_sub(last) > self.config.peer_timeout_ms {
                        let p = self
                            .lobby
                            .as_ref()
                            .and_then(|l| l.slot(sid))
                            .and_then(|s| s.player_index);
                        Some((sid, p))
                    } else {
                        None
                    }
                })
                .collect();
            for (sid, p) in expired {
                if let Some(player) = p {
                    self.events
                        .push(CoordinatorEvent::PeerTimedOut(vec![player]));
                }
                self.handle_host_peer_left(sid, p, "timeout");
            }
        }
    }

    /// Advances one rollback tick when in `Playing` or `Spectating`, handling network polling,
    /// outbox flushing, spectator input forwarding, and `World` status synchronization.
    pub fn step_tick(
        &mut self,
        world: &mut World,
        local_input: PlayerFrameInput,
        now_ms: u64,
    ) -> Result<Option<StepOutcome>, NetError> {
        self.poll(world, now_ms)?;
        if !matches!(
            self.state,
            CoordinatorState::Playing | CoordinatorState::Spectating
        ) {
            self.sync_to_world(world);
            return Ok(None);
        }
        let outcome = if let Some(ref mut rb) = self.rollback {
            let out = rb.advance_tick_at(world, local_input, now_ms)?;
            for d in rb.desync_reports() {
                self.events.push(CoordinatorEvent::Desync(d.clone()));
            }
            Some(out)
        } else {
            None
        };

        // Ensure solo-host + spectator still emits InputBundles to spectators.
        if self.is_host && !self.spectator_addrs().is_empty() {
            let bundle_opt = self
                .rollback
                .as_ref()
                .and_then(RollbackSession::build_local_input_bundle);
            if let Some(bundle_pkt) = bundle_opt {
                self.forward_to_spectators(&bundle_pkt, now_ms);
            }
        }
        self.flush_rollback_outbox(now_ms)?;

        if let Some(StepOutcome::PeerTimedOut {
            ref missing_peers, ..
        }) = outcome
        {
            self.events
                .push(CoordinatorEvent::PeerTimedOut(missing_peers.clone()));
        }
        self.sync_to_world(world);
        Ok(outcome)
    }

    pub fn pump_catchup(&mut self, world: &mut World, now_ms: u64) -> Result<(), NetError> {
        self.poll(world, now_ms)?;
        if let Some(ref mut rb) = self.rollback {
            let _ = rb.pump_catchup(world)?;
            for d in rb.desync_reports() {
                self.events.push(CoordinatorEvent::Desync(d.clone()));
            }
        }
        if self.is_host && !self.spectator_addrs().is_empty() {
            let bundle_opt = self
                .rollback
                .as_ref()
                .and_then(RollbackSession::build_local_input_bundle);
            if let Some(bundle_pkt) = bundle_opt {
                self.forward_to_spectators(&bundle_pkt, now_ms);
            }
        }
        self.flush_rollback_outbox(now_ms)?;
        self.sync_to_world(world);
        Ok(())
    }

    /// Drains [`NetSessionCommand`]s emitted by `World` UI actions (`ui-net-host`, `ui-net-join:*`,
    /// `ui-net-ready`, `ui-net-leave`), executes them against this coordinator, polls network IO,
    /// and pushes confirmed coordinator state back into `World` via `apply_session_lobby_snapshot`.
    pub fn process_world_commands(
        &mut self,
        world: &mut World,
        default_bind_addr: &str,
        now_ms: u64,
    ) -> Result<(), NetError> {
        world.set_net_coordinator_attached(true);
        let cmds = world.drain_net_session_commands();
        for cmd in cmds {
            match cmd {
                NetSessionCommand::Host {
                    room_code,
                    bind_addr,
                } => {
                    if let Some(rc) = room_code
                        && !rc.trim().is_empty()
                    {
                        self.config.room_code = rc;
                    }
                    let bind = bind_addr.as_deref().unwrap_or(default_bind_addr);
                    self.host(bind, world)?;
                }
                NetSessionCommand::Join { addr, spectator } => {
                    let parsed: SocketAddr = addr.parse().map_err(|e| {
                        NetError::InvalidConfig(format!("invalid join addr '{addr}': {e}"))
                    })?;
                    self.join("127.0.0.1:0", parsed, world, spectator)?;
                }
                NetSessionCommand::SetReady { ready } => {
                    if let Some(r) = ready {
                        let _ = self.set_ready(r);
                    } else {
                        let _ = self.toggle_ready();
                    }
                }
                NetSessionCommand::Leave => {
                    let _ = self.leave(DisconnectReason::LocalLeave);
                }
                NetSessionCommand::StartMatch => {
                    self.start_match(world)?;
                }
            }
        }
        self.poll(world, now_ms)?;
        self.sync_to_world(world);
        Ok(())
    }

    pub fn ui_status(&self) -> Option<NetUiStatus> {
        self.rollback.as_ref().map(RollbackSession::ui_status)
    }

    pub fn to_world_lobby_state(&self) -> NetLobbyState {
        let mode = match &self.state {
            CoordinatorState::Idle => "offline",
            CoordinatorState::Hosting => "hosting",
            CoordinatorState::Discovering => "discovering",
            CoordinatorState::Joining { .. } => "joining",
            CoordinatorState::Lobby { .. } => {
                if self.is_host {
                    "hosting"
                } else if self.is_spectator {
                    "spectating"
                } else {
                    "joined"
                }
            }
            CoordinatorState::Starting => "starting",
            CoordinatorState::Playing => {
                if self.is_host {
                    "hosting"
                } else {
                    "playing"
                }
            }
            CoordinatorState::CatchingUp { .. } => "catching_up",
            CoordinatorState::Spectating => "spectating",
            CoordinatorState::Disconnected { .. } => "disconnected",
        };
        let disconnect_reason = match &self.state {
            CoordinatorState::Disconnected { reason } => Some(reason.to_string()),
            _ => None,
        };
        let addr = self
            .host_addr
            .or_else(|| self.local_addr())
            .map(|a| a.to_string());
        let tier = Some(self.config.runtime_tier.as_str().to_string());
        if let Some(ref lobby) = self.lobby {
            lobby.to_world_lobby_state(
                mode,
                addr,
                self.local_slot_id,
                self.local_player_index,
                Some(self.state.as_label().to_string()),
                disconnect_reason,
                tier,
            )
        } else {
            NetLobbyState {
                mode: mode.to_string(),
                addr,
                room_code: self.config.room_code.clone(),
                ready: false,
                spectators: 0,
                players: Vec::new(),
                allow_late_join: self.config.allow_late_join,
                session_state: Some(self.state.as_label().to_string()),
                disconnect_reason,
                local_slot_id: self.local_slot_id,
                local_player_index: self.local_player_index,
                runtime_tier: tier,
                max_players: Some(self.config.max_players),
            }
        }
    }

    pub fn sync_to_world(&self, world: &mut World) {
        world.apply_session_lobby_snapshot(self.to_world_lobby_state(), self.ui_status());
    }
}
