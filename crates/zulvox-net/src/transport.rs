use std::collections::{BTreeMap, VecDeque};
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

use crate::protocol::{MAX_PACKET_BYTES, NetError, NetPacket, decode_packet, encode_packet};

/// Abstract packet transport for rollback networking (UDP, loopback, or deterministic simulator).
pub trait NetTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError>;
    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)>;
    fn local_addr(&self) -> Option<String> {
        None
    }
    fn packets_sent(&self) -> u64 {
        0
    }
    fn packets_received(&self) -> u64 {
        0
    }
}

/// Non-blocking UDP transport built purely on `std::net::UdpSocket` (zero extra crates).
pub struct UdpTransport {
    socket: UdpSocket,
    peers: BTreeMap<u8, SocketAddr>,
    addr_to_peer: BTreeMap<SocketAddr, u8>,
    recv_buf: Vec<u8>,
    sent: u64,
    received: u64,
}

impl UdpTransport {
    pub fn bind(bind_addr: &str) -> Result<Self, NetError> {
        let socket = UdpSocket::bind(bind_addr).map_err(|e| NetError::Io(e.to_string()))?;
        socket
            .set_nonblocking(true)
            .map_err(|e| NetError::Io(e.to_string()))?;
        Ok(Self {
            socket,
            peers: BTreeMap::new(),
            addr_to_peer: BTreeMap::new(),
            recv_buf: vec![0u8; MAX_PACKET_BYTES],
            sent: 0,
            received: 0,
        })
    }

    pub fn add_peer(&mut self, peer_id: u8, addr: SocketAddr) {
        self.peers.insert(peer_id, addr);
        self.addr_to_peer.insert(addr, peer_id);
    }

    pub fn peer_addr(&self, peer_id: u8) -> Option<SocketAddr> {
        self.peers.get(&peer_id).copied()
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub fn remove_peer(&mut self, peer_id: u8) {
        if let Some(addr) = self.peers.remove(&peer_id) {
            self.addr_to_peer.remove(&addr);
        }
    }

    pub fn bind_addr(&self) -> Option<SocketAddr> {
        self.socket.local_addr().ok()
    }

    pub fn send_to_addr(&mut self, addr: SocketAddr, packet: &NetPacket) -> Result<(), NetError> {
        let bytes = encode_packet(packet)?;
        match self.socket.send_to(&bytes, addr) {
            Ok(_) => {
                self.sent += 1;
                Ok(())
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(()),
            Err(e) => Err(NetError::Io(e.to_string())),
        }
    }

    /// Receives all currently queued valid `ZVNP` packets with their resolved optional `peer_id`
    /// and source `SocketAddr`, without dropping control/lobby/snapshot packets from unknown peers.
    pub fn poll_recv_with_addrs(&mut self) -> Vec<(Option<u8>, SocketAddr, NetPacket)> {
        let mut out = Vec::new();
        loop {
            match self.socket.recv_from(&mut self.recv_buf) {
                Ok((n, src)) => {
                    let Ok(pkt) = decode_packet(&self.recv_buf[..n]) else {
                        continue;
                    };
                    let peer_id = self.addr_to_peer.get(&src).copied().or(match &pkt {
                        NetPacket::Handshake { player_index, .. }
                        | NetPacket::InputBundle { player_index, .. }
                        | NetPacket::Checksum { player_index, .. }
                        | NetPacket::Disconnect { player_index } => Some(*player_index),
                        NetPacket::HandshakeAck { host_player, .. } => Some(*host_player),
                        NetPacket::LobbyLeave {
                            player_index: Some(p),
                            ..
                        } => Some(*p),
                        _ => None,
                    });
                    self.received += 1;
                    out.push((peer_id, src, pkt));
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        out
    }
}

impl NetTransport for UdpTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError> {
        let Some(&addr) = self.peers.get(&peer_id) else {
            return Ok(());
        };
        let bytes = encode_packet(packet)?;
        match self.socket.send_to(&bytes, addr) {
            Ok(_) => {
                self.sent += 1;
                Ok(())
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(()),
            Err(e) => Err(NetError::Io(e.to_string())),
        }
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        let mut out = Vec::new();
        loop {
            match self.socket.recv_from(&mut self.recv_buf) {
                Ok((n, src)) => {
                    let Ok(pkt) = decode_packet(&self.recv_buf[..n]) else {
                        continue;
                    };
                    let peer_id = if let Some(&pid) = self.addr_to_peer.get(&src) {
                        pid
                    } else {
                        // Dynamically bind incoming handshake / input packets by declared player index.
                        let pid_opt = match &pkt {
                            NetPacket::Handshake { player_index, .. }
                            | NetPacket::InputBundle { player_index, .. }
                            | NetPacket::Checksum { player_index, .. }
                            | NetPacket::Disconnect { player_index } => Some(*player_index),
                            NetPacket::HandshakeAck { host_player, .. } => Some(*host_player),
                            NetPacket::LobbyLeave {
                                player_index: Some(p),
                                ..
                            } => Some(*p),
                            NetPacket::Ping { .. }
                            | NetPacket::Pong { .. }
                            | NetPacket::LobbyAnnounce { .. }
                            | NetPacket::LobbyJoin { .. }
                            | NetPacket::LobbyState { .. }
                            | NetPacket::LobbyReady { .. }
                            | NetPacket::SnapshotRequest { .. }
                            | NetPacket::SnapshotChunk { .. }
                            | NetPacket::JoinRequest { .. }
                            | NetPacket::JoinAccept { .. }
                            | NetPacket::JoinReject { .. }
                            | NetPacket::SessionStart { .. }
                            | NetPacket::LobbyLeave {
                                player_index: None, ..
                            } => None,
                        };
                        if let Some(pid) = pid_opt {
                            self.add_peer(pid, src);
                            pid
                        } else {
                            continue;
                        }
                    };
                    self.received += 1;
                    out.push((peer_id, pkt));
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        out
    }

    fn local_addr(&self) -> Option<String> {
        self.socket.local_addr().ok().map(|a| a.to_string())
    }

    fn packets_sent(&self) -> u64 {
        self.sent
    }

    fn packets_received(&self) -> u64 {
        self.received
    }
}

/// Deterministic fault-injection parameters for [`SimulatedNetHub`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NetCondition {
    pub latency_ticks: u64,
    pub jitter_ticks: u64,
    pub packet_loss_pct: f32,
    pub reorder_pct: f32,
    pub duplicate_pct: f32,
}

struct InFlightPacket {
    deliver_at: u64,
    from_peer: u8,
    to_peer: u8,
    packet: NetPacket,
}

struct HubInner {
    rng: ChaCha8Rng,
    condition: NetCondition,
    current_step: u64,
    in_flight: Vec<InFlightPacket>,
    inboxes: BTreeMap<u8, VecDeque<(u8, NetPacket)>>,
    dropped: u64,
    duplicated: u64,
    reordered: u64,
}

/// Deterministic virtual packet switch for testing rollback convergence under loss/jitter/reorder.
#[derive(Clone)]
pub struct SimulatedNetHub {
    inner: Arc<Mutex<HubInner>>,
}

impl SimulatedNetHub {
    pub fn new(seed: u64, condition: NetCondition) -> Self {
        Self {
            inner: Arc::new(Mutex::new(HubInner {
                rng: ChaCha8Rng::seed_from_u64(seed),
                condition,
                current_step: 0,
                in_flight: Vec::new(),
                inboxes: BTreeMap::new(),
                dropped: 0,
                duplicated: 0,
                reordered: 0,
            })),
        }
    }

    pub fn peer(&self, peer_id: u8) -> SimulatedPeerTransport {
        let mut inner = self.inner.lock().unwrap();
        inner.inboxes.entry(peer_id).or_default();
        SimulatedPeerTransport {
            peer_id,
            hub: self.clone(),
            sent: 0,
            received: 0,
        }
    }

    pub fn deliver_ready(&self, step: u64) {
        let mut inner = self.inner.lock().unwrap();
        inner.current_step = step;
        let mut remaining = Vec::with_capacity(inner.in_flight.len());
        let mut ready = Vec::new();
        for pkt in inner.in_flight.drain(..) {
            if pkt.deliver_at <= step {
                ready.push(pkt);
            } else {
                remaining.push(pkt);
            }
        }
        inner.in_flight = remaining;
        for pkt in ready {
            inner
                .inboxes
                .entry(pkt.to_peer)
                .or_default()
                .push_back((pkt.from_peer, pkt.packet));
        }
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        let inner = self.inner.lock().unwrap();
        (inner.dropped, inner.duplicated, inner.reordered)
    }

    fn enqueue(&self, from_peer: u8, to_peer: u8, packet: &NetPacket) {
        let mut inner = self.inner.lock().unwrap();
        let cond = inner.condition;
        let roll_loss = (inner.rng.next_u32() as f32 / u32::MAX as f32) * 100.0;
        if cond.packet_loss_pct > 0.0 && roll_loss < cond.packet_loss_pct {
            inner.dropped += 1;
            return;
        }
        let jitter = if cond.jitter_ticks > 0 {
            inner.rng.next_u64() % (cond.jitter_ticks + 1)
        } else {
            0
        };
        let roll_reorder = (inner.rng.next_u32() as f32 / u32::MAX as f32) * 100.0;
        let extra_reorder = if cond.reorder_pct > 0.0 && roll_reorder < cond.reorder_pct {
            inner.reordered += 1;
            1 + (inner.rng.next_u64() % 3)
        } else {
            0
        };
        let deliver_at = inner.current_step + cond.latency_ticks + jitter + extra_reorder;
        inner.in_flight.push(InFlightPacket {
            deliver_at,
            from_peer,
            to_peer,
            packet: packet.clone(),
        });

        let roll_dup = (inner.rng.next_u32() as f32 / u32::MAX as f32) * 100.0;
        if cond.duplicate_pct > 0.0 && roll_dup < cond.duplicate_pct {
            inner.duplicated += 1;
            inner.in_flight.push(InFlightPacket {
                deliver_at: deliver_at + 1,
                from_peer,
                to_peer,
                packet: packet.clone(),
            });
        }
    }

    fn drain_inbox(&self, peer_id: u8) -> Vec<(u8, NetPacket)> {
        let mut inner = self.inner.lock().unwrap();
        inner
            .inboxes
            .entry(peer_id)
            .or_default()
            .drain(..)
            .collect()
    }
}

pub struct SimulatedPeerTransport {
    peer_id: u8,
    hub: SimulatedNetHub,
    sent: u64,
    received: u64,
}

impl NetTransport for SimulatedPeerTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError> {
        self.hub.enqueue(self.peer_id, peer_id, packet);
        self.sent += 1;
        Ok(())
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        let msgs = self.hub.drain_inbox(self.peer_id);
        self.received += msgs.len() as u64;
        msgs
    }

    fn local_addr(&self) -> Option<String> {
        Some(format!("sim://peer-{}", self.peer_id))
    }

    fn packets_sent(&self) -> u64 {
        self.sent
    }

    fn packets_received(&self) -> u64 {
        self.received
    }
}
