use serde::{Deserialize, Serialize};
use zulvox_contract::{ProjectManifest, SceneDocument};
use zulvox_sim::World;

use crate::protocol::{BTN_JUMP, NetError, NetPacket, PlayerFrameInput};
use crate::rollback::{DesyncReport, RollbackConfig, RollbackSession, StepOutcome};
use crate::transport::{NetCondition, NetTransport, SimulatedNetHub, UdpTransport};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NetSimConfig {
    pub players: u8,
    pub ticks: u64,
    pub seed: u64,
    pub latency_ticks: u64,
    pub jitter_ticks: u64,
    pub packet_loss_pct: f32,
    pub reorder_pct: f32,
    pub input_delay_frames: u32,
    pub max_rollback_frames: u32,
    pub desync_check_interval: u64,
    pub input_redundancy: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inject_desync_tick: Option<u64>,
}

impl Default for NetSimConfig {
    fn default() -> Self {
        Self {
            players: 2,
            ticks: 180,
            seed: 42,
            latency_ticks: 3,
            jitter_ticks: 1,
            packet_loss_pct: 10.0,
            reorder_pct: 15.0,
            input_delay_frames: 2,
            max_rollback_frames: 12,
            desync_check_interval: 30,
            input_redundancy: 8,
            inject_desync_tick: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeerSimSummary {
    pub player_index: u8,
    pub current_tick: u64,
    pub confirmed_tick: u64,
    pub digest_at_target: String,
    pub matches_reference: bool,
    pub rollbacks: u64,
    pub max_rollback_depth: u64,
    pub resimulated_ticks: u64,
    pub predictions: u64,
    pub mispredictions: u64,
    pub stall_frames: u64,
    pub desyncs: u64,
    pub packets_sent: u64,
    pub packets_received: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NetSimReport {
    pub ok: bool,
    pub transport: String,
    pub players: u8,
    pub ticks: u64,
    pub seed: u64,
    pub reference_digest: String,
    pub all_peers_match_reference: bool,
    pub total_rollbacks: u64,
    pub packets_dropped: u64,
    pub packets_reordered: u64,
    pub peers: Vec<PeerSimSummary>,
    pub desync_reports: Vec<DesyncReport>,
}

/// Generates varied, deterministic per-player inputs so rollback predictions are genuinely exercised.
pub fn deterministic_player_input(player_index: u8, tick: u64, seed: u64) -> PlayerFrameInput {
    let phase = tick
        .wrapping_add((player_index as u64 + 1) * 19)
        .wrapping_add(seed % 17);
    let slot = phase % 48;
    let mx = if slot < 14 {
        0.9
    } else if slot < 28 {
        -0.85
    } else if slot < 38 {
        0.25
    } else {
        0.0
    };
    let my = match (player_index + ((tick / 20) as u8)) % 4 {
        0 => 0.7,
        1 => -0.6,
        2 => 0.4,
        _ => -0.35,
    };
    let buttons = if phase.is_multiple_of(31) {
        BTN_JUMP
    } else {
        0
    };
    PlayerFrameInput::from_move_and_buttons([mx, my], buttons)
}

fn build_reference_digest(
    scene: &SceneDocument,
    manifest: Option<&ProjectManifest>,
    cfg: &NetSimConfig,
    attach_script: &dyn Fn(&mut World) -> Result<(), String>,
) -> Result<String, NetError> {
    let mut world = World::from_scene(scene.clone(), manifest, cfg.seed);
    attach_script(&mut world).map_err(NetError::Sim)?;
    let delay = cfg.input_delay_frames as u64;
    let mut prev_inputs: Vec<PlayerFrameInput> =
        (0..cfg.players).map(|_| PlayerFrameInput::idle()).collect();

    for t in 1..=cfg.ticks {
        for p in 0..cfg.players {
            let cur = if t <= delay {
                PlayerFrameInput::idle()
            } else {
                deterministic_player_input(p, t - delay, cfg.seed)
            };
            cur.apply_to_input_state(&prev_inputs[p as usize], world.player_input_mut(p));
            prev_inputs[p as usize] = cur;
        }
        world.step_tick();
    }
    Ok(world.digest().overall)
}

/// Runs a headless multi-peer deterministic rollback simulation over [`SimulatedNetHub`].
pub fn run_net_simulation(
    scene: &SceneDocument,
    manifest: Option<&ProjectManifest>,
    cfg: &NetSimConfig,
    attach_script: &dyn Fn(&mut World) -> Result<(), String>,
) -> Result<NetSimReport, NetError> {
    if !(1..=4).contains(&cfg.players) {
        return Err(NetError::InvalidConfig(format!(
            "players {} must be in 1..=4",
            cfg.players
        )));
    }
    let reference_digest = build_reference_digest(scene, manifest, cfg, attach_script)?;
    let hub = SimulatedNetHub::new(
        cfg.seed ^ 0x5A5A_1900,
        NetCondition {
            latency_ticks: cfg.latency_ticks,
            jitter_ticks: cfg.jitter_ticks,
            packet_loss_pct: cfg.packet_loss_pct,
            reorder_pct: cfg.reorder_pct,
            duplicate_pct: 0.0,
        },
    );

    let mut worlds = Vec::with_capacity(cfg.players as usize);
    let mut sessions = Vec::with_capacity(cfg.players as usize);
    for p in 0..cfg.players {
        let mut w = World::from_scene(scene.clone(), manifest, cfg.seed);
        attach_script(&mut w).map_err(NetError::Sim)?;
        let rcfg = RollbackConfig {
            player_count: cfg.players,
            local_player: p,
            max_rollback_frames: cfg.max_rollback_frames,
            input_delay_frames: cfg.input_delay_frames,
            desync_check_interval: cfg.desync_check_interval,
            input_redundancy: cfg.input_redundancy,
        };
        let sess = RollbackSession::new(rcfg, hub.peer(p), &w)?;
        worlds.push(w);
        sessions.push(sess);
    }

    let mut desync_injected = false;
    let max_steps = cfg.ticks + 120 + (cfg.latency_ticks + cfg.jitter_ticks) * 6;
    for step in 0..max_steps {
        hub.deliver_ready(step);

        for p in 0..cfg.players as usize {
            let cur_t = sessions[p].current_tick();
            if cur_t < cfg.ticks {
                let next_local_tick = cur_t + 1;
                let inp = deterministic_player_input(p as u8, next_local_tick, cfg.seed);
                let _ = sessions[p].advance_tick(&mut worlds[p], inp)?;
                if let Some(inject_t) = cfg.inject_desync_tick
                    && !desync_injected
                    && p == 1
                    && sessions[p].confirmed_tick() >= inject_t
                {
                    desync_injected = true;
                    // Perturb the first controller entity position by +1.5m on peer 1 after
                    // `inject_t` is confirmed so rollback cannot erase the simulated bug/tamper.
                    let target_id = worlds[p]
                        .entities
                        .iter()
                        .find_map(|(id, e)| {
                            e.components.contains_key("controller").then(|| id.clone())
                        })
                        .or_else(|| worlds[p].entities.keys().next().cloned());
                    if let Some(eid) = target_id {
                        sessions[p].inject_desync_at_confirmed(&mut worlds[p], &eid, 1.5)?;
                    }
                }
            } else {
                let _ = sessions[p].pump_catchup(&mut worlds[p])?;
            }
        }

        if sessions.iter().all(|s| s.confirmed_tick() >= cfg.ticks) {
            break;
        }
    }

    // Extra checksum flush so delayed checksum packets arrive and verify.
    for extra in 0..32u64 {
        hub.deliver_ready(max_steps + extra);
        for p in 0..cfg.players as usize {
            let _ = sessions[p].pump_catchup(&mut worlds[p])?;
        }
    }

    let (dropped, _dup, reordered) = hub.stats();
    let mut peers = Vec::with_capacity(cfg.players as usize);
    let mut desync_reports = Vec::new();
    let mut all_match = true;
    let mut total_rollbacks = 0u64;

    for (idx, sess) in sessions.iter().enumerate() {
        let st = sess.stats();
        total_rollbacks += st.rollbacks;
        let digest_at_target = sess.digest_at(cfg.ticks).unwrap_or("").to_string();
        let matches = digest_at_target == reference_digest;
        if !matches {
            all_match = false;
        }
        desync_reports.extend(sess.desync_reports().iter().cloned());
        peers.push(PeerSimSummary {
            player_index: idx as u8,
            current_tick: st.current_tick,
            confirmed_tick: st.confirmed_tick,
            digest_at_target,
            matches_reference: matches,
            rollbacks: st.rollbacks,
            max_rollback_depth: st.max_rollback_depth,
            resimulated_ticks: st.resimulated_ticks,
            predictions: st.predictions,
            mispredictions: st.mispredictions,
            stall_frames: st.stall_frames,
            desyncs: st.desyncs,
            packets_sent: st.packets_sent,
            packets_received: st.packets_received,
        });
    }

    let ok = all_match && desync_reports.is_empty();
    Ok(NetSimReport {
        ok,
        transport: "simulated".to_string(),
        players: cfg.players,
        ticks: cfg.ticks,
        seed: cfg.seed,
        reference_digest,
        all_peers_match_reference: all_match,
        total_rollbacks,
        packets_dropped: dropped,
        packets_reordered: reordered,
        peers,
        desync_reports,
    })
}

/// Runs a real OS loopback `std::net::UdpSocket` 2-peer handshake + rollback convergence test.
pub fn run_udp_loopback_verification(
    scene: &SceneDocument,
    manifest: Option<&ProjectManifest>,
    ticks: u64,
    seed: u64,
    attach_script: &dyn Fn(&mut World) -> Result<(), String>,
) -> Result<NetSimReport, NetError> {
    let cfg = NetSimConfig {
        players: 2,
        ticks,
        seed,
        latency_ticks: 0,
        jitter_ticks: 0,
        packet_loss_pct: 0.0,
        reorder_pct: 0.0,
        input_delay_frames: 2,
        max_rollback_frames: 12,
        desync_check_interval: 30,
        input_redundancy: 8,
        inject_desync_tick: None,
    };
    let reference_digest = build_reference_digest(scene, manifest, &cfg, attach_script)?;

    let mut host_tx = UdpTransport::bind("127.0.0.1:0")?;
    let mut client_tx = UdpTransport::bind("127.0.0.1:0")?;
    let host_addr: std::net::SocketAddr = host_tx
        .local_addr()
        .ok_or_else(|| NetError::Io("missing host local addr".to_string()))?
        .parse()
        .map_err(|e| NetError::Io(format!("{e}")))?;
    let client_addr: std::net::SocketAddr = client_tx
        .local_addr()
        .ok_or_else(|| NetError::Io("missing client local addr".to_string()))?
        .parse()
        .map_err(|e| NetError::Io(format!("{e}")))?;
    host_tx.add_peer(1, client_addr);
    client_tx.add_peer(0, host_addr);

    // Exchange real UDP Handshake / HandshakeAck packets.
    client_tx.send_to(
        0,
        &NetPacket::Handshake {
            player_index: 1,
            player_count: 2,
            tick_rate: scene.effective_tick_rate(manifest),
            seed,
        },
    )?;
    host_tx.send_to(
        1,
        &NetPacket::HandshakeAck {
            host_player: 0,
            assigned_player: 1,
            player_count: 2,
            tick_rate: scene.effective_tick_rate(manifest),
            seed,
        },
    )?;

    let mut w0 = World::from_scene(scene.clone(), manifest, seed);
    let mut w1 = World::from_scene(scene.clone(), manifest, seed);
    attach_script(&mut w0).map_err(NetError::Sim)?;
    attach_script(&mut w1).map_err(NetError::Sim)?;

    let mut s0 = RollbackSession::new(
        RollbackConfig {
            player_count: 2,
            local_player: 0,
            max_rollback_frames: cfg.max_rollback_frames,
            input_delay_frames: cfg.input_delay_frames,
            desync_check_interval: cfg.desync_check_interval,
            input_redundancy: cfg.input_redundancy,
        },
        host_tx,
        &w0,
    )?;
    let mut s1 = RollbackSession::new(
        RollbackConfig {
            player_count: 2,
            local_player: 1,
            max_rollback_frames: cfg.max_rollback_frames,
            input_delay_frames: cfg.input_delay_frames,
            desync_check_interval: cfg.desync_check_interval,
            input_redundancy: cfg.input_redundancy,
        },
        client_tx,
        &w1,
    )?;

    let max_steps = ticks + 120;
    for _ in 0..max_steps {
        if s0.current_tick() < ticks {
            let inp = deterministic_player_input(0, s0.current_tick() + 1, seed);
            let _ = s0.advance_tick(&mut w0, inp)?;
        } else {
            let _ = s0.pump_catchup(&mut w0)?;
        }
        if s1.current_tick() < ticks {
            let inp = deterministic_player_input(1, s1.current_tick() + 1, seed);
            let _ = s1.advance_tick(&mut w1, inp)?;
        } else {
            let _ = s1.pump_catchup(&mut w1)?;
        }
        if s0.confirmed_tick() >= ticks && s1.confirmed_tick() >= ticks {
            break;
        }
        std::thread::yield_now();
    }

    // Drain delayed checksum packets over loopback.
    for _ in 0..16 {
        let _ = s0.pump_catchup(&mut w0)?;
        let _ = s1.pump_catchup(&mut w1)?;
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let mut peers = Vec::new();
    let mut desync_reports = Vec::new();
    let mut all_match = true;
    let mut total_rollbacks = 0u64;
    for (idx, sess) in [&s0, &s1].into_iter().enumerate() {
        let st = sess.stats();
        total_rollbacks += st.rollbacks;
        let d = sess.digest_at(ticks).unwrap_or("").to_string();
        let matches = d == reference_digest;
        if !matches {
            all_match = false;
        }
        desync_reports.extend(sess.desync_reports().iter().cloned());
        peers.push(PeerSimSummary {
            player_index: idx as u8,
            current_tick: st.current_tick,
            confirmed_tick: st.confirmed_tick,
            digest_at_target: d,
            matches_reference: matches,
            rollbacks: st.rollbacks,
            max_rollback_depth: st.max_rollback_depth,
            resimulated_ticks: st.resimulated_ticks,
            predictions: st.predictions,
            mispredictions: st.mispredictions,
            stall_frames: st.stall_frames,
            desyncs: st.desyncs,
            packets_sent: st.packets_sent,
            packets_received: st.packets_received,
        });
    }

    let _ = StepOutcome::WaitingForRemote {
        current_tick: 0,
        confirmed_tick: 0,
    };

    Ok(NetSimReport {
        ok: all_match && desync_reports.is_empty(),
        transport: "udp-loopback".to_string(),
        players: 2,
        ticks,
        seed,
        reference_digest,
        all_peers_match_reference: all_match,
        total_rollbacks,
        packets_dropped: 0,
        packets_reordered: 0,
        peers,
        desync_reports,
    })
}
