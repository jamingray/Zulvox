use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::json;
use zulvox_contract::storage::StoragePaths;
use zulvox_contract::{
    ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    MultiplayerConfig, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, SpawnComponent,
};
use zulvox_net::{
    BTN_JUMP, NetError, NetPacket, NetTransport, PlayerFrameInput, RollbackConfig, RollbackSession,
    StepOutcome,
};
use zulvox_sim::{DigestVersion, ScriptEngine, ScriptReloadResult, ScriptStats, SimEvent, World};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default, Clone)]
struct ManualTransportState {
    inbox: VecDeque<(u8, NetPacket)>,
    outbox: Vec<(u8, NetPacket)>,
    sent: u64,
    received: u64,
}

#[derive(Clone, Default)]
struct ManualTransport {
    inner: Arc<Mutex<ManualTransportState>>,
}

impl ManualTransport {
    fn push_incoming(&self, from_peer: u8, pkt: NetPacket) {
        self.inner.lock().unwrap().inbox.push_back((from_peer, pkt));
    }

    fn drain_outbox(&self) -> Vec<(u8, NetPacket)> {
        std::mem::take(&mut self.inner.lock().unwrap().outbox)
    }
}

impl NetTransport for ManualTransport {
    fn send_to(&mut self, peer_id: u8, packet: &NetPacket) -> Result<(), NetError> {
        let mut g = self.inner.lock().unwrap();
        g.outbox.push((peer_id, packet.clone()));
        g.sent += 1;
        Ok(())
    }

    fn poll_recv(&mut self) -> Vec<(u8, NetPacket)> {
        let mut g = self.inner.lock().unwrap();
        let out: Vec<_> = g.inbox.drain(..).collect();
        g.received += out.len() as u64;
        out
    }

    fn packets_sent(&self) -> u64 {
        self.inner.lock().unwrap().sent
    }

    fn packets_received(&self) -> u64 {
        self.inner.lock().unwrap().received
    }
}

struct RollbackEffectsScript;

impl ScriptEngine for RollbackEffectsScript {
    fn init_world(&mut self, _world: &mut World) -> Result<(), String> {
        Ok(())
    }

    fn step_scripts(&mut self, world: &mut World, _dt: f32, _tick_events: &[SimEvent]) {
        // Tick 2: only emit speculative save/audio/haptic/achievement when P1 has NOT jumped!
        // On Peer 0, P1 is predicted idle on tick 2, then P1's real BTN_JUMP arrives later and
        // forces rollback, cancelling these tick-2 effects completely.
        if world.clock.tick == 2 && !world.player_input(1).held("jump") {
            let mut data = BTreeMap::new();
            data.insert("tag".to_string(), json!("aborted_tick2"));
            let _ = world.save_write("slot_progress", data);
            world.play_sound("aborted_cue", None, 1.0, false, false);
            world.queue_rumble(0, 0.9, 0.9, 200);
            world.unlock_achievement("ach_aborted", json!({ "tick": 2 }));
        }

        // Tick 4: always emits confirmed effects once tick 4 confirms (should commit ONCE even if
        // tick 4 was simulated speculatively and later confirmed or re-simulated).
        if world.clock.tick == 4 {
            let mut data = BTreeMap::new();
            data.insert("tag".to_string(), json!("confirmed_tick4"));
            let _ = world.save_write("slot_progress", data);
            world.play_sound("confirmed_cue", None, 0.75, false, false);
            world.queue_rumble(0, 0.4, 0.4, 120);
            world.unlock_achievement("ach_confirmed", json!({ "tick": 4 }));
        }
    }

    fn on_entity_despawned(&mut self, _world: &mut World, _entity_id: &str) {}

    fn reload_module(
        &mut self,
        _world: &mut World,
        module_path: &str,
        _new_source: Option<&str>,
    ) -> ScriptReloadResult {
        ScriptReloadResult {
            ok: true,
            module: module_path.to_string(),
            reloaded_entities: Vec::new(),
            preserved_state_count: 0,
            errors: Vec::new(),
        }
    }

    fn on_world_restored(&mut self, _world: &mut World) -> Result<(), String> {
        Ok(())
    }

    fn stats(&self) -> ScriptStats {
        ScriptStats::default()
    }
}

fn mp_scene() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "D3RollbackEffects".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 2,
                max_rollback_frames: 8,
                input_delay_frames: 0,
                desync_check_interval: 2,
                input_redundancy: 6,
                split_screen: None,
                lobby: None,
            }),
        },
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new("floor", "Floor")
                .with_position([0.0, -0.5, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Static,
                    mass: None,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    ccd: false,
                    lock_axes: None,
                    gravity_scale: 1.0,
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([40.0, 1.0, 40.0]),
                    radius: None,
                    height: None,
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new("p0", "P0")
                .with_position([-2.0, 1.0, 0.0])
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(0),
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.4),
                    height: Some(1.6),
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.0),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ControllerKind::Character3d,
                    speed: 6.0,
                    jump: 6.0,
                    player_index: Some(0),
                    ..ControllerComponent::default()
                })),
            EntityDoc::new("p1", "P1")
                .with_position([2.0, 1.0, 0.0])
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(1),
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.4),
                    height: Some(1.6),
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.0),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ControllerKind::Character3d,
                    speed: 6.0,
                    jump: 6.0,
                    player_index: Some(1),
                    ..ControllerComponent::default()
                })),
        ],
        ui: None,
    }
}

#[test]
fn d3_forced_rollback_buffers_saves_audio_haptics_until_confirmed() {
    let tmp = TempDir::new("d3-net-effects");
    let storage = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.d3net",
        Some("p0"),
        tmp.path(),
        None,
        &tmp.path().join("userdata"),
    )
    .unwrap();
    let slot_path = storage.save_slot_path("slot_progress").unwrap();

    let scene = mp_scene();
    let mut w0 = World::from_scene(scene.clone(), None, 77);
    w0.set_storage_paths(storage, true);
    w0.attach_script_engine(Box::new(RollbackEffectsScript))
        .unwrap();

    let mut w1 = World::from_scene(scene, None, 77);
    w1.attach_script_engine(Box::new(RollbackEffectsScript))
        .unwrap();

    let tx0 = ManualTransport::default();
    let tx1 = ManualTransport::default();

    let cfg0 = RollbackConfig {
        player_count: 2,
        local_player: 0,
        max_rollback_frames: 8,
        input_delay_frames: 0,
        desync_check_interval: 2,
        input_redundancy: 6,
    };
    let cfg1 = RollbackConfig {
        local_player: 1,
        ..cfg0.clone()
    };

    let mut s0 =
        RollbackSession::new_with_digest_version(cfg0, tx0.clone(), &w0, DigestVersion::V2)
            .unwrap();
    let mut s1 =
        RollbackSession::new_with_digest_version(cfg1, tx1.clone(), &w1, DigestVersion::V2)
            .unwrap();

    // Advance P0 through ticks 1..=5 WITHOUT delivering P1's inputs yet (P0 predicts P1=idle).
    for t in 1..=5u64 {
        let out = s0
            .advance_tick_at(&mut w0, PlayerFrameInput::idle(), t * 16)
            .unwrap();
        assert!(matches!(out, StepOutcome::Advanced { .. }));
    }
    assert_eq!(s0.current_tick(), 5);
    assert_eq!(s0.confirmed_tick(), 0);

    // Tick 2 predicted save exists only in speculative in_memory_saves; disk & drains are empty!
    assert!(
        !slot_path.exists(),
        "must not write save to disk before confirm"
    );
    assert!(w0.drain_audio_cues().is_empty());
    assert!(w0.drain_rumble_commands().is_empty());
    assert!(w0.drain_confirmed_achievements().is_empty());

    // Advance P1 through ticks 1..=5 with P1 jumping on tick 2!
    for t in 1..=5u64 {
        let inp1 = if t == 2 {
            PlayerFrameInput::from_move_and_buttons([0.0, 0.0], BTN_JUMP)
        } else {
            PlayerFrameInput::idle()
        };
        let _ = s1.advance_tick_at(&mut w1, inp1, t * 16).unwrap();
    }

    // Deliver P1's packets to P0 -> triggers rollback from tick 2..=5 and confirms up to tick 5!
    for (_, pkt) in tx1.drain_outbox() {
        tx0.push_incoming(1, pkt);
    }
    let resim = s0.pump_catchup(&mut w0).unwrap();
    assert!(resim > 0, "expected forced rollback on P1 tick-2 jump");
    assert_eq!(s0.confirmed_tick(), 5);

    // Deliver P0's packets to P1 and flush checksums so V2 digests agree with 0 desyncs.
    for (_, pkt) in tx0.drain_outbox() {
        tx1.push_incoming(0, pkt);
    }
    let _ = s1.pump_catchup(&mut w1).unwrap();
    for (_, pkt) in tx1.drain_outbox() {
        tx0.push_incoming(1, pkt);
    }
    let _ = s0.pump_catchup(&mut w0).unwrap();
    assert!(s0.desync_reports().is_empty());
    assert!(s1.desync_reports().is_empty());
    assert_eq!(s0.digest_at(5), s1.digest_at(5));

    // Verify aborted tick-2 effects NEVER committed and tick-4 effects committed EXACTLY ONCE!
    assert!(
        slot_path.is_file(),
        "confirmed tick-4 save must write to disk"
    );
    let saved = fs::read_to_string(&slot_path).unwrap();
    assert!(saved.contains("confirmed_tick4"), "got: {saved}");
    assert!(
        !saved.contains("aborted_tick2"),
        "aborted save leaked: {saved}"
    );

    let cues = w0.drain_audio_cues();
    assert_eq!(
        cues.len(),
        1,
        "expected only 1 confirmed audio cue: {cues:?}"
    );
    assert_eq!(cues[0].asset, "confirmed_cue");

    let rumbles = w0.drain_rumble_commands();
    assert_eq!(rumbles.len(), 1, "expected only 1 confirmed rumble");
    assert_eq!(rumbles[0].duration_ms, 120);

    let achs = w0.drain_confirmed_achievements();
    assert_eq!(
        achs.len(),
        1,
        "expected only 1 confirmed achievement: {achs:?}"
    );
    assert_eq!(achs[0].id, "ach_confirmed");
}

#[test]
fn d3_v2_rollback_detects_paused_and_input_desync() {
    let scene = mp_scene();
    let mut w0 = World::from_scene(scene.clone(), None, 5);
    let mut w1 = World::from_scene(scene, None, 5);
    let tx0 = ManualTransport::default();
    let tx1 = ManualTransport::default();

    let cfg0 = RollbackConfig {
        player_count: 2,
        local_player: 0,
        max_rollback_frames: 8,
        input_delay_frames: 0,
        desync_check_interval: 2,
        input_redundancy: 4,
    };
    let cfg1 = RollbackConfig {
        local_player: 1,
        ..cfg0.clone()
    };

    let mut s0 =
        RollbackSession::new_with_digest_version(cfg0, tx0.clone(), &w0, DigestVersion::V2)
            .unwrap();
    let mut s1 =
        RollbackSession::new_with_digest_version(cfg1, tx1.clone(), &w1, DigestVersion::V2)
            .unwrap();

    // Diverge peer 1 via simulation_paused before tick 2 checksum.
    w1.set_simulation_paused(true);

    for t in 1..=2u64 {
        let _ = s0
            .advance_tick_at(&mut w0, PlayerFrameInput::idle(), t * 16)
            .unwrap();
        let _ = s1
            .advance_tick_at(&mut w1, PlayerFrameInput::idle(), t * 16)
            .unwrap();
        for (_, pkt) in tx0.drain_outbox() {
            tx1.push_incoming(0, pkt);
        }
        for (_, pkt) in tx1.drain_outbox() {
            tx0.push_incoming(1, pkt);
        }
    }
    for _ in 0..3 {
        for (_, pkt) in tx0.drain_outbox() {
            tx1.push_incoming(0, pkt);
        }
        for (_, pkt) in tx1.drain_outbox() {
            tx0.push_incoming(1, pkt);
        }
        let _ = s0.pump_catchup(&mut w0).unwrap();
        let _ = s1.pump_catchup(&mut w1).unwrap();
    }

    assert!(
        !s0.desync_reports().is_empty(),
        "V2 rollback checksum must detect simulation_paused divergence"
    );
}
