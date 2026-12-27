//! Zero-GPU deterministic rollback multiplayer networking built on `WorldSnapshot`,
//! `StateDigest`, and per-player `InputState`.

pub mod coordinator;
pub mod harness;
pub mod lobby;
pub mod protocol;
pub mod rollback;
pub mod transport;

pub use coordinator::{
    CatchingUpPhase, CoordinatorEvent, CoordinatorLinkTransport, CoordinatorState,
    DisconnectReason, JoiningPhase, LobbyPhase, SessionCoordinator, SessionCoordinatorConfig,
};
pub use harness::{
    LateJoinReport, NetSimConfig, NetSimReport, PeerSimSummary, deterministic_player_input,
    run_late_join_and_spectator_verification, run_net_simulation, run_udp_loopback_verification,
};
pub use lobby::{
    AssembledSnapshot, DiscoveredLobby, JoinSnapshotBundle, LanDiscoveryBeacon,
    LanDiscoveryScanner, LobbySession, SNAPSHOT_CHUNK_BYTES, SnapshotAssembler,
    encode_join_bundle_chunks, encode_snapshot_chunks, encode_snapshot_chunks_from_snapshot,
    encode_snapshot_chunks_with_version,
};
pub use protocol::{
    BTN_ACTION1, BTN_ACTION2, BTN_CROUCH, BTN_INTERACT, BTN_JUMP, BTN_SPRINT, LobbySlotInfo,
    MAX_PACKET_BYTES, NetError, NetPacket, PACKET_MAGIC, PACKET_VERSION, PeerEndpoint,
    PlayerFrameInput, RuntimeTier, SessionManifestCompat, build_net_input_window_snapshot,
    decode_packet, encode_packet,
};
pub use rollback::{DesyncReport, RollbackConfig, RollbackSession, RollbackStats, StepOutcome};
pub use transport::{
    NetCondition, NetTransport, SimulatedNetHub, SimulatedPeerTransport, UdpTransport,
};
