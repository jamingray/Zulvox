//! Zero-GPU deterministic rollback multiplayer networking built on `WorldSnapshot`,
//! `StateDigest`, and per-player `InputState`.

pub mod harness;
pub mod protocol;
pub mod rollback;
pub mod transport;

pub use harness::{
    NetSimConfig, NetSimReport, PeerSimSummary, deterministic_player_input, run_net_simulation,
    run_udp_loopback_verification,
};
pub use protocol::{
    BTN_ACTION1, BTN_ACTION2, BTN_CROUCH, BTN_INTERACT, BTN_JUMP, BTN_SPRINT, MAX_PACKET_BYTES,
    NetError, NetPacket, PACKET_MAGIC, PACKET_VERSION, PlayerFrameInput, decode_packet,
    encode_packet,
};
pub use rollback::{DesyncReport, RollbackConfig, RollbackSession, RollbackStats, StepOutcome};
pub use transport::{
    NetCondition, NetTransport, SimulatedNetHub, SimulatedPeerTransport, UdpTransport,
};
