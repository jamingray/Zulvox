//! Deterministic particle emitter simulation for Zulvox (Milestone 5).

pub mod presets;
pub mod system;

pub use presets::{list_presets, parse_hex_rgba_linear, preset_emitter, resolve_emitter};
pub use system::{
    EmitterRuntime, EmitterSummary, Particle, VfxBillboardVertex, VfxSummary, VfxSystem,
};
