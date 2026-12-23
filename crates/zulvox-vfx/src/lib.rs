//! Deterministic particle emitter and ribbon trail simulation for Zulvox (Milestone 5–6).

pub mod presets;
pub mod system;

pub use presets::{list_presets, parse_hex_rgba_linear, preset_emitter, resolve_emitter};
pub use system::{
    EmitterRuntime, EmitterSummary, Particle, TrailPoint, TrailRuntime, VfxBillboardVertex,
    VfxSummary, VfxSystem,
};
