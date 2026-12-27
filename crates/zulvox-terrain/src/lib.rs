//! Deterministic heightfield terrain sculpting and mesh synthesis for Zulvox (Milestone 5).

mod heightfield;
mod mesh;

use thiserror::Error;

pub use heightfield::{
    HeightfieldGrid, PreparedTerrain, evaluate_terrain, invert_mat4, mul_mat4, prepare_terrain,
    transform_to_mat4,
};
pub use mesh::{TerrainMeshData, build_terrain_mesh, parse_hex_rgba_linear};

#[derive(Debug, Error)]
pub enum TerrainError {
    #[error("invalid terrain dimensions: {width}x{depth} (minimum is 2x2)")]
    InvalidDimensions { width: u32, depth: u32 },
    #[error("invalid terrain size: [{size_x}, {size_z}] (must be finite and > 0)")]
    InvalidSize { size_x: f32, size_z: f32 },
}
