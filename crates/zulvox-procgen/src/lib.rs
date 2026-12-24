//! Deterministic seeded procedural meshes, textures, and room layouts for Zulvox (Milestone 4).

pub mod fbx;
pub mod mesh;
pub mod obj;
pub mod room;
pub mod texture;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::Rng;
use thiserror::Error;

pub use fbx::{
    FbxImportOptions, FbxImportReport, convert_fbx_bytes_to_glb, convert_fbx_file_to_glb,
};
pub use mesh::{
    GeneratedMesh, MESH_KINDS, MeshGenSpec, generate_mesh, list_mesh_kinds, write_mesh_glb,
};
pub use obj::{ObjImportOptions, ObjImportReport, convert_obj_file_to_glb, convert_obj_str_to_glb};
pub use room::{GeneratedRoom, RoomGenSpec, generate_room};
pub use texture::{
    GeneratedTexture, TEXTURE_KINDS, TextureGenSpec, generate_texture, list_texture_kinds,
    write_texture_png,
};

#[derive(Debug, Error)]
pub enum ProcgenError {
    #[error("unknown mesh kind '{0}'; expected one of: {1}")]
    UnknownMeshKind(String, String),
    #[error("unknown texture kind '{0}'; expected one of: {1}")]
    UnknownTextureKind(String, String),
    #[error("invalid color '{0}' (expected #RGB, #RGBA, #RRGGBB, or #RRGGBBAA)")]
    InvalidColor(String),
    #[error("invalid dimensions {width}x{height}: {reason}")]
    InvalidDimensions {
        width: u32,
        height: u32,
        reason: String,
    },
    #[error("invalid parameter '{field}': {reason}")]
    InvalidParameter { field: &'static str, reason: String },
    #[error("OBJ parse error: {0}")]
    ObjParse(String),
    #[error("FBX parse error: {0}")]
    FbxParse(String),
    #[error("image encoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error at '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

pub(crate) fn rng_f32(rng: &mut ChaCha8Rng) -> f32 {
    ((rng.next_u32() >> 8) as f32) / ((1u32 << 24) as f32)
}

pub(crate) fn rng_range(rng: &mut ChaCha8Rng, min: f32, max: f32) -> f32 {
    min + (max - min) * rng_f32(rng)
}

pub(crate) fn write_bytes(path: &std::path::Path, bytes: &[u8]) -> Result<(), ProcgenError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| ProcgenError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    std::fs::write(path, bytes).map_err(|source| ProcgenError::Io {
        path: path.display().to_string(),
        source,
    })
}
