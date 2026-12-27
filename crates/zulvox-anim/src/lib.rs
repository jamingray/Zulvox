//! Skeletal animation loading, evaluation, and procedural rigged humanoid generation (M5).

pub mod graph;
pub mod ik;
pub mod loader;
pub mod rigged_gen;
pub mod skin;

use thiserror::Error;

pub use graph::{
    AnimGraphState, AnimParamValue, FiredAnimEvent, evaluate_anim_graph_pose, step_anim_graph,
};
pub use ik::{IkTargetOverride, solve_two_bone_ik};
pub use loader::{
    AnimChannel, AnimationClip, ChannelInterpolation, ChannelPath, EmbeddedTexture, JointDef,
    SkinnedAsset, SkinnedAssetLoadReport, SkinnedSubMesh, SkinnedVertex, is_skinned_gltf,
    load_skinned_glb_bytes, load_skinned_glb_bytes_with_report, load_skinned_gltf,
    load_skinned_gltf_with_report,
};
pub use rigged_gen::{
    RiggedCharacterSpec, generate_rigged_character_glb, write_rigged_character_glb,
};
pub use skin::{
    HitReactionState, JointPose, SkinPose, apply_hit_reaction, blend_poses,
    compute_joint_world_matrices, evaluate_animator, evaluate_clip, joint_world_transform,
    resolve_joint_index, rest_pose, skin_mesh_vertices,
};

/// Errors returned while loading skinned glTF/GLB assets or generating rigged characters.
#[derive(Debug, Error)]
pub enum AnimError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("glTF parse error: {0}")]
    Gltf(#[from] gltf::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("glTF asset contains no skin")]
    NoSkin,
    #[error("glTF asset contains no triangle mesh primitives")]
    NoMesh,
    #[error("invalid skinned asset: {0}")]
    InvalidAsset(String),
    #[error("invalid rigged character spec: {0}")]
    InvalidSpec(String),
}
