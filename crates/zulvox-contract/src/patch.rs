use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scene::SceneDocument;

#[derive(Debug, Error)]
pub enum PatchError {
    #[error("invalid RFC 6902 patch document: {0}")]
    InvalidPatch(String),
    #[error("patch operation failed: {0}")]
    ApplyFailed(String),
    #[error("patched scene failed schema validation: {0}")]
    SchemaInvalid(String),
    #[error("serialization failed: {0}")]
    Serde(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchOutcome {
    pub scene: SceneDocument,
    pub inverse_patch: serde_json::Value,
}

/// Applies an RFC 6902 JSON Patch atomically to a `SceneDocument`.
///
/// The patched JSON is deserialized strictly back into `SceneDocument` before returning.
/// If any operation or schema check fails, nothing is modified and an error is returned.
/// On success, returns both the new `SceneDocument` and the exact inverse RFC 6902 patch
/// that restores the original document (`revert`).
pub fn apply_scene_patch(
    original: &SceneDocument,
    patch_ops: &serde_json::Value,
) -> Result<PatchOutcome, PatchError> {
    let original_val = serde_json::to_value(original)?;
    let mut patched_val = original_val.clone();

    let patch: json_patch::Patch = serde_json::from_value(patch_ops.clone())
        .map_err(|e| PatchError::InvalidPatch(e.to_string()))?;

    json_patch::patch(&mut patched_val, &patch)
        .map_err(|e| PatchError::ApplyFailed(e.to_string()))?;

    let new_scene: SceneDocument = serde_json::from_value(patched_val.clone())
        .map_err(|e| PatchError::SchemaInvalid(e.to_string()))?;

    let inverse_patch = compute_inverse_patch(&original_val, &patched_val)?;

    Ok(PatchOutcome {
        scene: new_scene,
        inverse_patch,
    })
}

/// Computes the RFC 6902 patch that transforms `after` back into `before`.
pub fn compute_inverse_patch(
    before: &serde_json::Value,
    after: &serde_json::Value,
) -> Result<serde_json::Value, PatchError> {
    let diff = json_patch::diff(after, before);
    Ok(serde_json::to_value(diff)?)
}
