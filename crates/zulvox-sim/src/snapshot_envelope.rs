use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use zulvox_contract::{
    AssetKind, Component, InputMapConfig, ProjectUiConfig, SceneDocument, SceneSpace,
    is_builtin_asset,
};

use crate::lifecycle::normalize_asset_path;
use crate::world::{EntityState, SimError, WorldSnapshot};

pub const SNAPSHOT_VERSION_V1: u32 = 1;
pub const SNAPSHOT_VERSION_V2: u32 = 2;

pub fn default_legacy_snapshot_version() -> u32 {
    SNAPSHOT_VERSION_V1
}

/// Serde helpers allowing `Arc<SceneDocument>` to serialize transparently as `SceneDocument`
/// while keeping in-memory `WorldSnapshot` cloning O(1) for rollback sessions.
pub mod arc_scene_serde {
    use super::*;

    pub fn serialize<S: Serializer>(val: &Arc<SceneDocument>, s: S) -> Result<S::Ok, S::Error> {
        val.as_ref().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<SceneDocument>, D::Error> {
        SceneDocument::deserialize(d).map(Arc::new)
    }
}

pub mod opt_arc_scene_serde {
    use super::*;

    pub fn serialize<S: Serializer>(
        val: &Option<Arc<SceneDocument>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        val.as_deref().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Arc<SceneDocument>>, D::Error> {
        Option::<SceneDocument>::deserialize(d).map(|opt| opt.map(Arc::new))
    }
}

/// Authoritative sub-scene document record captured in `WorldSnapshot` v2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubsceneSnapshotRecord {
    pub path: String,
    #[serde(with = "arc_scene_serde")]
    pub scene: Arc<SceneDocument>,
}

/// Session-level manifest defaults captured in `WorldSnapshot` v2 so restore can rebuild
/// effective gravity, input maps, render profile, and UI configuration across scene transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSnapshotConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_gravity: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_input_map: Option<InputMapConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_profile: Option<String>,
    #[serde(default)]
    pub ui_config: ProjectUiConfig,
}

/// Content-addressed reference to a declared scene/subscene asset in `WorldSnapshot` v2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssetRefDigest {
    pub kind: AssetKind,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedSnapshotEnvelope {
    pub active_scene: Arc<SceneDocument>,
    pub subscene_instances: BTreeMap<String, SubsceneSnapshotRecord>,
    pub session_config: SessionSnapshotConfig,
    pub asset_refs: BTreeMap<String, AssetRefDigest>,
    pub content_revision: String,
}

pub fn is_builtin_or_virtual_asset_path(path: &str) -> bool {
    is_builtin_asset(path) || path.starts_with("builtin:") || path.starts_with("__")
}

fn sha256_file_if_present(project_root: Option<&Path>, norm_path: &str) -> Option<String> {
    let root = project_root?;
    if is_builtin_or_virtual_asset_path(norm_path)
        || norm_path.is_empty()
        || norm_path.contains("..")
        || Path::new(norm_path).is_absolute()
    {
        return None;
    }
    let full = root.join(norm_path);
    if !full.is_file() {
        return None;
    }
    let bytes = fs::read(&full).ok()?;
    Some(hex::encode(Sha256::digest(&bytes)))
}

/// Collects deterministic `AssetRefDigest` entries across `active_scene` and `subscene_instances`.
pub fn compute_asset_refs(
    active_scene: &SceneDocument,
    subscene_instances: &BTreeMap<String, SubsceneSnapshotRecord>,
    project_root: Option<&Path>,
) -> BTreeMap<String, AssetRefDigest> {
    let mut out = BTreeMap::new();
    for (key, decl) in &active_scene.assets {
        let norm = normalize_asset_path(&decl.path);
        let sha256 = sha256_file_if_present(project_root, &norm);
        out.insert(
            key.clone(),
            AssetRefDigest {
                kind: decl.kind,
                path: norm,
                sha256,
            },
        );
    }
    for (pfx, rec) in subscene_instances {
        let pfx_tag = format!("{pfx}::");
        for (k, decl) in &rec.scene.assets {
            let ns_key = if k.starts_with(&pfx_tag) {
                k.clone()
            } else {
                format!("{pfx_tag}{k}")
            };
            out.entry(ns_key).or_insert_with(|| {
                let norm = normalize_asset_path(&decl.path);
                let sha256 = sha256_file_if_present(project_root, &norm);
                AssetRefDigest {
                    kind: decl.kind,
                    path: norm,
                    sha256,
                }
            });
        }
    }
    out
}

/// Computes the deterministic SHA-256 `content_revision` over
/// `(active_scene, subscene_instances, session_config, asset_refs)`.
pub fn compute_content_revision(
    active_scene: &SceneDocument,
    subscene_instances: &BTreeMap<String, SubsceneSnapshotRecord>,
    session_config: Option<&SessionSnapshotConfig>,
    asset_refs: &BTreeMap<String, AssetRefDigest>,
) -> String {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct ContentRevisionPayload<'a> {
        active_scene: &'a SceneDocument,
        subscene_instances: &'a BTreeMap<String, SubsceneSnapshotRecord>,
        session_config: Option<&'a SessionSnapshotConfig>,
        asset_refs: &'a BTreeMap<String, AssetRefDigest>,
    }

    let payload = ContentRevisionPayload {
        active_scene,
        subscene_instances,
        session_config,
        asset_refs,
    };
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(b"ZLVX_SNAP_V2_ENV");
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(&bytes);
    hex::encode(h.finalize())
}

/// Validates snapshot version, v2 envelope integrity, cross-space consistency, and disk assets
/// before any mutation of `World` state.
pub fn verify_snapshot_before_restore(
    snap: &WorldSnapshot,
    current_space: SceneSpace,
    project_root: Option<&Path>,
) -> Result<(), SimError> {
    if snap.snapshot_version == 0 || snap.snapshot_version > SNAPSHOT_VERSION_V2 {
        return Err(SimError::IncompatibleSnapshot(format!(
            "unsupported snapshot_version {} (supported: 1..={SNAPSHOT_VERSION_V2})",
            snap.snapshot_version
        )));
    }

    if snap.snapshot_version == SNAPSHOT_VERSION_V1 {
        if snap.physics.space != current_space {
            return Err(SimError::IncompatibleSnapshot(format!(
                "v1 snapshot physics space {:?} does not match current world space {:?}",
                snap.physics.space, current_space
            )));
        }
        return Ok(());
    }

    // Version 2 envelope checks (always enforced, even when `project_root` is None).
    let target_scene = snap.active_scene.as_deref().ok_or_else(|| {
        SimError::IncompatibleSnapshot("v2 snapshot is missing active_scene".to_string())
    })?;

    if snap.physics.space != target_scene.meta.space {
        return Err(SimError::IncompatibleSnapshot(format!(
            "snapshot physics space {:?} does not match active_scene space {:?}",
            snap.physics.space, target_scene.meta.space
        )));
    }

    let claimed_rev = snap.content_revision.as_deref().ok_or_else(|| {
        SimError::SnapshotRejected("v2 snapshot is missing content_revision".to_string())
    })?;

    let expected_rev = compute_content_revision(
        target_scene,
        &snap.subscene_instances,
        snap.session_config.as_ref(),
        &snap.asset_refs,
    );
    if claimed_rev != expected_rev {
        return Err(SimError::SnapshotRejected(format!(
            "content_revision mismatch: expected {expected_rev}, got {claimed_rev}"
        )));
    }

    // Verify subscene records match `loaded_sub_scenes` and target space.
    for (pfx, loaded_path) in &snap.loaded_sub_scenes {
        let Some(rec) = snap.subscene_instances.get(pfx) else {
            return Err(SimError::IncompatibleSnapshot(format!(
                "v2 snapshot is missing subscene_instances record for loaded subscene '{pfx}'"
            )));
        };
        if normalize_asset_path(&rec.path) != normalize_asset_path(loaded_path) {
            return Err(SimError::IncompatibleSnapshot(format!(
                "subscene '{pfx}' path mismatch: '{}' vs '{}'",
                rec.path, loaded_path
            )));
        }
        if rec.scene.meta.space != target_scene.meta.space {
            return Err(SimError::IncompatibleSnapshot(format!(
                "subscene '{pfx}' space {:?} does not match active scene space {:?}",
                rec.scene.meta.space, target_scene.meta.space
            )));
        }
    }

    if let Some(root) = project_root {
        verify_disk_assets_and_scripts(root, target_scene, &snap.entities, &snap.asset_refs)?;
    }

    Ok(())
}

fn verify_disk_assets_and_scripts(
    root: &Path,
    target_scene: &SceneDocument,
    entities: &BTreeMap<String, EntityState>,
    asset_refs: &BTreeMap<String, AssetRefDigest>,
) -> Result<(), SimError> {
    for (key, asset_ref) in asset_refs {
        let norm = normalize_asset_path(&asset_ref.path);
        if is_builtin_or_virtual_asset_path(&norm) {
            continue;
        }
        if norm.is_empty() || norm.contains("..") || Path::new(&norm).is_absolute() {
            return Err(SimError::IncompatibleSnapshot(format!(
                "invalid asset path '{}' for asset '{key}'",
                asset_ref.path
            )));
        }
        let full = root.join(&norm);
        if !full.is_file() {
            return Err(SimError::ContentMissing(format!(
                "missing asset '{key}' at '{}'",
                asset_ref.path
            )));
        }
        if let Some(ref expected_sha) = asset_ref.sha256 {
            let bytes = fs::read(&full).map_err(|e| {
                SimError::ContentMissing(format!(
                    "failed to read asset '{key}' at '{}': {e}",
                    asset_ref.path
                ))
            })?;
            let actual_sha = hex::encode(Sha256::digest(&bytes));
            if &actual_sha != expected_sha {
                return Err(SimError::IncompatibleSnapshot(format!(
                    "asset '{key}' at '{}' content hash mismatch (expected {expected_sha}, got {actual_sha})",
                    asset_ref.path
                )));
            }
        }
    }

    // Verify all script modules referenced by target_scene or alive entities exist on disk.
    let mut script_modules = BTreeMap::new();
    for ent in &target_scene.entities {
        if let Some(Component::Script(sc)) = ent.components.get("script") {
            script_modules.insert(normalize_asset_path(&sc.module), ent.id.clone());
        }
    }
    for (id, ent) in entities {
        if ent.alive
            && let Some(Component::Script(sc)) = ent.components.get("script")
        {
            script_modules.insert(normalize_asset_path(&sc.module), id.clone());
        }
    }
    for (mod_path, eid) in script_modules {
        if mod_path.is_empty() || mod_path.contains("..") || Path::new(&mod_path).is_absolute() {
            return Err(SimError::IncompatibleSnapshot(format!(
                "invalid script module path '{mod_path}' on entity '{eid}'"
            )));
        }
        let full = root.join(&mod_path);
        if !full.is_file() {
            return Err(SimError::ContentMissing(format!(
                "missing script module '{mod_path}' referenced by entity '{eid}'"
            )));
        }
    }

    Ok(())
}
