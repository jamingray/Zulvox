//! Revisioned project workspace store (`.zulvox/`) for Zulvox.
//!
//! Provides content-addressed revision snapshots, atomic RFC 6902 scene edits,
//! append-only JSONL activity journal, one-click `revert` (as a new revision),
//! and persistent cross-session agent `notes`.

pub mod asset_gen;
pub mod client;
pub mod import;
pub mod persistence;
pub mod prefab;
pub mod service;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zulvox_contract::storage::atomic_replace_file;
use zulvox_contract::{
    AnimBlendTree, AnimGraphDocument, AnimParamDef, BehaviorTreeDocument, BtNode, Component,
    DialogueDocument, EntityDoc, FontDocument, ItemDatabaseDocument, MAX_TICK_RATE, MIN_TICK_RATE,
    MaterialDocument, PrefabDocument, ProjectManifest, ProjectTemplate, RuleSeverity,
    SceneDocument, SequenceDocument, SpriteSheetDocument, TransformDoc, UiDocument, UiNode,
    apply_scene_patch, find_rule, generate_template, parse_anim_graph_json,
    parse_behavior_tree_json, parse_dialogue_json, parse_font_json, parse_items_json,
    parse_manifest_json, parse_material_json, parse_prefab_json, parse_scene_json,
    parse_sequence_json, parse_spritesheet_json,
};
use zulvox_critic::{Finding, ValidationReport, validate_scene, validate_scene_ui_with_project};

pub use client::{
    ActivityResponse, HealthResponse, NotesResponse, PresenceHeartbeatResponse,
    PresenceLeaveResponse, PresenceResponse, RevertResponse, SceneResponse, SetStringResponse,
    WorkspaceServiceClient,
};
pub use import::{
    ExternalToolInfo, ImportAssetOptions, ImportAssetResult, ImportBackend, ImportToolsStatus,
    probe_import_tools,
};
pub use prefab::{PrefabInstantiateOutcome, PrefabWriteOutcome};
pub use service::{
    PRESENCE_TTL_S, PresenceEntry, PresenceHeartbeatRequest, PresenceKind, PresenceLeaveRequest,
    SERVICE_DISCOVERY_FILE, ServiceDiscovery, WorkspaceEvent, WorkspaceServiceHandle,
    discovery_path, start_workspace_service,
};

const META_DIR: &str = ".zulvox";
const HEAD_FILE: &str = "head.json";
const JOURNAL_FILE: &str = "journal.jsonl";
const NOTES_FILE: &str = "notes.jsonl";
const REVISIONS_DIR: &str = "revisions";
const WRITER_LOCK_FILE: &str = "writer.lock";
const PENDING_COMMIT_FILE: &str = "commit.pending";
const BLOBS_DIR: &str = "blobs";
const CACHE_DIR: &str = "cache";
const READY_MARKER_FILE: &str = ".ready";

#[derive(Debug, Error)]
pub enum WorkspaceError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("patch error: {0}")]
    Patch(#[from] zulvox_contract::PatchError),
    #[error("project manifest not found at {0}")]
    ManifestMissing(String),
    #[error("scene not found: {0}")]
    SceneMissing(String),
    #[error("entity not found: {0}")]
    EntityMissing(String),
    #[error("entity already exists: {0}")]
    EntityExists(String),
    #[error("revision not found: {0}")]
    RevisionMissing(String),
    #[error("revision cannot be reverted: {0}")]
    CannotRevert(String),
    #[error("workspace conflict (expected {expected:?}, actual {actual:?}): {detail}")]
    Conflict {
        expected: Option<String>,
        actual: Option<String>,
        detail: String,
    },
    #[error("invalid path (must stay inside project): {0}")]
    InvalidPath(String),
    #[error("prefab not found: {0}")]
    PrefabMissing(String),
    #[error("invalid prefab: {0}")]
    InvalidPrefab(String),
    #[error("save slot not found: {0}")]
    SaveMissing(String),
    #[error("invalid save slot name: {0}")]
    InvalidSlot(String),
    #[error("save checksum mismatch for slot '{0}'")]
    ChecksumMismatch(String),
    #[error("invalid locale identifier: {0}")]
    InvalidLocale(String),
    #[error("unknown template: {0}")]
    UnknownTemplate(String),
    #[error("asset generation disabled: {0}")]
    AssetGenDisabled(String),
    #[error("asset generation provider missing: {0}")]
    AssetGenProviderMissing(String),
    #[error("asset generation failed: {0}")]
    AssetGenFailed(String),
    #[error("external import tool unavailable: {0}")]
    ImportToolMissing(String),
    #[error("asset import failed: {0}")]
    ImportFailed(String),
    #[error("scene patch failed validation")]
    ValidationRefused(ValidationReport),
    #[error("refusing to bind non-loopback address {0}; workspace service is loopback-only")]
    NonLoopbackBind(IpAddr),
    #[error("workspace service error: {0}")]
    Service(String),
    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeadState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<String>,
    pub active_scene: String,
    pub next_seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
pub enum FileOpRecord {
    #[serde(rename_all = "camelCase")]
    Create { path: String, after_blob: String },
    #[serde(rename_all = "camelCase")]
    Overwrite {
        path: String,
        before_blob: String,
        after_blob: String,
    },
    #[serde(rename_all = "camelCase")]
    Move {
        from: String,
        to: String,
        before_blob: String,
        after_blob: String,
    },
    #[serde(rename_all = "camelCase")]
    Delete { path: String, before_blob: String },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WriteOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_entity_id: Option<String>,
}

/// Exclusive cross-process advisory lock guard on `.zulvox/writer.lock`.
#[derive(Debug)]
pub struct WriterLockGuard {
    file: File,
}

impl Drop for WriterLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RevisionRecord {
    pub revision_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_revision: Option<String>,
    pub actor: String,
    pub action: String,
    pub summary: String,
    pub timestamp_unix_s: u64,
    pub changed_files: Vec<String>,
    /// Map of relative scene path -> inverse RFC 6902 patch restoring pre-revision contents.
    #[serde(default)]
    pub inverse_patches: BTreeMap<String, serde_json::Value>,
    /// Map of relative text/script file path -> previous file contents (`None` if newly created).
    #[serde(default)]
    pub previous_text_files: BTreeMap<String, Option<String>>,
    /// Complete project snapshot mapping project-relative POSIX path -> SHA-256 blob ID in `.zulvox/blobs/`.
    #[serde(default)]
    pub manifest_files: BTreeMap<String, String>,
    /// Reversible file-level operations (`Create`, `Overwrite`, `Move`, `Delete`) with blob IDs.
    #[serde(default)]
    pub file_ops: Vec<FileOpRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverted_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JournalEntry {
    pub seq: u64,
    pub revision_id: String,
    pub actor: String,
    pub action: String,
    pub summary: String,
    pub changed_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverted_revision: Option<String>,
    pub timestamp_unix_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NoteEntry {
    pub seq: u64,
    pub actor: String,
    pub note: String,
    pub timestamp_unix_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EditOutcome {
    pub revision_id: String,
    pub scene_path: String,
    pub inverse_patch: serde_json::Value,
    pub validation: ValidationReport,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssetRenameReport {
    pub old_path: String,
    pub new_path: String,
    pub updated_scenes: Vec<String>,
    pub updated_prefabs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub updated_documents: Vec<String>,
    pub revision_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptWriteOutcome {
    pub revision_id: String,
    pub path: String,
}

#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    manifest: ProjectManifest,
    head: HeadState,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn normalize_rel_path(rel: &str) -> Result<String, WorkspaceError> {
    if rel.is_empty() || rel.starts_with('/') || rel.starts_with('\\') {
        return Err(WorkspaceError::InvalidPath(rel.to_string()));
    }
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(WorkspaceError::InvalidPath(rel.to_string()));
    }
    let clean = rel.replace('\\', "/");
    if clean.split('/').any(|s| s == "..") {
        return Err(WorkspaceError::InvalidPath(rel.to_string()));
    }
    Ok(clean)
}

fn push_asset_finding(
    findings: &mut Vec<Finding>,
    code: &str,
    message: impl Into<String>,
    path: &str,
) {
    let remediation = find_rule(code)
        .map(|r| r.remediation.to_string())
        .unwrap_or_default();
    findings.push(Finding {
        code: code.to_string(),
        severity: RuleSeverity::Error,
        message: message.into(),
        entity_id: None,
        path: Some(path.to_string()),
        remediation,
    });
}

/// Validates a typed [`SequenceDocument`] asset before authoring save or workspace commit.
pub fn validate_sequence_asset_doc(
    seq: &SequenceDocument,
    path: &str,
) -> Result<(), ValidationReport> {
    let mut findings = Vec::new();
    if seq.id.trim().is_empty() {
        push_asset_finding(
            &mut findings,
            "sequence-invalid",
            "sequence id must not be empty",
            path,
        );
    }
    if !seq.duration_s.is_finite() || seq.duration_s <= 0.0 {
        push_asset_finding(
            &mut findings,
            "sequence-invalid",
            format!(
                "sequence '{}' durationS {} must be finite and > 0",
                seq.id, seq.duration_s
            ),
            path,
        );
    }
    for (ti, track) in seq.tracks.iter().enumerate() {
        if track.target_entity.trim().is_empty() {
            push_asset_finding(
                &mut findings,
                "sequence-invalid",
                format!(
                    "sequence '{}' track[{ti}] targetEntity must not be empty",
                    seq.id
                ),
                path,
            );
        }
        if !matches!(
            track.property.as_str(),
            "position" | "rotation" | "scale" | "visible" | "fov" | "splineProgress"
        ) {
            push_asset_finding(
                &mut findings,
                "sequence-invalid",
                format!(
                    "sequence '{}' track[{ti}] unsupported property '{}'",
                    seq.id, track.property
                ),
                path,
            );
        }
        if track.property == "splineProgress"
            && track
                .spline_entity
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            push_asset_finding(
                &mut findings,
                "sequence-invalid",
                format!(
                    "sequence '{}' track[{ti}] property 'splineProgress' requires non-empty splineEntity",
                    seq.id
                ),
                path,
            );
        }
        let mut prev_t = -1.0_f32;
        for (ki, kf) in track.keyframes.iter().enumerate() {
            if !kf.time_s.is_finite()
                || kf.time_s < 0.0
                || (seq.duration_s.is_finite() && kf.time_s > seq.duration_s + 1e-4)
            {
                push_asset_finding(
                    &mut findings,
                    "sequence-invalid",
                    format!(
                        "sequence '{}' track[{ti}] keyframe[{ki}] timeS {} out of [0, {}]",
                        seq.id, kf.time_s, seq.duration_s
                    ),
                    path,
                );
            }
            if kf.time_s < prev_t - 1e-5 {
                push_asset_finding(
                    &mut findings,
                    "sequence-invalid",
                    format!(
                        "sequence '{}' track[{ti}] keyframe[{ki}] timeS {} decreases from {prev_t}",
                        seq.id, kf.time_s
                    ),
                    path,
                );
            }
            prev_t = kf.time_s;

            match track.property.as_str() {
                "position" | "scale" => {
                    let valid_val = kf.vec3.is_some_and(|v| v.iter().all(|x| x.is_finite()));
                    let extra = kf.quat.is_some() || kf.float.is_some() || kf.bool_value.is_some();
                    if !valid_val || extra {
                        push_asset_finding(
                            &mut findings,
                            "sequence-invalid",
                            format!(
                                "sequence '{}' track[{ti}] keyframe[{ki}] property '{}' requires finite 'vec3' only",
                                seq.id, track.property
                            ),
                            path,
                        );
                    }
                }
                "rotation" => {
                    let valid_val = kf.quat.is_some_and(|q| {
                        q.iter().all(|x| x.is_finite())
                            && (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) > 1e-8
                    });
                    let extra = kf.vec3.is_some() || kf.float.is_some() || kf.bool_value.is_some();
                    if !valid_val || extra {
                        push_asset_finding(
                            &mut findings,
                            "sequence-invalid",
                            format!(
                                "sequence '{}' track[{ti}] keyframe[{ki}] property 'rotation' requires finite non-zero 'quat' only",
                                seq.id
                            ),
                            path,
                        );
                    }
                }
                "fov" | "splineProgress" => {
                    let valid_val = kf.float.is_some_and(|f| f.is_finite());
                    let extra = kf.vec3.is_some() || kf.quat.is_some() || kf.bool_value.is_some();
                    if !valid_val || extra {
                        push_asset_finding(
                            &mut findings,
                            "sequence-invalid",
                            format!(
                                "sequence '{}' track[{ti}] keyframe[{ki}] property '{}' requires finite 'float' only",
                                seq.id, track.property
                            ),
                            path,
                        );
                    }
                }
                "visible" => {
                    let valid_val = kf.bool_value.is_some();
                    let extra = kf.vec3.is_some() || kf.quat.is_some() || kf.float.is_some();
                    if !valid_val || extra {
                        push_asset_finding(
                            &mut findings,
                            "sequence-invalid",
                            format!(
                                "sequence '{}' track[{ti}] keyframe[{ki}] property 'visible' requires 'boolValue' only",
                                seq.id
                            ),
                            path,
                        );
                    }
                }
                _ => {}
            }
        }
    }
    for (ei, ev) in seq.events.iter().enumerate() {
        if ev.name.trim().is_empty()
            || !ev.time_s.is_finite()
            || ev.time_s < 0.0
            || (seq.duration_s.is_finite() && ev.time_s > seq.duration_s + 1e-4)
        {
            push_asset_finding(
                &mut findings,
                "sequence-invalid",
                format!(
                    "sequence '{}' event[{ei}] has invalid name or timeS {}",
                    seq.id, ev.time_s
                ),
                path,
            );
        }
    }
    if findings.is_empty() {
        Ok(())
    } else {
        Err(ValidationReport::from_findings(findings))
    }
}

/// Validates a typed [`BehaviorTreeDocument`] asset before authoring save or workspace commit.
pub fn validate_behavior_tree_asset_doc(
    bt: &BehaviorTreeDocument,
    path: &str,
) -> Result<(), ValidationReport> {
    let mut findings = Vec::new();
    if bt.schema_version != 1 {
        push_asset_finding(
            &mut findings,
            "behavior-invalid",
            format!(
                "behavior tree '{}' schemaVersion {} must equal 1",
                bt.id, bt.schema_version
            ),
            path,
        );
    }
    if bt.id.trim().is_empty() || bt.name.trim().is_empty() {
        push_asset_finding(
            &mut findings,
            "behavior-invalid",
            "behavior tree requires non-empty id and name",
            path,
        );
    }

    fn visit_bt(
        findings: &mut Vec<Finding>,
        bt_id: &str,
        path: &str,
        node: &BtNode,
        seen: &mut BTreeSet<String>,
    ) {
        let nid = node.id();
        if nid.trim().is_empty() {
            push_asset_finding(
                findings,
                "behavior-invalid",
                format!("behavior tree '{bt_id}' contains a node with an empty id"),
                path,
            );
        } else if !seen.insert(nid.to_string()) {
            push_asset_finding(
                findings,
                "behavior-invalid",
                format!("behavior tree '{bt_id}' contains duplicate node id '{nid}'"),
                path,
            );
        }
        match node {
            BtNode::Selector { children, .. } | BtNode::Sequence { children, .. } => {
                if children.is_empty() {
                    push_asset_finding(
                        findings,
                        "behavior-invalid",
                        format!(
                            "behavior tree '{bt_id}' composite node '{nid}' must have >= 1 child"
                        ),
                        path,
                    );
                }
                for ch in children {
                    visit_bt(findings, bt_id, path, ch, seen);
                }
            }
            BtNode::Parallel {
                success_threshold,
                children,
                ..
            } => {
                if children.is_empty()
                    || *success_threshold == 0
                    || *success_threshold as usize > children.len()
                {
                    push_asset_finding(
                        findings,
                        "behavior-invalid",
                        format!(
                            "behavior tree '{bt_id}' parallel node '{nid}' needs children and successThreshold in 1..={}",
                            children.len()
                        ),
                        path,
                    );
                }
                for ch in children {
                    visit_bt(findings, bt_id, path, ch, seen);
                }
            }
            BtNode::Inverter { child, .. } | BtNode::Repeat { child, .. } => {
                visit_bt(findings, bt_id, path, child, seen);
            }
            BtNode::Cooldown {
                duration_s, child, ..
            } => {
                if !duration_s.is_finite() || *duration_s <= 0.0 {
                    push_asset_finding(
                        findings,
                        "behavior-invalid",
                        format!("behavior tree '{bt_id}' cooldown '{nid}' durationS must be > 0"),
                        path,
                    );
                }
                visit_bt(findings, bt_id, path, child, seen);
            }
            BtNode::Wait { duration_s, .. } => {
                if !duration_s.is_finite() || *duration_s <= 0.0 {
                    push_asset_finding(
                        findings,
                        "behavior-invalid",
                        format!("behavior tree '{bt_id}' wait '{nid}' durationS must be > 0"),
                        path,
                    );
                }
            }
            BtNode::MoveTo {
                stop_distance,
                speed,
                ..
            } => {
                if !stop_distance.is_finite() || *stop_distance < 0.0 {
                    push_asset_finding(
                        findings,
                        "behavior-invalid",
                        format!(
                            "behavior tree '{bt_id}' move-to '{nid}' stopDistance must be >= 0"
                        ),
                        path,
                    );
                }
                if let Some(sp) = speed
                    && (!sp.is_finite() || *sp <= 0.0)
                {
                    push_asset_finding(
                        findings,
                        "behavior-invalid",
                        format!("behavior tree '{bt_id}' move-to '{nid}' speed must be > 0"),
                        path,
                    );
                }
            }
            BtNode::CheckBlackboard { .. }
            | BtNode::SetBlackboard { .. }
            | BtNode::EmitEvent { .. }
            | BtNode::ScriptLeaf { .. } => {}
        }
    }

    let mut seen = BTreeSet::new();
    visit_bt(&mut findings, &bt.id, path, &bt.root, &mut seen);
    if findings.is_empty() {
        Ok(())
    } else {
        Err(ValidationReport::from_findings(findings))
    }
}

/// Validates a typed [`DialogueDocument`] asset before authoring save or workspace commit.
pub fn validate_dialogue_asset_doc(
    dlg: &DialogueDocument,
    path: &str,
) -> Result<(), ValidationReport> {
    let mut findings = Vec::new();
    if dlg.schema_version != 1 {
        push_asset_finding(
            &mut findings,
            "dialogue-invalid",
            format!(
                "dialogue '{}' schemaVersion {} must equal 1",
                dlg.id, dlg.schema_version
            ),
            path,
        );
    }
    if dlg.id.trim().is_empty() || dlg.name.trim().is_empty() || dlg.entry_node.trim().is_empty() {
        push_asset_finding(
            &mut findings,
            "dialogue-invalid",
            format!(
                "dialogue '{}' requires non-empty id, name, and entryNode",
                dlg.id
            ),
            path,
        );
    }
    if dlg.nodes.is_empty() {
        push_asset_finding(
            &mut findings,
            "dialogue-invalid",
            format!("dialogue '{}' must define at least one node", dlg.id),
            path,
        );
        return Err(ValidationReport::from_findings(findings));
    }

    let mut node_map = BTreeMap::new();
    for node in &dlg.nodes {
        let nid = node.id.trim();
        if nid.is_empty() {
            push_asset_finding(
                &mut findings,
                "dialogue-invalid",
                format!("dialogue '{}' contains a node with an empty id", dlg.id),
                path,
            );
            continue;
        }
        if node_map.insert(nid.to_string(), node).is_some() {
            push_asset_finding(
                &mut findings,
                "dialogue-invalid",
                format!("dialogue '{}' contains duplicate node id '{nid}'", dlg.id),
                path,
            );
        }
    }

    if !node_map.contains_key(dlg.entry_node.trim()) {
        push_asset_finding(
            &mut findings,
            "dialogue-invalid",
            format!(
                "dialogue '{}' entryNode '{}' does not exist",
                dlg.id, dlg.entry_node
            ),
            path,
        );
    }

    for node in &dlg.nodes {
        let nid = node.id.as_str();
        if node.speaker_key.trim().is_empty() || node.line_key.trim().is_empty() {
            push_asset_finding(
                &mut findings,
                "dialogue-invalid",
                format!(
                    "dialogue '{}' node '{nid}' requires non-empty speakerKey and lineKey",
                    dlg.id
                ),
                path,
            );
        }
        if let Some(ref next) = node.next
            && !node_map.contains_key(next.as_str())
        {
            push_asset_finding(
                &mut findings,
                "dialogue-invalid",
                format!(
                    "dialogue '{}' node '{nid}' next '{next}' does not exist",
                    dlg.id
                ),
                path,
            );
        }
        if !node.end && node.next.is_none() && node.choices.is_empty() {
            push_asset_finding(
                &mut findings,
                "dialogue-invalid",
                format!(
                    "dialogue '{}' node '{nid}' is a dead end (set end=true, next, or choices)",
                    dlg.id
                ),
                path,
            );
        }
        let mut seen_choices = BTreeSet::new();
        for ch in &node.choices {
            if ch.id.trim().is_empty() || !seen_choices.insert(ch.id.as_str()) {
                push_asset_finding(
                    &mut findings,
                    "dialogue-invalid",
                    format!(
                        "dialogue '{}' node '{nid}' has empty or duplicate choice id '{}'",
                        dlg.id, ch.id
                    ),
                    path,
                );
            }
            if ch.text_key.trim().is_empty() {
                push_asset_finding(
                    &mut findings,
                    "dialogue-invalid",
                    format!(
                        "dialogue '{}' node '{nid}' choice '{}' requires non-empty textKey",
                        dlg.id, ch.id
                    ),
                    path,
                );
            }
            if let Some(ref next) = ch.next
                && !node_map.contains_key(next.as_str())
            {
                push_asset_finding(
                    &mut findings,
                    "dialogue-invalid",
                    format!(
                        "dialogue '{}' node '{nid}' choice '{}' next '{next}' does not exist",
                        dlg.id, ch.id
                    ),
                    path,
                );
            }
        }
    }

    if node_map.contains_key(dlg.entry_node.trim()) {
        let mut reachable = BTreeSet::new();
        let mut queue = vec![dlg.entry_node.trim().to_string()];
        while let Some(cur) = queue.pop() {
            if !reachable.insert(cur.clone()) {
                continue;
            }
            if let Some(n) = node_map.get(&cur) {
                if let Some(ref next) = n.next
                    && node_map.contains_key(next.as_str())
                {
                    queue.push(next.clone());
                }
                for ch in &n.choices {
                    if let Some(ref next) = ch.next
                        && node_map.contains_key(next.as_str())
                    {
                        queue.push(next.clone());
                    }
                }
            }
        }
        for nid in node_map.keys() {
            if !reachable.contains(nid) {
                push_asset_finding(
                    &mut findings,
                    "dialogue-invalid",
                    format!(
                        "dialogue '{}' node '{nid}' is unreachable from entryNode '{}'",
                        dlg.id, dlg.entry_node
                    ),
                    path,
                );
            }
        }
    }

    if findings.is_empty() {
        Ok(())
    } else {
        Err(ValidationReport::from_findings(findings))
    }
}

/// Validates a typed [`AnimGraphDocument`] asset before authoring save or workspace commit.
pub fn validate_anim_graph_asset_doc(
    graph: &AnimGraphDocument,
    path: &str,
) -> Result<(), ValidationReport> {
    let mut findings = Vec::new();
    if graph.id.trim().is_empty() {
        push_asset_finding(
            &mut findings,
            "anim-graph-invalid",
            "anim graph id must not be empty",
            path,
        );
    }
    if graph.states.is_empty() || !graph.states.contains_key(&graph.default_state) {
        push_asset_finding(
            &mut findings,
            "anim-graph-invalid",
            format!(
                "anim graph '{}' defaultState '{}' does not exist in states",
                graph.id, graph.default_state
            ),
            path,
        );
    }
    for (sname, st) in &graph.states {
        if sname.trim().is_empty() {
            push_asset_finding(
                &mut findings,
                "anim-graph-invalid",
                format!("anim graph '{}' contains a state with empty name", graph.id),
                path,
            );
        }
        match (&st.clip, &st.blend_tree) {
            (Some(_), Some(_)) | (None, None) => push_asset_finding(
                &mut findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' state '{sname}' must specify exactly one of clip or blendTree",
                    graph.id
                ),
                path,
            ),
            (Some(clip), None) if clip.trim().is_empty() => push_asset_finding(
                &mut findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' state '{sname}' clip name must not be empty",
                    graph.id
                ),
                path,
            ),
            (None, Some(AnimBlendTree::OneD { param, children })) => {
                if children.is_empty()
                    || !matches!(
                        graph.parameters.get(param),
                        Some(AnimParamDef::Float { .. })
                    )
                {
                    push_asset_finding(
                        &mut findings,
                        "anim-graph-invalid",
                        format!(
                            "anim graph '{}' 1D blendTree in '{sname}' requires non-empty children and float param '{param}'",
                            graph.id
                        ),
                        path,
                    );
                }
            }
            (
                None,
                Some(AnimBlendTree::TwoD {
                    param_x,
                    param_y,
                    children,
                }),
            ) => {
                let px_ok = matches!(
                    graph.parameters.get(param_x),
                    Some(AnimParamDef::Float { .. })
                );
                let py_ok = matches!(
                    graph.parameters.get(param_y),
                    Some(AnimParamDef::Float { .. })
                );
                if children.is_empty() || !px_ok || !py_ok {
                    push_asset_finding(
                        &mut findings,
                        "anim-graph-invalid",
                        format!(
                            "anim graph '{}' 2D blendTree in '{sname}' requires non-empty children and float params '{param_x}', '{param_y}'",
                            graph.id
                        ),
                        path,
                    );
                }
            }
            _ => {}
        }
        for ev in &st.events {
            if !ev.time_norm.is_finite() || !(0.0..=1.0).contains(&ev.time_norm) {
                push_asset_finding(
                    &mut findings,
                    "anim-graph-invalid",
                    format!(
                        "anim graph '{}' event '{}' in '{sname}' timeNorm {} must be in [0, 1]",
                        graph.id, ev.name, ev.time_norm
                    ),
                    path,
                );
            }
        }
    }
    for (ti, tr) in graph.transitions.iter().enumerate() {
        let from_ok = tr.from == "*" || graph.states.contains_key(&tr.from);
        let to_ok = graph.states.contains_key(&tr.to);
        if !from_ok || !to_ok {
            push_asset_finding(
                &mut findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' transition[{ti}] references unknown state from='{}' to='{}'",
                    graph.id, tr.from, tr.to
                ),
                path,
            );
        }
        if !tr.crossfade_s.is_finite() || tr.crossfade_s < 0.0 {
            push_asset_finding(
                &mut findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' transition[{ti}] crossfadeS {} must be finite and >= 0",
                    graph.id, tr.crossfade_s
                ),
                path,
            );
        }
        if let Some(et) = tr.exit_time
            && (!et.is_finite() || et <= 0.0 || et > 1.0)
        {
            push_asset_finding(
                &mut findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' transition[{ti}] exitTime {et} must be in (0, 1]",
                    graph.id
                ),
                path,
            );
        }
        for cond in &tr.conditions {
            match graph.parameters.get(&cond.param) {
                Some(AnimParamDef::Float { .. })
                    if cond.float_value.is_some_and(f32::is_finite) => {}
                Some(AnimParamDef::Bool { .. }) if cond.bool_value.is_some() => {}
                _ => push_asset_finding(
                    &mut findings,
                    "anim-graph-invalid",
                    format!(
                        "anim graph '{}' transition[{ti}] condition on '{}' has unknown param or mismatched value",
                        graph.id, cond.param
                    ),
                    path,
                ),
            }
        }
    }
    if findings.is_empty() {
        Ok(())
    } else {
        Err(ValidationReport::from_findings(findings))
    }
}

fn validate_typed_json_asset(clean_path: &str, json_text: &str) -> Result<(), WorkspaceError> {
    let lower = clean_path.to_ascii_lowercase();
    if lower.ends_with(".seq.json") {
        let doc = parse_sequence_json(json_text)?;
        validate_sequence_asset_doc(&doc, clean_path).map_err(WorkspaceError::ValidationRefused)?;
    } else if lower.ends_with(".bt.json") {
        let doc = parse_behavior_tree_json(json_text)?;
        validate_behavior_tree_asset_doc(&doc, clean_path)
            .map_err(WorkspaceError::ValidationRefused)?;
    } else if lower.ends_with(".dialogue.json") {
        let doc = parse_dialogue_json(json_text)?;
        validate_dialogue_asset_doc(&doc, clean_path).map_err(WorkspaceError::ValidationRefused)?;
    } else if lower.ends_with(".anim.json") {
        let doc = parse_anim_graph_json(json_text)?;
        validate_anim_graph_asset_doc(&doc, clean_path)
            .map_err(WorkspaceError::ValidationRefused)?;
    }
    Ok(())
}

fn write_atomic(target: &Path, contents: &[u8]) -> Result<(), WorkspaceError> {
    atomic_replace_file(target, contents)?;
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn normalize_blob_id(blob_ref: &str) -> Result<&str, WorkspaceError> {
    let trimmed = blob_ref
        .trim()
        .strip_prefix(".zulvox/blobs/")
        .unwrap_or(blob_ref.trim());
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(WorkspaceError::InvalidPath(format!(
            "invalid blob id '{blob_ref}'"
        )));
    }
    Ok(trimmed)
}

fn blob_path(root: &Path, blob_id: &str) -> Result<PathBuf, WorkspaceError> {
    let clean = normalize_blob_id(blob_id)?;
    Ok(root.join(META_DIR).join(BLOBS_DIR).join(clean))
}

fn store_blob(root: &Path, bytes: &[u8]) -> Result<String, WorkspaceError> {
    let hash = sha256_hex(bytes);
    let path = blob_path(root, &hash)?;
    if !path.is_file() {
        atomic_replace_file(&path, bytes)?;
    }
    Ok(hash)
}

fn read_verified_blob(root: &Path, blob_ref: &str) -> Result<Vec<u8>, WorkspaceError> {
    let clean = normalize_blob_id(blob_ref)?;
    let path = blob_path(root, clean)?;
    let bytes = fs::read(&path)?;
    let actual = sha256_hex(&bytes);
    if actual != clean {
        return Err(WorkspaceError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("blob '{clean}' corrupted on disk (actual sha256 '{actual}')"),
        )));
    }
    Ok(bytes)
}

fn verify_blob_exists(root: &Path, blob_ref: &str) -> bool {
    read_verified_blob(root, blob_ref).is_ok()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PendingFileWrite {
    path: String,
    blob_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PendingCommit {
    revision: RevisionRecord,
    previous_head: HeadState,
    head: HeadState,
    journal_entry: JournalEntry,
    writes: Vec<PendingFileWrite>,
    deletes: Vec<String>,
    rollback_files: BTreeMap<String, Option<String>>,
}

pub(crate) struct StagedWrite {
    pub path: String,
    pub new_bytes: Vec<u8>,
    pub pre_write_disk_bytes: Option<Option<Vec<u8>>>,
}

pub(crate) struct StagedTransaction {
    pub actor: String,
    pub action: String,
    pub summary: String,
    pub writes: Vec<StagedWrite>,
    pub moves: Vec<(String, String, Vec<u8>)>,
    pub deletes: Vec<String>,
    pub inverse_patches: BTreeMap<String, serde_json::Value>,
    pub previous_text_files: BTreeMap<String, Option<String>>,
    pub reverted_revision: Option<String>,
    pub next_active_scene: Option<String>,
    pub next_manifest: Option<ProjectManifest>,
}

fn compute_rev_id(parent: Option<&str>, summary: &str, payload: &str) -> String {
    let mut h = Sha256::new();
    h.update(parent.unwrap_or("root").as_bytes());
    h.update(b":");
    h.update(summary.as_bytes());
    h.update(b":");
    h.update(payload.as_bytes());
    h.update(unix_now().to_le_bytes());
    h.update(uuid::Uuid::new_v4().as_bytes());
    let hex_str = hex::encode(h.finalize());
    format!("rev_{}", &hex_str[..12])
}

impl Workspace {
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn manifest(&self) -> &ProjectManifest {
        &self.manifest
    }

    pub fn active_scene_path(&self) -> &str {
        &self.head.active_scene
    }

    pub fn head_revision(&self) -> Option<&str> {
        self.head.revision_id.as_deref()
    }

    fn meta_dir(&self) -> PathBuf {
        self.root.join(META_DIR)
    }

    pub fn create(
        dir: impl AsRef<Path>,
        template_name: &str,
        name: Option<&str>,
    ) -> Result<Self, WorkspaceError> {
        let tpl = ProjectTemplate::parse(template_name)
            .ok_or_else(|| WorkspaceError::UnknownTemplate(template_name.to_string()))?;
        let dir = dir.as_ref().to_path_buf();
        let display_name = name
            .map(ToOwned::to_owned)
            .or_else(|| {
                dir.file_name()
                    .and_then(|s| s.to_str())
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| "Zulvox Game".to_string());

        let generated = generate_template(tpl, &display_name);
        let scene_json = generated.scene.to_canonical_json()?;
        let manifest_json = serde_json::to_string_pretty(&generated.manifest)?;

        let mut ws = Self {
            root: dir,
            manifest: generated.manifest.clone(),
            head: HeadState {
                revision_id: None,
                active_scene: generated.scene_path.clone(),
                next_seq: 1,
            },
        };
        ws.ensure_meta_dirs()?;
        let _lock = ws.acquire_writer_lock()?;
        ws.commit_staged_transaction_locked(StagedTransaction {
            actor: "system".to_string(),
            action: "project.create".to_string(),
            summary: format!("Created project from template '{template_name}'"),
            writes: vec![
                StagedWrite {
                    path: "zulvox.project.json".to_string(),
                    new_bytes: format!("{manifest_json}\n").into_bytes(),
                    pre_write_disk_bytes: None,
                },
                StagedWrite {
                    path: generated.scene_path.clone(),
                    new_bytes: format!("{scene_json}\n").into_bytes(),
                    pre_write_disk_bytes: None,
                },
            ],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: BTreeMap::new(),
            reverted_revision: None,
            next_active_scene: Some(generated.scene_path),
            next_manifest: Some(generated.manifest),
        })?;
        Ok(ws)
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self, WorkspaceError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest_path = dir.join("zulvox.project.json");
        let pending_path = dir.join(META_DIR).join(PENDING_COMMIT_FILE);
        if !manifest_path.is_file() && !pending_path.is_file() {
            return Err(WorkspaceError::ManifestMissing(
                manifest_path.display().to_string(),
            ));
        }
        ensure_meta_dirs_at(&dir)?;
        let _lock = acquire_writer_lock_at(&dir)?;
        recover_pending_commit_locked(&dir)?;

        if !manifest_path.is_file() {
            return Err(WorkspaceError::ManifestMissing(
                manifest_path.display().to_string(),
            ));
        }
        let raw = fs::read_to_string(&manifest_path)?;
        let manifest = parse_manifest_json(&raw)?;
        let head = read_head_at(&dir, &manifest)?;
        Ok(Self {
            root: dir,
            manifest,
            head,
        })
    }

    /// Acquires the cross-process advisory writer lock on `.zulvox/writer.lock`.
    pub fn acquire_writer_lock(&self) -> Result<WriterLockGuard, WorkspaceError> {
        self.ensure_meta_dirs()?;
        acquire_writer_lock_at(&self.root)
    }

    /// Re-reads `zulvox.project.json` and `.zulvox/head.json` from disk into memory.
    pub fn refresh_from_disk(&mut self) -> Result<(), WorkspaceError> {
        let manifest_path = self.root.join("zulvox.project.json");
        if !manifest_path.is_file() {
            return Err(WorkspaceError::ManifestMissing(
                manifest_path.display().to_string(),
            ));
        }
        let raw = fs::read_to_string(&manifest_path)?;
        let manifest = parse_manifest_json(&raw)?;
        let head = read_head_at(&self.root, &manifest)?;
        self.manifest = manifest;
        self.head = head;
        Ok(())
    }

    pub(crate) fn begin_locked_transaction(
        &mut self,
        expected_revision: Option<&str>,
    ) -> Result<WriterLockGuard, WorkspaceError> {
        self.ensure_meta_dirs()?;
        let guard = acquire_writer_lock_at(&self.root)?;
        recover_pending_commit_locked(&self.root)?;
        self.refresh_from_disk()?;
        if let Some(exp) = expected_revision
            && self.head.revision_id.as_deref() != Some(exp)
        {
            return Err(WorkspaceError::Conflict {
                expected: Some(exp.to_string()),
                actual: self.head.revision_id.clone(),
                detail: format!(
                    "expected revision '{exp}', but current head is {:?}",
                    self.head.revision_id
                ),
            });
        }
        Ok(guard)
    }

    /// Validates manifest invariants (`tick_rate` clamped `[1, 240]`, non-empty `startup_scene`,
    /// non-empty `name`, finite `physics.gravity`, non-zero window dimensions, non-empty
    /// `render.profile`), writes `zulvox.project.json` atomically, records a revertible
    /// `"manifest.write"` revision with the previous file snapshot, and updates `self.manifest`.
    pub fn update_manifest(
        &mut self,
        actor: &str,
        manifest: ProjectManifest,
        summary: Option<&str>,
    ) -> Result<String, WorkspaceError> {
        self.update_manifest_with_expected(actor, manifest, summary, None)
    }

    pub fn update_manifest_with_expected(
        &mut self,
        actor: &str,
        mut manifest: ProjectManifest,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<String, WorkspaceError> {
        if manifest.name.trim().is_empty() {
            return Err(WorkspaceError::InvalidPath(
                "manifest name must not be empty".to_string(),
            ));
        }
        if manifest.startup_scene.trim().is_empty() {
            return Err(WorkspaceError::InvalidPath(
                "manifest startupScene must not be empty".to_string(),
            ));
        }
        let clean_startup = normalize_rel_path(manifest.startup_scene.trim())?;
        if clean_startup == META_DIR || clean_startup.starts_with(&format!("{META_DIR}/")) {
            return Err(WorkspaceError::InvalidPath(manifest.startup_scene));
        }
        manifest.startup_scene = clean_startup;

        if !manifest.physics.gravity.iter().all(|v| v.is_finite()) {
            return Err(WorkspaceError::InvalidPath(
                "manifest physics.gravity must contain finite values".to_string(),
            ));
        }
        manifest.physics.tick_rate = manifest
            .physics
            .tick_rate
            .clamp(MIN_TICK_RATE, MAX_TICK_RATE);

        if manifest.window.width == 0 || manifest.window.height == 0 {
            return Err(WorkspaceError::InvalidPath(
                "manifest window width and height must be greater than zero".to_string(),
            ));
        }
        if manifest.render.profile.trim().is_empty() {
            return Err(WorkspaceError::InvalidPath(
                "manifest render.profile must not be empty".to_string(),
            ));
        }

        let _lock = self.begin_locked_transaction(expected_revision)?;
        let manifest_path = self.root.join("zulvox.project.json");
        let prev = if manifest_path.is_file() {
            Some(fs::read_to_string(&manifest_path)?)
        } else {
            None
        };
        let manifest_json = serde_json::to_string_pretty(&manifest)?;

        let mut prev_files = BTreeMap::new();
        prev_files.insert("zulvox.project.json".to_string(), prev);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| "Updated project manifest".to_string());
        self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "manifest.write".to_string(),
            summary: msg,
            writes: vec![StagedWrite {
                path: "zulvox.project.json".to_string(),
                new_bytes: format!("{manifest_json}\n").into_bytes(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_files,
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: Some(manifest),
        })
    }

    fn ensure_meta_dirs(&self) -> Result<(), WorkspaceError> {
        ensure_meta_dirs_at(&self.root)
    }

    fn save_head(&self) -> Result<(), WorkspaceError> {
        let bytes = serde_json::to_vec_pretty(&self.head)?;
        write_atomic(&self.meta_dir().join(HEAD_FILE), &bytes)
    }

    /// Lists all `*.scene.json` files inside the project (POSIX relative paths, sorted).
    pub fn list_scenes(&self) -> Result<Vec<String>, WorkspaceError> {
        let mut out = Vec::new();
        self.walk_scenes(&self.root, &mut out)?;
        out.sort();
        Ok(out)
    }

    fn walk_scenes(&self, dir: &Path, out: &mut Vec<String>) -> Result<(), WorkspaceError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            if name == META_DIR || name == ".git" || name == "target" {
                continue;
            }
            if path.is_dir() {
                self.walk_scenes(&path, out)?;
            } else if let Some(fname) = name.to_str()
                && fname.ends_with(".scene.json")
                && let Ok(rel) = path.strip_prefix(&self.root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }

    /// Lists all `.shader.wgsl` and `.wgsl` shader files inside the project (POSIX relative paths, sorted).
    pub fn list_shaders(&self) -> Result<Vec<String>, WorkspaceError> {
        let mut out = Vec::new();
        self.walk_shaders(&self.root, &mut out)?;
        out.sort();
        Ok(out)
    }

    fn walk_shaders(&self, dir: &Path, out: &mut Vec<String>) -> Result<(), WorkspaceError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            if name == META_DIR || name == ".git" || name == "target" || name == "node_modules" {
                continue;
            }
            if path.is_dir() {
                self.walk_shaders(&path, out)?;
            } else if let Some(fname) = name.to_str()
                && (fname.ends_with(".shader.wgsl") || fname.ends_with(".wgsl"))
                && let Ok(rel) = path.strip_prefix(&self.root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }

    /// Reads any UTF-8 text file inside the project root, refusing `.zulvox/` and path traversal.
    pub fn read_text_file(&self, rel_path: &str) -> Result<String, WorkspaceError> {
        let clean = normalize_rel_path(rel_path)?;
        if clean == META_DIR || clean.starts_with(&format!("{META_DIR}/")) {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let full = self.root.join(&clean);
        if !full.is_file() {
            return Err(WorkspaceError::InvalidPath(format!(
                "file not found: {clean}"
            )));
        }
        Ok(fs::read_to_string(&full)?)
    }

    /// Writes a WGSL shader source file atomically inside the project root as a revertible
    /// `"shader.write"` revision (refuses `.zulvox/` and traversal).
    pub fn write_shader(
        &mut self,
        actor: &str,
        rel_path: &str,
        content: &str,
        summary: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        self.write_shader_with_expected(actor, rel_path, content, summary, None)
    }

    pub fn write_shader_with_expected(
        &mut self,
        actor: &str,
        rel_path: &str,
        content: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        let clean = normalize_rel_path(rel_path)?;
        if clean == META_DIR || clean.starts_with(&format!("{META_DIR}/")) {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let full = self.root.join(&clean);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };

        let mut prev_files = BTreeMap::new();
        prev_files.insert(clean.clone(), prev);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Wrote shader '{clean}'"));
        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "shader.write".to_string(),
            summary: msg,
            writes: vec![StagedWrite {
                path: clean.clone(),
                new_bytes: content.as_bytes().to_vec(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_files,
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;
        Ok(ScriptWriteOutcome {
            revision_id,
            path: clean,
        })
    }

    /// Validates, atomically writes, and commits a JSON asset under `assets/` as a revertible revision (`v3.4.0`).
    pub fn write_json_asset(
        &mut self,
        rel_path: &str,
        json_text: &str,
        actor: &str,
        summary: &str,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        self.write_json_asset_with_expected(rel_path, json_text, actor, summary, None)
    }

    pub fn write_json_asset_with_expected(
        &mut self,
        rel_path: &str,
        json_text: &str,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        let clean = normalize_rel_path(rel_path)?;
        if !clean.starts_with("assets/") || !clean.ends_with(".json") {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let _: serde_json::Value = serde_json::from_str(json_text)?;
        validate_typed_json_asset(&clean, json_text)?;
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let full = self.root.join(&clean);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };

        let mut prev_files = BTreeMap::new();
        prev_files.insert(clean.clone(), prev);
        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "asset.json.write".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: clean.clone(),
                new_bytes: json_text.as_bytes().to_vec(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_files,
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;
        Ok(ScriptWriteOutcome {
            revision_id,
            path: clean,
        })
    }

    /// Lists all `.ts` and `.js` script files inside the project (POSIX relative paths, sorted).
    pub fn list_scripts(&self) -> Result<Vec<String>, WorkspaceError> {
        let mut out = Vec::new();
        self.walk_scripts(&self.root, &mut out)?;
        out.sort();
        Ok(out)
    }

    fn walk_scripts(&self, dir: &Path, out: &mut Vec<String>) -> Result<(), WorkspaceError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            if name == META_DIR || name == ".git" || name == "target" || name == "node_modules" {
                continue;
            }
            if path.is_dir() {
                self.walk_scripts(&path, out)?;
            } else if let Some(fname) = name.to_str()
                && ((fname.ends_with(".ts") && !fname.ends_with(".d.ts")) || fname.ends_with(".js"))
                && let Ok(rel) = path.strip_prefix(&self.root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }

    /// Lists all `.png`, `.glb`, `.wav`, and other asset files under `assets/` (POSIX relative paths, sorted).
    pub fn list_assets(&self) -> Result<Vec<String>, WorkspaceError> {
        let assets_dir = self.root.join("assets");
        if !assets_dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        self.walk_assets(&assets_dir, &mut out)?;
        out.sort();
        Ok(out)
    }

    fn walk_assets(&self, dir: &Path, out: &mut Vec<String>) -> Result<(), WorkspaceError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                self.walk_assets(&path, out)?;
            } else if path.is_file()
                && let Ok(rel) = path.strip_prefix(&self.root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }

    /// Writes binary asset bytes atomically inside the project root, snapshots it in a revision,
    /// and logs a journal entry.
    pub fn write_binary_asset(
        &mut self,
        rel_path: &str,
        bytes: &[u8],
        actor: &str,
        summary: &str,
    ) -> Result<String, WorkspaceError> {
        self.write_binary_asset_with_expected(rel_path, bytes, actor, summary, None)
    }

    pub fn write_binary_asset_with_expected(
        &mut self,
        rel_path: &str,
        bytes: &[u8],
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<String, WorkspaceError> {
        let clean = normalize_rel_path(rel_path)?;
        if clean == META_DIR || clean.starts_with(&format!("{META_DIR}/")) {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let _lock = self.begin_locked_transaction(expected_revision)?;
        self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "asset.write".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: clean,
                new_bytes: bytes.to_vec(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: BTreeMap::new(),
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })
    }

    pub fn read_ui(&self, scene_rel: Option<&str>) -> Result<Option<UiDocument>, WorkspaceError> {
        Ok(self.read_scene(scene_rel)?.ui)
    }

    /// Replaces or sets `scene.ui`, validates both scene and UI across default viewports,
    /// and commits the change as a revertible revision.
    pub fn write_ui(
        &mut self,
        scene_rel: Option<&str>,
        doc: UiDocument,
        actor: &str,
        summary: &str,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.write_ui_with_expected(scene_rel, doc, actor, summary, None)
    }

    pub fn write_ui_with_expected(
        &mut self,
        scene_rel: Option<&str>,
        doc: UiDocument,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let original = self.read_scene(Some(&rel))?;
        let op = if original.ui.is_some() {
            "replace"
        } else {
            "add"
        };
        let ops = serde_json::json!([
            { "op": op, "path": "/ui", "value": doc }
        ]);
        let outcome = apply_scene_patch(&original, &ops)?;
        let scene_report = validate_scene(&outcome.scene, Some(&self.root), Some(&self.manifest));
        let ui_report = validate_scene_ui_with_project(
            &outcome.scene,
            Some(&self.manifest),
            Some(&self.root),
            &BTreeMap::new(),
            None,
        );
        let mut findings = scene_report.findings;
        findings.extend(ui_report.findings);
        let report = ValidationReport::from_findings(findings);
        if !report.ok {
            return Err(WorkspaceError::ValidationRefused(report));
        }

        let canonical = outcome.scene.to_canonical_json()?;
        let mut inv = BTreeMap::new();
        inv.insert(rel.clone(), outcome.inverse_patch.clone());

        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "ui.write".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: rel.clone(),
                new_bytes: format!("{canonical}\n").into_bytes(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: inv,
            previous_text_files: BTreeMap::new(),
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;

        Ok(EditOutcome {
            revision_id,
            scene_path: rel,
            inverse_patch: outcome.inverse_patch,
            validation: report,
        })
    }

    pub fn read_script(&self, rel_path: &str) -> Result<String, WorkspaceError> {
        let clean = normalize_rel_path(rel_path)?;
        let full = self.root.join(&clean);
        if !full.is_file() {
            return Err(WorkspaceError::InvalidPath(format!(
                "script not found: {clean}"
            )));
        }
        Ok(fs::read_to_string(&full)?)
    }

    pub fn write_script(
        &mut self,
        actor: &str,
        rel_path: &str,
        content: &str,
        summary: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        self.write_script_with_expected(actor, rel_path, content, summary, None)
    }

    pub fn write_script_with_expected(
        &mut self,
        actor: &str,
        rel_path: &str,
        content: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        let clean = normalize_rel_path(rel_path)?;
        if clean == META_DIR || clean.starts_with(&format!("{META_DIR}/")) {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let full = self.root.join(&clean);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };

        let mut prev_files = BTreeMap::new();
        prev_files.insert(clean.clone(), prev);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Wrote script '{clean}'"));
        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "script.write".to_string(),
            summary: msg,
            writes: vec![StagedWrite {
                path: clean.clone(),
                new_bytes: content.as_bytes().to_vec(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_files,
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;
        Ok(ScriptWriteOutcome {
            revision_id,
            path: clean,
        })
    }

    pub fn set_active_scene(&mut self, scene_rel: &str) -> Result<SceneDocument, WorkspaceError> {
        let clean = normalize_rel_path(scene_rel)?;
        let _lock = self.begin_locked_transaction(None)?;
        let doc = self.read_scene(Some(&clean))?;
        self.head.active_scene = clean;
        self.save_head()?;
        Ok(doc)
    }

    pub fn read_scene(&self, scene_rel: Option<&str>) -> Result<SceneDocument, WorkspaceError> {
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let full = self.root.join(&rel);
        if !full.is_file() {
            return Err(WorkspaceError::SceneMissing(rel));
        }
        let raw = fs::read_to_string(&full)?;
        Ok(parse_scene_json(&raw)?)
    }

    /// Materializes an immutable snapshot root for `revision_id` (defaulting to the latest committed
    /// head revision on disk) under `.zulvox/cache/revisions/<revision_id>/` with a `.ready` marker.
    pub fn materialize_revision_root(
        &self,
        revision_id: Option<&str>,
    ) -> Result<PathBuf, WorkspaceError> {
        let rev_id = match revision_id {
            Some(id) => id.to_string(),
            None => {
                let head = read_head_at(&self.root, &self.manifest)?;
                head.revision_id
                    .or_else(|| self.head.revision_id.clone())
                    .ok_or_else(|| WorkspaceError::RevisionMissing("head".to_string()))?
            }
        };
        let rec = self.read_revision(&rev_id)?;
        let revisions_cache = self.meta_dir().join(CACHE_DIR).join(REVISIONS_DIR);
        fs::create_dir_all(&revisions_cache)?;
        let target_dir = revisions_cache.join(&rev_id);
        let ready_path = target_dir.join(READY_MARKER_FILE);

        if ready_path.is_file()
            && fs::read_to_string(&ready_path)
                .ok()
                .as_deref()
                .map(str::trim)
                == Some(rev_id.as_str())
        {
            return Ok(target_dir);
        }

        let staging_dir = revisions_cache.join(format!(
            ".staging_{rev_id}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&staging_dir)?;

        let build_res = (|| -> Result<(), WorkspaceError> {
            if !rec.manifest_files.is_empty() {
                for (rel, blob_ref) in &rec.manifest_files {
                    let clean = normalize_rel_path(rel)?;
                    let bytes = read_verified_blob(&self.root, blob_ref)?;
                    atomic_replace_file(&staging_dir.join(&clean), &bytes)?;
                }
            } else {
                let legacy_files = self
                    .meta_dir()
                    .join(REVISIONS_DIR)
                    .join(&rev_id)
                    .join("files");
                if legacy_files.is_dir() {
                    copy_dir_recursive(&legacy_files, &staging_dir)?;
                }
            }
            atomic_replace_file(&staging_dir.join(READY_MARKER_FILE), rev_id.as_bytes())?;
            Ok(())
        })();

        if let Err(err) = build_res {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(err);
        }

        if target_dir.exists() {
            if ready_path.is_file() {
                let _ = fs::remove_dir_all(&staging_dir);
                return Ok(target_dir);
            }
            let _ = fs::remove_dir_all(&target_dir);
        }

        if let Err(err) = fs::rename(&staging_dir, &target_dir) {
            if ready_path.is_file() {
                let _ = fs::remove_dir_all(&staging_dir);
                return Ok(target_dir);
            }
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(err.into());
        }

        Ok(target_dir)
    }

    /// Reads an immutable copy of the active scene from the materialized revision root
    /// if present (otherwise from legacy revision snapshot or disk).
    pub fn snapshot_scene_path(&self, scene_rel: Option<&str>) -> Result<PathBuf, WorkspaceError> {
        let disk_head =
            read_head_at(&self.root, &self.manifest).unwrap_or_else(|_| self.head.clone());
        let rel = normalize_rel_path(scene_rel.unwrap_or(&disk_head.active_scene))?;
        if let Some(ref rev_id) = disk_head.revision_id {
            if let Ok(mat_root) = self.materialize_revision_root(Some(rev_id)) {
                let mat_scene = mat_root.join(&rel);
                if mat_scene.is_file() {
                    return Ok(mat_scene);
                }
            }
            let snap = self
                .meta_dir()
                .join(REVISIONS_DIR)
                .join(rev_id)
                .join("files")
                .join(&rel);
            if snap.is_file() {
                return Ok(snap);
            }
        }
        let full = self.root.join(&rel);
        if full.is_file() {
            Ok(full)
        } else {
            Err(WorkspaceError::SceneMissing(rel))
        }
    }

    pub fn apply_scene_patch(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        patch_ops: &serde_json::Value,
        summary: &str,
        allow_validation_errors: bool,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.apply_scene_patch_with_options(
            actor,
            scene_rel,
            patch_ops,
            summary,
            allow_validation_errors,
            &WriteOptions::default(),
        )
    }

    pub fn apply_scene_patch_with_options(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        patch_ops: &serde_json::Value,
        summary: &str,
        allow_validation_errors: bool,
        options: &WriteOptions,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(options.expected_revision.as_deref())?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        self.apply_scene_patch_locked(
            actor,
            &rel,
            patch_ops,
            summary,
            allow_validation_errors,
            options,
        )
    }

    fn apply_scene_patch_locked(
        &mut self,
        actor: &str,
        rel: &str,
        patch_ops: &serde_json::Value,
        summary: &str,
        allow_validation_errors: bool,
        options: &WriteOptions,
    ) -> Result<EditOutcome, WorkspaceError> {
        let original = self.read_scene(Some(rel))?;
        verify_positional_entity_ids(
            &original,
            patch_ops,
            options.expected_entity_id.as_deref(),
            options.expected_revision.clone(),
            self.head.revision_id.clone(),
        )?;
        let outcome = apply_scene_patch(&original, patch_ops)?;
        let report = validate_scene(&outcome.scene, Some(&self.root), Some(&self.manifest));
        if !report.ok && !allow_validation_errors {
            return Err(WorkspaceError::ValidationRefused(report));
        }

        let canonical = outcome.scene.to_canonical_json()?;
        let mut inv = BTreeMap::new();
        inv.insert(rel.to_string(), outcome.inverse_patch.clone());

        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "scene.patch".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: rel.to_string(),
                new_bytes: format!("{canonical}\n").into_bytes(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: inv,
            previous_text_files: BTreeMap::new(),
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;

        Ok(EditOutcome {
            revision_id,
            scene_path: rel.to_string(),
            inverse_patch: outcome.inverse_patch,
            validation: report,
        })
    }

    pub fn entity_add(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        entity: EntityDoc,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_add_with_expected(actor, scene_rel, entity, summary, None)
    }

    pub fn entity_add_with_expected(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        entity: EntityDoc,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let doc = self.read_scene(Some(&rel))?;
        if doc.entity(&entity.id).is_some() {
            return Err(WorkspaceError::EntityExists(entity.id));
        }
        let eid = entity.id.clone();
        let ops = serde_json::json!([
            { "op": "add", "path": "/entities/-", "value": entity }
        ]);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Added entity '{eid}'"));
        self.apply_scene_patch_locked(actor, &rel, &ops, &msg, false, &WriteOptions::default())
    }

    pub fn entity_delete(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_delete_with_expected(actor, scene_rel, id, summary, None)
    }

    pub fn entity_delete_with_expected(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let doc = self.read_scene(Some(&rel))?;
        let idx = doc
            .entities
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| WorkspaceError::EntityMissing(id.to_string()))?;
        let ops = serde_json::json!([
            { "op": "remove", "path": format!("/entities/{idx}") }
        ]);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Deleted entity '{id}'"));
        self.apply_scene_patch_locked(
            actor,
            &rel,
            &ops,
            &msg,
            false,
            &WriteOptions {
                expected_revision: expected_revision.map(ToOwned::to_owned),
                expected_entity_id: Some(id.to_string()),
            },
        )
    }

    pub fn entity_rename(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        new_name: &str,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_rename_with_expected(actor, scene_rel, id, new_name, summary, None)
    }

    pub fn entity_rename_with_expected(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        new_name: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err(WorkspaceError::InvalidPath(
                "entity name must not be empty".to_string(),
            ));
        }
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let doc = self.read_scene(Some(&rel))?;
        let idx = doc
            .entities
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| WorkspaceError::EntityMissing(id.to_string()))?;
        let ops = serde_json::json!([
            { "op": "replace", "path": format!("/entities/{idx}/name"), "value": trimmed }
        ]);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Renamed '{id}' to '{trimmed}'"));
        self.apply_scene_patch_locked(
            actor,
            &rel,
            &ops,
            &msg,
            false,
            &WriteOptions {
                expected_revision: expected_revision.map(ToOwned::to_owned),
                expected_entity_id: Some(id.to_string()),
            },
        )
    }

    pub fn entity_set_component(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        component_name: &str,
        value: serde_json::Value,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_set_component_with_expected(
            actor,
            scene_rel,
            id,
            component_name,
            value,
            summary,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_set_component_with_expected(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        component_name: &str,
        value: serde_json::Value,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let parsed = Component::from_key_value(component_name, value).map_err(|e| {
            WorkspaceError::InvalidPath(format!("component '{component_name}': {e}"))
        })?;
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let doc = self.read_scene(Some(&rel))?;
        let idx = doc
            .entities
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| WorkspaceError::EntityMissing(id.to_string()))?;
        let ops = serde_json::json!([
            {
                "op": "add",
                "path": format!("/entities/{idx}/components/{component_name}"),
                "value": parsed.inner_value()
            }
        ]);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Set component '{component_name}' on '{id}'"));
        self.apply_scene_patch_locked(
            actor,
            &rel,
            &ops,
            &msg,
            false,
            &WriteOptions {
                expected_revision: expected_revision.map(ToOwned::to_owned),
                expected_entity_id: Some(id.to_string()),
            },
        )
    }

    /// Sets or replaces `/meta/environment` atomically with critic validation and inverse-patch revision.
    pub fn set_scene_environment(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        env: zulvox_contract::EnvironmentConfig,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.set_scene_environment_with_expected(actor, scene_rel, env, summary, None)
    }

    pub fn set_scene_environment_with_expected(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        env: zulvox_contract::EnvironmentConfig,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let original = self.read_scene(Some(&rel))?;
        let op = if original.meta.environment.is_some() {
            "replace"
        } else {
            "add"
        };
        let ops = serde_json::json!([
            {
                "op": op,
                "path": "/meta/environment",
                "value": env
            }
        ]);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| "Updated scene environment".to_string());
        self.apply_scene_patch_locked(actor, &rel, &ops, &msg, false, &WriteOptions::default())
    }

    /// Removes a component from an entity atomically with critic validation and inverse-patch revision.
    pub fn entity_remove_component(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        component_name: &str,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_remove_component_with_expected(
            actor,
            scene_rel,
            id,
            component_name,
            summary,
            None,
        )
    }

    pub fn entity_remove_component_with_expected(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        component_name: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let doc = self.read_scene(Some(&rel))?;
        let idx = doc
            .entities
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| WorkspaceError::EntityMissing(id.to_string()))?;
        let ops = serde_json::json!([
            {
                "op": "remove",
                "path": format!("/entities/{idx}/components/{component_name}")
            }
        ]);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Removed component '{component_name}' from '{id}'"));
        self.apply_scene_patch_locked(
            actor,
            &rel,
            &ops,
            &msg,
            false,
            &WriteOptions {
                expected_revision: expected_revision.map(ToOwned::to_owned),
                expected_entity_id: Some(id.to_string()),
            },
        )
    }

    pub fn entity_reparent(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        parent: Option<&str>,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_reparent_with_expected(actor, scene_rel, id, parent, summary, None)
    }

    pub fn entity_reparent_with_expected(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        parent: Option<&str>,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let doc = self.read_scene(Some(&rel))?;
        let idx = doc
            .entities
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| WorkspaceError::EntityMissing(id.to_string()))?;
        let ops = if let Some(p) = parent {
            serde_json::json!([
                { "op": "add", "path": format!("/entities/{idx}/parent"), "value": p }
            ])
        } else {
            serde_json::json!([
                { "op": "add", "path": format!("/entities/{idx}/parent"), "value": serde_json::Value::Null }
            ])
        };
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Reparented entity '{id}'"));
        self.apply_scene_patch_locked(
            actor,
            &rel,
            &ops,
            &msg,
            false,
            &WriteOptions {
                expected_revision: expected_revision.map(ToOwned::to_owned),
                expected_entity_id: Some(id.to_string()),
            },
        )
    }

    pub fn set_entity_transform(
        &mut self,
        scene_rel: Option<&str>,
        id: &str,
        transform: TransformDoc,
        actor: &str,
        summary: &str,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.set_entity_transform_with_expected(scene_rel, id, transform, actor, summary, None)
    }

    pub fn set_entity_transform_with_expected(
        &mut self,
        scene_rel: Option<&str>,
        id: &str,
        transform: TransformDoc,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let doc = self.read_scene(Some(&rel))?;
        let idx = doc
            .entities
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| WorkspaceError::EntityMissing(id.to_string()))?;
        let ops = serde_json::json!([
            {
                "op": "replace",
                "path": format!("/entities/{idx}/transform"),
                "value": transform
            }
        ]);
        self.apply_scene_patch_locked(
            actor,
            &rel,
            &ops,
            summary,
            false,
            &WriteOptions {
                expected_revision: expected_revision.map(ToOwned::to_owned),
                expected_entity_id: Some(id.to_string()),
            },
        )
    }

    pub fn read_revision(&self, revision_id: &str) -> Result<RevisionRecord, WorkspaceError> {
        if revision_id.is_empty()
            || revision_id.contains('/')
            || revision_id.contains('\\')
            || revision_id.contains("..")
        {
            return Err(WorkspaceError::InvalidPath(format!(
                "invalid revision id: {revision_id}"
            )));
        }
        let rec_path = self
            .meta_dir()
            .join(REVISIONS_DIR)
            .join(revision_id)
            .join("revision.json");
        if !rec_path.is_file() {
            return Err(WorkspaceError::RevisionMissing(revision_id.to_string()));
        }
        Ok(serde_json::from_str(&fs::read_to_string(&rec_path)?)?)
    }

    /// Reads journal entries newest-first up to `limit` and loads their corresponding `RevisionRecord`s.
    pub fn read_activity_records(
        &self,
        limit: usize,
    ) -> Result<Vec<RevisionRecord>, WorkspaceError> {
        let entries = self.activity(limit, None)?;
        let mut records = Vec::with_capacity(entries.len());
        for entry in entries {
            match self.read_revision(&entry.revision_id) {
                Ok(rec) => records.push(rec),
                Err(WorkspaceError::RevisionMissing(_)) => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(records)
    }

    /// Safely renames a project asset relative path (`old_rel` -> `new_rel`), discovering typed
    /// references across all project documents (`zulvox.project.json`, scenes, prefabs, materials,
    /// anim graphs, spritesheets, sequences, behavior trees, dialogues, item databases, fonts),
    /// failing before any file mutation if any dependent document is unreadable or invalid, and
    /// committing the move + updated documents + reversible `file_ops` in a single atomic transaction.
    pub fn rename_asset(
        &mut self,
        actor: &str,
        old_rel: &str,
        new_rel: &str,
    ) -> Result<AssetRenameReport, WorkspaceError> {
        self.rename_asset_with_expected(actor, old_rel, new_rel, None)
    }

    pub fn rename_asset_with_expected(
        &mut self,
        actor: &str,
        old_rel: &str,
        new_rel: &str,
        expected_revision: Option<&str>,
    ) -> Result<AssetRenameReport, WorkspaceError> {
        let old_norm = old_rel.trim().replace('\\', "/");
        let new_norm = new_rel.trim().replace('\\', "/");
        let validate_rel = |p: &str| -> Result<(), WorkspaceError> {
            if p.is_empty()
                || p.starts_with('/')
                || p.starts_with(".zulvox")
                || p.contains(':')
                || p.split('/')
                    .any(|seg| seg.is_empty() || seg == ".." || seg == ".")
            {
                return Err(WorkspaceError::InvalidPath(p.to_string()));
            }
            Ok(())
        };
        validate_rel(&old_norm)?;
        validate_rel(&new_norm)?;
        if old_norm == new_norm {
            return Err(WorkspaceError::InvalidPath(format!(
                "source and destination are identical: '{old_norm}'"
            )));
        }

        let _lock = self.begin_locked_transaction(expected_revision)?;

        let old_abs = self.root.join(&old_norm);
        let new_abs = self.root.join(&new_norm);
        if !old_abs.is_file() {
            return Err(WorkspaceError::InvalidPath(format!(
                "asset does not exist: '{old_norm}'"
            )));
        }
        if new_abs.exists() {
            return Err(WorkspaceError::InvalidPath(format!(
                "destination already exists: '{new_norm}'"
            )));
        }

        let orig_asset_bytes = fs::read(&old_abs)?;
        let mut moved_asset_bytes: Option<Vec<u8>> = None;

        // Discover and strictly parse ALL typed documents BEFORE moving or mutating any file.
        let doc_paths = collect_typed_document_paths(&self.root)?;
        let mut staged_writes = Vec::new();
        let mut prev_text_files = BTreeMap::new();
        let mut updated_scenes = Vec::new();
        let mut updated_prefabs = Vec::new();
        let mut updated_documents = Vec::new();
        let mut next_manifest = None;
        let mut next_active_scene = None;

        for (rel, kind) in doc_paths {
            let full = self.root.join(&rel);
            let raw = fs::read_to_string(&full)?;
            let updated_text: Option<String> = match kind {
                TypedDocKind::Manifest => {
                    let mut doc = parse_manifest_json(&raw)?;
                    if rewrite_manifest_asset_refs(&mut doc, &old_norm, &new_norm) {
                        if self.head.active_scene.replace('\\', "/") == old_norm {
                            next_active_scene = Some(new_norm.clone());
                        }
                        next_manifest = Some(doc.clone());
                        Some(format!("{}\n", serde_json::to_string_pretty(&doc)?))
                    } else {
                        None
                    }
                }
                TypedDocKind::Scene => {
                    let mut doc = parse_scene_json(&raw)?;
                    if rewrite_scene_asset_refs(&mut doc, &old_norm, &new_norm) {
                        Some(format!("{}\n", doc.to_canonical_json()?))
                    } else {
                        None
                    }
                }
                TypedDocKind::Prefab => {
                    let mut doc = parse_prefab_json(&raw)
                        .map_err(|e| WorkspaceError::InvalidPrefab(format!("{rel}: {e}")))?;
                    if rewrite_prefab_asset_refs(&mut doc, &old_norm, &new_norm) {
                        Some(format!("{}\n", serde_json::to_string_pretty(&doc)?))
                    } else {
                        None
                    }
                }
                TypedDocKind::Material => {
                    let mut doc = parse_material_json(&raw)?;
                    if rewrite_material_asset_refs(&mut doc, &old_norm, &new_norm) {
                        Some(format!("{}\n", serde_json::to_string_pretty(&doc)?))
                    } else {
                        None
                    }
                }
                TypedDocKind::AnimGraph => {
                    let mut doc = parse_anim_graph_json(&raw)?;
                    if rewrite_anim_graph_asset_refs(&mut doc, &old_norm, &new_norm) {
                        Some(format!("{}\n", serde_json::to_string_pretty(&doc)?))
                    } else {
                        None
                    }
                }
                TypedDocKind::SpriteSheet => {
                    let mut doc = parse_spritesheet_json(&raw)?;
                    if rewrite_spritesheet_asset_refs(&mut doc, &old_norm, &new_norm) {
                        Some(format!("{}\n", serde_json::to_string_pretty(&doc)?))
                    } else {
                        None
                    }
                }
                TypedDocKind::Sequence => {
                    let _ = parse_sequence_json(&raw)?;
                    None
                }
                TypedDocKind::BehaviorTree => {
                    let _ = parse_behavior_tree_json(&raw)?;
                    None
                }
                TypedDocKind::Dialogue => {
                    let _ = parse_dialogue_json(&raw)?;
                    None
                }
                TypedDocKind::Items => {
                    let mut doc = parse_items_json(&raw)?;
                    if rewrite_items_asset_refs(&mut doc, &old_norm, &new_norm) {
                        Some(format!("{}\n", serde_json::to_string_pretty(&doc)?))
                    } else {
                        None
                    }
                }
                TypedDocKind::Font => {
                    let mut doc = parse_font_json(&raw)?;
                    if rewrite_font_asset_refs(&mut doc, &old_norm, &new_norm) {
                        Some(format!("{}\n", serde_json::to_string_pretty(&doc)?))
                    } else {
                        None
                    }
                }
            };

            if let Some(text) = updated_text {
                if rel == old_norm {
                    moved_asset_bytes = Some(text.into_bytes());
                } else {
                    match kind {
                        TypedDocKind::Scene => updated_scenes.push(rel.clone()),
                        TypedDocKind::Prefab => updated_prefabs.push(rel.clone()),
                        _ => updated_documents.push(rel.clone()),
                    }
                    prev_text_files.insert(rel.clone(), Some(raw));
                    staged_writes.push(StagedWrite {
                        path: rel,
                        new_bytes: text.into_bytes(),
                        pre_write_disk_bytes: None,
                    });
                }
            }
        }

        if next_active_scene.is_none() && self.head.active_scene.replace('\\', "/") == old_norm {
            next_active_scene = Some(new_norm.clone());
        }

        let summary = format!(
            "Renamed asset '{old_norm}' -> '{new_norm}' ({} scenes, {} prefabs, {} documents updated)",
            updated_scenes.len(),
            updated_prefabs.len(),
            updated_documents.len()
        );
        let target_bytes = moved_asset_bytes.unwrap_or(orig_asset_bytes);
        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "asset_rename".to_string(),
            summary,
            writes: staged_writes,
            moves: vec![(old_norm.clone(), new_norm.clone(), target_bytes)],
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_text_files,
            reverted_revision: None,
            next_active_scene,
            next_manifest,
        })?;

        Ok(AssetRenameReport {
            old_path: old_norm,
            new_path: new_norm,
            updated_scenes,
            updated_prefabs,
            updated_documents,
            revision_id,
        })
    }

    /// Reverts a previous revision by applying its stored inverse patches and/or `file_ops`
    /// as a NEW revert revision (rejecting stale inverses with `WorkspaceError::Conflict`).
    pub fn revert(
        &mut self,
        actor: &str,
        target_revision_id: &str,
    ) -> Result<String, WorkspaceError> {
        self.revert_with_options(actor, target_revision_id, None, false)
    }

    pub fn revert_with_options(
        &mut self,
        actor: &str,
        target_revision_id: &str,
        expected_revision: Option<&str>,
        force: bool,
    ) -> Result<String, WorkspaceError> {
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let rec = self.read_revision(target_revision_id)?;
        if rec.inverse_patches.is_empty()
            && rec.previous_text_files.is_empty()
            && rec.file_ops.is_empty()
        {
            return Err(WorkspaceError::CannotRevert(format!(
                "revision '{target_revision_id}' has no inverse patches or reversible operations"
            )));
        }

        let mut staged_writes: Vec<StagedWrite> = Vec::new();
        let mut staged_moves: Vec<(String, String, Vec<u8>)> = Vec::new();
        let mut staged_deletes: Vec<String> = Vec::new();
        let mut new_inverses = BTreeMap::new();
        let mut new_prev_files = BTreeMap::new();
        let mut covered_paths: BTreeSet<String> = BTreeSet::new();
        let mut next_manifest = None;
        let mut next_active_scene = None;

        for (rel, inv_ops) in &rec.inverse_patches {
            let current = self.read_scene(Some(rel))?;
            let reverted = apply_scene_patch(&current, inv_ops)?;
            let canonical = reverted.scene.to_canonical_json()?;
            staged_writes.push(StagedWrite {
                path: rel.clone(),
                new_bytes: format!("{canonical}\n").into_bytes(),
                pre_write_disk_bytes: None,
            });
            new_inverses.insert(rel.clone(), reverted.inverse_patch);
            covered_paths.insert(rel.clone());
        }

        for op in &rec.file_ops {
            match op {
                FileOpRecord::Create { path, after_blob } => {
                    if covered_paths.contains(path) {
                        continue;
                    }
                    let full = self.root.join(path);
                    if !force {
                        let actual_blob = if full.is_file() {
                            Some(sha256_hex(&fs::read(&full)?))
                        } else {
                            None
                        };
                        if actual_blob.as_deref() != Some(after_blob.as_str()) {
                            return Err(WorkspaceError::Conflict {
                                expected: Some(after_blob.clone()),
                                actual: actual_blob,
                                detail: format!(
                                    "stale inverse for '{path}': file was modified or removed after '{target_revision_id}'"
                                ),
                            });
                        }
                    }
                    if full.is_file() {
                        staged_deletes.push(path.clone());
                    }
                    covered_paths.insert(path.clone());
                }
                FileOpRecord::Overwrite {
                    path,
                    before_blob,
                    after_blob,
                } => {
                    if covered_paths.contains(path) {
                        continue;
                    }
                    let full = self.root.join(path);
                    if !force {
                        let actual_blob = if full.is_file() {
                            Some(sha256_hex(&fs::read(&full)?))
                        } else {
                            None
                        };
                        if actual_blob.as_deref() != Some(after_blob.as_str()) {
                            return Err(WorkspaceError::Conflict {
                                expected: Some(after_blob.clone()),
                                actual: actual_blob,
                                detail: format!(
                                    "stale inverse for '{path}': file was modified after '{target_revision_id}'"
                                ),
                            });
                        }
                    }
                    let before_bytes = read_verified_blob(&self.root, before_blob)?;
                    if path == "zulvox.project.json" {
                        let text = String::from_utf8_lossy(&before_bytes);
                        next_manifest = Some(parse_manifest_json(&text)?);
                    }
                    staged_writes.push(StagedWrite {
                        path: path.clone(),
                        new_bytes: before_bytes,
                        pre_write_disk_bytes: None,
                    });
                    covered_paths.insert(path.clone());
                }
                FileOpRecord::Move {
                    from,
                    to,
                    before_blob,
                    after_blob,
                } => {
                    let to_full = self.root.join(to);
                    let from_full = self.root.join(from);
                    if !force {
                        let actual_to = if to_full.is_file() {
                            Some(sha256_hex(&fs::read(&to_full)?))
                        } else {
                            None
                        };
                        if actual_to.as_deref() != Some(after_blob.as_str()) {
                            return Err(WorkspaceError::Conflict {
                                expected: Some(after_blob.clone()),
                                actual: actual_to,
                                detail: format!(
                                    "stale inverse move '{to}' -> '{from}': destination was modified or missing after '{target_revision_id}'"
                                ),
                            });
                        }
                        if from_full.exists() {
                            return Err(WorkspaceError::Conflict {
                                expected: None,
                                actual: Some(from.clone()),
                                detail: format!(
                                    "stale inverse move '{to}' -> '{from}': original path '{from}' already exists"
                                ),
                            });
                        }
                    }
                    let before_bytes = read_verified_blob(&self.root, before_blob)?;
                    if self.head.active_scene.replace('\\', "/") == *to {
                        next_active_scene = Some(from.clone());
                    }
                    staged_moves.push((to.clone(), from.clone(), before_bytes));
                    covered_paths.insert(from.clone());
                    covered_paths.insert(to.clone());
                }
                FileOpRecord::Delete { path, before_blob } => {
                    if covered_paths.contains(path) {
                        continue;
                    }
                    let full = self.root.join(path);
                    if !force && full.exists() {
                        let actual_blob = if full.is_file() {
                            Some(sha256_hex(&fs::read(&full)?))
                        } else {
                            None
                        };
                        return Err(WorkspaceError::Conflict {
                            expected: None,
                            actual: actual_blob,
                            detail: format!(
                                "stale inverse delete for '{path}': file already exists"
                            ),
                        });
                    }
                    let before_bytes = read_verified_blob(&self.root, before_blob)?;
                    if path == "zulvox.project.json" {
                        let text = String::from_utf8_lossy(&before_bytes);
                        next_manifest = Some(parse_manifest_json(&text)?);
                    }
                    staged_writes.push(StagedWrite {
                        path: path.clone(),
                        new_bytes: before_bytes,
                        pre_write_disk_bytes: None,
                    });
                    covered_paths.insert(path.clone());
                }
            }
        }

        if rec.file_ops.is_empty() {
            for (rel, old_content) in &rec.previous_text_files {
                if covered_paths.contains(rel) {
                    continue;
                }
                let full = self.root.join(rel);
                let cur_content = if full.is_file() {
                    Some(fs::read_to_string(&full)?)
                } else {
                    None
                };
                match old_content {
                    Some(text) => {
                        if rel == "zulvox.project.json" {
                            next_manifest = Some(parse_manifest_json(text)?);
                        }
                        staged_writes.push(StagedWrite {
                            path: rel.clone(),
                            new_bytes: text.as_bytes().to_vec(),
                            pre_write_disk_bytes: None,
                        });
                    }
                    None => {
                        if full.is_file() {
                            staged_deletes.push(rel.clone());
                        }
                    }
                }
                new_prev_files.insert(rel.clone(), cur_content);
            }
        }

        self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "revert".to_string(),
            summary: format!("Reverted {target_revision_id} ({})", rec.summary),
            writes: staged_writes,
            moves: staged_moves,
            deletes: staged_deletes,
            inverse_patches: new_inverses,
            previous_text_files: new_prev_files,
            reverted_revision: Some(target_revision_id.to_string()),
            next_active_scene,
            next_manifest,
        })
    }

    pub(crate) fn commit_staged_transaction_locked(
        &mut self,
        tx: StagedTransaction,
    ) -> Result<String, WorkspaceError> {
        ensure_meta_dirs_at(&self.root)?;
        let mut live_files = collect_project_files(&self.root)?;

        // Store blobs for all existing live files so manifest_files & rollback_files are backed.
        for bytes in live_files.values() {
            let _ = store_blob(&self.root, bytes)?;
        }

        let mut file_ops: Vec<FileOpRecord> = Vec::new();
        let mut pending_writes: Vec<PendingFileWrite> = Vec::new();
        let mut pending_deletes: Vec<String> = Vec::new();
        let mut rollback_files: BTreeMap<String, Option<String>> = BTreeMap::new();
        let mut changed_files: Vec<String> = Vec::new();
        let mut seen_changed: BTreeSet<String> = BTreeSet::new();

        for (from, to, new_bytes) in tx.moves {
            let before_bytes = live_files.remove(&from).ok_or_else(|| {
                WorkspaceError::InvalidPath(format!("move source does not exist: '{from}'"))
            })?;
            let before_blob = store_blob(&self.root, &before_bytes)?;
            let after_blob = store_blob(&self.root, &new_bytes)?;
            rollback_files
                .entry(from.clone())
                .or_insert_with(|| Some(before_blob.clone()));
            let existing_to_blob = live_files
                .get(&to)
                .map(|b| store_blob(&self.root, b))
                .transpose()?;
            rollback_files.entry(to.clone()).or_insert(existing_to_blob);
            live_files.insert(to.clone(), new_bytes);

            file_ops.push(FileOpRecord::Move {
                from: from.clone(),
                to: to.clone(),
                before_blob,
                after_blob: after_blob.clone(),
            });
            pending_writes.push(PendingFileWrite {
                path: to.clone(),
                blob_id: after_blob,
            });
            pending_deletes.push(from);
            if seen_changed.insert(to.clone()) {
                changed_files.push(to);
            }
        }

        for w in tx.writes {
            let after_blob = store_blob(&self.root, &w.new_bytes)?;
            let pre_bytes_opt = match w.pre_write_disk_bytes {
                Some(explicit_pre) => explicit_pre,
                None => live_files.get(&w.path).cloned(),
            };
            let before_blob_opt = pre_bytes_opt
                .as_ref()
                .map(|b| store_blob(&self.root, b))
                .transpose()?;

            rollback_files
                .entry(w.path.clone())
                .or_insert_with(|| before_blob_opt.clone());
            live_files.insert(w.path.clone(), w.new_bytes);

            match before_blob_opt {
                Some(before_blob) => file_ops.push(FileOpRecord::Overwrite {
                    path: w.path.clone(),
                    before_blob,
                    after_blob: after_blob.clone(),
                }),
                None => file_ops.push(FileOpRecord::Create {
                    path: w.path.clone(),
                    after_blob: after_blob.clone(),
                }),
            }
            pending_writes.push(PendingFileWrite {
                path: w.path.clone(),
                blob_id: after_blob,
            });
            if seen_changed.insert(w.path.clone()) {
                changed_files.push(w.path);
            }
        }

        for del in tx.deletes {
            if let Some(prev_bytes) = live_files.remove(&del) {
                let before_blob = store_blob(&self.root, &prev_bytes)?;
                rollback_files
                    .entry(del.clone())
                    .or_insert_with(|| Some(before_blob.clone()));
                file_ops.push(FileOpRecord::Delete {
                    path: del.clone(),
                    before_blob,
                });
                pending_deletes.push(del.clone());
                if seen_changed.insert(del.clone()) {
                    changed_files.push(del);
                }
            }
        }

        let mut manifest_files: BTreeMap<String, String> = BTreeMap::new();
        for (rel, bytes) in &live_files {
            let blob = store_blob(&self.root, bytes)?;
            manifest_files.insert(rel.clone(), blob);
        }

        let payload = changed_files.join(",");
        let revision_id = compute_rev_id(self.head.revision_id.as_deref(), &tx.summary, &payload);
        let rev_dir = self.meta_dir().join(REVISIONS_DIR).join(&revision_id);
        let files_dir = rev_dir.join("files");
        fs::create_dir_all(&files_dir)?;

        for rel in &changed_files {
            if let Some(bytes) = live_files.get(rel) {
                let dst = files_dir.join(rel);
                atomic_replace_file(&dst, bytes)?;
            }
        }

        let now = unix_now();
        let rec = RevisionRecord {
            revision_id: revision_id.clone(),
            parent_revision: self.head.revision_id.clone(),
            actor: tx.actor.clone(),
            action: tx.action.clone(),
            summary: tx.summary.clone(),
            timestamp_unix_s: now,
            changed_files: changed_files.clone(),
            inverse_patches: tx.inverse_patches,
            previous_text_files: tx.previous_text_files,
            manifest_files,
            file_ops,
            reverted_revision: tx.reverted_revision.clone(),
        };
        atomic_replace_file(
            &rev_dir.join("revision.json"),
            &serde_json::to_vec_pretty(&rec)?,
        )?;

        let previous_head = self.head.clone();
        let seq = previous_head.next_seq;
        let next_head = HeadState {
            revision_id: Some(revision_id.clone()),
            active_scene: tx
                .next_active_scene
                .unwrap_or_else(|| previous_head.active_scene.clone()),
            next_seq: seq + 1,
        };
        let entry = JournalEntry {
            seq,
            revision_id: revision_id.clone(),
            actor: tx.actor,
            action: tx.action,
            summary: tx.summary,
            changed_files,
            reverted_revision: tx.reverted_revision,
            timestamp_unix_s: now,
        };

        let pending = PendingCommit {
            revision: rec,
            previous_head,
            head: next_head.clone(),
            journal_entry: entry,
            writes: pending_writes,
            deletes: pending_deletes,
            rollback_files,
        };
        atomic_replace_file(
            &self.meta_dir().join(PENDING_COMMIT_FILE),
            &serde_json::to_vec_pretty(&pending)?,
        )?;

        publish_pending_commit_locked(&self.root, &pending)?;

        self.head = next_head;
        if let Some(m) = tx.next_manifest {
            self.manifest = m;
        } else if let Ok(raw) = fs::read_to_string(self.root.join("zulvox.project.json"))
            && let Ok(m) = parse_manifest_json(&raw)
        {
            self.manifest = m;
        }

        Ok(revision_id)
    }

    pub fn activity(
        &self,
        limit: usize,
        actor_filter: Option<&str>,
    ) -> Result<Vec<JournalEntry>, WorkspaceError> {
        let path = self.meta_dir().join(JOURNAL_FILE);
        if !path.is_file() {
            return Ok(Vec::new());
        }
        let raw = fs::read_to_string(&path)?;
        let mut entries: Vec<JournalEntry> = raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str::<JournalEntry>(l).ok())
            .filter(|e| actor_filter.is_none_or(|a| e.actor == a))
            .collect();
        entries.reverse();
        entries.truncate(limit);
        Ok(entries)
    }

    pub fn append_note(&mut self, actor: &str, note: &str) -> Result<NoteEntry, WorkspaceError> {
        let _lock = self.acquire_writer_lock()?;
        let existing = self.read_notes(usize::MAX)?;
        let seq = existing.last().map(|n| n.seq + 1).unwrap_or(1);
        let entry = NoteEntry {
            seq,
            actor: actor.to_string(),
            note: note.to_string(),
            timestamp_unix_s: unix_now(),
        };
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.meta_dir().join(NOTES_FILE))?;
        writeln!(f, "{}", serde_json::to_string(&entry)?)?;
        f.sync_all()?;
        Ok(entry)
    }

    pub fn read_notes(&self, limit: usize) -> Result<Vec<NoteEntry>, WorkspaceError> {
        let path = self.meta_dir().join(NOTES_FILE);
        if !path.is_file() {
            return Ok(Vec::new());
        }
        let raw = fs::read_to_string(&path)?;
        let mut notes: Vec<NoteEntry> = raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str::<NoteEntry>(l).ok())
            .collect();
        if notes.len() > limit {
            notes = notes.split_off(notes.len() - limit);
        }
        Ok(notes)
    }
}

fn ensure_meta_dirs_at(root: &Path) -> Result<(), WorkspaceError> {
    let meta = root.join(META_DIR);
    fs::create_dir_all(meta.join(REVISIONS_DIR))?;
    fs::create_dir_all(meta.join(BLOBS_DIR))?;
    Ok(())
}

fn acquire_writer_lock_at(root: &Path) -> Result<WriterLockGuard, WorkspaceError> {
    let lock_path = root.join(META_DIR).join(WRITER_LOCK_FILE);
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)?;
    file.lock()?;
    Ok(WriterLockGuard { file })
}

fn read_head_at(root: &Path, manifest: &ProjectManifest) -> Result<HeadState, WorkspaceError> {
    let head_path = root.join(META_DIR).join(HEAD_FILE);
    if head_path.is_file() {
        Ok(serde_json::from_str(&fs::read_to_string(&head_path)?)?)
    } else {
        Ok(HeadState {
            revision_id: None,
            active_scene: manifest.startup_scene.clone(),
            next_seq: 1,
        })
    }
}

fn append_journal_idempotent(root: &Path, entry: &JournalEntry) -> Result<(), WorkspaceError> {
    let journal_path = root.join(META_DIR).join(JOURNAL_FILE);
    if journal_path.is_file() {
        let raw = fs::read_to_string(&journal_path)?;
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(existing) = serde_json::from_str::<JournalEntry>(line)
                && existing.revision_id == entry.revision_id
            {
                return Ok(());
            }
        }
    }
    let mut jf = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&journal_path)?;
    writeln!(jf, "{}", serde_json::to_string(entry)?)?;
    jf.sync_all()?;
    Ok(())
}

fn publish_pending_commit_locked(
    root: &Path,
    pending: &PendingCommit,
) -> Result<(), WorkspaceError> {
    for w in &pending.writes {
        let clean = normalize_rel_path(&w.path)?;
        let bytes = read_verified_blob(root, &w.blob_id)?;
        atomic_replace_file(&root.join(&clean), &bytes)?;
    }
    for del in &pending.deletes {
        let clean = normalize_rel_path(del)?;
        let target = root.join(&clean);
        if target.is_file() {
            fs::remove_file(&target)?;
        }
    }
    let head_bytes = serde_json::to_vec_pretty(&pending.head)?;
    atomic_replace_file(&root.join(META_DIR).join(HEAD_FILE), &head_bytes)?;
    append_journal_idempotent(root, &pending.journal_entry)?;
    let pending_path = root.join(META_DIR).join(PENDING_COMMIT_FILE);
    if pending_path.is_file() {
        fs::remove_file(&pending_path)?;
    }
    Ok(())
}

fn recover_pending_commit_locked(root: &Path) -> Result<(), WorkspaceError> {
    let pending_path = root.join(META_DIR).join(PENDING_COMMIT_FILE);
    if !pending_path.is_file() {
        return Ok(());
    }
    let raw = fs::read(&pending_path)?;
    let Ok(pending) = serde_json::from_slice::<PendingCommit>(&raw) else {
        let _ = fs::remove_file(&pending_path);
        return Ok(());
    };

    let rev_id = &pending.revision.revision_id;
    let rev_json_path = root
        .join(META_DIR)
        .join(REVISIONS_DIR)
        .join(rev_id)
        .join("revision.json");
    let rev_ok = rev_json_path.is_file()
        && fs::read_to_string(&rev_json_path)
            .ok()
            .and_then(|s| serde_json::from_str::<RevisionRecord>(&s).ok())
            .is_some_and(|r| r.revision_id == *rev_id);
    let blobs_ok = pending
        .writes
        .iter()
        .all(|w| verify_blob_exists(root, &w.blob_id));

    if rev_ok && blobs_ok {
        publish_pending_commit_locked(root, &pending)?;
    } else {
        // Partial/incomplete staged commit: roll back any partially applied writes.
        for (rel, prev_blob_opt) in &pending.rollback_files {
            if let Ok(clean) = normalize_rel_path(rel) {
                let target = root.join(&clean);
                match prev_blob_opt {
                    Some(blob_id) => {
                        if let Ok(bytes) = read_verified_blob(root, blob_id) {
                            atomic_replace_file(&target, &bytes)?;
                        }
                    }
                    None => {
                        if target.is_file() {
                            let _ = fs::remove_file(&target);
                        }
                    }
                }
            }
        }
        let head_path = root.join(META_DIR).join(HEAD_FILE);
        if pending.previous_head.revision_id.is_some() || head_path.is_file() {
            let prev_head_bytes = serde_json::to_vec_pretty(&pending.previous_head)?;
            atomic_replace_file(&head_path, &prev_head_bytes)?;
        }
        let incomplete_rev_dir = root.join(META_DIR).join(REVISIONS_DIR).join(rev_id);
        if incomplete_rev_dir.is_dir() {
            let _ = fs::remove_dir_all(&incomplete_rev_dir);
        }
        if pending_path.is_file() {
            fs::remove_file(&pending_path)?;
        }
    }
    Ok(())
}

fn collect_project_files(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, WorkspaceError> {
    fn walk(
        root: &Path,
        dir: &Path,
        out: &mut BTreeMap<String, Vec<u8>>,
    ) -> Result<(), WorkspaceError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            if name == META_DIR || name == ".git" || name == "target" || name == "node_modules" {
                continue;
            }
            if path.is_dir() {
                walk(root, &path, out)?;
            } else if path.is_file()
                && let Ok(rel) = path.strip_prefix(root)
            {
                let rel_posix = rel.to_string_lossy().replace('\\', "/");
                out.insert(rel_posix, fs::read(&path)?);
            }
        }
        Ok(())
    }

    let mut out = BTreeMap::new();
    if root.is_dir() {
        walk(root, root, &mut out)?;
    }
    Ok(out)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), WorkspaceError> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_recursive(&path, &target)?;
        } else if path.is_file() {
            let bytes = fs::read(&path)?;
            atomic_replace_file(&target, &bytes)?;
        }
    }
    Ok(())
}

fn verify_positional_entity_ids(
    scene: &SceneDocument,
    patch_ops: &serde_json::Value,
    expected_entity_id: Option<&str>,
    expected_revision: Option<String>,
    actual_revision: Option<String>,
) -> Result<(), WorkspaceError> {
    let Some(expected_id) = expected_entity_id else {
        return Ok(());
    };
    let Some(ops) = patch_ops.as_array() else {
        return Ok(());
    };
    for op in ops {
        for key in ["path", "from"] {
            let Some(ptr) = op.get(key).and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(rest) = ptr.strip_prefix("/entities/") else {
                continue;
            };
            let seg = rest.split('/').next().unwrap_or("");
            if seg == "-" {
                continue;
            }
            if let Ok(idx) = seg.parse::<usize>() {
                let actual_id = scene.entities.get(idx).map(|e| e.id.as_str());
                if actual_id != Some(expected_id) {
                    return Err(WorkspaceError::Conflict {
                        expected: expected_revision,
                        actual: actual_revision,
                        detail: format!(
                            "positional patch at '{ptr}' expected entity '{expected_id}', found {actual_id:?}"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum TypedDocKind {
    Manifest,
    Scene,
    Prefab,
    Material,
    AnimGraph,
    SpriteSheet,
    Sequence,
    BehaviorTree,
    Dialogue,
    Items,
    Font,
}

fn collect_typed_document_paths(
    root: &Path,
) -> Result<Vec<(String, TypedDocKind)>, WorkspaceError> {
    fn walk(
        root: &Path,
        dir: &Path,
        out: &mut Vec<(String, TypedDocKind)>,
    ) -> Result<(), WorkspaceError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            if name == META_DIR || name == ".git" || name == "target" || name == "node_modules" {
                continue;
            }
            if path.is_dir() {
                walk(root, &path, out)?;
            } else if path.is_file()
                && let Some(fname) = name.to_str()
                && let Ok(rel) = path.strip_prefix(root)
            {
                let rel_posix = rel.to_string_lossy().replace('\\', "/");
                let kind = if rel_posix == "zulvox.project.json" {
                    Some(TypedDocKind::Manifest)
                } else if fname.ends_with(".scene.json") {
                    Some(TypedDocKind::Scene)
                } else if fname.ends_with(".prefab.json") {
                    Some(TypedDocKind::Prefab)
                } else if fname.ends_with(".mat.json") {
                    Some(TypedDocKind::Material)
                } else if fname.ends_with(".anim.json") {
                    Some(TypedDocKind::AnimGraph)
                } else if fname.ends_with(".spritesheet.json") {
                    Some(TypedDocKind::SpriteSheet)
                } else if fname.ends_with(".seq.json") {
                    Some(TypedDocKind::Sequence)
                } else if fname.ends_with(".bt.json") {
                    Some(TypedDocKind::BehaviorTree)
                } else if fname.ends_with(".dialogue.json") {
                    Some(TypedDocKind::Dialogue)
                } else if fname.ends_with(".items.json") {
                    Some(TypedDocKind::Items)
                } else if fname.ends_with(".font.json") {
                    Some(TypedDocKind::Font)
                } else {
                    None
                };
                if let Some(k) = kind {
                    out.push((rel_posix, k));
                }
            }
        }
        Ok(())
    }

    let mut out = Vec::new();
    walk(root, root, &mut out)?;
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn rewrite_asset_ref(field: &mut String, old_norm: &str, new_norm: &str) -> bool {
    if field.trim().replace('\\', "/") == old_norm {
        *field = new_norm.to_string();
        true
    } else {
        false
    }
}

fn rewrite_opt_asset_ref(field: &mut Option<String>, old_norm: &str, new_norm: &str) -> bool {
    if let Some(s) = field.as_mut() {
        rewrite_asset_ref(s, old_norm, new_norm)
    } else {
        false
    }
}

fn rewrite_components_asset_refs(
    components: &mut zulvox_contract::scene::ComponentMap,
    old_norm: &str,
    new_norm: &str,
) -> bool {
    let mut changed = false;
    for comp in components.0.values_mut() {
        match comp {
            Component::Mesh(m) => {
                changed |= rewrite_asset_ref(&mut m.asset, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut m.material, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut m.shader, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut m.albedo_map, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut m.normal_map, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut m.metallic_roughness_map, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut m.emissive_map, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut m.ao_map, old_norm, new_norm);
            }
            Component::Terrain(tc) => {
                for layer in &mut tc.splat_layers {
                    changed |= rewrite_opt_asset_ref(&mut layer.albedo_map, old_norm, new_norm);
                    changed |= rewrite_opt_asset_ref(&mut layer.normal_map, old_norm, new_norm);
                }
            }
            Component::GpuParticles(gp) => {
                changed |= rewrite_opt_asset_ref(&mut gp.texture, old_norm, new_norm);
            }
            Component::PostFxVolume(pv) => {
                changed |= rewrite_opt_asset_ref(&mut pv.lut_asset, old_norm, new_norm);
            }
            Component::Sprite(sp) => {
                changed |= rewrite_opt_asset_ref(&mut sp.asset, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut sp.normal_map, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut sp.shader, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut sp.palette_lut, old_norm, new_norm);
            }
            Component::Tilemap(tm) => {
                changed |= rewrite_asset_ref(&mut tm.tileset, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut tm.normal_tileset, old_norm, new_norm);
            }
            Component::Audio(au) => {
                changed |= rewrite_asset_ref(&mut au.asset, old_norm, new_norm);
            }
            Component::Vfx(vfx) => {
                changed |= rewrite_opt_asset_ref(&mut vfx.preset, old_norm, new_norm);
            }
            Component::Animator(an) => {
                changed |= rewrite_opt_asset_ref(&mut an.graph, old_norm, new_norm);
            }
            Component::Decal(dc) => {
                changed |= rewrite_opt_asset_ref(&mut dc.texture, old_norm, new_norm);
            }
            Component::Sequencer(sq) => {
                changed |= rewrite_asset_ref(&mut sq.sequence, old_norm, new_norm);
            }
            Component::AdaptiveMusic(am) => {
                for stem in &mut am.stems {
                    changed |= rewrite_asset_ref(&mut stem.asset, old_norm, new_norm);
                }
            }
            Component::Behavior(bh) => {
                changed |= rewrite_asset_ref(&mut bh.tree, old_norm, new_norm);
            }
            Component::Dialogue(dlg) => {
                changed |= rewrite_asset_ref(&mut dlg.graph, old_norm, new_norm);
            }
            Component::SpriteAnimator(sa) => {
                changed |= rewrite_asset_ref(&mut sa.sheet, old_norm, new_norm);
            }
            Component::Inventory(inv) => {
                changed |= rewrite_asset_ref(&mut inv.database, old_norm, new_norm);
            }
            Component::Destructible(d) => {
                changed |= rewrite_opt_asset_ref(&mut d.loot_database, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut d.shard_mesh, old_norm, new_norm);
            }
            Component::Foliage(fol) => {
                changed |= rewrite_asset_ref(&mut fol.asset, old_norm, new_norm);
                changed |= rewrite_opt_asset_ref(&mut fol.material, old_norm, new_norm);
            }
            Component::Script(sc) => {
                changed |= rewrite_asset_ref(&mut sc.module, old_norm, new_norm);
            }
            Component::StreamVolume(sv) => {
                changed |= rewrite_asset_ref(&mut sv.sub_scene, old_norm, new_norm);
            }
            Component::Camera(_)
            | Component::Collider(_)
            | Component::RigidBody(_)
            | Component::Controller(_)
            | Component::Light(_)
            | Component::Spawn(_)
            | Component::Goal(_)
            | Component::Trigger(_)
            | Component::Hud(_)
            | Component::NavAgent(_)
            | Component::Light2d(_)
            | Component::Parallax2d(_)
            | Component::Joint(_)
            | Component::ReflectionProbe(_)
            | Component::AudioZone(_)
            | Component::Trail(_)
            | Component::FogVolume(_)
            | Component::NavObstacle(_)
            | Component::NavLink(_)
            | Component::NavCostZone(_)
            | Component::Spline(_)
            | Component::VirtualCamera(_)
            | Component::BoneSocket(_)
            | Component::Stats(_)
            | Component::Hitbox(_)
            | Component::Hurtbox(_)
            | Component::ForceVolume(_)
            | Component::Vehicle(_) => {}
        }
    }
    changed
}

fn rewrite_ui_node_asset_refs(node: &mut UiNode, old_norm: &str, new_norm: &str) -> bool {
    let mut changed = false;
    changed |= rewrite_opt_asset_ref(&mut node.image_asset, old_norm, new_norm);
    changed |= rewrite_opt_asset_ref(&mut node.style.font_asset, old_norm, new_norm);
    for child in &mut node.children {
        changed |= rewrite_ui_node_asset_refs(child, old_norm, new_norm);
    }
    changed
}

fn rewrite_scene_asset_refs(scene: &mut SceneDocument, old_norm: &str, new_norm: &str) -> bool {
    let mut changed = false;
    for decl in scene.assets.values_mut() {
        changed |= rewrite_asset_ref(&mut decl.path, old_norm, new_norm);
    }
    if let Some(env) = scene.meta.environment.as_mut()
        && let Some(ibl) = env.ibl.as_mut()
    {
        changed |= rewrite_opt_asset_ref(&mut ibl.environment_map, old_norm, new_norm);
    }
    for ent in &mut scene.entities {
        changed |= rewrite_opt_asset_ref(&mut ent.prefab, old_norm, new_norm);
        changed |= rewrite_components_asset_refs(&mut ent.components, old_norm, new_norm);
    }
    if let Some(ui) = scene.ui.as_mut() {
        changed |= rewrite_ui_node_asset_refs(&mut ui.root, old_norm, new_norm);
    }
    changed
}

fn rewrite_prefab_asset_refs(prefab: &mut PrefabDocument, old_norm: &str, new_norm: &str) -> bool {
    let mut changed = false;
    for decl in prefab.assets.values_mut() {
        changed |= rewrite_asset_ref(&mut decl.path, old_norm, new_norm);
    }
    for ent in &mut prefab.entities {
        changed |= rewrite_opt_asset_ref(&mut ent.prefab, old_norm, new_norm);
        changed |= rewrite_components_asset_refs(&mut ent.components, old_norm, new_norm);
    }
    changed
}

fn rewrite_manifest_asset_refs(
    manifest: &mut ProjectManifest,
    old_norm: &str,
    new_norm: &str,
) -> bool {
    let mut changed = rewrite_asset_ref(&mut manifest.startup_scene, old_norm, new_norm);
    if let Some(ui) = manifest.ui.as_mut() {
        changed |= rewrite_opt_asset_ref(&mut ui.default_font_asset, old_norm, new_norm);
    }
    changed
}

fn rewrite_material_asset_refs(mat: &mut MaterialDocument, old_norm: &str, new_norm: &str) -> bool {
    let mut changed = false;
    changed |= rewrite_opt_asset_ref(&mut mat.albedo_map, old_norm, new_norm);
    changed |= rewrite_opt_asset_ref(&mut mat.normal_map, old_norm, new_norm);
    changed |= rewrite_opt_asset_ref(&mut mat.metallic_roughness_map, old_norm, new_norm);
    changed |= rewrite_opt_asset_ref(&mut mat.emissive_map, old_norm, new_norm);
    changed |= rewrite_opt_asset_ref(&mut mat.ao_map, old_norm, new_norm);
    changed |= rewrite_opt_asset_ref(&mut mat.shader, old_norm, new_norm);
    changed
}

fn rewrite_anim_graph_asset_refs(
    anim: &mut AnimGraphDocument,
    old_norm: &str,
    new_norm: &str,
) -> bool {
    let mut changed = false;
    for state in anim.states.values_mut() {
        changed |= rewrite_opt_asset_ref(&mut state.clip, old_norm, new_norm);
        if let Some(bt) = state.blend_tree.as_mut() {
            match bt {
                AnimBlendTree::OneD { children, .. } => {
                    for c in children {
                        changed |= rewrite_asset_ref(&mut c.clip, old_norm, new_norm);
                    }
                }
                AnimBlendTree::TwoD { children, .. } => {
                    for c in children {
                        changed |= rewrite_asset_ref(&mut c.clip, old_norm, new_norm);
                    }
                }
            }
        }
    }
    changed
}

fn rewrite_spritesheet_asset_refs(
    sheet: &mut SpriteSheetDocument,
    old_norm: &str,
    new_norm: &str,
) -> bool {
    rewrite_asset_ref(&mut sheet.texture, old_norm, new_norm)
}

fn rewrite_items_asset_refs(
    items: &mut ItemDatabaseDocument,
    old_norm: &str,
    new_norm: &str,
) -> bool {
    let mut changed = false;
    for item in &mut items.items {
        changed |= rewrite_opt_asset_ref(&mut item.mesh_asset, old_norm, new_norm);
        changed |= rewrite_opt_asset_ref(&mut item.sprite_asset, old_norm, new_norm);
    }
    changed
}

fn rewrite_font_asset_refs(font: &mut FontDocument, old_norm: &str, new_norm: &str) -> bool {
    rewrite_asset_ref(&mut font.texture, old_norm, new_norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            Self(std::env::temp_dir().join(format!(
                "zulvox_ws_m1_test_{tag}_{}",
                uuid::Uuid::new_v4().simple()
            )))
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn update_manifest_writes_atomically_commits_revision_and_reverts() {
        let guard = TempDirGuard::new("update_manifest");
        let mut ws = Workspace::create(&guard.0, "3d-starter", Some("ManifestTest")).unwrap();
        let original = ws.manifest().clone();

        let mut updated = original.clone();
        updated.name = "Renamed Project".to_string();
        updated.render.profile = "hd".to_string();
        updated.physics.tick_rate = 500; // clamped to 240
        updated.startup_scene = "scenes\\level_01.scene.json".to_string();

        let rev_id = ws
            .update_manifest("editor", updated, Some("Enable HD and 240 Hz"))
            .expect("update_manifest succeeds");

        assert_eq!(ws.head_revision(), Some(rev_id.as_str()));
        assert_eq!(ws.manifest().name, "Renamed Project");
        assert_eq!(ws.manifest().render.profile, "hd");
        assert_eq!(ws.manifest().physics.tick_rate, 240);
        assert_eq!(ws.manifest().startup_scene, "scenes/level_01.scene.json");

        // Verify disk copy matches and re-opens identically.
        let reopened = Workspace::open(&guard.0).expect("reopen workspace");
        assert_eq!(reopened.manifest(), ws.manifest());

        // Verify revision record and journal entry.
        let rec = ws.read_revision(&rev_id).expect("read revision");
        assert_eq!(rec.actor, "editor");
        assert_eq!(rec.action, "manifest.write");
        assert_eq!(rec.summary, "Enable HD and 240 Hz");
        assert_eq!(rec.changed_files, vec!["zulvox.project.json".to_string()]);
        assert!(rec.previous_text_files.contains_key("zulvox.project.json"));

        // Lower tick_rate clamp to 1.
        let mut low_tick = ws.manifest().clone();
        low_tick.physics.tick_rate = 0;
        let rev_low = ws.update_manifest("editor", low_tick, None).unwrap();
        assert_eq!(ws.manifest().physics.tick_rate, 1);

        // Revert restores previous manifest on disk and in memory.
        ws.revert("editor", &rev_low).unwrap();
        assert_eq!(ws.manifest().physics.tick_rate, 240);
        ws.revert("editor", &rev_id).unwrap();
        assert_eq!(ws.manifest(), &original);
    }

    #[test]
    fn update_manifest_rejects_invalid_invariants_without_mutating_disk() {
        let guard = TempDirGuard::new("update_manifest_invalid");
        let mut ws = Workspace::create(&guard.0, "3d-starter", Some("InvalidTest")).unwrap();
        let before_disk = fs::read_to_string(guard.0.join("zulvox.project.json")).unwrap();
        let before_rev = ws.head_revision().map(ToOwned::to_owned);

        // Empty startup_scene
        let mut bad_scene = ws.manifest().clone();
        bad_scene.startup_scene = "   ".to_string();
        assert!(matches!(
            ws.update_manifest("editor", bad_scene, None),
            Err(WorkspaceError::InvalidPath(_))
        ));

        // Path traversal in startup_scene
        let mut traversal = ws.manifest().clone();
        traversal.startup_scene = "../outside.scene.json".to_string();
        assert!(matches!(
            ws.update_manifest("editor", traversal, None),
            Err(WorkspaceError::InvalidPath(_))
        ));

        // .zulvox/ internal path in startup_scene
        let mut meta_scene = ws.manifest().clone();
        meta_scene.startup_scene = ".zulvox/secret.scene.json".to_string();
        assert!(matches!(
            ws.update_manifest("editor", meta_scene, None),
            Err(WorkspaceError::InvalidPath(_))
        ));

        // Empty project name
        let mut bad_name = ws.manifest().clone();
        bad_name.name = "  ".to_string();
        assert!(matches!(
            ws.update_manifest("editor", bad_name, None),
            Err(WorkspaceError::InvalidPath(_))
        ));

        // Zero window dimension
        let mut bad_win = ws.manifest().clone();
        bad_win.window.width = 0;
        assert!(matches!(
            ws.update_manifest("editor", bad_win, None),
            Err(WorkspaceError::InvalidPath(_))
        ));

        // Non-finite gravity
        let mut bad_grav = ws.manifest().clone();
        bad_grav.physics.gravity[1] = f32::NAN;
        assert!(matches!(
            ws.update_manifest("editor", bad_grav, None),
            Err(WorkspaceError::InvalidPath(_))
        ));

        // Empty render profile
        let mut bad_prof = ws.manifest().clone();
        bad_prof.render.profile = "".to_string();
        assert!(matches!(
            ws.update_manifest("editor", bad_prof, None),
            Err(WorkspaceError::InvalidPath(_))
        ));

        // Ensure neither disk nor workspace state was mutated on error.
        let after_disk = fs::read_to_string(guard.0.join("zulvox.project.json")).unwrap();
        assert_eq!(after_disk, before_disk);
        assert_eq!(ws.head_revision(), before_rev.as_deref());
    }
}
