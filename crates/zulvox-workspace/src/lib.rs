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

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zulvox_contract::{
    Component, EntityDoc, MAX_TICK_RATE, MIN_TICK_RATE, ProjectManifest, ProjectTemplate,
    SceneDocument, TransformDoc, UiDocument, apply_scene_patch, generate_template,
    parse_manifest_json, parse_scene_json,
};
use zulvox_critic::{ValidationReport, validate_scene, validate_scene_ui_with_project};

pub use client::{
    ActivityResponse, HealthResponse, NotesResponse, PresenceHeartbeatResponse,
    PresenceLeaveResponse, PresenceResponse, RevertResponse, SceneResponse, WorkspaceServiceClient,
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

fn write_atomic(target: &Path, contents: &[u8]) -> Result<(), WorkspaceError> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = target.with_extension(format!("tmp.{}", uuid::Uuid::new_v4().simple()));
    fs::write(&tmp, contents)?;
    if target.exists() {
        fs::remove_file(target)?;
    }
    fs::rename(&tmp, target)?;
    Ok(())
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
        let scene_full = dir.join(&generated.scene_path);
        let scene_json = generated.scene.to_canonical_json()?;
        let manifest_json = serde_json::to_string_pretty(&generated.manifest)?;

        write_atomic(&scene_full, format!("{scene_json}\n").as_bytes())?;
        write_atomic(
            &dir.join("zulvox.project.json"),
            format!("{manifest_json}\n").as_bytes(),
        )?;

        let mut ws = Self {
            root: dir,
            manifest: generated.manifest,
            head: HeadState {
                revision_id: None,
                active_scene: generated.scene_path.clone(),
                next_seq: 1,
            },
        };
        ws.ensure_meta_dirs()?;
        ws.commit_revision(
            "system",
            "project.create",
            format!("Created project from template '{template_name}'"),
            vec!["zulvox.project.json".to_string(), generated.scene_path],
            BTreeMap::new(),
            BTreeMap::new(),
            None,
        )?;
        Ok(ws)
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self, WorkspaceError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest_path = dir.join("zulvox.project.json");
        if !manifest_path.is_file() {
            return Err(WorkspaceError::ManifestMissing(
                manifest_path.display().to_string(),
            ));
        }
        let raw = fs::read_to_string(&manifest_path)?;
        let manifest = parse_manifest_json(&raw)?;
        let head_path = dir.join(META_DIR).join(HEAD_FILE);
        let head = if head_path.is_file() {
            serde_json::from_str(&fs::read_to_string(&head_path)?)?
        } else {
            HeadState {
                revision_id: None,
                active_scene: manifest.startup_scene.clone(),
                next_seq: 1,
            }
        };
        let ws = Self {
            root: dir,
            manifest,
            head,
        };
        ws.ensure_meta_dirs()?;
        Ok(ws)
    }

    /// Validates manifest invariants (`tick_rate` clamped `[1, 240]`, non-empty `startup_scene`,
    /// non-empty `name`, finite `physics.gravity`, non-zero window dimensions, non-empty
    /// `render.profile`), writes `zulvox.project.json` atomically, records a revertible
    /// `"manifest.write"` revision with the previous file snapshot, and updates `self.manifest`.
    pub fn update_manifest(
        &mut self,
        actor: &str,
        mut manifest: ProjectManifest,
        summary: Option<&str>,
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

        let manifest_path = self.root.join("zulvox.project.json");
        let prev = if manifest_path.is_file() {
            Some(fs::read_to_string(&manifest_path)?)
        } else {
            None
        };
        let manifest_json = serde_json::to_string_pretty(&manifest)?;
        write_atomic(&manifest_path, format!("{manifest_json}\n").as_bytes())?;

        let mut prev_files = BTreeMap::new();
        prev_files.insert("zulvox.project.json".to_string(), prev);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| "Updated project manifest".to_string());
        let revision_id = self.commit_revision(
            actor,
            "manifest.write",
            msg,
            vec!["zulvox.project.json".to_string()],
            BTreeMap::new(),
            prev_files,
            None,
        )?;
        self.manifest = manifest;
        Ok(revision_id)
    }

    fn ensure_meta_dirs(&self) -> Result<(), WorkspaceError> {
        fs::create_dir_all(self.meta_dir().join(REVISIONS_DIR))?;
        Ok(())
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
        let clean = normalize_rel_path(rel_path)?;
        if clean == META_DIR || clean.starts_with(&format!("{META_DIR}/")) {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let full = self.root.join(&clean);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };
        write_atomic(&full, content.as_bytes())?;

        let mut prev_files = BTreeMap::new();
        prev_files.insert(clean.clone(), prev);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Wrote shader '{clean}'"));
        let revision_id = self.commit_revision(
            actor,
            "shader.write",
            msg,
            vec![clean.clone()],
            BTreeMap::new(),
            prev_files,
            None,
        )?;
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
        let clean = normalize_rel_path(rel_path)?;
        if !clean.starts_with("assets/") || !clean.ends_with(".json") {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let _: serde_json::Value = serde_json::from_str(json_text)?;
        let full = self.root.join(&clean);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };
        write_atomic(&full, json_text.as_bytes())?;

        let mut prev_files = BTreeMap::new();
        prev_files.insert(clean.clone(), prev);
        let revision_id = self.commit_revision(
            actor,
            "asset.json.write",
            summary.to_string(),
            vec![clean.clone()],
            BTreeMap::new(),
            prev_files,
            None,
        )?;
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
        let clean = normalize_rel_path(rel_path)?;
        if clean == META_DIR || clean.starts_with(&format!("{META_DIR}/")) {
            return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
        }
        let full = self.root.join(&clean);
        write_atomic(&full, bytes)?;
        self.commit_revision(
            actor,
            "asset.write",
            summary.to_string(),
            vec![clean],
            BTreeMap::new(),
            BTreeMap::new(),
            None,
        )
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
        write_atomic(&self.root.join(&rel), format!("{canonical}\n").as_bytes())?;

        let mut inv = BTreeMap::new();
        inv.insert(rel.clone(), outcome.inverse_patch.clone());

        let revision_id = self.commit_revision(
            actor,
            "ui.write",
            summary.to_string(),
            vec![rel.clone()],
            inv,
            BTreeMap::new(),
            None,
        )?;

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
        let clean = normalize_rel_path(rel_path)?;
        let full = self.root.join(&clean);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };
        write_atomic(&full, content.as_bytes())?;

        let mut prev_files = BTreeMap::new();
        prev_files.insert(clean.clone(), prev);
        let msg = summary
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Wrote script '{clean}'"));
        let revision_id = self.commit_revision(
            actor,
            "script.write",
            msg,
            vec![clean.clone()],
            BTreeMap::new(),
            prev_files,
            None,
        )?;
        Ok(ScriptWriteOutcome {
            revision_id,
            path: clean,
        })
    }

    pub fn set_active_scene(&mut self, scene_rel: &str) -> Result<SceneDocument, WorkspaceError> {
        let clean = normalize_rel_path(scene_rel)?;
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

    /// Reads an immutable copy of the active scene from the latest committed revision snapshot
    /// if present (otherwise from disk). Used to isolate headless workers from half-written edits.
    pub fn snapshot_scene_path(&self, scene_rel: Option<&str>) -> Result<PathBuf, WorkspaceError> {
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        if let Some(ref rev_id) = self.head.revision_id {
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
        let rel = normalize_rel_path(scene_rel.unwrap_or(&self.head.active_scene))?;
        let original = self.read_scene(Some(&rel))?;
        let outcome = apply_scene_patch(&original, patch_ops)?;
        let report = validate_scene(&outcome.scene, Some(&self.root), Some(&self.manifest));
        if !report.ok && !allow_validation_errors {
            return Err(WorkspaceError::ValidationRefused(report));
        }

        let canonical = outcome.scene.to_canonical_json()?;
        write_atomic(&self.root.join(&rel), format!("{canonical}\n").as_bytes())?;

        let mut inv = BTreeMap::new();
        inv.insert(rel.clone(), outcome.inverse_patch.clone());

        let revision_id = self.commit_revision(
            actor,
            "scene.patch",
            summary.to_string(),
            vec![rel.clone()],
            inv,
            BTreeMap::new(),
            None,
        )?;

        Ok(EditOutcome {
            revision_id,
            scene_path: rel,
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
        self.apply_scene_patch(actor, Some(&rel), &ops, &msg, false)
    }

    pub fn entity_delete(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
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
        self.apply_scene_patch(actor, Some(&rel), &ops, &msg, false)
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
        // Validate component schema immediately before building patch.
        let parsed = Component::from_key_value(component_name, value).map_err(|e| {
            WorkspaceError::InvalidPath(format!("component '{component_name}': {e}"))
        })?;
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
        self.apply_scene_patch(actor, Some(&rel), &ops, &msg, false)
    }

    /// Sets or replaces `/meta/environment` atomically with critic validation and inverse-patch revision.
    pub fn set_scene_environment(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        env: zulvox_contract::EnvironmentConfig,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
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
        self.apply_scene_patch(actor, Some(&rel), &ops, &msg, false)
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
        self.apply_scene_patch(actor, Some(&rel), &ops, &msg, false)
    }

    pub fn entity_reparent(
        &mut self,
        actor: &str,
        scene_rel: Option<&str>,
        id: &str,
        parent: Option<&str>,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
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
        self.apply_scene_patch(actor, Some(&rel), &ops, &msg, false)
    }

    pub fn set_entity_transform(
        &mut self,
        scene_rel: Option<&str>,
        id: &str,
        transform: TransformDoc,
        actor: &str,
        summary: &str,
    ) -> Result<EditOutcome, WorkspaceError> {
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
        self.apply_scene_patch(actor, Some(&rel), &ops, summary, false)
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

    /// Safely renames a project asset relative path (`old_rel` -> `new_rel`), updating matching
    /// path references across every `scenes/**/*.scene.json` and `prefabs/**/*.prefab.json`
    /// and committing an atomic revision with a `"asset_rename"` journal entry.
    pub fn rename_asset(
        &mut self,
        actor: &str,
        old_rel: &str,
        new_rel: &str,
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
        if let Some(parent) = new_abs.parent() {
            fs::create_dir_all(parent)?;
        }

        fn replace_json_refs(val: &mut serde_json::Value, old_s: &str, new_s: &str) -> bool {
            let mut changed = false;
            match val {
                serde_json::Value::String(s) => {
                    if s == old_s {
                        *s = new_s.to_string();
                        changed = true;
                    }
                }
                serde_json::Value::Array(arr) => {
                    for item in arr {
                        changed |= replace_json_refs(item, old_s, new_s);
                    }
                }
                serde_json::Value::Object(map) => {
                    for (_, v) in map.iter_mut() {
                        changed |= replace_json_refs(v, old_s, new_s);
                    }
                }
                _ => {}
            }
            changed
        }

        fs::rename(&old_abs, &new_abs)?;

        let mut changed_files = vec![new_norm.clone()];
        let mut prev_text_files = BTreeMap::new();
        let mut updated_scenes = Vec::new();
        let mut updated_prefabs = Vec::new();

        for rel in self.list_scenes().unwrap_or_default() {
            let full = self.root.join(&rel);
            let Ok(raw) = fs::read_to_string(&full) else {
                continue;
            };
            let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            if replace_json_refs(&mut val, &old_norm, &new_norm) {
                let updated = serde_json::to_string_pretty(&val)?;
                write_atomic(&full, format!("{updated}\n").as_bytes())?;
                prev_text_files.insert(rel.clone(), Some(raw));
                changed_files.push(rel.clone());
                updated_scenes.push(rel);
            }
        }

        for rel in self.list_prefabs().unwrap_or_default() {
            let full = self.root.join(&rel);
            let Ok(raw) = fs::read_to_string(&full) else {
                continue;
            };
            let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            if replace_json_refs(&mut val, &old_norm, &new_norm) {
                let updated = serde_json::to_string_pretty(&val)?;
                write_atomic(&full, format!("{updated}\n").as_bytes())?;
                prev_text_files.insert(rel.clone(), Some(raw));
                changed_files.push(rel.clone());
                updated_prefabs.push(rel);
            }
        }

        let summary = format!(
            "Renamed asset '{old_norm}' -> '{new_norm}' ({} scenes, {} prefabs updated)",
            updated_scenes.len(),
            updated_prefabs.len()
        );
        let revision_id = self.commit_revision(
            actor,
            "asset_rename",
            summary,
            changed_files,
            BTreeMap::new(),
            prev_text_files,
            None,
        )?;

        Ok(AssetRenameReport {
            old_path: old_norm,
            new_path: new_norm,
            updated_scenes,
            updated_prefabs,
            revision_id,
        })
    }

    /// Reverts a previous revision by applying its stored inverse patches as a NEW revert revision.
    pub fn revert(
        &mut self,
        actor: &str,
        target_revision_id: &str,
    ) -> Result<String, WorkspaceError> {
        let rec = self.read_revision(target_revision_id)?;
        if rec.inverse_patches.is_empty() && rec.previous_text_files.is_empty() {
            return Err(WorkspaceError::CannotRevert(format!(
                "revision '{target_revision_id}' has no inverse patches or previous file snapshots"
            )));
        }

        let mut changed = Vec::new();
        let mut new_inverses = BTreeMap::new();
        let mut new_prev_files = BTreeMap::new();
        for (rel, inv_ops) in &rec.inverse_patches {
            let current = self.read_scene(Some(rel))?;
            let reverted = apply_scene_patch(&current, inv_ops)?;
            let canonical = reverted.scene.to_canonical_json()?;
            write_atomic(&self.root.join(rel), format!("{canonical}\n").as_bytes())?;
            new_inverses.insert(rel.clone(), reverted.inverse_patch);
            changed.push(rel.clone());
        }
        for (rel, old_content) in &rec.previous_text_files {
            let full = self.root.join(rel);
            let cur_content = if full.is_file() {
                Some(fs::read_to_string(&full)?)
            } else {
                None
            };
            match old_content {
                Some(text) => write_atomic(&full, text.as_bytes())?,
                None => {
                    if full.is_file() {
                        fs::remove_file(&full)?;
                    }
                }
            }
            new_prev_files.insert(rel.clone(), cur_content);
            changed.push(rel.clone());
        }

        if changed.iter().any(|p| p == "zulvox.project.json") {
            let manifest_path = self.root.join("zulvox.project.json");
            if manifest_path.is_file() {
                let raw = fs::read_to_string(&manifest_path)?;
                self.manifest = parse_manifest_json(&raw)?;
            }
        }

        self.commit_revision(
            actor,
            "revert",
            format!("Reverted {target_revision_id} ({})", rec.summary),
            changed,
            new_inverses,
            new_prev_files,
            Some(target_revision_id.to_string()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_revision(
        &mut self,
        actor: &str,
        action: &str,
        summary: String,
        changed_files: Vec<String>,
        inverse_patches: BTreeMap<String, serde_json::Value>,
        previous_text_files: BTreeMap<String, Option<String>>,
        reverted_revision: Option<String>,
    ) -> Result<String, WorkspaceError> {
        let payload = changed_files.join(",");
        let revision_id = compute_rev_id(self.head.revision_id.as_deref(), &summary, &payload);
        let rev_dir = self.meta_dir().join(REVISIONS_DIR).join(&revision_id);
        let files_dir = rev_dir.join("files");
        fs::create_dir_all(&files_dir)?;

        // Snapshot every changed file into the immutable revision folder.
        for rel in &changed_files {
            let src = self.root.join(rel);
            if src.is_file() {
                let dst = files_dir.join(rel);
                if let Some(p) = dst.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::copy(&src, &dst)?;
            }
        }

        let now = unix_now();
        let rec = RevisionRecord {
            revision_id: revision_id.clone(),
            parent_revision: self.head.revision_id.clone(),
            actor: actor.to_string(),
            action: action.to_string(),
            summary: summary.clone(),
            timestamp_unix_s: now,
            changed_files: changed_files.clone(),
            inverse_patches,
            previous_text_files,
            reverted_revision: reverted_revision.clone(),
        };
        write_atomic(
            &rev_dir.join("revision.json"),
            &serde_json::to_vec_pretty(&rec)?,
        )?;

        let seq = self.head.next_seq;
        self.head.next_seq += 1;
        self.head.revision_id = Some(revision_id.clone());
        self.save_head()?;

        let entry = JournalEntry {
            seq,
            revision_id: revision_id.clone(),
            actor: actor.to_string(),
            action: action.to_string(),
            summary,
            changed_files,
            reverted_revision,
            timestamp_unix_s: now,
        };
        let mut jf = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.meta_dir().join(JOURNAL_FILE))?;
        writeln!(jf, "{}", serde_json::to_string(&entry)?)?;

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
