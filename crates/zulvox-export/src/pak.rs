//! Deterministic `ZulvoxPak` (`.zpak`) archive format and appendable executable trailer.
//!
//! Binary layout of a `.zpak` slice (standalone or appended to a native player binary):
//! - `[0..8]`: `ZPAK_MAGIC` (`b"ZPAK\x00\x01\x00\x00"`)
//! - `[8..16]`: `manifest_len` (`u64` little-endian)
//! - `[16..16 + manifest_len]`: canonical compact UTF-8 [`PakManifest`] JSON
//! - `[payload_start..payload_end]`: concatenated entry bytes, where
//!   `payload_start = 16 + manifest_len` and `payload_end = pak_byte_len - ZPAK_FOOTER_LEN`.
//!   Each [`PakEntry::offset`] is relative to `payload_start`.
//!   [`PakManifest::archive_sha256`] is the lowercase hex SHA-256 over the exact
//!   concatenated payload slice `&pak_bytes[payload_start..payload_end]`.
//! - `[pak_byte_len - 24..pak_byte_len]`: 24-byte trailer footer:
//!   - `[0..8]`: `pak_start_offset` (`u64` little-endian; `0` for standalone `.zpak`)
//!   - `[8..16]`: `pak_byte_len` (`u64` little-endian)
//!   - `[16..24]`: `ZPAK_FOOTER_MAGIC` (`b"ZULVOXPK"`)

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zulvox_contract::storage::{atomic_replace_file, pak_cache_dir};
use zulvox_contract::{ENGINE_VERSION, parse_manifest_json};

use crate::ExportError;

/// Header magic bytes for `.zpak` archives.
pub const ZPAK_MAGIC: &[u8; 8] = b"ZPAK\x00\x01\x00\x00";

/// Footer magic bytes marking a standalone `.zpak` or appended executable trailer.
pub const ZPAK_FOOTER_MAGIC: &[u8; 8] = b"ZULVOXPK";

/// Current `.zpak` archive format version.
pub const ZPAK_FORMAT_VERSION: u32 = 1;

/// Fixed byte length of the trailing footer (`u64 start + u64 len + 8-byte magic`).
pub const ZPAK_FOOTER_LEN: usize = 24;

/// Fixed header prefix size (`8-byte magic + u64 manifest_len`).
const ZPAK_HEADER_PREFIX_LEN: usize = 16;

/// Project subdirectories included when packing a Zulvox project deterministically.
const INCLUDED_DIRS: &[&str] = &[
    "scenes", "scripts", "assets", "prefabs", "strings", "selftest", "ui",
];

/// Directory names excluded anywhere in the project walk.
const EXCLUDED_DIRS: &[&str] = &[
    ".zulvox",
    ".git",
    "target",
    "node_modules",
    "dist",
    "export",
];

/// Metadata entry for a single file stored inside a `.zpak` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PakEntry {
    /// Relative POSIX path using `/` separators.
    pub path: String,
    /// Byte offset relative to the start of the concatenated payload section.
    pub offset: u64,
    /// Entry byte length.
    pub size: u64,
    /// Lowercase hex SHA-256 digest of the entry bytes.
    pub sha256: String,
}

/// Canonical manifest embedded in every `.zpak` archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PakManifest {
    pub format_version: u32,
    pub project_name: String,
    pub engine_version: String,
    pub startup_scene: String,
    pub entry_count: usize,
    pub total_payload_bytes: u64,
    /// Lowercase hex SHA-256 over the concatenated payload bytes (`&pak[payload_start..payload_end]`).
    pub archive_sha256: String,
    pub entries: Vec<PakEntry>,
}

/// Verification report returned by [`verify_pak_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PakVerifyReport {
    pub ok: bool,
    pub path: String,
    pub embedded: bool,
    pub pak_start_offset: u64,
    pub pak_byte_len: u64,
    pub entry_count: usize,
    pub archive_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<PakManifest>,
    #[serde(default)]
    pub errors: Vec<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn is_excluded_dir(name: &str) -> bool {
    EXCLUDED_DIRS.contains(&name)
}

/// Validates that `rel` is a safe relative POSIX path with no traversal, drive letters, or NUL bytes.
fn validate_safe_rel_path(rel: &str) -> Result<PathBuf, ExportError> {
    if rel.is_empty() {
        return Err(ExportError::PakCorrupted("empty archive entry path".into()));
    }
    if rel.contains('\0') {
        return Err(ExportError::PakCorrupted(format!(
            "archive entry path contains NUL byte: {rel:?}"
        )));
    }
    if rel.starts_with('/') || rel.starts_with('\\') || rel.contains('\\') {
        return Err(ExportError::PakCorrupted(format!(
            "archive entry path must be relative POSIX path: {rel}"
        )));
    }
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(ExportError::PakCorrupted(format!(
            "archive entry path contains Windows drive prefix: {rel}"
        )));
    }

    let mut out = PathBuf::new();
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(ExportError::PakCorrupted(format!(
                "unsafe archive entry path segment in '{rel}'"
            )));
        }
        // Reject Windows drive-relative segments like "C:" anywhere in the path.
        let sb = seg.as_bytes();
        if sb.len() >= 2 && sb[0].is_ascii_alphabetic() && sb[1] == b':' {
            return Err(ExportError::PakCorrupted(format!(
                "archive entry path contains drive prefix segment: {rel}"
            )));
        }
        out.push(seg);
    }

    for comp in out.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(ExportError::PakCorrupted(format!(
                "archive entry path is not purely normal relative components: {rel}"
            )));
        }
    }

    Ok(out)
}

fn walk_dir_deterministic(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), ExportError> {
    let entries = fs::read_dir(dir)?;
    let mut paths = Vec::new();
    for entry in entries {
        paths.push(entry?.path());
    }
    paths.sort();

    for path in paths {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let meta = fs::symlink_metadata(&path)?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if is_excluded_dir(file_name) {
                continue;
            }
            walk_dir_deterministic(root, &path, out)?;
        } else if ft.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| ExportError::PakCorrupted(format!("strip_prefix failed: {e}")))?;
            let rel_posix = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            validate_safe_rel_path(&rel_posix)?;
            out.push((rel_posix, path));
        }
    }

    Ok(())
}

/// Deterministically collects all packable project files sorted by POSIX `/` relative path.
pub fn collect_project_files(root: &Path) -> Result<Vec<(String, PathBuf)>, ExportError> {
    let mut files = Vec::new();
    let manifest_path = root.join("zulvox.project.json");
    if manifest_path.is_file() {
        files.push(("zulvox.project.json".to_string(), manifest_path));
    }

    for dir_name in INCLUDED_DIRS {
        let dir = root.join(dir_name);
        if dir.is_dir() {
            walk_dir_deterministic(root, &dir, &mut files)?;
        }
    }

    files.sort_by(|a, b| a.0.cmp(&b.0));
    files.dedup_by(|a, b| a.0 == b.0);
    Ok(files)
}

fn read_project_metadata(project_root: &Path) -> (String, String, String) {
    let manifest_path = project_root.join("zulvox.project.json");
    if let Ok(raw) = fs::read_to_string(&manifest_path)
        && let Ok(manifest) = parse_manifest_json(&raw)
    {
        return (
            manifest.name,
            manifest
                .engine_version
                .unwrap_or_else(|| ENGINE_VERSION.to_string()),
            manifest.startup_scene.replace('\\', "/"),
        );
    }

    let fallback_name = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Zulvox Game")
        .to_string();
    (
        fallback_name,
        ENGINE_VERSION.to_string(),
        "scenes/main.scene.json".to_string(),
    )
}

fn write_file_atomic(out_path: &Path, bytes: &[u8]) -> Result<(), ExportError> {
    atomic_replace_file(out_path, bytes)?;
    Ok(())
}

/// Packs a Zulvox project directory into deterministic `.zpak` bytes and returns `(bytes, manifest)`.
pub fn pack_project_to_bytes(project_root: &Path) -> Result<(Vec<u8>, PakManifest), ExportError> {
    let files = collect_project_files(project_root)?;
    let (project_name, engine_version, startup_scene) = read_project_metadata(project_root);

    let mut payload = Vec::new();
    let mut entries = Vec::with_capacity(files.len());
    let mut offset = 0u64;

    for (rel_path, abs_path) in files {
        let data = fs::read(&abs_path)?;
        let size = data.len() as u64;
        let digest = sha256_hex(&data);
        payload.extend_from_slice(&data);
        entries.push(PakEntry {
            path: rel_path,
            offset,
            size,
            sha256: digest,
        });
        offset = offset
            .checked_add(size)
            .ok_or_else(|| ExportError::PakCorrupted("payload size overflow".into()))?;
    }

    let archive_sha256 = sha256_hex(&payload);
    let manifest = PakManifest {
        format_version: ZPAK_FORMAT_VERSION,
        project_name,
        engine_version,
        startup_scene,
        entry_count: entries.len(),
        total_payload_bytes: offset,
        archive_sha256,
        entries,
    };

    let manifest_bytes = serde_json::to_vec(&manifest)?;
    let manifest_len = manifest_bytes.len() as u64;
    let total_pak_len = (ZPAK_HEADER_PREFIX_LEN as u64)
        .checked_add(manifest_len)
        .and_then(|v| v.checked_add(offset))
        .and_then(|v| v.checked_add(ZPAK_FOOTER_LEN as u64))
        .ok_or_else(|| ExportError::PakCorrupted("archive byte length overflow".into()))?;

    let mut out = Vec::with_capacity(total_pak_len as usize);
    out.extend_from_slice(ZPAK_MAGIC);
    out.extend_from_slice(&manifest_len.to_le_bytes());
    out.extend_from_slice(&manifest_bytes);
    out.extend_from_slice(&payload);
    out.extend_from_slice(&0u64.to_le_bytes()); // standalone pak_start_offset = 0
    out.extend_from_slice(&total_pak_len.to_le_bytes());
    out.extend_from_slice(ZPAK_FOOTER_MAGIC);

    Ok((out, manifest))
}

/// Packs a Zulvox project directory into a standalone `.zpak` file atomically.
pub fn pack_project_to_file(
    project_root: &Path,
    out_path: &Path,
) -> Result<PakManifest, ExportError> {
    let (bytes, manifest) = pack_project_to_bytes(project_root)?;
    write_file_atomic(out_path, &bytes)?;
    Ok(manifest)
}

fn parse_footer(footer: &[u8]) -> Result<(u64, u64), ExportError> {
    if footer.len() != ZPAK_FOOTER_LEN {
        return Err(ExportError::PakCorrupted(format!(
            "invalid footer length {} (expected {ZPAK_FOOTER_LEN})",
            footer.len()
        )));
    }
    if &footer[16..24] != ZPAK_FOOTER_MAGIC {
        return Err(ExportError::PakCorrupted(
            "missing or invalid ZULVOXPK footer magic".into(),
        ));
    }
    let start = u64::from_le_bytes(footer[0..8].try_into().expect("8-byte slice"));
    let len = u64::from_le_bytes(footer[8..16].try_into().expect("8-byte slice"));
    Ok((start, len))
}

fn parse_manifest_and_bounds(pak_bytes: &[u8]) -> Result<(PakManifest, usize, usize), ExportError> {
    let min_len = ZPAK_HEADER_PREFIX_LEN + ZPAK_FOOTER_LEN;
    if pak_bytes.len() < min_len {
        return Err(ExportError::PakCorrupted(format!(
            "archive slice too small: {} bytes (minimum {min_len})",
            pak_bytes.len()
        )));
    }
    if &pak_bytes[0..8] != ZPAK_MAGIC {
        return Err(ExportError::PakCorrupted(
            "invalid ZPAK header magic".into(),
        ));
    }
    let manifest_len_u64 = u64::from_le_bytes(pak_bytes[8..16].try_into().expect("8-byte slice"));
    let manifest_len = usize::try_from(manifest_len_u64)
        .map_err(|_| ExportError::PakCorrupted("manifest length exceeds usize".into()))?;
    let payload_end = pak_bytes.len() - ZPAK_FOOTER_LEN;
    let payload_start = ZPAK_HEADER_PREFIX_LEN
        .checked_add(manifest_len)
        .ok_or_else(|| ExportError::PakCorrupted("manifest length overflow".into()))?;
    if payload_start > payload_end {
        return Err(ExportError::PakCorrupted(format!(
            "manifest length {manifest_len} exceeds archive bounds ({} bytes)",
            payload_end.saturating_sub(ZPAK_HEADER_PREFIX_LEN)
        )));
    }
    let manifest: PakManifest =
        serde_json::from_slice(&pak_bytes[ZPAK_HEADER_PREFIX_LEN..payload_start])
            .map_err(|e| ExportError::PakCorrupted(format!("invalid manifest JSON: {e}")))?;
    Ok((manifest, payload_start, payload_end))
}

fn verify_pak_slice(
    pak_bytes: &[u8],
    expected_start_offset: Option<u64>,
) -> (Option<PakManifest>, Vec<String>) {
    let mut errors = Vec::new();
    let min_len = ZPAK_HEADER_PREFIX_LEN + ZPAK_FOOTER_LEN;
    if pak_bytes.len() < min_len {
        errors.push(format!(
            "archive slice too small: {} bytes (minimum {min_len})",
            pak_bytes.len()
        ));
        return (None, errors);
    }

    let footer = &pak_bytes[pak_bytes.len() - ZPAK_FOOTER_LEN..];
    let (footer_start, footer_len) = match parse_footer(footer) {
        Ok(vals) => vals,
        Err(e) => {
            errors.push(e.to_string());
            return (None, errors);
        }
    };
    if let Some(expected) = expected_start_offset
        && footer_start != expected
    {
        errors.push(format!(
            "footer pakStartOffset mismatch: expected {expected}, found {footer_start}"
        ));
    }
    if footer_len != pak_bytes.len() as u64 {
        errors.push(format!(
            "footer pakByteLen mismatch: expected {}, found {footer_len}",
            pak_bytes.len()
        ));
    }

    let (manifest, payload_start, payload_end) = match parse_manifest_and_bounds(pak_bytes) {
        Ok(vals) => vals,
        Err(e) => {
            errors.push(e.to_string());
            return (None, errors);
        }
    };

    if manifest.format_version != ZPAK_FORMAT_VERSION {
        errors.push(format!(
            "unsupported formatVersion {} (expected {ZPAK_FORMAT_VERSION})",
            manifest.format_version
        ));
    }
    if manifest.entry_count != manifest.entries.len() {
        errors.push(format!(
            "entryCount mismatch: manifest says {}, actual {}",
            manifest.entry_count,
            manifest.entries.len()
        ));
    }

    let payload = &pak_bytes[payload_start..payload_end];
    let payload_len = payload.len() as u64;
    if manifest.total_payload_bytes != payload_len {
        errors.push(format!(
            "totalPayloadBytes mismatch: manifest says {}, actual {payload_len}",
            manifest.total_payload_bytes
        ));
    }

    let mut seen_paths = BTreeSet::new();
    let mut prev_path: Option<&str> = None;
    let mut cursor = 0u64;

    for entry in &manifest.entries {
        if let Err(e) = validate_safe_rel_path(&entry.path) {
            errors.push(e.to_string());
            continue;
        }
        if !seen_paths.insert(entry.path.as_str()) {
            errors.push(format!("duplicate archive entry path '{}'", entry.path));
        }
        if let Some(prev) = prev_path
            && entry.path.as_str() < prev
        {
            errors.push(format!(
                "archive entries are not sorted deterministically: '{}' before '{}'",
                prev, entry.path
            ));
        }
        prev_path = Some(entry.path.as_str());

        if entry.offset != cursor {
            errors.push(format!(
                "entry '{}' offset mismatch: expected {cursor}, found {}",
                entry.path, entry.offset
            ));
        }
        let Some(end) = entry.offset.checked_add(entry.size) else {
            errors.push(format!("entry '{}' offset+size overflow", entry.path));
            continue;
        };
        if end > payload_len {
            errors.push(format!(
                "entry '{}' exceeds payload bounds ({end} > {payload_len})",
                entry.path
            ));
            continue;
        }
        let entry_bytes = &payload[entry.offset as usize..end as usize];
        let actual_sha = sha256_hex(entry_bytes);
        if actual_sha != entry.sha256 {
            errors.push(format!(
                "entry '{}' sha256 mismatch: expected {}, actual {actual_sha}",
                entry.path, entry.sha256
            ));
        }
        cursor = end;
    }

    if cursor != payload_len {
        errors.push(format!(
            "unindexed trailing payload bytes: entries cover {cursor}, payload is {payload_len}"
        ));
    }

    let actual_archive_sha = sha256_hex(payload);
    if actual_archive_sha != manifest.archive_sha256 {
        errors.push(format!(
            "archiveSha256 mismatch: expected {}, actual {actual_archive_sha}",
            manifest.archive_sha256
        ));
    }

    (Some(manifest), errors)
}

/// Appends `pak_bytes` onto `player_bin`, rewrites the footer `pak_start_offset`,
/// writes `out_exe` atomically, and sets mode `0o755` on Unix.
pub fn embed_pak_into_executable(
    player_bin: &Path,
    pak_bytes: &[u8],
    out_exe: &Path,
) -> Result<PakManifest, ExportError> {
    let (manifest_opt, errors) = verify_pak_slice(pak_bytes, None);
    let Some(manifest) = manifest_opt else {
        return Err(ExportError::PakCorrupted(errors.join("; ")));
    };
    if !errors.is_empty() {
        return Err(ExportError::PakCorrupted(errors.join("; ")));
    }

    let player_bytes = fs::read(player_bin)?;
    let pak_start_offset = player_bytes.len() as u64;
    let pak_byte_len = pak_bytes.len() as u64;

    let mut out_bytes = Vec::with_capacity(player_bytes.len() + pak_bytes.len());
    out_bytes.extend_from_slice(&player_bytes);
    out_bytes.extend_from_slice(pak_bytes);

    let footer_offset = out_bytes.len() - ZPAK_FOOTER_LEN;
    out_bytes[footer_offset..footer_offset + 8].copy_from_slice(&pak_start_offset.to_le_bytes());
    out_bytes[footer_offset + 8..footer_offset + 16].copy_from_slice(&pak_byte_len.to_le_bytes());
    out_bytes[footer_offset + 16..footer_offset + 24].copy_from_slice(ZPAK_FOOTER_MAGIC);

    write_file_atomic(out_exe, &out_bytes)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(out_exe, perms)?;
    }

    Ok(manifest)
}

/// Strictly read-only reader for standalone `.zpak` files or executables with an appended `.zpak`.
///
/// Returns `(manifest, pak_slice, embedded, pak_start_offset, pak_byte_len)`.
pub fn read_pak_from_file(
    path: &Path,
) -> Result<(PakManifest, Vec<u8>, bool, u64, u64), ExportError> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < ZPAK_FOOTER_LEN as u64 {
        return Err(ExportError::PakCorrupted(format!(
            "file smaller than {ZPAK_FOOTER_LEN}-byte ZPAK footer ({file_len} bytes)"
        )));
    }

    file.seek(SeekFrom::End(-(ZPAK_FOOTER_LEN as i64)))?;
    let mut footer = [0u8; ZPAK_FOOTER_LEN];
    file.read_exact(&mut footer)?;
    let (pak_start_offset, pak_byte_len) = parse_footer(&footer)?;

    let min_pak_len = (ZPAK_HEADER_PREFIX_LEN + ZPAK_FOOTER_LEN) as u64;
    if pak_byte_len < min_pak_len {
        return Err(ExportError::PakCorrupted(format!(
            "footer pakByteLen {pak_byte_len} is smaller than minimum {min_pak_len}"
        )));
    }
    let pak_end = pak_start_offset
        .checked_add(pak_byte_len)
        .ok_or_else(|| ExportError::PakCorrupted("pakStartOffset + pakByteLen overflow".into()))?;
    if pak_end != file_len {
        return Err(ExportError::PakCorrupted(format!(
            "pak bounds [{pak_start_offset}..{pak_end}] do not match file length {file_len}"
        )));
    }

    let slice_len = usize::try_from(pak_byte_len)
        .map_err(|_| ExportError::PakCorrupted("pakByteLen exceeds usize".into()))?;
    file.seek(SeekFrom::Start(pak_start_offset))?;
    let mut pak_slice = vec![0u8; slice_len];
    file.read_exact(&mut pak_slice)?;

    let (manifest, _, _) = parse_manifest_and_bounds(&pak_slice)?;
    let embedded = pak_start_offset > 0;
    Ok((
        manifest,
        pak_slice,
        embedded,
        pak_start_offset,
        pak_byte_len,
    ))
}

/// Verifies a standalone `.zpak` file or executable with an embedded `.zpak` trailer.
///
/// Never panics; reports tampering or corruption in [`PakVerifyReport::errors`].
pub fn verify_pak_file(path: &Path) -> PakVerifyReport {
    let path_str = path.to_string_lossy().into_owned();
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            return PakVerifyReport {
                ok: false,
                path: path_str,
                embedded: false,
                pak_start_offset: 0,
                pak_byte_len: 0,
                entry_count: 0,
                archive_sha256: String::new(),
                manifest: None,
                errors: vec![format!("failed to open file: {e}")],
            };
        }
    };

    let file_len = match file.metadata() {
        Ok(m) => m.len(),
        Err(e) => {
            return PakVerifyReport {
                ok: false,
                path: path_str,
                embedded: false,
                pak_start_offset: 0,
                pak_byte_len: 0,
                entry_count: 0,
                archive_sha256: String::new(),
                manifest: None,
                errors: vec![format!("failed to stat file: {e}")],
            };
        }
    };

    if file_len < ZPAK_FOOTER_LEN as u64 {
        return PakVerifyReport {
            ok: false,
            path: path_str,
            embedded: false,
            pak_start_offset: 0,
            pak_byte_len: 0,
            entry_count: 0,
            archive_sha256: String::new(),
            manifest: None,
            errors: vec![format!(
                "file smaller than {ZPAK_FOOTER_LEN}-byte ZPAK footer ({file_len} bytes)"
            )],
        };
    }

    if let Err(e) = file.seek(SeekFrom::End(-(ZPAK_FOOTER_LEN as i64))) {
        return PakVerifyReport {
            ok: false,
            path: path_str,
            embedded: false,
            pak_start_offset: 0,
            pak_byte_len: 0,
            entry_count: 0,
            archive_sha256: String::new(),
            manifest: None,
            errors: vec![format!("failed to seek to footer: {e}")],
        };
    }

    let mut footer = [0u8; ZPAK_FOOTER_LEN];
    if let Err(e) = file.read_exact(&mut footer) {
        return PakVerifyReport {
            ok: false,
            path: path_str,
            embedded: false,
            pak_start_offset: 0,
            pak_byte_len: 0,
            entry_count: 0,
            archive_sha256: String::new(),
            manifest: None,
            errors: vec![format!("failed to read footer: {e}")],
        };
    }

    let (pak_start_offset, pak_byte_len) = match parse_footer(&footer) {
        Ok(vals) => vals,
        Err(e) => {
            return PakVerifyReport {
                ok: false,
                path: path_str,
                embedded: false,
                pak_start_offset: 0,
                pak_byte_len: 0,
                entry_count: 0,
                archive_sha256: String::new(),
                manifest: None,
                errors: vec![e.to_string()],
            };
        }
    };

    let embedded = pak_start_offset > 0;
    let pak_end = match pak_start_offset.checked_add(pak_byte_len) {
        Some(v) => v,
        None => {
            return PakVerifyReport {
                ok: false,
                path: path_str,
                embedded,
                pak_start_offset,
                pak_byte_len,
                entry_count: 0,
                archive_sha256: String::new(),
                manifest: None,
                errors: vec!["pakStartOffset + pakByteLen overflow".into()],
            };
        }
    };
    if pak_end != file_len {
        return PakVerifyReport {
            ok: false,
            path: path_str,
            embedded,
            pak_start_offset,
            pak_byte_len,
            entry_count: 0,
            archive_sha256: String::new(),
            manifest: None,
            errors: vec![format!(
                "pak bounds [{pak_start_offset}..{pak_end}] do not match file length {file_len}"
            )],
        };
    }

    let slice_len = match usize::try_from(pak_byte_len) {
        Ok(v) => v,
        Err(_) => {
            return PakVerifyReport {
                ok: false,
                path: path_str,
                embedded,
                pak_start_offset,
                pak_byte_len,
                entry_count: 0,
                archive_sha256: String::new(),
                manifest: None,
                errors: vec!["pakByteLen exceeds usize".into()],
            };
        }
    };

    if let Err(e) = file.seek(SeekFrom::Start(pak_start_offset)) {
        return PakVerifyReport {
            ok: false,
            path: path_str,
            embedded,
            pak_start_offset,
            pak_byte_len,
            entry_count: 0,
            archive_sha256: String::new(),
            manifest: None,
            errors: vec![format!("failed to seek to pak start: {e}")],
        };
    }

    let mut pak_slice = vec![0u8; slice_len];
    if let Err(e) = file.read_exact(&mut pak_slice) {
        return PakVerifyReport {
            ok: false,
            path: path_str,
            embedded,
            pak_start_offset,
            pak_byte_len,
            entry_count: 0,
            archive_sha256: String::new(),
            manifest: None,
            errors: vec![format!("failed to read pak slice: {e}")],
        };
    }

    let (manifest, errors) = verify_pak_slice(&pak_slice, Some(pak_start_offset));
    let entry_count = manifest.as_ref().map_or(0, |m| m.entry_count);
    let archive_sha256 = manifest
        .as_ref()
        .map_or_else(String::new, |m| m.archive_sha256.clone());

    PakVerifyReport {
        ok: errors.is_empty(),
        path: path_str,
        embedded,
        pak_start_offset,
        pak_byte_len,
        entry_count,
        archive_sha256,
        manifest,
        errors,
    }
}

/// Extracts all entries from a `.zpak` slice into `out_dir`.
///
/// Validates all entry paths (rejecting absolute paths, Windows drive letters, and `..`
/// traversal) and payload bounds before creating or writing any files.
pub fn extract_pak_bytes_to_dir(
    manifest: &PakManifest,
    pak_bytes: &[u8],
    out_dir: &Path,
) -> Result<(), ExportError> {
    let (_, payload_start, payload_end) = parse_manifest_and_bounds(pak_bytes)?;
    let payload = &pak_bytes[payload_start..payload_end];
    let payload_len = payload.len() as u64;

    // Validate every entry path and range before touching the filesystem.
    let mut validated = Vec::with_capacity(manifest.entries.len());
    for entry in &manifest.entries {
        let rel = validate_safe_rel_path(&entry.path)?;
        let end = entry
            .offset
            .checked_add(entry.size)
            .ok_or_else(|| ExportError::PakCorrupted(format!("entry '{}' overflow", entry.path)))?;
        if end > payload_len {
            return Err(ExportError::PakCorrupted(format!(
                "entry '{}' exceeds payload bounds ({end} > {payload_len})",
                entry.path
            )));
        }
        validated.push((rel, entry.offset as usize, end as usize));
    }

    fs::create_dir_all(out_dir)?;
    for (rel, start, end) in validated {
        let dest = out_dir.join(rel);
        write_file_atomic(&dest, &payload[start..end])?;
    }

    Ok(())
}

/// Computes the rebuildable read-only `.zpak` extraction directory
/// (`<local_cache>/zulvox/pak/<sha16>` when `cache_base` is `None`).
pub fn pak_cache_dir_for_sha(
    cache_base: Option<&Path>,
    archive_sha256: &str,
) -> Result<PathBuf, ExportError> {
    pak_cache_dir(cache_base, archive_sha256).map_err(|e| {
        ExportError::PakCorrupted(format!(
            "invalid archiveSha256 for cache key '{archive_sha256}': {e}"
        ))
    })
}

fn cache_dir_for_sha(
    cache_base: Option<&Path>,
    archive_sha256: &str,
) -> Result<PathBuf, ExportError> {
    pak_cache_dir_for_sha(cache_base, archive_sha256)
}

fn extract_verified_pak_to_cache_with_base(
    manifest: PakManifest,
    pak_bytes: &[u8],
    cache_base: Option<&Path>,
) -> Result<(PathBuf, PakManifest), ExportError> {
    let cache_dir = cache_dir_for_sha(cache_base, &manifest.archive_sha256)?;
    let stamp_path = cache_dir.join(".ready");
    if let Ok(stamp) = fs::read_to_string(&stamp_path)
        && stamp.trim() == manifest.archive_sha256
        && manifest
            .entries
            .iter()
            .all(|e| validate_safe_rel_path(&e.path).is_ok_and(|rel| cache_dir.join(rel).is_file()))
    {
        return Ok((cache_dir, manifest));
    }

    // Cache directory is strictly rebuildable read-only content: wipe any incomplete
    // or stale extraction before re-extracting cleanly.
    if cache_dir.exists() {
        fs::remove_dir_all(&cache_dir)?;
    }
    extract_pak_bytes_to_dir(&manifest, pak_bytes, &cache_dir)?;
    write_file_atomic(&stamp_path, manifest.archive_sha256.as_bytes())?;
    Ok((cache_dir, manifest))
}

/// Checks whether `exe_path` has a trailing `ZULVOXPK` footer.
///
/// Returns `Ok(None)` when no footer is present (raw player executable).
/// When present, verifies archive integrity strictly read-only, extracts to the
/// rebuildable read-only cache directory `<local_cache>/zulvox/pak/<sha16>` (or
/// `<cache_base>/pak/<sha16>` when supplied), and returns `Ok(Some((cache_dir, manifest)))`.
pub fn extract_embedded_to_cache_with_base(
    exe_path: &Path,
    cache_base: Option<&Path>,
) -> Result<Option<(PathBuf, PakManifest)>, ExportError> {
    let mut file = File::open(exe_path)?;
    let file_len = file.metadata()?.len();
    if file_len < ZPAK_FOOTER_LEN as u64 {
        return Ok(None);
    }

    file.seek(SeekFrom::End(-(ZPAK_FOOTER_LEN as i64)))?;
    let mut footer = [0u8; ZPAK_FOOTER_LEN];
    file.read_exact(&mut footer)?;
    if &footer[16..24] != ZPAK_FOOTER_MAGIC {
        return Ok(None);
    }

    let report = verify_pak_file(exe_path);
    if !report.ok {
        return Err(ExportError::PakCorrupted(report.errors.join("; ")));
    }
    let (manifest, pak_slice, _, _, _) = read_pak_from_file(exe_path)?;
    let cached = extract_verified_pak_to_cache_with_base(manifest, &pak_slice, cache_base)?;
    Ok(Some(cached))
}

/// Checks whether `exe_path` has a trailing `ZULVOXPK` footer and extracts it to
/// the default rebuildable read-only cache directory (`<local_cache>/zulvox/pak/<sha16>`).
pub fn extract_embedded_to_cache(
    exe_path: &Path,
) -> Result<Option<(PathBuf, PakManifest)>, ExportError> {
    extract_embedded_to_cache_with_base(exe_path, None)
}

/// Verifies a standalone `.zpak` file and extracts it to a content-addressed cache directory
/// under `cache_base` (or the OS local cache directory when `cache_base` is `None`).
pub fn extract_pak_file_to_cache_with_base(
    pak_path: &Path,
    cache_base: Option<&Path>,
) -> Result<(PathBuf, PakManifest), ExportError> {
    let report = verify_pak_file(pak_path);
    if !report.ok {
        return Err(ExportError::PakCorrupted(report.errors.join("; ")));
    }
    let (manifest, pak_slice, _, _, _) = read_pak_from_file(pak_path)?;
    extract_verified_pak_to_cache_with_base(manifest, &pak_slice, cache_base)
}

/// Verifies a standalone `.zpak` file and extracts it to the default rebuildable
/// read-only cache directory (`<local_cache>/zulvox/pak/<sha16>`).
pub fn extract_pak_file_to_cache(pak_path: &Path) -> Result<(PathBuf, PakManifest), ExportError> {
    extract_pak_file_to_cache_with_base(pak_path, None)
}
