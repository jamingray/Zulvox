//! Shared three-tier storage layout, durable atomic replacement, `.bak` recovery,
//! and safe schema/user-data migration primitives (Wave 1 W3).

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

use crate::SCHEMA_VERSION;
use crate::persistence::SaveSlotDocument;

/// Shared default application ID emitted by templates when not customized.
pub const DEFAULT_APPLICATION_ID: &str = "dev.zulvox.game";

/// Default user profile folder name under durable per-user storage.
pub const DEFAULT_PROFILE_ID: &str = "default";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors produced by storage identifier validation or durable read/recovery.
#[derive(Debug, Error)]
pub enum StorageError {
    #[error("invalid application.id '{0}': {1}")]
    InvalidApplicationId(String, &'static str),
    #[error("invalid profile '{0}': {1}")]
    InvalidProfile(String, &'static str),
    #[error("invalid save slot '{0}': {1}")]
    InvalidSlot(String, &'static str),
    #[error("invalid cache sha256 '{0}'")]
    InvalidCacheHash(String),
    #[error("IO error: {0}")]
    Io(#[from] io::Error),
}

/// Errors produced by [`read_with_backup_fallback`] when primary data cannot be trusted.
#[derive(Debug, Error)]
pub enum StorageReadError {
    #[error("storage file not found: {path}")]
    NotFound { path: String },
    #[error("storage file '{path}' is corrupt or unreadable ({reason}); backup unavailable")]
    CorruptNoBackup { path: String, reason: String },
    #[error(
        "storage file '{path}' failed ({primary_reason}) and backup '{backup_path}' also failed ({backup_reason})"
    )]
    PrimaryAndBackupFailed {
        path: String,
        primary_reason: String,
        backup_path: String,
        backup_reason: String,
    },
}

/// Result of validating a `manifest.application.id` value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplicationIdValidation {
    pub id: String,
    pub is_default_id: bool,
    pub warning: Option<String>,
}

/// Summary returned by [`migrate_legacy_user_data_once`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MigrationReport {
    pub already_migrated: bool,
    pub marker_path: PathBuf,
    pub migrated_files: Vec<String>,
    pub skipped_identical: Vec<String>,
    pub conflicts: Vec<String>,
}

/// Three-tier storage directory layout separating read-only game content,
/// rebuildable caches, and durable per-user state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoragePaths {
    pub app_id: String,
    pub profile: String,
    pub is_default_app_id: bool,
    pub app_id_warning: Option<String>,
    /// Extracted `.zpak` cache or project directory — never mutated by saves/settings.
    pub read_only_content_dir: PathBuf,
    /// Rebuildable cache root (safe to delete anytime).
    pub cache_dir: PathBuf,
    /// Durable per-user state root holding `saves/<slot>.save.json` and `settings.json`.
    pub user_data_dir: PathBuf,
}

fn check_safe_component<'a>(raw: &'a str, kind: &'static str) -> Result<&'a str, &'static str> {
    if raw.is_empty() {
        return Err("must not be empty");
    }
    if raw.len() > 128 {
        return Err("must be at most 128 characters");
    }
    if raw.chars().any(|c| c.is_whitespace()) {
        return Err("must not contain whitespace");
    }
    if raw.contains('\0') {
        return Err("must not contain NUL byte");
    }
    if raw == "." || raw == ".." || raw.contains("..") {
        return Err("must not contain '.' or '..' traversal");
    }
    if raw.contains('/') || raw.contains('\\') || raw.contains(':') {
        return Err("must not contain path separators or ':'");
    }
    if raw.starts_with('.') || raw.ends_with('.') {
        return Err("must not start or end with '.'");
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err("must contain only ASCII alphanumeric, '.', '_', or '-' characters");
    }
    let _ = kind;
    Ok(raw)
}

/// Validates `application.id` and returns a non-fatal warning when using [`DEFAULT_APPLICATION_ID`].
pub fn validate_application_id(id: &str) -> Result<ApplicationIdValidation, StorageError> {
    check_safe_component(id, "application.id")
        .map_err(|reason| StorageError::InvalidApplicationId(id.to_string(), reason))?;
    let is_default_id = id == DEFAULT_APPLICATION_ID;
    let warning = is_default_id.then(|| {
        format!(
            "application.id is using the shared default '{DEFAULT_APPLICATION_ID}'; set a unique reverse-DNS application.id before distributing"
        )
    });
    Ok(ApplicationIdValidation {
        id: id.to_string(),
        is_default_id,
        warning,
    })
}

/// Validates a user profile identifier (defaults to `"default"` when `None`).
pub fn validate_profile_id(profile: Option<&str>) -> Result<String, StorageError> {
    let raw = profile.unwrap_or(DEFAULT_PROFILE_ID);
    check_safe_component(raw, "profile")
        .map_err(|reason| StorageError::InvalidProfile(raw.to_string(), reason))?;
    Ok(raw.to_string())
}

/// Validates a save slot identifier for safe filesystem naming (`saves/<slot>.save.json`).
pub fn validate_slot_name(slot: &str) -> Result<&str, StorageError> {
    if slot.is_empty() || slot.len() > 64 {
        return Err(StorageError::InvalidSlot(
            slot.to_string(),
            "must be 1..=64 characters",
        ));
    }
    if !slot
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(StorageError::InvalidSlot(
            slot.to_string(),
            "must contain only ASCII alphanumeric, '_', or '-' characters",
        ));
    }
    Ok(slot)
}

/// Returns the platform base directory for durable per-user Zulvox data.
pub fn default_user_data_base_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA")
            && !local.is_empty()
        {
            return PathBuf::from(local).join("Zulvox").join("UserData");
        }
        if let Some(roaming) = std::env::var_os("APPDATA")
            && !roaming.is_empty()
        {
            return PathBuf::from(roaming).join("Zulvox").join("UserData");
        }
        std::env::temp_dir().join("Zulvox").join("UserData")
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Zulvox");
        }
        std::env::temp_dir().join("Zulvox").join("UserData")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("zulvox");
        }
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("zulvox");
        }
        std::env::temp_dir().join("zulvox-userdata")
    }
}

/// Returns the platform base directory for rebuildable Zulvox caches.
pub fn default_cache_base_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA")
            && !local.is_empty()
        {
            return PathBuf::from(local).join("Zulvox").join("Cache");
        }
        std::env::temp_dir().join("Zulvox").join("Cache")
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("Zulvox");
        }
        std::env::temp_dir().join("Zulvox").join("Cache")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("zulvox");
        }
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home).join(".cache").join("zulvox");
        }
        std::env::temp_dir().join("zulvox-cache")
    }
}

/// Computes the rebuildable read-only `.zpak` extraction directory `<local_cache>/zulvox/pak/<sha16>`.
pub fn pak_cache_dir(
    cache_base: Option<&Path>,
    archive_sha256: &str,
) -> Result<PathBuf, StorageError> {
    if archive_sha256.len() < 16 || !archive_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(StorageError::InvalidCacheHash(archive_sha256.to_string()));
    }
    let sha16 = &archive_sha256[..16];
    let root = cache_base
        .map(Path::to_path_buf)
        .unwrap_or_else(default_cache_base_dir);
    Ok(root.join("pak").join(sha16))
}

impl StoragePaths {
    /// Resolves three-tier storage directories using the OS default durable user-data base directory.
    pub fn resolve(
        app_id: &str,
        profile: Option<&str>,
        read_only_content_dir: impl Into<PathBuf>,
        cache_dir: Option<&Path>,
    ) -> Result<Self, StorageError> {
        let user_base = default_user_data_base_dir();
        Self::resolve_with_user_data_base(
            app_id,
            profile,
            read_only_content_dir,
            cache_dir,
            &user_base,
        )
    }

    /// Resolves three-tier storage directories under an explicit `user_data_base` root.
    pub fn resolve_with_user_data_base(
        app_id: &str,
        profile: Option<&str>,
        read_only_content_dir: impl Into<PathBuf>,
        cache_dir: Option<&Path>,
        user_data_base: &Path,
    ) -> Result<Self, StorageError> {
        let check = validate_application_id(app_id)?;
        let clean_profile = validate_profile_id(profile)?;
        let resolved_cache = cache_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(default_cache_base_dir);
        let user_data_dir = user_data_base.join(&check.id).join(&clean_profile);
        Ok(Self {
            app_id: check.id,
            profile: clean_profile,
            is_default_app_id: check.is_default_id,
            app_id_warning: check.warning,
            read_only_content_dir: read_only_content_dir.into(),
            cache_dir: resolved_cache,
            user_data_dir,
        })
    }

    /// Resolves storage paths for development hosts (`runtime`, `editor`) keeping saves/settings
    /// isolated inside `<project_root>/.zulvox/`.
    pub fn for_dev_project(
        project_root: &Path,
        app_id: &str,
        profile: Option<&str>,
    ) -> Result<Self, StorageError> {
        let check = validate_application_id(app_id)?;
        let clean_profile = validate_profile_id(profile)?;
        Ok(Self {
            app_id: check.id,
            profile: clean_profile,
            is_default_app_id: check.is_default_id,
            app_id_warning: check.warning,
            read_only_content_dir: project_root.to_path_buf(),
            cache_dir: project_root.join(".zulvox").join("cache"),
            user_data_dir: project_root.join(".zulvox"),
        })
    }

    /// Returns `<user_data_dir>/saves`.
    pub fn saves_dir(&self) -> PathBuf {
        self.user_data_dir.join("saves")
    }

    /// Returns `<user_data_dir>/saves/<slot>.save.json` after validating `slot`.
    pub fn save_slot_path(&self, slot: &str) -> Result<PathBuf, StorageError> {
        let clean = validate_slot_name(slot)?;
        Ok(self.saves_dir().join(format!("{clean}.save.json")))
    }

    /// Returns `<user_data_dir>/settings.json`.
    pub fn settings_path(&self) -> PathBuf {
        self.user_data_dir.join("settings.json")
    }

    /// Returns the `.bak` sibling path for any durable target file.
    pub fn backup_path(target: &Path) -> PathBuf {
        let mut os = target.as_os_str().to_os_string();
        os.push(".bak");
        PathBuf::from(os)
    }
}

#[cfg(windows)]
mod win32_replace {
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
    const REPLACEFILE_WRITE_THROUGH: u32 = 0x0000_0001;

    unsafe extern "system" {
        fn MoveFileExW(
            lpExistingFileName: *const u16,
            lpNewFileName: *const u16,
            dwFlags: u32,
        ) -> i32;
        fn ReplaceFileW(
            lpReplacedFileName: *const u16,
            lpReplacementFileName: *const u16,
            lpBackupFileName: *const u16,
            dwReplaceFlags: u32,
            lpExclude: *const core::ffi::c_void,
            lpReserved: *const core::ffi::c_void,
        ) -> i32;
    }

    fn to_wide(path: &Path) -> Vec<u16> {
        let s: &OsStr = path.as_os_str();
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn replace_without_unlink_gap(tmp: &Path, target: &Path) -> io::Result<()> {
        let tmp_w = to_wide(tmp);
        let target_w = to_wide(target);

        if target.exists() {
            // `ReplaceFileW` atomically replaces an existing destination on the same volume
            // without any unlink window.
            let ok = unsafe {
                ReplaceFileW(
                    target_w.as_ptr(),
                    tmp_w.as_ptr(),
                    ptr::null(),
                    REPLACEFILE_WRITE_THROUGH,
                    ptr::null(),
                    ptr::null(),
                )
            };
            if ok != 0 {
                return Ok(());
            }
            // If ReplaceFileW failed (e.g., destination vanished concurrently or special file
            // attribute restriction), fall through to MoveFileExW(MOVEFILE_REPLACE_EXISTING | WRITE_THROUGH).
        }

        let ok = unsafe {
            MoveFileExW(
                tmp_w.as_ptr(),
                target_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

fn create_unique_temp_in_same_dir(target: &Path) -> io::Result<(PathBuf, File)> {
    let parent = target.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        fs::create_dir_all(dir)?;
    }
    let dir = parent.unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let pid = std::process::id();

    for _ in 0..64 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{fname}.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "failed to allocate unique temp file for {}",
            target.display()
        ),
    ))
}

/// Atomically writes `bytes` to `target` using a same-directory temp file, `sync_all()`,
/// and OS atomic replacement without any unlink gap.
pub fn atomic_replace_file(target: &Path, bytes: &[u8]) -> io::Result<()> {
    let (tmp_path, mut tmp_file) = create_unique_temp_in_same_dir(target)?;
    let write_res = (|| -> io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        Ok(())
    })();
    drop(tmp_file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    #[cfg(windows)]
    let replace_res = win32_replace::replace_without_unlink_gap(&tmp_path, target);
    #[cfg(not(windows))]
    let replace_res = fs::rename(&tmp_path, target);

    if let Err(err) = replace_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn looks_like_json_target(target: &Path) -> bool {
    target
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

fn is_valid_payload_for_target(target: &Path, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if looks_like_json_target(target) {
        serde_json::from_slice::<serde_json::Value>(bytes).is_ok()
    } else {
        true
    }
}

/// Writes `bytes` durably to `target`, preserving any existing valid `target` into `<target>.bak`
/// before replacing `target`.
pub fn write_durable_with_backup(target: &Path, bytes: &[u8]) -> io::Result<()> {
    let bak = StoragePaths::backup_path(target);
    if target.is_file()
        && let Ok(existing) = fs::read(target)
    {
        // Only overwrite an existing backup if the current primary is valid, or no backup exists yet.
        if is_valid_payload_for_target(target, &existing) || (!bak.exists() && !existing.is_empty())
        {
            atomic_replace_file(&bak, &existing)?;
        }
    }
    atomic_replace_file(target, bytes)
}

/// Reads `target`, falling back to `<target>.bak` if the primary is missing or corrupt.
///
/// Returns `(bytes, used_backup)`. When both primary and backup are missing/corrupt, returns an
/// explicit [`StorageReadError`] instead of silently substituting defaults.
pub fn read_with_backup_fallback(target: &Path) -> Result<(Vec<u8>, bool), StorageReadError> {
    let bak = StoragePaths::backup_path(target);
    let primary_err = match fs::read(target) {
        Ok(bytes) => {
            if is_valid_payload_for_target(target, &bytes) {
                return Ok((bytes, false));
            }
            if bytes.is_empty() {
                "file is empty (0 bytes)".to_string()
            } else {
                "invalid JSON payload".to_string()
            }
        }
        Err(err) => {
            if err.kind() == io::ErrorKind::NotFound && !bak.is_file() {
                return Err(StorageReadError::NotFound {
                    path: target.display().to_string(),
                });
            }
            err.to_string()
        }
    };

    if !bak.is_file() {
        return Err(StorageReadError::CorruptNoBackup {
            path: target.display().to_string(),
            reason: primary_err,
        });
    }

    match fs::read(&bak) {
        Ok(bak_bytes) if is_valid_payload_for_target(target, &bak_bytes) => Ok((bak_bytes, true)),
        Ok(bak_bytes) => Err(StorageReadError::PrimaryAndBackupFailed {
            path: target.display().to_string(),
            primary_reason: primary_err,
            backup_path: bak.display().to_string(),
            backup_reason: if bak_bytes.is_empty() {
                "backup file is empty (0 bytes)".to_string()
            } else {
                "backup contains invalid JSON payload".to_string()
            },
        }),
        Err(err) => Err(StorageReadError::PrimaryAndBackupFailed {
            path: target.display().to_string(),
            primary_reason: primary_err,
            backup_path: bak.display().to_string(),
            backup_reason: err.to_string(),
        }),
    }
}

/// Migrates a legacy [`SaveSlotDocument`] in-place to [`SCHEMA_VERSION`].
///
/// Recomputes `checksum` only when migrating a legacy pre-checksum (`schema_version == 0` with
/// empty `checksum`) slot; existing non-empty checksums are left untouched so tamper detection
/// remains intact. Returns `true` if `doc` was modified.
pub fn migrate_save_slot_doc(doc: &mut SaveSlotDocument) -> bool {
    if doc.schema_version >= SCHEMA_VERSION {
        return false;
    }
    let was_zero = doc.schema_version == 0;
    doc.schema_version = SCHEMA_VERSION;
    if was_zero && doc.checksum.is_empty() {
        doc.checksum = doc.compute_checksum();
    }
    true
}

fn sanitize_marker_name(marker_name: &str) -> String {
    let trimmed = marker_name.trim();
    if trimmed.is_empty() {
        return ".zulvox-migrated".to_string();
    }
    let clean: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!(".migrated.{clean}")
}

/// Performs a one-time, non-destructive migration of identifiable `settings.json` and
/// `saves/*.save.json` files from `legacy_dir` into `target_dir`.
///
/// - Guarded by a marker file (`<target_dir>/.migrated.<marker>` or `.zulvox-migrated`).
/// - Preserves all original files under `legacy_dir` untouched.
/// - Refuses ambiguous merges: if a destination file already exists with different content,
///   it is left untouched and recorded in [`MigrationReport::conflicts`].
pub fn migrate_legacy_user_data_once(
    legacy_dir: &Path,
    target_dir: &Path,
    marker_name: &str,
) -> io::Result<MigrationReport> {
    let marker_file = sanitize_marker_name(marker_name);
    let marker_path = target_dir.join(marker_file);

    if marker_path.is_file() {
        return Ok(MigrationReport {
            already_migrated: true,
            marker_path,
            migrated_files: Vec::new(),
            skipped_identical: Vec::new(),
            conflicts: Vec::new(),
        });
    }

    if !legacy_dir.is_dir() {
        return Ok(MigrationReport {
            already_migrated: false,
            marker_path,
            migrated_files: Vec::new(),
            skipped_identical: Vec::new(),
            conflicts: Vec::new(),
        });
    }

    let mut candidates: BTreeSet<String> = BTreeSet::new();
    if legacy_dir.join("settings.json").is_file() {
        candidates.insert("settings.json".to_string());
    }
    let legacy_saves = legacy_dir.join("saves");
    if legacy_saves.is_dir() {
        for entry in fs::read_dir(&legacy_saves)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file()
                && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                && fname.ends_with(".save.json")
            {
                candidates.insert(format!("saves/{fname}"));
            }
        }
    }

    let mut migrated_files = Vec::new();
    let mut skipped_identical = Vec::new();
    let mut conflicts = Vec::new();

    for rel in candidates {
        let src = legacy_dir.join(&rel);
        let dst = target_dir.join(&rel);
        let src_bytes = fs::read(&src)?;
        if dst.is_file() {
            let dst_bytes = fs::read(&dst)?;
            if src_bytes == dst_bytes {
                skipped_identical.push(rel);
            } else {
                conflicts.push(rel);
            }
        } else {
            atomic_replace_file(&dst, &src_bytes)?;
            migrated_files.push(rel);
        }
    }

    fs::create_dir_all(target_dir)?;
    let marker_body = format!(
        "migrated={}\nskipped={}\nconflicts={}\n",
        migrated_files.join(","),
        skipped_identical.join(","),
        conflicts.join(",")
    );
    atomic_replace_file(&marker_path, marker_body.as_bytes())?;

    Ok(MigrationReport {
        already_migrated: false,
        marker_path,
        migrated_files,
        skipped_identical,
        conflicts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn validate_application_id_and_profile_rejects_unsafe_values() {
        let def = validate_application_id(DEFAULT_APPLICATION_ID).expect("default id is valid");
        assert!(def.is_default_id);
        assert!(def.warning.is_some());

        let custom = validate_application_id("com.zulvox.observatory").expect("custom id valid");
        assert!(!custom.is_default_id);
        assert!(custom.warning.is_none());

        for bad in [
            "",
            "   ",
            "dev zulvox game",
            "..",
            ".",
            "com..game",
            "com/game",
            "com\\game",
            "C:game",
            ".hidden",
            "trailing.",
            "bad\0id",
        ] {
            assert!(
                validate_application_id(bad).is_err(),
                "expected invalid application.id for {bad:?}"
            );
            assert!(
                validate_profile_id(Some(bad)).is_err(),
                "expected invalid profile for {bad:?}"
            );
        }

        assert_eq!(validate_profile_id(None).unwrap(), "default");
        assert_eq!(validate_profile_id(Some("slot_p2")).unwrap(), "slot_p2");
    }

    #[test]
    fn storage_paths_separates_tiers_and_isolates_app_ids() {
        let tmp = TempDir::new("zulvox-storage-paths");
        let user_base = tmp.path().join("userdata");
        let cache_base = tmp.path().join("cache");
        let pak_cache =
            pak_cache_dir(Some(&cache_base), "0123456789abcdef0123456789abcdef").unwrap();
        assert_eq!(pak_cache, cache_base.join("pak").join("0123456789abcdef"));

        let ro_content = tmp.path().join("ro-content");
        let paths_a = StoragePaths::resolve_with_user_data_base(
            "com.studio.alpha",
            None,
            &ro_content,
            Some(&pak_cache),
            &user_base,
        )
        .unwrap();
        let paths_b = StoragePaths::resolve_with_user_data_base(
            "com.studio.beta",
            Some("guest"),
            &ro_content,
            Some(&pak_cache),
            &user_base,
        )
        .unwrap();

        assert_ne!(paths_a.user_data_dir, paths_b.user_data_dir);
        assert_ne!(paths_a.user_data_dir, paths_a.read_only_content_dir);
        assert_ne!(paths_a.user_data_dir, paths_a.cache_dir);
        assert_eq!(
            paths_a.settings_path(),
            paths_a.user_data_dir.join("settings.json")
        );
        assert_eq!(
            paths_a.save_slot_path("slot_1").unwrap(),
            paths_a.user_data_dir.join("saves").join("slot_1.save.json")
        );
        assert!(paths_a.save_slot_path("../escape").is_err());
    }

    #[test]
    fn atomic_replace_and_backup_recovery_preserve_valid_state() {
        let tmp = TempDir::new("zulvox-atomic-bak");
        let target = tmp.path().join("settings.json");

        write_durable_with_backup(&target, br#"{"v":1}"#).unwrap();
        assert_eq!(fs::read(&target).unwrap(), br#"{"v":1}"#);
        assert!(!StoragePaths::backup_path(&target).exists());

        write_durable_with_backup(&target, br#"{"v":2}"#).unwrap();
        assert_eq!(fs::read(&target).unwrap(), br#"{"v":2}"#);
        assert_eq!(
            fs::read(StoragePaths::backup_path(&target)).unwrap(),
            br#"{"v":1}"#
        );

        // Simulate crash truncation of primary JSON -> fallback recovers v1 from .bak.
        fs::write(&target, br#"{"v": "#).unwrap();
        let (recovered, used_bak) = read_with_backup_fallback(&target).unwrap();
        assert!(used_bak);
        assert_eq!(recovered, br#"{"v":1}"#);

        // Writing a new v3 while primary is corrupt must NOT clobber the valid v1 .bak with corrupt bytes.
        write_durable_with_backup(&target, br#"{"v":3}"#).unwrap();
        assert_eq!(fs::read(&target).unwrap(), br#"{"v":3}"#);
        assert_eq!(
            fs::read(StoragePaths::backup_path(&target)).unwrap(),
            br#"{"v":1}"#
        );

        // If both primary and backup are corrupt, explicit error is surfaced.
        fs::write(&target, b"{bad").unwrap();
        fs::write(StoragePaths::backup_path(&target), b"{also_bad").unwrap();
        assert!(matches!(
            read_with_backup_fallback(&target),
            Err(StorageReadError::PrimaryAndBackupFailed { .. })
        ));
    }

    #[test]
    fn migrate_save_slot_doc_upgrades_v0_and_preserves_checksum_integrity() {
        let mut legacy = SaveSlotDocument {
            schema_version: 0,
            slot: "slot1".to_string(),
            scene: "scenes/main.scene.json".to_string(),
            tick: 120,
            seed: 42,
            timestamp_unix_s: 1_700_000_000,
            goals_reached: vec!["g1".to_string()],
            player_position: Some([1.0, 2.0, 3.0]),
            data: BTreeMap::new(),
            state_digest: None,
            checksum: String::new(),
        };
        assert!(migrate_save_slot_doc(&mut legacy));
        assert_eq!(legacy.schema_version, SCHEMA_VERSION);
        assert!(legacy.verify_checksum());
        assert!(!migrate_save_slot_doc(&mut legacy));

        // Tampered v0 slot with existing invalid checksum must NOT be re-signed.
        let mut tampered = legacy.clone();
        tampered.schema_version = 0;
        tampered.checksum = "deadbeef".to_string();
        assert!(migrate_save_slot_doc(&mut tampered));
        assert_eq!(tampered.schema_version, SCHEMA_VERSION);
        assert!(!tampered.verify_checksum());
    }

    #[test]
    fn migrate_legacy_user_data_once_preserves_originals_and_refuses_conflicts() {
        let tmp = TempDir::new("zulvox-migrate-once");
        let legacy = tmp.path().join("legacy");
        let target = tmp.path().join("target");
        fs::create_dir_all(legacy.join("saves")).unwrap();

        fs::write(legacy.join("settings.json"), br#"{"legacy":true}"#).unwrap();
        fs::write(legacy.join("saves/slot1.save.json"), br#"{"slot":"slot1"}"#).unwrap();

        // Pre-populate conflicting settings.json in target; slot1 is absent.
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("settings.json"), br#"{"target":true}"#).unwrap();

        let report1 = migrate_legacy_user_data_once(&legacy, &target, "v340").unwrap();
        assert!(!report1.already_migrated);
        assert_eq!(report1.migrated_files, vec!["saves/slot1.save.json"]);
        assert_eq!(report1.conflicts, vec!["settings.json"]);
        // Target settings.json was NOT overwritten; slot1 WAS migrated; originals remain untouched.
        assert_eq!(
            fs::read(target.join("settings.json")).unwrap(),
            br#"{"target":true}"#
        );
        assert_eq!(
            fs::read(target.join("saves/slot1.save.json")).unwrap(),
            br#"{"slot":"slot1"}"#
        );
        assert!(legacy.join("settings.json").is_file());
        assert!(legacy.join("saves/slot1.save.json").is_file());

        // Second invocation is gated by marker and performs no changes.
        let report2 = migrate_legacy_user_data_once(&legacy, &target, "v340").unwrap();
        assert!(report2.already_migrated);
        assert!(report2.migrated_files.is_empty());
        assert!(report2.conflicts.is_empty());
    }
}
