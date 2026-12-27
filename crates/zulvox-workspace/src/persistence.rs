//! Save slots (`saves/*.save.json`), user settings (`settings.json`), and localized string
//! catalogs (`strings/<locale>.strings.json`).
//!
//! All durable save/settings reads and writes route through [`zulvox_contract::storage`]
//! (`StoragePaths`, `write_durable_with_backup`, `read_with_backup_fallback`,
//! `migrate_save_slot_doc`, and `migrate_legacy_user_data_once`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use zulvox_contract::storage::{
    ApplicationIdValidation, MigrationReport, StorageError, StoragePaths, StorageReadError,
    atomic_replace_file, migrate_legacy_user_data_once, migrate_save_slot_doc,
    read_with_backup_fallback, validate_application_id, write_durable_with_backup,
};
use zulvox_contract::{
    SCHEMA_VERSION, SaveSlotDocument, SettingsDocument, StringsAuditReport, StringsCatalog,
    canonical_zero_f32,
};

use crate::{StagedTransaction, StagedWrite, Workspace, WorkspaceError, unix_now};

const SAVE_SUFFIX: &str = ".save.json";
const STRINGS_DIR: &str = "strings";
const STRINGS_SUFFIX: &str = ".strings.json";
const DEFAULT_BASE_LOCALE: &str = "en";

fn is_safe_ident(value: &str, max_len: usize) -> bool {
    !value.is_empty()
        && value.len() <= max_len
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn sanitize_slot(slot: &str) -> Result<&str, WorkspaceError> {
    if !is_safe_ident(slot, 64) {
        return Err(WorkspaceError::InvalidSlot(slot.to_string()));
    }
    Ok(slot)
}

fn sanitize_locale(locale: &str) -> Result<&str, WorkspaceError> {
    if !is_safe_ident(locale, 16) {
        return Err(WorkspaceError::InvalidLocale(locale.to_string()));
    }
    Ok(locale)
}

fn map_storage_error(err: StorageError) -> WorkspaceError {
    match err {
        StorageError::InvalidSlot(slot, _) => WorkspaceError::InvalidSlot(slot),
        StorageError::Io(io_err) => WorkspaceError::Io(io_err),
        other => WorkspaceError::InvalidPath(other.to_string()),
    }
}

fn warn_if_default_app_id(paths: &StoragePaths) {
    if let Some(warning) = paths.app_id_warning.as_deref() {
        tracing::warn!(app_id = %paths.app_id, "{warning}");
    }
}

fn write_typed_durable_with_backup<T: DeserializeOwned>(
    target: &Path,
    bytes: &[u8],
) -> io::Result<()> {
    let bak = StoragePaths::backup_path(target);
    if target.is_file()
        && bak.is_file()
        && let Ok(existing) = fs::read(target)
        && serde_json::from_slice::<T>(&existing).is_err()
    {
        // Existing primary is syntactically/schematically invalid while a backup exists:
        // preserve the backup rather than overwriting it with corrupt data.
        return atomic_replace_file(target, bytes);
    }
    write_durable_with_backup(target, bytes)
}

fn decode_json_with_backup<T: DeserializeOwned>(
    path: &Path,
) -> Result<Option<(T, bool)>, WorkspaceError> {
    match read_with_backup_fallback(path) {
        Ok((bytes, used_backup)) => match serde_json::from_slice::<T>(&bytes) {
            Ok(doc) => Ok(Some((doc, used_backup))),
            Err(primary_err) if !used_backup => {
                // Primary parsed as generic JSON syntax (e.g., `{}`), but failed schema parse;
                // attempt recovery from `.bak` if present and valid.
                let bak = StoragePaths::backup_path(path);
                if bak.is_file() {
                    let bak_bytes = fs::read(&bak)?;
                    match serde_json::from_slice::<T>(&bak_bytes) {
                        Ok(doc) => Ok(Some((doc, true))),
                        Err(bak_err) => Err(WorkspaceError::Io(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "storage file '{}' failed schema parse ({primary_err}) and backup '{}' failed ({bak_err})",
                                path.display(),
                                bak.display()
                            ),
                        ))),
                    }
                } else {
                    Err(WorkspaceError::Json(primary_err))
                }
            }
            Err(parse_err) => Err(WorkspaceError::Json(parse_err)),
        },
        Err(StorageReadError::NotFound { .. }) => Ok(None),
        Err(err) => Err(WorkspaceError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            err.to_string(),
        ))),
    }
}

fn read_save_file_with_migration(
    path: &Path,
) -> Result<Option<(SaveSlotDocument, bool)>, WorkspaceError> {
    let Some((mut doc, used_backup)) = decode_json_with_backup::<SaveSlotDocument>(path)? else {
        return Ok(None);
    };
    if used_backup {
        tracing::warn!(
            slot = %doc.slot,
            path = %path.display(),
            "recovered save slot from .bak backup"
        );
    }
    let pre_migration_valid = doc.verify_checksum();
    let migrated = migrate_save_slot_doc(&mut doc);
    if migrated && pre_migration_valid {
        doc.checksum = doc.compute_checksum();
    }
    let valid = doc.verify_checksum();
    Ok(Some((doc, valid)))
}

/// Lists all saved slot documents under `paths.saves_dir()`, sorted by slot name.
pub fn list_saves_in(paths: &StoragePaths) -> Result<Vec<SaveSlotDocument>, WorkspaceError> {
    let dir = paths.saves_dir();
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut saves = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && let Some(fname) = path.file_name().and_then(|n| n.to_str())
            && fname.ends_with(SAVE_SUFFIX)
            && let Some((doc, _valid)) = read_save_file_with_migration(&path)?
        {
            saves.push(doc);
        }
    }
    saves.sort_by(|a, b| a.slot.cmp(&b.slot));
    Ok(saves)
}

/// Reads a save slot from `paths` (falling back to `.bak` on corrupt primary and migrating legacy
/// schema versions), returning `(document, checksum_valid)`.
pub fn read_save_in(
    paths: &StoragePaths,
    slot: &str,
) -> Result<(SaveSlotDocument, bool), WorkspaceError> {
    let clean = sanitize_slot(slot)?;
    let path = paths.save_slot_path(clean).map_err(map_storage_error)?;
    match read_save_file_with_migration(&path)? {
        Some(res) => Ok(res),
        None => Err(WorkspaceError::SaveMissing(slot.to_string())),
    }
}

/// Normalizes `schema_version`, populates `timestamp_unix_s` if zero, computes and stamps the
/// SHA-256 checksum, and writes the save slot durably with `.bak` preservation.
pub fn write_save_in(
    paths: &StoragePaths,
    doc: &SaveSlotDocument,
) -> Result<(PathBuf, SaveSlotDocument), WorkspaceError> {
    let clean = sanitize_slot(&doc.slot)?;
    let path = paths.save_slot_path(clean).map_err(map_storage_error)?;
    warn_if_default_app_id(paths);

    let mut out = doc.clone();
    out.schema_version = SCHEMA_VERSION;
    if out.timestamp_unix_s == 0 {
        out.timestamp_unix_s = unix_now();
    }
    out.checksum = out.compute_checksum();
    let json = serde_json::to_string_pretty(&out)?;
    write_typed_durable_with_backup::<SaveSlotDocument>(&path, format!("{json}\n").as_bytes())?;
    Ok((path, out))
}

/// Deletes a save slot and any sibling `.bak` file if present, returning `true` if removed.
pub fn delete_save_in(paths: &StoragePaths, slot: &str) -> Result<bool, WorkspaceError> {
    let clean = sanitize_slot(slot)?;
    let path = paths.save_slot_path(clean).map_err(map_storage_error)?;
    let bak = StoragePaths::backup_path(&path);
    let mut removed = false;
    if path.is_file() {
        fs::remove_file(&path)?;
        removed = true;
    }
    if bak.is_file() {
        fs::remove_file(&bak)?;
        removed = true;
    }
    Ok(removed)
}

/// Reads `settings.json` from `paths` (falling back to `.bak` on corrupt primary), returning
/// [`SettingsDocument::default()`] if absent.
pub fn read_settings_in(paths: &StoragePaths) -> Result<SettingsDocument, WorkspaceError> {
    let path = paths.settings_path();
    match decode_json_with_backup::<SettingsDocument>(&path)? {
        Some((doc, used_backup)) => {
            if used_backup {
                tracing::warn!(
                    path = %path.display(),
                    "recovered settings.json from .bak backup"
                );
            }
            Ok(doc)
        }
        None => Ok(SettingsDocument::default()),
    }
}

/// Normalizes `schema_version`, clamps `audio_master` to `0.0..=1.0`, and writes `settings.json`
/// durably under `paths` with `.bak` preservation.
pub fn write_settings_in(
    paths: &StoragePaths,
    settings: &SettingsDocument,
) -> Result<(PathBuf, SettingsDocument), WorkspaceError> {
    let path = paths.settings_path();
    warn_if_default_app_id(paths);

    let mut out = settings.clone();
    out.schema_version = SCHEMA_VERSION;
    let master = if out.audio_master.is_finite() {
        out.audio_master.clamp(0.0, 1.0)
    } else {
        0.0
    };
    out.audio_master = canonical_zero_f32(master);
    let json = serde_json::to_string_pretty(&out)?;
    write_typed_durable_with_backup::<SettingsDocument>(&path, format!("{json}\n").as_bytes())?;
    Ok((path, out))
}

impl Workspace {
    /// Validates `manifest.application.id` and logs a warning if using `"dev.zulvox.game"`.
    pub fn validate_application_id(&self) -> Result<ApplicationIdValidation, WorkspaceError> {
        let validation =
            validate_application_id(&self.manifest().application.id).map_err(map_storage_error)?;
        if let Some(warning) = validation.warning.as_deref() {
            tracing::warn!(app_id = %validation.id, "{warning}");
        }
        Ok(validation)
    }

    /// Resolves project-scoped development [`StoragePaths`] under `<project_root>/.zulvox/`.
    pub fn dev_storage_paths(&self, profile: Option<&str>) -> Result<StoragePaths, WorkspaceError> {
        StoragePaths::for_dev_project(self.root(), &self.manifest().application.id, profile)
            .map_err(map_storage_error)
    }

    /// Resolves per-user durable [`StoragePaths`] keyed by `manifest.application.id` and `profile`.
    pub fn user_storage_paths(
        &self,
        profile: Option<&str>,
        read_only_content_dir: Option<&Path>,
        cache_dir: Option<&Path>,
    ) -> Result<StoragePaths, WorkspaceError> {
        StoragePaths::resolve(
            &self.manifest().application.id,
            profile,
            read_only_content_dir.unwrap_or_else(|| self.root()),
            cache_dir,
        )
        .map_err(map_storage_error)
    }

    /// Resolves per-user durable [`StoragePaths`] under an explicit `user_data_base` directory.
    pub fn user_storage_paths_with_base(
        &self,
        profile: Option<&str>,
        read_only_content_dir: Option<&Path>,
        cache_dir: Option<&Path>,
        user_data_base: &Path,
    ) -> Result<StoragePaths, WorkspaceError> {
        StoragePaths::resolve_with_user_data_base(
            &self.manifest().application.id,
            profile,
            read_only_content_dir.unwrap_or_else(|| self.root()),
            cache_dir,
            user_data_base,
        )
        .map_err(map_storage_error)
    }

    /// Performs a one-time non-destructive migration of legacy `.zulvox/settings.json` and
    /// `.zulvox/saves/*.save.json` into `target_paths.user_data_dir`, preserving originals and
    /// refusing ambiguous merges.
    pub fn migrate_legacy_user_data(
        &self,
        target_paths: &StoragePaths,
        marker_name: &str,
    ) -> Result<MigrationReport, WorkspaceError> {
        Ok(migrate_legacy_user_data_once(
            &self.meta_dir(),
            &target_paths.user_data_dir,
            marker_name,
        )?)
    }

    fn strings_dir(&self) -> PathBuf {
        self.root.join(STRINGS_DIR)
    }

    fn strings_rel_path(locale: &str) -> Result<String, WorkspaceError> {
        let clean = sanitize_locale(locale)?;
        Ok(format!("{STRINGS_DIR}/{clean}{STRINGS_SUFFIX}"))
    }

    /// Lists all saved slot documents under `.zulvox/saves/*.save.json`, sorted by slot name.
    pub fn list_saves(&self) -> Result<Vec<SaveSlotDocument>, WorkspaceError> {
        let paths = self.dev_storage_paths(None)?;
        list_saves_in(&paths)
    }

    /// Reads a save slot and returns `(document, checksum_valid)` without failing on tamper so
    /// callers can inspect and report checksum mismatches.
    pub fn read_save(&self, slot: &str) -> Result<(SaveSlotDocument, bool), WorkspaceError> {
        let paths = self.dev_storage_paths(None)?;
        read_save_in(&paths, slot)
    }

    /// Normalizes `schema_version`, populates `timestamp_unix_s` if zero, computes and stamps the
    /// SHA-256 checksum, and writes the save slot atomically with `.bak` backup preservation.
    pub fn write_save(
        &self,
        doc: &SaveSlotDocument,
    ) -> Result<(PathBuf, SaveSlotDocument), WorkspaceError> {
        let paths = self.dev_storage_paths(None)?;
        write_save_in(&paths, doc)
    }

    /// Deletes a save slot file (and any `.bak` backup) if present, returning `true` if removed.
    pub fn delete_save(&self, slot: &str) -> Result<bool, WorkspaceError> {
        let paths = self.dev_storage_paths(None)?;
        delete_save_in(&paths, slot)
    }

    /// Reads `.zulvox/settings.json`, recovering from `.bak` on corrupt primary, and returning
    /// [`SettingsDocument::default()`] if absent.
    pub fn read_settings(&self) -> Result<SettingsDocument, WorkspaceError> {
        let paths = self.dev_storage_paths(None)?;
        read_settings_in(&paths)
    }

    /// Normalizes `schema_version`, clamps `audio_master` to `0.0..=1.0`, and writes
    /// `.zulvox/settings.json` atomically with `.bak` backup preservation.
    pub fn write_settings(
        &self,
        settings: &SettingsDocument,
    ) -> Result<(PathBuf, SettingsDocument), WorkspaceError> {
        let paths = self.dev_storage_paths(None)?;
        write_settings_in(&paths, settings)
    }

    /// Lists all locale identifiers present under `strings/<locale>.strings.json`, sorted.
    pub fn list_locales(&self) -> Result<Vec<String>, WorkspaceError> {
        let dir = self.strings_dir();
        if !dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut locales = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file()
                && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                && let Some(locale) = fname.strip_suffix(STRINGS_SUFFIX)
                && is_safe_ident(locale, 16)
            {
                locales.push(locale.to_string());
            }
        }
        locales.sort();
        Ok(locales)
    }

    /// Reads the localization catalog for `locale`.
    pub fn read_strings(&self, locale: &str) -> Result<StringsCatalog, WorkspaceError> {
        let rel = Self::strings_rel_path(locale)?;
        let full = self.root.join(&rel);
        if !full.is_file() {
            return Err(WorkspaceError::InvalidPath(format!(
                "strings catalog not found: {rel}"
            )));
        }
        let raw = fs::read_to_string(&full)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Writes `strings/<locale>.strings.json` atomically as a revertible text revision.
    pub fn write_strings(
        &mut self,
        locale: &str,
        catalog: &StringsCatalog,
        actor: &str,
        summary: &str,
    ) -> Result<String, WorkspaceError> {
        self.write_strings_with_expected(locale, catalog, actor, summary, None)
    }

    pub fn write_strings_with_expected(
        &mut self,
        locale: &str,
        catalog: &StringsCatalog,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<String, WorkspaceError> {
        let rel = Self::strings_rel_path(locale)?;
        let mut out = catalog.clone();
        out.schema_version = SCHEMA_VERSION;
        out.locale = locale.to_string();
        let json = serde_json::to_string_pretty(&out)?;

        let _lock = self.begin_locked_transaction(expected_revision)?;
        let full = self.root.join(&rel);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };

        let mut prev_files = BTreeMap::new();
        prev_files.insert(rel.clone(), prev);
        self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "strings.write".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: rel,
                new_bytes: format!("{json}\n").into_bytes(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_files,
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })
    }

    /// Inserts or updates a single localized string entry, creating the catalog if missing, and
    /// commits the change as a revertible revision.
    pub fn set_string(
        &mut self,
        locale: &str,
        key: &str,
        value: &str,
        actor: &str,
        summary: &str,
    ) -> Result<String, WorkspaceError> {
        self.set_string_with_expected(locale, key, value, actor, summary, None)
    }

    pub fn set_string_with_expected(
        &mut self,
        locale: &str,
        key: &str,
        value: &str,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<String, WorkspaceError> {
        let rel = Self::strings_rel_path(locale)?;
        if key.trim().is_empty() {
            return Err(WorkspaceError::InvalidPath(
                "string key must not be empty".to_string(),
            ));
        }
        let _lock = self.begin_locked_transaction(expected_revision)?;
        let full = self.root.join(&rel);
        let (mut catalog, prev) = if full.is_file() {
            let raw = fs::read_to_string(&full)?;
            let parsed: StringsCatalog = serde_json::from_str(&raw)?;
            (parsed, Some(raw))
        } else {
            (
                StringsCatalog {
                    schema_version: SCHEMA_VERSION,
                    locale: locale.to_string(),
                    entries: BTreeMap::new(),
                },
                None,
            )
        };
        catalog.schema_version = SCHEMA_VERSION;
        catalog.locale = locale.to_string();
        catalog.entries.insert(key.to_string(), value.to_string());
        let json = serde_json::to_string_pretty(&catalog)?;

        let mut prev_files = BTreeMap::new();
        prev_files.insert(rel.clone(), prev);
        self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "strings.write".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: rel,
                new_bytes: format!("{json}\n").into_bytes(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_files,
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })
    }

    /// Audits all locale catalogs against the union of base locale keys and active (or requested)
    /// scene `meta.strings` keys.
    pub fn audit_strings(
        &self,
        scene_path: Option<&str>,
        base_locale: Option<&str>,
    ) -> Result<StringsAuditReport, WorkspaceError> {
        let base = sanitize_locale(base_locale.unwrap_or(DEFAULT_BASE_LOCALE))?;
        let scene = self.read_scene(scene_path)?;
        let locales = self.list_locales()?;

        let mut catalogs = BTreeMap::new();
        for loc in &locales {
            catalogs.insert(loc.clone(), self.read_strings(loc)?);
        }

        let mut expected_keys: BTreeSet<String> = scene.meta.strings.keys().cloned().collect();
        if let Some(base_cat) = catalogs.get(base) {
            expected_keys.extend(base_cat.entries.keys().cloned());
        }

        let mut missing_by_locale = BTreeMap::new();
        let mut extra_by_locale = BTreeMap::new();
        for (loc, cat) in &catalogs {
            let missing: Vec<String> = expected_keys
                .iter()
                .filter(|k| !cat.entries.contains_key(*k))
                .cloned()
                .collect();
            if !missing.is_empty() {
                missing_by_locale.insert(loc.clone(), missing);
            }

            let extra: Vec<String> = cat
                .entries
                .keys()
                .filter(|k| !expected_keys.contains(*k))
                .cloned()
                .collect();
            if !extra.is_empty() {
                extra_by_locale.insert(loc.clone(), extra);
            }
        }

        let ok = missing_by_locale.is_empty();
        Ok(StringsAuditReport {
            base_locale: base.to_string(),
            locales,
            total_keys: expected_keys.len(),
            missing_by_locale,
            extra_by_locale,
            ok,
        })
    }
}
