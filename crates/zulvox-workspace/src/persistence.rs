//! Save slots (`.zulvox/saves/`), user settings (`.zulvox/settings.json`), and localized string
//! catalogs (`strings/<locale>.strings.json`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use zulvox_contract::{
    SCHEMA_VERSION, SaveSlotDocument, SettingsDocument, StringsAuditReport, StringsCatalog,
    canonical_zero_f32,
};

use crate::{Workspace, WorkspaceError, unix_now, write_atomic};

const SAVES_DIR: &str = "saves";
const SAVE_SUFFIX: &str = ".save.json";
const SETTINGS_FILE: &str = "settings.json";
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

impl Workspace {
    fn saves_dir(&self) -> PathBuf {
        self.meta_dir().join(SAVES_DIR)
    }

    fn save_path(&self, slot: &str) -> Result<PathBuf, WorkspaceError> {
        let clean = sanitize_slot(slot)?;
        Ok(self.saves_dir().join(format!("{clean}{SAVE_SUFFIX}")))
    }

    fn settings_path(&self) -> PathBuf {
        self.meta_dir().join(SETTINGS_FILE)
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
        let dir = self.saves_dir();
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
            {
                let raw = fs::read_to_string(&path)?;
                let doc: SaveSlotDocument = serde_json::from_str(&raw)?;
                saves.push(doc);
            }
        }
        saves.sort_by(|a, b| a.slot.cmp(&b.slot));
        Ok(saves)
    }

    /// Reads a save slot and returns `(document, checksum_valid)` without failing on tamper so
    /// callers can inspect and report checksum mismatches.
    pub fn read_save(&self, slot: &str) -> Result<(SaveSlotDocument, bool), WorkspaceError> {
        let path = self.save_path(slot)?;
        if !path.is_file() {
            return Err(WorkspaceError::SaveMissing(slot.to_string()));
        }
        let raw = fs::read_to_string(&path)?;
        let doc: SaveSlotDocument = serde_json::from_str(&raw)?;
        let valid = doc.verify_checksum();
        Ok((doc, valid))
    }

    /// Normalizes `schema_version`, populates `timestamp_unix_s` if zero, computes and stamps the
    /// SHA-256 checksum, and writes the save slot atomically.
    pub fn write_save(
        &self,
        doc: &SaveSlotDocument,
    ) -> Result<(PathBuf, SaveSlotDocument), WorkspaceError> {
        let path = self.save_path(&doc.slot)?;
        let mut out = doc.clone();
        out.schema_version = SCHEMA_VERSION;
        if out.timestamp_unix_s == 0 {
            out.timestamp_unix_s = unix_now();
        }
        out.checksum = out.compute_checksum();
        let json = serde_json::to_string_pretty(&out)?;
        write_atomic(&path, format!("{json}\n").as_bytes())?;
        Ok((path, out))
    }

    /// Deletes a save slot file if present, returning `true` if a file was removed.
    pub fn delete_save(&self, slot: &str) -> Result<bool, WorkspaceError> {
        let path = self.save_path(slot)?;
        if path.is_file() {
            fs::remove_file(&path)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Reads `.zulvox/settings.json`, returning [`SettingsDocument::default()`] if absent.
    pub fn read_settings(&self) -> Result<SettingsDocument, WorkspaceError> {
        let path = self.settings_path();
        if !path.is_file() {
            return Ok(SettingsDocument::default());
        }
        let raw = fs::read_to_string(&path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Normalizes `schema_version`, clamps `audio_master` to `0.0..=1.0`, and writes
    /// `.zulvox/settings.json` atomically.
    pub fn write_settings(
        &self,
        settings: &SettingsDocument,
    ) -> Result<(PathBuf, SettingsDocument), WorkspaceError> {
        let path = self.settings_path();
        let mut out = settings.clone();
        out.schema_version = SCHEMA_VERSION;
        let master = if out.audio_master.is_finite() {
            out.audio_master.clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.audio_master = canonical_zero_f32(master);
        let json = serde_json::to_string_pretty(&out)?;
        write_atomic(&path, format!("{json}\n").as_bytes())?;
        Ok((path, out))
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
        let rel = Self::strings_rel_path(locale)?;
        let mut out = catalog.clone();
        out.schema_version = SCHEMA_VERSION;
        out.locale = locale.to_string();
        let json = serde_json::to_string_pretty(&out)?;
        let full = self.root.join(&rel);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };
        write_atomic(&full, format!("{json}\n").as_bytes())?;

        let mut prev_files = BTreeMap::new();
        prev_files.insert(rel.clone(), prev);
        self.commit_revision(
            actor,
            "strings.write",
            summary.to_string(),
            vec![rel],
            BTreeMap::new(),
            prev_files,
            None,
        )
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
        let rel = Self::strings_rel_path(locale)?;
        if key.trim().is_empty() {
            return Err(WorkspaceError::InvalidPath(
                "string key must not be empty".to_string(),
            ));
        }
        let full = self.root.join(&rel);
        let mut catalog = if full.is_file() {
            self.read_strings(locale)?
        } else {
            StringsCatalog {
                schema_version: SCHEMA_VERSION,
                locale: locale.to_string(),
                entries: BTreeMap::new(),
            }
        };
        catalog.entries.insert(key.to_string(), value.to_string());
        self.write_strings(locale, &catalog, actor, summary)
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
