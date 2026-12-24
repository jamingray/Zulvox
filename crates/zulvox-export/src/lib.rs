//! Deterministic standalone export, ZPAK archive format, web bundling, and matrix orchestration
//! for Zulvox (Milestone 8).

pub mod apple;
pub mod matrix;
pub mod mobile;
pub mod pak;
pub mod signing;
pub mod web;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use zulvox_contract::{StringsCatalog, parse_manifest_json, parse_scene_json};
use zulvox_critic::{validate_scene, validate_scene_ui_with_project};
use zulvox_script::typecheck_project;

pub use apple::{
    export_ios_bundle, export_macos_bundle, has_macho_magic, verify_ios_bundle, verify_macos_bundle,
};
pub use matrix::{
    ExportMatrixReport, MatrixCase, MatrixCaseResult, MatrixTestMode, default_benchmark_cases,
    run_export_matrix,
};
pub use mobile::{export_android_bundle, sanitize_android_package, verify_android_bundle};
pub use pak::{
    PakEntry, PakManifest, PakVerifyReport, ZPAK_FOOTER_LEN, ZPAK_FOOTER_MAGIC,
    ZPAK_FORMAT_VERSION, ZPAK_MAGIC, collect_project_files, embed_pak_into_executable,
    extract_embedded_to_cache, extract_pak_bytes_to_dir, extract_pak_file_to_cache,
    pack_project_to_bytes, pack_project_to_file, read_pak_from_file, verify_pak_file,
};
pub use signing::{
    ChecksumVerifyReport, SigningConfig, SigningPlanReport, SigningStep, SigningToolProbe,
    ToolAvailability, build_signing_plan, execute_signing_plan, generate_release_checksums,
    probe_signing_tools, verify_release_checksums,
};
pub use web::{build_zulvox_core_wasm, export_web_bundle, webgpu_wgsl_shaders};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Supported standalone export target platforms.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ExportTarget {
    Windows,
    Linux,
    Macos,
    Android,
    Ios,
    Web,
}

impl ExportTarget {
    /// Returns the lowercase target identifier string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Linux => "linux",
            Self::Macos => "macos",
            Self::Android => "android",
            Self::Ios => "ios",
            Self::Web => "web",
        }
    }
}

/// Build profile used when packaging a standalone export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ExportProfile {
    Debug,
    Release,
}

impl ExportProfile {
    /// Returns the lowercase Cargo profile directory name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Release => "release",
        }
    }
}

/// Errors produced by standalone export, `.zpak` verification, or bundling.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("export preflight failed: {0}")]
    PreflightFailed(String),
    #[error("ZPAK archive corrupted: {0}")]
    PakCorrupted(String),
    #[error("unsupported export target: {0}")]
    UnsupportedTarget(String),
}

/// Configuration for [`export_project`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ExportConfig {
    pub project_root: PathBuf,
    pub target: ExportTarget,
    pub out_dir: PathBuf,
    pub profile: ExportProfile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_bin: Option<PathBuf>,
    #[serde(default)]
    pub require_tsc: bool,
    #[serde(default)]
    pub skip_validation: bool,
}

/// Validation gate summary executed before packaging an export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ExportPreflightReport {
    pub ok: bool,
    pub validation_errors: usize,
    pub ui_errors: usize,
    pub typecheck_ok: bool,
    pub strings_ok: bool,
    #[serde(default)]
    pub messages: Vec<String>,
}

/// Per-export-target runtime feature parity matrix stored in `export-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ExportTargetParity {
    pub renderer: String,
    pub physics_rapier: bool,
    pub quickjs_scripts: bool,
    pub scene_ui_overlay: bool,
    pub ui_click_actions: bool,
    pub builtin_graphics_overlay: bool,
    pub audio: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Returns the canonical runtime feature parity descriptor for `target`.
pub fn target_feature_parity(target: ExportTarget) -> ExportTargetParity {
    match target {
        ExportTarget::Windows | ExportTarget::Linux | ExportTarget::Macos => ExportTargetParity {
            renderer: "Native wgpu (DX12 / Vulkan / Metal)".to_string(),
            physics_rapier: true,
            quickjs_scripts: true,
            scene_ui_overlay: true,
            ui_click_actions: true,
            builtin_graphics_overlay: true,
            audio: "cpal + symphonia".to_string(),
            notes: vec![
                "Full runtime parity with editor/player: QuickJS gameplay scripts, Rapier physics, SceneDocument.ui overlays, ui-click actions, and built-in Graphics Settings modal.".to_string(),
            ],
        },
        ExportTarget::Android | ExportTarget::Ios => ExportTargetParity {
            renderer: "Native wgpu (Vulkan / Metal scaffold)".to_string(),
            physics_rapier: true,
            quickjs_scripts: true,
            scene_ui_overlay: true,
            ui_click_actions: true,
            builtin_graphics_overlay: true,
            audio: "cpal + symphonia".to_string(),
            notes: vec![
                "Emits Gradle (Android) or XcodeGen (iOS) packaging scaffold targeting the native Zulvox runtime.".to_string(),
            ],
        },
        ExportTarget::Web => ExportTargetParity {
            renderer: "WebGPU / WebGL2 / Canvas2D".to_string(),
            physics_rapier: false,
            quickjs_scripts: true,
            scene_ui_overlay: true,
            ui_click_actions: true,
            builtin_graphics_overlay: false,
            audio: "Web Audio API".to_string(),
            notes: vec![
                "v2.5.0 WebGPU/WebGL2 bundle includes transpiled TypeScript gameplay scripts, deterministic JS/WASM controller & AABB physics parity, timeline sequences, SceneDocument.ui overlay with 9-slice borders & live widget dispatch, and Web Audio DSP zone filtering.".to_string(),
            ],
        },
    }
}

/// Report describing a completed standalone export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ExportReport {
    pub ok: bool,
    pub target: ExportTarget,
    pub profile: ExportProfile,
    pub project_name: String,
    pub slug: String,
    pub out_dir: String,
    pub primary_artifact: String,
    pub native_binary_embedded: bool,
    pub archive_sha256: String,
    pub entry_count: usize,
    pub total_bytes: u64,
    #[serde(default)]
    pub artifacts: Vec<String>,
    pub preflight: ExportPreflightReport,
    pub feature_parity: ExportTargetParity,
}

/// Converts a project name into a deterministic lowercase filesystem slug.
pub fn slugify_name(name: &str) -> String {
    zulvox_contract::manifest::slugify(name)
}

fn check_strings_consistency(project_root: &Path, messages: &mut Vec<String>) -> bool {
    let strings_dir = project_root.join("strings");
    if !strings_dir.is_dir() {
        return true;
    }

    let entries = match fs::read_dir(&strings_dir) {
        Ok(e) => e,
        Err(err) => {
            messages.push(format!("failed to read strings directory: {err}"));
            return false;
        }
    };

    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("json") {
            paths.push(p);
        }
    }
    paths.sort();

    let mut catalogs: BTreeMap<String, StringsCatalog> = BTreeMap::new();
    let mut ok = true;
    for path in paths {
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                messages.push(format!(
                    "failed to read strings catalog {}: {err}",
                    path.display()
                ));
                ok = false;
                continue;
            }
        };
        match serde_json::from_str::<StringsCatalog>(&raw) {
            Ok(cat) => {
                catalogs.insert(cat.locale.clone(), cat);
            }
            Err(err) => {
                messages.push(format!("invalid strings catalog {}: {err}", path.display()));
                ok = false;
            }
        }
    }

    if catalogs.len() <= 1 {
        return ok;
    }

    let base_locale = if catalogs.contains_key("en") {
        "en".to_string()
    } else {
        catalogs.keys().next().cloned().unwrap_or_default()
    };
    let Some(base_keys) = catalogs
        .get(&base_locale)
        .map(|c| c.entries.keys().cloned().collect::<BTreeSet<_>>())
    else {
        return ok;
    };

    for (locale, cat) in &catalogs {
        if locale == &base_locale {
            continue;
        }
        let keys: BTreeSet<String> = cat.entries.keys().cloned().collect();
        let missing: Vec<_> = base_keys.difference(&keys).cloned().collect();
        if !missing.is_empty() {
            messages.push(format!(
                "locale '{locale}' missing keys relative to '{base_locale}': {}",
                missing.join(", ")
            ));
            ok = false;
        }
    }

    ok
}

/// Runs scene static validation, UI critic validation, TypeScript typecheck, and strings audit.
pub fn run_preflight(project_root: &Path, require_tsc: bool) -> ExportPreflightReport {
    let mut messages = Vec::new();
    let mut validation_errors = 0usize;
    let mut ui_errors = 0usize;

    let manifest_path = project_root.join("zulvox.project.json");
    let manifest_opt = match fs::read_to_string(&manifest_path) {
        Ok(raw) => match parse_manifest_json(&raw) {
            Ok(m) => Some(m),
            Err(err) => {
                validation_errors += 1;
                messages.push(format!("invalid zulvox.project.json: {err}"));
                None
            }
        },
        Err(err) => {
            validation_errors += 1;
            messages.push(format!("missing zulvox.project.json: {err}"));
            None
        }
    };

    if let Some(ref manifest) = manifest_opt {
        let scene_path = project_root.join(&manifest.startup_scene);
        match fs::read_to_string(&scene_path) {
            Ok(raw) => match parse_scene_json(&raw) {
                Ok(scene) => {
                    let scene_report = validate_scene(&scene, Some(project_root), Some(manifest));
                    validation_errors += scene_report.errors;
                    for f in scene_report.findings {
                        if f.severity == zulvox_contract::RuleSeverity::Error {
                            messages.push(f.message);
                        }
                    }

                    let ui_report = validate_scene_ui_with_project(
                        &scene,
                        Some(manifest),
                        Some(project_root),
                        &BTreeMap::new(),
                        None,
                    );
                    ui_errors += ui_report.errors;
                    for f in ui_report.findings {
                        if f.severity == zulvox_contract::RuleSeverity::Error {
                            messages.push(f.message);
                        }
                    }
                }
                Err(err) => {
                    validation_errors += 1;
                    messages.push(format!(
                        "invalid startup scene '{}': {err}",
                        manifest.startup_scene
                    ));
                }
            },
            Err(err) => {
                validation_errors += 1;
                messages.push(format!(
                    "missing startup scene '{}': {err}",
                    manifest.startup_scene
                ));
            }
        }
    }

    let tc = typecheck_project(project_root, require_tsc);
    let typecheck_ok = tc.ok;
    if !typecheck_ok {
        for d in tc.diagnostics {
            if d.severity == "error" {
                messages.push(format!(
                    "{}:{}:{}: {} {}",
                    d.file, d.line, d.col, d.code, d.message
                ));
            }
        }
    }

    let strings_ok = check_strings_consistency(project_root, &mut messages);
    let ok = validation_errors == 0 && ui_errors == 0 && typecheck_ok && strings_ok;

    ExportPreflightReport {
        ok,
        validation_errors,
        ui_errors,
        typecheck_ok,
        strings_ok,
        messages,
    }
}

fn has_elf_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"\x7fELF"
}

/// Resolves the prebuilt `zulvox-player` binary for `target` and `profile`.
///
/// For `Linux`, only candidates with a valid `\x7fELF` header are returned.
pub fn resolve_player_binary(
    target: ExportTarget,
    profile: ExportProfile,
    explicit: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if !p.is_file() {
            return None;
        }
        return match target {
            ExportTarget::Windows => Some(p.to_path_buf()),
            ExportTarget::Linux => has_elf_magic(p).then(|| p.to_path_buf()),
            ExportTarget::Macos => has_macho_magic(p).then(|| p.to_path_buf()),
            ExportTarget::Android | ExportTarget::Ios | ExportTarget::Web => None,
        };
    }

    let prof = profile.as_str();
    let mut candidates = Vec::new();
    match target {
        ExportTarget::Windows => {
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                candidates.push(dir.join("zulvox-player.exe"));
                if let Some(parent) = dir.parent() {
                    candidates.push(parent.join("zulvox-player.exe"));
                }
            }
            candidates.push(PathBuf::from("target").join(prof).join("zulvox-player.exe"));
            candidates.push(
                PathBuf::from("target")
                    .join("debug")
                    .join("zulvox-player.exe"),
            );
            candidates.push(
                PathBuf::from("target")
                    .join("release")
                    .join("zulvox-player.exe"),
            );
            candidates.into_iter().find(|p| p.is_file())
        }
        ExportTarget::Linux => {
            candidates.push(
                PathBuf::from("target")
                    .join("x86_64-unknown-linux-gnu")
                    .join(prof)
                    .join("zulvox-player"),
            );
            candidates.push(
                PathBuf::from("/tmp/zulvox-linux-target")
                    .join(prof)
                    .join("zulvox-player"),
            );
            candidates.push(PathBuf::from("target").join(prof).join("zulvox-player"));
            candidates
                .into_iter()
                .find(|p| p.is_file() && has_elf_magic(p))
        }
        ExportTarget::Macos => {
            candidates.push(
                PathBuf::from("target")
                    .join("universal-apple-darwin")
                    .join(prof)
                    .join("zulvox-player"),
            );
            candidates.push(
                PathBuf::from("target")
                    .join("aarch64-apple-darwin")
                    .join(prof)
                    .join("zulvox-player"),
            );
            candidates.push(
                PathBuf::from("target")
                    .join("x86_64-apple-darwin")
                    .join(prof)
                    .join("zulvox-player"),
            );
            candidates
                .into_iter()
                .find(|p| p.is_file() && has_macho_magic(p))
        }
        ExportTarget::Android | ExportTarget::Ios | ExportTarget::Web => None,
    }
}

fn render_build_linux_sh(slug: &str) -> String {
    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
SLUG="{slug}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${{ZULVOX_REPO:-$(pwd)}}"
cargo build --release -p zulvox-player --manifest-path "$REPO_ROOT/Cargo.toml"
PLAYER_BIN="$REPO_ROOT/target/release/zulvox-player"
OUT_BIN="$SCRIPT_DIR/$SLUG"
cat "$PLAYER_BIN" "$SCRIPT_DIR/$SLUG.zpak" > "$OUT_BIN"
chmod +x "$OUT_BIN"
echo "Built Linux standalone executable: $OUT_BIN"
"#
    )
}

fn render_run_linux_sh(slug: &str) -> String {
    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$SCRIPT_DIR/{slug}" ]; then
  exec "$SCRIPT_DIR/{slug}" "$@"
fi
exec zulvox-player --pak "$SCRIPT_DIR/{slug}.zpak" "$@"
"#
    )
}

fn render_dockerfile_linux(slug: &str) -> String {
    format!(
        r#"FROM rust:1.85-bookworm AS builder
WORKDIR /src
COPY . .
RUN cargo build --release -p zulvox-player

FROM debian:bookworm-slim
WORKDIR /game
COPY --from=builder /src/target/release/zulvox-player /usr/local/bin/zulvox-player
COPY {slug}.zpak /game/{slug}.zpak
COPY run-linux.sh /game/run-linux.sh
RUN chmod +x /game/run-linux.sh
ENTRYPOINT ["/game/run-linux.sh"]
"#
    )
}

fn write_exec_script(path: &Path, content: &str) -> Result<(), ExportError> {
    fs::write(path, content)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(())
}

fn sum_artifact_bytes(out_dir: &Path, artifacts: &[String]) -> u64 {
    artifacts
        .iter()
        .filter_map(|rel| fs::metadata(out_dir.join(rel)).ok().map(|m| m.len()))
        .sum()
}

/// Runs preflight checks, packs a deterministic `.zpak`, and emits the target standalone output.
pub fn export_project(cfg: &ExportConfig) -> Result<ExportReport, ExportError> {
    let preflight = if cfg.skip_validation {
        ExportPreflightReport {
            ok: true,
            validation_errors: 0,
            ui_errors: 0,
            typecheck_ok: true,
            strings_ok: true,
            messages: vec!["preflight skipped via skipValidation=true".to_string()],
        }
    } else {
        let pf = run_preflight(&cfg.project_root, cfg.require_tsc);
        if !pf.ok {
            return Err(ExportError::PreflightFailed(pf.messages.join("; ")));
        }
        pf
    };

    let (pak_bytes, pak_manifest) = pack_project_to_bytes(&cfg.project_root)?;
    let slug = slugify_name(&pak_manifest.project_name);
    let project_manifest = fs::read_to_string(cfg.project_root.join("zulvox.project.json"))
        .ok()
        .and_then(|raw| parse_manifest_json(&raw).ok());
    fs::create_dir_all(&cfg.out_dir)?;

    let mut artifacts = Vec::new();
    let (primary_artifact, native_binary_embedded) = match cfg.target {
        ExportTarget::Windows => {
            let player = resolve_player_binary(
                ExportTarget::Windows,
                cfg.profile,
                cfg.player_bin.as_deref(),
            )
            .ok_or_else(|| {
                ExportError::UnsupportedTarget(
                    "zulvox-player.exe not found; build `cargo build -p zulvox-player` or pass --player-bin".to_string(),
                )
            })?;
            let exe_name = format!("{slug}.exe");
            let out_exe = cfg.out_dir.join(&exe_name);
            embed_pak_into_executable(&player, &pak_bytes, &out_exe)?;
            let vr = verify_pak_file(&out_exe);
            if !vr.ok {
                return Err(ExportError::PakCorrupted(vr.errors.join("; ")));
            }
            artifacts.push(exe_name);
            (out_exe.to_string_lossy().into_owned(), true)
        }
        ExportTarget::Linux => {
            if let Some(elf_player) =
                resolve_player_binary(ExportTarget::Linux, cfg.profile, cfg.player_bin.as_deref())
            {
                let out_bin = cfg.out_dir.join(&slug);
                embed_pak_into_executable(&elf_player, &pak_bytes, &out_bin)?;
                let vr = verify_pak_file(&out_bin);
                if !vr.ok {
                    return Err(ExportError::PakCorrupted(vr.errors.join("; ")));
                }
                artifacts.push(slug.clone());
                (out_bin.to_string_lossy().into_owned(), true)
            } else {
                let pak_name = format!("{slug}.zpak");
                let out_pak = cfg.out_dir.join(&pak_name);
                fs::write(&out_pak, &pak_bytes)?;
                let vr = verify_pak_file(&out_pak);
                if !vr.ok {
                    return Err(ExportError::PakCorrupted(vr.errors.join("; ")));
                }
                write_exec_script(
                    &cfg.out_dir.join("build-linux.sh"),
                    &render_build_linux_sh(&slug),
                )?;
                write_exec_script(
                    &cfg.out_dir.join("run-linux.sh"),
                    &render_run_linux_sh(&slug),
                )?;
                fs::write(
                    cfg.out_dir.join("Dockerfile.linux"),
                    render_dockerfile_linux(&slug),
                )?;
                artifacts.extend([
                    pak_name,
                    "build-linux.sh".to_string(),
                    "run-linux.sh".to_string(),
                    "Dockerfile.linux".to_string(),
                ]);
                (out_pak.to_string_lossy().into_owned(), false)
            }
        }
        ExportTarget::Macos => {
            let macho =
                resolve_player_binary(ExportTarget::Macos, cfg.profile, cfg.player_bin.as_deref());
            let (primary, embedded, mac_artifacts) = export_macos_bundle(
                project_manifest.as_ref(),
                &cfg.out_dir,
                &slug,
                &pak_bytes,
                &pak_manifest,
                macho.as_deref(),
            )?;
            artifacts.extend(mac_artifacts);
            (primary, embedded)
        }
        ExportTarget::Android => {
            let (primary, android_artifacts) = export_android_bundle(
                project_manifest.as_ref(),
                &cfg.out_dir,
                &slug,
                &pak_bytes,
                &pak_manifest,
            )?;
            artifacts.extend(android_artifacts);
            (primary, false)
        }
        ExportTarget::Ios => {
            let (primary, ios_artifacts) = export_ios_bundle(
                project_manifest.as_ref(),
                &cfg.out_dir,
                &slug,
                &pak_bytes,
                &pak_manifest,
            )?;
            artifacts.extend(ios_artifacts);
            (primary, false)
        }
        ExportTarget::Web => {
            let web_artifacts =
                export_web_bundle(&cfg.project_root, &cfg.out_dir, &pak_bytes, &pak_manifest)?;
            artifacts.extend(web_artifacts);
            (
                cfg.out_dir
                    .join("index.html")
                    .to_string_lossy()
                    .into_owned(),
                false,
            )
        }
    };

    let _ = generate_release_checksums(&cfg.out_dir)?;
    artifacts.push("SHA256SUMS.txt".to_string());
    artifacts.sort();
    let total_bytes = sum_artifact_bytes(&cfg.out_dir, &artifacts);
    let mut report = ExportReport {
        ok: true,
        target: cfg.target,
        profile: cfg.profile,
        project_name: pak_manifest.project_name,
        slug,
        out_dir: cfg.out_dir.to_string_lossy().into_owned(),
        primary_artifact,
        native_binary_embedded,
        archive_sha256: pak_manifest.archive_sha256,
        entry_count: pak_manifest.entry_count,
        total_bytes,
        artifacts,
        preflight,
        feature_parity: target_feature_parity(cfg.target),
    };
    report.artifacts.push("export-manifest.json".to_string());
    report.artifacts.sort();
    let manifest_bytes = serde_json::to_vec_pretty(&report)?;
    fs::write(cfg.out_dir.join("export-manifest.json"), manifest_bytes)?;
    Ok(report)
}

/// Verifies an exported Web, macOS, Android, iOS, Windows/Linux bundle directory,
/// or standalone `.zpak`/executable.
pub fn verify_export_target(path: &Path) -> Result<Value, ExportError> {
    if path.is_dir() && path.join("selftest-web.mjs").is_file() {
        let mut cmd = Command::new("node");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd.arg("selftest-web.mjs").current_dir(path);
        let out = cmd.output()?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut parsed: Value = serde_json::from_str(stdout.trim())?;
        if path.join("SHA256SUMS.txt").is_file() {
            let cs = verify_release_checksums(path);
            parsed["checksumsValid"] = Value::Bool(cs.ok);
            if !cs.ok {
                parsed["ok"] = Value::Bool(false);
                if let Some(errs) = parsed.get_mut("errors").and_then(|v| v.as_array_mut()) {
                    for e in cs.errors {
                        errs.push(Value::String(e));
                    }
                }
            }
        }
        return Ok(parsed);
    }

    if path.is_dir() && path.join("index.html").is_file() {
        let pak_path = path.join("game.zpak");
        if !pak_path.is_file() {
            return Err(ExportError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "web export directory '{}' contains index.html but is missing selftest-web.mjs and game.zpak",
                    path.display()
                ),
            )));
        }
        let report = verify_pak_file(&pak_path);
        let mut errors = report.errors.clone();
        let checksums_valid = if path.join("SHA256SUMS.txt").is_file() {
            let cs = verify_release_checksums(path);
            if !cs.ok {
                errors.extend(cs.errors);
            }
            cs.ok
        } else {
            true
        };
        let ok = report.ok && checksums_valid && errors.is_empty();
        let mut val = serde_json::to_value(&report)?;
        val["ok"] = Value::Bool(ok);
        val["type"] = Value::String("web".to_string());
        val["bundleDir"] = Value::String(path.to_string_lossy().into_owned());
        val["artifactPath"] = Value::String(pak_path.to_string_lossy().into_owned());
        val["pakValid"] = Value::Bool(report.ok);
        val["checksumsValid"] = Value::Bool(checksums_valid);
        val["errors"] = serde_json::to_value(errors)?;
        return Ok(val);
    }

    if path.is_dir()
        && (path.extension().and_then(|e| e.to_str()) == Some("app")
            || fs::read_dir(path).is_ok_and(|mut d| {
                d.any(|e| {
                    e.ok().is_some_and(|en| {
                        en.path().extension().and_then(|x| x.to_str()) == Some("app")
                    })
                })
            }))
    {
        return Ok(verify_macos_bundle(path));
    }

    if path.is_dir()
        && path.join("app/build.gradle.kts").is_file()
        && path.join("app/src/main/AndroidManifest.xml").is_file()
    {
        return Ok(verify_android_bundle(path));
    }

    if path.is_dir() && path.join("project.yml").is_file() && path.join("Info.plist").is_file() {
        return Ok(verify_ios_bundle(path));
    }

    if path.is_dir() {
        return verify_native_or_pak_dir(path);
    }

    let report = verify_pak_file(path);
    Ok(serde_json::to_value(report)?)
}

fn has_zpak_footer(path: &Path) -> bool {
    use std::io::{Seek, SeekFrom};
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let Ok(len) = f.metadata().map(|m| m.len()) else {
        return false;
    };
    if len < ZPAK_FOOTER_LEN as u64 {
        return false;
    }
    if f.seek(SeekFrom::End(-(ZPAK_FOOTER_LEN as i64))).is_err() {
        return false;
    }
    let mut footer = [0u8; ZPAK_FOOTER_LEN];
    f.read_exact(&mut footer).is_ok() && &footer[16..24] == ZPAK_FOOTER_MAGIC
}

fn is_ignored_manifest_artifact(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "sha256sums.txt" | "export-manifest.json" | "signing-manifest.json" | "dockerfile.linux"
    ) {
        return true;
    }
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some(
            "sh" | "ps1"
                | "txt"
                | "json"
                | "md"
                | "yml"
                | "yaml"
                | "plist"
                | "mjs"
                | "js"
                | "css"
                | "html"
                | "wasm"
        )
    )
}

fn is_candidate_bundle_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let ext_lower = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext_lower.as_deref() {
        Some("exe" | "zpak") => true,
        None => has_elf_magic(path) || has_zpak_footer(path),
        _ => false,
    }
}

fn resolve_manifest_artifact_path(dir: &Path, raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = Path::new(trimmed);
    if p.is_relative() {
        let joined = dir.join(p);
        if joined.is_file() {
            return Some(joined);
        }
    }
    if let Some(name) = p.file_name() {
        let in_dir = dir.join(name);
        if in_dir.is_file() {
            return Some(in_dir);
        }
    }
    None
}

fn ambiguous_dir_error(dir: &Path, candidates: &[PathBuf]) -> ExportError {
    let names: Vec<String> = candidates
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
        .collect();
    ExportError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!(
            "ambiguous export directory '{}': found multiple candidate artifacts ({}); pass the specific .exe or .zpak file path directly",
            dir.display(),
            names.join(", ")
        ),
    ))
}

fn resolve_bundle_artifact_in_dir(dir: &Path) -> Result<(PathBuf, Option<String>), ExportError> {
    let mut target_hint: Option<String> = None;
    let manifest_path = dir.join("export-manifest.json");
    if manifest_path.is_file() {
        let raw = fs::read_to_string(&manifest_path)?;
        let val: Value = serde_json::from_str(&raw)?;
        target_hint = val
            .get("target")
            .and_then(|v| v.as_str())
            .map(|s| s.to_ascii_lowercase());

        for key in ["primaryArtifact", "primaryOutput", "entrypoint"] {
            if let Some(raw_entry) = val.get(key).and_then(|v| v.as_str())
                && !raw_entry.trim().is_empty()
            {
                if let Some(resolved) = resolve_manifest_artifact_path(dir, raw_entry) {
                    return Ok((resolved, target_hint));
                }
                let display_name = Path::new(raw_entry)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(raw_entry);
                return Err(ExportError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "export-manifest.json ({key}) references missing artifact '{display_name}' in '{}'; pass the .exe or .zpak file path directly",
                        dir.display()
                    ),
                )));
            }
        }

        if let Some(arr) = val.get("artifacts").and_then(|v| v.as_array()) {
            let mut from_artifacts = Vec::new();
            for item in arr {
                let Some(rel) = item.as_str() else {
                    continue;
                };
                if is_ignored_manifest_artifact(rel) {
                    continue;
                }
                if let Some(cand) = resolve_manifest_artifact_path(dir, rel)
                    && is_candidate_bundle_file(&cand)
                    && !from_artifacts.contains(&cand)
                {
                    from_artifacts.push(cand);
                }
            }
            if from_artifacts.len() == 1 {
                return Ok((from_artifacts.pop().expect("single artifact"), target_hint));
            }
            if from_artifacts.len() > 1 {
                return Err(ambiguous_dir_error(dir, &from_artifacts));
            }
        }

        if let Some(slug) = val.get("slug").and_then(|v| v.as_str())
            && !slug.trim().is_empty()
        {
            let mut slug_matches = Vec::new();
            for name in [
                format!("{slug}.exe"),
                slug.to_string(),
                format!("{slug}.zpak"),
            ] {
                let p = dir.join(&name);
                if p.is_file() && !slug_matches.contains(&p) {
                    slug_matches.push(p);
                }
            }
            if slug_matches.len() == 1 {
                return Ok((slug_matches.pop().expect("single slug match"), target_hint));
            }
            if slug_matches.len() > 1 {
                return Err(ambiguous_dir_error(dir, &slug_matches));
            }
        }
    }

    let mut candidates = Vec::new();
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if is_candidate_bundle_file(&p) {
            candidates.push(p);
        }
    }
    candidates.sort();
    candidates.dedup();

    match candidates.len() {
        1 => Ok((candidates.pop().expect("single candidate"), target_hint)),
        0 => Err(ExportError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "no exported executable (.exe / ELF) or .zpak archive found in directory '{}'; pass the exported .exe or .zpak file path directly",
                dir.display()
            ),
        ))),
        _ => Err(ambiguous_dir_error(dir, &candidates)),
    }
}

fn verify_native_or_pak_dir(dir: &Path) -> Result<Value, ExportError> {
    let (bin_path, target_hint) = resolve_bundle_artifact_in_dir(dir)?;
    let report = verify_pak_file(&bin_path);
    let mut errors = report.errors.clone();

    let checksums_valid = if dir.join("SHA256SUMS.txt").is_file() {
        let cs = verify_release_checksums(dir);
        if !cs.ok {
            errors.extend(cs.errors);
        }
        cs.ok
    } else {
        true
    };

    let ok = report.ok && checksums_valid && errors.is_empty();
    let bundle_type = match target_hint.as_deref() {
        Some("windows") => "windows",
        Some("linux") => "linux",
        _ => {
            let ext = bin_path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase());
            match ext.as_deref() {
                Some("exe") => "windows",
                Some("zpak") => "zpak",
                _ if has_elf_magic(&bin_path) => "linux",
                _ => "native",
            }
        }
    };

    let mut val = serde_json::to_value(&report)?;
    val["ok"] = Value::Bool(ok);
    val["type"] = Value::String(bundle_type.to_string());
    val["bundleDir"] = Value::String(dir.to_string_lossy().into_owned());
    val["artifactPath"] = Value::String(bin_path.to_string_lossy().into_owned());
    val["pakValid"] = Value::Bool(report.ok);
    val["checksumsValid"] = Value::Bool(checksums_valid);
    val["errors"] = serde_json::to_value(errors)?;
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use uuid::Uuid;
    use zulvox_contract::{ProjectTemplate, generate_template};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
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

    fn create_minimal_project(root: &Path, name: &str) {
        let generated = generate_template(ProjectTemplate::ThreeDStarter, name);
        fs::create_dir_all(root.join("scenes")).unwrap();
        fs::create_dir_all(root.join("scripts")).unwrap();
        fs::write(
            root.join("zulvox.project.json"),
            serde_json::to_string_pretty(&generated.manifest).unwrap(),
        )
        .unwrap();
        fs::write(
            root.join(&generated.manifest.startup_scene),
            serde_json::to_string_pretty(&generated.scene).unwrap(),
        )
        .unwrap();
        fs::write(
            root.join("scripts/main.ts"),
            "export function update(_dt: number): void {}\n",
        )
        .unwrap();
    }

    fn create_stub_player(path: &Path) {
        fs::write(path, b"MZ\x90\x00FAKE_WINDOWS_PLAYER_EXE_STUB").unwrap();
    }

    #[test]
    fn verify_export_target_windows_dir_with_manifest_and_checksums() {
        let tmp = TempDir::new("zulvox-win-verify");
        let proj = tmp.path().join("proj");
        create_minimal_project(&proj, "Aether Demo");

        let stub_player = tmp.path().join("zulvox-player.exe");
        create_stub_player(&stub_player);

        let out_dir = tmp.path().join("exports").join("windows");
        let report = export_project(&ExportConfig {
            project_root: proj,
            target: ExportTarget::Windows,
            out_dir: out_dir.clone(),
            profile: ExportProfile::Release,
            player_bin: Some(stub_player),
            require_tsc: false,
            skip_validation: true,
        })
        .expect("windows export with stub player");

        assert!(report.ok);
        assert!(out_dir.join("aether-demo.exe").is_file());
        assert!(out_dir.join("export-manifest.json").is_file());
        assert!(out_dir.join("SHA256SUMS.txt").is_file());

        let verified = verify_export_target(&out_dir).expect("verify windows export directory");
        assert_eq!(verified["ok"], true, "verified={verified}");
        assert_eq!(verified["type"], "windows");
        assert_eq!(verified["pakValid"], true);
        assert_eq!(verified["checksumsValid"], true);
        assert_eq!(verified["embedded"], true);
        assert_eq!(verified["archiveSha256"], report.archive_sha256);

        // Moving/copying the directory still resolves the local .exe inside the directory.
        let moved_dir = tmp.path().join("exports").join("windows-moved");
        fs::create_dir_all(&moved_dir).unwrap();
        for name in ["aether-demo.exe", "export-manifest.json", "SHA256SUMS.txt"] {
            fs::copy(out_dir.join(name), moved_dir.join(name)).unwrap();
        }
        let verified_moved =
            verify_export_target(&moved_dir).expect("verify moved windows export directory");
        assert_eq!(
            verified_moved["ok"], true,
            "verified_moved={verified_moved}"
        );
        assert_eq!(
            PathBuf::from(verified_moved["artifactPath"].as_str().unwrap()),
            moved_dir.join("aether-demo.exe")
        );

        // Tampering the embedded ZPAK in the moved copy fails both pakValid and checksumsValid.
        let moved_exe = moved_dir.join("aether-demo.exe");
        let mut exe_bytes = fs::read(&moved_exe).unwrap();
        let tamper_idx = exe_bytes.len() - ZPAK_FOOTER_LEN - 1;
        exe_bytes[tamper_idx] ^= 0x5A;
        fs::write(&moved_exe, exe_bytes).unwrap();

        let tampered =
            verify_export_target(&moved_dir).expect("verify tampered windows export directory");
        assert_eq!(tampered["ok"], false, "tampered={tampered}");
        assert_eq!(tampered["pakValid"], false);
        assert_eq!(tampered["checksumsValid"], false);
    }

    #[test]
    fn verify_export_target_windows_dir_without_manifest_and_with_entrypoint() {
        let tmp = TempDir::new("zulvox-win-scan");
        let proj = tmp.path().join("proj");
        create_minimal_project(&proj, "Scan Demo");

        let (pak_bytes, manifest) = pack_project_to_bytes(&proj).unwrap();
        let stub_player = tmp.path().join("zulvox-player.exe");
        create_stub_player(&stub_player);

        // Directory with a single .exe and no export-manifest.json.
        let scan_dir = tmp.path().join("scan-only");
        fs::create_dir_all(&scan_dir).unwrap();
        embed_pak_into_executable(&stub_player, &pak_bytes, &scan_dir.join("scan-demo.exe"))
            .unwrap();

        let verified = verify_export_target(&scan_dir).expect("scan single .exe in dir");
        assert_eq!(verified["ok"], true, "verified={verified}");
        assert_eq!(verified["type"], "windows");
        assert_eq!(verified["pakValid"], true);
        assert_eq!(verified["checksumsValid"], true);
        assert_eq!(verified["archiveSha256"], manifest.archive_sha256);

        // Directory with two .exe files disambiguated via export-manifest.json entrypoint.
        let disambig_dir = tmp.path().join("disambig");
        fs::create_dir_all(&disambig_dir).unwrap();
        embed_pak_into_executable(&stub_player, &pak_bytes, &disambig_dir.join("game.exe"))
            .unwrap();
        fs::write(disambig_dir.join("helper.exe"), b"MZ_HELPER").unwrap();
        fs::write(
            disambig_dir.join("export-manifest.json"),
            serde_json::to_vec_pretty(&json!({
                "target": "windows",
                "entrypoint": "game.exe"
            }))
            .unwrap(),
        )
        .unwrap();

        let verified_entry =
            verify_export_target(&disambig_dir).expect("disambiguate via entrypoint");
        assert_eq!(
            verified_entry["ok"], true,
            "verified_entry={verified_entry}"
        );
        assert_eq!(verified_entry["type"], "windows");
        assert_eq!(verified_entry["pakValid"], true);

        // Linux ELF binary (no extension) in a directory without manifest.
        let linux_elf_dir = tmp.path().join("linux-elf-dir");
        fs::create_dir_all(&linux_elf_dir).unwrap();
        let elf_stub = tmp.path().join("zulvox-player-elf");
        fs::write(&elf_stub, b"\x7fELF\x02\x01\x01\x00FAKE_LINUX_ELF").unwrap();
        embed_pak_into_executable(&elf_stub, &pak_bytes, &linux_elf_dir.join("scan-demo")).unwrap();
        let verified_elf = verify_export_target(&linux_elf_dir).expect("scan ELF binary in dir");
        assert_eq!(verified_elf["ok"], true, "verified_elf={verified_elf}");
        assert_eq!(verified_elf["type"], "linux");
        assert_eq!(verified_elf["pakValid"], true);

        // Standalone .zpak in a directory without manifest.
        let zpak_dir = tmp.path().join("zpak-dir");
        fs::create_dir_all(&zpak_dir).unwrap();
        fs::write(zpak_dir.join("scan-demo.zpak"), &pak_bytes).unwrap();
        let verified_zpak = verify_export_target(&zpak_dir).expect("scan .zpak in dir");
        assert_eq!(verified_zpak["ok"], true, "verified_zpak={verified_zpak}");
        assert_eq!(verified_zpak["type"], "zpak");
        assert_eq!(verified_zpak["pakValid"], true);
    }

    #[test]
    fn verify_export_target_dir_missing_and_ambiguous_errors() {
        let tmp = TempDir::new("zulvox-win-errors");

        // Empty / missing executable directory.
        let empty_dir = tmp.path().join("empty-export");
        fs::create_dir_all(&empty_dir).unwrap();
        fs::write(empty_dir.join("README.txt"), "not an export").unwrap();
        let err_empty = verify_export_target(&empty_dir)
            .expect_err("empty directory without .exe or .zpak must return error");
        let msg_empty = err_empty.to_string();
        assert!(
            msg_empty.contains("no exported executable") && msg_empty.contains(".exe"),
            "unexpected missing error message: {msg_empty}"
        );

        // Ambiguous directory with multiple .exe files and no manifest.
        let ambig_dir = tmp.path().join("ambig-export");
        fs::create_dir_all(&ambig_dir).unwrap();
        fs::write(ambig_dir.join("alpha.exe"), b"MZ_A").unwrap();
        fs::write(ambig_dir.join("beta.exe"), b"MZ_B").unwrap();
        let err_ambig = verify_export_target(&ambig_dir)
            .expect_err("ambiguous directory with two .exe files must return error");
        let msg_ambig = err_ambig.to_string();
        assert!(
            msg_ambig.contains("ambiguous")
                && msg_ambig.contains("alpha.exe")
                && msg_ambig.contains("beta.exe")
                && msg_ambig.contains(".exe"),
            "unexpected ambiguous error message: {msg_ambig}"
        );

        // Manifest pointing to missing artifact.
        let missing_ref_dir = tmp.path().join("missing-ref");
        fs::create_dir_all(&missing_ref_dir).unwrap();
        fs::write(
            missing_ref_dir.join("export-manifest.json"),
            serde_json::to_vec_pretty(&json!({
                "target": "windows",
                "primaryArtifact": "ghost.exe"
            }))
            .unwrap(),
        )
        .unwrap();
        let err_ref = verify_export_target(&missing_ref_dir)
            .expect_err("manifest pointing to missing artifact must return error");
        let msg_ref = err_ref.to_string();
        assert!(
            msg_ref.contains("ghost.exe") && msg_ref.contains(".exe"),
            "unexpected missing-ref error message: {msg_ref}"
        );
    }
}
