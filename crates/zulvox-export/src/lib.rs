//! Deterministic standalone export, ZPAK archive format, web bundling, and matrix orchestration
//! for Zulvox (Milestone 8).

pub mod apple;
pub mod capability;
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
use zulvox_contract::{
    AssetDecl, AssetKind, RuleSeverity, StringsCatalog, is_builtin_asset, parse_anim_graph_json,
    parse_behavior_tree_json, parse_dialogue_json, parse_font_json, parse_items_json,
    parse_manifest_json, parse_material_json, parse_prefab_json, parse_scene_json,
    parse_sequence_json, parse_spritesheet_json,
};
use zulvox_critic::{
    Finding, validate_prefab, validate_scene, validate_scene_ui_with_project, validate_wgsl_source,
};
use zulvox_script::typecheck_project;

pub use apple::{
    export_ios_bundle, export_macos_bundle, has_macho_magic, verify_ios_bundle, verify_macos_bundle,
};
pub use capability::{CapabilityDiagnostic, TargetCapabilityManifest, build_capability_manifest};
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

/// Execution status for a target verification stage (`X1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum StageStatus {
    Passed,
    Failed,
    Skipped,
    Unsupported,
}

/// Backward-compatible alias for [`StageStatus`].
pub type TargetExecutionStatus = StageStatus;

/// Named verification stages in the `X1` release qualification pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum VerificationStage {
    Package,
    ContentValidation,
    NativeBuild,
    Launch,
    RenderedFrame,
    Scenario,
    DigestComparison,
    Signing,
}

/// Independent per-stage verification results (`X1`).
///
/// Any missing required stage (`!= StageStatus::Passed`) marks `release_ok = false`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ExportVerificationStages {
    pub package: StageStatus,
    pub content_validation: StageStatus,
    pub native_build: StageStatus,
    pub launch: StageStatus,
    pub rendered_frame: StageStatus,
    pub scenario: StageStatus,
    pub digest_comparison: StageStatus,
    pub signing: StageStatus,
}

impl ExportVerificationStages {
    /// Returns the status of `stage`.
    pub fn status(&self, stage: VerificationStage) -> StageStatus {
        match stage {
            VerificationStage::Package => self.package,
            VerificationStage::ContentValidation => self.content_validation,
            VerificationStage::NativeBuild => self.native_build,
            VerificationStage::Launch => self.launch,
            VerificationStage::RenderedFrame => self.rendered_frame,
            VerificationStage::Scenario => self.scenario,
            VerificationStage::DigestComparison => self.digest_comparison,
            VerificationStage::Signing => self.signing,
        }
    }

    /// Returns `true` iff `required` is non-empty and every required stage is [`StageStatus::Passed`].
    pub fn release_ok_for(&self, required: &[VerificationStage]) -> bool {
        !required.is_empty()
            && required
                .iter()
                .all(|&stage| self.status(stage) == StageStatus::Passed)
    }

    /// Returns the required stages for `target` under the given options.
    pub fn required_stages(
        target: ExportTarget,
        require_digest: bool,
        require_rendered_frame: bool,
        require_signing: bool,
    ) -> Vec<VerificationStage> {
        let mut req = vec![
            VerificationStage::Package,
            VerificationStage::ContentValidation,
        ];
        match target {
            ExportTarget::Windows | ExportTarget::Linux | ExportTarget::Macos => {
                req.push(VerificationStage::NativeBuild);
                req.push(VerificationStage::Launch);
                req.push(VerificationStage::Scenario);
            }
            ExportTarget::Android | ExportTarget::Ios => {
                req.push(VerificationStage::NativeBuild);
                req.push(VerificationStage::Launch);
                req.push(VerificationStage::Scenario);
            }
            ExportTarget::Web => {
                req.push(VerificationStage::Launch);
                req.push(VerificationStage::Scenario);
            }
        }
        if require_rendered_frame {
            req.push(VerificationStage::RenderedFrame);
        }
        if require_digest {
            req.push(VerificationStage::DigestComparison);
        }
        if require_signing {
            req.push(VerificationStage::Signing);
        }
        req
    }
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capability_warnings: Vec<String>,
}

/// Project-wide static validation summary covering manifest, all scenes, prefabs,
/// declared asset documents, localization catalogs, and self-test scenarios.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ProjectValidationReport {
    pub ok: bool,
    pub errors: usize,
    pub warnings: usize,
    pub infos: usize,
    pub ui_errors: usize,
    pub strings_ok: bool,
    #[serde(default)]
    pub scenes_checked: Vec<String>,
    #[serde(default)]
    pub prefabs_checked: Vec<String>,
    #[serde(default)]
    pub selftests_checked: Vec<String>,
    #[serde(default)]
    pub findings: Vec<Finding>,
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
    #[serde(default)]
    pub scaffold_only: bool,
    #[serde(default)]
    pub host_supported: bool,
    #[serde(default)]
    pub qualification_status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Returns the canonical runtime feature parity descriptor for `target` on the current host.
pub fn target_feature_parity(target: ExportTarget) -> ExportTargetParity {
    target_feature_parity_with_embedded(target, None)
}

/// Returns the runtime feature parity descriptor for `target`, accounting for whether a native
/// player binary was embedded (`Some(true/false)`) or probed from the host (`None`).
pub fn target_feature_parity_with_embedded(
    target: ExportTarget,
    embedded_override: Option<bool>,
) -> ExportTargetParity {
    match target {
        ExportTarget::Windows => {
            let has_bin = embedded_override.unwrap_or_else(|| {
                resolve_player_binary(ExportTarget::Windows, ExportProfile::Release, None)
                    .is_some()
                    || resolve_player_binary(ExportTarget::Windows, ExportProfile::Debug, None)
                        .is_some()
            });
            let host_supported = cfg!(windows);
            let scaffold_only = !has_bin;
            ExportTargetParity {
                renderer: "Native wgpu (DX12 / Vulkan)".to_string(),
                physics_rapier: true,
                quickjs_scripts: true,
                scene_ui_overlay: true,
                ui_click_actions: true,
                builtin_graphics_overlay: true,
                audio: "cpal + symphonia".to_string(),
                scaffold_only,
                host_supported,
                qualification_status: if host_supported && !scaffold_only {
                    "qualified".to_string()
                } else {
                    "scaffold_only".to_string()
                },
                notes: vec![
                    "Windows desktop runtime qualified end-to-end: QuickJS gameplay scripts, Rapier physics, SceneDocument.ui overlays, ui-click actions, and built-in Graphics Settings modal.".to_string(),
                ],
            }
        }
        ExportTarget::Linux => {
            let has_bin = embedded_override.unwrap_or_else(|| {
                resolve_player_binary(ExportTarget::Linux, ExportProfile::Release, None).is_some()
                    || resolve_player_binary(ExportTarget::Linux, ExportProfile::Debug, None)
                        .is_some()
            });
            let host_supported = cfg!(target_os = "linux");
            let scaffold_only = !has_bin;
            ExportTargetParity {
                renderer: "Native wgpu (Vulkan)".to_string(),
                physics_rapier: true,
                quickjs_scripts: true,
                scene_ui_overlay: true,
                ui_click_actions: true,
                builtin_graphics_overlay: true,
                audio: "cpal + symphonia".to_string(),
                scaffold_only,
                host_supported,
                qualification_status: if host_supported && !scaffold_only {
                    "host_buildable".to_string()
                } else {
                    "scaffold_only".to_string()
                },
                notes: vec![
                    "Emits portable .zpak + build-linux.sh / Dockerfile.linux scaffold unless a Linux ELF zulvox-player binary is provided; native execution requires a Linux/WSL host.".to_string(),
                ],
            }
        }
        ExportTarget::Macos => {
            let has_bin = embedded_override.unwrap_or_else(|| {
                resolve_player_binary(ExportTarget::Macos, ExportProfile::Release, None).is_some()
                    || resolve_player_binary(ExportTarget::Macos, ExportProfile::Debug, None)
                        .is_some()
            });
            let host_supported = cfg!(target_os = "macos");
            let scaffold_only = !has_bin;
            ExportTargetParity {
                renderer: "Native wgpu (Metal)".to_string(),
                physics_rapier: true,
                quickjs_scripts: true,
                scene_ui_overlay: true,
                ui_click_actions: true,
                builtin_graphics_overlay: true,
                audio: "cpal + symphonia".to_string(),
                scaffold_only,
                host_supported,
                qualification_status: if host_supported && !scaffold_only {
                    "host_buildable".to_string()
                } else {
                    "scaffold_only".to_string()
                },
                notes: vec![
                    "Emits macOS Metal .app bundle scaffold (Info.plist, entitlements.plist, build/sign/notarize scripts) unless a Mach-O zulvox-player binary is provided; native execution requires macOS.".to_string(),
                ],
            }
        }
        ExportTarget::Android | ExportTarget::Ios => ExportTargetParity {
            renderer: "Native wgpu (Vulkan / Metal scaffold)".to_string(),
            physics_rapier: true,
            quickjs_scripts: true,
            scene_ui_overlay: true,
            ui_click_actions: true,
            builtin_graphics_overlay: true,
            audio: "cpal + symphonia".to_string(),
            scaffold_only: true,
            host_supported: false,
            qualification_status: "scaffold_only".to_string(),
            notes: vec![
                "Scaffold-only on desktop runners: emits Gradle (Android) or XcodeGen (iOS) project + .zpak archive; native device build/execution requires Android SDK/NDK or Xcode + device.".to_string(),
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
            scaffold_only: false,
            host_supported: true,
            qualification_status: "browser_verifiable".to_string(),
            notes: vec![
                "WebGPU/WebGL2/Canvas2D bundle uses WebJsApprox physics tier (incompatible with native Rapier rollback: IncompatibleRuntimeTier), transpiled TypeScript gameplay scripts, timeline sequences, SceneDocument.ui overlay, and Web Audio DSP zone filtering.".to_string(),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capability_manifest: Option<TargetCapabilityManifest>,
}

/// Converts a project name into a deterministic lowercase filesystem slug.
pub fn slugify_name(name: &str) -> String {
    zulvox_contract::manifest::slugify(name)
}

fn is_safe_project_rel_path(path: &str) -> bool {
    if path.is_empty() || path.contains('\0') || path.starts_with('/') || path.starts_with('\\') {
        return false;
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    path.split(['/', '\\'])
        .all(|seg| !seg.is_empty() && seg != "..")
}

fn collect_matching_files_rel(
    project_root: &Path,
    subdir: &str,
    suffix: &str,
    out: &mut Vec<String>,
) {
    fn walk(root: &Path, dir: &Path, suffix: &str, out: &mut Vec<String>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut paths = Vec::new();
        for entry in entries.flatten() {
            paths.push(entry.path());
        }
        paths.sort();
        for path in paths {
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.file_type().is_dir() {
                walk(root, &path, suffix, out);
            } else if meta.file_type().is_file()
                && path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(suffix))
                && let Ok(rel) = path.strip_prefix(root)
            {
                let rel_posix = rel.to_string_lossy().replace('\\', "/");
                out.push(rel_posix);
            }
        }
    }

    let dir = project_root.join(subdir);
    if dir.is_dir() {
        walk(project_root, &dir, suffix, out);
    }
}

fn push_project_error(
    findings: &mut Vec<Finding>,
    code: &str,
    message: String,
    path: Option<String>,
) {
    findings.push(Finding {
        code: code.to_string(),
        severity: RuleSeverity::Error,
        message,
        entity_id: None,
        path,
        remediation: zulvox_contract::find_rule(code)
            .map(|r| r.remediation.to_string())
            .unwrap_or_default(),
    });
}

fn validate_declared_asset_doc(
    project_root: &Path,
    owner_rel: &str,
    key: &str,
    decl: &AssetDecl,
    check_existence: bool,
    findings: &mut Vec<Finding>,
) {
    if decl.path.starts_with("builtin:") {
        if check_existence && !is_builtin_asset(&decl.path) {
            push_project_error(
                findings,
                "asset-builtin-unknown",
                format!(
                    "[{owner_rel}] asset '{key}' uses unknown built-in path '{}'",
                    decl.path
                ),
                Some(format!("{owner_rel}#/assets/{key}/path")),
            );
        }
        return;
    }
    if !is_safe_project_rel_path(&decl.path) {
        if check_existence {
            push_project_error(
                findings,
                "asset-path-not-relative",
                format!(
                    "[{owner_rel}] asset '{key}' path '{}' must be project-relative",
                    decl.path
                ),
                Some(format!("{owner_rel}#/assets/{key}/path")),
            );
        }
        return;
    }

    let full = project_root.join(&decl.path);
    if !full.is_file() {
        if check_existence {
            push_project_error(
                findings,
                "asset-file-missing",
                format!("[{owner_rel}] missing asset '{key}' file '{}'", decl.path),
                Some(decl.path.clone()),
            );
        }
        return;
    }

    let rel_asset = decl.path.replace('\\', "/");
    match decl.kind {
        AssetKind::AnimGraph => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_anim_graph_json(&raw) {
                    push_project_error(
                        findings,
                        "animator-invalid",
                        format!("[{owner_rel}] invalid animgraph '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "animator-invalid",
                format!("[{owner_rel}] failed to read animgraph '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::Sequence => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_sequence_json(&raw) {
                    push_project_error(
                        findings,
                        "sequence-invalid",
                        format!("[{owner_rel}] invalid sequence '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "sequence-invalid",
                format!("[{owner_rel}] failed to read sequence '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::Material if check_existence => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_material_json(&raw) {
                    push_project_error(
                        findings,
                        "material-invalid",
                        format!("[{owner_rel}] invalid material '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "material-invalid",
                format!("[{owner_rel}] failed to read material '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::Behavior if check_existence => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_behavior_tree_json(&raw) {
                    push_project_error(
                        findings,
                        "behavior-invalid",
                        format!("[{owner_rel}] invalid behavior tree '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "behavior-invalid",
                format!("[{owner_rel}] failed to read behavior tree '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::Dialogue if check_existence => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_dialogue_json(&raw) {
                    push_project_error(
                        findings,
                        "dialogue-invalid",
                        format!("[{owner_rel}] invalid dialogue '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "dialogue-invalid",
                format!("[{owner_rel}] failed to read dialogue '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::SpriteSheet if check_existence => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_spritesheet_json(&raw) {
                    push_project_error(
                        findings,
                        "spritesheet-invalid",
                        format!("[{owner_rel}] invalid spritesheet '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "spritesheet-invalid",
                format!("[{owner_rel}] failed to read spritesheet '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::Items if check_existence => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_items_json(&raw) {
                    push_project_error(
                        findings,
                        "items-inventory-invalid",
                        format!("[{owner_rel}] invalid items database '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "items-inventory-invalid",
                format!("[{owner_rel}] failed to read items database '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::Font if check_existence => match fs::read_to_string(&full) {
            Ok(raw) => {
                if let Err(err) = parse_font_json(&raw) {
                    push_project_error(
                        findings,
                        "font-invalid",
                        format!("[{owner_rel}] invalid font '{rel_asset}': {err}"),
                        Some(rel_asset),
                    );
                }
            }
            Err(err) => push_project_error(
                findings,
                "font-invalid",
                format!("[{owner_rel}] failed to read font '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        AssetKind::Shader if check_existence => match fs::read_to_string(&full) {
            Ok(source) => {
                let rep = validate_wgsl_source(&source, Some(&rel_asset));
                for mut f in rep.findings {
                    f.message = format!("[{owner_rel}] {}", f.message);
                    if f.path.is_none() {
                        f.path = Some(rel_asset.clone());
                    }
                    findings.push(f);
                }
            }
            Err(err) => push_project_error(
                findings,
                "shader-invalid",
                format!("[{owner_rel}] failed to read shader '{rel_asset}': {err}"),
                Some(rel_asset),
            ),
        },
        _ => {}
    }
}

fn selftest_default_action_frames() -> u64 {
    6
}

fn selftest_default_ui_click_frames() -> u64 {
    1
}

fn selftest_default_wait_frames() -> u64 {
    600
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestAxisStepCheck {
    #[allow(dead_code)]
    axis: String,
    #[allow(dead_code)]
    value: [f32; 2],
    #[serde(default = "selftest_default_action_frames")]
    #[allow(dead_code)]
    frames: u64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestActionStepCheck {
    #[allow(dead_code)]
    action: String,
    #[serde(default = "selftest_default_action_frames")]
    #[allow(dead_code)]
    frames: u64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestWaitEventStepCheck {
    wait: String,
    #[serde(default)]
    #[allow(dead_code)]
    name: Option<String>,
    #[serde(default = "selftest_default_wait_frames")]
    timeout_frames: u64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestTeleportStepCheck {
    #[allow(dead_code)]
    teleport: String,
    #[allow(dead_code)]
    position: [f32; 3],
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestUiClickStepCheck {
    #[allow(dead_code)]
    ui_click: String,
    #[serde(default)]
    #[allow(dead_code)]
    width: Option<f32>,
    #[serde(default)]
    #[allow(dead_code)]
    height: Option<f32>,
    #[serde(default = "selftest_default_ui_click_frames")]
    #[allow(dead_code)]
    frames: u64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestResetStepCheck {
    #[allow(dead_code)]
    reset: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestFramesStepCheck {
    frames: u64,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SelftestStepCheck {
    Axis(#[allow(dead_code)] SelftestAxisStepCheck),
    Action(#[allow(dead_code)] SelftestActionStepCheck),
    WaitEvent(SelftestWaitEventStepCheck),
    Teleport(#[allow(dead_code)] SelftestTeleportStepCheck),
    UiClick(#[allow(dead_code)] SelftestUiClickStepCheck),
    Reset(#[allow(dead_code)] SelftestResetStepCheck),
    Frames(SelftestFramesStepCheck),
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestExpectCheck {
    #[serde(default)]
    #[allow(dead_code)]
    goals: Option<usize>,
    #[serde(default)]
    #[allow(dead_code)]
    max_goals: Option<usize>,
    #[serde(default)]
    #[allow(dead_code)]
    events: Option<Vec<String>>,
    #[serde(default)]
    #[allow(dead_code)]
    max_nonfinite: Option<u64>,
    #[serde(default)]
    #[allow(dead_code)]
    max_script_errors: Option<usize>,
    #[serde(default)]
    #[allow(dead_code)]
    entity_moved: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    #[allow(dead_code)]
    script_state: Option<BTreeMap<String, BTreeMap<String, Value>>>,
    #[serde(default)]
    #[allow(dead_code)]
    overlay_open: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    paused: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    ui_text_contains: Option<BTreeMap<String, String>>,
    #[serde(default)]
    #[allow(dead_code)]
    sprite_anim_clip: Option<BTreeMap<String, String>>,
    #[serde(default)]
    #[allow(dead_code)]
    entity_visible: Option<BTreeMap<String, bool>>,
    #[serde(default)]
    #[allow(dead_code)]
    ui_visible: Option<BTreeMap<String, bool>>,
    #[serde(default)]
    #[allow(dead_code)]
    ui_image_asset: Option<BTreeMap<String, Option<String>>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelftestSchemaCheck {
    self_test: u32,
    #[serde(default)]
    #[allow(dead_code)]
    description: String,
    #[serde(default)]
    scene: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    seed_state: Option<BTreeMap<String, BTreeMap<String, Value>>>,
    #[serde(default)]
    #[allow(dead_code)]
    save_data: Option<BTreeMap<String, BTreeMap<String, Value>>>,
    #[serde(default)]
    #[allow(dead_code)]
    max_frames: Option<u64>,
    #[serde(default)]
    steps: Vec<SelftestStepCheck>,
    #[serde(default)]
    #[allow(dead_code)]
    expect: SelftestExpectCheck,
}

fn check_strings_consistency(
    project_root: &Path,
    findings: &mut Vec<Finding>,
    messages: &mut Vec<String>,
) -> bool {
    let strings_dir = project_root.join("strings");
    if !strings_dir.is_dir() {
        return true;
    }

    let entries = match fs::read_dir(&strings_dir) {
        Ok(e) => e,
        Err(err) => {
            let msg = format!("failed to read strings directory: {err}");
            push_project_error(
                findings,
                "schema-shape",
                msg.clone(),
                Some("strings".to_string()),
            );
            messages.push(msg);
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

    let mut catalogs: BTreeMap<String, (String, StringsCatalog)> = BTreeMap::new();
    let mut ok = true;
    for path in paths {
        let rel = path
            .strip_prefix(project_root)
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| path.display().to_string());
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                let msg = format!("failed to read strings catalog {rel}: {err}");
                push_project_error(findings, "schema-shape", msg.clone(), Some(rel));
                messages.push(msg);
                ok = false;
                continue;
            }
        };
        match serde_json::from_str::<StringsCatalog>(&raw) {
            Ok(cat) => {
                catalogs.insert(cat.locale.clone(), (rel, cat));
            }
            Err(err) => {
                let msg = format!("invalid strings catalog {rel}: {err}");
                push_project_error(findings, "schema-shape", msg.clone(), Some(rel));
                messages.push(msg);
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
        .map(|(_, c)| c.entries.keys().cloned().collect::<BTreeSet<_>>())
    else {
        return ok;
    };

    for (locale, (rel, cat)) in &catalogs {
        if locale == &base_locale {
            continue;
        }
        let keys: BTreeSet<String> = cat.entries.keys().cloned().collect();
        let missing: Vec<_> = base_keys.difference(&keys).cloned().collect();
        if !missing.is_empty() {
            let msg = format!(
                "{rel}: locale '{locale}' missing keys relative to '{base_locale}': {}",
                missing.join(", ")
            );
            push_project_error(findings, "schema-shape", msg.clone(), Some(rel.clone()));
            messages.push(msg);
            ok = false;
        }
    }

    ok
}

/// Validates all scenes, prefabs, declared assets, localization catalogs, and self-test
/// scenarios inside `project_root`.
pub fn validate_project_tree(project_root: &Path) -> ProjectValidationReport {
    let mut findings = Vec::new();
    let mut ui_errors = 0usize;
    let mut scenes_checked = Vec::new();
    let mut prefabs_checked = Vec::new();
    let mut selftests_checked = Vec::new();

    let manifest_path = project_root.join("zulvox.project.json");
    let manifest_opt = match fs::read_to_string(&manifest_path) {
        Ok(raw) => match parse_manifest_json(&raw) {
            Ok(m) => Some(m),
            Err(err) => {
                push_project_error(
                    &mut findings,
                    "schema-shape",
                    format!("invalid zulvox.project.json: {err}"),
                    Some("zulvox.project.json".to_string()),
                );
                None
            }
        },
        Err(err) => {
            push_project_error(
                &mut findings,
                "schema-shape",
                format!("missing zulvox.project.json: {err}"),
                Some("zulvox.project.json".to_string()),
            );
            None
        }
    };

    let mut scene_rels = BTreeSet::new();
    if let Some(ref manifest) = manifest_opt {
        scene_rels.insert(manifest.startup_scene.replace('\\', "/"));
    }
    let mut walked_scenes = Vec::new();
    collect_matching_files_rel(project_root, "scenes", ".scene.json", &mut walked_scenes);
    for s in walked_scenes {
        scene_rels.insert(s);
    }

    let mut valid_scenes = BTreeSet::new();
    for rel in scene_rels {
        scenes_checked.push(rel.clone());
        if !is_safe_project_rel_path(&rel) {
            push_project_error(
                &mut findings,
                "asset-path-not-relative",
                format!("scene path '{rel}' must be project-relative"),
                Some(rel),
            );
            continue;
        }
        let scene_path = project_root.join(&rel);
        let is_startup = manifest_opt
            .as_ref()
            .is_some_and(|m| m.startup_scene.replace('\\', "/") == rel);
        let raw = match fs::read_to_string(&scene_path) {
            Ok(r) => r,
            Err(err) => {
                let label = if is_startup {
                    "missing startup scene"
                } else {
                    "missing scene"
                };
                push_project_error(
                    &mut findings,
                    "schema-shape",
                    format!("{label} '{rel}': {err}"),
                    Some(rel),
                );
                continue;
            }
        };
        let scene = match parse_scene_json(&raw) {
            Ok(s) => s,
            Err(err) => {
                let label = if is_startup {
                    "invalid startup scene"
                } else {
                    "invalid scene"
                };
                push_project_error(
                    &mut findings,
                    "schema-shape",
                    format!("{label} '{rel}': {err}"),
                    Some(rel),
                );
                continue;
            }
        };

        valid_scenes.insert(rel.clone());

        let scene_report = validate_scene(&scene, Some(project_root), manifest_opt.as_ref());
        for mut f in scene_report.findings {
            f.message = format!("[{rel}] {}", f.message);
            f.path = Some(match f.path {
                Some(p) => format!("{rel}#{p}"),
                None => rel.clone(),
            });
            findings.push(f);
        }

        let ui_report = validate_scene_ui_with_project(
            &scene,
            manifest_opt.as_ref(),
            Some(project_root),
            &BTreeMap::new(),
            None,
        );
        ui_errors += ui_report.errors;
        for mut f in ui_report.findings {
            f.message = format!("[{rel}] {}", f.message);
            f.path = Some(match f.path {
                Some(p) => format!("{rel}#{p}"),
                None => rel.clone(),
            });
            findings.push(f);
        }

        // Parse declared AnimGraph & Sequence documents even if unattached to an entity component.
        for (key, decl) in &scene.assets {
            validate_declared_asset_doc(project_root, &rel, key, decl, false, &mut findings);
        }
    }

    let mut prefab_rels = Vec::new();
    collect_matching_files_rel(project_root, "prefabs", ".prefab.json", &mut prefab_rels);
    for rel in prefab_rels {
        prefabs_checked.push(rel.clone());
        let full = project_root.join(&rel);
        let raw = match fs::read_to_string(&full) {
            Ok(r) => r,
            Err(err) => {
                push_project_error(
                    &mut findings,
                    "prefab-missing",
                    format!("failed to read prefab '{rel}': {err}"),
                    Some(rel),
                );
                continue;
            }
        };
        let prefab = match parse_prefab_json(&raw) {
            Ok(p) => p,
            Err(err) => {
                push_project_error(
                    &mut findings,
                    "schema-shape",
                    format!("invalid prefab '{rel}': {err}"),
                    Some(rel),
                );
                continue;
            }
        };
        let rep = validate_prefab(&prefab);
        for mut f in rep.findings {
            f.message = format!("[{rel}] {}", f.message);
            f.path = Some(match f.path {
                Some(p) => format!("{rel}#{p}"),
                None => rel.clone(),
            });
            findings.push(f);
        }
        for (key, decl) in &prefab.assets {
            validate_declared_asset_doc(project_root, &rel, key, decl, true, &mut findings);
        }
        for (idx, ent) in prefab.entities.iter().enumerate() {
            if let Some(ref nested) = ent.prefab {
                if !is_safe_project_rel_path(nested) {
                    push_project_error(
                        &mut findings,
                        "asset-path-not-relative",
                        format!("[{rel}] entity '{}' unsafe prefab path '{nested}'", ent.id),
                        Some(format!("{rel}#/entities/{idx}/prefab")),
                    );
                } else if !project_root.join(nested).is_file() {
                    push_project_error(
                        &mut findings,
                        "prefab-missing",
                        format!("[{rel}] missing nested prefab '{nested}'"),
                        Some(nested.clone()),
                    );
                }
            }
        }
    }

    let mut selftest_rels = Vec::new();
    collect_matching_files_rel(project_root, "selftest", ".json", &mut selftest_rels);
    for rel in selftest_rels {
        selftests_checked.push(rel.clone());
        let full = project_root.join(&rel);
        let raw = match fs::read_to_string(&full) {
            Ok(r) => r,
            Err(err) => {
                push_project_error(
                    &mut findings,
                    "schema-shape",
                    format!("failed to read selftest scenario '{rel}': {err}"),
                    Some(rel),
                );
                continue;
            }
        };
        match serde_json::from_str::<SelftestSchemaCheck>(&raw) {
            Ok(sc) => {
                if sc.self_test != 1 {
                    push_project_error(
                        &mut findings,
                        "schema-shape",
                        format!(
                            "invalid selftest scenario '{rel}': unsupported selfTest version {} (expected 1)",
                            sc.self_test
                        ),
                        Some(rel.clone()),
                    );
                }
                for (idx, step) in sc.steps.iter().enumerate() {
                    match step {
                        SelftestStepCheck::Frames(s) if s.frames == 0 => {
                            push_project_error(
                                &mut findings,
                                "schema-shape",
                                format!(
                                    "invalid selftest scenario '{rel}': step[{idx}] frames must be >= 1"
                                ),
                                Some(rel.clone()),
                            );
                        }
                        SelftestStepCheck::WaitEvent(s) if s.timeout_frames == 0 => {
                            push_project_error(
                                &mut findings,
                                "schema-shape",
                                format!(
                                    "invalid selftest scenario '{rel}': step[{idx}] wait '{}' timeoutFrames must be >= 1",
                                    s.wait
                                ),
                                Some(rel.clone()),
                            );
                        }
                        _ => {}
                    }
                }
                if let Some(ref sc_scene) = sc.scene {
                    let norm = sc_scene.replace('\\', "/");
                    if !is_safe_project_rel_path(&norm) {
                        push_project_error(
                            &mut findings,
                            "asset-path-not-relative",
                            format!("[{rel}] selftest scene '{sc_scene}' must be project-relative"),
                            Some(rel.clone()),
                        );
                    } else if !valid_scenes.contains(&norm) && !project_root.join(&norm).is_file() {
                        push_project_error(
                            &mut findings,
                            "schema-shape",
                            format!("[{rel}] selftest references missing scene '{norm}'"),
                            Some(norm),
                        );
                    }
                }
            }
            Err(err) => {
                push_project_error(
                    &mut findings,
                    "schema-shape",
                    format!("invalid selftest scenario '{rel}': {err}"),
                    Some(rel),
                );
            }
        }
    }

    let mut string_msgs = Vec::new();
    let strings_ok = check_strings_consistency(project_root, &mut findings, &mut string_msgs);

    let mut errors = 0usize;
    let mut warnings = 0usize;
    let mut infos = 0usize;
    for f in &findings {
        match f.severity {
            RuleSeverity::Error => errors += 1,
            RuleSeverity::Warning => warnings += 1,
            RuleSeverity::Info => infos += 1,
        }
    }
    let ok = errors == 0 && strings_ok;

    ProjectValidationReport {
        ok,
        errors,
        warnings,
        infos,
        ui_errors,
        strings_ok,
        scenes_checked,
        prefabs_checked,
        selftests_checked,
        findings,
    }
}

/// Runs project-wide static validation, UI critic validation, TypeScript typecheck,
/// self-test scenario validation, and strings audit.
pub fn run_preflight(project_root: &Path, require_tsc: bool) -> ExportPreflightReport {
    let tree = validate_project_tree(project_root);
    let mut messages: Vec<String> = tree
        .findings
        .iter()
        .filter(|f| f.severity == RuleSeverity::Error)
        .map(|f| f.message.clone())
        .collect();

    let ui_errors = tree.ui_errors;
    let validation_errors = tree.errors.saturating_sub(ui_errors);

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

    let ok = tree.errors == 0 && typecheck_ok && tree.strings_ok;

    ExportPreflightReport {
        ok,
        validation_errors,
        ui_errors,
        typecheck_ok,
        strings_ok: tree.strings_ok,
        messages,
        capability_warnings: Vec::new(),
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
    let mut preflight = if cfg.skip_validation {
        ExportPreflightReport {
            ok: true,
            validation_errors: 0,
            ui_errors: 0,
            typecheck_ok: true,
            strings_ok: true,
            messages: vec!["preflight skipped via skipValidation=true".to_string()],
            capability_warnings: Vec::new(),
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

    let capability_manifest = build_capability_manifest(
        cfg.target,
        Some(&cfg.project_root),
        Some(native_binary_embedded),
    );
    for diag in &capability_manifest.diagnostics {
        preflight
            .capability_warnings
            .push(format!("[{}] {}", diag.code, diag.message));
    }
    fs::write(
        cfg.out_dir.join("capability-manifest.json"),
        serde_json::to_vec_pretty(&capability_manifest)?,
    )?;
    artifacts.push("capability-manifest.json".to_string());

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
        feature_parity: target_feature_parity_with_embedded(
            cfg.target,
            Some(native_binary_embedded),
        ),
        capability_manifest: Some(capability_manifest),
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
        let ok_now = parsed.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let pak_valid = parsed
            .get("pakValid")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let bundle_valid = parsed
            .get("bundleValid")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let ui_valid = parsed
            .get("uiValid")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let gameplay_valid = parsed
            .get("gameplayValid")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let checksums_valid = parsed
            .get("checksumsValid")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let sri_valid = parsed
            .get("sriValid")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let package_ok = pak_valid && bundle_valid && checksums_valid && sri_valid;
        let stages = ExportVerificationStages {
            package: if package_ok {
                StageStatus::Passed
            } else {
                StageStatus::Failed
            },
            content_validation: if bundle_valid && ui_valid {
                StageStatus::Passed
            } else {
                StageStatus::Failed
            },
            native_build: StageStatus::Skipped,
            launch: if ok_now {
                StageStatus::Passed
            } else {
                StageStatus::Failed
            },
            rendered_frame: StageStatus::Skipped,
            scenario: if gameplay_valid && ok_now {
                StageStatus::Passed
            } else {
                StageStatus::Failed
            },
            digest_comparison: StageStatus::Skipped,
            signing: if checksums_valid && sri_valid {
                StageStatus::Passed
            } else {
                StageStatus::Failed
            },
        };
        let release_ok = stages.release_ok_for(&ExportVerificationStages::required_stages(
            ExportTarget::Web,
            false,
            true,
            false,
        ));
        parsed["packageOk"] = Value::Bool(package_ok);
        parsed["runtimeExecuted"] = Value::Bool(true);
        parsed["runtimeStatus"] =
            Value::String(if ok_now { "passed" } else { "failed" }.to_string());
        parsed["scaffoldOnly"] = Value::Bool(false);
        parsed["stages"] = serde_json::to_value(&stages)?;
        parsed["releaseOk"] = Value::Bool(release_ok);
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
        let stages = ExportVerificationStages {
            package: if ok {
                StageStatus::Passed
            } else {
                StageStatus::Failed
            },
            content_validation: StageStatus::Skipped,
            native_build: StageStatus::Skipped,
            launch: StageStatus::Skipped,
            rendered_frame: StageStatus::Skipped,
            scenario: StageStatus::Skipped,
            digest_comparison: StageStatus::Skipped,
            signing: if checksums_valid {
                StageStatus::Passed
            } else {
                StageStatus::Failed
            },
        };
        let mut val = serde_json::to_value(&report)?;
        val["ok"] = Value::Bool(ok);
        val["packageOk"] = Value::Bool(ok);
        val["runtimeExecuted"] = Value::Bool(false);
        val["runtimeStatus"] = Value::String("skipped".to_string());
        val["scaffoldOnly"] = Value::Bool(false);
        val["type"] = Value::String("web".to_string());
        val["bundleDir"] = Value::String(path.to_string_lossy().into_owned());
        val["artifactPath"] = Value::String(pak_path.to_string_lossy().into_owned());
        val["pakValid"] = Value::Bool(report.ok);
        val["checksumsValid"] = Value::Bool(checksums_valid);
        val["errors"] = serde_json::to_value(errors)?;
        val["stages"] = serde_json::to_value(&stages)?;
        val["releaseOk"] = Value::Bool(false);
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
    let scaffold_only = !report.embedded;
    let is_native_host_exe = report.embedded
        && ((cfg!(windows)
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("exe")))
            || (cfg!(unix) && has_elf_magic(path)));
    let runtime_status = if is_native_host_exe {
        "skipped"
    } else {
        "unsupported"
    };
    let mut val = serde_json::to_value(report)?;
    let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    let exec_stage = if is_native_host_exe {
        StageStatus::Skipped
    } else {
        StageStatus::Unsupported
    };
    let stages = ExportVerificationStages {
        package: if ok {
            StageStatus::Passed
        } else {
            StageStatus::Failed
        },
        content_validation: StageStatus::Skipped,
        native_build: if !scaffold_only {
            StageStatus::Passed
        } else {
            StageStatus::Unsupported
        },
        launch: exec_stage,
        rendered_frame: exec_stage,
        scenario: exec_stage,
        digest_comparison: exec_stage,
        signing: StageStatus::Skipped,
    };
    val["packageOk"] = Value::Bool(ok);
    val["runtimeExecuted"] = Value::Bool(false);
    val["runtimeStatus"] = Value::String(runtime_status.to_string());
    val["scaffoldOnly"] = Value::Bool(scaffold_only);
    val["stages"] = serde_json::to_value(&stages)?;
    val["releaseOk"] = Value::Bool(false);
    Ok(val)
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

    let scaffold_only = !report.embedded;
    let host_exec = !scaffold_only
        && ((bundle_type == "windows" && cfg!(windows)) || (bundle_type == "linux" && cfg!(unix)));
    let runtime_status = if host_exec { "skipped" } else { "unsupported" };
    let exec_stage = if host_exec {
        StageStatus::Skipped
    } else {
        StageStatus::Unsupported
    };
    let manifest_preflight_ok = fs::read_to_string(dir.join("export-manifest.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v.get("preflight")?.get("ok")?.as_bool());
    let content_stage = match manifest_preflight_ok {
        Some(true) => StageStatus::Passed,
        Some(false) => StageStatus::Failed,
        None => StageStatus::Skipped,
    };
    let stages = ExportVerificationStages {
        package: if ok {
            StageStatus::Passed
        } else {
            StageStatus::Failed
        },
        content_validation: content_stage,
        native_build: if !scaffold_only {
            StageStatus::Passed
        } else {
            StageStatus::Unsupported
        },
        launch: exec_stage,
        rendered_frame: exec_stage,
        scenario: exec_stage,
        digest_comparison: exec_stage,
        signing: if checksums_valid {
            StageStatus::Passed
        } else {
            StageStatus::Failed
        },
    };

    let mut val = serde_json::to_value(&report)?;
    val["ok"] = Value::Bool(ok);
    val["packageOk"] = Value::Bool(ok);
    val["runtimeExecuted"] = Value::Bool(false);
    val["runtimeStatus"] = Value::String(runtime_status.to_string());
    val["scaffoldOnly"] = Value::Bool(scaffold_only);
    val["type"] = Value::String(bundle_type.to_string());
    val["bundleDir"] = Value::String(dir.to_string_lossy().into_owned());
    val["artifactPath"] = Value::String(bin_path.to_string_lossy().into_owned());
    val["pakValid"] = Value::Bool(report.ok);
    val["checksumsValid"] = Value::Bool(checksums_valid);
    val["errors"] = serde_json::to_value(errors)?;
    val["stages"] = serde_json::to_value(&stages)?;
    val["releaseOk"] = Value::Bool(false);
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
        for name in [
            "aether-demo.exe",
            "export-manifest.json",
            "capability-manifest.json",
            "SHA256SUMS.txt",
        ] {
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
