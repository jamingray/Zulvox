//! Cross-platform release checksums (`SHA256SUMS.txt`), Web SRI verification,
//! host toolchain probing, and code-signing / notarization helpers (`v2.0.0`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use base64::Engine as _;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha384};

use crate::{ExportError, ExportTarget};

/// Availability entry for a single host signing/packaging tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ToolAvailability {
    pub available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Host code-signing and mobile/Apple packaging tool probe report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SigningToolProbe {
    pub host_os: String,
    pub tools: BTreeMap<String, ToolAvailability>,
}

/// Configuration for [`build_signing_plan`] and [`execute_signing_plan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SigningConfig {
    pub target: ExportTarget,
    pub artifact_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keystore: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entitlements: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apple_team_id: Option<String>,
    #[serde(default = "default_true")]
    pub dry_run: bool,
}

fn default_true() -> bool {
    true
}

/// Single step in a cross-platform code-signing / notarization plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SigningStep {
    pub label: String,
    pub program: String,
    pub args: Vec<String>,
    pub tool_available: bool,
}

/// Report emitted by [`build_signing_plan`] or [`execute_signing_plan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SigningPlanReport {
    pub ok: bool,
    pub target: ExportTarget,
    pub artifact_path: String,
    pub dry_run: bool,
    pub executed: bool,
    pub checksums_file: String,
    pub manifest_file: String,
    pub steps: Vec<SigningStep>,
    #[serde(default)]
    pub notes: Vec<String>,
    #[serde(default)]
    pub errors: Vec<String>,
}

/// Verification report for `SHA256SUMS.txt` and optional Web `sri-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ChecksumVerifyReport {
    pub ok: bool,
    pub dir: String,
    pub checked_files: usize,
    pub sri_checked: usize,
    #[serde(default)]
    pub errors: Vec<String>,
}

fn find_in_path(name: &str) -> Option<String> {
    let path_var = std::env::var_os("PATH")?;
    let exts: Vec<&str> = if cfg!(windows) {
        vec!["", ".exe", ".cmd", ".bat"]
    } else {
        vec![""]
    };
    for dir in std::env::split_paths(&path_var) {
        for ext in &exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
    }
    None
}

/// Probes host availability of signing, notarization, Apple, Android, and Linux tools.
pub fn probe_signing_tools() -> SigningToolProbe {
    let names = [
        "signtool",
        "osslsigncode",
        "codesign",
        "xcrun",
        "lipo",
        "hdiutil",
        "spctl",
        "xcodebuild",
        "xcodegen",
        "apksigner",
        "zipalign",
        "keytool",
        "gradle",
        "cargo-ndk",
        "gpg",
        "cosign",
    ];
    let mut tools = BTreeMap::new();
    for name in names {
        let p = find_in_path(name);
        tools.insert(
            name.to_string(),
            ToolAvailability {
                available: p.is_some(),
                path: p,
            },
        );
    }
    SigningToolProbe {
        host_os: std::env::consts::OS.to_string(),
        tools,
    }
}

fn walk_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), ExportError> {
    if !dir.is_dir() {
        return Ok(());
    }
    let mut entries = Vec::new();
    for e in fs::read_dir(dir)? {
        entries.push(e?.path());
    }
    entries.sort();
    for p in entries {
        let meta = fs::symlink_metadata(&p)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            walk_files(root, &p, out)?;
        } else if meta.is_file() {
            let rel = p
                .strip_prefix(root)
                .map_err(|e| ExportError::PakCorrupted(format!("strip_prefix failed: {e}")))?;
            let rel_posix = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push(rel_posix);
        }
    }
    Ok(())
}

/// Generates a deterministic, `sha256sum -c` compatible `SHA256SUMS.txt` in `out_dir`.
pub fn generate_release_checksums(
    out_dir: &Path,
) -> Result<Vec<(String, String, u64)>, ExportError> {
    let mut rels = Vec::new();
    walk_files(out_dir, out_dir, &mut rels)?;
    rels.sort();

    let mut rows = Vec::new();
    let mut lines = Vec::new();
    for rel in rels {
        if matches!(
            rel.as_str(),
            "SHA256SUMS.txt" | "export-manifest.json" | "signing-manifest.json"
        ) {
            continue;
        }
        let data = fs::read(out_dir.join(&rel))?;
        let digest = hex::encode(Sha256::digest(&data));
        let len = data.len() as u64;
        lines.push(format!("{digest}  {rel}"));
        rows.push((rel, digest, len));
    }
    let body = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    fs::write(out_dir.join("SHA256SUMS.txt"), body)?;
    Ok(rows)
}

/// Verifies every entry in `SHA256SUMS.txt` and any Web `sri-manifest.json` SHA-384 entries.
pub fn verify_release_checksums(dir: &Path) -> ChecksumVerifyReport {
    let mut errors = Vec::new();
    let mut checked_files = 0usize;
    let mut sri_checked = 0usize;

    let sums_path = dir.join("SHA256SUMS.txt");
    match fs::read_to_string(&sums_path) {
        Ok(content) => {
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Some((expected, rel)) = line.split_once("  ") else {
                    errors.push(format!("malformed SHA256SUMS.txt line: '{line}'"));
                    continue;
                };
                let target = dir.join(rel);
                match fs::read(&target) {
                    Ok(bytes) => {
                        let actual = hex::encode(Sha256::digest(&bytes));
                        checked_files += 1;
                        if actual != expected {
                            errors.push(format!(
                                "SHA-256 mismatch for '{rel}': expected {expected}, got {actual}"
                            ));
                        }
                    }
                    Err(e) => errors.push(format!("missing checksummed file '{rel}': {e}")),
                }
            }
        }
        Err(e) => errors.push(format!("failed to read SHA256SUMS.txt: {e}")),
    }

    let sri_path = dir.join("sri-manifest.json");
    if sri_path.is_file() {
        match fs::read_to_string(&sri_path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        {
            Some(val) => {
                if let Some(files) = val.get("files").and_then(|v| v.as_object()) {
                    for (rel, expected_val) in files {
                        let Some(expected) = expected_val.as_str() else {
                            continue;
                        };
                        match fs::read(dir.join(rel)) {
                            Ok(bytes) => {
                                let actual = format!(
                                    "sha384-{}",
                                    base64::engine::general_purpose::STANDARD
                                        .encode(Sha384::digest(&bytes))
                                );
                                sri_checked += 1;
                                if actual != expected {
                                    errors.push(format!(
                                        "SRI SHA-384 mismatch for '{rel}': expected {expected}, got {actual}"
                                    ));
                                }
                            }
                            Err(e) => errors.push(format!("missing SRI file '{rel}': {e}")),
                        }
                    }
                }
            }
            None => errors.push("invalid sri-manifest.json".to_string()),
        }
    }

    ChecksumVerifyReport {
        ok: errors.is_empty() && checked_files > 0,
        dir: dir.to_string_lossy().into_owned(),
        checked_files,
        sri_checked,
        errors,
    }
}

fn artifact_base_dir(path: &Path) -> PathBuf {
    let start = if path.is_dir() && path.extension().and_then(|e| e.to_str()) != Some("app") {
        path.to_path_buf()
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };
    for anc in start.ancestors().take(4) {
        if anc.join("SHA256SUMS.txt").is_file() || anc.join("export-manifest.json").is_file() {
            return anc.to_path_buf();
        }
    }
    start
}

/// Builds a dry-run signing and notarization plan without running external tools.
pub fn build_signing_plan(cfg: &SigningConfig) -> SigningPlanReport {
    let probe = probe_signing_tools();
    let avail = |tool: &str| probe.tools.get(tool).is_some_and(|t| t.available);
    let art = cfg.artifact_path.to_string_lossy().into_owned();
    let ts_url = cfg
        .timestamp_url
        .as_deref()
        .unwrap_or("https://timestamp.digicert.com");
    let identity = cfg
        .identity
        .as_deref()
        .unwrap_or("Developer ID Application: <Your Name>");
    let team_id = cfg.apple_team_id.as_deref().unwrap_or("<APPLE_TEAM_ID>");
    let base_dir = artifact_base_dir(&cfg.artifact_path);
    let mut notes = Vec::new();

    let steps = match cfg.target {
        ExportTarget::Windows => {
            let tool = if avail("signtool") {
                "signtool"
            } else {
                "osslsigncode"
            };
            vec![
                SigningStep {
                    label: "Authenticode sign Windows executable".to_string(),
                    program: tool.to_string(),
                    args: vec![
                        "sign".to_string(),
                        "/fd".to_string(),
                        "SHA256".to_string(),
                        "/tr".to_string(),
                        ts_url.to_string(),
                        "/td".to_string(),
                        "SHA256".to_string(),
                        "/n".to_string(),
                        identity.to_string(),
                        art.clone(),
                    ],
                    tool_available: avail(tool),
                },
                SigningStep {
                    label: "Verify Authenticode signature".to_string(),
                    program: tool.to_string(),
                    args: vec!["verify".to_string(), "/pa".to_string(), art.clone()],
                    tool_available: avail(tool),
                },
            ]
        }
        ExportTarget::Linux => {
            let sums = base_dir
                .join("SHA256SUMS.txt")
                .to_string_lossy()
                .into_owned();
            vec![SigningStep {
                label: "Detached GPG signature over SHA256SUMS.txt".to_string(),
                program: "gpg".to_string(),
                args: vec!["--armor".to_string(), "--detach-sign".to_string(), sums],
                tool_available: avail("gpg"),
            }]
        }
        ExportTarget::Macos => {
            let ent = cfg
                .entitlements
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| {
                    base_dir
                        .join("entitlements.plist")
                        .to_string_lossy()
                        .into_owned()
                });
            let zip_path = base_dir
                .join("app-macos.zip")
                .to_string_lossy()
                .into_owned();
            vec![
                SigningStep {
                    label: "Sign macOS .app bundle with Hardened Runtime".to_string(),
                    program: "codesign".to_string(),
                    args: vec![
                        "--force".to_string(),
                        "--deep".to_string(),
                        "--options".to_string(),
                        "runtime".to_string(),
                        "--timestamp".to_string(),
                        "--entitlements".to_string(),
                        ent,
                        "--sign".to_string(),
                        identity.to_string(),
                        art.clone(),
                    ],
                    tool_available: avail("codesign"),
                },
                SigningStep {
                    label: "Archive .app bundle for notarization".to_string(),
                    program: "ditto".to_string(),
                    args: vec![
                        "-c".to_string(),
                        "-k".to_string(),
                        "--keepParent".to_string(),
                        art.clone(),
                        zip_path.clone(),
                    ],
                    tool_available: find_in_path("ditto").is_some(),
                },
                SigningStep {
                    label: "Submit macOS archive to Apple Notary service".to_string(),
                    program: "xcrun".to_string(),
                    args: vec![
                        "notarytool".to_string(),
                        "submit".to_string(),
                        zip_path,
                        "--keychain-profile".to_string(),
                        "ZULVOX_NOTARY".to_string(),
                        "--team-id".to_string(),
                        team_id.to_string(),
                        "--wait".to_string(),
                    ],
                    tool_available: avail("xcrun"),
                },
                SigningStep {
                    label: "Staple notarization ticket to .app bundle".to_string(),
                    program: "xcrun".to_string(),
                    args: vec!["stapler".to_string(), "staple".to_string(), art.clone()],
                    tool_available: avail("xcrun"),
                },
            ]
        }
        ExportTarget::Android => {
            let ks = cfg
                .keystore
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "<ANDROID_KEYSTORE_PATH>".to_string());
            vec![
                SigningStep {
                    label: "Zipalign release APK (4-byte alignment)".to_string(),
                    program: "zipalign".to_string(),
                    args: vec![
                        "-f".to_string(),
                        "-p".to_string(),
                        "4".to_string(),
                        art.clone(),
                        format!("{art}.aligned"),
                    ],
                    tool_available: avail("zipalign"),
                },
                SigningStep {
                    label: "Sign APK with apksigner".to_string(),
                    program: "apksigner".to_string(),
                    args: vec![
                        "sign".to_string(),
                        "--ks".to_string(),
                        ks,
                        "--out".to_string(),
                        format!("{art}.signed"),
                        format!("{art}.aligned"),
                    ],
                    tool_available: avail("apksigner"),
                },
            ]
        }
        ExportTarget::Ios => {
            vec![SigningStep {
                label: "Export signed iOS IPA via xcodebuild".to_string(),
                program: "xcodebuild".to_string(),
                args: vec![
                    "-exportArchive".to_string(),
                    "-archivePath".to_string(),
                    art.clone(),
                    "-exportOptionsPlist".to_string(),
                    base_dir
                        .join("ExportOptions.plist")
                        .to_string_lossy()
                        .into_owned(),
                    "-exportPath".to_string(),
                    base_dir.join("ipa").to_string_lossy().into_owned(),
                ],
                tool_available: avail("xcodebuild"),
            }]
        }
        ExportTarget::Web => {
            notes.push("Web bundles use W3C SHA-384 Subresource Integrity (`sri-manifest.json`) verified by `selftest-web.mjs` and `verify_release_checksums`.".to_string());
            vec![]
        }
    };

    if cfg.dry_run {
        notes.push("dryRun=true: no signing tools were executed; checksums and signing-manifest.json were written.".to_string());
    }

    SigningPlanReport {
        ok: true,
        target: cfg.target,
        artifact_path: art,
        dry_run: cfg.dry_run,
        executed: false,
        checksums_file: base_dir
            .join("SHA256SUMS.txt")
            .to_string_lossy()
            .into_owned(),
        manifest_file: base_dir
            .join("signing-manifest.json")
            .to_string_lossy()
            .into_owned(),
        steps,
        notes,
        errors: Vec::new(),
    }
}

/// Refreshes `SHA256SUMS.txt`, writes `signing-manifest.json`, and optionally executes signing steps.
pub fn execute_signing_plan(cfg: &SigningConfig) -> Result<SigningPlanReport, ExportError> {
    let base_dir = artifact_base_dir(&cfg.artifact_path);
    fs::create_dir_all(&base_dir)?;
    let _ = generate_release_checksums(&base_dir)?;

    let mut report = build_signing_plan(cfg);
    if !cfg.dry_run && !report.steps.is_empty() {
        for step in &report.steps {
            if !step.tool_available {
                report.ok = false;
                report.errors.push(format!(
                    "required signing tool '{}' is not available on this host",
                    step.program
                ));
                break;
            }
            let out = Command::new(&step.program).args(&step.args).output()?;
            if !out.status.success() {
                report.ok = false;
                report.errors.push(format!(
                    "signing step '{}' failed ({}): {}",
                    step.label,
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
                break;
            }
            report.executed = true;
        }
    }

    let manifest_bytes = serde_json::to_vec_pretty(&report)?;
    fs::write(base_dir.join("signing-manifest.json"), manifest_bytes)?;
    Ok(report)
}
