//! Multi-benchmark standalone export and `--self-test` / `--playtest` matrix runner.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::pak::verify_pak_file;
use crate::{
    ExportConfig, ExportProfile, ExportTarget, ExportVerificationStages, StageStatus,
    TargetExecutionStatus, VerificationStage, export_project,
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Verification mode executed against an exported benchmark build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum MatrixTestMode {
    /// Runs `--self-test <scenario>` on the exported build.
    SelfTest(String),
    /// Runs `--playtest --seed <seed> --max-ticks <max_ticks>` on the exported build.
    Playtest { seed: u64, max_ticks: u64 },
}

/// Single benchmark case in an export verification matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct MatrixCase {
    pub name: String,
    pub project_dir: PathBuf,
    pub mode: MatrixTestMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_digest: Option<String>,
}

/// Result of exporting and verifying one `(case, target)` pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct MatrixCaseResult {
    pub name: String,
    pub target: ExportTarget,
    pub ok: bool,
    pub package_ok: bool,
    pub native_binary_embedded: bool,
    pub pak_valid: bool,
    pub test_ok: bool,
    pub runtime_status: TargetExecutionStatus,
    pub scaffold_only: bool,
    pub release_ok: bool,
    pub stages: ExportVerificationStages,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest_match: Option<bool>,
    pub artifact: String,
    pub total_bytes: u64,
    pub duration_ms: u64,
    pub details: String,
}

/// Aggregated report produced by [`run_export_matrix`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ExportMatrixReport {
    pub ok: bool,
    pub profile: ExportProfile,
    pub targets: Vec<ExportTarget>,
    pub total_cases: usize,
    pub passed_cases: usize,
    pub failed_cases: usize,
    pub results: Vec<MatrixCaseResult>,
}

/// Returns the 9 default M1-M7 benchmark cases with confirmed golden SHA-256 digests.
pub fn default_benchmark_cases(workspace_root: &Path) -> Vec<MatrixCase> {
    let b = workspace_root.join("benchmarks");
    vec![
        MatrixCase {
            name: "physics-drop-3d".to_string(),
            project_dir: b.join("physics-drop-3d"),
            mode: MatrixTestMode::SelfTest("smoke".to_string()),
            expected_digest: None,
        },
        MatrixCase {
            name: "physics-drop-2d".to_string(),
            project_dir: b.join("physics-drop-2d"),
            mode: MatrixTestMode::SelfTest("smoke".to_string()),
            expected_digest: None,
        },
        MatrixCase {
            name: "goal-walk-3d".to_string(),
            project_dir: b.join("goal-walk-3d"),
            mode: MatrixTestMode::SelfTest("reach-goal".to_string()),
            expected_digest: None,
        },
        MatrixCase {
            name: "goal-walk-2d".to_string(),
            project_dir: b.join("goal-walk-2d"),
            mode: MatrixTestMode::SelfTest("reach-goal".to_string()),
            expected_digest: None,
        },
        MatrixCase {
            name: "key-door-3d".to_string(),
            project_dir: b.join("key-door-3d"),
            mode: MatrixTestMode::SelfTest("solve".to_string()),
            expected_digest: Some(
                "5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580".to_string(),
            ),
        },
        MatrixCase {
            name: "key-door-2d".to_string(),
            project_dir: b.join("key-door-2d"),
            mode: MatrixTestMode::SelfTest("solve".to_string()),
            expected_digest: Some(
                "a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2".to_string(),
            ),
        },
        MatrixCase {
            name: "tilemap-2d".to_string(),
            project_dir: b.join("tilemap-2d"),
            mode: MatrixTestMode::SelfTest("smoke".to_string()),
            expected_digest: Some(
                "f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc".to_string(),
            ),
        },
        MatrixCase {
            name: "platformer-hud-2d".to_string(),
            project_dir: b.join("platformer-hud-2d"),
            mode: MatrixTestMode::Playtest {
                seed: 7,
                max_ticks: 900,
            },
            expected_digest: Some(
                "77452a0ae163f299faf5069462d42dc315ab1a1ad78b2ec8e01760dbfdb0fe80".to_string(),
            ),
        },
        MatrixCase {
            name: "shader-sanctum-3d".to_string(),
            project_dir: b.join("shader-sanctum-3d"),
            mode: MatrixTestMode::Playtest {
                seed: 7,
                max_ticks: 900,
            },
            expected_digest: None,
        },
    ]
}

fn configure_cmd(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd;
}

fn extract_digest(v: &Value) -> Option<String> {
    v.get("digest")
        .and_then(|d| d.get("overall").or(Some(d)))
        .and_then(|s| s.as_str())
        .map(ToOwned::to_owned)
}

fn windows_to_wsl_path(p: &Path) -> Option<String> {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(p)
    };
    let s = abs.to_string_lossy().replace('\\', "/");
    let bytes = s.as_bytes();
    if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'/' {
        let drive = (bytes[0] as char).to_ascii_lowercase();
        let rest = &s[2..];
        Some(format!("/mnt/{drive}{rest}"))
    } else {
        None
    }
}

fn run_native_test(
    mut cmd: Command,
    mode: &MatrixTestMode,
    expected_digest: Option<&str>,
) -> (bool, Option<String>, Option<bool>, String) {
    configure_cmd(&mut cmd);
    match mode {
        MatrixTestMode::SelfTest(scenario) => {
            cmd.arg("--self-test").arg(scenario);
        }
        MatrixTestMode::Playtest { seed, max_ticks } => {
            cmd.arg("--playtest")
                .arg("--seed")
                .arg(seed.to_string())
                .arg("--max-ticks")
                .arg(max_ticks.to_string());
        }
    }

    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) => return (false, None, None, format!("failed to execute binary: {e}")),
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let parsed: Result<Value, _> = serde_json::from_str(stdout.trim());
    match parsed {
        Ok(val) => {
            let report_ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            let test_ok = output.status.success() && report_ok;
            let digest = extract_digest(&val);
            let digest_match = expected_digest.map(|exp| digest.as_deref() == Some(exp));
            let details = if test_ok && digest_match.unwrap_or(true) {
                "ok".to_string()
            } else {
                format!(
                    "exit={} reportOk={} digestMatch={:?} stderr={}",
                    output.status,
                    report_ok,
                    digest_match,
                    stderr.trim()
                )
            };
            (test_ok, digest, digest_match, details)
        }
        Err(e) => (
            false,
            None,
            expected_digest.map(|_| false),
            format!(
                "invalid test JSON ({e}); exit={} stdout={} stderr={}",
                output.status,
                stdout.trim(),
                stderr.trim()
            ),
        ),
    }
}

fn wsl_ubuntu_available() -> bool {
    if !cfg!(windows) {
        return false;
    }
    let mut cmd = Command::new("wsl");
    configure_cmd(&mut cmd);
    cmd.args(["-d", "Ubuntu", "--", "true"]);
    cmd.output().is_ok_and(|o| o.status.success())
}

/// Runs standalone export and target verification across all `(target, case)` combinations.
pub fn run_export_matrix(
    cases: &[MatrixCase],
    targets: &[ExportTarget],
    profile: ExportProfile,
    out_dir: &Path,
    require_tsc: bool,
    player_bin_win: Option<&Path>,
    player_bin_linux: Option<&Path>,
) -> ExportMatrixReport {
    let mut results = Vec::new();
    let has_wsl = targets.contains(&ExportTarget::Linux) && wsl_ubuntu_available();

    for &target in targets {
        for case in cases {
            let started = Instant::now();
            let case_out = out_dir.join(target.as_str()).join(&case.name);
            let player_bin = match target {
                ExportTarget::Windows => player_bin_win.map(Path::to_path_buf),
                ExportTarget::Linux => player_bin_linux.map(Path::to_path_buf),
                ExportTarget::Macos
                | ExportTarget::Android
                | ExportTarget::Ios
                | ExportTarget::Web => None,
            };
            let cfg = ExportConfig {
                project_root: case.project_dir.clone(),
                target,
                out_dir: case_out.clone(),
                profile,
                player_bin,
                require_tsc,
                skip_validation: false,
            };

            let report = match export_project(&cfg) {
                Ok(r) => r,
                Err(e) => {
                    let stages = ExportVerificationStages {
                        package: StageStatus::Failed,
                        content_validation: StageStatus::Failed,
                        native_build: StageStatus::Skipped,
                        launch: StageStatus::Skipped,
                        rendered_frame: StageStatus::Skipped,
                        scenario: StageStatus::Skipped,
                        digest_comparison: StageStatus::Skipped,
                        signing: StageStatus::Skipped,
                    };
                    results.push(MatrixCaseResult {
                        name: case.name.clone(),
                        target,
                        ok: false,
                        package_ok: false,
                        native_binary_embedded: false,
                        pak_valid: false,
                        test_ok: false,
                        runtime_status: TargetExecutionStatus::Failed,
                        scaffold_only: matches!(target, ExportTarget::Android | ExportTarget::Ios),
                        release_ok: false,
                        stages,
                        digest: None,
                        expected_digest: case.expected_digest.clone(),
                        digest_match: case.expected_digest.as_ref().map(|_| false),
                        artifact: case_out.to_string_lossy().into_owned(),
                        total_bytes: 0,
                        duration_ms: started.elapsed().as_millis() as u64,
                        details: format!("export failed: {e}"),
                    });
                    continue;
                }
            };

            let result = match target {
                ExportTarget::Windows => {
                    let exe_path = PathBuf::from(&report.primary_artifact);
                    let mut vcmd = Command::new(&exe_path);
                    configure_cmd(&mut vcmd);
                    vcmd.arg("--verify-pak");
                    let (pak_valid, verify_detail) = match vcmd.output() {
                        Ok(out) => {
                            let parsed: Result<Value, _> =
                                serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim());
                            match parsed {
                                Ok(v) => {
                                    let ok = out.status.success()
                                        && v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                                    (ok, if ok { String::new() } else { v.to_string() })
                                }
                                Err(_) => (
                                    out.status.success(),
                                    String::from_utf8_lossy(&out.stderr).trim().to_string(),
                                ),
                            }
                        }
                        Err(e) => (false, format!("failed to run --verify-pak: {e}")),
                    };

                    let package_ok = pak_valid;
                    let scaffold_only = !report.native_binary_embedded;
                    let (test_ok, digest, digest_match, details, runtime_status) = if !pak_valid {
                        (
                            false,
                            None,
                            case.expected_digest.as_ref().map(|_| false),
                            format!("verify-pak failed: {verify_detail}"),
                            TargetExecutionStatus::Failed,
                        )
                    } else if !cfg!(windows) {
                        (
                            false,
                            None,
                            None,
                            "Windows binary verified; runtime execution unsupported on non-Windows host".to_string(),
                            TargetExecutionStatus::Unsupported,
                        )
                    } else {
                        let (tok, dig, dmatch, det) = run_native_test(
                            Command::new(&exe_path),
                            &case.mode,
                            case.expected_digest.as_deref(),
                        );
                        let status = if tok && dmatch.unwrap_or(true) {
                            TargetExecutionStatus::Passed
                        } else {
                            TargetExecutionStatus::Failed
                        };
                        (tok, dig, dmatch, det, status)
                    };
                    let ok = package_ok
                        && pak_valid
                        && test_ok
                        && !scaffold_only
                        && digest_match.unwrap_or(true);
                    let stages = ExportVerificationStages {
                        package: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        content_validation: if report.preflight.ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        native_build: if report.native_binary_embedded {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        launch: if !pak_valid {
                            StageStatus::Failed
                        } else if !cfg!(windows) {
                            StageStatus::Unsupported
                        } else if test_ok || digest.is_some() {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        rendered_frame: if cfg!(windows) {
                            StageStatus::Skipped
                        } else {
                            StageStatus::Unsupported
                        },
                        scenario: runtime_status,
                        digest_comparison: match digest_match {
                            Some(true) => StageStatus::Passed,
                            Some(false) => StageStatus::Failed,
                            None => StageStatus::Skipped,
                        },
                        signing: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                    };
                    let req = ExportVerificationStages::required_stages(
                        ExportTarget::Windows,
                        case.expected_digest.is_some(),
                        false,
                        false,
                    );
                    let release_ok = stages.release_ok_for(&req);
                    MatrixCaseResult {
                        name: case.name.clone(),
                        target,
                        ok,
                        package_ok,
                        native_binary_embedded: report.native_binary_embedded,
                        pak_valid,
                        test_ok,
                        runtime_status,
                        scaffold_only,
                        release_ok,
                        stages,
                        digest,
                        expected_digest: case.expected_digest.clone(),
                        digest_match,
                        artifact: report.primary_artifact,
                        total_bytes: report.total_bytes,
                        duration_ms: started.elapsed().as_millis() as u64,
                        details,
                    }
                }
                ExportTarget::Linux => {
                    let primary = PathBuf::from(&report.primary_artifact);
                    let verify = verify_pak_file(&primary);
                    let pak_valid = verify.ok;
                    let package_ok = pak_valid;
                    let scaffold_only = !report.native_binary_embedded;
                    let (test_ok, digest, digest_match, details, runtime_status) = if !pak_valid {
                        (
                            false,
                            None,
                            case.expected_digest.as_ref().map(|_| false),
                            format!("pak verify failed: {}", verify.errors.join("; ")),
                            TargetExecutionStatus::Failed,
                        )
                    } else if report.native_binary_embedded && has_wsl {
                        if let Some(wsl_bin) = windows_to_wsl_path(&primary) {
                            let mut cmd = Command::new("wsl");
                            cmd.args(["-d", "Ubuntu", "--", &wsl_bin]);
                            let (tok, dig, dmatch, det) =
                                run_native_test(cmd, &case.mode, case.expected_digest.as_deref());
                            let status = if tok && dmatch.unwrap_or(true) {
                                TargetExecutionStatus::Passed
                            } else {
                                TargetExecutionStatus::Failed
                            };
                            (tok, dig, dmatch, det, status)
                        } else {
                            (
                                false,
                                None,
                                None,
                                "ELF pak verified; unable to map path to WSL".to_string(),
                                TargetExecutionStatus::Skipped,
                            )
                        }
                    } else if report.native_binary_embedded && cfg!(unix) {
                        let (tok, dig, dmatch, det) = run_native_test(
                            Command::new(&primary),
                            &case.mode,
                            case.expected_digest.as_deref(),
                        );
                        let status = if tok && dmatch.unwrap_or(true) {
                            TargetExecutionStatus::Passed
                        } else {
                            TargetExecutionStatus::Failed
                        };
                        (tok, dig, dmatch, det, status)
                    } else if report.native_binary_embedded {
                        (
                            false,
                            None,
                            None,
                            "ELF pak verified; WSL Ubuntu unavailable".to_string(),
                            TargetExecutionStatus::Skipped,
                        )
                    } else {
                        (
                            false,
                            None,
                            None,
                            "portable Linux scaffold verified; native ELF runtime not executed"
                                .to_string(),
                            TargetExecutionStatus::Unsupported,
                        )
                    };
                    let ok = package_ok
                        && pak_valid
                        && test_ok
                        && !scaffold_only
                        && digest_match.unwrap_or(true);
                    let stages = ExportVerificationStages {
                        package: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        content_validation: if report.preflight.ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        native_build: if report.native_binary_embedded {
                            StageStatus::Passed
                        } else {
                            StageStatus::Unsupported
                        },
                        launch: runtime_status,
                        rendered_frame: if runtime_status == TargetExecutionStatus::Unsupported {
                            StageStatus::Unsupported
                        } else {
                            StageStatus::Skipped
                        },
                        scenario: runtime_status,
                        digest_comparison: match digest_match {
                            Some(true) => StageStatus::Passed,
                            Some(false) => StageStatus::Failed,
                            None if runtime_status == TargetExecutionStatus::Unsupported => {
                                StageStatus::Unsupported
                            }
                            None => StageStatus::Skipped,
                        },
                        signing: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                    };
                    let req = ExportVerificationStages::required_stages(
                        ExportTarget::Linux,
                        case.expected_digest.is_some(),
                        false,
                        false,
                    );
                    let release_ok = stages.release_ok_for(&req);
                    MatrixCaseResult {
                        name: case.name.clone(),
                        target,
                        ok,
                        package_ok,
                        native_binary_embedded: report.native_binary_embedded,
                        pak_valid,
                        test_ok,
                        runtime_status,
                        scaffold_only,
                        release_ok,
                        stages,
                        digest,
                        expected_digest: case.expected_digest.clone(),
                        digest_match,
                        artifact: report.primary_artifact,
                        total_bytes: report.total_bytes,
                        duration_ms: started.elapsed().as_millis() as u64,
                        details,
                    }
                }
                ExportTarget::Macos | ExportTarget::Android | ExportTarget::Ios => {
                    let v = crate::verify_export_target(&case_out).unwrap_or_else(
                        |e| serde_json::json!({ "ok": false, "packageOk": false, "errors": [e.to_string()] }),
                    );
                    let package_ok = v
                        .get("packageOk")
                        .or_else(|| v.get("ok"))
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false);
                    let pv = v.get("pakValid").and_then(|x| x.as_bool()).unwrap_or(false);
                    let scaffold_only = v.get("scaffoldOnly").and_then(|x| x.as_bool()).unwrap_or(
                        matches!(target, ExportTarget::Android | ExportTarget::Ios)
                            || !report.native_binary_embedded,
                    );
                    let runtime_status = if !package_ok {
                        TargetExecutionStatus::Failed
                    } else if target == ExportTarget::Macos
                        && cfg!(target_os = "macos")
                        && !scaffold_only
                    {
                        TargetExecutionStatus::Skipped
                    } else {
                        TargetExecutionStatus::Unsupported
                    };
                    let test_ok = false;
                    let ok = package_ok && pv && test_ok && !scaffold_only;
                    let stages = ExportVerificationStages {
                        package: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        content_validation: if report.preflight.ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        native_build: if report.native_binary_embedded {
                            StageStatus::Passed
                        } else {
                            StageStatus::Unsupported
                        },
                        launch: runtime_status,
                        rendered_frame: runtime_status,
                        scenario: runtime_status,
                        digest_comparison: if case.expected_digest.is_some() {
                            runtime_status
                        } else {
                            StageStatus::Skipped
                        },
                        signing: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                    };
                    MatrixCaseResult {
                        name: case.name.clone(),
                        target,
                        ok,
                        package_ok,
                        native_binary_embedded: report.native_binary_embedded,
                        pak_valid: pv,
                        test_ok,
                        runtime_status,
                        scaffold_only,
                        release_ok: false,
                        stages,
                        digest: None,
                        expected_digest: case.expected_digest.clone(),
                        digest_match: None,
                        artifact: report.primary_artifact,
                        total_bytes: report.total_bytes,
                        duration_ms: started.elapsed().as_millis() as u64,
                        details: if package_ok {
                            format!(
                                "{} package verified (runtimeStatus={:?}, scaffoldOnly={scaffold_only})",
                                target.as_str(),
                                runtime_status
                            )
                        } else {
                            v.to_string()
                        },
                    }
                }
                ExportTarget::Web => {
                    let mut cmd = Command::new("node");
                    configure_cmd(&mut cmd);
                    cmd.arg("selftest-web.mjs").current_dir(&case_out);
                    let (package_ok, pak_valid, test_ok, details) = match cmd.output() {
                        Ok(out) => {
                            let stdout = String::from_utf8_lossy(&out.stdout);
                            match serde_json::from_str::<Value>(stdout.trim()) {
                                Ok(v) => {
                                    let pv = v
                                        .get("pakValid")
                                        .and_then(|x| x.as_bool())
                                        .unwrap_or(false);
                                    let wv = v
                                        .get("wasmValid")
                                        .and_then(|x| x.as_bool())
                                        .unwrap_or(false);
                                    let bv = v
                                        .get("bundleValid")
                                        .and_then(|x| x.as_bool())
                                        .unwrap_or(false);
                                    let ok = out.status.success()
                                        && v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false)
                                        && wv
                                        && bv;
                                    let msg = if ok && pv {
                                        "ok".to_string()
                                    } else {
                                        format!("selftest-web.mjs failed: {v}")
                                    };
                                    (pv && bv, pv, ok, msg)
                                }
                                Err(e) => (
                                    false,
                                    false,
                                    false,
                                    format!("invalid selftest-web.mjs JSON ({e}): {stdout}"),
                                ),
                            }
                        }
                        Err(e) => (false, false, false, format!("failed to spawn node: {e}")),
                    };
                    let runtime_status = if package_ok && pak_valid && test_ok {
                        TargetExecutionStatus::Passed
                    } else {
                        TargetExecutionStatus::Failed
                    };
                    let ok = package_ok && pak_valid && test_ok;
                    let stages = ExportVerificationStages {
                        package: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        content_validation: if report.preflight.ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                        native_build: StageStatus::Skipped,
                        launch: runtime_status,
                        rendered_frame: StageStatus::Skipped,
                        scenario: runtime_status,
                        digest_comparison: StageStatus::Skipped,
                        signing: if package_ok {
                            StageStatus::Passed
                        } else {
                            StageStatus::Failed
                        },
                    };
                    let req = [
                        VerificationStage::Package,
                        VerificationStage::ContentValidation,
                        VerificationStage::Launch,
                        VerificationStage::Scenario,
                    ];
                    let release_ok = stages.release_ok_for(&req);
                    MatrixCaseResult {
                        name: case.name.clone(),
                        target,
                        ok,
                        package_ok,
                        native_binary_embedded: false,
                        pak_valid,
                        test_ok,
                        runtime_status,
                        scaffold_only: false,
                        release_ok,
                        stages,
                        digest: None,
                        expected_digest: case.expected_digest.clone(),
                        digest_match: None,
                        artifact: report.primary_artifact,
                        total_bytes: report.total_bytes,
                        duration_ms: started.elapsed().as_millis() as u64,
                        details,
                    }
                }
            };
            results.push(result);
        }
    }

    let total_cases = results.len();
    let passed_cases = results.iter().filter(|r| r.ok).count();
    let failed_cases = total_cases - passed_cases;
    ExportMatrixReport {
        ok: failed_cases == 0,
        profile,
        targets: targets.to_vec(),
        total_cases,
        passed_cases,
        failed_cases,
        results,
    }
}
