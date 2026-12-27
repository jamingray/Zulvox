use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use zulvox_contract::{ProjectTemplate, generate_template};
use zulvox_export::{
    ExportConfig, ExportError, ExportProfile, ExportTarget, ExportVerificationStages, MatrixCase,
    MatrixTestMode, StageStatus, export_project, resolve_player_binary, run_export_matrix,
    run_preflight, verify_export_target,
};

static SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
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

fn create_clean_project(root: &Path, name: &str) {
    let generated = generate_template(ProjectTemplate::ThreeDStarter, name);
    fs::create_dir_all(root.join("scenes")).unwrap();
    fs::create_dir_all(root.join("scripts")).unwrap();
    fs::create_dir_all(root.join("assets")).unwrap();
    fs::create_dir_all(root.join("selftest")).unwrap();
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
    fs::write(
        root.join("selftest/smoke.json"),
        serde_json::to_string_pretty(&json!({
            "selfTest": 1,
            "maxFrames": 60,
            "steps": [{ "frames": 4 }],
            "expect": { "maxNonfinite": 0, "maxScriptErrors": 0 }
        }))
        .unwrap(),
    )
    .unwrap();
}

#[test]
fn negative_control_1_invalid_secondary_scene_fails_content_validation() {
    let tmp = TempDir::new("zulvox-x3-nc1");
    let proj = tmp.path().join("proj");
    create_clean_project(&proj, "NC1 Invalid Secondary Scene");
    fs::write(
        proj.join("scenes/secondary.scene.json"),
        r#"{ "schemaVersion": 999, "meta": { "name": "Bad" } }"#,
    )
    .unwrap();

    let pf = run_preflight(&proj, false);
    assert!(!pf.ok, "invalid secondary scene must fail preflight");
    assert!(
        pf.messages
            .iter()
            .any(|m| m.contains("scenes/secondary.scene.json")),
        "messages={:?}",
        pf.messages
    );
}

#[test]
fn negative_control_2_malformed_timeline_seq_json_fails_content_validation() {
    let tmp = TempDir::new("zulvox-x3-nc2");
    let proj = tmp.path().join("proj");
    create_clean_project(&proj, "NC2 Malformed Sequence");

    fs::write(
        proj.join("assets/bad.seq.json"),
        r#"{ "schemaVersion": 1, "durationS": 2.0, "tracks": [{ "targetEntity": "player", "property": "position", "keyframes": [{ "timeS": 0.0, "badField": 123 }] }] }"#,
    )
    .unwrap();
    let main_path = proj.join("scenes/main.scene.json");
    let mut main_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&main_path).unwrap()).unwrap();
    main_val["assets"]["bad_seq"] = json!({ "kind": "sequence", "path": "assets/bad.seq.json" });
    fs::write(&main_path, serde_json::to_vec_pretty(&main_val).unwrap()).unwrap();

    let pf = run_preflight(&proj, false);
    assert!(!pf.ok, "malformed .seq.json must fail preflight");
    assert!(
        pf.messages
            .iter()
            .any(|m| m.contains("bad.seq.json") || m.contains("sequence")),
        "messages={:?}",
        pf.messages
    );
}

#[test]
fn negative_control_3_missing_material_asset_fails_content_validation() {
    let tmp = TempDir::new("zulvox-x3-nc3");
    let proj = tmp.path().join("proj");
    create_clean_project(&proj, "NC3 Missing Material");

    let main_path = proj.join("scenes/main.scene.json");
    let mut main_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&main_path).unwrap()).unwrap();
    main_val["assets"]["missing_mat"] =
        json!({ "kind": "material", "path": "assets/missing.mat.json" });
    fs::write(&main_path, serde_json::to_vec_pretty(&main_val).unwrap()).unwrap();

    let pf = run_preflight(&proj, false);
    assert!(!pf.ok, "missing material asset must fail preflight");
    assert!(
        pf.messages.iter().any(|m| m.contains("missing.mat.json")),
        "messages={:?}",
        pf.messages
    );
}

#[test]
fn negative_control_4_wrong_expected_digest_fails_digest_stage() {
    let root = {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .canonicalize()
            .unwrap();
        let s = p.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            PathBuf::from(stripped)
        } else {
            p
        }
    };
    let Some(player_bin) =
        resolve_player_binary(ExportTarget::Windows, ExportProfile::Release, None)
            .or_else(|| resolve_player_binary(ExportTarget::Windows, ExportProfile::Debug, None))
    else {
        return;
    };
    if !cfg!(windows) {
        return;
    }

    let tmp = TempDir::new("zulvox-x3-nc4");
    let cases = vec![MatrixCase {
        name: "key-door-3d-bad-digest".to_string(),
        project_dir: root.join("benchmarks/key-door-3d"),
        mode: MatrixTestMode::SelfTest("solve".to_string()),
        expected_digest: Some("0".repeat(64)),
    }];
    let report = run_export_matrix(
        &cases,
        &[ExportTarget::Windows],
        ExportProfile::Release,
        &tmp.path().join("matrix"),
        false,
        Some(&player_bin),
        None,
    );
    assert!(!report.ok);
    assert_eq!(report.failed_cases, 1);
    let res = &report.results[0];
    assert!(!res.ok);
    assert!(!res.release_ok);
    assert_eq!(res.digest_match, Some(false));
    assert_eq!(res.stages.digest_comparison, StageStatus::Failed);
    assert_eq!(res.stages.package, StageStatus::Passed);
    assert_eq!(res.stages.scenario, StageStatus::Passed);
}

#[test]
fn negative_control_5_skipped_stage_and_empty_expect_web_scenario_fail() {
    // 5a. Any missing/skipped required stage marks release_ok = false.
    let stages = ExportVerificationStages {
        package: StageStatus::Passed,
        content_validation: StageStatus::Passed,
        native_build: StageStatus::Passed,
        launch: StageStatus::Passed,
        rendered_frame: StageStatus::Skipped,
        scenario: StageStatus::Passed,
        digest_comparison: StageStatus::Passed,
        signing: StageStatus::Passed,
    };
    let req_with_render =
        ExportVerificationStages::required_stages(ExportTarget::Windows, true, true, true);
    assert!(
        !stages.release_ok_for(&req_with_render),
        "skipped rendered_frame must mark release_ok = false"
    );

    // 5b. Web selftest with empty expect: {} fails verify_export_target.
    let tmp = TempDir::new("zulvox-x3-nc5");
    let proj = tmp.path().join("proj");
    create_clean_project(&proj, "NC5 Empty Expect");
    fs::write(
        proj.join("selftest/smoke.json"),
        r#"{ "selfTest": 1, "maxFrames": 60, "steps": [{ "frames": 4 }], "expect": {} }"#,
    )
    .unwrap();
    let web_out = tmp.path().join("web-out");
    export_project(&ExportConfig {
        project_root: proj,
        target: ExportTarget::Web,
        out_dir: web_out.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    })
    .expect("export web bundle");

    let ver = verify_export_target(&web_out).expect("verify web bundle");
    assert_eq!(
        ver["ok"], false,
        "empty expect web scenario must fail: {ver}"
    );
    assert_eq!(ver["releaseOk"], false);
    assert_eq!(ver["stages"]["scenario"], "failed");
}

#[test]
fn negative_control_6_unavailable_target_reports_scaffold_unsupported_and_release_ok_false() {
    let tmp = TempDir::new("zulvox-x3-nc6");
    let proj = tmp.path().join("proj");
    create_clean_project(&proj, "NC6 Unavailable Target");

    // 6a. Missing player_bin for Windows fails with UnsupportedTarget.
    let missing_bin = tmp.path().join("nonexistent-player.exe");
    let err = export_project(&ExportConfig {
        project_root: proj.clone(),
        target: ExportTarget::Windows,
        out_dir: tmp.path().join("win-missing"),
        profile: ExportProfile::Release,
        player_bin: Some(missing_bin.clone()),
        require_tsc: false,
        skip_validation: false,
    })
    .expect_err("missing player binary must fail");
    assert!(matches!(err, ExportError::UnsupportedTarget(_)));

    // 6b. Android / iOS / portable Linux report scaffold_only + runtimeStatus=unsupported + releaseOk=false.
    let matrix = run_export_matrix(
        &[MatrixCase {
            name: "nc6".to_string(),
            project_dir: proj,
            mode: MatrixTestMode::SelfTest("smoke".to_string()),
            expected_digest: None,
        }],
        &[
            ExportTarget::Linux,
            ExportTarget::Macos,
            ExportTarget::Android,
            ExportTarget::Ios,
        ],
        ExportProfile::Release,
        &tmp.path().join("matrix-nc6"),
        false,
        None,
        Some(&missing_bin),
    );
    assert!(!matrix.ok);
    assert_eq!(matrix.passed_cases, 0);
    assert_eq!(matrix.failed_cases, 4);
    for r in &matrix.results {
        assert!(r.package_ok, "package_ok should be true for {:?}", r.target);
        assert!(
            r.scaffold_only,
            "scaffold_only must be true for {:?}",
            r.target
        );
        assert!(!r.test_ok, "test_ok must be false for {:?}", r.target);
        assert!(!r.release_ok, "release_ok must be false for {:?}", r.target);
        assert_eq!(r.runtime_status, StageStatus::Unsupported);
        assert_eq!(r.stages.launch, StageStatus::Unsupported);
    }
}
