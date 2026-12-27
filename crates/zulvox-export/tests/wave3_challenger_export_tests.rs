use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use zulvox_contract::{ProjectTemplate, generate_template};
use zulvox_export::{
    ExportConfig, ExportProfile, ExportTarget, MatrixCase, MatrixTestMode, StageStatus,
    export_project, run_export_matrix, verify_export_target,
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

fn workspace_root() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .canonicalize()
        .expect("workspace root");
    let s = p.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        p
    }
}

fn create_minimal_project(root: &Path, name: &str) {
    let generated = generate_template(ProjectTemplate::ThreeDStarter, name);
    fs::create_dir_all(root.join("scenes")).unwrap();
    fs::create_dir_all(root.join("scripts")).unwrap();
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
fn challenger_x1_non_windows_targets_never_report_test_ok_or_release_ok_on_windows_host() {
    if !cfg!(windows) {
        return;
    }
    let tmp = TempDir::new("zulvox-ch-x1");
    let proj = tmp.path().join("proj");
    create_minimal_project(&proj, "Challenger X1");

    // Probe 1: Matrix without Linux binary (Linux/Mac/Android/iOS all scaffold-only).
    let report = run_export_matrix(
        &[MatrixCase {
            name: "ch-x1".to_string(),
            project_dir: proj.clone(),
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
        &tmp.path().join("matrix"),
        false,
        None,
        None,
    );
    assert!(!report.ok);
    assert_eq!(report.passed_cases, 0);
    for r in &report.results {
        assert!(r.package_ok, "package_ok for {:?}", r.target);
        assert!(r.pak_valid, "pak_valid for {:?}", r.target);
        assert!(
            !r.test_ok,
            "{:?} must NEVER report test_ok=true on Windows host",
            r.target
        );
        assert!(
            !r.release_ok,
            "{:?} must NEVER report release_ok=true on Windows host",
            r.target
        );
        assert_eq!(r.runtime_status, StageStatus::Unsupported);
    }

    // Probe 2: Even if verify_export_target is invoked directly on each exported bundle directory,
    // runtimeExecuted and releaseOk must be false for Linux, macOS, Android, iOS.
    for target in [
        ExportTarget::Linux,
        ExportTarget::Macos,
        ExportTarget::Android,
        ExportTarget::Ios,
    ] {
        let out = tmp.path().join(format!("direct-{}", target.as_str()));
        export_project(&ExportConfig {
            project_root: proj.clone(),
            target,
            out_dir: out.clone(),
            profile: ExportProfile::Release,
            player_bin: None,
            require_tsc: false,
            skip_validation: false,
        })
        .expect("export scaffold");
        let ver = verify_export_target(&out).expect("verify scaffold");
        assert_eq!(ver["runtimeExecuted"], false, "{target:?} ver={ver}");
        assert_eq!(ver["releaseOk"], false, "{target:?} ver={ver}");
        assert_eq!(ver["scaffoldOnly"], true, "{target:?} ver={ver}");
        assert_eq!(ver["runtimeStatus"], "unsupported", "{target:?} ver={ver}");
    }

    // Probe 3: Even with a dummy ELF binary embedded for Linux, when WSL is not invoked/available
    // (or if ELF fails), verify_export_target on Linux bundle never claims releaseOk=true.
    let dummy_elf = tmp.path().join("zulvox-player-linux");
    fs::write(&dummy_elf, b"\x7fELF\x02\x01\x01\x00FAKE_LINUX_ELF_STUB").unwrap();
    let linux_elf_dir = tmp.path().join("linux-elf");
    export_project(&ExportConfig {
        project_root: proj,
        target: ExportTarget::Linux,
        out_dir: linux_elf_dir.clone(),
        profile: ExportProfile::Release,
        player_bin: Some(dummy_elf),
        require_tsc: false,
        skip_validation: false,
    })
    .expect("export linux with stub elf");
    let ver_linux = verify_export_target(&linux_elf_dir).expect("verify linux elf dir");
    assert_eq!(ver_linux["releaseOk"], false);
    assert_eq!(ver_linux["runtimeExecuted"], false);
    assert_eq!(ver_linux["runtimeStatus"], "unsupported");
}

#[test]
fn challenger_x2_browser_verify_real_bundle_and_deliberate_broken_assertion_exits_nonzero() {
    let root = workspace_root();
    let tmp = TempDir::new("zulvox-ch-x2-bv");
    let web_out = tmp.path().join("aether-web");
    let rep = export_project(&ExportConfig {
        project_root: root.join("games/aether-observatory-3d"),
        target: ExportTarget::Web,
        out_dir: web_out.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    })
    .expect("export aether-observatory-3d to web");
    assert!(rep.ok);

    let bv = root.join("tools/browser-verify.mjs");

    // 1. Positive control: real exported bundle passes in headless Chrome/Edge.
    let good = Command::new("node")
        .arg(&bv)
        .arg(&web_out)
        .output()
        .expect("run browser-verify on real web bundle");
    assert!(
        good.status.success(),
        "browser-verify positive control failed: stdout={} stderr={}",
        String::from_utf8_lossy(&good.stdout),
        String::from_utf8_lossy(&good.stderr)
    );
    let good_val: Value = serde_json::from_slice(&good.stdout).unwrap();
    assert_eq!(good_val["ok"], true);
    assert_eq!(good_val["canvasNonEmpty"], true);
    assert!(good_val["totalAssertionsChecked"].as_u64().unwrap_or(0) > 0);

    // 2. Negative control A: break a required `events` assertion in game.bundle.json -> MUST exit non-zero.
    let bad_bundle_dir = tmp.path().join("aether-web-bad-assert");
    copy_dir_all(&web_out, &bad_bundle_dir);
    let bundle_path = bad_bundle_dir.join("game.bundle.json");
    let mut bundle: Value =
        serde_json::from_str(&fs::read_to_string(&bundle_path).unwrap()).unwrap();
    bundle["selftests"]["selftest/solve.json"]["expect"]["events"] =
        json!(["nonexistent-challenger-event"]);
    fs::write(&bundle_path, serde_json::to_vec_pretty(&bundle).unwrap()).unwrap();

    let bad = Command::new("node")
        .arg(&bv)
        .arg(&bad_bundle_dir)
        .output()
        .expect("run browser-verify on broken assertion bundle");
    assert!(
        !bad.status.success(),
        "browser-verify MUST exit non-zero when a required browser assertion is broken: {}",
        String::from_utf8_lossy(&bad.stdout)
    );
    let bad_val: Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert_eq!(bad_val["ok"], false);
    assert!(
        !bad_val["failures"].as_array().unwrap().is_empty(),
        "expected failure details: {bad_val}"
    );
}

fn copy_dir_all(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let e = entry.unwrap();
        let ty = e.file_type().unwrap();
        let target = dst.join(e.file_name());
        if ty.is_dir() {
            copy_dir_all(&e.path(), &target);
        } else if ty.is_file() {
            fs::copy(e.path(), target).unwrap();
        }
    }
}
