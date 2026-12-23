use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zulvox_export::{embed_pak_into_executable, pack_project_to_file};

const PLAYER_BIN: &str = env!("CARGO_BIN_EXE_zulvox-player");
const KEY_DOOR_3D_DIGEST: &str = "5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zulvox-player-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

fn parse_stdout_json(bytes: &[u8]) -> serde_json::Value {
    let text = std::str::from_utf8(bytes).expect("stdout must be valid UTF-8");
    serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("stdout was not clean JSON ({e}):\n{text}"))
}

#[test]
fn project_key_door_3d_selftest_matches_golden_digest() {
    let project = workspace_root().join("benchmarks/key-door-3d");
    let temp = TempDirGuard::new("keydoor-selftest");
    let out_file = temp.path().join("selftest.json");

    let output = Command::new(PLAYER_BIN)
        .arg("--project")
        .arg(&project)
        .arg("--self-test")
        .arg("solve")
        .arg("--out")
        .arg(&out_file)
        .output()
        .expect("run zulvox-player");

    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = parse_stdout_json(&output.stdout);
    assert_eq!(report["ok"], true, "report: {report}");
    assert_eq!(
        report["digest"]["overall"], KEY_DOOR_3D_DIGEST,
        "unexpected digest: {report}"
    );
    assert_eq!(report["scriptErrors"], 0);
    assert_eq!(report["nonfiniteScrubbed"], 0);

    let file_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out_file).expect("read --out file"))
            .expect("parse --out JSON");
    assert_eq!(file_json, report);
}

#[test]
fn embedded_goal_walk_2d_verify_and_selftest_and_tamper_detection() {
    let project = workspace_root().join("benchmarks/goal-walk-2d");
    let temp = TempDirGuard::new("goalwalk-embedded");
    let pak_path = temp.path().join("goal-walk-2d.zpak");
    let exe_name = if cfg!(windows) {
        "goal-walk-2d.exe"
    } else {
        "goal-walk-2d"
    };
    let standalone_exe = temp.path().join(exe_name);

    let manifest = pack_project_to_file(&project, &pak_path).expect("pack goal-walk-2d");
    assert!(manifest.entry_count > 0);
    let pak_bytes = fs::read(&pak_path).expect("read packed .zpak");
    embed_pak_into_executable(Path::new(PLAYER_BIN), &pak_bytes, &standalone_exe)
        .expect("embed pak into standalone player");

    // 1. Standalone executable --verify-pak
    let verify_out = Command::new(&standalone_exe)
        .arg("--verify-pak")
        .output()
        .expect("run standalone --verify-pak");
    assert_eq!(
        verify_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&verify_out.stderr)
    );
    let verify_json = parse_stdout_json(&verify_out.stdout);
    assert_eq!(verify_json["ok"], true, "verify report: {verify_json}");
    assert_eq!(verify_json["embedded"], true);
    assert_eq!(verify_json["archiveSha256"], manifest.archive_sha256);

    // 2. Standalone executable --self-test reach-goal (goal-walk-2d scenario)
    let st_out = Command::new(&standalone_exe)
        .arg("--self-test")
        .arg("reach-goal")
        .output()
        .expect("run standalone --self-test reach-goal");
    assert_eq!(
        st_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&st_out.stderr)
    );
    let st_json = parse_stdout_json(&st_out.stdout);
    assert_eq!(st_json["ok"], true, "selftest report: {st_json}");
    assert_eq!(st_json["nonfiniteScrubbed"], 0);
    assert!(
        st_json["goalsReached"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "expected at least one goal reached: {st_json}"
    );

    // 3. Explicit --pak invocation matches embedded self-test digest identically
    let pak_st_out = Command::new(PLAYER_BIN)
        .arg("--pak")
        .arg(&pak_path)
        .arg("--self-test")
        .arg("reach-goal")
        .output()
        .expect("run zulvox-player --pak --self-test reach-goal");
    assert_eq!(
        pak_st_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&pak_st_out.stderr)
    );
    let pak_st_json = parse_stdout_json(&pak_st_out.stdout);
    assert_eq!(pak_st_json["ok"], true);
    assert_eq!(pak_st_json["digest"], st_json["digest"]);

    // 4. Standalone executable --playtest
    let pt_out = Command::new(&standalone_exe)
        .arg("--playtest")
        .arg("--max-ticks")
        .arg("600")
        .output()
        .expect("run standalone --playtest");
    assert_eq!(
        pt_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&pt_out.stderr)
    );
    let pt_json = parse_stdout_json(&pt_out.stdout);
    assert_eq!(pt_json["ok"], true, "playtest report: {pt_json}");

    // 5. Tampered single byte in .zpak fails --verify-pak cleanly with exit 1
    let tampered_pak = temp.path().join("tampered.zpak");
    let mut tampered_bytes = pak_bytes;
    let payload_idx = tampered_bytes.len() - 40;
    tampered_bytes[payload_idx] ^= 0x01;
    fs::write(&tampered_pak, &tampered_bytes).expect("write tampered pak");

    let bad_verify = Command::new(PLAYER_BIN)
        .arg("--pak")
        .arg(&tampered_pak)
        .arg("--verify-pak")
        .output()
        .expect("run --verify-pak on tampered pak");
    assert_eq!(bad_verify.status.code(), Some(1));
    let bad_json = parse_stdout_json(&bad_verify.stdout);
    assert_eq!(bad_json["ok"], false);
    assert!(
        bad_json["errors"]
            .as_array()
            .is_some_and(|errs| !errs.is_empty()),
        "expected error messages in {bad_json}"
    );
}

#[test]
fn raw_player_without_embedded_pak_reports_clear_error() {
    let output = Command::new(PLAYER_BIN)
        .arg("--self-test")
        .arg("smoke")
        .output()
        .expect("run raw zulvox-player without pak or project");

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--pak") && stderr.contains("--project"),
        "expected guidance mentioning --pak and --project, got: {stderr}"
    );
}

#[test]
fn macos_app_bundle_resources_pak_auto_discovery() {
    let project = workspace_root().join("benchmarks/goal-walk-2d");
    let temp = TempDirGuard::new("macos-app-bundle");
    let macos_dir = temp.path().join("Demo.app/Contents/MacOS");
    let resources_dir = temp.path().join("Demo.app/Contents/Resources");
    fs::create_dir_all(&macos_dir).expect("create MacOS dir");
    fs::create_dir_all(&resources_dir).expect("create Resources dir");

    let exe_name = if cfg!(windows) { "demo.exe" } else { "demo" };
    let bundled_exe = macos_dir.join(exe_name);
    fs::copy(PLAYER_BIN, &bundled_exe).expect("copy player into .app/Contents/MacOS");

    let pak_path = resources_dir.join("demo.zpak");
    let manifest = pack_project_to_file(&project, &pak_path).expect("pack goal-walk-2d");

    // 1. --verify-pak with no flags discovers Contents/Resources/demo.zpak.
    let verify_out = Command::new(&bundled_exe)
        .arg("--verify-pak")
        .output()
        .expect("run bundled player --verify-pak");
    assert_eq!(
        verify_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&verify_out.stderr)
    );
    let verify_json = parse_stdout_json(&verify_out.stdout);
    assert_eq!(verify_json["ok"], true, "verify report: {verify_json}");
    assert_eq!(verify_json["embedded"], false);
    assert_eq!(verify_json["archiveSha256"], manifest.archive_sha256);

    // 2. --self-test reach-goal with no --pak/--project flags runs from Resources/demo.zpak.
    let st_out = Command::new(&bundled_exe)
        .arg("--self-test")
        .arg("reach-goal")
        .output()
        .expect("run bundled player --self-test reach-goal");
    assert_eq!(
        st_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&st_out.stderr)
    );
    let st_json = parse_stdout_json(&st_out.stdout);
    assert_eq!(st_json["ok"], true, "selftest report: {st_json}");

    // 3. Explicit --pak matches bundle digest identically.
    let pak_st_out = Command::new(PLAYER_BIN)
        .arg("--pak")
        .arg(&pak_path)
        .arg("--self-test")
        .arg("reach-goal")
        .output()
        .expect("run explicit --pak --self-test reach-goal");
    assert_eq!(pak_st_out.status.code(), Some(0));
    let pak_st_json = parse_stdout_json(&pak_st_out.stdout);
    assert_eq!(pak_st_json["digest"], st_json["digest"]);
}

#[test]
fn cli_rejects_unpaired_or_invalid_render_resolution_and_window_mode() {
    let project = workspace_root().join("benchmarks/key-door-3d");

    let unpaired = Command::new(PLAYER_BIN)
        .arg("--project")
        .arg(&project)
        .arg("--render-width")
        .arg("1280")
        .output()
        .expect("run zulvox-player with unpaired --render-width");
    assert_eq!(unpaired.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&unpaired.stderr).contains("--render-height"));

    let out_of_range = Command::new(PLAYER_BIN)
        .arg("--project")
        .arg(&project)
        .arg("--render-width")
        .arg("8000")
        .arg("--render-height")
        .arg("720")
        .output()
        .expect("run zulvox-player with out-of-range --render-width");
    assert_eq!(out_of_range.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out_of_range.stderr).contains("64 and 7680"));

    let bad_mode = Command::new(PLAYER_BIN)
        .arg("--project")
        .arg(&project)
        .arg("--window-mode")
        .arg("invalid_mode")
        .output()
        .expect("run zulvox-player with invalid --window-mode");
    assert_eq!(bad_mode.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_mode.stderr).contains("--window-mode"));
}

#[cfg(feature = "window")]
#[test]
fn offscreen_screenshot_supports_decoupled_render_resolution() {
    let project = workspace_root().join("benchmarks/key-door-3d");
    let temp = TempDirGuard::new("player-decoupled-render");
    let png_path = temp.path().join("frame.png");

    let out = Command::new(PLAYER_BIN)
        .arg("--project")
        .arg(&project)
        .arg("--offscreen")
        .arg("--frames")
        .arg("1")
        .arg("--width")
        .arg("320")
        .arg("--height")
        .arg("180")
        .arg("--render-width")
        .arg("640")
        .arg("--render-height")
        .arg("360")
        .arg("--screenshot")
        .arg(&png_path)
        .output()
        .expect("run zulvox-player offscreen screenshot with decoupled render res");

    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(&png_path).expect("screenshot exists");
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
}
