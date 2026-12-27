use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use zulvox_export::{
    ExportConfig, ExportProfile, ExportTarget, export_project, resolve_player_binary,
    verify_export_target,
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

fn resolve_zulvox_cli() -> PathBuf {
    let root = workspace_root();
    for profile in ["release", "debug"] {
        let exe = root.join("target").join(profile).join(if cfg!(windows) {
            "zulvox.exe"
        } else {
            "zulvox"
        });
        if exe.is_file() {
            return exe;
        }
    }
    panic!("zulvox CLI binary not found in target/release or target/debug");
}

#[test]
fn capability_manifest_per_target_and_web_rollback_boundary() {
    let root = workspace_root();
    let tmp = TempDir::new("zulvox-x2-cap");

    // 1. Web export of splitscreen-arena-3d (uses multiplayer) + dxr-rtx-showcase-3d (uses DXR)
    let web_mp_out = tmp.path().join("web-mp");
    let rep_mp = export_project(&ExportConfig {
        project_root: root.join("benchmarks/splitscreen-arena-3d"),
        target: ExportTarget::Web,
        out_dir: web_mp_out.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    })
    .expect("export splitscreen-arena-3d to web");
    assert!(rep_mp.ok);
    assert!(web_mp_out.join("capability-manifest.json").is_file());
    let cap_mp: Value = serde_json::from_str(
        &fs::read_to_string(web_mp_out.join("capability-manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cap_mp["physicsTier"], "web-js-approx");
    assert_eq!(cap_mp["rollbackCompatibleWith"], serde_json::json!([]));
    assert!(
        cap_mp["rollbackDiagnostic"]
            .as_str()
            .unwrap_or("")
            .contains("IncompatibleRuntimeTier")
    );
    assert!(
        rep_mp
            .preflight
            .capability_warnings
            .iter()
            .any(|w| w.contains("web-rollback-incompatible-tier")),
        "expected rollback capability warning: {:?}",
        rep_mp.preflight.capability_warnings
    );

    let web_dxr_out = tmp.path().join("web-dxr");
    let rep_dxr = export_project(&ExportConfig {
        project_root: root.join("benchmarks/dxr-rtx-showcase-3d"),
        target: ExportTarget::Web,
        out_dir: web_dxr_out.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    })
    .expect("export dxr-rtx-showcase-3d to web");
    assert!(
        rep_dxr
            .preflight
            .capability_warnings
            .iter()
            .any(|w| w.contains("web-unsupported-dxr")),
        "expected dxr capability warning: {:?}",
        rep_dxr.preflight.capability_warnings
    );

    // 2. Verify Windows capability manifest (when player bin available)
    if let Some(pbin) = resolve_player_binary(ExportTarget::Windows, ExportProfile::Release, None)
        .or_else(|| resolve_player_binary(ExportTarget::Windows, ExportProfile::Debug, None))
    {
        let win_out = tmp.path().join("win-mp");
        let win_rep = export_project(&ExportConfig {
            project_root: root.join("benchmarks/splitscreen-arena-3d"),
            target: ExportTarget::Windows,
            out_dir: win_out.clone(),
            profile: ExportProfile::Release,
            player_bin: Some(pbin),
            require_tsc: false,
            skip_validation: false,
        })
        .expect("export splitscreen-arena-3d to windows");
        assert!(win_rep.ok);
        let cap_win: Value = serde_json::from_str(
            &fs::read_to_string(win_out.join("capability-manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(cap_win["physicsTier"], "native-rapier");
        assert_eq!(
            cap_win["rollbackCompatibleWith"],
            serde_json::json!(["native-rapier"])
        );
        assert_eq!(cap_win["scaffoldOnly"], false);
    }

    // 3. Verify ZulvoxWsRelayClient rollback tier rejection in Node (without DOM boot)
    let js_path = root.join("crates/zulvox-export/src/web/assets/zulvox-web.js");
    let script = r#"
import fs from "node:fs";
const src = fs.readFileSync(process.argv[2], "utf8");
const idx = src.indexOf("export class ZulvoxWsRelayClient");
const clsSrc = src.slice(idx).replace("export class ZulvoxWsRelayClient", "class ZulvoxWsRelayClient");
const factory = new Function(`${clsSrc}; return ZulvoxWsRelayClient;`);
const ZulvoxWsRelayClient = factory();
const playerClient = new ZulvoxWsRelayClient("ws://127.0.0.1:7802/ws/relay", "room1", { spectator: false });
const rejectNative = playerClient.validateRollbackTier("native-rapier", false);
const allowSpectator = playerClient.validateRollbackTier("native-rapier", true);
console.log(JSON.stringify({ rejectNative, allowSpectator }));
"#;
    let check_mjs = tmp.path().join("check-relay-tier.mjs");
    fs::write(&check_mjs, script).unwrap();
    let out = Command::new("node")
        .arg(&check_mjs)
        .arg(&js_path)
        .output()
        .expect("run node relay tier check");
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tier_res: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(tier_res["rejectNative"]["ok"], false);
    assert_eq!(tier_res["rejectNative"]["code"], "IncompatibleRuntimeTier");
    assert_eq!(
        tier_res["rejectNative"]["message"],
        "web-js cannot join native Rapier rollback"
    );
    assert_eq!(tier_res["allowSpectator"]["ok"], true);
    assert_eq!(tier_res["allowSpectator"]["mode"], "spectator");
}

#[test]
fn selftest_web_runs_all_scenarios_and_fails_on_deliberate_assertion_failure() {
    let root = workspace_root();
    let tmp = TempDir::new("zulvox-x2-all-scenarios");
    let web_out = tmp.path().join("key-door-3d-web");

    let rep = export_project(&ExportConfig {
        project_root: root.join("benchmarks/key-door-3d"),
        target: ExportTarget::Web,
        out_dir: web_out.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    })
    .expect("export key-door-3d to web");
    assert!(rep.ok);

    let ver = verify_export_target(&web_out).expect("verify key-door-3d web");
    assert_eq!(ver["ok"], true, "ver={ver}");
    assert_eq!(
        ver["scenariosRun"], 2,
        "must run BOTH blocked.json and solve.json: {ver}"
    );
    let names: Vec<&str> = ver["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(names.contains(&"selftest/blocked.json"), "names={names:?}");
    assert!(names.contains(&"selftest/solve.json"), "names={names:?}");
    assert!(ver["totalAssertionsChecked"].as_u64().unwrap_or(0) >= 8);

    // Negative control: mutate solve.json expected goals = 99 and confirm BOTH selftest-web.mjs AND browser-verify.mjs fail!
    let bad_dir = tmp.path().join("key-door-3d-bad");
    copy_dir_all(&web_out, &bad_dir);
    let bundle_path = bad_dir.join("game.bundle.json");
    let mut bundle: Value =
        serde_json::from_str(&fs::read_to_string(&bundle_path).unwrap()).unwrap();
    bundle["selftests"]["selftest/solve.json"]["expect"]["goals"] = serde_json::json!(99);
    fs::write(&bundle_path, serde_json::to_vec_pretty(&bundle).unwrap()).unwrap();

    let node_bad = Command::new("node")
        .arg("selftest-web.mjs")
        .current_dir(&bad_dir)
        .output()
        .expect("run selftest-web.mjs on bad bundle");
    assert!(
        !node_bad.status.success(),
        "selftest-web.mjs must fail on deliberate assertion failure"
    );
    let node_val: Value = serde_json::from_slice(&node_bad.stdout).unwrap();
    assert_eq!(node_val["ok"], false);

    let bv_script = root.join("tools/browser-verify.mjs");
    let browser_bad = Command::new("node")
        .arg(&bv_script)
        .arg(&bad_dir)
        .output()
        .expect("run browser-verify.mjs on bad bundle");
    assert!(
        !browser_bad.status.success(),
        "browser-verify.mjs must fail on deliberate assertion failure: {}",
        String::from_utf8_lossy(&browser_bad.stdout)
    );
    let browser_val: Value = serde_json::from_slice(&browser_bad.stdout).unwrap();
    assert_eq!(browser_val["ok"], false);
}

#[test]
fn headless_browser_verify_games_gpu_and_canvas2d() {
    let root = workspace_root();
    let tmp = TempDir::new("zulvox-x2-browser");
    let bv_script = root.join("tools/browser-verify.mjs");

    for (proj_rel, expected_min_scenarios) in [
        ("games/aether-observatory-3d", 2usize),
        ("games/verdant-spire-2d", 2usize),
        ("benchmarks/key-door-3d", 2usize),
    ] {
        let leaf = Path::new(proj_rel).file_name().unwrap().to_str().unwrap();
        let web_out = tmp.path().join(leaf);
        let rep = export_project(&ExportConfig {
            project_root: root.join(proj_rel),
            target: ExportTarget::Web,
            out_dir: web_out.clone(),
            profile: ExportProfile::Release,
            player_bin: None,
            require_tsc: false,
            skip_validation: false,
        })
        .expect("web export");
        assert!(rep.ok);

        // 1. Auto (GPU WebGPU/WebGL2) path
        let shot = tmp.path().join(format!("{leaf}-auto.png"));
        let out = Command::new("node")
            .arg(&bv_script)
            .arg(&web_out)
            .arg("--screenshot")
            .arg(&shot)
            .output()
            .expect("spawn browser-verify auto");
        assert!(
            out.status.success(),
            "browser-verify auto failed for {proj_rel}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let val: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(val["ok"], true, "val={val}");
        assert_eq!(val["canvasNonEmpty"], true, "val={val}");
        assert_eq!(val["consoleErrors"], serde_json::json!([]));
        assert_eq!(val["pageErrors"], serde_json::json!([]));
        assert!(
            val["scenarios"].as_array().map_or(0, Vec::len) >= expected_min_scenarios,
            "val={val}"
        );
        assert!(val["totalAssertionsChecked"].as_u64().unwrap_or(0) > 0);
        assert!(shot.is_file() && fs::metadata(&shot).unwrap().len() > 200);

        // 2. Software Canvas2D fallback path
        if proj_rel.starts_with("games/") {
            let out_c2d = Command::new("node")
                .arg(&bv_script)
                .arg(&web_out)
                .arg("--backend")
                .arg("canvas2d")
                .output()
                .expect("spawn browser-verify canvas2d");
            assert!(
                out_c2d.status.success(),
                "browser-verify canvas2d failed for {proj_rel}: {}",
                String::from_utf8_lossy(&out_c2d.stdout)
            );
            let val_c2d: Value = serde_json::from_slice(&out_c2d.stdout).unwrap();
            assert_eq!(val_c2d["ok"], true, "val_c2d={val_c2d}");
            assert_eq!(val_c2d["backend"], "canvas2d", "val_c2d={val_c2d}");
            assert_eq!(val_c2d["canvasNonEmpty"], true, "val_c2d={val_c2d}");
        }
    }
}

#[test]
fn native_vs_web_input_tape_parity() {
    let root = workspace_root();
    let tmp = TempDir::new("zulvox-x2-parity");
    let zulvox_cli = resolve_zulvox_cli();

    for (proj_rel, scenario_name) in [
        ("games/aether-observatory-3d", "solve"),
        ("games/verdant-spire-2d", "solve"),
        ("benchmarks/goal-walk-3d", "reach-goal"),
    ] {
        let proj_dir = root.join(proj_rel);
        let native_out = Command::new(&zulvox_cli)
            .args([
                "run",
                &proj_dir.to_string_lossy(),
                "--headless",
                "--self-test",
                scenario_name,
            ])
            .output()
            .expect("run native selftest");
        assert!(
            native_out.status.success(),
            "native selftest failed for {proj_rel}/{scenario_name}: {}",
            String::from_utf8_lossy(&native_out.stderr)
        );
        let stdout_str = String::from_utf8_lossy(&native_out.stdout);
        let line = stdout_str
            .lines()
            .find_map(|l| l.strip_prefix("zulvox-self-test "))
            .unwrap_or(stdout_str.trim());
        let native_val: Value = serde_json::from_str(line).expect("parse native SelfTestReport");
        assert_eq!(native_val["ok"], true, "native={native_val}");

        let leaf = Path::new(proj_rel).file_name().unwrap().to_str().unwrap();
        let web_out = tmp.path().join(leaf);
        export_project(&ExportConfig {
            project_root: proj_dir,
            target: ExportTarget::Web,
            out_dir: web_out.clone(),
            profile: ExportProfile::Release,
            player_bin: None,
            require_tsc: false,
            skip_validation: false,
        })
        .expect("export web");

        let web_ver = verify_export_target(&web_out).expect("verify web");
        assert_eq!(web_ver["ok"], true, "web_ver={web_ver}");
        let sc_key = format!("selftest/{scenario_name}.json");
        let web_sc = &web_ver["selftestResults"][&sc_key];
        assert_eq!(web_sc["ok"], true, "web_sc={web_sc}");

        let native_goals = native_val["goalsReached"].as_array().map_or(0, Vec::len) as u64;
        let web_goals = web_sc["goalsReached"].as_u64().unwrap_or(0);
        assert_eq!(
            native_goals, web_goals,
            "goal count parity mismatch for {proj_rel}: native={native_goals}, web={web_goals}"
        );
    }
}
