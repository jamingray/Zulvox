use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Duration;

use serde_json::{Value, json};
use zulvox_contract::storage::{StoragePaths, atomic_replace_file};
use zulvox_contract::{
    GraphicsQualityPreset, GraphicsSettings, ProjectTemplate, SettingsDocument, UpscalerMode,
    WindowMode, generate_template,
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4().simple()));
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
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn run_title_to_play_solve(game_dir_name: &str, play_btn_id: &str) {
    let bin = env!("CARGO_BIN_EXE_zulvox");
    let proj = workspace_root().join("games").join(game_dir_name);
    let solve_raw =
        fs::read_to_string(proj.join("selftest").join("solve.json")).expect("read solve.json");
    let mut solve_val: Value = serde_json::from_str(&solve_raw).expect("parse solve.json");

    let mut steps = vec![json!({ "uiClick": play_btn_id, "frames": 1 })];
    if let Some(orig_steps) = solve_val["steps"].as_array() {
        steps.extend(orig_steps.iter().cloned());
    }
    solve_val["steps"] = Value::Array(steps);
    solve_val["scene"] = json!("scenes/title.scene.json");

    let tmp = TempDir::new(&format!("zulvox-title-solve-{game_dir_name}"));
    let scenario_path = tmp.path().join("title_solve.json");
    fs::write(
        &scenario_path,
        serde_json::to_string_pretty(&solve_val).unwrap(),
    )
    .expect("write temp scenario");

    let out = Command::new(bin)
        .arg("run")
        .arg(&proj)
        .arg("--headless")
        .arg("--self-test")
        .arg(&scenario_path)
        .output()
        .expect("run zulvox --self-test");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "{game_dir_name} title->play->solve failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("zulvox-self-test "))
        .unwrap_or_else(|| panic!("missing zulvox-self-test line in stdout: {stdout}"));
    let report: Value = serde_json::from_str(line).expect("parse self-test report");
    assert_eq!(report["ok"], true, "report: {report}");
    assert_eq!(report["scriptErrors"], 0, "report: {report}");
    assert_eq!(
        report["goalsReached"].as_array().map(|a| a.len()),
        Some(1),
        "expected 1 goal reached: {report}"
    );
}

#[test]
fn aether_observatory_3d_title_to_play_solve_passes() {
    run_title_to_play_solve("aether-observatory-3d", "btn_play");
}

#[test]
fn verdant_spire_2d_title_to_play_solve_passes() {
    run_title_to_play_solve("verdant-spire-2d", "btn_play2");
}

struct ServeWorker {
    child: Child,
    stdin_pipe: Option<ChildStdin>,
    session_id: String,
    nonce: String,
    http_url: String,
}

impl ServeWorker {
    fn spawn(proj: &Path, scene_rel: &str, session_id: &str) -> Self {
        let bin = env!("CARGO_BIN_EXE_zulvox");
        let mut cmd = Command::new(bin);
        cmd.arg("run")
            .arg(proj)
            .arg("--headless")
            .arg("--scene")
            .arg(scene_rel)
            .arg("--serve")
            .arg("--port")
            .arg("0")
            .arg("--session-id")
            .arg(session_id)
            .arg("--session-kind")
            .arg("test")
            .arg("--parent-pipe")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().expect("spawn worker");
        let stdin_pipe = child.stdin.take();
        let stdout = child.stdout.take().expect("worker stdout");
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let hs: Value = loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read handshake");
            assert!(n > 0, "worker {session_id} exited before zulvox-ready");
            if let Some(rest) = line.trim().strip_prefix("zulvox-ready ") {
                break serde_json::from_str(rest).expect("valid ready json");
            }
        };

        Self {
            child,
            stdin_pipe,
            session_id: session_id.to_string(),
            nonce: hs["nonce"].as_str().unwrap().to_string(),
            http_url: hs["httpUrl"].as_str().unwrap().to_string(),
        }
    }

    fn shutdown(mut self) {
        drop(self.stdin_pipe.take());
        for _ in 0..80 {
            if let Ok(Some(status)) = self.child.try_wait() {
                assert!(status.success(), "worker exited with {status}");
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        panic!(
            "worker {} did not exit on --parent-pipe EOF",
            self.session_id
        );
    }
}

fn create_transition_test_project(root: &Path) {
    fs::create_dir_all(root.join("scenes")).unwrap();
    fs::create_dir_all(root.join("scripts")).unwrap();

    let mut generated = generate_template(ProjectTemplate::ThreeDEmpty, "Transition Test");
    generated.manifest.startup_scene = "scenes/title.scene.json".to_string();
    generated.manifest.application.id = "com.zulvox.test.transition".to_string();
    fs::write(
        root.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();

    let title_scene = json!({
        "schemaVersion": 1,
        "meta": { "name": "Title", "space": "3d", "tickRate": 60 },
        "entities": [
            {
                "id": "title_cam",
                "name": "Title Camera",
                "components": { "camera": { "kind": "fixed", "primary": true } }
            }
        ],
        "ui": {
            "schemaVersion": 1,
            "id": "title_ui",
            "name": "Title UI",
            "root": {
                "id": "root",
                "kind": "container",
                "visible": true,
                "style": { "width": 1280.0, "height": 720.0, "direction": "column" },
                "children": [
                    {
                        "id": "btn_play",
                        "kind": "button",
                        "visible": true,
                        "text": "Play",
                        "action": "ui-scene-load:scenes/level1.scene.json",
                        "style": { "width": 200.0, "height": 40.0 }
                    },
                    {
                        "id": "btn_broken",
                        "kind": "button",
                        "visible": true,
                        "text": "Broken",
                        "action": "ui-scene-load:scenes/broken.scene.json",
                        "style": { "width": 200.0, "height": 40.0 }
                    }
                ]
            }
        }
    });
    fs::write(
        root.join("scenes/title.scene.json"),
        serde_json::to_string_pretty(&title_scene).unwrap(),
    )
    .unwrap();

    let level1_scene = json!({
        "schemaVersion": 1,
        "meta": { "name": "Level1", "space": "3d", "tickRate": 60 },
        "entities": [
            {
                "id": "worker",
                "name": "Level1 Worker",
                "components": {
                    "script": { "module": "scripts/level1.ts" }
                }
            }
        ],
        "ui": {
            "schemaVersion": 1,
            "id": "level1_ui",
            "name": "Level1 UI",
            "root": {
                "id": "root",
                "kind": "container",
                "visible": true,
                "style": { "width": 1280.0, "height": 720.0, "direction": "column" },
                "children": [
                    {
                        "id": "btn_back_title",
                        "kind": "button",
                        "visible": true,
                        "text": "Back to Title",
                        "action": "ui-scene-load:scenes/title.scene.json",
                        "style": { "width": 200.0, "height": 40.0 }
                    },
                    {
                        "id": "btn_broken",
                        "kind": "button",
                        "visible": true,
                        "text": "Go Broken",
                        "action": "ui-scene-load:scenes/broken.scene.json",
                        "style": { "width": 200.0, "height": 40.0 }
                    }
                ]
            }
        }
    });
    fs::write(
        root.join("scenes/level1.scene.json"),
        serde_json::to_string_pretty(&level1_scene).unwrap(),
    )
    .unwrap();

    let broken_scene = json!({
        "schemaVersion": 1,
        "meta": { "name": "Broken", "space": "3d", "tickRate": 60 },
        "entities": [
            {
                "id": "aaa_ok",
                "name": "First Ok",
                "components": {
                    "script": { "module": "scripts/ok.ts" }
                }
            },
            {
                "id": "zzz_broken",
                "name": "Broken Entity",
                "components": {
                    "script": { "module": "scripts/broken.ts" }
                }
            }
        ]
    });
    fs::write(
        root.join("scenes/broken.scene.json"),
        serde_json::to_string_pretty(&broken_scene).unwrap(),
    )
    .unwrap();

    fs::write(
        root.join("scripts/level1.ts"),
        r#"
export function init(ctx: any) {
  ctx.state.steps = 0;
}
export function update(ctx: any) {
  ctx.state.steps = (ctx.state.steps || 0) + 1;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/ok.ts"),
        r#"
export function init(ctx: any) {
  ctx.state.ok = true;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/broken.ts"),
        r#"
export function init(_ctx: any) {
  throw new Error("destination script exploded");
}
"#,
    )
    .unwrap();
}

#[tokio::test]
async fn reverse_transition_restart_and_broken_script_transition() {
    let tmp = TempDir::new("zulvox-runtime-transitions");
    create_transition_test_project(tmp.path());

    let worker = ServeWorker::spawn(tmp.path(), "scenes/title.scene.json", "ses_trans");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();

    let hdr_ses = &worker.session_id;
    let hdr_nonce = &worker.nonce;

    // 1. Starts on script-free Title scene.
    let ui_title: Value = client
        .get(format!("{}/ui", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_title["doc"]["id"], "title_ui");
    let ents_title: Value = client
        .get(format!("{}/entities", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        ents_title
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["id"] == "title_cam"),
        "expected title_cam in title scene: {ents_title}"
    );

    // 2. Title -> Level1 via UI button click + step.
    let click1: Value = client
        .post(format!("{}/ui/click", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "nodeId": "btn_play" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click1["builtinHandled"], true);

    let _step1: Value = client
        .post(format!("{}/step", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "ticks": 4 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ui_level1: Value = client
        .get(format!("{}/ui", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_level1["doc"]["id"], "level1_ui");

    let ent1: Value = client
        .get(format!("{}/entity/worker", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ent1["scriptState"]["steps"], 4);

    // 3. Reverse transition Level1 -> Title.
    let click_back: Value = client
        .post(format!("{}/ui/click", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "nodeId": "btn_back_title" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_back["builtinHandled"], true);

    let _step_back: Value = client
        .post(format!("{}/step", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "ticks": 2 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ui_back: Value = client
        .get(format!("{}/ui", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_back["doc"]["id"], "title_ui");

    // 4. Restart Title -> Level1 again.
    let click_restart: Value = client
        .post(format!("{}/ui/click", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "nodeId": "btn_play" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_restart["builtinHandled"], true);

    let _step_restart: Value = client
        .post(format!("{}/step", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "ticks": 3 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ui_restarted: Value = client
        .get(format!("{}/ui", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_restarted["doc"]["id"], "level1_ui");
    let ent_restarted: Value = client
        .get(format!("{}/entity/worker", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ent_restarted["scriptState"]["steps"], 3);

    // 5. Broken destination script transition: Level1 -> Broken fails atomically and preserves Level1.
    let click_broken: Value = client
        .post(format!("{}/ui/click", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "nodeId": "btn_broken" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_broken["builtinHandled"], true);

    let _step_broken: Value = client
        .post(format!("{}/step", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .json(&json!({ "ticks": 2 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ui_after_fail: Value = client
        .get(format!("{}/ui", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        ui_after_fail["doc"]["id"], "level1_ui",
        "prior world must stay active on broken script transition"
    );

    let ent_after_fail: Value = client
        .get(format!("{}/entity/worker", worker.http_url))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        ent_after_fail["scriptState"]["steps"], 5,
        "prior scripted entity should continue stepping cleanly"
    );

    let events: Value = client
        .get(format!(
            "{}/events?name=scene-transition-failed",
            worker.http_url
        ))
        .header("x-zulvox-session", hdr_ses)
        .header("x-zulvox-nonce", hdr_nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let arr = events["events"].as_array().expect("events array");
    assert!(
        !arr.is_empty(),
        "expected scene-transition-failed event: {events}"
    );
    let ev = arr.last().unwrap();
    assert_eq!(ev["data"]["scene"], "scenes/broken.scene.json");
    let err_msg = ev["data"]["error"].as_str().unwrap_or("");
    assert!(
        err_msg.contains("scripts/broken.ts") || err_msg.contains("zzz_broken"),
        "expected actionable module/entity diagnostic in error: {ev}"
    );

    worker.shutdown();
}

#[test]
fn cli_replay_verify_surfaces_status_diagnostic_entity_and_field() {
    let bin = env!("CARGO_BIN_EXE_zulvox");
    let tmp = TempDir::new("zulvox-runtime-replay-d4");
    let proj = tmp.path().join("proj");
    fs::create_dir_all(proj.join("scenes")).unwrap();

    let mut generated = generate_template(ProjectTemplate::ThreeDEmpty, "Replay D4");
    generated.manifest.application.id = "com.zulvox.test.replayd4".to_string();
    let hero: zulvox_contract::EntityDoc = serde_json::from_value(json!({
        "id": "hero",
        "name": "Hero",
        "transform": { "position": [0.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
        "components": {
            "controller": { "kind": "character3d", "speed": 5.0, "jump": 5.0 }
        }
    }))
    .unwrap();
    generated.scene.entities.push(hero);

    fs::write(
        proj.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        proj.join(&generated.scene_path),
        generated.scene.to_canonical_json().unwrap(),
    )
    .unwrap();

    let replay_path = tmp.path().join("ok.zreplay.json");
    let run_out = Command::new(bin)
        .arg("run")
        .arg(&proj)
        .arg("--headless")
        .arg("--frames")
        .arg("15")
        .arg("--save-replay")
        .arg(&replay_path)
        .output()
        .expect("run with save-replay");
    assert!(run_out.status.success());

    // Valid JSON & text
    let v_json = Command::new(bin)
        .arg("replay")
        .arg("verify")
        .arg(&proj)
        .arg(&replay_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(v_json.status.success());
    let parsed_ok: Value = serde_json::from_slice(&v_json.stdout).unwrap();
    assert_eq!(parsed_ok["ok"], true);
    assert_eq!(parsed_ok["status"], "valid");

    let v_text = Command::new(bin)
        .arg("replay")
        .arg("verify")
        .arg(&proj)
        .arg(&replay_path)
        .arg("--text")
        .output()
        .unwrap();
    assert!(v_text.status.success());
    let text_ok = String::from_utf8_lossy(&v_text.stdout);
    assert!(text_ok.contains("status=valid"), "{text_ok}");

    // Diverged replay -> surfaces diverged, divergedEntity, divergedField, diagnostic
    let mut diverged_val: Value =
        serde_json::from_str(&fs::read_to_string(&replay_path).unwrap()).unwrap();
    diverged_val["checkpoints"][0]["digest"]["transforms"] = json!("deadbeef");
    diverged_val["checkpoints"][0]["digest"]["overall"] = json!("deadbeef");
    let diverged_path = tmp.path().join("diverged.zreplay.json");
    fs::write(
        &diverged_path,
        serde_json::to_string_pretty(&diverged_val).unwrap(),
    )
    .unwrap();

    let div_json = Command::new(bin)
        .arg("replay")
        .arg("verify")
        .arg(&proj)
        .arg(&diverged_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(!div_json.status.success());
    let parsed_div: Value = serde_json::from_slice(&div_json.stdout).unwrap();
    assert_eq!(parsed_div["ok"], false);
    assert_eq!(parsed_div["status"], "diverged");
    assert_eq!(parsed_div["divergedEntity"], "hero");
    assert_eq!(parsed_div["divergedField"], "transform");
    assert!(parsed_div["diagnostic"].as_str().is_some());

    let div_text = Command::new(bin)
        .arg("replay")
        .arg("verify")
        .arg(&proj)
        .arg(&diverged_path)
        .arg("--text")
        .output()
        .unwrap();
    assert!(!div_text.status.success());
    let text_div = String::from_utf8_lossy(&div_text.stdout);
    assert!(text_div.contains("status=diverged"), "{text_div}");
    assert!(text_div.contains("divergedEntity=hero"), "{text_div}");
    assert!(text_div.contains("divergedField=transform"), "{text_div}");
    assert!(text_div.contains("diagnostic:"), "{text_div}");

    // Invalid v2 (missing closing checkpoint) & PartiallyVerifiedLegacy v1
    let mut invalid_v2: Value =
        serde_json::from_str(&fs::read_to_string(&replay_path).unwrap()).unwrap();
    invalid_v2["checkpoints"] = json!([]);
    let invalid_path = tmp.path().join("invalid_v2.zreplay.json");
    fs::write(
        &invalid_path,
        serde_json::to_string_pretty(&invalid_v2).unwrap(),
    )
    .unwrap();
    let inv_out = Command::new(bin)
        .arg("replay")
        .arg("verify")
        .arg(&proj)
        .arg(&invalid_path)
        .output()
        .unwrap();
    assert!(!inv_out.status.success());
    let parsed_inv: Value = serde_json::from_slice(&inv_out.stdout).unwrap();
    assert_eq!(parsed_inv["status"], "invalid");
    assert!(parsed_inv["diagnostic"].as_str().is_some());

    let mut legacy_v1 = invalid_v2;
    legacy_v1["version"] = json!(1);
    let legacy_path = tmp.path().join("legacy_v1.zreplay.json");
    fs::write(
        &legacy_path,
        serde_json::to_string_pretty(&legacy_v1).unwrap(),
    )
    .unwrap();
    let leg_out = Command::new(bin)
        .arg("replay")
        .arg("verify")
        .arg(&proj)
        .arg(&legacy_path)
        .arg("--text")
        .output()
        .unwrap();
    assert!(!leg_out.status.success());
    let leg_text = String::from_utf8_lossy(&leg_out.stdout);
    assert!(
        leg_text.contains("status=partiallyVerifiedLegacy"),
        "{leg_text}"
    );
    assert!(leg_text.contains("diagnostic:"), "{leg_text}");
}

#[test]
fn cli_profile_and_run_verdant_succeed_and_fail_cleanly_on_broken_content() {
    let bin = env!("CARGO_BIN_EXE_zulvox");
    let verdant = workspace_root().join("games").join("verdant-spire-2d");

    for frames in [0u64, 1, 60, 600] {
        let run_out = Command::new(bin)
            .arg("run")
            .arg(&verdant)
            .arg("--headless")
            .arg("--frames")
            .arg(frames.to_string())
            .output()
            .unwrap();
        assert!(
            run_out.status.success(),
            "zulvox run verdant frames={frames} failed: {}",
            String::from_utf8_lossy(&run_out.stderr)
        );

        let prof_out = Command::new(bin)
            .arg("profile")
            .arg(&verdant)
            .arg("--frames")
            .arg(frames.to_string())
            .arg("--json")
            .output()
            .unwrap();
        assert!(
            prof_out.status.success(),
            "zulvox profile verdant frames={frames} failed: {}",
            String::from_utf8_lossy(&prof_out.stderr)
        );
        let prof_val: Value = serde_json::from_slice(&prof_out.stdout).unwrap();
        assert_eq!(prof_val["sampleCount"], frames);
    }

    // Broken declared project content must fail cleanly across run, playtest, feel, profile, replay verify.
    let tmp = TempDir::new("zulvox-runtime-broken-content");
    let proj = tmp.path();
    fs::create_dir_all(proj.join("scenes")).unwrap();
    let mut generated = generate_template(ProjectTemplate::ThreeDEmpty, "Broken Content");
    generated.manifest.application.id = "com.zulvox.test.broken".to_string();
    generated.scene.assets.insert(
        "missing_bt".to_string(),
        zulvox_contract::AssetDecl {
            kind: zulvox_contract::AssetKind::Behavior,
            path: "assets/missing.bt.json".to_string(),
        },
    );
    fs::write(
        proj.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        proj.join(&generated.scene_path),
        generated.scene.to_canonical_json().unwrap(),
    )
    .unwrap();
    let replay_stub = tmp.path().join("stub.zreplay.json");
    fs::write(
        &replay_stub,
        json!({
            "format": "zulvox-replay",
            "version": 2,
            "sceneName": "Main",
            "seed": 0,
            "tickRate": 60,
            "totalTicks": 0,
            "inputs": [],
            "checkpoints": []
        })
        .to_string(),
    )
    .unwrap();

    for args in [
        vec!["run", proj.to_str().unwrap(), "--headless", "--frames", "1"],
        vec!["playtest", proj.to_str().unwrap(), "--max-ticks", "5"],
        vec!["feel", proj.to_str().unwrap()],
        vec!["profile", proj.to_str().unwrap(), "--frames", "1"],
        vec![
            "replay",
            "verify",
            proj.to_str().unwrap(),
            replay_stub.to_str().unwrap(),
        ],
    ] {
        let out = Command::new(bin).args(&args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected failure for {:?} when declared content is missing",
            args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("missing_bt") && stderr.contains("assets/missing.bt.json"),
            "expected structured asset error for {:?}, got stderr: {stderr}",
            args
        );
    }
}

#[test]
fn w3_dev_storage_warning_and_in_memory_selftest_policy() {
    let bin = env!("CARGO_BIN_EXE_zulvox");
    let tmp = TempDir::new("zulvox-runtime-w3-policy");
    let proj = tmp.path();
    fs::create_dir_all(proj.join("scenes")).unwrap();
    fs::create_dir_all(proj.join("scripts")).unwrap();

    let mut generated = generate_template(ProjectTemplate::ThreeDEmpty, "DefaultId");
    generated.manifest.application.id = "dev.zulvox.game".to_string();
    let writer: zulvox_contract::EntityDoc = serde_json::from_value(json!({
        "id": "writer",
        "name": "Writer",
        "components": { "script": { "module": "scripts/writer.ts" } }
    }))
    .unwrap();
    generated.scene.entities.push(writer);

    fs::write(
        proj.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        proj.join(&generated.scene_path),
        generated.scene.to_canonical_json().unwrap(),
    )
    .unwrap();
    fs::write(
        proj.join("scripts/writer.ts"),
        r#"
export function init(ctx: any) {
  ctx.save.write("slot_a", { visited: true });
}
"#,
    )
    .unwrap();

    // 1. --self-test must keep save_disk_enabled = false (no disk file written).
    let st_out = Command::new(bin)
        .arg("run")
        .arg(proj)
        .arg("--headless")
        .arg("--self-test")
        .arg("smoke")
        .output()
        .unwrap();
    assert!(st_out.status.success());
    assert!(!proj.join(".zulvox/saves/slot_a.save.json").exists());

    // 2. Normal `zulvox run` writes to dev project `.zulvox/saves` and warns on `dev.zulvox.game`.
    let run_out = Command::new(bin)
        .arg("run")
        .arg(proj)
        .arg("--headless")
        .arg("--frames")
        .arg("1")
        .output()
        .unwrap();
    assert!(run_out.status.success());
    let stderr = String::from_utf8_lossy(&run_out.stderr);
    assert!(
        stderr.contains("dev.zulvox.game"),
        "expected default application.id warning on stderr, got: {stderr}"
    );
    assert!(proj.join(".zulvox/saves/slot_a.save.json").is_file());
}

#[test]
fn w3_dev_storage_settings_in_dot_zulvox_picked_up_by_cmd_run_offscreen() {
    let bin = env!("CARGO_BIN_EXE_zulvox");
    let tmp = TempDir::new("zulvox-runtime-dev-settings");
    let proj = tmp.path();
    fs::create_dir_all(proj.join("scenes")).unwrap();

    let mut generated = generate_template(ProjectTemplate::ThreeDEmpty, "DevSettings");
    generated.manifest.application.id = "com.zulvox.test.devsettings".to_string();
    generated.manifest.window.width = 1280;
    generated.manifest.window.height = 720;

    fs::write(
        proj.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        proj.join(&generated.scene_path),
        generated.scene.to_canonical_json().unwrap(),
    )
    .unwrap();

    // Write conflicting legacy settings at <project_root>/settings.json (should NOT win when dev StoragePaths is active).
    let legacy_doc = SettingsDocument {
        width: 1024,
        height: 576,
        ..SettingsDocument::default()
    };
    fs::write(
        proj.join("settings.json"),
        serde_json::to_string_pretty(&legacy_doc).unwrap(),
    )
    .unwrap();

    // Write durable dev settings into StoragePaths::for_dev_project (<project_root>/.zulvox/settings.json).
    let dev_paths =
        StoragePaths::for_dev_project(proj, &generated.manifest.application.id, None).unwrap();
    let mut dev_gfx = GraphicsSettings::from_preset(GraphicsQualityPreset::Low);
    dev_gfx.upscaler = UpscalerMode::Tsr;
    let dev_doc = SettingsDocument {
        width: 640,
        height: 360,
        window_mode: WindowMode::WindowedFullscreen,
        graphics: Some(dev_gfx),
        ..SettingsDocument::default()
    };
    atomic_replace_file(
        &dev_paths.settings_path(),
        serde_json::to_string_pretty(&dev_doc).unwrap().as_bytes(),
    )
    .unwrap();

    let shot_path = tmp.path().join("offscreen_settings.png");
    let out = Command::new(bin)
        .arg("run")
        .arg(proj)
        .arg("--offscreen")
        .arg("--frames")
        .arg("1")
        .arg("--screenshot")
        .arg(&shot_path)
        .output()
        .expect("run zulvox --offscreen --screenshot");
    assert!(
        out.status.success(),
        "offscreen screenshot failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let png = fs::read(&shot_path).expect("screenshot exists");
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    let w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    assert_eq!(
        (w, h),
        (640, 360),
        "expected screenshot dimensions from .zulvox/settings.json (640x360), got {w}x{h}"
    );
}
