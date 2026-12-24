use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

struct McpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpClient {
    fn spawn() -> Self {
        let mcp_bin = env!("CARGO_BIN_EXE_zulvox-mcp");
        let mut cmd = Command::new(mcp_bin);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("spawn zulvox-mcp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        }
    }

    fn call(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        writeln!(self.stdin, "{}", serde_json::to_string(&msg).unwrap()).unwrap();
        self.stdin.flush().unwrap();

        loop {
            let mut resp_line = String::new();
            let n = self.stdout.read_line(&mut resp_line).expect("read stdout");
            assert!(n > 0, "zulvox-mcp closed stdout unexpectedly");
            let val: Value = serde_json::from_str(&resp_line).expect("valid json-rpc response");
            if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                return val;
            }
        }
    }

    fn call_tool_expect_err(&mut self, name: &str, args: Value) -> Value {
        let resp = self.call(
            "tools/call",
            json!({
                "name": name,
                "arguments": args,
            }),
        );
        assert!(
            resp.get("error").is_none(),
            "MCP transport error for {name}: {resp}"
        );
        let result = &resp["result"];
        assert_eq!(
            result.get("isError").and_then(|v| v.as_bool()),
            Some(true),
            "Expected tool error for {name} with {args}, got {result}"
        );
        let text = result["content"][0]["text"].as_str().expect("text content");
        serde_json::from_str(text).expect("tool returned json text")
    }

    fn call_tool(&mut self, name: &str, args: Value) -> Value {
        let resp = self.call(
            "tools/call",
            json!({
                "name": name,
                "arguments": args,
            }),
        );
        assert!(resp.get("error").is_none(), "MCP error for {name}: {resp}");
        let result = &resp["result"];
        assert_ne!(
            result.get("isError").and_then(|v| v.as_bool()),
            Some(true),
            "Tool error for {name}: {result}"
        );
        let text = result["content"][0]["text"].as_str().expect("text content");
        serde_json::from_str(text).expect("tool returned json text")
    }

    fn notify(&mut self, method: &str) {
        let msg = json!({ "jsonrpc": "2.0", "method": method });
        writeln!(self.stdin, "{}", serde_json::to_string(&msg).unwrap()).unwrap();
        self.stdin.flush().unwrap();
    }

    fn close(mut self) {
        drop(self.stdin);
        let status = self.child.wait().expect("wait zulvox-mcp");
        assert!(status.success(), "zulvox-mcp exited with {status}");
    }
}

#[test]
fn critic_selftest_supports_scene_override_seed_state_and_save_data() {
    let bin_dir = PathBuf::from(env!("CARGO_BIN_EXE_zulvox-mcp"))
        .parent()
        .unwrap()
        .to_path_buf();
    let zulvox_exe = bin_dir.join(if cfg!(windows) {
        "zulvox.exe"
    } else {
        "zulvox"
    });
    assert!(
        zulvox_exe.is_file(),
        "expected zulvox binary at {}",
        zulvox_exe.display()
    );

    let tmp_root = std::env::temp_dir().join(format!(
        "zulvox-mcp-m6-selftest-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let proj_dir = tmp_root.join("proj");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "m6-test", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some());
    mcp.notify("notifications/initialized");

    mcp.call_tool(
        "project_create",
        json!({ "dir": proj_dir, "template": "2d-empty", "name": "M6SelftestScene" }),
    );

    fs::create_dir_all(proj_dir.join("scripts")).unwrap();
    fs::create_dir_all(proj_dir.join("scenes")).unwrap();
    fs::create_dir_all(proj_dir.join("selftest")).unwrap();

    fs::write(
        proj_dir.join("scripts/cutscene_ctrl.ts"),
        r#"
export function init(ctx: ScriptContext) {
  const slot = ctx.save.read("progress");
  const bonus = slot && typeof slot.document.data.bonus === "number" ? slot.document.data.bonus : 0;
  const base = typeof ctx.state.score === "number" ? ctx.state.score : 0;
  ctx.state.totalScore = base + bonus;
  ctx.entity.setSpriteVisible(true);
  ctx.ui.setVisible("badge", true);
  ctx.ui.setImage("portrait", "tex_portrait_alt");
}
"#,
    )
    .unwrap();

    let alt_scene = json!({
        "schemaVersion": 1,
        "meta": { "name": "AltCutscene", "space": "2d", "sceneKind": "cutscene" },
        "assets": {
            "tex_hero": { "kind": "texture", "path": "assets/hero.png" },
            "tex_portrait": { "kind": "texture", "path": "assets/portrait.png" },
            "tex_portrait_alt": { "kind": "texture", "path": "assets/portrait_alt.png" }
        },
        "entities": [
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": { "kind": "fixed", "projection": "orthographic", "orthoSize": 6.0, "primary": true, "near": 0.1, "far": 100.0 }
                }
            },
            {
                "id": "hero",
                "name": "Hero",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "sprite": { "asset": "tex_hero", "visible": false },
                    "script": { "module": "scripts/cutscene_ctrl.ts" }
                }
            }
        ],
        "ui": {
            "schemaVersion": 1,
            "id": "cutscene_hud",
            "name": "Cutscene HUD",
            "root": {
                "id": "root",
                "kind": "container",
                "style": { "display": "flex", "direction": "row", "gap": 8.0 },
                "children": [
                    { "id": "badge", "kind": "panel", "visible": false, "style": { "width": 40.0, "height": 20.0 } },
                    { "id": "portrait", "kind": "image", "imageAsset": "tex_portrait", "style": { "width": 32.0, "height": 32.0 } }
                ]
            }
        }
    });
    fs::write(
        proj_dir.join("scenes/cutscene.scene.json"),
        serde_json::to_string_pretty(&alt_scene).unwrap(),
    )
    .unwrap();

    // Scenario without `scene` field; `critic_selftest` supplies `scene` override.
    let scenario_no_scene = json!({
        "selfTest": 1,
        "description": "Verify --scene override via critic_selftest",
        "saveData": { "progress": { "bonus": 40 } },
        "seedState": { "hero": { "score": 60 } },
        "steps": [{ "frames": 2 }],
        "expect": {
            "scriptState": { "hero": { "totalScore": 100 } },
            "entityVisible": { "hero": true },
            "uiVisible": { "badge": true },
            "uiImageAsset": { "portrait": "tex_portrait_alt" },
            "maxNonfinite": 0,
            "maxScriptErrors": 0
        }
    });
    fs::write(
        proj_dir.join("selftest/cutscene_cli_override.json"),
        serde_json::to_string_pretty(&scenario_no_scene).unwrap(),
    )
    .unwrap();

    // Scenario with embedded `scene` field; `critic_selftest` omits `scene`.
    let mut scenario_with_scene = scenario_no_scene.clone();
    scenario_with_scene["scene"] = json!("scenes/cutscene.scene.json");
    fs::write(
        proj_dir.join("selftest/cutscene_embedded.json"),
        serde_json::to_string_pretty(&scenario_with_scene).unwrap(),
    )
    .unwrap();

    let res1 = mcp.call_tool(
        "critic_selftest",
        json!({
            "scenario": "cutscene_cli_override",
            "scene": "scenes/cutscene.scene.json",
            "seed": 5
        }),
    );
    assert_eq!(res1["ok"], true, "res1 failed: {res1}");

    let res2 = mcp.call_tool(
        "critic_selftest",
        json!({
            "scenario": "cutscene_embedded",
            "seed": 5
        }),
    );
    assert_eq!(res2["ok"], true, "res2 failed: {res2}");

    // Regression: reject escaping / absolute / empty scene overrides in critic_selftest and splitscreen_preview.
    mcp.call_tool("tools_enable", json!({ "toolsets": ["multiplayer"] }));
    for bad_scene in [
        "../outside.scene.json",
        "/abs/scene.scene.json",
        "C:\\abs\\scene.scene.json",
        "",
    ] {
        let err_st = mcp.call_tool_expect_err(
            "critic_selftest",
            json!({
                "scenario": "smoke",
                "scene": bad_scene
            }),
        );
        assert_eq!(
            err_st["error"]["code"], "invalid_args",
            "expected invalid_args for critic_selftest scene '{bad_scene}', got {err_st}"
        );

        let err_sp = mcp.call_tool_expect_err(
            "splitscreen_preview",
            json!({
                "savePath": tmp_root.join("out.png"),
                "scene": bad_scene
            }),
        );
        assert_eq!(
            err_sp["error"]["code"], "invalid_args",
            "expected invalid_args for splitscreen_preview scene '{bad_scene}', got {err_sp}"
        );
    }

    mcp.close();
    let _ = fs::remove_dir_all(&tmp_root);
}
