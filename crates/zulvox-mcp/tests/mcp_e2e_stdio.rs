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
        // Ensure `zulvox.exe` sits beside `zulvox-mcp.exe` (both built in same target dir).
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

    fn call_capturing_notifications(&mut self, method: &str, params: Value) -> (Value, Vec<Value>) {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let line = serde_json::to_string(&msg).unwrap();
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();

        let mut notifications = Vec::new();
        loop {
            let mut resp_line = String::new();
            let n = self.stdout.read_line(&mut resp_line).expect("read stdout");
            assert!(n > 0, "zulvox-mcp closed stdout unexpectedly");
            let val: Value = serde_json::from_str(&resp_line).expect("valid json-rpc response");
            if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                return (val, notifications);
            }
            if val.get("id").is_none() && val.get("method").is_some() {
                notifications.push(val);
            }
        }
    }

    fn call(&mut self, method: &str, params: Value) -> Value {
        self.call_capturing_notifications(method, params).0
    }

    fn call_tool_raw_with_notifications(&mut self, name: &str, args: Value) -> (Value, Vec<Value>) {
        let (resp, notifs) = self.call_capturing_notifications(
            "tools/call",
            json!({
                "name": name,
                "arguments": args,
            }),
        );
        assert!(resp.get("error").is_none(), "MCP error for {name}: {resp}");
        let result = &resp["result"];
        let text = result["content"][0]["text"].as_str().expect("text content");
        (
            serde_json::from_str(text).expect("tool returned json text"),
            notifs,
        )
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
fn mcp_stdio_e2e_3d_and_2d_lifecycle() {
    // Make sure zulvox binary is built into the same directory as zulvox-mcp.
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
        "expected zulvox binary at {} (build workspace first)",
        zulvox_exe.display()
    );

    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-e2e-{}", uuid::Uuid::new_v4().simple()));
    let p3d = tmp_root.join("game-3d");
    let p2d = tmp_root.join("game-2d");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-test", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    let tools = mcp.call("tools/list", json!({}));
    let list = tools["result"]["tools"].as_array().unwrap();
    assert_eq!(list.len(), 32, "expected 32 lean core default tools");

    // Verify canonical @zulvox/api and @zulvox/ui resources are exposed
    let res_dts = mcp.call("resources/read", json!({ "uri": "zulvox://docs/api.d.ts" }));
    let dts_text = res_dts["result"]["contents"][0]["text"].as_str().unwrap();
    assert!(dts_text.contains("declare module \"@zulvox/api\""));

    let res_ui_dts = mcp.call("resources/read", json!({ "uri": "zulvox://docs/ui.d.ts" }));
    let ui_dts_text = res_ui_dts["result"]["contents"][0]["text"]
        .as_str()
        .unwrap();
    assert!(ui_dts_text.contains("declare module \"@zulvox/ui\""));

    // 3D lifecycle
    mcp.call_tool(
        "project_create",
        json!({ "dir": p3d, "template": "3d-starter" }),
    );
    let added = mcp.call_tool(
        "entity_add",
        json!({
            "entity": {
                "id": "extra_prop",
                "name": "Extra Prop",
                "transform": { "position": [4.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#ffffff" } }
            }
        }),
    );
    let added_rev = added["revisionId"].as_str().unwrap().to_string();
    let check3 = mcp.call_tool("critic_check", json!({}));
    assert_eq!(check3["ok"], true);

    mcp.call_tool("play_start", json!({ "seed": 7 }));
    let step3 = mcp.call_tool(
        "play_step",
        json!({
            "ticks": 90,
            "inputs": [{ "action": "move", "axis": [0.0, 1.0], "frames": 90 }]
        }),
    );
    assert!(
        step3["goalsReached"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g == "finish"),
        "expected 3D goal reached: {step3}"
    );
    let _player3 = mcp.call_tool("play_query", json!({ "path": "/entity/player" }));
    mcp.call_tool("play_stop", json!({}));

    // Revert the entity.add and confirm extra_prop is gone
    mcp.call_tool("revert", json!({ "revisionId": added_rev }));
    let scene_after = mcp.call_tool("scene_read", json!({}));
    assert!(
        !scene_after["entities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["id"] == "extra_prop")
    );

    // 2D lifecycle
    mcp.call_tool(
        "project_create",
        json!({ "dir": p2d, "template": "2d-starter" }),
    );
    let check2 = mcp.call_tool("critic_check", json!({}));
    assert_eq!(check2["ok"], true);
    mcp.call_tool("play_start", json!({ "seed": 7 }));
    let step2 = mcp.call_tool(
        "play_step",
        json!({
            "ticks": 90,
            "inputs": [{ "action": "move", "axis": [1.0, 0.0], "frames": 90 }]
        }),
    );
    assert!(
        step2["goalsReached"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g == "finish"),
        "expected 2D goal reached: {step2}"
    );
    mcp.call_tool("play_stop", json!({}));

    // Progressive toolset enable test
    let en = mcp.call_tool("tools_enable", json!({ "toolsets": ["replay"] }));
    assert_eq!(en["ok"], true);
    let tools2 = mcp.call("tools/list", json!({}));
    assert_eq!(tools2["result"]["tools"].as_array().unwrap().len(), 33);

    let en2 = mcp.call_tool("tools_enable", json!({ "toolsets": ["scripts"] }));
    assert_eq!(en2["ok"], true);
    let tools3 = mcp.call("tools/list", json!({}));
    assert_eq!(tools3["result"]["tools"].as_array().unwrap().len(), 36);

    let en3 = mcp.call_tool("tools_enable", json!({ "toolsets": ["view"] }));
    assert_eq!(en3["ok"], true);
    let tools4 = mcp.call("tools/list", json!({}));
    assert_eq!(tools4["result"]["tools"].as_array().unwrap().len(), 40);

    let en4 = mcp.call_tool(
        "tools_enable",
        json!({ "toolsets": ["ui", "audio", "procgen", "critic"] }),
    );
    assert_eq!(en4["ok"], true);
    let tools5 = mcp.call("tools/list", json!({}));
    assert_eq!(tools5["result"]["tools"].as_array().unwrap().len(), 52);

    let en5 = mcp.call_tool(
        "tools_enable",
        json!({ "toolsets": ["anim", "nav", "terrain", "vfx"] }),
    );
    assert_eq!(en5["ok"], true);
    let tools6 = mcp.call("tools/list", json!({}));
    assert_eq!(tools6["result"]["tools"].as_array().unwrap().len(), 60);

    let en6 = mcp.call_tool("tools_enable", json!({ "toolsets": ["workspace"] }));
    assert_eq!(en6["ok"], true);
    let tools7 = mcp.call("tools/list", json!({}));
    assert_eq!(tools7["result"]["tools"].as_array().unwrap().len(), 62);

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_m5_anim_nav_terrain_vfx() {
    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-m5-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("m5-game");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m5", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    let default_tools = mcp.call("tools/list", json!({}));
    assert_eq!(
        default_tools["result"]["tools"].as_array().unwrap().len(),
        32
    );

    mcp.call_tool(
        "project_create",
        json!({ "dir": proj, "template": "3d-starter" }),
    );
    let en = mcp.call_tool(
        "tools_enable",
        json!({ "toolsets": ["anim", "nav", "terrain", "vfx"] }),
    );
    assert_eq!(en["ok"], true);

    // 1. anim.clips on a real generated rigged .glb
    let hero_path = proj.join("assets").join("hero_rigged.glb");
    std::fs::create_dir_all(hero_path.parent().unwrap()).expect("create assets dir");
    let spec = zulvox_anim::RiggedCharacterSpec::preset("hero", 42);
    zulvox_anim::write_rigged_character_glb(&spec, &hero_path).expect("write hero_rigged.glb");

    let clips = mcp.call_tool("anim_clips", json!({ "path": "assets/hero_rigged.glb" }));
    assert_eq!(clips["ok"], true, "anim.clips failed: {clips}");
    let clip_names: Vec<&str> = clips["clips"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    assert_eq!(clip_names.len(), 3, "expected 3 clips: {clips}");
    assert!(clip_names.contains(&"idle"), "missing idle: {clips}");
    assert!(clip_names.contains(&"walk"), "missing walk: {clips}");
    assert!(clip_names.contains(&"jump"), "missing jump: {clips}");

    // 2. critic.feel
    let feel = mcp.call_tool("critic_feel", json!({ "seed": 7 }));
    assert_eq!(feel["ok"], true, "critic.feel failed: {feel}");
    assert!(
        feel["jumpHeightM"].as_f64().unwrap_or(0.0) > 0.0,
        "expected positive jumpHeightM: {feel}"
    );

    // 3. nav.path + nav.summary
    let nav_path = mcp.call_tool(
        "nav_path",
        json!({
            "from": [0.0, 0.5, 2.0],
            "to": [0.0, 0.5, -5.0],
            "radius": 0.45
        }),
    );
    assert_eq!(nav_path["found"], true, "nav.path failed: {nav_path}");
    assert!(
        !nav_path["waypoints"].as_array().unwrap().is_empty(),
        "expected non-empty waypoints: {nav_path}"
    );

    let nav_sum = mcp.call_tool("nav_summary", json!({ "radius": 0.45 }));
    assert_eq!(nav_sum["ok"], true, "nav.summary failed: {nav_sum}");
    assert!(nav_sum["cols"].as_u64().unwrap_or(0) > 0);
    assert!(nav_sum["rows"].as_u64().unwrap_or(0) > 0);
    assert!(nav_sum["walkableRatio"].as_f64().unwrap_or(0.0) > 0.0);

    // 4. vfx.presets + vfx.burst
    let presets = mcp.call_tool("vfx_presets", json!({}));
    assert_eq!(
        presets["presets"].as_array().unwrap().len(),
        7,
        "expected 7 VFX presets: {presets}"
    );
    let burst = mcp.call_tool(
        "vfx_burst",
        json!({ "preset": "magic", "position": [0.0, 1.5, -4.0], "count": 20 }),
    );
    assert_eq!(burst["ok"], true, "vfx.burst failed: {burst}");
    assert_eq!(burst["eventName"], "vfx-burst");

    // 5. Terrain entity + terrain.add_op + terrain.sample
    mcp.call_tool(
        "entity_add",
        json!({
            "entity": {
                "id": "terrain",
                "name": "Highland Terrain",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "terrain": {
                        "width": 17,
                        "depth": 17,
                        "size": [20.0, 20.0],
                        "heightScale": 1.0,
                        "seed": 42,
                        "ops": []
                    }
                }
            }
        }),
    );
    let add_op = mcp.call_tool(
        "terrain_add_op",
        json!({
            "id": "terrain",
            "op": {
                "op": "flatten",
                "x": 0.0,
                "z": 0.0,
                "radius": 6.0,
                "targetHeight": 1.5,
                "blend": 1.0
            }
        }),
    );
    assert!(
        add_op["revisionId"].as_str().is_some(),
        "expected revisionId from terrain.add_op: {add_op}"
    );
    let sample = mcp.call_tool("terrain_sample", json!({ "x": 0.0, "z": 0.0 }));
    assert_eq!(sample["found"], true, "terrain.sample failed: {sample}");
    let h = sample["height"].as_f64().unwrap();
    assert!((h - 1.5).abs() < 0.05, "expected height ~1.5, got {h}");
    assert!(sample["normal"].as_array().is_some());

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_m4_ui_audio_procgen_playtest() {
    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-m4-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("m4-game");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m4", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    let default_tools = mcp.call("tools/list", json!({}));
    assert_eq!(
        default_tools["result"]["tools"].as_array().unwrap().len(),
        32
    );

    mcp.call_tool(
        "project_create",
        json!({ "dir": proj, "template": "3d-starter" }),
    );
    let en = mcp.call_tool(
        "tools_enable",
        json!({ "toolsets": ["ui", "audio", "procgen", "critic"] }),
    );
    assert_eq!(en["ok"], true);

    let mesh = mcp.call_tool(
        "procgen_mesh",
        json!({
            "kind": "crystal",
            "path": "assets/crystal.glb",
            "seed": 7,
            "color": "#38bdf8"
        }),
    );
    assert_eq!(mesh["ok"], true);
    let glb_bytes = std::fs::read(proj.join("assets/crystal.glb")).expect("crystal.glb exists");
    assert!(glb_bytes.starts_with(b"glTF"), "expected glTF magic header");

    let tex = mcp.call_tool(
        "procgen_texture",
        json!({
            "kind": "dungeon-tileset",
            "path": "assets/tiles.png",
            "seed": 7
        }),
    );
    assert_eq!(tex["ok"], true);
    let png_bytes = std::fs::read(proj.join("assets/tiles.png")).expect("tiles.png exists");
    assert!(
        png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected PNG magic header"
    );

    let sfx = mcp.call_tool(
        "audio_synth",
        json!({
            "path": "assets/pickup.wav",
            "preset": "pickup",
            "seed": 7
        }),
    );
    assert_eq!(sfx["ok"], true);
    let wav_bytes = std::fs::read(proj.join("assets/pickup.wav")).expect("pickup.wav exists");
    assert!(wav_bytes.starts_with(b"RIFF"), "expected RIFF WAV header");

    let ui_doc = json!({
        "schemaVersion": 1,
        "id": "hud",
        "name": "HUD",
        "root": {
            "id": "root",
            "kind": "container",
            "style": { "position": "relative", "widthPct": 100.0, "heightPct": 100.0 },
            "children": [
                {
                    "id": "panel_obj",
                    "kind": "panel",
                    "style": {
                        "position": "absolute",
                        "top": 16.0,
                        "left": 16.0,
                        "width": 280.0,
                        "direction": "column",
                        "gap": 8.0,
                        "padding": [12.0, 16.0, 12.0, 16.0],
                        "background": "#0b1220cc",
                        "borderColor": "#38bdf866",
                        "borderWidth": 1.0,
                        "borderRadius": 8.0
                    },
                    "children": [
                        {
                            "id": "lbl_title",
                            "kind": "text",
                            "text": "Reach the Exit",
                            "style": { "fontSize": 18.0, "color": "#f8fafc" }
                        },
                        {
                            "id": "bar_goal",
                            "kind": "progress-bar",
                            "value": 0.0,
                            "max": 1.0,
                            "style": {
                                "width": 244.0,
                                "height": 10.0,
                                "background": "#1e293b",
                                "color": "#38bdf8"
                            }
                        }
                    ]
                }
            ]
        }
    });
    let ui_write = mcp.call_tool("ui_write", json!({ "ui": ui_doc }));
    assert!(ui_write["revisionId"].as_str().is_some());

    let ui_check = mcp.call_tool("ui_check", json!({}));
    assert_eq!(ui_check["ok"], true, "ui.check failed: {ui_check}");
    assert_eq!(ui_check["errors"], 0, "ui.check errors: {ui_check}");
    assert_eq!(ui_check["warnings"], 0, "ui.check warnings: {ui_check}");

    let play = mcp.call_tool("critic_play", json!({ "seed": 7, "maxTicks": 400 }));
    assert_eq!(play["ok"], true, "critic.play failed: {play}");

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_offscreen_render_and_inspect() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let kd3d = manifest_dir
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("key-door-3d");
    let tmp_png = std::env::temp_dir().join(format!(
        "zulvox-mcp-m3-{}.png",
        uuid::Uuid::new_v4().simple()
    ));

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m3", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    assert_eq!(init["result"]["serverInfo"]["name"], "zulvox-mcp");
    assert_eq!(init["result"]["serverInfo"]["version"], "2.3.0");
    mcp.notify("notifications/initialized");

    mcp.call_tool("project_open", json!({ "dir": kd3d }));
    let en = mcp.call_tool("tools_enable", json!({ "toolsets": ["view"] }));
    assert_eq!(en["ok"], true);
    let view_render_schema = en["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "view_render")
        .expect("view_render in tools_enable response");
    let props = view_render_schema["inputSchema"]["properties"]
        .as_object()
        .expect("view_render properties");
    assert!(props.contains_key("renderWidth"));
    assert!(props.contains_key("renderHeight"));

    mcp.call_tool("play_start", json!({ "seed": 7, "offscreen": true }));

    let render = mcp.call_tool(
        "view_render",
        json!({
            "width": 320,
            "height": 180,
            "renderWidth": 640,
            "renderHeight": 360,
            "savePath": tmp_png,
        }),
    );
    assert_eq!(render["width"], 320);
    assert_eq!(render["height"], 180);
    let png_bytes = std::fs::read(&tmp_png).expect("saved PNG exists");
    assert!(
        png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected PNG magic header"
    );

    let (unpaired_err, _) = mcp.call_tool_raw_with_notifications(
        "view_render",
        json!({ "width": 320, "height": 180, "renderWidth": 640 }),
    );
    assert_eq!(unpaired_err["error"]["code"], "invalid_args");

    let (oob_err, _) = mcp.call_tool_raw_with_notifications(
        "view_render",
        json!({ "width": 320, "height": 180, "renderWidth": 8000, "renderHeight": 720 }),
    );
    assert_eq!(oob_err["error"]["code"], "invalid_args");

    let inspect = mcp.call_tool(
        "view_inspect",
        json!({
            "width": 320,
            "height": 180,
            "focus": ["player", "door", "key_item"],
        }),
    );
    assert!(
        inspect["visibleCount"].as_u64().unwrap_or(0) >= 3,
        "expected at least 3 visible entities: {inspect}"
    );
    assert_eq!(inspect["tone"]["isFlatBlack"], false, "tone: {inspect}");

    let cams = mcp.call_tool("view_cameras", json!({}));
    assert!(
        cams["cameras"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty())
            || cams.get("primary").is_some(),
        "expected cameras payload: {cams}"
    );

    let proj = mcp.call_tool("view_project", json!({ "entity": "player" }));
    assert!(
        proj.get("px").is_some() || proj.get("screen").is_some() || proj.get("x").is_some(),
        "expected projected point payload: {proj}"
    );

    mcp.call_tool("play_stop", json!({}));
    mcp.close();
    let _ = std::fs::remove_file(&tmp_png);
}

#[test]
fn mcp_stdio_e2e_scripted_key_door_and_hot_reload() {
    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-m2-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("kd-mcp");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m2", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    mcp.call_tool(
        "project_create",
        json!({ "dir": proj, "template": "3d-starter" }),
    );

    // Write key + door scripts via MCP (commit rev + strict typecheck)
    let key_write = mcp.call_tool(
        "script_write",
        json!({
            "path": "scripts/key.ts",
            "content": r#"import type { EntityHandle, ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  if (typeof ctx.state.collected !== "boolean") ctx.state.collected = false;
}
export function onTrigger(ctx: ScriptContext, other: EntityHandle, phase: "enter" | "exit"): void {
  if (phase !== "enter" || ctx.state.collected || !other.hasTag("player")) return;
  ctx.state.collected = true;
  ctx.entity.visible = false;
  ctx.entity.setColliderEnabled(false);
  ctx.events.emit("key-collected", { by: other.id });
  ctx.events.emitTo("door", "unlock", { keyId: "brass" });
}
"#
        }),
    );
    assert_eq!(key_write["ok"], true, "key.ts failed check: {key_write}");

    let door_write = mcp.call_tool(
        "script_write",
        json!({
            "path": "scripts/door.ts",
            "content": r#"import type { ScriptContext, SimEventData } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  if (typeof ctx.state.unlocked !== "boolean") ctx.state.unlocked = false;
  if (typeof ctx.state.ticks !== "number") ctx.state.ticks = 0;
}
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.ticks = (ctx.state.ticks as number) + 1;
}
export function onEvent(ctx: ScriptContext, event: SimEventData): void {
  if (event.name !== "unlock" || ctx.state.unlocked) return;
  ctx.state.unlocked = true;
  ctx.entity.visible = false;
  ctx.entity.setColliderEnabled(false);
  ctx.events.emit("door-unlocked", {});
}
"#
        }),
    );
    let door_rev = door_write["revisionId"].as_str().unwrap().to_string();
    assert_eq!(door_write["ok"], true, "door.ts failed check: {door_write}");

    // Add key, left/right walls, and door across the path to goal_finish (at [0, 1, -6]).
    mcp.call_tool(
        "entity_add",
        json!({
            "entity": {
                "id": "key_item",
                "name": "Key",
                "tags": ["key"],
                "transform": { "position": [3.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "mesh": { "asset": "builtin:sphere", "color": "#f4c430" },
                    "collider": { "shape": "sphere", "radius": 0.8, "isTrigger": true },
                    "script": { "module": "scripts/key.ts", "props": {} }
                }
            }
        }),
    );
    mcp.call_tool(
        "entity_add",
        json!({
            "entity": {
                "id": "door",
                "name": "Door",
                "tags": ["door"],
                "transform": { "position": [0.0, 1.5, -3.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "mesh": { "asset": "builtin:box", "color": "#c94a4a" },
                    "rigidbody": { "kind": "static" },
                    "collider": { "shape": "box", "size": [10.0, 3.0, 0.8], "isTrigger": false },
                    "script": { "module": "scripts/door.ts", "props": {} }
                }
            }
        }),
    );

    let sc = mcp.call_tool("script_check", json!({ "requireTsc": true }));
    assert_eq!(sc["ok"], true, "script.check failed: {sc}");
    assert_eq!(sc["engine"], "tsc+oxc");

    // 1. Blocked check without key
    mcp.call_tool("play_start", json!({ "seed": 11 }));
    let blocked = mcp.call_tool(
        "play_step",
        json!({
            "ticks": 80,
            "inputs": [{ "action": "move", "axis": [0.0, 1.0], "frames": 80 }]
        }),
    );
    assert!(blocked["goalsReached"].as_array().unwrap().is_empty());
    mcp.call_tool("play_stop", json!({}));

    // 2. Solve + hot reload preserving state
    mcp.call_tool("play_start", json!({ "seed": 11 }));
    mcp.call_tool(
        "play_step",
        json!({
            "ticks": 35,
            "inputs": [{ "action": "move", "axis": [1.0, 0.0], "frames": 35 }]
        }),
    );
    mcp.call_tool(
        "play_step",
        json!({
            "ticks": 35,
            "inputs": [{ "action": "move", "axis": [-1.0, 0.0], "frames": 35 }]
        }),
    );
    let step_goal = mcp.call_tool(
        "play_step",
        json!({
            "ticks": 90,
            "inputs": [{ "action": "move", "axis": [0.0, 1.0], "frames": 90 }]
        }),
    );
    assert!(
        step_goal["goalsReached"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g == "finish"),
        "expected finish reached after unlocking door: {step_goal}"
    );
    let door_before = mcp.call_tool("play_query", json!({ "path": "/entity/door" }));
    let ticks_before = door_before["scriptState"]["ticks"].as_i64().unwrap();
    assert_eq!(door_before["scriptState"]["unlocked"], true);
    assert_eq!(ticks_before, 160);

    // Hot-reload door.ts to add +10 per tick while preserving ticks=160 and unlocked=true.
    let reload = mcp.call_tool(
        "play_reload_module",
        json!({
            "module": "scripts/door.ts",
            "source": r#"import type { ScriptContext } from "@zulvox/api";
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.ticks = (ctx.state.ticks as number) + 10;
}
"#
        }),
    );
    assert_eq!(reload["ok"], true, "reload failed: {reload}");
    assert_eq!(reload["preservedStateCount"], 1);
    mcp.call_tool("play_step", json!({ "ticks": 1 }));
    let door_after = mcp.call_tool("play_query", json!({ "path": "/entity/door" }));
    assert_eq!(door_after["scriptState"]["unlocked"], true);
    assert_eq!(door_after["scriptState"]["ticks"], 170);

    let stats = mcp.call_tool("script_stats", json!({}));
    assert!(stats["loadedModules"].as_array().unwrap().len() >= 2);
    let _logs = mcp.call_tool("script_logs", json!({ "limit": 10 }));

    mcp.call_tool("play_stop", json!({}));

    // Revert the door.ts script revision cleanly
    mcp.call_tool("revert", json!({ "revisionId": door_rev }));
    let listed = mcp.call_tool("script_list", json!({}));
    assert!(
        !listed["scripts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s == "scripts/door.ts")
    );

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_m6_tsx_and_workspace_service() {
    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-m6-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("m6-game");
    zulvox_workspace::Workspace::create(&proj, "3d-starter", Some("M6 Showcase"))
        .expect("create project");

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let service = rt
        .block_on(zulvox_workspace::start_workspace_service(
            proj.clone(),
            std::net::IpAddr::from([127, 0, 0, 1]),
            0,
        ))
        .expect("start workspace service");
    let disc_file = zulvox_workspace::discovery_path(&proj);
    assert!(disc_file.is_file(), "expected .zulvox/service.json");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m6", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    mcp.call_tool("project_open", json!({ "dir": proj }));
    let en = mcp.call_tool("tools_enable", json!({ "toolsets": ["ui", "workspace"] }));
    assert_eq!(en["ok"], true);

    let presence = mcp.call_tool("workspace_presence", json!({}));
    assert_eq!(presence["ok"], true);
    assert_eq!(presence["serviceConnected"], true, "presence: {presence}");
    assert!(
        presence["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "mcp-agent" && e["name"] == "zulvox-mcp"),
        "expected mcp-agent presence entry: {presence}"
    );

    let css = r#"
        :root {
            --bg-panel: #0b1220cc;
            --bg-surface: #1e293be6;
            --border-accent: #38bdf866;
            --text-primary: #f8fafc;
            --text-accent: #7dd3fc;
        }
        .hud-root { position: relative; width: 100%; height: 100%; }
        .panel {
            position: absolute;
            top: 16px;
            left: 16px;
            width: 340px;
            flex-direction: column;
            gap: 8px;
            padding: 12px 16px;
            background: var(--bg-panel);
            border: 1px solid var(--border-accent);
            border-radius: 10px;
        }
        .title { font-size: 18px; color: var(--text-primary); }
        .stat { font-size: 14px; color: var(--text-accent); }
        .track {
            width: 304px;
            height: 10px;
            background: #1e293b;
            border: 1px solid var(--border-accent);
            border-radius: 5px;
            color: #38bdf8;
        }
        .badge {
            position: absolute;
            top: 16px;
            right: 16px;
            padding: 8px 14px;
            background: var(--bg-surface);
            border: 1px solid #47556999;
            border-radius: 8px;
            font-size: 13px;
            color: var(--text-primary);
        }
    "#;
    let tsx = r#"
        import { Badge, Container, Panel, ProgressBar, Text } from "@zulvox/ui";
        export default function ShowcaseHud() {
            return (
                <Container id="hud_root" className="hud-root">
                    <Panel id="panel_obj" className="panel">
                        <Text id="lbl_title" className="title">Dungeon Sanctum</Text>
                        <Text id="lbl_goals" className="stat">Goals: {goalsReached}/{goalsTotal}</Text>
                        <ProgressBar id="bar_goal" className="track" value={0} max={1} />
                    </Panel>
                    <Badge id="badge_fps" className="badge">Seed 7 | 60 Hz</Badge>
                </Container>
            );
        }
    "#;

    let compiled = mcp.call_tool(
        "ui_compile_tsx",
        json!({
            "tsxSource": tsx,
            "cssSource": css,
            "id": "dungeon_hud",
            "name": "Dungeon Sanctum HUD",
            "writeToScene": true,
            "summary": "Compile TSX showcase HUD"
        }),
    );
    assert_eq!(compiled["ok"], true, "ui.compile_tsx failed: {compiled}");
    assert_eq!(compiled["ui"]["id"], "dungeon_hud");
    assert_eq!(
        compiled["validation"]["ok"], true,
        "validation failed: {compiled}"
    );
    let rev_id = compiled["revisionId"].as_str().unwrap().to_string();

    let ui_check = mcp.call_tool("ui_check", json!({}));
    assert_eq!(ui_check["ok"], true, "ui.check failed: {ui_check}");
    assert_eq!(ui_check["errors"], 0, "ui.check errors: {ui_check}");
    assert_eq!(ui_check["warnings"], 0, "ui.check warnings: {ui_check}");

    let rev_latest = mcp.call_tool("workspace_revision", json!({}));
    assert_eq!(rev_latest["revisionId"], rev_id);
    assert!(
        rev_latest["inversePatches"]
            .as_object()
            .is_some_and(|m| !m.is_empty()),
        "expected inversePatches in revision record: {rev_latest}"
    );

    let rev_explicit = mcp.call_tool("workspace_revision", json!({ "revisionId": rev_id }));
    assert_eq!(rev_explicit["revisionId"], rev_id);

    mcp.call_tool("revert", json!({ "revisionId": rev_id }));
    let ui_after_revert = mcp.call_tool("ui_read", json!({}));
    assert!(
        ui_after_revert["ui"].is_null(),
        "expected scene UI reverted to null: {ui_after_revert}"
    );

    let service_url = service.discovery.http_url.clone();
    mcp.close();

    // Verify clean leave on MCP shutdown.
    let client = zulvox_workspace::WorkspaceServiceClient::from_url(service_url);
    let after_presence = rt
        .block_on(client.presence())
        .expect("presence after close");
    assert!(
        !after_presence
            .entries
            .iter()
            .any(|e| e.kind == zulvox_workspace::PresenceKind::McpAgent),
        "expected mcp-agent to leave on close: {after_presence:?}"
    );

    service.shutdown();
    rt.block_on(service.wait());
    assert!(
        !disc_file.exists(),
        "expected .zulvox/service.json removed on shutdown"
    );

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_m7_profile_shader_prefab_persistence() {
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
        "expected zulvox binary at {} (build workspace first)",
        zulvox_exe.display()
    );

    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-m7-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("m7-game");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m7", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    // 1. Default core tool count must remain EXACTLY 32.
    let default_tools = mcp.call("tools/list", json!({}));
    assert_eq!(
        default_tools["result"]["tools"].as_array().unwrap().len(),
        32,
        "expected 32 lean core default tools"
    );

    // 2. Enabling all 16 toolsets yields EXACTLY 78 tools.
    let en = mcp.call_tool(
        "tools_enable",
        json!({
            "toolsets": [
                "replay", "scripts", "view", "ui", "audio", "procgen", "critic",
                "anim", "nav", "terrain", "vfx", "workspace",
                "profile", "shader", "prefab", "persistence"
            ]
        }),
    );
    assert_eq!(en["ok"], true);
    let all_tools = mcp.call("tools/list", json!({}));
    let all_list = all_tools["result"]["tools"].as_array().unwrap();
    assert_eq!(
        all_list.len(),
        78,
        "expected 78 total tools across 16 toolsets"
    );
    for expected in [
        "profile_summary",
        "profile_why",
        "profile_diff",
        "profile_trace",
        "shader_check",
        "shader_templates",
        "prefab_list",
        "prefab_create",
        "prefab_instantiate",
        "save_list",
        "save_read",
        "save_write",
        "settings_read",
        "settings_write",
        "strings_audit",
        "strings_set",
    ] {
        assert!(
            all_list.iter().any(|t| t["name"] == expected),
            "missing M7 tool '{expected}' in tools/list"
        );
    }

    // 3. Verify zulvox://docs/shader-wgsl resource.
    let resources = mcp.call("resources/list", json!({}));
    assert!(
        resources["result"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["uri"] == "zulvox://docs/shader-wgsl"),
        "missing zulvox://docs/shader-wgsl resource"
    );
    let res_wgsl = mcp.call(
        "resources/read",
        json!({ "uri": "zulvox://docs/shader-wgsl" }),
    );
    let wgsl_doc = res_wgsl["result"]["contents"][0]["text"].as_str().unwrap();
    assert!(
        wgsl_doc.contains("shade_surface") && wgsl_doc.contains("SurfaceInput"),
        "unexpected shader-wgsl docs: {wgsl_doc}"
    );

    // 4. Open a fresh 3d-starter project.
    mcp.call_tool(
        "project_create",
        json!({ "dir": proj, "template": "3d-starter", "name": "M7 E2E" }),
    );

    // 5. shader.templates + shader.check (valid + sandbox violation)
    let templates = mcp.call_tool("shader_templates", json!({}));
    let tpl_arr = templates["templates"].as_array().unwrap();
    assert_eq!(tpl_arr.len(), 4, "expected 4 shader templates: {templates}");
    let sample_src = tpl_arr[0]["source"].as_str().unwrap();
    let check_ok = mcp.call_tool("shader_check", json!({ "source": sample_src }));
    assert_eq!(check_ok["ok"], true, "valid template rejected: {check_ok}");
    assert_eq!(check_ok["hasShadeSurface"], true);
    let check_bad = mcp.call_tool(
        "shader_check",
        json!({
            "source": "@compute fn bad() -> vec4<f32> { return vec4<f32>(0.0); }"
        }),
    );
    assert_eq!(check_bad["ok"], false, "expected bad shader rejected");
    assert!(
        check_bad["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["code"] == "shader-sandbox-violation"),
        "expected shader-sandbox-violation: {check_bad}"
    );

    // 6. prefab.list / prefab.create / prefab.instantiate
    let prefabs_empty = mcp.call_tool("prefab_list", json!({}));
    assert!(prefabs_empty["prefabs"].as_array().unwrap().is_empty());
    mcp.call_tool(
        "entity_add",
        json!({
            "entity": {
                "id": "src_pillar",
                "name": "Source Pillar",
                "transform": { "position": [2.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "mesh": { "asset": "builtin:cylinder", "color": "#475569" } }
            }
        }),
    );
    let created = mcp.call_tool(
        "prefab_create",
        json!({
            "id": "pillar",
            "name": "Stone Pillar",
            "path": "prefabs/pillar.prefab.json",
            "entityIds": ["src_pillar"]
        }),
    );
    assert_eq!(created["path"], "prefabs/pillar.prefab.json");
    let prefabs_after = mcp.call_tool("prefab_list", json!({}));
    assert!(
        prefabs_after["prefabs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p == "prefabs/pillar.prefab.json"),
        "expected created prefab in list: {prefabs_after}"
    );
    let inst = mcp.call_tool(
        "prefab_instantiate",
        json!({
            "prefab": "prefabs/pillar.prefab.json",
            "id": "pillar_west",
            "position": [-4.0, 1.0, -2.0]
        }),
    );
    assert_eq!(inst["validation"]["ok"], true, "instantiate failed: {inst}");
    assert_eq!(inst["entityIds"][0], "pillar_west");

    // 7. save.write / save.read / save.list
    let wrote_save = mcp.call_tool(
        "save_write",
        json!({
            "slot": "slot1",
            "tick": 120,
            "seed": 7,
            "goalsReached": ["finish"],
            "playerPosition": [0.0, 1.0, -5.0],
            "data": { "score": 42 }
        }),
    );
    assert_eq!(wrote_save["ok"], true);
    assert_eq!(wrote_save["checksumValid"], true);
    let read_save = mcp.call_tool("save_read", json!({ "slot": "slot1" }));
    assert_eq!(read_save["checksumValid"], true);
    assert_eq!(read_save["save"]["tick"], 120);
    assert_eq!(read_save["save"]["data"]["score"], 42);
    let saves = mcp.call_tool("save_list", json!({}));
    assert_eq!(saves["saves"].as_array().unwrap().len(), 1);

    // 8. settings.write / settings.read
    let wrote_settings = mcp.call_tool(
        "settings_write",
        json!({
            "settings": { "audioMaster": 0.65, "locale": "es", "width": 1920, "height": 1080 }
        }),
    );
    assert_eq!(wrote_settings["ok"], true);
    let read_settings = mcp.call_tool("settings_read", json!({}));
    assert!((read_settings["audioMaster"].as_f64().unwrap() - 0.65).abs() < 0.001);
    assert_eq!(read_settings["locale"], "es");
    assert_eq!(read_settings["width"], 1920);

    // 9. strings.set / strings.audit
    mcp.call_tool(
        "strings_set",
        json!({ "locale": "en", "key": "hud.greeting", "value": "Welcome" }),
    );
    let audit_missing = mcp.call_tool("strings_audit", json!({}));
    assert_eq!(
        audit_missing["ok"], false,
        "expected missing goal.finish from 3d-starter: {audit_missing}"
    );
    assert!(
        audit_missing["missingByLocale"]["en"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k == "goal.finish"),
        "expected goal.finish missing in en: {audit_missing}"
    );
    mcp.call_tool(
        "strings_set",
        json!({ "locale": "en", "key": "goal.finish", "value": "Finish" }),
    );
    mcp.call_tool(
        "strings_set",
        json!({ "locale": "es", "key": "hud.greeting", "value": "Bienvenido" }),
    );
    mcp.call_tool(
        "strings_set",
        json!({ "locale": "es", "key": "goal.finish", "value": "Meta" }),
    );
    let audit_es = mcp.call_tool("strings_audit", json!({}));
    assert_eq!(
        audit_es["ok"], true,
        "expected complete es catalog: {audit_es}"
    );
    assert!(audit_es["locales"].as_array().unwrap().len() >= 2);

    // 10. profile.summary / profile.why / profile.diff / profile.trace via ephemeral worker
    mcp.call_tool("play_start", json!({ "seed": 7 }));
    mcp.call_tool("play_step", json!({ "ticks": 30 }));
    let prof_sum = mcp.call_tool("profile_summary", json!({}));
    assert_eq!(prof_sum["sampleCount"], 30, "profile.summary: {prof_sum}");
    let prof_why = mcp.call_tool("profile_why", json!({ "budgetMs": 16.67 }));
    assert_eq!(prof_why["sampleCount"], 30, "profile.why: {prof_why}");
    assert!(prof_why["summary"].as_str().is_some());
    let prof_diff = mcp.call_tool(
        "profile_diff",
        json!({ "before": prof_sum, "thresholdPct": 5.0 }),
    );
    assert_eq!(
        prof_diff["verdict"], "unchanged",
        "profile.diff: {prof_diff}"
    );
    let prof_trace = mcp.call_tool("profile_trace", json!({}));
    assert!(
        !prof_trace["traceEvents"].as_array().unwrap().is_empty(),
        "expected traceEvents in profile.trace: {prof_trace}"
    );
    mcp.call_tool("play_stop", json!({}));

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_m8_export() {
    let bin_dir = PathBuf::from(env!("CARGO_BIN_EXE_zulvox-mcp"))
        .parent()
        .unwrap()
        .to_path_buf();
    let player_bin = bin_dir.join(if cfg!(windows) {
        "zulvox-player.exe"
    } else {
        "zulvox-player"
    });
    assert!(
        player_bin.is_file(),
        "expected zulvox-player binary at {} (build zulvox-player first)",
        player_bin.display()
    );

    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-m8-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("m8-game");
    let web_out = tmp_root.join("out-web");
    let win_out = tmp_root.join("out-win");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m8", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    // 1. Default core tool count must remain EXACTLY 32.
    let default_tools = mcp.call("tools/list", json!({}));
    assert_eq!(
        default_tools["result"]["tools"].as_array().unwrap().len(),
        32,
        "expected 32 lean core default tools"
    );

    // 2. Enabling all 17 toolsets yields EXACTLY 81 tools.
    let en = mcp.call_tool(
        "tools_enable",
        json!({
            "toolsets": [
                "replay", "scripts", "view", "ui", "audio", "procgen", "critic",
                "anim", "nav", "terrain", "vfx", "workspace",
                "profile", "shader", "prefab", "persistence", "export"
            ]
        }),
    );
    assert_eq!(en["ok"], true);
    let all_tools = mcp.call("tools/list", json!({}));
    let all_list = all_tools["result"]["tools"].as_array().unwrap();
    assert_eq!(
        all_list.len(),
        81,
        "expected 81 total tools across 17 toolsets"
    );
    for expected in ["export_targets", "export_build", "export_verify"] {
        assert!(
            all_list.iter().any(|t| t["name"] == expected),
            "missing M8 tool '{expected}' in tools/list"
        );
    }

    // 3. export.targets reports all 6 v2.0.0 targets.
    let targets = mcp.call_tool("export_targets", json!({}));
    assert_eq!(targets["ok"], true, "export.targets failed: {targets}");
    assert_eq!(targets["capabilities"]["zpak"], true);
    assert_eq!(targets["capabilities"]["wasm"], true);
    assert_eq!(targets["capabilities"]["webGpu"], true);
    assert_eq!(targets["capabilities"]["webGl2"], true);
    let target_arr = targets["targets"].as_array().unwrap();
    assert_eq!(target_arr.len(), 6, "expected 6 export targets: {targets}");
    for expected in ["windows", "linux", "macos", "android", "ios", "web"] {
        assert!(
            target_arr.iter().any(|t| t["target"] == expected),
            "missing target '{expected}': {targets}"
        );
    }

    // 4. Create a fresh 3d-starter project and export web + verify.
    mcp.call_tool(
        "project_create",
        json!({ "dir": proj, "template": "3d-starter", "name": "M8 E2E" }),
    );
    let web_build = mcp.call_tool(
        "export_build",
        json!({
            "target": "web",
            "outDir": web_out,
        }),
    );
    assert_eq!(
        web_build["ok"], true,
        "web export.build failed: {web_build}"
    );
    let web_verify = mcp.call_tool("export_verify", json!({ "path": web_out }));
    assert_eq!(
        web_verify["ok"], true,
        "web export.verify failed: {web_verify}"
    );
    assert_eq!(web_verify["wasmValid"], true, "wasm invalid: {web_verify}");
    assert_eq!(web_verify["pakValid"], true, "pak invalid: {web_verify}");

    // 5. Export windows standalone exe with embedded pak and verify.
    let win_build = mcp.call_tool(
        "export_build",
        json!({
            "target": "windows",
            "outDir": win_out,
            "profile": "debug",
            "playerBin": player_bin,
        }),
    );
    assert_eq!(
        win_build["ok"], true,
        "windows export.build failed: {win_build}"
    );
    assert_eq!(win_build["nativeBinaryEmbedded"], true);
    let win_exe = win_build["primaryArtifact"].as_str().unwrap();
    let win_verify = mcp.call_tool("export_verify", json!({ "path": win_exe }));
    assert_eq!(
        win_verify["ok"], true,
        "windows export.verify failed: {win_verify}"
    );
    assert_eq!(
        win_verify["embedded"], true,
        "expected embedded=true: {win_verify}"
    );

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_m9_asset_gen() {
    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-m9-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("m9-game");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-m9", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    // 1. Default core tool count must remain EXACTLY 32.
    let default_tools = mcp.call("tools/list", json!({}));
    assert_eq!(
        default_tools["result"]["tools"].as_array().unwrap().len(),
        32,
        "expected 32 lean core default tools"
    );

    // 2. Enabling all 18 toolsets yields EXACTLY 84 tools.
    let en = mcp.call_tool(
        "tools_enable",
        json!({
            "toolsets": [
                "replay", "scripts", "view", "ui", "audio", "procgen", "critic",
                "anim", "nav", "terrain", "vfx", "workspace",
                "profile", "shader", "prefab", "persistence", "export", "asset_gen"
            ]
        }),
    );
    assert_eq!(en["ok"], true);
    let all_tools = mcp.call("tools/list", json!({}));
    let all_list = all_tools["result"]["tools"].as_array().unwrap();
    assert_eq!(
        all_list.len(),
        84,
        "expected 84 total tools across 18 toolsets"
    );
    for expected in [
        "assets_hooks_status",
        "assets_hooks_configure",
        "assets_generate",
    ] {
        assert!(
            all_list.iter().any(|t| t["name"] == expected),
            "missing M9 tool '{expected}' in tools/list"
        );
    }

    // 3. Create project and inspect default disabled hook status.
    mcp.call_tool(
        "project_create",
        json!({ "dir": proj, "template": "3d-starter", "name": "M9 E2E" }),
    );
    let status = mcp.call_tool("assets_hooks_status", json!({}));
    assert_eq!(status["ok"], true, "assets.hooks_status failed: {status}");
    assert_eq!(status["config"]["enabled"], false);
    assert_eq!(status["config"]["allowExternalCommands"], false);
    assert_eq!(status["defaultProvider"], "procgen-local");

    // 4. Built-in procgen-local generation succeeds without external commands enabled.
    let gen_mesh = mcp.call_tool(
        "assets_generate",
        json!({
            "kind": "mesh",
            "prompt": "ancient crystal pillar",
            "outPath": "assets/gen_crystal.glb",
            "seed": 42
        }),
    );
    assert_eq!(
        gen_mesh["ok"], true,
        "assets.generate mesh failed: {gen_mesh}"
    );
    assert_eq!(gen_mesh["provider"], "procgen-local");
    let glb_bytes = std::fs::read(proj.join("assets/gen_crystal.glb")).expect("gen_crystal.glb");
    assert!(glb_bytes.starts_with(b"glTF"), "expected glTF header");

    let gen_shader = mcp.call_tool(
        "assets_generate",
        json!({
            "kind": "shader",
            "prompt": "glowing hologram scan",
            "outPath": "assets/gen_holo.shader.wgsl",
            "seed": 7
        }),
    );
    assert_eq!(
        gen_shader["ok"], true,
        "assets.generate shader failed: {gen_shader}"
    );
    let shader_src =
        std::fs::read_to_string(proj.join("assets/gen_holo.shader.wgsl")).expect("shader exists");
    assert!(shader_src.contains("shade_surface"));

    // 5. External provider invocation fails cleanly with asset-gen-disabled by default.
    let disabled_resp = mcp.call(
        "tools/call",
        json!({
            "name": "assets_generate",
            "arguments": {
                "kind": "texture",
                "prompt": "runic stone",
                "outPath": "assets/ext.png",
                "provider": "my-ext"
            }
        }),
    );
    assert_eq!(disabled_resp["result"]["isError"], true);
    let err_text = disabled_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let err_json: Value = serde_json::from_str(err_text).expect("error json");
    assert_eq!(
        err_json["error"]["code"], "asset-gen-disabled",
        "expected asset-gen-disabled, got {err_json}"
    );

    // 6. Configure hooks and verify persistence via assets.hooks_status.
    let configured = mcp.call_tool(
        "assets_hooks_configure",
        json!({
            "enabled": true,
            "allowExternalCommands": false,
            "providers": [
                {
                    "id": "my-ext",
                    "kinds": ["texture"],
                    "command": "node",
                    "args": ["-e", "process.exit(0)"],
                    "timeoutS": 10,
                    "enabled": true
                }
            ]
        }),
    );
    assert_eq!(configured["ok"], true, "configure failed: {configured}");
    assert_eq!(configured["config"]["enabled"], true);
    assert_eq!(configured["config"]["allowExternalCommands"], false);

    let status2 = mcp.call_tool("assets_hooks_status", json!({}));
    assert_eq!(status2["configExists"], true);
    assert_eq!(status2["config"]["enabled"], true);
    assert_eq!(status2["config"]["providers"].as_array().unwrap().len(), 1);

    // External command is still blocked while allowExternalCommands == false.
    let still_disabled = mcp.call(
        "tools/call",
        json!({
            "name": "assets_generate",
            "arguments": {
                "kind": "texture",
                "prompt": "runic stone",
                "outPath": "assets/ext.png",
                "provider": "my-ext"
            }
        }),
    );
    assert_eq!(still_disabled["result"]["isError"], true);
    let err_text2 = still_disabled["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let err_json2: Value = serde_json::from_str(err_text2).expect("error json");
    assert_eq!(err_json2["error"]["code"], "asset-gen-disabled");

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_v18_import_toolset() {
    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-v18", "version": "1.8.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    let list0 = mcp.call("tools/list", json!({}));
    assert_eq!(
        list0["result"]["tools"].as_array().unwrap().len(),
        32,
        "expected 32 lean core default tools"
    );

    // Enable import alone -> 34 tools.
    let en = mcp.call_tool("tools_enable", json!({ "toolsets": ["import"] }));
    assert_eq!(en["ok"], true, "enable import failed: {en}");
    let list_imp = mcp.call("tools/list", json!({}));
    assert_eq!(list_imp["result"]["tools"].as_array().unwrap().len(), 34);

    // Enable all 19 toolsets -> 86 tools.
    let en_all = mcp.call_tool(
        "tools_enable",
        json!({
            "toolsets": [
                "replay", "scripts", "view", "ui", "audio", "procgen", "critic",
                "anim", "nav", "terrain", "vfx", "workspace",
                "profile", "shader", "prefab", "persistence", "export", "asset_gen", "import"
            ]
        }),
    );
    assert_eq!(en_all["ok"], true, "enable all failed: {en_all}");
    let list_all = mcp.call("tools/list", json!({}));
    assert_eq!(
        list_all["result"]["tools"].as_array().unwrap().len(),
        86,
        "expected 86 total tools across 19 toolsets"
    );

    let probe = mcp.call_tool("assets_import_probe", json!({}));
    assert!(
        probe["nativeMeshFormats"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "obj")
    );
    assert!(
        probe["nativeAudioFormats"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "ogg")
    );

    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-v18-{}", uuid::Uuid::new_v4().simple()));
    let proj_dir = tmp_root.join("game");
    let created = mcp.call_tool(
        "project_create",
        json!({
            "dir": proj_dir,
            "template": "3d-starter",
            "name": "ImportMcpGame"
        }),
    );
    assert_eq!(created["ok"], true, "project.create failed: {created}");

    let obj_path = tmp_root.join("shard.obj");
    let mtl_path = tmp_root.join("shard.mtl");
    std::fs::write(&mtl_path, "newmtl glow\nKd 0.2 0.8 1.0\nKe 0.4 2.0 4.0\n").unwrap();
    std::fs::write(
        &obj_path,
        "mtllib shard.mtl\nv -0.5 0 0\nv 0.5 0 0\nv 0 1 0\nusemtl glow\nf 1 2 3\n",
    )
    .unwrap();

    let imported = mcp.call_tool(
        "assets_import",
        json!({
            "sourcePath": obj_path.display().to_string(),
            "groundY": true,
            "registerAssetKey": "shard_mesh"
        }),
    );
    assert_eq!(imported["ok"], true, "assets.import failed: {imported}");
    assert_eq!(imported["backendUsed"], "native-obj");
    assert_eq!(imported["registeredKey"], "shard_mesh");
    assert_eq!(imported["details"]["hasEmissiveStrength"], true);
    assert!(proj_dir.join("assets/shard.glb").is_file());

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_e2e_v19_multiplayer_toolset() {
    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-v19", "version": "1.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    // Default lean tool count stays 32.
    let list_default = mcp.call("tools/list", json!({}));
    assert_eq!(
        list_default["result"]["tools"].as_array().unwrap().len(),
        32
    );

    // Enable multiplayer alone -> 35 tools.
    let en = mcp.call_tool("tools_enable", json!({ "toolsets": ["multiplayer"] }));
    assert_eq!(en["ok"], true, "enable multiplayer failed: {en}");
    let list_mp = mcp.call("tools/list", json!({}));
    assert_eq!(list_mp["result"]["tools"].as_array().unwrap().len(), 35);

    // Enable all 20 toolsets -> 89 tools.
    let en_all = mcp.call_tool(
        "tools_enable",
        json!({
            "toolsets": [
                "replay", "scripts", "view", "ui", "audio", "procgen", "critic",
                "anim", "nav", "terrain", "vfx", "workspace",
                "profile", "shader", "prefab", "persistence", "export", "asset_gen", "import",
                "multiplayer"
            ]
        }),
    );
    assert_eq!(en_all["ok"], true, "enable all failed: {en_all}");
    let list_all = mcp.call("tools/list", json!({}));
    assert_eq!(
        list_all["result"]["tools"].as_array().unwrap().len(),
        89,
        "expected 89 total tools across 20 toolsets"
    );

    let kd3d = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("key-door-3d");
    mcp.call_tool("project_open", json!({ "dir": kd3d }));

    let sim = mcp.call_tool(
        "net_simulate",
        json!({
            "players": 2,
            "ticks": 90,
            "latencyTicks": 3,
            "jitterTicks": 1,
            "packetLossPct": 10.0,
            "reorderPct": 10.0
        }),
    );
    assert_eq!(sim["ok"], true, "net.simulate failed: {sim}");
    assert_eq!(sim["allPeersMatchReference"], true);

    let lb = mcp.call_tool("net_loopback_verify", json!({ "ticks": 60, "seed": 7 }));
    assert_eq!(lb["ok"], true, "net.loopback_verify failed: {lb}");
    assert_eq!(lb["allPeersMatchReference"], true);

    let tmp_png = std::env::temp_dir().join(format!(
        "zulvox-mcp-v19-split-{}.png",
        uuid::Uuid::new_v4().simple()
    ));
    let prev = mcp.call_tool(
        "splitscreen_preview",
        json!({
            "savePath": tmp_png.display().to_string(),
            "layout": "2h",
            "width": 320,
            "height": 180
        }),
    );
    assert_eq!(prev["ok"], true, "splitscreen.preview failed: {prev}");
    let png = std::fs::read(&tmp_png).expect("splitscreen png written");
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let _ = std::fs::remove_file(&tmp_png);
    mcp.close();
}

#[test]
fn mcp_stdio_e2e_v20_web_mobile_signing() {
    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "e2e-v20", "version": "2.0.0" }
        }),
    );
    assert!(init.get("result").is_some(), "initialize failed: {init}");
    mcp.notify("notifications/initialized");

    // Default lean count remains 32.
    assert_eq!(
        mcp.call("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .len(),
        32
    );

    // Enable signing alone -> 35.
    let en_sign = mcp.call_tool("tools_enable", json!({ "toolsets": ["signing"] }));
    assert_eq!(en_sign["ok"], true, "enable signing failed: {en_sign}");
    assert_eq!(
        mcp.call("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .len(),
        35
    );

    // Enable all 21 toolsets -> 92 total.
    let en_all = mcp.call_tool(
        "tools_enable",
        json!({
            "toolsets": [
                "replay", "scripts", "view", "ui", "audio", "procgen", "critic",
                "anim", "nav", "terrain", "vfx", "workspace",
                "profile", "shader", "prefab", "persistence", "export", "asset_gen", "import",
                "multiplayer", "signing"
            ]
        }),
    );
    assert_eq!(en_all["ok"], true, "enable all failed: {en_all}");
    assert_eq!(
        mcp.call("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .len(),
        92,
        "expected 92 tools across 21 toolsets"
    );

    let tmp_root =
        std::env::temp_dir().join(format!("zulvox-mcp-v20-{}", uuid::Uuid::new_v4().simple()));
    let proj = tmp_root.join("proj");
    mcp.call_tool(
        "project_create",
        json!({ "dir": proj, "template": "3d-starter", "name": "V20 Export Test" }),
    );

    for target in ["macos", "android", "ios", "web"] {
        let out_dir = tmp_root.join(target);
        let built = mcp.call_tool(
            "export_build",
            json!({ "target": target, "outDir": out_dir }),
        );
        assert_eq!(built["ok"], true, "export.build({target}) failed: {built}");
        let verified = mcp.call_tool("export_verify", json!({ "path": out_dir }));
        assert_eq!(
            verified["ok"], true,
            "export.verify({target}) failed: {verified}"
        );
        let cs = mcp.call_tool("export_verify_checksums", json!({ "dir": out_dir }));
        assert_eq!(cs["ok"], true, "verify_checksums({target}) failed: {cs}");
        let plan = mcp.call_tool(
            "export_sign_plan",
            json!({
                "target": target,
                "artifactPath": built["primaryArtifact"],
                "dryRun": true
            }),
        );
        assert_eq!(plan["ok"], true, "sign_plan({target}) failed: {plan}");
        assert_eq!(plan["dryRun"], true);
    }

    let probe = mcp.call_tool("export_sign_probe", json!({}));
    assert!(probe["tools"].is_object(), "sign_probe failed: {probe}");

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn mcp_stdio_tool_names_match_provider_regex_and_accept_legacy_dotted_aliases() {
    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "regex-test", "version": "0.1" }
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    mcp.notify("notifications/initialized");

    let en_all = mcp.call_tool(
        "tools_enable",
        json!({
            "toolsets": [
                "replay", "scripts", "view", "ui", "audio", "procgen", "critic",
                "anim", "nav", "terrain", "vfx", "workspace",
                "profile", "shader", "prefab", "persistence", "export", "asset_gen", "import",
                "multiplayer", "signing"
            ]
        }),
    );
    assert_eq!(en_all["ok"], true, "enable all failed: {en_all}");

    let list = mcp.call("tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 92, "expected 92 tools");
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name string");
        assert!(
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "tool name '{name}' violates ^[a-zA-Z0-9_-]+$"
        );
    }

    // Legacy dotted alias must still dispatch to the canonical underscore tool.
    let res = mcp.call_tool("explain.search", json!({ "query": "mesh.shader" }));
    assert!(
        res.is_object(),
        "legacy dotted explain.search failed: {res}"
    );
    assert_ne!(
        res["ok"], false,
        "legacy dotted explain.search returned error: {res}"
    );

    mcp.close();
}

#[test]
fn mcp_tools_enable_schemas_list_changed_strict_args_and_selftest_relpath() {
    let tmp_root = std::env::temp_dir().join(format!(
        "zulvox-mcp-milestone-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let proj_dir = tmp_root.join("proj");

    let mut mcp = McpClient::spawn();
    let init = mcp.call(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "milestone-test", "version": "1.0.0" }
        }),
    );
    assert_eq!(
        init["result"]["capabilities"]["tools"]["listChanged"], true,
        "expected capabilities.tools.listChanged=true in {init}"
    );
    mcp.notify("notifications/initialized");

    // Enabling `ui` returns full tool schemas AND emits notifications/tools/list_changed.
    let (en_ui, notifs) =
        mcp.call_tool_raw_with_notifications("tools_enable", json!({ "toolsets": ["ui"] }));
    assert_eq!(en_ui["ok"], true, "tools_enable(ui) failed: {en_ui}");
    assert!(
        notifs
            .iter()
            .any(|n| n["method"] == "notifications/tools/list_changed"),
        "expected notifications/tools/list_changed, got: {notifs:?}"
    );
    let ui_tools = en_ui["tools"]
        .as_array()
        .expect("tools array in tools_enable");
    for expected in ["ui_read", "ui_write", "ui_check", "ui_compile_tsx"] {
        let found = ui_tools
            .iter()
            .find(|t| t["name"] == expected)
            .unwrap_or_else(|| panic!("missing {expected} in tools_enable response: {ui_tools:?}"));
        assert!(
            found["inputSchema"].is_object(),
            "missing inputSchema for {expected}: {found}"
        );
    }

    // Strict unknown-arg rejection listing valid keys.
    let (bad_ui, _) =
        mcp.call_tool_raw_with_notifications("ui_compile_tsx", json!({ "commit": true }));
    assert_eq!(
        bad_ui["error"]["code"], "invalid_args",
        "expected invalid_args: {bad_ui}"
    );
    let bad_ui_msg = bad_ui["error"]["message"].as_str().unwrap_or("");
    assert!(
        bad_ui_msg.contains("commit") && bad_ui_msg.contains("tsx"),
        "expected unknown arg and valid keys in message: {bad_ui_msg}"
    );

    let _ = mcp.call_tool("tools_enable", json!({ "toolsets": ["view", "export"] }));
    let (bad_view, _) =
        mcp.call_tool_raw_with_notifications("view_render", json!({ "out": "x.png" }));
    assert_eq!(
        bad_view["error"]["code"], "invalid_args",
        "expected invalid_args: {bad_view}"
    );
    let bad_view_msg = bad_view["error"]["message"].as_str().unwrap_or("");
    assert!(
        bad_view_msg.contains("out") && bad_view_msg.contains("savePath"),
        "expected unknown arg and valid keys in message: {bad_view_msg}"
    );

    // Tokenized explain_search surfaces UI actions & runtime events.
    let hits = mcp.call_tool(
        "explain_search",
        json!({ "query": "button action ui-click graphics overlay" }),
    );
    let hit_list = hits["hits"].as_array().expect("hits array");
    assert!(
        !hit_list.is_empty(),
        "expected non-empty explain_search hits"
    );
    let blob = serde_json::to_string(hit_list).unwrap();
    assert!(
        blob.contains("ui-open-graphics-settings") && blob.contains("ui-click"),
        "expected ui-open-graphics-settings and ui-click in explain_search hits: {blob}"
    );

    // export_targets includes featureParity on all targets.
    let exp = mcp.call_tool("export_targets", json!({}));
    let targets = exp["targets"].as_array().expect("targets array");
    let web_t = targets
        .iter()
        .find(|t| t["target"] == "web")
        .expect("web target");
    assert_eq!(web_t["featureParity"]["quickjsScripts"], false);
    assert_eq!(web_t["featureParity"]["sceneUiOverlay"], false);
    let win_t = targets
        .iter()
        .find(|t| t["target"] == "windows")
        .expect("windows target");
    assert_eq!(win_t["featureParity"]["quickjsScripts"], true);
    assert_eq!(win_t["featureParity"]["sceneUiOverlay"], true);

    // critic_selftest resolves relative path "selftest/smoke.json".
    mcp.call_tool(
        "project_create",
        json!({ "dir": proj_dir, "template": "3d-starter", "name": "RelSelfTest" }),
    );
    std::fs::create_dir_all(proj_dir.join("selftest")).unwrap();
    std::fs::write(
        proj_dir.join("selftest/smoke.json"),
        serde_json::to_string_pretty(&json!({
            "selfTest": 1,
            "description": "relative path smoke",
            "steps": [{ "frames": 2 }],
            "expect": { "maxScriptErrors": 0, "maxNonfinite": 0 }
        }))
        .unwrap(),
    )
    .unwrap();
    let st_res = mcp.call_tool(
        "critic_selftest",
        json!({ "scenario": "selftest/smoke.json" }),
    );
    assert_eq!(
        st_res["ok"], true,
        "critic_selftest relative path failed: {st_res}"
    );

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}
