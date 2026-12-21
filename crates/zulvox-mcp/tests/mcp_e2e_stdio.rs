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

    fn call(&mut self, method: &str, params: Value) -> Value {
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
    assert_eq!(list.len(), 28, "expected 28 lean core default tools");

    // 3D lifecycle
    mcp.call_tool(
        "project.create",
        json!({ "dir": p3d, "template": "3d-starter" }),
    );
    let added = mcp.call_tool(
        "entity.add",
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
    let check3 = mcp.call_tool("critic.check", json!({}));
    assert_eq!(check3["ok"], true);

    mcp.call_tool("play.start", json!({ "seed": 7 }));
    let step3 = mcp.call_tool(
        "play.step",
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
    let _player3 = mcp.call_tool("play.query", json!({ "path": "/entity/player" }));
    mcp.call_tool("play.stop", json!({}));

    // Revert the entity.add and confirm extra_prop is gone
    mcp.call_tool("revert", json!({ "revisionId": added_rev }));
    let scene_after = mcp.call_tool("scene.read", json!({}));
    assert!(
        !scene_after["entities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["id"] == "extra_prop")
    );

    // 2D lifecycle
    mcp.call_tool(
        "project.create",
        json!({ "dir": p2d, "template": "2d-starter" }),
    );
    let check2 = mcp.call_tool("critic.check", json!({}));
    assert_eq!(check2["ok"], true);
    mcp.call_tool("play.start", json!({ "seed": 7 }));
    let step2 = mcp.call_tool(
        "play.step",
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
    mcp.call_tool("play.stop", json!({}));

    // Progressive toolset enable test
    let en = mcp.call_tool("tools.enable", json!({ "toolsets": ["replay"] }));
    assert_eq!(en["ok"], true);
    let tools2 = mcp.call("tools/list", json!({}));
    assert_eq!(tools2["result"]["tools"].as_array().unwrap().len(), 29);

    mcp.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}
