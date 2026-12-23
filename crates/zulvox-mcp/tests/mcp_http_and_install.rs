use std::fs;
use std::net::IpAddr;
use std::path::PathBuf;
use std::process::Command;

use reqwest::header::{ACCEPT, CONTENT_TYPE};
use serde_json::{Value, json};
use zulvox_mcp::http::{HttpServerConfig, HttpServerError, start_http_server};
use zulvox_mcp::install::{
    EMBEDDED_ZULVOX_SKILL, InstallClient, InstallOptions, InstallTransport, run_install,
};
use zulvox_mcp::tools::ToolSeparator;

#[tokio::test]
async fn streamable_http_full_lifecycle() {
    let server = start_http_server(HttpServerConfig {
        bind_ip: IpAddr::from([127, 0, 0, 1]),
        port: 0,
        allow_non_loopback: false,
        print_ready_line: false,
        tool_separator: ToolSeparator::Underscore,
    })
    .await
    .expect("start http server");

    let client = reqwest::Client::new();

    // 1. GET /health
    let health_resp = client
        .get(format!("{}/health", server.http_url))
        .send()
        .await
        .expect("GET /health");
    assert_eq!(health_resp.status(), reqwest::StatusCode::OK);
    let health: Value = health_resp.json().await.expect("health json");
    assert_eq!(health["ok"], true);
    assert_eq!(health["server"], "zulvox-mcp");
    assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(health["transport"], "streamable-http");
    assert_eq!(health["protocolVersion"], "2025-03-26");
    assert_eq!(health["mcpEndpoint"], "/mcp");

    // 2. POST /mcp initialize (captures Mcp-Session-Id)
    let init_resp = client
        .post(&server.mcp_url)
        .header(ACCEPT, "application/json")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "http-e2e", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .expect("POST initialize");
    assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
    let session_id = init_resp
        .headers()
        .get("mcp-session-id")
        .expect("Mcp-Session-Id header")
        .to_str()
        .expect("session header utf8")
        .to_string();
    let init_json: Value = init_resp.json().await.expect("init json");
    assert_eq!(init_json["jsonrpc"], "2.0");
    assert_eq!(init_json["id"], 1);
    assert_eq!(init_json["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init_json["result"]["serverInfo"]["name"], "zulvox-mcp");
    assert_eq!(init_json["result"]["serverInfo"]["version"], "2.6.0");

    // 3. notifications/initialized -> 202 Accepted
    let notif_resp = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .expect("POST notification");
    assert_eq!(notif_resp.status(), reqwest::StatusCode::ACCEPTED);

    // 4. Missing session header rejected with 400
    let missing_sess = client
        .post(&server.mcp_url)
        .json(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }))
        .send()
        .await
        .expect("missing session");
    assert_eq!(missing_sess.status(), reqwest::StatusCode::BAD_REQUEST);

    // 5. tools/list -> 32 core tools
    let list_resp = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }))
        .send()
        .await
        .expect("tools/list");
    assert_eq!(list_resp.status(), reqwest::StatusCode::OK);
    let list_json: Value = list_resp.json().await.expect("tools/list json");
    assert_eq!(
        list_json["result"]["tools"].as_array().unwrap().len(),
        32,
        "expected 32 default core tools"
    );

    // 6. tools/call tools.enable ["asset_gen"]
    let enable_resp = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "tools_enable",
                "arguments": { "toolsets": ["asset_gen"] }
            }
        }))
        .send()
        .await
        .expect("tools_enable");
    assert_eq!(enable_resp.status(), reqwest::StatusCode::OK);
    let enable_json: Value = enable_resp.json().await.expect("enable json");
    assert_ne!(enable_json["result"]["isError"], true);

    // 7. tools/list -> 35 tools (32 core + 3 asset_gen)
    let list2_json: Value = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/list" }))
        .send()
        .await
        .expect("tools/list after enable")
        .json()
        .await
        .expect("tools/list2 json");
    assert_eq!(list2_json["result"]["tools"].as_array().unwrap().len(), 35);

    // 8. resources/list + resources/read zulvox://docs/for-ai
    let res_list: Value = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({ "jsonrpc": "2.0", "id": 6, "method": "resources/list" }))
        .send()
        .await
        .expect("resources/list")
        .json()
        .await
        .expect("resources/list json");
    assert!(
        res_list["result"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["uri"] == "zulvox://docs/for-ai")
    );
    let res_read: Value = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "resources/read",
            "params": { "uri": "zulvox://docs/for-ai" }
        }))
        .send()
        .await
        .expect("resources/read")
        .json()
        .await
        .expect("resources/read json");
    let doc_text = res_read["result"]["contents"][0]["text"].as_str().unwrap();
    assert!(doc_text.contains("v1.0.0") || doc_text.contains("Zulvox"));

    // 9. POST /mcp with Accept: text/event-stream returns valid SSE frame
    let sse_resp = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .header(ACCEPT, "text/event-stream")
        .json(&json!({ "jsonrpc": "2.0", "id": 8, "method": "ping" }))
        .send()
        .await
        .expect("SSE ping");
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
    let ct = sse_resp
        .headers()
        .get(CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(
        ct.contains("text/event-stream"),
        "unexpected content-type: {ct}"
    );
    let sse_body = sse_resp.text().await.expect("sse body");
    assert!(
        sse_body.starts_with("event: message\ndata: "),
        "bad sse: {sse_body}"
    );
    let data_line = sse_body
        .lines()
        .find_map(|l| l.strip_prefix("data: "))
        .expect("data line");
    let parsed_sse: Value = serde_json::from_str(data_line).expect("sse json");
    assert_eq!(parsed_sse["id"], 8);
    assert!(parsed_sse["result"].is_object());

    // 10. Unknown method returns JSON-RPC error -32601
    let bad_method: Value = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({ "jsonrpc": "2.0", "id": 9, "method": "nope/missing" }))
        .send()
        .await
        .expect("unknown method")
        .json()
        .await
        .expect("unknown method json");
    assert_eq!(bad_method["error"]["code"], -32601);

    // 11. GET /mcp without session rejected; with valid session returns SSE keep-alive
    let get_missing = client
        .get(&server.mcp_url)
        .header(ACCEPT, "text/event-stream")
        .send()
        .await
        .expect("GET /mcp missing session");
    assert_eq!(get_missing.status(), reqwest::StatusCode::BAD_REQUEST);

    let get_ok = client
        .get(&server.mcp_url)
        .header(ACCEPT, "text/event-stream")
        .header("Mcp-Session-Id", &session_id)
        .send()
        .await
        .expect("GET /mcp valid session");
    assert_eq!(get_ok.status(), reqwest::StatusCode::OK);
    let get_ct = get_ok
        .headers()
        .get(CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(get_ct.contains("text/event-stream"));
    let get_body = get_ok.text().await.expect("GET /mcp body");
    assert!(
        get_body.starts_with(':'),
        "expected SSE comment keep-alive: {get_body}"
    );

    // 12. DELETE /mcp -> 204 No Content; subsequent call returns 404
    let del_resp = client
        .delete(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .send()
        .await
        .expect("DELETE /mcp");
    assert_eq!(del_resp.status(), reqwest::StatusCode::NO_CONTENT);

    let after_del = client
        .post(&server.mcp_url)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({ "jsonrpc": "2.0", "id": 10, "method": "ping" }))
        .send()
        .await
        .expect("post after delete");
    assert_eq!(after_del.status(), reqwest::StatusCode::NOT_FOUND);

    // 13. Loopback Origin guard rejects non-loopback Origin
    let bad_origin = client
        .get(format!("{}/health", server.http_url))
        .header("Origin", "https://evil.example.com")
        .send()
        .await
        .expect("bad origin");
    assert_eq!(bad_origin.status(), reqwest::StatusCode::FORBIDDEN);

    server.shutdown();
    server.wait().await;
}

#[tokio::test]
async fn streamable_http_refuses_non_loopback_without_opt_in() {
    let err = start_http_server(HttpServerConfig {
        bind_ip: IpAddr::from([0, 0, 0, 0]),
        port: 0,
        allow_non_loopback: false,
        print_ready_line: false,
        tool_separator: ToolSeparator::Underscore,
    })
    .await
    .err()
    .expect("expected NonLoopbackBind error");
    assert!(
        matches!(err, HttpServerError::NonLoopbackBind(ip) if ip == IpAddr::from([0, 0, 0, 0])),
        "unexpected error: {err}"
    );
}

#[test]
fn installer_preserves_existing_servers_is_idempotent_and_supports_dry_run() {
    let tmp_root = std::env::temp_dir().join(format!(
        "zulvox-mcp-install-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let dry_dir = tmp_root.join("dry");
    let cfg_dir = tmp_root.join("cfg");
    fs::create_dir_all(&cfg_dir).expect("create cfg_dir");

    let cfg_path = cfg_dir.join("mcp_config.json");
    let initial = json!({
        "theme": "dark",
        "mcpServers": {
            "other": {
                "command": "other-mcp",
                "args": ["--flag"]
            }
        }
    });
    fs::write(&cfg_path, serde_json::to_string_pretty(&initial).unwrap()).expect("write initial");

    // 1. Dry-run writes zero files
    let dry_report = run_install(&InstallOptions {
        client: InstallClient::Antigravity,
        transport: InstallTransport::Stdio,
        http_url: None,
        bin_path: Some(PathBuf::from("C:/bin/zulvox-mcp.exe")),
        config_dir: Some(dry_dir.clone()),
        with_skill: false,
        no_skill: false,
        dry_run: true,
    })
    .expect("dry-run install");
    assert!(dry_report.dry_run);
    assert_eq!(dry_report.files.len(), 2);
    assert!(
        !dry_dir.exists(),
        "dry-run must not create directories or files"
    );

    // 2. Apply into cfg_dir preserving sibling server & top-level keys + writing SKILL.md
    let opts = InstallOptions {
        client: InstallClient::Antigravity,
        transport: InstallTransport::Stdio,
        http_url: None,
        bin_path: Some(PathBuf::from("C:/bin/zulvox-mcp.exe")),
        config_dir: Some(cfg_dir.clone()),
        with_skill: false,
        no_skill: false,
        dry_run: false,
    };
    let report1 = run_install(&opts).expect("first install");
    assert!(!report1.dry_run);
    let bytes1 = fs::read(&cfg_path).expect("read merged config");
    let merged: Value = serde_json::from_slice(&bytes1).expect("parse merged config");
    assert_eq!(merged["theme"], "dark");
    assert_eq!(merged["mcpServers"]["other"]["command"], "other-mcp");
    assert_eq!(
        merged["mcpServers"]["zulvox"]["command"],
        "C:/bin/zulvox-mcp.exe"
    );
    assert_eq!(merged["mcpServers"]["zulvox"]["args"], json!([]));

    let skill_path = cfg_dir.join("skills").join("zulvox").join("SKILL.md");
    let skill_text = fs::read_to_string(&skill_path).expect("read SKILL.md");
    assert_eq!(skill_text, EMBEDDED_ZULVOX_SKILL);

    // 3. Re-running is byte-identical and reports unchanged = true
    let report2 = run_install(&opts).expect("second install");
    let bytes2 = fs::read(&cfg_path).expect("read merged config again");
    assert_eq!(bytes1, bytes2, "re-running install must be byte-identical");
    assert!(report2.files.iter().all(|f| f.unchanged));

    // 4. Verify CLI `zulvox-mcp install --client all --transport http --dry-run --json`
    let mcp_bin = env!("CARGO_BIN_EXE_zulvox-mcp");
    let cli_out = Command::new(mcp_bin)
        .args([
            "install",
            "--client",
            "all",
            "--transport",
            "http",
            "--http-url",
            "http://127.0.0.1:9999/mcp",
            "--config-dir",
            dry_dir.to_str().unwrap(),
            "--dry-run",
            "--json",
        ])
        .output()
        .expect("run zulvox-mcp install CLI");
    assert!(
        cli_out.status.success(),
        "CLI failed: stderr={}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_json: Value = serde_json::from_slice(&cli_out.stdout).expect("CLI json output");
    assert_eq!(cli_json["ok"], true);
    assert_eq!(cli_json["dryRun"], true);
    assert_eq!(cli_json["entry"]["url"], "http://127.0.0.1:9999/mcp");
    assert_eq!(cli_json["files"].as_array().unwrap().len(), 5);
    assert!(!dry_dir.exists(), "CLI dry-run must not write files");

    let _ = fs::remove_dir_all(&tmp_root);
}
