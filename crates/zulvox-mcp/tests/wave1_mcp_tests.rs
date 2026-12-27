use std::collections::BTreeMap;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};
use zulvox_contract::{
    Component, EntityDoc, ProjectTemplate, ScriptComponent, generate_template, parse_manifest_json,
    parse_scene_json,
};
use zulvox_mcp::server::ZulvoxMcpServer;
use zulvox_script::{QuickJsScriptEngineFactory, ScriptConfig};
use zulvox_sim::{ReplayFile, World};
use zulvox_workspace::{Workspace, start_workspace_service};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_wave1_mcp_{prefix}_{}",
            uuid::Uuid::new_v4().simple()
        ));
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

fn parse_tool_json(resp: &Value) -> (bool, Value) {
    let is_err = resp
        .get("isError")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let text = resp["content"][0]["text"]
        .as_str()
        .expect("tool response content[0].text");
    let body: Value = serde_json::from_str(text).expect("valid JSON body in tool response");
    (is_err, body)
}

#[tokio::test]
async fn w1_two_writer_expected_revision_conflict_and_service_routing() {
    let tmp = TempDir::new("conflict");
    let proj_dir = tmp.path().join("proj");

    // 1. Direct locked Workspace conflict between two MCP server instances.
    let writer_a = ZulvoxMcpServer::new();
    let writer_b = ZulvoxMcpServer::new();

    let (err_create, create_body) = parse_tool_json(
        &writer_a
            .handle_call_tool(
                "project_create",
                json!({ "dir": proj_dir, "template": "2d-empty", "name": "ConflictTest" }),
            )
            .await,
    );
    assert!(!err_create, "project_create failed: {create_body}");
    let rev0 = create_body["revisionId"]
        .as_str()
        .expect("initial revisionId")
        .to_string();

    let (err_open_b, open_b_body) = parse_tool_json(
        &writer_b
            .handle_call_tool("project_open", json!({ "dir": proj_dir }))
            .await,
    );
    assert!(!err_open_b, "project_open failed: {open_b_body}");

    // Writer A commits script v1 at expectedRevision = rev0.
    let (err_wa, wa_body) = parse_tool_json(
        &writer_a
            .handle_call_tool(
                "script_write",
                json!({
                    "path": "scripts/shared.ts",
                    "content": "export const VERSION = 1;\n",
                    "expectedRevision": rev0,
                }),
            )
            .await,
    );
    assert!(!err_wa, "writer A script_write failed: {wa_body}");
    let rev1 = wa_body["revisionId"].as_str().expect("rev1").to_string();
    assert_ne!(rev1, rev0);

    // Writer B tries to write with stale rev0 -> must yield structured "conflict" error.
    let (err_wb, wb_body) = parse_tool_json(
        &writer_b
            .handle_call_tool(
                "script_write",
                json!({
                    "path": "scripts/shared.ts",
                    "content": "export const VERSION = 999;\n",
                    "expectedRevision": rev0,
                }),
            )
            .await,
    );
    assert!(err_wb, "stale writer B must fail: {wb_body}");
    assert_eq!(wb_body["error"]["code"], "conflict", "body={wb_body}");
    assert_eq!(wb_body["error"]["expectedRevision"], rev0);
    assert_eq!(wb_body["error"]["actualRevision"], rev1);

    // Verify project file and journal were not corrupted.
    assert_eq!(
        fs::read_to_string(proj_dir.join("scripts/shared.ts")).unwrap(),
        "export const VERSION = 1;\n"
    );
    let ws_check = Workspace::open(&proj_dir).expect("reopen workspace cleanly");
    assert_eq!(ws_check.head_revision(), Some(rev1.as_str()));

    // Also test stale scene_patch / entity_add conflict.
    let (err_patch, patch_body) = parse_tool_json(
        &writer_b
            .handle_call_tool(
                "entity_add",
                json!({
                    "entity": {
                        "id": "stale_ent",
                        "name": "Stale",
                        "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                        "components": {}
                    },
                    "expectedRevision": rev0,
                }),
            )
            .await,
    );
    assert!(err_patch, "stale entity_add must fail");
    assert_eq!(patch_body["error"]["code"], "conflict");
    assert!(
        ws_check
            .read_scene(None)
            .unwrap()
            .entity("stale_ent")
            .is_none()
    );

    // 2. Active Workspace Service routing (.zulvox/service.json):
    let service = start_workspace_service(proj_dir.clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start workspace service");

    let svc_writer = ZulvoxMcpServer::new();
    let (err_open_s, _) = parse_tool_json(
        &svc_writer
            .handle_call_tool("project_open", json!({ "dir": proj_dir }))
            .await,
    );
    assert!(!err_open_s);

    // Service-routed script_write succeeds at rev1 and updates service headRevision.
    let (err_sw_ok, sw_ok_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "script_write",
                json!({
                    "path": "scripts/shared.ts",
                    "content": "export const VERSION = 2;\n",
                    "expectedRevision": rev1,
                }),
            )
            .await,
    );
    assert!(!err_sw_ok, "service script_write failed: {sw_ok_body}");
    let rev2 = sw_ok_body["revisionId"].as_str().unwrap().to_string();
    assert_ne!(rev2, rev1);

    // Service-routed script_write with stale rev1 returns structured "conflict".
    let (err_sw_stale, sw_stale_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "script_write",
                json!({
                    "path": "scripts/shared.ts",
                    "content": "export const VERSION = 3;\n",
                    "expectedRevision": rev1,
                }),
            )
            .await,
    );
    assert!(err_sw_stale, "stale service script_write must fail");
    assert_eq!(sw_stale_body["error"]["code"], "conflict");
    assert_eq!(sw_stale_body["error"]["expectedRevision"], rev1);
    assert_eq!(sw_stale_body["error"]["actualRevision"], rev2);
    assert_eq!(
        fs::read_to_string(proj_dir.join("scripts/shared.ts")).unwrap(),
        "export const VERSION = 2;\n"
    );

    svc_writer.leave_service().await;
    service.shutdown();
    service.wait().await;
}

#[tokio::test]
async fn w1_s1_s2_load_world_from_revision_isolates_pinned_scripts_and_transitions() {
    let tmp = TempDir::new("rev_isolation");
    let proj_dir = tmp.path().join("proj");

    let mcp = ZulvoxMcpServer::new();
    let (err_c, _) = parse_tool_json(
        &mcp.handle_call_tool(
            "project_create",
            json!({ "dir": proj_dir, "template": "2d-empty", "name": "RevIsolation" }),
        )
        .await,
    );
    assert!(!err_c);

    // Commit script v1 and attach it to an entity in revision A.
    let (err_s1, _) = parse_tool_json(
        &mcp.handle_call_tool(
            "script_write",
            json!({
                "path": "scripts/counter.ts",
                "content": r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.version = 1;
  ctx.state.count = 0;
}
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.count = (ctx.state.count as number) + 1;
}
"#,
            }),
        )
        .await,
    );
    assert!(!err_s1);

    let (err_ent, ent_body) = parse_tool_json(
        &mcp.handle_call_tool(
            "entity_add",
            json!({
                "entity": {
                    "id": "counter",
                    "name": "Counter",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "script": { "module": "scripts/counter.ts", "props": {} }
                    }
                }
            }),
        )
        .await,
    );
    assert!(!err_ent, "entity_add failed: {ent_body}");
    let rev_a = ent_body["revisionId"].as_str().unwrap().to_string();

    // Capture a v2 replay on revision A.
    let replay_path = tmp.path().join("rev_a.zreplay.json");
    {
        let mut world_a_rec = mcp
            .load_world_from_revision(None, Some(&rev_a), 42, true)
            .await
            .expect("load rev_a");
        world_a_rec.enable_recording(true);
        world_a_rec.step_n(10);
        assert_eq!(world_a_rec.entities["counter"].script_state["version"], 1);
        assert_eq!(world_a_rec.entities["counter"].script_state["count"], 10);
        let replay = world_a_rec.export_replay("RevIsolation Main");
        fs::write(&replay_path, serde_json::to_string_pretty(&replay).unwrap()).unwrap();
    }

    // Edit script to v2 in revision B.
    let (err_s2, s2_body) = parse_tool_json(
        &mcp.handle_call_tool(
            "script_write",
            json!({
                "path": "scripts/counter.ts",
                "content": r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.version = 2;
  ctx.state.count = 0;
}
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.count = (ctx.state.count as number) + 100;
}
"#,
            }),
        )
        .await,
    );
    assert!(!err_s2, "script_write v2 failed: {s2_body}");
    let rev_b = s2_body["revisionId"].as_str().unwrap().to_string();
    assert_ne!(rev_a, rev_b);

    // Loading revision A via load_world_from_revision STILL runs script v1!
    let mut world_a = mcp
        .load_world_from_revision(None, Some(&rev_a), 42, true)
        .await
        .expect("reload rev_a");
    world_a.step_n(10);
    assert_eq!(world_a.entities["counter"].script_state["version"], 1);
    assert_eq!(world_a.entities["counter"].script_state["count"], 10);

    // Loading head revision B runs script v2.
    let mut world_b = mcp
        .load_world_from_revision(None, None, 42, true)
        .await
        .expect("load head rev_b");
    world_b.step_n(10);
    assert_eq!(world_b.entities["counter"].script_state["version"], 2);
    assert_eq!(world_b.entities["counter"].script_state["count"], 1000);

    // replay_verify on revision A passes with status == "valid" even after B modified live script!
    let (err_rv_a, rv_a) = parse_tool_json(
        &mcp.handle_call_tool(
            "replay_verify",
            json!({
                "replayPath": replay_path,
                "revisionId": rev_a,
            }),
        )
        .await,
    );
    assert!(!err_rv_a, "replay_verify rev_a error: {rv_a}");
    assert_eq!(rv_a["ok"], true, "rv_a={rv_a}");
    assert_eq!(rv_a["status"], "valid");

    // replay_verify on head (rev B) detects script divergence with structured diagnostics!
    let (err_rv_b, rv_b) = parse_tool_json(
        &mcp.handle_call_tool(
            "replay_verify",
            json!({
                "replayPath": replay_path,
            }),
        )
        .await,
    );
    assert!(!err_rv_b);
    assert_eq!(rv_b["ok"], false, "rv_b={rv_b}");
    assert_eq!(rv_b["status"], "diverged");
    assert_eq!(rv_b["divergedSubsystem"], "scripts");
    assert_eq!(rv_b["divergedEntity"], "counter");
    assert_eq!(rv_b["divergedField"], "scriptState");
    assert!(rv_b["diagnostic"].as_str().is_some_and(|d| !d.is_empty()));

    // Verify Invalid and PartiallyVerifiedLegacy statuses surface cleanly through MCP replay_verify.
    let mut invalid_replay: ReplayFile =
        serde_json::from_str(&fs::read_to_string(&replay_path).unwrap()).unwrap();
    invalid_replay.checkpoints.clear();
    let invalid_path = tmp.path().join("invalid.zreplay.json");
    fs::write(
        &invalid_path,
        serde_json::to_string_pretty(&invalid_replay).unwrap(),
    )
    .unwrap();
    let (_, rv_inv) = parse_tool_json(
        &mcp.handle_call_tool(
            "replay_verify",
            json!({ "replayPath": invalid_path, "revisionId": rev_a }),
        )
        .await,
    );
    assert_eq!(rv_inv["ok"], false);
    assert_eq!(rv_inv["status"], "invalid");
    assert!(rv_inv["diagnostic"].as_str().is_some());

    let mut legacy_replay = invalid_replay;
    legacy_replay.version = 1;
    legacy_replay.final_digest = None;
    legacy_replay.scene_path = None;
    legacy_replay.content_hash = None;
    let legacy_path = tmp.path().join("legacy.zreplay.json");
    fs::write(
        &legacy_path,
        serde_json::to_string_pretty(&legacy_replay).unwrap(),
    )
    .unwrap();
    let (_, rv_leg) = parse_tool_json(
        &mcp.handle_call_tool(
            "replay_verify",
            json!({ "replayPath": legacy_path, "revisionId": rev_a }),
        )
        .await,
    );
    assert_eq!(rv_leg["ok"], false);
    assert_eq!(rv_leg["status"], "partiallyVerifiedLegacy");
    assert!(rv_leg["diagnostic"].as_str().is_some());

    // Script-free title -> scripted scene transition via QuickJsScriptEngineFactory.
    let title_dir = tmp.path().join("title_proj");
    let mut ws_t = Workspace::create(&title_dir, "2d-empty", Some("TitleFlow")).unwrap();
    ws_t.write_script(
        "test",
        "scripts/gameplay.ts",
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.started = true;
}
"#,
        None,
    )
    .unwrap();
    let mut gameplay_scene = generate_template(ProjectTemplate::TwoDEmpty, "Gameplay").scene;
    gameplay_scene.entities.push(
        EntityDoc::new("boot", "Boot").with_component(Component::Script(ScriptComponent {
            module: "scripts/gameplay.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );
    let gameplay_json = gameplay_scene.to_canonical_json().unwrap();
    fs::write(title_dir.join("scenes/gameplay.scene.json"), &gameplay_json).unwrap();
    // Commit gameplay scene into a new revision so materialized root includes it.
    ws_t.write_script("test", "scripts/ping.ts", "export const ok = true;\n", None)
        .unwrap();

    let (err_ot, _) = parse_tool_json(
        &mcp.handle_call_tool("project_open", json!({ "dir": title_dir }))
            .await,
    );
    assert!(!err_ot);

    let mut title_world = mcp
        .load_world_from_revision(None, None, 1, true)
        .await
        .expect("load script-free title");
    assert!(!title_world.needs_scripts());
    assert!(title_world.queue_scene_transition("scenes/gameplay.scene.json", 0.0));
    title_world.step_tick();
    assert_eq!(title_world.scene.meta.name, "Gameplay Main");
    assert_eq!(title_world.entities["boot"].script_state["started"], true);
}

#[tokio::test]
async fn s2_verdant_spire_2d_mcp_world_matches_load_project_content_and_digests() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let verdant_src = repo_root.join("games").join("verdant-spire-2d");
    assert!(
        verdant_src.join("zulvox.project.json").is_file(),
        "missing games/verdant-spire-2d at {}",
        verdant_src.display()
    );

    // Reference world built directly via load_project_content + QuickJsScriptEngineFactory.
    let manifest_raw = fs::read_to_string(verdant_src.join("zulvox.project.json")).unwrap();
    let manifest = parse_manifest_json(&manifest_raw).unwrap();
    let scene_raw = fs::read_to_string(verdant_src.join(&manifest.startup_scene)).unwrap();
    let scene = parse_scene_json(&scene_raw).unwrap();

    let mut ref_world = World::from_scene(scene, Some(&manifest), 7);
    ref_world.set_active_scene_path(manifest.startup_scene.clone());
    ref_world.set_project_save_root(None, false);
    ref_world.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
        ScriptConfig::default(),
    )));
    let ref_report = ref_world
        .load_project_content(&verdant_src)
        .expect("reference load_project_content");
    if ref_world.needs_scripts() {
        ref_world
            .ensure_script_engine()
            .expect("reference ensure_script_engine");
    }

    let ref_d0 = ref_world.digest();
    ref_world.step_tick();
    let ref_d1 = ref_world.digest();
    ref_world.step_n(59);
    let ref_d60 = ref_world.digest();
    ref_world.step_n(540);
    let ref_d600 = ref_world.digest();

    // MCP world built via ZulvoxMcpServer.
    let mcp = ZulvoxMcpServer::new();
    let (err_open, open_body) = parse_tool_json(
        &mcp.handle_call_tool("project_open", json!({ "dir": verdant_src }))
            .await,
    );
    assert!(!err_open, "project_open verdant failed: {open_body}");

    let (mut mcp_world, mcp_report) = mcp
        .load_world_from_revision_with_report(None, None, 7, true, None)
        .await
        .expect("mcp load_world_from_revision_with_report");

    assert_eq!(mcp_report, ref_report);
    assert!(mcp_report.scenes_loaded >= 3);
    assert!(mcp_report.spritesheets_loaded > 0);
    assert!(!mcp_world.save_disk_enabled);

    assert_eq!(mcp_world.digest(), ref_d0, "tick 0 digest mismatch");
    mcp_world.step_tick();
    assert_eq!(mcp_world.digest(), ref_d1, "tick 1 digest mismatch");
    mcp_world.step_n(59);
    assert_eq!(mcp_world.digest(), ref_d60, "tick 60 digest mismatch");
    mcp_world.step_n(540);
    assert_eq!(mcp_world.digest(), ref_d600, "tick 600 digest mismatch");
}

#[tokio::test]
async fn x1_export_verify_surfaces_package_and_runtime_status_fields() {
    let tmp = TempDir::new("export_verify_fields");
    let proj_dir = tmp.path().join("proj");
    let android_out = tmp.path().join("out_android");

    let mcp = ZulvoxMcpServer::new();
    let (err_c, _) = parse_tool_json(
        &mcp.handle_call_tool(
            "project_create",
            json!({ "dir": proj_dir, "template": "3d-starter", "name": "ExportVerifyMcp" }),
        )
        .await,
    );
    assert!(!err_c);

    let (err_eb, eb_body) = parse_tool_json(
        &mcp.handle_call_tool(
            "export_build",
            json!({
                "target": "android",
                "outDir": android_out,
            }),
        )
        .await,
    );
    assert!(!err_eb, "export_build android failed: {eb_body}");
    assert_eq!(eb_body["featureParity"]["scaffoldOnly"], true);

    let (err_ev, ev_body) = parse_tool_json(
        &mcp.handle_call_tool("export_verify", json!({ "path": android_out }))
            .await,
    );
    assert!(!err_ev, "export_verify android failed: {ev_body}");
    assert_eq!(ev_body["packageOk"], true, "ev_body={ev_body}");
    assert_eq!(ev_body["runtimeStatus"], "unsupported");
    assert_eq!(ev_body["runtimeExecuted"], false);
    assert_eq!(ev_body["scaffoldOnly"], true);
}

#[tokio::test]
async fn w1_prefab_create_and_strings_set_expected_revision_conflict_direct_and_service() {
    let tmp = TempDir::new("prefab_strings_conflict");
    let proj_dir = tmp.path().join("proj");

    let writer = ZulvoxMcpServer::new();
    let (err_c, _) = parse_tool_json(
        &writer
            .handle_call_tool(
                "project_create",
                json!({ "dir": proj_dir, "template": "2d-empty", "name": "PrefabStringsConflict" }),
            )
            .await,
    );
    assert!(!err_c);

    // Seed an entity to snapshot into prefabs.
    let (err_add, add_body) = parse_tool_json(
        &writer
            .handle_call_tool(
                "entity_add",
                json!({
                    "entity": {
                        "id": "hero",
                        "name": "Hero",
                        "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                        "components": {}
                    }
                }),
            )
            .await,
    );
    assert!(!err_add, "entity_add failed: {add_body}");
    let rev1 = add_body["revisionId"].as_str().unwrap().to_string();

    // 1. Direct locked Workspace: strings_set succeeds at rev1 -> rev2, stale rev1 -> conflict.
    let (err_ss1, ss1_body) = parse_tool_json(
        &writer
            .handle_call_tool(
                "strings_set",
                json!({
                    "locale": "en",
                    "key": "title",
                    "value": "V1",
                    "expectedRevision": rev1,
                }),
            )
            .await,
    );
    assert!(!err_ss1, "strings_set failed: {ss1_body}");
    let rev2 = ss1_body["revisionId"].as_str().unwrap().to_string();
    assert_ne!(rev2, rev1);

    let (err_ss_stale, ss_stale_body) = parse_tool_json(
        &writer
            .handle_call_tool(
                "strings_set",
                json!({
                    "locale": "en",
                    "key": "title",
                    "value": "STALE",
                    "expectedRevision": rev1,
                }),
            )
            .await,
    );
    assert!(err_ss_stale, "stale direct strings_set must fail");
    assert_eq!(ss_stale_body["error"]["code"], "conflict");
    assert_eq!(ss_stale_body["error"]["expectedRevision"], rev1);
    assert_eq!(ss_stale_body["error"]["actualRevision"], rev2);
    let catalog_disk = Workspace::open(&proj_dir)
        .unwrap()
        .read_strings("en")
        .unwrap();
    assert_eq!(
        catalog_disk.entries.get("title").map(String::as_str),
        Some("V1")
    );

    // 2. Direct locked Workspace: prefab_create succeeds at rev2 -> rev3, stale rev2 -> conflict.
    let (err_pc1, pc1_body) = parse_tool_json(
        &writer
            .handle_call_tool(
                "prefab_create",
                json!({
                    "id": "hero_prefab",
                    "name": "HeroPrefab",
                    "path": "prefabs/hero.prefab.json",
                    "entityIds": ["hero"],
                    "expectedRevision": rev2,
                }),
            )
            .await,
    );
    assert!(!err_pc1, "prefab_create failed: {pc1_body}");
    let rev3 = pc1_body["revisionId"].as_str().unwrap().to_string();
    assert_ne!(rev3, rev2);
    assert!(proj_dir.join("prefabs/hero.prefab.json").exists());

    let (err_pc_stale, pc_stale_body) = parse_tool_json(
        &writer
            .handle_call_tool(
                "prefab_create",
                json!({
                    "id": "stale_prefab",
                    "name": "StalePrefab",
                    "path": "prefabs/stale.prefab.json",
                    "entityIds": ["hero"],
                    "expectedRevision": rev2,
                }),
            )
            .await,
    );
    assert!(err_pc_stale, "stale direct prefab_create must fail");
    assert_eq!(pc_stale_body["error"]["code"], "conflict");
    assert_eq!(pc_stale_body["error"]["expectedRevision"], rev2);
    assert_eq!(pc_stale_body["error"]["actualRevision"], rev3);
    assert!(!proj_dir.join("prefabs/stale.prefab.json").exists());

    // 3. Active Workspace Service routing (.zulvox/service.json):
    let service = start_workspace_service(proj_dir.clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start workspace service");

    let svc_writer = ZulvoxMcpServer::new();
    let (err_open, _) = parse_tool_json(
        &svc_writer
            .handle_call_tool("project_open", json!({ "dir": proj_dir }))
            .await,
    );
    assert!(!err_open);

    let (err_ss_svc, ss_svc_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "strings_set",
                json!({
                    "locale": "en",
                    "key": "title",
                    "value": "V2_SVC",
                    "expectedRevision": rev3,
                }),
            )
            .await,
    );
    assert!(!err_ss_svc, "service strings_set failed: {ss_svc_body}");
    let rev4 = ss_svc_body["revisionId"].as_str().unwrap().to_string();
    assert_ne!(rev4, rev3);

    let (err_ss_svc_stale, ss_svc_stale_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "strings_set",
                json!({
                    "locale": "en",
                    "key": "title",
                    "value": "STALE_SVC",
                    "expectedRevision": rev3,
                }),
            )
            .await,
    );
    assert!(err_ss_svc_stale, "stale service strings_set must fail");
    assert_eq!(ss_svc_stale_body["error"]["code"], "conflict");
    assert_eq!(ss_svc_stale_body["error"]["expectedRevision"], rev3);
    assert_eq!(ss_svc_stale_body["error"]["actualRevision"], rev4);
    let catalog_disk_svc = Workspace::open(&proj_dir)
        .unwrap()
        .read_strings("en")
        .unwrap();
    assert_eq!(
        catalog_disk_svc.entries.get("title").map(String::as_str),
        Some("V2_SVC")
    );

    let (err_pc_svc, pc_svc_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "prefab_create",
                json!({
                    "id": "hero_prefab_svc",
                    "name": "HeroPrefabSvc",
                    "path": "prefabs/hero_svc.prefab.json",
                    "entityIds": ["hero"],
                    "expectedRevision": rev4,
                }),
            )
            .await,
    );
    assert!(!err_pc_svc, "service prefab_create failed: {pc_svc_body}");
    let rev5 = pc_svc_body["revisionId"].as_str().unwrap().to_string();
    assert_ne!(rev5, rev4);

    let (err_pc_svc_stale, pc_svc_stale_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "prefab_create",
                json!({
                    "id": "stale_prefab_svc",
                    "name": "StalePrefabSvc",
                    "path": "prefabs/stale_svc.prefab.json",
                    "entityIds": ["hero"],
                    "expectedRevision": rev4,
                }),
            )
            .await,
    );
    assert!(err_pc_svc_stale, "stale service prefab_create must fail");
    assert_eq!(pc_svc_stale_body["error"]["code"], "conflict");
    assert_eq!(pc_svc_stale_body["error"]["expectedRevision"], rev4);
    assert_eq!(pc_svc_stale_body["error"]["actualRevision"], rev5);
    assert!(!proj_dir.join("prefabs/stale_svc.prefab.json").exists());

    // Also verify prefab_instantiate works cleanly and enforces expectedRevision through service routing.
    let (err_pi_svc, pi_svc_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "prefab_instantiate",
                json!({
                    "prefab": "prefabs/hero_svc.prefab.json",
                    "id": "clone_hero",
                    "position": [1.0, 2.0, 0.0],
                    "expectedRevision": rev5,
                }),
            )
            .await,
    );
    assert!(
        !err_pi_svc,
        "service prefab_instantiate failed: {pi_svc_body}"
    );
    let rev6 = pi_svc_body["revisionId"].as_str().unwrap().to_string();
    assert_ne!(rev6, rev5);

    let (err_pi_svc_stale, pi_svc_stale_body) = parse_tool_json(
        &svc_writer
            .handle_call_tool(
                "prefab_instantiate",
                json!({
                    "prefab": "prefabs/hero_svc.prefab.json",
                    "id": "stale_clone_hero",
                    "position": [0.0, 0.0, 0.0],
                    "expectedRevision": rev5,
                }),
            )
            .await,
    );
    assert!(
        err_pi_svc_stale,
        "stale service prefab_instantiate must fail"
    );
    assert_eq!(pi_svc_stale_body["error"]["code"], "conflict");
    assert_eq!(pi_svc_stale_body["error"]["expectedRevision"], rev5);
    assert_eq!(pi_svc_stale_body["error"]["actualRevision"], rev6);

    svc_writer.leave_service().await;
    service.shutdown();
    service.wait().await;
}
