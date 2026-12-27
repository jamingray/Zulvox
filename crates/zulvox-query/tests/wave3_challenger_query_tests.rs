use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::Mutex;
use zulvox_contract::{parse_manifest_json, parse_scene_json};
use zulvox_query::{
    InspectReport, InspectRequest, QueryServerConfig, RenderBackend, RenderFrameRequest,
    RenderedFrame, start_query_server,
};
use zulvox_sim::{ExtractedFrameData, World};

fn load_test_world() -> World {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("goal-walk-3d");
    let manifest_raw = fs::read_to_string(root.join("zulvox.project.json")).expect("manifest");
    let manifest = parse_manifest_json(&manifest_raw).expect("parse manifest");
    let scene_raw = fs::read_to_string(root.join("scenes").join("main.scene.json")).expect("scene");
    let scene = parse_scene_json(&scene_raw).expect("parse scene");
    let mut world = World::from_scene(scene, Some(&manifest), 1);
    world.load_project_content(&root).expect("load content");
    world
}

struct DelayingExtractedRenderer;

impl RenderBackend for DelayingExtractedRenderer {
    fn supports_extracted_rendering(&self) -> bool {
        true
    }

    fn render_png(
        &self,
        _world: &World,
        _req: &RenderFrameRequest,
    ) -> Result<RenderedFrame, String> {
        Err("unexpected non-extracted render_png".into())
    }

    fn render_png_extracted(
        &self,
        extracted: Arc<ExtractedFrameData>,
        _req: &RenderFrameRequest,
    ) -> Result<RenderedFrame, String> {
        std::thread::sleep(Duration::from_millis(12));
        Ok(RenderedFrame {
            png_bytes: vec![137, 80, 78, 71, 13, 10, 26, 10],
            width: 96,
            height: 64,
            tick: extracted.captured_tick,
            stamp: extracted.stamp.clone(),
            adapter: "challenger".to_string(),
            backend: "mock".to_string(),
            frame_id: extracted.frame_id,
            state_revision: extracted.state_revision,
            content_revision: extracted.content_revision.clone(),
            frame_sample: None,
        })
    }

    fn inspect(&self, _world: &World, _req: &InspectRequest) -> Result<InspectReport, String> {
        Err("unexpected non-extracted inspect".into())
    }

    fn inspect_extracted(
        &self,
        extracted: Arc<ExtractedFrameData>,
        _req: &InspectRequest,
    ) -> Result<InspectReport, String> {
        std::thread::sleep(Duration::from_millis(10));
        Ok(InspectReport {
            width: 96,
            height: 64,
            tick: extracted.captured_tick,
            frame_id: extracted.frame_id,
            state_revision: extracted.state_revision,
            content_revision: extracted.content_revision.clone(),
            camera_eye: [0.0, 2.0, 5.0],
            camera_target: [0.0, 0.0, 0.0],
            projection: "perspective".to_string(),
            sky_fraction: 0.4,
            visible_count: 1,
            top_visible: vec![],
            focus: vec![],
            tone: zulvox_query::ToneStats {
                mean_luma: 0.5,
                dark_fraction: 0.1,
                bright_fraction: 0.1,
                is_flat_black: false,
                is_flat_color: false,
            },
            pixel_pick: None,
            warnings: vec![],
        })
    }

    fn adapter_info(&self) -> (String, String) {
        ("challenger".into(), "mock".into())
    }
}

#[tokio::test]
async fn r1_challenger_concurrent_step_render_inspect_headers_match_payload() {
    let world_arc = Arc::new(Mutex::new(load_test_world()));
    let mut cfg = QueryServerConfig::test_worker("r1_challenger".to_string(), 0);
    cfg.print_ready_line = false;
    cfg.renderer = Some(Arc::new(DelayingExtractedRenderer));

    let srv = start_query_server(world_arc, cfg)
        .await
        .expect("start server");
    let hs = srv.handshake.clone();
    let client = reqwest::Client::new();

    let s_task = {
        let client = client.clone();
        let hs = hs.clone();
        tokio::spawn(async move {
            for _ in 0..20 {
                let resp = client
                    .post(format!("{}/step", hs.http_url))
                    .header("x-zulvox-session", &hs.session_id)
                    .header("x-zulvox-nonce", &hs.nonce)
                    .json(&serde_json::json!({ "ticks": 3 }))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(resp.status(), reqwest::StatusCode::OK);
                let h_tick: u64 = resp.headers()["x-zulvox-tick"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let h_frame: u64 = resp.headers()["x-zulvox-frame"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let h_rev: u64 = resp.headers()["x-zulvox-state-revision"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let body: Value = resp.json().await.unwrap();
                assert_eq!(h_tick, body["frame"].as_u64().unwrap());
                assert_eq!(h_frame, h_tick);
                assert_eq!(h_rev, body["stateRevision"].as_u64().unwrap());
            }
        })
    };

    let r_task = {
        let client = client.clone();
        let hs = hs.clone();
        tokio::spawn(async move {
            for _ in 0..15 {
                let resp = client
                    .post(format!("{}/render", hs.http_url))
                    .header("x-zulvox-session", &hs.session_id)
                    .header("x-zulvox-nonce", &hs.nonce)
                    .json(&serde_json::json!({ "width": 96, "height": 64 }))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(resp.status(), reqwest::StatusCode::OK);
                let h_tick: u64 = resp.headers()["x-zulvox-tick"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let h_rev: u64 = resp.headers()["x-zulvox-state-revision"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let h_fid: u64 = resp.headers()["x-zulvox-frame-id"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let body: Value = resp.json().await.unwrap();
                assert_eq!(h_tick, body["tick"].as_u64().unwrap());
                assert_eq!(h_rev, body["stateRevision"].as_u64().unwrap());
                assert_eq!(h_fid, body["frameId"].as_u64().unwrap());
            }
        })
    };

    let i_task = {
        let client = client.clone();
        let hs = hs.clone();
        tokio::spawn(async move {
            for _ in 0..15 {
                let resp = client
                    .post(format!("{}/inspect", hs.http_url))
                    .header("x-zulvox-session", &hs.session_id)
                    .header("x-zulvox-nonce", &hs.nonce)
                    .json(&serde_json::json!({ "width": 96, "height": 64 }))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(resp.status(), reqwest::StatusCode::OK);
                let h_tick: u64 = resp.headers()["x-zulvox-tick"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let h_rev: u64 = resp.headers()["x-zulvox-state-revision"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let h_fid: u64 = resp.headers()["x-zulvox-frame-id"]
                    .to_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let body: Value = resp.json().await.unwrap();
                assert_eq!(h_tick, body["tick"].as_u64().unwrap());
                assert_eq!(h_rev, body["stateRevision"].as_u64().unwrap());
                assert_eq!(h_fid, body["frameId"].as_u64().unwrap());
            }
        })
    };

    let (r1, r2, r3) = tokio::join!(s_task, r_task, i_task);
    r1.unwrap();
    r2.unwrap();
    r3.unwrap();

    srv.trigger_shutdown();
    srv.wait().await;
}
