use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;
use tokio::sync::Mutex;
use zulvox_contract::{parse_manifest_json, parse_scene_json};
use zulvox_query::{
    InspectReport, InspectRequest, QueryServerConfig, RenderBackend, RenderFrameRequest,
    RenderedFrame, start_query_server,
};
use zulvox_sim::{ExtractedFrameData, World};

fn load_goal_walk_3d_world() -> (PathBuf, World) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("goal-walk-3d");
    let manifest_raw =
        fs::read_to_string(root.join("zulvox.project.json")).expect("read goal-walk-3d manifest");
    let manifest = parse_manifest_json(&manifest_raw).expect("parse goal-walk-3d manifest");
    let scene_raw = fs::read_to_string(root.join("scenes").join("main.scene.json"))
        .expect("read goal-walk-3d scene");
    let scene = parse_scene_json(&scene_raw).expect("parse goal-walk-3d scene");
    let mut world = World::from_scene(scene, Some(&manifest), 1);
    world.load_project_content(&root).expect("load content");
    (root, world)
}

struct LockCheckingSlowRenderer {
    world: Arc<Mutex<World>>,
    lock_was_free_during_render: Arc<AtomicBool>,
    lock_was_free_during_inspect: Arc<AtomicBool>,
}

impl RenderBackend for LockCheckingSlowRenderer {
    fn supports_extracted_rendering(&self) -> bool {
        true
    }

    fn render_png(
        &self,
        _world: &World,
        _req: &RenderFrameRequest,
    ) -> Result<RenderedFrame, String> {
        Err("expected render_png_extracted to be used".to_string())
    }

    fn render_png_extracted(
        &self,
        extracted: Arc<ExtractedFrameData>,
        _req: &RenderFrameRequest,
    ) -> Result<RenderedFrame, String> {
        // Prove state.world lock is NOT held during GPU render / PNG encode!
        if self.world.try_lock().is_ok() {
            self.lock_was_free_during_render
                .store(true, Ordering::Release);
        }
        std::thread::sleep(Duration::from_millis(35));
        Ok(RenderedFrame {
            png_bytes: vec![137, 80, 78, 71, 13, 10, 26, 10],
            width: 64,
            height: 64,
            tick: extracted.captured_tick,
            stamp: extracted.stamp.clone(),
            adapter: "mock".to_string(),
            backend: "mock".to_string(),
            frame_id: extracted.frame_id,
            state_revision: extracted.state_revision,
            content_revision: extracted.content_revision.clone(),
            frame_sample: None,
        })
    }

    fn inspect(&self, _world: &World, _req: &InspectRequest) -> Result<InspectReport, String> {
        Err("expected inspect_extracted to be used".to_string())
    }

    fn inspect_extracted(
        &self,
        extracted: Arc<ExtractedFrameData>,
        _req: &InspectRequest,
    ) -> Result<InspectReport, String> {
        if self.world.try_lock().is_ok() {
            self.lock_was_free_during_inspect
                .store(true, Ordering::Release);
        }
        std::thread::sleep(Duration::from_millis(25));
        Ok(InspectReport {
            width: 64,
            height: 64,
            tick: extracted.captured_tick,
            frame_id: extracted.frame_id,
            state_revision: extracted.state_revision,
            content_revision: extracted.content_revision.clone(),
            camera_eye: [0.0, 2.0, 5.0],
            camera_target: [0.0, 0.0, 0.0],
            projection: "perspective".to_string(),
            sky_fraction: 0.5,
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
        ("mock".to_string(), "mock".to_string())
    }
}

#[tokio::test]
async fn world_lock_is_released_before_render_and_headers_match_extracted_tick_under_step_storm() {
    let (_root, world) = load_goal_walk_3d_world();
    let world_arc = Arc::new(Mutex::new(world));
    let free_render = Arc::new(AtomicBool::new(false));
    let free_inspect = Arc::new(AtomicBool::new(false));

    let mut cfg = QueryServerConfig::test_worker("r1_lock_check".to_string(), 0);
    cfg.print_ready_line = false;
    cfg.renderer = Some(Arc::new(LockCheckingSlowRenderer {
        world: Arc::clone(&world_arc),
        lock_was_free_during_render: Arc::clone(&free_render),
        lock_was_free_during_inspect: Arc::clone(&free_inspect),
    }));

    let srv = start_query_server(Arc::clone(&world_arc), cfg)
        .await
        .expect("start query server");
    let hs = srv.handshake.clone();
    let client = reqwest::Client::new();

    // Launch /render while concurrently stepping /step so world advances mid-render.
    let render_fut = client
        .post(format!("{}/render", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&serde_json::json!({ "width": 64, "height": 64 }))
        .send();

    let step_fut = async {
        tokio::time::sleep(Duration::from_millis(8)).await;
        client
            .post(format!("{}/step", hs.http_url))
            .header("x-zulvox-session", &hs.session_id)
            .header("x-zulvox-nonce", &hs.nonce)
            .json(&serde_json::json!({ "ticks": 7 }))
            .send()
            .await
            .expect("step request")
    };

    let (render_resp, step_resp) = tokio::join!(render_fut, step_fut);
    let render_resp = render_resp.expect("render response");
    assert_eq!(render_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(step_resp.status(), reqwest::StatusCode::OK);

    let r_hdr_tick = render_resp
        .headers()
        .get("x-zulvox-tick")
        .unwrap()
        .to_str()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let r_hdr_frame = render_resp
        .headers()
        .get("x-zulvox-frame")
        .unwrap()
        .to_str()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let r_hdr_rev = render_resp
        .headers()
        .get("x-zulvox-state-revision")
        .unwrap()
        .to_str()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let r_hdr_content = render_resp
        .headers()
        .get("x-zulvox-content-revision")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let r_hdr_fid = render_resp
        .headers()
        .get("x-zulvox-frame-id")
        .unwrap()
        .to_str()
        .unwrap()
        .parse::<u64>()
        .unwrap();

    let render_body: Value = render_resp.json().await.unwrap();
    assert_eq!(r_hdr_tick, render_body["tick"].as_u64().unwrap());
    assert_eq!(r_hdr_frame, r_hdr_tick);
    assert_eq!(r_hdr_rev, render_body["stateRevision"].as_u64().unwrap());
    assert_eq!(
        r_hdr_content,
        render_body["contentRevision"].as_str().unwrap()
    );
    assert_eq!(r_hdr_fid, render_body["frameId"].as_u64().unwrap());
    assert!(
        free_render.load(Ordering::Acquire),
        "world lock must be released before render_png_extracted executes"
    );

    // Also verify /inspect lock release & header consistency under concurrent /step.
    let inspect_fut = client
        .post(format!("{}/inspect", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&serde_json::json!({ "width": 64, "height": 64 }))
        .send();
    let step_fut2 = async {
        tokio::time::sleep(Duration::from_millis(6)).await;
        client
            .post(format!("{}/step", hs.http_url))
            .header("x-zulvox-session", &hs.session_id)
            .header("x-zulvox-nonce", &hs.nonce)
            .json(&serde_json::json!({ "ticks": 5 }))
            .send()
            .await
            .expect("step request 2")
    };
    let (insp_resp, _step2) = tokio::join!(inspect_fut, step_fut2);
    let insp_resp = insp_resp.expect("inspect response");
    let i_hdr_tick = insp_resp
        .headers()
        .get("x-zulvox-tick")
        .unwrap()
        .to_str()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let i_hdr_rev = insp_resp
        .headers()
        .get("x-zulvox-state-revision")
        .unwrap()
        .to_str()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let insp_body: Value = insp_resp.json().await.unwrap();
    assert_eq!(i_hdr_tick, insp_body["tick"].as_u64().unwrap());
    assert_eq!(i_hdr_rev, insp_body["stateRevision"].as_u64().unwrap());
    assert!(
        free_inspect.load(Ordering::Acquire),
        "world lock must be released before inspect_extracted executes"
    );

    srv.trigger_shutdown();
    srv.wait().await;
}

#[tokio::test]
async fn concurrent_step_render_inspect_storm_agrees_on_tick_and_revision() {
    let (_root, world) = load_goal_walk_3d_world();
    let world_arc = Arc::new(Mutex::new(world));
    let free_render = Arc::new(AtomicBool::new(false));
    let free_inspect = Arc::new(AtomicBool::new(false));

    let mut cfg = QueryServerConfig::test_worker("r1_storm".to_string(), 0);
    cfg.print_ready_line = false;
    cfg.renderer = Some(Arc::new(LockCheckingSlowRenderer {
        world: Arc::clone(&world_arc),
        lock_was_free_during_render: Arc::clone(&free_render),
        lock_was_free_during_inspect: Arc::clone(&free_inspect),
    }));

    let srv = start_query_server(world_arc, cfg)
        .await
        .expect("start query server");
    let hs = srv.handshake.clone();
    let client = reqwest::Client::new();

    let t0 = Instant::now();
    let step_task = {
        let client = client.clone();
        let hs = hs.clone();
        tokio::spawn(async move {
            for _ in 0..12 {
                let resp = client
                    .post(format!("{}/step", hs.http_url))
                    .header("x-zulvox-session", &hs.session_id)
                    .header("x-zulvox-nonce", &hs.nonce)
                    .json(&serde_json::json!({ "ticks": 2 }))
                    .send()
                    .await
                    .expect("step");
                assert_eq!(resp.status(), reqwest::StatusCode::OK);
                let hdr_tick = resp
                    .headers()
                    .get("x-zulvox-tick")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap();
                let hdr_rev = resp
                    .headers()
                    .get("x-zulvox-state-revision")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap();
                let body: Value = resp.json().await.unwrap();
                assert_eq!(hdr_tick, body["frame"].as_u64().unwrap());
                assert_eq!(hdr_rev, body["stateRevision"].as_u64().unwrap());
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
    };

    let render_task = {
        let client = client.clone();
        let hs = hs.clone();
        tokio::spawn(async move {
            for _ in 0..8 {
                let resp = client
                    .post(format!("{}/render", hs.http_url))
                    .header("x-zulvox-session", &hs.session_id)
                    .header("x-zulvox-nonce", &hs.nonce)
                    .json(&serde_json::json!({ "width": 160, "height": 90 }))
                    .send()
                    .await
                    .expect("render");
                assert_eq!(resp.status(), reqwest::StatusCode::OK);
                let hdr_tick = resp
                    .headers()
                    .get("x-zulvox-tick")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap();
                let hdr_rev = resp
                    .headers()
                    .get("x-zulvox-state-revision")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap();
                let body: Value = resp.json().await.unwrap();
                assert_eq!(hdr_tick, body["tick"].as_u64().unwrap());
                assert_eq!(hdr_rev, body["stateRevision"].as_u64().unwrap());
            }
        })
    };

    let inspect_task = {
        let client = client.clone();
        let hs = hs.clone();
        tokio::spawn(async move {
            for _ in 0..6 {
                let resp = client
                    .post(format!("{}/inspect", hs.http_url))
                    .header("x-zulvox-session", &hs.session_id)
                    .header("x-zulvox-nonce", &hs.nonce)
                    .json(&serde_json::json!({ "width": 160, "height": 90 }))
                    .send()
                    .await
                    .expect("inspect");
                assert_eq!(resp.status(), reqwest::StatusCode::OK);
                let hdr_tick = resp
                    .headers()
                    .get("x-zulvox-tick")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap();
                let hdr_rev = resp
                    .headers()
                    .get("x-zulvox-state-revision")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap();
                let body: Value = resp.json().await.unwrap();
                assert_eq!(hdr_tick, body["tick"].as_u64().unwrap());
                assert_eq!(hdr_rev, body["stateRevision"].as_u64().unwrap());
                assert!(body["visibleCount"].as_u64().unwrap() > 0);
            }
        })
    };

    let (r1, r2, r3) = tokio::join!(step_task, render_task, inspect_task);
    r1.unwrap();
    r2.unwrap();
    r3.unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(15),
        "storm took unexpectedly long: {:?}",
        t0.elapsed()
    );

    srv.trigger_shutdown();
    srv.wait().await;
}
