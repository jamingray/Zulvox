use std::net::IpAddr;
use std::sync::Arc;

use serde_json::json;
use tokio::sync::Mutex;
use zulvox_contract::{ProjectTemplate, generate_template};
use zulvox_query::{QueryError, QueryServerConfig, start_query_server};
use zulvox_sim::World;

#[tokio::test]
async fn rejects_non_loopback_bind() {
    let scene = generate_template(ProjectTemplate::ThreeDStarter, "Sec").scene;
    let world = Arc::new(Mutex::new(World::from_scene(scene, None, 1)));
    let mut cfg = QueryServerConfig::test_worker("ses_test".to_string(), 0);
    cfg.bind_ip = IpAddr::from([0, 0, 0, 0]);
    cfg.print_ready_line = false;
    assert!(matches!(
        start_query_server(world, cfg).await,
        Err(QueryError::NonLoopbackBind(_))
    ));
}

#[tokio::test]
async fn enforces_nonce_stamps_step_raycast_and_snapshot() {
    let scene = generate_template(ProjectTemplate::ThreeDStarter, "ApiTest").scene;
    let world = Arc::new(Mutex::new(World::from_scene(scene, None, 42)));
    let mut cfg = QueryServerConfig::test_worker("ses_api".to_string(), 0);
    cfg.print_ready_line = false;
    let server = start_query_server(world, cfg).await.expect("start server");
    let hs = server.handshake.clone();
    let client = reqwest::Client::new();

    // Missing nonce on POST /step -> 428
    let r428 = client
        .post(format!("{}/step", hs.http_url))
        .json(&json!({ "ticks": 1 }))
        .send()
        .await
        .unwrap();
    assert_eq!(r428.status().as_u16(), 428);

    // Wrong nonce -> 409
    let r409 = client
        .get(format!("{}/state", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", "wrong-nonce")
        .send()
        .await
        .unwrap();
    assert_eq!(r409.status().as_u16(), 409);

    // Valid POST /step returns stamp headers & advances ticks
    let r_step = client
        .post(format!("{}/step", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({
            "ticks": 90,
            "inputs": [{ "action": "move", "axis": [0.0, 1.0], "frames": 90 }],
            "returnEntities": true
        }))
        .send()
        .await
        .unwrap();
    assert!(r_step.status().is_success());
    assert_eq!(r_step.headers().get("x-zulvox-api").unwrap(), "1.0.0");
    assert_eq!(r_step.headers().get("x-zulvox-frame").unwrap(), "90");
    assert!(r_step.headers().get("x-zulvox-stamp").is_some());
    let body: serde_json::Value = r_step.json().await.unwrap();
    assert_eq!(body["frame"], 90);

    // Raycast
    let r_ray = client
        .post(format!("{}/raycast", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "from": [0.0, 5.0, 0.0], "dir": [0.0, -1.0, 0.0], "max": 20.0 }))
        .send()
        .await
        .unwrap();
    assert!(r_ray.status().is_success());
    let ray_val: serde_json::Value = r_ray.json().await.unwrap();
    assert_eq!(ray_val["entityId"], "floor");

    server.trigger_shutdown();
    server.wait().await;
}

#[tokio::test]
async fn ui_layout_click_and_audio_routes() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "UiAudioApi").scene;
    let client = reqwest::Client::new();

    // Without UI document -> layout is null, findings empty.
    let world_no_ui = Arc::new(Mutex::new(World::from_scene(scene.clone(), None, 1)));
    let mut cfg0 = QueryServerConfig::test_worker("ses_no_ui".to_string(), 0);
    cfg0.print_ready_line = false;
    let srv0 = start_query_server(world_no_ui, cfg0)
        .await
        .expect("start no-ui server");
    let r_empty: serde_json::Value = client
        .get(format!(
            "{}/ui/layout?width=1280&height=720",
            srv0.handshake.http_url
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(r_empty["layout"].is_null());
    assert_eq!(r_empty["findings"].as_array().unwrap().len(), 0);
    srv0.trigger_shutdown();
    srv0.wait().await;

    // Attach a HUD with text bindings and a clickable button.
    scene.meta.strings.insert(
        "hud_goals".to_string(),
        "Goals: {goalsReached}/{goalsTotal}".to_string(),
    );
    scene.ui = Some(
        serde_json::from_value(json!({
            "schemaVersion": 1,
            "id": "main_hud",
            "name": "Main HUD",
            "root": {
                "id": "root",
                "kind": "container",
                "style": { "direction": "column", "padding": [16.0, 16.0, 16.0, 16.0], "gap": 8.0 },
                "children": [
                    {
                        "id": "hud_panel",
                        "kind": "panel",
                        "style": {
                            "direction": "column",
                            "width": 260.0,
                            "padding": [12.0, 12.0, 12.0, 12.0],
                            "gap": 8.0,
                            "background": "#0f172acc",
                            "borderColor": "#38bdf8",
                            "borderWidth": 2.0,
                            "borderRadius": 8.0
                        },
                        "children": [
                            {
                                "id": "goals_text",
                                "kind": "text",
                                "textKey": "hud_goals",
                                "style": { "fontSize": 16.0, "color": "#f8fafc" }
                            },
                            {
                                "id": "pause_btn",
                                "kind": "button",
                                "text": "Pause",
                                "action": "ui-toggle-pause",
                                "style": {
                                    "width": 120.0,
                                    "height": 36.0,
                                    "background": "#2563eb",
                                    "color": "#ffffff",
                                    "fontSize": 16.0
                                }
                            }
                        ]
                    }
                ]
            }
        }))
        .expect("parse UiDocument"),
    );

    let mut world = World::from_scene(scene, None, 7);
    world.play_sound("pickup", Some([1.0, 0.0, -2.0]), 0.8, true, false);
    let world = Arc::new(Mutex::new(world));
    let mut cfg = QueryServerConfig::test_worker("ses_ui_audio".to_string(), 0);
    cfg.print_ready_line = false;
    let server = start_query_server(world, cfg).await.expect("start server");
    let hs = server.handshake.clone();

    // GET /ui/layout resolves binding and returns zero findings for a clean HUD.
    let layout_resp: serde_json::Value = client
        .get(format!("{}/ui/layout?width=1280&height=720", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let nodes = layout_resp["layout"]["nodes"].as_array().unwrap();
    let goals_node = nodes.iter().find(|n| n["id"] == "goals_text").unwrap();
    assert_eq!(goals_node["text"], "Goals: 0/1");
    let btn_node = nodes.iter().find(|n| n["id"] == "pause_btn").unwrap();
    let bx = btn_node["x"].as_f64().unwrap() + btn_node["width"].as_f64().unwrap() * 0.5;
    let by = btn_node["y"].as_f64().unwrap() + btn_node["height"].as_f64().unwrap() * 0.5;
    assert_eq!(layout_resp["findings"].as_array().unwrap().len(), 0);

    // POST /ui/click by coordinates hits pause_btn and emits ui-click + ui-toggle-pause.
    let click_xy: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "x": bx, "y": by, "width": 1280.0, "height": 720.0 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_xy["ok"], true);
    assert_eq!(click_xy["clicked"], true);
    assert_eq!(click_xy["nodeId"], "pause_btn");
    assert_eq!(click_xy["action"], "ui-toggle-pause");

    // POST /ui/click by explicit id also works.
    let click_id: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "id": "pause_btn" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_id["clicked"], true);
    assert_eq!(click_id["nodeId"], "pause_btn");

    // POST /ui/click missing empty space returns clicked=false.
    let click_miss: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "x": 1200.0, "y": 680.0 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_miss["ok"], true);
    assert_eq!(click_miss["clicked"], false);

    // GET /events confirms both ui-click and action events were emitted.
    let events_resp: serde_json::Value = client
        .get(format!("{}/events", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let names: Vec<&str> = events_resp["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["name"].as_str())
        .collect();
    assert_eq!(names.iter().filter(|&&n| n == "ui-click").count(), 2);
    assert_eq!(names.iter().filter(|&&n| n == "ui-toggle-pause").count(), 2);

    // GET /audio exposes queued cues and count.
    let audio_resp: serde_json::Value = client
        .get(format!("{}/audio", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(audio_resp["cueCount"], 1);
    assert_eq!(audio_resp["pendingCues"][0]["asset"], "pickup");

    server.trigger_shutdown();
    server.wait().await;
}

#[tokio::test]
async fn m5_nav_terrain_vfx_and_anim_routes() {
    let scene_json = json!({
        "schemaVersion": 1,
        "meta": {
            "name": "M5QueryTest",
            "space": "3d",
            "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] }
        },
        "entities": [
            {
                "id": "ground",
                "name": "Ground",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "terrain": {
                        "width": 17,
                        "depth": 17,
                        "size": [20.0, 20.0],
                        "heightScale": 1.0,
                        "seed": 42,
                        "ops": [
                            { "op": "raise-lower", "x": 0.0, "z": 0.0, "radius": 4.0, "delta": 2.0, "falloff": 1.0 }
                        ]
                    }
                }
            },
            {
                "id": "wall",
                "name": "Wall",
                "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "collider": { "shape": "box", "size": [1.0, 3.0, 6.0] },
                    "rigidbody": { "kind": "static" }
                }
            },
            {
                "id": "hero",
                "name": "Hero",
                "transform": { "position": [-4.0, 0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "animator": { "clip": "walk", "speed": 1.5, "loop": true, "playing": true, "autoLocomotion": false }
                }
            },
            {
                "id": "sparks",
                "name": "Sparks",
                "transform": { "position": [2.0, 1.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "vfx": { "preset": "magic", "burst": 12, "rate": 20.0, "seed": 7 }
                }
            }
        ]
    });
    let scene = zulvox_contract::parse_scene_json(&scene_json.to_string()).expect("parse m5 scene");
    let mut world = World::from_scene(scene, None, 99);
    world.step_n(6);
    let world = Arc::new(Mutex::new(world));
    let mut cfg = QueryServerConfig::test_worker("ses_m5_api".to_string(), 0);
    cfg.print_ready_line = false;
    let server = start_query_server(world, cfg).await.expect("start server");
    let hs = server.handshake.clone();
    let client = reqwest::Client::new();

    // Route index advertises all four M5 routes.
    let index: serde_json::Value = client
        .get(format!("{}/", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let endpoints: Vec<&str> = index["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    for expected in [
        "GET /nav/path",
        "GET /terrain/height",
        "GET /vfx",
        "GET /anim/{id}",
    ] {
        assert!(
            endpoints.contains(&expected),
            "missing {expected} in route index: {endpoints:?}"
        );
    }

    // GET /terrain/height inside and outside bounds + malformed query.
    let th_in: serde_json::Value = client
        .get(format!("{}/terrain/height?x=0&z=0", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(th_in["found"], true);
    assert!(th_in["height"].as_f64().unwrap() > 1.5);

    let th_out: serde_json::Value = client
        .get(format!("{}/terrain/height?x=50&z=50", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(th_out["found"], false);
    assert!(th_out["height"].is_null());

    let th_bad = client
        .get(format!("{}/terrain/height?x=NaN&z=0", hs.http_url))
        .send()
        .await
        .unwrap();
    assert_eq!(th_bad.status().as_u16(), 400);

    // GET /nav/path detours around wall + rejects malformed params with 400.
    let nav_resp = client
        .get(format!(
            "{}/nav/path?from=-4,0,0&to=4,0,0&radius=0.45",
            hs.http_url
        ))
        .send()
        .await
        .unwrap();
    assert!(nav_resp.status().is_success());
    let nav_val: serde_json::Value = nav_resp.json().await.unwrap();
    assert_eq!(nav_val["found"], true);
    assert!(nav_val["waypoints"].as_array().unwrap().len() >= 2);

    for bad_qs in [
        "from=-4,0&to=4,0,0",
        "from=abc,0,0&to=4,0,0",
        "from=-4,0,0,1&to=4,0,0",
        "from=-4,0,0&to=inf,0,0",
        "from=-4,0,0&to=4,0,0&radius=-1.0",
        "to=4,0,0",
    ] {
        let r = client
            .get(format!("{}/nav/path?{bad_qs}", hs.http_url))
            .send()
            .await
            .unwrap();
        assert_eq!(
            r.status().as_u16(),
            400,
            "expected 400 for query '{bad_qs}', got {}",
            r.status()
        );
    }

    // GET /vfx returns active particles and emitter summary.
    let vfx_val: serde_json::Value = client
        .get(format!("{}/vfx", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(vfx_val["emitter_count"], 1);
    assert!(vfx_val["total_particles"].as_u64().unwrap() >= 12);

    // GET /anim/{id} returns animator state and 404 for missing/non-animator entities.
    let anim_resp = client
        .get(format!("{}/anim/hero", hs.http_url))
        .send()
        .await
        .unwrap();
    assert!(anim_resp.status().is_success());
    let anim_val: serde_json::Value = anim_resp.json().await.unwrap();
    assert_eq!(anim_val["id"], "hero");
    assert_eq!(anim_val["clip"], "walk");
    assert!(anim_val["time"].as_f64().unwrap() > 0.0);
    assert_eq!(anim_val["playing"], true);

    for missing in ["missing_entity", "wall"] {
        let r = client
            .get(format!("{}/anim/{missing}", hs.http_url))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 404);
    }

    server.trigger_shutdown();
    server.wait().await;
}

#[tokio::test]
async fn profile_routes_summary_why_trace_and_diff() {
    let scene = generate_template(ProjectTemplate::ThreeDStarter, "ProfileApi").scene;
    let world = Arc::new(Mutex::new(World::from_scene(scene, None, 13)));
    let mut cfg = QueryServerConfig::test_worker("ses_profile_api".to_string(), 0);
    cfg.print_ready_line = false;
    let server = start_query_server(world, cfg).await.expect("start server");
    let hs = server.handshake.clone();
    let client = reqwest::Client::new();

    // Route index advertises all four M7 profiler routes.
    let index: serde_json::Value = client
        .get(format!("{}/", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let endpoints: Vec<&str> = index["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    for expected in [
        "GET /profile/summary",
        "GET /profile/why",
        "GET /profile/trace",
        "POST /profile/diff",
    ] {
        assert!(
            endpoints.contains(&expected),
            "missing {expected} in route index: {endpoints:?}"
        );
    }

    // Step simulation so profiler records samples.
    let r_step = client
        .post(format!("{}/step", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "ticks": 12 }))
        .send()
        .await
        .unwrap();
    assert!(r_step.status().is_success());

    // GET /profile/summary returns 12 samples.
    let summary: serde_json::Value = client
        .get(format!("{}/profile/summary", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(summary["sampleCount"], 12);
    assert_eq!(summary["firstTick"], 1);
    assert_eq!(summary["lastTick"], 12);
    assert_eq!(summary["subsystems"].as_array().unwrap().len(), 7);

    // GET /profile/why with default and overridden budget_ms, plus invalid budget -> 400.
    let why: serde_json::Value = client
        .get(format!("{}/profile/why?budget_ms=16.6667", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(why["sampleCount"], 12);
    assert!(why["summary"].as_str().is_some_and(|s| !s.is_empty()));

    let why_bad = client
        .get(format!("{}/profile/why?budget_ms=-1.0", hs.http_url))
        .send()
        .await
        .unwrap();
    assert_eq!(why_bad.status().as_u16(), 400);

    // GET /profile/trace returns valid Chrome Trace JSON.
    let trace: serde_json::Value = client
        .get(format!("{}/profile/trace", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let trace_events = trace["traceEvents"].as_array().unwrap();
    assert_eq!(
        trace_events.iter().filter(|e| e["ph"] == "X").count(),
        12 * 7
    );

    // POST /profile/diff without nonce -> 428.
    let diff_428 = client
        .post(format!("{}/profile/diff", hs.http_url))
        .json(&json!({ "before": summary }))
        .send()
        .await
        .unwrap();
    assert_eq!(diff_428.status().as_u16(), 428);

    // POST /profile/diff with omitted `after` compares baseline against current world summary.
    let diff_same: serde_json::Value = client
        .post(format!("{}/profile/diff", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "before": summary }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(diff_same["verdict"], "unchanged");

    // POST /profile/diff with explicit slower `after` detects regression.
    let mut slower = summary.clone();
    slower["meanTotalMs"] = json!(summary["meanTotalMs"].as_f64().unwrap() + 10.0);
    slower["p95TotalMs"] = json!(summary["p95TotalMs"].as_f64().unwrap() + 15.0);
    slower["p99TotalMs"] = json!(summary["p99TotalMs"].as_f64().unwrap() + 20.0);
    let diff_reg: serde_json::Value = client
        .post(format!("{}/profile/diff", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "before": summary, "after": slower, "thresholdPct": 5.0 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(diff_reg["verdict"], "regressed");

    // Invalid thresholdPct -> 400.
    let diff_bad = client
        .post(format!("{}/profile/diff", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "before": summary, "thresholdPct": -2.0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(diff_bad.status().as_u16(), 400);

    server.trigger_shutdown();
    server.wait().await;
}

#[tokio::test]
async fn graphics_capabilities_and_settings_routes() {
    use std::sync::Mutex as StdMutex;
    use zulvox_contract::{
        GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings, UpscalerMode,
    };
    use zulvox_query::{
        InspectReport, InspectRequest, RenderBackend, RenderFrameRequest, RenderedFrame,
    };

    struct MockRenderBackend {
        settings: StdMutex<Option<GraphicsSettings>>,
    }

    impl MockRenderBackend {
        fn caps_for(settings: Option<&GraphicsSettings>) -> GraphicsCapabilities {
            let active = settings.cloned().unwrap_or_default();
            GraphicsCapabilities {
                adapter: "Mock RTX".to_string(),
                backend: "dx12".to_string(),
                vendor_id: 0x10de,
                vendor_name: "NVIDIA".to_string(),
                is_nvidia: true,
                dxr_inline_rt: true,
                streamline_interposer: false,
                streamline_bridge_compiled: false,
                dlss_sr_available: false,
                dlss_rr_available: false,
                dlss_fg_available: false,
                reflex_sdk_available: false,
                active_upscaler: serde_json::to_value(active.upscaler)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_string(),
                active_ray_tracing: serde_json::to_value(active.ray_tracing)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_string(),
                active_low_latency: serde_json::to_value(active.low_latency)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_string(),
                active_frame_gen: if active.frame_gen { "on" } else { "off" }.to_string(),
                notes: vec!["mock".to_string()],
            }
        }
    }

    impl RenderBackend for MockRenderBackend {
        fn render_png(
            &self,
            _world: &World,
            _req: &RenderFrameRequest,
        ) -> Result<RenderedFrame, String> {
            Err("unused".to_string())
        }

        fn inspect(&self, _world: &World, _req: &InspectRequest) -> Result<InspectReport, String> {
            Err("unused".to_string())
        }

        fn adapter_info(&self) -> (String, String) {
            ("Mock RTX".to_string(), "dx12".to_string())
        }

        fn graphics_capabilities(&self) -> Option<GraphicsCapabilities> {
            let guard = self.settings.lock().unwrap();
            Some(Self::caps_for(guard.as_ref()))
        }

        fn graphics_settings(&self) -> Option<GraphicsSettings> {
            self.settings.lock().unwrap().clone()
        }

        fn set_graphics_settings(
            &self,
            settings: Option<GraphicsSettings>,
        ) -> Result<GraphicsCapabilities, String> {
            let mut guard = self.settings.lock().unwrap();
            *guard = settings;
            Ok(Self::caps_for(guard.as_ref()))
        }
    }

    let client = reqwest::Client::new();

    // Headless worker returns 501 no_renderer for all 3 graphics endpoints.
    let scene_h = generate_template(ProjectTemplate::ThreeDStarter, "GfxHeadless").scene;
    let world_h = Arc::new(Mutex::new(World::from_scene(scene_h, None, 1)));
    let mut cfg_h = QueryServerConfig::test_worker("ses_gfx_headless".to_string(), 0);
    cfg_h.print_ready_line = false;
    let srv_h = start_query_server(world_h, cfg_h)
        .await
        .expect("start headless");
    let hs_h = srv_h.handshake.clone();
    assert_eq!(
        client
            .get(format!("{}/graphics/capabilities", hs_h.http_url))
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        501
    );
    assert_eq!(
        client
            .get(format!("{}/graphics/settings", hs_h.http_url))
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        501
    );
    assert_eq!(
        client
            .post(format!("{}/graphics/settings", hs_h.http_url))
            .header("x-zulvox-session", &hs_h.session_id)
            .header("x-zulvox-nonce", &hs_h.nonce)
            .json(&json!({ "preset": "low" }))
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        501
    );
    srv_h.trigger_shutdown();
    srv_h.wait().await;

    // Renderer-backed worker serves capabilities and accepts preset, custom, invalid, and reset.
    let scene = generate_template(ProjectTemplate::ThreeDStarter, "GfxMock").scene;
    let world = Arc::new(Mutex::new(World::from_scene(scene, None, 5)));
    let mut cfg = QueryServerConfig::test_worker("ses_gfx_mock".to_string(), 0);
    cfg.print_ready_line = false;
    cfg.renderer = Some(Arc::new(MockRenderBackend {
        settings: StdMutex::new(None),
    }));
    let server = start_query_server(world, cfg).await.expect("start server");
    let hs = server.handshake.clone();

    let index: serde_json::Value = client
        .get(format!("{}/", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let endpoints: Vec<&str> = index["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    for expected in [
        "GET /graphics/capabilities",
        "GET /graphics/settings",
        "POST /graphics/settings",
    ] {
        assert!(
            endpoints.contains(&expected),
            "missing {expected} in index: {endpoints:?}"
        );
    }

    let caps: GraphicsCapabilities = client
        .get(format!("{}/graphics/capabilities", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(caps.adapter, "Mock RTX");
    assert!(caps.dxr_inline_rt);
    assert_eq!(caps.active_upscaler, "tsr");

    let initial: serde_json::Value = client
        .get(format!("{}/graphics/settings", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(initial["override"].is_null());
    assert_eq!(initial["capabilities"]["adapter"], "Mock RTX");

    // Preset update ("ultra").
    let r_preset: serde_json::Value = client
        .post(format!("{}/graphics/settings", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "preset": "ultra" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_preset["ok"], true);
    assert_eq!(r_preset["settings"]["qualityPreset"], "ultra");
    assert_eq!(r_preset["capabilities"]["activeRayTracing"], "rtx_lighting");
    assert_eq!(r_preset["capabilities"]["activeLowLatency"], "boost");

    // Valid custom settings.
    let mut custom = GraphicsSettings::from_preset(GraphicsQualityPreset::Custom);
    custom.upscaler = UpscalerMode::Off;
    custom.render_scale = 0.85;
    let r_custom = client
        .post(format!("{}/graphics/settings", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&custom)
        .send()
        .await
        .unwrap();
    assert!(r_custom.status().is_success());
    let custom_val: serde_json::Value = r_custom.json().await.unwrap();
    assert_eq!(custom_val["ok"], true);
    assert!((custom_val["settings"]["renderScale"].as_f64().unwrap() - 0.85).abs() < 1e-6);
    assert_eq!(custom_val["capabilities"]["activeUpscaler"], "off");

    // Invalid renderScale -> 400.
    let mut bad = custom.clone();
    bad.render_scale = 0.25;
    let r_bad = client
        .post(format!("{}/graphics/settings", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&bad)
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad.status().as_u16(), 400);
    let bad_val: serde_json::Value = r_bad.json().await.unwrap();
    assert_eq!(bad_val["error"]["code"], "graphics-settings-invalid");

    // Valid renderWidth/renderHeight accepted; unpaired or out-of-range rejected with 400.
    let r_rres_ok = client
        .post(format!("{}/graphics/settings", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "renderWidth": 1920, "renderHeight": 1080 }))
        .send()
        .await
        .unwrap();
    assert!(r_rres_ok.status().is_success());
    let rres_ok_val: serde_json::Value = r_rres_ok.json().await.unwrap();
    assert_eq!(rres_ok_val["settings"]["renderWidth"], 1920);
    assert_eq!(rres_ok_val["settings"]["renderHeight"], 1080);

    for bad_payload in [
        json!({ "renderWidth": 1920, "renderHeight": null }),
        json!({ "renderWidth": 32, "renderHeight": 720 }),
        json!({ "renderWidth": 9999, "renderHeight": 1080 }),
    ] {
        let r_bad_rres = client
            .post(format!("{}/graphics/settings", hs.http_url))
            .header("x-zulvox-session", &hs.session_id)
            .header("x-zulvox-nonce", &hs.nonce)
            .json(&bad_payload)
            .send()
            .await
            .unwrap();
        assert_eq!(r_bad_rres.status().as_u16(), 400);
        let v: serde_json::Value = r_bad_rres.json().await.unwrap();
        assert_eq!(v["error"]["code"], "graphics-settings-invalid");
    }

    // GET reflects current override.
    let current: serde_json::Value = client
        .get(format!("{}/graphics/settings", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(current["override"]["qualityPreset"], "custom");
    assert!((current["override"]["renderScale"].as_f64().unwrap() - 0.85).abs() < 1e-6);

    // Reset clears override.
    let r_reset: serde_json::Value = client
        .post(format!("{}/graphics/settings", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "reset": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_reset["ok"], true);
    assert!(r_reset["settings"].is_null());

    server.trigger_shutdown();
    server.wait().await;
}

#[tokio::test]
async fn ui_inspect_click_and_reset_endpoints() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "UiApiTest").scene;
    scene.ui = Some(serde_json::from_value(json!({
        "schemaVersion": 1,
        "id": "hud",
        "name": "HUD",
        "root": {
            "id": "root",
            "kind": "container",
            "style": { "display": "flex", "direction": "row", "gap": 8.0, "padding": [12.0, 12.0, 12.0, 12.0] },
            "children": [
                {
                    "id": "btn_gfx",
                    "kind": "button",
                    "text": "Graphics",
                    "action": "ui-open-graphics-settings",
                    "style": { "width": 120.0, "height": 40.0 }
                },
                {
                    "id": "btn_pause",
                    "kind": "button",
                    "text": "Pause",
                    "action": "ui-toggle-pause",
                    "style": { "width": 120.0, "height": 40.0 }
                },
                {
                    "id": "btn_reset",
                    "kind": "button",
                    "text": "Reset",
                    "action": "ui-reset",
                    "style": { "width": 120.0, "height": 40.0 }
                },
                {
                    "id": "btn_custom",
                    "kind": "button",
                    "text": "Custom",
                    "action": "my-action",
                    "style": { "width": 120.0, "height": 40.0 }
                }
            ]
        }
    })).unwrap());

    let world = Arc::new(Mutex::new(World::from_scene(scene, None, 9)));
    let mut cfg = QueryServerConfig::test_worker("ses_ui_api".to_string(), 0);
    cfg.print_ready_line = false;
    let server = start_query_server(world.clone(), cfg)
        .await
        .expect("start server");
    let hs = server.handshake.clone();
    let client = reqwest::Client::new();

    // Advance a few ticks first so reset is observable.
    let _ = client
        .post(format!("{}/step", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "ticks": 5, "pause": false }))
        .send()
        .await
        .unwrap();

    // GET /ui reports doc, bindings, overlayOpen, paused.
    let ui_info: serde_json::Value = client
        .get(format!("{}/ui", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_info["present"], true);
    assert_eq!(ui_info["doc"]["id"], "hud");
    assert!(ui_info["bindings"].is_object());
    assert_eq!(ui_info["overlayOpen"], false);
    assert_eq!(ui_info["paused"], false);

    // Built-in pause toggle (false -> true).
    let click_pause: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "nodeId": "btn_pause" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_pause["clicked"], true);
    assert_eq!(click_pause["builtinHandled"], true);
    assert_eq!(click_pause["paused"], true);

    // Built-in graphics overlay button.
    let click_gfx: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "nodeId": "btn_gfx" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_gfx["clicked"], true);
    assert_eq!(click_gfx["builtinHandled"], true);
    assert_eq!(click_gfx["overlayOpen"], true);
    assert_eq!(click_gfx["paused"], true);

    // Built-in reset button resets tick to 0 and unpauses.
    let click_reset: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "nodeId": "btn_reset" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_reset["clicked"], true);
    assert_eq!(click_reset["builtinHandled"], true);
    assert_eq!(click_reset["resetPerformed"], true);
    assert_eq!(click_reset["paused"], false);
    assert_eq!(click_reset["tick"], 0);

    // Custom button emits ui-click event and reports builtinHandled=false.
    let click_custom: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "nodeId": "btn_custom" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_custom["clicked"], true);
    assert_eq!(click_custom["builtinHandled"], false);
    assert_eq!(click_custom["action"], "my-action");
    {
        let w = world.lock().await;
        let evs = w.events_since(0, Some("ui-click"), 10);
        assert!(
            evs.iter()
                .any(|e| e.data.get("action") == Some(&json!("my-action"))),
            "expected ui-click event for my-action, got {evs:?}"
        );
    }

    // Step and pause, then POST /reset resets tick to 0 and unpauses.
    {
        let mut w = world.lock().await;
        w.step_n(3);
        w.clock.paused = true;
    }
    let reset_resp: serde_json::Value = client
        .post(format!("{}/reset", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reset_resp["ok"], true);
    assert_eq!(reset_resp["resetPerformed"], true);
    assert_eq!(reset_resp["frame"], 0);
    assert_eq!(reset_resp["paused"], false);

    server.trigger_shutdown();
    server.wait().await;
}

#[tokio::test]
async fn ui_click_display_and_render_resolution_syncs_world_and_renderer() {
    use std::sync::Mutex as StdMutex;
    use zulvox_contract::{GraphicsCapabilities, GraphicsSettings};
    use zulvox_query::{
        InspectReport, InspectRequest, RenderBackend, RenderFrameRequest, RenderedFrame,
    };

    struct MockBackend {
        settings: StdMutex<Option<GraphicsSettings>>,
    }

    impl RenderBackend for MockBackend {
        fn render_png(
            &self,
            _world: &World,
            _req: &RenderFrameRequest,
        ) -> Result<RenderedFrame, String> {
            Err("unused".to_string())
        }

        fn inspect(&self, _world: &World, _req: &InspectRequest) -> Result<InspectReport, String> {
            Err("unused".to_string())
        }

        fn adapter_info(&self) -> (String, String) {
            ("Mock".to_string(), "vulkan".to_string())
        }

        fn graphics_capabilities(&self) -> Option<GraphicsCapabilities> {
            Some(GraphicsCapabilities {
                adapter: "Mock".to_string(),
                backend: "vulkan".to_string(),
                vendor_id: 0x10de,
                vendor_name: "NVIDIA".to_string(),
                is_nvidia: true,
                dxr_inline_rt: false,
                streamline_interposer: false,
                streamline_bridge_compiled: false,
                dlss_sr_available: false,
                dlss_rr_available: false,
                dlss_fg_available: false,
                reflex_sdk_available: false,
                active_upscaler: "tsr".to_string(),
                active_ray_tracing: "off".to_string(),
                active_low_latency: "on".to_string(),
                active_frame_gen: "off".to_string(),
                notes: vec![],
            })
        }

        fn graphics_settings(&self) -> Option<GraphicsSettings> {
            self.settings.lock().unwrap().clone()
        }

        fn set_graphics_settings(
            &self,
            settings: Option<GraphicsSettings>,
        ) -> Result<GraphicsCapabilities, String> {
            *self.settings.lock().unwrap() = settings;
            Ok(self.graphics_capabilities().unwrap())
        }
    }

    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "UiDisplaySync").scene;
    scene.ui = Some(
        serde_json::from_value(json!({
            "schemaVersion": 1,
            "id": "disp_hud",
            "name": "Display HUD",
            "root": {
                "id": "root",
                "kind": "container",
                "style": { "display": "flex", "direction": "row", "gap": 8.0, "padding": [12.0, 12.0, 12.0, 12.0] },
                "children": [
                    {
                        "id": "btn_fs",
                        "kind": "button",
                        "text": "Fullscreen",
                        "action": "ui-graphics-window-mode:fullscreen",
                        "style": { "width": 120.0, "height": 40.0 }
                    },
                    {
                        "id": "btn_res",
                        "kind": "button",
                        "text": "1440p",
                        "action": "ui-graphics-resolution:2560x1440",
                        "style": { "width": 120.0, "height": 40.0 }
                    },
                    {
                        "id": "btn_rres",
                        "kind": "button",
                        "text": "Render 1080p",
                        "action": "ui-graphics-render-res:1920x1080",
                        "style": { "width": 120.0, "height": 40.0 }
                    },
                    {
                        "id": "btn_auto",
                        "kind": "button",
                        "text": "Render Auto",
                        "action": "ui-graphics-render-res:auto",
                        "style": { "width": 120.0, "height": 40.0 }
                    }
                ]
            }
        }))
        .unwrap(),
    );

    let backend = Arc::new(MockBackend {
        settings: StdMutex::new(None),
    });
    let world = Arc::new(Mutex::new(World::from_scene(scene, None, 19)));
    let mut cfg = QueryServerConfig::test_worker("ses_ui_disp".to_string(), 0);
    cfg.print_ready_line = false;
    cfg.renderer = Some(backend.clone());
    let server = start_query_server(world, cfg).await.expect("start server");
    let hs = server.handshake.clone();
    let client = reqwest::Client::new();

    for node_id in ["btn_fs", "btn_res", "btn_rres"] {
        let resp: serde_json::Value = client
            .post(format!("{}/ui/click", hs.http_url))
            .header("x-zulvox-session", &hs.session_id)
            .header("x-zulvox-nonce", &hs.nonce)
            .json(&json!({ "nodeId": node_id }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp["clicked"], true);
        assert_eq!(resp["builtinHandled"], true);
    }

    let ui_info: serde_json::Value = client
        .get(format!("{}/ui", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_info["bindings"]["graphics.windowMode"], "fullscreen");
    assert_eq!(ui_info["bindings"]["graphics.windowWidth"], "2560");
    assert_eq!(ui_info["bindings"]["graphics.windowHeight"], "1440");
    assert_eq!(
        ui_info["bindings"]["graphics.renderResolution"],
        "1920x1080"
    );

    let renderer_gs = backend.graphics_settings().expect("synced to renderer");
    assert_eq!(renderer_gs.render_width, Some(1920));
    assert_eq!(renderer_gs.render_height, Some(1080));

    // Switch render resolution back to auto.
    let auto_resp: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "nodeId": "btn_auto" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(auto_resp["builtinHandled"], true);

    let renderer_gs_auto = backend
        .graphics_settings()
        .expect("synced auto to renderer");
    assert_eq!(renderer_gs_auto.render_width, None);
    assert_eq!(renderer_gs_auto.render_height, None);

    server.trigger_shutdown();
    server.wait().await;
}

#[tokio::test]
async fn query_ui_overrides_effective_visible_and_simulation_paused() {
    let mut scene = zulvox_contract::parse_scene_json(
        r##"{
          "schemaVersion": 1,
          "meta": { "name": "QueryM6", "space": "2d", "sceneKind": "menu" },
          "assets": { "tex_a": { "kind": "texture", "path": "assets/a.png" } },
          "entities": [
            {
              "id": "cam",
              "name": "Cam",
              "transform": { "position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
              "components": {
                "camera": { "kind": "fixed", "projection": "orthographic", "orthoSize": 5.0, "primary": true, "near": 0.1, "far": 100.0 }
              }
            },
            {
              "id": "actor_sprite",
              "name": "ActorSprite",
              "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
              "components": {
                "sprite": { "asset": "tex_a", "visible": false }
              }
            }
          ]
        }"##,
    )
    .expect("parse scene");
    scene.ui = Some(
        serde_json::from_value(json!({
            "schemaVersion": 1,
            "id": "m6_hud",
            "name": "M6 HUD",
            "root": {
                "id": "root",
                "kind": "container",
                "style": { "display": "flex", "direction": "row", "gap": 8.0 },
                "children": [
                    {
                        "id": "btn_dyn",
                        "kind": "button",
                        "visible": false,
                        "text": "Initial",
                        "action": "dyn_click",
                        "style": { "width": 120.0, "height": 40.0 }
                    },
                    {
                        "id": "icon_dyn",
                        "kind": "image",
                        "imageAsset": "tex_a",
                        "style": { "width": 32.0, "height": 32.0 }
                    }
                ]
            }
        }))
        .unwrap(),
    );

    let mut world = World::from_scene(scene, None, 1);
    world.clock.simulation_paused = true;
    assert!(world.ui_set_visible("btn_dyn", true));
    assert!(world.ui_set_text("btn_dyn", "Updated".to_string()));
    assert!(world.ui_set_image("icon_dyn", Some("tex_b".to_string())));

    let world = Arc::new(Mutex::new(world));
    let mut cfg = QueryServerConfig::test_worker("ses_m6".to_string(), 0);
    cfg.print_ready_line = false;
    let server = start_query_server(world.clone(), cfg)
        .await
        .expect("start server");
    let hs = server.handshake.clone();
    let client = reqwest::Client::new();

    // GET /state includes simulationPaused
    let st: serde_json::Value = client
        .get(format!("{}/state", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st["simulationPaused"], true);

    // GET /entity/actor_sprite & GET /entities reflect spriteVisible=false & effectiveVisible=false
    let ent_before: serde_json::Value = client
        .get(format!("{}/entity/actor_sprite", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ent_before["spriteVisible"], false);
    assert_eq!(ent_before["effectiveVisible"], false);

    {
        let mut w = world.lock().await;
        assert!(w.set_sprite_visible("actor_sprite", true));
    }

    let ent_after: serde_json::Value = client
        .get(format!("{}/entity/actor_sprite", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ent_after["spriteVisible"], true);
    assert_eq!(ent_after["effectiveVisible"], true);

    let step_resp: serde_json::Value = client
        .post(format!("{}/step", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "ticks": 1, "returnEntities": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(step_resp["simulationPaused"], true);
    let actor_step = step_resp["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == "actor_sprite")
        .unwrap();
    assert_eq!(actor_step["spriteVisible"], true);
    assert_eq!(actor_step["effectiveVisible"], true);

    // GET /ui/layout applies ctx.ui overrides
    let layout_resp: serde_json::Value = client
        .get(format!("{}/ui/layout?width=1280&height=720", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let nodes = layout_resp["layout"]["nodes"].as_array().unwrap();
    let btn = nodes.iter().find(|n| n["id"] == "btn_dyn").unwrap();
    assert_eq!(btn["visible"], true);
    assert_eq!(btn["text"], "Updated");
    let icon = nodes.iter().find(|n| n["id"] == "icon_dyn").unwrap();
    assert_eq!(icon["imageAsset"], "tex_b");

    // POST /ui/click hits dynamically shown button and reports simulationPaused
    let click_resp: serde_json::Value = client
        .post(format!("{}/ui/click", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({ "nodeId": "btn_dyn" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(click_resp["clicked"], true);
    assert_eq!(click_resp["nodeId"], "btn_dyn");
    assert_eq!(click_resp["simulationPaused"], true);

    server.trigger_shutdown();
    server.wait().await;
}
