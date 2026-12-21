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
