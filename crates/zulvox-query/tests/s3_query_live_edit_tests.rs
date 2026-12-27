use std::sync::Arc;

use serde_json::json;
use tokio::sync::Mutex;
use zulvox_contract::{ProjectTemplate, generate_template};
use zulvox_query::{QueryServerConfig, start_query_server};
use zulvox_sim::World;

#[tokio::test]
async fn s3_query_live_patch_surfaces_restart_reason_and_preserves_world() {
    let scene = generate_template(ProjectTemplate::ThreeDStarter, "QueryS3").scene;
    let world = Arc::new(Mutex::new(World::from_scene(scene, None, 42)));
    let mut cfg = QueryServerConfig::test_worker("ses_s3_query".to_string(), 0);
    cfg.print_ready_line = false;
    let server = start_query_server(world, cfg).await.expect("start server");
    let hs = server.handshake.clone();
    let client = reqwest::Client::new();

    // Advance player away from initial spawn.
    let r_step = client
        .post(format!("{}/step", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!({
            "ticks": 20,
            "inputs": [{ "action": "move", "axis": [0.0, 1.0], "frames": 20 }],
            "returnEntities": true
        }))
        .send()
        .await
        .unwrap();
    assert!(r_step.status().is_success());
    let player_before: serde_json::Value = client
        .get(format!("{}/entity/player", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    // 1. Metadata-only live patch -> 200 PresentationOnly, player transform & velocity preserved.
    let r_meta = client
        .post(format!("{}/live/patch", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!([
            { "op": "replace", "path": "/meta/name", "value": "QueryS3Renamed" }
        ]))
        .send()
        .await
        .unwrap();
    assert_eq!(r_meta.status().as_u16(), 200);
    let meta_body: serde_json::Value = r_meta.json().await.unwrap();
    assert_eq!(meta_body["ok"], true);
    assert_eq!(meta_body["classification"]["kind"], "presentationOnly");
    assert!(meta_body["stateRevision"].is_u64());

    let player_after_meta: serde_json::Value = client
        .get(format!("{}/entity/player", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        player_after_meta["transform"]["position"],
        player_before["transform"]["position"]
    );
    assert_eq!(
        player_after_meta["linearVelocity"],
        player_before["linearVelocity"]
    );

    // 2. Patchable simulation edit (/meta/gravity) -> 200 PatchableSimulation, player preserved.
    let r_grav = client
        .post(format!("{}/live/patch", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!([
            { "op": "add", "path": "/meta/gravity", "value": [0.0, -20.0, 0.0] }
        ]))
        .send()
        .await
        .unwrap();
    assert_eq!(r_grav.status().as_u16(), 200);
    let grav_body: serde_json::Value = r_grav.json().await.unwrap();
    assert_eq!(grav_body["ok"], true);
    assert_eq!(grav_body["classification"]["kind"], "patchableSimulation");

    // 3. Unsupported live mutation (/meta/space -> 2d, /meta/tickRate -> 120) -> 409 Conflict with restartReason.
    let r_space = client
        .post(format!("{}/live/patch", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!([
            { "op": "replace", "path": "/meta/space", "value": "2d" }
        ]))
        .send()
        .await
        .unwrap();
    assert_eq!(r_space.status().as_u16(), 409);
    let space_body: serde_json::Value = r_space.json().await.unwrap();
    assert_eq!(space_body["ok"], false);
    assert_eq!(space_body["error"], "unsupported_live_mutation");
    assert_eq!(space_body["restartRequired"], true);
    assert!(space_body["restartReason"]["spaceChanged"].is_object());

    let r_tick = client
        .post(format!("{}/live/patch", hs.http_url))
        .header("x-zulvox-session", &hs.session_id)
        .header("x-zulvox-nonce", &hs.nonce)
        .json(&json!([
            { "op": "add", "path": "/meta/tickRate", "value": 120 }
        ]))
        .send()
        .await
        .unwrap();
    assert_eq!(r_tick.status().as_u16(), 409);
    let tick_body: serde_json::Value = r_tick.json().await.unwrap();
    assert_eq!(tick_body["ok"], false);
    assert_eq!(tick_body["restartRequired"], true);
    assert!(tick_body["restartReason"]["tickRateChanged"].is_object());

    // Live state must remain intact after rejected 409 edits.
    let state_after_reject: serde_json::Value = client
        .get(format!("{}/state", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(state_after_reject["tick"], 20);
    assert_eq!(state_after_reject["space"], "3d");
    assert_eq!(state_after_reject["tickRate"], 60);
    let player_after_reject: serde_json::Value = client
        .get(format!("{}/entity/player", hs.http_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        player_after_reject["transform"]["position"],
        player_before["transform"]["position"]
    );

    server.trigger_shutdown();
    server.wait().await;
}
