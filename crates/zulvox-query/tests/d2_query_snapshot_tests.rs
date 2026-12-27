use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::json;
use tokio::sync::Mutex;
use zulvox_contract::{
    InputActionDecl, InputActionKind, InputActionTrigger, InputMapConfig, InputTriggerKind,
    MultiplayerConfig, SceneDocument, SceneKind, SceneMeta, SceneSpace,
};
use zulvox_query::{QueryServerConfig, start_query_server};
use zulvox_sim::{InputCommand, World};

fn make_query_d2_scene() -> SceneDocument {
    let mut combat_actions = BTreeMap::new();
    for (name, key) in [
        ("charge", "KeyE"),
        ("dash", "KeyQ"),
        ("guard", "ShiftLeft"),
        ("parry", "KeyF"),
    ] {
        combat_actions.insert(
            name.to_string(),
            InputActionDecl {
                kind: InputActionKind::Button,
                keys: vec![key.to_string()],
                mouse: None,
                gamepad: None,
            },
        );
    }
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), combat_actions.clone());
    contexts.insert("combat".to_string(), combat_actions);

    let mut action_triggers = BTreeMap::new();
    action_triggers.insert(
        "charge".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Hold,
            hold_s: Some(0.10),
            window_s: None,
            chord_with: None,
        },
    );
    action_triggers.insert(
        "dash".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::DoubleTap,
            hold_s: None,
            window_s: Some(0.30),
            chord_with: None,
        },
    );
    action_triggers.insert(
        "parry".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Chord,
            hold_s: None,
            window_s: None,
            chord_with: Some("guard".to_string()),
        },
    );

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "QueryD2".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: Some(InputMapConfig {
                default_context: "gameplay".to_string(),
                contexts,
                action_triggers,
            }),
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 4,
                ..MultiplayerConfig::default()
            }),
        },
        assets: BTreeMap::new(),
        entities: vec![],
        ui: None,
    }
}

#[tokio::test]
async fn query_get_and_post_snapshot_roundtrip_active_enhanced_input() {
    let mut world = World::from_scene(make_query_d2_scene(), None, 88);
    world.push_input_context("combat");
    for p in 0..=3u8 {
        world.apply_player_input(
            p,
            InputCommand {
                action: "charge".to_string(),
                pressed: Some(true),
                axis: None,
                frames: Some(8),
            },
        );
        world.apply_player_input(
            p,
            InputCommand {
                action: "dash".to_string(),
                pressed: Some(true),
                axis: None,
                frames: Some(1),
            },
        );
    }
    world.apply_player_input(
        0,
        InputCommand {
            action: "guard".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(6),
        },
    );
    world.apply_player_input(
        0,
        InputCommand {
            action: "parry".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(6),
        },
    );
    world.step_n(4);

    let shared_a = Arc::new(Mutex::new(world));
    let mut cfg_a = QueryServerConfig::test_worker("ses_d2_a".to_string(), 0);
    cfg_a.print_ready_line = false;
    let srv_a = start_query_server(shared_a.clone(), cfg_a)
        .await
        .expect("start srv_a");

    let shared_b = Arc::new(Mutex::new(World::from_scene(
        make_query_d2_scene(),
        None,
        1,
    )));
    let mut cfg_b = QueryServerConfig::test_worker("ses_d2_b".to_string(), 0);
    cfg_b.print_ready_line = false;
    let srv_b = start_query_server(shared_b.clone(), cfg_b)
        .await
        .expect("start srv_b");

    let client = reqwest::Client::new();
    let snap_resp = client
        .get(format!("{}/snapshot", srv_a.handshake.http_url))
        .header("x-zulvox-session", &srv_a.handshake.session_id)
        .header("x-zulvox-nonce", &srv_a.handshake.nonce)
        .send()
        .await
        .unwrap();
    assert_eq!(snap_resp.status().as_u16(), 200);
    let snap_json: serde_json::Value = snap_resp.json().await.unwrap();
    assert_eq!(snap_json["inputHoldTicks"]["0"]["charge"], 4);
    assert_eq!(snap_json["inputHoldTicks"]["3"]["charge"], 4);
    assert_eq!(snap_json["inputLastPressTick"]["0"]["dash"], 1);
    assert_eq!(snap_json["inputContextStack"], json!(["gameplay"]));

    let post_resp = client
        .post(format!("{}/snapshot", srv_b.handshake.http_url))
        .header("x-zulvox-session", &srv_b.handshake.session_id)
        .header("x-zulvox-nonce", &srv_b.handshake.nonce)
        .json(&snap_json)
        .send()
        .await
        .unwrap();
    assert_eq!(post_resp.status().as_u16(), 200);
    let post_val: serde_json::Value = post_resp.json().await.unwrap();
    assert_eq!(post_val["ok"], true);
    assert_eq!(post_val["frame"], 4);

    // Advance both worlds via POST /step and confirm trigger edges & digests match.
    for (srv, shared) in [(&srv_a, &shared_a), (&srv_b, &shared_b)] {
        let step_res = client
            .post(format!("{}/step", srv.handshake.http_url))
            .header("x-zulvox-session", &srv.handshake.session_id)
            .header("x-zulvox-nonce", &srv.handshake.nonce)
            .json(&json!({ "ticks": 2 }))
            .send()
            .await
            .unwrap();
        assert_eq!(step_res.status().as_u16(), 200);

        let w = shared.lock().await;
        for p in 0..=3u8 {
            assert!(w.input_just_triggered(p, "charge"));
            assert!(w.input_is_triggered(p, "charge"));
        }
        assert!(w.input_is_triggered(0, "parry"));
    }

    let da = shared_a.lock().await.digest().overall;
    let db = shared_b.lock().await.digest().overall;
    assert_eq!(da, db);

    srv_a.trigger_shutdown();
    srv_b.trigger_shutdown();
    srv_a.wait().await;
    srv_b.wait().await;
}
