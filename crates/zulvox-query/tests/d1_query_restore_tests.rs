use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use serde_json::json;
use tokio::sync::Mutex;
use zulvox_contract::{
    AssetDecl, AssetKind, ColliderComponent, ColliderShape, Component, EntityDoc,
    RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace,
};
use zulvox_query::{QueryServerConfig, start_query_server};
use zulvox_sim::World;

fn make_scene_a() -> SceneDocument {
    let mut assets = BTreeMap::new();
    assets.insert(
        "hero_sheet".to_string(),
        AssetDecl {
            kind: AssetKind::SpriteSheet,
            path: "assets/hero.spritesheet.json".to_string(),
        },
    );
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "QuerySceneA".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets,
        entities: vec![
            EntityDoc::new("box_a", "BoxA")
                .with_position([0.0, 5.0, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(1.0),
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    ccd: false,
                    lock_axes: None,
                    gravity_scale: 1.0,
                }))
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Box,
                    size: Some([1.0, 1.0, 1.0]),
                    radius: None,
                    height: None,
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.5),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
        ],
        ui: None,
    }
}

fn make_scene_b() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "QuerySceneB".to_string(),
            space: SceneSpace::TwoD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -18.0, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![EntityDoc::new("marker_b", "MarkerB").with_position([10.0, 2.0, 0.0])],
        ui: None,
    }
}

#[tokio::test]
async fn d1_query_snapshot_restore_rejects_missing_content_atomically() {
    let tmp = std::env::temp_dir().join(format!(
        "zulvox-d1-query-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("assets")).unwrap();
    let sheet_path = tmp.join("assets/hero.spritesheet.json");
    let sheet_json = serde_json::to_string_pretty(&json!({
        "schemaVersion": 1,
        "id": "hero_sheet",
        "name": "Hero Sheet",
        "texture": "builtin:pixel",
        "sheetWidth": 32,
        "sheetHeight": 16,
        "frameWidth": 16,
        "frameHeight": 16,
        "columns": 2,
        "rows": 1,
        "clips": [{ "name": "idle", "frames": [0], "fps": 4.0, "loop": true }]
    }))
    .unwrap();
    fs::write(&sheet_path, &sheet_json).unwrap();

    let mut world_a = World::from_scene(make_scene_a(), None, 101);
    world_a.load_project_content(&tmp).unwrap();
    world_a.step_n(10);
    let expected_digest_a = world_a.digest().overall;

    let shared_a = Arc::new(Mutex::new(world_a));
    let mut cfg_a = QueryServerConfig::test_worker("ses_d1_a".to_string(), 0);
    cfg_a.print_ready_line = false;
    let srv_a = start_query_server(shared_a.clone(), cfg_a).await.unwrap();

    let mut world_b = World::from_scene(make_scene_b(), None, 202);
    world_b.set_project_save_root(Some(tmp.clone()), false);
    world_b.step_n(7);
    let expected_digest_b = world_b.digest().overall;
    let expected_tick_b = world_b.clock.tick;

    let shared_b = Arc::new(Mutex::new(world_b));
    let mut cfg_b = QueryServerConfig::test_worker("ses_d1_b".to_string(), 0);
    cfg_b.print_ready_line = false;
    let srv_b = start_query_server(shared_b.clone(), cfg_b).await.unwrap();

    let client = reqwest::Client::new();
    let snap_resp = client
        .get(format!("{}/snapshot", srv_a.handshake.http_url))
        .header("x-zulvox-session", &srv_a.handshake.session_id)
        .header("x-zulvox-nonce", &srv_a.handshake.nonce)
        .send()
        .await
        .unwrap();
    assert_eq!(snap_resp.status().as_u16(), 200);
    let snap_a_json: serde_json::Value = snap_resp.json().await.unwrap();
    assert_eq!(snap_a_json["snapshotVersion"], 2);

    // 1. Tampered contentRevision -> 400 without mutating live world B.
    let mut tampered = snap_a_json.clone();
    tampered["contentRevision"] = json!("00000000000000000000000000000000");
    let bad_rev_resp = client
        .post(format!("{}/snapshot", srv_b.handshake.http_url))
        .header("x-zulvox-session", &srv_b.handshake.session_id)
        .header("x-zulvox-nonce", &srv_b.handshake.nonce)
        .json(&tampered)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_rev_resp.status().as_u16(), 400);
    let bad_rev_body: serde_json::Value = bad_rev_resp.json().await.unwrap();
    assert_eq!(bad_rev_body["error"]["code"], "snapshot_rejected");
    {
        let wb = shared_b.lock().await;
        assert_eq!(wb.clock.tick, expected_tick_b);
        assert_eq!(wb.digest().overall, expected_digest_b);
        assert_eq!(wb.scene.meta.name, "QuerySceneB");
    }

    // 2. Unsupported snapshotVersion -> 400 without mutating live world B.
    let mut bad_ver = snap_a_json.clone();
    bad_ver["snapshotVersion"] = json!(99);
    let bad_ver_resp = client
        .post(format!("{}/snapshot", srv_b.handshake.http_url))
        .header("x-zulvox-session", &srv_b.handshake.session_id)
        .header("x-zulvox-nonce", &srv_b.handshake.nonce)
        .json(&bad_ver)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_ver_resp.status().as_u16(), 400);
    let bad_ver_body: serde_json::Value = bad_ver_resp.json().await.unwrap();
    assert_eq!(bad_ver_body["error"]["code"], "incompatible_snapshot");

    // 3. Delete asset on disk -> 400 content_missing without mutating live world B.
    fs::remove_file(&sheet_path).unwrap();
    let missing_resp = client
        .post(format!("{}/snapshot", srv_b.handshake.http_url))
        .header("x-zulvox-session", &srv_b.handshake.session_id)
        .header("x-zulvox-nonce", &srv_b.handshake.nonce)
        .json(&snap_a_json)
        .send()
        .await
        .unwrap();
    assert_eq!(missing_resp.status().as_u16(), 400);
    let missing_body: serde_json::Value = missing_resp.json().await.unwrap();
    assert_eq!(missing_body["error"]["code"], "content_missing");
    {
        let wb = shared_b.lock().await;
        assert_eq!(wb.clock.tick, expected_tick_b);
        assert_eq!(wb.digest().overall, expected_digest_b);
        assert_eq!(wb.scene.meta.name, "QuerySceneB");
        assert_eq!(wb.scene.meta.space, SceneSpace::TwoD);
        assert!(wb.entities.contains_key("marker_b"));
    }

    // 4. Restore the asset file on disk -> POST /snapshot succeeds (200) and transitions B (2D) -> A (3D)!
    fs::write(&sheet_path, &sheet_json).unwrap();
    let ok_resp = client
        .post(format!("{}/snapshot", srv_b.handshake.http_url))
        .header("x-zulvox-session", &srv_b.handshake.session_id)
        .header("x-zulvox-nonce", &srv_b.handshake.nonce)
        .json(&snap_a_json)
        .send()
        .await
        .unwrap();
    assert_eq!(ok_resp.status().as_u16(), 200);
    let ok_body: serde_json::Value = ok_resp.json().await.unwrap();
    assert_eq!(ok_body["ok"], true);
    assert_eq!(ok_body["snapshotVersion"], 2);
    assert_eq!(ok_body["digest"]["overall"], expected_digest_a);
    {
        let wb = shared_b.lock().await;
        assert_eq!(wb.clock.tick, 10);
        assert_eq!(wb.scene.meta.name, "QuerySceneA");
        assert_eq!(wb.scene.meta.space, SceneSpace::ThreeD);
        assert!(wb.spritesheets.contains_key("hero_sheet"));
    }

    srv_a.trigger_shutdown();
    srv_b.trigger_shutdown();
    srv_a.wait().await;
    srv_b.wait().await;
    let _ = fs::remove_dir_all(&tmp);
}
