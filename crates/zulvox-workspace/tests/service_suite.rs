use std::fs;
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use zulvox_contract::{EntityDoc, TransformDoc};
use zulvox_workspace::{
    PresenceHeartbeatRequest, PresenceKind, Workspace, WorkspaceError, WorkspaceEvent,
    WorkspaceServiceClient, discovery_path, start_workspace_service,
};

struct TempProject(PathBuf);

impl TempProject {
    fn create(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_ws_svc_test_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        Workspace::create(&dir, "3d-starter", Some("SvcTest")).expect("create temp project");
        Self(dir)
    }

    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct TestWsClient {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl TestWsClient {
    async fn connect(ws_url: &str) -> Self {
        let rest = ws_url.strip_prefix("ws://").expect("ws:// url");
        let (addr, path) = rest.split_once('/').expect("ws path");
        let mut stream = TcpStream::connect(addr).await.expect("tcp connect");
        let req = format!(
            "GET /{path} HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .await
            .expect("send upgrade");
        let mut buf = Vec::new();
        let header_end = loop {
            let mut chunk = [0u8; 1024];
            let n = stream.read(&mut chunk).await.expect("read upgrade resp");
            assert!(n > 0, "eof during websocket handshake");
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let hdr = String::from_utf8_lossy(&buf[..header_end]);
        assert!(hdr.starts_with("HTTP/1.1 101"), "unexpected ws resp: {hdr}");
        buf.drain(..header_end);
        Self { stream, buf }
    }

    async fn read_exact_bytes(&mut self, need: usize) {
        while self.buf.len() < need {
            let mut chunk = [0u8; 4096];
            let n = self.stream.read(&mut chunk).await.expect("ws read");
            assert!(n > 0, "ws eof before frame completed");
            self.buf.extend_from_slice(&chunk[..n]);
        }
    }

    async fn next_event(&mut self) -> WorkspaceEvent {
        let text = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                self.read_exact_bytes(2).await;
                let opcode = self.buf[0] & 0x0f;
                let masked = (self.buf[1] & 0x80) != 0;
                let mut len = (self.buf[1] & 0x7f) as usize;
                let mut offset = 2;
                if len == 126 {
                    self.read_exact_bytes(offset + 2).await;
                    len = u16::from_be_bytes([self.buf[offset], self.buf[offset + 1]]) as usize;
                    offset += 2;
                } else if len == 127 {
                    self.read_exact_bytes(offset + 8).await;
                    len = u64::from_be_bytes(self.buf[offset..offset + 8].try_into().unwrap())
                        as usize;
                    offset += 8;
                }
                let mask_key = if masked {
                    self.read_exact_bytes(offset + 4).await;
                    let key = [
                        self.buf[offset],
                        self.buf[offset + 1],
                        self.buf[offset + 2],
                        self.buf[offset + 3],
                    ];
                    offset += 4;
                    Some(key)
                } else {
                    None
                };
                self.read_exact_bytes(offset + len).await;
                let mut payload = self.buf[offset..offset + len].to_vec();
                self.buf.drain(..offset + len);
                if let Some(key) = mask_key {
                    for (i, b) in payload.iter_mut().enumerate() {
                        *b ^= key[i % 4];
                    }
                }
                if opcode == 0x1 {
                    return String::from_utf8(payload).expect("utf8 ws text");
                }
            }
        })
        .await
        .expect("timed out waiting for ws event");
        serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("bad WorkspaceEvent JSON '{text}': {e}"))
    }
}

#[tokio::test]
async fn rejects_non_loopback_bind() {
    let proj = TempProject::create("nonloopback");
    let res = start_workspace_service(proj.path().clone(), IpAddr::from([0, 0, 0, 0]), 0).await;
    assert!(matches!(res, Err(WorkspaceError::NonLoopbackBind(_))));
    assert!(!discovery_path(proj.path()).exists());
}

#[tokio::test]
async fn discovery_health_and_graceful_shutdown_cleanup() {
    let proj = TempProject::create("lifecycle");
    let handle = start_workspace_service(proj.path().clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start service");
    let disc_file = discovery_path(proj.path());
    assert!(disc_file.is_file());

    let client = WorkspaceServiceClient::discover(proj.path())
        .await
        .expect("discover live service");
    assert_eq!(client.http_url(), handle.discovery.http_url);
    assert_eq!(client.ws_url(), handle.discovery.ws_url);
    assert_eq!(client.token(), Some(handle.discovery.token.as_str()));

    let health = client.health().await.expect("health");
    assert!(health.ok);
    assert_eq!(health.pid, std::process::id());
    assert!(health.head_revision.is_some());
    assert_eq!(health.presence_count, 0);

    // Non-loopback Host header must be rejected.
    let bad_host = reqwest::Client::new()
        .get(format!("{}/v1/health", handle.discovery.http_url))
        .header("host", "evil.example:80")
        .send()
        .await
        .expect("bad host request");
    assert_eq!(bad_host.status().as_u16(), 403);

    // Shutdown via HTTP endpoint removes discovery file cleanly.
    client.shutdown().await.expect("shutdown");
    handle.wait().await;
    assert!(!disc_file.exists());
    assert!(
        WorkspaceServiceClient::discover(proj.path())
            .await
            .is_none()
    );
}

#[tokio::test]
async fn concurrent_presence_heartbeat_list_and_leave() {
    let proj = TempProject::create("presence");
    let handle = start_workspace_service(proj.path().clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start service");
    let client = WorkspaceServiceClient::from_url(handle.discovery.http_url.clone());

    let mut ws_client = TestWsClient::connect(&handle.discovery.ws_url).await;

    let human = PresenceHeartbeatRequest {
        client_id: "editor-1".to_string(),
        kind: PresenceKind::HumanEditor,
        name: "Supervisor Editor".to_string(),
        active_scene: Some("scenes/main.scene.json".to_string()),
        selected_entity: Some("player".to_string()),
        status: "editing".to_string(),
    };
    let agent = PresenceHeartbeatRequest {
        client_id: "mcp-1".to_string(),
        kind: PresenceKind::McpAgent,
        name: "Zulvox MCP".to_string(),
        active_scene: Some("scenes/main.scene.json".to_string()),
        selected_entity: None,
        status: "validating".to_string(),
    };

    let (r1, r2) = tokio::join!(client.heartbeat(&human), client.heartbeat(&agent));
    assert!(r1.expect("human hb").ok);
    assert!(r2.expect("agent hb").ok);

    let list = client.presence().await.expect("list presence");
    assert_eq!(list.entries.len(), 2);
    assert!(
        list.entries
            .iter()
            .any(|e| e.client_id == "editor-1" && e.kind == PresenceKind::HumanEditor)
    );
    assert!(
        list.entries
            .iter()
            .any(|e| e.client_id == "mcp-1" && e.kind == PresenceKind::McpAgent)
    );

    // At least one PresenceUpdated event arrives on WS.
    match ws_client.next_event().await {
        WorkspaceEvent::PresenceUpdated { entries } => assert!(!entries.is_empty()),
        other => panic!("expected PresenceUpdated, got {other:?}"),
    }

    let leave = client.leave("mcp-1").await.expect("leave");
    assert!(leave.ok);
    assert!(leave.removed);
    assert_eq!(leave.entries.len(), 1);
    assert_eq!(leave.entries[0].client_id, "editor-1");

    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn patch_ws_broadcast_revision_inverse_and_revert() {
    let proj = TempProject::create("patch_revert");
    let handle = start_workspace_service(proj.path().clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start service");
    let client = WorkspaceServiceClient::from_url(handle.discovery.http_url.clone());
    let mut ws_client = TestWsClient::connect(&handle.discovery.ws_url).await;

    let original_scene = client.scene(None).await.expect("read original scene");
    let orig_name = original_scene.scene.meta.name.clone();
    let orig_player_pos = original_scene
        .scene
        .entity("player")
        .expect("player exists")
        .transform
        .position;

    let patch_ops = json!([
        { "op": "replace", "path": "/meta/name", "value": "RenamedByService" }
    ]);
    let patch_out = client
        .patch_scene(None, &patch_ops, "agent", "Rename scene")
        .await
        .expect("patch scene");

    match ws_client.next_event().await {
        WorkspaceEvent::RevisionCommitted {
            revision_id,
            actor,
            action,
            summary,
            changed_files,
        } => {
            assert_eq!(revision_id, patch_out.revision_id);
            assert_eq!(actor, "agent");
            assert_eq!(action, "scene.patch");
            assert_eq!(summary, "Rename scene");
            assert!(!changed_files.is_empty());
        }
        other => panic!("expected RevisionCommitted, got {other:?}"),
    }

    let rev = client
        .revision(&patch_out.revision_id)
        .await
        .expect("fetch revision");
    assert!(!rev.inverse_patches.is_empty());

    // Missing revision -> RevisionMissing (404)
    assert!(matches!(
        client.revision("rev_doesnotexist").await,
        Err(WorkspaceError::RevisionMissing(_))
    ));

    // Also test entity transform helper via HTTP endpoint.
    let new_tf = TransformDoc {
        position: [2.5, orig_player_pos[1], -1.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
    };
    let tf_out = client
        .set_entity_transform(None, "player", new_tf, "human", "Move player")
        .await
        .expect("set transform");
    let _ = ws_client.next_event().await;
    let moved = client.scene(None).await.expect("scene after move");
    assert_eq!(
        moved.scene.entity("player").unwrap().transform.position,
        new_tf.position
    );

    // Add + component + delete endpoints round-trip cleanly.
    let prop = EntityDoc::new("test_prop", "Test Prop").with_position([3.0, 0.5, 0.0]);
    let _ = client
        .entity_add(None, &prop, "agent", Some("Add prop"))
        .await
        .expect("entity add");
    let _ = ws_client.next_event().await;
    let _ = client
        .entity_set_component(
            None,
            "test_prop",
            "collider",
            json!({ "shape": "box", "size": [1.0, 1.0, 1.0] }),
            "agent",
            None,
        )
        .await
        .expect("set component");
    let _ = ws_client.next_event().await;
    let _ = client
        .entity_delete(None, "test_prop", "agent", None)
        .await
        .expect("entity delete");
    let _ = ws_client.next_event().await;

    // Revert transform revision, then revert rename revision.
    let rev_tf = client
        .revert(&tf_out.revision_id, "human")
        .await
        .expect("revert transform");
    match ws_client.next_event().await {
        WorkspaceEvent::RevisionCommitted {
            revision_id,
            action,
            ..
        } => {
            assert_eq!(revision_id, rev_tf.revision_id);
            assert_eq!(action, "revert");
        }
        other => panic!("expected revert RevisionCommitted, got {other:?}"),
    }

    let rev_rename = client
        .revert(&patch_out.revision_id, "human")
        .await
        .expect("revert rename");
    match ws_client.next_event().await {
        WorkspaceEvent::RevisionCommitted {
            revision_id,
            action,
            ..
        } => {
            assert_eq!(revision_id, rev_rename.revision_id);
            assert_eq!(action, "revert");
        }
        other => panic!("expected revert RevisionCommitted, got {other:?}"),
    }

    let restored = client.scene(None).await.expect("restored scene");
    assert_eq!(restored.scene.meta.name, orig_name);
    assert_eq!(
        restored.scene.entity("player").unwrap().transform.position,
        orig_player_pos
    );

    let activity = client.activity(10).await.expect("activity");
    assert!(!activity.entries.is_empty());

    // Local Workspace helper read_activity_records returns newest-first records.
    let ws = Workspace::open(proj.path()).expect("open workspace");
    let records = ws.read_activity_records(3).expect("activity records");
    assert_eq!(records.len(), 3);
    assert_eq!(records[0].revision_id, rev_rename.revision_id);

    handle.shutdown();
    handle.wait().await;
}

#[tokio::test]
async fn notes_append_broadcasts_over_ws() {
    let proj = TempProject::create("notes");
    let handle = start_workspace_service(proj.path().clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start service");
    let client = WorkspaceServiceClient::from_url(handle.discovery.http_url.clone());
    let mut ws_client = TestWsClient::connect(&handle.discovery.ws_url).await;

    let entry = client
        .append_note("human", "Check lighting on east wall")
        .await
        .expect("append note");
    assert_eq!(entry.actor, "human");
    assert_eq!(entry.note, "Check lighting on east wall");

    match ws_client.next_event().await {
        WorkspaceEvent::NoteAppended { entry: ev_entry } => {
            assert_eq!(ev_entry.seq, entry.seq);
            assert_eq!(ev_entry.actor, "human");
            assert_eq!(ev_entry.note, "Check lighting on east wall");
        }
        other => panic!("expected NoteAppended, got {other:?}"),
    }

    let notes = client.notes(10).await.expect("list notes");
    assert_eq!(notes.entries.len(), 1);
    assert_eq!(notes.entries[0].note, "Check lighting on east wall");

    handle.shutdown();
    handle.wait().await;
}
