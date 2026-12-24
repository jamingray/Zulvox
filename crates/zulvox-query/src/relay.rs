//! WebSocket room relay server for browser WebGPU & native remote peers (`v3.4.0`, `GAP-N2`).
//!
//! Serves:
//! - `GET /health` -> `{ "ok": true, "rooms": N, "peers": M }`
//! - `GET /ws/relay/{room}` -> relays binary (`ZVNP`) and text (`SnapshotChunk`/JSON) frames to all
//!   other connected peers in the same room and cleans up empty rooms automatically.

use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Json;
use axum::Router;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::response::IntoResponse;
use axum::routing::get;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, mpsc, watch};

use crate::QueryError;

type RoomMap = BTreeMap<String, BTreeMap<u64, mpsc::UnboundedSender<Message>>>;

#[derive(Clone)]
struct RelayState {
    rooms: Arc<Mutex<RoomMap>>,
    next_peer_id: Arc<AtomicU64>,
}

/// Handle to a running WebSocket room relay server.
pub struct RunningWsRelay {
    pub bind_addr: SocketAddr,
    pub health_url: String,
    pub ws_base_url: String,
    shutdown_tx: watch::Sender<bool>,
    handle: tokio::task::JoinHandle<()>,
}

impl RunningWsRelay {
    pub fn trigger_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    pub async fn wait(self) {
        let _ = self.handle.await;
    }
}

/// Starts the WebSocket relay server on `bind_ip:port`.
pub async fn start_ws_relay_server(
    bind_ip: IpAddr,
    port: u16,
) -> Result<RunningWsRelay, QueryError> {
    let listener = TcpListener::bind(SocketAddr::new(bind_ip, port)).await?;
    let bind_addr = listener.local_addr()?;
    let host_disp = match bind_addr.ip() {
        IpAddr::V6(ip) => format!("[{ip}]:{}", bind_addr.port()),
        IpAddr::V4(ip) => format!("{ip}:{}", bind_addr.port()),
    };
    let health_url = format!("http://{host_disp}/health");
    let ws_base_url = format!("ws://{host_disp}/ws/relay");

    let state = RelayState {
        rooms: Arc::new(Mutex::new(BTreeMap::new())),
        next_peer_id: Arc::new(AtomicU64::new(1)),
    };
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    let router = Router::new()
        .route("/health", get(get_health))
        .route("/ws/relay/{room}", get(get_ws_relay))
        .with_state(state);

    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                while !*shutdown_rx.borrow() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
    });

    Ok(RunningWsRelay {
        bind_addr,
        health_url,
        ws_base_url,
        shutdown_tx,
        handle,
    })
}

async fn get_health(State(state): State<RelayState>) -> Json<Value> {
    let rooms = state.rooms.lock().await;
    let room_count = rooms.len();
    let peer_count: usize = rooms.values().map(BTreeMap::len).sum();
    Json(json!({
        "ok": true,
        "rooms": room_count,
        "peers": peer_count,
    }))
}

async fn get_ws_relay(
    Path(room): Path<String>,
    State(state): State<RelayState>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_relay_socket(state, room, socket))
}

async fn handle_relay_socket(state: RelayState, room: String, mut socket: WebSocket) {
    let peer_id = state.next_peer_id.fetch_add(1, Ordering::Relaxed);
    let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
    {
        let mut rooms = state.rooms.lock().await;
        rooms.entry(room.clone()).or_default().insert(peer_id, tx);
    }

    loop {
        tokio::select! {
            outbound = rx.recv() => {
                match outbound {
                    Some(msg) => {
                        if socket.send(msg).await.is_err() {
                            break;
                        }
                    }
                    None => break,
                }
            }
            inbound = socket.recv() => {
                match inbound {
                    Some(Ok(Message::Binary(data))) => {
                        broadcast_to_room(&state, &room, peer_id, Message::Binary(data)).await;
                    }
                    Some(Ok(Message::Text(text))) => {
                        broadcast_to_room(&state, &room, peer_id, Message::Text(text)).await;
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        let _ = socket.send(Message::Pong(payload)).await;
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                }
            }
        }
    }

    let mut rooms = state.rooms.lock().await;
    if let Some(members) = rooms.get_mut(&room) {
        members.remove(&peer_id);
        if members.is_empty() {
            rooms.remove(&room);
        }
    }
}

async fn broadcast_to_room(state: &RelayState, room: &str, sender_id: u64, msg: Message) {
    let targets: Vec<mpsc::UnboundedSender<Message>> = {
        let rooms = state.rooms.lock().await;
        rooms
            .get(room)
            .map(|members| {
                members
                    .iter()
                    .filter(|(id, _)| **id != sender_id)
                    .map(|(_, tx)| tx.clone())
                    .collect()
            })
            .unwrap_or_default()
    };
    for tx in targets {
        let _ = tx.send(msg.clone());
    }
}
