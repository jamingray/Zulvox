//! Non-blocking background texture streaming queue (`v2.5.0`, `GAP-P3`).
//!
//! Offloads disk I/O and PNG/JPEG/WebP/KTX2 decoding onto worker threads so the render thread
//! keeps a steady frame cadence and only uploads completed mip payloads within a per-frame budget.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::ktx2::{Ktx2Image, is_ktx2_bytes, is_ktx2_path, parse_ktx2};

/// Decoded texture payload returned from a streaming worker thread.
#[derive(Debug)]
pub enum DecodedTexturePayload {
    Rgba8 {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        srgb: bool,
    },
    Ktx2(Ktx2Image),
}

/// Completed texture load job ready for GPU upload.
#[derive(Debug)]
pub struct CompletedTexture {
    pub key: String,
    pub project_generation: u64,
    pub scene_generation: u64,
    pub dependency_revision: u64,
    pub payload: Result<DecodedTexturePayload, String>,
}

/// Snapshot of async texture streaming queue counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamingStats {
    pub pending: usize,
    pub completed: usize,
    pub failed: usize,
}

struct StreamRequest {
    key: String,
    path: PathBuf,
    srgb: bool,
    project_generation: u64,
    scene_generation: u64,
    dependency_revision: u64,
}

/// Bounded worker-pool queue for off-thread texture disk reads and decoding.
pub struct AssetStreamQueue {
    req_tx: Option<Sender<StreamRequest>>,
    done_rx: Receiver<CompletedTexture>,
    in_flight: HashSet<(String, u64, u64, u64)>,
    active_jobs: usize,
    completed_count: usize,
    failed_count: usize,
    workers: Vec<thread::JoinHandle<()>>,
}

impl AssetStreamQueue {
    /// Creates a streaming queue backed by `worker_threads` background workers (clamped to `1..=8`).
    pub fn new(worker_threads: usize) -> Self {
        let count = worker_threads.clamp(1, 8);
        let (req_tx, req_rx) = mpsc::channel::<StreamRequest>();
        let (done_tx, done_rx) = mpsc::channel::<CompletedTexture>();
        let req_rx = Arc::new(Mutex::new(req_rx));
        let mut workers = Vec::with_capacity(count);

        for i in 0..count {
            let rx = Arc::clone(&req_rx);
            let tx = done_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("zulvox-asset-stream-{i}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let guard = match rx.lock() {
                                Ok(g) => g,
                                Err(_) => break,
                            };
                            guard.recv()
                        };
                        let Ok(req) = job else {
                            break;
                        };
                        let payload = load_and_decode_texture(&req.path, req.srgb);
                        let _ = tx.send(CompletedTexture {
                            key: req.key,
                            project_generation: req.project_generation,
                            scene_generation: req.scene_generation,
                            dependency_revision: req.dependency_revision,
                            payload,
                        });
                    }
                })
                .expect("spawn asset stream worker");
            workers.push(handle);
        }

        Self {
            req_tx: Some(req_tx),
            done_rx,
            in_flight: HashSet::new(),
            active_jobs: 0,
            completed_count: 0,
            failed_count: 0,
            workers,
        }
    }

    /// Enqueues a texture read+decode request if `key` is not already in flight.
    /// Returns `true` if newly queued.
    pub fn request_texture(&mut self, key: impl Into<String>, path: PathBuf, srgb: bool) -> bool {
        self.request_texture_tagged(key, path, srgb, 0, 0, 0)
    }

    /// Enqueues a generation- and revision-tagged texture read+decode request if not already in flight.
    /// Returns `true` if newly queued.
    pub fn request_texture_tagged(
        &mut self,
        key: impl Into<String>,
        path: PathBuf,
        srgb: bool,
        project_generation: u64,
        scene_generation: u64,
        dependency_revision: u64,
    ) -> bool {
        let key = key.into();
        let tag = (
            key.clone(),
            project_generation,
            scene_generation,
            dependency_revision,
        );
        if self.in_flight.contains(&tag) {
            return false;
        }
        let Some(ref tx) = self.req_tx else {
            return false;
        };
        self.in_flight.insert(tag.clone());
        self.active_jobs += 1;
        if tx
            .send(StreamRequest {
                key,
                path,
                srgb,
                project_generation,
                scene_generation,
                dependency_revision,
            })
            .is_err()
        {
            self.in_flight.remove(&tag);
            self.active_jobs = self.active_jobs.saturating_sub(1);
            return false;
        }
        true
    }

    /// Removes in-flight tracking entries older than `min_project_gen` so superseded project
    /// loads never block fresh requests.
    pub fn cancel_stale(&mut self, min_project_gen: u64) {
        self.in_flight
            .retain(|(_, pgen, _, _)| *pgen >= min_project_gen);
    }

    /// Clears all in-flight tracking entries so subsequent requests for the same key or path
    /// are never blocked by superseded jobs.
    pub fn invalidate_in_flight(&mut self) {
        self.in_flight.clear();
    }

    /// Drains up to `budget` completed texture payloads without blocking.
    pub fn poll_ready(&mut self, budget: usize) -> Vec<CompletedTexture> {
        let mut out = Vec::new();
        for _ in 0..budget {
            match self.done_rx.try_recv() {
                Ok(item) => {
                    self.record_completed(&item);
                    out.push(item);
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
        out
    }

    /// Blocks until every currently queued or in-flight request completes and returns them all.
    pub fn drain_blocking(&mut self) -> Vec<CompletedTexture> {
        let mut out = Vec::new();
        while self.active_jobs > 0 || !self.in_flight.is_empty() {
            match self.done_rx.recv() {
                Ok(item) => {
                    self.record_completed(&item);
                    out.push(item);
                }
                Err(_) => break,
            }
        }
        while let Ok(item) = self.done_rx.try_recv() {
            self.record_completed(&item);
            out.push(item);
        }
        out
    }

    fn record_completed(&mut self, item: &CompletedTexture) {
        self.in_flight.remove(&(
            item.key.clone(),
            item.project_generation,
            item.scene_generation,
            item.dependency_revision,
        ));
        self.active_jobs = self.active_jobs.saturating_sub(1);
        if item.payload.is_ok() {
            self.completed_count += 1;
        } else {
            self.failed_count += 1;
        }
    }

    pub fn stats(&self) -> StreamingStats {
        StreamingStats {
            pending: self.active_jobs,
            completed: self.completed_count,
            failed: self.failed_count,
        }
    }

    pub fn is_in_flight(&self, key: &str) -> bool {
        self.in_flight.iter().any(|(k, _, _, _)| k == key)
    }

    pub fn is_in_flight_tagged(
        &self,
        key: &str,
        project_generation: u64,
        scene_generation: u64,
        dependency_revision: u64,
    ) -> bool {
        self.in_flight.contains(&(
            key.to_string(),
            project_generation,
            scene_generation,
            dependency_revision,
        ))
    }
}

impl Default for AssetStreamQueue {
    fn default() -> Self {
        Self::new(2)
    }
}

impl Drop for AssetStreamQueue {
    fn drop(&mut self) {
        self.req_tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn load_and_decode_texture(path: &PathBuf, srgb: bool) -> Result<DecodedTexturePayload, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if is_ktx2_path(path) || is_ktx2_bytes(&bytes) {
        let img = parse_ktx2(&bytes)?;
        return Ok(DecodedTexturePayload::Ktx2(img));
    }
    let rgba_img = image::load_from_memory(&bytes)
        .map_err(|e| format!("failed to decode {}: {e}", path.display()))?
        .to_rgba8();
    let (width, height) = rgba_img.dimensions();
    Ok(DecodedTexturePayload::Rgba8 {
        width,
        height,
        rgba: rgba_img.into_raw(),
        srgb,
    })
}
