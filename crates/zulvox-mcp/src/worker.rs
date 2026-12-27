use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore};

/// Maximum number of concurrent/pending tool or worker operations before returning `queue_full`.
pub const MAX_TOOL_QUEUE_DEPTH: usize = 64;

/// Default tick chunk size for long `play_step` / `step_many` operations.
pub const PLAY_STEP_CHUNK_TICKS: u64 = 120;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerHandshake {
    pub api_version: String,
    pub session_id: String,
    pub kind: String,
    pub nonce: String,
    pub http_url: String,
    pub ws_url: String,
    pub pid: u32,
}

struct WorkerProcess {
    child: Child,
    // Kept open so `--parent-pipe` closes cleanly on worker stop or MCP server crash.
    stdin_keepalive: Option<ChildStdin>,
}

struct WorkerQueueGuard {
    _permit: OwnedSemaphorePermit,
    pending: Arc<AtomicUsize>,
}

impl Drop for WorkerQueueGuard {
    fn drop(&mut self) {
        self.pending.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct ManagedWorker {
    pub handshake: WorkerHandshake,
    pub session_id: String,
    process: Mutex<Option<WorkerProcess>>,
    client: reqwest::Client,
    request_queue: Arc<Semaphore>,
    pending_requests: Arc<AtomicUsize>,
}

impl ManagedWorker {
    pub fn resolve_zulvox_bin() -> Result<PathBuf, String> {
        if let Ok(env_bin) = std::env::var("ZULVOX_BIN") {
            let p = PathBuf::from(env_bin);
            if p.is_file() {
                return Ok(p);
            }
        }
        let exe_name = if cfg!(windows) {
            "zulvox.exe"
        } else {
            "zulvox"
        };
        if let Ok(current) = std::env::current_exe()
            && let Some(dir) = current.parent()
        {
            let beside = dir.join(exe_name);
            if beside.is_file() {
                return Ok(beside);
            }
        }
        // Fallback: search PATH.
        Ok(PathBuf::from(exe_name))
    }

    pub fn spawn(
        scene_or_project: &Path,
        project_root: Option<&Path>,
        session_id: String,
        seed: u64,
        offscreen: bool,
    ) -> Result<Self, String> {
        let bin = Self::resolve_zulvox_bin()?;
        let mut cmd = Command::new(&bin);
        cmd.arg("run").arg(scene_or_project);
        if offscreen {
            cmd.arg("--offscreen");
        } else {
            cmd.arg("--headless");
        }
        cmd.arg("--serve")
            .arg("--port")
            .arg("0")
            .arg("--seed")
            .arg(seed.to_string())
            .arg("--session-id")
            .arg(&session_id)
            .arg("--session-kind")
            .arg("test")
            .arg("--parent-pipe");
        if let Some(root) = project_root {
            cmd.arg("--project-root").arg(root);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn zulvox worker ({}): {e}", bin.display()))?;

        let stdin_keepalive = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "worker stdout pipe missing".to_string())?;

        // Read strictly the first `zulvox-ready <JSON>` line from stdout.
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let handshake = loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("failed reading worker handshake: {e}"))?;
            if n == 0 {
                let _ = child.kill();
                return Err("worker exited before emitting zulvox-ready handshake".to_string());
            }
            if let Some(json_part) = line.trim().strip_prefix("zulvox-ready ") {
                let hs: WorkerHandshake = serde_json::from_str(json_part)
                    .map_err(|e| format!("invalid zulvox-ready JSON: {e}"))?;
                if hs.session_id != session_id {
                    let _ = child.kill();
                    return Err("worker handshake sessionId mismatch".to_string());
                }
                break hs;
            }
        };

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;

        Ok(Self {
            handshake,
            session_id,
            process: Mutex::new(Some(WorkerProcess {
                child,
                stdin_keepalive,
            })),
            client,
            request_queue: Arc::new(Semaphore::new(MAX_TOOL_QUEUE_DEPTH)),
            pending_requests: Arc::new(AtomicUsize::new(0)),
        })
    }

    #[cfg(test)]
    pub fn from_in_process_handshake(handshake: WorkerHandshake) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("HTTP client");
        Self {
            session_id: handshake.session_id.clone(),
            handshake,
            process: Mutex::new(None),
            client,
            request_queue: Arc::new(Semaphore::new(MAX_TOOL_QUEUE_DEPTH)),
            pending_requests: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn pending_queue_depth(&self) -> usize {
        self.pending_requests.load(Ordering::Acquire)
    }

    fn try_acquire_request_slot(&self) -> Result<WorkerQueueGuard, String> {
        let permit = self
            .request_queue
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                format!(
                    "queue_full: worker '{}' pending request queue full (max depth {})",
                    self.session_id, MAX_TOOL_QUEUE_DEPTH
                )
            })?;
        self.pending_requests.fetch_add(1, Ordering::AcqRel);
        Ok(WorkerQueueGuard {
            _permit: permit,
            pending: Arc::clone(&self.pending_requests),
        })
    }

    pub async fn current_tick(&self) -> Result<u64, String> {
        let val = self.request("GET", "/frame", None).await?;
        val.as_u64()
            .ok_or_else(|| format!("unexpected /frame response from worker: {val}"))
    }

    pub async fn check_ownership(
        &self,
        expected_session_id: Option<&str>,
        expected_tick: Option<u64>,
    ) -> Result<(), (&'static str, String)> {
        if let Some(expected_sid) = expected_session_id
            && expected_sid != self.session_id
        {
            return Err((
                "session_mismatch",
                format!(
                    "expected session '{expected_sid}', active worker session is '{}'",
                    self.session_id
                ),
            ));
        }
        if let Some(exp_tick) = expected_tick {
            let actual_tick = self.current_tick().await.map_err(|e| ("worker_error", e))?;
            if actual_tick != exp_tick {
                return Err((
                    "tick_mismatch",
                    format!("expected tick {exp_tick}, worker is at tick {actual_tick}"),
                ));
            }
        }
        Ok(())
    }

    pub async fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value, String> {
        let _guard = self.try_acquire_request_slot()?;
        let rel = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
        let url = format!("{}{rel}", self.handshake.http_url);
        let mut req = match method.to_ascii_uppercase().as_str() {
            "GET" => self.client.get(&url),
            "POST" => self.client.post(&url),
            other => return Err(format!("unsupported HTTP method '{other}'")),
        };
        req = req
            .header("x-zulvox-session", &self.session_id)
            .header("x-zulvox-nonce", &self.handshake.nonce);
        if let Some(b) = body {
            req = req.json(&b);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("worker request failed ({method} {rel}): {e}"))?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("failed reading worker response: {e}"))?;
        let val: Value =
            serde_json::from_str(&text).unwrap_or_else(|_| serde_json::json!({ "raw": text }));
        if !status.is_success() {
            return Err(format!("HTTP {}: {}", status.as_u16(), val));
        }
        Ok(val)
    }

    pub async fn stop(&self) {
        let _ = self
            .request("POST", "/shutdown", Some(serde_json::json!({})))
            .await;
        let mut proc_opt = self.process.lock().await;
        let Some(ref mut proc_guard) = *proc_opt else {
            return;
        };
        drop(proc_guard.stdin_keepalive.take());
        for _ in 0..20 {
            if let Ok(Some(_)) = proc_guard.child.try_wait() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let _ = proc_guard.child.kill();
        let _ = proc_guard.child.wait();
    }
}

impl Drop for ManagedWorker {
    fn drop(&mut self) {
        let Some(ref mut proc_guard) = *self.process.get_mut() else {
            return;
        };
        drop(proc_guard.stdin_keepalive.take());
        if let Ok(None) = proc_guard.child.try_wait() {
            let _ = proc_guard.child.kill();
            let _ = proc_guard.child.wait();
        }
    }
}
