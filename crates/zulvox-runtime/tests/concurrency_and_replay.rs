use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Duration;

use serde_json::{Value, json};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct SpawnedWorker {
    child: Child,
    stdin_pipe: Option<ChildStdin>,
    session_id: String,
    nonce: String,
    http_url: String,
}

fn spawn_worker(bench_path: &PathBuf, session_id: &str, seed: u64) -> SpawnedWorker {
    let bin = env!("CARGO_BIN_EXE_zulvox");
    let mut cmd = Command::new(bin);
    cmd.arg("run")
        .arg(bench_path)
        .arg("--headless")
        .arg("--serve")
        .arg("--port")
        .arg("0")
        .arg("--seed")
        .arg(seed.to_string())
        .arg("--session-id")
        .arg(session_id)
        .arg("--session-kind")
        .arg("test")
        .arg("--parent-pipe")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().expect("spawn worker");
    let stdin_pipe = child.stdin.take();
    let stdout = child.stdout.take().expect("worker stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let hs: Value = loop {
        line.clear();
        let n = reader.read_line(&mut line).expect("read handshake");
        assert!(n > 0, "worker {session_id} exited before zulvox-ready");
        if let Some(rest) = line.trim().strip_prefix("zulvox-ready ") {
            break serde_json::from_str(rest).expect("valid ready json");
        }
    };

    SpawnedWorker {
        child,
        stdin_pipe,
        session_id: session_id.to_string(),
        nonce: hs["nonce"].as_str().unwrap().to_string(),
        http_url: hs["httpUrl"].as_str().unwrap().to_string(),
    }
}

#[tokio::test]
async fn four_parallel_headless_workers_agree_and_exit_cleanly_on_pipe_drop() {
    let bench = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("goal-walk-3d");

    let mut workers: Vec<SpawnedWorker> = (0..4)
        .map(|i| spawn_worker(&bench, &format!("ses_par_{i}"), 42))
        .collect();

    let urls: BTreeSet<String> = workers.iter().map(|w| w.http_url.clone()).collect();
    assert_eq!(
        urls.len(),
        4,
        "all 4 workers must bind distinct ephemeral ports"
    );

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap();

    let mut digests = Vec::new();
    for w in &workers {
        let resp = client
            .post(format!("{}/step", w.http_url))
            .header("x-zulvox-session", &w.session_id)
            .header("x-zulvox-nonce", &w.nonce)
            .json(&json!({
                "ticks": 90,
                "inputs": [{ "action": "move", "axis": [0.0, 1.0], "frames": 90 }]
            }))
            .send()
            .await
            .expect("POST /step succeeds");
        assert!(resp.status().is_success());
        let val: Value = resp.json().await.unwrap();
        assert!(
            val["goalsReached"]
                .as_array()
                .unwrap()
                .iter()
                .any(|g| g == "finish")
        );
        digests.push(val["digest"]["overall"].as_str().unwrap().to_string());
    }

    assert!(
        digests.windows(2).all(|pair| pair[0] == pair[1]),
        "all 4 parallel workers must yield identical digests: {digests:?}"
    );

    // Drop stdin pipes — `--parent-pipe` must cause every worker to exit cleanly with zero orphans.
    for w in &mut workers {
        drop(w.stdin_pipe.take());
    }
    for w in &mut workers {
        let mut exited = false;
        for _ in 0..80 {
            if let Ok(Some(status)) = w.child.try_wait() {
                assert!(
                    status.success(),
                    "worker {} exited with {status}",
                    w.session_id
                );
                exited = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        if !exited {
            let _ = w.child.kill();
            let _ = w.child.wait();
            panic!("worker {} did not exit on --parent-pipe EOF", w.session_id);
        }
    }
}

#[test]
fn replay_save_and_verify_passes_for_3d_and_2d() {
    let bin = env!("CARGO_BIN_EXE_zulvox");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let tmp_dir = std::env::temp_dir().join(format!(
        "zulvox-replay-test-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    for bench in ["goal-walk-3d", "goal-walk-2d"] {
        let proj = root.join("benchmarks").join(bench);
        let replay_path = tmp_dir.join(format!("{bench}.zreplay.json"));

        let run_out = Command::new(bin)
            .arg("run")
            .arg(&proj)
            .arg("--headless")
            .arg("--seed")
            .arg("42")
            .arg("--self-test")
            .arg("reach-goal")
            .arg("--save-replay")
            .arg(&replay_path)
            .output()
            .expect("run self-test with save-replay");
        assert!(
            run_out.status.success(),
            "{bench} self-test failed: stdout={} stderr={}",
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        );
        assert!(replay_path.is_file(), "replay file created for {bench}");

        let verify_out = Command::new(bin)
            .arg("replay")
            .arg("verify")
            .arg(&proj)
            .arg(&replay_path)
            .output()
            .expect("run replay verify");
        assert!(
            verify_out.status.success(),
            "{bench} replay verify failed: stdout={} stderr={}",
            String::from_utf8_lossy(&verify_out.stdout),
            String::from_utf8_lossy(&verify_out.stderr)
        );
        let parsed: Value = serde_json::from_slice(&verify_out.stdout).expect("json verify output");
        assert_eq!(parsed["ok"], true, "{bench} verify result: {parsed}");
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
