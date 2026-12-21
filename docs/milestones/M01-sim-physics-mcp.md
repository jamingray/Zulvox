# Milestone 1 (`v0.1.0`) — Deterministic 3D+2D Sim, Physics, Query API & Core MCP

## Deliverables
- `crates/zulvox-physics`: unified `rapier3d` + `rapier2d` backend (`enhanced-determinism`, `serde-serialize`), rigidbodies, sensors/triggers, 3D & 2D character controllers, raycasts, overlaps.
- `crates/zulvox-sim`: deterministic `World` (`BTreeMap`), configurable `meta.tickRate` (`1..=240` Hz), `prev_transform`/`transform`, ChaCha8 RNG, `InputState`/`InputLog`, `EventBus`, `GoalTracker`, `WorldSnapshot`/`restore`, per-subsystem SHA-256 `StateDigest`.
- `crates/zulvox-workspace`: `.zulvox/` immutable revisions, atomic scene patches, JSONL journal, `revert`, cross-session project `notes`.
- `crates/zulvox-query`: loopback-only `axum` HTTP/WS Query API v1, `zulvox-ready` handshake, session/nonce guard, frame/state stamps.
- `crates/zulvox-runtime`: `--headless --serve`, `--parent-pipe`, `--self-test`, `replay verify`.
- `crates/zulvox-mcp`: native `rmcp` `stdio` server (28 core tools + on-demand `replay` toolset + 3 `zulvox://` resources + worker supervisor with `CREATE_NO_WINDOW`).
- 4 benchmark projects under `benchmarks/`: `physics-drop-3d`, `physics-drop-2d`, `goal-walk-3d`, `goal-walk-2d`.

## Exit Gate
- 600-tick determinism & snapshot/restore digest equivalence on 3D & 2D physics drops, including non-60 Hz tick rates (30 Hz and 120 Hz).
- 4 parallel headless workers against the same project with zero port/lock conflicts and clean exit.
- All 4 benchmarks pass `--self-test`, and saved replays pass `zulvox replay verify`.
- End-to-end stdio MCP test spawns `zulvox-mcp`, drives 3D + 2D project creation, entity edits, `critic.check`, `play.start`/`play.step`/`play.query`, goal reach, `revert`, `tools.enable(["replay"])`, and clean shutdown.
- `cargo fmt`, `clippy -D warnings`, `cargo test --workspace` pass; tagged `v0.1.0`.
