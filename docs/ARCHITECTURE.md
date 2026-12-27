# Zulvox Architecture

This document defines the living system architecture, crate boundaries, process topology, and core invariants for **Zulvox** (an AI-first, general-purpose 3D mesh + 2D game engine in Rust).

## 1. System Topology

```mermaid
flowchart TD
    Agent["AI Coding Agents (Claude Code / Antigravity / Cursor / Codex)"]
    Human["Human Supervisor (Play Window -> Native egui Editor)"]

    MCP["zulvox-mcp (stdio / Streamable HTTP, Progressive Toolsets)"]
    WS["zulvox-workspace (Revisions, Atomic Patches, Activity Feed, Revert)"]
    Critic["zulvox-critic (Static Rules, UI Critic, Goal Playtester)"]

    W1["Headless Worker #1 (zulvox run --serve --headless)"]
    W2["Offscreen GPU Worker #2 (zulvox run --serve --offscreen)"]
    Win["Human Play / Editor Process (zulvox-editor / zulvox run --window)"]

    Core["Shared Engine Core: zulvox-sim + zulvox-physics + zulvox-script + zulvox-render + zulvox-ui + zulvox-audio + zulvox-nav + zulvox-profiler"]
    Contract["zulvox-contract (Single Source of Truth: Manifest, Scene, Components, Rule Codes, JSON Schema)"]

    Agent <-->|"MCP JSON-RPC"| MCP
    MCP --> WS
    MCP --> Critic
    MCP <-->|"Loopback HTTP/WS Query API (Session + Nonce)"| W1
    MCP <-->|"Loopback HTTP/WS Query API (PNG + /inspect)"| W2
    Human <--> Win
    Win <-->|"Service Link (Journal, Builds, Presence)"| WS
    W1 --- Core
    W2 --- Core
    Win --- Core
    Core --- Contract
    Critic --- Contract
    MCP --- Contract
    WS --- Contract
```

## 2. Coordinate System & Units

- **3D (`space: "3d"`):** Right-handed coordinate system, `+X` right, `+Y` up, `-Z` forward. Distances in **metres**, angles in **radians** (unless a field name explicitly ends in `Deg`).
- **2D (`space: "2d"`):** Planar `XY` world (`+X` right, `+Y` up); `Z` represents depth/sort order (`sortLayer` + `order` on sprites/tilemaps). `pixelsPerUnit` maps sprite/tile pixels to world metres.
- **Rotations:** Always unit quaternions `[x, y, z, w]` in JSON and runtime APIs.
- **Positions:** Always `[x, y, z]` arrays (never `{x, y, z}` objects) to minimize token overhead and keep wire formats uniform across 3D and 2D.

## 3. Crate Dependency DAG

```text
zulvox-contract       (zero engine/IO runtime deps; serde, schemars, json-patch, glam)
├── zulvox-critic     (static rules [M0], UI critic & playtester [M4])
├── zulvox-workspace  (immutable revisions, atomic patches, journal, revert [M1]; daemon [M6])
├── zulvox-anim       (glTF skinning, anim graphs, 2-bone IK [M5/v2.3])
├── zulvox-terrain    (heightfield ops & 4-layer splat weights [M5/v3.3])
├── zulvox-vfx        (deterministic particle & ribbon trail sim [M5/v2.6])
├── zulvox-procgen    (seeded mesh, rigged char, texture, room, OBJ/FBX helpers [M4+])
├── zulvox-physics    (rapier3d + rapier2d enhanced-determinism [M1])
│   └── zulvox-sim    (deterministic World, RNG, Clock, InputLog, Snapshot, Digest [M1])
│       ├── zulvox-script   (TypeScript + rquickjs sandbox [M2])
│       ├── zulvox-render   (wgpu 3D PBR + 2D sprite/tilemap + /inspect [M3])
│       ├── zulvox-ui       (canonical UI Tree IR + taffy + wgpu [M4]; TSX/CSS [M6])
│       ├── zulvox-audio    (spatial mixer + DSP + adaptive music + synth [M4/v2.5])
│       ├── zulvox-nav      (3D layered grid + 2D grid + NPC AI [M5])
│       ├── zulvox-playtest (headless goal playtester & selftest runner [M4/M8])
│       ├── zulvox-profiler (ring buffer, /profile/why, Perfetto export [M7])
│       ├── zulvox-net      (deterministic rollback, LAN lobby, late-join sync [v1.9/v3.4])
│       └── zulvox-query    (loopback axum HTTP/WS Query API + WS relay [M1/v3.4])
├── zulvox-runtime    (zulvox CLI: project init, validate, docgen, run, self-test, replay [M0+])
├── zulvox-player     (standalone .zpak player; headless --no-default-features [M8])
├── zulvox-mcp        (zulvox-mcp rmcp stdio/HTTP MCP server + worker supervisor [M1+])
├── zulvox-editor     (native egui + wgpu Supervisor Editor [M6+])
└── zulvox-export     (Windows, Linux, macOS, Android, iOS, WebGPU/WASM packager [M8/v2.0+])
```

Graphics and windowing crates (`wgpu`, `winit`, `egui`) are strictly isolated inside `zulvox-render` and `zulvox-editor`. Core contract, critic, simulation, physics, workspace, and MCP crates compile cleanly headless with zero GPU dependencies.

## 4. Core Architectural Invariants

1. **Single Source of Truth:** All manifest/scene/component schemas, rule codes, and `explain.*` metadata live in `zulvox-contract`. `zulvox docgen` regenerates `docs/for-ai/zulvox-for-ai.md` from Rust metadata so docs never drift.
2. **Stable String IDs:** Entities are identified across JSON, scripts, Query API, and MCP strictly by stable string `id`s — never raw slot indices or generation counters.
3. **Decoupled Simulation Tick vs. Render Framerate:** Simulation steps at a configurable fixed tick rate (`meta.tickRate` in `1..=240` Hz, default `60` Hz). Rendering (M3+) is completely unlocked (60/120/144/240+ FPS, configurable `presentMode: vsync | mailbox | immediate` and optional `fpsCap`) and smoothly interpolates between `prev_transform` and `transform`.
4. **Strict Determinism:**
   - All simulation storage uses `BTreeMap` / `BTreeSet` / sorted `Vec` — never `HashMap` / `HashSet` iteration in `zulvox-sim` or `zulvox-physics`.
   - `rapier3d` and `rapier2d` are always built with `enhanced-determinism` and `serde-serialize`.
   - RNG draws come from ChaCha8 derived from `(world_seed, stream_id, tick, draw_index)`.
   - Non-finite floats (`NaN` / `±Inf`) are scrubbed at boundaries and counted; `-0.0` is canonicalized to `+0.0` before hashing.
   - `World::digest()` produces per-subsystem SHA-256 hashes (`overall`, `transforms`, `physics`, `goals`, `scripts`).
5. **Progressive MCP Toolset Disclosure:** Default MCP tool list stays lean (≤40 core tools). Domain tools live behind `tools.enable` toolsets with documented token budgets.
6. **Protocol Cleanliness on Stdio:** Both `zulvox run --serve` (`zulvox-ready` handshake on stdout) and `zulvox-mcp` (MCP JSON-RPC on stdout) send ALL logs exclusively to `stderr`.
7. **Deterministic Multiplayer & Local Split-Screen (`v1.9.0`–`v3.4.0`):** `zulvox-net` provides UDP deterministic rollback multiplayer over `WorldSnapshot` + `StateDigest` desync checks, local 2–4P split-screen (`2h`/`2v`/`3`/`4g`), UDP LAN discovery, chunked late-join snapshot sync, read-only spectators, and a pure-Rust WebSocket room relay (`zulvox net relay`) for browser WebGPU clients.
