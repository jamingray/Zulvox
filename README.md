# Zulvox

**Zulvox** is an AI-first, general-purpose **3D mesh + 2D game engine** written in Rust and engineered from the ground up so autonomous AI coding agents can **author, validate, build, playtest, visually inspect, profile, and fix** games over a native **Model Context Protocol (MCP)** server — while keeping humans in full supervisory control.

## Core Design Principles

- **Interleaved 3D + 2D from Milestone 1:** One canonical scene and component contract supports 3D glTF meshes, lights, perspective cameras, and 3D physics alongside 2D sprites, tilemaps, orthographic pixel-snapped cameras, and 2D physics.
- **Strict Determinism, Unlocked Rendering:** Simulation runs on a configurable fixed tick rate (`meta.tickRate`, `1..=240` Hz, default `60` Hz) with deterministic ordering, seeded ChaCha8 RNG, Rapier `enhanced-determinism`, full snapshot/restore, and per-subsystem SHA-256 `StateDigest` hashing. Rendering (M3+) is completely decoupled and unlocked (60/120/144/240+ FPS) via `prev_transform` → `transform` interpolation.
- **Single Source of Truth (`zulvox-contract`):** Project manifests, scene schemas, components, validation rule codes, and AI reference docs are derived from Rust types in `zulvox-contract`.
- **Decoupled Multi-Process MCP Topology:** `zulvox-mcp` (`stdio`) coordinates revisioned edits and isolated ephemeral headless engine workers over a frame/state-stamped loopback HTTP/WS Query API (`zulvox-query`) with session/nonce guards and progressive toolset disclosure.

## Quick Start (`v1.7.0` CLI, Editor, Exporter & MCP)

```powershell
cargo test --workspace
cargo run -p zulvox-runtime -- project init .\my-game-3d --template 3d-starter
cargo run -p zulvox-runtime -- validate .\my-game-3d --json
cargo run -p zulvox-runtime -- build .\benchmarks\key-door-3d --require-tsc --json
cargo run -p zulvox-runtime -- run .\benchmarks\key-door-3d --headless --self-test solve --save-replay .\run.zreplay.json
cargo run -p zulvox-runtime -- replay verify .\benchmarks\key-door-3d .\run.zreplay.json
cargo run -p zulvox-runtime -- run .\benchmarks\key-door-2d --offscreen --self-test solve --screenshot .\kd2d.png
cargo run -p zulvox-runtime -- run .\benchmarks\tilemap-2d --offscreen --self-test smoke --screenshot .\tilemap.png
cargo run -p zulvox-runtime -- run .\benchmarks\key-door-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- ui-check .\benchmarks\dungeon-hud-3d --json
cargo run -p zulvox-runtime -- playtest .\benchmarks\dungeon-hud-3d --seed 7 --json
cargo run -p zulvox-runtime -- synth .\pickup.wav --preset pickup --seed 1
cargo run -p zulvox-runtime -- procgen mesh arch .\arch.glb --seed 1 --scale 1.65,1.5,1.2 --color "#64748b"
cargo run -p zulvox-runtime -- procgen texture dungeon-tileset .\tiles.png --seed 1
cargo run -p zulvox-runtime -- procgen room 3d .\room.json --width 16 --depth 16 --seed 1 --obstacles 4
cargo run -p zulvox-runtime -- run .\benchmarks\dungeon-hud-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- run .\benchmarks\platformer-hud-2d --window --present-mode mailbox
cargo run -p zulvox-runtime -- feel .\benchmarks\highland-quest-3d --json
cargo run -p zulvox-runtime -- nav-path .\benchmarks\highland-quest-3d --from 0,0.5,6 --to 0,1.5,-9 --json
cargo run -p zulvox-runtime -- nav-path .\benchmarks\patrol-maze-2d --from -6,0,0 --to 6,0,0 --json
cargo run -p zulvox-runtime -- procgen rigged-character .\hero_rigged.glb --style hero --seed 0
cargo run -p zulvox-runtime -- run .\benchmarks\highland-quest-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- run .\benchmarks\patrol-maze-2d --window --present-mode mailbox
cargo run -p zulvox-runtime -- ui compile .\benchmarks\dungeon-hud-3d\ui\hud.tsx --css .\benchmarks\dungeon-hud-3d\ui\hud.css --check
cargo run -p zulvox-runtime -- workspace serve .\benchmarks\highland-quest-3d --port 0
cargo run -p zulvox-runtime -- edit .\benchmarks\highland-quest-3d --width 1280 --height 720
.\target\debug\zulvox-editor.exe .\benchmarks\patrol-maze-2d --width 1280 --height 720
.\target\debug\zulvox-editor.exe .\benchmarks\pbr-shadows-gallery-3d --select far_fill --inspector-tab entity --bottom-tab assets
.\target\debug\zulvox-editor.exe .\benchmarks\hd-coastal-sanctuary-3d --inspector-tab environment
.\target\debug\zulvox-editor.exe .\benchmarks\shader-sanctum-3d --bottom-tab code --open-file assets/shaders/crystal_pulse.shader.wgsl
.\target\debug\zulvox-editor.exe .\benchmarks\dxr-rtx-showcase-3d --inspector-tab graphics
cargo run -p zulvox-runtime -- profile .\benchmarks\shader-sanctum-3d --frames 120 --why --trace .\trace.json
cargo run -p zulvox-runtime -- profile-diff .\before.json .\after.json --json
cargo run -p zulvox-runtime -- shader check .\benchmarks\shader-sanctum-3d\assets\shaders\crystal_pulse.shader.wgsl
cargo run -p zulvox-runtime -- prefab list .\benchmarks\shader-sanctum-3d
cargo run -p zulvox-runtime -- strings check .\benchmarks\shader-sanctum-3d
cargo run -p zulvox-runtime -- export .\benchmarks\shader-sanctum-3d --target windows --out .\dist\sanctum-win --profile release
cargo run -p zulvox-runtime -- export .\benchmarks\shader-sanctum-3d --target web --out .\dist\sanctum-web
cargo run -p zulvox-runtime -- export-verify .\dist\sanctum-web --json
cargo run -p zulvox-runtime -- export-matrix --out .\dist\matrix --targets windows,linux,web --profile release
cargo run -p zulvox-runtime -- contract-freeze --check .\docs\contract\v1.6.0-freeze.json
cargo run -p zulvox-runtime -- graphics-info --json
cargo run -p zulvox-runtime -- validate .\benchmarks\dxr-rtx-showcase-3d --json
cargo run -p zulvox-runtime -- run .\benchmarks\dxr-rtx-showcase-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- run .\benchmarks\dxr-rtx-showcase-3d --window --ray-tracing path_tracing
cargo run -p zulvox-runtime -- run .\benchmarks\dxr-rtx-showcase-3d --offscreen --ray-tracing path_tracing --pt-frames 16 --screenshot .\pt-svgf.png
cargo run -p zulvox-runtime -- run .\benchmarks\dxr-rtx-showcase-3d --window --graphics-preset low
cargo run -p zulvox-runtime -- run .\benchmarks\dxr-rtx-showcase-3d --window --settings-overlay
cargo run -p zulvox-runtime -- validate .\benchmarks\custom-graphics-ui-3d --json
cargo run -p zulvox-runtime -- run .\benchmarks\custom-graphics-ui-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- validate .\benchmarks\pbr-shadows-gallery-3d --json
cargo run -p zulvox-runtime -- run .\benchmarks\pbr-shadows-gallery-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- validate .\benchmarks\ibl-chrome-atelier-3d --json
cargo run -p zulvox-runtime -- run .\benchmarks\ibl-chrome-atelier-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- validate .\benchmarks\hd-coastal-sanctuary-3d --json
cargo run -p zulvox-runtime -- run .\benchmarks\hd-coastal-sanctuary-3d --window --present-mode mailbox
cargo run -p zulvox-runtime -- assets hooks .\games\citadel-of-sparks-3d --json
cargo run -p zulvox-runtime -- playtest .\games\citadel-of-sparks-3d --seed 7 --json
cargo run -p zulvox-runtime -- playtest .\games\neon-courier-2d --seed 11 --json
cargo run -p zulvox-runtime -- docgen --out .\docs\for-ai\zulvox-for-ai.md
```

### Registering `zulvox-mcp` (Antigravity, Claude, Cursor, Codex)

Build release binaries (`cargo build --release -p zulvox-player -p zulvox-mcp -p zulvox-runtime`) and install non-destructively (adds `mcpServers.zulvox` and, for Antigravity, the canonical `SKILL.md` skill):

```powershell
.\target\release\zulvox-mcp.exe install --client antigravity --dry-run
.\target\release\zulvox-mcp.exe install --client antigravity
# Or run Streamable HTTP MCP (MCP 2025-03-26, loopback default):
.\target\release\zulvox-mcp.exe serve --http --port 7777
```

Keep `zulvox.exe` and `zulvox-player.exe` alongside `zulvox-mcp.exe` so ephemeral headless/offscreen workers and standalone Windows exports resolve automatically. When `zulvox-editor.exe` or `zulvox workspace serve` is running, `zulvox-mcp` auto-discovers `.zulvox/service.json` and reports live `mcp-agent` presence. Zulvox exposes **32 default core tools** and **84 total tools** across 18 on-demand toolsets via `tools.enable(...)`: `replay`, `scripts`, `view`, `ui`, `audio`, `procgen`, `critic`, `anim`, `nav`, `terrain`, `vfx`, `workspace`, `profile`, `shader`, `prefab`, `persistence`, `export`, and `asset_gen` (`assets.hooks_status`, `assets.hooks_configure`, `assets.generate`), plus `zulvox://docs/for-ai`, `zulvox://docs/api.d.ts`, `zulvox://docs/ui.d.ts`, and `zulvox://docs/shader-wgsl`. All logs go to `stderr`.

### Flagship Showcase Games (`v1.0.0`)

- [games/citadel-of-sparks-3d](games/citadel-of-sparks-3d) — 3D action-adventure/puzzle platformer (terrain, rigged `hero`/`guardian`, custom WGSL shaders, 4× prefabs, TS script, `@zulvox/ui` HUD, `en`/`es` strings, VFX, audio).
- [games/neon-courier-2d](games/neon-courier-2d) — 2D pixel-art top-down stealth heist (tilemap, patrolling drones, 4× prefabs, TS script, `@zulvox/ui` HUD, `en`/`es` strings, VFX, audio).

## Documentation

- [docs/CONTRACT_V1.md](docs/CONTRACT_V1.md) — `schemaVersion: 1` contract stability policy (`v1.0.0`–`v1.6.0` additive freeze snapshots in [docs/contract/](docs/contract/)).
- [docs/NVIDIA_STREAMLINE.md](docs/NVIDIA_STREAMLINE.md) — Opt-in `--features nvidia-streamline` Streamline 2.x SDK bridge & honest fallback guide.
- [docs/skills/zulvox/SKILL.md](docs/skills/zulvox/SKILL.md) — Canonical Antigravity `zulvox` skill guide.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, crate DAG, coordinate conventions, and invariants.
- [docs/ROADMAP.md](docs/ROADMAP.md) — Milestone exit-gate ledger (M0–M9) and **Known Limitations & Post-1.0 Backlog**.
- [docs/adr/](docs/adr/) — Architecture Decision Records (`0001`–`0005`).
- [docs/for-ai/zulvox-for-ai.md](docs/for-ai/zulvox-for-ai.md) — Auto-generated single-file AI reference.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
