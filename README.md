# Zulvox

**Zulvox** is an AI-first, general-purpose **3D mesh + 2D game engine** written in Rust and engineered from the ground up so autonomous AI coding agents can **author, validate, build, playtest, visually inspect, profile, and fix** games over a native **Model Context Protocol (MCP)** server — while keeping humans in full supervisory control.

## Core Design Principles

- **Interleaved 3D + 2D from Milestone 1:** One canonical scene and component contract supports 3D glTF meshes, lights, perspective cameras, and 3D physics alongside 2D sprites, tilemaps, orthographic pixel-snapped cameras, and 2D physics.
- **Strict Determinism, Unlocked Rendering:** Simulation runs on a configurable fixed tick rate (`meta.tickRate`, `1..=240` Hz, default `60` Hz) with deterministic ordering, seeded ChaCha8 RNG, Rapier `enhanced-determinism`, full snapshot/restore, and per-subsystem SHA-256 `StateDigest` hashing. Rendering (M3+) is completely decoupled and unlocked (60/120/144/240+ FPS) via `prev_transform` → `transform` interpolation.
- **Single Source of Truth (`zulvox-contract`):** Project manifests, scene schemas, components, validation rule codes, and AI reference docs are derived from Rust types in `zulvox-contract`.
- **Decoupled Multi-Process MCP Topology:** `zulvox-mcp` (`stdio`) coordinates revisioned edits and isolated ephemeral headless engine workers over a frame/state-stamped loopback HTTP/WS Query API (`zulvox-query`) with session/nonce guards and progressive toolset disclosure.

## Quick Start (M0–M8 CLI, Editor, Exporter & MCP)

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
cargo run -p zulvox-runtime -- profile .\benchmarks\shader-sanctum-3d --frames 120 --why --trace .\trace.json
cargo run -p zulvox-runtime -- profile-diff .\before.json .\after.json --json
cargo run -p zulvox-runtime -- shader check .\benchmarks\shader-sanctum-3d\assets\shaders\crystal_pulse.shader.wgsl
cargo run -p zulvox-runtime -- prefab list .\benchmarks\shader-sanctum-3d
cargo run -p zulvox-runtime -- strings check .\benchmarks\shader-sanctum-3d
cargo run -p zulvox-runtime -- export .\benchmarks\shader-sanctum-3d --target windows --out .\dist\sanctum-win --profile release
cargo run -p zulvox-runtime -- export .\benchmarks\shader-sanctum-3d --target web --out .\dist\sanctum-web
cargo run -p zulvox-runtime -- export-verify .\dist\sanctum-web --json
cargo run -p zulvox-runtime -- export-matrix --out .\dist\matrix --targets windows,linux,web --profile release
cargo run -p zulvox-runtime -- docgen --out .\docs\for-ai\zulvox-for-ai.md
```

To drive Zulvox from an MCP client over `stdio`, build the workspace (`cargo build --workspace`) and register `target/debug/zulvox-mcp.exe` (keep `target/debug/zulvox.exe` alongside it so ephemeral headless/offscreen workers resolve automatically; when `zulvox-editor.exe` or `zulvox workspace serve` is running, `zulvox-mcp` auto-discovers `.zulvox/service.json` and reports live `mcp-agent` presence). Zulvox exposes **32 default core tools** and **81 total tools** when all 17 on-demand toolsets are enabled via `tools.enable(...)`: `replay`, `scripts`, `view` (with `play.start({ "offscreen": true })` for `view.render`, `view.inspect`, `view.cameras`, `view.project`), `ui` (`ui.read`, `ui.write`, `ui.check`, `ui.compile_tsx`), `audio` (`audio.synth`, `audio.presets`, `audio.status`), `procgen` (`procgen.mesh`, `procgen.texture`, `procgen.room`), `critic` (`critic.play`, `critic.check_ui`), `anim` (`anim.clips`, `critic.feel`), `nav` (`nav.path`, `nav.summary`), `terrain` (`terrain.sample`, `terrain.add_op`), `vfx` (`vfx.presets`, `vfx.burst`), `workspace` (`workspace.presence`, `workspace.revision`), `profile` (`profile.summary`, `profile.why`, `profile.diff`, `profile.trace`), `shader` (`shader.check`, `shader.templates`), `prefab` (`prefab.list`, `prefab.create`, `prefab.instantiate`), `persistence` (`save.list`, `save.read`, `save.write`, `settings.read`, `settings.write`, `strings.audit`, `strings.set`), and `export` (`export.targets`, `export.build`, `export.verify`), plus the `zulvox://docs/ui.d.ts` and `zulvox://docs/shader-wgsl` resources. All logs go to `stderr`.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, crate DAG, coordinate conventions, and invariants.
- [docs/ROADMAP.md](docs/ROADMAP.md) — Living milestone plan and exit-gate ledger (M0–M9 + Post-1.0).
- [docs/adr/](docs/adr/) — Architecture Decision Records (`0001`–`0005`).
- [docs/for-ai/zulvox-for-ai.md](docs/for-ai/zulvox-for-ai.md) — Auto-generated single-file AI reference.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
