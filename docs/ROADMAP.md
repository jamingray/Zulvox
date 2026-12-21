# Zulvox Roadmap & Checkpoint Ledger

Every milestone delivers a working, verified artifact, passes all automated exit gates, updates this file, regenerates `docs/for-ai/zulvox-for-ai.md`, and creates a git tag (`v0.X.0`).

| Milestone | Tag | Status | Headline Deliverable |
| :--- | :--- | :--- | :--- |
| **M0** | `v0.0.1` | Done | Repo governance, workspace skeleton, `zulvox-contract`, static rule engine v1, `zulvox validate` & `docgen` |
| **M1** | `v0.1.0` | Done | Deterministic 3D+2D sim core, Rapier 3D/2D physics, Workspace revisions/revert, HTTP/WS Query API, **`zulvox-mcp` v1** |
| **M2** | `v0.2.0` | Done | TypeScript → QuickJS (`rquickjs`) scripting, static typecheck build gate, hot reload, Key-and-Door benchmark (3D & 2D) |
| **M3** | `v0.3.0` | Done | Unified `wgpu` 3D PBR + 2D Sprite/Tilemap renderer, unlocked-FPS native Play window, PNG capture & `/inspect` (ID+Depth) |
| **M4** | `v0.4.0` | Done | Canonical UI Tree IR (`taffy` + `wgpu`) + UI Critic, spatial Audio + `audio.synth`, procedural tools, `critic.play` |
| **M5** | `v0.5.0` | Done | glTF skeletal animation & feel probes, 3D/2D navigation & NPCs, heightfield terrain op-stack, deterministic VFX |
| **M6** | `v0.6.0` | Done | Shared Workspace Service daemon, native `egui` + `wgpu` Supervisor Editor (gizmos, diff/revert, presence), `@zulvox/ui` TSX/CSS |
| **M7** | `v0.7.0` | Done | Flight-recorder profiler (`/profile/why`, `profile.diff`), sandboxed `*.shader.wgsl`, Prefabs, Save/Settings/Strings |
| **M8** | `v0.8.0` | Done | Standalone exporter: Windows `.exe` → Linux native → Web/WASM + release `--self-test` matrix |
| **M9** | `v1.0.0` | Done | Contract freeze (`v1.0.0`), Streamable HTTP MCP, `zulvox-mcp install`, opt-in asset-gen hooks, 2 flagship showcase games |
| **v1.1** | `v1.1.0` | Done | Real-time directional PCF shadow maps (`2048×2048`), HDR `Rgba16Float` selective bloom, exposure, ACES, contrast/saturation, vignette |
| **Post-1.1** | `v1.2+` | Deferred | Rollback networked multiplayer & split-screen, HD Renderer tier (SSAO/SSR, virtual geo, RT GI, clouds, ocean), WebGPU web parity, macOS/mobile |

## Checkpoint Exit Gates

### Milestone 0 (`v0.0.1`) — Foundations & Contract
- [x] Dual `MIT OR Apache-2.0` license, `.gitignore`, `README.md`, `docs/ARCHITECTURE.md`, ADRs `0001`–`0005`.
- [x] `zulvox-contract`: strict `ProjectManifest`, `SceneDocument`, interleaved 3D+2D component schemas, RFC 6902 patch/inverse-patch, rule metadata, explain registry, 4 starter templates (`3d-starter`, `2d-starter`, `3d-empty`, `2d-empty`).
- [x] `zulvox-critic`: 29 deterministic static rules with positive & negative fixture tests for every rule.
- [x] `zulvox-runtime`: `project init`, `validate --json`, and idempotent `docgen`.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass (14/14).
- [x] Smoke-init and validate `3d-starter` and `2d-starter`; tag `v0.0.1`.

### Milestone 1 (`v0.1.0`) — Deterministic 3D+2D Sim, Physics, Query API & Core MCP
- [x] `zulvox-physics`: unified `rapier3d` + `rapier2d` (`enhanced-determinism`, `serde-serialize`), rigidbodies, triggers, 3D & 2D character controllers, raycasts, overlaps.
- [x] `zulvox-sim`: deterministic `World` (`BTreeMap`), configurable `tickRate` (`1..=240` Hz), `prev_transform`/`transform` interpolation readiness, ChaCha8 RNG, `InputLog`, `EventBus`, `GoalTracker`, `WorldSnapshot`/`restore`, per-subsystem SHA-256 `StateDigest`.
- [x] `zulvox-workspace`: `.zulvox/` immutable revisions, atomic scene patches, JSONL journal, `revert`, project `notes`.
- [x] `zulvox-query`: loopback-only `axum` HTTP/WS Query API v1, `zulvox-ready` handshake, session/nonce guard, frame/state stamps.
- [x] `zulvox-runtime`: `--headless --serve`, `--parent-pipe` orphan protection, `--self-test`, `replay verify`.
- [x] `zulvox-mcp`: native `rmcp` `stdio` server with 28 default core tools + on-demand `replay` toolset + 3 `zulvox://` resources + ephemeral worker supervisor (`CREATE_NO_WINDOW`).
- [x] 4 benchmark projects (`physics-drop-3d`, `physics-drop-2d`, `goal-walk-3d`, `goal-walk-2d`) validated (0 errors, 0 warnings), self-tested with recorded SHA-256 digests (`24004bbe...`, `a0d5bdf9...`, `61220b76...`, `264d0635...`), passing determinism (30/60/120 Hz), snapshot/restore, 4-worker concurrency, replay verification, and end-to-end `zulvox-mcp` stdio lifecycle test.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass (23/23); tag `v0.1.0`.

### Milestone 2 (`v0.2.0`) — TypeScript → QuickJS Scripting, Build Gate & Hot Reload
- [x] `tools/ts/`: local TypeScript `7.1.2` toolchain for strict `tsc --noEmit` checking (ES2020 lib only, zero DOM/Node globals).
- [x] `zulvox-physics`: `set_collider_enabled`, `set_sensor`, `set_linear_velocity`, `apply_impulse`, `overlaps`, and enabled-collider filtering in `move_character`, `raycast`, and `active_contacts`.
- [x] `zulvox-sim`: `ScriptEngine` trait, ChaCha8 `next_f64`, targeted `emitTo` events, reliable sensor enter/exit diffing, visibility/collider/spawn/despawn mutations, `script_logs`/`script_errors`, `WorldSnapshot` restore hook, and `verify_replay_world`.
- [x] `zulvox-script`: canonical `@zulvox/api` declarations, Oxc TS → ES2020 transpiler with post-strip sandbox import/global allowlisting, `tsc+oxc` project checker, and sandboxed embedded QuickJS (`rquickjs 0.15`) VM with deterministic `Math.random`/`Date.now`/`performance.now`, memory & interrupt budgets, batch `updateAll`, `Float32Array`/`Int32Array` bulk queries (`positions`, `nearestMany`, `raycastMany`), module error isolation, and state-preserving hot reload.
- [x] `zulvox-workspace`, `zulvox-query`, `zulvox-runtime`, `zulvox-contract`, `zulvox-mcp`: revisioned script read/write/revert, Query API routes (`POST /live/reload/module`, `GET /scripts`, `GET /scripts/logs`), `zulvox build --require-tsc --json`, 32 default core MCP tools + optional `scripts` toolset (36 total with `replay` + `scripts`) + `zulvox://docs/api.d.ts`.
- [x] `key-door-3d` and `key-door-2d` pass `zulvox build --require-tsc --json` (`engine: "tsc+oxc"`), `blocked` (`maxGoals: 0`), `solve` (`goals: ["exit"]`), and `replay verify` (`5b9b443d...`, `a826dca5...`); all 4 M1 benchmarks re-verified cleanly.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass (30/30); tag `v0.2.0`.

### Milestone 3 (`v0.3.0`) — Unified `wgpu` Renderer, Play Window, PNG Capture & `/inspect`
- [x] `zulvox-render`: GPU crates (`wgpu 31.0`, `winit 0.30`, `gltf 1.4`, `image 0.25`, `glam 0.33`, `bytemuck`, `pollster`) isolated in `crates/zulvox-render`; unified Cook-Torrance GGX PBR 3D shader + hemisphere ambient + fog + ACES tonemap + alpha-sorted 2D sprites & nearest-filtered tilemaps; MRT `R32Uint` ID + `R32Float` linearized `view_depth_m` pass; 7 `builtin:*` watertight mesh generators + `.glb`/`.gltf` loader; `interpolate_transform` (lerp + shortest-arc slerp) for unlocked-FPS rendering.
- [x] `zulvox-render::window`: `winit 0.30` native Play window (`vsync`/`mailbox`/`immediate`, optional `--fps-cap`, fixed-tick accumulator decoupled from render FPS, keyboard mapping to `InputMapConfig`, `--max-render-frames` smoke exit); executed on the OS main thread outside Tokio `rt.block_on(...)`.
- [x] `zulvox-query`: GPU-free `render_api` (`RenderBackend` trait, DTOs, pure-math camera basis/projection/ray helpers) + routes `GET /frame.png`, `POST /render`, `POST /inspect`, `GET /cameras`, `GET /camera/project`, `GET /camera/ray`, and `DeviceFlags::offscreen_gpu`.
- [x] `zulvox-runtime`: `--offscreen`, `--window`, `--present-mode`, `--fps-cap`, `--width`, `--height`, `--screenshot`, `--max-render-frames` wired into `zulvox run`.
- [x] `zulvox-mcp` & `zulvox-contract`: `offscreen` flag on `play.start`, on-demand `view` toolset (`view.render`, `view.inspect`, `view.cameras`, `view.project`) keeping default core tools at **32** (**40** total with `replay` + `scripts` + `view`), and updated `docs/for-ai/zulvox-for-ai.md` via `zulvox docgen`.
- [x] `benchmarks/tilemap-2d`: 64×32 RGBA pixel-art atlas (`assets/tiles.png`), validated (`ok: true`, 0 errors, 0 warnings), smoke-tested (`f7690764...`), and visually verified alongside `key-door-3d` (`5b9b443d...`, unchanged from M2) and `key-door-2d` (`a826dca5...`, unchanged from M2) via `--offscreen --screenshot` and `read_file`.
- [x] Native window smoke test (`zulvox run benchmarks/key-door-3d --window --present-mode immediate --max-render-frames 10`) exited 0 cleanly.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, and `cargo test --workspace` pass (**35/35**); tag `v0.3.0`.

### Milestone 4 (v0.4.0) — Canonical UI Tree IR, Spatial Audio, Procgen & Automated Playtester
- [x] `zulvox-contract` & `zulvox-sim`: `UiDocument`/`UiNode`/`UiNodeKind`/`UiStyle` (`SceneDocument.ui`), 8 `ui-*` rules + 5 `playtest-*` rules, updated `docs/for-ai/zulvox-for-ai.md`, unhashed `AudioCue` queue (`play_sound`, `drain_audio_cues`, `"audio-play"` forwarding), and `World::ui_bindings()`.
- [x] `zulvox-ui` & `zulvox-critic::ui_critic`: GPU-free `taffy 0.17` flexbox layout, `text_key` + `{binding}` interpolation, `hit_test_ui`, WCAG 2.1 contrast, 8-rule `audit_ui_layout` across `1280×720`/`1920×1080`/`800×600`, and `validate_ui`/`validate_scene_ui`.
- [x] `zulvox-audio`: PCM16/float32 WAV codec, ChaCha8-seeded synthesizer with 9 presets + SHA-256 `SynthReport`, 48 kHz spatial stereo mixer (`BTreeMap` voices), `NullAudioBackend`, and `CpalAudioBackend` (`cpal 0.18` with `new_or_null()` fallback).
- [x] `zulvox-procgen`: deterministic ChaCha8-seeded glTF 2.0 `.glb` mesh generator (9 watertight grounded kinds), RGBA `.png` texture/sprite/tileset generator (9 kinds), and 3D/2D room layout generator (`generate_room`).
- [x] `zulvox-playtest`: generic deterministic goal-seeking headless playtester (`run_playtest`) with key/pickup detours, bounded unstuck maneuvers, 0-goal smoke cap, and `playtest-*` rule findings.
- [x] `zulvox-query` & `zulvox-render`: `GET /ui/layout`, `POST /ui/click`, `GET /audio`; SDF rounded/bordered alpha-blended `UiPass` with embedded 8×12 ASCII bitmap font atlas, hover/pressed tints, interactive window clicks (`ui-toggle-pause`, `ui-reset`), and `CpalAudioBackend::new_or_null()` playback.
- [x] `zulvox-workspace`, `zulvox-runtime`, & `zulvox-mcp`: revisioned `read_ui`/`write_ui`, `write_binary_asset`/`list_assets`; CLI commands `ui-check`, `playtest`, `synth`, `procgen mesh|texture|room`; **32 default core MCP tools unchanged**, **51 total** with all 7 on-demand toolsets (`replay`, `scripts`, `view`, `ui`, `audio`, `procgen`, `critic`) enabled.
- [x] Showcase benchmarks (`validate`, `build --require-tsc`, `ui-check`, `playtest --seed 7` all exit 0 with 0 errors, 0 warnings, 0 `scriptErrors`) + approved `1280×720` screenshots: `dungeon-hud-3d` (122 ticks, 1/1 goals, digest `971a576ae46f72990db16337f6fc433165d566b48af0ad4ec3a51f312118e064`) and `platformer-hud-2d` (108 ticks, 1/1 goals, digest `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef`).
- [x] Exact M2/M3 `StateDigest` matches preserved: `key-door-3d` (`5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580`), `key-door-2d` (`a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2`), `tilemap-2d` (`f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc`).
- [x] Native DX12 window smoke tests (`--window --present-mode mailbox --max-render-frames 15`) exited 0 cleanly with empty stdout/stderr (zero Vulkan overlay spam) for both `dungeon-hud-3d` and `platformer-hud-2d`.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, and `cargo test --workspace` pass (**61/61 tests** across 14 crates, 0 warnings); tag `v0.4.0`.

### Milestone 5 (v0.5.0) — Skeletal Animation & Feel Probes, 3D/2D Navigation & NPCs, Heightfield Terrain & Deterministic VFX
- [x] M4 visual polish: fixed the `|` (`0x7C`) glyph bitmap in `zulvox-render/src/ui_pass.rs` to be solid, raised ambient lighting (`#475569`, `0.62`), and added `east_fill_light` in `benchmarks/dungeon-hud-3d` (verified: `validate`, `ui-check`, `playtest --seed 7` 109 ticks, 1/1 goals, 0 findings, approved `dungeon-hud-3d-polished.png`).
- [x] `zulvox-contract` & `zulvox-critic`: added `terrain`, `navAgent`, `animator`, and `vfx` component schemas, 5 `0.5.0` validation rules (`terrain-invalid`, `nav-agent-invalid`, `animator-invalid`, `vfx-invalid`, `feel-jump-unreachable`), explain entries, and regenerated `docs/for-ai/zulvox-for-ai.md`.
- [x] `zulvox-anim`: glTF/GLB skin & clip loader, deterministic pose evaluation/blending/skinning, and procedural rigged humanoid generator (`hero`, `guardian` with `idle`/`walk`/`jump` clips).
- [x] `zulvox-nav`: deterministic grid/terrain-aware A* pathfinding (diagonal-pinch blocking, smoothing, nearest-walkable snap) and `patrol`/`chase` steering agents.
- [x] `zulvox-terrain`: deterministic 7-op heightfield terrain evaluator, bilinear height/normal/slope sampling, and vertex-colored mesh synthesis.
- [x] `zulvox-vfx`: deterministic particle emitter simulation, 7 built-in presets, `trigger_burst`, camera-aligned billboard quads, and snapshot/restore determinism.
- [x] `zulvox-physics`, `zulvox-sim`, & `zulvox-playtest`: Rapier 3D heightfield collider, terrain walking, `navAgent` patrol/chase + lazy A*, `animator` auto-locomotion, `vfx` step/burst events, and deterministic `measure_character_feel` feel probes.
- [x] `zulvox-query` & `zulvox-render`: `GET /nav/path`, `GET /terrain/height`, `GET /vfx`, `GET /anim/{id}`; cached `Component::Terrain` PBR + `/inspect` picking (`terrain:{eid}:{hash}`), per-entity skinned glTF animation updates, and camera-facing `__vfx_particles` billboards excluded from picking IDs/depth.
- [x] `zulvox-runtime` & `zulvox-mcp`: CLI commands `feel`, `nav-path`, and `procgen rigged-character`; **32 default core MCP tools unchanged**, **59 total** across all 11 on-demand toolsets (`replay`, `scripts`, `view`, `ui`, `audio`, `procgen`, `critic`, `anim`, `nav`, `terrain`, `vfx`).
- [x] Showcase benchmarks (`validate`, `ui-check`, `feel`, `nav-path`, `playtest` all exit 0, 0 errors/warnings/findings/`scriptErrors`) + approved `1280×720` screenshots: `highland-quest-3d` (feel jump `2.93m / 1.55s`, `6.50 m/s`, grounded; nav `15.03m`, 2 wp; playtest `--seed 42` 122t, 1/1 goals) and `patrol-maze-2d` (feel `6.00 m/s`; nav `17.14m`, 7 wp; playtest `--seed 9` 149t, 1/1 goals).
- [x] Exact M2/M3/M4 `StateDigest` matches preserved: `key-door-3d` (`5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580`), `key-door-2d` (`a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2`), `tilemap-2d` (`f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc`), and `platformer-hud-2d` (`playtest --seed 7`, 108t, `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef`).
- [x] Native DX12 window smoke tests (`--window --present-mode mailbox --max-render-frames 15`) exited 0 cleanly with empty stdout/stderr (zero Vulkan overlay spam) for `highland-quest-3d`, `patrol-maze-2d`, and `dungeon-hud-3d`.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, and `cargo test --workspace` pass (**104/104 tests** across 18 crates, 0 warnings); tag `v0.5.0`.

### Milestone 6 (v0.6.0) — Shared Workspace Service, Native egui+wgpu Supervisor Editor & @zulvox/ui TSX/CSS
- [x] `zulvox-workspace`: loopback-only HTTP + WebSocket Workspace Service daemon (`service.rs`, `client.rs`), `.zulvox/service.json` discovery, TTL-based `PresenceEntry`/`PresenceKind` heartbeats & leave, `WorkspaceEvent` broadcasts, and `WorkspaceServiceClient` with `NonLoopbackBind` protection.
- [x] `zulvox-ui`: GPU-free CSS parser (`css.rs` with `:root` custom properties and selectors), `@zulvox/ui` TSX-to-`UiDocument` compiler (`tsx.rs`), and canonical `ZULVOX_UI_DTS` / `render_ui_dts()` declarations.
- [x] `zulvox-editor`: native `winit` + `wgpu 31.0.1` + `egui 0.38` Supervisor Editor (`app.rs`, `egui_wgpu.rs`, `gizmo.rs`) sharing a single `wgpu 31.0.1` across the workspace, with Scene Hierarchy, Inspector, 3D/2D transform gizmos, Play/Pause/Step/Edit controls, Activity & Diff (RFC 6902 inverse patches & one-click Revert), Presence & Notes, Diagnostics, offscreen `--screenshot`, and `--max-frames` smoke exit.
- [x] `zulvox-runtime` & `zulvox-mcp`: CLI commands `workspace serve`, `ui compile`, and `edit`; live `.zulvox/service.json` auto-discovery & `mcp-agent` presence routing with transparent local fallback; **32 default core MCP tools unchanged**, **62 total** across all 12 on-demand toolsets (added `ui.compile_tsx` + `workspace`[`workspace.presence`, `workspace.revision`]) and `zulvox://docs/ui.d.ts`.
- [x] `benchmarks/dungeon-hud-3d/ui/hud.{tsx,css}` passes `zulvox ui compile --check` (0 errors, 0 warnings); regenerated `docs/for-ai/zulvox-for-ai.md` via `zulvox docgen`.
- [x] Exact M2/M3/M4/M5 `StateDigest` matches preserved: `key-door-3d` (`5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580`), `key-door-2d` (`a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2`), `tilemap-2d` (`f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc`), and `platformer-hud-2d` (`playtest --seed 7`, 108t, `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef`).
- [x] Approved `1280×720` offscreen Supervisor Editor screenshots (`0B` stderr): `editor-highland-3d.png` (283,177 bytes) and `editor-patrol-2d.png` (277,629 bytes).
- [x] Native DX12 Editor window smoke test (`zulvox-editor.exe benchmarks/highland-quest-3d --width 1280 --height 720 --max-frames 15`) exited 0 cleanly with `0B` stdout/`0B` stderr and removed `.zulvox/service.json`.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, and `cargo test --workspace` pass (**118/118 tests** across 19 crates, 0 warnings); tag `v0.6.0`.

### Milestone 7 (v0.7.0) — Flight-Recorder Profiler, Sandboxed WGSL Shaders, Prefabs & Save/Settings/Strings
- [x] Editor `-0` rotation polish: `clean_zero_f32` in `quat_to_euler_deg`, `-0.0` canonicalization before `egui::DragValue`, `shader: <key>` in `Component::Mesh` Inspector summary, and `quat_to_euler_deg_eliminates_negative_zero` unit test (verified `Rotation X 0  Y 0  Z 0` in `editor-sanctum-3d.png`).
- [x] `zulvox-profiler`, `zulvox-sim`, & `zulvox-query`: zero-GPU ring-buffer `FlightRecorder` (`DEFAULT_RING_CAPACITY = 600`), root-cause `why()`, baseline-safe `diff_profiles()`, Chrome Trace / Perfetto `export_trace_json()`, non-digested `World::step_tick()` timing hooks, and Query API routes `GET /profile/summary`, `GET /profile/why`, `GET /profile/trace`, and nonce-guarded `POST /profile/diff`.
- [x] `zulvox-contract`, `zulvox-critic`, & `zulvox-render`: optional `MeshComponent.shader`/`shader_params`, canonical `SurfaceInput` + `compose_custom_pbr_wgsl` + 4 templates (`crystal_pulse`, `hologram_scan`, `lava_flow`, `toon_rim`), `naga 31.0.1` (`wgsl-in`) static + AST sandbox validator (`shader-invalid`, `shader-sandbox-violation`), aligned `FrameUniforms` (672 B) / `DrawUniform` (240 B) assertions, live custom `wgpu::RenderPipeline` caching with `ActivePipe` tracking and PBR fallback on validation failure.
- [x] Prefabs & Save/Settings/Strings (`zulvox-contract`, `zulvox-critic`, `zulvox-workspace`): `PrefabDocument` + pure-math `instantiate_prefab` + `validate_prefab` + atomic RFC 6902 instantiation revisions; `SaveSlotDocument` with canonical SHA-256 tamper detection, clamped `SettingsDocument`, multi-locale `StringsCatalog` with revertible revisions & `audit_strings`, and 5 new `0.7.0` rules.
- [x] `zulvox-runtime` & `zulvox-mcp`: CLI commands `profile`, `profile-diff`, `shader check|templates`, `prefab list|instantiate`, `strings check`, and `save inspect`; **32 default core MCP tools unchanged**, **78 total** across 16 on-demand toolsets (added `profile`, `shader`, `prefab`, `persistence`) and `zulvox://docs/shader-wgsl`; regenerated `docs/for-ai/zulvox-for-ai.md` (`SHA-256: 3F203710F2D76897B28DDA6D01592DF8E4BF957C4329DA90CB89C2DFBF01B439`, idempotent).
- [x] Showcase `benchmarks/shader-sanctum-3d/`: `crystal_pulse.shader.wgsl`, `rune_floor.shader.wgsl`, `prefabs/brazier_pillar.prefab.json` (4× instantiated), `en`/`es` strings, procedural SFX & `.glb` assets; passes `validate`, `ui-check`, both `shader check`, `strings check`, `playtest --seed 7` (42t, 1/1 goals), `profile --frames 120 --why --trace` (848 `traceEvents`), and `profile-diff`.
- [x] Exact M2–M6 `StateDigest` matches preserved: `key-door-3d` (`5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580`), `key-door-2d` (`a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2`), `tilemap-2d` (`f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc`), and `platformer-hud-2d` (`playtest --seed 7`, 108t, `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef`).
- [x] Approved `1280×720` screenshots (`0 B` stderr): `shader-sanctum-3d.png` (260,786 B) and `editor-sanctum-3d.png` (341,707 B); native DX12 window smoke tests (`zulvox --window --present-mode mailbox --max-render-frames 15` and `zulvox-editor --max-frames 15`) exited 0 with `0 B` stdout/`0 B` stderr.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, and `cargo test --workspace --no-fail-fast` pass (**145/145 tests** across 20 crates, 0 warnings); tag `v0.7.0`.

### Milestone 8 (v0.8.0) — Standalone Exporter, Web/WASM & Release `--self-test` Matrix
- [x] Editor viewport pill polish: moved bottom status strip in `zulvox-editor/src/app.rs` to bottom-right so it clears scene HUD hint boxes (visually confirmed in `editor-sanctum-3d-m8.png`).
- [x] Shared self-test module: moved `selftest.rs` into `zulvox-playtest` so `zulvox run` and standalone `<game>.exe` share identical `--self-test` execution; added `export-preflight-failed` and `export-pak-corrupted` (`0.8.0`) rules in `zulvox-contract`.
- [x] `zulvox-export` (zero GPU deps): deterministic `ZulvoxPak` (`ZPAK\x00\x01\x00\x00`, `ZULVOXPK` footer, SHA-256 verification, traversal-safe extraction & cache), WebAssembly 1.0 `zulvox_core.wasm` + browser player + Node `selftest-web.mjs`, Windows `.exe` embedding, Linux ELF/portable bundle packaging, and `export-matrix` runner.
- [x] `zulvox-player`: standalone executable (`default = ["window"]`, headless `--no-default-features` clean with zero GPU/window/audio/`tokio` deps, release size `26,137,088` B) supporting embedded pak auto-load, `--verify-pak`, `--self-test`, `--playtest`, `--offscreen --screenshot`, and DX12 Play Window.
- [x] `zulvox-runtime` & `zulvox-mcp`: CLI commands `export`, `export-verify`, and `export-matrix`; **32 default core MCP tools unchanged**, **81 total** across 17 toolsets (added `export`: `export.targets`, `export.build`, `export.verify`); regenerated `docs/for-ai/zulvox-for-ai.md` (`SHA-256: F6B6CCD8...C913`, idempotent).
- [x] Release `export-matrix` (`windows,linux,web` × 9 M1–M7 benchmarks): **27/27 passed, 0 failed**; exact golden digests preserved for `key-door-3d` (`5b9b443d...`), `key-door-2d` (`a826dca5...`), `tilemap-2d` (`f7690764...`), `platformer-hud-2d` (`e85a4094...`) and exact debug-vs-release parity on all 5 remaining benchmarks. (WSL Linux offline ELF build skipped cleanly due to uncached `hex`; portable Linux `.zpak` bundles verified.)
- [x] Approved `1280×720` screenshots (`0 B` stderr): `exported-sanctum-release.png` (261,095 B, directly from standalone release `.exe`) and `editor-sanctum-3d-m8.png` (348,276 B); standalone release DX12 window smoke (`shader-sanctum-3d.exe --window --present-mode mailbox --max-render-frames 15`) exited `0` with `0 B` stdout/`0 B` stderr.
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, and `cargo test --workspace --no-fail-fast` pass (**156/156 tests** across 22 crates, 0 warnings); tag `v0.8.0`.

### Milestone 9 (`v1.0.0` GA) — Contract Freeze, Streamable HTTP MCP, `zulvox-mcp install`, Asset-Gen Hooks & Flagship Games
- [x] Contract freeze: bumped workspace to `1.0.0`, added `zulvox-contract::freeze` + `docs/CONTRACT_V1.md` + `docs/contract/v1.0.0-freeze.json` (`sha256: 47a0d1c3...2540`, 7 built-in assets, 18 components, 55 rules, 8 schemas), verified via `zulvox contract-freeze --check`.
- [x] Streamable HTTP MCP (`2025-03-26`) & `zulvox-mcp install`: loopback-default `POST/GET/DELETE /mcp` + `GET /health`, session lifecycle, SSE negotiation, `NonLoopbackBind` refusal, non-destructive `mcpServers.zulvox` JSON merge (`antigravity|claude|cursor|codex|all`), embedded canonical `docs/skills/zulvox/SKILL.md`.
- [x] Opt-in asset-gen hooks: `AssetGenHooksConfig` (disabled by default), `asset-gen-disabled` (`1.0.0`) rule, `Workspace::{read_asset_gen_config, write_asset_gen_config, run_asset_gen_hook}` (`procgen-local` fallback + timeout-enforced external command runner), `zulvox assets hooks|generate`, MCP `asset_gen` toolset (**32 default core tools unchanged**, **84 total** across 18 toolsets).
- [x] Two flagship games passing full M0–M9 verification (`validate`, `build --require-tsc`, `ui compile --check`, `ui-check`, `shader check`, `strings check`, `feel`, `selftest solve`, `playtest`, `profile --why`), exported to standalone release Windows `.exe` and Web/WASM bundles with exact digest parity, approved `1280×720` screenshots (`flagship-citadel-3d.png`, `flagship-neon-courier-2d.png`), and `0 B` stderr DX12 window smokes:
  - `games/citadel-of-sparks-3d`: `solve` (`5517842e...`, 186f), `playtest --seed 7` (`a6f45931...`, 95t).
  - `games/neon-courier-2d`: `solve` (`3ce1b649...`, 192f), `playtest --seed 11` (`08681f77...`, 111t).
- [x] Exact M2–M6 regression digests preserved (`key-door-3d`: `5b9b443d...`, `key-door-2d`: `a826dca5...`, `tilemap-2d`: `f7690764...`, `platformer-hud-2d`: `e85a4094...`).
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, `cargo test --workspace --no-fail-fast` (**167/167 tests** across 22 crates, 0 warnings), `cargo check --offline -p zulvox-player --no-default-features`, release builds (`zulvox`, `zulvox-mcp`, `zulvox-player`), and `docgen` idempotency pass; tag `v1.0.0`.

### Post-1.0 Release `v1.1.0` — Real-Time Directional Shadows & HDR Post-FX
- [x] Additive `v1.1.0` contract (`schemaVersion: 1`): optional `ShadowConfig`, `BloomConfig`, `PostFxConfig` on `EnvironmentConfig`; `shadow-config-invalid` & `postfx-config-invalid` rules + critic checks; 768-byte `FrameUniforms` + `@group(3)` uniform-control-flow 3×3 PCF shader wrapper (all 4 built-in templates pass `naga 31.0.1`); generated `docs/contract/v1.1.0-freeze.json` (`sha256: 8c51da3a...7af39`, 57 rules).
- [x] `zulvox-render`: `shadow.rs` (texel-snapped RH `[0, 1]` `Depth32Float` directional shadows for static + rigged skinned meshes) and `postfx.rs` (`Rgba16Float` HDR color, 4-tap soft-knee bloom extract, 5-tap downsample, separable 9-tap Gaussian H/V blur, exposure, ACES tonemap, contrast/saturation grading, radial vignette, optional chromatic aberration); `UiPass` runs post-composite for crisp un-bloomed HUD; 2D defaults un-bloomed; **16/16** `zulvox-render` DX12 GPU tests pass.
- [x] Tuned `games/citadel-of-sparks-3d` with `shadows` & `postFx` (8/8 golden `StateDigest` checks exact across M2–M6 benchmarks & both flagship games).
- [x] Approved `1280×720` screenshots (`0 B` stderr): `v1_1-citadel-shadows-bloom.png` (`312,470` B), `v1_1-editor-citadel-shadows.png` (`324,180` B), `v1_1-neon-courier-2d.png` (`150,733` B); DX12 window smoke tests clean (`0 B` stdout/`0 B` stderr).
- [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, `cargo test --workspace --no-fail-fast` (**175/175 tests** across 22 crates, 0 warnings), `cargo check --offline -p zulvox-player --no-default-features`, release builds, and `docgen` idempotency pass; tag `v1.1.0`.

## Known Limitations & Post-1.0 Backlog

Tracked explicitly from `v0.8.0`/`v1.0.0`/`v1.1.0` evaluation so future releases can prioritize them cleanly:

### Rendering & GPU
- Forward PBR renderer supports up to **8 lights**, hemisphere ambient, fog, **real-time directional 3×3 PCF shadow maps** (`v1.1.0`), **HDR `Rgba16Float` selective bloom / exposure / ACES / contrast / saturation / vignette / chromatic aberration** (`v1.1.0`), and sandboxed `*.shader.wgsl` surface shaders.
- **Not yet implemented:** point/spot shadows, cascaded shadow maps (CSM), deferred rendering, SSAO/SSR, depth-of-field / motion blur, virtualized geometry, ray-traced GI, volumetric clouds, and ocean water.
- **Web/WASM renderer parity:** `--target web` currently ships an HTML5 Canvas + `zulvox_core.wasm` player rather than full WebGPU/WebGL2 PBR shader parity with native `zulvox-player`.

### Supervisor Editor (`zulvox-editor`)
- Intentionally scoped as a **Supervisor Editor** (live viewport, hierarchy, transform gizmos/snap, Add Prop/Delete, Play/Pause/Step, Validate, Playtest, Activity & Diff, one-click Revert, Presence & Notes, Diagnostics).
- **Not yet implemented:** full in-editor inspectors/editors for arbitrary component fields, visual node/shader graphs, embedded script editor, timeline/animation curve editor, and prefab asset browser/drag-drop.

### External Asset Formats & Audio
- Currently imports **glTF 2.0 (`.glb`/`.gltf`)** static & rigged skeletal meshes (embedded base-color/metallic/roughness), **`.png`/`.jpeg`** textures/sprites/tilesets, **`.wav`** (PCM16/float32) audio, and **`*.shader.wgsl`** shaders.
- **Not yet implemented:** direct `.fbx`, `.obj`, or `.blend` import, standalone external normal/roughness/metallic texture slots on `MeshComponent`, and compressed `.mp3`/`.ogg` audio decoding.

### Platforms, Distribution & Networking
- Windows DX12 native executables (`zulvox-player.exe`, `zulvox-editor.exe`, exported `<game>.exe`) are fully verified; native Linux ELF embedding requires an offline/online Linux Rust toolchain cache (`build-linux.sh` / `Dockerfile.linux` provided for portable bundles).
- **Not yet implemented:** macOS (Metal) & mobile (Android/iOS) export pipelines, code signing/notarization helpers, local split-screen, and networked rollback multiplayer (core sim snapshot/digest architecture is already rollback-ready).
