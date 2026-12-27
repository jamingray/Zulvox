# Zulvox (`v3.4.0`)

**Zulvox** is a Rust-native, AI-first and human-supervised **3D + 2D deterministic game engine**. Every game is defined by a canonical, validated `schemaVersion: 1` JSON contract (`docs/contract/v3.4.0-freeze.json`) so AI coding agents can build, test, visually inspect, profile, and export games reliably through MCP—while humans supervise, sculpt, inspect, and revert edits live in the native visual editor.

---

## Core Pillars

- **Deterministic Simulation + Unlocked Rendering:** Fixed-tick simulation is configurable per game (`1..=240` Hz, default `60` Hz) with Rapier 3D/2D `enhanced-determinism`, `WorldSnapshot`, and SHA-256 `StateDigest` verification. GPU rendering runs independently with interpolated transforms and unlocked frame pacing (`vsync`, `mailbox`, `immediate`, or optional FPS cap).
- **Agent-Native MCP + Human Supervision:** Coding agents work through the native `zulvox-mcp` server (MCP `2025-03-26`) over `stdio` or Streamable HTTP. Humans work in the native `zulvox-editor` GUI. Both share the loopback Workspace Service (`.zulvox/service.json`) so every edit is atomic, validated, visible live, and revertible.
- **Canonical Contract & Cross-Platform Export:** A single project validates against 108 static rules, 48 components, and 14 frozen schemas, then exports to **6 targets** (`windows`, `linux`, `macos`, `android`, `ios`, `web`) with deterministic `.zpak` archives and `SHA256SUMS.txt`.

---

## Features (`v3.4.0`)

### 3D & 2D Rendering, Display Modes, HD Tier & NVIDIA RTX / Streamline
- Unified `wgpu` renderer (DX12 on Windows, Metal on macOS, Vulkan on Linux) covering **3D PBR meshes** and **2D sprites/tilemaps**.
- **Studio Node Graph, Timeline Dock, Debug Wireframes & Lobby / WebSocket Relay (`v3.4.0`):** Pan/zoom visual node-graph dock (`*.bt.json` with live Play-mode running-node glow, `*.dialogue.json` BFS reachability badges, `*.anim.json`), multi-track `*.seq.json` Timeline scrubber with revisioned saves, toggleable viewport **Show** debug wireframes (`Colliders`, `Joints`, `Navigation`, `Splines`, `Volumes`, `Lights`, `Bone Sockets`), live **Watch & Console** dock (entity watch, `EventBus` stream, sandboxed QuickJS REPL via `POST /debug/eval`), UDP LAN lobby discovery, chunked late-join `WorldSnapshot` sync, read-only spectator slots, `ui-net-*` lobby UI actions/bindings (`GET /net/lobby`, `POST /net/lobby/action`, rule `#105 net-lobby-config-invalid`), and `zulvox net relay` WebSocket room relay paired with browser `ZulvoxWsRelayClient` (`api_version() == 3400`).
- **Engine Parity Extensions (`v3.4.0`, `GAP-1`–`GAP-11`):** Custom/bitmap fonts (`FontDocument` `*.font.json` schema #14, `.fnt`, `.ttf`/`.otf`, `ui.defaultFontAsset`, `UiStyle.{fontAsset, fontAntiAlias, imageRendering, sliceInsetsContent}`), pixelated nearest-neighbor UI sampling, segmented `ProgressBar` (`segments`, `segmentGapPx`, `orientation`, `segmentColor`), 9-slice `<Button>` & layout insets (`#106 font-invalid`, `#108 ui-slice-overlap`); reactive `UiNode.bindings` (`{state.*}`) & imperative `ctx.ui`; 2D `sprite.{shader, shaderParams, paletteLut}`, runtime `EntityHandle.setSprite*` overrides & `effectiveVisible` (`#107 sprite-hidden-with-script`); `parallax2d` normalized `screenAnchor`/`screenOffsetPx`; audio loop points, `syncMode: "restart_on_active"`, `persistent` audio & `ctx.audio.{playMusic, stopBus, restartStem}`; modal pause (`ScriptComponent.runWhilePaused`, `ctx.time.setSimulationPaused`) & `ctx.input.{pushContext, popContext}` stack; `SceneMeta.sceneKind` (`gameplay`|`cutscene`|`menu`) validation exemptions; and `selftest` `scene`/`--scene`, `seedState`, `saveData`, `spriteAnimClip`, `entityVisible`, `uiVisible`, and `uiImageAsset` assertions.
- **GPU Compute Particles, PBR Terrain Splatting, Post-FX Volumes & Outlines (`v3.3.0`):** Compute `gpuParticles` (`1..=65,536` curl-noise turbulence, `rain`/`snow`/`embers`/`spores`/`dust` presets, flipbook UVs, perspective soft depth fade, rule `#102`); 4-layer PBR terrain texture splatting with height/slope weights, triplanar cliff projection & procedural strata, and `Splat 0`–`Splat 3` editor brush ops (rule `#103`); priority-ranked `postFxVolume` blending exposure/bloom/vignette/saturation/contrast/temperature/tint & Adobe `.cube` 3D LUTs (`"kind": "lut"`, `2³..=65³`, rule `#104`) across 3D HDR and swapchain-safe 2D SDR; alpha-tested silhouette `outline` pass on `mesh`/`sprite` plus live `zulvox-editor` selection highlights — all strictly outside `StateDigest`.
- **Combat, Stats, Inventory/Loot, Force Volumes, Vehicles & Destructibles (`v3.2.0`):** Declarative `stats` & timed `add`/`multiply`/`dot`/`regen` status effects, `hitbox`/`hurtbox` combat with team/layer/mask filtering, hit-ID dedupe, i-frames, knockback + `hitReaction` (`0xA6`) + non-digested `cameraShake` (`ctx.combat.*`, `{stats.*}`, rules `#97`–`#98`, tag `0xA9`); `*.items.json` item databases (`ItemDatabaseDocument`, schema #13) & `inventory` with stacking, equip slots auto-attached to `boneSocket`s, ChaCha8 loot tables, dialogue `has-item`/`give-item`/`take-item`, `ctx.inventory.*` & `{inventory.*}` (rule `#99`, tag `0xAA`); `forceVolume` (`buoyancy`/`wind`/`gravity`/`jumpPad`, rule `#100`), deterministic raycast suspension `vehicle` (`ctx.vehicle.*`), and fracture-swap `destructible` props spawning ChaCha8-scattered shards & loot (rule `#101`, tag `0xAB`).
- **Multi-Scene Streaming, 2D Sprite Sheets & Enhanced Input (`v3.1.0`):** Tick-boundary multi-scene transitions (`ctx.world.loadScene`, `ui-scene-load:*`, `persistent: true` carryover, multi-scene WebGPU bundles); additive `streamVolume` sub-scene streaming (`<prefix>::<id>`, rules `#93`–`#94`); pure-JSON `*.spritesheet.json` flipbook atlases & `spriteAnimator` (`autoLocomotion`, `flipXFromVelocity`, frame events, `ctx.spriteAnim.*`, tag `0xA7`, rule `#95`); enhanced input triggers (`hold`/`double-tap`/`chord`, rule `#96`), persisted key rebinding (`settings.json`, `ui-input-rebind:*`), deterministic `coyoteTimeS`/`jumpBufferS` (tag `0xA8`), and non-digested `ctx.input.rumble`.
- **Dialogue Graphs, Virtual Cameras, Bone Sockets & WebGPU v3.0 (`v3.0.0`):** Declarative localized `*.dialogue.json` dialogue & quest/flag graphs (`dialogue`, `ctx.dialogue.*`, `{dialogue.*}`/`{quest.*}`/`{counter.*}` bindings, `ui-dialogue-*`, rule `#90`); priority-ranked `virtualCamera` rigs (`follow`/`orbit`/`rail`/`dolly`, cubic/linear/ease-in-out blending, deadzone, look-ahead, rule `#91`) and trauma `cameraShake` (`ctx.camera.*`, outside `StateDigest`); skeletal `boneSocket` attachments (`hand_r`/`hand_l`/`back`/`foot_l`/`foot_r`, rule `#92`) + deterministic impulse `triggerHitReaction`; WebGPU `v3.0.0` export (`api_version() == 3000`, pure-JS KTX2/BC7 Mode-6/RGBA8 decoding, `material`/`dialogue`/`virtualCamera` parity, collapsible `[F10]` Graphics/Audio/Debug drawer).
- **Behavior Trees, Dynamic Nav Obstacles, Off-Mesh Links, Splines & Foliage (`v2.7.0`):** Declarative deterministic `*.bt.json` behavior trees (`behavior`, 12 node kinds, snapshotted typed blackboard, `ctx.ai.*`, live `Running Node:` in Inspector, rule `#85`); dynamic carving `navObstacle` (rule `#86`), off-mesh `navLink` (`jump`/`drop`/`portal`) & weighted `navCostZone` (rule `#87`), plus `ctx.world.setNavObstacleEnabled`/`setNavLinkEnabled`; Catmull-Rom/Bezier `spline` paths (`splineProgress` sequencer track, `ctx.world.sampleSpline`, rule `#88`) and ChaCha8-seeded GPU-instanced `foliage` scattering (strictly outside `StateDigest`, batched into `draw_indexed_indirect`, rule `#89`).
- **Reusable PBR Materials, Native FBX, Trails & Fog Volumes (`v2.6.0`):** Shared `*.mat.json` material assets (`"kind": "material"`, `MaterialDocument`, `MeshComponent.material` with inline overrides & merged `shaderParams`, `ctx.entity.setMaterial`, Material Browser/Inspector, rule `#82`); pure-Rust native `.fbx` importer (binary v7100–v7700 zlib via `flate2` + ASCII FBX → watertight `.glb`); deterministic ribbon/trail VFX (`trail`, 3D & 2D quad strips, `setTrailEmitting`/`clearTrail`, rule `#83`); and localized volumetric fog volumes (`fogVolume`, box/sphere analytical haze rendered outside `StateDigest`, rule `#84`).
- **Audio DSP, Adaptive Music, KTX2/BC7, Streaming, UI Polish & WebGPU Parity (`v2.5.0`):** Per-bus biquad `LowPass`/`HighPass` filters, Schroeder/comb-allpass `StereoReverb` presets (`off`/`room`/`hall`/`cavern`/`sanctum`/`cathedral`), sidechain ducking, chunked PCM16 WAV streaming, `audioZone` & beat-quantized `adaptiveMusic` components, `@zulvox/api` `ctx.audio.*` (outside `StateDigest`); pure-Rust mipmapped KTX2 parser/encoder (`RGBA8` + `BC7` Mode-6 with CPU fallback), `zulvox assets pack-ktx2`, opportunistic `TEXTURE_COMPRESSION_BC`/`ASTC`, and off-thread `AssetStreamQueue`; 9-slice `Panel`/`Image` borders (`UiStyle.slice`, `UiNode.imageAsset`) and dynamic paged Unicode `ab_glyph` font atlas; full WebGPU export gameplay & `SceneDocument.ui` parity (`zulvox-sim-web.js`, `zulvox-ui-web.js`, transpiled `scripts/**/*.ts`, bundled `*.seq.json`, verified `solve.json` in `selftest-web.mjs`).
- **Rich Runtime UI, Studio Editor, Moving Platforms & Sequencer (`v2.4.0`):** `Slider`, `Toggle`, `ScrollView`, `Dropdown`, and `TextInput` widgets with generalized keyboard/gamepad focus navigation (`focusNeighbors`), CSS `transition` interpolation, `ui-audio-bus:*` controls, `controller.carryOnMovingPlatforms`, deterministic `*.seq.json` keyframe tracks (`ctx.sequence`), plus Studio Editor multi-scene tabs, isolated Prefab Stage, Terrain/TileMap brush painters, `Ctrl+Z`/`Ctrl+Y` revision-backed Undo/Redo, `48×48` asset thumbnails, and safe `rename_asset` refactoring.
- **GPU-Driven Culling, Projected Decals & Reflection Probes (`v2.3.0`):** Compute frustum + Hi-Z occlusion culling into `draw_indexed_indirect` buffers with hardware instancing for static `(mesh, material)` batches and `VirtualMesh` clusters; depth-reconstructed `decal` projection boxes across forward and deferred-hybrid paths; localized `reflectionProbe` (`box`/`sphere`, parallax box projection) `texture_cube_array` blending over global IBL.
- **Animation State Machines, Blend Trees & 2-Bone IK (`v2.3.0`):** Deterministic `*.anim.json` state machines (`1d`/`2d` blend trees, guarded transitions, `exitTime`, `crossfadeS`, timeline `events` emitted to `EventBus`), analytical 2-bone IK chains (with 1-bone `tipOffset` fallback), and `@zulvox/api` `ctx.anim` controls.
- **2D Dynamic Lighting, Normal Maps & Parallax (`v2.2.0`):** `light2d` (`point`, `spot`, `directional`) sources with virtual Z height for linear tangent-space normal maps (`sprite.normalMap`, `tilemap.normalTileset`), merged analytical 2D AABB shadow casting (`tilemap.occluders`, `sprite.occluder`), and `parallax2d` camera-relative scrolling/tiling/autoscroll layers.
- **Physics Joints & Collision Layers (`v2.2.0`):** Deterministic Rapier 3D/2D `joint` constraints (`fixed`, `hinge`/`revolute`, `slider`/`prismatic`, `spring`/`distance`) with limits, motors, and `enabled` toggling, plus 32-bit `collider.collisionLayer`/`collisionMask` filtering honored by contacts, triggers, character sweeps, raycasts, and overlaps (`@zulvox/api` mask options and joint setters).
- **Display & Decoupled Render Resolution (`v2.1.0`):** `windowed`, `windowed_fullscreen` (borderless), and `fullscreen` (exclusive) window modes with live mode/resolution switching, `resizable` toggle, and decoupled internal render resolution (`renderWidth` × `renderHeight`) supporting both sub-native scaling and supersampling (`render > display`) with a clean SDR bilinear `BlitPass` for 2D/Low-preset scenes while keeping `UiPass` crisp at native display resolution.
- **Shadows & Lighting:** 3-cascade CSM directional shadows plus point and spot shadows; IBL cubemaps (`procedural_sky`, `studio`, `sunset`, `night`, `equirect`).
- **HDR Post-FX:** Bloom, ACES tonemapping, vignette, SSAO, SSR, depth of field, and motion blur.
- **HD Renderer Tier:** Deferred G-buffer, virtual geometry clusters, RT/voxel GI, volumetric clouds, and Gerstner ocean simulation.
- **Ray Tracing & Path Tracing:** Hardware DXR 1.1 inline ray tracing and SVGF-denoised Path Tracing (with automatic software fallback when unsupported).
- **Opt-In NVIDIA Streamline 2.x (`--features nvidia-streamline`):** DLSS Super Resolution, DLSS Ray Reconstruction, DLSS-G 2x frame generation, Reflex low latency, and PCL markers. See [docs/NVIDIA_STREAMLINE.md](docs/NVIDIA_STREAMLINE.md) for SDK setup and runtime details.
- **In-Game Graphics Settings API:** Runtime `GraphicsSettings` with presets (`Low`, `Medium`, `High`, `Ultra`, `Custom`), exposed through either the built-in `F10` overlay or custom game UI via `ui-graphics-*` actions.
- **Custom Surface Shaders:** Sandboxed WGSL surface shaders (`fn shade_surface(in: SurfaceInput) -> vec4<f32>`) validated offline with `naga` (`wgsl-in`).

### Simulation, Scripting & UI
- Configurable fixed tick rate (`1..=240` Hz) and deterministic replay verification (`.zreplay.json`).
- Strict ES2020 TypeScript gameplay scripting inside a sandboxed QuickJS runtime (`@zulvox/api`, zero DOM/Node globals).
- Declarative `@zulvox/ui` TSX/CSS HUDs compiled to canonical JSON with multi-viewport layout auditing.
- Reusable prefabs (`prefabs/**/*.prefab.json`), localization string catalogs (`strings/<locale>.strings.json`), and SHA-256 tamper-checked save slots and settings.

### External Assets, Audio & Procedural Generation
- **3D Meshes:** Native `.glb`/`.gltf` loading (including `KHR_materials_emissive_strength` and rigged/skinned skeletal animation), pure-Rust native `.obj`+`.mtl` and `.fbx` (binary v7100–v7700 + ASCII) → `.glb` conversion, and `.blend`/rigged FBX → `.glb` fallback via local Blender, Assimp, or FBX2glTF.
- **Textures & Audio:** External `.png`/`.jpeg`/`.hdr` textures and `.wav`/`.ogg`/`.oga`/`.mp3` audio decoded with pure-Rust `symphonia` (kept outside `StateDigest`). Audio mixing supports 5 hierarchical buses (`master`, `music`, `sfx`, `ambient`, `ui`) with persisted per-bus volumes and selectable spatial distance attenuation curves (`linear`, `inverse`, `exponential` with `refDistance` and `rolloff`).
- **Deterministic Procgen:** Built-in procedural generators for meshes (`.glb`), rigged characters (`.glb`), PBR textures (`.png`), room layouts (`.json`), and synthesized WAV sound effects.
- **World Systems:** Skeletal animation playback/blending, layered grid pathfinding (2.5D height spans, off-mesh links, and weighted cost zones), heightfield terrain, and VFX particle systems.

### Rollback Multiplayer & Local Split-Screen
- Zero-GPU deterministic rollback networking (`crates/zulvox-net`) over UDP with `StateDigest` desync checks and a built-in fault-injection simulator (latency, jitter, packet loss, packet reorder).
- 2–4 player local split-screen (`2h`, `2v`, `3`, `4g`) with independent per-player cameras, `playerIndex` routing (`0..=3`), and keyboard/gamepad input isolation.

### Cross-Platform Export & Signing (`X1` Target Qualification Status)
- **6 export targets:** `windows`, `linux`, `macos`, `android`, `ios`, and `web`, all producing deterministic `.zpak` bundles, `capability-manifest.json`, and `SHA256SUMS.txt`.

| Target | Host Status (Windows x64) | Packaging & Validation | Runtime / Browser Execution | Notes |
|---|---|---|---|---|
| `windows` | **Qualified end-to-end** | `.exe` + embedded `.zpak` + `SHA256SUMS.txt` | **Passed** (`--verify-pak`, `--self-test`, `--playtest`, packaged `title -> solve`, offscreen render) | Full native `wgpu` DX12/Vulkan, Rapier physics, QuickJS, XInput, audio |
| `web` | **Browser-verified (`X2`)** | `game.zpak` + `game.bundle.json` + `zulvox_core.wasm` + SHA-384 SRI | **Passed** (headless Chrome/Edge CDP `tools/browser-verify.mjs` + `selftest-web.mjs`) | `WebJsApprox` physics tier (`IncompatibleRuntimeTier` for native Rapier rollback; WebSocket relay/spectate supported) |
| `linux` | **Scaffold-only** on Windows host | `.zpak` + `build-linux.sh` + `run-linux.sh` + `Dockerfile.linux` | **Unsupported / Skipped** unless Linux ELF `zulvox-player` + Linux/WSL host | Validating `.zpak` never reports `test_ok = true` or `release_ok = true` |
| `macos` | **Scaffold-only** on Windows host | `.app` + `Info.plist` + `entitlements.plist` + `.zpak` + scripts | **Unsupported / Skipped** unless Mach-O `zulvox-player` + macOS host | Validating `.app` structure never reports `test_ok = true` or `release_ok = true` |
| `android` | **Scaffold-only** on desktop host | Gradle Kotlin DSL + `AndroidManifest.xml` + `MainActivity.kt` + `.zpak` | **Unsupported** (requires Android SDK/NDK + device/emulator) | Packaging validation only (`scaffold_only = true`, `release_ok = false`) |
| `ios` | **Scaffold-only** on Windows host | XcodeGen `project.yml` + `Info.plist` + `ExportOptions.plist` + `.zpak` | **Unsupported** (requires macOS Xcode + iOS device/simulator) | Packaging validation only (`scaffold_only = true`, `release_ok = false`) |

- **WebGPU / WebGL2 / Canvas2D Player:** Browser PBR player featuring `.glb` loading (`KHR_materials_emissive_strength`), pure-JS KTX2/BC7 Mode-6/RGBA8 decoding, transpiled TypeScript gameplay scripts, deterministic JS/WASM controller & AABB physics parity, multi-scene transitions & `streamVolume` sub-scenes, 2D `*.spritesheet.json` flipbook animations, enhanced input triggers/rebinding/rumble, coyote/jump-buffer timers, timeline sequences, bundled `*.mat.json` materials, `*.cube` 3D LUTs, `*.bt.json` behavior trees & `*.dialogue.json` graphs, virtual camera & shake, `SceneDocument.ui` 9-slice HUD overlays & live widget dispatch, collapsible `[F10]` Graphics/Audio/Debug drawer, Web Audio DSP zone filtering, shadows, split-screen layouts, mobile touch controls, W3C SHA-384 SRI, `ZulvoxWsRelayClient` WebSocket relay transport, `capability-manifest.json`, `?selftest=all` / `window.__zulvoxRunSelfTests()`, and an 8-export `zulvox_core.wasm` (`api_version() == 3400`).
- **Apple & Mobile Pipelines:** Native macOS Metal `.app` bundles with notarization scripts, Android Gradle Kotlin DSL projects with APK signing scripts, and iOS XcodeGen Metal projects with `ExportOptions.plist`.
- **Signing Helpers:** `zulvox export-sign` probes host signing toolchains, generates dry-run signing/notarization plans by default (opt in with `--execute`), and verifies release checksums.

### Automated QA, Critics & Profiling
- 108-rule static contract validator and UI layout auditor.
- Headless deterministic playtesting (`zulvox playtest`), character-feel probes (`zulvox feel`), and `StateDigest` self-tests.
- Offscreen GPU rendering with `R32Uint` entity ID + linearized `R32Float` depth inspection buffers for automated visual QA.
- Deterministic tick profiler with spike diagnostics, baseline diffing, and Chrome Trace export.

---

## Building from Source

**Prerequisites:**
- Rust toolchain (edition `2024`)
- *Optional:* TypeScript compiler (`tsc`) for strict `--require-tsc` script checks
- *Optional:* Blender, Assimp, or FBX2glTF for importing `.fbx` and `.blend` files

Build the 4 release binaries (`zulvox`, `zulvox-mcp`, `zulvox-editor`, and `zulvox-player`):

```powershell
cargo build --release -p zulvox-runtime -p zulvox-mcp -p zulvox-editor -p zulvox-player
```

Binaries are written to `target/release/` (append `.exe` on Windows). To enable optional NVIDIA Streamline 2.x (DLSS SR/RR/DLSS-G, Reflex, PCL), pass `--features nvidia-streamline` and see [docs/NVIDIA_STREAMLINE.md](docs/NVIDIA_STREAMLINE.md).

---

## Using Zulvox with Agentic Coding Frameworks (MCP)

Zulvox ships a native MCP `2025-03-26` server (`zulvox-mcp`) that registers cleanly into **Antigravity**, **Claude**, **Cursor**, and **Codex**.

### 1. Register `zulvox-mcp` with Your Client

```powershell
# Antigravity (writes MCP config AND the embedded zulvox SKILL.md by default)
.\target\release\zulvox-mcp.exe install --client antigravity

# Claude, Cursor, Codex, or all supported clients at once
.\target\release\zulvox-mcp.exe install --client claude
.\target\release\zulvox-mcp.exe install --client cursor
.\target\release\zulvox-mcp.exe install --client codex
.\target\release\zulvox-mcp.exe install --client all
```

Useful installer flags:
- `--dry-run` — Preview planned files and JSON payloads without writing to disk.
- `--transport stdio|http` — Select `stdio` (default) or Streamable HTTP (`--http-url http://127.0.0.1:7777/mcp`).
- `--bin <path>` — Set an explicit path to `zulvox-mcp`.
- `--with-skill` / `--no-skill` — Explicitly include or skip installing the embedded `SKILL.md`.

### 2. Run `zulvox-mcp` Directly (Optional)

```powershell
# stdio (default — normally launched automatically by your MCP client)
.\target\release\zulvox-mcp.exe serve

# Streamable HTTP (loopback-bound by default)
.\target\release\zulvox-mcp.exe serve --http --port 7777
```

### 3. Progressive Toolsets & MCP Resources

To keep agent context lean, `zulvox-mcp` exposes **32 core tools** by default out of **92 total tools**. Agents enable only the domain toolsets they need via `tools.enable`:

- **Core & QA:** `view`, `critic`, `ui`, `scripts`, `replay`, `profile`, `workspace`
- **World & Content:** `shader`, `prefab`, `persistence`, `audio`, `procgen`, `anim`, `nav`, `terrain`, `vfx`, `asset_gen`, `import`
- **Networking & Delivery:** `multiplayer`, `export`, `signing`

Read-only MCP resources provide authoritative schemas and docs on demand:

- `zulvox://docs/for-ai` — Complete canonical engine reference (coordinates, components, rule codes, scripting, rendering, export).
- `zulvox://docs/api.d.ts` — TypeScript definitions for `@zulvox/api` gameplay scripts.
- `zulvox://docs/ui.d.ts` — TypeScript definitions for `@zulvox/ui` TSX/CSS HUDs.
- `zulvox://docs/shader-wgsl` — `SurfaceInput` contract, sandbox rules, and WGSL shader templates.
- `zulvox://project/manifest` — Active project's `zulvox.project.json`.
- `zulvox://scene/active` — Active scene's canonical JSON document.

### 4. Recommended Agent Workflow

1. Create or open a project (`project.create` or `project.open`).
2. Read `zulvox://docs/for-ai` before authoring scenes or scripts.
3. Enable only the optional toolsets needed for the task with `tools.enable`.
4. Edit scenes atomically (`scene.patch`, `entity.add`, `entity.set_component`, `entity.reparent`, `entity.delete`), write TypeScript scripts (`script.write`), UI (`ui.write` / `ui.compile_tsx`), shaders (`shader.check`), and import or generate assets (`assets.import` / `procgen`). Every edit produces a revertible revision.
5. Run static validation (`critic.check`), UI audits (`ui.check`), and `zulvox build <project> --require-tsc --json`.
6. Playtest headlessly (`critic.play`, `critic.selftest`) and visually inspect rendered frames with ID/depth buffers (`play.start({ offscreen: true })` → `view.render`, `view.inspect`).
7. Export and verify (`export.build`, `export.verify`, and optional `signing` helpers).

### 5. Example Prompts for a New Chat Session

- **New 3D Game:** *"Use the Zulvox MCP server to create a new `3d-starter` project at `./games/sky-beacon`. Build a sunlit floating island with a collectible beacon, a patrolling obstacle, a TSX HUD showing score and timer, synthesized SFX, and verify it with `critic.play` and `view.render`."*
- **New 2D Platformer:** *"Use the Zulvox MCP server to scaffold a `2d-starter` project at `./games/cave-hop`. Tune jump feel with `feel`, add a key-and-door objective with a pause/restart HUD, and export a Web build to `./dist/cave-hop-web`."*
- **Import External Assets:** *"Open `./games/sky-beacon` in Zulvox MCP, enable the `import` toolset, import `D:/Art/ruins.glb` and `D:/Audio/wind.ogg` into the project, register them in the active scene with grounded placement, and capture an offscreen inspection render."*

### 6. Live Co-Editing with Humans

When `zulvox-editor` is open on a project, its Shared Workspace Service publishes a session descriptor at `.zulvox/service.json`. Any MCP client working on the same project automatically routes edits through that service—with transaction locks, live viewport updates, shared undo/revert history, and live presence (`workspace` toolset).

---

## Using the Visual Supervisor Editor (`zulvox-editor`)

### Launching the Editor

```powershell
# Launch via the main CLI or directly
.\target\release\zulvox.exe edit .\games\aether-observatory-3d
.\target\release\zulvox-editor.exe .\games\aether-observatory-3d
```

Optional startup flags on `zulvox-editor`:
- `--width <px>` / `--height <px>` — Initial window size (default `1280×720`).
- `--select <entity_id>` — Pre-select an entity in the hierarchy and inspector.
- `--inspector-tab entity|environment|graphics` — Initial right-hand inspector tab.
- `--bottom-tab activity|presence|diagnostics|assets|code` — Initial bottom supervisor tab.
- `--open-file <path>` — Open a script or WGSL shader in the Code & Shaders tab.

### Workspace Layout

The editor arranges 5 docked panels:
1. **Top Toolbar** — Simulation controls (`Edit`, `Play`, `Pause`, `Step`), gizmo mode toggles (`Move`, `Rotate`, `Scale`, `Snap`), graphics quality preset selector (`Scene`, `Low`, `Medium`, `High`, `Ultra`), live `DXR 1.1` / `SW` capability badge, `Validate` badge (clicks straight to Diagnostics), `Playtest` button, current revision pill, and live `FPS | Hz` readout.
2. **Left Scene Hierarchy** — Entity tree and count for the active scene.
3. **Center Live Viewport** — Real-time `wgpu` 3D/2D scene view with entity picking and transform gizmos.
4. **Right Inspector** — Tabbed property panels for the selected entity, environment, and live graphics settings.
5. **Bottom Supervisor Deck** — Collaboration, validation, asset management, and embedded code/shader editing.

### Viewport Navigation & Gizmos

| Action | Control |
|---|---|
| Orbit camera | `Right-Click + Drag` or `Alt + Left-Click + Drag` |
| Pan camera | `Middle-Click + Drag` |
| Zoom camera | `Scroll Wheel` |
| Pick entity | `Left-Click` |
| Transform selected entity | `Left-Click + Drag` on a hovered gizmo axis (`Move` / `Rotate` / `Scale`, optional `Snap`) |

### Inspector Tabs (Right Panel)
- **Entity:** Edit transforms, renderables, PBR/emissive materials, custom WGSL shaders, lights (directional/point/spot), physics/colliders/character controllers, cameras, `Player Slot` (multiplayer/split-screen), and tags.
- **Environment:** Configure sky/background, fog, directional & CSM shadows, IBL cubemaps, HDR post-FX (bloom, SSAO, SSR, DoF, motion blur), HD Renderer tier, and DXR / Path Tracing settings.
- **Graphics:** Adjust quality presets, ray tracing mode, upscaler & low-latency settings, and inspect detected GPU/DXR/Streamline capabilities.

### Supervisor Deck Tabs (Bottom Panel)
- **Activity:** Chronological timeline of human and `mcp-agent` revisions with **1-click Revert**.
- **Presence:** Live view of connected human editors and MCP agents collaborating on the project.
- **Diagnostics:** Live 108-rule contract validation errors/warnings and playtest findings.
- **Assets & Prefabs:** Browse project assets, **drag-and-drop external files** straight into the editor window, use the **`+ Import`** quick-import bar (`.glb`, `.gltf`, `.obj`, `.fbx`, `.blend`, `.png`, `.jpg`, `.hdr`, `.wav`, `.ogg`, `.mp3`), open **Graph** (`.bt.json`/`.dialogue.json`/`.anim.json`) or **Timeline** (`.seq.json`) docks, and instantiate prefabs.
- **Code & Shaders:** Embedded TypeScript and WGSL editor with live validation (`oxc`/`tsc`/`naga`) and hot reload.
- **Node Graph / Timeline / Watch & Console:** Bidirectional JSON node graphs with live AI running-node glow & BFS reachability checks, multi-track sequence scrubber, live pinned entity watches, streaming `EventBus` log, and sandboxed QuickJS REPL.

### In-Game Graphics Settings Overlay
When running a game natively (`zulvox run <project> --window` or an exported player), press **`F10`** to open the built-in Graphics Settings overlay (`ArrowUp`/`ArrowDown` navigate, `ArrowLeft`/`ArrowRight` adjust, `Enter` activate/save, `Esc` close). Games can also disable the built-in overlay and build custom settings menus wired to `ui-graphics-*` actions.

---

## Essential CLI Reference

All examples below use the built `target/release/zulvox` binary (add `.exe` on Windows):

| Task | Command |
|---|---|
| Create a new project (`3d-starter`, `2d-starter`, `3d-empty`, `2d-empty`) | `zulvox project init ./my-game --template 3d-starter` |
| Validate scene contract (108 rules) | `zulvox validate ./my-game` |
| Run deterministic self-test (optional scene override) | `zulvox run ./my-game --headless --self-test smoke [--scene scenes/menu.scene.json]` |
| Build & strictly typecheck scripts | `zulvox build ./my-game --require-tsc` |
| Run in an unlocked-FPS native window | `zulvox run ./my-game --window --present-mode mailbox` |
| Open the Visual Supervisor Editor | `zulvox edit ./my-game` |
| Run headless playtest / character-feel probe | `zulvox playtest ./my-game` / `zulvox feel ./my-game` |
| Probe local asset converters (Blender/Assimp/FBX2glTF) | `zulvox assets import-probe` |
| Import an external model, texture, or audio file | `zulvox assets import ./my-game path/to/model.obj --ground --center --register-key hero` |
| Verify rollback netcode (fault injection / UDP loopback) | `zulvox net sim ./benchmarks/splitscreen-arena-3d --players 2 --ticks 180` |
|  | `zulvox net loopback ./benchmarks/splitscreen-arena-3d` |
| Start WebSocket room relay (`/health`, `/ws/relay/{room}`) | `zulvox net relay --bind 127.0.0.1 --port 7802` |
| Inspect GPU, DXR 1.1 & Streamline capabilities | `zulvox graphics-info` |
| Export (`windows`, `linux`, `macos`, `android`, `ios`, `web`) | `zulvox export ./my-game --target web --out ./dist/my-game-web` |
| Verify exported bundle & checksums | `zulvox export-verify ./dist/my-game-web` |
| Generate dry-run signing/notarization plan (`--probe` to check tools) | `zulvox export-sign ./dist/my-game-web --target web` |

---

## Showcase Games & Benchmarks

Run any game or benchmark with `zulvox run <path> --window --present-mode mailbox`, or open it in the editor with `zulvox edit <path>`:

| Path | Highlights |
|---|---|
| [games/aether-observatory-3d](games/aether-observatory-3d) | Flagship 3D showcase game: sunlit floating stone-and-brass observatory island with HD shadows/IBL/post-FX, custom WGSL shaders, rigged hero/automaton, display/render-res controls & audio buses |
| [games/verdant-spire-2d](games/verdant-spire-2d) | Flagship 2D showcase game: side-scrolling botanical ancient ruin platformer with tilemap terrain, patrol AI, TSX/CSS HUD, display/render-res controls & spatial audio buses |
| [benchmarks/web-mobile-showcase-3d](benchmarks/web-mobile-showcase-3d) | Cross-platform WebGPU/WebGL2, mobile touch controls & `.glb` showcase |
| [benchmarks/splitscreen-arena-3d](benchmarks/splitscreen-arena-3d) | 2–4P local split-screen & rollback multiplayer arena |
| [benchmarks/external-assets-showcase-3d](benchmarks/external-assets-showcase-3d) | Imported `.glb` (`KHR_materials_emissive_strength`), `.obj`, PBR maps & external audio |
| [benchmarks/dxr-rtx-showcase-3d](benchmarks/dxr-rtx-showcase-3d) | Hardware DXR 1.1 inline RT, SVGF path tracing & NVIDIA Streamline |
| [benchmarks/hd-coastal-sanctuary-3d](benchmarks/hd-coastal-sanctuary-3d) | HD Renderer tier: deferred G-buffer, volumetric clouds & Gerstner ocean |
| [benchmarks/shader-sanctum-3d](benchmarks/shader-sanctum-3d) | Custom `naga`-validated WGSL surface shaders |
| [benchmarks/platformer-hud-2d](benchmarks/platformer-hud-2d) | 2D platformer with declarative `@zulvox/ui` TSX/CSS HUD |
| [benchmarks/tilemap-2d](benchmarks/tilemap-2d) | 2D tilemap rendering and physics |

---

## Repository Structure & Documentation

The Cargo workspace contains **23 Rust crates** under `crates/` producing 4 binaries (`zulvox`, `zulvox-mcp`, `zulvox-editor`, `zulvox-player`), alongside `games/`, `benchmarks/` (20 test and showcase projects), and `docs/`:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Crate boundaries, execution model, and subsystem architecture
- [docs/CONTRACT_V1.md](docs/CONTRACT_V1.md) — Canonical scene contract specification
- [docs/contract/v3.4.0-freeze.json](docs/contract/v3.4.0-freeze.json) — Frozen `v3.4.0` contract snapshot (108 rules, 48 components, 14 schemas)
- [docs/MODERN_ENGINE_PARITY_ROADMAP.md](docs/MODERN_ENGINE_PARITY_ROADMAP.md) — Cross-engine parity analysis (`UE 5.5` / `Godot 4.3–4.4` / `Unity 6`) and prioritized Wave 1–3 (`v2.1.0`–`v3.4.0`) roadmap
- [docs/skills/zulvox/SKILL.md](docs/skills/zulvox/SKILL.md) — Embedded agent skill workflow for MCP coding sessions
- [docs/for-ai/zulvox-for-ai.md](docs/for-ai/zulvox-for-ai.md) — Generated AI reference mirrored at `zulvox://docs/for-ai`
- [docs/NVIDIA_STREAMLINE.md](docs/NVIDIA_STREAMLINE.md) — Optional NVIDIA Streamline 2.x build and runtime guide
- [docs/ROADMAP.md](docs/ROADMAP.md) — Milestone plan and release history
- [docs/adr/](docs/adr/) — Architecture Decision Records
- [docs/milestones/](docs/milestones/) — Milestone notes (`M00` through `M31`, including [M31](docs/milestones/M31-v3.4-node-graph-timeline-debug-wireframes-lobby-relay.md))

---

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
