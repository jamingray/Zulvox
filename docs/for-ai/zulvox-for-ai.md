# Zulvox for AI

Auto-generated from `zulvox-contract` v3.4.0 (schema v1, Query API v1.0.0). Do not edit manually; run `zulvox docgen`.

## What Zulvox Is

Zulvox is an AI-first, deterministic 3D mesh + 2D game engine written in Rust and driven over MCP (`zulvox-mcp`). A project contains `zulvox.project.json` and scene files (`*.scene.json`) validated strictly against `zulvox-contract` (`deny_unknown_fields`).

- **Coordinates (3D):** Right-handed, `+X` right, `+Y` up, `-Z` forward; metres; radians (unless field ends in `Deg`).
- **Coordinates (2D):** Planar `XY` (`+X` right, `+Y` up), `Z` sort depth, `pixelsPerUnit` mapping.
- **Rotations:** Unit quaternions `[x, y, z, w]`; positions: `[x, y, z]` arrays.
- **Tick Rate vs. Render FPS:** Simulation runs on configurable fixed `meta.tickRate` (`1..=240` Hz, default `60`). Rendering (M3+) is unlocked and interpolated.

## Built-in Assets

- `builtin:box`
- `builtin:sphere`
- `builtin:capsule`
- `builtin:cylinder`
- `builtin:plane`
- `builtin:quad`
- `builtin:pixel`

## Gameplay Scripting (`@zulvox/api` / QuickJS)

Gameplay behaviours are written in strict **TypeScript** (ES2020 lib only — zero DOM/Node globals), typechecked against `@zulvox/api` (`zulvox://docs/api.d.ts`), transpiled with Oxc, and executed in an isolated embedded **QuickJS** (`rquickjs`) VM.

- **Lifecycle exports:** `init(ctx)`, `update(ctx, dt)`, `updateAll(ctx, dt, batch)`, `onTrigger(ctx, other, phase)`, `onCollision(ctx, other, phase)`, `onEvent(ctx, event)`, `onReset(ctx)` (called after `ui-reset` / `POST /reset` restores the tick-0 snapshot; not invoked on raw rollback `World::restore`).
- **Pre-tick external events:** Events queued outside `World::step_tick` (`ui-click`, `<action>`, `ui-escape`, `mouse-look-state`) are tracked via `last_script_event_seq` on `World` / `WorldSnapshot` and delivered to `onEvent(ctx, event)` on the next simulation tick.
- **Deterministic sandbox:** `Math.random()` uses per-tick ChaCha8 streams (`(seed, streamId, tick, drawIndex)`); `Date.now()` and `performance.now()` return simulation time in milliseconds; `eval` and DOM/Node globals are blocked statically and at runtime.
- **Budgets & isolation:** Per-call interrupt budgets and heap limits stop runaway scripts and disable only the offending module.
- **Batch & typed-array performance:** Prefer `updateAll(ctx, dt, batch)` + `ctx.world.positions(entities)` (`Float32Array`), `ctx.world.nearestMany(from, to, radius)` (`Int32Array`), `ctx.world.raycastMany(from, dir, maxDist?)` (`Float32Array`), and targeted `ctx.events.emitTo(target, name, data)`.
- **Build gate & hot reload:** Run `zulvox build <project> --require-tsc --json` (or MCP `script_check({ requireTsc: true })`) before running; swap updated modules without losing `ctx.state` via `POST /live/reload/module` (or MCP `play_reload_module`).

## Rendering & Visual Perception (`wgpu` / `/inspect`)

Rendering lives strictly inside `zulvox-render` (`wgpu` 3D PBR + 2D sprites/tilemaps + glTF 2.0/GLB + native `winit` Play window).

- **Unlocked FPS + interpolation:** `zulvox run <proj> --window [--present-mode vsync|mailbox|immediate] [--fps-cap N]` renders freely while stepping fixed ticks at `meta.tickRate` (`1..=240` Hz) and interpolating `prev_transform` → `transform`.
- **Offscreen GPU capture:** `zulvox run <proj> --offscreen [--screenshot out.png] [--serve]` renders PNG frames without opening a window.
- **Query API visual & UI endpoints:** `GET /frame.png`, `POST /render` (supports optional `uiScale`), `POST /inspect` (`R32Uint` entity ID + linearized `R32Float` depth buffer: `topVisible`, `focus` occlusion/ground-gap audit, `tone` stats, `pixelPick`), `GET /cameras`, `GET /camera/project`, `GET /camera/ray`, `GET /ui`, `GET /ui/layout`, `POST /ui/click` (`{ nodeId }` or `{ id }` or `{ x, y }`, sharing the exact dispatch path with `window.rs`), and `POST /reset` (restores tick-0 snapshot, unpauses, invokes `onReset`).
- **MCP `view` toolset:** Enable via `tools_enable(["view"])` for `view_render`, `view_inspect`, `view_cameras`, and `view_project` (after `play_start({ offscreen: true })`).

## UI Tree IR (`SceneDocument.ui`)

Scenes may declare an optional `ui` tree (`UiDocument`: `schemaVersion`, `id`, `name`, `root`) using `UiNode` widgets (`container`, `panel`, `text`, `button`, `badge`, `progress-bar`, `image`, `spacer`) styled via `UiStyle` flexbox properties (`display`, `direction`, `alignItems`, `justifyContent`, `position`, offsets, dimensions/percentages, `flexGrow`, `padding`, `gap`, colors, border, `fontSize`, `opacity`).

- **Layout & Critic:** `zulvox-ui` computes deterministic logical-pixel layout rectangles with `taffy`, resolves `textKey` and `{binding}` templates against `World::ui_bindings()` (using `ui.sampleBindings` or realistic token samples during audits), and flags `ui-*` rules (`ui-duplicate-id`, `ui-missing-text-key`, `ui-offscreen`, `ui-overlap`, `ui-tiny-hit-target`, `ui-text-overflow`, `ui-low-contrast`, `ui-zero-size`, `ui-unhandled-action`).
- **HiDPI / 4K Scaling:** Layout, `UiUniforms.viewport`, hit-testing (`cursor / uiScale`), and `gfx-overlay-modal` all run in logical pixels with a `1024x1024` mipmapped `ab_glyph` atlas. Effective `uiScale` comes from `SettingsDocument.uiScale` (Row 15 in the Graphics Settings overlay) or `manifest.ui.scaleMode` (`"dpi"` default, `"reference_height"`, `"physical"`).

## Project Manifest (`zulvox.project.json`) — Window & UI Config

- **`window.width` / `window.height` / `window.title`:** Initial logical window size (`1280x720` default) and title.
- **`window.presentMode` / `window.fpsCap`:** Swapchain presentation (`vsync`, `mailbox`, `immediate`) and optional render FPS cap.
- **`window.builtinGraphicsOverlay`:** Controls the built-in `[F10]` / `Escape` Graphics Settings modal: `"button"` (default floating button + hotkey), `"hotkey_only"` (hotkey only), or `"disabled"` (`Escape` emits `ui-escape` instead of opening the modal).
- **`ui.scaleMode` / `ui.referenceHeight`:** Optional HiDPI scaling policy (`"dpi"` follows OS `scale_factor`, `"reference_height"` scales by `physicalHeight / referenceHeight` default `720`, `"physical"` disables auto scaling).
- **`ui.validationViewports`:** Optional list of `[width, height]` viewports audited by `ui_check`, `critic_check_ui`, and `ui_write` (when omitted, defaults to `1280x720`, `1920x1080`, `800x600`, plus `window.width x window.height`).
- **`ui.sampleBindings`:** Optional `{key}` -> sample string map used during static UI audits so `{binding}` templates measure realistic runtime widths.
- **`SettingsDocument.uiScale`:** Optional user override persisted in `settings.json` (`null` = Auto, clamped `0.5..=4.0`).

## Built-in UI Actions & Runtime Events

Built-in UI actions are intercepted identically by `window.rs`, `POST /ui/click`, and `selftest` `{ "uiClick": "<nodeId>" }` steps:

| Action Pattern | Behavior |
| :--- | :--- |
| `ui-toggle-pause` | Toggle simulation pause state (`world.clock.paused`). |
| `ui-reset` | Restore the initial tick-0 snapshot, clear `paused`, close the built-in overlay, and invoke script `onReset(ctx)`. |
| `ui-open-graphics-settings` | Open the built-in Graphics Settings overlay modal (`gfx-overlay-modal`), save prior pause state, and pause simulation. |
| `ui-close-graphics-settings` | Close the built-in Graphics Settings overlay modal and restore prior pause state. |
| `ui-graphics-save` | Persist active graphics settings and `uiScale` to `settings.json`. |
| `ui-graphics-reset` | Reset graphics settings to High preset defaults (preserving `presentMode`) and reset `uiScale` to Auto. |
| `ui-graphics-preset:<low|medium|high|ultra>` | Switch graphics quality preset while preserving `presentMode`. |
| `ui-graphics-upscaler:<off|tsr|dlss>` | Switch upscaler mode (`off`, `tsr`, or `dlss`) and set preset to `custom`. |
| `ui-graphics-rt:<off|shadows|reflections|rtx_lighting|path_tracing>` | Switch DXR ray-tracing mode and set preset to `custom`. |
| `ui-graphics-ui-scale:<auto|0.75|1.0|1.25|1.5|1.75|2.0|2.5|3.0>` | Override the effective UI scale factor (`auto` follows DPI / `ui.scaleMode`; finite values clamped to `0.5..=4.0`). |
| `ui-graphics-window-mode:<windowed|windowed_fullscreen|fullscreen>` | Switch native window presentation mode (`windowed`, `windowed_fullscreen` / `borderless_fullscreen`, or `fullscreen`). |
| `ui-graphics-resolution:<W>x<H>` | Switch display window resolution (`W` in `64..=7680`, `H` in `64..=4320`). |
| `ui-graphics-render-res:<auto|W>x<H>` | Switch decoupled internal render resolution (`auto` or `<W>x<H>` with `W` in `64..=7680`, `H` in `64..=4320`). |
| `ui-audio-bus:<master|music|sfx|ambient|ui>[:<0..1>]` | Set volume on an audio mixer bus directly (`ui-audio-bus:master:0.8`) or bind a `slider` widget (`ui-audio-bus:master`). |
| `ui-dialogue-advance` | Advance the active dialogue node along its `next` edge or end it when `end: true`. |
| `ui-dialogue-choose:<index>` | Select an available dialogue choice by zero-based index (`0..=63`). |
| `ui-dialogue-close` | Close the active dialogue graph immediately. |
| `ui-scene-load:<scenePath>` | Transition to a relative `.scene.json` scene at the next tick boundary (`v3.1.0`). |
| `ui-input-rebind:<action>` | Enter key/button capture mode for `<action>` and persist to `settings.json` (`v3.1.0`). |
| `ui-input-rebind-reset` | Clear all runtime input rebinding overrides and restore manifest defaults (`v3.1.0`). |
| `ui-net-host` | Open or start hosting a multiplayer lobby session (non-digested, `v3.4.0`). |
| `ui-net-join:<addr>` | Join a multiplayer host (`host:port`, `spectator:host:port`, or `ws://`/`wss://` relay room; non-digested, `v3.4.0`). |
| `ui-net-ready` | Toggle ready state inside the active multiplayer lobby (non-digested, `v3.4.0`). |
| `ui-net-leave` | Leave the active multiplayer lobby or spectator session (non-digested, `v3.4.0`). |

Runtime events delivered to QuickJS `onEvent(ctx, event)` and `GET /events`:

| Event | Source | Payload Schema | Description |
| :--- | :--- | :--- | :--- |
| `ui-click` | `ui` | `{ "nodeId": string, "action": string | null }` | Emitted when an interactive UI node is clicked (followed by an event named `<action>` when `action` is set). Preserved across ticks for QuickJS `onEvent`. |
| `ui-escape` | `ui` | `{}` | Emitted when Escape is pressed and `window.builtinGraphicsOverlay` is `"disabled"`. |
| `ui-change` | `ui` | `{ "nodeId": string, "action": string | null, "value"?: number, "checked"?: boolean, "selectedIndex"?: number, "option"?: string, "text"?: string }` | Emitted when an interactive widget (`slider`, `toggle`, `dropdown`, `text-input`) changes value. |
| `ui-focus` | `ui` | `{ "nodeId": string | null }` | Emitted when keyboard or gamepad UI focus moves to a widget. |
| `mouse-look-state` | `window` | `{ "captured": boolean }` | Emitted when pointer-lock / mouse-look capture changes state. |
| `trigger-enter` | `physics` | `{ "isSensor": true }` | Emitted when a body enters a sensor/trigger collider (also invokes `onTrigger(ctx, other, "enter")`). |
| `trigger-exit` | `physics` | `{ "isSensor": true }` | Emitted when a body exits a sensor/trigger collider (also invokes `onTrigger(ctx, other, "exit")`). |
| `contact-start` | `physics` | `{ "isSensor": false }` | Emitted when two solid colliders begin touching (also invokes `onCollision(ctx, other, "start")`). |
| `contact-end` | `physics` | `{ "isSensor": false }` | Emitted when two solid colliders stop touching (also invokes `onCollision(ctx, other, "end")`). |
| `goal-reached` | `world` | `{ "goalId": string }` | Emitted the first time a player reaches a `goal` entity or script calls `ctx.world.reachGoal`. |
| `fell-out` | `world` | `{ "minY": number }` | Emitted when a controllable player entity drops below `meta.bounds.min[1]`. |
| `audio-play` | `script|world` | `{ "asset": string, "position"?: [number, number, number], "volume"?: number, "spatial"?: boolean, "loop"?: boolean, "bus"?: "master" | "music" | "sfx" | "ambient" | "ui", "attenuation"?: "linear" | "inverse" | "exponential", "refDistance"?: number, "rolloff"?: number }` | Queues a non-digested `AudioCue` for playback by the active audio backend. |
| `vfx-burst` | `script|world` | `{ "id"?: string, "preset"?: string, "position"?: [number, number, number], "count"?: number, "seed"?: number }` | Triggers a deterministic one-shot VFX particle burst outside `StateDigest`. |

## Spatial Audio (`AudioCue` / `zulvox-audio`)

Audio playback stays strictly outside `StateDigest` hashing so sound hardware never affects simulation determinism.

- **Simulation cues:** `World::play_sound(...)` and `audio-play` events (reading optional `asset`, `position`, `volume`, `spatial`, `loop` from event `data`) queue `AudioCue` entries drained by the runtime via `World::drain_audio_cues()`.
- **Mixer & synthesis:** `zulvox-audio` provides deterministic procedural synth presets and optional `cpal` audio output with spatial distance attenuation.

## Procedural Generation (`zulvox-procgen`)

`zulvox-procgen` generates deterministic seeded assets directly from parameters (meshes, procedural textures, and room/level layouts) using `rand_chacha` so generated scenes and props are reproducible across runs.

## Automated Playtesting (`critic.play`)

`zulvox-playtest` drives scripted/goal-seeking inputs against headless `zulvox-sim` worlds to catch gameplay defects early and emit `playtest-*` findings (`playtest-no-player`, `playtest-goal-unreachable`, `playtest-softlock-stuck`, `playtest-fell-out`, `playtest-script-error`).

## Skeletal Animation (`animator` / `zulvox-anim`)

Entities may carry an `animator` component (`clip`, `playing`, `loop`, `speed`, `blendS`, `autoLocomotion`). `zulvox-anim` loads glTF/GLB skins and animation clips, evaluates crossfaded skeletal poses, and auto-blends locomotion states.

## Navigation & Steering (`navAgent` / `zulvox-nav`)

Autonomous actors use `navAgent` (`mode`: `patrol|chase|flee|wander|idle`, `speed`, `radius`, `target`, `waypoints`, `aggroRange`, `stopDistance`, `loopPatrol`). `zulvox-nav` provides **layered grid pathfinding** in 3D (multi-layer 2.5D walkable height spans supporting stacked bridges, ramps, and underpasses—not a volumetric 3D navmesh) and 8-neighbor grid pathfinding in 2D, with off-mesh jump/drop/portal links (`navLink`), weighted `<1.0`/`>1.0` cost zones (`navCostZone`), dynamic carving obstacles (`navObstacle`), Dijkstra-validated optimality, and deterministic steering velocities.

## Procedural Terrain (`terrain` / `zulvox-terrain`)

Heightfield worlds are authored declaratively with the `terrain` component (`width`, `depth`, `size`, `heightScale`, `seed`, ordered `ops`: `fbm`, `raise-lower`, `flatten`, `smooth`, `path-carve`, `terrace`, `clamp`, and optional elevation tint colors). `zulvox-terrain` synthesizes deterministic heightmaps and meshes.

## Particle VFX (`vfx` / `zulvox-vfx`)

Particle emitters use the `vfx` component (`preset`, `rate`, `burst`, `lifetimeS`, `speed`, `size`, `gravity`, `spreadDeg`, `colorStart`, `colorEnd`, `maxParticles`, `loop`, `playing`, `seed`). `zulvox-vfx` simulates deterministic ChaCha8-seeded particles outside simulation `StateDigest` hashing.

## `@zulvox/ui` TSX/CSS Compilation

In addition to raw `SceneDocument.ui` JSON, Zulvox compiles declarative **`@zulvox/ui` TSX + CSS** views down to canonical `UiDocument` trees (`taffy` flexbox layout, `ui-*` critic checks, and GPU `UiPass` rendering). Static compilation rejects dynamic runtime DOM/browser APIs so authored HUDs and menus remain deterministic, inspectable, and hot-reloadable.

## Shared Workspace Service & Live Presence

The Shared Workspace Service daemon coordinates multiple clients (CLI, MCP agents, and human editors) over a single authoritative project workspace with transaction locks, revision broadcasts, undo/redo history, and live presence (active actors, selected entities, and viewport cameras) so concurrent edits never silently clobber each other.

## Supervisor Editor (`zulvox-editor`)

`zulvox-editor` is a native `winit` + `wgpu` + `egui` desktop shell sharing `WgpuRenderer` directly with the engine viewport. It lets humans orbit and inspect the live scene with camera overrides, edit entities/components via the Shared Workspace Service, review critic diagnostics, and supervise AI-driven changes in real time.

## Custom WGSL Surface Shaders (`shader` / `shaderParams`)

3D meshes (`mesh.shader` / `mesh.shaderParams`) and 2D sprites (`sprite.shader` / `sprite.shaderParams`) accept an optional `"kind": "shader"` asset key defining `fn shade_surface(in: SurfaceInput) -> vec4<f32>` and up to 4 `vec4<f32>` slots mapped via `p0`..`p3` then sorted keys. On 2D sprites the unlit-2D branch (`d.pbr_flags.z >= 0.5`) returns `shade_surface(surf)` directly with alpha blending (discarding `a < 0.01`) and skips 3D lighting, shadows, IBL, fog, and ACES tonemapping. Sprites also accept `sprite.paletteLut` (1D palette LUT texture indexed by the sprite red channel). User shaders are sandboxed and validated offline with `naga` (`wgsl-in`). See `zulvox://docs/shader-wgsl` and built-in templates `crystal_pulse`, `hologram_scan`, `lava_flow`, and `toon_rim`.

## Prefabs (`*.prefab.json`)

Reusable entity subtrees are stored as `PrefabDocument` JSON (`schemaVersion`, `id`, `name`, `description`, `assets`, `entities`). Instantiation prefixes child IDs (`<prefix>__<localId>`), rotates/scales child offsets around the root pivot, remaps `parent`/`camera.target`/`navAgent.target`, records `entity.prefab` provenance, and applies component/shorthand overrides.

## Persistence, Settings & Localization

`SaveSlotDocument` stores deterministic save state (`slot`, `scene`, `tick`, `seed`, `goalsReached`, `playerPosition`, `data`, `stateDigest`) protected by a canonical SHA-256 `checksum`. `SettingsDocument` persists audio, `presentMode`, `fpsCap`, window size, and `locale`. `StringsCatalog` resolves UI text with fallback `active locale -> en -> scene.meta.strings -> key`, audited via `StringsAuditReport`.

## Flight Recorder Profiler (`zulvox-profiler`)

`zulvox-profiler` is a zero-GPU ring-buffer tick profiler (`DEFAULT_RING_CAPACITY = 600`) capturing per-tick `TickSample` timings, computing `ProfileSummary`, diagnosing root causes via `ProfileWhyReport`, and comparing baseline vs. current runs via `diff_profiles`.

## Standalone Export & Packaging (`zulvox-export` / `zulvox-player`)

Projects export to deterministic standalone bundles targeting `windows`, `linux`, or `web` using the checksummed **`ZPAK`** archive format (magic header + SHA-256-verified footer).

- **CLI commands:** `zulvox export` (preflight + bundle), `zulvox export-verify` (verify `.zpak` integrity and optional smoke/self-test), and `zulvox export-matrix` (multi-target build matrix).
- **Standalone player:** `zulvox-player` boots an exported `.zpak` directly with zero editor/MCP/workspace dependencies (`--no-default-features` omits window/GPU crates for headless verification).
- **MCP `export` toolset:** Enable via `tools_enable(["export"])` to run export, verification, and matrix builds from agents. Failures emit `export-preflight-failed` or `export-pak-corrupted`.

### Export Target Feature Parity

Every generated `export-manifest.json` includes a `featureParity` block describing exact runtime support:

| Target | Renderer | Rapier Physics | QuickJS Scripts | `SceneDocument.ui` & `ui-click` | Built-in Graphics Overlay | Audio |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `windows`, `linux`, `macos` | Native `wgpu` (DX12/Vulkan/Metal) | Yes | Yes | Yes | Yes | `cpal` + `symphonia` |
| `android`, `ios` | Native scaffold (`wgpu` / project template) | Yes | Yes | Yes | Yes | `cpal` + `symphonia` |
| `web` | WebGPU / WebGL2 / Canvas2D | No | No | No | No | Web Audio API |

> Note: `web` exports currently render scenes, `.glb` assets, and a localized strings sidebar; they do not execute QuickJS gameplay scripts or `SceneDocument.ui` HUD/button overlays yet.

## v1.0.0 Release & Ecosystem

Zulvox `v1.0.0` freezes the `schemaVersion: 1` contract, Query API `v1.0.0`, and MCP protocol `2025-03-26`.

- **Contract freeze:** Verify canonical schemas, built-in assets, component kinds, and rule codes with `zulvox contract-freeze` (e.g. `--check docs/contract/v1.0.0-freeze.json`).
- **Streamable HTTP MCP:** Run `zulvox-mcp serve --http` for remote/multi-client Streamable HTTP transport alongside standard stdio MCP.
- **Client installer:** Run `zulvox-mcp install` to configure MCP clients automatically.
- **Asset generation hooks:** Opt-in `.zulvox/asset-gen.json` hooks default to disabled (`enabled: false`, `allowExternalCommands: false`). The safe built-in `procgen-local` provider remains available deterministically without invoking external commands; invoking disabled external hooks emits `asset-gen-disabled`.

## v1.1.0 Real-Time Directional Shadows & HDR Post-FX

Zulvox `v1.1.0` keeps `schemaVersion: 1` backwards-compatible while adding optional scene-level shadow mapping and HDR post-processing under `meta.environment`:

- **`environment.shadows` (`ShadowConfig`):** Optional directional shadow map settings: `enabled` (default `true`), `resolution` (power-of-two `256..=4096`, default `2048`), `orthoExtent` (default `28.0`), `bias` (default `0.0018`), `normalBias` (default `0.035`), `softness` (default `1.25`), `strength` (`0.0..=1.0`, default `0.85`). Invalid values emit `shadow-config-invalid`.
- **`environment.postFx` (`PostFxConfig`):** Optional linear HDR post-FX pipeline: `enabled` (default `true`), `exposure` (`> 0`, default `1.05`), `bloom` (`BloomConfig`: `enabled`, `threshold` default `1.0`, `knee` default `0.5`, `intensity` default `0.38`, `radius` default `1.5`), `vignette` (`0.0..=1.0`, default `0.18`), `saturation` (`0.0..=3.0`, default `1.04`), `contrast` (`0.2..=3.0`, default `1.0`), `chromaticAberration` (`0.0..=0.05`, default `0.0`). When `enabled` is `true` and `bloom` is omitted, the renderer applies `BloomConfig::default()`. Invalid values emit `postfx-config-invalid`.
- **Custom WGSL shaders:** `FrameUniforms` extends to 768 bytes with `light_view_proj`, `shadow_params`, and `shadow_extra`, plus `@group(3)` depth/comparison-sampler bindings and uniform-control-flow 3x3 PCF `sample_shadow_pcf`. Fragment output returns linear HDR when `shadow_extra.z > 0.5` or ACES-tonemapped sRGB-ready RGB otherwise.

## v1.2.0 Cascaded Shadows, SSAO, SSR & PBR Materials

Zulvox `v1.2.0` extends `schemaVersion: 1` additively (100% backwards-compatible with `v1.0.0`/`v1.1.0` scenes):

- **`environment.shadows` CSM extensions (`ShadowConfig`):** `cascades` (`1..=3`, default `3`), `cascadeLambda` (`0.0..=1.0`, default `0.65`), `maxDistance` (`> 0.0`, default `70.0`). Invalid values emit `shadow-config-invalid`.
- **`environment.postFx.ssao` (`SsaoConfig`):** Optional screen-space ambient occlusion: `enabled` (default `true`), `radius` (`> 0`, default `0.75`), `bias` (`>= 0`, default `0.03`), `intensity` (`>= 0`, default `1.0`), `samples` (`8..=32`, default `16`). Invalid values emit `postfx-config-invalid`.
- **`environment.postFx.ssr` (`SsrConfig`):** Optional screen-space reflections: `enabled` (default `true`), `maxSteps` (`4..=128`, default `32`), `maxDistance` (`> 0`, default `24.0`), `thickness` (`> 0`, default `0.35`), `maxRoughness` (`0.0..=1.0`, default `0.55`), `intensity` (`>= 0`, default `0.65`). Invalid values emit `postfx-config-invalid`.
- **`mesh` PBR maps & emissive (`MeshComponent`):** Optional texture keys (`albedoMap`, `normalMap`, `metallicRoughnessMap`, `emissiveMap`, `aoMap`, checked via `dangling-asset`), scalars (`metallic`, `roughness` in `0.0..=1.0`; `normalScale >= 0.0`; `emissiveStrength >= 0.0`), and hex color `emissive`. Invalid scalar/color fields emit `pbr-material-invalid`.
- **Custom WGSL shader wrapper v1.2.0:** `FrameUniforms` stays 768 bytes, `DrawUniform` extends to 272 bytes (`emissive_factor`, `map_flags`), `@group(2)` binds 7 PBR texture/sampler slots, `@group(3)` binds `texture_depth_2d_array` + `sampler_comparison` + `ShadowUniforms` (816 bytes), using `textureSampleCompareLevel` with `sample_csm_shadow` / `sample_shadow_layer_pcf`, `oct_encode`, and dual entry points `fs_main` and `fs_main_hdr`.

## v1.3.0 IBL Environment Cubemaps, Depth of Field & Motion Blur

Zulvox `v1.3.0` extends `schemaVersion: 1` additively (100% backwards-compatible with `v1.0.0`/`v1.1.0`/`v1.2.0` scenes):

- **`environment.ibl` (`IblConfig`):** Optional image-based lighting and skybox configuration: `enabled` (default `true`), `preset` (`IblPreset`: `procedural_sky|studio|sunset|night|equirect`, default `procedural_sky`), `environmentMap` (optional texture asset key declared in `scene.assets`, required non-empty when `preset` is `equirect`, checked via `dangling-asset`), `intensity` (`>= 0.0`, default `1.0`), `skybox` (default `true`), `rotationDeg` (finite, default `0.0`), `resolution` (power-of-two `32..=512`, default `128`). Invalid values emit `ibl-config-invalid`.
- **`environment.postFx.dof` (`DofConfig`):** Optional bokeh Depth of Field pass: `enabled` (default `true`), `focusDistance` (`> 0.0`, default `10.0`), `focusRange` (`> 0.0`, default `4.0`), `maxBlur` (`0.0..=16.0`, default `4.5`), `bokehSamples` (`8..=32`, default `16`). Invalid values emit `postfx-config-invalid`.
- **`environment.postFx.motionBlur` (`MotionBlurConfig`):** Optional velocity-based Motion Blur pass: `enabled` (default `true`), `intensity` (`0.0..=2.0`, default `0.5`), `samples` (`4..=16`, default `8`), `maxVelocity` (`> 0.0 && <= 0.25`, default `0.06`). Invalid values emit `postfx-config-invalid`.
- **Custom WGSL shader wrapper v1.3.0:** `FrameUniforms` remains 768 bytes and `DrawUniform` remains 272 bytes; `ShadowUniforms` extends to 832 bytes by appending `ibl_params: vec4<f32>` at bytes `816..832` (`x = ibl_intensity`, `y = max_prefilter_lod`, `z = cos(rotation_rad)`, `w = sin(rotation_rad)`). `@group(3)` extends to 7 bindings (`t_shadow_array`, `s_shadow`, `shadow_u`, `t_ibl_irradiance`, `t_ibl_prefilter`, `t_brdf_lut`, `s_ibl`) with `rotate_ibl_dir` and `fresnel_schlick_roughness` split-sum sampling when `shadow_u.ibl_params.x > 0.0`.

## v1.4.0 HD Renderer Tier (Deferred, Virtual Geometry, RT-GI, Clouds & Ocean)

Zulvox `v1.4.0` extends `schemaVersion: 1` additively (100% backwards-compatible with `v1.0.0`–`v1.3.0` scenes) while keeping `FrameUniforms` (768 B), `DrawUniform` (272 B), `ShadowUniforms` (832 B), and `@group(0)`..`@group(3)` unchanged:

- **Render profile (`manifest.render.profile`):** Supports `"standard"` (default forward renderer) and `"hd"` (HD renderer tier enabling deferred G-buffer, virtual geometry, ray-traced/voxel GI, volumetric clouds, and ocean passes).
- **`environment.deferred` (`DeferredConfig`):** Optional deferred G-buffer lighting configuration: `enabled` (default `true`), `maxLights` (`8..=64`, default `64`). Invalid values emit `hd-render-config-invalid`.
- **`environment.virtualGeometry` (`VirtualGeometryConfig`):** Optional clustered virtual geometry LOD/culling configuration: `enabled` (default `true`), `clusterSize` (`16..=256`, default `64`), `lodBias` (`-4.0..=4.0`, default `0.0`), `errorThresholdPx` (`0.25..=16.0`, default `1.5`), `frustumCull` (default `true`). Invalid values emit `hd-render-config-invalid`.
- **`environment.gi` (`RtGiConfig`):** Optional ray-traced/voxel global illumination configuration: `enabled` (default `true`), `intensity` (`0.0..=4.0`, default `1.0`), `maxDistance` (`1.0..=64.0`, default `20.0`), `raysPerPixel` (`1..=16`, default `4`), `bounces` (`1..=4`, default `2`), `voxelResolution` (power-of-two `16..=64`, default `32`). Invalid values emit `hd-render-config-invalid`.
- **`environment.clouds` (`VolumetricCloudsConfig`):** Optional raymarched volumetric clouds configuration: `enabled` (default `true`), `coverage` (`0.0..=1.0`, default `0.52`), `density` (`0.0..=4.0`, default `0.85`), `altitude` (`10.0..=2000.0`, default `120.0`), `thickness` (`5.0..=1000.0`, default `65.0`), `windSpeed` (`-100.0..=100.0`, default `4.0`), `windDir` (finite non-zero `[x, z]`, default `[1.0, 0.35]`), `steps` (`8..=64`, default `32`), `sunScattering` (`0.0..=2.0`, default `0.75`). Invalid values emit `hd-render-config-invalid`.
- **`environment.ocean` (`OceanConfig`):** Optional Gerstner/FFT ocean surface configuration: `enabled` (default `true`), `waterLevel` (finite, default `0.0`), `extent` (`10.0..=2000.0`, default `240.0`), `waveAmplitude` (`0.0..=8.0`, default `0.42`), `waveFrequency` (`0.02..=4.0`, default `0.22`), `choppiness` (`0.0..=1.5`, default `0.65`), `windSpeed` (`0.0..=20.0`, default `1.2`), `deepColor` (valid hex, default `"#062844"`), `shallowColor` (valid hex, default `"#188996"`), `foamStrength` (`0.0..=2.0`, default `0.75`), `absorption` (`0.01..=4.0`, default `0.38`). Invalid values emit `hd-render-config-invalid`.

## v1.9.0 Multiplayer & Split-Screen

Zulvox `v1.9.0` extends `schemaVersion: 1` additively for deterministic rollback networking and local multi-viewport split-screen:

- **`multiplayer` (`MultiplayerConfig`) on `ProjectManifest` or `SceneMeta`:** `maxPlayers` (`1..=4`, default `2`), `maxRollbackFrames` (`1..=60`, default `8`), `inputDelayFrames` (`0..=16`, default `2`), `desyncCheckInterval` (`0..=600`, default `30`), `inputRedundancy` (`1..=16`, default `6`), and optional `splitScreen` (`SplitScreenConfig`).
- **`splitScreen` (`SplitScreenConfig`):** `enabled` (default `true`), `players` (`1..=4`, `<= maxPlayers`, default `2`), `layout` (`horizontal|vertical|grid`, default `horizontal`), `dividerWidthPx` (`0..=16`, default `4`), `dividerColor` (hex, default `"#0f172a"`), `showPlayerBadges` (default `true`).
- **`playerIndex` (`0..=3`):** Optional on `camera`, `controller`, and `spawn` components. `null` defaults to player `0` to preserve bit-exact single-player digests. Invalid or duplicate camera indices emit `multiplayer-config-invalid`.

## v2.0.0 WebGPU/WebGL2 Web Export, macOS (Metal), Mobile & Signing

Zulvox `v2.0.0` extends `schemaVersion: 1` additively with cross-platform distribution metadata, full PBR WebGPU/WebGL2 web export parity, macOS Metal `.app`, Android Gradle, iOS XcodeGen pipelines, and code-signing/notarization helpers:

- **`distribution` (`DistributionConfig`) on `ProjectManifest`:** Optional metadata block: `version` (default `"1.0.0"`), `bundleId` (reverse-DNS Apple ID), `androidPackage` (reverse-DNS Java/Kotlin `applicationId`), `appleTeamId`, `macosMinVersion` (`"13.0"`), `iosMinVersion` (`"16.0"`), `androidMinSdk` (`21..=36`, default `26`), `orientation` (`landscape|portrait|auto`), `signingIdentity` (public CN/Developer ID only — never private keys), `timestampUrl` (`https://...`), `webBackend` (`auto|webgpu|webgl2|canvas2d`), `webSri` (default `true`). Invalid fields emit `distribution-config-invalid`.
- **Export targets (6):** `windows`, `linux`, `macos` (`.app` bundle with `Contents/Resources/<slug>.zpak` + universal arm64/x64 Mach-O embedding + Hardened Runtime notarization scripts), `android` (Gradle Kotlin DSL + `AndroidManifest.xml` + signing script), `ios` (XcodeGen `project.yml` + Metal `Info.plist` + `ExportOptions.plist`), and `web` (WebGPU + WebGL2 + Canvas2D PBR player, `.glb` loader with `KHR_materials_emissive_strength`, Web Audio asset decoding, touch controls, W3C SHA-384 `sri-manifest.json`, upgraded `zulvox_core.wasm`).
- **Signing & integrity CLI/MCP:** Every export writes `SHA256SUMS.txt`. Use `zulvox export-sign` (or MCP toolset `signing`: `export.sign_probe`, `export.sign_plan`, `export.verify_checksums`) to inspect host toolchains, generate dry-run signing/notarization plans, or verify checksums and Web SRI integrity.

## v2.1.0 Window Modes, Decoupled Render Resolution & Audio Buses

Zulvox `v2.1.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding display window modes, explicit decoupled render resolution, audio bus mixing, and selectable spatial attenuation curves:

- **`WindowMode` (`window.windowMode` & `SettingsDocument.windowMode`):** `windowed` (default), `windowed_fullscreen` (accepts `borderless_fullscreen` / `borderless` aliases), or `fullscreen`. `ProjectWindowConfig` also adds `resizable` (default `true`) and optional paired `renderWidth`/`renderHeight` (`64..=7680` × `64..=4320`). Invalid window dimensions or unpaired render dimensions emit rule #66 `window-config-invalid`.
- **Decoupled Render Resolution (`GraphicsSettings.renderWidth` / `renderHeight`):** Overrides internal scene rendering resolution independently from the display window resolution (supporting both sub-native scaling and supersampling), while UI stays crisp at native display resolution. Built-in UI actions `ui-graphics-window-mode:*`, `ui-graphics-resolution:<W>x<H>`, and `ui-graphics-render-res:<auto|W>x<H>` switch modes/resolutions live.
- **Audio Buses & Attenuation (`AudioBus`, `AudioAttenuation`):** `AudioComponent` adds `bus` (`master`, `music`, `sfx` [default], `ambient`, `ui`), `attenuation` (`linear` [default], `inverse`, `exponential`), `refDistance` (`> 0`), and `rolloff` (`>= 0`). `SettingsDocument` adds optional per-bus volumes `audioMusic`, `audioSfx`, `audioAmbient`, and `audioUi`. Invalid audio component parameters emit rule #67 `audio-config-invalid`.

## v2.2.0 2D Dynamic Lighting, Parallax2D & Physics Joints / Collision Layers

Zulvox `v2.2.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding dynamic 2D lighting/normal maps/parallax layers and deterministic physics joints/collision layer bitmasks:

- **2D Dynamic Lighting & `Parallax2D` (`light2d`, `parallax2d`, `sprite`/`tilemap` extensions):** `Light2dComponent` adds `point`, `spot`, and `directional` 2D lights with virtual Z `height` for tangent-space normal maps (`sprite.normalMap`, `tilemap.normalTileset`) and analytical 2D AABB shadow casting against `tilemap.occluders` (`solid: true` layers) and `sprite.occluder`. `Parallax2dComponent` provides `scrollScale`, `repeatSize`, `autoscroll`, and `offset`. Invalid configs emit rule #68 `light2d-config-invalid` or rule #69 `parallax2d-config-invalid`.
- **Physics Joints & Collision Layers (`joint`, `collider.collisionLayer`/`collisionMask`):** `ColliderComponent` adds `collisionLayer` (default `1`, non-zero enforced by rule #71 `collision-layer-invalid`) and `collisionMask` (default `0xFFFFFFFF`; `0` allowed for raycast-only sensors). `JointComponent` adds deterministic Rapier `fixed`, `hinge` (`revolute`), `slider` (`prismatic`), and `spring` (`distance`) constraints with limits, motors, and `enabled` toggling (validated by rule #70 `joint-config-invalid`).
- **`@zulvox/api` additions:** `RaycastOptions.mask` / `OverlapOptions.mask`, plus `setCollisionGroups(layer, mask)`, `setJointEnabled(enabled)`, `setJointMotor(targetVelocity, maxForce?, damping?)`, and `setJointMotorPosition(targetPosition, stiffness?, damping?, maxForce?)` on `EntityHandle` and `WorldQuery`.

## v2.3.0 Animation Graphs, 2-Bone IK, GPU Indirect Culling, Decals & Reflection Probes

Zulvox `v2.3.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding declarative animation state machines/blend trees, analytical 2-bone IK, GPU-driven indirect culling & instancing, projected decals, and localized reflection probes:

- **Animation Graphs & IK (`*.anim.json`, `animator.graph`, `animator.ikChains`):** `AnimGraphDocument` (`kind: "animgraph"`) declares typed `float`/`bool` parameters, single-clip or 1D/2D `blendTree` states, guarded `transitions` (`crossfadeS`, `exitTime`, `priority`), and tick-deterministic `events` markers emitted onto `EventBus`. `IkChainSpec` solves analytical 2-bone IK (or 1-bone `tipOffset` fallback). Validated by rules #72 `anim-graph-invalid` and #73 `ik-chain-invalid`.
- **GPU-Driven Indirect Culling & Instancing (`environment.virtualGeometry.{gpuCull, hiZOcclusion}`):** Compute frustum + Hi-Z occlusion culling compacts surviving static instances into `culled_draws` + `DrawIndexedIndirectArgs` batches and culls `VirtualMesh` clusters into indirect draw buffers.
- **Projected Decals & Localized Reflection Probes (`decal`, `reflectionProbe`):** Depth-reconstructed oriented box decals stamp onto 3D surfaces in both deferred G-buffer and forward passes (rule #74 `decal-config-invalid`). Box/sphere localized cubemap reflection probes (`texture_cube_array`) blend parallax-corrected reflections over global IBL (rule #75 `reflection-probe-invalid`).
- **`@zulvox/api` additions:** `ctx.anim.{setParam, getParam, state, setIkTarget, clearIkTarget, setIkWeight}` and matching `EntityHandle` helpers (`animState`, `setAnimParam`, `getAnimParam`, `setIkTarget`, `clearIkTarget`, `setIkWeight`).

## v2.4.0 Rich UI Widgets, Focus Navigation, Studio Editor, Moving Platforms & Sequencer

Zulvox `v2.4.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding interactive runtime UI widgets, generalized keyboard/gamepad focus navigation, CSS transitions, Studio Editor upgrades, automatic moving-platform carry, and a deterministic timeline sequencer:

- **Rich UI Widgets & Focus (`UiNodeKind`, `UiFocusNeighbors`, `UiTransitionSpec`):** Added `slider`, `toggle`, `scroll-view`, `dropdown`, and `text-input` widgets with `{ui.<nodeId>.value|checked|option|text}` bindings, built-in `ui-audio-bus:<master|music|sfx|ambient|ui>[:<0..1>]` actions, `ui-change`/`ui-focus` events, `focusNeighbors` navigation, and render-time CSS `transition` interpolation (rules #76 `ui-widget-invalid` and #77 `ui-focus-neighbor-invalid`).
- **Moving-Platform Carry (`controller.carryOnMovingPlatforms`):** Grounded `character3d`/`character2d` controllers inherit per-tick kinematic displacement from their supporting `groundEntity` automatically (default `true`).
- **Deterministic Sequencer (`*.seq.json`, `sequencer`):** `SequenceDocument` (`kind: "sequence"`) animates `position`, `rotation`, `scale`, `visible`, and `fov` tracks with `linear`/`step`/`ease-in`/`ease-out`/`ease-in-out` easing and fires deterministic `EventBus` markers (rule #78 `sequence-invalid`). Controlled via `@zulvox/api` `ctx.sequence.{play, pause, stop, seek, time, isPlaying}`.

## v2.5.0 Audio DSP, Adaptive Music, KTX2/BC7 Compression, Async Streaming, 9-Slice/Unicode UI & WebGPU Parity

Zulvox `v2.5.0` completes the 5-milestone Modern Engine Parity Roadmap while keeping `schemaVersion: 1` and golden `StateDigest` parity intact:

- **Audio DSP & Adaptive Music (`audioZone`, `adaptiveMusic`):** Per-bus stereo biquad `LowPass`/`HighPass` filters, Schroeder/comb-allpass `StereoReverb` presets (`off`/`room`/`hall`/`cavern`/`sanctum`/`cathedral`), sidechain bus ducking, chunked WAV streaming, and beat-quantized stem crossfading (rules #79 `audio-zone-invalid`, #80 `adaptive-music-invalid`). Controlled via `@zulvox/api` `ctx.audio.{setMusicState, setBusFilter, setBusReverb, setBusDucking}`.
- **KTX2 / BC7 / ASTC Textures & Async Streaming:** Pure-Rust KTX2 parser/encoder (`zulvox assets pack-ktx2 --bc7`) with native `TEXTURE_COMPRESSION_BC`/`ASTC` uploads, Mode-6 CPU fallback decode, and non-blocking `AssetStreamQueue` background loading (rule #81 `texture-ktx2-invalid`).
- **UI Polish (`UiStyle.slice`, Unicode Font Paging):** 9-slice `Image`/`Panel` borders and dynamic `ab_glyph` Unicode font atlas paging in `UiPass`.
- **WebGPU Gameplay & UI Parity (`zulvox export --target web`):** Transpiles TypeScript scripts and bundles `zulvox-sim-web.js` + `zulvox-ui-web.js` so exported web builds execute gameplay scripts, triggers, goals, `SceneDocument.ui` overlays, and `selftest/solve.json` verification in both browser and Node.

## v2.6.0 Reusable PBR Materials, Native Pure-Rust FBX Importer, Ribbon Trails & Fog Volumes

Zulvox `v2.6.0` kicks off Wave 2 with pure-Rust production authoring and atmospheric VFX features (`schemaVersion: 1` additive):

- **Reusable PBR Material Assets (`*.mat.json`, `mesh.material`):** Share `MaterialDocument` templates across meshes with clean per-entity inline overrides (`shaderParams` merges cleanly), rule #82 `material-invalid`, and `@zulvox/api` `ctx.entity.setMaterial(key)`.
- **Native Pure-Rust `.fbx` Importer (`GAP-P4`):** Converts binary FBX v7100–v7700 (zlib-compressed via `flate2`) and ASCII FBX directly to `.glb` without requiring external Blender or Assimp.
- **Deterministic Ribbon/Trail VFX (`trail`) & Volumetric Fog Volumes (`fogVolume`):** Tick-sampled camera-aligned 3D/2D ribbon trails inside `zulvox-vfx` (rule #83 `trail-invalid`, `setTrailEmitting`/`clearTrail`), plus Beer-Lambert depth-reconstructed atmospheric box/sphere fog volumes rendered strictly outside `StateDigest` (rule #84 `fog-volume-invalid`).

## v2.7.0 Deterministic Behavior Trees, Dynamic NavObstacles/Links, Splines & Instanced Foliage

Zulvox `v2.7.0` delivers Wave 2 AI, dynamic navigation, and GPU-instanced world authoring (`schemaVersion: 1` additive):

- **Deterministic Behavior Trees (`*.bt.json`, `behavior`):** `BehaviorTreeDocument` (`kind: "behavior"`) with typed snapshotted blackboard (`Bool`/`Float`/`Vec3`/`String`), 12 node kinds (`selector`, `sequence`, `parallel`, `inverter`, `repeat`, `cooldown`, `check-blackboard`, `set-blackboard`, `move-to`, `wait`, `emit-event`, `script-leaf`), rule #85 `behavior-invalid`, and `@zulvox/api` `ctx.ai.*`.
- **Dynamic Navigation (`navObstacle`, `navLink`, `navCostZone`):** Runtime-toggleable carving obstacles (rule #86 `nav-obstacle-invalid`), bidirectional/one-way off-mesh jump/drop/portal links and weighted A* hazard cost zones (rule #87 `nav-link-invalid`), and `@zulvox/api` `setNavObstacleEnabled`/`setNavLinkEnabled`.
- **Splines & Seeded Instanced Foliage (`spline`, `foliage`):** Deterministic Catmull-Rom/cubic Bezier splines with arc-length LUTs (rule #88 `spline-invalid`), `SequenceTrack` `property: "splineProgress"` path following, `ctx.world.sampleSpline`, and ChaCha8-seeded GPU-instanced `foliage` scattering rendered strictly outside `StateDigest` (rule #89 `foliage-invalid`).

## v3.0.0 Dialogue & Quest Graphs, Virtual Cameras & Shake, Bone Sockets & WebGPU v3.0

Zulvox `v3.0.0` completes Wave 2 Modern Engine Parity (`schemaVersion: 1` additive, `api_version() == 3000`):

- **Localized Dialogue & Quest/Flag Graphs (`*.dialogue.json`, `dialogue`):** `DialogueDocument` (`kind: "dialogue"`, schema #11) with `@stringKey` localization, guarded choices (`flag`/`counter`), deterministic `EventBus` effects, rule #90 `dialogue-invalid` (dead ends, unreachable nodes, missing strings), `@zulvox/api` `ctx.dialogue.*`, `{dialogue.*}` / `{quest.*}` UI bindings, and `ui-dialogue-*` built-in actions (hashed under `StateDigest` tag `0xA5` only when active/non-empty).
- **Virtual Camera Rig & Trauma Shake (`virtualCamera`):** Priority-ranked `follow`/`orbit`/`rail`/`dolly` cameras with cubic/linear/ease-in-out blending, deadzone, look-ahead, and trauma-based `cameraShake` (rule #91 `virtual-camera-invalid`, `@zulvox/api` `ctx.camera.*`, strictly outside `StateDigest`).
- **Skeletal `boneSocket` Attachments & Impulse Hit-Reactions (`boneSocket`):** Attaches props/lights/trails to live glTF joint transforms (`hand_r`, `head`, `back`, etc., rule #92 `bone-socket-invalid`) and supports damped deterministic impulse hit-reactions via `triggerHitReaction` (`StateDigest` tag `0xA6` only when active).
- **WebGPU `v3.0.0` Export Polish:** Pure-JS KTX2/BC7 Mode-6/RGBA8 decoding in `zulvox-gpu.js`, Web parity for `material`/`trail`/`spline`/`dialogue`/`virtualCamera`/`hitReaction`, and collapsible in-browser `[F10]` Graphics/Audio/Debug drawer.

## v3.1.0 Multi-Scene Streaming, 2D Sprite Sheet Animation & Enhanced Input

Zulvox `v3.1.0` kicks off Wave 3 (`schemaVersion: 1` additive, `api_version() == 3100`):

- **Multi-Scene Worlds & Additive Streaming (`EntityDoc.persistent`, `streamVolume`):** Deterministic tick-boundary scene transitions (`ctx.world.loadScene`, `ui-scene-load:<scenePath>`) carrying `persistent: true` entities and dialogue flags/counters across scenes, plus `streamVolume` proximity chunks (`ctx.world.loadSubScene`/`unloadSubScene` with deterministic `<prefix>::<id>` prefixing; rules #93 `scene-ref-invalid`, #94 `stream-volume-invalid`).
- **2D Sprite Sheet Flipbooks (`*.spritesheet.json`, `spriteAnimator`):** `SpriteSheetDocument` (`kind: "spritesheet"`, schema #12) defines grid or pixel-rect atlases, clips (`fps`, `loop`), and deterministic frame events. `spriteAnimator` adds auto-locomotion, `flipXFromVelocity`, and `@zulvox/api` `ctx.spriteAnim.*` (rule #95 `spritesheet-invalid`, `StateDigest` tag `0xA7` only when present).
- **Enhanced Input, Rebinding & Game Feel:** Runtime key/button rebinding persisted to `SettingsDocument.inputBindings` (`ui-input-rebind:<action>`, `ui-input-rebind-reset`), hold/chord/double-tap `InputMapConfig.actionTriggers`, deterministic `ControllerComponent.{coyoteTimeS, jumpBufferS}` (`StateDigest` tag `0xA8` only when active), and non-digested `ctx.input.rumble` (rule #96 `input-binding-invalid`).

## v3.2.0 Combat, Stats, Inventory/Loot, Force Volumes, Vehicles & Destructibles

Zulvox `v3.2.0` adds deterministic RPG gameplay and advanced physics (`schemaVersion: 1` additive, `api_version() == 3200`):

- **Stats, Status Effects & Combat (`stats`, `hitbox`, `hurtbox`):** Declarative HP/stamina/mana/attributes with timed `add`/`multiply`/`dot`/`regen` status effects, team & layer/mask combat hitboxes with hit-ID deduplication, invulnerability frames, knockback impulses, damped `hitReaction` (`0xA6`), non-digested `cameraShake`, `@zulvox/api` `ctx.combat.*`, and `{stats.*}` UI bindings (rules #97 `stats-invalid`, #98 `combat-box-invalid`, `StateDigest` tag `0xA9` only when present).
- **Items, Inventory & Loot (`*.items.json`, `inventory`):** `ItemDatabaseDocument` (`kind: "items"`, schema #13) with stacking, equip slots auto-attached to matching `boneSocket`s, deterministic ChaCha8 loot tables, dialogue `has-item`/`give-item`/`take-item` conditions & effects, `@zulvox/api` `ctx.inventory.*`, and `{inventory.*}` UI bindings (rule #99 `items-inventory-invalid`, `StateDigest` tag `0xAA` only when present).
- **Force Volumes, Raycast Vehicles & Destructibles (`forceVolume`, `vehicle`, `destructible`):** Buoyancy/wind/gravity/jump-pad volumes (rule #100 `force-volume-invalid`), deterministic raycast suspension `vehicle` rigs (`ctx.vehicle.*`), and fracture-swap `destructible` props spawning ChaCha8-scattered shards and loot drops (rule #101 `vehicle-destructible-invalid`, `StateDigest` tag `0xAB` only when present).

## v3.3.0 GPU Compute Particles, Terrain Splatting, Post-FX Volumes & Outlines

Zulvox `v3.3.0` delivers high-impact visual presentation upgrades kept strictly outside `StateDigest` (`schemaVersion: 1` additive, `api_version() == 3300`):

- **GPU Compute Particles (`gpuParticles`):** `@compute @workgroup_size(64)` emitter/integrator supporting up to 65,536 particles with 3D curl-noise turbulence, weather presets (`rain`/`snow`/`embers`/`spores`/`dust`/`custom`), optional flipbook grid UVs, soft depth fade, and depth-buffer collision bounce (rule #102 `gpu-particles-invalid`).
- **4-Layer PBR Terrain Splatting & Triplanar Cliffs (`TerrainComponent.{splatLayers, triplanarEnabled, triplanarSlopeThresholdDeg, splatOps}`):** Height/slope auto-weight generation + editable radial splat-brush layers blended across 4 PBR albedo/normal channels with triplanar projection on steep slopes (rule #103 `terrain-splat-invalid`).
- **Localized `postFxVolume`, `.cube` 3D LUTs & Silhouette Outlines (`postFxVolume`, `AssetKind::Lut`, `outline`):** Priority-ranked box/sphere post-FX grading volumes with pure-Rust Adobe `.cube` 3D LUT loading (HDR 3D & SDR 2D paths), plus entity/selection exterior silhouette outlines driven by `MeshComponent.outline` / `SpriteComponent.outline` (rule #104 `postfx-volume-invalid`).

## v3.4.0 Visual Node Graph, Timeline, Debug Wireframes, Watch/REPL & Lobby / Relay

Zulvox `v3.4.0` completes Wave 3 parity (`schemaVersion: 1` additive, 48 components, 108 rules, 14 schemas, `api_version() == 3400`):

- **Studio Node Graph & Timeline Dock (`zulvox-editor`):** Pan/zoom editors for `*.bt.json` (live play-mode running-node glow), `*.dialogue.json` (reachability badges), and `*.anim.json`, plus a multi-track `*.seq.json` Timeline scrubber committing atomic revisions via `Workspace::write_json_asset`.
- **Viewport Debug Wireframes & Watch/REPL Console (`zulvox-editor`, `zulvox-query`):** Toggleable `Show` flags (`colliders`, `joints`, `navigation`, `splines`, `volumes`, `lights`, `boneSockets`), live selected-entity Watch panel, EventBus stream, and loopback-guarded QuickJS REPL (`POST /debug/eval`).
- **Multiplayer Lobby, LAN Discovery, Late-Join Sync, Spectators & WebSocket Relay (`zulvox-net`, `zulvox-query`, `zulvox-export`):** `MultiplayerConfig.lobby` (`NetLobbyConfig`, rule #105 `net-lobby-config-invalid`), built-in `ui-net-host`/`ui-net-join:<addr>`/`ui-net-ready`/`ui-net-leave` actions, `{net.*}` UI bindings, `GET /net/lobby`, `POST /net/lobby/action`, chunked `WorldSnapshot` late-join & read-only spectator rollback sync, UDP LAN discovery beacon/scanner, `zulvox net relay` WebSocket relay server, and `ZulvoxWsRelayClient` in WebGPU bundles.
- **v3.4.0 Engine Parity Extensions (GAP-1..11, 108 rules, 14 schemas):**
  - **Fonts, Pixel UI & Segmented Progress (`GAP-1`, `GAP-3`, `GAP-11`):** `FontDocument` (`*.font.json`), BMFont `.fnt`, `.ttf`/`.otf` via `ProjectUiConfig.defaultFontAsset` & `UiStyle.{fontAsset, fontAntiAlias, imageRendering, sliceInsetsContent}`, `UiNode.{segments, segmentGapPx, orientation, segmentColor}`, and rules `font-invalid` / `ui-slice-overlap`.
  - **Reactive UI & Runtime `ctx.ui` (`GAP-2`):** `UiNode.bindings` (`visible`, `value`, `imageAsset`, `text`, `color`, `background`) and imperative `ctx.ui` (`exists`, `setVisible`, `setText`, `setImage`, `setValue`, `setStyle`, `focus`) strictly outside `StateDigest`.
  - **2D Sprite Shaders, Palette LUTs, Runtime Overrides & Anchors (`GAP-4`, `GAP-5`, `GAP-10`):** `SpriteComponent.{shader, shaderParams, paletteLut}`, `EntityHandle.{setSpriteAsset, setSpriteFlip, setSpriteColor, setSpritePalette, setSpriteVisible}`, rule `sprite-hidden-with-script`, and `Parallax2dComponent.{screenAnchor, screenOffsetPx}`.
  - **Looping Audio, Modal Pause, Input Stack & SceneKind (`GAP-6`, `GAP-7`, `GAP-8`, `GAP-9`):** `AudioComponent.{loopStartS, loopEndS, loopStartSample, loopEndSample, persistent}`, `AdaptiveMusicStem.{syncMode, loopStartS, loopEndS, loopStartSample, loopEndSample}` (`syncMode: "continuous" | "restart_on_active"`), `AdaptiveMusicComponent.persistent`, `@zulvox/api` `ctx.audio.{playMusic, stopBus, restartStem}`, `ScriptComponent.runWhilePaused`, `ctx.time.{setSimulationPaused, simulationPaused}`, `ctx.input.{pushContext, popContext}`, `SceneMeta.sceneKind` (`gameplay|cutscene|menu`), and `selftest` `scene`/`seedState`/`saveData`/`spriteAnimClip`/`entityVisible`/`uiVisible`/`uiImageAsset` assertions (via MCP `critic_selftest({ scene })` and CLI `--scene`).

## Scene Components

Fields marked `*` are required. Unknown keys are refused.

### `camera` (3d|2d)

Defines a perspective (3D) or orthographic (2D) camera. Exactly one camera per scene must set primary: true.

- `kind*`: `fixed|follow|first-person|third-person|orbit|ortho-2d` (default `—`) — Camera rig behavior.
- `projection`: `perspective|orthographic` (default `perspective`) — Projection mode.
- `fov`: `number` (default `60`) — Vertical FOV in degrees (perspective).
- `orthoSize`: `number` (default `10`) — Visible world height in metres (orthographic).
- `pixelsPerUnit`: `number` (default `16`) — Pixels per metre for 2D crisp framing.
- `pixelSnap`: `boolean` (default `false`) — Snap camera translation to pixel grid.
- `primary`: `boolean` (default `false`) — Active main camera.
- `target`: `string` (default `null`) — Entity ID to follow/look at.
- `distance`: `number` (default `null`) — Follow/orbit arm length in metres.
- `near`: `number` (default `0.1`) — Near clip plane in metres.
- `far`: `number` (default `1000`) — Far clip plane in metres.
- `playerIndex`: `integer (0..3)` (default `null`) — Optional owning player index for split-screen multi-viewport rendering.

Example:
```json
{"kind":"fixed","projection":"perspective","fov":60,"primary":true,"near":0.1,"far":500}
```

### `mesh` (3d)

3D renderable mesh referencing a scene asset key or builtin primitive.

- `asset*`: `string` (default `—`) — Scene asset key or builtin:<name>.
- `material`: `string` (default `null`) — Optional material asset key.
- `color`: `string` (default `null`) — Hex tint color (e.g. #ff8844).
- `castShadow`: `boolean` (default `true`) — Casts directional shadows.
- `receiveShadow`: `boolean` (default `true`) — Receives shadows.
- `shader`: `string` (default `null`) — Optional project-relative custom WGSL surface shader path.
- `shaderParams`: `Record<string, [number, number, number, number]>` (default `{}`) — Optional custom vec4 shader parameters packed into p0..p3.
- `albedoMap`: `string` (default `null`) — Optional albedo texture asset key (sRGB).
- `normalMap`: `string` (default `null`) — Optional tangent-space normal map texture asset key.
- `metallicRoughnessMap`: `string` (default `null`) — Optional glTF metallic-roughness texture asset key (G=roughness, B=metallic).
- `emissiveMap`: `string` (default `null`) — Optional emissive texture asset key.
- `aoMap`: `string` (default `null`) — Optional ambient occlusion texture asset key (R channel).
- `metallic`: `number` (default `null`) — Optional scalar metallic override in 0.0..=1.0.
- `roughness`: `number` (default `null`) — Optional scalar roughness override in 0.0..=1.0.
- `normalScale`: `number` (default `null`) — Optional normal map strength multiplier (>= 0.0).
- `emissive`: `string` (default `null`) — Optional emissive hex color (e.g. #ffaa44).
- `emissiveStrength`: `number` (default `null`) — Optional HDR emissive multiplier (>= 0.0).

Example:
```json
{"asset":"builtin:box","color":"#4ea8de","castShadow":true,"receiveShadow":true}
```

### `sprite` (2d)

2D textured or solid-color quad sprite rendered on the XY plane.

- `asset`: `string` (default `null`) — Texture asset key.
- `color`: `string` (default `null`) — Hex tint color.
- `size`: `[number, number]` (default `[1, 1]`) — World size in metres.
- `pixelsPerUnit`: `number` (default `null`) — Override pixels-per-unit.
- `anchor`: `[number, number]` (default `[0.5, 0.5]`) — Normalized pivot.
- `sortLayer`: `integer` (default `0`) — Draw sort layer.
- `order`: `integer` (default `0`) — Order within sort layer.
- `flipX`: `boolean` (default `false`) — Mirror horizontally.
- `flipY`: `boolean` (default `false`) — Mirror vertically.
- `opacity`: `number` (default `1.0`) — Alpha opacity 0..1.
- `visible`: `boolean` (default `true`) — Visibility toggle.
- `normalMap`: `string` (default `null`) — Optional linear tangent-space normal map texture asset key for 2D lighting.
- `lit`: `boolean` (default `false`) — Enable dynamic 2D lighting from `light2d` sources.
- `occluder`: `boolean` (default `false`) — Cast 2D shadows from shadow-casting `light2d` sources.
- `outline`: `OutlineConfig | null` (default `null`) — Optional exterior silhouette outline configuration (`v3.3.0`).
- `shader`: `string | null` (default `null`) — Optional `AssetKind::Shader` asset key for a custom 2D WGSL surface shader (`v3.4.0`).
- `shaderParams`: `Record<string, [number, number, number, number]>` (default `{}`) — Optional custom vec4 shader parameters packed into `in.p0..p3` (`v3.4.0`).
- `paletteLut`: `string | null` (default `null`) — Optional 1D palette LUT texture asset key (indexed by sprite red channel, `v3.4.0`).

Example:
```json
{"color":"#52b788","size":[1,1],"sortLayer":1,"order":0}
```

### `tilemap` (2d)

2D grid tilemap referencing a tileset asset with ASCII legend layers.

- `tileset*`: `string` (default `—`) — Tileset asset key.
- `cellSize`: `[number, number]` (default `[1, 1]`) — Cell size in metres.
- `legend`: `object` (default `{}`) — Character -> tile index map.
- `layers`: `TilemapLayer[]` (default `[]`) — Row strings and solid flag.
- `normalTileset`: `string` (default `null`) — Optional linear tangent-space normal atlas asset key for 2D lighting.
- `lit`: `boolean` (default `false`) — Enable dynamic 2D lighting from `light2d` sources.
- `occluders`: `boolean` (default `false`) — Generate merged 2D shadow occluders from `solid: true` tilemap layers.

Example:
```json
{"tileset":"tiles","cellSize":[1,1],"legend":{"#":1},"layers":[{"name":"ground","sortLayer":0,"rows":["####"],"solid":true}]}
```

### `collider` (3d|2d)

Physics collision or sensor shape. Must match meta.space (3D vs 2D shapes).

- `shape*`: `box|sphere|capsule|cylinder|rect2d|circle2d|capsule2d|trimesh|heightfield` (default `—`) — Collider geometry.
- `size`: `[number, number, number]` (default `null`) — Full extents for box/rect2d.
- `radius`: `number` (default `null`) — Radius for sphere/circle2d/capsule/cylinder.
- `height`: `number` (default `null`) — Total height for capsule/cylinder.
- `center`: `[number, number, number]` (default `[0, 0, 0]`) — Local offset from entity origin.
- `isTrigger`: `boolean` (default `false`) — Sensor volume (no solid push).
- `friction`: `number` (default `null`) — Surface friction override.
- `restitution`: `number` (default `null`) — Bounciness 0..1 override.
- `collisionLayer`: `integer (u32 bitmask)` (default `1`) — Collision membership bitmask (must be non-zero).
- `collisionMask`: `integer (u32 bitmask)` (default `4294967295`) — Collision filter bitmask (`0` permitted for raycast-only targets).

Example:
```json
{"shape":"box","size":[1,1,1],"isTrigger":false}
```

### `rigidbody` (3d|2d)

Physics simulation body (static, dynamic, or kinematic).

- `kind*`: `static|dynamic|kinematic` (default `—`) — Body simulation mode.
- `mass`: `number` (default `null`) — Optional explicit mass in kg.
- `friction`: `number` (default `null`) — Default friction.
- `restitution`: `number` (default `null`) — Default restitution.
- `ccd`: `boolean` (default `false`) — Continuous collision detection.
- `lockAxes`: `LockAxes` (default `null`) — Lock translation/rotation axes.
- `gravityScale`: `number` (default `1.0`) — Gravity multiplier.

Example:
```json
{"kind":"dynamic","mass":1.0,"restitution":0.2}
```

### `controller` (3d|2d)

Deterministic character movement controller (3D, 2D platformer, or 2D top-down).

- `kind*`: `character3d|character2d|topdown2d` (default `—`) — Controller mode matching meta.space.
- `speed*`: `number` (default `—`) — Horizontal movement speed (m/s).
- `jump`: `number` (default `0`) — Jump impulse/speed (m/s).
- `gravity`: `number` (default `null`) — Optional gravity magnitude override.
- `maxFallSpeed`: `number` (default `null`) — Terminal fall speed (m/s).
- `stepHeight`: `number` (default `0.3`) — Auto-step climb height (m).
- `slopeLimitDeg`: `number` (default `45`) — Max walkable slope in degrees.
- `playerIndex`: `integer (0..3)` (default `null`) — Optional owning player index (default null routes player 0 inputs).

Example:
```json
{"kind":"character3d","speed":6.0,"jump":7.0}
```

### `light` (3d)

Scene light source (directional, point, or spot).

- `kind*`: `directional|point|spot` (default `—`) — Light emitter type.
- `color*`: `string` (default `—`) — Hex color (e.g. #fff4e0).
- `intensity*`: `number` (default `—`) — Light intensity.
- `range`: `number` (default `null`) — Attenuation range for point/spot.
- `angleDeg`: `number` (default `null`) — Cone angle in degrees for spot lights.
- `castShadow`: `boolean` (default `false`) — Shadow casting flag.

Example:
```json
{"kind":"directional","color":"#fff6e5","intensity":2.5,"castShadow":true}
```

### `spawn` (3d|2d)

Marks an entity spawn point (e.g. for: "player").

- `for*`: `string` (default `—`) — Actor role ("player", "npc", "item").
- `playerIndex`: `integer (0..3)` (default `null`) — Optional owning player slot index for multiplayer spawning.

Example:
```json
{"for":"player"}
```

### `goal` (3d|2d)

Objective marker tracked by GoalTracker and self-test/playtester.

- `id*`: `string` (default `—`) — Unique goal ID.
- `labelKey*`: `string` (default `—`) — Key in meta.strings.
- `order`: `integer` (default `null`) — Optional strict sequence order 1..=n.

Example:
```json
{"id":"finish","labelKey":"goal.finish","order":1}
```

### `trigger` (3d|2d)

Emits a named event when overlapped by another body (requires collider with isTrigger: true).

- `event*`: `string` (default `—`) — Event name emitted on enter.
- `once`: `boolean` (default `false`) — Fire only once per session.

Example:
```json
{"event":"checkpoint-hit","once":true}
```

### `script` (3d|2d)

Attaches a TypeScript/JavaScript behaviour module (executed in QuickJS from M2 onward).

- `module*`: `string` (default `—`) — Relative module path inside project.
- `props`: `object` (default `{}`) — Typed configuration passed via ctx.props.
- `runWhilePaused`: `boolean` (default `false`) — Keep executing this script's update/onEvent hooks while `ctx.time.simulationPaused` is true (`v3.4.0`).

Example:
```json
{"module":"scripts/door.ts","props":{"locked":true}}
```

### `audio` (3d|2d)

Audio emitter component (active mixer in M4; validated now).

- `asset*`: `string` (default `—`) — Audio asset key.
- `spatial`: `boolean` (default `false`) — 3D/2D distance attenuation.
- `loop`: `boolean` (default `false`) — Loop playback.
- `volume`: `number` (default `1.0`) — Linear volume.
- `autoplay`: `boolean` (default `false`) — Start on scene load.
- `range`: `number` (default `null`) — Max audible distance in metres.
- `bus`: `master|music|sfx|ambient|ui` (default `sfx`) — Audio mixer bus routing target.
- `attenuation`: `linear|inverse|exponential` (default `linear`) — Spatial distance attenuation curve model.
- `refDistance`: `number` (default `null`) — Reference distance inside which spatial gain stays 1.0 (default 1.0 m).
- `rolloff`: `number` (default `null`) — Rolloff factor for inverse/exponential spatial attenuation (>= 0.0, default 1.0).
- `loopStartS`: `number | null` (default `null`) — Optional loop region start time in seconds (`v3.4.0`).
- `loopEndS`: `number | null` (default `null`) — Optional loop region end time in seconds (`v3.4.0`).
- `loopStartSample`: `integer | null` (default `null`) — Optional sample-accurate loop region start frame (`v3.4.0`).
- `loopEndSample`: `integer | null` (default `null`) — Optional sample-accurate loop region end frame (`v3.4.0`).
- `persistent`: `boolean` (default `false`) — Preserve playback across scene transitions until explicitly stopped (`v3.4.0`).

Example:
```json
{"asset":"sfx_jump","spatial":false,"loop":false,"volume":0.8,"bus":"sfx","attenuation":"linear"}
```

### `hud` (3d|2d)

Declarative HUD element binding (rendered in M4; string key validated now).

- `element*`: `string` (default `—`) — HUD widget identifier.
- `textKey`: `string` (default `null`) — Optional key in meta.strings.

Example:
```json
{"element":"objective","textKey":"hud.objective"}
```

### `animator` (3d)

Skeletal animation playback and locomotion blending controller (`zulvox-anim`).

- `clip`: `string` (default `"idle"`) — Active animation clip name.
- `playing`: `boolean` (default `true`) — Whether clip playback advances.
- `loop`: `boolean` (default `true`) — Loop clip when reaching the end.
- `speed`: `number` (default `1.0`) — Playback rate multiplier.
- `blendS`: `number` (default `0.15`) — Crossfade duration in seconds.
- `autoLocomotion`: `boolean` (default `true`) — Auto-switch idle/walk/run/jump clips from velocity.
- `graph`: `string` (default `null`) — Optional `*.anim.json` animation state machine & blend tree asset key (`v2.3.0`).
- `ikChains`: `IkChainSpec[]` (default `[]`) — Optional 2-bone analytical IK chains (with 1-bone tipOffset fallback) (`v2.3.0`).

Example:
```json
{"clip":"idle","playing":true,"loop":true,"speed":1.0,"blendS":0.15,"autoLocomotion":true}
```

### `navAgent` (3d|2d)

Autonomous layered-grid pathfinding and steering agent (`zulvox-nav`).

- `mode*`: `patrol|chase|flee|wander|idle` (default `—`) — Steering behavior mode.
- `speed`: `number` (default `3.5`) — Maximum movement speed (m/s).
- `radius`: `number` (default `0.45`) — Agent navigation clearance radius (m).
- `target`: `string` (default `null`) — Target entity ID for chase/flee modes.
- `waypoints`: `[number, number, number][]` (default `[]`) — Ordered world-space patrol waypoints.
- `aggroRange`: `number` (default `null`) — Optional detection range for chasing.
- `stopDistance`: `number` (default `0.6`) — Arrival stop distance (m).
- `loopPatrol`: `boolean` (default `true`) — Wrap patrol waypoints back to start.

Example:
```json
{"mode":"patrol","speed":3.5,"radius":0.45,"waypoints":[[0,0,0],[4,0,0]],"loopPatrol":true}
```

### `terrain` (3d)

Deterministic sculpted heightfield terrain generated from ordered ops (`zulvox-terrain`).

- `width*`: `integer` (default `—`) — Heightfield grid sample count along X.
- `depth*`: `integer` (default `—`) — Heightfield grid sample count along Z.
- `size*`: `[number, number]` (default `—`) — World-space footprint [width, depth] in metres.
- `heightScale`: `number` (default `1.0`) — Vertical scale multiplier for heights.
- `seed`: `integer` (default `0`) — Deterministic seed for procedural ops.
- `ops`: `TerrainOp[]` (default `[]`) — Ordered ops: fbm, raise-lower, flatten, smooth, path-carve, terrace, clamp.
- `lowColor`: `string` (default `null`) — Hex tint for low elevation band.
- `midColor`: `string` (default `null`) — Hex tint for mid elevation band.
- `highColor`: `string` (default `null`) — Hex tint for high elevation band.

Example:
```json
{"width":33,"depth":33,"size":[32,32],"heightScale":4.0,"seed":7,"ops":[{"op":"fbm","octaves":4,"frequency":0.08,"amplitude":1.0,"lacunarity":2.0,"gain":0.5}],"lowColor":"#334155","highColor":"#cbd5e1"}
```

### `vfx` (3d|2d)

Deterministic particle emitter for sparks, smoke, embers, and bursts (`zulvox-vfx`).

- `preset`: `string` (default `null`) — Optional named preset identifier.
- `rate`: `number` (default `12.0`) — Continuous spawn rate (particles/sec).
- `burst`: `integer` (default `0`) — Immediate burst particle count.
- `lifetimeS`: `[number, number]` (default `[0.5, 1.2]`) — Min/max particle lifetime in seconds.
- `speed`: `[number, number]` (default `[0.8, 2.2]`) — Min/max initial speed (m/s).
- `size`: `[number, number]` (default `[0.18, 0.04]`) — Start and end particle size (m).
- `gravity`: `number` (default `-2.0`) — Vertical acceleration (m/s²).
- `spreadDeg`: `number` (default `35.0`) — Cone spread angle in degrees.
- `colorStart`: `string` (default `"#fde047"`) — Initial hex/RGBA particle color.
- `colorEnd`: `string` (default `"#f9731600"`) — Final hex/RGBA particle color.
- `maxParticles`: `integer` (default `128`) — Maximum live particles for this emitter.
- `loop`: `boolean` (default `true`) — Loop emitter continuously.
- `playing`: `boolean` (default `true`) — Whether emitter spawns particles.
- `seed`: `integer` (default `0`) — Deterministic ChaCha8 stream seed.

Example:
```json
{"preset":"sparks","rate":12,"burst":0,"lifetimeS":[0.5,1.2],"speed":[0.8,2.2],"size":[0.18,0.04],"gravity":-2.0,"spreadDeg":35.0,"colorStart":"#fde047","colorEnd":"#f9731600","maxParticles":128,"loop":true,"playing":true,"seed":0}
```

### `light2d` (2d)

Dynamic 2D light source (`point`, `spot`, or `directional`) illuminating lit sprites/tilemaps with normal-map shading and 2D shadow occluders.

- `kind*`: `point|spot|directional` (default `—`) — Light emission shape.
- `color*`: `string` (default `—`) — Hex light color (e.g. #ffb347).
- `intensity`: `number` (default `1.0`) — Non-negative brightness multiplier.
- `radius`: `number` (default `6.0`) — Falloff radius in metres (`point`/`spot`).
- `coneAngleDeg`: `number` (default `null`) — Full cone angle in degrees for `spot` lights (`(0, 360]`).
- `direction`: `[number, number]` (default `null`) — 2D emission direction vector for `spot`/`directional` lights.
- `castShadows`: `boolean` (default `false`) — Cast analytical 2D shadows against solid tilemap and sprite occluders.
- `shadowSoftness`: `number` (default `null`) — Non-negative 3-tap soft shadow penumbra offset.
- `height`: `number` (default `1.2`) — Virtual Z height above the 2D plane for normal-map shading.

Example:
```json
{"kind":"point","color":"#ffb347","intensity":2.2,"radius":9.0,"castShadows":true,"shadowSoftness":0.15,"height":1.4}
```

### `parallax2d` (2d)

Camera-relative parallax scrolling and optional repeating/autoscroll for a 2D sprite layer.

- `scrollScale`: `[number, number]` (default `[1.0, 1.0]`) — Fraction of camera motion tracked (`[0,0]` pins to camera, `[1,1]` is world-fixed).
- `repeatSize`: `[number, number]` (default `null`) — Optional tiling period along X/Y (`0` disables axis repeat).
- `autoscroll`: `[number, number]` (default `null`) — Constant drift speed in metres/second.
- `offset`: `[number, number]` (default `null`) — Extra world XY offset applied before camera parallax.
- `screenAnchor`: `[number, number] | null` (default `null`) — Normalized viewport anchor `[0..1, 0..1]` (`[0,0]` bottom-left, `[0,1]` top-left) when pinned (`scrollScale: [0, 0]`, `v3.4.0`).
- `screenOffsetPx`: `[number, number] | null` (default `null`) — Logical pixel offset `[dx, dy]` from `screenAnchor` (`+X` right, `+Y` up, `v3.4.0`).

Example:
```json
{"scrollScale":[0.25,0.1],"repeatSize":[20.0,0.0],"autoscroll":[0.15,0.0]}
```

### `joint` (3d|2d)

Deterministic physics impulse joint (`fixed`, `hinge`/`revolute`, `slider`/`prismatic`, or `spring`/`distance`) linking two bodies.

- `kind*`: `fixed|hinge|slider|spring` (default `—`) — Constraint type (aliases: `revolute`, `prismatic`, `distance`).
- `targetEntity*`: `string` (default `—`) — Distinct entity ID with a `rigidbody` or `controller`.
- `localAnchorA`: `[number, number, number]` (default `[0, 0, 0]`) — Local anchor on the owning entity.
- `localAnchorB`: `[number, number, number]` (default `[0, 0, 0]`) — Local anchor on `targetEntity`.
- `axis`: `[number, number, number]` (default `null`) — Hinge/slider local axis vector (defaults: `+Y` 3D hinge, `+X` slider).
- `limits`: `[number, number]` (default `null`) — Optional `[min, max]` angle (rad) or travel (m) limits.
- `motorTargetVelocity`: `number` (default `null`) — Optional target velocity for motorized hinge/slider joints.
- `motorTargetPosition`: `number` (default `null`) — Optional target angle/position for servo hinge/slider joints.
- `motorStiffness`: `number` (default `null`) — Optional position-motor stiffness (`>= 0`).
- `motorDamping`: `number` (default `null`) — Optional motor damping (`>= 0`).
- `motorMaxForce`: `number` (default `null`) — Optional maximum motor impulse/force (`>= 0`).
- `restLength`: `number` (default `null`) — Spring rest distance in metres (auto-computed from anchors when omitted).
- `stiffness`: `number` (default `null`) — Spring stiffness (`>= 0`, default `20.0`).
- `damping`: `number` (default `null`) — Spring damping (`>= 0`, default `2.0`).
- `contactsEnabled`: `boolean` (default `false`) — Allow collision contacts between the joined bodies.
- `enabled`: `boolean` (default `true`) — Enable or disable the constraint dynamically.

Example:
```json
{"kind":"hinge","targetEntity":"post","axis":[0,1,0],"limits":[0.0,1.55],"enabled":true}
```

### `decal` (3d)

Oriented projected decal stamped onto 3D surfaces via depth reconstruction (`v2.3.0`).

- `texture`: `string` (default `null`) — Optional RGBA texture asset key projected across local XZ.
- `color`: `string` (default `"#ffffff"`) — Hex albedo tint color.
- `opacity`: `number` (default `1.0`) — Blend opacity in `[0, 1]`.
- `metallic`: `number` (default `null`) — Optional metallic override in `[0, 1]`.
- `roughness`: `number` (default `null`) — Optional roughness override in `[0, 1]`.
- `normalAngleFadeDeg`: `number` (default `75.0`) — Grazing-angle fade cutoff in degrees `(0, 180]`.
- `sortOrder`: `integer` (default `0`) — Draw order tie-breaker (ascending).

Example:
```json
{"texture":"medallion_decal","color":"#ffffff","opacity":0.95,"normalAngleFadeDeg":70}
```

### `reflectionProbe` (3d)

Localized cubemap reflection probe volume blending over global IBL (`v2.3.0`).

- `shape`: `box|sphere` (default `"box"`) — Volume shape used for falloff and optional box projection.
- `extents`: `[number, number, number]` (default `[6, 6, 6]`) — Half-extents in metres for `box` probes.
- `radius`: `number` (default `6.0`) — Influence radius in metres for `sphere` probes.
- `blendDistance`: `number` (default `1.5`) — Edge fade distance in metres (`>= 0`).
- `intensity`: `number` (default `1.0`) — Probe radiance multiplier (`>= 0`).
- `priority`: `integer` (default `0`) — Selection priority (higher wins when >4 probes exist).
- `preset`: `procedural_sky|studio|sunset|night|equirect` (default `"procedural_sky"`) — Procedural HDR environment preset baked into the probe cubemap.
- `tint`: `string` (default `null`) — Optional hex tint multiplier applied to probe irradiance & prefilter.
- `boxProjection`: `boolean` (default `true`) — Apply parallax-corrected box projection inside `box` probes.
- `rotationDeg`: `number` (default `0.0`) — Cubemap yaw rotation in degrees.
- `resolution`: `integer` (default `64`) — Probe cubemap face resolution (`16..=256`).
- `enabled`: `boolean` (default `true`) — Enable or disable this probe.

Example:
```json
{"shape":"box","extents":[8,4,8],"preset":"studio","tint":"#ffe4b5","boxProjection":true}
```

### `sequencer` (both)

Deterministic timeline sequencer player referencing a `*.seq.json` asset (`v2.4.0`).

- `sequence*`: `string` (default ``) — Asset key declared in `scene.assets` with `kind: "sequence"`.
- `playing`: `boolean` (default `true`) — Whether the sequence advances automatically each fixed tick.
- `loop`: `boolean` (default `false`) — Loop back to `0.0s` when reaching `durationS`.
- `speed`: `number` (default `1.0`) — Playback speed multiplier (`>= 0`).
- `startTimeS`: `number` (default `0.0`) — Initial timeline cursor position in seconds.

Example:
```json
{"sequence":"skylift_patrol","playing":true,"loop":true,"speed":1.0}
```

### `audioZone` (both)

Spatial audio DSP zone blending reverb presets, low/high-pass filters, and bus ducking from listener position (`v2.5.0`, outside `StateDigest`).

- `shape`: `"sphere" | "box"` (default `"sphere"`) — Influence volume shape.
- `radius`: `number` (default `8.0`) — Sphere radius in metres (`> 0`).
- `extents`: `[number, number, number]` (default `[6,6,6]`) — Box half-extents in metres.
- `blendDistance`: `number` (default `1.5`) — Outer falloff feather distance in metres (`>= 0`).
- `priority`: `integer` (default `0`) — Higher priority wins when overlapping zones compete.
- `reverbPreset`: `"off" | "room" | "hall" | "cavern" | "sanctum" | "cathedral"` (default `"off"`) — Schroeder/comb-allpass reverb preset.
- `reverbWet`: `number` (default `0.0`) — Wet reverb mix in `[0, 1]`.
- `lowPassHz`: `number | null` (default `null`) — Optional low-pass filter cutoff (`20..=22000` Hz).
- `highPassHz`: `number | null` (default `null`) — Optional high-pass filter cutoff (`20..=22000` Hz).
- `busDuckingDb`: `number | null` (default `null`) — Optional attenuation applied to `music` when active.
- `enabled`: `boolean` (default `true`) — Toggle zone participation.

Example:
```json
{"shape":"sphere","radius":7.5,"reverbPreset":"sanctum","reverbWet":0.35,"lowPassHz":4200}
```

### `adaptiveMusic` (both)

Beat-quantized adaptive music controller crossfading synchronized audio stems by state (`v2.5.0`, outside `StateDigest`).

- `bus`: `AudioBus` (default `"music"`) — Mixer bus routing the adaptive music stems.
- `bpm`: `number` (default `120.0`) — Tempo in beats per minute (`20..=300`).
- `beatsPerBar`: `integer` (default `4`) — Beats per measure (`1..=16`).
- `crossfadeBeats`: `number` (default `2.0`) — Crossfade duration measured in beats (`>= 0`).
- `activeState`: `string` (default `"explore"`) — Initial active music state label.
- `playing`: `boolean` (default `true`) — Whether stems start playing automatically.
- `volume`: `number` (default `1.0`) — Master multiplier for this music controller.
- `stems*`: `AdaptiveMusicStem[]` (default `[]`) — Synchronized stems mapping state names to target gains (`[0, 1]`), optional `syncMode` (`"continuous" | "restart_on_active"`), and optional loop points (`loopStartS`, `loopEndS`, `loopStartSample`, `loopEndSample`).
- `persistent`: `boolean` (default `false`) — Preserve adaptive music playback across scene transitions (`v3.4.0`).

Example:
```json
{"bpm":96,"beatsPerBar":4,"crossfadeBeats":2,"activeState":"explore","stems":[{"name":"explore","asset":"music_explore","states":{"explore":1.0,"sanctum":0.0}}]}
```

### `trail` (both)

Deterministic tick-sampled ribbon/trail VFX strip with tapered width and color gradient (`v2.6.0`).

- `widthStart`: `number` (default `0.35`) — Ribbon width at the newest head sample.
- `widthEnd`: `number` (default `0.02`) — Ribbon width at the oldest tail sample.
- `lifetimeS`: `number` (default `0.45`) — Trail sample lifetime in seconds (`> 0`).
- `minVertexDistance`: `number` (default `0.08`) — Minimum movement distance before appending a new point.
- `maxPoints`: `integer` (default `48`) — Maximum stored ribbon points (`2..=512`).
- `colorStart`: `string` (default `"#38bdf8cc"`) — Hex RGBA color at the head of the trail.
- `colorEnd`: `string` (default `"#38bdf800"`) — Hex RGBA color at the tail of the trail.
- `emitting`: `boolean` (default `true`) — Whether new ribbon samples are emitted as the entity moves.

Example:
```json
{"widthStart":0.32,"widthEnd":0.02,"lifetimeS":0.45,"colorStart":"#38bdf8cc","colorEnd":"#fbbf2400","emitting":true}
```

### `fogVolume` (both)

Localized volumetric fog/mist box or sphere blended over the scene depth outside `StateDigest` (`v2.6.0`).

- `shape`: `"box" | "sphere"` (default `"box"`) — Bounding shape of the atmospheric fog volume.
- `extents`: `[number, number, number]` (default `[6,3,6]`) — Box half-extents in metres.
- `radius`: `number` (default `6.0`) — Sphere radius in metres.
- `density`: `number` (default `0.18`) — Beer-Lambert optical fog density (`>= 0`).
- `color`: `string` (default `"#94b8d8"`) — Base scattering color (`#RRGGBB[AA]`).
- `emission`: `string?` (default `null`) — Optional emissive tint added inside dense fog.
- `falloff`: `number` (default `0.35`) — Edge softness falloff factor in `[0, 1]`.
- `heightFade`: `number` (default `0.0`) — Vertical height attenuation rate (`>= 0`).
- `priority`: `integer` (default `0`) — Volume sort priority (higher values take precedence).
- `enabled`: `boolean` (default `true`) — Toggle fog volume visibility.

Example:
```json
{"shape":"sphere","radius":5.8,"density":0.11,"color":"#bae6fd","emission":"#38bdf8","falloff":0.45}
```

### `behavior` (both)

Declarative deterministic Behavior Tree (`*.bt.json`) with snapshotted blackboard (`v2.7.0`).

- `tree*`: `string` (default `""`) — Scene asset key referencing a `*.bt.json` asset (`kind: "behavior"`).
- `enabled`: `boolean` (default `true`) — Toggle behavior tree ticking.
- `tickIntervalTicks`: `u32` (default `1`) — Evaluate the tree every N simulation ticks.
- `blackboardOverrides`: `Record<string, BlackboardValue>` (default `{}`) — Initial per-entity blackboard overrides.

Example:
```json
{"tree":"sentinel_bt","enabled":true,"tickIntervalTicks":1}
```

### `navObstacle` (both)

Runtime-toggleable dynamic carving navigation obstacle (`v2.7.0`).

- `shape`: `"box" | "cylinder"` (default `"box"`) — Obstacle carving volume shape.
- `extents`: `[number, number, number]` (default `[1,1,1]`) — Box half-extents in metres.
- `radius`: `number` (default `1.0`) — Cylinder radius in metres.
- `height`: `number` (default `2.0`) — Cylinder height in metres.
- `carve`: `boolean` (default `true`) — Whether the obstacle carves walkability cells.
- `enabled`: `boolean` (default `true`) — Runtime toggle for obstacle carving.

Example:
```json
{"shape":"box","extents":[2.0,1.5,0.4],"carve":true,"enabled":true}
```

### `navLink` (both)

Off-mesh navigation jump/drop/portal connection bridging disconnected areas (`v2.7.0`).

- `start`: `[number, number, number]` (default `[0,0,0]`) — World-space link start coordinate.
- `end`: `[number, number, number]` (default `[2,0,0]`) — World-space link end coordinate.
- `kind`: `"jump" | "drop" | "portal"` (default `"jump"`) — Semantic link traversal kind.
- `bidirectional`: `boolean` (default `true`) — Allow traversal in both directions.
- `cost`: `number` (default `1.0`) — A* traversal cost (`> 0`).
- `enabled`: `boolean` (default `true`) — Runtime toggle for link usability.

Example:
```json
{"start":[0,0,-2],"end":[0,0,-6],"kind":"jump","bidirectional":true,"cost":1.2}
```

### `navCostZone` (both)

Weighted navigation cost zone steering A* around hazards or rough terrain (`v2.7.0`).

- `shape`: `"box" | "sphere"` (default `"box"`) — Influence volume shape.
- `extents`: `[number, number, number]` (default `[3,2,3]`) — Box half-extents in metres.
- `radius`: `number` (default `3.0`) — Sphere radius in metres.
- `costMultiplier`: `number` (default `2.5`) — Step cost multiplier applied inside the zone (`> 0`).
- `enabled`: `boolean` (default `true`) — Toggle cost zone influence.

Example:
```json
{"shape":"sphere","radius":3.5,"costMultiplier":4.0,"enabled":true}
```

### `spline` (both)

Deterministic Catmull-Rom or cubic Bezier path spline (`v2.7.0`).

- `kind`: `"catmull-rom" | "bezier"` (default `"catmull-rom"`) — Curve interpolation algorithm.
- `points`: `[number, number, number][]` (default `[]`) — Ordered control points (2+ for Catmull-Rom, 4+ for Bezier).
- `closed`: `boolean` (default `false`) — Close the spline into a loop.
- `worldSpace`: `boolean` (default `false`) — Treat control points directly as world coordinates.
- `samplesPerSegment`: `u32` (default `12`) — Arc-length LUT subdivision per segment (`2..=64`).

Example:
```json
{"kind":"catmull-rom","points":[[-4,0,-4],[4,0,-4],[4,0,4],[-4,0,4]],"closed":true,"samplesPerSegment":16}
```

### `foliage` (both)

Deterministic ChaCha8-seeded GPU-instanced foliage scatter volume rendered outside `StateDigest` (`v2.7.0`).

- `asset*`: `string` (default `"builtin:box"`) — Mesh (3D) or texture/sprite (2D) asset key or builtin primitive.
- `material`: `string?` (default `null`) — Optional shared `*.mat.json` material key.
- `color`: `string?` (default `"#22c55e"`) — Optional tint override (`#RRGGBB[AA]`).
- `areaShape`: `"box" | "disc" | "spline" | "terrain"` (default `"box"`) — Scatter distribution domain.
- `extents`: `[number, number]` (default `[8,8]`) — Box half-extents `(x, z/y)`.
- `radius`: `number` (default `8.0`) — Disc radius.
- `splineEntity`: `string?` (default `null`) — Target entity carrying a `spline` when `areaShape == "spline"`.
- `splineWidth`: `number` (default `1.5`) — Half-width scatter corridor along spline.
- `terrainEntity`: `string?` (default `null`) — Target entity carrying a `terrain` when `areaShape == "terrain"`.
- `count`: `u32` (default `120`) — Target instance count (`0..=4096`).
- `minSpacing`: `number` (default `0.45`) — Minimum Poisson-like spacing between instances.
- `slopeRangeDeg`: `[number, number]` (default `[0,35]`) — Allowed terrain slope angle range in degrees.
- `heightRange`: `[number, number]?` (default `null`) — Optional terrain elevation range filter.
- `scaleRange`: `[number, number]` (default `[0.8,1.3]`) — Uniform random scale range.
- `randomYaw`: `boolean` (default `true`) — Apply deterministic random yaw rotation.
- `castShadow`: `boolean` (default `false`) — Allow scattered instances to cast shadows.
- `seed`: `u64` (default `1`) — ChaCha8 deterministic scatter seed.
- `enabled`: `boolean` (default `true`) — Toggle foliage rendering.

Example:
```json
{"asset":"builtin:cylinder","material":"observatory_brass","areaShape":"disc","radius":11.0,"count":120,"seed":7}
```

### `dialogue` (both)

Declarative localized Dialogue & Quest/Flag Graph component (`*.dialogue.json`, `v3.0.0`).

- `graph*`: `string` (default `""`) — Asset key referencing a `*.dialogue.json` document (`kind: "dialogue"`).
- `autoStart`: `boolean` (default `false`) — Start the dialogue graph automatically on scene load.
- `enabled`: `boolean` (default `true`) — Enable or disable this dialogue component.

Example:
```json
{"graph":"sentinel_dialogue","autoStart":false,"enabled":true}
```

### `virtualCamera` (both)

Priority-ranked virtual camera rig with smooth blending, deadzone, look-ahead, and trauma shake (`v3.0.0`, outside `StateDigest`).

- `mode`: `"follow" | "orbit" | "rail" | "dolly"` (default `"follow"`) — Virtual camera tracking behavior.
- `priority`: `i32` (default `10`) — Higher priority wins active camera selection.
- `enabled`: `boolean` (default `true`) — Whether this virtual camera participates in selection.
- `target`: `string?` (default `null`) — Target entity ID to track.
- `offset`: `[number, number, number]` (default `[0,2.5,6.5]`) — Camera position offset.
- `targetOffset`: `[number, number, number]` (default `[0,1.2,0]`) — Look-at offset added to target position.
- `distance`: `number` (default `7.0`) — Orbit/dolly radius in metres (`> 0`).
- `fov`: `number?` (default `null`) — Optional perspective FOV override in degrees `(1, 179)`.
- `orthoSize`: `number?` (default `null`) — Optional orthographic vertical span override (`> 0`).
- `deadzone`: `[number, number]` (default `[0,0]`) — Horizontal/vertical tracking deadzone.
- `lookAhead`: `number` (default `0.0`) — Velocity look-ahead factor.
- `railSpline`: `string?` (default `null`) — Spline entity ID used when `mode == "rail"`.
- `railProgress`: `number` (default `0.0`) — Normalized `[0, 1]` progress along `railSpline`.
- `blendCurve`: `"linear" | "cubic" | "ease-in-out"` (default `"cubic"`) — Cross-camera transition easing curve.
- `blendDurationS`: `number` (default `0.45`) — Transition blend duration in seconds (`>= 0`).

Example:
```json
{"mode":"follow","priority":20,"target":"orrery_beacon","offset":[0,3.6,5.4],"blendCurve":"cubic","blendDurationS":0.6}
```

### `boneSocket` (both)

Pins an entity (lantern, weapon, VFX, sprite) to a live glTF skeletal joint transform (`v3.0.0`).

- `targetEntity*`: `string` (default `""`) — Entity ID carrying the target rig/transform.
- `bone*`: `string` (default `"hand_r"`) — Joint name (aliases `hand_r`/`hand_l`/`back`/`foot_l`/`foot_r` supported on 7-joint rigs).
- `offset`: `[number, number, number]` (default `[0,0,0]`) — Local socket translation offset.
- `rotationEulerDeg`: `[number, number, number]` (default `[0,0,0]`) — Local socket Euler XYZ rotation in degrees.
- `scale`: `[number, number, number]` (default `[1,1,1]`) — Local socket scale multiplier.
- `enabled`: `boolean` (default `true`) — Toggle socket attachment.

Example:
```json
{"targetEntity":"player","bone":"hand_r","offset":[0,-0.34,-0.2],"scale":[0.22,0.22,0.22]}
```

### `streamVolume` (both)

Additive sub-scene/chunk streaming volume loaded and unloaded deterministically at tick boundaries (`v3.1.0`).

- `shape`: `box|sphere` (default `"box"`) — Proximity volume shape.
- `extents`: `[number, number, number]` (default `[6,4,6]`) — Box half-extents (m).
- `radius`: `number` (default `6.0`) — Sphere radius (m).
- `subScene*`: `string` (default `—`) — Relative `.scene.json` path to stream additively.
- `prefix*`: `string` (default `—`) — Deterministic ID prefix (`<prefix>::<id>`).
- `loadRadius`: `number` (default `8.0`) — Distance from player to trigger additive load.
- `unloadRadius`: `number` (default `14.0`) — Distance (`>= loadRadius`) to unload the streamed sub-scene.
- `autoStream`: `boolean` (default `true`) — Stream automatically when player enters `loadRadius`.
- `enabled`: `boolean` (default `true`) — Enable/disable streaming evaluation.

Example:
```json
{"shape":"box","extents":[6,4,6],"subScene":"scenes/astral_vault.scene.json","prefix":"vault","loadRadius":5.0,"unloadRadius":9.0,"autoStream":false,"enabled":true}
```

### `spriteAnimator` (2d)

Deterministic 2D sprite sheet flipbook animator referencing a `*.spritesheet.json` asset (`v3.1.0`).

- `sheet*`: `string` (default `—`) — Asset key referencing a `SpriteSheetDocument` (`kind: "spritesheet"`).
- `clip`: `string` (default `"idle"`) — Initial clip name.
- `speed`: `number` (default `1.0`) — Playback speed multiplier.
- `playing`: `boolean` (default `true`) — Start playing automatically.
- `loop`: `boolean` (default `true`) — Loop clip playback.
- `autoLocomotion`: `boolean` (default `false`) — Switch idle/walk/jump clips from velocity and grounding.
- `flipXFromVelocity`: `boolean` (default `false`) — Flip sprite horizontally when moving along `-X`.
- `idleClip`: `string` (default `null`) — Optional override clip name for idle.
- `walkClip`: `string` (default `null`) — Optional override clip name for walk/run.
- `jumpClip`: `string` (default `null`) — Optional override clip name for jump.

Example:
```json
{"sheet":"explorer_sheet","clip":"idle","speed":1.0,"playing":true,"loop":true,"autoLocomotion":true,"flipXFromVelocity":true}
```

### `stats` (both)

Declarative RPG stats (HP/stamina/mana), team affinity, attributes, and timed status effects (`v3.2.0`).

- `hp`: `number` (default `100.0`) — Current health.
- `maxHp`: `number` (default `100.0`) — Maximum health.
- `stamina`: `number` (default `100.0`) — Current stamina.
- `maxStamina`: `number` (default `100.0`) — Maximum stamina.
- `mana`: `number` (default `0.0`) — Current mana.
- `maxMana`: `number` (default `0.0`) — Maximum mana.
- `team`: `string` (default `"neutral"`) — Team identifier used for friendly-fire filtering.
- `attributes`: `map<string,number>` (default `{}`) — Named numeric attributes modified by gear/status effects.
- `activeEffects`: `StatusEffectSpec[]` (default `[]`) — Initial timed `add`/`multiply`/`dot`/`regen` status effects.
- `destroyOnZeroHp`: `boolean` (default `false`) — Deactivate entity automatically when HP reaches 0.
- `hitReactionStrength`: `number` (default `0.6`) — Procedural hit-reaction impulse amplitude on damage.
- `cameraShakeOnHit`: `number` (default `0.25`) — Non-digested trauma camera shake impulse on damage.

Example:
```json
{"hp":100,"maxHp":100,"stamina":100,"maxStamina":100,"team":"player","attributes":{"attack":15,"defense":5}}
```

### `hitbox` (both)

Offensive combat volume delivering damage, knockback, and optional status effects to opposing hurtboxes (`v3.2.0`).

- `shape`: `box|sphere` (default `"box"`) — Volume shape.
- `extents`: `[number, number, number]` (default `[0.6,0.6,0.6]`) — Box half-extents (m).
- `radius`: `number` (default `0.6`) — Sphere radius (m).
- `offset`: `[number, number, number]` (default `[0,0,0]`) — Local center offset.
- `damage`: `number` (default `10.0`) — Base damage dealt.
- `knockback`: `[number, number, number]` (default `[0,1.5,-4]`) — Knockback velocity impulse.
- `team`: `string` (default `"neutral"`) — Attacking team (same non-neutral team ignored).
- `layer`: `u32` (default `1`) — Hitbox collision layer bitmask.
- `mask`: `u32` (default `4294967295`) — Hurtbox layer filter bitmask.
- `hitId`: `string` (default `null`) — Optional swing ID for per-target deduplication.
- `active`: `boolean` (default `true`) — Whether the hitbox is currently active.
- `statusEffect`: `StatusEffectSpec` (default `null`) — Optional status effect applied on hit.

Example:
```json
{"shape":"sphere","radius":1.2,"damage":18,"knockback":[0,2.0,-3.5],"team":"enemy","active":true}
```

### `hurtbox` (both)

Defensive combat receiver with invulnerability frames and damage multiplier (`v3.2.0`).

- `shape`: `box|sphere` (default `"box"`) — Volume shape.
- `extents`: `[number, number, number]` (default `[0.5,0.9,0.5]`) — Box half-extents (m).
- `radius`: `number` (default `0.6`) — Sphere radius (m).
- `offset`: `[number, number, number]` (default `[0,0,0]`) — Local center offset.
- `team`: `string` (default `"neutral"`) — Defending team identifier.
- `layer`: `u32` (default `1`) — Hurtbox layer bitmask.
- `iFramesS`: `number` (default `0.35`) — Post-hit invulnerability duration (s).
- `damageMultiplier`: `number` (default `1.0`) — Incoming damage scaling factor.
- `enabled`: `boolean` (default `true`) — Enable/disable hurtbox reception.

Example:
```json
{"shape":"box","extents":[0.5,0.9,0.5],"team":"player","iFramesS":0.4,"damageMultiplier":1.0}
```

### `inventory` (both)

Slot-based inventory referencing an `*.items.json` database with stacking, equipment `boneSocket` auto-binding, and loot rolls (`v3.2.0`).

- `database*`: `string` (default `—`) — Asset key referencing an `ItemDatabaseDocument` (`kind: "items"`).
- `capacity`: `u32` (default `24`) — Maximum number of item stacks.
- `items`: `InventoryStack[]` (default `[]`) — Initial `{ item, count }` stacks.
- `equipped`: `map<string,string>` (default `{}`) — Map of `equipSlot -> itemId` auto-attached to matching `boneSocket`.
- `lootTable`: `string` (default `null`) — Optional loot table rolled deterministically on spawn.

Example:
```json
{"database":"observatory_items","capacity":16,"items":[{"item":"aether_shard","count":2}],"equipped":{"hand_r":"relic_lantern"}}
```

### `forceVolume` (both)

Deterministic buoyancy, wind, gravity override, or jump-pad volume affecting dynamic bodies and controllers (`v3.2.0`).

- `kind`: `buoyancy|wind|gravity|jumpPad` (default `"wind"`) — Physical force behavior.
- `shape`: `box|sphere` (default `"box"`) — Volume shape.
- `extents`: `[number, number, number]` (default `[3,2,3]`) — Box half-extents (m).
- `radius`: `number` (default `3.0`) — Sphere radius (m).
- `force`: `[number, number, number]` (default `[0,12,0]`) — Force/acceleration or jump-pad impulse vector.
- `fluidDensity`: `number` (default `1.2`) — Buoyancy density multiplier.
- `drag`: `number` (default `0.25`) — Linear velocity damping inside the volume.
- `surfaceY`: `number` (default `null`) — Optional water surface height for buoyancy.
- `enabled`: `boolean` (default `true`) — Toggle volume forces.

Example:
```json
{"kind":"wind","shape":"box","extents":[2.5,4,2.5],"force":[0,14,0],"drag":0.15,"enabled":true}
```

### `vehicle` (both)

Deterministic raycast suspension vehicle with steerable/driven wheels and script controls (`v3.2.0`).

- `wheels*`: `VehicleWheelSpec[]` (default `4-wheel rig`) — Wheel offsets, rest lengths, radii, and steer/drive flags.
- `suspensionStiffness`: `number` (default `28.0`) — Spring stiffness coefficient.
- `suspensionDamping`: `number` (default `4.5`) — Spring damping coefficient.
- `maxSpeed`: `number` (default `14.0`) — Top horizontal speed (m/s).
- `engineForce`: `number` (default `18.0`) — Throttle acceleration magnitude.
- `brakeForce`: `number` (default `20.0`) — Braking deceleration magnitude.
- `maxSteerDeg`: `number` (default `28.0`) — Maximum steering angle in degrees.
- `driverControlled`: `boolean` (default `true`) — Read move input directly when enabled.
- `enabled`: `boolean` (default `true`) — Toggle vehicle physics.

Example:
```json
{"suspensionStiffness":28,"suspensionDamping":4.5,"maxSpeed":14,"engineForce":18,"brakeForce":20,"maxSteerDeg":28}
```

### `destructible` (both)

Fracture-swap prop that shatters into ChaCha8-scattered shard entities and rolls optional loot when HP reaches 0 (`v3.2.0`).

- `hp`: `number` (default `30.0`) — Current structural health.
- `maxHp`: `number` (default `30.0`) — Maximum structural health.
- `shardCount`: `u32` (default `6`) — Number of shard entities spawned on fracture.
- `shardMesh`: `string` (default `null`) — Optional mesh asset key for fracture shards.
- `shardColor`: `string` (default `null`) — Optional hex color override for shards.
- `shardImpulse`: `number` (default `5.0`) — Radial launch impulse applied to shards.
- `shardLifetimeS`: `number` (default `3.0`) — Seconds before shards expire.
- `lootDatabase`: `string` (default `null`) — Optional `*.items.json` asset key for loot drops.
- `lootTable`: `string` (default `null`) — Optional loot table ID rolled on shatter.
- `seed`: `u64` (default `1`) — Deterministic ChaCha8 seed for shard scatter and loot.
- `broken`: `boolean` (default `false`) — Whether the prop is already fractured.

Example:
```json
{"hp":20,"maxHp":20,"shardCount":6,"shardImpulse":5.0,"lootDatabase":"observatory_items","lootTable":"urn_loot","seed":7}
```

### `gpuParticles` (both)

GPU compute particle system (1k–65k particles) with 3D curl-noise turbulence, weather presets, flipbooks, soft depth fade, and depth collision (`v3.3.0`, strictly outside `StateDigest`).

- `preset`: `custom|rain|snow|embers|spores|dust` (default `"embers"`) — Built-in particle motion/weather preset.
- `count`: `u32` (default `16384`) — Active GPU particle count (`1..=65536`).
- `boundsExtents`: `[number, number, number]` (default `[12,8,12]`) — Simulation/wrap volume half-extents (m).
- `velocity`: `[number, number, number]` (default `[0,0.8,0]`) — Base drift velocity.
- `gravity`: `number` (default `-0.25`) — Vertical acceleration (m/s²).
- `turbulenceStrength`: `number` (default `1.2`) — 3D curl-noise turbulence force.
- `turbulenceFrequency`: `number` (default `0.35`) — Spatial noise frequency.
- `sizeRange`: `[number, number]` (default `[0.06,0.16]`) — Min/max billboard size.
- `lifetimeRange`: `[number, number]` (default `[2.0,5.0]`) — Min/max particle lifetime (s).
- `colorStart`: `hex` (default `"#fde047cc"`) — Birth color (sRGB hex).
- `colorEnd`: `hex` (default `"#f9731600"`) — Death color (sRGB hex).
- `texture`: `string` (default `null`) — Optional texture/flipbook asset key.
- `flipbookGrid`: `[u32, u32]` (default `null`) — Optional `[cols, rows]` flipbook subdivision.
- `softDepthFade`: `number` (default `0.5`) — Depth soft-intersection fade distance (m).
- `depthCollision`: `boolean` (default `false`) — Bounce particles off scene depth buffer.
- `collisionBounce`: `number` (default `0.35`) — Restitution when depth collision triggers.
- `seed`: `u64` (default `1`) — Deterministic visual spawn seed.
- `enabled`: `boolean` (default `true`) — Toggle particle simulation and draw.

Example:
```json
{"preset":"embers","count":16384,"boundsExtents":[16,8,16],"turbulenceStrength":1.2,"softDepthFade":0.5,"enabled":true}
```

### `postFxVolume` (both)

Localized priority-ranked post-processing & `.cube` 3D LUT color grading volume (`v3.3.0`, strictly outside `StateDigest`).

- `shape`: `box|sphere` (default `"box"`) — Volume shape.
- `extents`: `[number, number, number]` (default `[8,5,8]`) — Box half-extents (m).
- `radius`: `number` (default `8.0`) — Sphere radius (m).
- `blendDistance`: `number` (default `2.5`) — Smooth falloff distance outside the volume.
- `priority`: `i32` (default `10`) — Higher priority overrides lower overlapping volumes.
- `global`: `boolean` (default `false`) — Apply globally regardless of camera position.
- `exposure`: `number` (default `null`) — Exposure multiplier override.
- `bloomIntensity`: `number` (default `null`) — Bloom strength override.
- `vignette`: `number` (default `null`) — Vignette override (`0..=1`).
- `saturation`: `number` (default `null`) — Saturation multiplier override.
- `contrast`: `number` (default `null`) — Contrast multiplier override.
- `temperature`: `number` (default `null`) — Warm/cool balance shift (`-1..=1`).
- `tint`: `number` (default `null`) — Green/magenta tint shift (`-1..=1`).
- `lutAsset`: `string` (default `null`) — Asset key referencing an Adobe `.cube` 3D LUT (`kind: "lut"`).
- `lutIntensity`: `number` (default `1.0`) — 3D LUT blend strength (`0..=1`).
- `enabled`: `boolean` (default `true`) — Enable/disable grading volume.

Example:
```json
{"shape":"box","extents":[12,8,12],"blendDistance":3.0,"priority":10,"global":true,"exposure":1.08,"temperature":0.1,"lutAsset":"astral_lut","lutIntensity":0.65}
```

## Validation Rule Codes

### Error (97)

- `schema-shape`: Document does not match the canonical Zulvox JSON schema (unknown field, unknown component, or wrong type). Fix: Check `explain.component` or `zulvox://docs/for-ai` and remove unknown fields or fix value types.
- `empty-entity-id`: An entity has an empty or whitespace-only `id`. Fix: Assign a unique, non-empty stable string ID such as "player" or "crate_01".
- `duplicate-entity-id`: Two or more entities share the same `id`. Fix: Rename duplicate entity IDs so every entity in the scene has a unique stable `id`.
- `dangling-parent`: An entity's `parent` references an entity ID that does not exist in the scene. Fix: Set `parent` to an existing entity ID or `null` to make it a root entity.
- `parent-cycle`: An entity's parent hierarchy loops back onto itself. Fix: Break the cycle by reparenting one entity in the loop to `null` or a non-descendant.
- `dangling-asset`: A component references an asset key that is not declared in `scene.assets` (and is not a valid `builtin:` asset). Fix: Add the missing asset entry to `scene.assets` or reference a valid `builtin:<name>` asset.
- `dangling-target`: A `camera.target` references an entity ID that does not exist in the scene. Fix: Point `camera.target` to an existing entity ID or omit it.
- `asset-path-not-relative`: An `assets[*].path` is absolute, specifies a drive letter, or escapes the project root with `..`. Fix: Use a clean project-relative POSIX path (e.g. `assets/crate.glb`) or a `builtin:<name>` asset.
- `asset-builtin-unknown`: An asset path starts with `builtin:` but does not match a built-in primitive. Fix: Use one of: builtin:box, builtin:sphere, builtin:capsule, builtin:cylinder, builtin:plane, builtin:quad, builtin:pixel.
- `asset-file-missing`: A project-relative asset file declared in `scene.assets` does not exist on disk. Fix: Create or import the file at the declared relative path, or update the asset declaration.
- `transform-not-finite`: An entity transform contains NaN or infinite values. Fix: Replace non-finite numbers in position, rotation, or scale with finite floats.
- `scale-zero`: An entity has a zero axis in `transform.scale`. Fix: Use non-zero scale values on all axes (default `[1, 1, 1]`).
- `rotation-not-unit`: An entity's `transform.rotation` quaternion is not unit length (|q| deviates from 1.0 by more than 0.001). Fix: Normalize the quaternion `[x, y, z, w]` so `x² + y² + z² + w² = 1` (identity is `[0, 0, 0, 1]`).
- `primary-camera`: The scene must have exactly one `camera` component with `primary: true`. Fix: Ensure exactly one entity carries a `camera` component marked `"primary": true`.
- `camera-projection-invalid`: A camera specifies an invalid `fov`, `orthoSize`, `near`, `far`, or `pixelsPerUnit` value. Fix: Use `0 < fov < 180`, `orthoSize > 0`, `pixelsPerUnit > 0`, `near > 0`, and `far > near`.
- `player-spawn`: The scene has no entity carrying a `spawn` component with `for: "player"`. Fix: Add a `spawn` component `{ "for": "player" }` to the player entity or a spawn marker.
- `missing-collider`: A dynamic `rigidbody` or `trigger` entity has no `collider` component. Fix: Attach a `collider` component matching the entity's shape and scene dimension (`3d` or `2d`).
- `trigger-needs-trigger-collider`: An entity with a `trigger` component has a collider with `isTrigger: false`. Fix: Set `"isTrigger": true` on the entity's `collider` component.
- `collider-shape-invalid`: A `collider` component has missing or non-positive dimensions (size, radius, or height), or invalid friction/restitution. Fix: Provide positive finite `size` (box/rect2d), `radius` (sphere/circle2d/capsule/cylinder), and `height` (capsule/cylinder).
- `collider-dimension-mismatch`: A collider shape does not match `meta.space` (e.g. `rect2d` in a `3d` scene or `box` in a `2d` scene). Fix: Use `box|sphere|capsule|cylinder|trimesh|heightfield` in `3d` scenes and `rect2d|circle2d|capsule2d` in `2d` scenes.
- `controller-invalid`: A `controller` has invalid parameters (negative speed/jump/gravity) or mismatches `meta.space`. Fix: Use `character3d` in `3d` scenes and `character2d|topdown2d` in `2d` scenes, with non-negative speeds.
- `out-of-bounds`: An entity's position lies outside `meta.bounds`. Fix: Move the entity inside `meta.bounds` or expand `meta.bounds` to enclose the playable area.
- `goal-order`: Goals specifying `order` do not form a strict consecutive sequence `1..=n`. Fix: Number ordered goals sequentially starting at 1 with no gaps or duplicates.
- `tick-rate-invalid`: The effective simulation `tickRate` is outside the supported range `1..=240` Hz. Fix: Set `tickRate` between `1` and `240` Hz (default `60`). Rendering FPS remains unlocked regardless.
- `input-conflict`: Two actions in the same input context bind the same keyboard key. Fix: Assign distinct key bindings to each action within the same context.
- `missing-string`: A `goal.labelKey` or `hud.textKey` references a key missing from `meta.strings`. Fix: Add the missing key and localized display text to `scene.meta.strings`.
- `script-module-missing`: A `script.module` references a module file that does not exist inside the project. Fix: Create the TypeScript/JavaScript behaviour file under the project folder or fix `script.module`.
- `ui-duplicate-id`: Two or more UI nodes in `scene.ui` share the same `id`. Fix: Assign a unique stable string `id` to every node in the UI tree.
- `ui-missing-text-key`: A UI node's `textKey` references a key missing from `meta.strings`. Fix: Add the missing localization key and display text to `scene.meta.strings`.
- `ui-offscreen`: A visible UI node lays out partially or fully outside the viewport bounds. Fix: Adjust position, size, margins, or parent flex layout so the node stays inside the viewport.
- `ui-overlap`: Two sibling visible UI leaf nodes overlap unintentionally. Fix: Use flex layout (`gap`, `direction`) or adjust absolute offsets so interactive and text nodes do not collide.
- `playtest-no-player`: Automated playtesting could not locate a controllable player entity in the scene. Fix: Add an entity with a `controller` component and a `spawn` component marked `"for": "player"`.
- `playtest-goal-unreachable`: Automated playtesting could not reach one or more scene goals within the time/tick budget. Fix: Verify collider geometry, jump/step heights, movement speed, and goal trigger placement.
- `playtest-softlock-stuck`: The simulated player stopped making positional progress and became soft-locked or wedged. Fix: Clear tight collider seams, increase doorway/step clearances, or adjust controller slope limits.
- `playtest-fell-out`: The simulated player fell below `meta.bounds.min[1]` during playtesting. Fix: Extend floor geometry, add guard rails/kill-plane respawns, or expand playable bounds appropriately.
- `playtest-script-error`: One or more QuickJS gameplay script runtime errors occurred during automated playtesting. Fix: Inspect the reported script error stack/module, fix the exception or budget overrun, and re-run playtesting.
- `terrain-invalid`: A `terrain` component has invalid dimensions, size, heightScale, ops, or color fields. Fix: Use positive grid `width`/`depth`, positive finite `size`, valid `ops` parameters (e.g. `radius > 0`, `min <= max`), and valid hex colors.
- `nav-agent-invalid`: A `navAgent` component has invalid speed, radius, stopDistance, aggroRange, waypoints, or dangling target. Fix: Use non-negative finite `speed`/`stopDistance`, positive `radius`, finite waypoints, and point `target` to an existing entity ID.
- `animator-invalid`: An `animator` component has an empty clip name, invalid playback speed, or negative blend duration. Fix: Set a non-empty `clip` name, finite positive `speed`, and finite non-negative `blendS`.
- `vfx-invalid`: A `vfx` emitter has invalid rate, lifetime, speed, size, spreadDeg, maxParticles, or color values. Fix: Use non-negative `rate`, positive ordered ranges (`min <= max`), `maxParticles > 0`, `0 <= spreadDeg <= 180`, and valid hex colors.
- `shader-invalid`: A custom WGSL surface shader failed to load or validate against `naga` (`wgsl-in`) and `SurfaceInput`. Fix: Fix WGSL syntax/type errors and ensure `fn shade_surface(in: SurfaceInput) -> vec4<f32>` is defined (see `zulvox://docs/shader-wgsl`).
- `shader-sandbox-violation`: A custom WGSL surface shader uses a forbidden directive, binding, storage/atomic qualifier, or raw unbounded loop. Fix: Remove `@compute`/`@vertex`/`@fragment`, `@group`/`@binding`, `var<storage|uniform|workgroup>`, `texture_storage_`, `atomic<`, and raw `loop {` blocks.
- `prefab-missing`: An entity or prefab declaration references a `*.prefab.json` file that does not exist inside the project. Fix: Create the missing prefab file at the declared relative path or update the reference.
- `prefab-cycle`: A prefab definition recursively references itself directly or indirectly. Fix: Break the circular prefab reference so instantiation forms a finite tree.
- `export-preflight-failed`: Project failed static validation, UI check, or TypeScript build gate during standalone export preflight. Fix: Run `zulvox validate`, `zulvox ui-check`, and `zulvox build --require-tsc` to resolve all reported errors before exporting.
- `export-pak-corrupted`: Embedded or sidecar `.zpak` archive failed SHA-256 integrity verification. Fix: Re-export the standalone build with `zulvox export` so the `.zpak` payload and footer checksum match.
- `asset-gen-disabled`: External asset-generation hook invoked while hooks or external commands are disabled in `.zulvox/asset-gen.json`. Fix: Enable `enabled` and `allowExternalCommands` in `.zulvox/asset-gen.json` for trusted providers, or use the safe built-in `procgen-local` fallback.
- `shadow-config-invalid`: An `environment.shadows` configuration has an invalid `resolution`, `orthoExtent`, `bias`, `normalBias`, `softness`, or `strength`. Fix: Use a power-of-two `resolution` in `256..=4096`, finite `orthoExtent > 0`, non-negative finite `bias`/`normalBias`/`softness`, and `strength` in `0.0..=1.0`.
- `postfx-config-invalid`: An `environment.postFx` configuration (or nested `bloom` settings) contains non-finite or out-of-range values. Fix: Use finite `exposure > 0`, non-negative finite `bloom` parameters, `vignette` in `0.0..=1.0`, `saturation` in `0.0..=3.0`, `contrast` in `0.2..=3.0`, and `chromaticAberration` in `0.0..=0.05`.
- `pbr-material-invalid`: A `mesh` component specifies invalid PBR scalar or color fields (`metallic`, `roughness`, `normalScale`, `emissive`, or `emissiveStrength`). Fix: Use finite `metallic` and `roughness` in `0.0..=1.0`, finite `normalScale >= 0.0`, a valid hex `emissive` color, and finite `emissiveStrength >= 0.0`.
- `ibl-config-invalid`: An `environment.ibl` configuration contains non-finite or out-of-range values, or uses `preset: "equirect"` without a non-empty `environmentMap`. Fix: Use finite `intensity >= 0.0`, finite `rotationDeg`, a power-of-two `resolution` in `32..=512`, and provide a non-empty `environmentMap` asset key when `preset` is `"equirect"`.
- `hd-render-config-invalid`: An HD renderer configuration under `environment` (`deferred`, `virtualGeometry`, `gi`, `clouds`, or `ocean`) contains non-finite, malformed, or out-of-range values. Fix: Use valid bounds: `deferred.maxLights` in `8..=64`; `virtualGeometry.clusterSize` in `16..=256`, `lodBias` in `-4.0..=4.0`, `errorThresholdPx` in `0.25..=16.0`; `gi.intensity` in `0.0..=4.0`, `maxDistance` in `1.0..=64.0`, `raysPerPixel` in `1..=16`, `bounces` in `1..=4`, power-of-two `voxelResolution` in `16..=64`; `clouds.coverage` in `0.0..=1.0`, `density` in `0.0..=4.0`, `altitude` in `10.0..=2000.0`, `thickness` in `5.0..=1000.0`, `windSpeed` in `-100.0..=100.0`, finite non-zero `windDir`, `steps` in `8..=64`, `sunScattering` in `0.0..=2.0`; finite `ocean.waterLevel`, `extent` in `10.0..=2000.0`, `waveAmplitude` in `0.0..=8.0`, `waveFrequency` in `0.02..=4.0`, `choppiness` in `0.0..=1.5`, `windSpeed` in `0.0..=20.0`, valid hex `deepColor`/`shallowColor`, `foamStrength` in `0.0..=2.0`, `absorption` in `0.01..=4.0`.
- `dxr-config-invalid`: An `environment.dxr` hardware ray-tracing configuration contains non-finite or out-of-range values. Fix: Use `giRaysPerPixel` in `1..=8`, finite `giIntensity` in `0.0..=4.0`, finite `reflectionMaxRoughness` in `0.0..=1.0`, finite `reflectionIntensity` in `0.0..=2.0`, finite `maxDistance` in `1.0..=500.0`, `pathTraceBounces` in `1..=8`, `svgfPasses` in `0..=5`, and `pathTraceSpp` in `1..=16`.
- `graphics-settings-invalid`: A `GraphicsSettings` configuration specifies a non-finite or out-of-range `renderScale`. Fix: Use a finite `renderScale` in `0.5..=1.0`.
- `multiplayer-config-invalid`: A `multiplayer`, `splitScreen`, or component `playerIndex` setting is invalid, duplicated across cameras, or exceeds `maxPlayers`. Fix: Use `maxPlayers` in `1..=4`, `maxRollbackFrames` in `1..=60`, `inputDelayFrames` in `0..=16`, `desyncCheckInterval` in `0..=600`, `inputRedundancy` in `1..=16`, `splitScreen.players` in `1..=maxPlayers`, `dividerWidthPx` in `0..=16`, a valid hex `dividerColor`, unique camera `playerIndex` values in `0..=3`, and component `playerIndex < maxPlayers`.
- `distribution-config-invalid`: A `distribution` configuration block in `zulvox.project.json` has an invalid version, bundle/package ID, Android minSdk, Apple Team ID, timestamp URL, or signing identity. Fix: Use a semver-like `version`, valid reverse-DNS `bundleId`/`androidPackage` (at least 2 dot-separated segments), `androidMinSdk` in `21..=36`, alphanumeric `appleTeamId`, HTTPS `timestampUrl` with no whitespace, and a public `signingIdentity` without private key material.
- `window-config-invalid`: A `window` configuration in `zulvox.project.json` specifies out-of-range dimensions or unpaired `renderWidth`/`renderHeight`. Fix: Use `width` in `64..=7680`, `height` in `64..=4320`, and either omit both `renderWidth`/`renderHeight` or provide both within `64..=7680` / `64..=4320`.
- `audio-config-invalid`: An `audio` component specifies invalid `volume`, `range`, `refDistance`, or `rolloff` parameters. Fix: Use finite `volume >= 0.0`, finite `range > 0.0`, finite `refDistance > 0.0`, and finite `rolloff >= 0.0`.
- `light2d-config-invalid`: A `light2d` component is used in a 3D scene or specifies invalid color, intensity, radius, cone angle, direction, height, or softness parameters. Fix: Use `light2d` only in `2d` scenes with valid hex `color`, finite `intensity >= 0.0`, finite `radius > 0.0` (for `point`/`spot`), `coneAngleDeg` in `(0, 360]`, non-zero finite `direction`, and non-negative finite `height`/`shadowSoftness`.
- `parallax2d-config-invalid`: A `parallax2d` component is used in a 3D scene or specifies non-finite or negative `repeatSize` parameters. Fix: Use `parallax2d` only in `2d` scenes with finite `scrollScale`, `autoscroll`, and `offset`, and finite non-negative `repeatSize`.
- `joint-config-invalid`: A `joint` component references an empty, self, missing, or body-less `targetEntity`, or specifies invalid anchors, axis, limits, motor, or spring parameters. Fix: Target a distinct existing entity where both endpoints have a `rigidbody` or `controller`, and provide finite values with non-zero `axis`, `limits[0] <= limits[1]`, and non-negative spring/motor gains.
- `collision-layer-invalid`: A `collider` specifies `collisionLayer: 0`, which belongs to no collision layer. Fix: Use a non-zero 32-bit `collisionLayer` bitmask (default `1`). `collisionMask: 0` is permitted for raycast-only targets.
- `anim-graph-invalid`: An `animator.graph` (`*.anim.json`) asset is missing, unparseable, or defines invalid states, blend trees, transitions, parameters, or event markers. Fix: Register a valid `*.anim.json` (`kind: "animgraph"`) whose `defaultState` exists, every state sets exactly one of `clip` or non-empty `blendTree`, transitions target valid states with compatible parameter conditions, and event `timeNorm` lies in `[0, 1]`.
- `ik-chain-invalid`: An `animator.ikChains` entry specifies an empty/duplicate name, empty joint reference, invalid weight, or non-finite vector. Fix: Provide a unique non-empty `name`, non-empty `rootJoint`/`tipJoint`, finite `weight` in `[0, 1]`, and finite `tipOffset`/`poleVector`/`target` arrays.
- `decal-config-invalid`: A `decal` component is used in a 2D scene or specifies an invalid color, opacity, PBR override, angle fade, or missing texture asset. Fix: Use `decal` only in `3d` scenes with a valid hex `color`, `opacity` in `[0, 1]`, `normalAngleFadeDeg` in `(0, 180]`, optional `metallic`/`roughness` in `[0, 1]`, and a declared `texture` asset key.
- `reflection-probe-invalid`: A `reflectionProbe` component is used in a 2D scene or specifies invalid volume dimensions, blend distance, intensity, tint, rotation, or resolution. Fix: Use `reflectionProbe` only in `3d` scenes with positive finite `extents`/`radius`, non-negative `blendDistance`/`intensity`, valid hex `tint`, finite `rotationDeg`, and `resolution` in `16..=256`.
- `ui-widget-invalid`: An interactive UI widget (`slider`, `toggle`, `scroll-view`, `dropdown`, `text-input`) specifies invalid numeric bounds, step, options, or selected index. Fix: Ensure `slider` has finite `min < max` and positive `step`, `dropdown` has non-empty `options` with `selectedIndex` in bounds, and `scroll-view` has non-negative `scrollY`.
- `ui-focus-neighbor-invalid`: A UI node's `focusNeighbors` references a target node ID that does not exist in the UI tree. Fix: Point `up`/`down`/`left`/`right`/`next`/`prev` to valid node IDs in the same `UiDocument`, or omit them for automatic geometric navigation.
- `sequence-invalid`: A `sequencer` component references a missing or malformed `*.seq.json` asset, or declares invalid duration/speed/tracks/keyframes. Fix: Register a valid `*.seq.json` (`kind: "sequence"`) with positive finite `durationS`, non-negative `speed`, supported properties (`position`/`rotation`/`scale`/`visible`/`fov`), and non-decreasing keyframe times in `[0, durationS]`.
- `audio-zone-invalid`: An `audioZone` component specifies invalid volume dimensions, blend distance, reverb wet mix, or filter cutoff frequencies. Fix: Ensure `radius > 0` / positive `extents`, `blendDistance >= 0`, `reverbWet` in `[0, 1]`, and `lowPassHz`/`highPassHz` in `[20, 22000]` with `highPassHz < lowPassHz`.
- `adaptive-music-invalid`: An `adaptiveMusic` component specifies invalid BPM/meter/crossfade, empty stems, missing audio assets, or out-of-range stem state gains. Fix: Set `bpm` in `[20, 300]`, `beatsPerBar` in `1..=16`, `crossfadeBeats >= 0`, declare at least one stem referencing an `audio` asset, and keep stem state gains in `[0, 1]`.
- `texture-ktx2-invalid`: A declared `.ktx2` texture asset is missing the KTX2 header magic, has zero dimensions, or uses an unsupported `vkFormat`. Fix: Repack the texture via `zulvox assets pack-ktx2 <src> --out <dst.ktx2> [--bc7]` using RGBA8 (`37`/`43`), BC7 (`145`/`146`), or ASTC 4x4 (`157`/`158`).
- `material-invalid`: A reusable `*.mat.json` material asset or `mesh.material` reference is invalid, malformed, or references invalid PBR parameters or undeclared texture/shader assets. Fix: Declare valid `MaterialDocument` JSON (`schemaVersion: 1`, `id`, `name`, `metallic`/`roughness` in `[0, 1]`, valid `#RRGGBB[AA]` colors, declared texture/shader keys) and point `mesh.material` to an asset with `kind: "material"`.
- `trail-invalid`: A `trail` ribbon VFX component has invalid widths, lifetime, minimum vertex distance, point cap, or hex colors. Fix: Set finite `widthStart >= 0`, `widthEnd >= 0`, `lifetimeS > 0`, `minVertexDistance > 0`, `maxPoints` in `2..=512`, and valid `#RRGGBB[AA]` colors.
- `fog-volume-invalid`: A `fogVolume` component has non-positive dimensions, negative density/height fade, out-of-range falloff, or invalid hex colors. Fix: Set finite positive `extents`/`radius`, `density >= 0`, `falloff` in `[0, 1]`, `heightFade >= 0`, and valid `#RRGGBB[AA]` `color`/`emission`.
- `behavior-invalid`: A `behavior` component or `*.bt.json` Behavior Tree asset is missing, malformed, has duplicate node IDs, empty composite children, or invalid wait/cooldown durations. Fix: Declare a valid `BehaviorTreeDocument` asset (`kind: "behavior"`) with unique non-empty node IDs, non-empty composite `children`, and finite positive `wait`/`cooldown` durations.
- `nav-obstacle-invalid`: A `navObstacle` component specifies non-positive or non-finite box extents, cylinder radius, or height. Fix: Set finite positive `extents`, `radius`, and `height` values on `navObstacle`.
- `nav-link-invalid`: A `navLink` or `navCostZone` component has non-finite coordinates, zero-length endpoints, non-positive cost/extents/radius, or `costMultiplier <= 0`. Fix: Ensure `navLink` has distinct finite `start`/`end` and `cost > 0`, and `navCostZone` has finite positive `extents`/`radius` and `costMultiplier > 0`.
- `spline-invalid`: A `spline` component has fewer than 2 control points, non-finite coordinates, or invalid `samplesPerSegment`. Fix: Provide at least 2 finite `[x, y, z]` control points (4+ for Bezier segments) and `samplesPerSegment` in `2..=64`.
- `foliage-invalid`: A `foliage` scatter component references a missing asset/material/spline/terrain or specifies invalid count, spacing, area, slope, height, or scale ranges. Fix: Reference valid `mesh`/`texture`/`builtin:*` assets and optional `material`/`splineEntity`/`terrainEntity`, and keep `count` in `0..=4096`, `minSpacing >= 0`, and ordered positive scale ranges.
- `dialogue-invalid`: A `dialogue` component or `*.dialogue.json` graph asset is missing, malformed, has duplicate/unreachable/dead-end nodes, or references missing localization string keys. Fix: Declare a valid `DialogueDocument` (`kind: "dialogue"`, `schemaVersion: 1`, valid `entryNode`, unique node IDs, reachable graph, no dead-end non-ending nodes) and define all referenced keys in `meta.strings`.
- `virtual-camera-invalid`: A `virtualCamera` component specifies invalid distance, FOV, ortho size, blend duration, missing target/rail spline, or non-finite parameters. Fix: Set finite positive `distance`/`orthoSize`, `fov` in `(1, 179)`, `blendDurationS >= 0`, valid `target` entity ID, and a `railSpline` entity carrying a `spline` component when `mode == "rail"`.
- `bone-socket-invalid`: A `boneSocket` component references a missing/self target entity, empty bone name, non-finite offset/rotation, or non-positive scale. Fix: Point `targetEntity` to another existing entity ID, specify a non-empty `bone` name, and provide finite `offset`/`rotationEulerDeg` with finite positive `scale`.
- `scene-ref-invalid`: A `ui-scene-load:` UI action or `streamVolume.subScene` references an unsafe, empty, or missing `.scene.json` path. Fix: Use a clean project-relative POSIX path ending in `.scene.json` (no `..`, leading `/`, or `\`) pointing to a valid scene file.
- `stream-volume-invalid`: A `streamVolume` component specifies invalid extents/radius, `unloadRadius < loadRadius`, empty/unsafe `prefix`, or self-referencing `subScene`. Fix: Set finite positive `extents`/`radius`, `loadRadius > 0`, `unloadRadius >= loadRadius`, and a unique ASCII alphanumeric/`_`/`-` `prefix`.
- `spritesheet-invalid`: A `spriteAnimator` component or `*.spritesheet.json` asset is missing, malformed, has invalid dimensions/frame rects/clip indices, or references an unknown texture/clip. Fix: Declare a valid `SpriteSheetDocument` (`kind: "spritesheet"`, positive sheet/frame dims, valid `texture` asset key, unique non-empty clips with valid frame indices) and reference valid clip names.
- `input-binding-invalid`: A `controller` specifies invalid `coyoteTimeS`/`jumpBufferS` timers or `meta.input.actionTriggers` defines invalid `holdS`, `windowS`, or `chordWith` settings. Fix: Keep `coyoteTimeS` and `jumpBufferS` finite within `0.0..=2.0`, set positive finite `holdS`/`windowS` for hold/double-tap triggers, and provide a non-empty `chordWith` action for chord triggers.
- `stats-invalid`: A `stats` component defines non-finite, negative, or out-of-range `hp`/`maxHp`/`stamina`/`mana` or attribute values. Fix: Ensure `maxHp >= 0`, `hp` finite and `>= 0`, `maxStamina >= 0`, `maxMana >= 0`, and all `attributes` values are finite.
- `combat-box-invalid`: A `hitbox` or `hurtbox` specifies invalid shape dimensions, negative damage/i-frames/multiplier, or malformed status effect parameters. Fix: Set finite positive `extents`/`radius`, `damage >= 0`, `iFramesS >= 0`, `damageMultiplier >= 0`, and valid status effect `durationS > 0` / `tickIntervalS > 0`.
- `items-inventory-invalid`: An `*.items.json` database, `inventory` component, or dialogue `has-item`/`give-item`/`take-item` entry is missing, malformed, or references an unknown item/table. Fix: Declare a valid `ItemDatabaseDocument` (`kind: "items"`) with unique non-empty item IDs, valid loot weights/counts, and reference valid item keys.
- `force-volume-invalid`: A `forceVolume` specifies invalid shape dimensions, non-finite force vector, or negative fluid density/drag. Fix: Set finite positive `extents`/`radius`, finite `force`, `fluidDensity >= 0`, and `drag >= 0`.
- `vehicle-destructible-invalid`: A `vehicle` or `destructible` specifies missing/invalid wheels, non-positive suspension/health values, or missing loot/mesh references. Fix: Provide at least one wheel with positive `restLength`/`radius`, finite positive stiffness/speed/health, and valid optional `shardMesh`/`lootDatabase`/`lootTable` references.
- `gpu-particles-invalid`: A `gpuParticles` component defines an out-of-range particle count, invalid bounds/size/lifetime/turbulence/color values, or missing texture asset. Fix: Keep `count` within `1..=65536`, `boundsExtents` positive finite, `sizeRange`/`lifetimeRange` ordered and positive, `flipbookGrid` positive when set, valid hex colors, and declare `texture` in `scene.assets`.
- `terrain-splat-invalid`: A `terrain` component defines more than 4 splat layers, invalid UV scale/roughness/metallic/slope/height ranges, missing splat texture assets, or invalid `splatOps`/`triplanarSlopeThresholdDeg`. Fix: Limit `splatLayers` to `<= 4`, keep `uvScale > 0`, `roughness`/`metallic` in `0..=1`, `triplanarSlopeThresholdDeg` in `0..=90`, `splatOps[].layer` in `0..=3`, and declare texture asset keys in `scene.assets`.
- `postfx-volume-invalid`: A `postFxVolume`, `.cube` 3D LUT asset, or entity `outline` config specifies invalid dimensions, non-finite grading parameters, malformed `.cube` data, or invalid outline color/width. Fix: Set finite positive `extents`/`radius`, `blendDistance >= 0`, `lutIntensity` in `0..=1`, valid Adobe `.cube` LUT (`LUT_3D_SIZE` `2..=65` with `N^3` finite RGB entries), and outline `widthPx` in `0.5..=16.0` with valid hex color.
- `net-lobby-config-invalid`: A `multiplayer.lobby` configuration specifies an invalid LAN discovery port, out-of-range `maxSpectators`, malformed `relayUrl`, or invalid `roomCode`. Fix: Set `lanDiscoveryPort` to `0` (disabled) or `1024..=65535`, `maxSpectators` in `0..=16`, `relayUrl` starting with `ws://` or `wss://`, and `roomCode` to 1..=32 ASCII alphanumeric/`-`/`_` characters.
- `font-invalid`: A declared `font` asset (`.ttf`/`.otf`/`.font.json`/`.fnt`) or `defaultFontAsset`/`fontAsset` reference is missing, unsafe, or malformed. Fix: Register a valid `.ttf`, `.otf`, `*.font.json` (`FontDocument`), or BMFont `.fnt` asset (`kind: "font"`) with a valid texture reference inside the project root.

### Warning (11)

- `unlit`: A `3d` scene contains mesh entities but no `light` component. Fix: Add at least one directional, point, or spot `light` component so meshes are illuminated.
- `tick-rate-low`: Simulation `tickRate` is below 15 Hz, which can degrade physics stability and collision accuracy. Fix: Increase `tickRate` to 30–120 Hz (60 Hz default) unless a slow turn-based simulation is intended.
- `ui-tiny-hit-target`: An interactive UI node (e.g. `button`) is smaller than the minimum recommended hit target size. Fix: Increase `width`/`height` or `minWidth`/`minHeight` (and padding) so buttons are easy to click or tap.
- `ui-text-overflow`: A UI node's text content exceeds its laid-out bounding box. Fix: Widen the container, reduce `fontSize`, or shorten the localized text string.
- `ui-low-contrast`: A UI node's foreground `color` has insufficient contrast against its effective `background`. Fix: Adjust `color` or `background` hex values to meet WCAG contrast readability guidelines.
- `ui-zero-size`: A visible UI node resolved to zero width or zero height during layout. Fix: Provide explicit `width`/`height`, `flexGrow`, content, or non-zero parent bounds.
- `feel-jump-unreachable`: A platform or step gap appears unreachable given the player controller's jump impulse, gravity, and speed. Fix: Increase controller `jump`/`speed`, lower `gravity`, or bring elevated platforms within the computed jump arc.
- `strings-missing-locale-key`: A localization catalog is missing one or more keys present in the base locale. Fix: Add the missing translated entries to the locale's `strings.<locale>.json` catalog so UI falls back cleanly without missing text.
- `ui-unhandled-action`: A visible UI node specifies a custom `action` that is neither a built-in UI action nor referenced (alongside `"ui-click"`) by any scene script. Fix: Use a built-in UI action (`ui-toggle-pause`, `ui-reset`, `ui-open-graphics-settings`, etc.) or handle `event.name === "<action>"` / `event.name === "ui-click"` in a script's `onEvent(ctx, event)` hook.
- `sprite-hidden-with-script`: An entity has `sprite.visible: false` alongside a `script` component whose source never calls `setSpriteVisible`. Fix: Keep `sprite.visible: true` (or toggle `entity.visible`), or call `entity.setSpriteVisible(true)` inside the attached script.
- `ui-slice-overlap`: A 9-slice UI node (`style.slice`) contains text or child nodes while `padding < slice` or dimensions are smaller than the slice borders without `sliceInsetsContent: true`. Fix: Increase `style.padding` to at least `[slice[0], slice[1], slice[2], slice[3]]`, widen/heighten the node past `left+right`/`top+bottom`, or set `style.sliceInsetsContent: true`.

