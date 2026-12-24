---
name: zulvox
description: Build, validate, playtest, visually inspect, profile, and export deterministic 3D and 2D games using the Zulvox MCP server (`zulvox-mcp`) and canonical `v3.4.0` contracts.
---

# Zulvox Game Development Workflow (`v3.4.0`)

Use the Zulvox MCP server (`zulvox-mcp`, stdio or Streamable HTTP via `zulvox-mcp serve --http`, MCP `2025-03-26`) to author, validate, playtest, visually inspect, profile, and export deterministic 3D mesh and 2D games.

## Core Agent Loop

Follow this loop in order so context stays lean and every change is validated and reversible:

1. **Create or open the project:** Call `project_create` (`dir`, `template`: `3d-starter` | `2d-starter` | `3d-empty` | `2d-empty`) or `project_open` (`dir`).
2. **Load authoritative docs:** Read the MCP resource `zulvox://docs/for-ai` before authoring scenes or scripts (and use `explain_search`, `explain_component`, `explain_rule` for quick lookups).
3. **Keep toolsets lean:** Zulvox starts with **32 core tools** out of **92 total** across progressive toolsets. Call `tools_enable` with *only* the optional toolsets your task needs — `tools_enable` returns full JSON `inputSchema` definitions in `tools[]` and emits `notifications/tools/list_changed`. All MCP tools enforce strict argument validation (`additionalProperties: false`); unknown arguments fail with `invalid_args` listing valid keys (MCP tool names use `_` by default for host compatibility; legacy `.` aliases are still accepted by dispatch and `--tool-separator dot` is available):
   - `view` (`view_render` [supports optional `uiScale`, plus paired `renderWidth`/`renderHeight` (`64..=7680` / `64..=4320`)], `view_inspect`, `view_cameras`, `view_project`)
   - `critic` (`critic_play`, `critic_check_ui`)
   - `ui` (`ui_read`, `ui_write`, `ui_check`, `ui_compile_tsx` [pass `writeToScene: true` to persist])
   - `scripts` (`script_list`, `script_logs`, `script_stats`)
   - `shader` (`shader_check`, `shader_templates`)
   - `prefab` (`prefab_list`, `prefab_create`, `prefab_instantiate`)
   - `persistence` (`save_list`, `save_read`, `save_write`, `settings_read`, `settings_write`, `strings_audit`, `strings_set`)
   - `profile` (`profile_summary`, `profile_why`, `profile_diff`, `profile_trace`)
   - `export` (`export_targets`, `export_build`, `export_verify`)
   - Domain helpers: `replay`, `audio`, `procgen`, `anim`, `nav`, `terrain`, `vfx`, `workspace`, `import` (`assets_import_probe`, `assets_import`), `multiplayer` (`net_simulate`, `net_loopback_verify`, `splitscreen_preview`), `signing` (`export_sign_probe`, `export_sign_plan`, `export_verify_checksums`)
4. **Author scene, scripts, UI, shaders, prefabs, and strings:**
   - Edit scenes via atomic RFC 6902 patches (`scene_patch`) or entity helpers (`entity_add`, `entity_set_component`, `entity_reparent`, `entity_delete`). Every mutation returns a revertible revision (`activity` / `revert`).
   - Author strict ES2020 TypeScript gameplay scripts with `script_write` / `script_check` (QuickJS sandbox; zero DOM/Node globals; supports `init`, `update`, `updateAll`, `onTrigger`, `onCollision`, `onEvent` [including pre-tick `ui-click` / `ui-escape` / `mouse-look-state`], and `onReset` for re-syncing saves after `ui-reset` / `POST /reset`). Set `ScriptComponent.runWhilePaused` for pause-menu scripts and use `ctx.ui`, `ctx.time.{setSimulationPaused, simulationPaused}`, `ctx.input.{pushContext, popContext}`, `EntityHandle.{setSpriteAsset, setSpriteFlip, setSpriteColor, setSpritePalette, setSpriteVisible}`, and `ctx.audio.{playMusic, stopBus, restartStem}`.
   - Author UI via `ui_write` (`SceneDocument.ui` JSON) or `ui_compile_tsx` (`@zulvox/ui` TSX/CSS; pass `writeToScene: true` to commit). Configure HiDPI scaling (`ui.scaleMode`, `ui.referenceHeight`), `ui.defaultFontAsset`, `ui.validationViewports`, `ui.sampleBindings`, and `window` display config (`window.windowMode`: `windowed` | `windowed_fullscreen` | `fullscreen`, `window.resizable`, `window.renderWidth`/`window.renderHeight`, `window.builtinGraphicsOverlay`) in `zulvox.project.json`, plus `GraphicsSettings.renderWidth`/`renderHeight` (`SettingsDocument.windowMode`) and built-in UI actions (`ui-graphics-window-mode:*`, `ui-graphics-resolution:*`, `ui-graphics-render-res:*`). Supports `UiStyle.{fontAsset, fontAntiAlias, imageRendering, sliceInsetsContent}`, segmented `ProgressBar` (`segments`, `segmentGapPx`, `orientation`, `segmentColor`), 9-slice `<Button>`, reactive `UiNode.bindings` (`{state.*}`), and `SceneMeta.sceneKind` (`gameplay` | `cutscene` | `menu`).
   - Validate custom WGSL surface shaders with `shader_check` (templates via `shader_templates`).
   - Create reusable subtrees with `prefab_create` / `prefab_instantiate`.
   - Maintain localization entries with `strings_set` and verify parity with `strings_audit`.
5. **Static validation & TypeScript build gate (MCP-first, no `PATH` required):**
   - Run `critic_check` (validates against **108** static rules, **48** components, **14** frozen schemas, and `ui_check` / `critic_check_ui` when modifying UI).
   - Run MCP `script_check({ requireTsc: true })` (CLI equivalent: `zulvox build <project> --require-tsc --json`) before running or exporting scripts.
6. **Automated playtest & deterministic self-test:**
   - Run `critic_play` to catch unreachable goals, softlocks, fall-outs, or script errors.
   - Run `critic_selftest` (default `smoke`, name under `selftest/`, or relative path like `"selftest/smoke.json"`, with optional project-relative `scene` override; CLI equivalent: `--scene`) and compare deterministic `StateDigest` results. Self-test scenarios support `scene`, `seedState`, `saveData`, `{ "uiClick": "<nodeId>" }`, `{ "reset": true }`, and assertions `overlayOpen`, `paused`, `uiTextContains`, `spriteAnimClip`, `entityVisible`, `uiVisible`, and `uiImageAsset`.
   - Use `play_start`, `play_input`, `play_step`, `play_query` (including `GET /ui`, `GET /ui/layout`, `POST /ui/click` with `{ nodeId }` or `{ x, y }`, and `POST /reset`), `play_snapshot`, `play_restore`, and `play_reload_module` for interactive debugging.
7. **Visual rendering & structural inspection:**
   - Start an offscreen GPU worker with `play_start({ offscreen: true })`.
   - Capture frames with `view_render` (use `savePath` to write PNG to disk; optional `uiScale` overrides logical HUD scale; optional paired `renderWidth`/`renderHeight` overrides internal render resolution independently of display `width`/`height`) and inspect `R32Uint` entity ID + linearized `R32Float` depth data (occlusion, ground gaps, tone stats, pixel picks) with `view_inspect` (plus `view_cameras` and `view_project`).
8. **Performance diagnosis:**
   - After profiling ticks, inspect hotspots and root causes with `profile_summary`, `profile_why`, `profile_diff`, and `profile_trace`.
9. **Standalone export & integrity verification (pure MCP or CLI):**
   - Call `export_targets` (inspect each target's `featureParity` — as of `v3.4.0`, `web` executes transpiled TypeScript gameplay scripts, deterministic JS/WASM physics & controllers, multi-scene transitions & additive `streamVolume` sub-scenes, 2D `*.spritesheet.json` flipbook animations, enhanced input triggers/rebinding/rumble, coyote/jump-buffer timers, `stats`/`hitbox`/`hurtbox` combat, `*.items.json` `inventory` & loot tables, `forceVolume`/`vehicle`/`destructible` parity, bundled `*.cube` 3D LUT assets, timeline sequences, bundled `*.mat.json` materials, `*.bt.json` behavior trees & `*.dialogue.json` graphs, pure-JS KTX2/BC7 Mode-6/RGBA8 texture decoding, virtual camera & shake, `SceneDocument.ui` overlays with 9-slice borders & live widget dispatch, Web Audio DSP zone filtering, `ZulvoxWsRelayClient` WebSocket relay transport, and a collapsible `[F10]` Graphics/Audio/Debug drawer), then `export_build` (CLI: `zulvox export`), and verify SHA-256 integrity with `export_verify` (CLI: `zulvox export-verify`).

## MCP Resources

Read these resources on demand instead of guessing APIs or schemas:

- `zulvox://docs/for-ai` — Complete canonical reference (coordinates, components, built-in UI actions, runtime events, manifest window/ui config, rule codes, scripting, rendering, export parity matrix).
- `zulvox://docs/api.d.ts` — TypeScript definitions for `@zulvox/api` gameplay scripts (includes `onReset`).
- `zulvox://docs/ui.d.ts` — TypeScript definitions for `@zulvox/ui` declarative TSX/CSS views (includes `BuiltinUiAction` & `UiAction`).
- `zulvox://docs/shader-wgsl` — `SurfaceInput` contract, sandbox rules, and custom PBR WGSL shader templates.
- `zulvox://project/manifest` — Active project's `zulvox.project.json`.
- `zulvox://scene/active` — Active scene's canonical JSON document.

## External Asset Conventions

All non-builtin assets live under the project directory and are referenced via clean project-relative POSIX paths in `scene.assets` (no absolute paths or `..`):

- **3D Meshes (`.glb` / `.gltf` / `.obj` / `.fbx` / `.blend`):** Static or rigged/skinned glTF 2.0 assets including **`KHR_materials_emissive_strength`**. Convert `.obj`+`.mtl` and `.fbx` (binary v7100–v7700 with zlib + ASCII FBX) natively in pure Rust, and `.blend`/rigged FBX via optional Blender/Assimp/FBX2glTF using MCP `assets_import` (`import` toolset; CLI: `zulvox assets import`). Attach an `animator` component for skeletal clip playback and auto-locomotion blending. Right-handed coordinates (`+X` right, `+Y` up, `-Z` forward), metres, unit quaternions `[x, y, z, w]`.
- **Textures (`.png` / `.jpeg` / `.hdr` / `.ktx2`):** Sprites, tilesets, equirectangular IBLs, and material textures, including mipmapped KTX2 containers (`RGBA8`, `BC7` Mode-6 desktop with CPU fallback, and `ASTC 4×4`). Pack via `zulvox assets pack-ktx2 <src> --out <dst.ktx2> [--bc7] [--linear]` (validated by rule #81 `texture-ktx2-invalid`). Windowed playback streams textures asynchronously off the render thread via `AssetStreamQueue`.
- **Fonts (`*.font.json` / `.fnt` / `.ttf` / `.otf`):** Declare `"kind": "font"` assets in `scene.assets` (`FontDocument`, schema #14, rule `#106 font-invalid`) and reference via `ui.defaultFontAsset` or `UiStyle.fontAsset` with optional `fontAntiAlias` and `imageRendering: "pixelated"`.
- **Audio (`.wav` / `.ogg` / `.oga` / `.mp3`):** Sound effects and music cues decoded via pure-Rust `symphonia` (kept outside `StateDigest`). `AudioComponent` supports `bus` (`master` | `music` | `sfx` | `ambient` | `ui`), `attenuation` (`linear` | `inverse` | `exponential`), `refDistance`, `rolloff`, `loopStartS`/`loopEndS`/`loopStartSample`/`loopEndSample`, and `persistent`, with per-bus persisted volumes in `SettingsDocument`. `AdaptiveMusicStem` supports `syncMode: "continuous" | "restart_on_active"` and loop points, and scripts control playback via `ctx.audio.{playMusic, stopBus, restartStem}`. Inspect with MCP `audio_status` (`audio` toolset; CLI: `zulvox assets audio-info`).
- **Custom Surface Shaders (`*.shader.wgsl`):** Declare an entry in `scene.assets` with `"kind": "shader"` and `"path": "shaders/<name>.shader.wgsl"`, then reference that **asset key** via `mesh.shader` (3D PBR) or `sprite.shader` (unlit 2D alpha-blended, bypassing 3D lighting/shadows/IBL/fog/ACES; discard `a < 0.01`) with optional `shaderParams` (`p0`..`p3` vec4 slots). For indexed 2D palette swaps, assign a 1D LUT texture key to `sprite.paletteLut`. Must implement:
  ```wgsl
  fn shade_surface(in: SurfaceInput) -> vec4<f32>
  ```
  Validated offline with `naga` (`wgsl-in`). Do not declare `@compute`, `@vertex`, `@fragment`, `@group`, `@binding`, `var<storage|uniform|workgroup>`, `texture_storage_`, `atomic<`, or raw `loop {`.
- **External Asset-Generation Hooks:** `.zulvox/asset-gen.json` defaults to disabled (`enabled: false`, `allowExternalCommands: false`). Prefer deterministic `procgen-local` generation unless the user explicitly enables trusted external commands; invoking disabled hooks fails with `asset-gen-disabled`.

## Live Co-Editing with `zulvox-editor`

When a human has `zulvox-editor` open on the same project, the Shared Workspace Service advertises its session endpoint via **`.zulvox/service.json`**. MCP edits flow through the authoritative workspace service with transaction locks, revision broadcasts, undo/redo history, and live presence (`tools_enable(["workspace"])` -> `workspace_presence`, `workspace_revision`) so agents and humans never silently overwrite each other.

## Rollback Multiplayer & Local Split-Screen (`v1.9.0`)

- **Schema:** Add optional `multiplayer` (`maxPlayers: 1..=4`, `maxRollbackFrames`, `inputDelayFrames`, `desyncCheckInterval`, `inputRedundancy`, optional `splitScreen`) on `zulvox.project.json` or `scene.meta`, and optional `playerIndex` (`0..=3`) on `camera`, `controller`, and `spawn` components. Scripts read player inputs via `ctx.input.player(index)` or `ctx.input.axis("move", index)`.
- **MCP (preferred when `zulvox` is not on `PATH`):** Enable `tools_enable(["multiplayer"])` for `net_simulate`, `net_loopback_verify`, and `splitscreen_preview`.
- **CLI equivalents:**
  - `zulvox net sim <project> --players 2 --ticks 180 --latency 3 --jitter 1 --loss 10 --reorder 15 --json` (`net_simulate`)
  - `zulvox net loopback <project> --ticks 120 --seed 7 --json` (`net_loopback_verify`)
  - `zulvox run <project> --offscreen --split-screen 4g --screenshot preview.png` (`splitscreen_preview`)
  - `zulvox run <project> --window --net-host 127.0.0.1:7800 --players 2` / `--net-join 127.0.0.1:7800 --local-player 1`

## Cross-Platform Export, WebGPU/WebGL2 & Signing (`v2.0.0`)

- **Targets (6):** `windows`, `linux`, `macos` (Metal `.app` + notarization scripts), `android` (Gradle Kotlin DSL + `sign-android.sh`), `ios` (XcodeGen Metal + `ExportOptions.plist`), and `web` (WebGPU/WebGL2/Canvas2D player with transpiled TypeScript gameplay scripts, deterministic JS/WASM controllers/AABB physics/sequences, multi-scene transitions & `streamVolume` sub-scenes, 2D `*.spritesheet.json` flipbooks, enhanced input/rebinding/rumble, coyote/jump-buffer timers, `stats`/`hitbox`/`hurtbox`/`inventory`/`forceVolume`/`vehicle`/`destructible` parity, bundled `*.mat.json` materials, `*.items.json` databases & `*.cube` 3D LUTs, `*.bt.json` behavior trees & `*.dialogue.json` graphs, pure-JS KTX2/BC7 Mode-6/RGBA8 texture decoding, virtual camera/shake, `SceneDocument.ui` 9-slice HUD overlays & live clicks, `[F10]` Graphics/Audio/Debug drawer, Web Audio DSP zone filtering, localized strings, touch controls, W3C SHA-384 SRI, `ZulvoxWsRelayClient` WebSocket relay client, and 8-export `zulvox_core.wasm` `api_version() == 3400`).
- **Distribution manifest:** Optional `distribution` block on `zulvox.project.json` (`version`, `bundleId`, `androidPackage`, `appleTeamId`, `macosMinVersion`, `iosMinVersion`, `androidMinSdk`, `orientation`, public `signingIdentity`, `timestampUrl`, `webBackend`, `webSri`).
- **MCP & CLI equivalents:**
  - `export_targets` — inspect available targets, player binaries, and `featureParity`
  - `export_build` / `zulvox export <project> --target <windows|linux|macos|android|ios|web> --out <dir>` (automatically writes `SHA256SUMS.txt` and `export-manifest.json`)
  - `export_verify` / `zulvox export-verify <path>`
  - `export_sign_probe`, `export_sign_plan`, `export_verify_checksums` / `zulvox export-sign --probe` | `<dir> --target <target>` | `<dir> --verify-checksums` (dry-run by default; `--execute` opts in)

## Display Modes, Render Resolution & Audio Buses (`v2.1.0`)

- **Display & decoupled render resolution:**
  - `zulvox.project.json` `window`: `windowMode` (`windowed` | `windowed_fullscreen` | `fullscreen`, alias `borderless_fullscreen`), `resizable` (bool, default `true`), and optional paired `renderWidth`/`renderHeight` (`64..=7680` / `64..=4320`).
  - `GraphicsSettings` / `SettingsDocument`: `GraphicsSettings.renderWidth`/`renderHeight` (paired or `null` for `renderScale`), `SettingsDocument.windowMode`, and built-in UI actions `ui-graphics-window-mode:<windowed|windowed_fullscreen|fullscreen>`, `ui-graphics-resolution:<W>x<H>`, and `ui-graphics-render-res:<auto|W>x<H>` (available in both custom TSX/JSON UIs and the `F10` graphics overlay).
  - CLI overrides (`zulvox run` & `zulvox-player`): `--window-mode`, `--resizable`, `--width`/`--height`, and paired `--render-width`/`--render-height` (precedence: `CLI > settings.json > manifest.window`).
  - Offscreen MCP rendering: `view_render` accepts optional paired `renderWidth`/`renderHeight`.
- **Audio buses & spatial attenuation curves:**
  - `AudioComponent` & `"audio-play"` cues accept `bus` (`master` | `music` | `sfx` | `ambient` | `ui`), `attenuation` (`linear` | `inverse` | `exponential`), `refDistance`, and `rolloff` (kept strictly outside `StateDigest`), with per-bus persisted volumes (`audioMusic`, `audioSfx`, `audioAmbient`, `audioUi`) in `SettingsDocument`.

## 2D Dynamic Lighting, Parallax2D & Physics Joints / Collision Layers (`v2.2.0`)

- **2D lighting, normal maps & parallax (presentation-only, outside `StateDigest`):**
  - `light2d` (`point` | `spot` | `directional`, `color`, `intensity`, `radius`, `coneAngleDeg`, `direction`, `castShadows`, `shadowSoftness`, `height`) illuminates `sprite` (`lit: true`, optional linear `normalMap`, `occluder`) and `tilemap` (`lit: true`, optional linear `normalTileset`, `occluders` generating merged AABBs from `solid: true` layers). Rule #68 `light2d-config-invalid` enforces 2D-only and valid ranges.
  - `parallax2d` (`scrollScale`, optional `repeatSize`, `autoscroll`, `offset`) provides camera-relative scrolling and seamless tiling on 2D sprites (rule #69 `parallax2d-config-invalid`).
- **Physics joints & collision layers (`@zulvox/api`):**
  - `collider.collisionLayer` (default `1`, must be non-zero — rule #71 `collision-layer-invalid`) and `collider.collisionMask` (default `0xFFFFFFFF`; `0` allowed for raycast-only sensors) map to Rapier `InteractionGroups` and filter contacts, triggers, character controllers, raycasts, and overlaps.
  - `joint` (`fixed` | `hinge` [`revolute`] | `slider` [`prismatic`] | `spring` [`distance`], `targetEntity`, anchors, `axis`, `limits`, motor/spring gains, `contactsEnabled`, `enabled`) creates deterministic Rapier impulse joints (rule #70 `joint-config-invalid`).
  - Scripts support `{ mask }` on `ctx.world.raycast`, `raycastMany`, and `overlaps`, plus `setCollisionGroups`, `setJointEnabled`, `setJointMotor`, and `setJointMotorPosition` on `EntityHandle` and `WorldQuery`.

## Animation State Machines, IK, GPU Culling, Decals & Probes (`v2.3.0`)

- **Animation graphs & 2-bone IK:**
  - Declare `*.anim.json` (`AnimGraphDocument`) assets with `"kind": "animgraph"` (`anim_graph` alias) defining typed `float`/`bool` parameters, single-clip or `1d`/`2d` blend-tree states, guarded transitions (`crossfadeS`, `exitTime`, `priority`), and normalized `events` markers emitted deterministically onto the simulation `EventBus`.
  - Reference the asset key on `animator.graph` and declare analytical 2-bone IK chains (or 1-bone `tipOffset` fallback) in `animator.ikChains` (rules #72 `anim-graph-invalid`, #73 `ik-chain-invalid`).
  - Control parameters and IK targets from TypeScript via `ctx.anim.{state, setParam, getParam, setIkTarget, clearIkTarget, setIkWeight}` and matching `EntityHandle` methods.
- **GPU-driven indirect culling & instancing (`virtualGeometry.{gpuCull, hiZOcclusion}`):**
  - Identical static opaque 3D `(shader, double_sided, material, mesh)` runs batch contiguously and execute compute frustum + Hi-Z occlusion culling into `draw_indexed_indirect` buffers (both defaults `true`).
- **Projected decals & localized reflection probes (presentation-only, outside `StateDigest`):**
  - `decal` (`texture`, `color`, `opacity`, optional `metallic`/`roughness`, `normalAngleFadeDeg`, `sortOrder`) stamps oriented box decals via depth reconstruction across forward and deferred-hybrid paths (rule #74 `decal-config-invalid`).
  - `reflectionProbe` (`shape`: `box` | `sphere`, `extents`/`radius`, `blendDistance`, `intensity`, `priority`, `preset`, `tint`, `boxProjection`, `rotationDeg`, `resolution`, `enabled`) blends localized `texture_cube_array` IBL cubemaps over global IBL (rule #75 `reflection-probe-invalid`).

## Rich Runtime UI, Studio Editor Upgrades, Moving Platforms & Sequencer (`v2.4.0`)

- **Rich UI widgets, focus graph & CSS transitions:**
  - `UiNodeKind` adds `slider`, `toggle`, `scroll-view`, `dropdown`, and `text-input` (`<Slider>`, `<Toggle>`, `<ScrollView>`, `<Dropdown>`, `<TextInput>` in `@zulvox/ui`), plus built-in `ui-audio-bus:<bus>[:<0..1>]` action, `ui-change` / `ui-focus` events, and `{ui.<nodeId>.value|checked|text}` bindings.
  - Generalized keyboard (`Tab`/`Shift+Tab`/Arrows/`Enter`/`Space`/`Esc`) and gamepad focus routing via `focusable` and `focusNeighbors` (`focusUp`/`focusDown`/`focusLeft`/`focusRight`/`focusNext`/`focusPrev` in TSX), plus render-time CSS `transition` interpolation (`opacity`, `background`, `color`, `offset-x`/`offset-y`).
  - Validated by rules #76 `ui-widget-invalid` and #77 `ui-focus-neighbor-invalid` across `800×600`, `1280×720`, and `1920×1080`.
- **Moving-platform carry & deterministic Sequencer (`*.seq.json`):**
  - `controller.carryOnMovingPlatforms` (default `true`) automatically carries grounded `character3d`/`character2d` passengers on moving kinematic platforms.
  - Declare `*.seq.json` (`SequenceDocument`) assets with `"kind": "sequence"` (`durationS`, `loop`, `tracks` animating `position`/`rotation`/`scale`/`visible`/`fov` with `linear`/`step`/`ease-in`/`ease-out`/`ease-in-out`, and deterministic `events` markers), attach the `sequencer` component (`sequence`, `playing`, `loop`, `speed`, `startTimeS`; rule #78 `sequence-invalid`), and control playback via TypeScript `ctx.sequence.{play, pause, stop, seek, time, isPlaying}` and matching `EntityHandle` methods.
- **Studio Editor (`zulvox-editor`):**
  - Multi-scene tabs & isolated Prefab Stage (`*.prefab.json` preview + `Save Prefab`), interactive viewport Terrain sculpt & 2D TileMap brush painters committing atomic workspace revisions, revision-backed `Ctrl+Z`/`Ctrl+Y` Undo/Redo stack, `48×48` RGBA thumbnail previews in `Assets & Prefabs`, safe `Workspace::rename_asset` reference refactoring, and `sequencer` / `Carry on Moving Platforms` Inspector controls.

## Audio DSP, Adaptive Music, KTX2/BC7, Streaming, UI Polish & WebGPU Parity (`v2.5.0`)

- **Audio DSP & Adaptive Music (strictly outside `StateDigest`):**
  - Per-bus biquad `LowPass`/`HighPass` filters, Schroeder/comb-allpass `StereoReverb` presets (`off` | `room` | `hall` | `cavern` | `sanctum` | `cathedral`), sidechain bus ducking, and chunked PCM16 WAV disk streaming (`AudioStreamSource::open_wav`).
  - `audioZone` component (`shape`: `sphere` | `box`, `radius`/`extents`, `blendDistance`, `priority`, `reverbPreset`, `reverbWet`, `lowPassHz`, `highPassHz`, `busDuckingDb`, `enabled`; rule #79 `audio-zone-invalid`) blended smoothly from listener position.
  - `adaptiveMusic` component (`bus`, `bpm`, `beatsPerBar`, `crossfadeBeats`, `activeState`, `playing`, `volume`, `stems`; rule #80 `adaptive-music-invalid`) crossfading beat-quantized looping stems.
  - TypeScript `@zulvox/api` `ctx.audio.{setMusicState, setBusFilter, setBusReverb, setBusDucking}` queues non-digested `AudioDspCommand` updates.
- **KTX2 / BC7 / ASTC & Async Streaming:**
  - `zulvox assets pack-ktx2 <src> --out <dst.ktx2> [--bc7] [--linear]` encodes mipmapped KTX2 v2 textures (`BC7` Mode-6 stopped at `>= 4×4` for clean block alignment, automatic CPU fallback decode on adapters without `TEXTURE_COMPRESSION_BC`). Rule #81 `texture-ktx2-invalid` validates `.ktx2` assets.
  - `WgpuRenderer` opportunistically requests `TEXTURE_COMPRESSION_BC` / `TEXTURE_COMPRESSION_ASTC` and streams textures off-thread via `AssetStreamQueue` in windowed playback (draining synchronously before offscreen `render_png`).
- **UI Polish (`UiPass` + `@zulvox/ui`):**
  - 9-slice border rendering (`UiStyle.slice` CSS `[top, right, bottom, left]`, `UiNode.imageAsset`, CSS `slice`/`border-image-slice`, TSX `slice`/`src`/`imageAsset`) for `Panel` and `Image` nodes.
  - Dynamic paged `ab_glyph` Unicode/extended-glyph font atlas (`1024×1024` pages of 128 cells, system fallback TTFs for symbols beyond embedded `UBUNTU_LIGHT`).
- **WebGPU Export Gameplay & UI Parity:**
  - `zulvox export --target web` transpiles `scripts/**/*.ts` via `zulvox_script::transpile_ts` into `game.bundle.json` (`compiledScripts`), bundles `assets/**/*.seq.json` (`sequences`), emits `zulvox-sim-web.js` + `zulvox-ui-web.js` with W3C SHA-384 SRI hashes, and verifies `gameplayValid: true` & `uiValid: true` (including `selftest/solve.json`) in `selftest-web.mjs`.

## Reusable PBR Materials, Native FBX, Trails & Fog Volumes (`v2.6.0`)

- **Reusable PBR Material Assets (`*.mat.json`):**
  - Declare material templates under `assets/**/*.mat.json` (`MaterialDocument`, `"kind": "material"`) with `baseColor`, `metallic`, `roughness`, `normalScale`, `emissive`, `emissiveStrength`, PBR map keys, `alphaMode`/`alphaCutoff`/`opacity`/`transmission`/`ior`, `doubleSided`, optional `shader`, and `shaderParams`.
  - Reference the asset key on `mesh.material`; inline `MeshComponent` fields override template values (and `shaderParams` merges template keys with inline overrides). Validated by rule #82 `material-invalid`.
  - Swap materials at runtime via TypeScript `@zulvox/api` `entity.setMaterial(materialKey | null)` and browse/assign them via `zulvox-editor`'s `Materials` browser category and `Material` Inspector selector.
- **Pure-Rust Native `.fbx` Importer:**
  - `zulvox assets import` converts **binary FBX v7100–v7700** (zlib arrays inflated via `flate2`) and **ASCII FBX** directly to watertight `.glb` without external Blender/Assimp tools (`ImportBackend::Auto` tries native FBX first and falls back to external bridges when needed).
- **Deterministic Ribbon/Trail VFX & Localized Volumetric Fog Volumes:**
  - `trail` component (`widthStart`, `widthEnd`, `lifetimeS`, `minVertexDistance`, `maxPoints`, `colorStart`, `colorEnd`, `emitting`; rule #83 `trail-invalid`) samples tick-deterministic 3D camera-facing or 2D XY-planar ribbon quad strips inside `zulvox-vfx` (only hashed in `StateDigest` when trails exist so legacy digests stay bit-exact). Toggle or reset via `entity.setTrailEmitting(emitting)` and `entity.clearTrail()`.
  - `fogVolume` component (`shape`: `box` | `sphere`, `extents`/`radius`, `density`, `color`, `emission`, `falloff`, `heightFade`, `priority`, `enabled`; rule #84 `fog-volume-invalid`) renders localized atmospheric haze/mist strictly outside `StateDigest` in both 3D (depth-clamped analytical ray-box/ray-sphere) and 2D (world-XY slab).

## Behavior Trees, Dynamic Nav Obstacles, Off-Mesh Links, Splines & Foliage (`v2.7.0`)

- **Deterministic Behavior Trees (`*.bt.json`):**
  - Declare behavior tree assets under `assets/**/*.bt.json` (`BehaviorTreeDocument`, `"kind": "behavior"`, schema #10) with typed `initialBlackboard` (`bool`, `float`, `vec3`, `string`) and 12 node kinds (`selector`, `sequence`, `parallel`, `inverter`, `repeat`, `cooldown`, `check-blackboard`, `set-blackboard`, `move-to`, `wait`, `emit-event`, `script-leaf`).
  - Attach `behavior` (`tree`, `enabled`, `tickIntervalTicks`, `blackboardOverrides`; rule #85 `behavior-invalid`). Runtime state (`runningNode`, `blackboard`, timers) is snapshotted and hashed in `StateDigest` under tag `0xA4` (only when present).
  - Control from TypeScript via `@zulvox/api` `ctx.ai.{getBlackboard, setBlackboard, runningNode, resetTree, setEnabled}`, and assign/inspect live `Running Node:` in `zulvox-editor` (`Behaviors` browser category + `BT` badge).
- **Dynamic Navigation Obstacles, Off-Mesh Links & Cost Zones:**
  - `navObstacle` (`shape`: `box` | `cylinder`, `extents`/`radius`/`height`, `carve`, `enabled`; rule #86 `nav-obstacle-invalid`) dynamically carves walkability cells and invalidates the nav grid when toggled or moved.
  - `navLink` (`start`, `end`, `kind`: `jump` | `drop` | `portal`, `bidirectional`, `cost`, `enabled`; rule #87 `nav-link-invalid`) adds off-mesh A* connections bridging ledges and portals.
  - `navCostZone` (`shape`: `box` | `sphere`, `extents`/`radius`, `costMultiplier`, `enabled`; rule #87 `nav-link-invalid`) weights A* traversal cost around hazards or rough terrain.
  - Toggle obstacles and links dynamically from TypeScript via `ctx.world.setNavObstacleEnabled(id, enabled)` and `ctx.world.setNavLinkEnabled(id, enabled)`.
- **Splines & Seeded GPU-Instanced Foliage:**
  - `spline` (`kind`: `catmull-rom` | `bezier`, `points`, `closed`, `worldSpace`, `samplesPerSegment`; rule #88 `spline-invalid`) evaluates arc-length-parameterized paths reusable by `SequenceTrack` (`property: "splineProgress"`, `splineEntity`) and `ctx.world.sampleSpline(entityId, t)`.
  - `foliage` (`asset`, optional `material`/`color`, `areaShape`: `box` | `disc` | `spline` | `terrain`, `extents`/`radius`/`splineEntity`/`splineWidth`/`terrainEntity`, `count`, `minSpacing`, `slopeRangeDeg`, `heightRange`, `scaleRange`, `randomYaw`, `castShadow`, `seed`, `enabled`; rule #89 `foliage-invalid`) scatters ChaCha8-seeded instances strictly outside `StateDigest` and automatically batches opaque static 3D runs into hardware-instanced indirect draw calls (`build_instanced_cull_plan`).

## Dialogue Graphs, Virtual Cameras, Bone Sockets & WebGPU v3.0 (`v3.0.0`)

- **Declarative Localized Dialogue & Quest/Flag Graphs (`*.dialogue.json`):**
  - Declare dialogue graphs under `assets/**/*.dialogue.json` (`DialogueDocument`, `"kind": "dialogue"`, schema #11) with `entryNode`, localized `speakerKey`/`lineKey`/`textKey` keys (validated against `meta.strings`), guarded `choices` (`flag`/`counter` conditions), and `effects` (`set-flag`, `set-counter`, `add-counter`, `emit-event`).
  - Attach `dialogue` (`graph`, `autoStart`, `enabled`; rule #90 `dialogue-invalid` enforces BFS reachability, dead-end checks, unique IDs, and string keys). Runtime `dialogue_state` is hashed in `StateDigest` under tag `0xA5` only when non-empty.
  - Control via `@zulvox/api` `ctx.dialogue.{start, advance, choose, stop, isActive, currentNode, getFlag, setFlag, getCounter, setCounter, addCounter}`, built-in UI actions (`ui-dialogue-advance`, `ui-dialogue-choose:<index>`, `ui-dialogue-close`), and `{dialogue.*}` / `{quest.*}` / `{counter.*}` bindings.
- **Priority-Ranked Virtual Cameras & Trauma Shake:**
  - Attach `virtualCamera` (`mode`: `follow` | `orbit` | `rail` | `dolly`, `priority`, `enabled`, `target`, `offset`, `targetOffset`, `distance`, `fov`/`orthoSize`, `deadzone`, `lookAhead`, `railSpline`, `railProgress`, `blendCurve`: `linear` | `cubic` | `ease-in-out`, `blendDurationS`; rule #91 `virtual-camera-invalid`).
  - Control via `@zulvox/api` `ctx.camera.{setPriority, activate, setEnabled, shake, activeId}`. `camera_rig` and trauma-based `cameraShake` stay strictly outside `StateDigest`.
- **Skeletal `boneSocket` Attachments & Impulse Hit-Reactions:**
  - Attach `boneSocket` (`targetEntity`, `bone` with aliases `hand_r`/`hand_l`/`back`/`foot_l`/`foot_r`, `offset`, `rotationEulerDeg`, `scale`, `enabled`; rule #92 `bone-socket-invalid`) to pin weapons, lanterns, or charms to live animated glTF joints (falling back to entity transform when target has no skeletal rig).
  - Trigger deterministic damped impulse hit-reactions via `ctx.anim.triggerHitReaction(id, impulse, durationS)` or `entity.triggerHitReaction(impulse, durationS)` (hashed under tag `0xA6` only when `Some`).
- **WebGPU `v3.0.0` Export Upgrades:**
  - `zulvox_core.wasm` exports `api_version() == 3000`; `zulvox-gpu.js` adds pure-JS KTX2 (`RGBA8` + `BC7` Mode-6) decoding with native WebGPU BC7 fast-path when supported; `zulvox-sim-web.js` / `zulvox-web.js` add parity for `material`, `dialogue`, `virtualCamera`, `shake`, `hitReaction`, `splineProgress`, and a collapsible in-browser `[F10]` Graphics/Audio/Debug drawer.

## Multi-Scene Streaming, 2D Sprite Sheets & Enhanced Input / Game Feel (`v3.1.0`)

- **Multi-Scene Transitions & Additive Sub-Scenes:**
  - Queue tick-boundary scene transitions via `ctx.world.loadScene(path, fadeS)` or built-in UI action `ui-scene-load:<scenePath>`; entities with `persistent: true` carry `script_state` across scenes while non-persistent physics/render caches reset cleanly (`scene_generation` invalidates renderer meshes/foliage/upscaler history).
  - Attach `streamVolume` (`shape`: `box` | `sphere`, `extents`/`radius`, `subScene`, `prefix`, `loadRadius`, `unloadRadius`, `autoStream`, `enabled`; rules `#93 scene-ref-invalid`, `#94 stream-volume-invalid`) or call `ctx.world.loadSubScene(path, prefix)` / `unloadSubScene(prefix)` to stream entity sub-graphs with deterministic `<prefix>::<id>` IDs.
- **2D Sprite Sheet Animation & Flipbooks (`*.spritesheet.json`):**
  - Declare `SpriteSheetDocument` assets under `assets/**/*.spritesheet.json` (`"kind": "spritesheet"`, schema #12) with grid or pixel `frameRects`, named clips (`frames`, `fps`, `loop`), and deterministic `events` emitted onto the `EventBus` (rule `#95 spritesheet-invalid`).
  - Attach `spriteAnimator` (`sheet`, `clip`, `speed`, `playing`, `loop`, `autoLocomotion`, `flipXFromVelocity`, `idleClip`/`walkClip`/`jumpClip`; hashed under tag `0xA7` only when present) and control via `ctx.spriteAnim.{play, stop, setSpeed, currentClip, currentFrame}` or `entity.{playSpriteAnim, stopSpriteAnim, spriteAnimClip, spriteAnimFrame}`.
- **Enhanced Input, Rebinding, Game-Feel Timers & Haptics:**
  - Configure `hold`, `double-tap`, or `chord` rules in `InputMapConfig.actionTriggers` (rule `#96 input-binding-invalid`) and query via `ctx.input.{isTriggered, justTriggered}`.
  - Persist live key rebinding overrides to `SettingsDocument.inputBindings` via `ui-input-rebind:<action>`, `ui-input-rebind-reset`, or `ctx.input.{rebind, getBindings, resetBindings}` (with `{scene.active}`, `{input.rebinding}`, `{input.bind.<action>}` UI bindings).
  - Configure deterministic `coyoteTimeS` and `jumpBufferS` on `ControllerComponent` (default `0.0` = strict legacy behavior; hashed under tag `0xA8` only when configured/active) and trigger non-digested haptics via `ctx.input.rumble(lowFreq, highFreq, durationMs, playerIndex?)`.
- **WebGPU `v3.1.0` Export Upgrades:**
  - `zulvox_core.wasm` exports `api_version() == 3100`; `game.bundle.json` bundles all `scenes/` and `spritesheets`; `selftest-web.mjs` reports `scenesBundledCount` and `spritesheetsVerifiedCount`.

## Combat, Stats, Inventory/Loot, Force Volumes, Vehicles & Destructibles (`v3.2.0`)

- **Stats, Status Effects & Combat (`stats`, `hitbox`, `hurtbox`):**
  - Declarative `hp`/`maxHp`/`stamina`/`mana`, `team`, `attributes`, and timed `add`/`multiply`/`dot`/`regen` status effects (`stats`, rule `#97 stats-invalid`).
  - `hitbox`/`hurtbox` volumes with team/layer/mask filtering, `hitId` deduplication, `iFramesS`, knockback triggering damped `hitReaction` (`0xA6`) + non-digested `cameraShake`, and `ctx.combat.{getStats, getStat, applyDamage, heal, applyEffect, setHitboxActive, damageDestructible, setForceVolumeEnabled}` (rule `#98 combat-box-invalid`, `StateDigest` tag `0xA9` only when present).
- **Items, Inventory & Loot Tables (`*.items.json`, `inventory`):**
  - Declare `ItemDatabaseDocument` assets under `assets/**/*.items.json` (`"kind": "items"`, schema #13) with stacking, `equipSlot` metadata (auto-attaching equipped items onto matching `boneSocket`s as `{eid}::equip_{slot}`), `statModifiers`, and deterministic ChaCha8 `lootTables` (rule `#99 items-inventory-invalid`, `StateDigest` tag `0xAA` only when present).
  - Use dialogue `has-item` (`item`/`minCount`), `give-item`, and `take-item` guards/effects; script via `ctx.inventory.{add, remove, count, equip, unequip, rollLoot, list}`; bind HUD widgets to `{stats.*}` and `{inventory.*}`.
- **Force Volumes, Raycast Vehicles & Destructibles (`forceVolume`, `vehicle`, `destructible`):**
  - `forceVolume` (`buoyancy` | `wind` | `gravity` | `jumpPad`, `box`/`sphere`, rule `#100 force-volume-invalid`) applies deterministic velocity deltas and drag to dynamic rigidbodies and character controllers.
  - `vehicle` (`wheels`, suspension stiffness/damping, steering/throttle/brake, `ctx.vehicle.{setControls, getState}`) casts deterministic per-wheel suspension rays via Rapier.
  - `destructible` (`hp`/`maxHp`, `shardCount`, `shardMesh`/`shardColor`, `lootDatabase`/`lootTable`, `seed`; rule `#101 vehicle-destructible-invalid`, `StateDigest` tag `0xAB` only when present) shatters into ChaCha8-scattered shard entities and rolls loot drops on fracture.
- **WebGPU `v3.2.0` Export Upgrades:**
  - `zulvox_core.wasm` exports `api_version() == 3200`; `game.bundle.json` bundles `items` databases across startup and secondary scenes; `selftest-web.mjs` reports `itemDatabasesVerifiedCount`.

## GPU Compute Particles, PBR Terrain Splatting, Post-FX Volumes & Outlines (`v3.3.0`)

All `v3.3.0` visual systems are strictly presentation-only (**outside `StateDigest`**):

- **GPU Compute Particles (`gpuParticles`, rule `#102 gpu-particles-invalid`):**
  - `@compute @workgroup_size(64)` curl-noise particle simulation (`1..=65,536` particles) with presets (`rain`, `snow`, `embers`, `spores`, `dust`, `custom`), flipbook sheet UVs, and perspective soft depth fade (`camera_ortho` disables perspective linearization on 2D scenes).
- **4-Layer PBR Terrain Splatting & Triplanar Cliffs (`terrain`, rule `#103 terrain-splat-invalid`):**
  - Up to 4 `splatLayers` (height/slope auto-blending + optional albedo maps), `triplanarEnabled`/`triplanarSlopeThresholdDeg` cliff projection with procedural strata, and atomic `splatOps` brushes (`Splat 0`–`Splat 3` in `zulvox-editor`).
- **Localized `postFxVolume`, `.cube` 3D LUTs & Silhouette Outlines (`postFxVolume`, rule `#104 postfx-volume-invalid`):**
  - Priority-ranked `box`/`sphere` `postFxVolume` blending exposure, bloom, vignette, saturation, contrast, temperature, tint, and Adobe `.cube` 3D LUTs (`"kind": "lut"`, `2³..=65³`) across both 3D HDR (`PostFxPass`) and 2D SDR (`PostFx2dGradePass`, swapchain-safe).
  - Optional `outline` (`enabled`, `color`, `widthPx`) on `mesh` and `sprite` entities plus automatic live selection outlines in `zulvox-editor`. Alpha-tested mask pass ensures pixel-accurate silhouettes on 2D sprites.
- **WebGPU `v3.3.0` Export Upgrades:**
  - `zulvox_core.wasm` exports `api_version() == 3300`; `game.bundle.json` bundles `.cube` LUT files under `luts`; `selftest-web.mjs` reports `lutsVerifiedCount`.

## Studio Visual Node Graph, Timeline Dock, Debug Wireframes & Lobby / Relay (`v3.4.0`)

All `v3.4.0` editor, REPL, lobby, and transport features stay strictly outside `StateDigest`:

- **Visual Node Graph & Multi-Track Timeline (`zulvox-editor`):**
  - Open `*.bt.json` (live play-mode running-node glow), `*.dialogue.json` (BFS reachability error badges), and `*.anim.json` assets via the **Graph** button in `Assets & Prefabs`; open `*.seq.json` assets via **Timeline**. Both save through atomic `workspace.write_json_asset` (`rev_*`) compatible with `Ctrl+Z`/`Ctrl+Y` Undo/Redo.
- **Viewport Debug Wireframes & Watch/Event/REPL Console:**
  - Toggle `Colliders`, `Joints`, `Navigation`, `Splines`, `Volumes (Fog/Audio/PostFX)`, `Lights`, and `Bone Sockets` from the viewport **Show** dropdown (all default `false`).
  - Use the **Watch & Console** bottom dock tab for pinned live entity watches, streaming `EventBus` logs, and the sandboxed read-only QuickJS REPL (`POST /debug/eval`).
- **Multiplayer Lobby, LAN Discovery, Late-Join Snapshot Sync, Spectator Mode & WS Relay (`#105 net-lobby-config-invalid`):**
  - Optional `multiplayer.lobby` (`roomCode`, `allowLateJoin`, `maxSpectators`, `lanDiscoveryPort`, `relayUrl`) validated by rule `#105`.
  - Built-in lobby UI actions: `ui-net-host`, `ui-net-join:<addr|spectator:<addr>>`, `ui-net-ready`, `ui-net-leave`; UI bindings `{net.mode|addr|ready|players|spectators|room}`; loopback Query API routes `GET /net/lobby`, `POST /net/lobby/action`, and `POST /debug/eval`.
  - Run the pure-Rust WebSocket room relay with `zulvox net relay [--bind 127.0.0.1] [--port 7802]` (`/health`, `/ws/relay/{room}`) for browser WebGPU clients (`ZulvoxWsRelayClient`, `zulvox_core.wasm` `api_version() == 3400`, `selftest-web.mjs` `wsRelayClientPresent: true`).

## Engine Parity Extensions (`v3.4.0` — `GAP-1`..`GAP-11`)

These additive `v3.4.0` extensions raise the contract to **48 components**, **108 static rules**, and **14 frozen schemas**:

- **Fonts, Pixelated UI & Segmented `ProgressBar` (`GAP-1`, `GAP-3`, `GAP-11`):** `FontDocument` (`*.font.json`, schema #14), BMFont `.fnt`, `.ttf`/`.otf` via `ProjectUiConfig.defaultFontAsset` & `UiStyle.{fontAsset, fontAntiAlias, imageRendering, sliceInsetsContent}` (`FilterMode::Nearest` sampling, `max(padding[i], slice[i])` 9-slice content insets), segmented `ProgressBar` (`segments`, `segmentGapPx`, `orientation`, `segmentColor`), synced `@zulvox/ui` TSX/CSS parity including 9-slice `<Button>`, and rules `#106 font-invalid` & `#108 ui-slice-overlap`.
- **Reactive `UiNode.bindings` & Runtime `ctx.ui` (`GAP-2`):** Bind `visible`, `value`, `imageAsset`, `text`, `color`, and `background` to `{state.*}` or mutate imperatively with `ctx.ui.{exists, setVisible, setText, setImage, setValue, setStyle, focus}` (strictly outside `StateDigest`).
- **2D Sprite Shaders, Palette LUTs, Overrides & Visibility (`GAP-4`, `GAP-5`, `GAP-10`):** `SpriteComponent.{shader, shaderParams, paletteLut}` (unlit-2D WGSL branch + 1D red-channel palette LUT), `EntityHandle.{setSpriteAsset, setSpriteFlip, setSpriteColor, setSpritePalette, setSpriteVisible, spriteVisible}` (outside `StateDigest`), `effectiveVisible = entity.visible && sprite.visible`, rule `#107 sprite-hidden-with-script`, and `Parallax2dComponent.{screenAnchor, screenOffsetPx}` aspect-independent screen anchoring.
- **Audio Loop Points, Stem Restart & Persistence (`GAP-6`):** `loopStartS`/`loopEndS`/`loopStartSample`/`loopEndSample` & `persistent` on `AudioComponent` / `AdaptiveMusicComponent`, `AdaptiveMusicStem.syncMode` (`continuous` | `restart_on_active`), and `ctx.audio.{playMusic, stopBus, restartStem}`.
- **Modal Pause & Input Context Stack (`GAP-7`):** `ScriptComponent.runWhilePaused`, `ctx.time.{setSimulationPaused, simulationPaused}`, and `ctx.input.{pushContext, popContext}` masking with scene-transition resets.
- **`meta.sceneKind` Validation Exemptions (`GAP-8`):** `SceneMeta.sceneKind` (`gameplay` | `cutscene` | `menu`) exempts cutscenes/menus from `player-spawn` and `playtest-no-player` while keeping `primary-camera`.
- **Self-Test Overrides & Pixel-UI Assertions (`GAP-9`):** `SelfTestScenario.{scene, seedState, saveData}`, `SelfTestExpect.{spriteAnimClip, entityVisible, uiVisible, uiImageAsset}`, CLI `--scene`, and MCP `critic_selftest.scene` with project-relative confinement.
