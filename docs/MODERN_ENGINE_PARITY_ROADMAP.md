# Zulvox Modern Engine Parity Roadmap (`v2.0.0` → `v3.4.0`)

**Status:** Wave 1 Complete (`v2.1.0`–`v2.5.0`, Milestones 1–5) · Wave 2 Complete (`v2.6.0`–`v3.0.0`, Milestones 6–8) · Wave 3 Complete (`v3.1.0`–`v3.4.0`, Milestones 9–12)  
**Companion Documents:** [ARCHITECTURE.md](ARCHITECTURE.md) · [ROADMAP.md](ROADMAP.md) · [CONTRACT_V1.md](CONTRACT_V1.md) · [README.md](../README.md)

---

## 1. Executive Summary & Methodology

### 1.1 Purpose & Strategic Identity

Zulvox `v2.0.0` already delivers an unusually complete foundation for a Rust-native game engine: a unified `wgpu` 3D PBR and 2D sprite/tilemap renderer (with an HD deferred/GI/clouds/ocean tier and DXR 1.1 SVGF path tracing + NVIDIA Streamline 2.x), deterministic Rapier 3D/2D physics, sandboxed ES2020 TypeScript scripting in QuickJS, declarative `@zulvox/ui` TSX/CSS HUDs, deterministic rollback networking with local split-screen, a native `egui` Supervisor Editor co-editing live over a loopback Workspace Service, 6-target cross-platform exports (`windows`, `linux`, `macos`, `android`, `ios`, `web`), and an MCP `2025-03-26` server (`zulvox-mcp`).

This roadmap charts Zulvox's progression from `v2.0.0` toward feature parity with **Unreal Engine 5.5**, **Godot 4.3–4.4**, and **Unity 6** across six core engine pillars—**without compromising Zulvox's defining invariants**:

1. **Bit-Exact Determinism (`StateDigest` Isolation):** Simulation (`zulvox-sim` + `zulvox-physics`) steps at a fixed configurable tick rate (`1..=240` Hz) using `BTreeMap`/`BTreeSet` storage, Rapier `enhanced-determinism`, and ChaCha8 PRNGs. Presentation settings (window mode, display resolution, render resolution, `uiScale`, upscalers, audio buses, spatial attenuation, and DSP playback) MUST remain strictly outside `World::digest()`.
2. **Additive `schemaVersion: 1` Compatibility:** Every contract addition uses `#[serde(default)]` and `#[serde(skip_serializing_if = "Option::is_none")]` so existing `v1.0.0`–`v2.0.0` manifests, scenes, and settings continue to parse unchanged.
3. **AI-First MCP + Human Supervision Parity:** New runtime capabilities expose strict typed schemas in `zulvox-contract`, static diagnostics in `zulvox-critic`, Query API / `@zulvox/api` / `@zulvox/ui` bindings, and visual controls in `zulvox-editor`.
4. **Clean Headless Targets:** `zulvox-player --no-default-features` and `zulvox-sim`/`zulvox-playtest` remain 100% decoupled from GPU, windowing (`winit`), audio device (`cpal`), and `tokio` runtime dependencies.

### 1.2 Scoring & Prioritization Rubric

Every parity gap identified against UE 5.5, Godot 4.3–4.4, and Unity 6 is scored on two independent axes:

#### Importance (`High` | `Medium` | `Low`)
- **High:** Table-stakes capability expected by players or authors in almost every shipped 3D or 2D game (e.g., window modes, independent render/display resolution, audio mixing buses and attenuation curves, 2D dynamic lighting, physics joints/collision layers, animation state machines, interactive UI widgets). Missing these creates immediate friction or blocks entire genres.
- **Medium:** Significant quality, scalability, or workflow multiplier for mid-to-large projects (e.g., GPU-driven indirect culling, projected decals, multi-scene editor tabs, terrain/tilemap paint brushes, audio DSP zones, KTX2/BC7 texture compression, WebGPU scripting/UI parity).
- **Low:** Specialized or ecosystem-specific capabilities whose absence does not block typical indie/AA 3D and 2D production, or where Zulvox already provides a viable alternative.

#### Feasibility (`High` | `Medium` | `Low`)
- **High:** Integrates cleanly into existing `zulvox-*` crates (`zulvox-contract`, `zulvox-render`, `zulvox-audio`, `zulvox-physics`, `zulvox-ui`), requires zero or minimal pure-Rust dependencies, preserves `SCHEMA_VERSION: 1` and `StateDigest` determinism trivially, and can be thoroughly verified via automated headless and offscreen GPU tests.
- **Medium:** Requires multi-crate architectural coordination, new shader/compute passes, non-trivial editor UX, or WASM/WebGPU runtime bridging, while still fitting cleanly within Zulvox's existing Rust/WGSL/QuickJS stack.
- **Low:** Demands large external proprietary SDKs, multi-month compiler/platform rewrites, or fundamental breaks with deterministic simulation invariants.

---

## 2. Zulvox `v2.0.0` Baseline vs. Unreal Engine 5.5, Godot 4.3–4.4, and Unity 6

### 2.1 Pillar 1 — Rendering & Display

| Capability Area | Unreal Engine 5.5 | Godot 4.3–4.4 | Unity 6 | Zulvox `v2.0.0` Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Window & Display Modes** | Windowed, Windowed Fullscreen, Exclusive Fullscreen, DPI & monitor selection | Windowed, Borderless Fullscreen, Exclusive Fullscreen (`DisplayServer`) | `FullScreenMode` (`Windowed`, `FullScreenWindow`, `ExclusiveFullScreen`) | `ProjectWindowConfig` only exposes `width`, `height`, `title`, `presentMode`, `fpsCap`; `winit` opens a fixed `LogicalSize` windowed frame with no `windowMode` or `resizable` toggle |
| **Render vs. Display Resolution** | Decoupled `r.ScreenPercentage`, dynamic res, TSR / DLSS / FSR | Stretch mode + `scaling_3d_scale` (`viewport` / `canvas_items`, FSR 1/2) | `DynamicResolutionHandler`, render scale, STP (Spatial-Temporal Post-Processing) | `GraphicsSettings.renderScale` (`0.5..=1.0`) scales output dims; **no** explicit `renderWidth` × `renderHeight`, **no** supersampling (`>100%`), and upscaler toggle forces HDR+post-FX even for 2D/Low scenes; DLSS setup hardcodes `1280×720` |
| **3D Lighting, Shadows & GI** | Lumen HW/SW GI, MegaLights stochastic direct lighting, Virtual Shadow Maps | Forward+ / Mobile / Compatibility, SDFGI / VoxelGI, Directional/Omni/Spot shadows | URP/HDRP Render Graph, Adaptive Probe Volumes (APV), Screen-Space GI | Unified 11-layer `Depth32Float` shadow array (3-cascade CSM + 2 spot + 6-face point), HDR Bloom/SSAO/SSR/DoF/Motion Blur, IBL cubemaps, HD Deferred 64-light tier, 3D Voxel RT GI, DXR 1.1 + SVGF Path Tracing |
| **Geometry, Sky & Water** | Nanite virtualized micropolygons, Volumetric Cloud/Sky, Water plugin | Mesh LOD / HLOD, `FogVolume`, volumetric fog, custom `CompositorEffect` | GPU Resident Drawer, GPU Occlusion Culling, HDRP Clouds & Water | Virtual Geometry meshlets + 3-level CPU frustum/LOD culling, Volumetric Perlin-Worley Clouds, 6-wave Gerstner Ocean, sandboxed `naga`-validated `*.shader.wgsl` surface shaders |
| **Upscaling & Low Latency** | TSR, DLSS, Reflex | FSR 1.0 / FSR 2.2 | STP, DLSS, Reflex | Built-in 16-phase Halton TSR + RCAS + opt-in NVIDIA Streamline 2.x (`DLSS SR/RR`, `DLSS-G 2x`, `Reflex`, `PCL`) |
| **2D Rendering** | Paper2D (limited) | Rich 2D lights (`PointLight2D`, `DirectionalLight2D`), normal/specular maps, `LightOccluder2D`, `Parallax2D` | 2D URP lights, 2D normal maps, 2D shadows, Sprite Shape | Alpha-sorted 2D sprites (`sortLayer`/`order`, `flipX`/`flipY`, `opacity`) & nearest-filtered tilemaps (`TilemapComponent`); **no** 2D lights, 2D normal maps, or parallax layers |
| **Decals & Probes** | Deferred decals, Reflection Captures | `Decal` node, `ReflectionProbe` | URP/HDRP Decal Projector, Reflection Probes | **No** projected decals; single global IBL cubemap rather than localized reflection probes |

- **Where Zulvox `v2.0.0` Excels:** Hardware DXR 1.1 inline ray queries (`enable wgpu_ray_query;`) with À-Trous SVGF path-tracing denoising, native D3D12 NVIDIA Streamline 2.x (`DLSS SR`, `DLSS-RR`, `DLSS-G 2x`, `Reflex`), a 5-pillar HD Renderer Tier (`deferred.rs`, `virtual_geo.rs`, `rtgi.rs`, `clouds.rs`, `ocean.rs`), split-screen multi-viewport rendering (`2h`/`2v`/`3`/`4g`), and GPU `R32Uint` ID + `R32Float` depth inspection buffers for automated agent QA.
- **Concrete Parity Gaps:**
  - `GAP-R1` (**High / High**): Window mode (`windowed`, `windowed_fullscreen`, `fullscreen`), `resizable` flag, and live runtime resolution switching.
  - `GAP-R2` (**High / High**): Explicit decoupled internal render resolution (`renderWidth` × `renderHeight`) independent of display resolution, supporting both sub-native scaling and supersampling (`render > display`) with a clean bilinear `BlitPass` for 2D/Low-preset SDR paths.
  - `GAP-R3` (**High / High**): 2D dynamic lighting (`PointLight2D`/`DirectionalLight2D`), sprite/tilemap normal maps, 2D shadow occluders, and `Parallax2D` depth layers.
  - `GAP-R4` (**Medium / Medium**): GPU-driven indirect draw culling (`draw_indexed_indirect`) and hardware instancing for high-density scenes.
  - `GAP-R5` (**Medium / Medium**): Projected deferred/mesh decals and localized reflection probes.

---

### 2.2 Pillar 2 — Editor & Workflow Tools

| Capability Area | Unreal Engine 5.5 | Godot 4.3–4.4 | Unity 6 | Zulvox `v2.0.0` Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Scene Authoring & Multi-Scene** | Level Browser, World Partition, Sublevels, OFPA | Multi-scene editor tabs, embedded Play window, Prefab/Scene inheritance | Multi-scene Hierarchy, Prefab Stage isolation, Scene/Game view | Single active scene in `zulvox-editor` (`egui` + `wgpu`), Scene Hierarchy with category filters, 3D/2D `Move`/`Rotate`/`Scale` gizmos + snapping |
| **Live Collaboration & History** | Multi-User Editing (separate server), Transaction Undo/Redo | Local UndoRedo per scene | Local Undo + Version Control integrations | **Native loopback Workspace Service** (`.zulvox/service.json`) supporting live human + `mcp-agent` co-editing, presence heartbeats, RFC 6902 diff viewer, and 1-click Revert; **lacks** `Ctrl+Z`/`Ctrl+Y` keyboard undo stack |
| **World & 2D Painting Tools** | Landscape Sculpt/Paint, Foliage Brush | `TileMapLayer` brush/autotile/terrain painter, 3D gridmap | Terrain Tools (sculpt/splatmap), Tile Palette brush | `TerrainComponent` 7-op procedural stack and `TilemapComponent` JSON layers exist at runtime, **but** no interactive terrain sculpt/paint brush or 2D tilemap painter in `zulvox-editor` |
| **Asset & Code Authoring** | Content Browser (thumbnails), Material Graph, IDE external | FileSystem dock (UID tracking), Visual Shader Editor, built-in GDScript/Shader editor | Project window (thumbnails), Shader Graph, external IDE | `Assets & Prefabs` browser with category filters, drag-drop viewport placement, `+ Import` bar, and embedded `Code & Shaders` editor (`naga` WGSL + `oxc`/`tsc` TS live diagnostics); **lacks** rendered asset thumbnails & UID rename refactoring |
| **Profiling & Validation** | Unreal Insights, Map Check | Profiler, Monitors | Unity Profiler, Memory Profiler | Built-in `Diagnostics` deck (65 rules + `playtest`), `zulvox-profiler` flight recorder (`/profile/why`, baseline diff, Chrome Trace/Perfetto export) |

- **Where Zulvox `v2.0.0` Excels:** Seamless human + AI co-editing over `.zulvox/service.json` with atomic RFC 6902 revisions, live presence, embedded `naga`/`oxc`/`tsc` Code & Shaders editing, and zero-setup automated playtest/diagnostics inside the editor.
- **Concrete Parity Gaps:**
  - `GAP-E1` (**Medium / Medium**): Multi-scene editor tabs and isolated Prefab Stage editing (`*.prefab.json`).
  - `GAP-E2` (**Medium / Medium**): Interactive in-editor Terrain sculpt/paint brushes and 2D TileMap brush/autotile painter.
  - `GAP-E3` (**Medium / High**): Editor Undo/Redo keyboard shortcuts (`Ctrl+Z` / `Ctrl+Y`) backed by workspace revisions, plus rendered thumbnail previews in `Assets & Prefabs` and safe asset rename/UID reference refactoring.

---

### 2.3 Pillar 3 — Gameplay & Physics

| Capability Area | Unreal Engine 5.5 | Godot 4.3–4.4 | Unity 6 | Zulvox `v2.0.0` Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Rigidbodies, Constraints & Layers** | Chaos Physics constraints, vehicles, physical materials, collision channels | Jolt / Godot Physics joints (Pin, Hinge, Slider, 6DOF), 32-bit collision layers/masks | PhysX / Physics2D joints (`HingeJoint`, `SpringJoint`, `ConfigurableJoint`), Layer Collision Matrix | Deterministic `rapier3d` + `rapier2d` (`enhanced-determinism`, `serde-serialize`), rigidbodies, triggers, `character3d`/`character2d`/`topdown2d` controllers, raycasts, overlaps; **no** physics joints/constraints or collision layers/masks |
| **Character Animation & IK** | AnimBP State Machines, Blend Spaces, Control Rig / Full-Body IK, Anim Notifies | `AnimationTree` (StateMachine, BlendSpace1D/2D), `SkeletonModifier3D` / `SkeletonIK3D`, Call Method tracks | Animator Controller (State Machine, Blend Trees), Animation Rigging (Two-Bone IK), Animation Events | `zulvox-anim`: glTF skinning & clip playback (`idle`/`walk`/`jump`), linear clip crossfade (`blendS`), `autoLocomotion` speed threshold; **no** programmable state machine, 1D/2D blend trees, animation events, or IK |
| **Scripting & AI** | C++ / Blueprints, Behavior Trees, StateTree, EQS | GDScript / C#, `NavigationAgent2D/3D` | C# (.NET/IL2CPP), Input System, AI Navigation | Strict ES2020 TypeScript → Oxc → QuickJS (`rquickjs`) with bulk `Float32Array`/`Int32Array` queries, hot reload, deterministic `Math.random`/`Date.now`; `zulvox-nav` A* grid/terrain steering (`patrol`/`chase`/`flee`/`wander`) |
| **Cinematics & Multiplayer** | Sequencer, Iris / Replication | `AnimationPlayer` tracks, MultiplayerSpawner | Cinemachine, Timeline, Netcode | `zulvox-net` deterministic UDP rollback multiplayer + fault-injection simulator + 2–4P split-screen; **no** timeline/sequencer cutscene tracks or moving-platform kinematic carry |

- **Where Zulvox `v2.0.0` Excels:** Guaranteed cross-platform simulation determinism (`StateDigest`, replay verification, rollback netcode), built-in character-feel probes (`zulvox feel`), zero-DOM sandboxed TypeScript scripting with live hot reload, and unified 3D/2D A* navigation.
- **Concrete Parity Gaps:**
  - `GAP-G1` (**High / High**): Physics joints/constraints (`fixed`, `hinge`/`revolute`, `slider`/`prismatic`, `spring`) and collider collision layers/masks (`layer` / `mask` bitmasks honored by contacts, triggers, character controllers, and raycasts).
  - `GAP-G2` (**High / Medium**): Declarative Animation State Machine, 1D/2D Blend Trees, animation timeline events, and 2-bone IK solver (`zulvox-anim`).
  - `GAP-G3` (**Medium / High**): Moving-platform kinematic passenger carry and deterministic camera/entity Sequencer/Timeline tracks.

---

### 2.4 Pillar 4 — Audio

| Capability Area | Unreal Engine 5.5 | Godot 4.3–4.4 | Unity 6 | Zulvox `v2.0.0` Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Bus / Mixer Hierarchy** | Sound Classes & Sound Mixes, Submixes | AudioServer Bus Tree (`Master`, `Music`, `SFX`, etc.) with per-bus gain/mute/solo | `AudioMixer` groups & Snapshots | Single flat `master_volume` + `muted` on `AudioEngine`; **no** per-category buses (`music`, `sfx`, `ambient`, `ui`) or persisted bus volumes |
| **Spatial Attenuation & Panning** | Selectable attenuation curves (`Linear`, `Log`, `Inverse`, `NaturalSound`), custom curves | `AudioStreamPlayer3D` attenuation models (`InverseDistance`, `InverseSquare`, `Logarithmic`), `unit_size` | `AudioSource` Rolloff (`Logarithmic`, `Linear`, `Custom`), `minDistance`/`maxDistance` | Fixed linear `(1.0 - dist / max_distance)` falloff only (`DEFAULT_MAX_DISTANCE = 20.0`) + equal-power stereo panning; **no** selectable attenuation curves or `refDistance`/`rolloff` |
| **DSP Effects & Mixing** | MetaSounds DSP graph, Source Effects, Reverb, Ducking | Bus Effects (`LowPassFilter`, `Reverb`, `Compressor`, `Limiter`, `Chorus`) | `AudioMixer` DSP effects (`Lowpass`, `Reverb`, `Duck Volume`), Audio Reverb Zones | Pure-Rust 48 kHz stereo mixer (`cpal` + `NullAudioBackend`), WAV/OGG/MP3 decoding (`symphonia`), ChaCha8 procedural synth (9 presets); **no** real-time DSP filters, reverb zones, or sidechain ducking |
| **Adaptive Music & Streaming** | Quartz beat-sync, MetaSounds interactive transitions | `AudioStreamInteractive`, `AudioStreamSynchronized`, `AudioStreamPlaylist` | Scriptable Audio / middleware integrations, `LoadType.Streaming` | Clips are decoded fully into memory (`AudioClip.samples`); **no** beat-synced stems, seamless crossfade groups, or streaming from disk |

- **Where Zulvox `v2.0.0` Excels:** Pure-Rust, deterministic-safe 48 kHz mixer decoupled from `StateDigest`, built-in ChaCha8 procedural WAV synthesizer (`zulvox synth`), zero-setup `.wav`/`.ogg`/`.mp3` decoding via `symphonia`, and clean `NullAudioBackend` headless compatibility.
- **Concrete Parity Gaps:**
  - `GAP-A1` (**High / High**): Audio Bus hierarchy (`master`, `music`, `sfx`, `ambient`, `ui`) with per-bus volume/mute, settings persistence, and non-double-scaled `Master` routing.
  - `GAP-A2` (**High / High**): Configurable spatial distance attenuation curves (`linear`, `inverse`, `exponential`) with `refDistance` and `rolloff` parameters and smooth `maxDistance` termination.
  - `GAP-A3` (**Medium / Medium**): Real-time audio DSP effects (biquad `LowPass`/`HighPass`, spatial `ReverbZone`, voice-triggered bus ducking) and adaptive music stem crossfading / disk streaming.

---

### 2.5 Pillar 5 — UI

| Capability Area | Unreal Engine 5.5 | Godot 4.3–4.4 | Unity 6 | Zulvox `v2.0.0` Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Layout & Authoring** | UMG Designer (anchors, canvas, boxes) | `Control` anchors/containers + `Theme` | UI Toolkit (`UXML` + `USS` Flexbox) | Canonical `UiDocument` JSON IR + `@zulvox/ui` TSX/CSS compiler (`taffy 0.17` Flexbox), `{binding}` string interpolation, `strings.<locale>.json`, `UiScaleMode` (`dpi`/`reference_height`/`physical`) |
| **Interactive Widget Set** | Button, Slider, CheckBox, ComboBox, ScrollBox, EditableText, ProgressBar | `Button`, `HSlider`, `CheckButton`, `OptionButton`, `ScrollContainer`, `LineEdit`, `RichTextLabel` | `Button`, `Slider`, `Toggle`, `DropdownField`, `ScrollView`, `TextField` | `container`, `panel`, `text`, `button`, `badge`, `progress-bar`, `image`, `spacer`; **no** `slider`, `toggle`/`checkbox`, `scroll-view`, `dropdown`, or `text-input` |
| **Navigation, Animation & Text** | Common UI gamepad focus routing, Widget Animations, SDF/HarfBuzz text | Focus neighbor routing, `Tween` animations, MSDF fonts + full Unicode shaping | FocusController, USS `transition` & `@keyframes`, TextCore SDF | Hover/pressed tints and keyboard arrows inside hardcoded `[F10]` modal; **no** general gamepad/keyboard focus graph, CSS transitions, 9-slice/SVG images, or full Unicode/CJK glyph paging (ASCII `0x20..=0x7E` atlas) |
| **Automated UI QA** | Manual / Slate Reflector | Manual | UI Toolkit Debugger | Built-in `zulvox-critic::ui_critic` (`audit_ui_layout`) auditing WCAG 2.1 contrast, overlaps, clipping, and bounds across `1280×720`, `1920×1080`, `800×600` |

- **Where Zulvox `v2.0.0` Excels:** Declarative `@zulvox/ui` TSX/CSS workflow familiar to web/AI authors, deterministic `taffy` Flexbox layout, mipmapped `ab_glyph` SDF/alpha font atlas, and automatic multi-viewport WCAG + overlap/clipping validation (`zulvox ui-check`).
- **Concrete Parity Gaps:**
  - `GAP-U1` (**High / Medium**): Interactive runtime UI widgets (`Slider`, `Toggle`, `ScrollView`, `Dropdown`, `TextInput`) in `UiNodeKind`, `@zulvox/ui` TSX, `taffy` layout, and `UiPass`.
  - `GAP-U2` (**High / Medium**): General UI focus graph (keyboard `Tab`/arrows + gamepad D-pad/stick navigation) and CSS `transition` / state animations.
  - `GAP-U3` (**Medium / Medium**): 9-slice sprite borders, dynamic Unicode/CJK glyph atlas paging, and rich inline text spans.

---

### 2.6 Pillar 6 — Asset Pipeline & Cross-Platform Export

| Capability Area | Unreal Engine 5.5 | Godot 4.3–4.4 | Unity 6 | Zulvox `v2.0.0` Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Model & Texture Formats** | glTF, FBX, USD, BCn/ASTC cooked textures | Native glTF/Blender/FBX (`ufbx`), VRAM compression (`BPTC`/`ETC2`/`ASTC`) | glTF, FBX, PSD/Aseprite, Crunch/BC7/ASTC, mipmap streaming | Native `.glb`/`.gltf` (`KHR_materials_emissive_strength`, `transmission`, `ior`), pure-Rust `.obj`+`.mtl`→`.glb`, `.fbx`/`.blend` via Blender/Assimp/FBX2glTF, `.png`/`.jpeg`/`.hdr` uploaded uncompressed RGBA8; **no** KTX2/BC7/ASTC GPU block compression or native pure-Rust FBX |
| **Runtime Loading & Streaming** | Async I/O Dispatcher, Zen Loader | `ResourceLoader.load_threaded_request` | Addressables, `AsyncOperation` | Synchronous scene/asset loading during scene load; **no** async background streaming or progressive LOD/texture mip streaming |
| **Cross-Platform Packaging** | Windows, Linux, macOS, Android, iOS, Consoles, Web (limited) | Windows, Linux, macOS, Android, iOS, Web (WASM) | Windows, Linux, macOS, Android, iOS, WebGPU/WebGL2, Consoles | 6 targets (`windows`, `linux`, `macos`, `android`, `ios`, `web`) with deterministic `.zpak`, `SHA256SUMS.txt`, and `zulvox export-sign` |
| **Web Export Runtime Parity** | Legacy / unsupported in UE5 | Full engine compiled to WASM (GDScript + UI + physics) | Full C# IL2CPP → WASM + WebGPU/WebGL2 | Browser player renders 3D PBR/shadows/sky/split-screen/`.glb`/Web Audio (`zulvox_core.wasm`), **but** does **not** yet execute full QuickJS gameplay scripts or `SceneDocument.ui` TSX HUDs inside the browser bundle |

- **Where Zulvox `v2.0.0` Excels:** Reproducible single-binary `.zpak` archives with SHA-256 footer verification, 6-target export matrix with macOS Metal `.app` + Android Gradle + iOS XcodeGen + signing helpers (`zulvox export-sign`), and a clean WebGPU/WebGL2/Canvas2D browser player with W3C SHA-384 SRI.
- **Concrete Parity Gaps:**
  - `GAP-P1` (**Medium / Medium**): KTX2/Basis Universal (BC7/ASTC/ETC2) GPU texture compression and pre-baked mipmaps to cut VRAM usage and load times.
  - `GAP-P2` (**Medium / Medium**): Web export full gameplay parity (running QuickJS/WASM simulation ticks + `SceneDocument.ui` rendering in browser exports).
  - `GAP-P3` (**Medium / Medium**): Async background asset streaming (`AssetLoader` worker queue) for large scenes.
  - `GAP-P4` (**Low / Medium**): Pure-Rust `.fbx` parser (`ufbx` / native crate) removing external Blender/Assimp requirements for `.fbx` imports.

---

## 3. Prioritized Gap Matrix

| Gap ID | Pillar | Capability / Feature | UE 5.5 / Godot 4.3–4.4 / Unity 6 Reference | Zulvox `v2.0.0` State | Importance | Feasibility | Assigned Milestone |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GAP-R1`** | Rendering & Display | Window modes (`windowed`, `windowed_fullscreen`, `fullscreen`), `resizable`, live display resolution switching | UE5 WindowMode / Godot `DisplayServer` / Unity `FullScreenMode` | Fixed `LogicalSize` windowed launch only | **High** | **High** | **Milestone 1 (`v2.1.0`)** |
| **`GAP-R2`** | Rendering & Display | Decoupled internal render resolution (`renderWidth` × `renderHeight`) vs. display resolution (scaling + supersampling + clean SDR/HDR blit) | UE5 `r.ScreenPercentage` / Godot `scaling_3d_scale` / Unity `DynamicResolutionHandler` | `renderScale` only; no fixed `WxH`, no supersampling, forces post-FX on 2D/Low, hardcoded DLSS `1280×720` | **High** | **High** | **Milestone 1 (`v2.1.0`)** |
| **`GAP-A1`** | Audio | Audio Bus hierarchy (`master`, `music`, `sfx`, `ambient`, `ui`) with per-bus volume/mute & `settings.json` persistence | UE5 Sound Classes / Godot AudioServer Buses / Unity `AudioMixer` groups | Flat `master_volume` + `muted` only | **High** | **High** | **Milestone 1 (`v2.1.0`)** |
| **`GAP-A2`** | Audio | Spatial distance attenuation curves (`linear`, `inverse`, `exponential`) with `refDistance` & `rolloff` | UE5 Attenuation Curves / Godot `AudioStreamPlayer3D` / Unity `AudioSource` Rolloff | Linear `max_distance` falloff only | **High** | **High** | **Milestone 1 (`v2.1.0`)** |
| **`GAP-R3`** | Rendering & Display | 2D dynamic lighting (`PointLight2D`/`DirectionalLight2D`), 2D normal maps, shadow occluders & `Parallax2D` | Godot `PointLight2D` + `Parallax2D` / Unity 2D URP Lights | Unlit alpha-sorted sprites & tilemaps only | **High** | **High** | **Milestone 2 (`v2.2.0`)** |
| **`GAP-G1`** | Gameplay & Physics | Physics joints/constraints (`fixed`, `hinge`, `slider`, `spring`) & collision layers/masks | UE5 Chaos Constraints / Godot Joints & Layers / Unity Joints & Layer Matrix | Rigidbodies, colliders, triggers, raycasts; no joints or layer bitmasks | **High** | **High** | **Milestone 2 (`v2.2.0`)** |
| **`GAP-G2`** | Gameplay & Physics | Animation State Machine, 1D/2D Blend Trees, animation events & 2-bone IK | UE5 AnimBP & Control Rig / Godot `AnimationTree` & `SkeletonModifier3D` / Unity Animator | Single-clip playback + linear `blendS` crossfade only | **High** | **Medium** | **Milestone 3 (`v2.3.0`)** |
| **`GAP-R4`** | Rendering & Display | GPU-driven indirect culling (`draw_indexed_indirect`) & hardware instancing | UE5 Nanite culling / Godot RenderingDevice compute / Unity GPU Resident Drawer | CPU cluster frustum/LOD culling + per-draw calls | **Medium** | **Medium** | **Milestone 3 (`v2.3.0`)** |
| **`GAP-R5`** | Rendering & Display | Projected decals & localized reflection probes | UE5 Deferred Decals / Godot `Decal` & `ReflectionProbe` / Unity Decal Projector | Single global IBL cubemap; no projected decals | **Medium** | **Medium** | **Milestone 3 (`v2.3.0`)** |
| **`GAP-U1`** | UI | Rich interactive widgets (`Slider`, `Toggle`, `ScrollView`, `Dropdown`, `TextInput`) | UE5 UMG / Godot `Control` / Unity UI Toolkit | 8 basic widgets (`Button`, `ProgressBar`, `Text`, `Panel`, etc.) | **High** | **Medium** | **Milestone 4 (`v2.4.0`)** |
| **`GAP-U2`** | UI | General gamepad/keyboard focus navigation graph & CSS transitions/keyframes | UE5 Common UI / Godot Focus Neighbors & `Tween` / Unity FocusController & USS Transitions | Focus nav limited to `[F10]` modal; no CSS transitions | **High** | **Medium** | **Milestone 4 (`v2.4.0`)** |
| **`GAP-E1`** | Editor & Workflow | Multi-scene tabs & isolated Prefab Stage editing | Godot multi-scene tabs / Unity Prefab Stage | Single active scene in `zulvox-editor` | **Medium** | **Medium** | **Milestone 4 (`v2.4.0`)** |
| **`GAP-E2`** | Editor & Workflow | In-editor Terrain sculpt/paint brushes & 2D TileMap brush/autotile painter | UE5 Landscape / Godot `TileMapLayer` editor / Unity Terrain & Tile Palette | Procedural JSON terrain ops & tilemap text rows only | **Medium** | **Medium** | **Milestone 4 (`v2.4.0`)** |
| **`GAP-E3`** | Editor & Workflow | `Ctrl+Z`/`Ctrl+Y` undo/redo shortcuts, asset thumbnail previews & UID rename safety | UE5/Godot/Unity standard editor workflows | Revision Revert button in Activity tab; icon-only asset cards | **Medium** | **High** | **Milestone 4 (`v2.4.0`)** |
| **`GAP-G3`** | Gameplay & Physics | Moving-platform kinematic carry & Timeline/Sequencer cutscene tracks | UE5 Sequencer / Godot `AnimationPlayer` / Unity Timeline | Manual script velocity matching; no declarative cutscene tracks | **Medium** | **High** | **Milestone 4 (`v2.4.0`)** |
| **`GAP-A3`** | Audio | Real-time audio DSP (`LowPass`, `ReverbZone`, bus ducking), adaptive music crossfading & disk streaming | UE5 MetaSounds / Godot Bus Effects & `AudioStreamInteractive` / Unity `AudioMixer` | In-memory uncompressed sample mixing without DSP filters | **Medium** | **Medium** | **Milestone 5 (`v2.5.0`)** |
| **`GAP-P1`** | Asset Pipeline | KTX2/BC7/ASTC GPU texture compression & prebuilt mipmaps | UE5 Oodle/BCn / Godot VRAM Import / Unity Crunch/BC7 | Uncompressed RGBA8 runtime texture uploads | **Medium** | **Medium** | **Milestone 5 (`v2.5.0`)** |
| **`GAP-P2`** | Asset Pipeline | WebGPU export full QuickJS gameplay + `SceneDocument.ui` runtime parity | Godot Web WASM / Unity WebGPU/IL2CPP | Browser player renders meshes/audio; omits QuickJS & `SceneDocument.ui` | **High** | **Medium** | **Milestone 5 (`v2.5.0`)** |
| **`GAP-P3`** | Asset Pipeline | Async background asset streaming worker queue | UE5 Async I/O / Godot `ResourceLoader` / Unity Addressables | Synchronous scene load | **Medium** | **Medium** | **Milestone 5 (`v2.5.0`)** |
| **`GAP-U3`** | UI | 9-slice image borders & dynamic Unicode/CJK glyph atlas paging | Godot 9-patch + MSDF / Unity UI Toolkit | ASCII `0x20..=0x7E` atlas & stretch image quads | **Low** | **Medium** | **Milestone 5 (`v2.5.0`)** |
| **`GAP-P4`** | Asset Pipeline | Pure-Rust FBX importer (`ufbx` bridge) without external Blender/Assimp | Godot 4.3 `ufbx` built-in FBX import | Requires Blender, Assimp, or FBX2glTF on `PATH` | **Low** | **Medium** | *Post-v2.5 Backlog* |

---

## 4. Numbered Milestone Roadmap (`v2.1.0` → `v2.5.0`)

### Milestone 1 (`v2.1.0`) — Display & Window Modes, Decoupled Render Resolution & Audio Bus/Attenuation Architecture

**Target Version:** `2.1.0`  
**Priority:** Importance `High` · Feasibility `High`  
**Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-sim`, `zulvox-script`, `zulvox-ui`, `zulvox-query`, `zulvox-audio`, `zulvox-render`, `zulvox-editor`, `zulvox-runtime`, `zulvox-player`, `zulvox-mcp`

#### 1A. Window Modes (`windowed`, `windowed_fullscreen`, `fullscreen`) & Decoupled Render Resolution (`renderWidth` × `renderHeight` vs Display Resolution)

Modern engines decouple **display presentation** (window mode and output swapchain dimensions) from **internal scene render resolution** (allowing sub-native rendering for performance or supersampling above native output while keeping 2D UI crisp at native display pixels).

1. **Contract & Persistence (`zulvox-contract`, `zulvox-critic`):**
   - Add `WindowMode` enum (`windowed` [default], `windowed_fullscreen` with `borderless_fullscreen`/`borderless` serde aliases, `fullscreen`).
   - Extend `ProjectWindowConfig` with additive fields (`#[serde(default)]`):
     - `windowMode: WindowMode`
     - `resizable: bool` (default `true`)
     - `renderWidth?: u32` and `renderHeight?: u32` (paired optional fixed internal render resolution).
   - Extend `GraphicsSettings` with `renderWidth?: u32` and `renderHeight?: u32`, and `SettingsDocument` with `windowMode: WindowMode`.
   - Add static contract rule **#66** `window-config-invalid` (`since: "2.1.0"`): enforces `width` in `64..=7680`, `height` in `64..=4320`, and requires `renderWidth`/`renderHeight` to be paired and within `64..=7680` × `64..=4320`. Validate `GraphicsSettings` `renderWidth`/`renderHeight` in `validate_graphics_settings`.
2. **Supersampling, Upscaling & Clean SDR/HDR Resampling (`zulvox-render::renderer`, `upscaler.rs`):**
   - Internal render resolution `(rw, rh)` resolves via strict precedence:
     `RenderFrameRequest.render_width/height` > `graphics_override.render_width/height` > `world.manifest_render_width/height` > `effective_render_scale() * out_dims`.
   - `resolve_render_dims` clamps explicit `(rw, rh)` to `[64, max_dim]` without clamping down to `out_w`/`out_h`, enabling true **supersampling** (`rw > out_w`) as well as sub-native rendering (`rw < out_w`).
   - When `upscaler_active == false` (`UpscalerMode::Off` and `AntiAliasingMode != Taa`) and `(render_w, render_h) != (out_w, out_h)`, render the scene into a cached intermediate `(render_w, render_h)` color + depth target (`ResampleTargets`) and execute a dedicated bilinear `BlitPass` into the native `(out_w, out_h)` swapchain/offscreen target **before** `UiPass`. Crucially, `build_frame_setup` does **not** force `postfx_active = true` merely because resolution differs—preserving 100% faithful SDR colors on 2D and `Low`-preset scenes.
   - Ensure `UpscalerPass` (`fs_tsr_resolve` / `fs_rcas`) handles `render_w > out_w` safely, and replace hardcoded `1280×720` DLSS `output_width`/`output_height` in `set_graphics_settings` with tracked `last_output_dims`.
3. **Window Management & Precedence (`zulvox-render::window`):**
   - Precedence at launch: **CLI flags (`--width`, `--height`, `--window-mode`, `--resizable`, `--render-width`, `--render-height`) > `settings.json` (only when present on disk) > `manifest.window`**.
   - `PlayApp` configures `winit 0.30` `WindowAttributes` (`with_resizable`, `with_inner_size`, `Fullscreen::Borderless`, `Fullscreen::Exclusive` via `select_exclusive_video_mode` with borderless fallback) and handles live switching—including a `pending_windowed_size` guard when exiting fullscreen so OS window restoration never overrides the requested windowed dimensions.
4. **In-Game `[F10]` Overlay, `@zulvox/api` & `@zulvox/ui` (`graphics_ui.rs`, `zulvox-sim`, `zulvox-script`, `zulvox-ui`):**
   - Expand `[F10]` overlay from `16` to **`19` rows**: Row `16` (**Window Mode**), Row `17` (**Display Resolution**), Row `18` (**Render Resolution** `Auto (Scale)` or `960x540`..`3840x2160`). Row `2` (**Upscaler Quality**) displays `"N/A (Fixed Render Res)"` when fixed `renderWidth`/`renderHeight` is set. Compact `gfx_modal` height (`<= 550px`, auto-fit) passes `audit_ui_layout` across `1280×720`, `1920×1080`, and `800×600`.
   - Add `GraphicsCommand::{SetWindowMode, SetWindowResolution, SetRenderResolution}` updating `World` presentation state synchronously inside `enqueue_graphics_command` (outside `StateDigest`).
   - Add `@zulvox/ui` built-in actions (`ui-graphics-window-mode:*`, `ui-graphics-resolution:<W>x<H>`, `ui-graphics-render-res:<auto|W>x<H>`) with strict validation, `{graphics.windowMode}`, `{graphics.windowWidth}`, `{graphics.windowHeight}`, `{graphics.renderWidth}`, `{graphics.renderHeight}`, `{graphics.renderResolution}` UI bindings, and `@zulvox/api` `ctx.graphics.{getDisplaySettings, setWindowMode, setResolution, setRenderResolution}`.
5. **Editor, CLI, Query API & MCP (`zulvox-editor`, `zulvox-runtime`, `zulvox-player`, `zulvox-query`, `zulvox-mcp`):**
   - `zulvox-editor`: Add `Window Mode`, `Resizable`, `Render Width`, and `Render Height` controls to Project Settings and Graphics Inspector modals (editor host window itself stays `Windowed` at native panel resolution).
   - `zulvox` & `zulvox-player`: Add `--window-mode`, `--render-width`, `--render-height`, `--resizable` (both `--window` and `--offscreen --screenshot`).
   - `zulvox-query` & `zulvox-mcp`: Add `renderWidth`/`renderHeight` to `RenderFrameRequest` (`POST /render`) and `view_render` (keeping 32 core / 92 total MCP tools).

#### 1B. Audio Bus Hierarchy & Spatial Distance Attenuation Curves

1. **Contract & Settings (`zulvox-contract`, `zulvox-critic`):**
   - Add `AudioBus` (`master`, `music`, `sfx` [default], `ambient`, `ui`) and `AudioAttenuation` (`linear` [default], `inverse`, `exponential`).
   - Extend `AudioComponent` with optional `bus`, `attenuation`, `refDistance`, and `rolloff`.
   - Extend `SettingsDocument` with optional clamped `audioMusic`, `audioSfx`, `audioAmbient`, `audioUi` (`0.0..=1.0`).
   - Add static rule **#67** `audio-config-invalid` (`since: "2.1.0"`): enforces finite `volume >= 0`, `range > 0`, `refDistance > 0`, and `rolloff >= 0`.
2. **Spatial Mixer & Backends (`zulvox-audio`, `zulvox-sim`, `zulvox-render`, `zulvox-editor`):**
   - Add `AudioPlayOptions` and `AudioEngine::play_with_options`, `set_bus_volume`, `set_bus_muted`, `bus_volume`, `is_bus_muted` (propagated through `AudioBackend` for both `NullAudioBackend` and `CpalAudioBackend`), plus `busVolumes` and `busMuted` on `AudioStatus`.
   - Enforce **non-double-scaling** for `AudioBus::Master` (`bus_gain = 1.0` when `voice.bus == Master`, otherwise `master_effective * bus_effective * voice.volume`).
   - Implement `compute_spatial_attenuation(dist, ref_dist, max_dist, rolloff, model)`:
     - Clamp `dist <= ref_d` → `1.0`, `dist >= max_d` → `0.0`.
     - With `u = ((dist - ref_d) / (max_d - ref_d)).clamp(0.0, 1.0)` and smooth end-taper `taper = 1.0 - u * u`:
       - `Linear`: `1.0 - u`
       - `Inverse`: `(ref_d / (ref_d + rolloff * (dist - ref_d))) * taper`
       - `Exponential`: `(dist / ref_d).powf(-rolloff) * taper`
   - Forward `bus`/`attenuation`/`refDistance`/`rolloff` through `World::AudioCue` (unhashed), `"audio-play"` script events, `window.rs` autoplay & fallback SFX (`ui-click` → `Ui`, gameplay events → `Sfx`), startup `SettingsDocument` bus loading, and `zulvox-editor` `Component::Audio` inspector dropdowns.

#### Milestone 1 Exit Gates
- `cargo fmt --all -- --check`, `cargo clippy --offline --workspace --all-targets -- -D warnings`, `cargo test --offline --workspace` pass (`0` failures), `cargo check --offline -p zulvox-player --no-default-features` compiles cleanly.
- Release binaries (`zulvox`, `zulvox-mcp`, `zulvox-editor`, `zulvox-player`) build cleanly, report `2.1.0`, and `zulvox-mcp` + global `zulvox` skill sync cleanly.
- Golden `StateDigest` parity preserved across `benchmarks/` (zero presentation/audio bleed into `World::digest()`).
- Both new showcase games (`games/aether-observatory-3d` and `games/verdant-spire-2d`) pass `validate`, `build --require-tsc`, `ui compile --check`, `ui-check`, `playtest`, `selftest`, offscreen visual inspection, DX12 window smoke, and independent judge rubric.

---

### Milestone 2 (`v2.2.0`) — 2D Lighting, Normal Maps & `Parallax2D` + Physics Joints & Collision Layers *(Complete — see [M21](milestones/M21-v2.2-2d-lighting-parallax-and-physics-joints.md))*

**Target Version:** `2.2.0`  
**Priority:** Importance `High` · Feasibility `High`  
**Gaps Addressed:** `GAP-R3`, `GAP-G1`  
**Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-physics`, `zulvox-sim`, `zulvox-script`, `zulvox-render`, `zulvox-editor`

#### Scope & Design
1. **2D Dynamic Lighting, Normal Maps & `Parallax2D` (`GAP-R3`):**
   - Extend `SpriteComponent` with optional `normalMap?: string` and `lit?: bool`, and `TilemapComponent` with optional `normalTileset?: string` and `occluders?: bool`.
   - Add `Light2dComponent` (`point` / `spot` / `directional`, color, intensity, radius, cone angle, `castShadows`) and `Parallax2dComponent` (`scrollScale: [f32; 2]`, `repeatSize?: [f32; 2]`, `autoscroll?: [f32; 2]`).
   - Add a 2D lighting & shadow-mask render pass in `zulvox-render` before `UiPass`, keeping unlit 2D sprites crisp and preserving full compatibility with `renderWidth` × `renderHeight` resampling.
2. **Physics Joints/Constraints & Collision Layers/Masks (`GAP-G1`):**
   - Extend `ColliderComponent` with optional `collisionLayer: u32` (default `1`) and `collisionMask: u32` (default `u32::MAX`) mapped directly to Rapier `InteractionGroups`, and pass optional layer filter masks into `zulvox-physics` raycasts, overlaps, and character controllers.
   - Add `JointComponent` (`fixed`, `hinge`/`revolute`, `slider`/`prismatic`, `spring`/`distance`) referencing `targetEntity`, local anchors/axes, optional limits, and motor target velocity/force—built deterministically in sorted entity-ID order inside `rapier3d` / `rapier2d` `ImpulseJointSet` and serialized in `PhysicsSnapshot`.
   - Expose joint motor/enable setters and layer-filtered raycasts in `@zulvox/api`.

#### Milestone 2 Exit Gates
- `WorldSnapshot`/`restore` and `StateDigest` remain 100% deterministic across multi-body joint chains and layer-filtered raycasts in both 3D and 2D.
- `zulvox-critic` validates invalid joint targets, cyclic self-joints, and invalid collision masks.
- Showcased in `games/verdant-spire-2d` (torchlit 2D normal-mapped ruins + `Parallax2D` canopy layers + physics rope/bridge joint) and `games/aether-observatory-3d` (hinged brass bridge gate + layer-filtered sensor raycasts).

---

### Milestone 3 (`v2.3.0`) — Animation State Machine, Blend Trees & 2-Bone IK + GPU-Driven Culling & Decals *(Complete — see [M22](milestones/M22-v2.3-anim-graph-ik-gpu-cull-decals-probes.md))*

**Target Version:** `2.3.0`  
**Priority:** Importance `High` (Anim) / `Medium` (GPU Culling/Decals) · Feasibility `Medium`  
**Gaps Addressed:** `GAP-G2`, `GAP-R4`, `GAP-R5`  
**Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-anim`, `zulvox-sim`, `zulvox-script`, `zulvox-render`, `zulvox-editor`

#### Scope & Design
1. **Animation State Machine, Blend Trees & 2-Bone IK (`GAP-G2`):**
   - Add `AnimGraphDocument` (`*.anim.json`) defining named states (single clip or 1D/2D `BlendTree` driven by typed float/bool parameters), guarded transitions (`crossfadeS`, `exitTime`), and frame-accurate `AnimEvent` markers emitted deterministically onto the simulation `EventBus`.
   - Extend `AnimatorComponent` with optional `graph?: string` and `ikChains` (2-bone analytic IK solver in `zulvox-anim` for foot grounding / hand reach targets), plus `ctx.anim.setParam(...)` / `setIkTarget(...)` in `@zulvox/api`.
2. **GPU-Driven Indirect Culling & Hardware Instancing (`GAP-R4`):**
   - Add compute frustum + Hi-Z occlusion culling pass over `VirtualMesh` clusters emitting `wgpu::util::DrawIndexedIndirectArgs` buffers, and batch identical static `(mesh, material)` draws into instanced storage buffers (`instance_index` indexing `DrawUniform`).
3. **Projected Decals & Localized Reflection Probes (`GAP-R5`):**
   - Add `DecalComponent` (oriented projection box sampling G-buffer depth/normal in HD deferred or forward depth-prepass) and `ReflectionProbeComponent` (box/sphere influence volume blending baked/procedural cubemaps).

#### Milestone 3 Exit Gates
- Animation state transitions, blend weights, and `AnimEvent` emissions are tick-deterministic (verified via `zulvox replay verify`) while final bone skinning stays compatible with unlocked-FPS interpolation.
- GPU indirect culling produces identical visual output to CPU culling with measurable draw-call reduction on a 1,000+ mesh benchmark (`zulvox profile`).
- Showcased in `games/aether-observatory-3d` (locomotion blend tree + foot IK on stone steps + brass floor decals + GPU-instanced observatory pillars).

---

### Milestone 4 (`v2.4.0`) — Rich Runtime UI Widgets, Focus Navigation & Transitions + Complete Studio Editor *(Complete — see [M23](milestones/M23-v2.4-rich-ui-studio-editor-moving-platforms-sequencer.md))*

**Target Version:** `2.4.0`  
**Priority:** Importance `High` (UI) / `Medium` (Editor/Sequencer) · Feasibility `Medium`–`High`  
**Gaps Addressed:** `GAP-U1`, `GAP-U2`, `GAP-E1`, `GAP-E2`, `GAP-E3`, `GAP-G3`  
**Primary Crates:** `zulvox-contract`, `zulvox-ui`, `zulvox-critic`, `zulvox-sim`, `zulvox-script`, `zulvox-render`, `zulvox-editor`

#### Scope & Design
1. **Rich Runtime UI Widgets, Focus Graph & Transitions (`GAP-U1`, `GAP-U2`):**
   - Extend `UiNodeKind` with `slider`, `toggle`, `scroll-view`, `dropdown`, and `text-input`, wired to `@zulvox/ui` TSX components, `taffy` scrolling/sizing, `UiPass` SDF rendering, and `ui_critic` layout auditing.
   - Add generalized `focusable` / `focusNeighbors` navigation across keyboard (`Tab`, arrows, `Enter`/`Esc`) and gamepad (`D-pad`, left stick, `South`/`East`) for any `UiDocument`—unifying the `[F10]` modal and custom game menus under one focus engine.
   - Support CSS `transition` properties (`opacity`, `background`, `transform`/offsets) in `zulvox-ui` + `UiPass` using render-time delta interpolation.
2. **Studio Editor Upgrades (`GAP-E1`, `GAP-E2`, `GAP-E3`):**
   - **Multi-Scene Tabs & Prefab Stage:** Open multiple scenes and `*.prefab.json` documents simultaneously in `zulvox-editor` with isolated viewport preview.
   - **Terrain & TileMap Painters:** Interactive raycast brush tools in the viewport that commit atomic `TerrainOp` / `TilemapLayer` edits through the Workspace Service (and remain fully revertible).
   - **Undo/Redo & Asset Thumbnails:** `Ctrl+Z` / `Ctrl+Y` keyboard shortcuts tied to workspace revision undo/redo, offscreen-rendered thumbnail icons in `Assets & Prefabs`, and project-wide reference updates when renaming assets.
3. **Moving-Platform Carry & Sequencer Tracks (`GAP-G3`):**
   - Automatic deterministic platform displacement carry on `character3d`/`character2d` when grounded on a moving kinematic collider, plus `SequenceDocument` (`*.seq.json`) keyframe tracks for deterministic cutscenes and camera rails.

#### Milestone 4 Exit Gates
- `audit_ui_layout` validates all 5 new widget types across `1280×720`, `1920×1080`, and `800×600`; gamepad-only menu navigation smoke test passes end-to-end.
- Editor terrain brush & tilemap painter mutations round-trip cleanly through `.zulvox/service.json` revisions and 1-click Revert.
- Showcased in both `games/aether-observatory-3d` and `games/verdant-spire-2d` (in-game pause/audio/display menus using native `Slider`, `Toggle`, and `Dropdown` widgets + moving platforms).

---

### Milestone 5 (`v2.5.0`) — Audio DSP & Adaptive Music + KTX2/BC7 Compression, Asset Streaming & WebGPU Gameplay Parity *(Complete — see [M24](milestones/M24-v2.5-audio-dsp-ktx2-streaming-webgpu-parity.md))*

**Target Version:** `2.5.0`  
**Priority:** Importance `High` (Web Parity) / `Medium` (DSP/Compression/Streaming) · Feasibility `Medium`  
**Gaps Addressed:** `GAP-A3`, `GAP-P1`, `GAP-P2`, `GAP-P3`, `GAP-U3`  
**Primary Crates:** `zulvox-contract`, `zulvox-audio`, `zulvox-ui`, `zulvox-render`, `zulvox-export`, `zulvox-workspace`, `zulvox-runtime`

#### Scope & Design
1. **Audio DSP Effects, Reverb Zones & Adaptive Music (`GAP-A3`):**
   - Add per-bus DSP chain in `zulvox-audio` (`BiquadLowPass`, `BiquadHighPass`, Schroeder/FDN stereo `Reverb`, sidechain bus ducking e.g. `ui`/`dialogue` ducking `music`), plus `AudioZoneComponent` (`reverbPreset`, `lowPassHz`, blend radius) evaluated from listener position outside `StateDigest`.
   - Add `AdaptiveMusicComponent` / stem sync groups (`intro`, `explore`, `combat`) with beat/bar-quantized crossfades and chunked OGG/WAV disk streaming for long tracks.
2. **KTX2/BC7/ASTC Compression & Async Streaming (`GAP-P1`, `GAP-P3`):**
   - Support `.ktx2` texture containers with GPU block-compressed formats (`Bc7RgbaUnormSrgb` / `Bc7RgbaUnorm` on desktop, `Astc` on mobile/Web) and pre-generated mipchains in `zulvox assets import`, `zulvox-render`, and `zulvox export`.
   - Add non-blocking background texture/mesh upload queues in `zulvox-render` with deterministic fallback placeholders until ready.
3. **WebGPU Export QuickJS & `SceneDocument.ui` Parity (`GAP-P2`) + UI Polish (`GAP-U3`):**
   - Compile `zulvox-sim` + `zulvox-physics` + `zulvox-ui` layout + QuickJS (or WASM-compiled JS runtime bridge) into `zulvox_core.wasm` so `zulvox export --target web` runs full gameplay scripts, triggers, goals, and `SceneDocument.ui` HUDs identically to `zulvox-player` on desktop.
   - Add 9-slice `Image` borders and dynamic Unicode/CJK `ab_glyph` atlas paging in `UiPass`.

#### Milestone 5 Exit Gates
- `zulvox export --target web` executes `selftest/solve.json` in headless browser / Node WebGPU verification with **bit-identical goal completion** and live `SceneDocument.ui` HUD rendering.
- KTX2/BC7 assets load on DX12/Metal/Vulkan/WebGPU with verified VRAM footprint reduction and zero `critic_check` regressions.
- Both `games/aether-observatory-3d` and `games/verdant-spire-2d` showcase DSP reverb zones, adaptive music crossfading, and full WebGPU playable exports.

---

## 5. Showcase Games as Living Milestone Testbeds

To ensure every milestone ships real, playable proof—not isolated unit tests—the legacy `games/citadel-of-sparks-3d` and `games/neon-courier-2d` demos are retired and replaced in `v2.1.0` by two permanent, extensible showcase projects:

1. **`games/aether-observatory-3d` ("Aether Observatory 3D")** — Sunlit floating skyward stone-and-brass observatory island (`render.profile: "hd"`, CSM shadows, procedural sky IBL, Bloom/SSAO/SSR, custom `naga` WGSL crystal & marble shaders, rigged hero + patrolling `navAgent` Sentinel, VFX beacon, QuickJS `observatory.ts`, `@zulvox/ui` TSX/CSS HUD, `en`/`es` strings):
   - **`v2.1.0` (M1):** Live HUD buttons switching `Windowed` / `Borderless` / `720p` / `1080p` render resolution (`{graphics.windowMode}`, `{graphics.renderResolution}`) and audio separated across `ambient`, `sfx`, and `ui` buses with `inverse` and `linear` spatial attenuation.
   - **`v2.2.0`–`v2.5.0`:** Incrementally gains hinged brass drawbridges & layer-filtered sensors (M2), locomotion blend trees + foot IK + GPU-instanced colonnade + decals (M3), native UI `Slider`/`Toggle` settings drawer + moving sky-lift (M4), and interior sanctum `ReverbZone` + adaptive music + WebGPU playable export (M5).

2. **`games/verdant-spire-2d` ("Verdant Spire 2D")** — Side-scrolling botanical ancient ruin platformer (`character2d`, pixel-art tilemap + sprites, patrolling 2D `navAgent` beetle, lantern prefab, QuickJS `spire.ts`, `@zulvox/ui` TSX/CSS HUD, `en`/`es` strings):
   - **`v2.1.0` (M1):** Live HUD controls for `Windowed` / `Borderless` / `720p` / `900p` render resolution (exercising the SDR bilinear `BlitPass` without unwanted HDR/ACES color shifts) and `ambient` / `sfx` / `ui` audio buses with `linear` distance attenuation.
   - **`v2.2.0`–`v2.5.0`:** Incrementally gains 2D torch dynamic lighting + normal-mapped tiles + `Parallax2D` canopy + physics vine joints (M2), sprite/bone animation state machine (M3), `Slider`/`Dropdown` pause menu + moving stone platforms (M4), and cavern low-pass/reverb zones + adaptive music + WebGPU Canvas2D/WebGL2 playable export (M5).

---

## 6. Wave 2 Modern Engine Parity Roadmap (`v2.6.0` → `v3.0.0`, Milestones 6–8)

Wave 1 (`v2.1.0`–`v2.5.0`, Milestones 1–5) closed all 20 core gaps across display modes, decoupled render resolution, 2D dynamic lighting, physics joints & collision layers, animation state machines & 2-bone IK, GPU indirect culling, decals, reflection probes, rich UI widgets, Studio Editor tools, audio DSP & adaptive music, KTX2/BC7 & async streaming, 9-slice/Unicode UI, and WebGPU gameplay parity.

Wave 2 pushes Zulvox from **feature-complete core parity** to **production authoring craft, smart AI/world building, and narrative/cinematic polish (`v3.0.0`)**. Every Wave 2 feature is **100% pure-Rust and offline-buildable** with zero new external toolchains, preserving `schemaVersion: 1` additive compatibility, strict `StateDigest` isolation for presentation-only systems, and clean `zulvox-player --no-default-features` headless compilation.

### 6.1 Wave 2 Prioritized Gap Matrix

| Gap ID | Pillar | Capability / Feature | UE 5.5 / Godot 4.3–4.4 / Unity 6 Reference | Importance | Feasibility | Assigned Milestone |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GAP-M1`** | Asset Pipeline & Rendering | Reusable PBR Material Assets (`*.mat.json`, `"kind": "material"`, `MeshComponent.material`, per-entity overrides, Material Browser/Inspector, `ctx.entity.setMaterial`) | UE5 Material Instances / Godot `StandardMaterial3D` (`.tres`) / Unity `.mat` | **High** | **High** | **Milestone 6 (`v2.6.0`)** |
| **`GAP-P4`** | Asset Pipeline | Pure-Rust native `.fbx` importer (binary FBX v7100–v7700 via vendored `flate2` + ASCII FBX → watertight `.glb`) removing external Blender/Assimp requirement | Godot 4.3 built-in `ufbx` importer | **Medium** | **High** | **Milestone 6 (`v2.6.0`)** |
| **`GAP-V1`** | Rendering & VFX | Deterministic Ribbon/Trail VFX (`trail` component, 3D & 2D quad strips) + Localized Volumetric Fog Volumes (`fogVolume` box/sphere atmospheric mist) | UE5 Niagara Ribbons & Local Fog Volumes / Godot `FogVolume` / Unity `TrailRenderer` | **High** | **High** | **Milestone 6 (`v2.6.0`)** |
| **`GAP-AI1`** | Gameplay & AI | Declarative Deterministic Behavior Trees (`*.bt.json`, `behavior` component, snapshotted blackboard, `Selector`/`Sequence`/`Parallel`/`Inverter`/`Cooldown` + action leaves, `ctx.ai.*`) | UE5 Behavior Tree + Blackboard / Unity Behavior / Godot BT addons | **High** | **High** | **Milestone 7 (`v2.7.0`)** |
| **`GAP-AI2`** | Gameplay & AI | Dynamic `NavObstacle` carving, Off-Mesh `navLink` (jump/drop/portal connections) & weighted navigation surface cost zones | UE5 Nav Links & Area Classes / Unity `NavMeshLink` & `NavMeshObstacle` / Godot `NavigationLink3D` | **High** | **Medium** | **Milestone 7 (`v2.7.0`)** |
| **`GAP-W1`** | World Authoring | Catmull-Rom / Cubic Bezier `spline` paths (rails, patrols, `sequencer` path-follow) + ChaCha8-seeded instanced `foliage` scattering | UE5 Spline & Foliage Mode / Godot `Path3D` & `MultiMeshInstance3D` / Unity Splines | **Medium** | **High** | **Milestone 7 (`v2.7.0`)** |
| **`GAP-N1`** | Narrative & UI | Declarative localized Dialogue & Quest/Flag Graphs (`*.dialogue.json`, `@stringKey`, choice guards, `EventBus` effects, `ctx.dialogue.*`, `{dialogue.*}` bindings) | UE5 Data Assets / Ink / Yarn Spinner integrations | **High** | **High** | **Milestone 8 (`v3.0.0`)** |
| **`GAP-C1`** | Cameras & Feel | Priority-ranked `virtualCamera` rig (follow/orbit/rail/dolly), smooth cubic cross-camera blending, deadzone/look-ahead & trauma-based `cameraShake` (`ctx.camera.*`) | Unity Cinemachine / Godot `PhantomCamera` / UE5 Camera Rig | **High** | **High** | **Milestone 8 (`v3.0.0`)** |
| **`GAP-G4`** | Animation & Gameplay | Skeletal `boneSocket` attachments (`hand_r`, `head`, `back` glTF joint transforms for weapons/lanterns/trails) + deterministic impulse hit-reactions | UE5 Skeletal Sockets / Godot `BoneAttachment3D` / Unity Bone Transforms | **Medium** | **Medium** | **Milestone 8 (`v3.0.0`)** |
| **`GAP-P5`** | Web Export & Tooling | WebGPU export upgrades: browser KTX2/BC7/RGBA8 decoding in `zulvox-gpu.js`, Web parity for `material`/`trail`/`spline`/`dialogue`, and in-browser `[F10]` Graphics/Audio/Debug drawer | Godot WebGPU/WASM / Unity WebGPU Player | **Medium** | **Medium** | **Milestone 8 (`v3.0.0`)** |

---

### Milestone 6 (`v2.6.0`) — Reusable PBR Materials, Native Pure-Rust FBX Importer, Ribbon Trails & Fog Volumes *(Complete — see [M25](milestones/M25-v2.6-materials-fbx-trails-fog-volumes.md))*

**Target Version:** `2.6.0`  
**Priority:** Importance `High` · Feasibility `High`  
**Gaps Addressed:** `GAP-M1`, `GAP-P4`, `GAP-V1`  
**Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-workspace`, `zulvox-vfx`, `zulvox-sim`, `zulvox-script`, `zulvox-render`, `zulvox-editor`, `zulvox-runtime`, `zulvox-mcp`

#### Scope & Design
1. **Reusable PBR Material Assets (`GAP-M1`):**
   - Introduce `MaterialDocument` (`*.mat.json`, `"kind": "material"`) defining reusable PBR properties (`baseColor`, `metallic`, `roughness`, `emissive`, `emissiveStrength`, `albedoMap`, `normalMap`, `metallicRoughnessMap`, `emissiveMap`, `occlusionMap`, `alphaMode`, `doubleSided`, optional `shader` + `shaderParams`).
   - Add optional `MeshComponent.material` referencing a material asset key with clean per-entity override precedence (inline entity fields override the `.mat.json` template), static rule `#82 material-invalid`, `prefab.rs` dependency collection, `@zulvox/api` `ctx.entity.setMaterial(key)`, and Material Browser + live Inspector editor in `zulvox-editor`.
2. **Pure-Rust Native `.fbx` Importer (`GAP-P4`):**
   - Add a pure-Rust FBX parser in `zulvox-workspace` supporting **binary FBX v7100–v7700** (zlib-compressed arrays decoded via already-vendored `flate2`) and **ASCII FBX**, converting geometry, triangulated polygons, normals, UVs, and PBR material colors directly into watertight `.glb` assets with zero external Blender/Assimp dependency.
   - Preserve existing Blender/Assimp/FBX2glTF fallback for `.blend` files and advanced rigged FBX assets when available.
3. **Deterministic Ribbon/Trail VFX & Localized Volumetric Fog Volumes (`GAP-V1`):**
   - Add `TrailComponent` (`trail`) sampled deterministically inside `zulvox-vfx` (3D & 2D tick-ring history, width taper curve, start→end color gradient, min vertex distance, `emitting` toggle, `WorldSnapshot`/`StateDigest` deterministic).
   - Add `FogVolumeComponent` (`fogVolume`, `box`/`sphere` volume with `density`, `color`, `emission`, `falloff`, `heightFade`, `priority`) evaluated in `zulvox-render` strictly outside `StateDigest` for sunlit shafts, sanctum haze, and cavern mist.

#### Milestone 6 Exit Gates
- `*.mat.json` round-trips through `zulvox-contract`, `zulvox-critic`, `zulvox-workspace` (`rename_asset` safe), `zulvox-render`, and `zulvox-editor` with zero regressions to inline `MeshComponent` materials.
- Pure-Rust `.fbx` importer converts generated binary + ASCII `.fbx` fixtures into valid `.glb` meshes verified by `gltf` parsing and offscreen rendering with zero external CLI tools required.
- `trail` history matches bit-exact across `WorldSnapshot`/`restore` and replay; `fogVolume` renders smoothly with zero `wgpu` validation errors and zero `StateDigest` bleed.
- Showcased in `games/aether-observatory-3d` (shared `*.mat.json` brass/marble materials, Sanctum `fogVolume` haze, comet ribbon `trail` on the Aether Prism / hero jump) and `games/verdant-spire-2d` (cavern mist `fogVolume`, glowing explorer ribbon `trail`, shared ruin material presets).

---

### Milestone 7 (`v2.7.0`) — Deterministic Behavior Trees, Dynamic NavLinks/Obstacles, Splines & Foliage Scattering *(Complete — see [M26](milestones/M26-v2.7-behavior-trees-navlinks-splines-foliage.md))*

**Target Version:** `2.7.0`  
**Priority:** Importance `High` (AI) / `Medium` (World Authoring) · Feasibility `High`–`Medium`  
**Gaps Addressed:** `GAP-AI1`, `GAP-AI2`, `GAP-W1`  
**Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-nav`, `zulvox-sim`, `zulvox-script`, `zulvox-render`, `zulvox-editor`, `zulvox-mcp`

#### Scope & Design
1. **Declarative Deterministic Behavior Trees (`GAP-AI1`):**
   - Add `BehaviorTreeDocument` (`*.bt.json`, `"kind": "behavior"`) and `BehaviorComponent` (`behavior`) with a typed, snapshotted blackboard (`bool`, `float`, `string`, `vec3`) included inside `WorldSnapshot` and `StateDigest`.
   - Core deterministic node library: `Selector`, `Sequence`, `Parallel`, `Inverter`, `Repeat`, `Cooldown`, `CheckBlackboard`, `SetBlackboard`, `MoveTo`, `Wait`, `EmitEvent`, and script leaf hooks. Expose `@zulvox/api` `ctx.ai.*` and live running-node debug state in `zulvox-editor`.
2. **Dynamic NavObstacles, Off-Mesh `navLink` & Surface Costs (`GAP-AI2`):**
   - Extend `zulvox-nav` with runtime-toggleable `NavObstacle` carving (doors, fallen gates, moving crates), directional/bidirectional off-mesh `navLink` components (`jump`, `drop`, `portal`, traversal cost), and weighted surface cost zones so A* routes intelligently around hazards and uses vertical shortcuts.
3. **Splines & Seeded Instanced Foliage Scattering (`GAP-W1`):**
   - Add `SplineComponent` (`spline`: Catmull-Rom / cubic Bezier control points, closed loop flag, arc-length parameterization) reusable for patrol routes, camera rails, and `sequencer` path-following tracks.
   - Add `FoliageScatterComponent` (`foliage`: deterministic ChaCha8 scatter over terrain heightfields, meshes, or along splines with density, min spacing, slope/height range, random yaw/scale) feeding directly into Milestone 3's GPU instancing & indirect culling pipeline (strictly outside `StateDigest`).

#### Milestone 7 Exit Gates
- Behavior tree ticks, blackboard mutations, and dynamic `navLink`/obstacle reroutes are 100% replay-deterministic across `WorldSnapshot`/`restore`.
- GPU-instanced `foliage` scatters 1,000+ decorative instances with zero `StateDigest` impact and measurable draw-call batching.
- Showcased in `games/aether-observatory-3d` (BT-driven Sentinel Guardian using patrol/investigate/salute behaviors, `navLink` step hop, spline-guided Sky-Lift rail, scattered brass/grass courtyard foliage) and `games/verdant-spire-2d` (BT beetle AI, cavern moss/fern scatter along ledges).

---

### Milestone 8 (`v3.0.0`) — Dialogue & Quest Graphs, Virtual Cameras & Shake, Bone Sockets, and WebGPU Polish *(Complete — see [M27](milestones/M27-v3.0-dialogue-vcam-sockets-webgpu-v3.md))*

**Target Version:** `3.0.0`  
**Priority:** Importance `High` (Narrative/Cameras) / `Medium` (Sockets/Web Polish) · Feasibility `High`–`Medium`  
**Gaps Addressed:** `GAP-N1`, `GAP-C1`, `GAP-G4`, `GAP-P5`  
**Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-anim`, `zulvox-sim`, `zulvox-script`, `zulvox-ui`, `zulvox-render`, `zulvox-export`, `zulvox-editor`, `zulvox-mcp`

#### Scope & Design
1. **Declarative Localized Dialogue & Quest/Flag Graphs (`GAP-N1`):**
   - Add `DialogueDocument` (`*.dialogue.json`, `"kind": "dialogue"`) with speaker IDs, `@stringKey` localized lines, guarded player choices (`flag`/`counter` expressions), quest flag updates, and `EventBus` side effects.
   - Expose `@zulvox/api` `ctx.dialogue.*` and `{dialogue.speaker}` / `{dialogue.line}` / `{dialogue.active}` UI bindings, plus static reachability/dead-end/missing-string rules in `zulvox-critic`.
2. **Virtual Camera Rig & Trauma Camera Shake (`GAP-C1`):**
   - Add `VirtualCameraComponent` (`virtualCamera`: priority, follow/orbit/rail/dolly mode, deadzone, look-ahead, blend curve & duration) and trauma-based `cameraShake` triggered via `ctx.camera.{setPriority, activate, shake}` (strictly outside `StateDigest`).
3. **Skeletal `boneSocket` Attachments & Hit-Reactions (`GAP-G4`):**
   - Add `BoneSocketComponent` (`boneSocket`: attaches child entities—weapons, lanterns, trails—to live glTF joint transforms such as `hand_r`, `head`, or `back`) plus additive deterministic impulse hit-reactions in `zulvox-anim`.
4. **WebGPU Export Upgrades & `v3.0.0` Freeze (`GAP-P5`):**
   - Add browser-side KTX2/BC7/RGBA8 texture decoding in `zulvox-gpu.js`, extend `zulvox-sim-web.js` + `zulvox-ui-web.js` with parity for `material`, `trail`, `spline`, and `dialogue`, and ship a collapsible in-browser `[F10]` Graphics/Audio/Debug drawer matching native player controls.

#### Milestone 8 Exit Gates
- Dialogue graph static critic catches dead ends, unreachable nodes, and missing localization keys across `en`/`es`; runtime dialogue flags round-trip cleanly in `WorldSnapshot` and save slots.
- Virtual camera blends and trauma shake produce smooth unlocked-FPS framing without touching `StateDigest`.
- `boneSocket` props track animated hero limbs seamlessly across idle/walk/jump/IK states.
- Both `games/aether-observatory-3d` and `games/verdant-spire-2d` feature interactive NPC/shrine dialogue, blended virtual camera transitions + goal shake, socketed lantern/staff props, and full `v3.0.0` WebGPU exports passing `export-verify` and `selftest-web.mjs`.

---

## 7. Wave 3 Modern Engine Parity Roadmap (`v3.1.0` → `v3.4.0`, Milestones 9–12)

Starting from the committed **`v3.0.0` baseline** (**23 Rust crates**, **37 components**, **92 static rules**, **11 frozen schemas**, **438 passing tests**, `zulvox_core.wasm` `api_version() == 3000`), Wave 3 targets the highest-leverage production gaps remaining across **multi-scene streaming, 2D sprite animation, input/game-feel, RPG/combat/physics gameplay frameworks, GPU compute VFX & terrain/post-FX craft, visual Studio Editor authoring, and online lobby polish**.

Every Wave 3 milestone preserves Zulvox's core invariants:
- **100% Pure-Rust & Offline-Buildable:** Zero new proprietary SDKs or mandatory external CLI tools.
- **Additive `schemaVersion: 1` Compatibility:** All new component, manifest, and scene fields use `#[serde(default)]` and `#[serde(skip_serializing_if = "Option::is_none")]`.
- **Strict `StateDigest` Isolation:** Presentation, haptics, VFX compute, terrain splatting, post-FX volumes, editor graphs/gizmos, and networking transport stay strictly outside `World::digest()`. New deterministic simulation state tags (`0xA7`–`0xAB`) are hashed *only* when present/non-empty so every existing golden benchmark hash remains bit-exact.
- **Clean Headless Compilation:** `zulvox-player --no-default-features` remains free of GPU, windowing, audio device, and `tokio` dependencies.
- **Multi-Scene Showcase Expansion:** Both flagship showcases (`games/aether-observatory-3d` and `games/verdant-spire-2d`) expand into multi-scene experiences (adding a **Title Screen** scene and a **second connected biome/chamber** scene) while keeping their primary-scene `solve.json` baselines intact (`236` ticks 3D / `191` ticks 2D).

### 7.1 Wave 3 Prioritized Gap Matrix

| Gap ID | Pillar | Capability / Feature | UE 5.5 / Godot 4.3–4.4 / Unity 6 Reference | Importance | Feasibility | Assigned Milestone |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GAP-W2`** | World & Scenes | Multi-scene worlds: runtime scene transitions (`ctx.world.loadScene`), `persistent: true` entity/state carryover, transition fades & multi-scene WebGPU bundles | UE5 `OpenLevel` / Godot `change_scene_to_file` / Unity `SceneManager.LoadScene` | **High** | **High** | **Milestone 9 (`v3.1.0`)** |
| **`GAP-W3`** | World & Scenes | Additive sub-scene / chunk streaming: `streamVolume` proximity volumes, `ctx.world.loadSubScene`/`unloadSubScene` with deterministic ID prefixing at tick boundaries | UE5 Level Streaming & World Partition / Godot Additive Subscenes / Unity `LoadSceneMode.Additive` | **High** | **High** | **Milestone 9 (`v3.1.0`)** |
| **`GAP-2D1`** | 2D Animation | 2D sprite sheet animation & flipbooks: `*.spritesheet.json` (`SpriteSheetDocument`, `"kind": "spritesheet"`), `spriteAnimator` with grid/atlas clips, FPS, auto-locomotion/`flipX`, frame events & `ctx.spriteAnim.*` | Godot `AnimatedSprite2D` + `SpriteFrames` / Unity `Animator` 2D Sprite Clips / Paper2D Flipbooks | **High** | **High** | **Milestone 9 (`v3.1.0`)** |
| **`GAP-I1`** | Input & Feel | Enhanced input, runtime key/button rebinding persisted to `settings.json` (`ui-input-rebind:*`), hold/chord/double-tap triggers, deterministic `coyoteTimeS`/`jumpBufferS` on `ControllerComponent` & non-digested `ctx.input.rumble` | UE5 Enhanced Input / Godot `InputMap` / Unity Input System | **High** | **High** | **Milestone 9 (`v3.1.0`)** |
| **`GAP-RPG1`** | Gameplay & Combat | Declarative stats/attributes (`stats`), timed status effects (buffs/DoT/regen), `hitbox`/`hurtbox` volumes with i-frames, team/layer filtering & knockback auto-triggering `hitReaction` + `cameraShake` (`ctx.combat.*`) | UE5 Gameplay Ability System (core) / Unity Action/RPG kits / Godot Hurtbox patterns | **High** | **High** | **Milestone 10 (`v3.2.0`)** |
| **`GAP-RPG2`** | Gameplay & Economy | Inventory, item database (`*.items.json`, `ItemDatabaseDocument`, `"kind": "items"`), `inventory` component, stacking, equip slots auto-binding into `boneSocket`s, ChaCha8 loot tables, dialogue `has-item`/`give-item`/`take-item`, `ctx.inventory.*` & `{stats.*}`/`{inventory.*}` UI bindings | UE5 DataTables & Inventory / Unity ScriptableObject Items / Godot Resource Inventories | **High** | **High** | **Milestone 10 (`v3.2.0`)** |
| **`GAP-PH1`** | Physics | Physics force/buoyancy volumes (`forceVolume`: buoyancy, wind, gravity, jump pads), deterministic raycast suspension vehicles (`vehicle` in Rapier 3D/2D) & fracture-swap destructibles (`destructible`) | UE5 Physics Volumes, Chaos Vehicles & Destruction / Godot `Area3D` Gravity & `VehicleBody3D` / Unity Buoyancy & `WheelCollider` | **High** | **Medium** | **Milestone 10 (`v3.2.0`)** |
| **`GAP-V2`** | Rendering & VFX | GPU compute particles (`gpuParticles`): 10k–65k emit/integrate particles with curl-noise turbulence, weather presets, flipbook frames, soft depth fade & depth collision (outside `StateDigest`, WebGPU compute/fallback parity) | UE5 Niagara GPU Sim / Godot `GPUParticles3D` / Unity VFX Graph | **High** | **Medium** | **Milestone 11 (`v3.3.0`)** |
| **`GAP-R6`** | Terrain & Materials | Multi-layer PBR terrain texture splatting (4-layer albedo/normal/roughness on `TerrainComponent`) blended by height, slope & painted splat weights + triplanar steep-cliff projection + editor splat brushes | UE5 Landscape Layer Blend / Unity Terrain Layers / Godot Terrain3D | **High** | **Medium** | **Milestone 11 (`v3.3.0`)** |
| **`GAP-R7`** | Rendering & Post-FX | Localized `postFxVolume` (priority box/sphere blending exposure, bloom, vignette, color temp & `.cube` 3D LUT) + screen-space silhouette `outline` pass for interactables & editor selection (outside `StateDigest`) | UE5 `PostProcessVolume` & Custom Depth Outlines / Unity URP Volume / Godot `Environment` | **Medium** | **High** | **Milestone 11 (`v3.3.0`)** |
| **`GAP-E4`** | Editor & Tooling | Interactive visual node graph & timeline dock in `zulvox-editor`: pan/zoom `egui` canvas for `*.bt.json` (live running-node highlight), `*.dialogue.json` & `*.anim.json`, plus multi-track keyframe Timeline scrubber for `*.seq.json` committing atomic RFC 6902 revisions | UE5 BT/Anim/Sequencer Editors / Godot GraphEdit & AnimationPlayer / Unity GraphView & Timeline | **High** | **Medium** | **Milestone 12 (`v3.4.0`)** |
| **`GAP-E5`** | Editor & Debugging | Viewport debug wireframes (`Show` toggles for colliders, joints, nav grid/obstacles/links/paths, splines, force/audio/fog/postfx volumes, light frustums, bone socket axes) + live Entity Watch / EventBus / QuickJS REPL console tab | UE5 `Show` Flags & Visual Logger / Godot Visible Collision & Debug / Unity Gizmos & Console | **High** | **High** | **Milestone 12 (`v3.4.0`)** |
| **`GAP-N2`** | Multiplayer & Web | Multiplayer lobby UI actions (`ui-net-host`/`ui-net-join`/`ui-net-ready`), UDP LAN discovery, deterministic mid-match `WorldSnapshot` late-join & spectator slot, and WebSocket relay bridge for WebGPU exports | Unity Netcode Lobby & Relay / Godot `MultiplayerPeer` & WebRTC/WS / UE5 Session Browser | **Medium** | **Medium** | **Milestone 12 (`v3.4.0`)** |

---

### 7.2 Detailed Milestones 9–12 (`v3.1.0` → `v3.4.0`)

#### Milestone 9 (`v3.1.0`) — Multi-Scene Streaming, 2D Sprite Sheet Animation & Enhanced Input / Game Feel *(Complete — see [M28](milestones/M28-v3.1-multiscene-spritesheets-enhanced-input.md))*

- **Target Version:** `3.1.0`
- **Priority:** Importance `High` · Feasibility `High`
- **Gaps Addressed:** `GAP-W2`, `GAP-W3`, `GAP-2D1`, `GAP-I1`
- **Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-workspace`, `zulvox-sim`, `zulvox-script`, `zulvox-ui`, `zulvox-render`, `zulvox-export`, `zulvox-editor`, `zulvox-mcp`
- **Contract Additions:**
  - **Schemas (+1 → 12):** `SpriteSheetDocument` (`*.spritesheet.json`, `"kind": "spritesheet"`).
  - **Components (+2 → 39):** `streamVolume` (`StreamVolumeComponent`), `spriteAnimator` (`SpriteAnimatorComponent`).
  - **Additive Fields:** `EntityDoc.persistent: bool`, `ControllerComponent.{coyoteTimeS, jumpBufferS}`, `InputMapConfig` trigger specs (hold/chord/double-tap), `SettingsDocument.inputBindings`, built-in UI action `ui-input-rebind:<action>`.
  - **Static Rules (+4 → 96):** `#93 scene-ref-invalid`, `#94 stream-volume-invalid`, `#95 spritesheet-invalid`, `#96 input-binding-invalid`.
  - **WASM API:** `api_version() == 3100` (multi-scene bundle map + `spritesheets` map + runtime scene transitions in `zulvox-sim-web.js`).
- **Scope & Design:**
  1. **Multi-Scene Transitions (`GAP-W2`):** Queue deterministic scene transitions executed cleanly at tick boundaries via `ctx.world.loadScene(scenePath, opts)` (with optional spawn entity ID and fade duration handled presentation-side). Entities tagged `persistent: true` plus dialogue flags/counters carry across scenes while non-persistent physics/render caches reset cleanly. `zulvox export --target web` bundles all scenes referenced by `scene.meta` or `zulvox.project.json`.
  2. **Additive Sub-Scene / Chunk Streaming (`GAP-W3`):** `streamVolume` (`box`/`sphere`, `subScene`, `prefix`, `loadRadius`/`unloadRadius`) and `ctx.world.loadSubScene`/`unloadSubScene` merge or remove sub-scene entity graphs atomically at tick boundaries using deterministic ID prefixing (`<prefix>::<id>`) so cross-machine replays stay bit-exact.
  3. **2D Sprite Sheet Animation & Flipbooks (`GAP-2D1`):** Pure-JSON `*.spritesheet.json` atlases define grid dimensions or pixel rects, named clips (`fps`, `loop`, frames), and frame event markers emitted deterministically onto the `EventBus`. `spriteAnimator` selects clips automatically from velocity (`autoLocomotion` + `flipX`) or script calls (`ctx.spriteAnim.{play, stop, setSpeed, currentClip}`).
  4. **Enhanced Input, Rebinding, Game-Feel Timers & Haptics (`GAP-I1`):** Runtime keyboard/gamepad rebinding persists inside `settings.json` (`ui-input-rebind:*`), supports hold/chord/double-tap action triggers, adds deterministic `coyoteTimeS` and `jumpBufferS` timers directly on `ControllerComponent` (defaults `0.0` so existing benchmarks remain unchanged), and exposes non-digested `ctx.input.rumble(playerIdx, low, high, durationS)`.
- **Multi-Scene Showcase Evolution:**
  - **`games/aether-observatory-3d`:** Add `scenes/title.scene.json` (orbiting observatory hero shot + `Play` / `Controls` UI with live key rebinding) and a connected `scenes/astral_vault.scene.json` chamber streamed/entered through the unsealed Sanctum Gate (`persistent: true` quest flags + coyote/jump-buffer tuning). Primary `scenes/observatory.scene.json` `solve.json` stays exact at **236 ticks**.
  - **`games/verdant-spire-2d`:** Add `scenes/title.scene.json` (parallax canopy title screen + `Play` / `Controls` UI) and a connected `scenes/upper_canopy.scene.json` sub-scene streamed via `streamVolume`, plus animated `*.spritesheet.json` flipbook clips (`idle`/`run`/`jump`) for the explorer and scarab beetle. Primary `scenes/spire.scene.json` `solve.json` stays exact at **191 ticks**.
- **Exit Gates:**
  - Scene transitions and additive sub-scene load/unload round-trip deterministically across `WorldSnapshot`/`restore` and replay with zero leaked entity IDs or Rapier handles.
  - `spriteAnimator` frame events fire on exact deterministic ticks; `coyoteTimeS`/`jumpBufferS` pass targeted ledge-jump unit tests while preserving all golden digests.
  - Both showcases pass full native + WebGPU multi-scene verification (`validate`, `strings check`, `build --require-tsc`, `ui-check`, `solve` 236t/191t, `export-verify`, `selftest-web.mjs`, 5 DX12 smokes, visual screenshot inspection).

---

#### Milestone 10 (`v3.2.0`) — Combat, Stats, Inventory/Loot & Physics Volumes / Vehicles / Destructibles *(Complete — see [M29](milestones/M29-v3.2-combat-inventory-physics-volumes-vehicles.md))*

- **Target Version:** `3.2.0`
- **Priority:** Importance `High` · Feasibility `High`–`Medium`
- **Gaps Addressed:** `GAP-RPG1`, `GAP-RPG2`, `GAP-PH1`
- **Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-physics`, `zulvox-sim`, `zulvox-script`, `zulvox-ui`, `zulvox-render`, `zulvox-export`, `zulvox-editor`, `zulvox-mcp`
- **Contract Additions:**
  - **Schemas (+1 → 13):** `ItemDatabaseDocument` (`*.items.json`, `"kind": "items"`).
  - **Components (+7 → 46):** `stats` (`StatsComponent`), `hitbox` (`HitboxComponent`), `hurtbox` (`HurtboxComponent`), `inventory` (`InventoryComponent`), `forceVolume` (`ForceVolumeComponent`), `vehicle` (`VehicleComponent`), `destructible` (`DestructibleComponent`).
  - **Dialogue Extensions:** Guard conditions `has-item` and effects `give-item` / `take-item`.
  - **Static Rules (+5 → 101):** `#97 stats-invalid`, `#98 combat-box-invalid`, `#99 items-inventory-invalid`, `#100 force-volume-invalid`, `#101 vehicle-destructible-invalid`.
  - **WASM API:** `api_version() == 3200`.
- **Scope & Design:**
  1. **Stats, Status Effects & Hitbox/Hurtbox Combat (`GAP-RPG1`):** `stats` stores deterministic attributes (`hp`, `maxHp`, `stamina`, `mana`, custom named stats) plus timed status modifiers (additive/multiplicative buffs, DoT, regen ticking deterministically). `hitbox` and `hurtbox` reuse Rapier sensor groups with team/layer filtering, per-attack hit-ID deduping, invulnerability windows (`iFramesS`), and automatic knockback impulse triggering `hitReaction` (`0xA6`) + non-digested `cameraShake`. Exposed via `ctx.combat.*` and `{stats.<key>}` UI bindings.
  2. **Inventory, Item Database & Loot Tables (`GAP-RPG2`):** `*.items.json` defines stackable/unique items, equip slot metadata (`hand_r`, `hand_l`, `back`, `head`), stat modifiers, and ChaCha8-seeded loot tables. `inventory` tracks slots, stacks, and equipped items (auto-binding equipped meshes/sprites onto matching `boneSocket`s). Adds dialogue `has-item`/`give-item`/`take-item`, `ctx.inventory.*`, and `{inventory.*}` UI bindings.
  3. **Force/Buoyancy Volumes, Raycast Vehicles & Destructibles (`GAP-PH1`):** `forceVolume` applies deterministic buoyancy, directional wind, local gravity override, or jump-pad impulses inside Rapier 3D/2D `box`/`sphere` triggers. `vehicle` implements deterministic raycast spring-damper wheel suspension (throttle, steering, braking, wheel pose query for visual wheel meshes) in Rapier 3D/2D. `destructible` tracks structural health and atomically swaps intact entities for ChaCha8-scattered rigidbody shard prefabs on fracture thresholds.
- **Multi-Scene Showcase Evolution:**
  - **`games/aether-observatory-3d`:** In `scenes/astral_vault.scene.json`, add a courtyard wind/updraft `forceVolume`, destructible crystal urns dropping loot into `inventory` (equippable Aether Lantern/Relic bound to `hand_r` `boneSocket`), a drivable brass sky-skiff (`vehicle`), and a Sentinel sparring/hazard `hitbox`/`hurtbox` encounter with HUD health/inventory bindings.
  - **`games/verdant-spire-2d`:** In `scenes/upper_canopy.scene.json`, add canopy updraft/jump-pad `forceVolume`s, destructible moss crates with ChaCha8 loot drops, a collectible Sunseed charm item equipping via `inventory` + dialogue `has-item` blessing check, and beetle `hitbox`/`hurtbox` combat with i-frames and hit-reaction recoil.
- **Exit Gates:**
  - Combat hits, i-frames, timed buffs/DoT, loot drops, vehicle suspension ticks, and destructible fracture swaps match bit-for-bit across `WorldSnapshot`/`restore` and multi-seed replay.
  - `validate`, `critic`, `inventory`/`dialogue` cross-asset checks, golden digests, native DX12 smokes, and both showcases (native + WebGPU) pass cleanly.

---

#### Milestone 11 (`v3.3.0`) — GPU Compute Particles, PBR Terrain Splatting & Post-FX Volumes / Outlines *(Complete — see [M30](milestones/M30-v3.3-gpu-particles-terrain-splat-postfx-outlines.md))*

- **Target Version:** `3.3.0`
- **Priority:** Importance `High` (VFX/Terrain) / `Medium` (Post-FX/Outlines) · Feasibility `Medium`–`High`
- **Gaps Addressed:** `GAP-V2`, `GAP-R6`, `GAP-R7`
- **Primary Crates:** `zulvox-contract`, `zulvox-critic`, `zulvox-terrain`, `zulvox-render`, `zulvox-editor`, `zulvox-export`, `zulvox-mcp`
- **Contract Additions:**
  - **Components (+2 → 48):** `gpuParticles` (`GpuParticlesComponent`), `postFxVolume` (`PostFxVolumeComponent`).
  - **Additive Fields:** 4-layer splat textures/scales/blend rules & triplanar cliff settings on `TerrainComponent`; optional `outline` config (`color`, `widthPx`, `enabled`) on `MeshComponent`/`SpriteComponent`.
  - **Static Rules (+3 → 104):** `#102 gpu-particles-invalid`, `#103 terrain-splat-invalid`, `#104 postfx-volume-invalid`.
  - **WASM API:** `api_version() == 3300` (WebGPU compute/fallback particle path + `.cube` LUT/volume support).
- **Scope & Design:**
  1. **GPU Compute Particles & Soft/Flipbook VFX (`GAP-V2`):** New `gpu_particles.rs` compute emit/integrate/compact pipeline supporting **10k–65k** particles with 3D curl-noise turbulence, weather presets (`rain`, `snow`, `embers`, `spores`, `dust`), sprite flipbook sheet animation, soft depth fade against scene depth, and depth-buffer collision bounce. Strictly outside `StateDigest`; automatic WebGL2/CPU-limited fallback in Web exports when compute shaders are unavailable.
  2. **Multi-Layer PBR Terrain Texture Splatting & Triplanar Cliffs (`GAP-R6`):** Extend `TerrainComponent` and terrain rendering with 4-layer albedo/normal/roughness arrays blended by height, slope angle, and editable splat-weight maps, plus triplanar UV projection on steep cliffs (`slope > threshold`) to eliminate vertical texture stretching. Add splat-layer brush painting directly in `zulvox-editor`'s existing Terrain painter.
  3. **Localized `postFxVolume`, 3D LUT Color Grading & Outlines (`GAP-R7`):** Priority-ranked box/sphere `postFxVolume` blends exposure, bloom intensity, vignette, saturation/temperature, and pure-Rust `.cube` 3D LUT color grading smoothly from camera position (strictly outside `StateDigest`). Add a silhouette `outline` pass driven by entity ID/depth mask for interactable highlights and active `zulvox-editor` selection.
- **Multi-Scene Showcase Evolution:**
  - **`games/aether-observatory-3d`:** Add swirling 16k GPU sky-ember/star-dust `gpuParticles` drifting over the island, a painted 4-layer PBR cliff/marble/moss terrain outcrop in `astral_vault.scene.json`, a warm-to-cool `postFxVolume` with `.cube` LUT grading inside the Sanctum, and crisp selection/interactable silhouette outlines on the Aether Prism & Beacon.
  - **`games/verdant-spire-2d`:** Add drifting canopy spore/rain `gpuParticles` (soft-faded atmospheric layer), a cavern-to-canopy `postFxVolume` color-grade transition, and silhouette outlines highlighting the Sunseed Key and Canopy Shrine when approached.
- **Exit Gates:**
  - `gpuParticles`, terrain splatting, `postFxVolume`, `.cube` LUTs, and silhouette outlines produce zero `wgpu` validation errors on DX12 and **zero `StateDigest` impact** (verified by toggling all three on/off on identical replays).
  - Measurable frame budget headroom on 16k–65k particles (`zulvox profile`); `terrain` splat brushes commit atomic reversible revisions in `zulvox-editor`; visual screenshots reviewed directly.

---

#### Milestone 12 (`v3.4.0`) — Studio Visual Node Graph / Timeline Dock, Debug Wireframes & Lobby / Relay Polish *(Complete — see [M31](milestones/M31-v3.4-node-graph-timeline-debug-wireframes-lobby-relay.md))*

- **Target Version:** `3.4.0`
- **Priority:** Importance `High` (Editor/Debug) / `Medium` (Multiplayer/Relay) · Feasibility `Medium`–`High`
- **Gaps Addressed:** `GAP-E4`, `GAP-E5`, `GAP-N2`
- **Primary Crates:** `zulvox-editor`, `zulvox-render`, `zulvox-net`, `zulvox-query`, `zulvox-sim`, `zulvox-contract`, `zulvox-critic`, `zulvox-runtime`, `zulvox-export`, `zulvox-mcp`
- **Contract Additions:**
  - **UI Actions:** `ui-net-host`, `ui-net-join:<addr>`, `ui-net-ready`, `ui-net-leave`.
  - **Query/Service API:** Live watch/REPL eval route (`POST /debug/eval`, loopback-only) and net lobby state routes (`GET /net/lobby`, `POST /net/lobby/action`).
  - **Static Rules (+1 → 105):** `#105 net-lobby-config-invalid`.
  - **WASM API:** `api_version() == 3400` (WebSocket relay transport client in `zulvox-web.js`).
- **Scope & Design:**
  1. **Visual Node Graph & Timeline Dock (`GAP-E4`):** Add a pan/zoom `egui` node-graph canvas in `zulvox-editor` supporting bidirectional editing of `*.bt.json` (with live running-node glow during Play mode), `*.dialogue.json` (reachability error badges from rule `#90`), and `*.anim.json` (states, transitions, blend parameters), plus a multi-track keyframe Timeline scrubber for `*.seq.json`. Every drag/edit commits atomic RFC 6902 workspace revisions compatible with `Ctrl+Z`/`Ctrl+Y` Undo/Redo and live MCP co-editing.
  2. **Viewport Debug Wireframes & Live Watch/Event Console (`GAP-E5`):** Add a viewport `Show` dropdown toggling wireframe/translucent overlays for colliders, joints, nav grid/obstacles/links/active paths, splines, `forceVolume`/`audioZone`/`fogVolume`/`postFxVolume` bounds, light frustums, and `boneSocket` RGB axes. Add a bottom deck `Watch & Console` tab showing live entity properties, streaming `EventBus` log, and a sandboxed QuickJS REPL evaluator.
  3. **Multiplayer Lobby, Late-Join Sync, Spectator Mode & WebSocket Relay (`GAP-N2`):** Extend `zulvox-net` with UDP LAN session broadcast/discovery, in-game `ui-net-*` lobby actions, deterministic mid-match `WorldSnapshot` late-join synchronization, read-only spectator slots (`playerIndex: null`), and a lightweight pure-Rust loopback/hosted WebSocket relay bridge (`zulvox net relay`) enabling WebGPU browser clients to join native/web rollback sessions.
- **Multi-Scene Showcase Evolution:**
  - **`games/aether-observatory-3d`:** Add an optional 2P co-op / spectator Lobby panel on `scenes/title.scene.json` backed by `ui-net-*` actions, and showcase `sentinel_patrol.bt.json` + `sentinel_briefing.dialogue.json` + `skylift_patrol.seq.json` live in the new `zulvox-editor` node graph, timeline dock, and debug wireframes.
  - **`games/verdant-spire-2d`:** Add optional 2P co-op / spectator launch entry on `scenes/title.scene.json` and showcase `beetle_patrol.bt.json`, `shrine_whisper.dialogue.json`, `light2d` bounds, `navObstacle`/`navLink` overlays, and `forceVolume` debug gizmos in `zulvox-editor`.
- **Exit Gates:**
  - Node-graph and timeline edits round-trip cleanly through `.zulvox/service.json` revisions, undo/redo, and `zulvox validate` (0 errors, 0 warnings).
  - Debug wireframe overlays incur zero cost when hidden and zero `StateDigest` impact when toggled on.
  - Late-join snapshot sync & spectator loopback tests match bit-exact final `StateDigest`s across host, late-joiner, and WebSocket relay peers; all 48 components, 105 static rules, and 13 frozen schemas pass `contract-freeze --check`, `docgen` idempotency, DX12 smokes, clippy, and full workspace tests.

---

### 7.3 Wave 3 `StateDigest` & Contract Governance

| System / Feature | Milestone | Digest Treatment | Tag / Note |
| :--- | :--- | :--- | :--- |
| Multi-scene transition fades & loading UI | M9 (`v3.1.0`) | Outside `StateDigest` | Presentation-only; entity graph swap occurs cleanly at tick boundary |
| Additive sub-scene / chunk entity graphs | M9 (`v3.1.0`) | Digested via entity maps | Deterministic `<prefix>::<id>` keys keep `BTreeMap` iteration identical |
| `spriteAnimator` clip/frame/event state | M9 (`v3.1.0`) | **Digested when present** | Tag `0xA7` (omitted if no entity carries `spriteAnimator`) |
| `ControllerComponent` coyote & jump buffer | M9 (`v3.1.0`) | **Digested when active** | Tag `0xA8` (omitted when both timers are `0.0`) |
| Controller rumble haptics (`ctx.input.rumble`) | M9 (`v3.1.0`) | Outside `StateDigest` | Hardware feedback only |
| `stats` / timed effects / `hitbox` / `hurtbox` | M10 (`v3.2.0`) | **Digested when present** | Tag `0xA9` (omitted when no combat/stats components exist) |
| `inventory` stacks, equip slots & loot RNG | M10 (`v3.2.0`) | **Digested when present** | Tag `0xAA` (ChaCha8-seeded; omitted when absent) |
| `forceVolume` / `vehicle` / `destructible` | M10 (`v3.2.0`) | **Digested when present** | Tag `0xAB` (wheel suspension/fracture state; omitted when absent) |
| `gpuParticles` compute simulation | M11 (`v3.3.0`) | Outside `StateDigest` | GPU visual VFX only (10k–65k particles) |
| PBR terrain splatting & triplanar cliffs | M11 (`v3.3.0`) | Outside `StateDigest` | Visual material blending over existing heightfield collider |
| `postFxVolume`, `.cube` 3D LUT & outlines | M11 (`v3.3.0`) | Outside `StateDigest` | Camera-space post-processing & selection silhouettes |
| Visual node graphs, timeline dock & gizmos | M12 (`v3.4.0`) | Outside `StateDigest` | Editor authoring/inspection tooling only |
| Lobby UI, LAN discovery & WS relay transport | M12 (`v3.4.0`) | Outside `StateDigest` | Transport layer; synced simulation verified via `StateDigest` |
