---
name: zulvox
description: Build, validate, playtest, visually inspect, profile, and export deterministic 3D and 2D games using the Zulvox MCP server (`zulvox-mcp`) and canonical `v1.0.0` contracts.
---

# Zulvox Game Development Workflow (`v1.0.0`)

Use the Zulvox MCP server (`zulvox-mcp`, stdio or Streamable HTTP via `zulvox-mcp serve --http`, MCP `2025-03-26`) to author, validate, playtest, visually inspect, profile, and export deterministic 3D mesh and 2D games.

## Core Agent Loop

Follow this loop in order so context stays lean and every change is validated and reversible:

1. **Create or open the project:** Call `project.create` (`dir`, `template`: `3d-starter` | `2d-starter` | `3d-empty` | `2d-empty`) or `project.open` (`dir`).
2. **Load authoritative docs:** Read the MCP resource `zulvox://docs/for-ai` before authoring scenes or scripts (and use `explain.search`, `explain.component`, `explain.rule` for quick lookups).
3. **Keep toolsets lean:** Zulvox starts with **32 core tools** out of **92 total** across progressive toolsets. Call `tools.enable` with *only* the optional toolsets your task needs:
   - `view` (`view.render`, `view.inspect`, `view.cameras`, `view.project`)
   - `critic` (`critic.play`, `critic.check_ui`)
   - `ui` (`ui.read`, `ui.write`, `ui.check`, `ui.compile_tsx`)
   - `scripts` (`script.list`, `script.logs`, `script.stats`)
   - `shader` (`shader.check`, `shader.templates`)
   - `prefab` (`prefab.list`, `prefab.create`, `prefab.instantiate`)
   - `persistence` (`save.list`, `save.read`, `save.write`, `settings.read`, `settings.write`, `strings.audit`, `strings.set`)
   - `profile` (`profile.summary`, `profile.why`, `profile.diff`, `profile.trace`)
   - `export` (`export.targets`, `export.build`, `export.verify`)
   - Domain helpers: `replay`, `audio`, `procgen`, `anim`, `nav`, `terrain`, `vfx`, `workspace`, `import` (`assets.import_probe`, `assets.import`), `multiplayer` (`net.simulate`, `net.loopback_verify`, `splitscreen.preview`), `signing` (`export.sign_probe`, `export.sign_plan`, `export.verify_checksums`)
4. **Author scene, scripts, UI, shaders, prefabs, and strings:**
   - Edit scenes via atomic RFC 6902 patches (`scene.patch`) or entity helpers (`entity.add`, `entity.set_component`, `entity.reparent`, `entity.delete`). Every mutation returns a revertible revision (`activity` / `revert`).
   - Author strict ES2020 TypeScript gameplay scripts with `script.write` / `script.check` (QuickJS sandbox; zero DOM/Node globals).
   - Author UI via `ui.write` (`SceneDocument.ui` JSON) or `ui.compile_tsx` (`@zulvox/ui` TSX/CSS).
   - Validate custom WGSL surface shaders with `shader.check` (templates via `shader.templates`).
   - Create reusable subtrees with `prefab.create` / `prefab.instantiate`.
   - Maintain localization entries with `strings.set` and verify parity with `strings.audit`.
5. **Static validation & TypeScript build gate:**
   - Run `critic.check` (and `ui.check` / `critic.check_ui` when modifying UI).
   - Run `zulvox build <project> --require-tsc --json` before running or exporting scripts.
6. **Automated playtest & deterministic self-test:**
   - Run `critic.play` to catch unreachable goals, softlocks, fall-outs, or script errors.
   - Run `critic.selftest` (default `smoke` scenario or project `selftest/*.json`) and compare deterministic `StateDigest` results.
   - Use `play.start`, `play.input`, `play.step`, `play.query`, `play.snapshot`, `play.restore`, and `play.reload_module` for interactive debugging.
7. **Visual rendering & structural inspection:**
   - Start an offscreen GPU worker with `play.start({ offscreen: true })`.
   - Capture frames with `view.render` and inspect `R32Uint` entity ID + linearized `R32Float` depth data (occlusion, ground gaps, tone stats, pixel picks) with `view.inspect` (plus `view.cameras` and `view.project`).
8. **Performance diagnosis:**
   - After profiling ticks, inspect hotspots and root causes with `profile.summary`, `profile.why`, `profile.diff`, and `profile.trace`.
9. **Standalone export & integrity verification:**
   - Call `export.targets`, then `export.build` (produces checksummed `.zpak` bundles for `windows`, `linux`, or `web`), and verify SHA-256 integrity with `export.verify`.

## MCP Resources

Read these resources on demand instead of guessing APIs or schemas:

- `zulvox://docs/for-ai` — Complete canonical reference (coordinates, components, rule codes, scripting, rendering, export, `v1.0.0` freeze).
- `zulvox://docs/api.d.ts` — TypeScript definitions for `@zulvox/api` gameplay scripts.
- `zulvox://docs/ui.d.ts` — TypeScript definitions for `@zulvox/ui` declarative TSX/CSS views.
- `zulvox://docs/shader-wgsl` — `SurfaceInput` contract, sandbox rules, and custom PBR WGSL shader templates.
- `zulvox://project/manifest` — Active project's `zulvox.project.json`.
- `zulvox://scene/active` — Active scene's canonical JSON document.

## External Asset Conventions

All non-builtin assets live under the project directory and are referenced via clean project-relative POSIX paths in `scene.assets` (no absolute paths or `..`):

- **3D Meshes (`.glb` / `.gltf` / `.obj` / `.fbx` / `.blend`):** Static or rigged/skinned glTF 2.0 assets including **`KHR_materials_emissive_strength`**. Convert `.obj`+`.mtl` natively and `.fbx`/`.blend` via optional Blender/Assimp/FBX2glTF using `zulvox assets import` or MCP `assets.import` (`import` toolset). Attach an `animator` component for skeletal clip playback and auto-locomotion blending. Right-handed coordinates (`+X` right, `+Y` up, `-Z` forward), metres, unit quaternions `[x, y, z, w]`.
- **Textures (`.png` / `.jpeg` / `.hdr`):** Sprites, tilesets, equirectangular IBLs, and material textures.
- **Audio (`.wav` / `.ogg` / `.oga` / `.mp3`):** Sound effects and music cues decoded via pure-Rust `symphonia` (kept outside `StateDigest`). Inspect with `zulvox assets audio-info`.
- **Custom Surface Shaders (`*.shader.wgsl`):** Referenced via `mesh.shader` with optional `mesh.shaderParams` (`p0`..`p3` vec4 slots). Must implement:
  ```wgsl
  fn shade_surface(in: SurfaceInput) -> vec4<f32>
  ```
  Validated offline with `naga` (`wgsl-in`). Do not declare `@compute`, `@vertex`, `@fragment`, `@group`, `@binding`, `var<storage|uniform|workgroup>`, `texture_storage_`, `atomic<`, or raw `loop {`.
- **External Asset-Generation Hooks:** `.zulvox/asset-gen.json` defaults to disabled (`enabled: false`, `allowExternalCommands: false`). Prefer deterministic `procgen-local` generation unless the user explicitly enables trusted external commands; invoking disabled hooks fails with `asset-gen-disabled`.

## Live Co-Editing with `zulvox-editor`

When a human has `zulvox-editor` open on the same project, the Shared Workspace Service advertises its session endpoint via **`.zulvox/service.json`**. MCP edits flow through the authoritative workspace service with transaction locks, revision broadcasts, undo/redo history, and live presence (`tools.enable(["workspace"])` -> `workspace.presence`, `workspace.revision`) so agents and humans never silently overwrite each other.

## Rollback Multiplayer & Local Split-Screen (`v1.9.0`)

- **Schema:** Add optional `multiplayer` (`maxPlayers: 1..=4`, `maxRollbackFrames`, `inputDelayFrames`, `desyncCheckInterval`, `inputRedundancy`, optional `splitScreen`) on `zulvox.project.json` or `scene.meta`, and optional `playerIndex` (`0..=3`) on `camera`, `controller`, and `spawn` components. Scripts read player inputs via `ctx.input.player(index)` or `ctx.input.axis("move", index)`.
- **Verification CLI:**
  - `zulvox net sim <project> --players 2 --ticks 180 --latency 3 --jitter 1 --loss 10 --reorder 15 --json`
  - `zulvox net loopback <project> --ticks 120 --seed 7 --json`
  - `zulvox run <project> --offscreen --split-screen 4g --screenshot preview.png`
  - `zulvox run <project> --window --net-host 127.0.0.1:7800 --players 2` / `--net-join 127.0.0.1:7800 --local-player 1`
- **MCP:** Enable `tools.enable(["multiplayer"])` for `net.simulate`, `net.loopback_verify`, and `splitscreen.preview`.

## Cross-Platform Export, WebGPU/WebGL2 & Signing (`v2.0.0`)

- **Targets (6):** `windows`, `linux`, `macos` (Metal `.app` + notarization scripts), `android` (Gradle Kotlin DSL + `sign-android.sh`), `ios` (XcodeGen Metal + `ExportOptions.plist`), and `web` (WebGPU/WebGL2/Canvas2D PBR player, `.glb` `KHR_materials_emissive_strength`, touch controls, W3C SHA-384 SRI, 8-export `zulvox_core.wasm`).
- **Distribution manifest:** Optional `distribution` block on `zulvox.project.json` (`version`, `bundleId`, `androidPackage`, `appleTeamId`, `macosMinVersion`, `iosMinVersion`, `androidMinSdk`, `orientation`, public `signingIdentity`, `timestampUrl`, `webBackend`, `webSri`).
- **CLI & MCP:**
  - `zulvox export <project> --target <windows|linux|macos|android|ios|web> --out <dir>` (automatically writes `SHA256SUMS.txt`)
  - `zulvox export-verify <path>`
  - `zulvox export-sign --probe` / `zulvox export-sign <dir> --target <target>` (dry-run by default; `--execute` opts in) / `zulvox export-sign <dir> --verify-checksums`
  - Enable `tools.enable(["export", "signing"])` for `export.targets`, `export.build`, `export.verify`, `export.sign_probe`, `export.sign_plan`, `export.verify_checksums`.
