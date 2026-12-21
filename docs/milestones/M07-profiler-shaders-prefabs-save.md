# Milestone 7 (`v0.7.0`) — Profiler, Sandboxed Shaders, Prefabs & Save/Settings/Strings

**Status:** Complete & Tagged (`v0.7.0`)
**Crates:** 20 workspace crates (added `zulvox-profiler`; zero warnings)
**Tests:** 145 passed, 0 failed, 0 ignored (66 suites)
**MCP Surface:** 32 default core tools (unchanged) / 78 total across 16 on-demand toolsets + `zulvox://docs/shader-wgsl`

## Deliverables

1. **Editor `-0` Rotation Polish (`zulvox-editor`)**
   - Added `clean_zero_f32` in `crates/zulvox-editor/src/app.rs` (`|v| < 1e-4` or non-finite → `+0.0`), applied in `quat_to_euler_deg`, and canonicalized `-0.0` before `egui::DragValue` in `vec3_grid_row`.
   - Added `shader: <key>` display for `Component::Mesh` in `render_component_summary`.
   - Verified with unit test `quat_to_euler_deg_eliminates_negative_zero` and visually in `editor-sanctum-3d.png` (`Rotation X 0  Y 0  Z 0`).

2. **Flight-Recorder Profiler (`zulvox-profiler`, `zulvox-sim`, `zulvox-query`)**
   - Zero-GPU ring-buffer profiler (`DEFAULT_RING_CAPACITY = 600`) tracking per-tick microseconds for `physics`, `nav`, `anim`, `vfx`, `events`, `scripts`, `render`, and `total` plus entity/contact/particle/script/draw counts.
   - Root-cause analyzer (`why`), baseline-safe regression comparison (`diff_profiles`), and Chrome Trace / Perfetto JSON export (`export_trace_json`, `traceEvents`).
   - Wired into `World::step_tick()` with zero impact on `WorldSnapshot` or `StateDigest` (all M2–M6 digests remain bit-exact).
   - Exposed via Query API routes `GET /profile/summary`, `GET /profile/why?budget_ms=`, `GET /profile/trace`, and nonce-guarded `POST /profile/diff`.

3. **Sandboxed `*.shader.wgsl` Custom Shaders (`zulvox-contract`, `zulvox-critic`, `zulvox-render`)**
   - Added optional `MeshComponent.shader` and `MeshComponent.shader_params` (backwards-compatible with M0–M6 scenes).
   - Defined canonical `SurfaceInput`, `compose_custom_pbr_wgsl`, `pack_shader_params`, `render_shader_wgsl_docs`, and 4 built-in templates (`crystal_pulse`, `hologram_scan`, `lava_flow`, `toon_rim`).
   - Headless static + AST sandbox validator in `zulvox-critic::shader_critic` using already-locked `naga 31.0.1` (`wgsl-in`, zero GPU deps): enforces 32 KiB limit, strips line/nested block comments, rejects `@compute`/`@vertex`/`@fragment`/`@group`/`@binding`/`var<storage`/`var<uniform`/`var<workgroup`/`texture_storage_`/`atomic<`/raw `loop {`, forbids compute entry points, workgroup/atomic/storage images, direct/mutual recursion, and >2048 user expressions, and requires `fn shade_surface(in: SurfaceInput) -> vec4<f32>`.
   - Byte-aligned `FrameUniforms` (672 B, with `time_params`) and `DrawUniform` (240 B, with `custom_params: array<vec4<f32>, 4>`) across `zulvox-contract` and `zulvox-render` with compile-time size assertions.
   - Live cached custom `wgpu::RenderPipeline` rendering in `zulvox-render` with `ActivePipe` state tracking (no pipeline leakage across draws), `push_error_scope(Validation)` fallback to standard PBR on invalid shaders, and unchanged MRT ID/Depth picking.

4. **Prefabs (`zulvox-contract`, `zulvox-critic`, `zulvox-workspace`)**
   - Canonical `PrefabDocument` (`prefabs/*.prefab.json`), `EntityDoc.prefab` provenance, pure-math `instantiate_prefab` (pivot rotation/scale, hierarchical ID prefixing, parent/`camera.target`/`navAgent.target` remapping, component overrides).
   - `zulvox-critic::validate_prefab` + cross-file `prefab-missing`/`prefab-cycle` static checks.
   - `Workspace` APIs: `list_prefabs`, `read_prefab`, `write_prefab` (revertible revision), `create_prefab_from_entities`, and `instantiate_prefab_into_scene` (atomic critic-validated RFC 6902 patch revision returning `inverse_patch`).

5. **Save / Settings / Localized Strings (`zulvox-contract`, `zulvox-critic`, `zulvox-workspace`)**
   - `SaveSlotDocument` with canonical SHA-256 `checksum`/`verify_checksum`, sanitized slot names, and non-throwing tamper detection in `read_save`.
   - `SettingsDocument` (atomic `.zulvox/settings.json`, clamped audio master `0.0..=1.0`).
   - `StringsCatalog` (`strings/<locale>.strings.json`), `resolve_string` fallback chain, revertible `write_strings`/`set_string` revisions, `audit_strings`, and `strings-missing-locale-key` critic warning.

6. **CLI, MCP & `benchmarks/shader-sanctum-3d` Showcase**
   - CLI (`zulvox-runtime`): `profile`, `profile-diff`, `shader check|templates`, `prefab list|instantiate`, `strings check`, `save inspect`.
   - MCP (`zulvox-mcp`): **32 default core tools unchanged**, 4 new optional toolsets (`profile`, `shader`, `prefab`, `persistence` — **78 total** across 16 toolsets), and `zulvox://docs/shader-wgsl`.
   - New showcase `benchmarks/shader-sanctum-3d/`: `crystal_pulse.shader.wgsl`, `rune_floor.shader.wgsl`, `prefabs/brazier_pillar.prefab.json` (instantiated 4×), `strings/en.strings.json` + `strings/es.strings.json`, procedural SFX/GLB assets, HUD, reachable altar goal.

## Verification Summary

| Gate | Result |
| :--- | :--- |
| `cargo fmt --all -- --check` | PASS (exit 0) |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS (exit 0) |
| `cargo build --workspace` | PASS (exit 0) |
| `cargo test --workspace --no-fail-fast` | PASS — **145 passed / 0 failed / 0 ignored** (20 crates) |
| `zulvox docgen` idempotency | PASS (`docs/for-ai/zulvox-for-ai.md`, SHA-256 `3F203710...B439`, 32,637 B) |
| `shader-sanctum-3d` CLI suite | `validate`, `ui-check`, both `shader check` (`172`/`255` exprs), `strings check` (`en`/`es`, 4 keys), `prefab list`, `playtest --seed 7` (42t, 1/1 goals), `profile --frames 120 --why --trace` (848 `traceEvents`), `profile-diff` — all exit 0 |
| `key-door-3d` (`solve`, 160f) | `5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580` (EXACT) |
| `key-door-2d` (`solve`, 155f) | `a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2` (EXACT) |
| `tilemap-2d` (`smoke`, 60f) | `f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc` (EXACT) |
| `platformer-hud-2d` (`playtest --seed 7`, 108t) | `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef` (EXACT) |
| Offscreen screenshots (`1280×720`) | `shader-sanctum-3d.png` (260,786 B, `0 B` stderr), `editor-sanctum-3d.png` (341,707 B, `0 B` stderr) — visually approved |
| DX12 window smoke tests | `zulvox --window --present-mode mailbox --max-render-frames 15` & `zulvox-editor --max-frames 15` — both exit 0, `0 B` stdout, `0 B` stderr |

## Follow-up Note
- Minor visual polish for M8: inside `zulvox-editor`, the bottom-left viewport status pill (`EDIT | Move | ...`) slightly touches the bottom edge of a scene's own bottom-left HUD box (visible in `editor-sanctum-3d.png` against `WASD Move | Space Jump`).
