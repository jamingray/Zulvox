# Milestone 3 (`v0.3.0`) — Unified `wgpu` 3D PBR + 2D Sprite/Tilemap Renderer, Native Play Window & `/inspect`

## Deliverables
- `crates/zulvox-query`: GPU-free `RenderBackend` trait, camera/render/inspect DTOs, pure-math camera endpoints (`GET /cameras`, `GET /camera/project`, `GET /camera/ray`), and GPU-backed routes (`GET /frame.png`, `POST /render`, `POST /inspect`).
- `crates/zulvox-render`: strict GPU-isolated crate (`wgpu 31`, `winit 0.30`, `glam 0.33`, `gltf 1.4`, `image 0.25`, `bytemuck 1.25`, `pollster 1.0`):
  - Unified Cook-Torrance GGX PBR 3D pipeline (directional/point/spot lights, hemisphere ambient, exponential fog, ACES filmic tonemapping) + alpha-blended sorted 2D Sprite/Tilemap pipeline in one `wgpu` pass.
  - Watertight procedural generators for all 7 `builtin:*` primitives with true collider-derived physical sizing, plus glTF 2.0 / GLB mesh & PBR texture loading.
  - `R32Uint` entity ID + linearized `R32Float`/depth inspection pass powering `POST /inspect` (`topVisible`, `focus` occlusion & Rapier ground-gap audit, `tone` stats, `pixelPick`).
  - Offscreen PNG capture (`--offscreen`, `--screenshot`).
  - Unlocked-FPS native Play window (`--window`, `--present-mode vsync|mailbox|immediate`, `--fps-cap`) interpolating `prev_transform` → `transform` independently of `meta.tickRate`.
- `crates/zulvox-runtime`, `crates/zulvox-mcp`, `crates/zulvox-contract`: CLI flags, offscreen worker spawning, optional `view` MCP toolset (`view.render`, `view.inspect`, `view.cameras`, `view.project`; 32 default core tools, 40 total with `replay` + `scripts` + `view`), and updated AI reference.
- Benchmark: `benchmarks/tilemap-2d` with real 64×32 PNG tileset and pixel-snapped `ortho-2d` camera.

## Exit Gate
- `render_suite` passes: interpolation math, 3D PBR offscreen PNG + ID/depth occlusion before & after unlocking `key-door-3d`, 2D sprites + tilemap rendering/picking (`key-door-2d`, `tilemap-2d`), and `.glb` glTF loading/rendering.
- `mcp_stdio_e2e_offscreen_render_and_inspect` drives `play.start({offscreen:true})`, `view.render`, `view.inspect`, `view.cameras`, `view.project`, and clean shutdown.
- `zulvox run --offscreen --screenshot` passes for `key-door-3d`, `key-door-2d`, and `tilemap-2d`.
- Native `--window --present-mode immediate --max-render-frames 10` exits 0 cleanly.
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass with 0 warnings; tag `v0.3.0`.
