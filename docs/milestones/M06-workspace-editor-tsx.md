# Milestone 6 (`v0.6.0`) — Shared Workspace Service, Native `egui` + `wgpu` Supervisor Editor & `@zulvox/ui` TSX/CSS

## Deliverables
- `crates/zulvox-workspace` (`service.rs`, `client.rs`, `tests/service_suite.rs`):
  - Loopback-only HTTP + WebSocket Workspace Service daemon (`start_workspace_service`, `WorkspaceServiceHandle`, `discovery_path`, `.zulvox/service.json` discovery file, `WorkspaceEvent` broadcasts, `NonLoopbackBind` rejection).
  - Live `PresenceKind` / `PresenceEntry` heartbeat & leave registry (`PRESENCE_TTL_S`), HTTP client (`WorkspaceServiceClient`), and typed DTOs for health, scene, activity, notes, presence, and one-click `revert`.
- `crates/zulvox-ui` (`css.rs`, `tsx.rs`, `tests/tsx_suite.rs`):
  - GPU-free CSS stylesheet parser (`parse_stylesheet`, `resolve_node_style`, `Stylesheet`, `CssRule`, `CssSelector`) supporting `:root` custom properties and class/tag selectors.
  - `@zulvox/ui` TSX-to-`UiDocument` compiler (`compile_tsx_ui`), canonical TypeScript declarations (`ZULVOX_UI_DTS`, `render_ui_dts`), and structured `TsxUiError` diagnostics.
- `crates/zulvox-editor` (`app.rs`, `egui_wgpu.rs`, `gizmo.rs`, `main.rs`, `tests/editor_suite.rs`):
  - Native `winit` + `wgpu 31.0.1` + `egui 0.38` Supervisor Editor sharing the single `wgpu 31.0.1` dependency with `zulvox-render` (via custom `EguiWgpuPainter`).
  - Scene hierarchy panel, Inspector panel (Transform commit, Visible toggle, component summaries, Add Prop / Delete), 3D/2D interactive transform gizmos (`Move`/`Rotate`/`Scale`/`Snap` via `pick_gizmo_axis` & `apply_gizmo_drag`), Play/Pause/Step/Edit mode controls, Validate & Playtest triggers, live FPS/Hz readout, and Supervisor dock tabs (`Activity & Diff` with RFC 6902 inverse patches & one-click Revert, `Presence & Notes`, `Diagnostics`).
  - Headless/offscreen `--screenshot` capture (`--select <id>`) and `--max-frames` native window smoke exit; clean `.zulvox/service.json` removal on exit.
- `crates/zulvox-runtime` & `crates/zulvox-mcp`:
  - CLI commands `zulvox workspace serve <path> [--port 0] [--parent-pipe]`, `zulvox ui compile <tsx_path> [--css] [--id] [--name] [--out] [--check] [--strings]`, and `zulvox edit <path> [--width] [--height]` (launches sibling `zulvox-editor[.exe]`).
  - `zulvox-mcp`: auto-discovers live `.zulvox/service.json` with `PresenceKind::McpAgent` (`"zulvox-mcp"`) heartbeats and clean leave on switch/shutdown; routes scene edits through `WorkspaceServiceClient` with transparent fallback to local `Workspace` and local `head.json` refresh; exposes **32 default core tools unchanged** and **62 total tools** across 12 on-demand toolsets (added `ui.compile_tsx` to `ui` and new `workspace` toolset with `workspace.presence` & `workspace.revision`), plus `zulvox://docs/ui.d.ts` resource.
  - End-to-end stdio integration test `mcp_stdio_e2e_m6_tsx_and_workspace_service`.
- Showcase authoring fixture: `benchmarks/dungeon-hud-3d/ui/hud.tsx` and `benchmarks/dungeon-hud-3d/ui/hud.css` (`@zulvox/ui` Dungeon Sanctum HUD).
- Regenerated `docs/for-ai/zulvox-for-ai.md` via `zulvox docgen`.

## Exit Gate
Recorded from the Phase D1 verification run (swarm board `#59`):
- `cargo fmt --all` + `cargo fmt --all -- --check`: exit 0.
- `cargo clippy --workspace --all-targets -- -D warnings`: exit 0 (0 errors, 0 warnings across all 19 crates).
- `cargo build --workspace`: exit 0 (`zulvox.exe`, `zulvox-mcp.exe`, `zulvox-editor.exe`); single `wgpu 31.0.1` across the workspace (`cargo tree -p wgpu -i wgpu`).
- `cargo test --workspace --no-fail-fast`: **118 passed, 0 failed, 0 ignored** across 19 crates (17 doc-test suites, 0 tests) — `zulvox-anim` 4, `zulvox-audio` 6, `zulvox-contract` 6, `zulvox-critic` 15, `zulvox-editor` 3, `zulvox-mcp` 6, `zulvox-nav` 7, `zulvox-physics` 4, `zulvox-playtest` 8, `zulvox-procgen` 4, `zulvox-query` 4, `zulvox-render` 10, `zulvox-runtime` 2, `zulvox-script` 5, `zulvox-sim` 8, `zulvox-terrain` 4, `zulvox-ui` 10, `zulvox-vfx` 6, `zulvox-workspace` 6.
- `zulvox docgen --out docs/for-ai/zulvox-for-ai.md`: exit 0 (`1 file changed, 13 insertions(+), 1 deletion(-)`).
- `zulvox ui compile benchmarks/dungeon-hud-3d/ui/hud.tsx --css benchmarks/dungeon-hud-3d/ui/hud.css --check`: exit 0 (**0 errors, 0 warnings**).
- Exact M2/M3/M4/M5 `StateDigest` regressions (all exit 0, `ok: true`, `scriptErrors: 0`):
  - `key-door-3d` (`solve`, 160f): `5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580`.
  - `key-door-2d` (`solve`, 155f): `a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2`.
  - `tilemap-2d` (`smoke`, 60f): `f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc`.
  - `platformer-hud-2d` (`playtest --seed 7`, 108t): `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef`.
- Offscreen `1280×720` Supervisor Editor screenshots approved (`0B` stderr):
  - `editor-highland-3d.png` (283,177 bytes) — Highland Quest 3D with `player` selected and 3D Move gizmo active.
  - `editor-patrol-2d.png` (277,629 bytes) — Patrol Maze 2D with `player` selected and 2D Move gizmo active.
- Native DX12 window smoke test (`zulvox-editor.exe benchmarks/highland-quest-3d --width 1280 --height 720 --max-frames 15`): exit 0, `0B` stdout, `0B` stderr, `.zulvox/service.json` removed cleanly on exit.
