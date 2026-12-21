# Milestone 8 (`v0.8.0`) — Standalone Exporter, Web/WASM & Release `--self-test` Matrix

**Status:** Complete & Tagged (`v0.8.0`)
**Crates:** 22 workspace crates (added `zulvox-export`, `zulvox-player`; zero warnings)
**Tests:** 156 passed, 0 failed, 0 ignored (71 suites)
**MCP Surface:** 32 default core tools (unchanged) / 81 total across 17 on-demand toolsets
**Export Matrix:** **27/27 passed** (`windows`, `linux`, `web` × 9 benchmarks, release profile)

## Deliverables

1. **Editor Viewport Status Pill Polish (`zulvox-editor`)**
   - Moved `bot_pill` in `crates/zulvox-editor/src/app.rs` from bottom-left to bottom-right so it clears scene HUD hint boxes (`WASD Move | Space Jump`). Visually confirmed in `editor-sanctum-3d-m8.png`.

2. **Shared Self-Test Runner (`zulvox-playtest`)**
   - Moved `crates/zulvox-runtime/src/selftest.rs` into `crates/zulvox-playtest/src/selftest.rs` so `zulvox run` and standalone exported `<game>.exe` share the exact same `--self-test` runner.

3. **Deterministic `ZulvoxPak` & Multi-Target Exporter (`zulvox-export`, zero GPU deps)**
   - Deterministic `ZPAK\x00\x01\x00\x00` archive format with canonical JSON manifest, per-entry SHA-256, `archive_sha256` over concatenated payload bytes, and 24-byte `ZULVOXPK` footer for appendable self-contained executables (`embed_pak_into_executable`, read-only `read_pak_from_file`, non-panicking `verify_pak_file`, traversal-safe extraction & hash-keyed cache).
   - **Web / WASM (`--target web`):** hand-encoded spec-valid WebAssembly 1.0 `zulvox_core.wasm` (exporting `version`, `step_accumulator`, `fnv1a_step`, `clamp_unit`), `game.zpak`, `game.bundle.json`, copied `assets/**`, dark-studio browser player (`index.html`, `styles.css`, `zulvox-web.js`), and Node.js `selftest-web.mjs` harness (verifies WASM exports, every `game.zpak` entry SHA-256, and bundle integrity).
   - **Windows (`--target windows`):** embeds `ZPAK` directly into release/debug `zulvox-player.exe` -> `<slug>.exe` + `export-manifest.json` and verifies integrity.
   - **Linux (`--target linux`):** embeds ELF binary when present (ELF magic validated), otherwise emits a verified portable bundle (`<slug>.zpak`, `export-manifest.json`, `build-linux.sh`, `run-linux.sh`, `Dockerfile.linux`).
   - **Export Matrix Runner (`matrix.rs`):** executes multi-benchmark × multi-target export + verification (`windows` `--verify-pak` + `--self-test`/`--playtest` + golden digest check, `linux` archive/WSL check, `web` `node selftest-web.mjs`).

4. **Standalone Player Binary (`zulvox-player`)**
   - Feature-gated `default = ["window"]`, `window = ["dep:zulvox-render", "dep:zulvox-query", "dep:tokio"]`; compiles cleanly with `--no-default-features` (zero GPU/window/audio/`tokio` deps) and zero dependencies on `zulvox-editor`, `zulvox-mcp`, `zulvox-workspace`, or `zulvox-procgen`.
   - Auto-loads embedded `ZulvoxPak` from `current_exe()` (read-only), or accepts `--pak <file>` / `--project <dir>`.
   - Supports `--verify-pak`, `--self-test`, `--playtest`, `--frames`, `--offscreen --screenshot`, and unlocked-FPS DX12 Play Window (`--window`, `--present-mode`, `--fps-cap`, `--max-render-frames`).
   - Release binary size: `target/release/zulvox-player.exe` = **26,137,088 bytes**.

5. **CLI & MCP (`zulvox-runtime`, `zulvox-mcp`)**
   - CLI: `zulvox export`, `zulvox export-verify`, `zulvox export-matrix`.
   - MCP: kept **32 default core tools unchanged**; added `export` toolset (`export.targets`, `export.build`, `export.verify`) → **81 total** across 17 toolsets.
   - Regenerated `docs/for-ai/zulvox-for-ai.md` (`SHA-256: F6B6CCD8...C913`, idempotent).

## Verification Summary

| Gate | Result |
| :--- | :--- |
| `cargo fmt --all -- --check` | PASS (exit 0) |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS (0 warnings, 22 crates) |
| `cargo build --workspace` | PASS (exit 0) |
| `cargo test --workspace --no-fail-fast` | PASS — **156 passed / 0 failed / 0 ignored** (71 suites) |
| `cargo check --offline -p zulvox-player --no-default-features` | PASS (0 warnings) |
| `cargo build --release --offline -p zulvox-player` | PASS (26,137,088 B) |
| `zulvox docgen` idempotency | PASS (`F6B6CCD819B291C4BA331610296468E5C485E661716D43E48274A8769115C913`) |
| WSL Linux offline ELF probe | Skipped cleanly (`hex` uncached offline in WSL); portable Linux `.zpak` bundles verified |
| Release `export-matrix` (`windows,linux,web` × 9 benchmarks) | PASS — **27/27 passed, 0 failed** |
| Golden digest parity (release `.exe` vs M1–M7 golden/debug) | `key-door-3d` (`5b9b443d...`), `key-door-2d` (`a826dca5...`), `tilemap-2d` (`f7690764...`), `platformer-hud-2d` (`e85a4094...`) EXACT; all 5 remaining benchmarks EXACT debug-vs-release match |
| Offscreen screenshots (`1280×720`, `0 B` stderr) | `exported-sanctum-release.png` (261,095 B, from standalone `.exe`), `editor-sanctum-3d-m8.png` (348,276 B, pill clears HUD) |
| Standalone release DX12 Play Window smoke | `shader-sanctum-3d.exe --window --present-mode mailbox --max-render-frames 15`: exit `0`, `0 B` stdout, `0 B` stderr |
