# Milestone 9 (`v1.0.0`) — Contract Freeze, Streamable HTTP MCP, `zulvox-mcp install`, Opt-In Asset-Gen Hooks & Flagship Showcase Games

**Status:** Complete & Tagged (`v1.0.0` GA)
**Crates:** 22 workspace crates (zero warnings)
**Tests:** 167 passed, 0 failed, 0 ignored (75 targets)
**MCP Surface:** 32 default core tools (unchanged) / 84 total across 18 on-demand toolsets (stdio + Streamable HTTP `2025-03-26`)
**Contract Freeze SHA-256:** `47a0d1c3fb0c7198dfa0325fe7e3d15da3ba7ea04f5965fb968d84fa4a952540`

## Deliverables

1. **Contract Freeze (`v1.0.0`, `schemaVersion: 1`)**
   - Bumped workspace version to `1.0.0` across all 22 crates.
   - Added `crates/zulvox-contract/src/freeze.rs` (`ContractFreezeSnapshot`, `build_contract_freeze_snapshot`, `contract_freeze_sha256`), `docs/CONTRACT_V1.md`, and canonical frozen snapshot `docs/contract/v1.0.0-freeze.json` (7 built-in assets, 18 component kinds, 55 rule codes, 8 JSON schemas).
   - Added `zulvox contract-freeze [--out] [--check] [--json]`, verified idempotent (`diffs: []`).

2. **Streamable HTTP MCP (`2025-03-26`) & `zulvox-mcp install`**
   - Refactored `ZulvoxMcpServer` request handlers to be shared identically across `stdio` and Streamable HTTP (`crates/zulvox-mcp/src/http.rs`): loopback-only bind default (`NonLoopbackBind` guard), `Host`/`Origin` validation, multi-session `Mcp-Session-Id` lifecycle, `GET /health`, `POST /mcp` (JSON + SSE negotiation), `GET /mcp` SSE keep-alive, `DELETE /mcp` cleanup.
   - Added `zulvox-mcp install` (`crates/zulvox-mcp/src/install.rs`) with non-destructive atomic JSON merge into `mcpServers.zulvox` for `antigravity`, `claude`, `cursor`, `codex`, or `all` (`stdio` or `http` transport, `--dry-run`, idempotent).
   - Authored and embedded canonical Antigravity skill `docs/skills/zulvox/SKILL.md` (`include_str!`), installed alongside `mcp_config.json` for `antigravity`.

3. **Opt-In Asset-Gen Hooks (`asset_gen`)**
   - Defined `AssetGenHooksConfig` (disabled by default: `enabled: false, allowExternalCommands: false`), `AssetGenProviderConfig`, `AssetGenRequest`, `AssetGenResult`, and `asset-gen-disabled` (`1.0.0`) rule.
   - Implemented `Workspace::{read_asset_gen_config, write_asset_gen_config, run_asset_gen_hook}` (`crates/zulvox-workspace/src/asset_gen.rs`): zero-network deterministic `procgen-local` fallback for `mesh`, `texture`, `audio`, and `shader` (validated via `naga`), traversal guards, and opt-in timeout-enforced external command execution with stdin JSON and SHA-256 verification.
   - Added CLI (`zulvox assets hooks`, `zulvox assets generate`) and MCP `asset_gen` toolset (`assets.hooks_status`, `assets.hooks_configure`, `assets.generate`) — keeping **32 default core tools unchanged**, **84 total** across 18 toolsets.

4. **Two Flagship Showcase Games**
   - **`games/citadel-of-sparks-3d/`** — 3D action-adventure/puzzle platformer exercising heightfield terrain, rigged `hero.glb` + patrolling `guardian.glb` (`navAgent` + `animator`), 2 custom WGSL shaders (`spark_core`, `citadel_runes`), 4× instantiated `spark_beacon.prefab.json`, TypeScript `scripts/citadel.ts` (relic pickup → gate unlock + VFX + SFX → spire goal), `@zulvox/ui` `ui/hud.{tsx,css}`, `en`/`es` strings, `feel`, `profile --why`, `selftest solve` (186f), `playtest --seed 7` (95t).
   - **`games/neon-courier-2d/`** — 2D pixel-art top-down stealth heist exercising crisp pixel-snapped tilemap & sprites, 2 patrolling 2D `navAgent` security drones, 4× instantiated `neon_pylon.prefab.json`, TypeScript `scripts/courier.ts` (keycard pickup → laser barrier unlock + VFX + SFX → extraction goal), `@zulvox/ui` `ui/hud.{tsx,css}`, `en`/`es` strings, `profile --why`, `selftest solve` (192f), `playtest --seed 11` (111t).

## Verification Summary

| Gate | Result |
| :--- | :--- |
| `cargo fmt --all -- --check` | PASS (exit 0) |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS (exit 0, 0 warnings across 22 crates) |
| `cargo build --workspace` | PASS (exit 0) |
| `cargo test --workspace --no-fail-fast` | PASS — **167 passed / 0 failed / 0 ignored** (75 targets) |
| `cargo check --offline -p zulvox-player --no-default-features` | PASS (0 warnings) |
| Release binaries | `zulvox.exe` `34,162,688` B, `zulvox-mcp.exe` `31,109,632` B, `zulvox-player.exe` `26,146,816` B |
| `docgen` idempotency | PASS (`docs/for-ai/zulvox-for-ai.md`, SHA-256 `60917dcb...d17f`) |
| `contract-freeze --check` | PASS (`47a0d1c3fb0c7198dfa0325fe7e3d15da3ba7ea04f5965fb968d84fa4a952540`, `diffs: []`) |
| `zulvox-mcp install --client antigravity --dry-run --json` | PASS (home config untouched) |
| `citadel-of-sparks-3d` release `.exe` + Web/WASM | `26,653,101` B `.exe` (`--verify-pak`, `solve` `5517842e...`, `playtest --seed 7` `a6f45931...`, `flagship-citadel-3d.png` 258,313 B, DX12 window smoke `0 B` stderr); Web `989,975` B (`export-verify` OK) |
| `neon-courier-2d` release `.exe` + Web/WASM | `26,413,463` B `.exe` (`--verify-pak`, `solve` `3ce1b649...`, `playtest --seed 11` `08681f77...`, `flagship-neon-courier-2d.png` 150,736 B, DX12 window smoke `0 B` stderr); Web `517,142` B (`export-verify` OK) |
| M2–M6 regression digests | `key-door-3d` (`5b9b443d...`), `key-door-2d` (`a826dca5...`), `tilemap-2d` (`f7690764...`), `platformer-hud-2d` (`e85a4094...`) — **4/4 EXACT** |

## Post-1.0 Known Limitations & Backlog
Tracked in [docs/ROADMAP.md](../ROADMAP.md#known-limitations--post-10-backlog) (forward PBR limits, Web Canvas vs. WebGPU/WebGL2 parity, Supervisor Editor vs. full visual IDE, external asset format support, cross-OS native compilation, and multiplayer/split-screen).
