# Milestone 2 (`v0.2.0`) — TypeScript → QuickJS Scripting, Build Gate & Hot Reload

## Deliverables
- `tools/ts/`: local `typescript` tooling for strict `tsc --noEmit` checking against generated `@zulvox/api` declarations (ES2020 lib only, zero DOM/Node globals).
- `crates/zulvox-physics`: collider enable/sensor toggles, linear velocity & impulse setters, `overlaps`, and enabled-collider filtering in `move_character`, `raycast`, and `active_contacts`.
- `crates/zulvox-sim`: `ScriptEngine` hook trait, deterministic RNG `next_f64`, targeted events (`emitTo`), reliable sensor enter/exit diffing, entity visibility/collider/spawn/despawn mutations, `script_logs`/`script_errors`, `WorldSnapshot` restore hook, and `verify_replay_world`.
- `crates/zulvox-script`:
  - `api_dts`: canonical `@zulvox/api` TypeScript declaration source (`zulvox-api.d.ts`).
  - `transpile`: Oxc TS → ES2020 JS transpiler with static sandbox import & global allowlisting (`ZSC_FORBIDDEN_IMPORT`, `ZSC_FORBIDDEN_GLOBAL`).
  - `typecheck`: strict `tsc+oxc` project checker writing `.zulvox/types/zulvox-api.d.ts` and `.zulvox/tsconfig.check.json`.
  - `vm`: sandboxed embedded QuickJS (`rquickjs`) runtime with deterministic `Math.random`/`Date.now`/`performance.now`, memory & interrupt budgets, custom ES module loader, batch `updateAll`, `Float32Array`/`Int32Array` bulk queries (`positions`, `nearestMany`, `raycastMany`), `emitTo`, error isolation per module, and state-preserving hot reload.
- `crates/zulvox-workspace`, `crates/zulvox-query`, `crates/zulvox-runtime`, `crates/zulvox-contract`, `crates/zulvox-mcp`:
  - Revisioned script read/write/revert in `.zulvox/`.
  - Query API routes: `POST /live/reload/module`, `GET /scripts`, `GET /scripts/logs`.
  - CLI `zulvox build` typecheck gate and script-aware `zulvox run` / `zulvox replay verify`.
  - `zulvox-mcp`: 32 default core tools (`script.read`, `script.write`, `script.check`, `play.reload_module`) + optional `scripts` toolset (`script.list`, `script.logs`, `script.stats`) + resource `zulvox://docs/api.d.ts`.
- Benchmarks: `benchmarks/key-door-3d` and `benchmarks/key-door-2d` (each with `blocked` and `solve` self-tests).

## Exit Gate
- `benchmarks/key-door-3d` and `benchmarks/key-door-2d` pass `zulvox build --require-tsc --json` with `engine: "tsc+oxc"`.
- Invalid TypeScript (type mismatch, readonly mutation, forbidden global/import) rejected with structured diagnostics.
- Deterministic script runs (`Math.random`, `Date.now`, `performance.now`, `ctx.state`), mid-puzzle snapshot/restore equivalence, and non-60 Hz (120 Hz) determinism.
- Infinite loop and memory bomb sandbox isolation without affecting healthy modules.
- 200-entity `updateAll` batch with `positions`, `nearestMany`, `raycastMany` runs in 1 call/tick.
- State-preserving hot reload (and safe rejection of broken source).
- Both 3D and 2D Key-and-Door benchmarks pass `blocked`, `solve`, and `replay verify`; all 4 M1 benchmarks still pass.
- `zulvox-mcp` stdio E2E passes for both M1 and M2 scripted flows.
- `cargo fmt`, `clippy -D warnings`, `cargo test --workspace` pass with 0 warnings; tag `v0.2.0`.
