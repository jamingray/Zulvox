# ADR-0003: TypeScript Gameplay Scripting via Embedded QuickJS

- **Status:** Accepted (Implemented in M2)
- **Date:** 2026-12-21

## Context
AI coding assistants write TypeScript with significantly higher accuracy than niche scripting languages or untyped DSLs. Static typechecking catches API misuse before launching any runtime worker.

## Decision
In Milestone 2, embed **QuickJS** (`rquickjs`) inside `crates/zulvox-script`. Game behaviours are authored in TypeScript, strictly typechecked against generated `@zulvox/api` declarations (ES2020 lib only — zero DOM/Node globals), transpiled, and executed in a sandboxed VM with:
- Deterministic `Math.random`, `Date.now()`, and `performance.now()` backed by sim RNG/clock.
- Per-tick work/fuel interrupt budgets and heap limits.
- JSON-serializable `ctx.state` included in `WorldSnapshot` and `StateDigest`.
- Batch `updateAll(ctx, dt, batch)` and typed-array bulk queries (`positions`, `nearestMany`, `raycastMany`) to minimize FFI overhead.
- State-preserving hot reload (`POST /live/reload/module`).

## Consequences
- Very high first-shot code quality from frontier LLMs, safe sandboxing, and zero native Rust recompilation during gameplay iteration.
