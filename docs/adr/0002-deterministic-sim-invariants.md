# ADR-0002: Deterministic Simulation Decoupled from Unlocked Rendering

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
AI agents debugging games need reproducible replays, noise-free before/after diffs, and exact snapshot/restore. At the same time, human players expect unlocked, high-refresh-rate rendering (60, 120, 144, 240+ FPS) — not a hard 60 FPS lock.

## Decision
1. **Configurable Fixed Simulation Tick:** Every project (`physics.tickRate`) and scene (`meta.tickRate`) chooses its own deterministic simulation tick rate in `1..=240` Hz (default `60` Hz).
2. **Unlocked Interpolated Rendering (M3+):** Rendering runs independently at any refresh rate (`presentMode: vsync | mailbox | immediate`, optional `fpsCap`). `EntityState` stores both `prev_transform` and `transform` from M1 so the renderer smoothly interpolates between ticks using the accumulator fraction `alpha`.
3. **Strict Determinism Rules:**
   - Ordered containers (`BTreeMap`, `BTreeSet`, sorted `Vec`) everywhere in simulation and physics.
   - `rapier3d` and `rapier2d` compiled with `enhanced-determinism` and `serde-serialize`.
   - Seeded ChaCha8 RNG derived from `(world_seed, stream_id, tick, draw_index)`.
   - Wall-clock time never enters simulation; scripts (M2) see simulation tick time only.
   - Non-finite floats are scrubbed and counted; `-0.0` is canonicalized to `+0.0` before hashing.
   - `StateDigest` computes SHA-256 per subsystem (`overall`, `transforms`, `physics`, `goals`, `scripts`).

## Consequences
- Identical inputs and seeds produce bit-identical simulation digests across headless workers (running as fast as CPU allows) and windowed play sessions at any monitor refresh rate.
- The core is naturally rollback-ready for post-1.0 multiplayer without rewrites.
