# Milestone 0 (`v0.0.1`) — Foundations, Governance & Canonical Contract

## Deliverables
- Git repository, dual `MIT OR Apache-2.0` licenses, `.gitignore`, `README.md`.
- Living governance docs: `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, ADRs `0001`–`0005`.
- `crates/zulvox-contract`: single source of truth for `ProjectManifest`, `SceneDocument`, interleaved 3D + 2D components, RFC 6902 patch/inverse-patch engine, rule metadata, explain lookup, and 4 starter templates (`3d-starter`, `2d-starter`, `3d-empty`, `2d-empty`).
- `crates/zulvox-critic`: 29 deterministic static validation rules.
- `crates/zulvox-runtime`: `zulvox` CLI (`project init`, `validate`, `docgen`).

## Exit Gate
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace` (positive + negative fixture tests for every static rule, schema round-trips, patch/inverse-patch reversibility).
- `zulvox project init` + `zulvox validate --json` succeed for `3d-starter` and `2d-starter`.
- `zulvox docgen` generates `docs/for-ai/zulvox-for-ai.md` idempotently.
- Tagged `v0.0.1`.
