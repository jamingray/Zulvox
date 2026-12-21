# ADR-0001: Purpose-Built Modular Rust Core

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
Zulvox is an AI-first game engine whose core requirements are strict cross-run determinism, fast zero-GPU headless workers, full snapshot/restore, custom perception buffers (Entity ID + Depth), and a unified contract shared across runtime, critic, Query API, and MCP server.

## Decision
Build Zulvox as a **purpose-built modular Rust 2024 Cargo workspace** (custom deterministic `World` + `wgpu` + `rapier3d`/`rapier2d` + `gltf` + `winit`/`egui` + `rmcp` + `axum`) rather than building on top of full Bevy.

## Consequences
- **Pros:** Complete control over deterministic entity ordering, snapshot boundaries, headless zero-GPU execution, custom render/inspection passes, and API stability (no upstream engine churn).
- **Cons:** More upfront renderer and asset-loader plumbing in M3 compared to adopting Bevy, mitigated by clean modular crate boundaries and targeting an Indie/AA Standard renderer first.
