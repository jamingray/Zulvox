# ADR-0005: Interleaved 3D + 2D Unified Contract

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
Zulvox targets both 3D mesh games and 2D sprite/tilemap games without splitting into two separate engines or retrofitting 2D as an afterthought.

## Decision
Model both dimensions inside one canonical `zulvox-contract` schema from Milestone 1:
- `ProjectKind`: `"3d" | "2d" | "hybrid"` and `SceneSpace`: `"3d" | "2d"`.
- Shared entity envelope (`id`, `name`, `parent`, `tags`, `layer`, `transform: { position: [x,y,z], rotation: [x,y,z,w], scale: [x,y,z] }`).
- Unified typed components covering both 3D (`mesh`, `light`, `camera` perspective, `box|sphere|capsule|cylinder` colliders, `character3d`) and 2D (`sprite`, `tilemap`, `camera` ortho-2d with `pixelSnap`/`pixelsPerUnit`, `rect2d|circle2d|capsule2d` colliders, `character2d|topdown2d`).
- Static critic rule `collider-dimension-mismatch` and `controller-invalid` enforce consistency between `meta.space` and attached physics/controller components.
- `zulvox-physics` dispatches cleanly to `rapier3d` or `rapier2d` based on `scene.meta.space`.

## Consequences
- Every milestone tests and delivers both 3D and 2D capabilities on one shared core, UI, scripting, critic, and MCP surface.
