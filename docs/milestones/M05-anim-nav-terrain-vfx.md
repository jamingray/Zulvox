# Milestone 5 (`v0.5.0`) — Skeletal Animation & Feel Probes, 3D/2D Navigation & NPCs, Heightfield Terrain & Deterministic VFX

## Deliverables
- **M4 visual polish**:
  - `crates/zulvox-render/src/ui_pass.rs`: fixed the `|` (`0x7C`) bitmap glyph in `FONT_8X8` so row 3 is solid (`0x18`), eliminating the broken vertical bar in HUD badges (e.g., `Seed 7 | 60 Hz`).
  - `benchmarks/dungeon-hud-3d/scenes/main.scene.json`: raised ambient light (`#475569`, intensity `0.62`) and added `east_fill_light` (`#94a3b8`, intensity `2.2`, range `14.0`) to brighten the east wall.
- `crates/zulvox-contract` & `crates/zulvox-critic`: added `terrain`, `navAgent`, `animator`, and `vfx` component schemas, 5 `0.5.0` validation rules (`terrain-invalid`, `nav-agent-invalid`, `animator-invalid`, `vfx-invalid`, `feel-jump-unreachable`), explain registry entries, positive/negative static rule tests, and regenerated `docs/for-ai/zulvox-for-ai.md`.
- `crates/zulvox-anim`: glTF/GLB skin and animation clip loader (`load_skinned_gltf`, `load_skinned_glb_bytes`, `is_skinned_gltf`), deterministic pose evaluation and blending (`evaluate_clip`, `evaluate_animator`, `blend_poses`, `rest_pose`, `skin_mesh_vertices`), and procedural rigged humanoid generator (`hero` and `guardian` presets with `idle`, `walk`, and `jump` clips).
- `crates/zulvox-nav`: deterministic grid/terrain-aware A* pathfinding (`NavGrid`, `find_path`, `smooth_path`, diagonal-pinch prevention, nearest-walkable snapping) and steering agents (`compute_agent_steering` for `patrol` wrapping and `chase` aggro/stop-distance behavior).
- `crates/zulvox-terrain`: deterministic heightfield terrain sculpting (`HeightfieldGrid`, `evaluate_terrain` across all 7 terrain ops) with bilinear height/normal/slope sampling and vertex-colored mesh generation (`build_terrain_mesh`).
- `crates/zulvox-vfx`: deterministic particle emitter simulation (`VfxSystem`, 7 built-in presets, `trigger_burst`, camera-aligned billboard quad generation, snapshot/restore determinism).
- `crates/zulvox-physics` & `crates/zulvox-sim`: heightfield terrain collider integration in Rapier 3D (`dim3.rs`), terrain height sampling & offset walking, `navAgent` patrol/chase & lazy A* path updates, `animator` auto-locomotion (`idle`/`walk`/`jump`), and `vfx` stepping/burst events with snapshot/restore while preserving exact M2/M3/M4 legacy digests.
- `crates/zulvox-playtest`: deterministic character-feel probe (`measure_character_feel` reporting jump height, airtime, acceleration to 90% speed, stopping distance, turn reversal, grounding, and `feel-jump-unreachable` findings) plus A* maze and sculpted-terrain playtest integration.
- `crates/zulvox-query` & `crates/zulvox-render`: GPU-free Query API routes `GET /nav/path`, `GET /terrain/height`, `GET /vfx`, and `GET /anim/{id}`; cached `Component::Terrain` PBR + `/inspect` picking (`terrain:{eid}:{hash}`), per-entity skinned glTF animation updates, and camera-facing `__vfx_particles` billboard rendering in the alpha-blended sprite pass (excluded from `/inspect` ID/depth picking).
- `crates/zulvox-runtime` & `crates/zulvox-mcp`: CLI commands `feel`, `nav-path --from X,Y,Z --to X,Y,Z [--radius]`, and `procgen rigged-character <out.glb> [--style hero|guardian] [--seed]`; **32 default core MCP tools unchanged**, plus 4 new on-demand toolsets (`anim`[`anim.clips`, `critic.feel`], `nav`[`nav.path`, `nav.summary`], `terrain`[`terrain.sample`, `terrain.add_op`], `vfx`[`vfx.presets`, `vfx.burst`]) bringing total to **59 tools** across all 11 toolsets (`replay`, `scripts`, `view`, `ui`, `audio`, `procgen`, `critic`, `anim`, `nav`, `terrain`, `vfx`).
- Showcase benchmarks with procedurally generated assets:
  - `benchmarks/highland-quest-3d` (33×33 sculpted terrain with snow-capped NW/NE ridges, carved path, smooth + flattened plateaus, rigged hero & 2 patrolling guardians, shrine crystal/pedestal, flaming braziers with VFX, high-contrast HUD).
  - `benchmarks/patrol-maze-2d` (pixel-aligned 17×11 dungeon tilemap maze with matching `rect2d` baffles, `topdown2d` hero, 2 patrolling 2D `navAgent` guards, goal flag with magic/sparks VFX, high-contrast HUD).

## Exit Gate
Recorded from the Phase D1 verification run (swarm board `#41`):
- `cargo fmt --all` + `cargo fmt --all -- --check`: exit 0.
- `cargo clippy --workspace --all-targets -- -D warnings`: exit 0 (0 errors, 0 warnings across all 18 crates).
- `cargo build --workspace`: exit 0.
- `cargo test --workspace --no-fail-fast`: **104 passed, 0 failed, 0 ignored** (0 unit/doc-tests) — `zulvox-anim` 4/0, `zulvox-audio` 6/0, `zulvox-contract` 6/0, `zulvox-critic` 15/0 (13 static + 2 UI), `zulvox-mcp` 5/0, `zulvox-nav` 7/0, `zulvox-physics` 4/0 (`determinism_3d_2d` 2 + `terrain_collider` 2), `zulvox-playtest` 8/0 (`feel` 5 + `playtest` 3), `zulvox-procgen` 4/0, `zulvox-query` 4/0, `zulvox-render` 10/0, `zulvox-runtime` 2/0, `zulvox-script` 5/0, `zulvox-sim` 8/0 (`determinism_digest` 3 + `m5_sim` 5), `zulvox-terrain` 4/0, `zulvox-ui` 6/0, `zulvox-vfx` 6/0, `zulvox-workspace` 0/0.
- `zulvox docgen --out docs/for-ai/zulvox-for-ai.md`: exit 0.
- M4 polish & M5 showcase benchmarks (all exit 0, 0 errors, 0 warnings, 0 findings, 0 `scriptErrors`):
  - `dungeon-hud-3d`: `validate` ok, `ui-check` ok, `playtest --seed 7` ok (109 ticks, 1/1 goals `exit`, pickup `key_item`, digest `04f22318177ce2e267cc85ad06820a61bd3ebd439048b851ac1a4e67b3dc1286`).
  - `highland-quest-3d`: `validate` ok, `ui-check` ok, `feel` ok (jump `2.93m / 1.55s`, `6.50 m/s`, `groundedAtStart: true`), `nav-path --from 0,0.5,6 --to 0,1.5,-9` found (2 waypoints, `15.03m`, 31 raw cells, 36 expanded), `playtest --seed 42` ok (122 ticks, 1/1 goals `shrine`, digest `81fb9aae58ab72bd6671fd4694528014ec40fc8aa15e0788f65f9594a773c07c`).
  - `patrol-maze-2d`: `validate` ok, `ui-check` ok, `feel` ok (`6.00 m/s`), `nav-path --from -6,0,0 --to 6,0,0` found (7 waypoints, `17.14m`, 33 raw cells, 219 expanded), `playtest --seed 9` ok (149 ticks, 1/1 goals `exit`, digest `d65e32cc3c5cbdab96804a81976f2d392966dfc3edd487083707bcf94d391fde`).
- M2/M3/M4 `StateDigest` regressions (exact match):
  - `key-door-3d` (`solve`, 160f): `5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580`.
  - `key-door-2d` (`solve`, 155f): `a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2`.
  - `tilemap-2d` (`smoke`, 60f): `f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc`.
  - `platformer-hud-2d` (`playtest --seed 7`, 108t): `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef`.
- Offscreen `1280×720` screenshots visually approved: `dungeon-hud-3d-polished.png` (`--frames 1`, solid `|` glyph & brighter east wall), `highland-quest-3d.png` (`--frames 45`, sculpted terrain, snow-capped ridges, mid-stride guardians, brazier flames, HUD), and `patrol-maze-2d.png` (`--frames 45`, aligned brick tiles, moving guards, shimmering flag VFX, HUD).
- Native DX12 window smoke tests (`--window --present-mode mailbox --max-render-frames 15`) exited 0 cleanly with empty stdout/stderr (zero Vulkan overlay spam) for `highland-quest-3d`, `patrol-maze-2d`, and `dungeon-hud-3d`; tag `v0.5.0`.
