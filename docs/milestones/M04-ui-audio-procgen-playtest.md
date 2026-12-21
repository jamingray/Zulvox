# Milestone 4 (`v0.4.0`) — Canonical UI Tree IR, Spatial Audio, Procgen & Automated Playtester

## Deliverables
- `crates/zulvox-contract`: added `UiDocument`, `UiNode`, `UiNodeKind`, `UiStyle`, optional backwards-compatible `SceneDocument.ui`, 8 `ui-*` static rules (4 Error, 4 Warning), 5 `playtest-*` rules (5 Error), and updated `render_for_ai_markdown()` (`docs/for-ai/zulvox-for-ai.md`).
- `crates/zulvox-sim`: added `AudioCue`, unhashed `pending_audio_cues` queue (`play_sound`, `drain_audio_cues`, `"audio-play"` event forwarding), and `World::ui_bindings()` (`tick`, `tickRate`, `goalsReached`, `goalsTotal`, `paused`, `space`, `state.<entityId>.<key>`). Existing M1/M2/M3 `StateDigest` hashing bytes remain unchanged.
- `crates/zulvox-ui` & `crates/zulvox-critic::ui_critic`: GPU-free `taffy 0.17` flexbox layout engine, deterministic text measurement, `text_key` + `{binding}` interpolation, `hit_test_ui`, hex RGBA parser, WCAG 2.1 contrast checker, 8-rule `audit_ui_layout` across `DEFAULT_VIEWPORTS` (`1280×720`, `1920×1080`, `800×600`), and `validate_ui` / `validate_scene_ui`.
- `crates/zulvox-audio`: GPU-free WAV PCM16 encoder & PCM16/IEEE-float32 decoder, ChaCha8-seeded `SynthSpec` synthesizer with 9 deterministic presets and SHA-256 `SynthReport`, 48 kHz spatial stereo mixer (`BTreeMap` voices, distance attenuation, equal-power panning), `NullAudioBackend`, and `CpalAudioBackend` (`cpal 0.18` with `new_or_null()` fallback).
- `crates/zulvox-procgen`: deterministic ChaCha8-seeded glTF 2.0 `.glb` mesh generator (9 watertight outward-wound grounded kinds: `arch`, `pillar`, `stairs`, `crate`, `key`, `pedestal`, `tree`, `crystal`, `ramp`), RGBA `.png` texture/sprite/tileset generator (9 kinds: `brick-tileset`, `dungeon-tileset`, `grass-tileset`, `sprite-hero`, `sprite-key`, `sprite-door`, `sprite-flag`, `checker`, `noise`), and 3D/2D room layout generator (`generate_room`).
- `crates/zulvox-playtest`: generic deterministic goal-seeking headless playtester (`PlaytestConfig`, `PlaytestReport`, `run_playtest`) with raycast/stall key+pickup detours, bounded unstuck maneuvers, 0-goal smoke cap, and `playtest-*` findings.
- `crates/zulvox-query` & `crates/zulvox-render`: GPU-free `GET /ui/layout`, `POST /ui/click`, and `GET /audio` endpoints; SDF rounded/bordered alpha-blended `UiPass` overlay with embedded 8×12 ASCII bitmap font atlas (`LoadOp::Load`, no depth test); hover/pressed tints, window click hit-testing (`ui-toggle-pause`, `ui-reset`), and `CpalAudioBackend::new_or_null()` cue/autoplay playback in `window.rs`.
- `crates/zulvox-workspace`, `crates/zulvox-runtime`, & `crates/zulvox-mcp`: revisioned `read_ui`/`write_ui`, `write_binary_asset`/`list_assets`; CLI commands `ui-check`, `playtest`, `synth`, `procgen mesh|texture|room`; **32 default core MCP tools unchanged**, plus 4 new on-demand toolsets (`ui`[3], `audio`[3], `procgen`[3], `critic`[2]) bringing total to **51 tools** when all 7 toolsets (`replay`, `scripts`, `view`, `ui`, `audio`, `procgen`, `critic`) are enabled.
- Showcase benchmarks with generated procedural `.glb`/`.png`/`.wav` assets:
  - `benchmarks/dungeon-hud-3d` (3D sanctum with archway, 4 pillars, key, pedestal + crystal, warm/cool lighting, audio cues, high-contrast HUD)
  - `benchmarks/platformer-hud-2d` (2D pixel-snapped orthographic tilemap with hero/key/door/flag sprites, audio cues, high-contrast HUD)

## Exit Gate
Recorded from the Phase D1 verification run (swarm board `#19`):
- `cargo fmt --all -- --check`: exit 0.
- `cargo clippy --workspace --all-targets -- -D warnings`: exit 0 (0 errors, 0 warnings across all 14 crates).
- `cargo build --workspace`: exit 0.
- `cargo test --workspace`: **61 passed, 0 failed, 0 ignored** (0 doc-tests) — `zulvox-audio` 6/6, `zulvox-contract` 5/5, `zulvox-critic` 11/11 (9 static + 2 UI), `zulvox-mcp` 4/4, `zulvox-physics` 2/2, `zulvox-playtest` 3/3, `zulvox-procgen` 4/4, `zulvox-query` 3/3, `zulvox-render` 7/7, `zulvox-runtime` 2/2, `zulvox-script` 5/5, `zulvox-sim` 3/3, `zulvox-ui` 6/6, `zulvox-workspace` 0/0.
- `zulvox docgen --out docs/for-ai/zulvox-for-ai.md`: exit 0.
- M4 showcase benchmarks (`validate`, `build --require-tsc`, `ui-check`, `playtest --seed 7` all exit 0 with 0 errors, 0 warnings, 0 `scriptErrors`):
  - `dungeon-hud-3d`: 122 ticks, 1/1 goals (`exit`), pickup `key_item`, digest `971a576ae46f72990db16337f6fc433165d566b48af0ad4ec3a51f312118e064`.
  - `platformer-hud-2d`: 108 ticks, 1/1 goals (`exit`), pickup `key_item`, digest `e85a4094a7e03fd937e2a3b65d4932e869bebdf1cb40c6a51f7445998ee209ef`.
- M2/M3 `StateDigest` regressions (exact match):
  - `key-door-3d` (`solve`, 160f): `5b9b443d7b2b6193bc567607f4b7cd38df4c4de99dda51d39f4c23b8df439580`.
  - `key-door-2d` (`solve`, 155f): `a826dca59e2c496553498de6465a4b8328d3162b2869d3e3371f882132839ff2`.
  - `tilemap-2d` (`smoke`, 60f): `f76907647e936ceb09a31e8189a27b80eef1a520022b3145c88f22e6d6e877bc`.
- Offscreen `1280×720` screenshots visually approved: `dungeon-hud-3d.png` and `platformer-hud-2d.png`.
- Native DX12 window smoke tests (`--window --present-mode mailbox --max-render-frames 15`) exited 0 cleanly with empty stdout/stderr (zero Vulkan overlay spam) for both `dungeon-hud-3d` and `platformer-hud-2d`; tag `v0.4.0`.
