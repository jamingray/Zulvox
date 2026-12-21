# Zulvox Contract Stability Guarantee (`v1.0.0`)

This document is the authoritative compatibility contract for **Zulvox `v1.0.0`**.

## Versioning & Compatibility Promise

- **Semantic Versioning:** Zulvox follows SemVer (`MAJOR.MINOR.PATCH`). Breaking changes to any frozen contract surface require a major version bump (`2.0.0`).
- **Schema Version:** Project, scene, prefab, save-slot, settings, strings catalog, and asset-gen hook documents lock **`schemaVersion: 1`**. Additive optional fields may be introduced in `1.x` releases only when legacy `v1.0.0` documents continue to parse and round-trip cleanly.
- **Strict Parsing:** Canonical documents enforce `deny_unknown_fields` and camelCase JSON keys so malformed agent or tool output fails fast with actionable rule diagnostics (`schema-shape`).
- **Backward Compatibility:** Existing `v1.0.0` projects, scenes, scripts, prefabs, and `.zpak` bundles remain loadable across all `1.x` releases.

## Frozen Schemas (`schemaVersion: 1`)

The following canonical Rust types in `zulvox-contract` define the frozen JSON Schemas captured in `docs/contract/v1.0.0-freeze.json`:

| Schema Name | File / Purpose |
| --- | --- |
| `ProjectManifest` | `zulvox.project.json` — project metadata, kind (`3d`/`2d`/`hybrid`), startup scene, physics/render/window/input configs. |
| `SceneDocument` | `*.scene.json` — scene metadata, asset declarations, entity hierarchy, components, and optional `ui` tree. |
| `PrefabDocument` | `*.prefab.json` — reusable entity subtrees with ID prefixing, transform offsets, target remapping, and overrides. |
| `SaveSlotDocument` | Persistent gameplay save slots with deterministic state fields and canonical SHA-256 `checksum`. |
| `SettingsDocument` | Persistent user settings (`audioMaster`, `audioMuted`, `presentMode`, `fpsCap`, `width`, `height`, `locale`, `custom`). |
| `StringsCatalog` | Locale-keyed localization dictionaries (`entries`) with fallback chain `active -> en -> scene.meta.strings -> key`. |
| `UiDocument` | Declarative flexbox UI tree IR (`container`, `panel`, `text`, `button`, `badge`, `progress-bar`, `image`, `spacer`). |
| `AssetGenHooksConfig` | `.zulvox/asset-gen.json` — opt-in asset-generation hook policy and external provider declarations. |

Also frozen as part of the `v1.0.0` snapshot:
- Built-in asset identifiers (`BUILTIN_ASSETS`).
- Canonical component kind names (`list_components()`).
- Validation rule codes (`all_rules()`).

## Coordinate System & Units

- **3D Space:** Right-handed Cartesian coordinates — **`+X` right, `+Y` up, `-Z` forward**.
- **2D Space:** Planar `XY` (`+X` right, `+Y` up) with `Z` sort depth and `pixelsPerUnit` mapping.
- **Units:** Metres for distances/extents, seconds for time, kilograms for mass, **radians** for angles (unless a field name explicitly ends in `Deg`).
- **Transforms:** Positions are `[x, y, z]` arrays; rotations are unit quaternions `[x, y, z, w]`. Non-finite values are scrubbed and `-0.0` is canonicalized to `+0.0`.

## Determinism & `StateDigest` Guarantees

- **Decoupled Tick Rate:** Simulation steps on a fixed configurable `tickRate` in **`1..=240` Hz** (default `60` Hz), completely decoupled from unlocked rendering FPS (`prev_transform` -> `transform` interpolation).
- **Bit-Exact Reproducibility:** Given identical project assets, initial scene, `seed`, and input stream, headless simulation produces identical `StateDigest` values across ticks.
- **Side-Effect Isolation:** Rendering, spatial audio playback (`AudioCue`), particle VFX (`zulvox-vfx`), and profiler sampling stay strictly outside `StateDigest` hashing.
- **Sandboxed Scripting:** QuickJS gameplay scripts run with ChaCha8-seeded `Math.random()`, simulation-time `Date.now()` / `performance.now()`, strict execution/heap budgets, and zero DOM/Node globals.
- **Canonical Checksums:** `SaveSlotDocument.checksum` and `ContractFreezeSnapshot.contractSha256` compute lowercase hex SHA-256 over recursively key-sorted canonical JSON.

## Query API `v1.0.0` & MCP `2025-03-26`

- **Query API (`1.0.0`):** HTTP/WebSocket inspection endpoints (`/frame.png`, `/render`, `/inspect`, `/cameras`, `/camera/project`, `/camera/ray`, `/live/reload/module`, etc.) remain backward compatible across `1.x`.
- **MCP Protocol (`2025-03-26`):** `zulvox-mcp` supports both **stdio** transport and **Streamable HTTP** transport (`zulvox-mcp serve --http`). Progressive toolset activation keeps the default tool footprint lean while keeping core and enabled tool names/schemas compatible across `1.x`.
- **Client Setup:** `zulvox-mcp install` writes standard MCP client configurations targeting the frozen server interface.

## External Asset-Generation Hook Safety Policy

- **Disabled by Default:** `AssetGenHooksConfig::default()` sets `enabled: false`, `allowExternalCommands: false`, and `providers: []`.
- **Explicit Opt-In:** External provider commands declared in `.zulvox/asset-gen.json` are never executed unless both `enabled` and `allowExternalCommands` are explicitly set to `true` and the matching provider sets `enabled: true`.
- **Violation Diagnostic:** Invoking an external asset-generation hook while disabled fails deterministically with error rule **`asset-gen-disabled`**.
- **Safe Local Fallback:** The built-in **`procgen-local`** provider (`DEFAULT_PROCGEN_PROVIDER_ID`) produces deterministic local procedural assets without spawning external processes.

## Verification

Verify the workspace contract against the frozen `v1.0.0` snapshot at any time:

```powershell
zulvox contract-freeze --check docs/contract/v1.0.0-freeze.json
```

Any unintended change to `schemaVersion`, `queryApiVersion`, `mcpProtocolVersion`, built-in assets, component kinds, rule codes, any of the 8 frozen JSON schemas, or `contractSha256` fails the check.
