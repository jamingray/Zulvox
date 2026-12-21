use serde::Serialize;

use crate::components::BUILTIN_ASSETS;
use crate::rules::{RuleSeverity, all_rules};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ComponentFieldMeta {
    pub name: &'static str,
    pub field_type: &'static str,
    pub required: bool,
    pub default: &'static str,
    pub description: &'static str,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ComponentMeta {
    pub name: &'static str,
    pub space: &'static str,
    pub summary: &'static str,
    pub fields: &'static [ComponentFieldMeta],
    pub example_json: &'static str,
}

static COMPONENTS: &[ComponentMeta] = &[
    ComponentMeta {
        name: "camera",
        space: "3d|2d",
        summary: "Defines a perspective (3D) or orthographic (2D) camera. Exactly one camera per scene must set primary: true.",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "fixed|follow|first-person|third-person|orbit|ortho-2d",
                required: true,
                default: "—",
                description: "Camera rig behavior.",
            },
            ComponentFieldMeta {
                name: "projection",
                field_type: "perspective|orthographic",
                required: false,
                default: "perspective",
                description: "Projection mode.",
            },
            ComponentFieldMeta {
                name: "fov",
                field_type: "number",
                required: false,
                default: "60",
                description: "Vertical FOV in degrees (perspective).",
            },
            ComponentFieldMeta {
                name: "orthoSize",
                field_type: "number",
                required: false,
                default: "10",
                description: "Visible world height in metres (orthographic).",
            },
            ComponentFieldMeta {
                name: "pixelsPerUnit",
                field_type: "number",
                required: false,
                default: "16",
                description: "Pixels per metre for 2D crisp framing.",
            },
            ComponentFieldMeta {
                name: "pixelSnap",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Snap camera translation to pixel grid.",
            },
            ComponentFieldMeta {
                name: "primary",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Active main camera.",
            },
            ComponentFieldMeta {
                name: "target",
                field_type: "string",
                required: false,
                default: "null",
                description: "Entity ID to follow/look at.",
            },
            ComponentFieldMeta {
                name: "distance",
                field_type: "number",
                required: false,
                default: "null",
                description: "Follow/orbit arm length in metres.",
            },
            ComponentFieldMeta {
                name: "near",
                field_type: "number",
                required: false,
                default: "0.1",
                description: "Near clip plane in metres.",
            },
            ComponentFieldMeta {
                name: "far",
                field_type: "number",
                required: false,
                default: "1000",
                description: "Far clip plane in metres.",
            },
        ],
        example_json: r#"{"kind":"fixed","projection":"perspective","fov":60,"primary":true,"near":0.1,"far":500}"#,
    },
    ComponentMeta {
        name: "mesh",
        space: "3d",
        summary: "3D renderable mesh referencing a scene asset key or builtin primitive.",
        fields: &[
            ComponentFieldMeta {
                name: "asset",
                field_type: "string",
                required: true,
                default: "—",
                description: "Scene asset key or builtin:<name>.",
            },
            ComponentFieldMeta {
                name: "material",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional material asset key.",
            },
            ComponentFieldMeta {
                name: "color",
                field_type: "string",
                required: false,
                default: "null",
                description: "Hex tint color (e.g. #ff8844).",
            },
            ComponentFieldMeta {
                name: "castShadow",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Casts directional shadows.",
            },
            ComponentFieldMeta {
                name: "receiveShadow",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Receives shadows.",
            },
        ],
        example_json: r##"{"asset":"builtin:box","color":"#4ea8de","castShadow":true,"receiveShadow":true}"##,
    },
    ComponentMeta {
        name: "sprite",
        space: "2d",
        summary: "2D textured or solid-color quad sprite rendered on the XY plane.",
        fields: &[
            ComponentFieldMeta {
                name: "asset",
                field_type: "string",
                required: false,
                default: "null",
                description: "Texture asset key.",
            },
            ComponentFieldMeta {
                name: "color",
                field_type: "string",
                required: false,
                default: "null",
                description: "Hex tint color.",
            },
            ComponentFieldMeta {
                name: "size",
                field_type: "[number, number]",
                required: false,
                default: "[1, 1]",
                description: "World size in metres.",
            },
            ComponentFieldMeta {
                name: "pixelsPerUnit",
                field_type: "number",
                required: false,
                default: "null",
                description: "Override pixels-per-unit.",
            },
            ComponentFieldMeta {
                name: "anchor",
                field_type: "[number, number]",
                required: false,
                default: "[0.5, 0.5]",
                description: "Normalized pivot.",
            },
            ComponentFieldMeta {
                name: "sortLayer",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Draw sort layer.",
            },
            ComponentFieldMeta {
                name: "order",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Order within sort layer.",
            },
            ComponentFieldMeta {
                name: "flipX",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Mirror horizontally.",
            },
            ComponentFieldMeta {
                name: "flipY",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Mirror vertically.",
            },
            ComponentFieldMeta {
                name: "opacity",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Alpha opacity 0..1.",
            },
            ComponentFieldMeta {
                name: "visible",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Visibility toggle.",
            },
        ],
        example_json: r##"{"color":"#52b788","size":[1,1],"sortLayer":1,"order":0}"##,
    },
    ComponentMeta {
        name: "tilemap",
        space: "2d",
        summary: "2D grid tilemap referencing a tileset asset with ASCII legend layers.",
        fields: &[
            ComponentFieldMeta {
                name: "tileset",
                field_type: "string",
                required: true,
                default: "—",
                description: "Tileset asset key.",
            },
            ComponentFieldMeta {
                name: "cellSize",
                field_type: "[number, number]",
                required: false,
                default: "[1, 1]",
                description: "Cell size in metres.",
            },
            ComponentFieldMeta {
                name: "legend",
                field_type: "object",
                required: false,
                default: "{}",
                description: "Character -> tile index map.",
            },
            ComponentFieldMeta {
                name: "layers",
                field_type: "TilemapLayer[]",
                required: false,
                default: "[]",
                description: "Row strings and solid flag.",
            },
        ],
        example_json: "{\"tileset\":\"tiles\",\"cellSize\":[1,1],\"legend\":{\"#\":1},\"layers\":[{\"name\":\"ground\",\"sortLayer\":0,\"rows\":[\"####\"],\"solid\":true}]}",
    },
    ComponentMeta {
        name: "collider",
        space: "3d|2d",
        summary: "Physics collision or sensor shape. Must match meta.space (3D vs 2D shapes).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "box|sphere|capsule|cylinder|rect2d|circle2d|capsule2d|trimesh|heightfield",
                required: true,
                default: "—",
                description: "Collider geometry.",
            },
            ComponentFieldMeta {
                name: "size",
                field_type: "[number, number, number]",
                required: false,
                default: "null",
                description: "Full extents for box/rect2d.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "null",
                description: "Radius for sphere/circle2d/capsule/cylinder.",
            },
            ComponentFieldMeta {
                name: "height",
                field_type: "number",
                required: false,
                default: "null",
                description: "Total height for capsule/cylinder.",
            },
            ComponentFieldMeta {
                name: "center",
                field_type: "[number, number, number]",
                required: false,
                default: "[0, 0, 0]",
                description: "Local offset from entity origin.",
            },
            ComponentFieldMeta {
                name: "isTrigger",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Sensor volume (no solid push).",
            },
            ComponentFieldMeta {
                name: "friction",
                field_type: "number",
                required: false,
                default: "null",
                description: "Surface friction override.",
            },
            ComponentFieldMeta {
                name: "restitution",
                field_type: "number",
                required: false,
                default: "null",
                description: "Bounciness 0..1 override.",
            },
        ],
        example_json: r#"{"shape":"box","size":[1,1,1],"isTrigger":false}"#,
    },
    ComponentMeta {
        name: "rigidbody",
        space: "3d|2d",
        summary: "Physics simulation body (static, dynamic, or kinematic).",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "static|dynamic|kinematic",
                required: true,
                default: "—",
                description: "Body simulation mode.",
            },
            ComponentFieldMeta {
                name: "mass",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional explicit mass in kg.",
            },
            ComponentFieldMeta {
                name: "friction",
                field_type: "number",
                required: false,
                default: "null",
                description: "Default friction.",
            },
            ComponentFieldMeta {
                name: "restitution",
                field_type: "number",
                required: false,
                default: "null",
                description: "Default restitution.",
            },
            ComponentFieldMeta {
                name: "ccd",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Continuous collision detection.",
            },
            ComponentFieldMeta {
                name: "lockAxes",
                field_type: "LockAxes",
                required: false,
                default: "null",
                description: "Lock translation/rotation axes.",
            },
            ComponentFieldMeta {
                name: "gravityScale",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Gravity multiplier.",
            },
        ],
        example_json: r#"{"kind":"dynamic","mass":1.0,"restitution":0.2}"#,
    },
    ComponentMeta {
        name: "controller",
        space: "3d|2d",
        summary: "Deterministic character movement controller (3D, 2D platformer, or 2D top-down).",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "character3d|character2d|topdown2d",
                required: true,
                default: "—",
                description: "Controller mode matching meta.space.",
            },
            ComponentFieldMeta {
                name: "speed",
                field_type: "number",
                required: true,
                default: "—",
                description: "Horizontal movement speed (m/s).",
            },
            ComponentFieldMeta {
                name: "jump",
                field_type: "number",
                required: false,
                default: "0",
                description: "Jump impulse/speed (m/s).",
            },
            ComponentFieldMeta {
                name: "gravity",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional gravity magnitude override.",
            },
            ComponentFieldMeta {
                name: "maxFallSpeed",
                field_type: "number",
                required: false,
                default: "null",
                description: "Terminal fall speed (m/s).",
            },
            ComponentFieldMeta {
                name: "stepHeight",
                field_type: "number",
                required: false,
                default: "0.3",
                description: "Auto-step climb height (m).",
            },
            ComponentFieldMeta {
                name: "slopeLimitDeg",
                field_type: "number",
                required: false,
                default: "45",
                description: "Max walkable slope in degrees.",
            },
        ],
        example_json: r#"{"kind":"character3d","speed":6.0,"jump":7.0}"#,
    },
    ComponentMeta {
        name: "light",
        space: "3d",
        summary: "Scene light source (directional, point, or spot).",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "directional|point|spot",
                required: true,
                default: "—",
                description: "Light emitter type.",
            },
            ComponentFieldMeta {
                name: "color",
                field_type: "string",
                required: true,
                default: "—",
                description: "Hex color (e.g. #fff4e0).",
            },
            ComponentFieldMeta {
                name: "intensity",
                field_type: "number",
                required: true,
                default: "—",
                description: "Light intensity.",
            },
            ComponentFieldMeta {
                name: "range",
                field_type: "number",
                required: false,
                default: "null",
                description: "Attenuation range for point/spot.",
            },
            ComponentFieldMeta {
                name: "angleDeg",
                field_type: "number",
                required: false,
                default: "null",
                description: "Cone angle in degrees for spot lights.",
            },
            ComponentFieldMeta {
                name: "castShadow",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Shadow casting flag.",
            },
        ],
        example_json: r##"{"kind":"directional","color":"#fff6e5","intensity":2.5,"castShadow":true}"##,
    },
    ComponentMeta {
        name: "spawn",
        space: "3d|2d",
        summary: "Marks an entity spawn point (e.g. for: \"player\").",
        fields: &[ComponentFieldMeta {
            name: "for",
            field_type: "string",
            required: true,
            default: "—",
            description: "Actor role (\"player\", \"npc\", \"item\").",
        }],
        example_json: r#"{"for":"player"}"#,
    },
    ComponentMeta {
        name: "goal",
        space: "3d|2d",
        summary: "Objective marker tracked by GoalTracker and self-test/playtester.",
        fields: &[
            ComponentFieldMeta {
                name: "id",
                field_type: "string",
                required: true,
                default: "—",
                description: "Unique goal ID.",
            },
            ComponentFieldMeta {
                name: "labelKey",
                field_type: "string",
                required: true,
                default: "—",
                description: "Key in meta.strings.",
            },
            ComponentFieldMeta {
                name: "order",
                field_type: "integer",
                required: false,
                default: "null",
                description: "Optional strict sequence order 1..=n.",
            },
        ],
        example_json: r#"{"id":"finish","labelKey":"goal.finish","order":1}"#,
    },
    ComponentMeta {
        name: "trigger",
        space: "3d|2d",
        summary: "Emits a named event when overlapped by another body (requires collider with isTrigger: true).",
        fields: &[
            ComponentFieldMeta {
                name: "event",
                field_type: "string",
                required: true,
                default: "—",
                description: "Event name emitted on enter.",
            },
            ComponentFieldMeta {
                name: "once",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Fire only once per session.",
            },
        ],
        example_json: r#"{"event":"checkpoint-hit","once":true}"#,
    },
    ComponentMeta {
        name: "script",
        space: "3d|2d",
        summary: "Attaches a TypeScript/JavaScript behaviour module (executed in QuickJS from M2 onward).",
        fields: &[
            ComponentFieldMeta {
                name: "module",
                field_type: "string",
                required: true,
                default: "—",
                description: "Relative module path inside project.",
            },
            ComponentFieldMeta {
                name: "props",
                field_type: "object",
                required: false,
                default: "{}",
                description: "Typed configuration passed via ctx.props.",
            },
        ],
        example_json: r#"{"module":"scripts/door.ts","props":{"locked":true}}"#,
    },
    ComponentMeta {
        name: "audio",
        space: "3d|2d",
        summary: "Audio emitter component (active mixer in M4; validated now).",
        fields: &[
            ComponentFieldMeta {
                name: "asset",
                field_type: "string",
                required: true,
                default: "—",
                description: "Audio asset key.",
            },
            ComponentFieldMeta {
                name: "spatial",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "3D/2D distance attenuation.",
            },
            ComponentFieldMeta {
                name: "loop",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Loop playback.",
            },
            ComponentFieldMeta {
                name: "volume",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Linear volume.",
            },
            ComponentFieldMeta {
                name: "autoplay",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Start on scene load.",
            },
            ComponentFieldMeta {
                name: "range",
                field_type: "number",
                required: false,
                default: "null",
                description: "Max audible distance in metres.",
            },
        ],
        example_json: r#"{"asset":"sfx_jump","spatial":false,"loop":false,"volume":0.8}"#,
    },
    ComponentMeta {
        name: "hud",
        space: "3d|2d",
        summary: "Declarative HUD element binding (rendered in M4; string key validated now).",
        fields: &[
            ComponentFieldMeta {
                name: "element",
                field_type: "string",
                required: true,
                default: "—",
                description: "HUD widget identifier.",
            },
            ComponentFieldMeta {
                name: "textKey",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional key in meta.strings.",
            },
        ],
        example_json: r#"{"element":"objective","textKey":"hud.objective"}"#,
    },
];

pub fn list_components() -> &'static [ComponentMeta] {
    COMPONENTS
}

pub fn component_meta(name: &str) -> Option<&'static ComponentMeta> {
    COMPONENTS.iter().find(|c| c.name == name)
}

#[derive(Debug, Clone, Serialize)]
pub struct ExplainHit {
    pub kind: &'static str,
    pub id: &'static str,
    pub summary: &'static str,
}

/// Case-insensitive search across components, validation rules, and built-in assets.
pub fn search_explain(query: &str) -> Vec<ExplainHit> {
    let q = query.trim().to_ascii_lowercase();
    let mut hits = Vec::new();
    for c in COMPONENTS {
        if q.is_empty()
            || c.name.to_ascii_lowercase().contains(&q)
            || c.summary.to_ascii_lowercase().contains(&q)
            || c.fields
                .iter()
                .any(|f| f.name.to_ascii_lowercase().contains(&q))
        {
            hits.push(ExplainHit {
                kind: "component",
                id: c.name,
                summary: c.summary,
            });
        }
    }
    for r in all_rules() {
        if q.is_empty()
            || r.code.to_ascii_lowercase().contains(&q)
            || r.summary.to_ascii_lowercase().contains(&q)
            || r.remediation.to_ascii_lowercase().contains(&q)
        {
            hits.push(ExplainHit {
                kind: "rule",
                id: r.code,
                summary: r.summary,
            });
        }
    }
    for asset in BUILTIN_ASSETS {
        if q.is_empty() || asset.to_ascii_lowercase().contains(&q) {
            hits.push(ExplainHit {
                kind: "builtin-asset",
                id: asset,
                summary: "Built-in procedural primitive mesh/quad.",
            });
        }
    }
    hits
}

/// Generates the deterministic single-file AI reference (`docs/for-ai/zulvox-for-ai.md`).
pub fn render_for_ai_markdown() -> String {
    let mut out = String::new();
    out.push_str("# Zulvox for AI\n\n");
    out.push_str(&format!(
        "Auto-generated from `zulvox-contract` v{} (schema v{}, Query API v{}). Do not edit manually; run `zulvox docgen`.\n\n",
        crate::ENGINE_VERSION,
        crate::SCHEMA_VERSION,
        crate::QUERY_API_VERSION
    ));

    out.push_str("## What Zulvox Is\n\n");
    out.push_str(
        "Zulvox is an AI-first, deterministic 3D mesh + 2D game engine written in Rust and driven over MCP (`zulvox-mcp`). \
A project contains `zulvox.project.json` and scene files (`*.scene.json`) validated strictly against `zulvox-contract` (`deny_unknown_fields`).\n\n\
- **Coordinates (3D):** Right-handed, `+X` right, `+Y` up, `-Z` forward; metres; radians (unless field ends in `Deg`).\n\
- **Coordinates (2D):** Planar `XY` (`+X` right, `+Y` up), `Z` sort depth, `pixelsPerUnit` mapping.\n\
- **Rotations:** Unit quaternions `[x, y, z, w]`; positions: `[x, y, z]` arrays.\n\
- **Tick Rate vs. Render FPS:** Simulation runs on configurable fixed `meta.tickRate` (`1..=240` Hz, default `60`). Rendering (M3+) is unlocked and interpolated.\n\n",
    );

    out.push_str("## Built-in Assets\n\n");
    for a in BUILTIN_ASSETS {
        out.push_str(&format!("- `{a}`\n"));
    }
    out.push('\n');

    out.push_str("## Gameplay Scripting (`@zulvox/api` / QuickJS)\n\n");
    out.push_str(
        "Gameplay behaviours are written in strict **TypeScript** (ES2020 lib only — zero DOM/Node globals), \
typechecked against `@zulvox/api` (`zulvox://docs/api.d.ts`), transpiled with Oxc, and executed in an isolated embedded **QuickJS** (`rquickjs`) VM.\n\n\
- **Lifecycle exports:** `init(ctx)`, `update(ctx, dt)`, `updateAll(ctx, dt, batch)`, `onTrigger(ctx, other, phase)`, `onCollision(ctx, other, phase)`, `onEvent(ctx, event)`.\n\
- **Deterministic sandbox:** `Math.random()` uses per-tick ChaCha8 streams (`(seed, streamId, tick, drawIndex)`); `Date.now()` and `performance.now()` return simulation time in milliseconds; `eval` and DOM/Node globals are blocked statically and at runtime.\n\
- **Budgets & isolation:** Per-call interrupt budgets and heap limits stop runaway scripts and disable only the offending module.\n\
- **Batch & typed-array performance:** Prefer `updateAll(ctx, dt, batch)` + `ctx.world.positions(entities)` (`Float32Array`), `ctx.world.nearestMany(from, to, radius)` (`Int32Array`), `ctx.world.raycastMany(from, dir, maxDist?)` (`Float32Array`), and targeted `ctx.events.emitTo(target, name, data)`.\n\
- **Build gate & hot reload:** Run `zulvox build <project> --require-tsc --json` before running; swap updated modules without losing `ctx.state` via `POST /live/reload/module` (or MCP `play.reload_module`).\n\n",
    );

    out.push_str("## Rendering & Visual Perception (`wgpu` / `/inspect`)\n\n");
    out.push_str(
        "Rendering lives strictly inside `zulvox-render` (`wgpu` 3D PBR + 2D sprites/tilemaps + glTF 2.0/GLB + native `winit` Play window).\n\n\
- **Unlocked FPS + interpolation:** `zulvox run <proj> --window [--present-mode vsync|mailbox|immediate] [--fps-cap N]` renders freely while stepping fixed ticks at `meta.tickRate` (`1..=240` Hz) and interpolating `prev_transform` → `transform`.\n\
- **Offscreen GPU capture:** `zulvox run <proj> --offscreen [--screenshot out.png] [--serve]` renders PNG frames without opening a window.\n\
- **Query API visual endpoints:** `GET /frame.png`, `POST /render`, `POST /inspect` (`R32Uint` entity ID + linearized `R32Float` depth buffer: `topVisible`, `focus` occlusion/ground-gap audit, `tone` stats, `pixelPick`), `GET /cameras`, `GET /camera/project`, `GET /camera/ray`.\n\
- **MCP `view` toolset:** Enable via `tools.enable([\"view\"])` for `view.render`, `view.inspect`, `view.cameras`, and `view.project` (after `play.start({ offscreen: true })`).\n\n",
    );

    out.push_str("## UI Tree IR (`SceneDocument.ui`)\n\n");
    out.push_str(
        "Scenes may declare an optional `ui` tree (`UiDocument`: `schemaVersion`, `id`, `name`, `root`) using `UiNode` widgets (`container`, `panel`, `text`, `button`, `badge`, `progress-bar`, `image`, `spacer`) styled via `UiStyle` flexbox properties (`display`, `direction`, `alignItems`, `justifyContent`, `position`, offsets, dimensions/percentages, `flexGrow`, `padding`, `gap`, colors, border, `fontSize`, `opacity`).\n\n\
- **Layout & Critic:** `zulvox-ui` computes deterministic layout rectangles with `taffy`, resolves `textKey` and `{binding}` templates against `World::ui_bindings()`, and flags `ui-*` rules (`ui-duplicate-id`, `ui-missing-text-key`, `ui-offscreen`, `ui-overlap`, `ui-tiny-hit-target`, `ui-text-overflow`, `ui-low-contrast`, `ui-zero-size`).\n\n",
    );

    out.push_str("## Spatial Audio (`AudioCue` / `zulvox-audio`)\n\n");
    out.push_str(
        "Audio playback stays strictly outside `StateDigest` hashing so sound hardware never affects simulation determinism.\n\n\
- **Simulation cues:** `World::play_sound(...)` and `audio-play` events (reading optional `asset`, `position`, `volume`, `spatial`, `loop` from event `data`) queue `AudioCue` entries drained by the runtime via `World::drain_audio_cues()`.\n\
- **Mixer & synthesis:** `zulvox-audio` provides deterministic procedural synth presets and optional `cpal` audio output with spatial distance attenuation.\n\n",
    );

    out.push_str("## Procedural Generation (`zulvox-procgen`)\n\n");
    out.push_str(
        "`zulvox-procgen` generates deterministic seeded assets directly from parameters (meshes, procedural textures, and room/level layouts) using `rand_chacha` so generated scenes and props are reproducible across runs.\n\n",
    );

    out.push_str("## Automated Playtesting (`critic.play`)\n\n");
    out.push_str(
        "`zulvox-playtest` drives scripted/goal-seeking inputs against headless `zulvox-sim` worlds to catch gameplay defects early and emit `playtest-*` findings (`playtest-no-player`, `playtest-goal-unreachable`, `playtest-softlock-stuck`, `playtest-fell-out`, `playtest-script-error`).\n\n",
    );

    out.push_str("## Scene Components\n\n");
    out.push_str("Fields marked `*` are required. Unknown keys are refused.\n\n");
    for c in COMPONENTS {
        out.push_str(&format!(
            "### `{}` ({})\n\n{}\n\n",
            c.name, c.space, c.summary
        ));
        for f in c.fields {
            let star = if f.required { "*" } else { "" };
            out.push_str(&format!(
                "- `{}{}`: `{}` (default `{}`) — {}\n",
                f.name, star, f.field_type, f.default, f.description
            ));
        }
        out.push_str(&format!("\nExample:\n```json\n{}\n```\n\n", c.example_json));
    }

    out.push_str("## Validation Rule Codes\n\n");
    for (label, sev) in [
        ("Error", RuleSeverity::Error),
        ("Warning", RuleSeverity::Warning),
        ("Info", RuleSeverity::Info),
    ] {
        let matching: Vec<_> = all_rules().iter().filter(|r| r.severity == sev).collect();
        if matching.is_empty() {
            continue;
        }
        out.push_str(&format!("### {} ({})\n\n", label, matching.len()));
        for r in matching {
            out.push_str(&format!(
                "- `{}`: {} Fix: {}\n",
                r.code, r.summary, r.remediation
            ));
        }
        out.push('\n');
    }

    out
}
