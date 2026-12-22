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
            ComponentFieldMeta {
                name: "playerIndex",
                field_type: "integer (0..3)",
                required: false,
                default: "null",
                description: "Optional owning player index for split-screen multi-viewport rendering.",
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
            ComponentFieldMeta {
                name: "shader",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional project-relative custom WGSL surface shader path.",
            },
            ComponentFieldMeta {
                name: "shaderParams",
                field_type: "Record<string, [number, number, number, number]>",
                required: false,
                default: "{}",
                description: "Optional custom vec4 shader parameters packed into p0..p3.",
            },
            ComponentFieldMeta {
                name: "albedoMap",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional albedo texture asset key (sRGB).",
            },
            ComponentFieldMeta {
                name: "normalMap",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional tangent-space normal map texture asset key.",
            },
            ComponentFieldMeta {
                name: "metallicRoughnessMap",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional glTF metallic-roughness texture asset key (G=roughness, B=metallic).",
            },
            ComponentFieldMeta {
                name: "emissiveMap",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional emissive texture asset key.",
            },
            ComponentFieldMeta {
                name: "aoMap",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional ambient occlusion texture asset key (R channel).",
            },
            ComponentFieldMeta {
                name: "metallic",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional scalar metallic override in 0.0..=1.0.",
            },
            ComponentFieldMeta {
                name: "roughness",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional scalar roughness override in 0.0..=1.0.",
            },
            ComponentFieldMeta {
                name: "normalScale",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional normal map strength multiplier (>= 0.0).",
            },
            ComponentFieldMeta {
                name: "emissive",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional emissive hex color (e.g. #ffaa44).",
            },
            ComponentFieldMeta {
                name: "emissiveStrength",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional HDR emissive multiplier (>= 0.0).",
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
            ComponentFieldMeta {
                name: "playerIndex",
                field_type: "integer (0..3)",
                required: false,
                default: "null",
                description: "Optional owning player index (default null routes player 0 inputs).",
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
        fields: &[
            ComponentFieldMeta {
                name: "for",
                field_type: "string",
                required: true,
                default: "—",
                description: "Actor role (\"player\", \"npc\", \"item\").",
            },
            ComponentFieldMeta {
                name: "playerIndex",
                field_type: "integer (0..3)",
                required: false,
                default: "null",
                description: "Optional owning player slot index for multiplayer spawning.",
            },
        ],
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
    ComponentMeta {
        name: "animator",
        space: "3d",
        summary: "Skeletal animation playback and locomotion blending controller (`zulvox-anim`).",
        fields: &[
            ComponentFieldMeta {
                name: "clip",
                field_type: "string",
                required: false,
                default: "\"idle\"",
                description: "Active animation clip name.",
            },
            ComponentFieldMeta {
                name: "playing",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether clip playback advances.",
            },
            ComponentFieldMeta {
                name: "loop",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Loop clip when reaching the end.",
            },
            ComponentFieldMeta {
                name: "speed",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Playback rate multiplier.",
            },
            ComponentFieldMeta {
                name: "blendS",
                field_type: "number",
                required: false,
                default: "0.15",
                description: "Crossfade duration in seconds.",
            },
            ComponentFieldMeta {
                name: "autoLocomotion",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Auto-switch idle/walk/run/jump clips from velocity.",
            },
        ],
        example_json: r#"{"clip":"idle","playing":true,"loop":true,"speed":1.0,"blendS":0.15,"autoLocomotion":true}"#,
    },
    ComponentMeta {
        name: "navAgent",
        space: "3d|2d",
        summary: "Autonomous pathfinding and steering agent (`zulvox-nav`).",
        fields: &[
            ComponentFieldMeta {
                name: "mode",
                field_type: "patrol|chase|flee|wander|idle",
                required: true,
                default: "—",
                description: "Steering behavior mode.",
            },
            ComponentFieldMeta {
                name: "speed",
                field_type: "number",
                required: false,
                default: "3.5",
                description: "Maximum movement speed (m/s).",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "0.45",
                description: "Agent navigation clearance radius (m).",
            },
            ComponentFieldMeta {
                name: "target",
                field_type: "string",
                required: false,
                default: "null",
                description: "Target entity ID for chase/flee modes.",
            },
            ComponentFieldMeta {
                name: "waypoints",
                field_type: "[number, number, number][]",
                required: false,
                default: "[]",
                description: "Ordered world-space patrol waypoints.",
            },
            ComponentFieldMeta {
                name: "aggroRange",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional detection range for chasing.",
            },
            ComponentFieldMeta {
                name: "stopDistance",
                field_type: "number",
                required: false,
                default: "0.6",
                description: "Arrival stop distance (m).",
            },
            ComponentFieldMeta {
                name: "loopPatrol",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Wrap patrol waypoints back to start.",
            },
        ],
        example_json: r#"{"mode":"patrol","speed":3.5,"radius":0.45,"waypoints":[[0,0,0],[4,0,0]],"loopPatrol":true}"#,
    },
    ComponentMeta {
        name: "terrain",
        space: "3d",
        summary: "Deterministic sculpted heightfield terrain generated from ordered ops (`zulvox-terrain`).",
        fields: &[
            ComponentFieldMeta {
                name: "width",
                field_type: "integer",
                required: true,
                default: "—",
                description: "Heightfield grid sample count along X.",
            },
            ComponentFieldMeta {
                name: "depth",
                field_type: "integer",
                required: true,
                default: "—",
                description: "Heightfield grid sample count along Z.",
            },
            ComponentFieldMeta {
                name: "size",
                field_type: "[number, number]",
                required: true,
                default: "—",
                description: "World-space footprint [width, depth] in metres.",
            },
            ComponentFieldMeta {
                name: "heightScale",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Vertical scale multiplier for heights.",
            },
            ComponentFieldMeta {
                name: "seed",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Deterministic seed for procedural ops.",
            },
            ComponentFieldMeta {
                name: "ops",
                field_type: "TerrainOp[]",
                required: false,
                default: "[]",
                description: "Ordered ops: fbm, raise-lower, flatten, smooth, path-carve, terrace, clamp.",
            },
            ComponentFieldMeta {
                name: "lowColor",
                field_type: "string",
                required: false,
                default: "null",
                description: "Hex tint for low elevation band.",
            },
            ComponentFieldMeta {
                name: "midColor",
                field_type: "string",
                required: false,
                default: "null",
                description: "Hex tint for mid elevation band.",
            },
            ComponentFieldMeta {
                name: "highColor",
                field_type: "string",
                required: false,
                default: "null",
                description: "Hex tint for high elevation band.",
            },
        ],
        example_json: r##"{"width":33,"depth":33,"size":[32,32],"heightScale":4.0,"seed":7,"ops":[{"op":"fbm","octaves":4,"frequency":0.08,"amplitude":1.0,"lacunarity":2.0,"gain":0.5}],"lowColor":"#334155","highColor":"#cbd5e1"}"##,
    },
    ComponentMeta {
        name: "vfx",
        space: "3d|2d",
        summary: "Deterministic particle emitter for sparks, smoke, embers, and bursts (`zulvox-vfx`).",
        fields: &[
            ComponentFieldMeta {
                name: "preset",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional named preset identifier.",
            },
            ComponentFieldMeta {
                name: "rate",
                field_type: "number",
                required: false,
                default: "12.0",
                description: "Continuous spawn rate (particles/sec).",
            },
            ComponentFieldMeta {
                name: "burst",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Immediate burst particle count.",
            },
            ComponentFieldMeta {
                name: "lifetimeS",
                field_type: "[number, number]",
                required: false,
                default: "[0.5, 1.2]",
                description: "Min/max particle lifetime in seconds.",
            },
            ComponentFieldMeta {
                name: "speed",
                field_type: "[number, number]",
                required: false,
                default: "[0.8, 2.2]",
                description: "Min/max initial speed (m/s).",
            },
            ComponentFieldMeta {
                name: "size",
                field_type: "[number, number]",
                required: false,
                default: "[0.18, 0.04]",
                description: "Start and end particle size (m).",
            },
            ComponentFieldMeta {
                name: "gravity",
                field_type: "number",
                required: false,
                default: "-2.0",
                description: "Vertical acceleration (m/s²).",
            },
            ComponentFieldMeta {
                name: "spreadDeg",
                field_type: "number",
                required: false,
                default: "35.0",
                description: "Cone spread angle in degrees.",
            },
            ComponentFieldMeta {
                name: "colorStart",
                field_type: "string",
                required: false,
                default: "\"#fde047\"",
                description: "Initial hex/RGBA particle color.",
            },
            ComponentFieldMeta {
                name: "colorEnd",
                field_type: "string",
                required: false,
                default: "\"#f9731600\"",
                description: "Final hex/RGBA particle color.",
            },
            ComponentFieldMeta {
                name: "maxParticles",
                field_type: "integer",
                required: false,
                default: "128",
                description: "Maximum live particles for this emitter.",
            },
            ComponentFieldMeta {
                name: "loop",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Loop emitter continuously.",
            },
            ComponentFieldMeta {
                name: "playing",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether emitter spawns particles.",
            },
            ComponentFieldMeta {
                name: "seed",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Deterministic ChaCha8 stream seed.",
            },
        ],
        example_json: r##"{"preset":"sparks","rate":12,"burst":0,"lifetimeS":[0.5,1.2],"speed":[0.8,2.2],"size":[0.18,0.04],"gravity":-2.0,"spreadDeg":35.0,"colorStart":"#fde047","colorEnd":"#f9731600","maxParticles":128,"loop":true,"playing":true,"seed":0}"##,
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

    out.push_str("## Skeletal Animation (`animator` / `zulvox-anim`)\n\n");
    out.push_str(
        "Entities may carry an `animator` component (`clip`, `playing`, `loop`, `speed`, `blendS`, `autoLocomotion`). `zulvox-anim` loads glTF/GLB skins and animation clips, evaluates crossfaded skeletal poses, and auto-blends locomotion states.\n\n",
    );

    out.push_str("## Navigation & Steering (`navAgent` / `zulvox-nav`)\n\n");
    out.push_str(
        "Autonomous actors use `navAgent` (`mode`: `patrol|chase|flee|wander|idle`, `speed`, `radius`, `target`, `waypoints`, `aggroRange`, `stopDistance`, `loopPatrol`). `zulvox-nav` builds grid/terrain-aware navigation paths and computes deterministic steering velocities.\n\n",
    );

    out.push_str("## Procedural Terrain (`terrain` / `zulvox-terrain`)\n\n");
    out.push_str(
        "Heightfield worlds are authored declaratively with the `terrain` component (`width`, `depth`, `size`, `heightScale`, `seed`, ordered `ops`: `fbm`, `raise-lower`, `flatten`, `smooth`, `path-carve`, `terrace`, `clamp`, and optional elevation tint colors). `zulvox-terrain` synthesizes deterministic heightmaps and meshes.\n\n",
    );

    out.push_str("## Particle VFX (`vfx` / `zulvox-vfx`)\n\n");
    out.push_str(
        "Particle emitters use the `vfx` component (`preset`, `rate`, `burst`, `lifetimeS`, `speed`, `size`, `gravity`, `spreadDeg`, `colorStart`, `colorEnd`, `maxParticles`, `loop`, `playing`, `seed`). `zulvox-vfx` simulates deterministic ChaCha8-seeded particles outside simulation `StateDigest` hashing.\n\n",
    );

    out.push_str("## `@zulvox/ui` TSX/CSS Compilation\n\n");
    out.push_str(
        "In addition to raw `SceneDocument.ui` JSON, Zulvox compiles declarative **`@zulvox/ui` TSX + CSS** views down to canonical `UiDocument` trees (`taffy` flexbox layout, `ui-*` critic checks, and GPU `UiPass` rendering). \
Static compilation rejects dynamic runtime DOM/browser APIs so authored HUDs and menus remain deterministic, inspectable, and hot-reloadable.\n\n",
    );

    out.push_str("## Shared Workspace Service & Live Presence\n\n");
    out.push_str(
        "The Shared Workspace Service daemon coordinates multiple clients (CLI, MCP agents, and human editors) over a single authoritative project workspace with transaction locks, revision broadcasts, undo/redo history, and live presence (active actors, selected entities, and viewport cameras) so concurrent edits never silently clobber each other.\n\n",
    );

    out.push_str("## Supervisor Editor (`zulvox-editor`)\n\n");
    out.push_str(
        "`zulvox-editor` is a native `winit` + `wgpu` + `egui` desktop shell sharing `WgpuRenderer` directly with the engine viewport. It lets humans orbit and inspect the live scene with camera overrides, edit entities/components via the Shared Workspace Service, review critic diagnostics, and supervise AI-driven changes in real time.\n\n",
    );

    out.push_str("## Custom WGSL Surface Shaders (`shader` / `shaderParams`)\n\n");
    out.push_str(
        "3D meshes accept optional `shader` (`.wgsl` path defining `fn shade_surface(in: SurfaceInput) -> vec4<f32>`) and `shaderParams` (up to 4 `vec4<f32>` slots mapped via `p0`..`p3` then sorted keys). User shaders are sandboxed and validated offline with `naga` (`wgsl-in`). See `zulvox://docs/shader-wgsl` and built-in templates `crystal_pulse`, `hologram_scan`, `lava_flow`, and `toon_rim`.\n\n",
    );

    out.push_str("## Prefabs (`*.prefab.json`)\n\n");
    out.push_str(
        "Reusable entity subtrees are stored as `PrefabDocument` JSON (`schemaVersion`, `id`, `name`, `description`, `assets`, `entities`). Instantiation prefixes child IDs (`<prefix>__<localId>`), rotates/scales child offsets around the root pivot, remaps `parent`/`camera.target`/`navAgent.target`, records `entity.prefab` provenance, and applies component/shorthand overrides.\n\n",
    );

    out.push_str("## Persistence, Settings & Localization\n\n");
    out.push_str(
        "`SaveSlotDocument` stores deterministic save state (`slot`, `scene`, `tick`, `seed`, `goalsReached`, `playerPosition`, `data`, `stateDigest`) protected by a canonical SHA-256 `checksum`. `SettingsDocument` persists audio, `presentMode`, `fpsCap`, window size, and `locale`. `StringsCatalog` resolves UI text with fallback `active locale -> en -> scene.meta.strings -> key`, audited via `StringsAuditReport`.\n\n",
    );

    out.push_str("## Flight Recorder Profiler (`zulvox-profiler`)\n\n");
    out.push_str(
        "`zulvox-profiler` is a zero-GPU ring-buffer tick profiler (`DEFAULT_RING_CAPACITY = 600`) capturing per-tick `TickSample` timings, computing `ProfileSummary`, diagnosing root causes via `ProfileWhyReport`, and comparing baseline vs. current runs via `diff_profiles`.\n\n",
    );

    out.push_str("## Standalone Export & Packaging (`zulvox-export` / `zulvox-player`)\n\n");
    out.push_str(
        "Projects export to deterministic standalone bundles targeting `windows`, `linux`, or `web` using the checksummed **`ZPAK`** archive format (magic header + SHA-256-verified footer).\n\n\
- **CLI commands:** `zulvox export` (preflight + bundle), `zulvox export-verify` (verify `.zpak` integrity and optional smoke/self-test), and `zulvox export-matrix` (multi-target build matrix).\n\
- **Standalone player:** `zulvox-player` boots an exported `.zpak` directly with zero editor/MCP/workspace dependencies (`--no-default-features` omits window/GPU crates for headless verification).\n\
- **MCP `export` toolset:** Enable via `tools.enable([\"export\"])` to run export, verification, and matrix builds from agents. Failures emit `export-preflight-failed` or `export-pak-corrupted`.\n\n",
    );

    out.push_str("## v1.0.0 Release & Ecosystem\n\n");
    out.push_str(
        "Zulvox `v1.0.0` freezes the `schemaVersion: 1` contract, Query API `v1.0.0`, and MCP protocol `2025-03-26`.\n\n\
- **Contract freeze:** Verify canonical schemas, built-in assets, component kinds, and rule codes with `zulvox contract-freeze` (e.g. `--check docs/contract/v1.0.0-freeze.json`).\n\
- **Streamable HTTP MCP:** Run `zulvox-mcp serve --http` for remote/multi-client Streamable HTTP transport alongside standard stdio MCP.\n\
- **Client installer:** Run `zulvox-mcp install` to configure MCP clients automatically.\n\
- **Asset generation hooks:** Opt-in `.zulvox/asset-gen.json` hooks default to disabled (`enabled: false`, `allowExternalCommands: false`). The safe built-in `procgen-local` provider remains available deterministically without invoking external commands; invoking disabled external hooks emits `asset-gen-disabled`.\n\n",
    );

    out.push_str("## v1.1.0 Real-Time Directional Shadows & HDR Post-FX\n\n");
    out.push_str(
        "Zulvox `v1.1.0` keeps `schemaVersion: 1` backwards-compatible while adding optional scene-level shadow mapping and HDR post-processing under `meta.environment`:\n\n\
- **`environment.shadows` (`ShadowConfig`):** Optional directional shadow map settings: `enabled` (default `true`), `resolution` (power-of-two `256..=4096`, default `2048`), `orthoExtent` (default `28.0`), `bias` (default `0.0018`), `normalBias` (default `0.035`), `softness` (default `1.25`), `strength` (`0.0..=1.0`, default `0.85`). Invalid values emit `shadow-config-invalid`.\n\
- **`environment.postFx` (`PostFxConfig`):** Optional linear HDR post-FX pipeline: `enabled` (default `true`), `exposure` (`> 0`, default `1.05`), `bloom` (`BloomConfig`: `enabled`, `threshold` default `1.0`, `knee` default `0.5`, `intensity` default `0.38`, `radius` default `1.5`), `vignette` (`0.0..=1.0`, default `0.18`), `saturation` (`0.0..=3.0`, default `1.04`), `contrast` (`0.2..=3.0`, default `1.0`), `chromaticAberration` (`0.0..=0.05`, default `0.0`). When `enabled` is `true` and `bloom` is omitted, the renderer applies `BloomConfig::default()`. Invalid values emit `postfx-config-invalid`.\n\
- **Custom WGSL shaders:** `FrameUniforms` extends to 768 bytes with `light_view_proj`, `shadow_params`, and `shadow_extra`, plus `@group(3)` depth/comparison-sampler bindings and uniform-control-flow 3x3 PCF `sample_shadow_pcf`. Fragment output returns linear HDR when `shadow_extra.z > 0.5` or ACES-tonemapped sRGB-ready RGB otherwise.\n\n",
    );

    out.push_str("## v1.2.0 Cascaded Shadows, SSAO, SSR & PBR Materials\n\n");
    out.push_str(
        "Zulvox `v1.2.0` extends `schemaVersion: 1` additively (100% backwards-compatible with `v1.0.0`/`v1.1.0` scenes):\n\n\
- **`environment.shadows` CSM extensions (`ShadowConfig`):** `cascades` (`1..=3`, default `3`), `cascadeLambda` (`0.0..=1.0`, default `0.65`), `maxDistance` (`> 0.0`, default `70.0`). Invalid values emit `shadow-config-invalid`.\n\
- **`environment.postFx.ssao` (`SsaoConfig`):** Optional screen-space ambient occlusion: `enabled` (default `true`), `radius` (`> 0`, default `0.75`), `bias` (`>= 0`, default `0.03`), `intensity` (`>= 0`, default `1.0`), `samples` (`8..=32`, default `16`). Invalid values emit `postfx-config-invalid`.\n\
- **`environment.postFx.ssr` (`SsrConfig`):** Optional screen-space reflections: `enabled` (default `true`), `maxSteps` (`4..=128`, default `32`), `maxDistance` (`> 0`, default `24.0`), `thickness` (`> 0`, default `0.35`), `maxRoughness` (`0.0..=1.0`, default `0.55`), `intensity` (`>= 0`, default `0.65`). Invalid values emit `postfx-config-invalid`.\n\
- **`mesh` PBR maps & emissive (`MeshComponent`):** Optional texture keys (`albedoMap`, `normalMap`, `metallicRoughnessMap`, `emissiveMap`, `aoMap`, checked via `dangling-asset`), scalars (`metallic`, `roughness` in `0.0..=1.0`; `normalScale >= 0.0`; `emissiveStrength >= 0.0`), and hex color `emissive`. Invalid scalar/color fields emit `pbr-material-invalid`.\n\
- **Custom WGSL shader wrapper v1.2.0:** `FrameUniforms` stays 768 bytes, `DrawUniform` extends to 272 bytes (`emissive_factor`, `map_flags`), `@group(2)` binds 7 PBR texture/sampler slots, `@group(3)` binds `texture_depth_2d_array` + `sampler_comparison` + `ShadowUniforms` (816 bytes), using `textureSampleCompareLevel` with `sample_csm_shadow` / `sample_shadow_layer_pcf`, `oct_encode`, and dual entry points `fs_main` and `fs_main_hdr`.\n\n",
    );

    out.push_str("## v1.3.0 IBL Environment Cubemaps, Depth of Field & Motion Blur\n\n");
    out.push_str(
        "Zulvox `v1.3.0` extends `schemaVersion: 1` additively (100% backwards-compatible with `v1.0.0`/`v1.1.0`/`v1.2.0` scenes):\n\n\
- **`environment.ibl` (`IblConfig`):** Optional image-based lighting and skybox configuration: `enabled` (default `true`), `preset` (`IblPreset`: `procedural_sky|studio|sunset|night|equirect`, default `procedural_sky`), `environmentMap` (optional texture asset key declared in `scene.assets`, required non-empty when `preset` is `equirect`, checked via `dangling-asset`), `intensity` (`>= 0.0`, default `1.0`), `skybox` (default `true`), `rotationDeg` (finite, default `0.0`), `resolution` (power-of-two `32..=512`, default `128`). Invalid values emit `ibl-config-invalid`.\n\
- **`environment.postFx.dof` (`DofConfig`):** Optional bokeh Depth of Field pass: `enabled` (default `true`), `focusDistance` (`> 0.0`, default `10.0`), `focusRange` (`> 0.0`, default `4.0`), `maxBlur` (`0.0..=16.0`, default `4.5`), `bokehSamples` (`8..=32`, default `16`). Invalid values emit `postfx-config-invalid`.\n\
- **`environment.postFx.motionBlur` (`MotionBlurConfig`):** Optional velocity-based Motion Blur pass: `enabled` (default `true`), `intensity` (`0.0..=2.0`, default `0.5`), `samples` (`4..=16`, default `8`), `maxVelocity` (`> 0.0 && <= 0.25`, default `0.06`). Invalid values emit `postfx-config-invalid`.\n\
- **Custom WGSL shader wrapper v1.3.0:** `FrameUniforms` remains 768 bytes and `DrawUniform` remains 272 bytes; `ShadowUniforms` extends to 832 bytes by appending `ibl_params: vec4<f32>` at bytes `816..832` (`x = ibl_intensity`, `y = max_prefilter_lod`, `z = cos(rotation_rad)`, `w = sin(rotation_rad)`). `@group(3)` extends to 7 bindings (`t_shadow_array`, `s_shadow`, `shadow_u`, `t_ibl_irradiance`, `t_ibl_prefilter`, `t_brdf_lut`, `s_ibl`) with `rotate_ibl_dir` and `fresnel_schlick_roughness` split-sum sampling when `shadow_u.ibl_params.x > 0.0`.\n\n",
    );

    out.push_str(
        "## v1.4.0 HD Renderer Tier (Deferred, Virtual Geometry, RT-GI, Clouds & Ocean)\n\n",
    );
    out.push_str(
        "Zulvox `v1.4.0` extends `schemaVersion: 1` additively (100% backwards-compatible with `v1.0.0`–`v1.3.0` scenes) while keeping `FrameUniforms` (768 B), `DrawUniform` (272 B), `ShadowUniforms` (832 B), and `@group(0)`..`@group(3)` unchanged:\n\n\
- **Render profile (`manifest.render.profile`):** Supports `\"standard\"` (default forward renderer) and `\"hd\"` (HD renderer tier enabling deferred G-buffer, virtual geometry, ray-traced/voxel GI, volumetric clouds, and ocean passes).\n\
- **`environment.deferred` (`DeferredConfig`):** Optional deferred G-buffer lighting configuration: `enabled` (default `true`), `maxLights` (`8..=64`, default `64`). Invalid values emit `hd-render-config-invalid`.\n\
- **`environment.virtualGeometry` (`VirtualGeometryConfig`):** Optional clustered virtual geometry LOD/culling configuration: `enabled` (default `true`), `clusterSize` (`16..=256`, default `64`), `lodBias` (`-4.0..=4.0`, default `0.0`), `errorThresholdPx` (`0.25..=16.0`, default `1.5`), `frustumCull` (default `true`). Invalid values emit `hd-render-config-invalid`.\n\
- **`environment.gi` (`RtGiConfig`):** Optional ray-traced/voxel global illumination configuration: `enabled` (default `true`), `intensity` (`0.0..=4.0`, default `1.0`), `maxDistance` (`1.0..=64.0`, default `20.0`), `raysPerPixel` (`1..=16`, default `4`), `bounces` (`1..=4`, default `2`), `voxelResolution` (power-of-two `16..=64`, default `32`). Invalid values emit `hd-render-config-invalid`.\n\
- **`environment.clouds` (`VolumetricCloudsConfig`):** Optional raymarched volumetric clouds configuration: `enabled` (default `true`), `coverage` (`0.0..=1.0`, default `0.52`), `density` (`0.0..=4.0`, default `0.85`), `altitude` (`10.0..=2000.0`, default `120.0`), `thickness` (`5.0..=1000.0`, default `65.0`), `windSpeed` (`-100.0..=100.0`, default `4.0`), `windDir` (finite non-zero `[x, z]`, default `[1.0, 0.35]`), `steps` (`8..=64`, default `32`), `sunScattering` (`0.0..=2.0`, default `0.75`). Invalid values emit `hd-render-config-invalid`.\n\
- **`environment.ocean` (`OceanConfig`):** Optional Gerstner/FFT ocean surface configuration: `enabled` (default `true`), `waterLevel` (finite, default `0.0`), `extent` (`10.0..=2000.0`, default `240.0`), `waveAmplitude` (`0.0..=8.0`, default `0.42`), `waveFrequency` (`0.02..=4.0`, default `0.22`), `choppiness` (`0.0..=1.5`, default `0.65`), `windSpeed` (`0.0..=20.0`, default `1.2`), `deepColor` (valid hex, default `\"#062844\"`), `shallowColor` (valid hex, default `\"#188996\"`), `foamStrength` (`0.0..=2.0`, default `0.75`), `absorption` (`0.01..=4.0`, default `0.38`). Invalid values emit `hd-render-config-invalid`.\n\n",
    );

    out.push_str("## v1.9.0 Multiplayer & Split-Screen\n\n");
    out.push_str(
        "Zulvox `v1.9.0` extends `schemaVersion: 1` additively for deterministic rollback networking and local multi-viewport split-screen:\n\n\
- **`multiplayer` (`MultiplayerConfig`) on `ProjectManifest` or `SceneMeta`:** `maxPlayers` (`1..=4`, default `2`), `maxRollbackFrames` (`1..=60`, default `8`), `inputDelayFrames` (`0..=16`, default `2`), `desyncCheckInterval` (`0..=600`, default `30`), `inputRedundancy` (`1..=16`, default `6`), and optional `splitScreen` (`SplitScreenConfig`).\n\
- **`splitScreen` (`SplitScreenConfig`):** `enabled` (default `true`), `players` (`1..=4`, `<= maxPlayers`, default `2`), `layout` (`horizontal|vertical|grid`, default `horizontal`), `dividerWidthPx` (`0..=16`, default `4`), `dividerColor` (hex, default `\"#0f172a\"`), `showPlayerBadges` (default `true`).\n\
- **`playerIndex` (`0..=3`):** Optional on `camera`, `controller`, and `spawn` components. `null` defaults to player `0` to preserve bit-exact single-player digests. Invalid or duplicate camera indices emit `multiplayer-config-invalid`.\n\n",
    );

    out.push_str("## v2.0.0 WebGPU/WebGL2 Web Export, macOS (Metal), Mobile & Signing\n\n");
    out.push_str(
        "Zulvox `v2.0.0` extends `schemaVersion: 1` additively with cross-platform distribution metadata, full PBR WebGPU/WebGL2 web export parity, macOS Metal `.app`, Android Gradle, iOS XcodeGen pipelines, and code-signing/notarization helpers:\n\n\
- **`distribution` (`DistributionConfig`) on `ProjectManifest`:** Optional metadata block: `version` (default `\"1.0.0\"`), `bundleId` (reverse-DNS Apple ID), `androidPackage` (reverse-DNS Java/Kotlin `applicationId`), `appleTeamId`, `macosMinVersion` (`\"13.0\"`), `iosMinVersion` (`\"16.0\"`), `androidMinSdk` (`21..=36`, default `26`), `orientation` (`landscape|portrait|auto`), `signingIdentity` (public CN/Developer ID only — never private keys), `timestampUrl` (`https://...`), `webBackend` (`auto|webgpu|webgl2|canvas2d`), `webSri` (default `true`). Invalid fields emit `distribution-config-invalid`.\n\
- **Export targets (6):** `windows`, `linux`, `macos` (`.app` bundle with `Contents/Resources/<slug>.zpak` + universal arm64/x64 Mach-O embedding + Hardened Runtime notarization scripts), `android` (Gradle Kotlin DSL + `AndroidManifest.xml` + signing script), `ios` (XcodeGen `project.yml` + Metal `Info.plist` + `ExportOptions.plist`), and `web` (WebGPU + WebGL2 + Canvas2D PBR player, `.glb` loader with `KHR_materials_emissive_strength`, Web Audio asset decoding, touch controls, W3C SHA-384 `sri-manifest.json`, upgraded `zulvox_core.wasm`).\n\
- **Signing & integrity CLI/MCP:** Every export writes `SHA256SUMS.txt`. Use `zulvox export-sign` (or MCP toolset `signing`: `export.sign_probe`, `export.sign_plan`, `export.verify_checksums`) to inspect host toolchains, generate dry-run signing/notarization plans, or verify checksums and Web SRI integrity.\n\n",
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
