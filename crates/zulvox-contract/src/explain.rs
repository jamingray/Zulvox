use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::components::BUILTIN_ASSETS;
use crate::rules::{RuleSeverity, all_rules};
use crate::ui::{BUILTIN_RUNTIME_EVENTS, BUILTIN_UI_ACTIONS};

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
            ComponentFieldMeta {
                name: "normalMap",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional linear tangent-space normal map texture asset key for 2D lighting.",
            },
            ComponentFieldMeta {
                name: "lit",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Enable dynamic 2D lighting from `light2d` sources.",
            },
            ComponentFieldMeta {
                name: "occluder",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Cast 2D shadows from shadow-casting `light2d` sources.",
            },
            ComponentFieldMeta {
                name: "outline",
                field_type: "OutlineConfig | null",
                required: false,
                default: "null",
                description: "Optional exterior silhouette outline configuration (`v3.3.0`).",
            },
            ComponentFieldMeta {
                name: "shader",
                field_type: "string | null",
                required: false,
                default: "null",
                description: "Optional `AssetKind::Shader` asset key for a custom 2D WGSL surface shader (`v3.4.0`).",
            },
            ComponentFieldMeta {
                name: "shaderParams",
                field_type: "Record<string, [number, number, number, number]>",
                required: false,
                default: "{}",
                description: "Optional custom vec4 shader parameters packed into `in.p0..p3` (`v3.4.0`).",
            },
            ComponentFieldMeta {
                name: "paletteLut",
                field_type: "string | null",
                required: false,
                default: "null",
                description: "Optional 1D palette LUT texture asset key (indexed by sprite red channel, `v3.4.0`).",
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
            ComponentFieldMeta {
                name: "normalTileset",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional linear tangent-space normal atlas asset key for 2D lighting.",
            },
            ComponentFieldMeta {
                name: "lit",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Enable dynamic 2D lighting from `light2d` sources.",
            },
            ComponentFieldMeta {
                name: "occluders",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Generate merged 2D shadow occluders from `solid: true` tilemap layers.",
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
            ComponentFieldMeta {
                name: "collisionLayer",
                field_type: "integer (u32 bitmask)",
                required: false,
                default: "1",
                description: "Collision membership bitmask (must be non-zero).",
            },
            ComponentFieldMeta {
                name: "collisionMask",
                field_type: "integer (u32 bitmask)",
                required: false,
                default: "4294967295",
                description: "Collision filter bitmask (`0` permitted for raycast-only targets).",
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
            ComponentFieldMeta {
                name: "runWhilePaused",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Keep executing this script's update/onEvent hooks while `ctx.time.simulationPaused` is true (`v3.4.0`).",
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
            ComponentFieldMeta {
                name: "bus",
                field_type: "master|music|sfx|ambient|ui",
                required: false,
                default: "sfx",
                description: "Audio mixer bus routing target.",
            },
            ComponentFieldMeta {
                name: "attenuation",
                field_type: "linear|inverse|exponential",
                required: false,
                default: "linear",
                description: "Spatial distance attenuation curve model.",
            },
            ComponentFieldMeta {
                name: "refDistance",
                field_type: "number",
                required: false,
                default: "null",
                description: "Reference distance inside which spatial gain stays 1.0 (default 1.0 m).",
            },
            ComponentFieldMeta {
                name: "rolloff",
                field_type: "number",
                required: false,
                default: "null",
                description: "Rolloff factor for inverse/exponential spatial attenuation (>= 0.0, default 1.0).",
            },
            ComponentFieldMeta {
                name: "loopStartS",
                field_type: "number | null",
                required: false,
                default: "null",
                description: "Optional loop region start time in seconds (`v3.4.0`).",
            },
            ComponentFieldMeta {
                name: "loopEndS",
                field_type: "number | null",
                required: false,
                default: "null",
                description: "Optional loop region end time in seconds (`v3.4.0`).",
            },
            ComponentFieldMeta {
                name: "loopStartSample",
                field_type: "integer | null",
                required: false,
                default: "null",
                description: "Optional sample-accurate loop region start frame (`v3.4.0`).",
            },
            ComponentFieldMeta {
                name: "loopEndSample",
                field_type: "integer | null",
                required: false,
                default: "null",
                description: "Optional sample-accurate loop region end frame (`v3.4.0`).",
            },
            ComponentFieldMeta {
                name: "persistent",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Preserve playback across scene transitions until explicitly stopped (`v3.4.0`).",
            },
        ],
        example_json: r#"{"asset":"sfx_jump","spatial":false,"loop":false,"volume":0.8,"bus":"sfx","attenuation":"linear"}"#,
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
            ComponentFieldMeta {
                name: "graph",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional `*.anim.json` animation state machine & blend tree asset key (`v2.3.0`).",
            },
            ComponentFieldMeta {
                name: "ikChains",
                field_type: "IkChainSpec[]",
                required: false,
                default: "[]",
                description: "Optional 2-bone analytical IK chains (with 1-bone tipOffset fallback) (`v2.3.0`).",
            },
        ],
        example_json: r#"{"clip":"idle","playing":true,"loop":true,"speed":1.0,"blendS":0.15,"autoLocomotion":true}"#,
    },
    ComponentMeta {
        name: "navAgent",
        space: "3d|2d",
        summary: "Autonomous layered-grid pathfinding and steering agent (`zulvox-nav`).",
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
    ComponentMeta {
        name: "light2d",
        space: "2d",
        summary: "Dynamic 2D light source (`point`, `spot`, or `directional`) illuminating lit sprites/tilemaps with normal-map shading and 2D shadow occluders.",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "point|spot|directional",
                required: true,
                default: "—",
                description: "Light emission shape.",
            },
            ComponentFieldMeta {
                name: "color",
                field_type: "string",
                required: true,
                default: "—",
                description: "Hex light color (e.g. #ffb347).",
            },
            ComponentFieldMeta {
                name: "intensity",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Non-negative brightness multiplier.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "6.0",
                description: "Falloff radius in metres (`point`/`spot`).",
            },
            ComponentFieldMeta {
                name: "coneAngleDeg",
                field_type: "number",
                required: false,
                default: "null",
                description: "Full cone angle in degrees for `spot` lights (`(0, 360]`).",
            },
            ComponentFieldMeta {
                name: "direction",
                field_type: "[number, number]",
                required: false,
                default: "null",
                description: "2D emission direction vector for `spot`/`directional` lights.",
            },
            ComponentFieldMeta {
                name: "castShadows",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Cast analytical 2D shadows against solid tilemap and sprite occluders.",
            },
            ComponentFieldMeta {
                name: "shadowSoftness",
                field_type: "number",
                required: false,
                default: "null",
                description: "Non-negative 3-tap soft shadow penumbra offset.",
            },
            ComponentFieldMeta {
                name: "height",
                field_type: "number",
                required: false,
                default: "1.2",
                description: "Virtual Z height above the 2D plane for normal-map shading.",
            },
        ],
        example_json: r##"{"kind":"point","color":"#ffb347","intensity":2.2,"radius":9.0,"castShadows":true,"shadowSoftness":0.15,"height":1.4}"##,
    },
    ComponentMeta {
        name: "parallax2d",
        space: "2d",
        summary: "Camera-relative parallax scrolling and optional repeating/autoscroll for a 2D sprite layer.",
        fields: &[
            ComponentFieldMeta {
                name: "scrollScale",
                field_type: "[number, number]",
                required: false,
                default: "[1.0, 1.0]",
                description: "Fraction of camera motion tracked (`[0,0]` pins to camera, `[1,1]` is world-fixed).",
            },
            ComponentFieldMeta {
                name: "repeatSize",
                field_type: "[number, number]",
                required: false,
                default: "null",
                description: "Optional tiling period along X/Y (`0` disables axis repeat).",
            },
            ComponentFieldMeta {
                name: "autoscroll",
                field_type: "[number, number]",
                required: false,
                default: "null",
                description: "Constant drift speed in metres/second.",
            },
            ComponentFieldMeta {
                name: "offset",
                field_type: "[number, number]",
                required: false,
                default: "null",
                description: "Extra world XY offset applied before camera parallax.",
            },
            ComponentFieldMeta {
                name: "screenAnchor",
                field_type: "[number, number] | null",
                required: false,
                default: "null",
                description: "Normalized viewport anchor `[0..1, 0..1]` (`[0,0]` bottom-left, `[0,1]` top-left) when pinned (`scrollScale: [0, 0]`, `v3.4.0`).",
            },
            ComponentFieldMeta {
                name: "screenOffsetPx",
                field_type: "[number, number] | null",
                required: false,
                default: "null",
                description: "Logical pixel offset `[dx, dy]` from `screenAnchor` (`+X` right, `+Y` up, `v3.4.0`).",
            },
        ],
        example_json: r#"{"scrollScale":[0.25,0.1],"repeatSize":[20.0,0.0],"autoscroll":[0.15,0.0]}"#,
    },
    ComponentMeta {
        name: "joint",
        space: "3d|2d",
        summary: "Deterministic physics impulse joint (`fixed`, `hinge`/`revolute`, `slider`/`prismatic`, or `spring`/`distance`) linking two bodies.",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "fixed|hinge|slider|spring",
                required: true,
                default: "—",
                description: "Constraint type (aliases: `revolute`, `prismatic`, `distance`).",
            },
            ComponentFieldMeta {
                name: "targetEntity",
                field_type: "string",
                required: true,
                default: "—",
                description: "Distinct entity ID with a `rigidbody` or `controller`.",
            },
            ComponentFieldMeta {
                name: "localAnchorA",
                field_type: "[number, number, number]",
                required: false,
                default: "[0, 0, 0]",
                description: "Local anchor on the owning entity.",
            },
            ComponentFieldMeta {
                name: "localAnchorB",
                field_type: "[number, number, number]",
                required: false,
                default: "[0, 0, 0]",
                description: "Local anchor on `targetEntity`.",
            },
            ComponentFieldMeta {
                name: "axis",
                field_type: "[number, number, number]",
                required: false,
                default: "null",
                description: "Hinge/slider local axis vector (defaults: `+Y` 3D hinge, `+X` slider).",
            },
            ComponentFieldMeta {
                name: "limits",
                field_type: "[number, number]",
                required: false,
                default: "null",
                description: "Optional `[min, max]` angle (rad) or travel (m) limits.",
            },
            ComponentFieldMeta {
                name: "motorTargetVelocity",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional target velocity for motorized hinge/slider joints.",
            },
            ComponentFieldMeta {
                name: "motorTargetPosition",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional target angle/position for servo hinge/slider joints.",
            },
            ComponentFieldMeta {
                name: "motorStiffness",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional position-motor stiffness (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "motorDamping",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional motor damping (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "motorMaxForce",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional maximum motor impulse/force (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "restLength",
                field_type: "number",
                required: false,
                default: "null",
                description: "Spring rest distance in metres (auto-computed from anchors when omitted).",
            },
            ComponentFieldMeta {
                name: "stiffness",
                field_type: "number",
                required: false,
                default: "null",
                description: "Spring stiffness (`>= 0`, default `20.0`).",
            },
            ComponentFieldMeta {
                name: "damping",
                field_type: "number",
                required: false,
                default: "null",
                description: "Spring damping (`>= 0`, default `2.0`).",
            },
            ComponentFieldMeta {
                name: "contactsEnabled",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Allow collision contacts between the joined bodies.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Enable or disable the constraint dynamically.",
            },
        ],
        example_json: r#"{"kind":"hinge","targetEntity":"post","axis":[0,1,0],"limits":[0.0,1.55],"enabled":true}"#,
    },
    ComponentMeta {
        name: "decal",
        space: "3d",
        summary: "Oriented projected decal stamped onto 3D surfaces via depth reconstruction (`v2.3.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "texture",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional RGBA texture asset key projected across local XZ.",
            },
            ComponentFieldMeta {
                name: "color",
                field_type: "string",
                required: false,
                default: "\"#ffffff\"",
                description: "Hex albedo tint color.",
            },
            ComponentFieldMeta {
                name: "opacity",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Blend opacity in `[0, 1]`.",
            },
            ComponentFieldMeta {
                name: "metallic",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional metallic override in `[0, 1]`.",
            },
            ComponentFieldMeta {
                name: "roughness",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional roughness override in `[0, 1]`.",
            },
            ComponentFieldMeta {
                name: "normalAngleFadeDeg",
                field_type: "number",
                required: false,
                default: "75.0",
                description: "Grazing-angle fade cutoff in degrees `(0, 180]`.",
            },
            ComponentFieldMeta {
                name: "sortOrder",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Draw order tie-breaker (ascending).",
            },
        ],
        example_json: r##"{"texture":"medallion_decal","color":"#ffffff","opacity":0.95,"normalAngleFadeDeg":70}"##,
    },
    ComponentMeta {
        name: "reflectionProbe",
        space: "3d",
        summary: "Localized cubemap reflection probe volume blending over global IBL (`v2.3.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "box|sphere",
                required: false,
                default: "\"box\"",
                description: "Volume shape used for falloff and optional box projection.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[6, 6, 6]",
                description: "Half-extents in metres for `box` probes.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "6.0",
                description: "Influence radius in metres for `sphere` probes.",
            },
            ComponentFieldMeta {
                name: "blendDistance",
                field_type: "number",
                required: false,
                default: "1.5",
                description: "Edge fade distance in metres (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "intensity",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Probe radiance multiplier (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "priority",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Selection priority (higher wins when >4 probes exist).",
            },
            ComponentFieldMeta {
                name: "preset",
                field_type: "procedural_sky|studio|sunset|night|equirect",
                required: false,
                default: "\"procedural_sky\"",
                description: "Procedural HDR environment preset baked into the probe cubemap.",
            },
            ComponentFieldMeta {
                name: "tint",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional hex tint multiplier applied to probe irradiance & prefilter.",
            },
            ComponentFieldMeta {
                name: "boxProjection",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Apply parallax-corrected box projection inside `box` probes.",
            },
            ComponentFieldMeta {
                name: "rotationDeg",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Cubemap yaw rotation in degrees.",
            },
            ComponentFieldMeta {
                name: "resolution",
                field_type: "integer",
                required: false,
                default: "64",
                description: "Probe cubemap face resolution (`16..=256`).",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Enable or disable this probe.",
            },
        ],
        example_json: r##"{"shape":"box","extents":[8,4,8],"preset":"studio","tint":"#ffe4b5","boxProjection":true}"##,
    },
    ComponentMeta {
        name: "sequencer",
        space: "both",
        summary: "Deterministic timeline sequencer player referencing a `*.seq.json` asset (`v2.4.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "sequence",
                field_type: "string",
                required: true,
                default: "",
                description: "Asset key declared in `scene.assets` with `kind: \"sequence\"`.",
            },
            ComponentFieldMeta {
                name: "playing",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether the sequence advances automatically each fixed tick.",
            },
            ComponentFieldMeta {
                name: "loop",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Loop back to `0.0s` when reaching `durationS`.",
            },
            ComponentFieldMeta {
                name: "speed",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Playback speed multiplier (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "startTimeS",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Initial timeline cursor position in seconds.",
            },
        ],
        example_json: r#"{"sequence":"skylift_patrol","playing":true,"loop":true,"speed":1.0}"#,
    },
    ComponentMeta {
        name: "audioZone",
        space: "both",
        summary: "Spatial audio DSP zone blending reverb presets, low/high-pass filters, and bus ducking from listener position (`v2.5.0`, outside `StateDigest`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "\"sphere\" | \"box\"",
                required: false,
                default: "\"sphere\"",
                description: "Influence volume shape.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "8.0",
                description: "Sphere radius in metres (`> 0`).",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[6,6,6]",
                description: "Box half-extents in metres.",
            },
            ComponentFieldMeta {
                name: "blendDistance",
                field_type: "number",
                required: false,
                default: "1.5",
                description: "Outer falloff feather distance in metres (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "priority",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Higher priority wins when overlapping zones compete.",
            },
            ComponentFieldMeta {
                name: "reverbPreset",
                field_type: "\"off\" | \"room\" | \"hall\" | \"cavern\" | \"sanctum\" | \"cathedral\"",
                required: false,
                default: "\"off\"",
                description: "Schroeder/comb-allpass reverb preset.",
            },
            ComponentFieldMeta {
                name: "reverbWet",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Wet reverb mix in `[0, 1]`.",
            },
            ComponentFieldMeta {
                name: "lowPassHz",
                field_type: "number | null",
                required: false,
                default: "null",
                description: "Optional low-pass filter cutoff (`20..=22000` Hz).",
            },
            ComponentFieldMeta {
                name: "highPassHz",
                field_type: "number | null",
                required: false,
                default: "null",
                description: "Optional high-pass filter cutoff (`20..=22000` Hz).",
            },
            ComponentFieldMeta {
                name: "busDuckingDb",
                field_type: "number | null",
                required: false,
                default: "null",
                description: "Optional attenuation applied to `music` when active.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle zone participation.",
            },
        ],
        example_json: r#"{"shape":"sphere","radius":7.5,"reverbPreset":"sanctum","reverbWet":0.35,"lowPassHz":4200}"#,
    },
    ComponentMeta {
        name: "adaptiveMusic",
        space: "both",
        summary: "Beat-quantized adaptive music controller crossfading synchronized audio stems by state (`v2.5.0`, outside `StateDigest`).",
        fields: &[
            ComponentFieldMeta {
                name: "bus",
                field_type: "AudioBus",
                required: false,
                default: "\"music\"",
                description: "Mixer bus routing the adaptive music stems.",
            },
            ComponentFieldMeta {
                name: "bpm",
                field_type: "number",
                required: false,
                default: "120.0",
                description: "Tempo in beats per minute (`20..=300`).",
            },
            ComponentFieldMeta {
                name: "beatsPerBar",
                field_type: "integer",
                required: false,
                default: "4",
                description: "Beats per measure (`1..=16`).",
            },
            ComponentFieldMeta {
                name: "crossfadeBeats",
                field_type: "number",
                required: false,
                default: "2.0",
                description: "Crossfade duration measured in beats (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "activeState",
                field_type: "string",
                required: false,
                default: "\"explore\"",
                description: "Initial active music state label.",
            },
            ComponentFieldMeta {
                name: "playing",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether stems start playing automatically.",
            },
            ComponentFieldMeta {
                name: "volume",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Master multiplier for this music controller.",
            },
            ComponentFieldMeta {
                name: "stems",
                field_type: "AdaptiveMusicStem[]",
                required: true,
                default: "[]",
                description: "Synchronized stems mapping state names to target gains (`[0, 1]`), optional `syncMode` (`\"continuous\" | \"restart_on_active\"`), and optional loop points (`loopStartS`, `loopEndS`, `loopStartSample`, `loopEndSample`).",
            },
            ComponentFieldMeta {
                name: "persistent",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Preserve adaptive music playback across scene transitions (`v3.4.0`).",
            },
        ],
        example_json: r#"{"bpm":96,"beatsPerBar":4,"crossfadeBeats":2,"activeState":"explore","stems":[{"name":"explore","asset":"music_explore","states":{"explore":1.0,"sanctum":0.0}}]}"#,
    },
    ComponentMeta {
        name: "trail",
        space: "both",
        summary: "Deterministic tick-sampled ribbon/trail VFX strip with tapered width and color gradient (`v2.6.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "widthStart",
                field_type: "number",
                required: false,
                default: "0.35",
                description: "Ribbon width at the newest head sample.",
            },
            ComponentFieldMeta {
                name: "widthEnd",
                field_type: "number",
                required: false,
                default: "0.02",
                description: "Ribbon width at the oldest tail sample.",
            },
            ComponentFieldMeta {
                name: "lifetimeS",
                field_type: "number",
                required: false,
                default: "0.45",
                description: "Trail sample lifetime in seconds (`> 0`).",
            },
            ComponentFieldMeta {
                name: "minVertexDistance",
                field_type: "number",
                required: false,
                default: "0.08",
                description: "Minimum movement distance before appending a new point.",
            },
            ComponentFieldMeta {
                name: "maxPoints",
                field_type: "integer",
                required: false,
                default: "48",
                description: "Maximum stored ribbon points (`2..=512`).",
            },
            ComponentFieldMeta {
                name: "colorStart",
                field_type: "string",
                required: false,
                default: "\"#38bdf8cc\"",
                description: "Hex RGBA color at the head of the trail.",
            },
            ComponentFieldMeta {
                name: "colorEnd",
                field_type: "string",
                required: false,
                default: "\"#38bdf800\"",
                description: "Hex RGBA color at the tail of the trail.",
            },
            ComponentFieldMeta {
                name: "emitting",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether new ribbon samples are emitted as the entity moves.",
            },
        ],
        example_json: r##"{"widthStart":0.32,"widthEnd":0.02,"lifetimeS":0.45,"colorStart":"#38bdf8cc","colorEnd":"#fbbf2400","emitting":true}"##,
    },
    ComponentMeta {
        name: "fogVolume",
        space: "both",
        summary: "Localized volumetric fog/mist box or sphere blended over the scene depth outside `StateDigest` (`v2.6.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "\"box\" | \"sphere\"",
                required: false,
                default: "\"box\"",
                description: "Bounding shape of the atmospheric fog volume.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[6,3,6]",
                description: "Box half-extents in metres.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "6.0",
                description: "Sphere radius in metres.",
            },
            ComponentFieldMeta {
                name: "density",
                field_type: "number",
                required: false,
                default: "0.18",
                description: "Beer-Lambert optical fog density (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "color",
                field_type: "string",
                required: false,
                default: "\"#94b8d8\"",
                description: "Base scattering color (`#RRGGBB[AA]`).",
            },
            ComponentFieldMeta {
                name: "emission",
                field_type: "string?",
                required: false,
                default: "null",
                description: "Optional emissive tint added inside dense fog.",
            },
            ComponentFieldMeta {
                name: "falloff",
                field_type: "number",
                required: false,
                default: "0.35",
                description: "Edge softness falloff factor in `[0, 1]`.",
            },
            ComponentFieldMeta {
                name: "heightFade",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Vertical height attenuation rate (`>= 0`).",
            },
            ComponentFieldMeta {
                name: "priority",
                field_type: "integer",
                required: false,
                default: "0",
                description: "Volume sort priority (higher values take precedence).",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle fog volume visibility.",
            },
        ],
        example_json: r##"{"shape":"sphere","radius":5.8,"density":0.11,"color":"#bae6fd","emission":"#38bdf8","falloff":0.45}"##,
    },
    ComponentMeta {
        name: "behavior",
        space: "both",
        summary: "Declarative deterministic Behavior Tree (`*.bt.json`) with snapshotted blackboard (`v2.7.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "tree",
                field_type: "string",
                required: true,
                default: "\"\"",
                description: "Scene asset key referencing a `*.bt.json` asset (`kind: \"behavior\"`).",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle behavior tree ticking.",
            },
            ComponentFieldMeta {
                name: "tickIntervalTicks",
                field_type: "u32",
                required: false,
                default: "1",
                description: "Evaluate the tree every N simulation ticks.",
            },
            ComponentFieldMeta {
                name: "blackboardOverrides",
                field_type: "Record<string, BlackboardValue>",
                required: false,
                default: "{}",
                description: "Initial per-entity blackboard overrides.",
            },
        ],
        example_json: r##"{"tree":"sentinel_bt","enabled":true,"tickIntervalTicks":1}"##,
    },
    ComponentMeta {
        name: "navObstacle",
        space: "both",
        summary: "Runtime-toggleable dynamic carving navigation obstacle (`v2.7.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "\"box\" | \"cylinder\"",
                required: false,
                default: "\"box\"",
                description: "Obstacle carving volume shape.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[1,1,1]",
                description: "Box half-extents in metres.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Cylinder radius in metres.",
            },
            ComponentFieldMeta {
                name: "height",
                field_type: "number",
                required: false,
                default: "2.0",
                description: "Cylinder height in metres.",
            },
            ComponentFieldMeta {
                name: "carve",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether the obstacle carves walkability cells.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Runtime toggle for obstacle carving.",
            },
        ],
        example_json: r##"{"shape":"box","extents":[2.0,1.5,0.4],"carve":true,"enabled":true}"##,
    },
    ComponentMeta {
        name: "navLink",
        space: "both",
        summary: "Off-mesh navigation jump/drop/portal connection bridging disconnected areas (`v2.7.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "start",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,0,0]",
                description: "World-space link start coordinate.",
            },
            ComponentFieldMeta {
                name: "end",
                field_type: "[number, number, number]",
                required: false,
                default: "[2,0,0]",
                description: "World-space link end coordinate.",
            },
            ComponentFieldMeta {
                name: "kind",
                field_type: "\"jump\" | \"drop\" | \"portal\"",
                required: false,
                default: "\"jump\"",
                description: "Semantic link traversal kind.",
            },
            ComponentFieldMeta {
                name: "bidirectional",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Allow traversal in both directions.",
            },
            ComponentFieldMeta {
                name: "cost",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "A* traversal cost (`> 0`).",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Runtime toggle for link usability.",
            },
        ],
        example_json: r##"{"start":[0,0,-2],"end":[0,0,-6],"kind":"jump","bidirectional":true,"cost":1.2}"##,
    },
    ComponentMeta {
        name: "navCostZone",
        space: "both",
        summary: "Weighted navigation cost zone steering A* around hazards or rough terrain (`v2.7.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "\"box\" | \"sphere\"",
                required: false,
                default: "\"box\"",
                description: "Influence volume shape.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[3,2,3]",
                description: "Box half-extents in metres.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "3.0",
                description: "Sphere radius in metres.",
            },
            ComponentFieldMeta {
                name: "costMultiplier",
                field_type: "number",
                required: false,
                default: "2.5",
                description: "Step cost multiplier applied inside the zone (`> 0`).",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle cost zone influence.",
            },
        ],
        example_json: r##"{"shape":"sphere","radius":3.5,"costMultiplier":4.0,"enabled":true}"##,
    },
    ComponentMeta {
        name: "spline",
        space: "both",
        summary: "Deterministic Catmull-Rom or cubic Bezier path spline (`v2.7.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "\"catmull-rom\" | \"bezier\"",
                required: false,
                default: "\"catmull-rom\"",
                description: "Curve interpolation algorithm.",
            },
            ComponentFieldMeta {
                name: "points",
                field_type: "[number, number, number][]",
                required: false,
                default: "[]",
                description: "Ordered control points (2+ for Catmull-Rom, 4+ for Bezier).",
            },
            ComponentFieldMeta {
                name: "closed",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Close the spline into a loop.",
            },
            ComponentFieldMeta {
                name: "worldSpace",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Treat control points directly as world coordinates.",
            },
            ComponentFieldMeta {
                name: "samplesPerSegment",
                field_type: "u32",
                required: false,
                default: "12",
                description: "Arc-length LUT subdivision per segment (`2..=64`).",
            },
        ],
        example_json: r##"{"kind":"catmull-rom","points":[[-4,0,-4],[4,0,-4],[4,0,4],[-4,0,4]],"closed":true,"samplesPerSegment":16}"##,
    },
    ComponentMeta {
        name: "foliage",
        space: "both",
        summary: "Deterministic ChaCha8-seeded GPU-instanced foliage scatter volume rendered outside `StateDigest` (`v2.7.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "asset",
                field_type: "string",
                required: true,
                default: "\"builtin:box\"",
                description: "Mesh (3D) or texture/sprite (2D) asset key or builtin primitive.",
            },
            ComponentFieldMeta {
                name: "material",
                field_type: "string?",
                required: false,
                default: "null",
                description: "Optional shared `*.mat.json` material key.",
            },
            ComponentFieldMeta {
                name: "color",
                field_type: "string?",
                required: false,
                default: "\"#22c55e\"",
                description: "Optional tint override (`#RRGGBB[AA]`).",
            },
            ComponentFieldMeta {
                name: "areaShape",
                field_type: "\"box\" | \"disc\" | \"spline\" | \"terrain\"",
                required: false,
                default: "\"box\"",
                description: "Scatter distribution domain.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number]",
                required: false,
                default: "[8,8]",
                description: "Box half-extents `(x, z/y)`.",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "8.0",
                description: "Disc radius.",
            },
            ComponentFieldMeta {
                name: "splineEntity",
                field_type: "string?",
                required: false,
                default: "null",
                description: "Target entity carrying a `spline` when `areaShape == \"spline\"`.",
            },
            ComponentFieldMeta {
                name: "splineWidth",
                field_type: "number",
                required: false,
                default: "1.5",
                description: "Half-width scatter corridor along spline.",
            },
            ComponentFieldMeta {
                name: "terrainEntity",
                field_type: "string?",
                required: false,
                default: "null",
                description: "Target entity carrying a `terrain` when `areaShape == \"terrain\"`.",
            },
            ComponentFieldMeta {
                name: "count",
                field_type: "u32",
                required: false,
                default: "120",
                description: "Target instance count (`0..=4096`).",
            },
            ComponentFieldMeta {
                name: "minSpacing",
                field_type: "number",
                required: false,
                default: "0.45",
                description: "Minimum Poisson-like spacing between instances.",
            },
            ComponentFieldMeta {
                name: "slopeRangeDeg",
                field_type: "[number, number]",
                required: false,
                default: "[0,35]",
                description: "Allowed terrain slope angle range in degrees.",
            },
            ComponentFieldMeta {
                name: "heightRange",
                field_type: "[number, number]?",
                required: false,
                default: "null",
                description: "Optional terrain elevation range filter.",
            },
            ComponentFieldMeta {
                name: "scaleRange",
                field_type: "[number, number]",
                required: false,
                default: "[0.8,1.3]",
                description: "Uniform random scale range.",
            },
            ComponentFieldMeta {
                name: "randomYaw",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Apply deterministic random yaw rotation.",
            },
            ComponentFieldMeta {
                name: "castShadow",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Allow scattered instances to cast shadows.",
            },
            ComponentFieldMeta {
                name: "seed",
                field_type: "u64",
                required: false,
                default: "1",
                description: "ChaCha8 deterministic scatter seed.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle foliage rendering.",
            },
        ],
        example_json: r##"{"asset":"builtin:cylinder","material":"observatory_brass","areaShape":"disc","radius":11.0,"count":120,"seed":7}"##,
    },
    ComponentMeta {
        name: "dialogue",
        space: "both",
        summary: "Declarative localized Dialogue & Quest/Flag Graph component (`*.dialogue.json`, `v3.0.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "graph",
                field_type: "string",
                required: true,
                default: "\"\"",
                description: "Asset key referencing a `*.dialogue.json` document (`kind: \"dialogue\"`).",
            },
            ComponentFieldMeta {
                name: "autoStart",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Start the dialogue graph automatically on scene load.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Enable or disable this dialogue component.",
            },
        ],
        example_json: r##"{"graph":"sentinel_dialogue","autoStart":false,"enabled":true}"##,
    },
    ComponentMeta {
        name: "virtualCamera",
        space: "both",
        summary: "Priority-ranked virtual camera rig with smooth blending, deadzone, look-ahead, and trauma shake (`v3.0.0`, outside `StateDigest`).",
        fields: &[
            ComponentFieldMeta {
                name: "mode",
                field_type: "\"follow\" | \"orbit\" | \"rail\" | \"dolly\"",
                required: false,
                default: "\"follow\"",
                description: "Virtual camera tracking behavior.",
            },
            ComponentFieldMeta {
                name: "priority",
                field_type: "i32",
                required: false,
                default: "10",
                description: "Higher priority wins active camera selection.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether this virtual camera participates in selection.",
            },
            ComponentFieldMeta {
                name: "target",
                field_type: "string?",
                required: false,
                default: "null",
                description: "Target entity ID to track.",
            },
            ComponentFieldMeta {
                name: "offset",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,2.5,6.5]",
                description: "Camera position offset.",
            },
            ComponentFieldMeta {
                name: "targetOffset",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,1.2,0]",
                description: "Look-at offset added to target position.",
            },
            ComponentFieldMeta {
                name: "distance",
                field_type: "number",
                required: false,
                default: "7.0",
                description: "Orbit/dolly radius in metres (`> 0`).",
            },
            ComponentFieldMeta {
                name: "fov",
                field_type: "number?",
                required: false,
                default: "null",
                description: "Optional perspective FOV override in degrees `(1, 179)`.",
            },
            ComponentFieldMeta {
                name: "orthoSize",
                field_type: "number?",
                required: false,
                default: "null",
                description: "Optional orthographic vertical span override (`> 0`).",
            },
            ComponentFieldMeta {
                name: "deadzone",
                field_type: "[number, number]",
                required: false,
                default: "[0,0]",
                description: "Horizontal/vertical tracking deadzone.",
            },
            ComponentFieldMeta {
                name: "lookAhead",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Velocity look-ahead factor.",
            },
            ComponentFieldMeta {
                name: "railSpline",
                field_type: "string?",
                required: false,
                default: "null",
                description: "Spline entity ID used when `mode == \"rail\"`.",
            },
            ComponentFieldMeta {
                name: "railProgress",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Normalized `[0, 1]` progress along `railSpline`.",
            },
            ComponentFieldMeta {
                name: "blendCurve",
                field_type: "\"linear\" | \"cubic\" | \"ease-in-out\"",
                required: false,
                default: "\"cubic\"",
                description: "Cross-camera transition easing curve.",
            },
            ComponentFieldMeta {
                name: "blendDurationS",
                field_type: "number",
                required: false,
                default: "0.45",
                description: "Transition blend duration in seconds (`>= 0`).",
            },
        ],
        example_json: r##"{"mode":"follow","priority":20,"target":"orrery_beacon","offset":[0,3.6,5.4],"blendCurve":"cubic","blendDurationS":0.6}"##,
    },
    ComponentMeta {
        name: "boneSocket",
        space: "both",
        summary: "Pins an entity (lantern, weapon, VFX, sprite) to a live glTF skeletal joint transform (`v3.0.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "targetEntity",
                field_type: "string",
                required: true,
                default: "\"\"",
                description: "Entity ID carrying the target rig/transform.",
            },
            ComponentFieldMeta {
                name: "bone",
                field_type: "string",
                required: true,
                default: "\"hand_r\"",
                description: "Joint name (aliases `hand_r`/`hand_l`/`back`/`foot_l`/`foot_r` supported on 7-joint rigs).",
            },
            ComponentFieldMeta {
                name: "offset",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,0,0]",
                description: "Local socket translation offset.",
            },
            ComponentFieldMeta {
                name: "rotationEulerDeg",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,0,0]",
                description: "Local socket Euler XYZ rotation in degrees.",
            },
            ComponentFieldMeta {
                name: "scale",
                field_type: "[number, number, number]",
                required: false,
                default: "[1,1,1]",
                description: "Local socket scale multiplier.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle socket attachment.",
            },
        ],
        example_json: r##"{"targetEntity":"player","bone":"hand_r","offset":[0,-0.34,-0.2],"scale":[0.22,0.22,0.22]}"##,
    },
    ComponentMeta {
        name: "streamVolume",
        space: "both",
        summary: "Additive sub-scene/chunk streaming volume loaded and unloaded deterministically at tick boundaries (`v3.1.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "box|sphere",
                required: false,
                default: "\"box\"",
                description: "Proximity volume shape.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[6,4,6]",
                description: "Box half-extents (m).",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "6.0",
                description: "Sphere radius (m).",
            },
            ComponentFieldMeta {
                name: "subScene",
                field_type: "string",
                required: true,
                default: "—",
                description: "Relative `.scene.json` path to stream additively.",
            },
            ComponentFieldMeta {
                name: "prefix",
                field_type: "string",
                required: true,
                default: "—",
                description: "Deterministic ID prefix (`<prefix>::<id>`).",
            },
            ComponentFieldMeta {
                name: "loadRadius",
                field_type: "number",
                required: false,
                default: "8.0",
                description: "Distance from player to trigger additive load.",
            },
            ComponentFieldMeta {
                name: "unloadRadius",
                field_type: "number",
                required: false,
                default: "14.0",
                description: "Distance (`>= loadRadius`) to unload the streamed sub-scene.",
            },
            ComponentFieldMeta {
                name: "autoStream",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Stream automatically when player enters `loadRadius`.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Enable/disable streaming evaluation.",
            },
        ],
        example_json: r#"{"shape":"box","extents":[6,4,6],"subScene":"scenes/astral_vault.scene.json","prefix":"vault","loadRadius":5.0,"unloadRadius":9.0,"autoStream":false,"enabled":true}"#,
    },
    ComponentMeta {
        name: "spriteAnimator",
        space: "2d",
        summary: "Deterministic 2D sprite sheet flipbook animator referencing a `*.spritesheet.json` asset (`v3.1.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "sheet",
                field_type: "string",
                required: true,
                default: "—",
                description: "Asset key referencing a `SpriteSheetDocument` (`kind: \"spritesheet\"`).",
            },
            ComponentFieldMeta {
                name: "clip",
                field_type: "string",
                required: false,
                default: "\"idle\"",
                description: "Initial clip name.",
            },
            ComponentFieldMeta {
                name: "speed",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Playback speed multiplier.",
            },
            ComponentFieldMeta {
                name: "playing",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Start playing automatically.",
            },
            ComponentFieldMeta {
                name: "loop",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Loop clip playback.",
            },
            ComponentFieldMeta {
                name: "autoLocomotion",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Switch idle/walk/jump clips from velocity and grounding.",
            },
            ComponentFieldMeta {
                name: "flipXFromVelocity",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Flip sprite horizontally when moving along `-X`.",
            },
            ComponentFieldMeta {
                name: "idleClip",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional override clip name for idle.",
            },
            ComponentFieldMeta {
                name: "walkClip",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional override clip name for walk/run.",
            },
            ComponentFieldMeta {
                name: "jumpClip",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional override clip name for jump.",
            },
        ],
        example_json: r#"{"sheet":"explorer_sheet","clip":"idle","speed":1.0,"playing":true,"loop":true,"autoLocomotion":true,"flipXFromVelocity":true}"#,
    },
    ComponentMeta {
        name: "stats",
        space: "both",
        summary: "Declarative RPG stats (HP/stamina/mana), team affinity, attributes, and timed status effects (`v3.2.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "hp",
                field_type: "number",
                required: false,
                default: "100.0",
                description: "Current health.",
            },
            ComponentFieldMeta {
                name: "maxHp",
                field_type: "number",
                required: false,
                default: "100.0",
                description: "Maximum health.",
            },
            ComponentFieldMeta {
                name: "stamina",
                field_type: "number",
                required: false,
                default: "100.0",
                description: "Current stamina.",
            },
            ComponentFieldMeta {
                name: "maxStamina",
                field_type: "number",
                required: false,
                default: "100.0",
                description: "Maximum stamina.",
            },
            ComponentFieldMeta {
                name: "mana",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Current mana.",
            },
            ComponentFieldMeta {
                name: "maxMana",
                field_type: "number",
                required: false,
                default: "0.0",
                description: "Maximum mana.",
            },
            ComponentFieldMeta {
                name: "team",
                field_type: "string",
                required: false,
                default: "\"neutral\"",
                description: "Team identifier used for friendly-fire filtering.",
            },
            ComponentFieldMeta {
                name: "attributes",
                field_type: "map<string,number>",
                required: false,
                default: "{}",
                description: "Named numeric attributes modified by gear/status effects.",
            },
            ComponentFieldMeta {
                name: "activeEffects",
                field_type: "StatusEffectSpec[]",
                required: false,
                default: "[]",
                description: "Initial timed `add`/`multiply`/`dot`/`regen` status effects.",
            },
            ComponentFieldMeta {
                name: "destroyOnZeroHp",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Deactivate entity automatically when HP reaches 0.",
            },
            ComponentFieldMeta {
                name: "hitReactionStrength",
                field_type: "number",
                required: false,
                default: "0.6",
                description: "Procedural hit-reaction impulse amplitude on damage.",
            },
            ComponentFieldMeta {
                name: "cameraShakeOnHit",
                field_type: "number",
                required: false,
                default: "0.25",
                description: "Non-digested trauma camera shake impulse on damage.",
            },
        ],
        example_json: r#"{"hp":100,"maxHp":100,"stamina":100,"maxStamina":100,"team":"player","attributes":{"attack":15,"defense":5}}"#,
    },
    ComponentMeta {
        name: "hitbox",
        space: "both",
        summary: "Offensive combat volume delivering damage, knockback, and optional status effects to opposing hurtboxes (`v3.2.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "box|sphere",
                required: false,
                default: "\"box\"",
                description: "Volume shape.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[0.6,0.6,0.6]",
                description: "Box half-extents (m).",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "0.6",
                description: "Sphere radius (m).",
            },
            ComponentFieldMeta {
                name: "offset",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,0,0]",
                description: "Local center offset.",
            },
            ComponentFieldMeta {
                name: "damage",
                field_type: "number",
                required: false,
                default: "10.0",
                description: "Base damage dealt.",
            },
            ComponentFieldMeta {
                name: "knockback",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,1.5,-4]",
                description: "Knockback velocity impulse.",
            },
            ComponentFieldMeta {
                name: "team",
                field_type: "string",
                required: false,
                default: "\"neutral\"",
                description: "Attacking team (same non-neutral team ignored).",
            },
            ComponentFieldMeta {
                name: "layer",
                field_type: "u32",
                required: false,
                default: "1",
                description: "Hitbox collision layer bitmask.",
            },
            ComponentFieldMeta {
                name: "mask",
                field_type: "u32",
                required: false,
                default: "4294967295",
                description: "Hurtbox layer filter bitmask.",
            },
            ComponentFieldMeta {
                name: "hitId",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional swing ID for per-target deduplication.",
            },
            ComponentFieldMeta {
                name: "active",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Whether the hitbox is currently active.",
            },
            ComponentFieldMeta {
                name: "statusEffect",
                field_type: "StatusEffectSpec",
                required: false,
                default: "null",
                description: "Optional status effect applied on hit.",
            },
        ],
        example_json: r#"{"shape":"sphere","radius":1.2,"damage":18,"knockback":[0,2.0,-3.5],"team":"enemy","active":true}"#,
    },
    ComponentMeta {
        name: "hurtbox",
        space: "both",
        summary: "Defensive combat receiver with invulnerability frames and damage multiplier (`v3.2.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "box|sphere",
                required: false,
                default: "\"box\"",
                description: "Volume shape.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[0.5,0.9,0.5]",
                description: "Box half-extents (m).",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "0.6",
                description: "Sphere radius (m).",
            },
            ComponentFieldMeta {
                name: "offset",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,0,0]",
                description: "Local center offset.",
            },
            ComponentFieldMeta {
                name: "team",
                field_type: "string",
                required: false,
                default: "\"neutral\"",
                description: "Defending team identifier.",
            },
            ComponentFieldMeta {
                name: "layer",
                field_type: "u32",
                required: false,
                default: "1",
                description: "Hurtbox layer bitmask.",
            },
            ComponentFieldMeta {
                name: "iFramesS",
                field_type: "number",
                required: false,
                default: "0.35",
                description: "Post-hit invulnerability duration (s).",
            },
            ComponentFieldMeta {
                name: "damageMultiplier",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "Incoming damage scaling factor.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Enable/disable hurtbox reception.",
            },
        ],
        example_json: r#"{"shape":"box","extents":[0.5,0.9,0.5],"team":"player","iFramesS":0.4,"damageMultiplier":1.0}"#,
    },
    ComponentMeta {
        name: "inventory",
        space: "both",
        summary: "Slot-based inventory referencing an `*.items.json` database with stacking, equipment `boneSocket` auto-binding, and loot rolls (`v3.2.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "database",
                field_type: "string",
                required: true,
                default: "—",
                description: "Asset key referencing an `ItemDatabaseDocument` (`kind: \"items\"`).",
            },
            ComponentFieldMeta {
                name: "capacity",
                field_type: "u32",
                required: false,
                default: "24",
                description: "Maximum number of item stacks.",
            },
            ComponentFieldMeta {
                name: "items",
                field_type: "InventoryStack[]",
                required: false,
                default: "[]",
                description: "Initial `{ item, count }` stacks.",
            },
            ComponentFieldMeta {
                name: "equipped",
                field_type: "map<string,string>",
                required: false,
                default: "{}",
                description: "Map of `equipSlot -> itemId` auto-attached to matching `boneSocket`.",
            },
            ComponentFieldMeta {
                name: "lootTable",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional loot table rolled deterministically on spawn.",
            },
        ],
        example_json: r#"{"database":"observatory_items","capacity":16,"items":[{"item":"aether_shard","count":2}],"equipped":{"hand_r":"relic_lantern"}}"#,
    },
    ComponentMeta {
        name: "forceVolume",
        space: "both",
        summary: "Deterministic buoyancy, wind, gravity override, or jump-pad volume affecting dynamic bodies and controllers (`v3.2.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "kind",
                field_type: "buoyancy|wind|gravity|jumpPad",
                required: false,
                default: "\"wind\"",
                description: "Physical force behavior.",
            },
            ComponentFieldMeta {
                name: "shape",
                field_type: "box|sphere",
                required: false,
                default: "\"box\"",
                description: "Volume shape.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[3,2,3]",
                description: "Box half-extents (m).",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "3.0",
                description: "Sphere radius (m).",
            },
            ComponentFieldMeta {
                name: "force",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,12,0]",
                description: "Force/acceleration or jump-pad impulse vector.",
            },
            ComponentFieldMeta {
                name: "fluidDensity",
                field_type: "number",
                required: false,
                default: "1.2",
                description: "Buoyancy density multiplier.",
            },
            ComponentFieldMeta {
                name: "drag",
                field_type: "number",
                required: false,
                default: "0.25",
                description: "Linear velocity damping inside the volume.",
            },
            ComponentFieldMeta {
                name: "surfaceY",
                field_type: "number",
                required: false,
                default: "null",
                description: "Optional water surface height for buoyancy.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle volume forces.",
            },
        ],
        example_json: r#"{"kind":"wind","shape":"box","extents":[2.5,4,2.5],"force":[0,14,0],"drag":0.15,"enabled":true}"#,
    },
    ComponentMeta {
        name: "vehicle",
        space: "both",
        summary: "Deterministic raycast suspension vehicle with steerable/driven wheels and script controls (`v3.2.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "wheels",
                field_type: "VehicleWheelSpec[]",
                required: true,
                default: "4-wheel rig",
                description: "Wheel offsets, rest lengths, radii, and steer/drive flags.",
            },
            ComponentFieldMeta {
                name: "suspensionStiffness",
                field_type: "number",
                required: false,
                default: "28.0",
                description: "Spring stiffness coefficient.",
            },
            ComponentFieldMeta {
                name: "suspensionDamping",
                field_type: "number",
                required: false,
                default: "4.5",
                description: "Spring damping coefficient.",
            },
            ComponentFieldMeta {
                name: "maxSpeed",
                field_type: "number",
                required: false,
                default: "14.0",
                description: "Top horizontal speed (m/s).",
            },
            ComponentFieldMeta {
                name: "engineForce",
                field_type: "number",
                required: false,
                default: "18.0",
                description: "Throttle acceleration magnitude.",
            },
            ComponentFieldMeta {
                name: "brakeForce",
                field_type: "number",
                required: false,
                default: "20.0",
                description: "Braking deceleration magnitude.",
            },
            ComponentFieldMeta {
                name: "maxSteerDeg",
                field_type: "number",
                required: false,
                default: "28.0",
                description: "Maximum steering angle in degrees.",
            },
            ComponentFieldMeta {
                name: "driverControlled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Read move input directly when enabled.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle vehicle physics.",
            },
        ],
        example_json: r#"{"suspensionStiffness":28,"suspensionDamping":4.5,"maxSpeed":14,"engineForce":18,"brakeForce":20,"maxSteerDeg":28}"#,
    },
    ComponentMeta {
        name: "destructible",
        space: "both",
        summary: "Fracture-swap prop that shatters into ChaCha8-scattered shard entities and rolls optional loot when HP reaches 0 (`v3.2.0`).",
        fields: &[
            ComponentFieldMeta {
                name: "hp",
                field_type: "number",
                required: false,
                default: "30.0",
                description: "Current structural health.",
            },
            ComponentFieldMeta {
                name: "maxHp",
                field_type: "number",
                required: false,
                default: "30.0",
                description: "Maximum structural health.",
            },
            ComponentFieldMeta {
                name: "shardCount",
                field_type: "u32",
                required: false,
                default: "6",
                description: "Number of shard entities spawned on fracture.",
            },
            ComponentFieldMeta {
                name: "shardMesh",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional mesh asset key for fracture shards.",
            },
            ComponentFieldMeta {
                name: "shardColor",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional hex color override for shards.",
            },
            ComponentFieldMeta {
                name: "shardImpulse",
                field_type: "number",
                required: false,
                default: "5.0",
                description: "Radial launch impulse applied to shards.",
            },
            ComponentFieldMeta {
                name: "shardLifetimeS",
                field_type: "number",
                required: false,
                default: "3.0",
                description: "Seconds before shards expire.",
            },
            ComponentFieldMeta {
                name: "lootDatabase",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional `*.items.json` asset key for loot drops.",
            },
            ComponentFieldMeta {
                name: "lootTable",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional loot table ID rolled on shatter.",
            },
            ComponentFieldMeta {
                name: "seed",
                field_type: "u64",
                required: false,
                default: "1",
                description: "Deterministic ChaCha8 seed for shard scatter and loot.",
            },
            ComponentFieldMeta {
                name: "broken",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Whether the prop is already fractured.",
            },
        ],
        example_json: r#"{"hp":20,"maxHp":20,"shardCount":6,"shardImpulse":5.0,"lootDatabase":"observatory_items","lootTable":"urn_loot","seed":7}"#,
    },
    ComponentMeta {
        name: "gpuParticles",
        space: "both",
        summary: "GPU compute particle system (1k–65k particles) with 3D curl-noise turbulence, weather presets, flipbooks, soft depth fade, and depth collision (`v3.3.0`, strictly outside `StateDigest`).",
        fields: &[
            ComponentFieldMeta {
                name: "preset",
                field_type: "custom|rain|snow|embers|spores|dust",
                required: false,
                default: "\"embers\"",
                description: "Built-in particle motion/weather preset.",
            },
            ComponentFieldMeta {
                name: "count",
                field_type: "u32",
                required: false,
                default: "16384",
                description: "Active GPU particle count (`1..=65536`).",
            },
            ComponentFieldMeta {
                name: "boundsExtents",
                field_type: "[number, number, number]",
                required: false,
                default: "[12,8,12]",
                description: "Simulation/wrap volume half-extents (m).",
            },
            ComponentFieldMeta {
                name: "velocity",
                field_type: "[number, number, number]",
                required: false,
                default: "[0,0.8,0]",
                description: "Base drift velocity.",
            },
            ComponentFieldMeta {
                name: "gravity",
                field_type: "number",
                required: false,
                default: "-0.25",
                description: "Vertical acceleration (m/s²).",
            },
            ComponentFieldMeta {
                name: "turbulenceStrength",
                field_type: "number",
                required: false,
                default: "1.2",
                description: "3D curl-noise turbulence force.",
            },
            ComponentFieldMeta {
                name: "turbulenceFrequency",
                field_type: "number",
                required: false,
                default: "0.35",
                description: "Spatial noise frequency.",
            },
            ComponentFieldMeta {
                name: "sizeRange",
                field_type: "[number, number]",
                required: false,
                default: "[0.06,0.16]",
                description: "Min/max billboard size.",
            },
            ComponentFieldMeta {
                name: "lifetimeRange",
                field_type: "[number, number]",
                required: false,
                default: "[2.0,5.0]",
                description: "Min/max particle lifetime (s).",
            },
            ComponentFieldMeta {
                name: "colorStart",
                field_type: "hex",
                required: false,
                default: "\"#fde047cc\"",
                description: "Birth color (sRGB hex).",
            },
            ComponentFieldMeta {
                name: "colorEnd",
                field_type: "hex",
                required: false,
                default: "\"#f9731600\"",
                description: "Death color (sRGB hex).",
            },
            ComponentFieldMeta {
                name: "texture",
                field_type: "string",
                required: false,
                default: "null",
                description: "Optional texture/flipbook asset key.",
            },
            ComponentFieldMeta {
                name: "flipbookGrid",
                field_type: "[u32, u32]",
                required: false,
                default: "null",
                description: "Optional `[cols, rows]` flipbook subdivision.",
            },
            ComponentFieldMeta {
                name: "softDepthFade",
                field_type: "number",
                required: false,
                default: "0.5",
                description: "Depth soft-intersection fade distance (m).",
            },
            ComponentFieldMeta {
                name: "depthCollision",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Bounce particles off scene depth buffer.",
            },
            ComponentFieldMeta {
                name: "collisionBounce",
                field_type: "number",
                required: false,
                default: "0.35",
                description: "Restitution when depth collision triggers.",
            },
            ComponentFieldMeta {
                name: "seed",
                field_type: "u64",
                required: false,
                default: "1",
                description: "Deterministic visual spawn seed.",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Toggle particle simulation and draw.",
            },
        ],
        example_json: r#"{"preset":"embers","count":16384,"boundsExtents":[16,8,16],"turbulenceStrength":1.2,"softDepthFade":0.5,"enabled":true}"#,
    },
    ComponentMeta {
        name: "postFxVolume",
        space: "both",
        summary: "Localized priority-ranked post-processing & `.cube` 3D LUT color grading volume (`v3.3.0`, strictly outside `StateDigest`).",
        fields: &[
            ComponentFieldMeta {
                name: "shape",
                field_type: "box|sphere",
                required: false,
                default: "\"box\"",
                description: "Volume shape.",
            },
            ComponentFieldMeta {
                name: "extents",
                field_type: "[number, number, number]",
                required: false,
                default: "[8,5,8]",
                description: "Box half-extents (m).",
            },
            ComponentFieldMeta {
                name: "radius",
                field_type: "number",
                required: false,
                default: "8.0",
                description: "Sphere radius (m).",
            },
            ComponentFieldMeta {
                name: "blendDistance",
                field_type: "number",
                required: false,
                default: "2.5",
                description: "Smooth falloff distance outside the volume.",
            },
            ComponentFieldMeta {
                name: "priority",
                field_type: "i32",
                required: false,
                default: "10",
                description: "Higher priority overrides lower overlapping volumes.",
            },
            ComponentFieldMeta {
                name: "global",
                field_type: "boolean",
                required: false,
                default: "false",
                description: "Apply globally regardless of camera position.",
            },
            ComponentFieldMeta {
                name: "exposure",
                field_type: "number",
                required: false,
                default: "null",
                description: "Exposure multiplier override.",
            },
            ComponentFieldMeta {
                name: "bloomIntensity",
                field_type: "number",
                required: false,
                default: "null",
                description: "Bloom strength override.",
            },
            ComponentFieldMeta {
                name: "vignette",
                field_type: "number",
                required: false,
                default: "null",
                description: "Vignette override (`0..=1`).",
            },
            ComponentFieldMeta {
                name: "saturation",
                field_type: "number",
                required: false,
                default: "null",
                description: "Saturation multiplier override.",
            },
            ComponentFieldMeta {
                name: "contrast",
                field_type: "number",
                required: false,
                default: "null",
                description: "Contrast multiplier override.",
            },
            ComponentFieldMeta {
                name: "temperature",
                field_type: "number",
                required: false,
                default: "null",
                description: "Warm/cool balance shift (`-1..=1`).",
            },
            ComponentFieldMeta {
                name: "tint",
                field_type: "number",
                required: false,
                default: "null",
                description: "Green/magenta tint shift (`-1..=1`).",
            },
            ComponentFieldMeta {
                name: "lutAsset",
                field_type: "string",
                required: false,
                default: "null",
                description: "Asset key referencing an Adobe `.cube` 3D LUT (`kind: \"lut\"`).",
            },
            ComponentFieldMeta {
                name: "lutIntensity",
                field_type: "number",
                required: false,
                default: "1.0",
                description: "3D LUT blend strength (`0..=1`).",
            },
            ComponentFieldMeta {
                name: "enabled",
                field_type: "boolean",
                required: false,
                default: "true",
                description: "Enable/disable grading volume.",
            },
        ],
        example_json: r#"{"shape":"box","extents":[12,8,12],"blendDistance":3.0,"priority":10,"global":true,"exposure":1.08,"temperature":0.1,"lutAsset":"astral_lut","lutIntensity":0.65}"#,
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

struct SearchDoc {
    kind: &'static str,
    id: &'static str,
    summary: &'static str,
    keywords: String,
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the" | "a" | "an" | "of" | "to" | "in" | "for" | "and" | "or" | "is" | "on" | "with"
    )
}

fn tokenize_search_text(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = input.to_ascii_lowercase();
    // Preserve hyphen/dot/underscore compound identifiers as well as their individual sub-terms.
    for raw in lower
        .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':' | '/')))
    {
        let compound = raw.trim_matches(['-', '_', '.', ':', '/']);
        if compound.is_empty() {
            continue;
        }
        if !is_stopword(compound) {
            out.push(compound.to_string());
        }
        if compound
            .chars()
            .any(|c| matches!(c, '-' | '_' | '.' | ':' | '/'))
        {
            for part in compound.split(['-', '_', '.', ':', '/']) {
                if !part.is_empty() && part != compound && !is_stopword(part) {
                    out.push(part.to_string());
                }
            }
        }
    }
    out
}

fn build_search_corpus() -> Vec<SearchDoc> {
    let mut docs = Vec::new();
    for c in COMPONENTS {
        let mut kw = String::with_capacity(256);
        kw.push_str(c.space);
        for f in c.fields {
            kw.push(' ');
            kw.push_str(f.name);
            kw.push(' ');
            kw.push_str(f.field_type);
            kw.push(' ');
            kw.push_str(f.description);
        }
        docs.push(SearchDoc {
            kind: "component",
            id: c.name,
            summary: c.summary,
            keywords: kw,
        });
    }
    for r in all_rules() {
        docs.push(SearchDoc {
            kind: "rule",
            id: r.code,
            summary: r.summary,
            keywords: r.remediation.to_string(),
        });
    }
    for asset in BUILTIN_ASSETS {
        docs.push(SearchDoc {
            kind: "builtin-asset",
            id: asset,
            summary: "Built-in procedural primitive mesh/quad.",
            keywords: "primitive mesh asset geometry".to_string(),
        });
    }
    for act in BUILTIN_UI_ACTIONS {
        docs.push(SearchDoc {
            kind: "ui-action",
            id: act.action,
            summary: act.summary,
            keywords: format!(
                "{} button action ui click graphics overlay settings pause reset scale",
                act.pattern
            ),
        });
    }
    for ev in BUILTIN_RUNTIME_EVENTS {
        docs.push(SearchDoc {
            kind: "event",
            id: ev.name,
            summary: ev.summary,
            keywords: format!("event {} {} onEvent", ev.source, ev.payload_schema),
        });
    }
    for (id, summary, kw) in [
        (
            "container",
            "Flexbox layout wrapper widget in `SceneDocument.ui`.",
            "ui widget layout flex direction alignItems justifyContent gap padding width height",
        ),
        (
            "panel",
            "Styled rounded surface card widget in `SceneDocument.ui`.",
            "ui widget background border borderColor borderWidth borderRadius padding opacity",
        ),
        (
            "text",
            "Localized/bound text label widget supporting `textKey` and `{binding}` templates.",
            "ui widget text textKey color fontSize binding template",
        ),
        (
            "button",
            "Interactive clickable button widget that emits `ui-click` and optional `<action>` events.",
            "ui widget button action ui-click hover pressed graphics overlay reset pause",
        ),
        (
            "badge",
            "Compact pill/label status indicator widget in `SceneDocument.ui`.",
            "ui widget badge text textKey color background borderRadius status",
        ),
        (
            "progress-bar",
            "Determinate progress meter widget driven by `value` and `max`, with optional `segments`, `segmentGapPx`, `orientation` (`horizontal|vertical`), and `segmentColor`.",
            "ui widget progress-bar value max color background borderRadius segments segmentGapPx orientation segmentColor",
        ),
        (
            "image",
            "Layout image widget inside `SceneDocument.ui` supporting `imageAsset`, `slice`, and `imageRendering` (`auto|pixelated`).",
            "ui widget image imageAsset width height widthPct heightPct opacity imageRendering pixelated",
        ),
        (
            "spacer",
            "Flexible empty spacing widget inside `SceneDocument.ui`.",
            "ui widget spacer flexGrow gap width height",
        ),
        (
            "ui-style",
            "Flexbox and visual styling properties for `UiNode.style` including `fontAsset`, `fontAntiAlias`, `imageRendering`, `slice`, and `sliceInsetsContent`.",
            "display direction alignItems justifyContent position top right bottom left width height minWidth minHeight widthPct heightPct flexGrow padding gap background borderColor color borderWidth borderRadius fontSize opacity fontAsset fontAntiAlias imageRendering pixelated slice sliceInsetsContent",
        ),
        (
            "ui-bindings",
            "Declarative reactive property bindings on `UiNode.bindings` (`visible`, `value`, `max`, `min`, `imageAsset`, `text`, `color`, `background`).",
            "ui bindings reactive state visible imageAsset value text",
        ),
    ] {
        docs.push(SearchDoc {
            kind: "ui-widget",
            id,
            summary,
            keywords: kw.to_string(),
        });
    }
    for (id, summary, kw) in [
        (
            "window",
            "Window dimensions, title, windowMode, resizable, renderWidth/renderHeight, presentMode, fpsCap, and builtinGraphicsOverlay config in `zulvox.project.json`.",
            "manifest window width height title windowMode resizable renderWidth renderHeight presentMode fpsCap builtinGraphicsOverlay",
        ),
        (
            "window.windowMode",
            "Native Play window presentation mode (`WindowMode`): `\"windowed\"` (default), `\"windowed_fullscreen\"` (alias `borderless_fullscreen` / `borderless`), or `\"fullscreen\"`.",
            "manifest window windowMode windowed windowed_fullscreen borderless_fullscreen fullscreen display",
        ),
        (
            "window.resizable",
            "Whether the windowed frame is resizable (`true` by default).",
            "manifest window resizable windowed",
        ),
        (
            "window.renderWidth",
            "Optional decoupled internal render resolution width (`64..=7680`, paired with `renderHeight`; `None` follows display/renderScale).",
            "manifest window renderWidth renderHeight decoupled render resolution supersampling upscaler",
        ),
        (
            "settings.windowMode",
            "User-selected window mode (`windowed`, `windowed_fullscreen`, `fullscreen`) and per-bus audio volumes (`audioMusic`, `audioSfx`, `audioAmbient`, `audioUi`) persisted in `settings.json`.",
            "settings windowMode audioMusic audioSfx audioAmbient audioUi renderWidth renderHeight",
        ),
        (
            "window.builtinGraphicsOverlay",
            "Controls the built-in Graphics Settings overlay: `\"button\"` (default), `\"hotkey_only\"`, or `\"disabled\"` (emits `ui-escape` on Escape).",
            "manifest window builtinGraphicsOverlay graphics overlay modal button hotkey_only disabled F10 Escape ui-escape",
        ),
        (
            "ui.scaleMode",
            "Project UI scaling mode in `zulvox.project.json`: `\"dpi\"` (default), `\"reference_height\"`, or `\"physical\"`.",
            "manifest ui scaleMode hidpi 4k scale_factor dpi reference_height physical",
        ),
        (
            "ui.referenceHeight",
            "Reference logical height (default 720) used when `ui.scaleMode` is `\"reference_height\"`.",
            "manifest ui referenceHeight hidpi scaling 720 1080 4k",
        ),
        (
            "ui.validationViewports",
            "Optional list of `[width, height]` viewports audited by `ui_check`, `critic_check_ui`, and `ui_write`.",
            "manifest ui validationViewports ui_check ui_write critic_check_ui 800x600 1280x720 1920x1080",
        ),
        (
            "ui.sampleBindings",
            "Optional sample `{binding}` values used during `ui_check`, `critic_check_ui`, and `ui_write` layout audits.",
            "manifest ui sampleBindings binding template overflow ui_check ui_write",
        ),
        (
            "ui.defaultFontAsset",
            "Optional default `AssetKind::Font` key or relative font path (`.ttf`, `.otf`, `.font.json`, `.fnt`) used by all UI text widgets when `UiStyle.fontAsset` is omitted.",
            "manifest ui defaultFontAsset fontAsset font ttf otf fnt bitmap",
        ),
        (
            "scene.meta.sceneKind",
            "Optional scene role (`\"gameplay\"` [default], `\"cutscene\"`, or `\"menu\"`); `cutscene` and `menu` scenes skip `player-spawn` and `playtest-no-player` checks.",
            "scene meta sceneKind gameplay cutscene menu player-spawn",
        ),
        (
            "settings.uiScale",
            "User-adjustable UI scale factor override persisted in `settings.json` (`None` = Auto, clamped `0.5..=4.0`).",
            "settings uiScale graphics overlay modal row 15 auto hidpi 4k",
        ),
        (
            "render.profile",
            "Project render tier in `zulvox.project.json`: `\"standard\"` (forward) or `\"hd\"` (deferred, GI, clouds, ocean).",
            "manifest render profile standard hd deferred shadows postfx dxr",
        ),
        (
            "physics.tickRate",
            "Fixed deterministic simulation tick rate in Hz (`1..=240`, default `60`).",
            "manifest physics tickRate gravity fixed timestep determinism",
        ),
        (
            "multiplayer",
            "Optional rollback networking and local split-screen config on `ProjectManifest` or `SceneMeta`.",
            "manifest multiplayer maxPlayers maxRollbackFrames inputDelayFrames splitScreen playerIndex",
        ),
        (
            "distribution",
            "Optional cross-platform packaging, web backend, mobile, and code-signing metadata.",
            "manifest distribution version bundleId androidPackage webBackend webSri signingIdentity",
        ),
    ] {
        docs.push(SearchDoc {
            kind: "manifest",
            id,
            summary,
            keywords: kw.to_string(),
        });
    }
    for (id, summary, kw) in [
        (
            "init",
            "Optional script lifecycle hook called once when an entity is initialized.",
            "script lifecycle BehaviourModule init ctx",
        ),
        (
            "update",
            "Optional per-entity script hook called once per simulation tick.",
            "script lifecycle BehaviourModule update dt ctx",
        ),
        (
            "updateAll",
            "Optional batched script hook called once per module per tick with TypedArray helpers.",
            "script lifecycle BehaviourModule updateAll batch Float32Array Int32Array",
        ),
        (
            "onTrigger",
            "Optional script hook called on sensor/trigger overlap `\"enter\"` or `\"exit\"`.",
            "script lifecycle BehaviourModule onTrigger sensor collider",
        ),
        (
            "onCollision",
            "Optional script hook called on solid physics contact `\"start\"` or `\"end\"`.",
            "script lifecycle BehaviourModule onCollision physics contact",
        ),
        (
            "onEvent",
            "Optional script hook receiving broadcast/targeted events, including pre-tick `ui-click`, `<action>`, `ui-escape`, and `mouse-look-state`.",
            "script lifecycle BehaviourModule onEvent ui-click action ui-escape mouse-look-state button",
        ),
        (
            "onReset",
            "Optional script lifecycle hook called after `ui-reset` or `POST /reset` restores the tick-0 snapshot (not called on raw rollback `restore`).",
            "script lifecycle BehaviourModule onReset ui-reset reset save sync",
        ),
        (
            "ctx.graphics.openBuiltinOverlay",
            "Opens the built-in Graphics Settings overlay modal (`gfx-overlay-modal`) from a gameplay script.",
            "script api graphics openBuiltinOverlay closeBuiltinOverlay overlay modal button settings",
        ),
        (
            "ctx.save",
            "Persistent SHA-256 checksummed save slot API (`list`, `read`, `write`, `delete`).",
            "script api save slot persistence checksum onReset",
        ),
        (
            "ctx.events",
            "Simulation event bus (`emit`, `emitTo`) delivering events to `onEvent` hooks.",
            "script api events emit emitTo onEvent",
        ),
        (
            "ctx.world",
            "World queries, spawning, raycasting, and bulk TypedArray helpers.",
            "script api world find query positions nearestMany raycastMany raycast overlaps spawn despawn",
        ),
        (
            "ctx.input",
            "Per-player input state view (`axis`, `pressed`, `held`, `released`, `player`, `isTriggered`, `justTriggered`, `rebind`, `rumble`, `pushContext`, `popContext`).",
            "script api input axis pressed held released player look_delta isTriggered justTriggered rebind rumble pushContext popContext context stack",
        ),
        (
            "ctx.ui",
            "Runtime UI mutation and focus API (`exists`, `setVisible`, `setText`, `setImage`, `setValue`, `setStyle`, `focus`) kept strictly outside `StateDigest`.",
            "script api ui ctx.ui exists setVisible setText setImage setValue setStyle focus runtime overrides bindings",
        ),
        (
            "ctx.audio",
            "Runtime music and bus DSP control (`playMusic`, `stopBus`, `restartStem`, `setMusicState`, `setBusFilter`, `setBusReverb`, `setBusDucking`) kept outside `StateDigest`.",
            "script api audio ctx.audio playMusic stopBus restartStem setMusicState setBusFilter setBusReverb setBusDucking loopStartS loopEndS persistent",
        ),
        (
            "ctx.time.setSimulationPaused",
            "Modal simulation pause toggle (`ctx.time.setSimulationPaused`, `ctx.time.simulationPaused`) paired with `ScriptComponent.runWhilePaused`.",
            "script api time setSimulationPaused simulationPaused modal pause runWhilePaused",
        ),
        (
            "EntityHandle.setSpriteAsset",
            "Runtime sprite visual overrides (`setSpriteAsset`, `setSpriteFlip`, `setSpriteColor`, `setSpritePalette`, `setSpriteVisible`, `spriteVisible`) kept outside `StateDigest`.",
            "script api sprite setSpriteAsset setSpriteFlip setSpriteColor setSpritePalette setSpriteVisible spriteVisible paletteLut",
        ),
    ] {
        docs.push(SearchDoc {
            kind: "script-api",
            id,
            summary,
            keywords: kw.to_string(),
        });
    }
    for (id, summary, kw) in [
        (
            "hidpi-ui-scaling",
            "Logical pixel UI layout using `ui.scaleMode`, window `scale_factor`, `SettingsDocument.uiScale`, and 1024x1024 mipmapped TTF atlas.",
            "guide hidpi 4k scale_factor uiScale logical viewport font atlas taffy",
        ),
        (
            "graphics-overlay",
            "Built-in `[F10]` / `Escape` Graphics Settings modal (`gfx-overlay-modal`) with 16 rows including UI Scale.",
            "guide graphics overlay modal gfx-overlay-modal F10 Escape ui-open-graphics-settings uiScale button",
        ),
        (
            "query-api-ui-and-reset",
            "Query API routes `GET /ui`, `GET /ui/layout`, `POST /ui/click` (`{ nodeId }` or `{ x, y }`), and `POST /reset`.",
            "guide query api GET /ui POST /ui/click POST /reset ui-click nodeId reset",
        ),
        (
            "selftest-ui-click",
            "Self-test scenario fields (`scene`, `seedState`, `saveData`), steps (`{ \"uiClick\": \"<nodeId>\" }`, `{ \"reset\": true }`), and assertions (`overlayOpen`, `paused`, `uiTextContains`, `spriteAnimClip`, `entityVisible`, `uiVisible`, `uiImageAsset`), plus CLI `--scene` and MCP `critic_selftest.scene`.",
            "guide selftest uiClick reset overlayOpen paused uiTextContains scene seedState saveData spriteAnimClip entityVisible uiVisible uiImageAsset --scene critic_selftest",
        ),
        (
            "custom-bitmap-fonts",
            "Custom fonts (`FontDocument` `*.font.json`, BMFont `.fnt`, `.ttf`/`.otf`) via `ui.defaultFontAsset` and `UiStyle.{fontAsset, fontAntiAlias, imageRendering, sliceInsetsContent}`, segmented `ProgressBar` (`segments`, `segmentGapPx`, `orientation`, `segmentColor`), and rules `font-invalid` / `ui-slice-overlap`.",
            "guide font FontDocument bitmap fnt ttf otf defaultFontAsset fontAsset fontAntiAlias imageRendering pixelated sliceInsetsContent segments segmentGapPx orientation segmentColor font-invalid ui-slice-overlap",
        ),
        (
            "modal-pause-input-stack",
            "Modal pause and input context masking via `ScriptComponent.runWhilePaused`, `ctx.time.{setSimulationPaused, simulationPaused}`, and `ctx.input.{pushContext, popContext}` with automatic scene-transition resets.",
            "guide modal pause runWhilePaused setSimulationPaused simulationPaused pushContext popContext input context stack scene transition",
        ),
        (
            "export-target-parity",
            "Feature parity across native desktop (`windows`, `linux`, `macos`), mobile scaffolds (`android`, `ios`), and `web` (WebGPU/WebGL2/Canvas2D preview without QuickJS or `SceneDocument.ui`).",
            "guide export target parity web native windows linux macos android ios quickjs scene ui",
        ),
    ] {
        docs.push(SearchDoc {
            kind: "guide",
            id,
            summary,
            keywords: kw.to_string(),
        });
    }
    docs
}

/// Tokenized, IDF-weighted multi-term search across components, rules, built-in assets,
/// UI widgets, built-in UI actions, runtime events, manifest fields, `@zulvox/api`, and guides.
pub fn search_explain(query: &str) -> Vec<ExplainHit> {
    let corpus = build_search_corpus();
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return corpus
            .into_iter()
            .map(|d| ExplainHit {
                kind: d.kind,
                id: d.id,
                summary: d.summary,
            })
            .collect();
    }

    let q_lower = trimmed.to_ascii_lowercase();
    let q_tokens = tokenize_search_text(&q_lower);
    let unique_q: BTreeSet<String> = q_tokens.into_iter().collect();
    if unique_q.is_empty() {
        return Vec::new();
    }

    struct PreparedDoc {
        kind: &'static str,
        id: &'static str,
        summary: &'static str,
        id_lower: String,
        summary_lower: String,
        kw_lower: String,
        id_tokens: BTreeSet<String>,
        summary_tokens: BTreeSet<String>,
        kw_tokens: BTreeSet<String>,
    }

    let prepared: Vec<PreparedDoc> = corpus
        .into_iter()
        .map(|d| {
            let id_lower = d.id.to_ascii_lowercase();
            let summary_lower = d.summary.to_ascii_lowercase();
            let kw_lower = d.keywords.to_ascii_lowercase();
            let id_tokens = tokenize_search_text(&id_lower).into_iter().collect();
            let summary_tokens = tokenize_search_text(&summary_lower).into_iter().collect();
            let kw_tokens = tokenize_search_text(&kw_lower).into_iter().collect();
            PreparedDoc {
                kind: d.kind,
                id: d.id,
                summary: d.summary,
                id_lower,
                summary_lower,
                kw_lower,
                id_tokens,
                summary_tokens,
                kw_tokens,
            }
        })
        .collect();

    let n_docs = prepared.len() as f64;
    let mut df: BTreeMap<&str, usize> = BTreeMap::new();
    for tok in &unique_q {
        let count = prepared
            .iter()
            .filter(|d| {
                d.id_tokens.contains(tok)
                    || d.kw_tokens.contains(tok)
                    || d.summary_tokens.contains(tok)
                    || d.id_lower.contains(tok.as_str())
                    || d.kw_lower.contains(tok.as_str())
                    || d.summary_lower.contains(tok.as_str())
            })
            .count();
        df.insert(tok.as_str(), count);
    }

    let mut scored: Vec<(f64, ExplainHit)> = Vec::new();
    let total_q = unique_q.len() as f64;
    for d in &prepared {
        let mut score = 0.0_f64;
        let mut matched_tokens = 0usize;
        if d.id_lower == q_lower {
            score += 20.0;
        } else if d.id_lower.contains(&q_lower)
            || d.summary_lower.contains(&q_lower)
            || d.kw_lower.contains(&q_lower)
        {
            score += 6.0;
        }

        for tok in &unique_q {
            let idf = (1.0 + n_docs / (1.0 + *df.get(tok.as_str()).unwrap_or(&0) as f64)).ln();
            let mut tok_score = 0.0_f64;
            if d.id_lower == *tok {
                tok_score += 8.0;
            } else if d.id_tokens.contains(tok) {
                tok_score += 4.0;
            } else if d.id_lower.contains(tok.as_str()) {
                tok_score += 2.5;
            }
            if d.kw_tokens.contains(tok) {
                tok_score += 2.0;
            } else if d.kw_lower.contains(tok.as_str()) {
                tok_score += 1.0;
            }
            if d.summary_tokens.contains(tok) {
                tok_score += 1.0;
            } else if d.summary_lower.contains(tok.as_str()) {
                tok_score += 0.5;
            }
            if tok_score > 0.0 {
                matched_tokens += 1;
                score += tok_score * idf;
            }
        }

        if matched_tokens > 0 {
            score += (matched_tokens as f64 / total_q) * 3.0;
            scored.push((
                score,
                ExplainHit {
                    kind: d.kind,
                    id: d.id,
                    summary: d.summary,
                },
            ));
        }
    }

    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.kind.cmp(b.1.kind))
            .then_with(|| a.1.id.cmp(b.1.id))
    });
    scored.truncate(25);
    scored.into_iter().map(|(_, hit)| hit).collect()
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
- **Lifecycle exports:** `init(ctx)`, `update(ctx, dt)`, `updateAll(ctx, dt, batch)`, `onTrigger(ctx, other, phase)`, `onCollision(ctx, other, phase)`, `onEvent(ctx, event)`, `onReset(ctx)` (called after `ui-reset` / `POST /reset` restores the tick-0 snapshot; not invoked on raw rollback `World::restore`).\n\
- **Pre-tick external events:** Events queued outside `World::step_tick` (`ui-click`, `<action>`, `ui-escape`, `mouse-look-state`) are tracked via `last_script_event_seq` on `World` / `WorldSnapshot` and delivered to `onEvent(ctx, event)` on the next simulation tick.\n\
- **Deterministic sandbox:** `Math.random()` uses per-tick ChaCha8 streams (`(seed, streamId, tick, drawIndex)`); `Date.now()` and `performance.now()` return simulation time in milliseconds; `eval` and DOM/Node globals are blocked statically and at runtime.\n\
- **Budgets & isolation:** Per-call interrupt budgets and heap limits stop runaway scripts and disable only the offending module.\n\
- **Batch & typed-array performance:** Prefer `updateAll(ctx, dt, batch)` + `ctx.world.positions(entities)` (`Float32Array`), `ctx.world.nearestMany(from, to, radius)` (`Int32Array`), `ctx.world.raycastMany(from, dir, maxDist?)` (`Float32Array`), and targeted `ctx.events.emitTo(target, name, data)`.\n\
- **Build gate & hot reload:** Run `zulvox build <project> --require-tsc --json` (or MCP `script_check({ requireTsc: true })`) before running; swap updated modules without losing `ctx.state` via `POST /live/reload/module` (or MCP `play_reload_module`).\n\n",
    );

    out.push_str("## Rendering & Visual Perception (`wgpu` / `/inspect`)\n\n");
    out.push_str(
        "Rendering lives strictly inside `zulvox-render` (`wgpu` 3D PBR + 2D sprites/tilemaps + glTF 2.0/GLB + native `winit` Play window).\n\n\
- **Unlocked FPS + interpolation:** `zulvox run <proj> --window [--present-mode vsync|mailbox|immediate] [--fps-cap N]` renders freely while stepping fixed ticks at `meta.tickRate` (`1..=240` Hz) and interpolating `prev_transform` → `transform`.\n\
- **Offscreen GPU capture:** `zulvox run <proj> --offscreen [--screenshot out.png] [--serve]` renders PNG frames without opening a window.\n\
- **Query API visual & UI endpoints:** `GET /frame.png`, `POST /render` (supports optional `uiScale`), `POST /inspect` (`R32Uint` entity ID + linearized `R32Float` depth buffer: `topVisible`, `focus` occlusion/ground-gap audit, `tone` stats, `pixelPick`), `GET /cameras`, `GET /camera/project`, `GET /camera/ray`, `GET /ui`, `GET /ui/layout`, `POST /ui/click` (`{ nodeId }` or `{ id }` or `{ x, y }`, sharing the exact dispatch path with `window.rs`), and `POST /reset` (restores tick-0 snapshot, unpauses, invokes `onReset`).\n\
- **MCP `view` toolset:** Enable via `tools_enable([\"view\"])` for `view_render`, `view_inspect`, `view_cameras`, and `view_project` (after `play_start({ offscreen: true })`).\n\n",
    );

    out.push_str("## UI Tree IR (`SceneDocument.ui`)\n\n");
    out.push_str(
        "Scenes may declare an optional `ui` tree (`UiDocument`: `schemaVersion`, `id`, `name`, `root`) using `UiNode` widgets (`container`, `panel`, `text`, `button`, `badge`, `progress-bar`, `image`, `spacer`) styled via `UiStyle` flexbox properties (`display`, `direction`, `alignItems`, `justifyContent`, `position`, offsets, dimensions/percentages, `flexGrow`, `padding`, `gap`, colors, border, `fontSize`, `opacity`).\n\n\
- **Layout & Critic:** `zulvox-ui` computes deterministic logical-pixel layout rectangles with `taffy`, resolves `textKey` and `{binding}` templates against `World::ui_bindings()` (using `ui.sampleBindings` or realistic token samples during audits), and flags `ui-*` rules (`ui-duplicate-id`, `ui-missing-text-key`, `ui-offscreen`, `ui-overlap`, `ui-tiny-hit-target`, `ui-text-overflow`, `ui-low-contrast`, `ui-zero-size`, `ui-unhandled-action`).\n\
- **HiDPI / 4K Scaling:** Layout, `UiUniforms.viewport`, hit-testing (`cursor / uiScale`), and `gfx-overlay-modal` all run in logical pixels with a `1024x1024` mipmapped `ab_glyph` atlas. Effective `uiScale` comes from `SettingsDocument.uiScale` (Row 15 in the Graphics Settings overlay) or `manifest.ui.scaleMode` (`\"dpi\"` default, `\"reference_height\"`, `\"physical\"`).\n\n",
    );

    out.push_str("## Project Manifest (`zulvox.project.json`) — Window & UI Config\n\n");
    out.push_str(
        "- **`window.width` / `window.height` / `window.title`:** Initial logical window size (`1280x720` default) and title.\n\
- **`window.presentMode` / `window.fpsCap`:** Swapchain presentation (`vsync`, `mailbox`, `immediate`) and optional render FPS cap.\n\
- **`window.builtinGraphicsOverlay`:** Controls the built-in `[F10]` / `Escape` Graphics Settings modal: `\"button\"` (default floating button + hotkey), `\"hotkey_only\"` (hotkey only), or `\"disabled\"` (`Escape` emits `ui-escape` instead of opening the modal).\n\
- **`ui.scaleMode` / `ui.referenceHeight`:** Optional HiDPI scaling policy (`\"dpi\"` follows OS `scale_factor`, `\"reference_height\"` scales by `physicalHeight / referenceHeight` default `720`, `\"physical\"` disables auto scaling).\n\
- **`ui.validationViewports`:** Optional list of `[width, height]` viewports audited by `ui_check`, `critic_check_ui`, and `ui_write` (when omitted, defaults to `1280x720`, `1920x1080`, `800x600`, plus `window.width x window.height`).\n\
- **`ui.sampleBindings`:** Optional `{key}` -> sample string map used during static UI audits so `{binding}` templates measure realistic runtime widths.\n\
- **`SettingsDocument.uiScale`:** Optional user override persisted in `settings.json` (`null` = Auto, clamped `0.5..=4.0`).\n\n",
    );

    out.push_str("## Built-in UI Actions & Runtime Events\n\n");
    out.push_str("Built-in UI actions are intercepted identically by `window.rs`, `POST /ui/click`, and `selftest` `{ \"uiClick\": \"<nodeId>\" }` steps:\n\n");
    out.push_str("| Action Pattern | Behavior |\n| :--- | :--- |\n");
    for act in BUILTIN_UI_ACTIONS {
        out.push_str(&format!("| `{}` | {} |\n", act.pattern, act.summary));
    }
    out.push_str(
        "\nRuntime events delivered to QuickJS `onEvent(ctx, event)` and `GET /events`:\n\n",
    );
    out.push_str(
        "| Event | Source | Payload Schema | Description |\n| :--- | :--- | :--- | :--- |\n",
    );
    for ev in BUILTIN_RUNTIME_EVENTS {
        out.push_str(&format!(
            "| `{}` | `{}` | `{}` | {} |\n",
            ev.name, ev.source, ev.payload_schema, ev.summary
        ));
    }
    out.push('\n');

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
        "Autonomous actors use `navAgent` (`mode`: `patrol|chase|flee|wander|idle`, `speed`, `radius`, `target`, `waypoints`, `aggroRange`, `stopDistance`, `loopPatrol`). `zulvox-nav` provides **layered grid pathfinding** in 3D (multi-layer 2.5D walkable height spans supporting stacked bridges, ramps, and underpasses—not a volumetric 3D navmesh) and 8-neighbor grid pathfinding in 2D, with off-mesh jump/drop/portal links (`navLink`), weighted `<1.0`/`>1.0` cost zones (`navCostZone`), dynamic carving obstacles (`navObstacle`), Dijkstra-validated optimality, and deterministic steering velocities.\n\n",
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
        "3D meshes (`mesh.shader` / `mesh.shaderParams`) and 2D sprites (`sprite.shader` / `sprite.shaderParams`) accept an optional `\"kind\": \"shader\"` asset key defining `fn shade_surface(in: SurfaceInput) -> vec4<f32>` and up to 4 `vec4<f32>` slots mapped via `p0`..`p3` then sorted keys. On 2D sprites the unlit-2D branch (`d.pbr_flags.z >= 0.5`) returns `shade_surface(surf)` directly with alpha blending (discarding `a < 0.01`) and skips 3D lighting, shadows, IBL, fog, and ACES tonemapping. Sprites also accept `sprite.paletteLut` (1D palette LUT texture indexed by the sprite red channel). User shaders are sandboxed and validated offline with `naga` (`wgsl-in`). See `zulvox://docs/shader-wgsl` and built-in templates `crystal_pulse`, `hologram_scan`, `lava_flow`, and `toon_rim`.\n\n",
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
- **MCP `export` toolset:** Enable via `tools_enable([\"export\"])` to run export, verification, and matrix builds from agents. Failures emit `export-preflight-failed` or `export-pak-corrupted`.\n\n\
### Export Target Feature Parity\n\n\
Every generated `export-manifest.json` includes a `featureParity` block describing exact runtime support:\n\n\
| Target | Renderer | Rapier Physics | QuickJS Scripts | `SceneDocument.ui` & `ui-click` | Built-in Graphics Overlay | Audio |\n\
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |\n\
| `windows`, `linux`, `macos` | Native `wgpu` (DX12/Vulkan/Metal) | Yes | Yes | Yes | Yes | `cpal` + `symphonia` |\n\
| `android`, `ios` | Native scaffold (`wgpu` / project template) | Yes | Yes | Yes | Yes | `cpal` + `symphonia` |\n\
| `web` | WebGPU / WebGL2 / Canvas2D | No | No | No | No | Web Audio API |\n\n\
> Note: `web` exports currently render scenes, `.glb` assets, and a localized strings sidebar; they do not execute QuickJS gameplay scripts or `SceneDocument.ui` HUD/button overlays yet.\n\n",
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

    out.push_str("## v2.1.0 Window Modes, Decoupled Render Resolution & Audio Buses\n\n");
    out.push_str(
        "Zulvox `v2.1.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding display window modes, explicit decoupled render resolution, audio bus mixing, and selectable spatial attenuation curves:\n\n\
- **`WindowMode` (`window.windowMode` & `SettingsDocument.windowMode`):** `windowed` (default), `windowed_fullscreen` (accepts `borderless_fullscreen` / `borderless` aliases), or `fullscreen`. `ProjectWindowConfig` also adds `resizable` (default `true`) and optional paired `renderWidth`/`renderHeight` (`64..=7680` × `64..=4320`). Invalid window dimensions or unpaired render dimensions emit rule #66 `window-config-invalid`.\n\
- **Decoupled Render Resolution (`GraphicsSettings.renderWidth` / `renderHeight`):** Overrides internal scene rendering resolution independently from the display window resolution (supporting both sub-native scaling and supersampling), while UI stays crisp at native display resolution. Built-in UI actions `ui-graphics-window-mode:*`, `ui-graphics-resolution:<W>x<H>`, and `ui-graphics-render-res:<auto|W>x<H>` switch modes/resolutions live.\n\
- **Audio Buses & Attenuation (`AudioBus`, `AudioAttenuation`):** `AudioComponent` adds `bus` (`master`, `music`, `sfx` [default], `ambient`, `ui`), `attenuation` (`linear` [default], `inverse`, `exponential`), `refDistance` (`> 0`), and `rolloff` (`>= 0`). `SettingsDocument` adds optional per-bus volumes `audioMusic`, `audioSfx`, `audioAmbient`, and `audioUi`. Invalid audio component parameters emit rule #67 `audio-config-invalid`.\n\n",
    );

    out.push_str(
        "## v2.2.0 2D Dynamic Lighting, Parallax2D & Physics Joints / Collision Layers\n\n",
    );
    out.push_str(
        "Zulvox `v2.2.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding dynamic 2D lighting/normal maps/parallax layers and deterministic physics joints/collision layer bitmasks:\n\n\
- **2D Dynamic Lighting & `Parallax2D` (`light2d`, `parallax2d`, `sprite`/`tilemap` extensions):** `Light2dComponent` adds `point`, `spot`, and `directional` 2D lights with virtual Z `height` for tangent-space normal maps (`sprite.normalMap`, `tilemap.normalTileset`) and analytical 2D AABB shadow casting against `tilemap.occluders` (`solid: true` layers) and `sprite.occluder`. `Parallax2dComponent` provides `scrollScale`, `repeatSize`, `autoscroll`, and `offset`. Invalid configs emit rule #68 `light2d-config-invalid` or rule #69 `parallax2d-config-invalid`.\n\
- **Physics Joints & Collision Layers (`joint`, `collider.collisionLayer`/`collisionMask`):** `ColliderComponent` adds `collisionLayer` (default `1`, non-zero enforced by rule #71 `collision-layer-invalid`) and `collisionMask` (default `0xFFFFFFFF`; `0` allowed for raycast-only sensors). `JointComponent` adds deterministic Rapier `fixed`, `hinge` (`revolute`), `slider` (`prismatic`), and `spring` (`distance`) constraints with limits, motors, and `enabled` toggling (validated by rule #70 `joint-config-invalid`).\n\
- **`@zulvox/api` additions:** `RaycastOptions.mask` / `OverlapOptions.mask`, plus `setCollisionGroups(layer, mask)`, `setJointEnabled(enabled)`, `setJointMotor(targetVelocity, maxForce?, damping?)`, and `setJointMotorPosition(targetPosition, stiffness?, damping?, maxForce?)` on `EntityHandle` and `WorldQuery`.\n\n",
    );

    out.push_str("## v2.3.0 Animation Graphs, 2-Bone IK, GPU Indirect Culling, Decals & Reflection Probes\n\n");
    out.push_str(
        "Zulvox `v2.3.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding declarative animation state machines/blend trees, analytical 2-bone IK, GPU-driven indirect culling & instancing, projected decals, and localized reflection probes:\n\n\
- **Animation Graphs & IK (`*.anim.json`, `animator.graph`, `animator.ikChains`):** `AnimGraphDocument` (`kind: \"animgraph\"`) declares typed `float`/`bool` parameters, single-clip or 1D/2D `blendTree` states, guarded `transitions` (`crossfadeS`, `exitTime`, `priority`), and tick-deterministic `events` markers emitted onto `EventBus`. `IkChainSpec` solves analytical 2-bone IK (or 1-bone `tipOffset` fallback). Validated by rules #72 `anim-graph-invalid` and #73 `ik-chain-invalid`.\n\
- **GPU-Driven Indirect Culling & Instancing (`environment.virtualGeometry.{gpuCull, hiZOcclusion}`):** Compute frustum + Hi-Z occlusion culling compacts surviving static instances into `culled_draws` + `DrawIndexedIndirectArgs` batches and culls `VirtualMesh` clusters into indirect draw buffers.\n\
- **Projected Decals & Localized Reflection Probes (`decal`, `reflectionProbe`):** Depth-reconstructed oriented box decals stamp onto 3D surfaces in both deferred G-buffer and forward passes (rule #74 `decal-config-invalid`). Box/sphere localized cubemap reflection probes (`texture_cube_array`) blend parallax-corrected reflections over global IBL (rule #75 `reflection-probe-invalid`).\n\
- **`@zulvox/api` additions:** `ctx.anim.{setParam, getParam, state, setIkTarget, clearIkTarget, setIkWeight}` and matching `EntityHandle` helpers (`animState`, `setAnimParam`, `getAnimParam`, `setIkTarget`, `clearIkTarget`, `setIkWeight`).\n\n",
    );

    out.push_str("## v2.4.0 Rich UI Widgets, Focus Navigation, Studio Editor, Moving Platforms & Sequencer\n\n");
    out.push_str(
        "Zulvox `v2.4.0` keeps `schemaVersion: 1` strictly backwards-compatible while adding interactive runtime UI widgets, generalized keyboard/gamepad focus navigation, CSS transitions, Studio Editor upgrades, automatic moving-platform carry, and a deterministic timeline sequencer:\n\n\
- **Rich UI Widgets & Focus (`UiNodeKind`, `UiFocusNeighbors`, `UiTransitionSpec`):** Added `slider`, `toggle`, `scroll-view`, `dropdown`, and `text-input` widgets with `{ui.<nodeId>.value|checked|option|text}` bindings, built-in `ui-audio-bus:<master|music|sfx|ambient|ui>[:<0..1>]` actions, `ui-change`/`ui-focus` events, `focusNeighbors` navigation, and render-time CSS `transition` interpolation (rules #76 `ui-widget-invalid` and #77 `ui-focus-neighbor-invalid`).\n\
- **Moving-Platform Carry (`controller.carryOnMovingPlatforms`):** Grounded `character3d`/`character2d` controllers inherit per-tick kinematic displacement from their supporting `groundEntity` automatically (default `true`).\n\
- **Deterministic Sequencer (`*.seq.json`, `sequencer`):** `SequenceDocument` (`kind: \"sequence\"`) animates `position`, `rotation`, `scale`, `visible`, and `fov` tracks with `linear`/`step`/`ease-in`/`ease-out`/`ease-in-out` easing and fires deterministic `EventBus` markers (rule #78 `sequence-invalid`). Controlled via `@zulvox/api` `ctx.sequence.{play, pause, stop, seek, time, isPlaying}`.\n\n",
    );

    out.push_str("## v2.5.0 Audio DSP, Adaptive Music, KTX2/BC7 Compression, Async Streaming, 9-Slice/Unicode UI & WebGPU Parity\n\n");
    out.push_str(
        "Zulvox `v2.5.0` completes the 5-milestone Modern Engine Parity Roadmap while keeping `schemaVersion: 1` and golden `StateDigest` parity intact:\n\n\
- **Audio DSP & Adaptive Music (`audioZone`, `adaptiveMusic`):** Per-bus stereo biquad `LowPass`/`HighPass` filters, Schroeder/comb-allpass `StereoReverb` presets (`off`/`room`/`hall`/`cavern`/`sanctum`/`cathedral`), sidechain bus ducking, chunked WAV streaming, and beat-quantized stem crossfading (rules #79 `audio-zone-invalid`, #80 `adaptive-music-invalid`). Controlled via `@zulvox/api` `ctx.audio.{setMusicState, setBusFilter, setBusReverb, setBusDucking}`.\n\
- **KTX2 / BC7 / ASTC Textures & Async Streaming:** Pure-Rust KTX2 parser/encoder (`zulvox assets pack-ktx2 --bc7`) with native `TEXTURE_COMPRESSION_BC`/`ASTC` uploads, Mode-6 CPU fallback decode, and non-blocking `AssetStreamQueue` background loading (rule #81 `texture-ktx2-invalid`).\n\
- **UI Polish (`UiStyle.slice`, Unicode Font Paging):** 9-slice `Image`/`Panel` borders and dynamic `ab_glyph` Unicode font atlas paging in `UiPass`.\n\
- **WebGPU Gameplay & UI Parity (`zulvox export --target web`):** Transpiles TypeScript scripts and bundles `zulvox-sim-web.js` + `zulvox-ui-web.js` so exported web builds execute gameplay scripts, triggers, goals, `SceneDocument.ui` overlays, and `selftest/solve.json` verification in both browser and Node.\n\n",
    );

    out.push_str("## v2.6.0 Reusable PBR Materials, Native Pure-Rust FBX Importer, Ribbon Trails & Fog Volumes\n\n");
    out.push_str(
        "Zulvox `v2.6.0` kicks off Wave 2 with pure-Rust production authoring and atmospheric VFX features (`schemaVersion: 1` additive):\n\n\
- **Reusable PBR Material Assets (`*.mat.json`, `mesh.material`):** Share `MaterialDocument` templates across meshes with clean per-entity inline overrides (`shaderParams` merges cleanly), rule #82 `material-invalid`, and `@zulvox/api` `ctx.entity.setMaterial(key)`.\n\
- **Native Pure-Rust `.fbx` Importer (`GAP-P4`):** Converts binary FBX v7100–v7700 (zlib-compressed via `flate2`) and ASCII FBX directly to `.glb` without requiring external Blender or Assimp.\n\
- **Deterministic Ribbon/Trail VFX (`trail`) & Volumetric Fog Volumes (`fogVolume`):** Tick-sampled camera-aligned 3D/2D ribbon trails inside `zulvox-vfx` (rule #83 `trail-invalid`, `setTrailEmitting`/`clearTrail`), plus Beer-Lambert depth-reconstructed atmospheric box/sphere fog volumes rendered strictly outside `StateDigest` (rule #84 `fog-volume-invalid`).\n\n",
    );

    out.push_str("## v2.7.0 Deterministic Behavior Trees, Dynamic NavObstacles/Links, Splines & Instanced Foliage\n\n");
    out.push_str(
        "Zulvox `v2.7.0` delivers Wave 2 AI, dynamic navigation, and GPU-instanced world authoring (`schemaVersion: 1` additive):\n\n\
- **Deterministic Behavior Trees (`*.bt.json`, `behavior`):** `BehaviorTreeDocument` (`kind: \"behavior\"`) with typed snapshotted blackboard (`Bool`/`Float`/`Vec3`/`String`), 12 node kinds (`selector`, `sequence`, `parallel`, `inverter`, `repeat`, `cooldown`, `check-blackboard`, `set-blackboard`, `move-to`, `wait`, `emit-event`, `script-leaf`), rule #85 `behavior-invalid`, and `@zulvox/api` `ctx.ai.*`.\n\
- **Dynamic Navigation (`navObstacle`, `navLink`, `navCostZone`):** Runtime-toggleable carving obstacles (rule #86 `nav-obstacle-invalid`), bidirectional/one-way off-mesh jump/drop/portal links and weighted A* hazard cost zones (rule #87 `nav-link-invalid`), and `@zulvox/api` `setNavObstacleEnabled`/`setNavLinkEnabled`.\n\
- **Splines & Seeded Instanced Foliage (`spline`, `foliage`):** Deterministic Catmull-Rom/cubic Bezier splines with arc-length LUTs (rule #88 `spline-invalid`), `SequenceTrack` `property: \"splineProgress\"` path following, `ctx.world.sampleSpline`, and ChaCha8-seeded GPU-instanced `foliage` scattering rendered strictly outside `StateDigest` (rule #89 `foliage-invalid`).\n\n",
    );

    out.push_str("## v3.0.0 Dialogue & Quest Graphs, Virtual Cameras & Shake, Bone Sockets & WebGPU v3.0\n\n");
    out.push_str(
        "Zulvox `v3.0.0` completes Wave 2 Modern Engine Parity (`schemaVersion: 1` additive, `api_version() == 3000`):\n\n\
- **Localized Dialogue & Quest/Flag Graphs (`*.dialogue.json`, `dialogue`):** `DialogueDocument` (`kind: \"dialogue\"`, schema #11) with `@stringKey` localization, guarded choices (`flag`/`counter`), deterministic `EventBus` effects, rule #90 `dialogue-invalid` (dead ends, unreachable nodes, missing strings), `@zulvox/api` `ctx.dialogue.*`, `{dialogue.*}` / `{quest.*}` UI bindings, and `ui-dialogue-*` built-in actions (hashed under `StateDigest` tag `0xA5` only when active/non-empty).\n\
- **Virtual Camera Rig & Trauma Shake (`virtualCamera`):** Priority-ranked `follow`/`orbit`/`rail`/`dolly` cameras with cubic/linear/ease-in-out blending, deadzone, look-ahead, and trauma-based `cameraShake` (rule #91 `virtual-camera-invalid`, `@zulvox/api` `ctx.camera.*`, strictly outside `StateDigest`).\n\
- **Skeletal `boneSocket` Attachments & Impulse Hit-Reactions (`boneSocket`):** Attaches props/lights/trails to live glTF joint transforms (`hand_r`, `head`, `back`, etc., rule #92 `bone-socket-invalid`) and supports damped deterministic impulse hit-reactions via `triggerHitReaction` (`StateDigest` tag `0xA6` only when active).\n\
- **WebGPU `v3.0.0` Export Polish:** Pure-JS KTX2/BC7 Mode-6/RGBA8 decoding in `zulvox-gpu.js`, Web parity for `material`/`trail`/`spline`/`dialogue`/`virtualCamera`/`hitReaction`, and collapsible in-browser `[F10]` Graphics/Audio/Debug drawer.\n\n",
    );

    out.push_str("## v3.1.0 Multi-Scene Streaming, 2D Sprite Sheet Animation & Enhanced Input\n\n");
    out.push_str(
        "Zulvox `v3.1.0` kicks off Wave 3 (`schemaVersion: 1` additive, `api_version() == 3100`):\n\n\
- **Multi-Scene Worlds & Additive Streaming (`EntityDoc.persistent`, `streamVolume`):** Deterministic tick-boundary scene transitions (`ctx.world.loadScene`, `ui-scene-load:<scenePath>`) carrying `persistent: true` entities and dialogue flags/counters across scenes, plus `streamVolume` proximity chunks (`ctx.world.loadSubScene`/`unloadSubScene` with deterministic `<prefix>::<id>` prefixing; rules #93 `scene-ref-invalid`, #94 `stream-volume-invalid`).\n\
- **2D Sprite Sheet Flipbooks (`*.spritesheet.json`, `spriteAnimator`):** `SpriteSheetDocument` (`kind: \"spritesheet\"`, schema #12) defines grid or pixel-rect atlases, clips (`fps`, `loop`), and deterministic frame events. `spriteAnimator` adds auto-locomotion, `flipXFromVelocity`, and `@zulvox/api` `ctx.spriteAnim.*` (rule #95 `spritesheet-invalid`, `StateDigest` tag `0xA7` only when present).\n\
- **Enhanced Input, Rebinding & Game Feel:** Runtime key/button rebinding persisted to `SettingsDocument.inputBindings` (`ui-input-rebind:<action>`, `ui-input-rebind-reset`), hold/chord/double-tap `InputMapConfig.actionTriggers`, deterministic `ControllerComponent.{coyoteTimeS, jumpBufferS}` (`StateDigest` tag `0xA8` only when active), and non-digested `ctx.input.rumble` (rule #96 `input-binding-invalid`).\n\n",
    );

    out.push_str(
        "## v3.2.0 Combat, Stats, Inventory/Loot, Force Volumes, Vehicles & Destructibles\n\n",
    );
    out.push_str(
        "Zulvox `v3.2.0` adds deterministic RPG gameplay and advanced physics (`schemaVersion: 1` additive, `api_version() == 3200`):\n\n\
- **Stats, Status Effects & Combat (`stats`, `hitbox`, `hurtbox`):** Declarative HP/stamina/mana/attributes with timed `add`/`multiply`/`dot`/`regen` status effects, team & layer/mask combat hitboxes with hit-ID deduplication, invulnerability frames, knockback impulses, damped `hitReaction` (`0xA6`), non-digested `cameraShake`, `@zulvox/api` `ctx.combat.*`, and `{stats.*}` UI bindings (rules #97 `stats-invalid`, #98 `combat-box-invalid`, `StateDigest` tag `0xA9` only when present).\n\
- **Items, Inventory & Loot (`*.items.json`, `inventory`):** `ItemDatabaseDocument` (`kind: \"items\"`, schema #13) with stacking, equip slots auto-attached to matching `boneSocket`s, deterministic ChaCha8 loot tables, dialogue `has-item`/`give-item`/`take-item` conditions & effects, `@zulvox/api` `ctx.inventory.*`, and `{inventory.*}` UI bindings (rule #99 `items-inventory-invalid`, `StateDigest` tag `0xAA` only when present).\n\
- **Force Volumes, Raycast Vehicles & Destructibles (`forceVolume`, `vehicle`, `destructible`):** Buoyancy/wind/gravity/jump-pad volumes (rule #100 `force-volume-invalid`), deterministic raycast suspension `vehicle` rigs (`ctx.vehicle.*`), and fracture-swap `destructible` props spawning ChaCha8-scattered shards and loot drops (rule #101 `vehicle-destructible-invalid`, `StateDigest` tag `0xAB` only when present).\n\n",
    );

    out.push_str(
        "## v3.3.0 GPU Compute Particles, Terrain Splatting, Post-FX Volumes & Outlines\n\n",
    );
    out.push_str(
        "Zulvox `v3.3.0` delivers high-impact visual presentation upgrades kept strictly outside `StateDigest` (`schemaVersion: 1` additive, `api_version() == 3300`):\n\n\
- **GPU Compute Particles (`gpuParticles`):** `@compute @workgroup_size(64)` emitter/integrator supporting up to 65,536 particles with 3D curl-noise turbulence, weather presets (`rain`/`snow`/`embers`/`spores`/`dust`/`custom`), optional flipbook grid UVs, soft depth fade, and depth-buffer collision bounce (rule #102 `gpu-particles-invalid`).\n\
- **4-Layer PBR Terrain Splatting & Triplanar Cliffs (`TerrainComponent.{splatLayers, triplanarEnabled, triplanarSlopeThresholdDeg, splatOps}`):** Height/slope auto-weight generation + editable radial splat-brush layers blended across 4 PBR albedo/normal channels with triplanar projection on steep slopes (rule #103 `terrain-splat-invalid`).\n\
- **Localized `postFxVolume`, `.cube` 3D LUTs & Silhouette Outlines (`postFxVolume`, `AssetKind::Lut`, `outline`):** Priority-ranked box/sphere post-FX grading volumes with pure-Rust Adobe `.cube` 3D LUT loading (HDR 3D & SDR 2D paths), plus entity/selection exterior silhouette outlines driven by `MeshComponent.outline` / `SpriteComponent.outline` (rule #104 `postfx-volume-invalid`).\n\n",
    );

    out.push_str(
        "## v3.4.0 Visual Node Graph, Timeline, Debug Wireframes, Watch/REPL & Lobby / Relay\n\n",
    );
    out.push_str(
        "Zulvox `v3.4.0` completes Wave 3 parity (`schemaVersion: 1` additive, 48 components, 108 rules, 14 schemas, `api_version() == 3400`):\n\n\
- **Studio Node Graph & Timeline Dock (`zulvox-editor`):** Pan/zoom editors for `*.bt.json` (live play-mode running-node glow), `*.dialogue.json` (reachability badges), and `*.anim.json`, plus a multi-track `*.seq.json` Timeline scrubber committing atomic revisions via `Workspace::write_json_asset`.\n\
- **Viewport Debug Wireframes & Watch/REPL Console (`zulvox-editor`, `zulvox-query`):** Toggleable `Show` flags (`colliders`, `joints`, `navigation`, `splines`, `volumes`, `lights`, `boneSockets`), live selected-entity Watch panel, EventBus stream, and loopback-guarded QuickJS REPL (`POST /debug/eval`).\n\
- **Multiplayer Lobby, LAN Discovery, Late-Join Sync, Spectators & WebSocket Relay (`zulvox-net`, `zulvox-query`, `zulvox-export`):** `MultiplayerConfig.lobby` (`NetLobbyConfig`, rule #105 `net-lobby-config-invalid`), built-in `ui-net-host`/`ui-net-join:<addr>`/`ui-net-ready`/`ui-net-leave` actions, `{net.*}` UI bindings, `GET /net/lobby`, `POST /net/lobby/action`, chunked `WorldSnapshot` late-join & read-only spectator rollback sync, UDP LAN discovery beacon/scanner, `zulvox net relay` WebSocket relay server, and `ZulvoxWsRelayClient` in WebGPU bundles.
- **v3.4.0 Engine Parity Extensions (GAP-1..11, 108 rules, 14 schemas):**
  - **Fonts, Pixel UI & Segmented Progress (`GAP-1`, `GAP-3`, `GAP-11`):** `FontDocument` (`*.font.json`), BMFont `.fnt`, `.ttf`/`.otf` via `ProjectUiConfig.defaultFontAsset` & `UiStyle.{fontAsset, fontAntiAlias, imageRendering, sliceInsetsContent}`, `UiNode.{segments, segmentGapPx, orientation, segmentColor}`, and rules `font-invalid` / `ui-slice-overlap`.
  - **Reactive UI & Runtime `ctx.ui` (`GAP-2`):** `UiNode.bindings` (`visible`, `value`, `imageAsset`, `text`, `color`, `background`) and imperative `ctx.ui` (`exists`, `setVisible`, `setText`, `setImage`, `setValue`, `setStyle`, `focus`) strictly outside `StateDigest`.
  - **2D Sprite Shaders, Palette LUTs, Runtime Overrides & Anchors (`GAP-4`, `GAP-5`, `GAP-10`):** `SpriteComponent.{shader, shaderParams, paletteLut}`, `EntityHandle.{setSpriteAsset, setSpriteFlip, setSpriteColor, setSpritePalette, setSpriteVisible}`, rule `sprite-hidden-with-script`, and `Parallax2dComponent.{screenAnchor, screenOffsetPx}`.
  - **Looping Audio, Modal Pause, Input Stack & SceneKind (`GAP-6`, `GAP-7`, `GAP-8`, `GAP-9`):** `AudioComponent.{loopStartS, loopEndS, loopStartSample, loopEndSample, persistent}`, `AdaptiveMusicStem.{syncMode, loopStartS, loopEndS, loopStartSample, loopEndSample}` (`syncMode: \"continuous\" | \"restart_on_active\"`), `AdaptiveMusicComponent.persistent`, `@zulvox/api` `ctx.audio.{playMusic, stopBus, restartStem}`, `ScriptComponent.runWhilePaused`, `ctx.time.{setSimulationPaused, simulationPaused}`, `ctx.input.{pushContext, popContext}`, `SceneMeta.sceneKind` (`gameplay|cutscene|menu`), and `selftest` `scene`/`seedState`/`saveData`/`spriteAnimClip`/`entityVisible`/`uiVisible`/`uiImageAsset` assertions (via MCP `critic_selftest({ scene })` and CLI `--scene`).\n\n",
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
