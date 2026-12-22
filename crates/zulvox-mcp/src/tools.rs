use std::collections::HashSet;
use std::sync::Arc;

use rmcp::model::{JsonObject, Tool};
use serde_json::{Value, json};

pub const TOOLSET_REPLAY: &str = "replay";
pub const TOOLSET_SCRIPTS: &str = "scripts";
pub const TOOLSET_VIEW: &str = "view";
pub const TOOLSET_UI: &str = "ui";
pub const TOOLSET_AUDIO: &str = "audio";
pub const TOOLSET_PROCGEN: &str = "procgen";
pub const TOOLSET_CRITIC: &str = "critic";
pub const TOOLSET_ANIM: &str = "anim";
pub const TOOLSET_NAV: &str = "nav";
pub const TOOLSET_TERRAIN: &str = "terrain";
pub const TOOLSET_VFX: &str = "vfx";
pub const TOOLSET_WORKSPACE: &str = "workspace";
pub const TOOLSET_PROFILE: &str = "profile";
pub const TOOLSET_SHADER: &str = "shader";
pub const TOOLSET_PREFAB: &str = "prefab";
pub const TOOLSET_PERSISTENCE: &str = "persistence";
pub const TOOLSET_EXPORT: &str = "export";
pub const TOOLSET_ASSET_GEN: &str = "asset_gen";
pub const TOOLSET_IMPORT: &str = "import";
pub const TOOLSET_MULTIPLAYER: &str = "multiplayer";
pub const TOOLSET_SIGNING: &str = "signing";

fn obj_schema(val: Value) -> Arc<JsonObject> {
    match val {
        Value::Object(map) => Arc::new(map),
        _ => Arc::new(JsonObject::new()),
    }
}

fn tool(name: &'static str, desc: &'static str, schema: Value) -> Tool {
    Tool::new(name, desc, obj_schema(schema))
}

/// Returns the toolset name owning `tool_name`, or `None` if it belongs to the default lean set.
pub fn toolset_for_tool(tool_name: &str) -> Option<&'static str> {
    match tool_name {
        "replay.verify" => Some(TOOLSET_REPLAY),
        "script.list" | "script.logs" | "script.stats" => Some(TOOLSET_SCRIPTS),
        "view.render" | "view.inspect" | "view.cameras" | "view.project" => Some(TOOLSET_VIEW),
        "ui.read" | "ui.write" | "ui.check" | "ui.compile_tsx" => Some(TOOLSET_UI),
        "audio.synth" | "audio.presets" | "audio.status" => Some(TOOLSET_AUDIO),
        "procgen.mesh" | "procgen.texture" | "procgen.room" => Some(TOOLSET_PROCGEN),
        "critic.play" | "critic.check_ui" => Some(TOOLSET_CRITIC),
        "anim.clips" | "critic.feel" => Some(TOOLSET_ANIM),
        "nav.path" | "nav.summary" => Some(TOOLSET_NAV),
        "terrain.sample" | "terrain.add_op" => Some(TOOLSET_TERRAIN),
        "vfx.presets" | "vfx.burst" => Some(TOOLSET_VFX),
        "workspace.presence" | "workspace.revision" => Some(TOOLSET_WORKSPACE),
        "profile.summary" | "profile.why" | "profile.diff" | "profile.trace" => {
            Some(TOOLSET_PROFILE)
        }
        "shader.check" | "shader.templates" => Some(TOOLSET_SHADER),
        "prefab.list" | "prefab.create" | "prefab.instantiate" => Some(TOOLSET_PREFAB),
        "save.list" | "save.read" | "save.write" | "settings.read" | "settings.write"
        | "strings.audit" | "strings.set" => Some(TOOLSET_PERSISTENCE),
        "export.targets" | "export.build" | "export.verify" => Some(TOOLSET_EXPORT),
        "assets.hooks_status" | "assets.hooks_configure" | "assets.generate" => {
            Some(TOOLSET_ASSET_GEN)
        }
        "assets.import_probe" | "assets.import" => Some(TOOLSET_IMPORT),
        "net.simulate" | "net.loopback_verify" | "splitscreen.preview" => Some(TOOLSET_MULTIPLAYER),
        "export.sign_probe" | "export.sign_plan" | "export.verify_checksums" => {
            Some(TOOLSET_SIGNING)
        }
        _ => None,
    }
}

/// Builds the active MCP tool list: 32 default core tools plus any enabled optional toolsets.
pub fn build_tool_list(enabled_toolsets: &HashSet<String>) -> Vec<Tool> {
    let mut tools = vec![
        // Project & Scene (6)
        tool(
            "project.create",
            "Create a new Zulvox project from a starter template (3d-starter, 2d-starter, 3d-empty, 2d-empty) and open it.",
            json!({
                "type": "object",
                "required": ["dir", "template"],
                "properties": {
                    "dir": { "type": "string", "description": "Destination project directory." },
                    "template": { "type": "string", "enum": ["3d-starter", "2d-starter", "3d-empty", "2d-empty"] },
                    "name": { "type": "string", "description": "Optional display name." }
                }
            }),
        ),
        tool(
            "project.open",
            "Open an existing Zulvox project directory as the active session workspace.",
            json!({
                "type": "object",
                "required": ["dir"],
                "properties": {
                    "dir": { "type": "string", "description": "Path to project folder containing zulvox.project.json." }
                }
            }),
        ),
        tool(
            "scene.list",
            "List all *.scene.json files in the open project and identify the active scene.",
            json!({ "type": "object", "properties": {} }),
        ),
        tool(
            "scene.open",
            "Switch the active scene for editing and headless play.",
            json!({
                "type": "object",
                "required": ["scene"],
                "properties": { "scene": { "type": "string" } }
            }),
        ),
        tool(
            "scene.read",
            "Read the canonical JSON of the active (or specified) scene.",
            json!({
                "type": "object",
                "properties": { "scene": { "type": "string" } }
            }),
        ),
        tool(
            "scene.patch",
            "Apply an atomic RFC 6902 JSON Patch to a scene, validate via critic, commit a revision, and return its inverse patch.",
            json!({
                "type": "object",
                "required": ["ops", "summary"],
                "properties": {
                    "ops": { "type": "array", "description": "RFC 6902 JSON Patch operations." },
                    "summary": { "type": "string", "description": "Human-readable change summary." },
                    "scene": { "type": "string" }
                }
            }),
        ),
        // Entities (4)
        tool(
            "entity.add",
            "Add a new entity to the scene as one validated, revertible revision.",
            json!({
                "type": "object",
                "required": ["entity"],
                "properties": {
                    "entity": { "type": "object", "description": "EntityDoc JSON (id, name, transform, components, tags)." },
                    "summary": { "type": "string" },
                    "scene": { "type": "string" }
                }
            }),
        ),
        tool(
            "entity.delete",
            "Remove an entity by stable string ID as one validated, revertible revision.",
            json!({
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "summary": { "type": "string" },
                    "scene": { "type": "string" }
                }
            }),
        ),
        tool(
            "entity.set_component",
            "Set or replace a typed component on an entity by ID.",
            json!({
                "type": "object",
                "required": ["id", "component", "value"],
                "properties": {
                    "id": { "type": "string" },
                    "component": { "type": "string" },
                    "value": { "type": "object" },
                    "summary": { "type": "string" },
                    "scene": { "type": "string" }
                }
            }),
        ),
        tool(
            "entity.reparent",
            "Reparent an entity (set parent to null for root).",
            json!({
                "type": "object",
                "required": ["id", "parent"],
                "properties": {
                    "id": { "type": "string" },
                    "parent": { "type": ["string", "null"] },
                    "summary": { "type": "string" },
                    "scene": { "type": "string" }
                }
            }),
        ),
        // Validation & Revision History (6)
        tool(
            "critic.check",
            "Run deterministic static contract validation rules against the active (or specified) scene.",
            json!({
                "type": "object",
                "properties": { "scene": { "type": "string" } }
            }),
        ),
        tool(
            "critic.selftest",
            "Run a deterministic headless self-test scenario (`smoke`, name in selftest/, or path) and return pass/fail + digest.",
            json!({
                "type": "object",
                "properties": {
                    "scenario": { "type": "string", "default": "smoke" },
                    "seed": { "type": "integer", "default": 0 }
                }
            }),
        ),
        tool(
            "activity",
            "Read the project's append-only revision journal (newest first).",
            json!({
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "default": 20 },
                    "actor": { "type": "string" }
                }
            }),
        ),
        tool(
            "revert",
            "Revert a prior revision cleanly by applying its inverse patch as a new revert revision.",
            json!({
                "type": "object",
                "required": ["revisionId"],
                "properties": { "revisionId": { "type": "string" } }
            }),
        ),
        tool(
            "notes.read",
            "Read persistent cross-session notes recorded for this project.",
            json!({
                "type": "object",
                "properties": { "limit": { "type": "integer", "default": 50 } }
            }),
        ),
        tool(
            "notes.append",
            "Append a persistent note about this project for future agent sessions.",
            json!({
                "type": "object",
                "required": ["note"],
                "properties": { "note": { "type": "string" } }
            }),
        ),
        // Headless Play & Testing (8)
        tool(
            "play.start",
            "Spawn an isolated ephemeral engine worker (headless or offscreen GPU) on the latest committed scene revision.",
            json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string" },
                    "seed": { "type": "integer", "default": 0 },
                    "offscreen": { "type": "boolean", "default": false }
                }
            }),
        ),
        tool(
            "play.stop",
            "Gracefully stop a running headless worker session.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ),
        tool(
            "play.step",
            "Inject optional input commands and advance an exact number of deterministic fixed ticks.",
            json!({
                "type": "object",
                "required": ["ticks"],
                "properties": {
                    "ticks": { "type": "integer", "minimum": 1, "maximum": 10000 },
                    "inputs": { "type": "array", "items": { "type": "object" } },
                    "returnEntities": { "type": "boolean", "default": false },
                    "sessionId": { "type": "string" }
                }
            }),
        ),
        tool(
            "play.input",
            "Queue an input action or 2D axis hold on a running headless worker.",
            json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string" },
                    "pressed": { "type": "boolean" },
                    "axis": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                    "frames": { "type": "integer" },
                    "sessionId": { "type": "string" }
                }
            }),
        ),
        tool(
            "play.query",
            "Call a Query API route directly on the running headless worker (e.g. GET /entities, GET /entity/player, POST /raycast, GET /digest).",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "method": { "type": "string", "default": "GET" },
                    "path": { "type": "string" },
                    "body": {},
                    "sessionId": { "type": "string" }
                }
            }),
        ),
        tool(
            "play.wait_event",
            "Advance simulation ticks in small chunks until a named event arrives or maxTicks is reached.",
            json!({
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string" },
                    "maxTicks": { "type": "integer", "default": 600 },
                    "sessionId": { "type": "string" }
                }
            }),
        ),
        tool(
            "play.snapshot",
            "Capture a complete deterministic WorldSnapshot JSON from the running worker.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ),
        tool(
            "play.restore",
            "Restore a previously captured WorldSnapshot into the running worker.",
            json!({
                "type": "object",
                "required": ["snapshot"],
                "properties": {
                    "snapshot": { "type": "object" },
                    "sessionId": { "type": "string" }
                }
            }),
        ),
        tool(
            "play.reload_module",
            "Hot-reload a TypeScript/JavaScript behaviour module on the running worker while preserving ctx.state.",
            json!({
                "type": "object",
                "required": ["module"],
                "properties": {
                    "module": { "type": "string" },
                    "source": { "type": "string" },
                    "sessionId": { "type": "string" }
                }
            }),
        ),
        // Scripts (3 core)
        tool(
            "script.read",
            "Read a project-relative TypeScript or JavaScript gameplay script file.",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": { "path": { "type": "string" } }
            }),
        ),
        tool(
            "script.write",
            "Write a project-relative TypeScript or JavaScript gameplay script as a revertible revision and run static typechecking.",
            json!({
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ),
        tool(
            "script.check",
            "Run strict tsc + Oxc typechecking and sandbox validation on all TypeScript files in the open project.",
            json!({
                "type": "object",
                "properties": {
                    "requireTsc": { "type": "boolean", "default": false }
                }
            }),
        ),
        // Toolset Discovery & Self-Docs (4)
        tool(
            "tools.enable",
            "Enable one or more optional domain toolsets for this session (`replay`, `scripts`, `view`, `ui`, `audio`, `procgen`, `critic`, `anim`, `nav`, `terrain`, `vfx`, `workspace`, `profile`, `shader`, `prefab`, `persistence`, `export`, `asset_gen`, `import`).",
            json!({
                "type": "object",
                "required": ["toolsets"],
                "properties": {
                    "toolsets": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "replay",
                                "scripts",
                                "view",
                                "ui",
                                "audio",
                                "procgen",
                                "critic",
                                "anim",
                                "nav",
                                "terrain",
                                "vfx",
                                "workspace",
                                "profile",
                                "shader",
                                "prefab",
                                "persistence",
                                "export",
                                "asset_gen",
                                "import"
                            ]
                        }
                    }
                }
            }),
        ),
        tool(
            "explain.search",
            "Search Zulvox components, validation rule codes, and built-in assets.",
            json!({
                "type": "object",
                "required": ["query"],
                "properties": { "query": { "type": "string" } }
            }),
        ),
        tool(
            "explain.component",
            "Inspect fields, defaults, allowed values, and JSON example for a scene component.",
            json!({
                "type": "object",
                "required": ["component"],
                "properties": { "component": { "type": "string" } }
            }),
        ),
        tool(
            "explain.rule",
            "Explain a validation rule code's severity, meaning, and remediation.",
            json!({
                "type": "object",
                "required": ["code"],
                "properties": { "code": { "type": "string" } }
            }),
        ),
    ];

    if enabled_toolsets.contains(TOOLSET_REPLAY) {
        tools.push(tool(
            "replay.verify",
            "Verify a `.zreplay.json` input & digest recording against the active (or specified) scene.",
            json!({
                "type": "object",
                "required": ["replayPath"],
                "properties": {
                    "replayPath": { "type": "string" },
                    "scene": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_SCRIPTS) {
        tools.push(tool(
            "script.list",
            "List all `.ts` and `.js` gameplay script files inside the open project.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "script.logs",
            "Read script console logs and runtime errors from the running headless worker.",
            json!({
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "default": 100 },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "script.stats",
            "Inspect loaded modules, disabled modules, active instances, and call counts from the running worker.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_VIEW) {
        tools.push(tool(
            "view.render",
            "Render an offscreen PNG frame from the running GPU worker (requires play.start({ offscreen: true })).",
            json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "default": 640 },
                    "height": { "type": "integer", "default": 360 },
                    "eye": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "target": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "fov": { "type": "number" },
                    "orthoSize": { "type": "number" },
                    "savePath": { "type": "string" },
                    "includeBase64": { "type": "boolean", "default": false },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "view.inspect",
            "Run GPU ID+Depth perception audit on the running worker: visible entities, focus occlusion, Rapier ground gap, tone stats, and optional pixel pick.",
            json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "default": 320 },
                    "height": { "type": "integer", "default": 180 },
                    "camera": { "type": "object" },
                    "focus": { "type": "array", "items": { "type": "string" } },
                    "pick": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2 },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "view.cameras",
            "List scene cameras and the resolved primary camera basis.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "view.project",
            "Project an entity or world position into pixel coordinates of the active camera.",
            json!({
                "type": "object",
                "properties": {
                    "entity": { "type": "string" },
                    "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "width": { "type": "integer", "default": 1280 },
                    "height": { "type": "integer", "default": 720 },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_UI) {
        tools.push(tool(
            "ui.read",
            "Read the declarative UiDocument embedded in the active (or specified) scene.",
            json!({
                "type": "object",
                "properties": { "scene": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "ui.write",
            "Replace or set scene.ui with a validated UiDocument as a revertible revision.",
            json!({
                "type": "object",
                "required": ["ui"],
                "properties": {
                    "ui": { "type": "object", "description": "Canonical UiDocument JSON." },
                    "scene": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "ui.check",
            "Audit scene.ui across default viewports (1280x720, 1920x1080, 800x600) plus an optional custom viewport.",
            json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "bindings": { "type": "object", "additionalProperties": { "type": "string" } }
                }
            }),
        ));
        tools.push(tool(
            "ui.compile_tsx",
            "Compile `@zulvox/ui` TSX (+ optional CSS) into a canonical UiDocument, optionally committing it to the scene as a validated, revertible revision.",
            json!({
                "type": "object",
                "properties": {
                    "tsxPath": { "type": "string", "description": "Project-relative path to a .tsx file." },
                    "tsxSource": { "type": "string", "description": "Inline TSX source code (alternative to tsxPath)." },
                    "cssPath": { "type": "string", "description": "Optional project-relative path to a .css stylesheet." },
                    "cssSource": { "type": "string", "description": "Optional inline CSS stylesheet source." },
                    "id": { "type": "string", "default": "hud" },
                    "name": { "type": "string", "default": "HUD" },
                    "scene": { "type": "string" },
                    "writeToScene": { "type": "boolean", "default": false },
                    "summary": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_AUDIO) {
        tools.push(tool(
            "audio.synth",
            "Synthesize a deterministic procedural WAV sound effect into the project workspace.",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": { "type": "string", "description": "Project-relative output .wav path (e.g. assets/pickup.wav)." },
                    "preset": { "type": "string" },
                    "freq": { "type": "number" },
                    "duration": { "type": "number" },
                    "seed": { "type": "integer", "default": 1 },
                    "summary": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "audio.presets",
            "List built-in deterministic procedural audio synthesis presets.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "audio.status",
            "Return audio subsystem metadata, sample rate, presets, and project WAV assets.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_PROCGEN) {
        tools.push(tool(
            "procgen.mesh",
            "Generate a deterministic watertight glTF 2.0 .glb mesh into the project workspace.",
            json!({
                "type": "object",
                "required": ["kind", "path"],
                "properties": {
                    "kind": { "type": "string" },
                    "path": { "type": "string", "description": "Project-relative output .glb path." },
                    "seed": { "type": "integer", "default": 0 },
                    "scale": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "color": { "type": "string", "description": "Hex color (#RRGGBB or #RRGGBBAA)." },
                    "metallic": { "type": "number" },
                    "roughness": { "type": "number" },
                    "summary": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "procgen.texture",
            "Generate a deterministic RGBA .png texture, tileset, or pixel-art sprite into the project workspace.",
            json!({
                "type": "object",
                "required": ["kind", "path"],
                "properties": {
                    "kind": { "type": "string" },
                    "path": { "type": "string", "description": "Project-relative output .png path." },
                    "seed": { "type": "integer", "default": 0 },
                    "width": { "type": "integer", "default": 0 },
                    "height": { "type": "integer", "default": 0 },
                    "primaryColor": { "type": "string" },
                    "secondaryColor": { "type": "string" },
                    "accentColor": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "procgen.room",
            "Generate a deterministic 3D or 2D room entity layout (optionally saved as JSON in the workspace).",
            json!({
                "type": "object",
                "required": ["space"],
                "properties": {
                    "space": { "type": "string", "enum": ["3d", "2d"] },
                    "width": { "type": "number", "default": 16.0 },
                    "depth": { "type": "number", "default": 16.0 },
                    "seed": { "type": "integer", "default": 0 },
                    "obstacles": { "type": "integer", "default": 4 },
                    "includeGoal": { "type": "boolean", "default": true },
                    "savePath": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_CRITIC) {
        tools.push(tool(
            "critic.play",
            "Run automated deterministic headless playtesting on the latest committed scene revision with scripts attached.",
            json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string" },
                    "seed": { "type": "integer", "default": 0 },
                    "maxTicks": { "type": "integer", "default": 900 },
                    "maxStuckTicks": { "type": "integer" },
                    "allowDetours": { "type": "boolean", "default": true }
                }
            }),
        ));
        tools.push(tool(
            "critic.check_ui",
            "Audit scene.ui layout, contrast, localization, overlap, overflow, and hit targets across viewports.",
            json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "bindings": { "type": "object", "additionalProperties": { "type": "string" } }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_ANIM) {
        tools.push(tool(
            "anim.clips",
            "Inspect skeleton joints and animation clips inside a project-relative skinned `.glb` or `.gltf` asset.",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": { "type": "string", "description": "Project-relative .glb or .gltf asset path." }
                }
            }),
        ));
        tools.push(tool(
            "critic.feel",
            "Run deterministic character-feel probes (jump height, airtime, accel, stopping, turn reversal) on the active scene revision.",
            json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string" },
                    "seed": { "type": "integer", "default": 0 }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_NAV) {
        tools.push(tool(
            "nav.path",
            "Compute a deterministic A* navigation path between two world positions on the active scene revision.",
            json!({
                "type": "object",
                "required": ["from", "to"],
                "properties": {
                    "from": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "to": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "radius": { "type": "number", "default": 0.45 },
                    "scene": { "type": "string" },
                    "seed": { "type": "integer", "default": 0 }
                }
            }),
        ));
        tools.push(tool(
            "nav.summary",
            "Inspect navigation agent counts and walkability grid dimensions/ratio for the active scene revision.",
            json!({
                "type": "object",
                "properties": {
                    "radius": { "type": "number", "default": 0.45 },
                    "scene": { "type": "string" },
                    "seed": { "type": "integer", "default": 0 }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_TERRAIN) {
        tools.push(tool(
            "terrain.sample",
            "Sample 3D terrain height, surface normal, and slope angle at world (x, z) on the active scene revision.",
            json!({
                "type": "object",
                "required": ["x", "z"],
                "properties": {
                    "x": { "type": "number" },
                    "z": { "type": "number" },
                    "scene": { "type": "string" },
                    "seed": { "type": "integer", "default": 0 }
                }
            }),
        ));
        tools.push(tool(
            "terrain.add_op",
            "Append a validated TerrainOp JSON object to a terrain entity's ops list as a revertible workspace revision.",
            json!({
                "type": "object",
                "required": ["id", "op"],
                "properties": {
                    "id": { "type": "string", "description": "Entity ID carrying a terrain component." },
                    "op": { "type": "object", "description": "TerrainOp JSON object (fbm, raise-lower, flatten, smooth, path-carve, terrace, clamp)." },
                    "scene": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_VFX) {
        tools.push(tool(
            "vfx.presets",
            "List all built-in deterministic particle VFX presets.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "vfx.burst",
            "Dispatch a `vfx-burst` event on the active worker if supported, or return the canonical burst event payload.",
            json!({
                "type": "object",
                "properties": {
                    "preset": { "type": "string" },
                    "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "count": { "type": "integer", "default": 24, "minimum": 1, "maximum": 4096 },
                    "seed": { "type": "integer" },
                    "target": { "type": "string" },
                    "id": { "type": "string" },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_WORKSPACE) {
        tools.push(tool(
            "workspace.presence",
            "List live connected editors, MCP agents, and CLI sessions plus Shared Workspace Service status.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "workspace.revision",
            "Return the full RevisionRecord (including inversePatches and changedFiles) by revisionId or latest head revision.",
            json!({
                "type": "object",
                "properties": {
                    "revisionId": { "type": "string", "description": "Optional revision ID; defaults to the latest head revision." }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_PROFILE) {
        tools.push(tool(
            "profile.summary",
            "Return aggregate tick timing, percentiles, and per-subsystem statistics from the running worker's flight recorder.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "profile.why",
            "Diagnose dominant subsystems causing tick spikes or budget overruns on the running worker.",
            json!({
                "type": "object",
                "properties": {
                    "budgetMs": { "type": "number", "description": "Optional tick budget override in milliseconds." },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "profile.diff",
            "Compare a baseline ProfileSummary against `after` (or the running worker's live profile summary) to detect regressions.",
            json!({
                "type": "object",
                "required": ["before"],
                "properties": {
                    "before": { "type": "object", "description": "Baseline ProfileSummary JSON." },
                    "after": { "type": "object", "description": "Optional current ProfileSummary JSON; defaults to the active worker's summary." },
                    "thresholdPct": { "type": "number", "default": 5.0 },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "profile.trace",
            "Export Chrome Trace Event JSON (Perfetto UI compatible) from the running worker's flight recorder.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_SHADER) {
        tools.push(tool(
            "shader.check",
            "Validate a custom sandboxed WGSL surface shader offline via Naga (pass either project-relative `path` or inline `source`).",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Project-relative .shader.wgsl path." },
                    "source": { "type": "string", "description": "Inline WGSL surface shader snippet (alternative to path)." }
                }
            }),
        ));
        tools.push(tool(
            "shader.templates",
            "List all built-in custom WGSL surface shader templates, parameter hints, and source snippets.",
            json!({ "type": "object", "properties": {} }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_PREFAB) {
        tools.push(tool(
            "prefab.list",
            "List all reusable `prefabs/**/*.prefab.json` files inside the open project.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "prefab.create",
            "Extract selected scene entities and their assets into a reusable `.prefab.json` file as a revertible revision.",
            json!({
                "type": "object",
                "required": ["id", "name", "path", "entityIds"],
                "properties": {
                    "id": { "type": "string" },
                    "name": { "type": "string" },
                    "path": { "type": "string", "description": "Project-relative output path (e.g. prefabs/pillar.prefab.json)." },
                    "entityIds": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
                    "scene": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "prefab.instantiate",
            "Instantiate a prefab into a scene at a world position via an atomic validated patch revision.",
            json!({
                "type": "object",
                "required": ["prefab", "id", "position"],
                "properties": {
                    "prefab": { "type": "string", "description": "Project-relative .prefab.json path." },
                    "id": { "type": "string", "description": "Stable entity ID prefix for the new instance." },
                    "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "rotation": { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 },
                    "scale": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "overrides": { "type": "object" },
                    "scene": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_PERSISTENCE) {
        tools.push(tool(
            "save.list",
            "List all persistent save slots under `.zulvox/saves/*.save.json`.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "save.read",
            "Read a save slot by name and verify its SHA-256 tamper checksum.",
            json!({
                "type": "object",
                "required": ["slot"],
                "properties": { "slot": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "save.write",
            "Write a persistent save slot atomically with a computed SHA-256 tamper checksum.",
            json!({
                "type": "object",
                "required": ["slot"],
                "properties": {
                    "slot": { "type": "string" },
                    "scene": { "type": "string", "description": "Scene path; defaults to the active scene." },
                    "tick": { "type": "integer", "default": 0 },
                    "seed": { "type": "integer", "default": 0 },
                    "goalsReached": { "type": "array", "items": { "type": "string" } },
                    "playerPosition": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "data": { "type": "object" },
                    "stateDigest": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "settings.read",
            "Read persistent user settings from `.zulvox/settings.json` (returning defaults if absent).",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "settings.write",
            "Merge and persist user settings to `.zulvox/settings.json` atomically.",
            json!({
                "type": "object",
                "required": ["settings"],
                "properties": {
                    "settings": { "type": "object", "description": "Full or partial SettingsDocument JSON fields." }
                }
            }),
        ));
        tools.push(tool(
            "strings.audit",
            "Audit localized string catalogs under `strings/<locale>.strings.json` against the base locale and scene `meta.strings`.",
            json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string" },
                    "baseLocale": { "type": "string", "default": "en" }
                }
            }),
        ));
        tools.push(tool(
            "strings.set",
            "Insert or update a localized string entry in `strings/<locale>.strings.json` as a revertible revision.",
            json!({
                "type": "object",
                "required": ["locale", "key", "value"],
                "properties": {
                    "locale": { "type": "string" },
                    "key": { "type": "string" },
                    "value": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_EXPORT) {
        tools.push(tool(
            "export.targets",
            "List all 6 standalone export targets (`windows`, `linux`, `macos`, `android`, `ios`, `web`), resolved native `zulvox-player` binaries, and WebGPU/WebGL2/signing capabilities.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "export.build",
            "Run preflight validation, pack a deterministic `.zpak` archive, emit `SHA256SUMS.txt`, and build a standalone `windows`, `linux`, `macos`, `android`, `ios`, or `web` export bundle.",
            json!({
                "type": "object",
                "required": ["target", "outDir"],
                "properties": {
                    "dir": { "type": "string", "description": "Optional project directory (defaults to the open workspace root)." },
                    "target": { "type": "string", "enum": ["windows", "linux", "macos", "android", "ios", "web"] },
                    "outDir": { "type": "string", "description": "Output directory for standalone export artifacts." },
                    "profile": { "type": "string", "enum": ["release", "debug"], "default": "release" },
                    "playerBin": { "type": "string", "description": "Optional explicit path to a prebuilt `zulvox-player` binary." },
                    "requireTsc": { "type": "boolean", "default": false },
                    "skipValidation": { "type": "boolean", "default": false }
                }
            }),
        ));
        tools.push(tool(
            "export.verify",
            "Verify a standalone executable with embedded `.zpak`, standalone `.zpak` archive, or Web/WASM export directory.",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": { "type": "string", "description": "Path to exported executable, `.zpak`, or Web bundle directory." }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_ASSET_GEN) {
        tools.push(tool(
            "assets.hooks_status",
            "Return the active project's `.zulvox/asset-gen.json` configuration (or disabled default) and built-in `procgen-local` provider metadata.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "assets.hooks_configure",
            "Configure opt-in asset generation hooks in `.zulvox/asset-gen.json` (disabled by default for safety).",
            json!({
                "type": "object",
                "required": ["enabled", "allowExternalCommands"],
                "properties": {
                    "enabled": { "type": "boolean" },
                    "allowExternalCommands": { "type": "boolean" },
                    "providers": {
                        "type": "array",
                        "description": "Optional list of external AssetGenProviderConfig entries; omits to preserve existing providers.",
                        "items": {
                            "type": "object",
                            "required": ["id", "kinds", "command"],
                            "properties": {
                                "id": { "type": "string" },
                                "kinds": {
                                    "type": "array",
                                    "items": { "type": "string", "enum": ["mesh", "texture", "audio", "shader"] }
                                },
                                "command": { "type": "string" },
                                "args": { "type": "array", "items": { "type": "string" } },
                                "timeoutS": { "type": "integer", "minimum": 1, "maximum": 300, "default": 60 },
                                "enabled": { "type": "boolean", "default": false },
                                "description": { "type": "string" }
                            }
                        }
                    }
                }
            }),
        ));
        tools.push(tool(
            "assets.generate",
            "Generate a mesh, texture, audio, or shader asset via deterministic `procgen-local` (default) or an explicitly enabled external hook provider.",
            json!({
                "type": "object",
                "required": ["kind", "prompt", "outPath"],
                "properties": {
                    "kind": { "type": "string", "enum": ["mesh", "texture", "audio", "shader"] },
                    "prompt": { "type": "string" },
                    "outPath": { "type": "string", "description": "Project-relative output path (no '..' or '.zulvox/')." },
                    "provider": { "type": "string", "description": "Optional provider ID; defaults to 'procgen-local'." },
                    "style": { "type": "string" },
                    "seed": { "type": "integer", "default": 0 },
                    "params": { "type": "object" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_IMPORT) {
        tools.push(tool(
            "assets.import_probe",
            "Probe native formats (`.glb`/`.gltf`/`.obj`, `.wav`/`.ogg`/`.mp3`, `.png`/`.jpg`/`.hdr`) and optional external converters (`Blender`, `Assimp`, `FBX2glTF`).",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "assets.import",
            "Import an external mesh (`.glb`/`.gltf`/`.obj`/`.fbx`/`.blend`), audio (`.wav`/`.ogg`/`.mp3`), or texture into the active project and optionally register it in `scene.assets`.",
            json!({
                "type": "object",
                "required": ["sourcePath"],
                "properties": {
                    "sourcePath": { "type": "string", "description": "Path to external source file." },
                    "outPath": { "type": "string", "description": "Optional project-relative output path (no '..' or '.zulvox/')." },
                    "backend": { "type": "string", "enum": ["auto", "native", "blender", "assimp", "fbx2gltf"], "default": "auto" },
                    "scale": { "type": "number", "default": 1.0 },
                    "groundY": { "type": "boolean", "default": false },
                    "centerXz": { "type": "boolean", "default": false },
                    "registerAssetKey": { "type": "string", "description": "Optional asset key to add/replace in scene.assets." },
                    "scene": { "type": "string", "description": "Optional target scene file path." },
                    "timeoutS": { "type": "integer", "minimum": 5, "maximum": 300, "default": 120 }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_MULTIPLAYER) {
        tools.push(tool(
            "net.simulate",
            "Run a deterministic multi-peer rollback simulation under simulated latency, jitter, packet loss, and reorder against the active scene.",
            json!({
                "type": "object",
                "properties": {
                    "players": { "type": "integer", "minimum": 1, "maximum": 4, "default": 2 },
                    "ticks": { "type": "integer", "minimum": 1, "maximum": 1800, "default": 180 },
                    "seed": { "type": "integer", "default": 42 },
                    "latencyTicks": { "type": "integer", "minimum": 0, "maximum": 30, "default": 3 },
                    "jitterTicks": { "type": "integer", "minimum": 0, "maximum": 15, "default": 1 },
                    "packetLossPct": { "type": "number", "minimum": 0, "maximum": 50, "default": 10.0 },
                    "reorderPct": { "type": "number", "minimum": 0, "maximum": 50, "default": 15.0 },
                    "inputDelayFrames": { "type": "integer", "minimum": 0, "maximum": 16, "default": 2 },
                    "maxRollbackFrames": { "type": "integer", "minimum": 1, "maximum": 60, "default": 12 },
                    "desyncCheckInterval": { "type": "integer", "minimum": 0, "maximum": 600, "default": 30 },
                    "injectDesyncTick": { "type": "integer" },
                    "scene": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "net.loopback_verify",
            "Run a 2-peer real OS loopback UDP handshake and deterministic rollback convergence verification on the active scene.",
            json!({
                "type": "object",
                "properties": {
                    "ticks": { "type": "integer", "minimum": 1, "maximum": 1200, "default": 90 },
                    "seed": { "type": "integer", "default": 7 },
                    "scene": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "splitscreen.preview",
            "Render a local multi-viewport split-screen PNG preview (`2h`, `2v`, `3`, `4g`) of the active scene offscreen.",
            json!({
                "type": "object",
                "required": ["savePath"],
                "properties": {
                    "savePath": { "type": "string", "description": "Output PNG path." },
                    "layout": { "type": "string", "enum": ["2h", "2v", "3", "4g"], "default": "2h" },
                    "width": { "type": "integer", "default": 640 },
                    "height": { "type": "integer", "default": 360 },
                    "scene": { "type": "string" }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_SIGNING) {
        tools.push(tool(
            "export.sign_probe",
            "Probe host availability of cross-platform code-signing, notarization, Apple, Android, and Linux packaging tools.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "export.sign_plan",
            "Refresh `SHA256SUMS.txt`, emit `signing-manifest.json`, and produce (or opt-in execute) a platform signing and notarization plan.",
            json!({
                "type": "object",
                "required": ["target", "artifactPath"],
                "properties": {
                    "target": { "type": "string", "enum": ["windows", "linux", "macos", "android", "ios", "web"] },
                    "artifactPath": { "type": "string" },
                    "identity": { "type": "string" },
                    "keystore": { "type": "string" },
                    "entitlements": { "type": "string" },
                    "timestampUrl": { "type": "string" },
                    "appleTeamId": { "type": "string" },
                    "dryRun": { "type": "boolean", "default": true }
                }
            }),
        ));
        tools.push(tool(
            "export.verify_checksums",
            "Verify `SHA256SUMS.txt` SHA-256 digests and optional Web `sri-manifest.json` SHA-384 Subresource Integrity hashes in an export directory.",
            json!({
                "type": "object",
                "required": ["dir"],
                "properties": {
                    "dir": { "type": "string" }
                }
            }),
        ));
    }

    tools
}
