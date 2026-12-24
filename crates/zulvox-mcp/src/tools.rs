use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use clap::ValueEnum;
use rmcp::model::{JsonObject, Tool};
use serde_json::{Value, json};

/// Separator style used when advertising MCP tool identifiers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum ToolSeparator {
    /// Host-compatible `namespace_action` names matching `^[a-zA-Z0-9_-]+$` (default).
    #[default]
    Underscore,
    /// Legacy `namespace.action` names for older MCP clients.
    Dot,
}

impl ToolSeparator {
    fn format_tool_name(self, canonical_underscore: &str) -> String {
        match self {
            Self::Underscore => canonical_underscore.to_string(),
            Self::Dot => match canonical_underscore.split_once('_') {
                Some((ns, rest)) => format!("{ns}.{rest}"),
                None => canonical_underscore.to_string(),
            },
        }
    }
}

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

pub const ALL_OPTIONAL_TOOLSETS: &[&str] = &[
    TOOLSET_REPLAY,
    TOOLSET_SCRIPTS,
    TOOLSET_VIEW,
    TOOLSET_UI,
    TOOLSET_AUDIO,
    TOOLSET_PROCGEN,
    TOOLSET_CRITIC,
    TOOLSET_ANIM,
    TOOLSET_NAV,
    TOOLSET_TERRAIN,
    TOOLSET_VFX,
    TOOLSET_WORKSPACE,
    TOOLSET_PROFILE,
    TOOLSET_SHADER,
    TOOLSET_PREFAB,
    TOOLSET_PERSISTENCE,
    TOOLSET_EXPORT,
    TOOLSET_ASSET_GEN,
    TOOLSET_IMPORT,
    TOOLSET_MULTIPLAYER,
    TOOLSET_SIGNING,
];

/// Returns all 21 optional MCP toolset names accepted by `tools_enable`.
pub fn all_optional_toolsets() -> &'static [&'static str] {
    ALL_OPTIONAL_TOOLSETS
}

fn obj_schema(val: Value) -> Arc<JsonObject> {
    match val {
        Value::Object(mut map) => {
            if map.get("type").and_then(Value::as_str) == Some("object") {
                map.entry("additionalProperties".to_string())
                    .or_insert(Value::Bool(false));
            }
            Arc::new(map)
        }
        _ => Arc::new(JsonObject::new()),
    }
}

fn tool(name: &'static str, desc: &'static str, schema: Value) -> Tool {
    Tool::new(name, desc, obj_schema(schema))
}

/// Returns the tool descriptors (including full `inputSchema`) owned by `toolsets`.
pub fn tools_for_toolsets(toolsets: &[String], separator: ToolSeparator) -> Vec<Tool> {
    let set: HashSet<String> = toolsets.iter().cloned().collect();
    build_tool_list_with_separator(&set, separator)
        .into_iter()
        .filter(|t| toolset_for_tool(t.name.as_ref()).is_some_and(|owner| set.contains(owner)))
        .collect()
}

/// Validates that `args` is an object (or null) containing only keys declared in the tool's schema.
///
/// Unknown tool names return `Ok(())` so the caller can emit the standard `unknown tool` MCP error.
pub fn validate_tool_args(canonical_tool_name: &str, args: &Value) -> Result<(), String> {
    static ALLOWED_KEYS: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();
    let table = ALLOWED_KEYS.get_or_init(|| {
        let all: HashSet<String> = ALL_OPTIONAL_TOOLSETS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let mut map = HashMap::new();
        for t in build_tool_list_canonical(&all) {
            let mut keys: Vec<String> = t
                .input_schema
                .get("properties")
                .and_then(Value::as_object)
                .map(|props| props.keys().cloned().collect())
                .unwrap_or_default();
            keys.sort();
            map.insert(t.name.to_string(), keys);
        }
        map
    });

    let Some(allowed) = table.get(canonical_tool_name) else {
        return Ok(());
    };
    if args.is_null() {
        return Ok(());
    }
    let Some(obj) = args.as_object() else {
        return Err(format!(
            "arguments for tool '{canonical_tool_name}' must be a JSON object"
        ));
    };
    let mut unknown: Vec<&str> = obj
        .keys()
        .filter(|k| allowed.binary_search(k).is_err())
        .map(String::as_str)
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort();
    Err(format!(
        "unknown argument(s) [{}] for tool '{canonical_tool_name}'; valid arguments: [{}]",
        unknown.join(", "),
        allowed.join(", ")
    ))
}

/// Returns the toolset name owning `tool_name`, or `None` if it belongs to the default lean set.
/// Accepts both canonical underscore (`view_render`) and legacy dotted (`view_render`) names.
pub fn toolset_for_tool(tool_name: &str) -> Option<&'static str> {
    let norm = tool_name.replace('.', "_");
    match norm.as_str() {
        "replay_verify" => Some(TOOLSET_REPLAY),
        "script_list" | "script_logs" | "script_stats" => Some(TOOLSET_SCRIPTS),
        "view_render" | "view_inspect" | "view_cameras" | "view_project" => Some(TOOLSET_VIEW),
        "ui_read" | "ui_write" | "ui_check" | "ui_compile_tsx" => Some(TOOLSET_UI),
        "audio_synth" | "audio_presets" | "audio_status" => Some(TOOLSET_AUDIO),
        "procgen_mesh" | "procgen_texture" | "procgen_room" => Some(TOOLSET_PROCGEN),
        "critic_play" | "critic_check_ui" => Some(TOOLSET_CRITIC),
        "anim_clips" | "critic_feel" => Some(TOOLSET_ANIM),
        "nav_path" | "nav_summary" => Some(TOOLSET_NAV),
        "terrain_sample" | "terrain_add_op" => Some(TOOLSET_TERRAIN),
        "vfx_presets" | "vfx_burst" => Some(TOOLSET_VFX),
        "workspace_presence" | "workspace_revision" => Some(TOOLSET_WORKSPACE),
        "profile_summary" | "profile_why" | "profile_diff" | "profile_trace" => {
            Some(TOOLSET_PROFILE)
        }
        "shader_check" | "shader_templates" => Some(TOOLSET_SHADER),
        "prefab_list" | "prefab_create" | "prefab_instantiate" => Some(TOOLSET_PREFAB),
        "save_list" | "save_read" | "save_write" | "settings_read" | "settings_write"
        | "strings_audit" | "strings_set" => Some(TOOLSET_PERSISTENCE),
        "export_targets" | "export_build" | "export_verify" => Some(TOOLSET_EXPORT),
        "assets_hooks_status" | "assets_hooks_configure" | "assets_generate" => {
            Some(TOOLSET_ASSET_GEN)
        }
        "assets_import_probe" | "assets_import" => Some(TOOLSET_IMPORT),
        "net_simulate" | "net_loopback_verify" | "splitscreen_preview" => Some(TOOLSET_MULTIPLAYER),
        "export_sign_probe" | "export_sign_plan" | "export_verify_checksums" => {
            Some(TOOLSET_SIGNING)
        }
        _ => None,
    }
}

/// Builds the active MCP tool list using default host-compatible underscore tool names.
pub fn build_tool_list(enabled_toolsets: &HashSet<String>) -> Vec<Tool> {
    build_tool_list_with_separator(enabled_toolsets, ToolSeparator::Underscore)
}

/// Builds the active MCP tool list: 32 default core tools plus any enabled optional toolsets,
/// formatted with the requested [`ToolSeparator`].
pub fn build_tool_list_with_separator(
    enabled_toolsets: &HashSet<String>,
    separator: ToolSeparator,
) -> Vec<Tool> {
    let mut tools = build_tool_list_canonical(enabled_toolsets);
    if separator == ToolSeparator::Dot {
        for t in &mut tools {
            t.name = separator.format_tool_name(&t.name).into();
        }
    }
    tools
}

fn build_tool_list_canonical(enabled_toolsets: &HashSet<String>) -> Vec<Tool> {
    let mut tools = vec![
        // Project & Scene (6)
        tool(
            "project_create",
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
            "project_open",
            "Open an existing Zulvox project directory as the active session workspace.",
            json!({
                "type": "object",
                "required": ["dir"],
                "properties": {
                    "dir": { "type": "string", "description": "Path to project folder containing zulvox.project_json." }
                }
            }),
        ),
        tool(
            "scene_list",
            "List all *.scene_json files in the open project and identify the active scene.",
            json!({ "type": "object", "properties": {} }),
        ),
        tool(
            "scene_open",
            "Switch the active scene for editing and headless play.",
            json!({
                "type": "object",
                "required": ["scene"],
                "properties": { "scene": { "type": "string" } }
            }),
        ),
        tool(
            "scene_read",
            "Read the canonical JSON of the active (or specified) scene.",
            json!({
                "type": "object",
                "properties": { "scene": { "type": "string" } }
            }),
        ),
        tool(
            "scene_patch",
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
            "entity_add",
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
            "entity_delete",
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
            "entity_set_component",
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
            "entity_reparent",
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
            "critic_check",
            "Run deterministic static contract validation rules against the active (or specified) scene.",
            json!({
                "type": "object",
                "properties": { "scene": { "type": "string" } }
            }),
        ),
        tool(
            "critic_selftest",
            "Run a deterministic headless self-test scenario (`smoke`, name in selftest/, or path) and return pass/fail + digest.",
            json!({
                "type": "object",
                "properties": {
                    "scenario": { "type": "string", "default": "smoke" },
                    "seed": { "type": "integer", "default": 0 },
                    "scene": { "type": "string", "description": "Optional project-relative .scene.json override." }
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
            "notes_read",
            "Read persistent cross-session notes recorded for this project.",
            json!({
                "type": "object",
                "properties": { "limit": { "type": "integer", "default": 50 } }
            }),
        ),
        tool(
            "notes_append",
            "Append a persistent note about this project for future agent sessions.",
            json!({
                "type": "object",
                "required": ["note"],
                "properties": { "note": { "type": "string" } }
            }),
        ),
        // Headless Play & Testing (8)
        tool(
            "play_start",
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
            "play_stop",
            "Gracefully stop a running headless worker session.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ),
        tool(
            "play_step",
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
            "play_input",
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
            "play_query",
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
            "play_wait_event",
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
            "play_snapshot",
            "Capture a complete deterministic WorldSnapshot JSON from the running worker.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ),
        tool(
            "play_restore",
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
            "play_reload_module",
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
            "script_read",
            "Read a project-relative TypeScript or JavaScript gameplay script file.",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": { "path": { "type": "string" } }
            }),
        ),
        tool(
            "script_write",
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
            "script_check",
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
            "tools_enable",
            "Enable one or more optional domain toolsets for this session and return full parameter schemas (`replay`, `scripts`, `view`, `ui`, `audio`, `procgen`, `critic`, `anim`, `nav`, `terrain`, `vfx`, `workspace`, `profile`, `shader`, `prefab`, `persistence`, `export`, `asset_gen`, `import`, `multiplayer`, `signing`).",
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
                                "import",
                                "multiplayer",
                                "signing"
                            ]
                        }
                    }
                }
            }),
        ),
        tool(
            "explain_search",
            "Search Zulvox components, validation rule codes, and built-in assets.",
            json!({
                "type": "object",
                "required": ["query"],
                "properties": { "query": { "type": "string" } }
            }),
        ),
        tool(
            "explain_component",
            "Inspect fields, defaults, allowed values, and JSON example for a scene component.",
            json!({
                "type": "object",
                "required": ["component"],
                "properties": { "component": { "type": "string" } }
            }),
        ),
        tool(
            "explain_rule",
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
            "replay_verify",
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
            "script_list",
            "List all `.ts` and `.js` gameplay script files inside the open project.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "script_logs",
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
            "script_stats",
            "Inspect loaded modules, disabled modules, active instances, and call counts from the running worker.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_VIEW) {
        tools.push(tool(
            "view_render",
            "Render an offscreen PNG frame from the running GPU worker (requires play_start({ offscreen: true })).",
            json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "default": 640 },
                    "height": { "type": "integer", "default": 360 },
                    "renderWidth": { "type": "integer", "minimum": 64, "maximum": 7680, "description": "Optional internal render width in pixels (64..=7680); must be paired with renderHeight." },
                    "renderHeight": { "type": "integer", "minimum": 64, "maximum": 4320, "description": "Optional internal render height in pixels (64..=4320); must be paired with renderWidth." },
                    "eye": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "target": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "fov": { "type": "number" },
                    "orthoSize": { "type": "number" },
                    "savePath": { "type": "string" },
                    "includeBase64": { "type": "boolean", "default": false },
                    "uiScale": { "type": "number", "description": "Optional logical UI scale factor override (0.5..=4.0)." },
                    "sessionId": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "view_inspect",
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
            "view_cameras",
            "List scene cameras and the resolved primary camera basis.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "view_project",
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
            "ui_read",
            "Read the declarative UiDocument embedded in the active (or specified) scene.",
            json!({
                "type": "object",
                "properties": { "scene": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "ui_write",
            "Replace or set scene_ui with a validated UiDocument as a revertible revision.",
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
            "ui_check",
            "Audit scene_ui across default viewports (1280x720, 1920x1080, 800x600) plus an optional custom viewport.",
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
            "ui_compile_tsx",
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
            "audio_synth",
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
            "audio_presets",
            "List built-in deterministic procedural audio synthesis presets.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "audio_status",
            "Return audio subsystem metadata, sample rate, presets, and project WAV assets.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_PROCGEN) {
        tools.push(tool(
            "procgen_mesh",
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
            "procgen_texture",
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
            "procgen_room",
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
            "critic_play",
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
            "critic_check_ui",
            "Audit scene_ui layout, contrast, localization, overlap, overflow, and hit targets across viewports.",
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
            "anim_clips",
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
            "critic_feel",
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
            "nav_path",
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
            "nav_summary",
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
            "terrain_sample",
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
            "terrain_add_op",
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
            "vfx_presets",
            "List all built-in deterministic particle VFX presets.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "vfx_burst",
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
            "workspace_presence",
            "List live connected editors, MCP agents, and CLI sessions plus Shared Workspace Service status.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "workspace_revision",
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
            "profile_summary",
            "Return aggregate tick timing, percentiles, and per-subsystem statistics from the running worker's flight recorder.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "profile_why",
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
            "profile_diff",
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
            "profile_trace",
            "Export Chrome Trace Event JSON (Perfetto UI compatible) from the running worker's flight recorder.",
            json!({
                "type": "object",
                "properties": { "sessionId": { "type": "string" } }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_SHADER) {
        tools.push(tool(
            "shader_check",
            "Validate a custom sandboxed WGSL surface shader offline via Naga (pass either project-relative `path` or inline `source`).",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Project-relative .shader_wgsl path." },
                    "source": { "type": "string", "description": "Inline WGSL surface shader snippet (alternative to path)." }
                }
            }),
        ));
        tools.push(tool(
            "shader_templates",
            "List all built-in custom WGSL surface shader templates, parameter hints, and source snippets.",
            json!({ "type": "object", "properties": {} }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_PREFAB) {
        tools.push(tool(
            "prefab_list",
            "List all reusable `prefabs/**/*.prefab_json` files inside the open project.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "prefab_create",
            "Extract selected scene entities and their assets into a reusable `.prefab_json` file as a revertible revision.",
            json!({
                "type": "object",
                "required": ["id", "name", "path", "entityIds"],
                "properties": {
                    "id": { "type": "string" },
                    "name": { "type": "string" },
                    "path": { "type": "string", "description": "Project-relative output path (e.g. prefabs/pillar.prefab_json)." },
                    "entityIds": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
                    "scene": { "type": "string" },
                    "summary": { "type": "string" }
                }
            }),
        ));
        tools.push(tool(
            "prefab_instantiate",
            "Instantiate a prefab into a scene at a world position via an atomic validated patch revision.",
            json!({
                "type": "object",
                "required": ["prefab", "id", "position"],
                "properties": {
                    "prefab": { "type": "string", "description": "Project-relative .prefab_json path." },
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
            "save_list",
            "List all persistent save slots under `.zulvox/saves/*.save_json`.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "save_read",
            "Read a save slot by name and verify its SHA-256 tamper checksum.",
            json!({
                "type": "object",
                "required": ["slot"],
                "properties": { "slot": { "type": "string" } }
            }),
        ));
        tools.push(tool(
            "save_write",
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
            "settings_read",
            "Read persistent user settings from `.zulvox/settings_json` (returning defaults if absent).",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "settings_write",
            "Merge and persist user settings to `.zulvox/settings_json` atomically.",
            json!({
                "type": "object",
                "required": ["settings"],
                "properties": {
                    "settings": { "type": "object", "description": "Full or partial SettingsDocument JSON fields." }
                }
            }),
        ));
        tools.push(tool(
            "strings_audit",
            "Audit localized string catalogs under `strings/<locale>.strings_json` against the base locale and scene `meta.strings`.",
            json!({
                "type": "object",
                "properties": {
                    "scene": { "type": "string" },
                    "baseLocale": { "type": "string", "default": "en" }
                }
            }),
        ));
        tools.push(tool(
            "strings_set",
            "Insert or update a localized string entry in `strings/<locale>.strings_json` as a revertible revision.",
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
            "export_targets",
            "List all 6 standalone export targets (`windows`, `linux`, `macos`, `android`, `ios`, `web`), resolved native `zulvox-player` binaries, and WebGPU/WebGL2/signing capabilities.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "export_build",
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
            "export_verify",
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
            "assets_hooks_status",
            "Return the active project's `.zulvox/asset-gen.json` configuration (or disabled default) and built-in `procgen-local` provider metadata.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "assets_hooks_configure",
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
            "assets_generate",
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
            "assets_import_probe",
            "Probe native formats (`.glb`/`.gltf`/`.obj`, `.wav`/`.ogg`/`.mp3`, `.png`/`.jpg`/`.hdr`) and optional external converters (`Blender`, `Assimp`, `FBX2glTF`).",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "assets_import",
            "Import an external mesh (`.glb`/`.gltf`/`.obj`/`.fbx`/`.blend`), audio (`.wav`/`.ogg`/`.mp3`), or texture into the active project and optionally register it in `scene_assets`.",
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
                    "registerAssetKey": { "type": "string", "description": "Optional asset key to add/replace in scene_assets." },
                    "scene": { "type": "string", "description": "Optional target scene file path." },
                    "timeoutS": { "type": "integer", "minimum": 5, "maximum": 300, "default": 120 }
                }
            }),
        ));
    }

    if enabled_toolsets.contains(TOOLSET_MULTIPLAYER) {
        tools.push(tool(
            "net_simulate",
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
            "net_loopback_verify",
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
            "splitscreen_preview",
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
            "export_sign_probe",
            "Probe host availability of cross-platform code-signing, notarization, Apple, Android, and Linux packaging tools.",
            json!({ "type": "object", "properties": {} }),
        ));
        tools.push(tool(
            "export_sign_plan",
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
            "export_verify_checksums",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critic_selftest_schema_accepts_scene_and_rejects_unknown_keys() {
        let tools = build_tool_list(&HashSet::new());
        let st = tools
            .iter()
            .find(|t| t.name == "critic_selftest")
            .expect("critic_selftest tool present");
        let props = st
            .input_schema
            .get("properties")
            .and_then(Value::as_object)
            .expect("properties object");
        assert!(props.contains_key("scenario"));
        assert!(props.contains_key("seed"));
        assert!(props.contains_key("scene"));
        assert_eq!(
            props["scene"].get("type").and_then(Value::as_str),
            Some("string")
        );

        validate_tool_args(
            "critic_selftest",
            &json!({ "scenario": "smoke", "seed": 1, "scene": "scenes/alt.scene.json" }),
        )
        .expect("scene arg should validate");
        assert!(
            validate_tool_args("critic_selftest", &json!({ "bogus": true })).is_err(),
            "unknown arg should be rejected"
        );
    }
}
