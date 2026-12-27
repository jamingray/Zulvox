use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use zulvox_contract::SceneDocument;

use crate::world::{SimEvent, World};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptLogEntry {
    pub tick: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    pub level: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptRuntimeError {
    pub tick: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    pub module: String,
    pub hook: String,
    pub message: String,
    pub disabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptReloadResult {
    pub ok: bool,
    pub module: String,
    pub reloaded_entities: Vec<String>,
    pub preserved_state_count: usize,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptStats {
    pub loaded_modules: Vec<String>,
    pub active_instances: usize,
    pub disabled_modules: Vec<String>,
    pub last_tick_calls: u64,
    pub total_errors: usize,
    #[serde(default)]
    pub last_tick_vm_calls: u64,
    #[serde(default)]
    pub last_tick_state_bytes_copied: u64,
    #[serde(default)]
    pub total_state_bytes_copied: u64,
    #[serde(default)]
    pub last_tick_dirty_state_entities: usize,
    #[serde(default)]
    pub js_heap_bytes: u64,
    #[serde(default)]
    pub js_memory_limit_bytes: u64,
    #[serde(default)]
    pub preloaded_modules_count: usize,
}

/// Pluggable deterministic scripting backend attached to a `World` (`zulvox-script` in M2).
pub trait ScriptEngine: Send {
    fn init_world(&mut self, world: &mut World) -> Result<(), String>;
    fn step_scripts(&mut self, world: &mut World, dt: f32, tick_events: &[SimEvent]);
    fn on_entity_despawned(&mut self, world: &mut World, entity_id: &str);
    fn reload_module(
        &mut self,
        world: &mut World,
        module_path: &str,
        new_source: Option<&str>,
    ) -> ScriptReloadResult;
    fn on_world_restored(&mut self, world: &mut World) -> Result<(), String>;
    /// Invoked after an explicit gameplay reset (`ui-reset` or `POST /reset`), distinct from raw snapshot `restore`.
    fn on_world_reset(&mut self, _world: &mut World) -> Result<(), String> {
        Ok(())
    }
    /// Evaluates a sandboxed debug/REPL expression against the current `World` (outside `StateDigest`, `v3.4.0`).
    fn eval_debug(&mut self, _world: &mut World, _expr: &str) -> Result<String, String> {
        Err("debug REPL not supported by this ScriptEngine".to_string())
    }
    /// Seeds raw preloaded script source texts (normalized relative path -> source) from `World::load_project_content`
    /// so transitions can compile/evaluate modules without synchronous disk reads (`R2.6`).
    fn seed_preloaded_sources(&mut self, _sources: &BTreeMap<String, String>) {}
    /// Preloads and transpiles script dependencies referenced by `scenes` outside the hot tick (`R2.6`).
    /// Implementations must NOT install unreferenced modules into `loaded_modules` or mutate live JS state.
    fn preload_scene_scripts(&mut self, _scenes: &[&SceneDocument]) -> Result<(), String> {
        Ok(())
    }
    /// Prepares (reads, transpiles, evaluates) script modules referenced by `target_scene` and any
    /// carried persistent entities in `world` before committing a scene transition.
    /// Implementations must leave live JS state untouched if any module fails.
    fn prepare_scene_modules(
        &mut self,
        _world: &World,
        _target_scene: &SceneDocument,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Initializes scripted entities for a staged scene transition.
    /// Unlike `init_world`, any module load or `init()` failure must roll back newly staged JS state
    /// and return `Err` naming the failing module and entity so the caller can abort atomically.
    fn init_transition_world(&mut self, world: &mut World) -> Result<(), String> {
        self.init_world(world)
    }
    fn stats(&self) -> ScriptStats;
}

/// Factory capability allowing `World` to lazily instantiate a `ScriptEngine` when transitioning
/// from a script-free scene into a scripted scene (`S1`).
pub trait ScriptEngineFactory: Send + Sync {
    fn create_engine(&self, project_root: Option<&Path>) -> Result<Box<dyn ScriptEngine>, String>;
}
