use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component as PathComponent, Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use oxc_allocator::Allocator;
use oxc_ast::ast::{Declaration, Statement, VariableDeclarationKind};
use oxc_parser::Source;
use oxc_span::SourceType;
use rquickjs::loader::{ImportAttributes, Loader, Resolver};
use rquickjs::{
    Context, Ctx, Error as JsError, Exception, Function, Module, Object, Runtime, TypedArray, Value,
};
use serde_json::{Value as JsonValue, json};
use zulvox_contract::{
    AudioBus, Component, EntityDoc, GraphicsQualityPreset, GraphicsSettings, ReverbPreset,
    SceneDocument, TransformDoc, WindowMode,
};
use zulvox_sim::{
    AudioDspCommand, GraphicsCommand, ScriptEngine, ScriptEngineFactory, ScriptLogEntry,
    ScriptReloadResult, ScriptRuntimeError, ScriptStats, SimEvent, World,
};

use crate::transpile::transpile_ts;

#[derive(Debug, Clone)]
pub struct ScriptConfig {
    pub memory_limit_bytes: usize,
    pub max_stack_bytes: usize,
    pub call_interrupt_budget: u64,
}

impl Default for ScriptConfig {
    fn default() -> Self {
        Self {
            memory_limit_bytes: 32 * 1024 * 1024,
            max_stack_bytes: 512 * 1024,
            call_interrupt_budget: 2_000,
        }
    }
}

struct ActiveHost {
    world: *mut World,
    active_stream: String,
    active_entity: Option<String>,
    active_module: Option<String>,
    batch_errors: usize,
}

thread_local! {
    static ACTIVE_HOST: Cell<*mut ActiveHost> = const { Cell::new(ptr::null_mut()) };
    static IN_HOST_CALL: Cell<bool> = const { Cell::new(false) };
}

struct HostGuard(*mut ActiveHost);

impl HostGuard {
    fn enter(host: &mut ActiveHost) -> Self {
        let prev = ACTIVE_HOST.replace(host as *mut ActiveHost);
        Self(prev)
    }
}

impl Drop for HostGuard {
    fn drop(&mut self) {
        ACTIVE_HOST.set(self.0);
    }
}

struct ReentryGuard;

impl ReentryGuard {
    fn acquire() -> Option<Self> {
        if IN_HOST_CALL.replace(true) {
            None
        } else {
            Some(Self)
        }
    }
}

impl Drop for ReentryGuard {
    fn drop(&mut self) {
        IN_HOST_CALL.set(false);
    }
}

fn with_host<R>(f: impl FnOnce(&mut ActiveHost, &mut World) -> R) -> Result<R, JsError> {
    let ptr = ACTIVE_HOST.get();
    if ptr.is_null() {
        return Err(JsError::new_from_js("host", "no active Zulvox World"));
    }
    let _guard = ReentryGuard::acquire()
        .ok_or_else(|| JsError::new_from_js("host", "re-entrant host call rejected"))?;
    // SAFETY: `HostGuard` guarantees `ptr` and `host.world` remain uniquely borrowed for the
    // duration of the synchronous QuickJS call on this exact thread.
    let host = unsafe { &mut *ptr };
    let world = unsafe { &mut *host.world };
    Ok(f(host, world))
}

fn normalize_module_name(raw: &str) -> String {
    let base = raw.split('#').next().unwrap_or(raw);
    let clean = base.replace('\\', "/");
    clean.strip_prefix("./").unwrap_or(&clean).to_string()
}

fn resolve_relative_posix(base: &str, rel: &str) -> Option<String> {
    let base_clean = normalize_module_name(base);
    let mut parts: Vec<&str> = base_clean.split('/').collect();
    if !parts.is_empty() {
        parts.pop();
    }
    let rel_norm = rel.replace('\\', "/");
    for seg in rel_norm.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    let joined = parts.join("/");
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

fn is_safe_rel_path(path: &str) -> bool {
    let p = PathBuf::from(path);
    !p.is_absolute()
        && p.components()
            .all(|c| !matches!(c, PathComponent::ParentDir | PathComponent::Prefix(_)))
}

#[derive(Debug, Clone)]
struct PreparedModuleEntry {
    source_text: String,
    js_code: String,
    imports: Vec<String>,
    mutable_bindings: Vec<String>,
}

#[derive(Debug, Default)]
struct PreparedCacheState {
    raw_sources: BTreeMap<String, String>,
    compiled: BTreeMap<String, PreparedModuleEntry>,
}

struct ZulvoxResolver {
    project_root: Option<PathBuf>,
    prepared_cache: Arc<Mutex<PreparedCacheState>>,
}

impl Resolver for ZulvoxResolver {
    fn resolve<'js>(
        &mut self,
        _ctx: &Ctx<'js>,
        base: &str,
        name: &str,
        _attributes: Option<ImportAttributes<'js>>,
    ) -> rquickjs::Result<String> {
        if name == "@zulvox/api" {
            return Ok("@zulvox/api".to_string());
        }
        if !(name.starts_with("./") || name.starts_with("../")) {
            return Err(JsError::new_resolving(base, name));
        }
        let resolved =
            resolve_relative_posix(base, name).ok_or_else(|| JsError::new_resolving(base, name))?;
        if !is_safe_rel_path(&resolved) {
            return Err(JsError::new_resolving(base, name));
        }
        if let Ok(cache) = self.prepared_cache.lock() {
            for candidate in [
                resolved.clone(),
                format!("{resolved}.ts"),
                format!("{resolved}.js"),
            ] {
                if cache.compiled.contains_key(&candidate)
                    || cache.raw_sources.contains_key(&candidate)
                {
                    return Ok(candidate);
                }
            }
        }
        if let Some(ref root) = self.project_root {
            for candidate in [
                resolved.clone(),
                format!("{resolved}.ts"),
                format!("{resolved}.js"),
            ] {
                if root.join(&candidate).is_file() {
                    return Ok(candidate);
                }
            }
        }
        Ok(resolved)
    }
}

struct ZulvoxLoader {
    project_root: Option<PathBuf>,
    prepared_cache: Arc<Mutex<PreparedCacheState>>,
}

impl Loader for ZulvoxLoader {
    fn load<'js>(
        &mut self,
        ctx: &Ctx<'js>,
        name: &str,
        _attributes: Option<ImportAttributes<'js>>,
    ) -> rquickjs::Result<Module<'js, rquickjs::module::Declared>> {
        if name == "@zulvox/api" {
            return Module::declare(ctx.clone(), "@zulvox/api", "export {};\n");
        }
        let rel = normalize_module_name(name);
        if !is_safe_rel_path(&rel) {
            return Err(JsError::new_loading(name));
        }
        if let Ok(cache) = self.prepared_cache.lock()
            && let Some(entry) = cache.compiled.get(&rel)
        {
            return Module::declare(ctx.clone(), rel, entry.js_code.as_str());
        }
        let raw_opt = self
            .prepared_cache
            .lock()
            .ok()
            .and_then(|c| c.raw_sources.get(&rel).cloned());
        let src = if let Some(s) = raw_opt {
            s
        } else {
            let Some(ref root) = self.project_root else {
                return Err(JsError::new_loading(name));
            };
            let full = root.join(&rel);
            fs::read_to_string(&full).map_err(|_| JsError::new_loading(name))?
        };
        let out = transpile_ts(&rel, &src).map_err(|_| JsError::new_loading(name))?;
        let mutable_bindings = detect_mutable_module_bindings(&rel, &src);
        let js_code = out.js_code.clone();
        if let Ok(mut cache) = self.prepared_cache.lock() {
            cache.raw_sources.insert(rel.clone(), src.clone());
            cache.compiled.insert(
                rel.clone(),
                PreparedModuleEntry {
                    source_text: src,
                    js_code: out.js_code,
                    imports: out.imports,
                    mutable_bindings,
                },
            );
        }
        Module::declare(ctx.clone(), rel, js_code)
    }
}

fn read_f32_arg(val: &Value<'_>) -> Vec<f32> {
    if let Ok(ta) = TypedArray::<f32>::from_value(val.clone()) {
        // SAFETY: no JS executes while reading these bytes.
        if let Some(bytes) = unsafe { ta.as_bytes() } {
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.as_chunks::<4>().0 {
                out.push(f32::from_ne_bytes(*chunk));
            }
            return out;
        }
    }
    if let Some(arr) = val.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for i in 0..arr.len() {
            if let Ok(n) = arr.get::<f32>(i) {
                out.push(n);
            } else {
                out.push(0.0);
            }
        }
        return out;
    }
    Vec::new()
}

fn parse_json_arg(s: &str) -> JsonValue {
    serde_json::from_str(s).unwrap_or(JsonValue::Null)
}

fn parse_audio_bus(name: &str) -> Option<AudioBus> {
    match name.to_ascii_lowercase().as_str() {
        "master" => Some(AudioBus::Master),
        "music" => Some(AudioBus::Music),
        "sfx" => Some(AudioBus::Sfx),
        "ambient" => Some(AudioBus::Ambient),
        "ui" => Some(AudioBus::Ui),
        _ => None,
    }
}

fn parse_reverb_preset(name: &str) -> Option<ReverbPreset> {
    match name.to_ascii_lowercase().as_str() {
        "off" => Some(ReverbPreset::Off),
        "room" => Some(ReverbPreset::Room),
        "hall" => Some(ReverbPreset::Hall),
        "cavern" => Some(ReverbPreset::Cavern),
        "sanctum" => Some(ReverbPreset::Sanctum),
        "cathedral" => Some(ReverbPreset::Cathedral),
        _ => None,
    }
}

fn format_js_exception<'js>(ctx: &Ctx<'js>, err: JsError) -> String {
    if matches!(err, JsError::Exception) {
        let caught = ctx.catch();
        if let Some(exc) = caught.as_exception() {
            let msg = exc.message().unwrap_or_default();
            let stack = exc.stack().unwrap_or_default();
            if stack.is_empty() {
                if msg.is_empty() {
                    "JavaScript exception".to_string()
                } else {
                    msg
                }
            } else {
                format!("{msg} ({})", stack.lines().next().unwrap_or(""))
            }
        } else {
            caught
                .as_string()
                .and_then(|s| s.to_string().ok())
                .unwrap_or_else(|| "JavaScript exception".to_string())
        }
    } else {
        err.to_string()
    }
}

fn host_world_positions<'js>(
    c: Ctx<'js>,
    ids: Vec<String>,
) -> rquickjs::Result<TypedArray<'js, f32>> {
    let packed = with_host(|_, w| {
        let mut out = Vec::with_capacity(ids.len() * 3);
        for id in &ids {
            if let Some(e) = w.entities.get(id) {
                let p = e.world_transform.position;
                out.push(p[0]);
                out.push(p[1]);
                out.push(p[2]);
            } else {
                out.push(f32::NAN);
                out.push(f32::NAN);
                out.push(f32::NAN);
            }
        }
        out
    })?;
    TypedArray::new(c, packed)
}

fn host_world_nearest_many<'js>(
    c: Ctx<'js>,
    from_val: Value<'js>,
    to_val: Value<'js>,
    radius: f32,
) -> rquickjs::Result<TypedArray<'js, i32>> {
    let from = read_f32_arg(&from_val);
    let to = read_f32_arg(&to_val);
    let n_from = from.len() / 3;
    let n_to = to.len() / 3;
    let r_sq = if radius.is_finite() && radius >= 0.0 {
        radius * radius
    } else {
        0.0
    };
    let mut result = vec![-1i32; n_from];
    for i in 0..n_from {
        let fx = from[i * 3];
        let fy = from[i * 3 + 1];
        let fz = from[i * 3 + 2];
        let mut best_idx = -1i32;
        let mut best_d2 = r_sq;
        for j in 0..n_to {
            let dx = to[j * 3] - fx;
            let dy = to[j * 3 + 1] - fy;
            let dz = to[j * 3 + 2] - fz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2.is_finite()
                && ((best_idx == -1 && d2 <= best_d2) || (best_idx != -1 && d2 < best_d2))
            {
                best_d2 = d2;
                best_idx = j as i32;
            }
        }
        result[i] = best_idx;
    }
    TypedArray::new(c, result)
}

fn host_world_raycast_many<'js>(
    c: Ctx<'js>,
    from_val: Value<'js>,
    dir_val: Value<'js>,
    max_dist: f32,
    exclude: String,
    mask: i64,
) -> rquickjs::Result<TypedArray<'js, f32>> {
    let from = read_f32_arg(&from_val);
    let dir = read_f32_arg(&dir_val);
    let count = (from.len() / 3).min(dir.len() / 3);
    let ex_opt = if exclude.is_empty() {
        None
    } else {
        Some(exclude)
    };
    let mask_opt = if mask >= 0 { Some(mask as u32) } else { None };
    let dists = with_host(|_, w| {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let hit = w.raycast_with_mask(
                [from[i * 3], from[i * 3 + 1], from[i * 3 + 2]],
                [dir[i * 3], dir[i * 3 + 1], dir[i * 3 + 2]],
                max_dist,
                ex_opt.as_deref(),
                mask_opt,
            );
            out.push(hit.map(|h| h.distance).unwrap_or(-1.0));
        }
        out
    })?;
    TypedArray::new(c, dists)
}

fn install_host_bindings(ctx: &Ctx<'_>) -> rquickjs::Result<()> {
    let globals = ctx.globals();
    let host = Object::new(ctx.clone())?;

    // Determinism & logging
    host.set(
        "random",
        Function::new(ctx.clone(), || -> rquickjs::Result<f64> {
            with_host(|h, w| w.next_script_random(&h.active_stream))
        })?,
    )?;
    host.set(
        "randomFor",
        Function::new(ctx.clone(), |stream: String| -> rquickjs::Result<f64> {
            with_host(|h, w| {
                let s = if stream.is_empty() {
                    h.active_stream.as_str()
                } else {
                    stream.as_str()
                };
                w.next_script_random(s)
            })
        })?,
    )?;
    host.set(
        "simTimeMs",
        Function::new(ctx.clone(), || -> rquickjs::Result<f64> {
            with_host(|_, w| (w.clock.sim_time * 1000.0).round())
        })?,
    )?;
    host.set(
        "timeJson",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| {
                json!({
                    "tick": w.clock.tick,
                    "tickRate": w.clock.tick_rate,
                    "dt": w.clock.fixed_dt,
                    "simTime": w.clock.sim_time,
                    "timeScale": w.clock.time_scale,
                })
                .to_string()
            })
        })?,
    )?;
    host.set(
        "timeSimulationPaused",
        Function::new(ctx.clone(), || -> rquickjs::Result<bool> {
            with_host(|_, w| w.simulation_paused())
        })?,
    )?;
    host.set(
        "timeSetSimulationPaused",
        Function::new(ctx.clone(), |paused: bool| -> rquickjs::Result<()> {
            with_host(|_, w| w.set_simulation_paused(paused))
        })?,
    )?;
    host.set(
        "log",
        Function::new(
            ctx.clone(),
            |level: String, message: String, data_json: String| -> rquickjs::Result<()> {
                with_host(|h, w| {
                    let data = if data_json.is_empty() {
                        None
                    } else {
                        serde_json::from_str(&data_json).ok()
                    };
                    w.push_script_log(ScriptLogEntry {
                        tick: w.clock.tick,
                        entity_id: h.active_entity.clone(),
                        module: h.active_module.clone(),
                        level,
                        message,
                        data,
                    });
                })
            },
        )?,
    )?;
    host.set(
        "logFor",
        Function::new(
            ctx.clone(),
            |eid: String,
             mod_path: String,
             level: String,
             message: String,
             data_json: String|
             -> rquickjs::Result<()> {
                with_host(|h, w| {
                    let data = if data_json.is_empty() {
                        None
                    } else {
                        serde_json::from_str(&data_json).ok()
                    };
                    w.push_script_log(ScriptLogEntry {
                        tick: w.clock.tick,
                        entity_id: if eid.is_empty() {
                            h.active_entity.clone()
                        } else {
                            Some(eid)
                        },
                        module: if mod_path.is_empty() {
                            h.active_module.clone()
                        } else {
                            Some(mod_path)
                        },
                        level,
                        message,
                        data,
                    });
                })
            },
        )?,
    )?;
    host.set(
        "eventEmitFor",
        Function::new(
            ctx.clone(),
            |eid: String, name: String, data_json: String| -> rquickjs::Result<()> {
                with_host(|h, w| {
                    let data = if data_json.is_empty() {
                        json!({})
                    } else {
                        parse_json_arg(&data_json)
                    };
                    let src = if eid.is_empty() {
                        h.active_entity.clone()
                    } else {
                        Some(eid)
                    };
                    w.emit_event(name, src, None, data);
                })
            },
        )?,
    )?;
    host.set(
        "eventEmitToFor",
        Function::new(
            ctx.clone(),
            |eid: String,
             target: String,
             name: String,
             data_json: String|
             -> rquickjs::Result<()> {
                with_host(|h, w| {
                    let data = if data_json.is_empty() {
                        json!({})
                    } else {
                        parse_json_arg(&data_json)
                    };
                    let src = if eid.is_empty() {
                        h.active_entity.clone()
                    } else {
                        Some(eid)
                    };
                    w.emit_targeted_event(name, src, target, data);
                })
            },
        )?,
    )?;
    host.set(
        "worldReachGoalFor",
        Function::new(
            ctx.clone(),
            |eid: String, goal_id: String, target: String| -> rquickjs::Result<bool> {
                with_host(|h, w| {
                    let tgt = if target.is_empty() {
                        None
                    } else {
                        Some(target)
                    };
                    let src = if eid.is_empty() {
                        h.active_entity.clone()
                    } else {
                        Some(eid)
                    };
                    w.reach_goal(&goal_id, src, tgt)
                })
            },
        )?,
    )?;
    host.set(
        "reportBatchError",
        Function::new(
            ctx.clone(),
            |mod_path: String,
             eid: String,
             hook: String,
             message: String|
             -> rquickjs::Result<()> {
                with_host(|h, w| {
                    h.batch_errors += 1;
                    w.script_disabled_modules.insert(mod_path.clone());
                    w.push_script_error(ScriptRuntimeError {
                        tick: w.clock.tick,
                        entity_id: if eid.is_empty() { None } else { Some(eid) },
                        module: mod_path,
                        hook,
                        message,
                        disabled: true,
                    });
                })
            },
        )?,
    )?;

    // Entity accessors & mutators
    host.set(
        "entityJson",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<String> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => serde_json::to_string(e).unwrap_or_else(|_| "null".to_string()),
                None => "null".to_string(),
            })
        })?,
    )?;
    host.set(
        "entityPos",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => e.transform.position.to_vec(),
                None => Vec::new(),
            })
        })?,
    )?;
    host.set(
        "entityRot",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => e.transform.rotation.to_vec(),
                None => Vec::new(),
            })
        })?,
    )?;
    host.set(
        "entityScale",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => e.transform.scale.to_vec(),
                None => Vec::new(),
            })
        })?,
    )?;
    host.set(
        "entityWorldPos",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => e.world_transform.position.to_vec(),
                None => Vec::new(),
            })
        })?,
    )?;
    host.set(
        "entityWorldRot",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => e.world_transform.rotation.to_vec(),
                None => Vec::new(),
            })
        })?,
    )?;
    host.set(
        "entityWorldScale",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => e.world_transform.scale.to_vec(),
                None => Vec::new(),
            })
        })?,
    )?;
    host.set(
        "entityVel",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| match w.entities.get(&id) {
                Some(e) => e.linear_velocity.to_vec(),
                None => Vec::new(),
            })
        })?,
    )?;
    host.set(
        "entityAlive",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.entities.get(&id).is_some_and(|e| e.alive))
        })?,
    )?;
    host.set(
        "entityVisible",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.entities.get(&id).is_some_and(|e| e.visible))
        })?,
    )?;
    host.set(
        "entityGrounded",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.entities.get(&id).is_some_and(|e| e.grounded))
        })?,
    )?;
    host.set(
        "entityName",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<String> {
            with_host(|_, w| {
                w.entities
                    .get(&id)
                    .map(|e| e.name.clone())
                    .unwrap_or_default()
            })
        })?,
    )?;
    host.set(
        "entityParent",
        Function::new(
            ctx.clone(),
            |id: String| -> rquickjs::Result<Option<String>> {
                with_host(|_, w| w.entities.get(&id).and_then(|e| e.parent.clone()))
            },
        )?,
    )?;
    host.set(
        "entityAnimClip",
        Function::new(
            ctx.clone(),
            |id: String| -> rquickjs::Result<Option<String>> {
                with_host(|_, w| w.entities.get(&id).and_then(|e| e.anim_clip.clone()))
            },
        )?,
    )?;
    host.set(
        "entityAnimTime",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<f32> {
            with_host(|_, w| w.entities.get(&id).map(|e| e.anim_time).unwrap_or(0.0))
        })?,
    )?;
    host.set(
        "entityHasTag",
        Function::new(
            ctx.clone(),
            |id: String, tag: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.entities
                        .get(&id)
                        .is_some_and(|e| e.tags.iter().any(|t| t == &tag))
                })
            },
        )?,
    )?;
    host.set(
        "entityHasComp",
        Function::new(
            ctx.clone(),
            |id: String, comp: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.entities
                        .get(&id)
                        .is_some_and(|e| e.components.contains_key(&comp))
                })
            },
        )?,
    )?;
    host.set(
        "entityTranslate",
        Function::new(
            ctx.clone(),
            |id: String, dx: f32, dy: f32, dz: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let Some(p) = w.entities.get(&id).map(|e| e.transform.position) else {
                        return false;
                    };
                    w.set_entity_position(&id, [p[0] + dx, p[1] + dy, p[2] + dz])
                        .is_ok()
                })
            },
        )?,
    )?;
    host.set(
        "entityDistanceTo",
        Function::new(
            ctx.clone(),
            |id: String, target_id: String| -> rquickjs::Result<f32> {
                with_host(|_, w| {
                    let Some(a) = w.entities.get(&id) else {
                        return f32::INFINITY;
                    };
                    let Some(b) = w.entities.get(&target_id) else {
                        return f32::INFINITY;
                    };
                    let p = a.world_transform.position;
                    let tp = b.world_transform.position;
                    let dx = p[0] - tp[0];
                    let dy = p[1] - tp[1];
                    let dz = p[2] - tp[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
            },
        )?,
    )?;
    host.set(
        "entityDistanceToPoint",
        Function::new(
            ctx.clone(),
            |id: String, tx: f32, ty: f32, tz: f32| -> rquickjs::Result<f32> {
                with_host(|_, w| {
                    let Some(a) = w.entities.get(&id) else {
                        return f32::INFINITY;
                    };
                    let p = a.world_transform.position;
                    let dx = p[0] - tx;
                    let dy = p[1] - ty;
                    let dz = p[2] - tz;
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
            },
        )?,
    )?;
    host.set(
        "entitySetPos",
        Function::new(
            ctx.clone(),
            |id: String, x: f32, y: f32, z: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_entity_position(&id, [x, y, z]).is_ok())
            },
        )?,
    )?;
    host.set(
        "entitySetRot",
        Function::new(
            ctx.clone(),
            |id: String, x: f32, y: f32, z: f32, rw: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_entity_rotation(&id, [x, y, z, rw]).is_ok())
            },
        )?,
    )?;
    host.set(
        "entitySetScale",
        Function::new(
            ctx.clone(),
            |id: String, x: f32, y: f32, z: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_entity_scale(&id, [x, y, z]).is_ok())
            },
        )?,
    )?;
    host.set(
        "entitySetVisible",
        Function::new(
            ctx.clone(),
            |id: String, vis: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_entity_visible(&id, vis).is_ok())
            },
        )?,
    )?;
    host.set(
        "entitySetMaterial",
        Function::new(
            ctx.clone(),
            |id: String, mat_key: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let key = if mat_key.is_empty() {
                        None
                    } else {
                        Some(mat_key)
                    };
                    w.set_entity_material(&id, key)
                })
            },
        )?,
    )?;
    host.set(
        "entitySetTrailEmitting",
        Function::new(
            ctx.clone(),
            |id: String, emitting: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_trail_emitting(&id, emitting))
            },
        )?,
    )?;
    host.set(
        "entityClearTrail",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.clear_trail(&id))
        })?,
    )?;
    host.set(
        "entityTeleport",
        Function::new(
            ctx.clone(),
            |id: String, pos_json: String, rot_json: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let pos: [f32; 3] = match serde_json::from_str(&pos_json) {
                        Ok(p) => p,
                        Err(_) => return false,
                    };
                    let rot: Option<[f32; 4]> = if rot_json.is_empty() {
                        None
                    } else {
                        serde_json::from_str(&rot_json).ok()
                    };
                    w.teleport(&id, pos, rot).is_ok()
                })
            },
        )?,
    )?;
    host.set(
        "entitySetVelocity",
        Function::new(
            ctx.clone(),
            |id: String, x: f32, y: f32, z: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_linear_velocity(&id, [x, y, z]))
            },
        )?,
    )?;
    host.set(
        "entityApplyImpulse",
        Function::new(
            ctx.clone(),
            |id: String, x: f32, y: f32, z: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.apply_impulse(&id, [x, y, z]))
            },
        )?,
    )?;
    host.set(
        "setColliderEnabled",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_collider_enabled(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "setSensor",
        Function::new(
            ctx.clone(),
            |id: String, is_sensor: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_sensor(&id, is_sensor))
            },
        )?,
    )?;
    host.set(
        "setCollisionGroups",
        Function::new(
            ctx.clone(),
            |id: String, layer: u32, mask: u32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_collision_groups(&id, layer, mask))
            },
        )?,
    )?;
    host.set(
        "setJointEnabled",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_joint_enabled(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "setJointMotor",
        Function::new(
            ctx.clone(),
            |id: String, target_vel: f32, max_force: f64, damping: f64| -> rquickjs::Result<bool> {
                let mf = if max_force.is_finite() && max_force >= 0.0 {
                    Some(max_force as f32)
                } else {
                    None
                };
                let dp = if damping.is_finite() && damping >= 0.0 {
                    Some(damping as f32)
                } else {
                    None
                };
                with_host(|_, w| w.set_joint_motor(&id, target_vel, mf, dp))
            },
        )?,
    )?;
    host.set(
        "setJointMotorPosition",
        Function::new(
            ctx.clone(),
            |id: String,
             target_pos: f32,
             stiffness: f64,
             damping: f64,
             max_force: f64|
             -> rquickjs::Result<bool> {
                let st = if stiffness.is_finite() && stiffness >= 0.0 {
                    Some(stiffness as f32)
                } else {
                    None
                };
                let dp = if damping.is_finite() && damping >= 0.0 {
                    Some(damping as f32)
                } else {
                    None
                };
                let mf = if max_force.is_finite() && max_force >= 0.0 {
                    Some(max_force as f32)
                } else {
                    None
                };
                with_host(|_, w| w.set_joint_motor_position(&id, target_pos, st, dp, mf))
            },
        )?,
    )?;
    host.set(
        "despawn",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.despawn_entity(&id))
        })?,
    )?;

    // World queries & mutations
    host.set(
        "worldSpace",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| w.scene.meta.space.as_str().to_string())
        })?,
    )?;
    host.set(
        "worldCount",
        Function::new(ctx.clone(), || -> rquickjs::Result<u32> {
            with_host(|_, w| w.entities.values().filter(|e| e.alive).count() as u32)
        })?,
    )?;
    host.set(
        "worldQueryIds",
        Function::new(
            ctx.clone(),
            |filter_json: String| -> rquickjs::Result<Vec<String>> {
                with_host(|_, w| {
                    let f = parse_json_arg(&filter_json);
                    let tag = f.get("tag").and_then(|v| v.as_str());
                    let comp = f.get("component").and_then(|v| v.as_str());
                    let radius = f.get("radius").and_then(|v| v.as_f64()).map(|r| r as f32);
                    let sort_dist = f.get("sort").and_then(|v| v.as_str()) == Some("distance");
                    let limit = f.get("limit").and_then(|v| v.as_u64()).map(|n| n as usize);
                    let near: Option<[f32; 3]> = f.get("near").and_then(|v| {
                        if let Some(arr) = v.as_array()
                            && arr.len() == 3
                        {
                            Some([
                                arr[0].as_f64()? as f32,
                                arr[1].as_f64()? as f32,
                                arr[2].as_f64()? as f32,
                            ])
                        } else if let Some(eid) = v.as_str() {
                            w.entities.get(eid).map(|e| e.transform.position)
                        } else {
                            None
                        }
                    });

                    let mut hits: Vec<(String, f32)> = Vec::new();
                    for (id, e) in &w.entities {
                        if !e.alive {
                            continue;
                        }
                        if let Some(t) = tag
                            && !e.tags.iter().any(|x| x == t)
                        {
                            continue;
                        }
                        if let Some(c) = comp
                            && !e.components.contains_key(c)
                        {
                            continue;
                        }
                        let dist_sq = if let Some(origin) = near {
                            let dx = e.transform.position[0] - origin[0];
                            let dy = e.transform.position[1] - origin[1];
                            let dz = e.transform.position[2] - origin[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if let Some(r) = radius
                                && d2 > r * r
                            {
                                continue;
                            }
                            d2
                        } else {
                            0.0
                        };
                        hits.push((id.clone(), dist_sq));
                    }
                    if sort_dist {
                        hits.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    }
                    if let Some(lim) = limit {
                        hits.truncate(lim);
                    }
                    hits.into_iter().map(|(id, _)| id).collect()
                })
            },
        )?,
    )?;
    host.set(
        "worldPositions",
        Function::new(ctx.clone(), host_world_positions)?,
    )?;
    host.set(
        "worldNearestMany",
        Function::new(ctx.clone(), host_world_nearest_many)?,
    )?;
    host.set(
        "worldRaycastMany",
        Function::new(ctx.clone(), host_world_raycast_many)?,
    )?;
    host.set(
        "worldRaycastJson",
        Function::new(
            ctx.clone(),
            |from_json: String,
             dir_json: String,
             max_dist: f32,
             exclude: String,
             mask: i64|
             -> rquickjs::Result<String> {
                with_host(|_, w| {
                    let Ok(from) = serde_json::from_str::<[f32; 3]>(&from_json) else {
                        return "null".to_string();
                    };
                    let Ok(dir) = serde_json::from_str::<[f32; 3]>(&dir_json) else {
                        return "null".to_string();
                    };
                    let ex = if exclude.is_empty() {
                        None
                    } else {
                        Some(exclude.as_str())
                    };
                    let mask_opt = if mask >= 0 { Some(mask as u32) } else { None };
                    match w.raycast_with_mask(from, dir, max_dist, ex, mask_opt) {
                        Some(hit) => {
                            serde_json::to_string(&hit).unwrap_or_else(|_| "null".to_string())
                        }
                        None => "null".to_string(),
                    }
                })
            },
        )?,
    )?;
    host.set(
        "worldOverlaps",
        Function::new(
            ctx.clone(),
            |id: String, mask: i64| -> rquickjs::Result<Vec<String>> {
                let mask_opt = if mask >= 0 { Some(mask as u32) } else { None };
                with_host(|_, w| w.overlaps_with_mask(&id, mask_opt))
            },
        )?,
    )?;
    host.set(
        "worldReachGoal",
        Function::new(
            ctx.clone(),
            |goal_id: String, target: String| -> rquickjs::Result<bool> {
                with_host(|h, w| {
                    let tgt = if target.is_empty() {
                        None
                    } else {
                        Some(target)
                    };
                    w.reach_goal(&goal_id, h.active_entity.clone(), tgt)
                })
            },
        )?,
    )?;
    host.set(
        "worldGoalsReached",
        Function::new(ctx.clone(), || -> rquickjs::Result<Vec<String>> {
            with_host(|_, w| w.goals_reached.iter().cloned().collect())
        })?,
    )?;
    host.set(
        "worldSpawn",
        Function::new(
            ctx.clone(),
            |c: Ctx<'_>, opts_json: String| -> rquickjs::Result<String> {
                let res = with_host(|_, w| {
                    let v = parse_json_arg(&opts_json);
                    let id = v
                        .get("id")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = v
                        .get("name")
                        .and_then(|x| x.as_str())
                        .unwrap_or("Spawned Entity")
                        .to_string();
                    let mut doc = EntityDoc::new(id, name);
                    if let Some(p) = v.get("parent").and_then(|x| x.as_str()) {
                        doc.parent = Some(p.to_string());
                    }
                    if let Some(tags) = v.get("tags").and_then(|x| x.as_array()) {
                        doc.tags = tags
                            .iter()
                            .filter_map(|t| t.as_str().map(ToOwned::to_owned))
                            .collect();
                    }
                    let position = v
                        .get("position")
                        .and_then(|x| serde_json::from_value::<[f32; 3]>(x.clone()).ok())
                        .unwrap_or([0.0, 0.0, 0.0]);
                    let rotation = v
                        .get("rotation")
                        .and_then(|x| serde_json::from_value::<[f32; 4]>(x.clone()).ok())
                        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                    let scale = v
                        .get("scale")
                        .and_then(|x| serde_json::from_value::<[f32; 3]>(x.clone()).ok())
                        .unwrap_or([1.0, 1.0, 1.0]);
                    doc.transform = TransformDoc {
                        position,
                        rotation,
                        scale,
                    };
                    if let Some(comps) = v.get("components").and_then(|x| x.as_object()) {
                        for (k, val) in comps {
                            if let Ok(c) = Component::from_key_value(k, val.clone()) {
                                doc.components.insert(c);
                            }
                        }
                    }
                    w.spawn_entity(doc).map_err(|e| e.to_string())
                })?;
                res.map_err(|msg| Exception::throw_message(&c, &msg))
            },
        )?,
    )?;

    // Input & Events
    host.set(
        "inputContext",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| w.input.context.clone())
        })?,
    )?;
    host.set(
        "inputPushContext",
        Function::new(ctx.clone(), |context: String| -> rquickjs::Result<()> {
            with_host(|_, w| w.push_input_context(&context))
        })?,
    )?;
    host.set(
        "inputPopContext",
        Function::new(ctx.clone(), || -> rquickjs::Result<Option<String>> {
            with_host(|_, w| w.pop_input_context())
        })?,
    )?;
    host.set(
        "inputAxis",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| {
                let a = if w.is_action_allowed_in_context(&name) {
                    w.input.axis(&name)
                } else {
                    [0.0, 0.0]
                };
                vec![a[0], a[1]]
            })
        })?,
    )?;
    host.set(
        "inputPressed",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.is_action_allowed_in_context(&name) && w.input.pressed(&name))
        })?,
    )?;
    host.set(
        "inputHeld",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.is_action_allowed_in_context(&name) && w.input.held(&name))
        })?,
    )?;
    host.set(
        "inputReleased",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<bool> {
            with_host(|_, w| {
                w.is_action_allowed_in_context(&name) && w.input.buttons_released.contains(&name)
            })
        })?,
    )?;
    host.set(
        "inputAxisFor",
        Function::new(
            ctx.clone(),
            |player_index: u32, name: String| -> rquickjs::Result<Vec<f32>> {
                with_host(|_, w| {
                    let a = if w.is_action_allowed_in_context(&name) {
                        w.player_input(player_index.min(3) as u8).axis(&name)
                    } else {
                        [0.0, 0.0]
                    };
                    vec![a[0], a[1]]
                })
            },
        )?,
    )?;
    host.set(
        "inputPressedFor",
        Function::new(
            ctx.clone(),
            |player_index: u32, name: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.is_action_allowed_in_context(&name)
                        && w.player_input(player_index.min(3) as u8).pressed(&name)
                })
            },
        )?,
    )?;
    host.set(
        "inputHeldFor",
        Function::new(
            ctx.clone(),
            |player_index: u32, name: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.is_action_allowed_in_context(&name)
                        && w.player_input(player_index.min(3) as u8).held(&name)
                })
            },
        )?,
    )?;
    host.set(
        "inputReleasedFor",
        Function::new(
            ctx.clone(),
            |player_index: u32, name: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.is_action_allowed_in_context(&name)
                        && w.player_input(player_index.min(3) as u8)
                            .buttons_released
                            .contains(&name)
                })
            },
        )?,
    )?;
    host.set(
        "eventEmit",
        Function::new(
            ctx.clone(),
            |name: String, data_json: String| -> rquickjs::Result<()> {
                with_host(|h, w| {
                    let data = if data_json.is_empty() {
                        json!({})
                    } else {
                        parse_json_arg(&data_json)
                    };
                    w.emit_event(name, h.active_entity.clone(), None, data);
                })
            },
        )?,
    )?;
    host.set(
        "eventEmitTo",
        Function::new(
            ctx.clone(),
            |target: String, name: String, data_json: String| -> rquickjs::Result<()> {
                with_host(|h, w| {
                    let data = if data_json.is_empty() {
                        json!({})
                    } else {
                        parse_json_arg(&data_json)
                    };
                    w.emit_targeted_event(name, h.active_entity.clone(), target, data);
                })
            },
        )?,
    )?;
    host.set(
        "achievementUnlock",
        Function::new(
            ctx.clone(),
            |id: String, data_json: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let data = if data_json.is_empty() {
                        json!({})
                    } else {
                        parse_json_arg(&data_json)
                    };
                    w.unlock_achievement(&id, data)
                })
            },
        )?,
    )?;

    // Non-digested graphics presentation settings & UI overlay commands
    host.set(
        "graphicsGetSettingsJson",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| {
                serde_json::to_string(w.graphics_settings()).unwrap_or_else(|_| "{}".to_string())
            })
        })?,
    )?;
    host.set(
        "graphicsGetCapabilitiesJson",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| match w.graphics_capabilities() {
                Some(caps) => serde_json::to_string(caps).unwrap_or_else(|_| "null".to_string()),
                None => "null".to_string(),
            })
        })?,
    )?;
    host.set(
        "graphicsSetPreset",
        Function::new(ctx.clone(), |preset: String| -> rquickjs::Result<bool> {
            with_host(|_, w| {
                let parsed = match preset.as_str() {
                    "low" => GraphicsQualityPreset::Low,
                    "medium" => GraphicsQualityPreset::Medium,
                    "high" => GraphicsQualityPreset::High,
                    "ultra" => GraphicsQualityPreset::Ultra,
                    _ => return false,
                };
                w.enqueue_graphics_command(GraphicsCommand::SetPreset(parsed));
                true
            })
        })?,
    )?;
    host.set(
        "graphicsApplyJson",
        Function::new(
            ctx.clone(),
            |patch_json: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let Ok(JsonValue::Object(patch_map)) =
                        serde_json::from_str::<JsonValue>(&patch_json)
                    else {
                        return false;
                    };
                    if let Some(scale_val) = patch_map.get("renderScale") {
                        let Some(scale) = scale_val.as_f64() else {
                            return false;
                        };
                        if !scale.is_finite() || !(0.5..=1.0).contains(&scale) {
                            return false;
                        }
                    }
                    let Ok(JsonValue::Object(mut base_map)) =
                        serde_json::to_value(w.graphics_settings())
                    else {
                        return false;
                    };
                    let has_quality_preset = patch_map.contains_key("qualityPreset");
                    for (k, v) in patch_map {
                        base_map.insert(k, v);
                    }
                    let Ok(mut merged) =
                        serde_json::from_value::<GraphicsSettings>(JsonValue::Object(base_map))
                    else {
                        return false;
                    };
                    if !merged.render_scale.is_finite()
                        || !(0.5..=1.0).contains(&merged.render_scale)
                    {
                        return false;
                    }
                    if merged.render_width.is_some() != merged.render_height.is_some() {
                        return false;
                    }
                    if let Some(rw) = merged.render_width
                        && !(64..=7680).contains(&rw)
                    {
                        return false;
                    }
                    if let Some(rh) = merged.render_height
                        && !(64..=4320).contains(&rh)
                    {
                        return false;
                    }
                    if !has_quality_preset {
                        merged.quality_preset = GraphicsQualityPreset::Custom;
                    }
                    w.enqueue_graphics_command(GraphicsCommand::Apply(merged));
                    true
                })
            },
        )?,
    )?;
    host.set(
        "graphicsGetDisplaySettingsJson",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| {
                let gs = w.graphics_settings();
                let (rw, rh) = match (gs.render_width, gs.render_height) {
                    (Some(rw), Some(rh)) => (Some(rw), Some(rh)),
                    _ => match (w.manifest_render_width, w.manifest_render_height) {
                        (Some(rw), Some(rh)) => (Some(rw), Some(rh)),
                        _ => (None, None),
                    },
                };
                json!({
                    "windowMode": w.window_mode,
                    "width": w.window_width,
                    "height": w.window_height,
                    "renderWidth": rw,
                    "renderHeight": rh,
                })
                .to_string()
            })
        })?,
    )?;
    host.set(
        "graphicsSetWindowMode",
        Function::new(ctx.clone(), |mode: String| -> rquickjs::Result<bool> {
            with_host(|_, w| {
                let parsed = match mode.as_str() {
                    "windowed" => WindowMode::Windowed,
                    "windowed_fullscreen" | "borderless_fullscreen" => {
                        WindowMode::WindowedFullscreen
                    }
                    "fullscreen" => WindowMode::Fullscreen,
                    _ => return false,
                };
                w.enqueue_graphics_command(GraphicsCommand::SetWindowMode(parsed));
                true
            })
        })?,
    )?;
    host.set(
        "graphicsSetResolution",
        Function::new(
            ctx.clone(),
            |width: i64, height: i64| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    if !(64..=7680).contains(&width) || !(64..=4320).contains(&height) {
                        return false;
                    }
                    w.enqueue_graphics_command(GraphicsCommand::SetWindowResolution {
                        width: width as u32,
                        height: height as u32,
                    });
                    true
                })
            },
        )?,
    )?;
    host.set(
        "graphicsSetRenderResolution",
        Function::new(
            ctx.clone(),
            |auto: bool, width: i64, height: i64| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    if auto {
                        w.enqueue_graphics_command(GraphicsCommand::SetRenderResolution {
                            width: None,
                            height: None,
                        });
                        return true;
                    }
                    if !(64..=7680).contains(&width) || !(64..=4320).contains(&height) {
                        return false;
                    }
                    w.enqueue_graphics_command(GraphicsCommand::SetRenderResolution {
                        width: Some(width as u32),
                        height: Some(height as u32),
                    });
                    true
                })
            },
        )?,
    )?;
    host.set(
        "graphicsSave",
        Function::new(ctx.clone(), || -> rquickjs::Result<()> {
            with_host(|_, w| w.enqueue_graphics_command(GraphicsCommand::Save))
        })?,
    )?;
    host.set(
        "graphicsReset",
        Function::new(ctx.clone(), || -> rquickjs::Result<()> {
            with_host(|_, w| w.enqueue_graphics_command(GraphicsCommand::Reset))
        })?,
    )?;
    host.set(
        "graphicsOpenOverlay",
        Function::new(ctx.clone(), || -> rquickjs::Result<()> {
            with_host(|_, w| w.enqueue_graphics_command(GraphicsCommand::OpenOverlay))
        })?,
    )?;
    host.set(
        "entityPlayAnim",
        Function::new(
            ctx.clone(),
            |id: String, clip: String, opts_json: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let (mut looped, mut speed, mut blend_s, mut restart) =
                        (None, None, None, false);
                    if !opts_json.is_empty()
                        && let Ok(val) = serde_json::from_str::<JsonValue>(&opts_json)
                        && let Some(obj) = val.as_object()
                    {
                        looped = obj.get("loop").and_then(JsonValue::as_bool);
                        speed = obj
                            .get("speed")
                            .and_then(JsonValue::as_f64)
                            .map(|v| v as f32);
                        blend_s = obj
                            .get("blendS")
                            .and_then(JsonValue::as_f64)
                            .map(|v| v as f32);
                        restart = obj
                            .get("restart")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(false);
                    }
                    w.play_anim(&id, &clip, looped, speed, blend_s, restart)
                })
            },
        )?,
    )?;
    host.set(
        "entityStopAnim",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.stop_anim(&id))
        })?,
    )?;
    host.set(
        "entitySetAutoLocomotion",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_auto_locomotion(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "animState",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<String> {
            with_host(|_, w| w.anim_state_name(&id).unwrap_or_default())
        })?,
    )?;
    host.set(
        "animSetParamFloat",
        Function::new(
            ctx.clone(),
            |id: String, name: String, value: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_anim_param_float(&id, &name, value))
            },
        )?,
    )?;
    host.set(
        "animSetParamBool",
        Function::new(
            ctx.clone(),
            |id: String, name: String, value: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_anim_param_bool(&id, &name, value))
            },
        )?,
    )?;
    host.set(
        "animGetParamJson",
        Function::new(
            ctx.clone(),
            |id: String, name: String| -> rquickjs::Result<String> {
                with_host(|_, w| match w.get_anim_param(&id, &name) {
                    Some(zulvox_sim::AnimParamValue::Float(v)) => {
                        serde_json::to_string(&v).unwrap_or_else(|_| "null".to_string())
                    }
                    Some(zulvox_sim::AnimParamValue::Bool(b)) => {
                        if b { "true" } else { "false" }.to_string()
                    }
                    None => "null".to_string(),
                })
            },
        )?,
    )?;
    host.set(
        "animSetIkTarget",
        Function::new(
            ctx.clone(),
            |id: String,
             chain: String,
             tx: f32,
             ty: f32,
             tz: f32,
             weight: f64|
             -> rquickjs::Result<bool> {
                let w_opt = if weight.is_finite() && weight >= 0.0 {
                    Some(weight as f32)
                } else {
                    None
                };
                with_host(|_, w| w.set_ik_target(&id, &chain, [tx, ty, tz], w_opt))
            },
        )?,
    )?;
    host.set(
        "animClearIkTarget",
        Function::new(
            ctx.clone(),
            |id: String, chain: String| -> rquickjs::Result<bool> {
                with_host(|_, w| w.clear_ik_target(&id, &chain))
            },
        )?,
    )?;
    host.set(
        "animSetIkWeight",
        Function::new(
            ctx.clone(),
            |id: String, chain: String, weight: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_ik_weight(&id, &chain, weight))
            },
        )?,
    )?;
    host.set(
        "sequencePlay",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.sequence_play(&id))
        })?,
    )?;
    host.set(
        "sequencePause",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.sequence_pause(&id))
        })?,
    )?;
    host.set(
        "sequenceStop",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.sequence_stop(&id))
        })?,
    )?;
    host.set(
        "sequenceSeek",
        Function::new(
            ctx.clone(),
            |id: String, time_s: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.sequence_seek(&id, time_s))
            },
        )?,
    )?;
    host.set(
        "sequenceTime",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Option<f32>> {
            with_host(|_, w| w.sequence_time(&id))
        })?,
    )?;
    host.set(
        "sequenceIsPlaying",
        Function::new(
            ctx.clone(),
            |id: String| -> rquickjs::Result<Option<bool>> {
                with_host(|_, w| w.sequence_is_playing(&id))
            },
        )?,
    )?;
    host.set(
        "setNavObstacleEnabled",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_nav_obstacle_enabled(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "setNavLinkEnabled",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_nav_link_enabled(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "sampleSplineJson",
        Function::new(
            ctx.clone(),
            |id: String, t: f32| -> rquickjs::Result<Option<String>> {
                with_host(|_, w| {
                    w.sample_spline_world(&id, t)
                        .and_then(|s| serde_json::to_string(&s).ok())
                })
            },
        )?,
    )?;
    host.set(
        "aiGetBlackboardJson",
        Function::new(
            ctx.clone(),
            |id: String, key: String| -> rquickjs::Result<String> {
                with_host(|_, w| {
                    w.ai_get_blackboard(&id, &key)
                        .and_then(|v| serde_json::to_string(&v).ok())
                        .unwrap_or_else(|| "null".to_string())
                })
            },
        )?,
    )?;
    host.set(
        "aiSetBlackboardJson",
        Function::new(
            ctx.clone(),
            |id: String, key: String, val_json: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let Ok(val) =
                        serde_json::from_str::<zulvox_contract::BlackboardValue>(&val_json)
                    else {
                        return false;
                    };
                    w.ai_set_blackboard(&id, &key, val)
                })
            },
        )?,
    )?;
    host.set(
        "aiRunningNode",
        Function::new(
            ctx.clone(),
            |id: String| -> rquickjs::Result<Option<String>> {
                with_host(|_, w| w.ai_running_node(&id))
            },
        )?,
    )?;
    host.set(
        "aiResetTree",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.ai_reset_tree(&id))
        })?,
    )?;
    host.set(
        "aiSetEnabled",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.ai_set_enabled(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "dialogueStart",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.dialogue_start(&id))
        })?,
    )?;
    host.set(
        "dialogueAdvance",
        Function::new(ctx.clone(), || -> rquickjs::Result<bool> {
            with_host(|_, w| w.dialogue_advance())
        })?,
    )?;
    host.set(
        "dialogueChoose",
        Function::new(ctx.clone(), |idx: i32| -> rquickjs::Result<bool> {
            with_host(|_, w| idx >= 0 && w.dialogue_choose(idx as usize))
        })?,
    )?;
    host.set(
        "dialogueStop",
        Function::new(ctx.clone(), || -> rquickjs::Result<()> {
            with_host(|_, w| w.dialogue_stop())
        })?,
    )?;
    host.set(
        "dialogueIsActive",
        Function::new(ctx.clone(), || -> rquickjs::Result<bool> {
            with_host(|_, w| w.dialogue_state.active_dialogue.is_some())
        })?,
    )?;
    host.set(
        "dialogueCurrentNode",
        Function::new(ctx.clone(), || -> rquickjs::Result<Option<String>> {
            with_host(|_, w| w.dialogue_state.active_node.clone())
        })?,
    )?;
    host.set(
        "dialogueGetFlag",
        Function::new(ctx.clone(), |key: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.dialogue_flag(&key))
        })?,
    )?;
    host.set(
        "dialogueSetFlag",
        Function::new(
            ctx.clone(),
            |key: String, val: bool| -> rquickjs::Result<()> {
                with_host(|_, w| w.dialogue_set_flag(&key, val))
            },
        )?,
    )?;
    host.set(
        "dialogueGetCounter",
        Function::new(ctx.clone(), |key: String| -> rquickjs::Result<i32> {
            with_host(|_, w| w.dialogue_counter(&key))
        })?,
    )?;
    host.set(
        "dialogueSetCounter",
        Function::new(
            ctx.clone(),
            |key: String, val: i32| -> rquickjs::Result<()> {
                with_host(|_, w| w.dialogue_set_counter(&key, val))
            },
        )?,
    )?;
    host.set(
        "dialogueAddCounter",
        Function::new(
            ctx.clone(),
            |key: String, delta: i32| -> rquickjs::Result<i32> {
                with_host(|_, w| w.dialogue_add_counter(&key, delta))
            },
        )?,
    )?;
    host.set(
        "cameraSetPriority",
        Function::new(
            ctx.clone(),
            |id: String, prio: i32| -> rquickjs::Result<bool> {
                with_host(|_, w| w.camera_set_priority(&id, prio))
            },
        )?,
    )?;
    host.set(
        "cameraActivate",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.camera_activate(&id))
        })?,
    )?;
    host.set(
        "cameraSetEnabled",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.camera_set_enabled(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "cameraShake",
        Function::new(
            ctx.clone(),
            |trauma: f64, dur_s: f64| -> rquickjs::Result<bool> {
                with_host(|_, w| w.camera_shake(trauma as f32, dur_s as f32))
            },
        )?,
    )?;
    host.set(
        "cameraActiveId",
        Function::new(ctx.clone(), || -> rquickjs::Result<Option<String>> {
            with_host(|_, w| w.active_virtual_camera_id().map(ToOwned::to_owned))
        })?,
    )?;
    host.set(
        "worldActiveScene",
        Function::new(ctx.clone(), || -> rquickjs::Result<Option<String>> {
            with_host(|_, w| w.active_scene_path.clone())
        })?,
    )?;
    host.set(
        "worldLoadScene",
        Function::new(
            ctx.clone(),
            |scene_path: String, fade_s: f64| -> rquickjs::Result<bool> {
                with_host(|_, w| w.queue_scene_transition(&scene_path, fade_s as f32))
            },
        )?,
    )?;
    host.set(
        "worldLoadSubScene",
        Function::new(
            ctx.clone(),
            |scene_path: String, prefix: String| -> rquickjs::Result<i32> {
                with_host(|_, w| match w.load_sub_scene(&scene_path, &prefix) {
                    Ok(n) => n as i32,
                    Err(_) => -1,
                })
            },
        )?,
    )?;
    host.set(
        "worldUnloadSubScene",
        Function::new(ctx.clone(), |prefix: String| -> rquickjs::Result<i32> {
            with_host(|_, w| w.unload_sub_scene(&prefix) as i32)
        })?,
    )?;
    host.set(
        "worldLoadedSubScenesJson",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| {
                serde_json::to_string(&w.loaded_sub_scenes).unwrap_or_else(|_| "{}".to_string())
            })
        })?,
    )?;
    host.set(
        "spriteAnimPlay",
        Function::new(
            ctx.clone(),
            |id: String, clip: String, restart: bool, loop_mode: i32| -> rquickjs::Result<bool> {
                let looped = match loop_mode {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                };
                with_host(|_, w| w.sprite_anim_play(&id, &clip, restart, looped))
            },
        )?,
    )?;
    host.set(
        "spriteAnimStop",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.sprite_anim_stop(&id))
        })?,
    )?;
    host.set(
        "spriteAnimSetSpeed",
        Function::new(
            ctx.clone(),
            |id: String, speed: f64| -> rquickjs::Result<bool> {
                with_host(|_, w| w.sprite_anim_set_speed(&id, speed as f32))
            },
        )?,
    )?;
    host.set(
        "spriteAnimCurrentClip",
        Function::new(
            ctx.clone(),
            |id: String| -> rquickjs::Result<Option<String>> {
                with_host(|_, w| w.sprite_anim_current_clip(&id).map(ToOwned::to_owned))
            },
        )?,
    )?;
    host.set(
        "spriteAnimCurrentFrame",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<i32> {
            with_host(|_, w| {
                w.sprite_anim_current_frame(&id)
                    .map(|f| f as i32)
                    .unwrap_or(-1)
            })
        })?,
    )?;
    host.set(
        "entitySetSpriteAsset",
        Function::new(
            ctx.clone(),
            |id: String, tex: String, has_sheet: bool, sheet: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let tex_opt = if tex.trim().is_empty() {
                        None
                    } else {
                        Some(tex)
                    };
                    let sheet_opt = if has_sheet { Some(sheet) } else { None };
                    w.set_sprite_asset(&id, tex_opt, sheet_opt)
                })
            },
        )?,
    )?;
    host.set(
        "entitySetSpriteFlip",
        Function::new(
            ctx.clone(),
            |id: String, flip_x: bool, has_flip_y: bool, flip_y: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_sprite_flip(&id, flip_x, has_flip_y.then_some(flip_y)))
            },
        )?,
    )?;
    host.set(
        "entitySetSpriteColor",
        Function::new(
            ctx.clone(),
            |id: String, hex: String, has_opacity: bool, opacity: f64| -> rquickjs::Result<bool> {
                let op_opt = if has_opacity {
                    Some(opacity as f32)
                } else {
                    None
                };
                with_host(|_, w| w.set_sprite_color(&id, &hex, op_opt))
            },
        )?,
    )?;
    host.set(
        "entitySetSpritePalette",
        Function::new(
            ctx.clone(),
            |id: String, is_null: bool, key: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let lut_opt = if is_null || key.trim().is_empty() {
                        None
                    } else {
                        Some(key)
                    };
                    w.set_sprite_palette(&id, lut_opt)
                })
            },
        )?,
    )?;
    host.set(
        "entitySetSpriteVisible",
        Function::new(
            ctx.clone(),
            |id: String, visible: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.set_sprite_visible(&id, visible))
            },
        )?,
    )?;
    host.set(
        "entityGetSpriteVisible",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.effective_sprite_visible(&id).unwrap_or(false))
        })?,
    )?;
    host.set(
        "combatGetStatsJson",
        Function::new(
            ctx.clone(),
            |id: String| -> rquickjs::Result<Option<String>> {
                with_host(|_, w| w.combat_get_stats_json(&id))
            },
        )?,
    )?;
    host.set(
        "combatGetStat",
        Function::new(
            ctx.clone(),
            |id: String, key: String| -> rquickjs::Result<f64> {
                with_host(|_, w| {
                    w.combat_get_stat(&id, &key)
                        .map(f64::from)
                        .unwrap_or(f64::NAN)
                })
            },
        )?,
    )?;
    host.set(
        "combatApplyDamage",
        Function::new(
            ctx.clone(),
            |id: String, amount: f64, opts_json: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let (kb, hit_id, eff) = if opts_json.is_empty() {
                        (None, None, None)
                    } else if let Ok(v) = serde_json::from_str::<serde_json::Value>(&opts_json) {
                        let kb = v.get("knockback").and_then(|a| {
                            let arr = a.as_array()?;
                            if arr.len() == 3 {
                                Some([
                                    arr[0].as_f64()? as f32,
                                    arr[1].as_f64()? as f32,
                                    arr[2].as_f64()? as f32,
                                ])
                            } else {
                                None
                            }
                        });
                        let hid = v
                            .get("hitId")
                            .and_then(|s| s.as_str())
                            .map(ToOwned::to_owned);
                        let eff = v
                            .get("statusEffect")
                            .and_then(|e| serde_json::from_value(e.clone()).ok());
                        (kb, hid, eff)
                    } else {
                        (None, None, None)
                    };
                    w.combat_apply_damage(&id, amount as f32, kb, hit_id.as_deref(), eff.as_ref())
                })
            },
        )?,
    )?;
    host.set(
        "combatHeal",
        Function::new(
            ctx.clone(),
            |id: String, amount: f64| -> rquickjs::Result<bool> {
                with_host(|_, w| w.combat_heal(&id, amount as f32))
            },
        )?,
    )?;
    host.set(
        "combatApplyEffectJson",
        Function::new(
            ctx.clone(),
            |id: String, eff_json: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let Ok(eff) =
                        serde_json::from_str::<zulvox_contract::StatusEffectSpec>(&eff_json)
                    else {
                        return false;
                    };
                    w.combat_apply_effect(&id, &eff)
                })
            },
        )?,
    )?;
    host.set(
        "combatSetHitboxActive",
        Function::new(
            ctx.clone(),
            |id: String, active: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.combat_set_hitbox_active(&id, active))
            },
        )?,
    )?;
    host.set(
        "destructibleDamage",
        Function::new(
            ctx.clone(),
            |id: String, amount: f64| -> rquickjs::Result<bool> {
                with_host(|_, w| w.destructible_damage(&id, amount as f32))
            },
        )?,
    )?;
    host.set(
        "forceVolumeSetEnabled",
        Function::new(
            ctx.clone(),
            |id: String, enabled: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.force_volume_set_enabled(&id, enabled))
            },
        )?,
    )?;
    host.set(
        "inventoryAdd",
        Function::new(
            ctx.clone(),
            |id: String, item_id: String, count: i32| -> rquickjs::Result<i32> {
                with_host(|_, w| w.inventory_add(&id, &item_id, count.max(0) as u32) as i32)
            },
        )?,
    )?;
    host.set(
        "inventoryRemove",
        Function::new(
            ctx.clone(),
            |id: String, item_id: String, count: i32| -> rquickjs::Result<i32> {
                with_host(|_, w| w.inventory_remove(&id, &item_id, count.max(0) as u32) as i32)
            },
        )?,
    )?;
    host.set(
        "inventoryCount",
        Function::new(
            ctx.clone(),
            |id: String, item_id: String| -> rquickjs::Result<i32> {
                with_host(|_, w| w.inventory_count(&id, &item_id) as i32)
            },
        )?,
    )?;
    host.set(
        "inventoryEquip",
        Function::new(
            ctx.clone(),
            |id: String, slot: String, item_id: String| -> rquickjs::Result<bool> {
                with_host(|_, w| w.inventory_equip(&id, &slot, &item_id))
            },
        )?,
    )?;
    host.set(
        "inventoryUnequip",
        Function::new(
            ctx.clone(),
            |id: String, slot: String| -> rquickjs::Result<bool> {
                with_host(|_, w| w.inventory_unequip(&id, &slot))
            },
        )?,
    )?;
    host.set(
        "inventoryRollLootJson",
        Function::new(
            ctx.clone(),
            |id: String, table_id: String, seed_offset: i32| -> rquickjs::Result<String> {
                with_host(|_, w| {
                    let rolled = w.inventory_roll_loot(&id, &table_id, seed_offset.max(0) as u64);
                    serde_json::to_string(&rolled).unwrap_or_else(|_| "[]".to_string())
                })
            },
        )?,
    )?;
    host.set(
        "inventoryListJson",
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<String> {
            with_host(|_, w| w.inventory_list_json(&id))
        })?,
    )?;
    host.set(
        "vehicleSetControls",
        Function::new(
            ctx.clone(),
            |id: String, throttle: f64, steer: f64, brake: f64| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.vehicle_set_controls(&id, throttle as f32, steer as f32, brake as f32)
                })
            },
        )?,
    )?;
    host.set(
        "vehicleStateJson",
        Function::new(
            ctx.clone(),
            |id: String| -> rquickjs::Result<Option<String>> {
                with_host(|_, w| w.vehicle_state_json(&id))
            },
        )?,
    )?;
    host.set(
        "inputIsTriggered",
        Function::new(
            ctx.clone(),
            |pidx: i32, action: String| -> rquickjs::Result<bool> {
                let p = pidx.clamp(0, 3) as u8;
                with_host(|_, w| w.input_is_triggered(p, &action))
            },
        )?,
    )?;
    host.set(
        "inputJustTriggered",
        Function::new(
            ctx.clone(),
            |pidx: i32, action: String| -> rquickjs::Result<bool> {
                let p = pidx.clamp(0, 3) as u8;
                with_host(|_, w| w.input_just_triggered(p, &action))
            },
        )?,
    )?;
    host.set(
        "inputRumble",
        Function::new(
            ctx.clone(),
            |pidx: i32, low: f64, high: f64, dur_ms: i32| -> rquickjs::Result<bool> {
                let p = pidx.clamp(0, 3) as u8;
                with_host(|_, w| {
                    w.queue_rumble(p, low as f32, high as f32, dur_ms.max(0) as u32);
                    true
                })
            },
        )?,
    )?;
    host.set(
        "inputRebindJson",
        Function::new(
            ctx.clone(),
            |action: String, keys_json: String| -> rquickjs::Result<bool> {
                let Ok(keys) = serde_json::from_str::<Vec<String>>(&keys_json) else {
                    return Ok(false);
                };
                with_host(|_, w| w.set_input_binding(&action, keys))
            },
        )?,
    )?;
    host.set(
        "inputGetBindingsJson",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| {
                serde_json::to_string(&w.get_input_bindings()).unwrap_or_else(|_| "{}".to_string())
            })
        })?,
    )?;
    host.set(
        "inputResetBindings",
        Function::new(ctx.clone(), || -> rquickjs::Result<bool> {
            with_host(|_, w| {
                w.reset_input_bindings();
                true
            })
        })?,
    )?;
    host.set(
        "animTriggerHitReaction",
        Function::new(
            ctx.clone(),
            |id: String, ix: f64, iy: f64, iz: f64, dur_s: f64| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.trigger_hit_reaction(&id, [ix as f32, iy as f32, iz as f32], dur_s as f32)
                })
            },
        )?,
    )?;
    host.set(
        "audioSetMusicState",
        Function::new(ctx.clone(), |state: String| -> rquickjs::Result<bool> {
            with_host(|_, w| {
                w.enqueue_audio_dsp_command(AudioDspCommand::SetMusicState { state });
                true
            })
        })?,
    )?;
    host.set(
        "audioSetBusFilter",
        Function::new(
            ctx.clone(),
            |bus_name: String, low_pass_hz: f32, high_pass_hz: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let Some(bus) = parse_audio_bus(&bus_name) else {
                        return false;
                    };
                    w.enqueue_audio_dsp_command(AudioDspCommand::SetBusFilter {
                        bus,
                        low_pass_hz: (low_pass_hz >= 20.0 && low_pass_hz.is_finite())
                            .then_some(low_pass_hz),
                        high_pass_hz: (high_pass_hz >= 20.0 && high_pass_hz.is_finite())
                            .then_some(high_pass_hz),
                    });
                    true
                })
            },
        )?,
    )?;
    host.set(
        "audioSetBusReverb",
        Function::new(
            ctx.clone(),
            |bus_name: String, preset_name: String, wet: f32| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let (Some(bus), Some(preset)) = (
                        parse_audio_bus(&bus_name),
                        parse_reverb_preset(&preset_name),
                    ) else {
                        return false;
                    };
                    w.enqueue_audio_dsp_command(AudioDspCommand::SetBusReverb {
                        bus,
                        preset,
                        wet: if wet.is_finite() {
                            wet.clamp(0.0, 1.0)
                        } else {
                            0.25
                        },
                    });
                    true
                })
            },
        )?,
    )?;
    host.set(
        "audioSetBusDucking",
        Function::new(
            ctx.clone(),
            |src_name: String,
             dst_name: String,
             duck_gain: f32,
             attack_ms: f32,
             release_ms: f32,
             threshold: f32|
             -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let (Some(source_bus), Some(target_bus)) =
                        (parse_audio_bus(&src_name), parse_audio_bus(&dst_name))
                    else {
                        return false;
                    };
                    w.enqueue_audio_dsp_command(AudioDspCommand::SetBusDucking {
                        source_bus,
                        target_bus,
                        duck_gain: if duck_gain.is_finite() {
                            duck_gain.clamp(0.0, 1.0)
                        } else {
                            0.35
                        },
                        attack_ms: if attack_ms.is_finite() {
                            attack_ms.max(0.5)
                        } else {
                            15.0
                        },
                        release_ms: if release_ms.is_finite() {
                            release_ms.max(5.0)
                        } else {
                            250.0
                        },
                        threshold: if threshold.is_finite() {
                            threshold.clamp(0.001, 1.0)
                        } else {
                            0.05
                        },
                    });
                    true
                })
            },
        )?,
    )?;
    host.set(
        "audioPlayMusic",
        Function::new(
            ctx.clone(),
            |asset: String,
             bus_name: String,
             volume: f32,
             looped: bool,
             loop_start_s: f64,
             loop_end_s: f64,
             persistent: bool|
             -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let trimmed = asset.trim();
                    if trimmed.is_empty() {
                        return false;
                    }
                    let Some(bus) = parse_audio_bus(&bus_name) else {
                        return false;
                    };
                    w.enqueue_audio_dsp_command(AudioDspCommand::PlayMusic {
                        asset: trimmed.to_string(),
                        bus,
                        volume: if volume.is_finite() {
                            volume.max(0.0)
                        } else {
                            1.0
                        },
                        looped,
                        loop_start_s: (loop_start_s.is_finite() && loop_start_s >= 0.0)
                            .then_some(loop_start_s as f32),
                        loop_end_s: (loop_end_s.is_finite() && loop_end_s >= 0.0)
                            .then_some(loop_end_s as f32),
                        persistent,
                    });
                    true
                })
            },
        )?,
    )?;
    host.set(
        "audioStopBus",
        Function::new(ctx.clone(), |bus_name: String| -> rquickjs::Result<bool> {
            with_host(|_, w| {
                let Some(bus) = parse_audio_bus(&bus_name) else {
                    return false;
                };
                w.enqueue_audio_dsp_command(AudioDspCommand::StopBus { bus });
                true
            })
        })?,
    )?;
    host.set(
        "audioRestartStem",
        Function::new(ctx.clone(), |stem: String| -> rquickjs::Result<bool> {
            with_host(|_, w| {
                let trimmed = stem.trim();
                if trimmed.is_empty() {
                    return false;
                }
                w.enqueue_audio_dsp_command(AudioDspCommand::RestartStem {
                    stem: trimmed.to_string(),
                });
                true
            })
        })?,
    )?;
    host.set(
        "uiExists",
        Function::new(ctx.clone(), |node_id: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.ui_exists(&node_id))
        })?,
    )?;
    host.set(
        "uiSetVisible",
        Function::new(
            ctx.clone(),
            |node_id: String, visible: bool| -> rquickjs::Result<bool> {
                with_host(|_, w| w.ui_set_visible(&node_id, visible))
            },
        )?,
    )?;
    host.set(
        "uiSetText",
        Function::new(
            ctx.clone(),
            |node_id: String, text: String| -> rquickjs::Result<bool> {
                with_host(|_, w| w.ui_set_text(&node_id, text))
            },
        )?,
    )?;
    host.set(
        "uiSetImage",
        Function::new(
            ctx.clone(),
            |node_id: String, is_null: bool, image_asset: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    let img = if is_null { None } else { Some(image_asset) };
                    w.ui_set_image(&node_id, img)
                })
            },
        )?,
    )?;
    host.set(
        "uiSetValue",
        Function::new(
            ctx.clone(),
            |node_id: String, value: f64| -> rquickjs::Result<bool> {
                if !value.is_finite() {
                    return Ok(false);
                }
                with_host(|_, w| w.ui_set_value(&node_id, value as f32))
            },
        )?,
    )?;
    host.set(
        "uiSetStyleJson",
        Function::new(
            ctx.clone(),
            |node_id: String, patch_json: String| -> rquickjs::Result<bool> {
                let Ok(patch) = serde_json::from_str::<zulvox_contract::UiStyle>(&patch_json)
                else {
                    return Ok(false);
                };
                with_host(|_, w| w.ui_set_style(&node_id, patch))
            },
        )?,
    )?;
    host.set(
        "uiFocus",
        Function::new(
            ctx.clone(),
            |is_null: bool, node_id: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    if is_null {
                        w.ui_focus(None)
                    } else {
                        w.ui_focus(Some(&node_id))
                    }
                })
            },
        )?,
    )?;
    host.set(
        "saveListJson",
        Function::new(ctx.clone(), || -> rquickjs::Result<String> {
            with_host(|_, w| {
                serde_json::to_string(&w.save_list()).unwrap_or_else(|_| "[]".to_string())
            })
        })?,
    )?;
    host.set(
        "saveReadJson",
        Function::new(ctx.clone(), |slot: String| -> rquickjs::Result<String> {
            with_host(|_, w| match w.save_read(&slot) {
                Ok(Some((doc, valid))) => {
                    serde_json::to_string(&json!({ "document": doc, "checksumValid": valid }))
                        .unwrap_or_else(|_| "null".to_string())
                }
                _ => "null".to_string(),
            })
        })?,
    )?;
    host.set(
        "saveWriteJson",
        Function::new(
            ctx.clone(),
            |slot: String, data_json: String| -> rquickjs::Result<String> {
                with_host(|_, w| {
                    let data: std::collections::BTreeMap<String, JsonValue> =
                        if data_json.is_empty() {
                            std::collections::BTreeMap::new()
                        } else {
                            match serde_json::from_str(&data_json) {
                                Ok(m) => m,
                                Err(_) => return "null".to_string(),
                            }
                        };
                    match w.save_write(&slot, data) {
                        Ok(doc) => {
                            serde_json::to_string(&doc).unwrap_or_else(|_| "null".to_string())
                        }
                        Err(_) => "null".to_string(),
                    }
                })
            },
        )?,
    )?;
    host.set(
        "saveDelete",
        Function::new(ctx.clone(), |slot: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.save_delete(&slot).unwrap_or(false))
        })?,
    )?;
    host.set(
        "graphicsCloseOverlay",
        Function::new(ctx.clone(), || -> rquickjs::Result<()> {
            with_host(|_, w| w.enqueue_graphics_command(GraphicsCommand::CloseOverlay))
        })?,
    )?;

    globals.set("__zulvox_host", host)?;

    // Install deterministic builtins, sandbox guards, and lightweight JS API wrappers.
    let bootstrap = r#"
(function() {
  const host = globalThis.__zulvox_host;
  globalThis.__zulvox_modules = Object.create(null);
  globalThis.__zulvox_rawStates = Object.create(null);
  globalThis.__zulvox_states = globalThis.__zulvox_rawStates;
  globalThis.__zulvox_stateProxies = Object.create(null);
  globalThis.__zulvox_dirtyKeys = Object.create(null);
  globalThis.__zulvox_dirtyWhole = new Set();
  globalThis.__zulvox_syncedKeys = Object.create(null);
  globalThis.__zulvox_entityHandles = Object.create(null);
  globalThis.__zulvox_activeMod = "";
  globalThis.__zulvox_activeId = "";
  globalThis.__zulvox_activeStream = "";
  globalThis.__zulvox_activeGroupIdx = 0;
  globalThis.__zulvox_logicalCalls = 0;

  Math.random = function() {
    const s = globalThis.__zulvox_activeStream;
    return s ? host.randomFor(s) : host.random();
  };
  Date.now = function() { return host.simTimeMs(); };
  Object.defineProperty(globalThis, "performance", {
    value: Object.freeze({ now: function() { return host.simTimeMs(); } }),
    writable: false,
    configurable: false,
  });
  Object.defineProperty(globalThis, "eval", {
    value: function() { throw new Error("eval is disabled in Zulvox sandbox"); },
    writable: false,
    configurable: false,
  });

  function sendLog(level, args) {
    const msg = args.map(a => (typeof a === "string" ? a : JSON.stringify(a))).join(" ");
    const eid = globalThis.__zulvox_activeId;
    if (eid) {
      host.logFor(eid, globalThis.__zulvox_activeMod, level, msg, "");
    } else {
      host.log(level, msg, "");
    }
  }
  globalThis.console = Object.freeze({
    log: (...args) => sendLog("info", args),
    info: (...args) => sendLog("info", args),
    warn: (...args) => sendLog("warn", args),
    error: (...args) => sendLog("error", args),
  });

  function unwrapId(ref) {
    if (typeof ref === "string") return ref;
    if (ref && typeof ref.id === "string") return ref.id;
    return "";
  }

  function entityData(id) {
    const raw = host.entityJson(id);
    return raw ? JSON.parse(raw) : null;
  }

  class ZulvoxEntity {
    constructor(id) { this._id = id; }
    get id() { return this._id; }
    get name() { return host.entityName(this._id); }
    get tags() { const d = entityData(this._id); return d ? d.tags : []; }
    get alive() { return host.entityAlive(this._id); }
    get position() {
      const p = host.entityPos(this._id);
      return p.length === 3 ? p : [0, 0, 0];
    }
    set position(v) { host.entitySetPos(this._id, v[0], v[1], v[2]); }
    get rotation() {
      const q = host.entityRot(this._id);
      return q.length === 4 ? q : [0, 0, 0, 1];
    }
    set rotation(q) { host.entitySetRot(this._id, q[0], q[1], q[2], q[3]); }
    get scale() {
      const s = host.entityScale(this._id);
      return s.length === 3 ? s : [1, 1, 1];
    }
    set scale(s) { host.entitySetScale(this._id, s[0], s[1], s[2]); }
    get worldPosition() {
      const p = host.entityWorldPos(this._id);
      return p.length === 3 ? p : [0, 0, 0];
    }
    get worldRotation() {
      const q = host.entityWorldRot(this._id);
      return q.length === 4 ? q : [0, 0, 0, 1];
    }
    get worldScale() {
      const s = host.entityWorldScale(this._id);
      return s.length === 3 ? s : [1, 1, 1];
    }
    get animClip() {
      const c = host.entityAnimClip(this._id);
      return c === undefined ? null : c;
    }
    get animTime() { return host.entityAnimTime(this._id); }
    get visible() { return host.entityVisible(this._id); }
    set visible(v) { host.entitySetVisible(this._id, !!v); }
    get linearVelocity() {
      const v = host.entityVel(this._id);
      return v.length === 3 ? v : [0, 0, 0];
    }
    get grounded() { return host.entityGrounded(this._id); }
    get parent() {
      const p = host.entityParent(this._id);
      return p === undefined ? null : p;
    }
    hasTag(tag) { return host.entityHasTag(this._id, String(tag)); }
    hasComponent(type) { return host.entityHasComp(this._id, String(type)); }
    component(type) {
      const d = entityData(this._id);
      return d && d.components[type] ? d.components[type] : null;
    }
    distanceTo(target) {
      if (Array.isArray(target)) {
        return host.entityDistanceToPoint(this._id, Number(target[0]), Number(target[1]), Number(target[2]));
      }
      return host.entityDistanceTo(this._id, unwrapId(target));
    }
    translate(delta) {
      host.entityTranslate(this._id, Number(delta[0]), Number(delta[1]), Number(delta[2]));
    }
    teleport(position, rotation) {
      return host.entityTeleport(this._id, JSON.stringify(position), rotation ? JSON.stringify(rotation) : "");
    }
    setVelocity(vel) { return host.entitySetVelocity(this._id, vel[0], vel[1], vel[2]); }
    applyImpulse(imp) { return host.entityApplyImpulse(this._id, imp[0], imp[1], imp[2]); }
    playAnim(clip, opts) {
      return host.entityPlayAnim(this._id, String(clip), opts ? JSON.stringify(opts) : "");
    }
    stopAnim() { return host.entityStopAnim(this._id); }
    get animState() { const s = host.animState(this._id); return s ? s : null; }
    setAutoLocomotion(enabled) { return host.entitySetAutoLocomotion(this._id, !!enabled); }
    setAnimParam(name, value) {
      return typeof value === "boolean"
        ? host.animSetParamBool(this._id, String(name), value)
        : host.animSetParamFloat(this._id, String(name), Number(value));
    }
    getAnimParam(name) {
      return JSON.parse(host.animGetParamJson(this._id, String(name)));
    }
    setIkTarget(chain, target, weight) {
      return host.animSetIkTarget(
        this._id,
        String(chain),
        Number(target[0]),
        Number(target[1]),
        Number(target[2]),
        weight === undefined ? -1 : Number(weight)
      );
    }
    clearIkTarget(chain) { return host.animClearIkTarget(this._id, String(chain)); }
    setIkWeight(chain, weight) { return host.animSetIkWeight(this._id, String(chain), Number(weight)); }
    triggerHitReaction(impulse, durationS) {
      return host.animTriggerHitReaction(
        this._id,
        Number(impulse[0] ?? 0),
        Number(impulse[1] ?? 0),
        Number(impulse[2] ?? 0),
        durationS === undefined ? 0.35 : Number(durationS)
      );
    }
    sequencePlay() { return host.sequencePlay(this._id); }
    sequencePause() { return host.sequencePause(this._id); }
    sequenceStop() { return host.sequenceStop(this._id); }
    sequenceSeek(timeS) { return host.sequenceSeek(this._id, Number(timeS)); }
    sequenceTime() { const t = host.sequenceTime(this._id); return t === undefined ? null : t; }
    sequenceIsPlaying() { const p = host.sequenceIsPlaying(this._id); return p === undefined ? null : p; }
    setColliderEnabled(enabled) { return host.setColliderEnabled(this._id, !!enabled); }
    setSensor(sensor) { return host.setSensor(this._id, !!sensor); }
    setCollisionGroups(layer, mask) { return host.setCollisionGroups(this._id, layer >>> 0, mask >>> 0); }
    setJointEnabled(enabled) { return host.setJointEnabled(this._id, !!enabled); }
    setJointMotor(targetVelocity, maxForce, damping) {
      return host.setJointMotor(
        this._id,
        Number(targetVelocity),
        maxForce === undefined ? -1 : Number(maxForce),
        damping === undefined ? -1 : Number(damping)
      );
    }
    setJointMotorPosition(targetPosition, stiffness, damping, maxForce) {
      return host.setJointMotorPosition(
        this._id,
        Number(targetPosition),
        stiffness === undefined ? -1 : Number(stiffness),
        damping === undefined ? -1 : Number(damping),
        maxForce === undefined ? -1 : Number(maxForce)
      );
    }
    setMaterial(materialKey) {
      return host.entitySetMaterial(this._id, materialKey == null ? "" : String(materialKey));
    }
    setTrailEmitting(emitting) {
      return host.entitySetTrailEmitting(this._id, !!emitting);
    }
    clearTrail() {
      return host.entityClearTrail(this._id);
    }
    playSpriteAnim(clip, opts) {
      const o = opts && typeof opts === "object" ? opts : {};
      const lm = o.loop === undefined ? -1 : (o.loop ? 1 : 0);
      return host.spriteAnimPlay(this._id, String(clip), !!o.restart, lm);
    }
    stopSpriteAnim() { return host.spriteAnimStop(this._id); }
    get spriteAnimClip() { const c = host.spriteAnimCurrentClip(this._id); return c === undefined ? null : c; }
    get spriteAnimFrame() { const f = host.spriteAnimCurrentFrame(this._id); return f < 0 ? null : f; }
    setSpriteAsset(textureKey, sheetKey) {
      if (textureKey !== null && textureKey !== undefined && typeof textureKey !== "string") return false;
      const tex = textureKey == null ? "" : String(textureKey);
      const hasSheet = sheetKey !== undefined && sheetKey !== null;
      return host.entitySetSpriteAsset(this._id, tex, hasSheet, hasSheet ? String(sheetKey) : "");
    }
    setSpriteFlip(flipX, flipY) {
      const hasY = flipY !== undefined;
      return host.entitySetSpriteFlip(this._id, !!flipX, hasY, hasY ? !!flipY : false);
    }
    setSpriteColor(hex, opacity) {
      if (typeof hex !== "string") return false;
      const hasOp = typeof opacity === "number";
      return host.entitySetSpriteColor(this._id, hex, hasOp, hasOp ? opacity : 1.0);
    }
    setSpritePalette(paletteAssetKey) {
      if (paletteAssetKey === null || paletteAssetKey === undefined) {
        return host.entitySetSpritePalette(this._id, true, "");
      }
      return typeof paletteAssetKey === "string"
        ? host.entitySetSpritePalette(this._id, false, paletteAssetKey)
        : false;
    }
    setSpriteVisible(visible) {
      return host.entitySetSpriteVisible(this._id, !!visible);
    }
    get spriteVisible() {
      return host.entityGetSpriteVisible(this._id);
    }
    despawn() { return host.despawn(this._id); }
  }

  function makeEntity(id) {
    let h = globalThis.__zulvox_entityHandles[id];
    if (!h) {
      h = new ZulvoxEntity(id);
      globalThis.__zulvox_entityHandles[id] = h;
    }
    return h;
  }

  const world = {
    get space() { return host.worldSpace(); },
    get count() { return host.worldCount(); },
    find(id) {
      const d = entityData(id);
      return d && d.alive ? makeEntity(id) : null;
    },
    query(filter) {
      let norm = {};
      if (filter) {
        norm = Object.assign({}, filter);
        if (norm.near && !Array.isArray(norm.near)) {
          norm.near = unwrapId(norm.near);
        }
      }
      const ids = host.worldQueryIds(JSON.stringify(norm));
      return ids.map(makeEntity);
    },
    positions(entities) {
      const ids = entities.map(unwrapId);
      return host.worldPositions(ids);
    },
    nearestMany(from, to, radius) {
      return host.worldNearestMany(from, to, radius);
    },
    raycastMany(from, dir, maxDist, opts) {
      const dist = maxDist === undefined ? 100.0 : maxDist;
      const ex = opts && opts.exclude ? unwrapId(opts.exclude) : "";
      const mask = opts && opts.mask !== undefined ? (opts.mask >>> 0) : -1;
      return host.worldRaycastMany(from, dir, dist, ex, mask);
    },
    raycast(from, dir, maxDist, opts) {
      const dist = maxDist === undefined ? 100.0 : maxDist;
      const ex = opts && opts.exclude ? unwrapId(opts.exclude) : "";
      const mask = opts && opts.mask !== undefined ? (opts.mask >>> 0) : -1;
      const raw = host.worldRaycastJson(JSON.stringify(from), JSON.stringify(dir), dist, ex, mask);
      return raw ? JSON.parse(raw) : null;
    },
    overlaps(entity, opts) {
      const mask = opts && opts.mask !== undefined ? (opts.mask >>> 0) : -1;
      return host.worldOverlaps(unwrapId(entity), mask).map(makeEntity);
    },
    setColliderEnabled(entity, enabled) {
      return host.setColliderEnabled(unwrapId(entity), !!enabled);
    },
    setSensor(entity, sensor) {
      return host.setSensor(unwrapId(entity), !!sensor);
    },
    setNavObstacleEnabled(entity, enabled) {
      return host.setNavObstacleEnabled(unwrapId(entity), !!enabled);
    },
    setNavLinkEnabled(entity, enabled) {
      return host.setNavLinkEnabled(unwrapId(entity), !!enabled);
    },
    sampleSpline(entity, t) {
      const raw = host.sampleSplineJson(unwrapId(entity), Number(t));
      return raw ? JSON.parse(raw) : null;
    },
    setCollisionGroups(entity, layer, mask) {
      return host.setCollisionGroups(unwrapId(entity), layer >>> 0, mask >>> 0);
    },
    setJointEnabled(entity, enabled) {
      return host.setJointEnabled(unwrapId(entity), !!enabled);
    },
    setJointMotor(entity, targetVelocity, maxForce, damping) {
      return host.setJointMotor(
        unwrapId(entity),
        Number(targetVelocity),
        maxForce === undefined ? -1 : Number(maxForce),
        damping === undefined ? -1 : Number(damping)
      );
    },
    setJointMotorPosition(entity, targetPosition, stiffness, damping, maxForce) {
      return host.setJointMotorPosition(
        unwrapId(entity),
        Number(targetPosition),
        stiffness === undefined ? -1 : Number(stiffness),
        damping === undefined ? -1 : Number(damping),
        maxForce === undefined ? -1 : Number(maxForce)
      );
    },
    reachGoal(goalId, target) {
      const eid = globalThis.__zulvox_activeId;
      const tgt = target ? unwrapId(target) : "";
      return eid ? host.worldReachGoalFor(eid, goalId, tgt) : host.worldReachGoal(goalId, tgt);
    },
    get goalsReached() { return host.worldGoalsReached(); },
    get activeScene() { const s = host.worldActiveScene(); return s === undefined ? null : s; },
    get loadedSubScenes() { return JSON.parse(host.worldLoadedSubScenesJson()); },
    loadScene(path, fadeS) {
      return host.worldLoadScene(String(path), fadeS === undefined ? 0.25 : Number(fadeS));
    },
    loadSubScene(path, prefix) {
      return host.worldLoadSubScene(String(path), String(prefix));
    },
    unloadSubScene(prefix) {
      return host.worldUnloadSubScene(String(prefix));
    },
    spawn(options) {
      const id = host.worldSpawn(JSON.stringify(options));
      return makeEntity(id);
    },
    despawn(entity) { return host.despawn(unwrapId(entity)); },
  };

  function makePlayerInput(idx) {
    const p = idx | 0;
    return {
      get context() { return host.inputContext(); },
      axis(name) { return host.inputAxisFor(p, name); },
      pressed(name) { return host.inputPressedFor(p, name); },
      held(name) { return host.inputHeldFor(p, name); },
      released(name) { return host.inputReleasedFor(p, name); },
      isTriggered(name) { return host.inputIsTriggered(p, String(name)); },
      justTriggered(name) { return host.inputJustTriggered(p, String(name)); },
      rumble(low, high, durMs) { host.inputRumble(p, Number(low), Number(high), Number(durMs) | 0); },
      rebind(action, keys) { return host.inputRebindJson(String(action), JSON.stringify(keys)); },
      getBindings() { return JSON.parse(host.inputGetBindingsJson()); },
      resetBindings() { host.inputResetBindings(); },
      pushContext(context) { if (typeof context === "string") host.inputPushContext(context); },
      popContext() { const r = host.inputPopContext(); return r === undefined ? null : r; },
      player(next) { return makePlayerInput(next); },
    };
  }

  const input = {
    get context() { return host.inputContext(); },
    axis(name, playerIndex) {
      return playerIndex === undefined ? host.inputAxis(name) : host.inputAxisFor(playerIndex | 0, name);
    },
    pressed(name, playerIndex) {
      return playerIndex === undefined ? host.inputPressed(name) : host.inputPressedFor(playerIndex | 0, name);
    },
    held(name, playerIndex) {
      return playerIndex === undefined ? host.inputHeld(name) : host.inputHeldFor(playerIndex | 0, name);
    },
    released(name, playerIndex) {
      return playerIndex === undefined ? host.inputReleased(name) : host.inputReleasedFor(playerIndex | 0, name);
    },
    isTriggered(name, playerIndex) {
      return host.inputIsTriggered(playerIndex === undefined ? 0 : (playerIndex | 0), String(name));
    },
    justTriggered(name, playerIndex) {
      return host.inputJustTriggered(playerIndex === undefined ? 0 : (playerIndex | 0), String(name));
    },
    rumble(low, high, durMs, playerIndex) {
      host.inputRumble(playerIndex === undefined ? 0 : (playerIndex | 0), Number(low), Number(high), Number(durMs) | 0);
    },
    rebind(action, keys) {
      return Array.isArray(keys) ? host.inputRebindJson(String(action), JSON.stringify(keys)) : false;
    },
    getBindings() { return JSON.parse(host.inputGetBindingsJson()); },
    resetBindings() { host.inputResetBindings(); },
    pushContext(context) { if (typeof context === "string") host.inputPushContext(context); },
    popContext() { const r = host.inputPopContext(); return r === undefined ? null : r; },
    player(index) { return makePlayerInput(index); },
  };

  const events = {
    emit(name, data) {
      const eid = globalThis.__zulvox_activeId;
      const payload = data === undefined ? "" : JSON.stringify(data);
      if (eid) {
        host.eventEmitFor(eid, name, payload);
      } else {
        host.eventEmit(name, payload);
      }
    },
    emitTo(target, name, data) {
      const eid = globalThis.__zulvox_activeId;
      const payload = data === undefined ? "" : JSON.stringify(data);
      if (eid) {
        host.eventEmitToFor(eid, unwrapId(target), name, payload);
      } else {
        host.eventEmitTo(unwrapId(target), name, payload);
      }
    },
    unlockAchievement(id, data) {
      return host.achievementUnlock(String(id), data === undefined ? "" : JSON.stringify(data));
    },
  };

  const graphics = {
    getSettings() {
      return JSON.parse(host.graphicsGetSettingsJson());
    },
    getCapabilities() {
      const raw = host.graphicsGetCapabilitiesJson();
      return raw ? JSON.parse(raw) : null;
    },
    getDisplaySettings() {
      return JSON.parse(host.graphicsGetDisplaySettingsJson());
    },
    setPreset(preset) {
      return typeof preset === "string" ? host.graphicsSetPreset(preset) : false;
    },
    apply(patch) {
      if (!patch || typeof patch !== "object" || Array.isArray(patch)) return false;
      let raw;
      try {
        raw = JSON.stringify(patch);
      } catch (_err) {
        return false;
      }
      if (!raw) return false;
      return host.graphicsApplyJson(raw);
    },
    setWindowMode(mode) {
      return typeof mode === "string" ? host.graphicsSetWindowMode(mode) : false;
    },
    setResolution(width, height) {
      if (
        typeof width !== "number" ||
        typeof height !== "number" ||
        !Number.isFinite(width) ||
        !Number.isFinite(height) ||
        !Number.isInteger(width) ||
        !Number.isInteger(height)
      ) {
        return false;
      }
      return host.graphicsSetResolution(width, height);
    },
    setRenderResolution(width, height) {
      if (width === null && height === null) {
        return host.graphicsSetRenderResolution(true, 0, 0);
      }
      if (
        typeof width !== "number" ||
        typeof height !== "number" ||
        !Number.isFinite(width) ||
        !Number.isFinite(height) ||
        !Number.isInteger(width) ||
        !Number.isInteger(height)
      ) {
        return false;
      }
      return host.graphicsSetRenderResolution(false, width, height);
    },
    save() { host.graphicsSave(); },
    reset() { host.graphicsReset(); },
    openBuiltinOverlay() { host.graphicsOpenOverlay(); },
    closeBuiltinOverlay() { host.graphicsCloseOverlay(); },
  };

  const save = {
    list() {
      return JSON.parse(host.saveListJson());
    },
    read(slot) {
      const raw = host.saveReadJson(String(slot));
      return raw ? JSON.parse(raw) : null;
    },
    write(slot, data) {
      if (!data || typeof data !== "object" || Array.isArray(data)) return null;
      const raw = host.saveWriteJson(String(slot), JSON.stringify(data));
      return raw ? JSON.parse(raw) : null;
    },
    delete(slot) {
      return host.saveDelete(String(slot));
    },
  };

  const anim = {
    state(entity) {
      const s = host.animState(unwrapId(entity));
      return s ? s : null;
    },
    setParam(entity, name, value) {
      const id = unwrapId(entity);
      return typeof value === "boolean"
        ? host.animSetParamBool(id, String(name), value)
        : host.animSetParamFloat(id, String(name), Number(value));
    },
    getParam(entity, name) {
      return JSON.parse(host.animGetParamJson(unwrapId(entity), String(name)));
    },
    setIkTarget(entity, chain, target, weight) {
      return host.animSetIkTarget(
        unwrapId(entity),
        String(chain),
        Number(target[0]),
        Number(target[1]),
        Number(target[2]),
        weight === undefined ? -1 : Number(weight)
      );
    },
    clearIkTarget(entity, chain) {
      return host.animClearIkTarget(unwrapId(entity), String(chain));
    },
    setIkWeight(entity, chain, weight) {
      return host.animSetIkWeight(unwrapId(entity), String(chain), Number(weight));
    },
    triggerHitReaction(entity, impulse, durationS) {
      return host.animTriggerHitReaction(
        unwrapId(entity),
        Number(impulse[0] ?? 0),
        Number(impulse[1] ?? 0),
        Number(impulse[2] ?? 0),
        durationS === undefined ? 0.35 : Number(durationS)
      );
    },
  };

  const dialogue = {
    start(id) { return host.dialogueStart(String(id)); },
    advance() { return host.dialogueAdvance(); },
    choose(idx) { return host.dialogueChoose(Number(idx) | 0); },
    stop() { host.dialogueStop(); },
    isActive() { return host.dialogueIsActive(); },
    currentNode() { const n = host.dialogueCurrentNode(); return n === undefined ? null : n; },
    getFlag(key) { return host.dialogueGetFlag(String(key)); },
    setFlag(key, value) { host.dialogueSetFlag(String(key), !!value); },
    getCounter(key) { return host.dialogueGetCounter(String(key)); },
    setCounter(key, value) { host.dialogueSetCounter(String(key), Number(value) | 0); },
    addCounter(key, delta) { return host.dialogueAddCounter(String(key), Number(delta) | 0); },
  };

  const camera = {
    setPriority(entity, priority) { return host.cameraSetPriority(unwrapId(entity), Number(priority) | 0); },
    activate(entity) { return host.cameraActivate(unwrapId(entity)); },
    setEnabled(entity, enabled) { return host.cameraSetEnabled(unwrapId(entity), !!enabled); },
    shake(trauma, durationS) {
      return host.cameraShake(Number(trauma), durationS === undefined ? 0.35 : Number(durationS));
    },
    activeId() { const r = host.cameraActiveId(); return r === undefined ? null : r; },
  };

  const spriteAnim = {
    play(entity, clip, opts) {
      const o = opts && typeof opts === "object" ? opts : {};
      const lm = o.loop === undefined ? -1 : (o.loop ? 1 : 0);
      return host.spriteAnimPlay(unwrapId(entity), String(clip), !!o.restart, lm);
    },
    stop(entity) { return host.spriteAnimStop(unwrapId(entity)); },
    setSpeed(entity, speed) { return host.spriteAnimSetSpeed(unwrapId(entity), Number(speed)); },
    currentClip(entity) { const c = host.spriteAnimCurrentClip(unwrapId(entity)); return c === undefined ? null : c; },
    currentFrame(entity) { const f = host.spriteAnimCurrentFrame(unwrapId(entity)); return f < 0 ? null : f; },
  };

  const combat = {
    getStats(entity) {
      const s = host.combatGetStatsJson(unwrapId(entity));
      return s ? JSON.parse(s) : null;
    },
    getStat(entity, key) {
      const v = host.combatGetStat(unwrapId(entity), String(key));
      return Number.isNaN(v) ? null : v;
    },
    applyDamage(entity, amount, opts) {
      const o = opts && typeof opts === "object" ? JSON.stringify(opts) : "";
      return host.combatApplyDamage(unwrapId(entity), Number(amount), o);
    },
    heal(entity, amount) { return host.combatHeal(unwrapId(entity), Number(amount)); },
    applyEffect(entity, effect) { return host.combatApplyEffectJson(unwrapId(entity), JSON.stringify(effect)); },
    setHitboxActive(entity, active) { return host.combatSetHitboxActive(unwrapId(entity), !!active); },
    damageDestructible(entity, amount) { return host.destructibleDamage(unwrapId(entity), Number(amount)); },
    setForceVolumeEnabled(entity, enabled) { return host.forceVolumeSetEnabled(unwrapId(entity), !!enabled); },
  };

  const inventory = {
    add(entity, itemId, count) { return host.inventoryAdd(unwrapId(entity), String(itemId), count === undefined ? 1 : Math.floor(Number(count))); },
    remove(entity, itemId, count) { return host.inventoryRemove(unwrapId(entity), String(itemId), count === undefined ? 1 : Math.floor(Number(count))); },
    count(entity, itemId) { return host.inventoryCount(unwrapId(entity), String(itemId)); },
    equip(entity, slot, itemId) { return host.inventoryEquip(unwrapId(entity), String(slot), String(itemId)); },
    unequip(entity, slot) { return host.inventoryUnequip(unwrapId(entity), String(slot)); },
    rollLoot(entity, tableId, seedOffset) {
      return JSON.parse(host.inventoryRollLootJson(unwrapId(entity), String(tableId), seedOffset === undefined ? 0 : Math.floor(Number(seedOffset))));
    },
    list(entity) { return JSON.parse(host.inventoryListJson(unwrapId(entity))); },
  };

  const vehicle = {
    setControls(entity, throttle, steer, brake) {
      return host.vehicleSetControls(unwrapId(entity), Number(throttle), Number(steer), brake === undefined ? 0 : Number(brake));
    },
    getState(entity) {
      const s = host.vehicleStateJson(unwrapId(entity));
      return s ? JSON.parse(s) : null;
    },
  };

  const ai = {
    getBlackboard(entity, key) {
      return JSON.parse(host.aiGetBlackboardJson(unwrapId(entity), String(key)));
    },
    setBlackboard(entity, key, value) {
      return host.aiSetBlackboardJson(unwrapId(entity), String(key), JSON.stringify(value));
    },
    runningNode(entity) {
      const r = host.aiRunningNode(unwrapId(entity));
      return r === undefined ? null : r;
    },
    resetTree(entity) { return host.aiResetTree(unwrapId(entity)); },
    setEnabled(entity, enabled) { return host.aiSetEnabled(unwrapId(entity), !!enabled); },
  };

  const sequence = {
    play(entity) { return host.sequencePlay(unwrapId(entity)); },
    pause(entity) { return host.sequencePause(unwrapId(entity)); },
    stop(entity) { return host.sequenceStop(unwrapId(entity)); },
    seek(entity, timeS) { return host.sequenceSeek(unwrapId(entity), Number(timeS)); },
    time(entity) { const t = host.sequenceTime(unwrapId(entity)); return t === undefined ? null : t; },
    isPlaying(entity) { const p = host.sequenceIsPlaying(unwrapId(entity)); return p === undefined ? null : p; },
  };

  const audio = {
    setMusicState(state) { return host.audioSetMusicState(String(state)); },
    setBusFilter(bus, opts) {
      const o = opts && typeof opts === "object" ? opts : {};
      const lp = typeof o.lowPassHz === "number" ? o.lowPassHz : -1;
      const hp = typeof o.highPassHz === "number" ? o.highPassHz : -1;
      return host.audioSetBusFilter(String(bus), lp, hp);
    },
    setBusReverb(bus, preset, wet) {
      return host.audioSetBusReverb(String(bus), String(preset), wet === undefined ? 0.25 : Number(wet));
    },
    setBusDucking(sourceBus, targetBus, opts) {
      const o = opts && typeof opts === "object" ? opts : {};
      return host.audioSetBusDucking(
        String(sourceBus),
        String(targetBus),
        typeof o.duckGain === "number" ? o.duckGain : 0.35,
        typeof o.attackMs === "number" ? o.attackMs : 15,
        typeof o.releaseMs === "number" ? o.releaseMs : 250,
        typeof o.threshold === "number" ? o.threshold : 0.05
      );
    },
    playMusic(asset, opts) {
      if (typeof asset !== "string" || !asset.trim()) return false;
      const o = opts && typeof opts === "object" ? opts : {};
      const bus = typeof o.bus === "string" ? o.bus : "music";
      const vol = typeof o.volume === "number" ? o.volume : 1.0;
      const looped = o.loop === undefined ? true : !!o.loop;
      const ls = typeof o.loopStartS === "number" ? o.loopStartS : -1;
      const le = typeof o.loopEndS === "number" ? o.loopEndS : -1;
      const persistent = !!o.persistent;
      return host.audioPlayMusic(asset, bus, vol, looped, ls, le, persistent);
    },
    stopBus(bus) {
      return typeof bus === "string" ? host.audioStopBus(bus) : false;
    },
    restartStem(stemName) {
      return typeof stemName === "string" ? host.audioRestartStem(stemName) : false;
    },
  };

  const ui = {
    exists(nodeId) { return typeof nodeId === "string" ? host.uiExists(nodeId) : false; },
    setVisible(nodeId, visible) { return typeof nodeId === "string" ? host.uiSetVisible(nodeId, !!visible) : false; },
    setText(nodeId, text) { return typeof nodeId === "string" ? host.uiSetText(nodeId, String(text)) : false; },
    setImage(nodeId, imageAsset) {
      if (typeof nodeId !== "string") return false;
      if (imageAsset === null || imageAsset === undefined) return host.uiSetImage(nodeId, true, "");
      return host.uiSetImage(nodeId, false, String(imageAsset));
    },
    setValue(nodeId, value) {
      return typeof nodeId === "string" && typeof value === "number"
        ? host.uiSetValue(nodeId, value)
        : false;
    },
    setStyle(nodeId, patch) {
      if (typeof nodeId !== "string" || !patch || typeof patch !== "object" || Array.isArray(patch)) return false;
      let raw;
      try { raw = JSON.stringify(patch); } catch (_) { return false; }
      return raw ? host.uiSetStyleJson(nodeId, raw) : false;
    },
    focus(nodeId) {
      if (nodeId === null || nodeId === undefined) return host.uiFocus(true, "");
      return typeof nodeId === "string" ? host.uiFocus(false, nodeId) : false;
    },
  };

  const rng = {
    next() {
      const s = globalThis.__zulvox_activeStream;
      return s ? host.randomFor(s) : host.random();
    },
  };

  const __zulvox_proxyToRaw = new WeakMap();
  const __zulvox_nestedProxies = new WeakMap();

  function markKeyDirty(id, key) {
    if (typeof key !== "string") return;
    let set = globalThis.__zulvox_dirtyKeys[id];
    if (!set) {
      set = new Set();
      globalThis.__zulvox_dirtyKeys[id] = set;
    }
    set.add(key);
  }

  function unwrapRaw(val) {
    if (val && typeof val === "object") {
      const raw = __zulvox_proxyToRaw.get(val);
      if (raw !== undefined) return raw;
    }
    return val;
  }

  function isTrackableObject(val) {
    if (!val || typeof val !== "object") return false;
    if (Array.isArray(val)) return true;
    const proto = Object.getPrototypeOf(val);
    return proto === Object.prototype || proto === null;
  }

  function wrapNested(val, id, topKey) {
    if (!isTrackableObject(val)) return val;
    let entry = __zulvox_nestedProxies.get(val);
    if (entry) {
      let found = false;
      for (let i = 0; i < entry.owners.length; i++) {
        if (entry.owners[i][0] === id && entry.owners[i][1] === topKey) {
          found = true;
          break;
        }
      }
      if (!found) entry.owners.push([id, topKey]);
      return entry.proxy;
    }
    const owners = [[id, topKey]];
    const markAll = function() {
      for (let i = 0; i < owners.length; i++) {
        markKeyDirty(owners[i][0], owners[i][1]);
      }
    };
    const proxy = new Proxy(val, {
      get(target, prop) {
        const child = Reflect.get(target, prop, target);
        if (isTrackableObject(child)) {
          const wrapped = wrapNested(child, owners[0][0], owners[0][1]);
          for (let i = 1; i < owners.length; i++) {
            wrapNested(child, owners[i][0], owners[i][1]);
          }
          return wrapped;
        }
        return child;
      },
      set(target, prop, value) {
        markAll();
        return Reflect.set(target, prop, unwrapRaw(value), target);
      },
      deleteProperty(target, prop) {
        markAll();
        return Reflect.deleteProperty(target, prop);
      },
      defineProperty(target, prop, desc) {
        markAll();
        return Reflect.defineProperty(target, prop, desc);
      },
    });
    entry = { proxy, owners };
    __zulvox_nestedProxies.set(val, entry);
    __zulvox_proxyToRaw.set(proxy, val);
    return proxy;
  }

  function ensureRawState(id) {
    let st = globalThis.__zulvox_rawStates[id];
    if (!st) {
      st = {};
      globalThis.__zulvox_rawStates[id] = st;
    }
    return st;
  }

  function ensureStateProxy(id) {
    let p = globalThis.__zulvox_stateProxies[id];
    if (!p) {
      const raw = ensureRawState(id);
      p = new Proxy(raw, {
        get(target, prop) {
          const val = Reflect.get(target, prop, target);
          if (typeof prop === "string" && isTrackableObject(val)) {
            return wrapNested(val, id, prop);
          }
          return val;
        },
        set(target, prop, value) {
          if (typeof prop === "string") {
            markKeyDirty(id, prop);
          }
          return Reflect.set(target, prop, unwrapRaw(value), target);
        },
        deleteProperty(target, prop) {
          if (typeof prop === "string") {
            markKeyDirty(id, prop);
          }
          return Reflect.deleteProperty(target, prop);
        },
        defineProperty(target, prop, desc) {
          if (typeof prop === "string") {
            markKeyDirty(id, prop);
          }
          return Reflect.defineProperty(target, prop, desc);
        },
      });
      globalThis.__zulvox_stateProxies[id] = p;
      __zulvox_proxyToRaw.set(p, raw);
    }
    return p;
  }

  function recordSyncedState(id, raw) {
    const map = Object.create(null);
    if (raw && typeof raw === "object") {
      for (const k of Object.keys(raw)) {
        const v = raw[k];
        if (v === undefined) continue;
        try {
          const js = JSON.stringify(v);
          if (js !== undefined) map[k] = js;
        } catch (_) {}
      }
    }
    globalThis.__zulvox_syncedKeys[id] = map;
  }

  class ZulvoxCtx {
    constructor(id, time, props) {
      this._id = id;
      this.entity = makeEntity(id);
      this.time = time;
      this.props = props;
    }
    get state() { return ensureStateProxy(this._id); }
    set state(val) {
      const id = this._id;
      const raw = (val && typeof val === "object") ? unwrapRaw(val) : {};
      globalThis.__zulvox_rawStates[id] = raw;
      delete globalThis.__zulvox_stateProxies[id];
      delete globalThis.__zulvox_dirtyKeys[id];
      globalThis.__zulvox_dirtyWhole.add(id);
    }
    log(msg, data) {
      const eid = globalThis.__zulvox_activeId || this._id;
      host.logFor(
        eid,
        globalThis.__zulvox_activeMod,
        "info",
        String(msg),
        data === undefined ? "" : JSON.stringify(data)
      );
    }
  }
  ZulvoxCtx.prototype.world = world;
  ZulvoxCtx.prototype.input = input;
  ZulvoxCtx.prototype.events = events;
  ZulvoxCtx.prototype.graphics = graphics;
  ZulvoxCtx.prototype.save = save;
  ZulvoxCtx.prototype.anim = anim;
  ZulvoxCtx.prototype.sequence = sequence;
  ZulvoxCtx.prototype.audio = audio;
  ZulvoxCtx.prototype.ai = ai;
  ZulvoxCtx.prototype.dialogue = dialogue;
  ZulvoxCtx.prototype.camera = camera;
  ZulvoxCtx.prototype.spriteAnim = spriteAnim;
  ZulvoxCtx.prototype.combat = combat;
  ZulvoxCtx.prototype.inventory = inventory;
  ZulvoxCtx.prototype.vehicle = vehicle;
  ZulvoxCtx.prototype.ui = ui;
  ZulvoxCtx.prototype.rng = rng;

  function makeTimeObj(tick, tickRate, dt, simTime, timeScale, simPaused) {
    let pausedOverride = simPaused;
    return {
      tick,
      tickRate,
      dt,
      simTime,
      timeScale,
      get simulationPaused() {
        return pausedOverride !== null ? pausedOverride : host.timeSimulationPaused();
      },
      setSimulationPaused(paused) {
        const b = !!paused;
        pausedOverride = b;
        host.timeSetSimulationPaused(b);
      },
    };
  }

  function makeCtx(id, propsJson) {
    const timeSnap = JSON.parse(host.timeJson());
    const time = makeTimeObj(
      timeSnap.tick,
      timeSnap.tickRate,
      timeSnap.dt,
      timeSnap.simTime,
      timeSnap.timeScale,
      null
    );
    const props = propsJson ? JSON.parse(propsJson) : {};
    return new ZulvoxCtx(id, time, props);
  }

  globalThis.__zulvox_makeEntity = makeEntity;
  globalThis.__zulvox_makeCtx = makeCtx;
  globalThis.__zulvox_ensureState = ensureStateProxy;
  globalThis.__zulvox_setStateJson = function(id, json) {
    const raw = json ? JSON.parse(json) : {};
    globalThis.__zulvox_rawStates[id] = raw;
    delete globalThis.__zulvox_stateProxies[id];
    delete globalThis.__zulvox_dirtyKeys[id];
    globalThis.__zulvox_dirtyWhole.delete(id);
    recordSyncedState(id, raw);
  };
  globalThis.__zulvox_getStatesJson = function() {
    return JSON.stringify(globalThis.__zulvox_rawStates);
  };
  globalThis.__zulvox_resetStates = function(json) {
    const next = json ? JSON.parse(json) : {};
    globalThis.__zulvox_rawStates = Object.create(null);
    globalThis.__zulvox_states = globalThis.__zulvox_rawStates;
    globalThis.__zulvox_stateProxies = Object.create(null);
    globalThis.__zulvox_dirtyKeys = Object.create(null);
    globalThis.__zulvox_dirtyWhole.clear();
    globalThis.__zulvox_syncedKeys = Object.create(null);
    for (const k of Object.keys(next)) {
      const obj = next[k] && typeof next[k] === "object" ? next[k] : {};
      globalThis.__zulvox_rawStates[k] = obj;
      recordSyncedState(k, obj);
    }
  };
  globalThis.__zulvox_deleteState = function(id) {
    delete globalThis.__zulvox_rawStates[id];
    delete globalThis.__zulvox_stateProxies[id];
    delete globalThis.__zulvox_dirtyKeys[id];
    globalThis.__zulvox_dirtyWhole.delete(id);
    delete globalThis.__zulvox_syncedKeys[id];
    delete globalThis.__zulvox_entityHandles[id];
  };
  globalThis.__zulvox_drainDirtyStatesJson = function() {
    const whole = globalThis.__zulvox_dirtyWhole;
    const keyMap = globalThis.__zulvox_dirtyKeys;
    const hasWhole = whole.size > 0;
    let hasKeys = false;
    for (const _ in keyMap) { hasKeys = true; break; }
    if (!hasWhole && !hasKeys) return "";

    const out = [];
    if (hasWhole) {
      for (const id of whole) {
        const raw = globalThis.__zulvox_rawStates[id] || {};
        const prevMap = globalThis.__zulvox_syncedKeys[id] || Object.create(null);
        const nextMap = Object.create(null);
        const setObj = Object.create(null);
        const delKeys = [];
        let changed = false;
        for (const k of Object.keys(raw)) {
          const v = raw[k];
          if (v === undefined) continue;
          const js = JSON.stringify(v);
          if (js === undefined) continue;
          nextMap[k] = js;
          if (prevMap[k] !== js) {
            setObj[k] = v;
            changed = true;
          }
        }
        for (const k of Object.keys(prevMap)) {
          if (!Object.prototype.hasOwnProperty.call(nextMap, k)) {
            delKeys.push(k);
            changed = true;
          }
        }
        globalThis.__zulvox_syncedKeys[id] = nextMap;
        if (changed) {
          out.push([id, setObj, delKeys]);
        }
      }
      whole.clear();
    }

    for (const id of Object.keys(keyMap)) {
      const keys = keyMap[id];
      delete keyMap[id];
      if (!keys || keys.size === 0) continue;
      const raw = globalThis.__zulvox_rawStates[id] || {};
      let prevMap = globalThis.__zulvox_syncedKeys[id];
      if (!prevMap) {
        prevMap = Object.create(null);
        globalThis.__zulvox_syncedKeys[id] = prevMap;
      }
      const setObj = Object.create(null);
      const delKeys = [];
      let changed = false;
      for (const k of keys) {
        if (Object.prototype.hasOwnProperty.call(raw, k) && raw[k] !== undefined) {
          const js = JSON.stringify(raw[k]);
          if (js === undefined) {
            if (Object.prototype.hasOwnProperty.call(prevMap, k)) {
              delete prevMap[k];
              delKeys.push(k);
              changed = true;
            }
          } else if (prevMap[k] !== js) {
            prevMap[k] = js;
            setObj[k] = raw[k];
            changed = true;
          }
        } else if (Object.prototype.hasOwnProperty.call(prevMap, k)) {
          delete prevMap[k];
          delKeys.push(k);
          changed = true;
        }
      }
      if (changed) {
        out.push([id, setObj, delKeys]);
      }
    }
    return out.length === 0 ? "" : JSON.stringify(out);
  };
  const HOOK_NAMES = ["init", "update", "updateAll", "onTrigger", "onCollision", "onEvent", "onReset"];
  function __zulvox_resolveHook(m, name) {
    if (!m) return null;
    if (typeof m[name] === "function") return { fn: m[name], ctx: m };
    const def = m.default;
    if (def && (typeof def === "object" || typeof def === "function") && typeof def[name] === "function") {
      return { fn: def[name], ctx: def };
    }
    return null;
  }
  globalThis.__zulvox_hasHook = function(modName, hookName) {
    return !!__zulvox_resolveHook(globalThis.__zulvox_modules[modName], hookName);
  };
  globalThis.__zulvox_moduleHooksMask = function(modName) {
    const m = globalThis.__zulvox_modules[modName];
    if (!m) return 0;
    let mask = 0;
    for (let i = 0; i < HOOK_NAMES.length; i++) {
      if (__zulvox_resolveHook(m, HOOK_NAMES[i])) {
        mask |= (1 << i);
      }
    }
    return mask;
  };
  globalThis.__zulvox_callInit = function(modName, id, propsJson) {
    const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modName], "init");
    if (h) {
      h.fn.call(h.ctx, makeCtx(id, propsJson));
    }
  };
  globalThis.__zulvox_callUpdate = function(modName, id, propsJson, dt) {
    const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modName], "update");
    if (h) {
      h.fn.call(h.ctx, makeCtx(id, propsJson), dt);
    }
  };
  globalThis.__zulvox_callUpdateAll = function(modName, ids, firstPropsJson, dt) {
    const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modName], "updateAll");
    if (h) {
      const entities = ids.map(makeEntity);
      const states = ids.map(ensureStateProxy);
      const batch = { count: ids.length, entities, states };
      h.fn.call(h.ctx, makeCtx(ids[0], firstPropsJson), dt, batch);
    }
  };
  globalThis.__zulvox_runUpdatePhase = function(
    modPaths,
    groupKinds,
    groupCounts,
    entityIds,
    propsJsons,
    timeNums,
    meta
  ) {
    const dt = timeNums[0];
    const flags = meta[0] | 0;
    const startGroupIdx = meta[1] | 0;
    const sharedTime = makeTimeObj(
      timeNums[1],
      timeNums[2],
      timeNums[3],
      timeNums[4],
      timeNums[5],
      (flags & 1) !== 0
    );
    const drainDirty = (flags & 2) !== 0;
    let offset = 0;
    for (let g = 0; g < startGroupIdx; g++) {
      offset += groupCounts[g];
    }
    globalThis.__zulvox_logicalCalls = 0;
    try {
      for (let g = startGroupIdx; g < modPaths.length; g++) {
        const modPath = modPaths[g];
        const count = groupCounts[g];
        const kind = groupKinds[g];
        globalThis.__zulvox_activeGroupIdx = g;
        globalThis.__zulvox_activeMod = modPath;
        if (kind === 1) {
          const firstId = entityIds[offset];
          const firstPropsJson = propsJsons[offset];
          const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modPath], "updateAll");
          if (h) {
            globalThis.__zulvox_activeId = firstId;
            globalThis.__zulvox_activeStream = "script:batch:" + modPath;
            const ids = entityIds.slice(offset, offset + count);
            const entities = ids.map(makeEntity);
            const states = ids.map(ensureStateProxy);
            const batch = { count: ids.length, entities, states };
            const p = firstPropsJson ? JSON.parse(firstPropsJson) : {};
            globalThis.__zulvox_logicalCalls += 1;
            try {
              h.fn.call(h.ctx, new ZulvoxCtx(firstId, sharedTime, p), dt, batch);
            } catch (err) {
              const msg = err && err.message ? String(err.message) : String(err);
              host.reportBatchError(modPath, firstId, "updateAll", msg);
            }
          }
        } else {
          const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modPath], "update");
          if (h) {
            for (let i = 0; i < count; i++) {
              const eid = entityIds[offset + i];
              const pJson = propsJsons[offset + i];
              const p = pJson ? JSON.parse(pJson) : {};
              globalThis.__zulvox_activeId = eid;
              globalThis.__zulvox_activeStream = "script:" + eid;
              globalThis.__zulvox_logicalCalls += 1;
              try {
                h.fn.call(h.ctx, new ZulvoxCtx(eid, sharedTime, p), dt);
              } catch (err) {
                const msg = err && err.message ? String(err.message) : String(err);
                host.reportBatchError(modPath, eid, "update", msg);
                break;
              }
            }
          }
        }
        offset += count;
      }
    } finally {
      globalThis.__zulvox_activeMod = "";
      globalThis.__zulvox_activeId = "";
      globalThis.__zulvox_activeStream = "";
    }
    const callsStr = String(globalThis.__zulvox_logicalCalls);
    if (!drainDirty) {
      return callsStr;
    }
    const mutsStr = globalThis.__zulvox_detectModuleMutations();
    const dirtyStr = globalThis.__zulvox_drainDirtyStatesJson();
    return callsStr + "\n" + mutsStr + "\n" + dirtyStr;
  };
  globalThis.__zulvox_callEventBatch = function(modPaths, entityIds, propsJsons, evJson, startIdx) {
    const evObj = JSON.parse(evJson);
    const timeSnap = JSON.parse(host.timeJson());
    const sharedTime = makeTimeObj(
      timeSnap.tick,
      timeSnap.tickRate,
      timeSnap.dt,
      timeSnap.simTime,
      timeSnap.timeScale,
      null
    );
    const hookCache = Object.create(null);
    const disabledMods = Object.create(null);
    globalThis.__zulvox_logicalCalls = 0;
    try {
      for (let i = startIdx; i < entityIds.length; i++) {
        const modPath = modPaths[i];
        if (disabledMods[modPath]) continue;
        let h = hookCache[modPath];
        if (h === undefined) {
          h = __zulvox_resolveHook(globalThis.__zulvox_modules[modPath], "onEvent");
          hookCache[modPath] = h;
        }
        if (!h) continue;
        const eid = entityIds[i];
        const pJson = propsJsons[i];
        const p = pJson ? JSON.parse(pJson) : {};
        globalThis.__zulvox_activeGroupIdx = i;
        globalThis.__zulvox_activeMod = modPath;
        globalThis.__zulvox_activeId = eid;
        globalThis.__zulvox_activeStream = "script:" + eid + ":event";
        globalThis.__zulvox_logicalCalls += 1;
        try {
          h.fn.call(h.ctx, new ZulvoxCtx(eid, sharedTime, p), evObj);
        } catch (err) {
          const msg = err && err.message ? String(err.message) : String(err);
          host.reportBatchError(modPath, eid, "onEvent", msg);
          disabledMods[modPath] = true;
        }
      }
    } finally {
      globalThis.__zulvox_activeMod = "";
      globalThis.__zulvox_activeId = "";
      globalThis.__zulvox_activeStream = "";
    }
    return globalThis.__zulvox_logicalCalls;
  };
  globalThis.__zulvox_callTrigger = function(modName, id, propsJson, otherId, phase) {
    const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modName], "onTrigger");
    if (h) {
      h.fn.call(h.ctx, makeCtx(id, propsJson), makeEntity(otherId), phase);
    }
  };
  globalThis.__zulvox_callCollision = function(modName, id, propsJson, otherId, phase) {
    const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modName], "onCollision");
    if (h) {
      h.fn.call(h.ctx, makeCtx(id, propsJson), makeEntity(otherId), phase);
    }
  };
  globalThis.__zulvox_callEvent = function(modName, id, propsJson, evJson) {
    const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modName], "onEvent");
    if (h) {
      h.fn.call(h.ctx, makeCtx(id, propsJson), JSON.parse(evJson));
    }
  };
  globalThis.__zulvox_callReset = function(modName, id, propsJson) {
    const h = __zulvox_resolveHook(globalThis.__zulvox_modules[modName], "onReset");
    if (h) {
      h.fn.call(h.ctx, makeCtx(id, propsJson));
    }
  };
  const __zulvox_baseline_globals = new Set(Object.getOwnPropertyNames(globalThis));
  const __zulvox_module_snapshots = Object.create(null);
  function __zulvox_snapshotExports(ns) {
    const snap = Object.create(null);
    for (const k of Object.keys(ns)) {
      const v = ns[k];
      if (typeof v !== "function") {
        try { snap[k] = JSON.stringify(v); } catch (_) {}
      }
    }
    return snap;
  }
  globalThis.__zulvox_recordModuleSnapshot = function(modName) {
    const ns = globalThis.__zulvox_modules[modName];
    if (ns) {
      __zulvox_module_snapshots[modName] = __zulvox_snapshotExports(ns);
    }
  };
  globalThis.__zulvox_detectModuleMutations = function() {
    const out = [];
    for (const name of Object.getOwnPropertyNames(globalThis)) {
      if (!__zulvox_baseline_globals.has(name) && !name.startsWith("__zulvox_")) {
        out.push({ module: null, symbol: "globalThis." + name });
        __zulvox_baseline_globals.add(name);
      }
    }
    for (const modName of Object.keys(__zulvox_module_snapshots)) {
      const prev = __zulvox_module_snapshots[modName];
      const ns = globalThis.__zulvox_modules[modName];
      if (!ns || !prev) continue;
      for (const k of Object.keys(prev)) {
        let curStr;
        try { curStr = JSON.stringify(ns[k]); } catch (_) { continue; }
        if (curStr !== prev[k]) {
          out.push({ module: modName, symbol: k });
          prev[k] = curStr;
        }
      }
    }
    return JSON.stringify(out);
  };
})();
"#;
    let _: Value = ctx.eval(bootstrap)?;
    Ok(())
}

const GC_TICK_INTERVAL: u64 = 120;

#[derive(Debug, Clone, Copy, Default)]
struct ModuleHooks(u8);

impl ModuleHooks {
    const INIT: u8 = 1 << 0;
    const UPDATE: u8 = 1 << 1;
    const UPDATE_ALL: u8 = 1 << 2;
    const ON_TRIGGER: u8 = 1 << 3;
    const ON_COLLISION: u8 = 1 << 4;
    const ON_EVENT: u8 = 1 << 5;
    const ON_RESET: u8 = 1 << 6;

    fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn has(self, hook: &str) -> bool {
        let bit = match hook {
            "init" => Self::INIT,
            "update" => Self::UPDATE,
            "updateAll" => Self::UPDATE_ALL,
            "onTrigger" => Self::ON_TRIGGER,
            "onCollision" => Self::ON_COLLISION,
            "onEvent" => Self::ON_EVENT,
            "onReset" => Self::ON_RESET,
            _ => return false,
        };
        (self.0 & bit) != 0
    }
}

/// Factory constructing [`QuickJsScriptEngine`] instances for lazy script initialization (`S1`).
#[derive(Debug, Clone, Default)]
pub struct QuickJsScriptEngineFactory {
    pub config: ScriptConfig,
}

impl QuickJsScriptEngineFactory {
    pub fn new(config: ScriptConfig) -> Self {
        Self { config }
    }
}

impl ScriptEngineFactory for QuickJsScriptEngineFactory {
    fn create_engine(&self, project_root: Option<&Path>) -> Result<Box<dyn ScriptEngine>, String> {
        let engine =
            QuickJsScriptEngine::new(project_root.map(Path::to_path_buf), self.config.clone())?;
        Ok(Box::new(engine))
    }
}

fn detect_mutable_module_bindings(filename: &str, source_text: &str) -> Vec<String> {
    let allocator = Allocator::default();
    let source_type = SourceType::from_path(filename).unwrap_or_else(|_| SourceType::ts());
    let parsed = Source::from_str(source_text, source_type, &allocator).parse();
    let mut found = Vec::new();
    for stmt in &parsed.program.body {
        match stmt {
            Statement::VariableDeclaration(vd)
                if matches!(
                    vd.kind,
                    VariableDeclarationKind::Let | VariableDeclarationKind::Var
                ) =>
            {
                for d in &vd.declarations {
                    if let Some(ident) = d.id.get_binding_identifier() {
                        found.push(ident.name.to_string());
                    }
                }
            }
            Statement::ExportDeclaration(exp) => {
                if let Declaration::VariableDeclaration(vd) = &exp.declaration
                    && matches!(
                        vd.kind,
                        VariableDeclarationKind::Let | VariableDeclarationKind::Var
                    )
                {
                    for d in &vd.declarations {
                        if let Some(ident) = d.id.get_binding_identifier() {
                            found.push(ident.name.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    found
}

/// Embedded sandboxed QuickJS script engine implementing `zulvox_sim::ScriptEngine`.
pub struct QuickJsScriptEngine {
    project_root: Option<PathBuf>,
    config: ScriptConfig,
    runtime: Runtime,
    context: Context,
    prepared_cache: Arc<Mutex<PreparedCacheState>>,
    fuel_remaining: Arc<AtomicU64>,
    budget_exceeded: Arc<AtomicBool>,
    module_versions: BTreeMap<String, u64>,
    module_sources: BTreeMap<String, String>,
    loaded_modules: BTreeSet<String>,
    module_hooks: BTreeMap<String, ModuleHooks>,
    staged_modules: Vec<String>,
    warnings: Vec<String>,
    warned_module_state: BTreeSet<(Option<String>, String)>,
    pending_module_warnings: Vec<(Option<String>, String)>,
    last_tick_calls: u64,
    last_tick_vm_calls: u64,
    last_tick_state_bytes_copied: u64,
    total_state_bytes_copied: u64,
    last_tick_dirty_state_entities: usize,
    ticks_since_gc: u64,
    total_errors: usize,
    scratch_pending: Vec<(String, String, String)>,
    scratch_instances: Vec<(String, String, String)>,
    scratch_wave: Vec<SimEvent>,
    scratch_batch_mods: Vec<String>,
    scratch_batch_kinds: Vec<u32>,
    scratch_batch_counts: Vec<u32>,
    scratch_batch_ids: Vec<String>,
    scratch_batch_props: Vec<String>,
    scratch_ev_mods: Vec<String>,
    scratch_ev_ids: Vec<String>,
    scratch_ev_props: Vec<String>,
}

impl QuickJsScriptEngine {
    pub fn new(project_root: Option<PathBuf>, config: ScriptConfig) -> Result<Self, String> {
        let runtime =
            Runtime::new().map_err(|e| format!("failed to create QuickJS runtime: {e}"))?;
        runtime.set_memory_limit(config.memory_limit_bytes);
        runtime.set_max_stack_size(config.max_stack_bytes);
        let prepared_cache = Arc::new(Mutex::new(PreparedCacheState::default()));
        runtime.set_loader(
            ZulvoxResolver {
                project_root: project_root.clone(),
                prepared_cache: Arc::clone(&prepared_cache),
            },
            ZulvoxLoader {
                project_root: project_root.clone(),
                prepared_cache: Arc::clone(&prepared_cache),
            },
        );

        let fuel_remaining = Arc::new(AtomicU64::new(config.call_interrupt_budget));
        let budget_exceeded = Arc::new(AtomicBool::new(false));
        let fuel_clone = Arc::clone(&fuel_remaining);
        let exceeded_clone = Arc::clone(&budget_exceeded);
        runtime.set_interrupt_handler(Some(Box::new(move || {
            let prev = fuel_clone.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
            if matches!(prev, Ok(0)) {
                exceeded_clone.store(true, Ordering::SeqCst);
                true
            } else {
                false
            }
        })));

        let context = Context::full(&runtime)
            .map_err(|e| format!("failed to create QuickJS context: {e}"))?;
        context
            .with(|ctx| install_host_bindings(&ctx))
            .map_err(|e| format!("failed to install Zulvox JS bindings: {e}"))?;

        Ok(Self {
            project_root,
            config,
            runtime,
            context,
            prepared_cache,
            fuel_remaining,
            budget_exceeded,
            module_versions: BTreeMap::new(),
            module_sources: BTreeMap::new(),
            loaded_modules: BTreeSet::new(),
            module_hooks: BTreeMap::new(),
            staged_modules: Vec::new(),
            warnings: Vec::new(),
            warned_module_state: BTreeSet::new(),
            pending_module_warnings: Vec::new(),
            last_tick_calls: 0,
            last_tick_vm_calls: 0,
            last_tick_state_bytes_copied: 0,
            total_state_bytes_copied: 0,
            last_tick_dirty_state_entities: 0,
            ticks_since_gc: 0,
            total_errors: 0,
            scratch_pending: Vec::new(),
            scratch_instances: Vec::new(),
            scratch_wave: Vec::new(),
            scratch_batch_mods: Vec::new(),
            scratch_batch_kinds: Vec::new(),
            scratch_batch_counts: Vec::new(),
            scratch_batch_ids: Vec::new(),
            scratch_batch_props: Vec::new(),
            scratch_ev_mods: Vec::new(),
            scratch_ev_ids: Vec::new(),
            scratch_ev_props: Vec::new(),
        })
    }

    /// Returns script warnings recorded by the engine (e.g., zero-hook module attachments).
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    fn reset_fuel(&self) {
        self.budget_exceeded.store(false, Ordering::SeqCst);
        self.fuel_remaining
            .store(self.config.call_interrupt_budget, Ordering::SeqCst);
    }

    fn disarm_fuel(&self) {
        self.fuel_remaining.store(u64::MAX / 2, Ordering::SeqCst);
        self.budget_exceeded.store(false, Ordering::SeqCst);
    }

    fn load_module_source(&self, module_path: &str) -> Result<String, String> {
        let rel = normalize_module_name(module_path);
        if !is_safe_rel_path(&rel) {
            return Err(format!("invalid script module path '{module_path}'"));
        }
        if let Ok(cache) = self.prepared_cache.lock() {
            if let Some(entry) = cache.compiled.get(&rel) {
                return Ok(entry.source_text.clone());
            }
            if let Some(src) = cache.raw_sources.get(&rel) {
                return Ok(src.clone());
            }
        }
        self.load_module_source_uncached(&rel)
    }

    fn load_module_source_uncached(&self, rel: &str) -> Result<String, String> {
        if !is_safe_rel_path(rel) {
            return Err(format!("invalid script module path '{rel}'"));
        }
        let Some(ref root) = self.project_root else {
            return Err(format!(
                "cannot load script module '{rel}': no project root configured"
            ));
        };
        let full = root.join(rel);
        let text = fs::read_to_string(&full)
            .map_err(|e| format!("failed reading {}: {e}", full.display()))?;
        if let Ok(mut cache) = self.prepared_cache.lock() {
            cache.raw_sources.insert(rel.to_string(), text.clone());
        }
        Ok(text)
    }

    fn get_or_transpile_prepared(
        &self,
        rel: &str,
        source_text: &str,
    ) -> Result<PreparedModuleEntry, Vec<String>> {
        if let Ok(cache) = self.prepared_cache.lock()
            && let Some(entry) = cache.compiled.get(rel)
            && entry.source_text == source_text
        {
            return Ok(entry.clone());
        }
        let transpiled = transpile_ts(rel, source_text).map_err(|diags| {
            diags
                .into_iter()
                .map(|d| format!("{}:{}:{}: {} {}", d.file, d.line, d.col, d.code, d.message))
                .collect::<Vec<_>>()
        })?;
        let mutable_bindings = detect_mutable_module_bindings(rel, source_text);
        let entry = PreparedModuleEntry {
            source_text: source_text.to_string(),
            js_code: transpiled.js_code,
            imports: transpiled.imports,
            mutable_bindings,
        };
        if let Ok(mut cache) = self.prepared_cache.lock() {
            cache
                .raw_sources
                .insert(rel.to_string(), source_text.to_string());
            cache.compiled.insert(rel.to_string(), entry.clone());
        }
        Ok(entry)
    }

    fn preload_module_tree_best_effort(&self, start_rel: &str, visited: &mut BTreeSet<String>) {
        let mut queue = vec![normalize_module_name(start_rel)];
        while let Some(rel) = queue.pop() {
            if !is_safe_rel_path(&rel) || !visited.insert(rel.clone()) {
                continue;
            }
            let entry_opt = if let Ok(cache) = self.prepared_cache.lock()
                && let Some(e) = cache.compiled.get(&rel)
            {
                Some(e.clone())
            } else if let Ok(src) = self.load_module_source(&rel) {
                self.get_or_transpile_prepared(&rel, &src).ok()
            } else {
                None
            };
            let Some(entry) = entry_opt else {
                continue;
            };
            for spec in &entry.imports {
                if !(spec.starts_with("./") || spec.starts_with("../")) {
                    continue;
                }
                let Some(resolved) = resolve_relative_posix(&rel, spec) else {
                    continue;
                };
                if !is_safe_rel_path(&resolved) {
                    continue;
                }
                let mut chosen = None;
                for candidate in [
                    resolved.clone(),
                    format!("{resolved}.ts"),
                    format!("{resolved}.js"),
                ] {
                    let exists_in_cache = self.prepared_cache.lock().is_ok_and(|c| {
                        c.compiled.contains_key(&candidate)
                            || c.raw_sources.contains_key(&candidate)
                    });
                    if exists_in_cache
                        || self
                            .project_root
                            .as_ref()
                            .is_some_and(|r| r.join(&candidate).is_file())
                    {
                        chosen = Some(candidate);
                        break;
                    }
                }
                if let Some(next_rel) = chosen {
                    queue.push(next_rel);
                }
            }
        }
    }

    fn compile_and_install_module(
        &mut self,
        module_path: &str,
        source_text: &str,
    ) -> Result<(), Vec<String>> {
        self.compile_and_install_module_inner(module_path, source_text, true)
    }

    fn compile_module_into_context(
        &self,
        context: &Context,
        rel: &str,
        source_text: &str,
        next_ver: u64,
    ) -> Result<(u8, Vec<String>), Vec<String>> {
        let prepared = self.get_or_transpile_prepared(rel, source_text)?;

        let versioned_name = format!("{rel}#v{next_ver}");
        self.reset_fuel();

        let eval_res = context.with(|ctx| -> Result<u8, String> {
            let declared = Module::declare(
                ctx.clone(),
                versioned_name.as_str(),
                prepared.js_code.as_str(),
            )
            .map_err(|e| format_js_exception(&ctx, e))?;
            let (evaluated, promise) = declared.eval().map_err(|e| format_js_exception(&ctx, e))?;
            promise
                .finish::<()>()
                .map_err(|e| format_js_exception(&ctx, e))?;
            let ns = evaluated
                .namespace()
                .map_err(|e| format_js_exception(&ctx, e))?;
            let mods: Object = ctx
                .globals()
                .get("__zulvox_modules")
                .map_err(|e| format_js_exception(&ctx, e))?;
            mods.set(rel, ns)
                .map_err(|e| format_js_exception(&ctx, e))?;
            if let Ok(snap_fn) = ctx
                .globals()
                .get::<_, Function>("__zulvox_recordModuleSnapshot")
            {
                let _ = snap_fn.call::<(&str,), ()>((rel,));
            }
            let mask_fn: Function = ctx
                .globals()
                .get("__zulvox_moduleHooksMask")
                .map_err(|e| format_js_exception(&ctx, e))?;
            let mask: u8 = mask_fn
                .call((rel,))
                .map_err(|e| format_js_exception(&ctx, e))?;
            Ok(mask)
        });

        let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
        self.disarm_fuel();

        if timed_out {
            return Err(vec![format!(
                "module '{rel}' exceeded interrupt budget during load"
            )]);
        }
        eval_res
            .map(|mask| (mask, prepared.mutable_bindings))
            .map_err(|msg| vec![msg])
    }

    fn compile_and_install_module_inner(
        &mut self,
        module_path: &str,
        source_text: &str,
        check_diagnostics: bool,
    ) -> Result<(), Vec<String>> {
        let rel = normalize_module_name(module_path);
        let next_ver = self.module_versions.get(&rel).copied().unwrap_or(0) + 1;
        let (hooks_mask, mutable_bindings) =
            self.compile_module_into_context(&self.context, &rel, source_text, next_ver)?;

        self.module_versions.insert(rel.clone(), next_ver);
        self.module_sources
            .insert(rel.clone(), source_text.to_string());
        self.loaded_modules.insert(rel.clone());
        self.module_hooks
            .insert(rel.clone(), ModuleHooks(hooks_mask));

        if check_diagnostics {
            for sym in mutable_bindings {
                self.record_module_state_warning(None, Some(rel.clone()), sym);
            }
        }
        Ok(())
    }

    fn record_module_state_warning(
        &mut self,
        world: Option<&mut World>,
        mod_path: Option<String>,
        symbol: String,
    ) {
        let key = (mod_path.clone(), symbol.clone());
        if !self.warned_module_state.insert(key.clone()) {
            return;
        }
        let mod_desc = mod_path.as_deref().unwrap_or("<global>");
        let msg = format!(
            "ZSC_MODULE_LEVEL_STATE: script module '{mod_desc}' declares or mutates module-level state '{symbol}'; store rollback state in ctx.state instead"
        );
        self.warnings.push(msg.clone());
        if let Some(w) = world {
            w.push_script_log(ScriptLogEntry {
                tick: w.clock.tick,
                entity_id: None,
                module: mod_path.clone(),
                level: "warn".to_string(),
                message: msg,
                data: Some(json!({
                    "code": "ZSC_MODULE_LEVEL_STATE",
                    "module": mod_path,
                    "symbol": symbol,
                })),
            });
        } else {
            self.pending_module_warnings.push(key);
        }
    }

    fn flush_pending_module_warnings(&mut self, world: &mut World) {
        if self.pending_module_warnings.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending_module_warnings);
        for (mod_path, symbol) in pending {
            let mod_desc = mod_path.as_deref().unwrap_or("<global>");
            let msg = format!(
                "ZSC_MODULE_LEVEL_STATE: script module '{mod_desc}' declares or mutates module-level state '{symbol}'; store rollback state in ctx.state instead"
            );
            world.push_script_log(ScriptLogEntry {
                tick: world.clock.tick,
                entity_id: None,
                module: mod_path.clone(),
                level: "warn".to_string(),
                message: msg,
                data: Some(json!({
                    "code": "ZSC_MODULE_LEVEL_STATE",
                    "module": mod_path,
                    "symbol": symbol,
                })),
            });
        }
    }

    fn apply_module_mutations_json(&mut self, world: &mut World, raw: &str) {
        if raw.len() <= 2 {
            return;
        }
        #[derive(serde::Deserialize)]
        struct MutatedBinding {
            module: Option<String>,
            symbol: String,
        }
        let Ok(items) = serde_json::from_str::<Vec<MutatedBinding>>(raw) else {
            return;
        };
        for item in items {
            self.record_module_state_warning(Some(world), item.module, item.symbol);
        }
    }

    fn check_runtime_module_mutations(&mut self, world: &mut World) {
        let raw_opt = self.context.with(|ctx| -> Option<String> {
            let f: Function = ctx.globals().get("__zulvox_detectModuleMutations").ok()?;
            f.call::<(), String>(()).ok()
        });
        if let Some(raw) = raw_opt {
            self.apply_module_mutations_json(world, &raw);
        }
    }

    fn record_error(
        &mut self,
        world: &mut World,
        entity_id: Option<String>,
        module: &str,
        hook: &str,
        message: String,
    ) {
        self.total_errors += 1;
        world.script_disabled_modules.insert(module.to_string());
        world.push_script_error(ScriptRuntimeError {
            tick: world.clock.tick,
            entity_id,
            module: module.to_string(),
            hook: hook.to_string(),
            message,
            disabled: true,
        });
    }

    fn apply_dirty_states_json(&mut self, world: &mut World, raw: &str) {
        if raw.is_empty() {
            return;
        }
        let bytes = raw.len() as u64;
        self.last_tick_state_bytes_copied += bytes;
        self.total_state_bytes_copied += bytes;
        type DirtyEntry = (String, serde_json::Map<String, JsonValue>, Vec<String>);
        let Ok(entries) = serde_json::from_str::<Vec<DirtyEntry>>(raw) else {
            return;
        };
        self.last_tick_dirty_state_entities += entries.len();
        for (eid, set_map, del_keys) in entries {
            if let Some(ent) = world.entities.get_mut(&eid)
                && ent.alive
            {
                for k in del_keys {
                    ent.script_state.remove(&k);
                }
                for (k, v) in set_map {
                    ent.script_state.insert(k, v);
                }
            }
        }
    }

    fn sync_states_to_world(&mut self, world: &mut World) {
        self.last_tick_vm_calls += 1;
        let json_opt = self.context.with(|ctx| -> Option<String> {
            let f: Function = ctx.globals().get("__zulvox_drainDirtyStatesJson").ok()?;
            f.call::<(), String>(()).ok()
        });
        if let Some(raw) = json_opt {
            self.apply_dirty_states_json(world, &raw);
        }
    }

    fn push_world_states_to_js(&mut self, world: &World) {
        let mut all_states: BTreeMap<String, &BTreeMap<String, JsonValue>> = BTreeMap::new();
        for (id, ent) in &world.entities {
            if ent.alive && !ent.script_state.is_empty() && ent.components.contains_key("script") {
                all_states.insert(id.clone(), &ent.script_state);
            }
        }
        let raw = if all_states.is_empty() {
            "{}".to_string()
        } else {
            let s = serde_json::to_string(&all_states).unwrap_or_else(|_| "{}".to_string());
            let bytes = s.len() as u64;
            self.last_tick_state_bytes_copied += bytes;
            self.total_state_bytes_copied += bytes;
            s
        };
        self.context.with(|ctx| {
            if let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_resetStates") {
                let _ = f.call::<(String,), ()>((raw,));
            }
        });
    }

    fn emit_zero_hook_warning(
        &mut self,
        world: &mut World,
        entity_id: Option<&str>,
        mod_path: &str,
    ) {
        let target_desc = match entity_id {
            Some(eid) => format!("attached to entity '{eid}'"),
            None => "loaded in project".to_string(),
        };
        let msg = format!(
            "script module '{mod_path}' {target_desc} exports zero recognized lifecycle hooks (expected at least one of: init, update, updateAll, onTrigger, onCollision, onEvent, onReset on named exports or default export)"
        );
        self.warnings.push(msg.clone());
        world.push_script_log(ScriptLogEntry {
            tick: world.clock.tick,
            entity_id: entity_id.map(ToOwned::to_owned),
            module: Some(mod_path.to_string()),
            level: "warn".to_string(),
            message: msg,
            data: Some(json!({
                "code": "ZSC_NO_LIFECYCLE_HOOKS",
                "entityId": entity_id,
                "module": mod_path,
            })),
        });
    }

    fn ensure_entities_initialized(&mut self, world: &mut World) -> bool {
        let paused_only = world.clock.simulation_paused;
        let mut pending = std::mem::take(&mut self.scratch_pending);
        pending.clear();
        for (id, ent) in &world.entities {
            if !ent.alive || world.script_initialized.contains(id) {
                continue;
            }
            if let Some(Component::Script(sc)) = ent.components.get("script") {
                if paused_only && !sc.run_while_paused {
                    continue;
                }
                let rel = normalize_module_name(&sc.module);
                let props = if sc.props.is_empty() {
                    String::new()
                } else {
                    serde_json::to_string(&sc.props).unwrap_or_default()
                };
                pending.push((id.clone(), rel, props));
            }
        }

        if pending.is_empty() {
            self.scratch_pending = pending;
            return false;
        }

        let mut any_ran = false;
        for (eid, mod_path, props_json) in pending.drain(..) {
            if !self.loaded_modules.contains(&mod_path)
                && !world.script_disabled_modules.contains(&mod_path)
            {
                match self.load_module_source(&mod_path) {
                    Ok(src) => {
                        if let Err(errs) = self.compile_and_install_module(&mod_path, &src) {
                            self.record_error(
                                world,
                                Some(eid.clone()),
                                &mod_path,
                                "load",
                                errs.join("; "),
                            );
                        }
                    }
                    Err(e) => {
                        self.record_error(world, Some(eid.clone()), &mod_path, "load", e);
                    }
                }
            }

            // Seed JS state from entity.script_state (skip empty {} to avoid unnecessary boundary calls)
            if let Some(ent) = world.entities.get(&eid)
                && !ent.script_state.is_empty()
            {
                let st_json = serde_json::to_string(&ent.script_state).unwrap_or_default();
                let bytes = st_json.len() as u64;
                self.last_tick_state_bytes_copied += bytes;
                self.total_state_bytes_copied += bytes;
                self.last_tick_vm_calls += 1;
                self.context.with(|ctx| {
                    if let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_setStateJson") {
                        let _ = f.call::<(&str, &str), ()>((eid.as_str(), st_json.as_str()));
                    }
                });
            }

            world.script_initialized.insert(eid.clone());

            if world.script_disabled_modules.contains(&mod_path) {
                continue;
            }

            if self
                .module_hooks
                .get(&mod_path)
                .is_some_and(|hooks| hooks.is_empty())
            {
                self.emit_zero_hook_warning(world, Some(&eid), &mod_path);
                continue;
            }

            if !self.has_hook(&mod_path, "init") {
                continue;
            }

            any_ran = true;
            let mut host = ActiveHost {
                world: world as *mut World,
                active_stream: format!("script:{eid}:init"),
                active_entity: Some(eid.clone()),
                active_module: Some(mod_path.clone()),
                batch_errors: 0,
            };
            self.reset_fuel();
            let res = {
                let _guard = HostGuard::enter(&mut host);
                self.context.with(|ctx| -> Result<(), String> {
                    let f: Function = ctx
                        .globals()
                        .get("__zulvox_callInit")
                        .map_err(|e| format_js_exception(&ctx, e))?;
                    f.call::<(&str, &str, &str), ()>((
                        mod_path.as_str(),
                        eid.as_str(),
                        props_json.as_str(),
                    ))
                    .map_err(|e| format_js_exception(&ctx, e))
                })
            };
            let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
            self.disarm_fuel();

            if timed_out {
                self.record_error(
                    world,
                    Some(eid),
                    &mod_path,
                    "init",
                    format!(
                        "exceeded interrupt budget ({})",
                        self.config.call_interrupt_budget
                    ),
                );
            } else if let Err(msg) = res {
                self.record_error(world, Some(eid), &mod_path, "init", msg);
            }
        }
        self.scratch_pending = pending;
        any_ran
    }

    fn has_hook(&self, mod_path: &str, hook: &str) -> bool {
        if let Some(hooks) = self.module_hooks.get(mod_path) {
            return hooks.has(hook);
        }
        self.context.with(|ctx| {
            let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_hasHook") else {
                return false;
            };
            f.call::<(&str, &str), bool>((mod_path, hook))
                .unwrap_or(false)
        })
    }

    fn invoke_hook<F>(
        &mut self,
        world: &mut World,
        entity_id: &str,
        mod_path: &str,
        hook: &str,
        stream: String,
        call: F,
    ) where
        F: FnOnce(&Ctx<'_>) -> Result<(), String>,
    {
        if world.script_disabled_modules.contains(mod_path) {
            return;
        }
        let mut host = ActiveHost {
            world: world as *mut World,
            active_stream: stream,
            active_entity: Some(entity_id.to_string()),
            active_module: Some(mod_path.to_string()),
            batch_errors: 0,
        };
        self.reset_fuel();
        let res = {
            let _guard = HostGuard::enter(&mut host);
            self.context.with(|ctx| call(&ctx))
        };
        let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
        self.disarm_fuel();
        self.last_tick_calls += 1;
        self.last_tick_vm_calls += 1;

        if timed_out {
            self.record_error(
                world,
                Some(entity_id.to_string()),
                mod_path,
                hook,
                format!(
                    "exceeded interrupt budget ({})",
                    self.config.call_interrupt_budget
                ),
            );
        } else if let Err(msg) = res {
            self.record_error(world, Some(entity_id.to_string()), mod_path, hook, msg);
        }
    }

    fn entity_script_info(world: &World, id: &str) -> Option<(String, String)> {
        let ent = world.entities.get(id)?;
        if !ent.alive {
            return None;
        }
        match ent.components.get("script") {
            Some(Component::Script(sc)) => Some((
                normalize_module_name(&sc.module),
                if sc.props.is_empty() {
                    String::new()
                } else {
                    serde_json::to_string(&sc.props).unwrap_or_default()
                },
            )),
            _ => None,
        }
    }

    fn entity_runs_while_paused(world: &World, id: &str) -> bool {
        let Some(ent) = world.entities.get(id) else {
            return false;
        };
        if !ent.alive {
            return false;
        }
        matches!(
            ent.components.get("script"),
            Some(Component::Script(sc)) if sc.run_while_paused
        )
    }

    fn rollback_staged_modules(&mut self) {
        let staged = std::mem::take(&mut self.staged_modules);
        if staged.is_empty() {
            return;
        }
        let _ = self.context.with(|ctx| -> rquickjs::Result<()> {
            if let Ok(mods) = ctx.globals().get::<_, Object>("__zulvox_modules") {
                for rel in &staged {
                    let _ = mods.remove(rel.as_str());
                }
            }
            Ok(())
        });
        for rel in staged {
            self.module_versions.remove(&rel);
            self.module_sources.remove(&rel);
            self.loaded_modules.remove(&rel);
            self.module_hooks.remove(&rel);
        }
    }

    fn restore_states_json(&self, raw: &str) {
        self.context.with(|ctx| {
            if let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_resetStates") {
                let _ = f.call::<(&str,), ()>((raw,));
            }
        });
    }
}

impl ScriptEngine for QuickJsScriptEngine {
    fn init_world(&mut self, world: &mut World) -> Result<(), String> {
        self.staged_modules.clear();
        let did_init = self.ensure_entities_initialized(world);
        self.flush_pending_module_warnings(world);
        if did_init {
            self.sync_states_to_world(world);
        }
        Ok(())
    }

    fn seed_preloaded_sources(&mut self, sources: &BTreeMap<String, String>) {
        if sources.is_empty() {
            return;
        }
        if let Ok(mut cache) = self.prepared_cache.lock() {
            for (k, v) in sources {
                let rel = normalize_module_name(k);
                if is_safe_rel_path(&rel) {
                    let changed = cache
                        .raw_sources
                        .get(&rel)
                        .is_none_or(|existing| existing != v);
                    if changed {
                        cache.raw_sources.insert(rel.clone(), v.clone());
                        cache.compiled.remove(&rel);
                    }
                }
            }
        }
    }

    fn preload_scene_scripts(&mut self, scenes: &[&SceneDocument]) -> Result<(), String> {
        let mut visited = BTreeSet::new();
        for scene in scenes {
            for ent in &scene.entities {
                if let Some(Component::Script(sc)) = ent.components.get("script") {
                    self.preload_module_tree_best_effort(&sc.module, &mut visited);
                }
            }
        }
        Ok(())
    }

    fn prepare_scene_modules(
        &mut self,
        world: &World,
        target_scene: &SceneDocument,
    ) -> Result<(), String> {
        self.staged_modules.clear();
        let mut required: BTreeMap<String, String> = BTreeMap::new();
        for ent in &target_scene.entities {
            if let Some(Component::Script(sc)) = ent.components.get("script") {
                let rel = normalize_module_name(&sc.module);
                required.entry(rel).or_insert_with(|| ent.id.clone());
            }
        }
        for (id, ent) in &world.entities {
            if ent.alive
                && ent.persistent
                && let Some(Component::Script(sc)) = ent.components.get("script")
            {
                let rel = normalize_module_name(&sc.module);
                required.entry(rel).or_insert_with(|| id.clone());
            }
        }

        let mut visited_deps = BTreeSet::new();
        let mut compiled_sources: Vec<(String, String, String)> = Vec::new();
        for (mod_path, eid) in required {
            if self.loaded_modules.contains(&mod_path) {
                continue;
            }
            let src = self.load_module_source(&mod_path).map_err(|e| {
                format!(
                    "scene '{}' entity '{eid}' module '{mod_path}': {e}",
                    target_scene.meta.name
                )
            })?;
            self.get_or_transpile_prepared(&mod_path, &src)
                .map_err(|errs| {
                    format!(
                        "scene '{}' entity '{eid}' module '{mod_path}': {}",
                        target_scene.meta.name,
                        errs.join("; ")
                    )
                })?;
            self.preload_module_tree_best_effort(&mod_path, &mut visited_deps);
            compiled_sources.push((mod_path, eid, src));
        }

        for (mod_path, eid, src) in compiled_sources {
            if let Err(errs) = self.compile_and_install_module(&mod_path, &src) {
                self.rollback_staged_modules();
                return Err(format!(
                    "scene '{}' entity '{eid}' module '{mod_path}': {}",
                    target_scene.meta.name,
                    errs.join("; ")
                ));
            }
            self.staged_modules.push(mod_path);
        }
        Ok(())
    }

    fn init_transition_world(&mut self, world: &mut World) -> Result<(), String> {
        let prev_states_json = self.context.with(|ctx| -> String {
            ctx.globals()
                .get::<_, Function>("__zulvox_getStatesJson")
                .ok()
                .and_then(|f| f.call::<(), String>(()).ok())
                .unwrap_or_else(|| "{}".to_string())
        });
        let prev_total_errors = self.total_errors;
        let prev_warnings_len = self.warnings.len();
        self.push_world_states_to_js(world);

        let paused_only = world.clock.simulation_paused;
        let mut pending: Vec<(String, String, String)> = Vec::new();
        for (id, ent) in &world.entities {
            if !ent.alive || world.script_initialized.contains(id) {
                continue;
            }
            if let Some(Component::Script(sc)) = ent.components.get("script") {
                if paused_only && !sc.run_while_paused {
                    continue;
                }
                let rel = normalize_module_name(&sc.module);
                let props = if sc.props.is_empty() {
                    String::new()
                } else {
                    serde_json::to_string(&sc.props).unwrap_or_default()
                };
                pending.push((id.clone(), rel, props));
            }
        }

        let mut any_ran = false;
        for (eid, mod_path, props_json) in pending {
            if !self.loaded_modules.contains(&mod_path) {
                let load_res = self.load_module_source(&mod_path).and_then(|src| {
                    self.compile_and_install_module(&mod_path, &src)
                        .map_err(|errs| errs.join("; "))
                });
                if let Err(err_msg) = load_res {
                    self.restore_states_json(&prev_states_json);
                    self.rollback_staged_modules();
                    self.total_errors = prev_total_errors;
                    self.warnings.truncate(prev_warnings_len);
                    return Err(format!(
                        "scene '{}' entity '{eid}' module '{mod_path}' load failed: {err_msg}",
                        world.scene.meta.name
                    ));
                }
                self.staged_modules.push(mod_path.clone());
            }

            if world.script_disabled_modules.contains(&mod_path) {
                self.restore_states_json(&prev_states_json);
                self.rollback_staged_modules();
                self.total_errors = prev_total_errors;
                self.warnings.truncate(prev_warnings_len);
                return Err(format!(
                    "scene '{}' entity '{eid}' module '{mod_path}' is disabled",
                    world.scene.meta.name
                ));
            }

            if let Some(ent) = world.entities.get(&eid)
                && !ent.script_state.is_empty()
            {
                let st_json = serde_json::to_string(&ent.script_state).unwrap_or_default();
                self.context.with(|ctx| {
                    if let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_setStateJson") {
                        let _ = f.call::<(&str, &str), ()>((eid.as_str(), st_json.as_str()));
                    }
                });
            }

            world.script_initialized.insert(eid.clone());

            if self
                .module_hooks
                .get(&mod_path)
                .is_some_and(|hooks| hooks.is_empty())
            {
                self.emit_zero_hook_warning(world, Some(&eid), &mod_path);
                continue;
            }

            if !self.has_hook(&mod_path, "init") {
                continue;
            }

            any_ran = true;
            let mut host = ActiveHost {
                world: world as *mut World,
                active_stream: format!("script:{eid}:init"),
                active_entity: Some(eid.clone()),
                active_module: Some(mod_path.clone()),
                batch_errors: 0,
            };
            self.reset_fuel();
            let res = {
                let _guard = HostGuard::enter(&mut host);
                self.context.with(|ctx| -> Result<(), String> {
                    let f: Function = ctx
                        .globals()
                        .get("__zulvox_callInit")
                        .map_err(|e| format_js_exception(&ctx, e))?;
                    f.call::<(&str, &str, &str), ()>((
                        mod_path.as_str(),
                        eid.as_str(),
                        props_json.as_str(),
                    ))
                    .map_err(|e| format_js_exception(&ctx, e))
                })
            };
            let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
            self.disarm_fuel();

            if timed_out {
                self.restore_states_json(&prev_states_json);
                self.rollback_staged_modules();
                self.total_errors = prev_total_errors;
                self.warnings.truncate(prev_warnings_len);
                return Err(format!(
                    "scene '{}' entity '{eid}' module '{mod_path}' init exceeded interrupt budget ({})",
                    world.scene.meta.name, self.config.call_interrupt_budget
                ));
            }
            if let Err(msg) = res {
                self.restore_states_json(&prev_states_json);
                self.rollback_staged_modules();
                self.total_errors = prev_total_errors;
                self.warnings.truncate(prev_warnings_len);
                return Err(format!(
                    "scene '{}' entity '{eid}' module '{mod_path}' init failed: {msg}",
                    world.scene.meta.name
                ));
            }
        }

        if any_ran {
            self.sync_states_to_world(world);
        }
        self.flush_pending_module_warnings(world);
        self.staged_modules.clear();
        Ok(())
    }

    fn step_scripts(&mut self, world: &mut World, dt: f32, tick_events: &[SimEvent]) {
        self.last_tick_calls = 0;
        self.last_tick_vm_calls = 0;
        self.last_tick_state_bytes_copied = 0;
        self.last_tick_dirty_state_entities = 0;
        let paused_only = world.clock.simulation_paused;
        let mut cursor = world.latest_event_seq();
        let did_init = self.ensure_entities_initialized(world);
        self.flush_pending_module_warnings(world);

        // Group alive scripted entities deterministically by (module_path, entity_id) using scratch buffer.
        let mut instances = std::mem::take(&mut self.scratch_instances);
        instances.clear();
        for (id, ent) in &world.entities {
            if !ent.alive {
                continue;
            }
            if let Some(Component::Script(sc)) = ent.components.get("script") {
                if paused_only && !sc.run_while_paused {
                    continue;
                }
                let rel = normalize_module_name(&sc.module);
                let props_json = if sc.props.is_empty() {
                    String::new()
                } else {
                    serde_json::to_string(&sc.props).unwrap_or_default()
                };
                instances.push((rel, id.clone(), props_json));
            }
        }
        instances.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Pack all update / updateAll module groups into a single QuickJS crossing.
        let mut batch_mods = std::mem::take(&mut self.scratch_batch_mods);
        let mut batch_kinds = std::mem::take(&mut self.scratch_batch_kinds);
        let mut batch_counts = std::mem::take(&mut self.scratch_batch_counts);
        let mut batch_ids = std::mem::take(&mut self.scratch_batch_ids);
        let mut batch_props = std::mem::take(&mut self.scratch_batch_props);
        batch_mods.clear();
        batch_kinds.clear();
        batch_counts.clear();
        batch_ids.clear();
        batch_props.clear();

        let mut group_start = 0usize;
        while group_start < instances.len() {
            let mod_path = instances[group_start].0.as_str();
            let mut group_end = group_start + 1;
            while group_end < instances.len() && instances[group_end].0 == mod_path {
                group_end += 1;
            }
            let group = &instances[group_start..group_end];
            group_start = group_end;

            if world.script_disabled_modules.contains(mod_path) {
                continue;
            }
            let kind = if self.has_hook(mod_path, "updateAll") {
                Some(1u32)
            } else if self.has_hook(mod_path, "update") {
                Some(0u32)
            } else {
                None
            };
            if let Some(k) = kind {
                batch_mods.push(mod_path.to_string());
                batch_kinds.push(k);
                batch_counts.push(group.len() as u32);
                for (_, eid, props_json) in group {
                    batch_ids.push(eid.clone());
                    batch_props.push(props_json.clone());
                }
            }
        }

        let any_event_hooks = self
            .module_hooks
            .values()
            .any(|h| h.has("onTrigger") || h.has("onCollision") || h.has("onEvent"));
        let drain_in_batch = !any_event_hooks && tick_events.is_empty();
        let mut drained_in_batch = false;

        if !batch_mods.is_empty() {
            let time_nums = [
                f64::from(dt),
                world.clock.tick as f64,
                world.clock.tick_rate as f64,
                world.clock.fixed_dt,
                world.clock.sim_time,
                f64::from(world.clock.time_scale),
            ];
            let mut flags = u32::from(world.simulation_paused());
            if drain_in_batch {
                flags |= 2;
            }
            let mut start_group: usize = 0;
            while start_group < batch_mods.len() {
                let meta = [flags, start_group as u32];
                let mut host = ActiveHost {
                    world: world as *mut World,
                    active_stream: String::new(),
                    active_entity: None,
                    active_module: None,
                    batch_errors: 0,
                };
                self.reset_fuel();
                let res = {
                    let _guard = HostGuard::enter(&mut host);
                    self.context.with(|ctx| -> Result<String, String> {
                        let f: Function = ctx
                            .globals()
                            .get("__zulvox_runUpdatePhase")
                            .map_err(|e| format_js_exception(&ctx, e))?;
                        f.call::<(
                            &[String],
                            &[u32],
                            &[u32],
                            &[String],
                            &[String],
                            &[f64],
                            &[u32],
                        ), String>((
                            batch_mods.as_slice(),
                            batch_kinds.as_slice(),
                            batch_counts.as_slice(),
                            batch_ids.as_slice(),
                            batch_props.as_slice(),
                            &time_nums,
                            &meta,
                        ))
                        .map_err(|e| format_js_exception(&ctx, e))
                    })
                };
                let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
                self.disarm_fuel();
                self.last_tick_vm_calls += 1;
                self.total_errors += host.batch_errors;

                if timed_out {
                    let (bad_group, bad_mod, bad_id, partial_calls) = self.context.with(|ctx| {
                        let g: u32 = ctx.globals().get("__zulvox_activeGroupIdx").unwrap_or(0);
                        let m: String = ctx.globals().get("__zulvox_activeMod").unwrap_or_default();
                        let id: String = ctx.globals().get("__zulvox_activeId").unwrap_or_default();
                        let lc: u64 = ctx.globals().get("__zulvox_logicalCalls").unwrap_or(0);
                        let _ = ctx.globals().set("__zulvox_activeMod", "");
                        let _ = ctx.globals().set("__zulvox_activeId", "");
                        let _ = ctx.globals().set("__zulvox_activeStream", "");
                        (g as usize, m, id, lc)
                    });
                    self.last_tick_calls += partial_calls;
                    let hook_name = if batch_kinds.get(bad_group).copied() == Some(1) {
                        "updateAll"
                    } else {
                        "update"
                    };
                    self.record_error(
                        world,
                        (!bad_id.is_empty()).then_some(bad_id),
                        &bad_mod,
                        hook_name,
                        format!(
                            "exceeded interrupt budget ({})",
                            self.config.call_interrupt_budget
                        ),
                    );
                    start_group = bad_group + 1;
                    while start_group < batch_mods.len()
                        && world
                            .script_disabled_modules
                            .contains(&batch_mods[start_group])
                    {
                        start_group += 1;
                    }
                    continue;
                }

                match res {
                    Ok(payload) => {
                        if drain_in_batch {
                            let mut parts = payload.splitn(3, '\n');
                            let calls_str = parts.next().unwrap_or("0");
                            let muts_str = parts.next().unwrap_or("[]");
                            let dirty_str = parts.next().unwrap_or("");
                            self.last_tick_calls += calls_str.parse::<u64>().unwrap_or(0);
                            self.apply_module_mutations_json(world, muts_str);
                            self.apply_dirty_states_json(world, dirty_str);
                            drained_in_batch = true;
                        } else {
                            self.last_tick_calls += payload.parse::<u64>().unwrap_or(0);
                        }
                    }
                    Err(msg) => {
                        let (bad_group, bad_mod, bad_id, partial_calls) =
                            self.context.with(|ctx| {
                                let g: u32 =
                                    ctx.globals().get("__zulvox_activeGroupIdx").unwrap_or(0);
                                let m: String =
                                    ctx.globals().get("__zulvox_activeMod").unwrap_or_default();
                                let id: String =
                                    ctx.globals().get("__zulvox_activeId").unwrap_or_default();
                                let lc: u64 =
                                    ctx.globals().get("__zulvox_logicalCalls").unwrap_or(0);
                                (g as usize, m, id, lc)
                            });
                        self.last_tick_calls += partial_calls;
                        self.record_error(
                            world,
                            (!bad_id.is_empty()).then_some(bad_id),
                            &bad_mod,
                            "update",
                            msg,
                        );
                        start_group = bad_group + 1;
                        continue;
                    }
                }
                break;
            }
        }
        batch_mods.clear();
        batch_kinds.clear();
        batch_counts.clear();
        batch_ids.clear();
        batch_props.clear();
        self.scratch_batch_mods = batch_mods;
        self.scratch_batch_kinds = batch_kinds;
        self.scratch_batch_counts = batch_counts;
        self.scratch_batch_ids = batch_ids;
        self.scratch_batch_props = batch_props;

        // Event delivery loop (up to 4 passes for events emitted by scripts this tick).
        let mut wave = std::mem::take(&mut self.scratch_wave);
        wave.clear();
        wave.extend_from_slice(tick_events);
        let emitted_during_update = world.events_since(cursor, None, 256);
        if !emitted_during_update.is_empty() {
            wave.extend(emitted_during_update);
        }
        cursor = world.latest_event_seq();
        if !wave.is_empty() && any_event_hooks {
            let mut ev_mods = std::mem::take(&mut self.scratch_ev_mods);
            let mut ev_ids = std::mem::take(&mut self.scratch_ev_ids);
            let mut ev_props = std::mem::take(&mut self.scratch_ev_props);
            for pass in 0..4 {
                if wave.is_empty() {
                    break;
                }
                for ev in &wave {
                    // Trigger & collision callbacks
                    if let (Some(src), Some(tgt)) = (&ev.source, &ev.target) {
                        if ev.name == "trigger-enter" || ev.name == "trigger-exit" {
                            let phase = if ev.name == "trigger-enter" {
                                "enter"
                            } else {
                                "exit"
                            };
                            for (self_id, other_id) in [(src, tgt), (tgt, src)] {
                                if (!paused_only || Self::entity_runs_while_paused(world, self_id))
                                    && let Some((mod_path, props_json)) =
                                        Self::entity_script_info(world, self_id)
                                    && !world.script_disabled_modules.contains(&mod_path)
                                    && self.has_hook(&mod_path, "onTrigger")
                                {
                                    self.invoke_hook(
                                        world,
                                        self_id,
                                        &mod_path,
                                        "onTrigger",
                                        format!("script:{self_id}:trigger"),
                                        |ctx| {
                                            let f: Function = ctx
                                                .globals()
                                                .get("__zulvox_callTrigger")
                                                .map_err(|e| format_js_exception(ctx, e))?;
                                            f.call::<(&str, &str, &str, &str, &str), ()>((
                                                mod_path.as_str(),
                                                self_id.as_str(),
                                                props_json.as_str(),
                                                other_id.as_str(),
                                                phase,
                                            ))
                                            .map_err(|e| format_js_exception(ctx, e))
                                        },
                                    );
                                }
                            }
                        } else if ev.name == "contact-start" || ev.name == "contact-end" {
                            let phase = if ev.name == "contact-start" {
                                "start"
                            } else {
                                "end"
                            };
                            for (self_id, other_id) in [(src, tgt), (tgt, src)] {
                                if (!paused_only || Self::entity_runs_while_paused(world, self_id))
                                    && let Some((mod_path, props_json)) =
                                        Self::entity_script_info(world, self_id)
                                    && !world.script_disabled_modules.contains(&mod_path)
                                    && self.has_hook(&mod_path, "onCollision")
                                {
                                    self.invoke_hook(
                                        world,
                                        self_id,
                                        &mod_path,
                                        "onCollision",
                                        format!("script:{self_id}:collision"),
                                        |ctx| {
                                            let f: Function = ctx
                                                .globals()
                                                .get("__zulvox_callCollision")
                                                .map_err(|e| format_js_exception(ctx, e))?;
                                            f.call::<(&str, &str, &str, &str, &str), ()>((
                                                mod_path.as_str(),
                                                self_id.as_str(),
                                                props_json.as_str(),
                                                other_id.as_str(),
                                                phase,
                                            ))
                                            .map_err(|e| format_js_exception(ctx, e))
                                        },
                                    );
                                }
                            }
                        }
                    }

                    // onEvent delivery: O(1) targeted emitTo vs batched broadcast.
                    if ev.targeted {
                        if let Some(ref target_id) = ev.target
                            && (!paused_only || Self::entity_runs_while_paused(world, target_id))
                            && let Some((mod_path, props_json)) =
                                Self::entity_script_info(world, target_id)
                            && !world.script_disabled_modules.contains(&mod_path)
                            && self.has_hook(&mod_path, "onEvent")
                        {
                            let ev_json =
                                serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_string());
                            self.invoke_hook(
                                world,
                                target_id,
                                &mod_path,
                                "onEvent",
                                format!("script:{target_id}:event:{pass}"),
                                |ctx| {
                                    let f: Function = ctx
                                        .globals()
                                        .get("__zulvox_callEvent")
                                        .map_err(|e| format_js_exception(ctx, e))?;
                                    f.call::<(&str, &str, &str, &str), ()>((
                                        mod_path.as_str(),
                                        target_id.as_str(),
                                        props_json.as_str(),
                                        ev_json.as_str(),
                                    ))
                                    .map_err(|e| format_js_exception(ctx, e))
                                },
                            );
                        }
                    } else {
                        ev_mods.clear();
                        ev_ids.clear();
                        ev_props.clear();
                        let mut gs = 0usize;
                        while gs < instances.len() {
                            let mod_path = instances[gs].0.as_str();
                            let mut ge = gs + 1;
                            while ge < instances.len() && instances[ge].0 == mod_path {
                                ge += 1;
                            }
                            let group = &instances[gs..ge];
                            gs = ge;
                            if world.script_disabled_modules.contains(mod_path)
                                || !self.has_hook(mod_path, "onEvent")
                            {
                                continue;
                            }
                            for (_, eid, props_json) in group {
                                ev_mods.push(mod_path.to_string());
                                ev_ids.push(eid.clone());
                                ev_props.push(props_json.clone());
                            }
                        }
                        if !ev_ids.is_empty() {
                            let ev_json =
                                serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_string());
                            let mut start_idx = 0usize;
                            while start_idx < ev_ids.len() {
                                let mut host = ActiveHost {
                                    world: world as *mut World,
                                    active_stream: String::new(),
                                    active_entity: None,
                                    active_module: None,
                                    batch_errors: 0,
                                };
                                self.reset_fuel();
                                let res = {
                                    let _guard = HostGuard::enter(&mut host);
                                    self.context.with(|ctx| -> Result<u64, String> {
                                        let f: Function = ctx
                                            .globals()
                                            .get("__zulvox_callEventBatch")
                                            .map_err(|e| format_js_exception(&ctx, e))?;
                                        f.call::<(&[String], &[String], &[String], &str, u32), u64>(
                                            (
                                                ev_mods.as_slice(),
                                                ev_ids.as_slice(),
                                                ev_props.as_slice(),
                                                ev_json.as_str(),
                                                start_idx as u32,
                                            ),
                                        )
                                        .map_err(|e| format_js_exception(&ctx, e))
                                    })
                                };
                                let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
                                self.disarm_fuel();
                                self.last_tick_vm_calls += 1;
                                self.total_errors += host.batch_errors;

                                if timed_out {
                                    let (bad_idx, bad_mod, bad_id, partial_calls) =
                                        self.context.with(|ctx| {
                                            let g: u32 = ctx
                                                .globals()
                                                .get("__zulvox_activeGroupIdx")
                                                .unwrap_or(0);
                                            let m: String = ctx
                                                .globals()
                                                .get("__zulvox_activeMod")
                                                .unwrap_or_default();
                                            let id: String = ctx
                                                .globals()
                                                .get("__zulvox_activeId")
                                                .unwrap_or_default();
                                            let lc: u64 = ctx
                                                .globals()
                                                .get("__zulvox_logicalCalls")
                                                .unwrap_or(0);
                                            let _ = ctx.globals().set("__zulvox_activeMod", "");
                                            let _ = ctx.globals().set("__zulvox_activeId", "");
                                            let _ = ctx.globals().set("__zulvox_activeStream", "");
                                            (g as usize, m, id, lc)
                                        });
                                    self.last_tick_calls += partial_calls;
                                    self.record_error(
                                        world,
                                        (!bad_id.is_empty()).then_some(bad_id),
                                        &bad_mod,
                                        "onEvent",
                                        format!(
                                            "exceeded interrupt budget ({})",
                                            self.config.call_interrupt_budget
                                        ),
                                    );
                                    start_idx = bad_idx + 1;
                                    while start_idx < ev_ids.len()
                                        && world
                                            .script_disabled_modules
                                            .contains(&ev_mods[start_idx])
                                    {
                                        start_idx += 1;
                                    }
                                    continue;
                                }
                                match res {
                                    Ok(calls) => self.last_tick_calls += calls,
                                    Err(msg) => {
                                        let (bad_idx, bad_mod, bad_id, partial_calls) =
                                            self.context.with(|ctx| {
                                                let g: u32 = ctx
                                                    .globals()
                                                    .get("__zulvox_activeGroupIdx")
                                                    .unwrap_or(0);
                                                let m: String = ctx
                                                    .globals()
                                                    .get("__zulvox_activeMod")
                                                    .unwrap_or_default();
                                                let id: String = ctx
                                                    .globals()
                                                    .get("__zulvox_activeId")
                                                    .unwrap_or_default();
                                                let lc: u64 = ctx
                                                    .globals()
                                                    .get("__zulvox_logicalCalls")
                                                    .unwrap_or(0);
                                                (g as usize, m, id, lc)
                                            });
                                        self.last_tick_calls += partial_calls;
                                        self.record_error(
                                            world,
                                            (!bad_id.is_empty()).then_some(bad_id),
                                            &bad_mod,
                                            "onEvent",
                                            msg,
                                        );
                                        start_idx = bad_idx + 1;
                                        continue;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                wave = world.events_since(cursor, None, 256);
                cursor = world.latest_event_seq();
            }
            ev_mods.clear();
            ev_ids.clear();
            ev_props.clear();
            self.scratch_ev_mods = ev_mods;
            self.scratch_ev_ids = ev_ids;
            self.scratch_ev_props = ev_props;
        }
        wave.clear();
        self.scratch_wave = wave;
        instances.clear();
        self.scratch_instances = instances;

        // Sync dirty JS states back to EntityState.script_state for deterministic digests & snapshots.
        if !drained_in_batch && (did_init || self.last_tick_calls > 0) {
            self.sync_states_to_world(world);
        }
        if !drained_in_batch {
            self.check_runtime_module_mutations(world);
        }

        // Throttle QuickJS GC to avoid full heap sweep overhead on every simulation tick.
        self.ticks_since_gc += 1;
        let mem_used = self.runtime.memory_usage().malloc_size as usize;
        let mem_threshold = (self.config.memory_limit_bytes / 2).max(1);
        if self.ticks_since_gc >= GC_TICK_INTERVAL || mem_used >= mem_threshold {
            self.runtime.run_gc();
            self.ticks_since_gc = 0;
        }
    }

    fn on_entity_despawned(&mut self, _world: &mut World, entity_id: &str) {
        self.context.with(|ctx| {
            if let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_deleteState") {
                let _ = f.call::<(String,), ()>((entity_id.to_string(),));
            }
        });
    }

    fn reload_module(
        &mut self,
        world: &mut World,
        module_path: &str,
        new_source: Option<&str>,
    ) -> ScriptReloadResult {
        let rel = normalize_module_name(module_path);
        let source = match new_source {
            Some(s) => {
                if let Ok(mut cache) = self.prepared_cache.lock() {
                    cache.raw_sources.insert(rel.clone(), s.to_string());
                    cache.compiled.remove(&rel);
                }
                s.to_string()
            }
            None => match self.load_module_source_uncached(&rel) {
                Ok(s) => {
                    if let Ok(mut cache) = self.prepared_cache.lock() {
                        cache.compiled.remove(&rel);
                    }
                    s
                }
                Err(e) => {
                    return ScriptReloadResult {
                        ok: false,
                        module: rel,
                        reloaded_entities: Vec::new(),
                        preserved_state_count: 0,
                        errors: vec![e],
                    };
                }
            },
        };

        if let Err(errors) = self.compile_and_install_module(&rel, &source) {
            return ScriptReloadResult {
                ok: false,
                module: rel,
                reloaded_entities: Vec::new(),
                preserved_state_count: 0,
                errors,
            };
        }

        self.flush_pending_module_warnings(world);
        world.script_disabled_modules.remove(&rel);
        let reloaded_entities: Vec<String> = world
            .entities
            .iter()
            .filter_map(|(id, ent)| match ent.components.get("script") {
                Some(Component::Script(sc))
                    if ent.alive && normalize_module_name(&sc.module) == rel =>
                {
                    Some(id.clone())
                }
                _ => None,
            })
            .collect();
        let preserved_state_count = reloaded_entities
            .iter()
            .filter(|id| {
                world
                    .entities
                    .get(*id)
                    .is_some_and(|e| !e.script_state.is_empty())
            })
            .count();

        if self
            .module_hooks
            .get(&rel)
            .is_some_and(|hooks| hooks.is_empty())
        {
            if reloaded_entities.is_empty() {
                self.emit_zero_hook_warning(world, None, &rel);
            } else {
                for eid in &reloaded_entities {
                    self.emit_zero_hook_warning(world, Some(eid), &rel);
                }
            }
        }

        ScriptReloadResult {
            ok: true,
            module: rel,
            reloaded_entities,
            preserved_state_count,
            errors: Vec::new(),
        }
    }

    fn on_world_restored(&mut self, world: &mut World) -> Result<(), String> {
        let mut required_modules: BTreeSet<String> = BTreeSet::new();
        for ent in &world.scene.entities {
            if let Some(Component::Script(sc)) = ent.components.get("script") {
                required_modules.insert(normalize_module_name(&sc.module));
            }
        }
        for ent in world.entities.values() {
            if ent.alive
                && let Some(Component::Script(sc)) = ent.components.get("script")
            {
                required_modules.insert(normalize_module_name(&sc.module));
            }
        }

        let mut sources_to_eval: Vec<(String, String)> = Vec::with_capacity(required_modules.len());
        for mod_path in &required_modules {
            let src = if let Some(s) = self.module_sources.get(mod_path) {
                s.clone()
            } else {
                let loaded = self.load_module_source(mod_path)?;
                self.get_or_transpile_prepared(mod_path, &loaded)
                    .map_err(|errs| errs.join("; "))?;
                loaded
            };
            sources_to_eval.push((mod_path.clone(), src));
        }

        let new_context = Context::full(&self.runtime)
            .map_err(|e| format!("failed to recreate QuickJS context: {e}"))?;
        new_context
            .with(|ctx| install_host_bindings(&ctx))
            .map_err(|e| format!("failed to reinstall Zulvox JS bindings: {e}"))?;

        let mut new_loaded = BTreeSet::new();
        let mut new_hooks = BTreeMap::new();
        let mut new_versions = BTreeMap::new();
        let mut new_sources = BTreeMap::new();

        for (mod_path, src) in sources_to_eval {
            let next_ver = self.module_versions.get(&mod_path).copied().unwrap_or(0) + 1;
            let (hooks_mask, _) = self
                .compile_module_into_context(&new_context, &mod_path, &src, next_ver)
                .map_err(|errs| {
                    format!(
                        "failed to re-evaluate module '{mod_path}' on restore: {}",
                        errs.join("; ")
                    )
                })?;
            new_versions.insert(mod_path.clone(), next_ver);
            new_sources.insert(mod_path.clone(), src);
            new_loaded.insert(mod_path.clone());
            new_hooks.insert(mod_path, ModuleHooks(hooks_mask));
        }

        self.context = new_context;
        self.loaded_modules = new_loaded;
        self.module_hooks = new_hooks;
        for (mod_path, ver) in new_versions {
            self.module_versions.insert(mod_path, ver);
        }
        for (mod_path, src) in new_sources {
            self.module_sources.insert(mod_path, src);
        }
        self.staged_modules.clear();
        self.ticks_since_gc = 0;

        self.push_world_states_to_js(world);
        Ok(())
    }

    fn on_world_reset(&mut self, world: &mut World) -> Result<(), String> {
        let mut instances: Vec<(String, String, String)> = Vec::new();
        for (id, ent) in &world.entities {
            if !ent.alive {
                continue;
            }
            if let Some(Component::Script(sc)) = ent.components.get("script") {
                let rel = normalize_module_name(&sc.module);
                let props_json = if sc.props.is_empty() {
                    String::new()
                } else {
                    serde_json::to_string(&sc.props).unwrap_or_default()
                };
                instances.push((rel, id.clone(), props_json));
            }
        }
        instances.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut any_ran = false;
        for (mod_path, eid, props_json) in instances {
            if world.script_disabled_modules.contains(&mod_path)
                || !self.has_hook(&mod_path, "onReset")
            {
                continue;
            }
            any_ran = true;
            self.invoke_hook(
                world,
                &eid,
                &mod_path,
                "onReset",
                format!("script:{eid}:reset"),
                |ctx| {
                    let f: Function = ctx
                        .globals()
                        .get("__zulvox_callReset")
                        .map_err(|e| format_js_exception(ctx, e))?;
                    f.call::<(&str, &str, &str), ()>((
                        mod_path.as_str(),
                        eid.as_str(),
                        props_json.as_str(),
                    ))
                    .map_err(|e| format_js_exception(ctx, e))
                },
            );
        }
        if any_ran {
            self.sync_states_to_world(world);
        }
        Ok(())
    }

    fn eval_debug(&mut self, world: &mut World, expr: &str) -> Result<String, String> {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return Err("empty expression".to_string());
        }
        let entities_json: JsonValue = world
            .entities
            .iter()
            .map(|(id, e)| {
                (
                    id.clone(),
                    json!({
                        "id": e.id,
                        "name": e.name,
                        "alive": e.alive,
                        "visible": e.visible,
                        "position": e.world_transform.position,
                        "rotation": e.world_transform.rotation,
                        "scale": e.world_transform.scale,
                        "components": e.components.keys().cloned().collect::<Vec<_>>(),
                    }),
                )
            })
            .collect::<serde_json::Map<String, JsonValue>>()
            .into();
        let goals_json =
            serde_json::to_string(&world.goals_reached).unwrap_or_else(|_| "[]".to_string());
        let ent_str = serde_json::to_string(&entities_json).unwrap_or_else(|_| "{}".to_string());
        let expr_str = serde_json::to_string(trimmed).map_err(|e| e.to_string())?;
        let tick = world.clock.tick;
        let time = world.clock.sim_time;
        let space = world.scene.meta.space.as_str().to_string();

        self.fuel_remaining
            .store(self.config.call_interrupt_budget, Ordering::SeqCst);
        let mut host = ActiveHost {
            world: world as *mut World,
            active_stream: "debug:repl".to_string(),
            active_entity: None,
            active_module: None,
            batch_errors: 0,
        };
        let _guard = HostGuard::enter(&mut host);
        self.context.with(|ctx| {
            let wrapper = format!(
                r#"(function() {{
                    const __ents = {ent_str};
                    const __ctx = {{
                        tick: {tick},
                        time: {time},
                        space: "{space}",
                        goals: {goals_json},
                        entities: __ents,
                        world: {{
                            entityCount: Object.keys(__ents).length,
                            entity: (id) => __ents[id] ?? null,
                            ids: () => Object.keys(__ents),
                        }},
                    }};
                    const __src = {expr_str};
                    const __fn = new Function("ctx", "return (" + __src + ");");
                    const __val = __fn(__ctx);
                    if (__val === undefined) return "undefined";
                    try {{
                        const __s = JSON.stringify(__val);
                        return __s === undefined ? String(__val) : __s;
                    }} catch (_) {{
                        return String(__val);
                    }}
                }})()"#
            );
            let val: Value = ctx
                .eval(wrapper)
                .map_err(|e| format_js_exception(&ctx, e))?;
            val.as_string()
                .and_then(|s| s.to_string().ok())
                .ok_or_else(|| "unexpected non-string REPL result".to_string())
        })
    }

    fn stats(&self) -> ScriptStats {
        let mem_used = self.runtime.memory_usage().malloc_size.max(0) as u64;
        let preloaded_modules_count = self
            .prepared_cache
            .lock()
            .map(|c| c.compiled.len())
            .unwrap_or(0);
        ScriptStats {
            loaded_modules: self.loaded_modules.iter().cloned().collect(),
            active_instances: self.loaded_modules.len(),
            disabled_modules: Vec::new(),
            last_tick_calls: self.last_tick_calls,
            total_errors: self.total_errors,
            last_tick_vm_calls: self.last_tick_vm_calls,
            last_tick_state_bytes_copied: self.last_tick_state_bytes_copied,
            total_state_bytes_copied: self.total_state_bytes_copied,
            last_tick_dirty_state_entities: self.last_tick_dirty_state_entities,
            js_heap_bytes: mem_used,
            js_memory_limit_bytes: self.config.memory_limit_bytes as u64,
            preloaded_modules_count,
        }
    }
}
