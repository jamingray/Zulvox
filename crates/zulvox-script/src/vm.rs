use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component as PathComponent, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rquickjs::loader::{ImportAttributes, Loader, Resolver};
use rquickjs::{
    Context, Ctx, Error as JsError, Function, Module, Object, Runtime, TypedArray, Value,
};
use serde_json::{Value as JsonValue, json};
use zulvox_contract::{
    Component, EntityDoc, GraphicsQualityPreset, GraphicsSettings, TransformDoc,
};
use zulvox_sim::{
    GraphicsCommand, ScriptEngine, ScriptLogEntry, ScriptReloadResult, ScriptRuntimeError,
    ScriptStats, SimEvent, World,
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

struct ZulvoxResolver {
    project_root: Option<PathBuf>,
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
        let Some(ref root) = self.project_root else {
            return Err(JsError::new_loading(name));
        };
        let full = root.join(&rel);
        let src = fs::read_to_string(&full).map_err(|_| JsError::new_loading(name))?;
        let out = transpile_ts(&rel, &src).map_err(|_| JsError::new_loading(name))?;
        Module::declare(ctx.clone(), rel, out.js_code)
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
                let p = e.transform.position;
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
) -> rquickjs::Result<TypedArray<'js, f32>> {
    let from = read_f32_arg(&from_val);
    let dir = read_f32_arg(&dir_val);
    let count = (from.len() / 3).min(dir.len() / 3);
    let ex_opt = if exclude.is_empty() {
        None
    } else {
        Some(exclude)
    };
    let dists = with_host(|_, w| {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let hit = w.raycast(
                [from[i * 3], from[i * 3 + 1], from[i * 3 + 2]],
                [dir[i * 3], dir[i * 3 + 1], dir[i * 3 + 2]],
                max_dist,
                ex_opt.as_deref(),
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
             exclude: String|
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
                    match w.raycast(from, dir, max_dist, ex) {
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
        Function::new(ctx.clone(), |id: String| -> rquickjs::Result<Vec<String>> {
            with_host(|_, w| w.overlaps(&id))
        })?,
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
            |opts_json: String| -> rquickjs::Result<String> {
                with_host(|_, w| {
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
                    w.spawn_entity(doc).unwrap_or_default()
                })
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
        "inputAxis",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<Vec<f32>> {
            with_host(|_, w| {
                let a = w.input.axis(&name);
                vec![a[0], a[1]]
            })
        })?,
    )?;
    host.set(
        "inputPressed",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.input.pressed(&name))
        })?,
    )?;
    host.set(
        "inputHeld",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.input.held(&name))
        })?,
    )?;
    host.set(
        "inputReleased",
        Function::new(ctx.clone(), |name: String| -> rquickjs::Result<bool> {
            with_host(|_, w| w.input.buttons_released.contains(&name))
        })?,
    )?;
    host.set(
        "inputAxisFor",
        Function::new(
            ctx.clone(),
            |player_index: u32, name: String| -> rquickjs::Result<Vec<f32>> {
                with_host(|_, w| {
                    let a = w.player_input(player_index.min(3) as u8).axis(&name);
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
                with_host(|_, w| w.player_input(player_index.min(3) as u8).pressed(&name))
            },
        )?,
    )?;
    host.set(
        "inputHeldFor",
        Function::new(
            ctx.clone(),
            |player_index: u32, name: String| -> rquickjs::Result<bool> {
                with_host(|_, w| w.player_input(player_index.min(3) as u8).held(&name))
            },
        )?,
    )?;
    host.set(
        "inputReleasedFor",
        Function::new(
            ctx.clone(),
            |player_index: u32, name: String| -> rquickjs::Result<bool> {
                with_host(|_, w| {
                    w.player_input(player_index.min(3) as u8)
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
  globalThis.__zulvox_states = Object.create(null);

  Math.random = function() { return host.random(); };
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
    host.log(level, msg, "");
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

  function makeEntity(id) {
    return {
      get id() { return id; },
      get name() { const d = entityData(id); return d ? d.name : ""; },
      get tags() { const d = entityData(id); return d ? d.tags : []; },
      get alive() { const d = entityData(id); return d ? !!d.alive : false; },
      get position() {
        const d = entityData(id);
        return d ? d.transform.position : [0, 0, 0];
      },
      set position(v) { host.entitySetPos(id, v[0], v[1], v[2]); },
      get rotation() {
        const d = entityData(id);
        return d ? d.transform.rotation : [0, 0, 0, 1];
      },
      set rotation(q) { host.entitySetRot(id, q[0], q[1], q[2], q[3]); },
      get scale() {
        const d = entityData(id);
        return d ? d.transform.scale : [1, 1, 1];
      },
      set scale(s) { host.entitySetScale(id, s[0], s[1], s[2]); },
      get visible() { const d = entityData(id); return d ? !!d.visible : false; },
      set visible(v) { host.entitySetVisible(id, !!v); },
      get linearVelocity() {
        const d = entityData(id);
        return d ? d.linearVelocity : [0, 0, 0];
      },
      get grounded() { const d = entityData(id); return d ? !!d.grounded : false; },
      get parent() { const d = entityData(id); return d ? (d.parent ?? null) : null; },
      hasTag(tag) {
        const d = entityData(id);
        return !!(d && d.tags.indexOf(tag) !== -1);
      },
      hasComponent(type) {
        const d = entityData(id);
        return !!(d && Object.prototype.hasOwnProperty.call(d.components, type));
      },
      component(type) {
        const d = entityData(id);
        return d && d.components[type] ? d.components[type] : null;
      },
      distanceTo(target) {
        const d = entityData(id);
        if (!d) return Infinity;
        const p = d.transform.position;
        let tp;
        if (Array.isArray(target)) {
          tp = target;
        } else {
          const td = entityData(unwrapId(target));
          if (!td) return Infinity;
          tp = td.transform.position;
        }
        const dx = p[0] - tp[0];
        const dy = p[1] - tp[1];
        const dz = p[2] - tp[2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
      },
      translate(delta) {
        const d = entityData(id);
        if (!d) return;
        const p = d.transform.position;
        host.entitySetPos(id, p[0] + delta[0], p[1] + delta[1], p[2] + delta[2]);
      },
      teleport(position, rotation) {
        return host.entityTeleport(id, JSON.stringify(position), rotation ? JSON.stringify(rotation) : "");
      },
      setVelocity(vel) { return host.entitySetVelocity(id, vel[0], vel[1], vel[2]); },
      applyImpulse(imp) { return host.entityApplyImpulse(id, imp[0], imp[1], imp[2]); },
      setColliderEnabled(enabled) { return host.setColliderEnabled(id, !!enabled); },
      setSensor(sensor) { return host.setSensor(id, !!sensor); },
      despawn() { return host.despawn(id); },
    };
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
      return host.worldRaycastMany(from, dir, dist, ex);
    },
    raycast(from, dir, maxDist, opts) {
      const dist = maxDist === undefined ? 100.0 : maxDist;
      const ex = opts && opts.exclude ? unwrapId(opts.exclude) : "";
      const raw = host.worldRaycastJson(JSON.stringify(from), JSON.stringify(dir), dist, ex);
      return raw ? JSON.parse(raw) : null;
    },
    overlaps(entity) {
      return host.worldOverlaps(unwrapId(entity)).map(makeEntity);
    },
    setColliderEnabled(entity, enabled) {
      return host.setColliderEnabled(unwrapId(entity), !!enabled);
    },
    setSensor(entity, sensor) {
      return host.setSensor(unwrapId(entity), !!sensor);
    },
    reachGoal(goalId, target) {
      return host.worldReachGoal(goalId, target ? unwrapId(target) : "");
    },
    get goalsReached() { return host.worldGoalsReached(); },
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
    player(index) { return makePlayerInput(index); },
  };

  const events = {
    emit(name, data) {
      host.eventEmit(name, data === undefined ? "" : JSON.stringify(data));
    },
    emitTo(target, name, data) {
      host.eventEmitTo(unwrapId(target), name, data === undefined ? "" : JSON.stringify(data));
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
    save() { host.graphicsSave(); },
    reset() { host.graphicsReset(); },
    openBuiltinOverlay() { host.graphicsOpenOverlay(); },
    closeBuiltinOverlay() { host.graphicsCloseOverlay(); },
  };

  const rng = {
    next() { return host.random(); },
  };

  function ensureState(id) {
    if (!Object.prototype.hasOwnProperty.call(globalThis.__zulvox_states, id)) {
      globalThis.__zulvox_states[id] = {};
    }
    return globalThis.__zulvox_states[id];
  }

  function makeCtx(id, propsJson) {
    const time = JSON.parse(host.timeJson());
    const props = propsJson ? JSON.parse(propsJson) : {};
    return {
      entity: makeEntity(id),
      world,
      input,
      events,
      graphics,
      time,
      rng,
      get state() { return ensureState(id); },
      set state(val) { globalThis.__zulvox_states[id] = val && typeof val === "object" ? val : {}; },
      props,
      log(msg, data) {
        host.log("info", String(msg), data === undefined ? "" : JSON.stringify(data));
      },
    };
  }

  globalThis.__zulvox_makeEntity = makeEntity;
  globalThis.__zulvox_makeCtx = makeCtx;
  globalThis.__zulvox_ensureState = ensureState;
  globalThis.__zulvox_setStateJson = function(id, json) {
    globalThis.__zulvox_states[id] = json ? JSON.parse(json) : {};
  };
  globalThis.__zulvox_getStatesJson = function() {
    return JSON.stringify(globalThis.__zulvox_states);
  };
  globalThis.__zulvox_resetStates = function(json) {
    const next = json ? JSON.parse(json) : {};
    globalThis.__zulvox_states = Object.create(null);
    for (const k of Object.keys(next)) {
      globalThis.__zulvox_states[k] = next[k];
    }
  };
  globalThis.__zulvox_deleteState = function(id) {
    delete globalThis.__zulvox_states[id];
  };
  globalThis.__zulvox_hasHook = function(modName, hookName) {
    const m = globalThis.__zulvox_modules[modName];
    return !!(m && typeof m[hookName] === "function");
  };
  globalThis.__zulvox_callInit = function(modName, id, propsJson) {
    const m = globalThis.__zulvox_modules[modName];
    if (m && typeof m.init === "function") {
      m.init(makeCtx(id, propsJson));
    }
  };
  globalThis.__zulvox_callUpdate = function(modName, id, propsJson, dt) {
    const m = globalThis.__zulvox_modules[modName];
    if (m && typeof m.update === "function") {
      m.update(makeCtx(id, propsJson), dt);
    }
  };
  globalThis.__zulvox_callUpdateAll = function(modName, ids, firstPropsJson, dt) {
    const m = globalThis.__zulvox_modules[modName];
    if (m && typeof m.updateAll === "function") {
      const entities = ids.map(makeEntity);
      const states = ids.map(ensureState);
      const batch = { count: ids.length, entities, states };
      m.updateAll(makeCtx(ids[0], firstPropsJson), dt, batch);
    }
  };
  globalThis.__zulvox_callTrigger = function(modName, id, propsJson, otherId, phase) {
    const m = globalThis.__zulvox_modules[modName];
    if (m && typeof m.onTrigger === "function") {
      m.onTrigger(makeCtx(id, propsJson), makeEntity(otherId), phase);
    }
  };
  globalThis.__zulvox_callCollision = function(modName, id, propsJson, otherId, phase) {
    const m = globalThis.__zulvox_modules[modName];
    if (m && typeof m.onCollision === "function") {
      m.onCollision(makeCtx(id, propsJson), makeEntity(otherId), phase);
    }
  };
  globalThis.__zulvox_callEvent = function(modName, id, propsJson, evJson) {
    const m = globalThis.__zulvox_modules[modName];
    if (m && typeof m.onEvent === "function") {
      m.onEvent(makeCtx(id, propsJson), JSON.parse(evJson));
    }
  };
})();
"#;
    let _: Value = ctx.eval(bootstrap)?;
    Ok(())
}

/// Embedded sandboxed QuickJS script engine implementing `zulvox_sim::ScriptEngine`.
pub struct QuickJsScriptEngine {
    project_root: Option<PathBuf>,
    config: ScriptConfig,
    runtime: Runtime,
    context: Context,
    fuel_remaining: Arc<AtomicU64>,
    budget_exceeded: Arc<AtomicBool>,
    module_versions: BTreeMap<String, u64>,
    loaded_modules: BTreeSet<String>,
    last_tick_calls: u64,
    total_errors: usize,
}

impl QuickJsScriptEngine {
    pub fn new(project_root: Option<PathBuf>, config: ScriptConfig) -> Result<Self, String> {
        let runtime =
            Runtime::new().map_err(|e| format!("failed to create QuickJS runtime: {e}"))?;
        runtime.set_memory_limit(config.memory_limit_bytes);
        runtime.set_max_stack_size(config.max_stack_bytes);
        runtime.set_loader(
            ZulvoxResolver {
                project_root: project_root.clone(),
            },
            ZulvoxLoader {
                project_root: project_root.clone(),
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
            fuel_remaining,
            budget_exceeded,
            module_versions: BTreeMap::new(),
            loaded_modules: BTreeSet::new(),
            last_tick_calls: 0,
            total_errors: 0,
        })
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
        let Some(ref root) = self.project_root else {
            return Err(format!(
                "cannot load script module '{module_path}': no project root configured"
            ));
        };
        let full = root.join(&rel);
        fs::read_to_string(&full).map_err(|e| format!("failed reading {}: {e}", full.display()))
    }

    fn compile_and_install_module(
        &mut self,
        module_path: &str,
        source_text: &str,
    ) -> Result<(), Vec<String>> {
        let rel = normalize_module_name(module_path);
        let transpiled = transpile_ts(&rel, source_text).map_err(|diags| {
            diags
                .into_iter()
                .map(|d| format!("{}:{}:{}: {} {}", d.file, d.line, d.col, d.code, d.message))
                .collect::<Vec<_>>()
        })?;

        let next_ver = self.module_versions.get(&rel).copied().unwrap_or(0) + 1;
        let versioned_name = format!("{rel}#v{next_ver}");
        self.reset_fuel();

        let eval_res = self.context.with(|ctx| -> Result<(), String> {
            let declared =
                Module::declare(ctx.clone(), versioned_name.as_str(), transpiled.js_code)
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
            mods.set(rel.as_str(), ns)
                .map_err(|e| format_js_exception(&ctx, e))?;
            Ok(())
        });

        let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
        self.disarm_fuel();

        if timed_out {
            return Err(vec![format!(
                "module '{rel}' exceeded interrupt budget during load"
            )]);
        }
        if let Err(msg) = eval_res {
            return Err(vec![msg]);
        }

        self.module_versions.insert(rel.clone(), next_ver);
        self.loaded_modules.insert(rel);
        Ok(())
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

    fn sync_states_to_world(&self, world: &mut World) {
        let json_opt = self.context.with(|ctx| -> Option<String> {
            let f: Function = ctx.globals().get("__zulvox_getStatesJson").ok()?;
            f.call::<(), String>(()).ok()
        });
        let Some(raw) = json_opt else {
            return;
        };
        let Ok(map) = serde_json::from_str::<BTreeMap<String, BTreeMap<String, JsonValue>>>(&raw)
        else {
            return;
        };
        for (eid, st_map) in map {
            if let Some(ent) = world.entities.get_mut(&eid)
                && ent.alive
            {
                ent.script_state = st_map;
            }
        }
    }

    fn push_world_states_to_js(&self, world: &World) {
        let mut all_states: BTreeMap<String, BTreeMap<String, JsonValue>> = BTreeMap::new();
        for (id, ent) in &world.entities {
            if ent.alive && ent.components.contains_key("script") {
                all_states.insert(id.clone(), ent.script_state.clone());
            }
        }
        let raw = serde_json::to_string(&all_states).unwrap_or_else(|_| "{}".to_string());
        self.context.with(|ctx| {
            if let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_resetStates") {
                let _ = f.call::<(String,), ()>((raw,));
            }
        });
    }

    fn ensure_entities_initialized(&mut self, world: &mut World) {
        let pending: Vec<(String, String, String)> = world
            .entities
            .iter()
            .filter_map(|(id, ent)| {
                if !ent.alive || world.script_initialized.contains(id) {
                    return None;
                }
                match ent.components.get("script") {
                    Some(Component::Script(sc)) => {
                        let rel = normalize_module_name(&sc.module);
                        let props =
                            serde_json::to_string(&sc.props).unwrap_or_else(|_| "{}".to_string());
                        Some((id.clone(), rel, props))
                    }
                    _ => None,
                }
            })
            .collect();

        for (eid, mod_path, props_json) in pending {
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

            // Seed JS state from entity.script_state
            if let Some(ent) = world.entities.get(&eid) {
                let st_json =
                    serde_json::to_string(&ent.script_state).unwrap_or_else(|_| "{}".to_string());
                self.context.with(|ctx| {
                    if let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_setStateJson") {
                        let _ = f.call::<(String, String), ()>((eid.clone(), st_json));
                    }
                });
            }

            world.script_initialized.insert(eid.clone());

            if world.script_disabled_modules.contains(&mod_path) {
                continue;
            }

            let mut host = ActiveHost {
                world: world as *mut World,
                active_stream: format!("script:{eid}:init"),
                active_entity: Some(eid.clone()),
                active_module: Some(mod_path.clone()),
            };
            self.reset_fuel();
            let res = {
                let _guard = HostGuard::enter(&mut host);
                self.context.with(|ctx| -> Result<(), String> {
                    let f: Function = ctx
                        .globals()
                        .get("__zulvox_callInit")
                        .map_err(|e| format_js_exception(&ctx, e))?;
                    f.call::<(String, String, String), ()>((
                        mod_path.clone(),
                        eid.clone(),
                        props_json,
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
    }

    fn has_hook(&self, mod_path: &str, hook: &str) -> bool {
        self.context.with(|ctx| {
            let Ok(f) = ctx.globals().get::<_, Function>("__zulvox_hasHook") else {
                return false;
            };
            f.call::<(String, String), bool>((mod_path.to_string(), hook.to_string()))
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
        };
        self.reset_fuel();
        let res = {
            let _guard = HostGuard::enter(&mut host);
            self.context.with(|ctx| call(&ctx))
        };
        let timed_out = self.budget_exceeded.swap(false, Ordering::SeqCst);
        self.disarm_fuel();
        self.last_tick_calls += 1;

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
                serde_json::to_string(&sc.props).unwrap_or_else(|_| "{}".to_string()),
            )),
            _ => None,
        }
    }
}

impl ScriptEngine for QuickJsScriptEngine {
    fn init_world(&mut self, world: &mut World) -> Result<(), String> {
        self.ensure_entities_initialized(world);
        self.sync_states_to_world(world);
        Ok(())
    }

    fn step_scripts(&mut self, world: &mut World, dt: f32, tick_events: &[SimEvent]) {
        self.last_tick_calls = 0;
        self.ensure_entities_initialized(world);

        // Group alive scripted entities deterministically by module path.
        let mut by_module: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for (id, ent) in &world.entities {
            if !ent.alive {
                continue;
            }
            if let Some(Component::Script(sc)) = ent.components.get("script") {
                let rel = normalize_module_name(&sc.module);
                let props_json =
                    serde_json::to_string(&sc.props).unwrap_or_else(|_| "{}".to_string());
                by_module
                    .entry(rel)
                    .or_default()
                    .push((id.clone(), props_json));
            }
        }

        // Run updateAll (1 call per module) or update (1 call per entity).
        for (mod_path, instances) in &by_module {
            if world.script_disabled_modules.contains(mod_path) || instances.is_empty() {
                continue;
            }
            if self.has_hook(mod_path, "updateAll") {
                let ids: Vec<String> = instances.iter().map(|(id, _)| id.clone()).collect();
                let first_id = instances[0].0.clone();
                let first_props = instances[0].1.clone();
                let mod_c = mod_path.clone();
                self.invoke_hook(
                    world,
                    &first_id,
                    mod_path,
                    "updateAll",
                    format!("script:batch:{mod_path}"),
                    |ctx| {
                        let f: Function = ctx
                            .globals()
                            .get("__zulvox_callUpdateAll")
                            .map_err(|e| format_js_exception(ctx, e))?;
                        f.call::<(String, Vec<String>, String, f32), ()>((
                            mod_c,
                            ids,
                            first_props,
                            dt,
                        ))
                        .map_err(|e| format_js_exception(ctx, e))
                    },
                );
            } else if self.has_hook(mod_path, "update") {
                for (eid, props_json) in instances {
                    if world.script_disabled_modules.contains(mod_path) {
                        break;
                    }
                    let mod_c = mod_path.clone();
                    let eid_c = eid.clone();
                    let props_c = props_json.clone();
                    self.invoke_hook(
                        world,
                        eid,
                        mod_path,
                        "update",
                        format!("script:{eid}"),
                        |ctx| {
                            let f: Function = ctx
                                .globals()
                                .get("__zulvox_callUpdate")
                                .map_err(|e| format_js_exception(ctx, e))?;
                            f.call::<(String, String, String, f32), ()>((mod_c, eid_c, props_c, dt))
                                .map_err(|e| format_js_exception(ctx, e))
                        },
                    );
                }
            }
        }

        // Event delivery loop (up to 4 passes for events emitted by scripts this tick).
        let mut cursor = world.latest_event_seq();
        let mut wave: Vec<SimEvent> = tick_events.to_vec();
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
                            if let Some((mod_path, props_json)) =
                                Self::entity_script_info(world, self_id)
                                && !world.script_disabled_modules.contains(&mod_path)
                                && self.has_hook(&mod_path, "onTrigger")
                            {
                                let mod_c = mod_path.clone();
                                let self_c = self_id.clone();
                                let other_c = other_id.clone();
                                let phase_c = phase.to_string();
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
                                        f.call::<(String, String, String, String, String), ()>((
                                            mod_c, self_c, props_json, other_c, phase_c,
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
                            if let Some((mod_path, props_json)) =
                                Self::entity_script_info(world, self_id)
                                && !world.script_disabled_modules.contains(&mod_path)
                                && self.has_hook(&mod_path, "onCollision")
                            {
                                let mod_c = mod_path.clone();
                                let self_c = self_id.clone();
                                let other_c = other_id.clone();
                                let phase_c = phase.to_string();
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
                                        f.call::<(String, String, String, String, String), ()>((
                                            mod_c, self_c, props_json, other_c, phase_c,
                                        ))
                                        .map_err(|e| format_js_exception(ctx, e))
                                    },
                                );
                            }
                        }
                    }
                }

                // onEvent delivery: O(1) targeted emitTo vs deterministic broadcast.
                let ev_json = serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_string());
                if ev.targeted {
                    if let Some(ref target_id) = ev.target
                        && let Some((mod_path, props_json)) =
                            Self::entity_script_info(world, target_id)
                        && !world.script_disabled_modules.contains(&mod_path)
                        && self.has_hook(&mod_path, "onEvent")
                    {
                        let mod_c = mod_path.clone();
                        let tid_c = target_id.clone();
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
                                f.call::<(String, String, String, String), ()>((
                                    mod_c, tid_c, props_json, ev_json,
                                ))
                                .map_err(|e| format_js_exception(ctx, e))
                            },
                        );
                    }
                } else {
                    for (mod_path, instances) in &by_module {
                        if world.script_disabled_modules.contains(mod_path)
                            || !self.has_hook(mod_path, "onEvent")
                        {
                            continue;
                        }
                        for (eid, props_json) in instances {
                            if world.script_disabled_modules.contains(mod_path) {
                                break;
                            }
                            let mod_c = mod_path.clone();
                            let eid_c = eid.clone();
                            let props_c = props_json.clone();
                            let ev_c = ev_json.clone();
                            self.invoke_hook(
                                world,
                                eid,
                                mod_path,
                                "onEvent",
                                format!("script:{eid}:event:{pass}"),
                                |ctx| {
                                    let f: Function = ctx
                                        .globals()
                                        .get("__zulvox_callEvent")
                                        .map_err(|e| format_js_exception(ctx, e))?;
                                    f.call::<(String, String, String, String), ()>((
                                        mod_c, eid_c, props_c, ev_c,
                                    ))
                                    .map_err(|e| format_js_exception(ctx, e))
                                },
                            );
                        }
                    }
                }
            }
            wave = world.events_since(cursor, None, 256);
            cursor = world.latest_event_seq();
        }

        // Sync JS states back to EntityState.script_state for deterministic digests & snapshots.
        self.sync_states_to_world(world);
        self.runtime.run_gc();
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
            Some(s) => s.to_string(),
            None => match self.load_module_source(&rel) {
                Ok(s) => s,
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

        ScriptReloadResult {
            ok: true,
            module: rel,
            reloaded_entities,
            preserved_state_count,
            errors: Vec::new(),
        }
    }

    fn on_world_restored(&mut self, world: &mut World) -> Result<(), String> {
        self.push_world_states_to_js(world);
        Ok(())
    }

    fn stats(&self) -> ScriptStats {
        ScriptStats {
            loaded_modules: self.loaded_modules.iter().cloned().collect(),
            active_instances: self.loaded_modules.len(),
            disabled_modules: Vec::new(),
            last_tick_calls: self.last_tick_calls,
            total_errors: self.total_errors,
        }
    }
}
