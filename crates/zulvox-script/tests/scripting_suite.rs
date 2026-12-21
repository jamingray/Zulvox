use std::fs;
use std::path::PathBuf;

use serde_json::json;
use zulvox_contract::{
    Component, EntityDoc, ProjectTemplate, ScriptComponent, generate_template, parse_manifest_json,
    parse_scene_json,
};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig, typecheck_project};
use zulvox_sim::{InputCommand, World};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn temp_proj(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "zulvox-script-{prefix}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(dir.join("scripts")).unwrap();
    dir
}

fn load_bench_world(bench_name: &str, seed: u64, tick_rate_override: Option<u32>) -> World {
    let root = repo_root().join("benchmarks").join(bench_name);
    let manifest =
        parse_manifest_json(&fs::read_to_string(root.join("zulvox.project.json")).unwrap())
            .unwrap();
    let mut scene =
        parse_scene_json(&fs::read_to_string(root.join("scenes/main.scene.json")).unwrap())
            .unwrap();
    if let Some(tr) = tick_rate_override {
        scene.meta.tick_rate = Some(tr);
    }
    let mut world = World::from_scene(scene, Some(&manifest), seed);
    let eng = QuickJsScriptEngine::new(Some(root), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    world
}

fn drive_key_door_3d_solve(w: &mut World) {
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(35),
    });
    w.step_n(35);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([-1.0, 0.0]),
        frames: Some(35),
    });
    w.step_n(35);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(90),
    });
    w.step_n(90);
}

#[test]
fn strict_typecheck_passes_benchmarks_and_rejects_bad_ts() {
    let kd3d = repo_root().join("benchmarks").join("key-door-3d");
    let kd2d = repo_root().join("benchmarks").join("key-door-2d");

    let r3 = typecheck_project(&kd3d, true);
    assert_eq!(r3.engine, "tsc+oxc");
    assert!(r3.ok, "key-door-3d typecheck failed: {:?}", r3.diagnostics);

    let r2 = typecheck_project(&kd2d, true);
    assert_eq!(r2.engine, "tsc+oxc");
    assert!(r2.ok, "key-door-2d typecheck failed: {:?}", r2.diagnostics);

    // Invalid TypeScript: wrong arg type, readonly mutation, forbidden global, forbidden import.
    let bad = temp_proj("bad-ts");
    fs::write(
        bad.join("scripts/bad.ts"),
        r#"import fs from "node:fs";
import type { ScriptContext } from "@zulvox/api";

export function update(ctx: ScriptContext, dt: number): void {
  ctx.entity.id = "nope";
  ctx.entity.setColliderEnabled("wrong");
  window.alert("bad");
  void fs;
  void dt;
}
"#,
    )
    .unwrap();
    let rb = typecheck_project(&bad, true);
    assert!(!rb.ok, "expected invalid TS to fail typecheck");
    assert_eq!(rb.engine, "tsc+oxc");
    let codes: Vec<&str> = rb.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert!(
        codes.contains(&"ZSC_FORBIDDEN_IMPORT"),
        "expected ZSC_FORBIDDEN_IMPORT in {codes:?}"
    );
    assert!(
        codes.contains(&"ZSC_FORBIDDEN_GLOBAL"),
        "expected ZSC_FORBIDDEN_GLOBAL in {codes:?}"
    );
    assert!(
        codes.iter().any(|c| c.starts_with("TS")),
        "expected tsc TSxxxx diagnostic in {codes:?}"
    );
    let _ = fs::remove_dir_all(&bad);
}

#[test]
fn script_determinism_rng_clock_snapshot_restore_and_120hz() {
    // 1. Deterministic RNG + Date.now() === performance.now() === simTime * 1000
    let dir = temp_proj("det-rng");
    fs::write(
        dir.join("scripts/rng.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.draws = [];
  ctx.state.clockMatch = true;
}

export function update(ctx: ScriptContext, _dt: number): void {
  const r = Math.random();
  const draws = ctx.state.draws as number[];
  draws.push(r);
  const dNow = Date.now();
  const pNow = performance.now();
  const expected = Math.round(ctx.time.simTime * 1000);
  if (dNow !== pNow || dNow !== expected) {
    ctx.state.clockMatch = false;
  }
  ctx.state.lastMs = dNow;
}
"#,
    )
    .unwrap();
    let make_rng_world = |seed: u64, tick_rate: u32| -> World {
        let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "RngDet").scene;
        scene.meta.tick_rate = Some(tick_rate);
        scene.entities.push(
            EntityDoc::new("probe", "Probe").with_component(Component::Script(ScriptComponent {
                module: "scripts/rng.ts".to_string(),
                props: Default::default(),
            })),
        );
        let mut w = World::from_scene(scene, None, seed);
        let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
        w.attach_script_engine(Box::new(eng)).unwrap();
        w
    };

    let mut a = make_rng_world(42, 60);
    let mut b = make_rng_world(42, 60);
    let mut c = make_rng_world(99, 60);
    a.step_n(30);
    b.step_n(30);
    c.step_n(30);
    assert_eq!(a.digest(), b.digest());
    assert_ne!(a.digest().scripts, c.digest().scripts);
    assert_eq!(
        a.entities["probe"].script_state.get("clockMatch"),
        Some(&json!(true))
    );
    assert_eq!(
        a.entities["probe"].script_state.get("lastMs"),
        Some(&json!(500))
    );

    // 120 Hz determinism
    let mut h1 = make_rng_world(77, 120);
    let mut h2 = make_rng_world(77, 120);
    h1.step_n(120);
    h2.step_n(120);
    assert_eq!(h1.digest(), h2.digest());
    assert_eq!(
        h1.entities["probe"].script_state.get("lastMs"),
        Some(&json!(1000))
    );
    let _ = fs::remove_dir_all(&dir);

    // 2. Mid-puzzle snapshot/restore on key-door-3d
    let mut w = load_bench_world("key-door-3d", 123, None);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(35),
    });
    w.step_n(35);
    assert_eq!(
        w.entities["key_item"].script_state.get("collected"),
        Some(&json!(true))
    );
    assert_eq!(
        w.entities["door"].script_state.get("unlocked"),
        Some(&json!(true))
    );

    let mid_snap = w.snapshot().unwrap();

    // Continue to exit
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([-1.0, 0.0]),
        frames: Some(35),
    });
    w.step_n(35);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(90),
    });
    w.step_n(90);
    assert!(w.goals_reached.contains("exit"));
    let digest_run1 = w.digest();

    // Restore mid-puzzle snapshot and replay same tail
    w.restore(&mid_snap).unwrap();
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([-1.0, 0.0]),
        frames: Some(35),
    });
    w.step_n(35);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(90),
    });
    w.step_n(90);
    assert_eq!(w.digest(), digest_run1);

    // Fresh run from tick 0 matches too
    let mut fresh = load_bench_world("key-door-3d", 123, None);
    drive_key_door_3d_solve(&mut fresh);
    assert_eq!(fresh.digest(), digest_run1);
}

#[test]
fn sandbox_isolates_infinite_loop_and_memory_bomb() {
    let dir = temp_proj("sandbox-caps");
    fs::write(
        dir.join("scripts/loop.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function update(_ctx: ScriptContext, _dt: number): void {
  while (true) {}
}
"#,
    )
    .unwrap();
    fs::write(
        dir.join("scripts/mem.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function update(_ctx: ScriptContext, _dt: number): void {
  const chunks: Float64Array[] = [];
  while (true) {
    chunks.push(new Float64Array(100000));
  }
}
"#,
    )
    .unwrap();
    fs::write(
        dir.join("scripts/healthy.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.ticks = 0;
}
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.ticks = (ctx.state.ticks as number) + 1;
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "Sandbox").scene;
    scene.entities.push(
        EntityDoc::new("bad_loop", "Bad Loop").with_component(Component::Script(ScriptComponent {
            module: "scripts/loop.ts".to_string(),
            props: Default::default(),
        })),
    );
    scene.entities.push(
        EntityDoc::new("bad_mem", "Bad Mem").with_component(Component::Script(ScriptComponent {
            module: "scripts/mem.ts".to_string(),
            props: Default::default(),
        })),
    );
    scene.entities.push(
        EntityDoc::new("ok_ent", "Healthy").with_component(Component::Script(ScriptComponent {
            module: "scripts/healthy.ts".to_string(),
            props: Default::default(),
        })),
    );

    let mut world = World::from_scene(scene, None, 1);
    let cfg = ScriptConfig {
        memory_limit_bytes: 8 * 1024 * 1024,
        max_stack_bytes: 256 * 1024,
        call_interrupt_budget: 200,
    };
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), cfg).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    world.step_n(5);

    assert!(world.script_disabled_modules.contains("scripts/loop.ts"));
    assert!(world.script_disabled_modules.contains("scripts/mem.ts"));
    assert!(!world.script_disabled_modules.contains("scripts/healthy.ts"));
    assert_eq!(
        world.entities["ok_ent"].script_state.get("ticks"),
        Some(&json!(5))
    );
    assert!(world.script_errors.len() >= 2);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn batch_update_all_with_200_entities_uses_single_call_and_typed_arrays() {
    let dir = temp_proj("batch-200");
    fs::write(
        dir.join("scripts/drone.ts"),
        r#"import type { ScriptContext, UpdateBatch } from "@zulvox/api";

interface DroneState extends Record<string, unknown> {
  nearest: number;
  floorDist: number;
  updates: number;
}

export function init(ctx: ScriptContext<DroneState>): void {
  ctx.state.nearest = -1;
  ctx.state.floorDist = -1;
  ctx.state.updates = 0;
}

export function updateAll(
  ctx: ScriptContext<DroneState>,
  _dt: number,
  batch: UpdateBatch<DroneState>
): void {
  const positions = ctx.world.positions(batch.entities);
  const targets = new Float32Array([0, 2, 0, 10, 2, 0]);
  const nearest = ctx.world.nearestMany(positions, targets, 50);

  const dirs = new Float32Array(batch.count * 3);
  for (let i = 0; i < batch.count; i++) {
    dirs[i * 3 + 1] = -1;
  }
  const dists = ctx.world.raycastMany(positions, dirs, 10);

  for (let i = 0; i < batch.count; i++) {
    const st = batch.states[i];
    st.nearest = nearest[i];
    st.floorDist = dists[i];
    st.updates = st.updates + 1;
  }
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Batch200").scene;
    for i in 0..200 {
        scene.entities.push(
            EntityDoc::new(format!("drone_{i:03}"), format!("Drone {i}"))
                .with_position([(i as f32) * 0.1 - 5.0, 2.0, 0.0])
                .with_component(Component::Script(ScriptComponent {
                    module: "scripts/drone.ts".to_string(),
                    props: Default::default(),
                })),
        );
    }

    let mut world = World::from_scene(scene, None, 5);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    world.step_tick();

    let stats = world.script_stats().unwrap();
    assert_eq!(
        stats.last_tick_calls, 1,
        "updateAll must run in 1 call/tick"
    );
    assert_eq!(world.script_errors.len(), 0);
    assert_eq!(
        world.entities["drone_000"].script_state.get("updates"),
        Some(&json!(1))
    );
    assert_eq!(
        world.entities["drone_000"].script_state.get("nearest"),
        Some(&json!(0))
    );
    assert_eq!(
        world.entities["drone_199"].script_state.get("updates"),
        Some(&json!(1))
    );
    assert_eq!(
        world.entities["drone_199"].script_state.get("nearest"),
        Some(&json!(1))
    );
    let floor_d = world.entities["drone_000"].script_state["floorDist"]
        .as_f64()
        .unwrap();
    assert!(
        (floor_d - 2.0).abs() < 0.05,
        "expected raycast distance ~2.0, got {floor_d}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hot_reload_preserves_state_and_rejects_broken_source() {
    let dir = temp_proj("hot-reload");
    let v1 = r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  if (typeof ctx.state.counter !== "number") ctx.state.counter = 0;
}
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.counter = (ctx.state.counter as number) + 1;
}
"#;
    let v2 = r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  if (typeof ctx.state.counter !== "number") ctx.state.counter = 0;
}
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.counter = (ctx.state.counter as number) + 5;
}
"#;
    fs::write(dir.join("scripts/counter.ts"), v1).unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "HotReload").scene;
    scene
        .entities
        .push(
            EntityDoc::new("counter_ent", "Counter").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/counter.ts".to_string(),
                    props: Default::default(),
                },
            )),
        );
    let mut world = World::from_scene(scene, None, 1);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();

    world.step_n(10);
    assert_eq!(
        world.entities["counter_ent"].script_state.get("counter"),
        Some(&json!(10))
    );

    // Broken reload must fail safely without losing state or breaking v1.
    let bad_res = world
        .reload_script_module("scripts/counter.ts", Some("export function update( {"))
        .unwrap();
    assert!(!bad_res.ok);
    world.step_n(1);
    assert_eq!(
        world.entities["counter_ent"].script_state.get("counter"),
        Some(&json!(11))
    );

    // Valid reload swaps code while preserving counter=11.
    let ok_res = world
        .reload_script_module("scripts/counter.ts", Some(v2))
        .unwrap();
    assert!(ok_res.ok);
    assert_eq!(ok_res.preserved_state_count, 1);
    world.step_n(1);
    assert_eq!(
        world.entities["counter_ent"].script_state.get("counter"),
        Some(&json!(16))
    );
    let _ = fs::remove_dir_all(&dir);
}
