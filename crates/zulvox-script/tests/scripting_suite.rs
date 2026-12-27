use std::fs;
use std::path::PathBuf;

use serde_json::json;
use zulvox_contract::{
    Component, EntityDoc, GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings,
    PresentMode, ProjectKind, ProjectManifest, ProjectTemplate, RayTracingMode, ScriptComponent,
    WindowMode, generate_template, parse_manifest_json, parse_scene_json,
};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig, typecheck_project};
use zulvox_sim::{GraphicsCommand, InputCommand, World};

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
                run_while_paused: false,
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
            run_while_paused: false,
        })),
    );
    scene.entities.push(
        EntityDoc::new("bad_mem", "Bad Mem").with_component(Component::Script(ScriptComponent {
            module: "scripts/mem.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );
    scene.entities.push(
        EntityDoc::new("ok_ent", "Healthy").with_component(Component::Script(ScriptComponent {
            module: "scripts/healthy.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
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
                    run_while_paused: false,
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
                    run_while_paused: false,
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

#[test]
fn graphics_api_typechecks_executes_commands_and_preserves_digest() {
    let dir = temp_proj("graphics-api");
    let src = r#"import type {
  GraphicsCapabilitiesData,
  GraphicsSettingsData,
  ScriptContext,
} from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  const initial: GraphicsSettingsData = ctx.graphics.getSettings();
  const caps: GraphicsCapabilitiesData | null = ctx.graphics.getCapabilities();
  ctx.state.initialPreset = initial.qualityPreset;
  ctx.state.hasCaps = caps !== null;
  ctx.state.adapter = caps ? caps.adapter : "none";
  ctx.state.bridge = caps ? caps.streamlineBridgeCompiled : false;
}

export function update(ctx: ScriptContext, _dt: number): void {
  if (ctx.time.tick !== 1) return;
  const badPreset = ctx.graphics.setPreset("extreme" as "high");
  const okPreset = ctx.graphics.setPreset("ultra");
  const badUnknown = ctx.graphics.apply({ bogus: true } as Partial<GraphicsSettingsData>);
  const badScaleLow = ctx.graphics.apply({ renderScale: 0.25 });
  const badScaleNan = ctx.graphics.apply({ renderScale: Number.NaN });
  const badEnum = ctx.graphics.apply({ rayTracing: "magic" as "off" });
  const badNull = ctx.graphics.apply(null as unknown as Partial<GraphicsSettingsData>);
  const okPatch = ctx.graphics.apply({
    rayTracing: "path_tracing",
    renderScale: 0.8,
    motionBlur: false,
  });
  const afterPatch = ctx.graphics.getSettings();
  const okExplicitPreset = ctx.graphics.apply({
    qualityPreset: "medium",
    bloom: false,
  });
  ctx.graphics.save();
  ctx.graphics.openBuiltinOverlay();
  ctx.graphics.closeBuiltinOverlay();
  ctx.state.badPreset = badPreset;
  ctx.state.okPreset = okPreset;
  ctx.state.badUnknown = badUnknown;
  ctx.state.badScaleLow = badScaleLow;
  ctx.state.badScaleNan = badScaleNan;
  ctx.state.badEnum = badEnum;
  ctx.state.badNull = badNull;
  ctx.state.okPatch = okPatch;
  ctx.state.afterPatchPreset = afterPatch.qualityPreset;
  ctx.state.afterPatchRt = afterPatch.rayTracing;
  ctx.state.okExplicitPreset = okExplicitPreset;
}
"#;
    fs::write(dir.join("scripts/graphics_ui.ts"), src).unwrap();

    // Strict tsc + oxc typecheck gate.
    let tc = typecheck_project(&dir, true);
    assert_eq!(tc.engine, "tsc+oxc");
    assert!(
        tc.ok,
        "graphics API script failed strict typecheck: {:?}",
        tc.diagnostics
    );

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "GraphicsApi").scene;
    scene
        .entities
        .push(
            EntityDoc::new("ui_ctrl", "UI Controller").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/graphics_ui.ts".to_string(),
                    props: Default::default(),
                    run_while_paused: false,
                },
            )),
        );

    // Baseline world with caps = None vs world with synced graphics presentation.
    let mut w_none = World::from_scene(scene.clone(), None, 77);
    let eng_none = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w_none.attach_script_engine(Box::new(eng_none)).unwrap();
    w_none.step_n(1);

    let mut w_caps = World::from_scene(scene, None, 77);
    let initial_settings = GraphicsSettings {
        present_mode: PresentMode::Immediate,
        ..GraphicsSettings::from_preset(GraphicsQualityPreset::High)
    };
    let caps = GraphicsCapabilities {
        adapter: "Test RTX".to_string(),
        backend: "dx12".to_string(),
        vendor_id: 0x10de,
        vendor_name: "NVIDIA".to_string(),
        is_nvidia: true,
        dxr_inline_rt: true,
        streamline_interposer: false,
        streamline_bridge_compiled: true,
        dlss_sr_available: false,
        dlss_rr_available: false,
        dlss_fg_available: false,
        reflex_sdk_available: false,
        active_upscaler: "tsr".to_string(),
        active_ray_tracing: "rtx_lighting".to_string(),
        active_low_latency: "on".to_string(),
        active_frame_gen: "off".to_string(),
        notes: vec![],
    };
    w_caps.sync_graphics_presentation(initial_settings, Some(caps));
    let eng_caps = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w_caps.attach_script_engine(Box::new(eng_caps)).unwrap();
    w_caps.step_n(1);

    // Digest must match between no-caps and synced-caps runs (except script_state deliberately inspected).
    // Verify graphics API calls alone never alter physics/transform/goal digests, and on identical
    // script_state outputs produce bit-identical overall StateDigest.
    assert_eq!(w_none.digest().transforms, w_caps.digest().transforms);
    assert_eq!(w_none.digest().physics, w_caps.digest().physics);
    assert_eq!(w_none.digest().goals, w_caps.digest().goals);
    assert_eq!(w_caps.script_errors.len(), 0);
    assert_eq!(
        w_none.entities["ui_ctrl"].script_state["hasCaps"],
        json!(false)
    );
    assert_eq!(
        w_caps.entities["ui_ctrl"].script_state["hasCaps"],
        json!(true)
    );
    assert_eq!(
        w_caps.entities["ui_ctrl"].script_state["adapter"],
        json!("Test RTX")
    );
    assert_eq!(
        w_caps.entities["ui_ctrl"].script_state["bridge"],
        json!(true)
    );

    let st = &w_caps.entities["ui_ctrl"].script_state;
    assert_eq!(st["initialPreset"], json!("high"));
    assert_eq!(st["badPreset"], json!(false));
    assert_eq!(st["okPreset"], json!(true));
    assert_eq!(st["badUnknown"], json!(false));
    assert_eq!(st["badScaleLow"], json!(false));
    assert_eq!(st["badScaleNan"], json!(false));
    assert_eq!(st["badEnum"], json!(false));
    assert_eq!(st["badNull"], json!(false));
    assert_eq!(st["okPatch"], json!(true));
    assert_eq!(st["afterPatchPreset"], json!("custom"));
    assert_eq!(st["afterPatchRt"], json!("path_tracing"));
    assert_eq!(st["okExplicitPreset"], json!(true));

    // Also prove full bit-identical overall StateDigest when a pure-presentation script runs vs no script.
    let pure_dir = temp_proj("graphics-pure-digest");
    fs::write(
        pure_dir.join("scripts/pure_gfx.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function update(ctx: ScriptContext, _dt: number): void {
  if (ctx.time.tick === 1) {
    ctx.graphics.setPreset("ultra");
    ctx.graphics.apply({ rayTracing: "shadows", bloom: false });
    ctx.graphics.save();
    ctx.graphics.openBuiltinOverlay();
    ctx.graphics.closeBuiltinOverlay();
  }
}
"#,
    )
    .unwrap();
    let mut base_scene = generate_template(ProjectTemplate::ThreeDStarter, "GfxDigest").scene;
    base_scene
        .entities
        .push(EntityDoc::new("gfx_hook", "Gfx Hook"));
    let mut gfx_scene = base_scene.clone();
    gfx_scene
        .entities
        .last_mut()
        .unwrap()
        .components
        .insert(Component::Script(ScriptComponent {
            module: "scripts/pure_gfx.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        }));
    let mut w_baseline = World::from_scene(base_scene, None, 123);
    w_baseline.step_n(5);
    let mut w_scripted = World::from_scene(gfx_scene, None, 123);
    let eng_pure =
        QuickJsScriptEngine::new(Some(pure_dir.clone()), ScriptConfig::default()).unwrap();
    w_scripted.attach_script_engine(Box::new(eng_pure)).unwrap();
    w_scripted.step_n(5);
    assert_eq!(w_scripted.digest(), w_baseline.digest());
    assert_eq!(w_scripted.drain_graphics_commands().len(), 5);

    // Inspect drained commands and live {graphics.*} bindings from w_caps.
    let expected_custom = GraphicsSettings {
        quality_preset: GraphicsQualityPreset::Custom,
        ray_tracing: RayTracingMode::PathTracing,
        render_scale: 0.8,
        motion_blur: false,
        present_mode: PresentMode::Immediate,
        ..GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra)
    };
    let expected_explicit = GraphicsSettings {
        quality_preset: GraphicsQualityPreset::Medium,
        bloom: false,
        ..expected_custom.clone()
    };
    let cmds = w_caps.drain_graphics_commands();
    assert_eq!(
        cmds,
        vec![
            GraphicsCommand::SetPreset(GraphicsQualityPreset::Ultra),
            GraphicsCommand::Apply(expected_custom),
            GraphicsCommand::Apply(expected_explicit),
            GraphicsCommand::Save,
            GraphicsCommand::OpenOverlay,
            GraphicsCommand::CloseOverlay,
        ]
    );
    let bindings = w_caps.ui_bindings();
    assert_eq!(bindings["graphics.preset"], "medium");
    assert_eq!(bindings["graphics.bloom"], "false");
    assert_eq!(bindings["graphics.rayTracing"], "path_tracing");
    assert_eq!(bindings["graphics.presentMode"], "immediate");
    assert_eq!(bindings["graphics.dxrSupported"], "true");
    assert_eq!(bindings["graphics.adapter"], "Test RTX");
    assert_eq!(bindings["graphics.activeRayTracing"], "rtx_lighting");
    assert_eq!(bindings["graphics.activeUpscaler"], "tsr");

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&pure_dir);
}

#[test]
fn phase2_world_transform_play_anim_and_save_api() {
    let dir = temp_proj("phase2-api");
    fs::write(
        dir.join("scripts/main.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  const child = ctx.world.find("child");
  if (!child) throw new Error("missing child");
  const wp = child.worldPosition;
  const packed = ctx.world.positions([child]);
  if (Math.abs(wp[0] - 12.0) > 0.01 || Math.abs(packed[0] - 12.0) > 0.01) {
    throw new Error("unexpected worldPosition: " + JSON.stringify(wp));
  }
  const ok = child.playAnim("wave", { loop: false, speed: 1.5, blendS: 0.1 });
  if (!ok || child.animClip !== "wave") {
    throw new Error("playAnim failed");
  }
  if (ctx.save.write("../bad", { x: 1 }) !== null) {
    throw new Error("expected invalid slot rejection");
  }
  const saved = ctx.save.write("checkpoint_1", { stage: 2, wp: wp[0] });
  if (!saved || saved.slot !== "checkpoint_1") {
    throw new Error("save.write failed");
  }
  const loaded = ctx.save.read("checkpoint_1");
  if (!loaded || !loaded.checksumValid || loaded.document.data.stage !== 2) {
    throw new Error("save.read failed");
  }
  if (ctx.save.list().length !== 1) {
    throw new Error("save.list failed");
  }
  if (!ctx.save.delete("checkpoint_1") || ctx.save.read("checkpoint_1") !== null) {
    throw new Error("save.delete failed");
  }
  ctx.state.done = true;
}
"#,
    )
    .unwrap();

    let scene = parse_scene_json(
        &json!({
            "schemaVersion": 1,
            "meta": { "name": "Phase2Script", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "parent",
                    "name": "Parent",
                    "transform": { "position": [10.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {}
                },
                {
                    "id": "child",
                    "name": "Child",
                    "parent": "parent",
                    "transform": { "position": [2.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "animator": { "clip": "idle", "playing": true, "autoLocomotion": true },
                        "script": { "module": "scripts/main.ts" }
                    }
                }
            ]
        })
        .to_string(),
    )
    .unwrap();
    let mut world = World::from_scene(scene, None, 7);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    assert_eq!(
        world.entities["child"].script_state.get("done"),
        Some(&json!(true)),
        "script errors: {:?}",
        world.script_errors
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_default_lifecycle_hooks_and_ui_bindings() {
    let dir = temp_proj("z22-export-default");
    fs::write(
        dir.join("scripts/default_actor.ts"),
        r#"import type { BehaviourModule, EntityHandle, ScriptContext, SimEventData } from "@zulvox/api";

interface ActorState extends Record<string, unknown> {
  initialized: boolean;
  helperValue: number;
  ticks: number;
  events: number;
  lastBonus: number;
  triggerEntered: boolean;
  collided: boolean;
}

const actorBehaviour: BehaviourModule<ActorState> & {
  baseBonus: number;
  computeHelper(mult: number): number;
} = {
  baseBonus: 7,
  computeHelper(mult: number): number {
    return this.baseBonus * mult;
  },
  init(ctx: ScriptContext<ActorState>): void {
    ctx.state.initialized = true;
    ctx.state.helperValue = this.computeHelper(2);
    ctx.state.ticks = 0;
    ctx.state.events = 0;
    ctx.state.lastBonus = 0;
    ctx.state.triggerEntered = false;
    ctx.state.collided = false;
    ctx.entity.applyImpulse([4.0, 0.0, 0.0]);
  },
  update(ctx: ScriptContext<ActorState>, _dt: number): void {
    ctx.state.ticks = ctx.state.ticks + 1;
    if (ctx.time.tick === 1) {
      ctx.events.emitTo(ctx.entity, "ping", { bonus: 5 });
    }
  },
  onTrigger(ctx: ScriptContext<ActorState>, other: EntityHandle, phase: "enter" | "exit"): void {
    if (other.id === "sensor_zone" && phase === "enter") {
      ctx.state.triggerEntered = true;
    }
  },
  onCollision(ctx: ScriptContext<ActorState>, other: EntityHandle, phase: "start" | "end"): void {
    if (other.id === "floor" && phase === "start") {
      ctx.state.collided = true;
    }
  },
  onEvent(ctx: ScriptContext<ActorState>, ev: SimEventData): void {
    if (ev.name === "ping" && typeof ev.data.bonus === "number") {
      ctx.state.events = ctx.state.events + 1;
      ctx.state.lastBonus = ev.data.bonus + this.baseBonus;
    }
  },
};

export default actorBehaviour;
"#,
    )
    .unwrap();

    // Strict tsc + oxc typecheck must pass for `BehaviourModule` with `export default`.
    let tc = typecheck_project(&dir, true);
    assert_eq!(tc.engine, "tsc+oxc");
    assert!(
        tc.ok,
        "export default BehaviourModule failed typecheck: {:?}",
        tc.diagnostics
    );

    let scene = parse_scene_json(
        &json!({
            "schemaVersion": 1,
            "meta": { "name": "Z22DefaultHooks", "space": "3d", "tickRate": 60 },
            "assets": {},
            "entities": [
                {
                    "id": "floor",
                    "name": "Floor",
                    "transform": { "position": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "rigidbody": { "kind": "static" },
                        "collider": { "shape": "box", "size": [20.0, 1.0, 20.0] }
                    }
                },
                {
                    "id": "sensor_zone",
                    "name": "Sensor Zone",
                    "transform": { "position": [0.6, 0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "collider": { "shape": "box", "size": [1.0, 2.0, 2.0], "isTrigger": true }
                    }
                },
                {
                    "id": "actor",
                    "name": "Actor",
                    "transform": { "position": [-0.5, 0.52, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "rigidbody": { "kind": "dynamic", "mass": 1.0 },
                        "collider": { "shape": "box", "size": [0.8, 0.8, 0.8] },
                        "script": { "module": "scripts/default_actor.ts" }
                    }
                }
            ]
        })
        .to_string(),
    )
    .unwrap();

    let mut world = World::from_scene(scene, None, 11);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();

    // `init` runs on attach_script_engine and preserves `this` binding on `export default`.
    assert_eq!(
        world.entities["actor"].script_state.get("initialized"),
        Some(&json!(true))
    );
    assert_eq!(
        world.entities["actor"].script_state.get("helperValue"),
        Some(&json!(14))
    );

    // Step enough ticks for update, targeted event, collision with floor, and trigger entry.
    world.step_n(30);

    assert!(
        world.script_errors.is_empty(),
        "unexpected script errors: {:?}",
        world.script_errors
    );
    assert!(
        !world.script_logs.iter().any(|l| l.level == "warn"),
        "unexpected warning logs: {:?}",
        world.script_logs
    );

    let ent = &world.entities["actor"];
    assert_eq!(ent.script_state.get("ticks"), Some(&json!(30)));
    assert_eq!(ent.script_state.get("events"), Some(&json!(1)));
    assert_eq!(ent.script_state.get("lastBonus"), Some(&json!(12)));
    assert_eq!(ent.script_state.get("triggerEntered"), Some(&json!(true)));
    assert_eq!(ent.script_state.get("collided"), Some(&json!(true)));
    assert!(
        ent.transform.position[0] > 0.0,
        "expected update() / physics to advance actor X position, got {:?}",
        ent.transform.position
    );

    // Verify `world.ui_bindings()` resolves `state.<id>.<key>`.
    let bindings = world.ui_bindings();
    assert_eq!(
        bindings.get("state.actor.initialized").map(String::as_str),
        Some("true")
    );
    assert_eq!(
        bindings.get("state.actor.helperValue").map(String::as_str),
        Some("14")
    );
    assert_eq!(
        bindings.get("state.actor.ticks").map(String::as_str),
        Some("30")
    );
    assert_eq!(
        bindings.get("state.actor.lastBonus").map(String::as_str),
        Some("12")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_default_update_all_and_named_exports_coexist() {
    let dir = temp_proj("z22-default-batch-and-named");
    fs::write(
        dir.join("scripts/batch_default.ts"),
        r#"import type { ScriptContext, UpdateBatch } from "@zulvox/api";

export default {
  stepAmount: 3,
  init(ctx: ScriptContext): void {
    ctx.state.sum = 0;
  },
  updateAll(_ctx: ScriptContext, _dt: number, batch: UpdateBatch): void {
    for (let i = 0; i < batch.count; i++) {
      const st = batch.states[i];
      st.sum = (st.sum as number) + this.stepAmount;
    }
  },
};
"#,
    )
    .unwrap();

    fs::write(
        dir.join("scripts/named_actor.ts"),
        r#"import type { ScriptContext, SimEventData } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.count = 0;
  ctx.state.pinged = false;
}

export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.count = (ctx.state.count as number) + 1;
}

export function onEvent(ctx: ScriptContext, ev: SimEventData): void {
  if (ev.name === "wave") {
    ctx.state.pinged = true;
  }
}
"#,
    )
    .unwrap();

    fs::write(
        dir.join("scripts/mixed_actor.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.val = 10;
}

export default {
  delta: 2,
  update(ctx: ScriptContext, _dt: number): void {
    ctx.state.val = (ctx.state.val as number) + this.delta;
    if (ctx.time.tick === 1) {
      ctx.events.emit("wave", {});
    }
  },
};
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "Z22Coexist").scene;
    for i in 0..3 {
        scene.entities.push(
            EntityDoc::new(format!("b_{i}"), format!("Batch {i}")).with_component(
                Component::Script(ScriptComponent {
                    module: "scripts/batch_default.ts".to_string(),
                    props: Default::default(),
                    run_while_paused: false,
                }),
            ),
        );
    }
    scene.entities.push(
        EntityDoc::new("named_1", "Named").with_component(Component::Script(ScriptComponent {
            module: "scripts/named_actor.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );
    scene.entities.push(
        EntityDoc::new("mixed_1", "Mixed").with_component(Component::Script(ScriptComponent {
            module: "scripts/mixed_actor.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );

    let mut world = World::from_scene(scene, None, 21);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();

    world.step_n(4);

    assert!(world.script_errors.is_empty());
    for i in 0..3 {
        assert_eq!(
            world.entities[&format!("b_{i}")].script_state.get("sum"),
            Some(&json!(12))
        );
    }
    assert_eq!(
        world.entities["named_1"].script_state.get("count"),
        Some(&json!(4))
    );
    assert_eq!(
        world.entities["named_1"].script_state.get("pinged"),
        Some(&json!(true))
    );
    assert_eq!(
        world.entities["mixed_1"].script_state.get("val"),
        Some(&json!(18))
    );

    // 1 updateAll call + 1 named update + 1 mixed update = 3 calls on the final tick (with no events).
    assert_eq!(world.script_stats().unwrap().last_tick_calls, 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn zero_hook_module_emits_warning_diagnostic() {
    let dir = temp_proj("z22-zero-hooks");
    fs::write(
        dir.join("scripts/empty_helpers.ts"),
        r#"export const VERSION = 1;
export function helper(): number {
  return 42;
}
"#,
    )
    .unwrap();
    fs::write(
        dir.join("scripts/bad_default.ts"),
        r#"export default {
  tick(): void {},
  render(): void {},
};
"#,
    )
    .unwrap();
    fs::write(
        dir.join("scripts/valid_then_empty.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.ok = true;
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "ZeroHooks").scene;
    scene
        .entities
        .push(
            EntityDoc::new("ent_helpers", "Helpers").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/empty_helpers.ts".to_string(),
                    props: Default::default(),
                    run_while_paused: false,
                },
            )),
        );
    scene
        .entities
        .push(
            EntityDoc::new("ent_default", "BadDefault").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/bad_default.ts".to_string(),
                    props: Default::default(),
                    run_while_paused: false,
                },
            )),
        );
    scene
        .entities
        .push(
            EntityDoc::new("ent_reload", "ReloadWarn").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/valid_then_empty.ts".to_string(),
                    props: Default::default(),
                    run_while_paused: false,
                },
            )),
        );

    let mut world = World::from_scene(scene, None, 3);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    world.step_n(3);

    assert!(world.script_errors.is_empty());

    let warns: Vec<_> = world
        .script_logs
        .iter()
        .filter(|l| l.level == "warn")
        .collect();
    assert!(
        warns.iter().any(|l| {
            l.entity_id.as_deref() == Some("ent_helpers")
                && l.module.as_deref() == Some("scripts/empty_helpers.ts")
                && l.message.contains("ent_helpers")
                && l.message.contains("scripts/empty_helpers.ts")
        }),
        "expected warning for ent_helpers / scripts/empty_helpers.ts, got: {warns:?}"
    );
    assert!(
        warns.iter().any(|l| {
            l.entity_id.as_deref() == Some("ent_default")
                && l.module.as_deref() == Some("scripts/bad_default.ts")
                && l.message.contains("ent_default")
                && l.message.contains("scripts/bad_default.ts")
        }),
        "expected warning for ent_default / scripts/bad_default.ts, got: {warns:?}"
    );
    assert!(
        !warns
            .iter()
            .any(|l| l.entity_id.as_deref() == Some("ent_reload")),
        "did not expect warning for valid module before reload: {warns:?}"
    );

    // Hot-reloading a valid module to a zero-hook module must also emit a warning.
    let reload_res = world
        .reload_script_module("scripts/valid_then_empty.ts", Some("export const X = 1;\n"))
        .unwrap();
    assert!(reload_res.ok);
    let reload_warns: Vec<_> = world
        .script_logs
        .iter()
        .filter(|l| {
            l.level == "warn"
                && l.entity_id.as_deref() == Some("ent_reload")
                && l.module.as_deref() == Some("scripts/valid_then_empty.ts")
        })
        .collect();
    assert_eq!(
        reload_warns.len(),
        1,
        "expected warning after reloading to zero-hook module: {:?}",
        world.script_logs
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pre_tick_ui_click_reaches_on_event_and_opens_builtin_overlay() {
    let dir = temp_proj("pre-tick-ui-click");
    fs::write(
        dir.join("scripts/ui_handler.ts"),
        r#"import type { ScriptContext, SimEventData } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.clicks = 0;
  ctx.state.lastAction = "";
  ctx.state.lastNode = "";
}

export function onEvent(ctx: ScriptContext, ev: SimEventData): void {
  if (ev.name === "ui-click") {
    ctx.state.clicks = (ctx.state.clicks as number) + 1;
    ctx.state.lastNode = String(ev.data.nodeId ?? "");
    ctx.state.lastAction = String(ev.data.action ?? "");
    if (ev.data.action === "open-graphics") {
      ctx.graphics.openBuiltinOverlay();
    }
  }
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "PreTickUiClick").scene;
    scene.entities.push(
        EntityDoc::new("ui_mgr", "UI Manager").with_component(Component::Script(ScriptComponent {
            module: "scripts/ui_handler.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );
    let mut world = World::from_scene(scene, None, 11);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();

    world.step_tick();
    assert!(!world.builtin_overlay_open);
    let outcome = world.dispatch_ui_click("btn_gfx", Some("open-graphics"));
    assert!(!outcome.builtin_handled);

    world.step_tick();
    assert!(
        world.script_errors.is_empty(),
        "unexpected script errors: {:?}",
        world.script_errors
    );
    let st = &world.entities["ui_mgr"].script_state;
    assert_eq!(st.get("clicks"), Some(&json!(1)));
    assert_eq!(st.get("lastNode"), Some(&json!("btn_gfx")));
    assert_eq!(st.get("lastAction"), Some(&json!("open-graphics")));
    assert!(world.builtin_overlay_open);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ui_reset_unpauses_and_runs_on_reset_while_raw_restore_stays_pure() {
    let dir = temp_proj("ui-reset-hook");
    fs::write(
        dir.join("scripts/reset_mgr.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.score = 0;
  ctx.state.best = 0;
  ctx.state.resets = 0;
}

export function update(ctx: ScriptContext, _dt: number): void {
  const next = (ctx.state.score as number) + 10;
  ctx.state.score = next;
  if (next === 40) {
    ctx.save.write("best", { score: 42 });
  }
}

export function onReset(ctx: ScriptContext): void {
  const loaded = ctx.save.read("best");
  ctx.state.best = loaded && typeof loaded.document.data.score === "number"
    ? loaded.document.data.score
    : -1;
  ctx.state.resets = (ctx.state.resets as number) + 1;
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "UiResetHook").scene;
    scene.entities.push(
        EntityDoc::new("mgr", "Manager").with_component(Component::Script(ScriptComponent {
            module: "scripts/reset_mgr.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );
    let mut world = World::from_scene(scene, None, 17);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    world.capture_initial_snapshot().unwrap();

    world.step_n(5);
    assert_eq!(world.clock.tick, 5);
    let mid_snap = world.snapshot().unwrap();

    // Raw restore must stay pure and must NOT invoke onReset.
    world.restore(&mid_snap).unwrap();
    assert_eq!(
        world.entities["mgr"].script_state.get("resets"),
        Some(&json!(0))
    );
    assert_eq!(
        world.entities["mgr"].script_state.get("best"),
        Some(&json!(0))
    );

    // Pause, then dispatch built-in ui-reset -> resets to tick 0, unpauses, and runs onReset.
    world.clock.paused = true;
    let outcome = world.dispatch_ui_click("btn_restart", Some("ui-reset"));
    assert!(outcome.builtin_handled);
    assert!(outcome.reset_performed);
    assert_eq!(world.clock.tick, 0);
    assert!(!world.clock.paused);
    assert!(
        world.script_errors.is_empty(),
        "unexpected script errors: {:?}",
        world.script_errors
    );
    assert_eq!(
        world.entities["mgr"].script_state.get("score"),
        Some(&json!(0))
    );
    assert_eq!(
        world.entities["mgr"].script_state.get("best"),
        Some(&json!(42))
    );
    assert_eq!(
        world.entities["mgr"].script_state.get("resets"),
        Some(&json!(1))
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn display_settings_script_api_and_invalid_args_stay_digest_invariant() {
    let dir = temp_proj("display-settings-api");
    fs::write(
        dir.join("scripts/display_ctrl.ts"),
        r#"import type { ScriptContext, WindowMode } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  const initial = ctx.graphics.getDisplaySettings();
  ctx.state.initWindowMode = initial.windowMode;
  ctx.state.initW = initial.width;
  ctx.state.initH = initial.height;
  ctx.state.initRw = initial.renderWidth;
  ctx.state.initRh = initial.renderHeight;

  // Invalid inputs must return false without mutating or throwing.
  ctx.state.badMode = ctx.graphics.setWindowMode("cinema" as WindowMode);
  ctx.state.badResBounds = ctx.graphics.setResolution(32, 720);
  ctx.state.badResFloat = ctx.graphics.setResolution(1280.5, 720);
  ctx.state.badResNan = ctx.graphics.setResolution(Number.NaN, 720);
  ctx.state.badRresHalfNull = ctx.graphics.setRenderResolution(1280, null);
  ctx.state.badRresBounds = ctx.graphics.setRenderResolution(9999, 1080);
  ctx.state.badApplyPair = ctx.graphics.apply({ renderWidth: 1280, renderHeight: null });

  const mode: WindowMode = "fullscreen";
  ctx.state.okMode = ctx.graphics.setWindowMode(mode);
  ctx.state.okRes = ctx.graphics.setResolution(2560, 1440);
  ctx.state.okRres = ctx.graphics.setRenderResolution(1920, 1080);

  const afterFixed = ctx.graphics.getDisplaySettings();
  ctx.state.afterFixed = afterFixed;

  ctx.state.okRresAuto = ctx.graphics.setRenderResolution(null, null);
  ctx.state.afterAuto = ctx.graphics.getDisplaySettings();
}
"#,
    )
    .unwrap();

    let mut manifest =
        ProjectManifest::new("DispApi", ProjectKind::ThreeD, "scenes/main.scene.json");
    manifest.window.window_mode = WindowMode::WindowedFullscreen;
    manifest.window.width = 1600;
    manifest.window.height = 900;
    manifest.window.render_width = Some(1280);
    manifest.window.render_height = Some(720);

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "DispApi").scene;
    scene.entities.push(
        EntityDoc::new("disp_ctrl", "Display Controller").with_component(Component::Script(
            ScriptComponent {
                module: "scripts/display_ctrl.ts".to_string(),
                props: Default::default(),
                run_while_paused: false,
            },
        )),
    );

    let mut world = World::from_scene(scene, Some(&manifest), 55);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();

    assert!(
        world.script_errors.is_empty(),
        "unexpected script errors: {:?}",
        world.script_errors
    );
    let st = &world.entities["disp_ctrl"].script_state;
    assert_eq!(st["initWindowMode"], json!("windowed_fullscreen"));
    assert_eq!(st["initW"], json!(1600));
    assert_eq!(st["initH"], json!(900));
    assert_eq!(st["initRw"], json!(1280));
    assert_eq!(st["initRh"], json!(720));

    assert_eq!(st["badMode"], json!(false));
    assert_eq!(st["badResBounds"], json!(false));
    assert_eq!(st["badResFloat"], json!(false));
    assert_eq!(st["badResNan"], json!(false));
    assert_eq!(st["badRresHalfNull"], json!(false));
    assert_eq!(st["badRresBounds"], json!(false));
    assert_eq!(st["badApplyPair"], json!(false));

    assert_eq!(st["okMode"], json!(true));
    assert_eq!(st["okRes"], json!(true));
    assert_eq!(st["okRres"], json!(true));
    assert_eq!(
        st["afterFixed"],
        json!({
            "windowMode": "fullscreen",
            "width": 2560,
            "height": 1440,
            "renderWidth": 1920,
            "renderHeight": 1080,
        })
    );
    assert_eq!(st["okRresAuto"], json!(true));
    // Clearing override falls back to manifest_render_width/height when present.
    assert_eq!(st["afterAuto"]["renderWidth"], json!(1280));
    assert_eq!(st["afterAuto"]["renderHeight"], json!(720));

    let cmds = world.drain_graphics_commands();
    assert_eq!(
        cmds,
        vec![
            GraphicsCommand::SetWindowMode(WindowMode::Fullscreen),
            GraphicsCommand::SetWindowResolution {
                width: 2560,
                height: 1440
            },
            GraphicsCommand::SetRenderResolution {
                width: Some(1920),
                height: Some(1080)
            },
            GraphicsCommand::SetRenderResolution {
                width: None,
                height: None
            },
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v22_script_joint_and_layer_mask_api() {
    use zulvox_contract::{
        ColliderComponent, ColliderShape, JointComponent, JointKind, RigidBodyComponent,
        RigidBodyKind,
    };

    let dir = temp_proj("v22-joints");
    fs::write(
        dir.join("scripts/ctrl.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  const hitAll = ctx.world.raycast([0, 2, 4], [0, 0, -1], 20);
  const hitOrb = ctx.world.raycast([0, 2, 4], [0, 0, -1], 20, { mask: 8 });
  ctx.state["hitAll"] = hitAll ? hitAll.entityId : null;
  ctx.state["hitOrb"] = hitOrb ? hitOrb.entityId : null;
  ctx.state["ovDefault"] = ctx.world.overlaps("probe", { mask: 1 }).map(e => e.id);
  ctx.state["ovOrb"] = ctx.world.overlaps("probe", { mask: 8 }).map(e => e.id);

  ctx.state["groupsOk"] = ctx.world.setCollisionGroups("wall", 2, 2);
  const gate = ctx.world.find("gate");
  ctx.state["motorPosOk"] = gate ? gate.setJointMotorPosition(1.3, 60, 8, 120) : false;
  ctx.state["motorVelOk"] = gate ? gate.setJointMotor(0.5, 100, 10) : false;
  ctx.state["disableOk"] = gate ? gate.setJointEnabled(false) : false;
  ctx.state["enableOk"] = gate ? gate.setJointEnabled(true) : false;
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "ScriptJoints").scene;
    let static_rb = || RigidBodyComponent {
        kind: RigidBodyKind::Static,
        mass: None,
        friction: None,
        restitution: None,
        ccd: false,
        lock_axes: None,
        gravity_scale: 1.0,
    };
    let box_col = |size: [f32; 3], layer: u32, mask: u32, is_trigger: bool| ColliderComponent {
        shape: ColliderShape::Box,
        size: Some(size),
        radius: None,
        height: None,
        center: [0.0; 3],
        is_trigger,
        friction: None,
        restitution: None,
        collision_layer: layer,
        collision_mask: mask,
    };
    scene.entities.push(
        EntityDoc::new("wall", "Wall")
            .with_position([0.0, 2.0, 0.0])
            .with_component(Component::RigidBody(static_rb()))
            .with_component(Component::Collider(box_col(
                [4.0, 4.0, 0.5],
                1,
                u32::MAX,
                false,
            ))),
    );
    scene.entities.push(
        EntityDoc::new("orb", "Orb")
            .with_position([0.0, 2.0, -3.0])
            .with_component(Component::Collider(box_col([2.0, 2.0, 2.0], 8, 0, true))),
    );
    scene.entities.push(
        EntityDoc::new("probe", "Probe")
            .with_position([0.0, 2.0, -3.0])
            .with_component(Component::Collider(box_col(
                [1.0, 1.0, 1.0],
                1,
                u32::MAX,
                true,
            ))),
    );
    scene.entities.push(
        EntityDoc::new("post", "Post")
            .with_position([4.0, 2.0, 0.0])
            .with_component(Component::RigidBody(static_rb())),
    );
    scene.entities.push(
        EntityDoc::new("gate", "Gate")
            .with_position([5.0, 2.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(1.0),
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 0.0,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Hinge,
                target_entity: "post".to_string(),
                local_anchor_a: [-1.0, 0.0, 0.0],
                local_anchor_b: [0.0; 3],
                axis: Some([0.0, 1.0, 0.0]),
                limits: Some([0.0, 1.55]),
                motor_target_velocity: None,
                motor_target_position: None,
                motor_stiffness: None,
                motor_damping: None,
                motor_max_force: Some(120.0),
                rest_length: None,
                stiffness: None,
                damping: None,
                contacts_enabled: false,
                enabled: true,
            })),
    );
    scene.entities.push(
        EntityDoc::new("ctrl", "Ctrl").with_component(Component::Script(ScriptComponent {
            module: "scripts/ctrl.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );

    let mut world = World::from_scene(scene, None, 11);
    world.step_tick();
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    assert!(
        world.script_errors.is_empty(),
        "unexpected script errors: {:?}",
        world.script_errors
    );
    let st = &world.entities["ctrl"].script_state;
    assert_eq!(st["hitAll"], json!("wall"));
    assert_eq!(st["hitOrb"], json!("orb"));
    assert_eq!(st["groupsOk"], json!(true));
    assert_eq!(st["motorPosOk"], json!(true));
    assert_eq!(st["motorVelOk"], json!(true));
    assert_eq!(st["disableOk"], json!(true));
    assert_eq!(st["enableOk"], json!(true));
    assert_eq!(world.entities["gate"].joint_enabled, Some(true));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v23_anim_graph_params_events_and_ik_bindings() {
    use zulvox_contract::{AnimatorComponent, IkChainSpec, parse_anim_graph_json};

    let dir = std::env::temp_dir().join(format!(
        "zulvox_v23_script_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(dir.join("scripts")).unwrap();
    fs::write(
        dir.join("scripts/anim_ctrl.ts"),
        r#"import type { ScriptContext, SimEventData } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  const actor = ctx.world.find("actor");
  if (!actor) return;
  ctx.state["paramOk"] = ctx.anim.setParam(actor, "speed", 2.0);
  ctx.state["paramRead"] = ctx.anim.getParam(actor, "speed");
  ctx.state["state0"] = actor.animState;
  ctx.state["ikOk"] = actor.setIkTarget("foot_l", [0.1, 0.25, 0.3], 0.85);
  ctx.state["ikWeightOk"] = ctx.anim.setIkWeight(actor, "foot_l", 0.6);
  ctx.state["steps"] = 0;
}
export function onEvent(ctx: ScriptContext, event: SimEventData): void {
  if (event.name === "footstep") {
    ctx.state["steps"] = Number(ctx.state["steps"] ?? 0) + 1;
  }
}
"#,
    )
    .unwrap();

    let graph_json = r#"{
        "schemaVersion": 1,
        "id": "hero_loco",
        "defaultState": "locomotion",
        "parameters": {
            "speed": { "type": "float", "default": 0.0 }
        },
        "states": {
            "locomotion": {
                "clip": "walk",
                "loop": true,
                "events": [
                    { "name": "footstep", "timeNorm": 0.25 }
                ]
            }
        },
        "transitions": []
    }"#;
    let graph = parse_anim_graph_json(graph_json).unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "V23 Script").scene;
    scene.entities.push(
        EntityDoc::new("actor", "Actor").with_component(Component::Animator(AnimatorComponent {
            clip: "idle".to_string(),
            playing: true,
            looped: true,
            speed: 1.0,
            blend_s: 0.15,
            auto_locomotion: false,
            run_speed_threshold: None,
            graph: Some("hero_loco".to_string()),
            ik_chains: vec![IkChainSpec {
                name: "foot_l".to_string(),
                root_joint: "leg_l".to_string(),
                mid_joint: None,
                tip_joint: "leg_l".to_string(),
                tip_offset: Some([0.0, -0.8, 0.0]),
                pole_vector: None,
                target: None,
                weight: 0.75,
                enabled: true,
            }],
        })),
    );
    scene.entities.push(
        EntityDoc::new("ctrl", "Ctrl").with_component(Component::Script(ScriptComponent {
            module: "scripts/anim_ctrl.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );

    let mut world = World::from_scene(scene, None, 13);
    world.register_anim_graph("hero_loco", graph);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    world.step_n(40);
    assert!(
        world.script_errors.is_empty(),
        "unexpected script errors: {:?}",
        world.script_errors
    );
    let st = &world.entities["ctrl"].script_state;
    assert_eq!(st["paramOk"], json!(true));
    assert_eq!(st["paramRead"], json!(2));
    assert_eq!(st["state0"], json!("locomotion"));
    assert_eq!(st["ikOk"], json!(true));
    assert_eq!(st["ikWeightOk"], json!(true));
    assert!(st["steps"].as_i64().unwrap_or(0) >= 1);
    assert_eq!(
        world.entities["actor"].ik_overrides["foot_l"].weight,
        Some(0.6)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v24_sequence_script_api() {
    use zulvox_contract::{SequencerComponent, parse_sequence_json};

    let dir = temp_proj("v24-seq");
    fs::write(
        dir.join("scripts/seq_ctrl.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  const lift = ctx.world.find("lift");
  if (!lift) throw new Error("missing lift");
  ctx.state.wasPlaying = ctx.sequence.isPlaying(lift);
  ctx.state.seekOk = ctx.sequence.seek(lift, 1.0);
  ctx.state.tAfterSeek = ctx.sequence.time(lift);
  ctx.state.pauseOk = lift.sequencePause();
  ctx.state.isPlayingAfterPause = lift.sequenceIsPlaying();
  ctx.state.playOk = ctx.sequence.play(lift);
  ctx.state.stopOk = lift.sequenceStop();
  ctx.state.tAfterStop = lift.sequenceTime();
}
"#,
    )
    .unwrap();
    let seq = parse_sequence_json(
        r#"{
            "schemaVersion": 1,
            "id": "s1",
            "durationS": 2.0,
            "loop": true,
            "tracks": [{
                "targetEntity": "lift",
                "property": "position",
                "keyframes": [
                    { "timeS": 0.0, "vec3": [0.0, 0.0, 0.0] },
                    { "timeS": 2.0, "vec3": [0.0, 4.0, 0.0] }
                ]
            }]
        }"#,
    )
    .unwrap();
    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "V24Seq", "space": "3d" },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    scene.entities.push(
        EntityDoc::new("lift", "Lift")
            .with_component(Component::Sequencer(SequencerComponent {
                sequence: "s1".to_string(),
                playing: true,
                looped: true,
                speed: 1.0,
                start_time_s: 0.0,
            }))
            .with_component(Component::Script(ScriptComponent {
                module: "scripts/seq_ctrl.ts".to_string(),
                props: Default::default(),
                run_while_paused: false,
            })),
    );
    let mut world = World::from_scene(scene, None, 21);
    world.register_sequence("s1".to_string(), seq);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    assert!(world.script_errors.is_empty(), "{:?}", world.script_errors);
    let st = &world.entities["lift"].script_state;
    assert_eq!(st["wasPlaying"], json!(true));
    assert_eq!(st["seekOk"], json!(true));
    assert_eq!(st["tAfterSeek"], json!(1));
    assert_eq!(st["pauseOk"], json!(true));
    assert_eq!(st["isPlayingAfterPause"], json!(false));
    assert_eq!(st["playOk"], json!(true));
    assert_eq!(st["stopOk"], json!(true));
    assert_eq!(st["tAfterStop"], json!(0));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v25_audio_dsp_commands_queue_outside_state_digest() {
    use zulvox_contract::{AudioBus, ReverbPreset};
    use zulvox_sim::AudioDspCommand;

    let dir = temp_proj("z25-audio-dsp-cmds");
    fs::write(
        dir.join("scripts/audio_ctrl.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  if (ctx.props.fire) {
    ctx.audio.setMusicState("sanctum");
    ctx.audio.setBusFilter("sfx", { lowPassHz: 4200, highPassHz: 180 });
    ctx.audio.setBusReverb("ambient", "cavern", 0.55);
    ctx.audio.setBusDucking("sfx", "music", { duckGain: 0.25, attackMs: 10, releaseMs: 180, threshold: 0.04 });
  }
}
"#,
    )
    .unwrap();

    let make_scene = |fire: bool| {
        let mut s = parse_scene_json(
            r#"{
                "schemaVersion": 1,
                "meta": { "name": "V25Audio", "space": "3d" },
                "assets": {},
                "entities": []
            }"#,
        )
        .unwrap();
        let mut props = std::collections::BTreeMap::new();
        props.insert("fire".to_string(), json!(fire));
        s.entities
            .push(
                EntityDoc::new("dj", "DJ").with_component(Component::Script(ScriptComponent {
                    module: "scripts/audio_ctrl.ts".to_string(),
                    props,
                    run_while_paused: false,
                })),
            );
        s
    };

    let mut w_quiet = World::from_scene(make_scene(false), None, 42);
    let eng1 = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w_quiet.attach_script_engine(Box::new(eng1)).unwrap();

    let mut w_dsp = World::from_scene(make_scene(true), None, 42);
    let eng2 = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w_dsp.attach_script_engine(Box::new(eng2)).unwrap();

    assert!(w_dsp.script_errors.is_empty(), "{:?}", w_dsp.script_errors);
    assert_eq!(
        w_quiet.digest(),
        w_dsp.digest(),
        "audio DSP commands must not affect StateDigest"
    );

    let cmds = w_dsp.drain_audio_dsp_commands();
    assert_eq!(cmds.len(), 4, "cmds={cmds:?}");
    assert_eq!(
        cmds[0],
        AudioDspCommand::SetMusicState {
            state: "sanctum".to_string()
        }
    );
    assert_eq!(
        cmds[1],
        AudioDspCommand::SetBusFilter {
            bus: AudioBus::Sfx,
            low_pass_hz: Some(4200.0),
            high_pass_hz: Some(180.0),
        }
    );
    assert_eq!(
        cmds[2],
        AudioDspCommand::SetBusReverb {
            bus: AudioBus::Ambient,
            preset: ReverbPreset::Cavern,
            wet: 0.55,
        }
    );
    assert_eq!(
        cmds[3],
        AudioDspCommand::SetBusDucking {
            source_bus: AudioBus::Sfx,
            target_bus: AudioBus::Music,
            duck_gain: 0.25,
            attack_ms: 10.0,
            release_ms: 180.0,
            threshold: 0.04,
        }
    );
    assert!(w_dsp.drain_audio_dsp_commands().is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v27_ai_nav_and_spline_script_api() {
    let dir = std::env::temp_dir().join(format!("zulvox-v27-script-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("scripts")).unwrap();
    fs::create_dir_all(dir.join("assets/ai")).unwrap();
    fs::write(
        dir.join("assets/ai/idle.bt.json"),
        r##"{ "schemaVersion": 1, "id": "idle_bt", "name": "Idle", "initialBlackboard": { "mode": "patrol" }, "root": { "kind": "wait", "id": "w", "durationS": 1.0 } }"##,
    )
    .unwrap();
    fs::write(
        dir.join("scripts/ai_nav.ts"),
        r#"
export default {
  init(ctx: ScriptContext) {
    ctx.ai.setBlackboard("guard", "mode", "chase");
    ctx.world.setNavObstacleEnabled("gate_obs", false);
    const pt = ctx.world.sampleSpline("rail", 0.5);
    if (pt) {
      ctx.ai.setBlackboard("guard", "midX", pt.position[0]);
    }
  }
};
"#,
    )
    .unwrap();

    let scene = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "V27Script", "space": "3d" },
            "assets": {
                "idle_bt": { "kind": "behavior", "path": "assets/ai/idle.bt.json" }
            },
            "entities": [
                {
                    "id": "guard",
                    "name": "Guard",
                    "components": {
                        "behavior": { "tree": "idle_bt", "enabled": true },
                        "script": { "module": "scripts/ai_nav.ts" }
                    }
                },
                {
                    "id": "gate_obs",
                    "name": "GateObs",
                    "components": { "navObstacle": { "extents": [1.0, 2.0, 0.4], "enabled": true } }
                },
                {
                    "id": "rail",
                    "name": "Rail",
                    "components": { "spline": { "points": [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]] } }
                }
            ]
        }"##,
    )
    .unwrap();

    let mut w = World::from_scene(scene, None, 7);
    w.set_project_save_root(Some(dir.clone()), false);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w.attach_script_engine(Box::new(eng)).unwrap();
    w.step_tick();
    assert!(w.script_errors.is_empty(), "{:?}", w.script_errors);
    assert_eq!(
        w.ai_get_blackboard("guard", "mode"),
        Some(zulvox_contract::BlackboardValue::String(
            "chase".to_string()
        ))
    );
    match w.entities["gate_obs"].components.get("navObstacle") {
        Some(Component::NavObstacle(no)) => assert!(!no.enabled),
        other => panic!("expected navObstacle, got {other:?}"),
    }
    let mid_x = w
        .ai_get_blackboard("guard", "midX")
        .and_then(|v| v.as_f32())
        .unwrap();
    assert!((mid_x - 4.0).abs() < 0.25, "expected midX~4.0, got {mid_x}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v26_entity_material_and_trail_script_api() {
    let dir = std::env::temp_dir().join(format!("zulvox-v26-script-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("scripts")).unwrap();
    fs::create_dir_all(dir.join("assets/materials")).unwrap();
    fs::write(
        dir.join("assets/materials/gold.mat.json"),
        r##"{ "schemaVersion": 1, "id": "gold", "name": "Gold", "baseColor": "#fbbf24", "metallic": 0.9, "roughness": 0.2 }"##,
    )
    .unwrap();
    let src = r#"
export default {
  init(ctx: ScriptContext) {
    ctx.entity.setMaterial("gold_mat");
    ctx.entity.setTrailEmitting(false);
    ctx.entity.clearTrail();
  },
  update(ctx: ScriptContext) {
    if (ctx.time.tick === 2) {
      ctx.entity.setTrailEmitting(true);
    }
  }
};
"#;
    fs::write(dir.join("scripts/mat_trail.ts"), src).unwrap();

    let scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "V26Script", "space": "3d" },
            "assets": {
                "gold_mat": { "kind": "material", "path": "assets/materials/gold.mat.json" }
            },
            "entities": [
                {
                    "id": "hero",
                    "name": "Hero",
                    "transform": { "position": [0.0, 0.0, 0.0] },
                    "components": {
                        "mesh": { "asset": "builtin:cube" },
                        "trail": { "widthStart": 0.3, "widthEnd": 0.05, "lifetimeS": 0.5, "emitting": true },
                        "script": { "module": "scripts/mat_trail.ts" }
                    }
                }
            ]
        }"#,
    )
    .unwrap();

    let mut w = World::from_scene(scene, None, 9);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w.attach_script_engine(Box::new(eng)).unwrap();
    w.step_tick();
    assert!(w.script_errors.is_empty(), "{:?}", w.script_errors);
    let hero = &w.entities["hero"];
    match hero.components.get("mesh") {
        Some(Component::Mesh(m)) => assert_eq!(m.material.as_deref(), Some("gold_mat")),
        other => panic!("expected mesh, got {other:?}"),
    }
    assert!(!w.vfx.trail("hero").unwrap().config.emitting);
    assert_eq!(w.vfx.trail("hero").unwrap().points.len(), 0);
    w.step_n(3);
    assert!(w.vfx.trail("hero").unwrap().config.emitting);
    assert!(w.vfx.trail("hero").unwrap().points.len() >= 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v30_dialogue_camera_and_hit_reaction_script_api() {
    use zulvox_contract::{Component, EntityDoc, VirtualCameraComponent, parse_dialogue_json};

    let dir = temp_proj("v30-dlg-cam");
    fs::write(
        dir.join("scripts/v30.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state["started"] = ctx.dialogue.start("brief");
  ctx.state["node0"] = ctx.dialogue.currentNode();
  ctx.state["chose"] = ctx.dialogue.choose(0);
  ctx.state["flag"] = ctx.dialogue.getFlag("briefed");
  ctx.state["cnt"] = ctx.dialogue.addCounter("score", 5);
  ctx.state["camOk"] = ctx.camera.activate("vcam_close");
  ctx.state["shakeOk"] = ctx.camera.shake(0.5, 0.4);
  ctx.state["activeCam"] = ctx.camera.activeId();
  ctx.state["hrOk"] = ctx.anim.triggerHitReaction("hero", [0, 0, -1], 0.3);
}
"#,
    )
    .unwrap();

    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": {
                "name": "V30Script",
                "space": "3d",
                "strings": { "s": "NPC", "g": "Hi", "c": "Yes", "d": "Bye" }
            },
            "assets": {},
            "entities": [
                {
                    "id": "hero",
                    "name": "Hero",
                    "transform": { "position": [0.0, 0.0, 0.0] },
                    "components": { "script": { "module": "scripts/v30.ts" } }
                }
            ]
        }"#,
    )
    .unwrap();
    scene
        .entities
        .push(
            EntityDoc::new("vcam_close", "Close").with_component(Component::VirtualCamera(
                VirtualCameraComponent {
                    enabled: false,
                    priority: 15,
                    target: Some("hero".to_string()),
                    ..Default::default()
                },
            )),
        );
    let dlg = parse_dialogue_json(
        r#"{
            "schemaVersion": 1,
            "id": "brief",
            "name": "Brief",
            "entryNode": "greet",
            "nodes": [
                {
                    "id": "greet",
                    "speakerKey": "@s",
                    "lineKey": "@g",
                    "choices": [
                        {
                            "id": "yes",
                            "textKey": "@c",
                            "next": "done",
                            "effects": [{ "op": "set-flag", "key": "briefed", "value": true }]
                        }
                    ]
                },
                { "id": "done", "speakerKey": "@s", "lineKey": "@d", "end": true }
            ]
        }"#,
    )
    .unwrap();

    let mut w = World::from_scene(scene, None, 13);
    w.register_dialogue("brief".to_string(), dlg);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w.attach_script_engine(Box::new(eng)).unwrap();
    assert!(w.script_errors.is_empty(), "{:?}", w.script_errors);
    let st = &w.entities["hero"].script_state;
    assert_eq!(st["started"], json!(true));
    assert_eq!(st["node0"], json!("greet"));
    assert_eq!(st["chose"], json!(true));
    assert_eq!(st["flag"], json!(true));
    assert_eq!(st["cnt"], json!(5));
    assert_eq!(st["camOk"], json!(true));
    assert_eq!(st["shakeOk"], json!(true));
    assert_eq!(st["activeCam"], json!("vcam_close"));
    assert_eq!(st["hrOk"], json!(true));
    assert!(w.entities["hero"].hit_reaction.is_some());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v31_multiscene_spritesheet_and_input_script_api() {
    use zulvox_contract::{SpriteAnimatorComponent, parse_spritesheet_json};
    let dir = temp_proj("v31-api");
    fs::create_dir_all(dir.join("scripts")).unwrap();
    fs::write(
        dir.join("scripts/v31_test.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.subAdded = ctx.world.loadSubScene("scenes/chunk.scene.json", "sub1");
  ctx.state.hasSub = "sub1" in ctx.world.loadedSubScenes;
  ctx.state.subRemoved = ctx.world.unloadSubScene("sub1");
  ctx.state.animOk = ctx.spriteAnim.play(ctx.entity, "walk", { loop: true, restart: true });
  ctx.state.animSpeed = ctx.spriteAnim.setSpeed(ctx.entity, 1.5);
  ctx.state.animClip = ctx.spriteAnim.currentClip(ctx.entity);
  ctx.state.animFrame = ctx.spriteAnim.currentFrame(ctx.entity);
  ctx.state.entClip = ctx.entity.spriteAnimClip;
  ctx.state.rebindOk = ctx.input.rebind("jump", ["KeyK"]);
  ctx.state.bindings = ctx.input.getBindings();
  ctx.input.rumble(0.5, 0.25, 100);
  ctx.state.trig = ctx.input.isTriggered("jump");
  ctx.state.jtrig = ctx.input.justTriggered("jump");
  ctx.state.queued = ctx.world.loadScene("scenes/next.scene.json", 0.2);
}
"#,
    )
    .unwrap();
    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "V31", "space": "2d" },
            "entities": [
                {
                    "id": "hero",
                    "name": "Hero",
                    "persistent": true,
                    "components": {
                        "script": { "module": "scripts/v31_test.ts" }
                    }
                }
            ]
        }"#,
    )
    .unwrap();
    if let Some(hero) = scene.entity_mut("hero") {
        hero.components
            .insert(Component::SpriteAnimator(SpriteAnimatorComponent {
                sheet: "hero_sheet".to_string(),
                clip: "idle".to_string(),
                ..Default::default()
            }));
    }
    let sheet = parse_spritesheet_json(
        r#"{
            "schemaVersion": 1,
            "id": "hero_sheet",
            "name": "Hero",
            "texture": "assets/h.png",
            "sheetWidth": 32,
            "sheetHeight": 16,
            "frameWidth": 16,
            "frameHeight": 16,
            "columns": 2,
            "rows": 1,
            "clips": [
                { "name": "idle", "frames": [0], "fps": 8.0, "loop": true },
                { "name": "walk", "frames": [1], "fps": 8.0, "loop": true }
            ]
        }"#,
    )
    .unwrap();
    let mut chunk = parse_scene_json(
        r#"{ "schemaVersion": 1, "meta": { "name": "Chunk", "space": "2d" }, "entities": [] }"#,
    )
    .unwrap();
    chunk.entities.push(EntityDoc::new("prop", "Prop"));
    let mut next = parse_scene_json(
        r#"{ "schemaVersion": 1, "meta": { "name": "Next", "space": "2d" }, "entities": [] }"#,
    )
    .unwrap();
    next.entities.push(EntityDoc::new("hero", "Hero"));

    let mut w = World::from_scene(scene, None, 21);
    w.set_active_scene_path("scenes/start.scene.json");
    w.register_spritesheet("hero_sheet".to_string(), sheet);
    w.register_scene("scenes/chunk.scene.json", chunk);
    w.register_scene("scenes/next.scene.json", next);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w.attach_script_engine(Box::new(eng)).unwrap();
    assert!(w.script_errors.is_empty(), "{:?}", w.script_errors);
    let st = &w.entities["hero"].script_state;
    assert_eq!(st["subAdded"], json!(1));
    assert_eq!(st["hasSub"], json!(true));
    assert_eq!(st["subRemoved"], json!(1));
    assert_eq!(st["animOk"], json!(true));
    assert_eq!(st["animSpeed"], json!(true));
    assert_eq!(st["animClip"], json!("walk"));
    assert_eq!(st["animFrame"], json!(0));
    assert_eq!(st["entClip"], json!("walk"));
    assert_eq!(st["rebindOk"], json!(true));
    assert_eq!(st["bindings"]["jump"], json!(["KeyK"]));
    assert_eq!(st["trig"], json!(false));
    assert_eq!(st["jtrig"], json!(false));
    assert_eq!(st["queued"], json!(true));
    assert_eq!(w.drain_rumble_commands().len(), 1);
    w.step_n(1);
    assert_eq!(w.scene_generation, 1);
    assert_eq!(
        w.active_scene_path.as_deref(),
        Some("scenes/next.scene.json")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v32_combat_inventory_vehicle_script_api() {
    use zulvox_contract::{
        Component, DestructibleComponent, EntityDoc, ForceVolumeComponent, HitboxComponent,
        HurtboxComponent, InventoryComponent, StatsComponent, VehicleComponent, parse_items_json,
    };

    let dir = temp_proj("v32-api");
    fs::write(
        dir.join("scripts/rpg.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.damaged = ctx.combat.applyDamage("hero", 20, { knockback: [0, 1, -2], hitId: "s1" });
  ctx.state.hpAfterDmg = ctx.combat.getStat("hero", "hp");
  ctx.state.healed = ctx.combat.heal("hero", 10);
  ctx.state.hpAfterHeal = ctx.combat.getStat("hero", "hp");
  ctx.state.buffOk = ctx.combat.applyEffect("hero", { id: "atk_up", stat: "attack", op: "add", value: 5, durationS: 2.0 });
  ctx.state.atkEff = ctx.combat.getStat("hero", "attack");
  ctx.state.hbOff = ctx.combat.setHitboxActive("hero", false);
  ctx.state.fvOff = ctx.combat.setForceVolumeEnabled("wind", false);
  ctx.state.added = ctx.inventory.add("hero", "shard", 3);
  ctx.state.countBefore = ctx.inventory.count("hero", "shard");
  ctx.state.removed = ctx.inventory.remove("hero", "shard", 1);
  ctx.state.countAfter = ctx.inventory.count("hero", "shard");
  ctx.state.unownedEquip = ctx.inventory.equip("hero", "hand_r", "lantern");
  ctx.state.addedLantern = ctx.inventory.add("hero", "lantern", 1);
  ctx.state.equipped = ctx.inventory.equip("hero", "hand_r", "lantern");
  ctx.state.lootLen = ctx.inventory.rollLoot("hero", "crate_loot").length;
  ctx.state.unequipped = ctx.inventory.unequip("hero", "hand_r");
  ctx.state.vehOk = ctx.vehicle.setControls("skiff", 0.75, -0.25, 0.0);
  ctx.state.vehState = ctx.vehicle.getState("skiff");
  ctx.state.broken = ctx.combat.damageDestructible("urn", 99);
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "V32Api").scene;
    scene.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_component(Component::Script(ScriptComponent {
                module: "scripts/rpg.ts".to_string(),
                props: Default::default(),
                run_while_paused: false,
            }))
            .with_component(Component::Stats(StatsComponent {
                hp: 100.0,
                max_hp: 100.0,
                attributes: [("attack".to_string(), 10.0)].into_iter().collect(),
                ..Default::default()
            }))
            .with_component(Component::Hitbox(HitboxComponent::default()))
            .with_component(Component::Hurtbox(HurtboxComponent::default()))
            .with_component(Component::Inventory(InventoryComponent {
                database: "items".to_string(),
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("wind", "Wind")
            .with_component(Component::ForceVolume(ForceVolumeComponent::default())),
    );
    scene.entities.push(
        EntityDoc::new("skiff", "Skiff")
            .with_component(Component::Vehicle(VehicleComponent::default())),
    );
    scene.entities.push(
        EntityDoc::new("urn", "Urn").with_component(Component::Destructible(
            DestructibleComponent {
                hp: 10.0,
                max_hp: 10.0,
                shard_count: 3,
                ..Default::default()
            },
        )),
    );
    let db = parse_items_json(
        r##"{
            "schemaVersion": 1,
            "id": "items",
            "name": "Items",
            "items": [
                { "id": "lantern", "nameKey": "@l", "equipSlot": "hand_r", "meshAsset": "builtin:sphere" },
                { "id": "shard", "nameKey": "@s", "stackable": true, "maxStack": 10 }
            ],
            "lootTables": [
                { "id": "crate_loot", "rolls": 2, "entries": [{ "item": "shard", "weight": 1.0, "minCount": 1, "maxCount": 2 }] }
            ]
        }"##,
    )
    .unwrap();

    let mut w = World::from_scene(scene, None, 29);
    w.register_item_database("items".to_string(), db);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w.attach_script_engine(Box::new(eng)).unwrap();
    assert!(w.script_errors.is_empty(), "{:?}", w.script_errors);

    let st = &w.entities["hero"].script_state;
    assert_eq!(st["damaged"], json!(true));
    assert_eq!(st["hpAfterDmg"], json!(80));
    assert_eq!(st["healed"], json!(true));
    assert_eq!(st["hpAfterHeal"], json!(90));
    assert_eq!(st["buffOk"], json!(true));
    assert_eq!(st["atkEff"], json!(15));
    assert_eq!(st["hbOff"], json!(true));
    assert_eq!(st["fvOff"], json!(true));
    assert_eq!(st["added"], json!(3));
    assert_eq!(st["countBefore"], json!(3));
    assert_eq!(st["removed"], json!(1));
    assert_eq!(st["countAfter"], json!(2));
    assert_eq!(st["unownedEquip"], json!(false));
    assert_eq!(st["addedLantern"], json!(1));
    assert_eq!(st["equipped"], json!(true));
    assert_eq!(st["lootLen"], json!(2));
    assert_eq!(st["unequipped"], json!(true));
    assert_eq!(st["vehOk"], json!(true));
    assert_eq!(st["vehState"]["throttle"], json!(0.75));
    assert_eq!(st["broken"], json!(true));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v34_ctx_ui_and_sprite_overrides_typecheck_and_leave_digest_invariant() {
    use zulvox_contract::{
        SpriteAnimatorComponent, SpriteComponent, UiDocument, UiNode, UiNodeKind,
        parse_spritesheet_json,
    };

    let dir = temp_proj("v34-ui-sprite");
    fs::write(
        dir.join("scripts/ui_sprite.ts"),
        r##"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  if (!ctx.ui.exists("label")) throw new Error("expected label");
  ctx.ui.setVisible("label", false);
  ctx.ui.setText("label", "Paused!");
  ctx.ui.setImage("icon", "icon_alt");
  ctx.ui.setValue("hp", 0.5);
  ctx.ui.setStyle("label", { color: "#facc15", fontSize: 20, imageRendering: "pixelated" });
  ctx.ui.focus("icon");

  if (ctx.entity.spriteVisible) throw new Error("expected initial spriteVisible=false");
  ctx.entity.setSpriteAsset("hero_alt", "hero_sheet");
  ctx.entity.setSpriteFlip(true, false);
  ctx.entity.setSpriteColor("#38bdf8", 0.8);
  ctx.entity.setSpritePalette("lut_cool");
  ctx.entity.setSpriteVisible(true);
  if (!ctx.entity.spriteVisible) throw new Error("expected spriteVisible=true after override");
}
"##,
    )
    .unwrap();

    let tc = typecheck_project(&dir, true);
    assert_eq!(tc.engine, "tsc+oxc");
    assert!(
        tc.ok,
        "v34 ui/sprite script failed typecheck: {:?}",
        tc.diagnostics
    );

    let make_scene = |with_script: bool| {
        let mut s = parse_scene_json(
            r#"{
                "schemaVersion": 1,
                "meta": { "name": "V34UiSprite", "space": "2d" },
                "assets": {},
                "entities": []
            }"#,
        )
        .unwrap();
        let mut label = UiNode {
            id: "label".to_string(),
            kind: UiNodeKind::Text,
            text: Some("Default".to_string()),
            ..Default::default()
        };
        label
            .bindings
            .insert("text".to_string(), "{state.hero.t}".to_string());
        let icon = UiNode {
            id: "icon".to_string(),
            kind: UiNodeKind::Image,
            image_asset: Some("icon_base".to_string()),
            ..Default::default()
        };
        let hp = UiNode {
            id: "hp".to_string(),
            kind: UiNodeKind::ProgressBar,
            value: Some(1.0),
            ..Default::default()
        };
        s.ui = Some(UiDocument {
            schema_version: 1,
            id: "hud".to_string(),
            name: "HUD".to_string(),
            root: UiNode {
                id: "root".to_string(),
                kind: UiNodeKind::Container,
                children: vec![label, icon, hp],
                ..Default::default()
            },
        });
        let mut hero = EntityDoc::new("hero", "Hero")
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("hero_base".to_string()),
                visible: false,
                ..Default::default()
            }))
            .with_component(Component::SpriteAnimator(SpriteAnimatorComponent {
                sheet: "hero_sheet".to_string(),
                clip: "idle".to_string(),
                ..Default::default()
            }));
        if with_script {
            hero.components.insert(Component::Script(ScriptComponent {
                module: "scripts/ui_sprite.ts".to_string(),
                props: Default::default(),
                run_while_paused: false,
            }));
        }
        s.entities.push(hero);
        s
    };

    let sheet = parse_spritesheet_json(
        r#"{
            "schemaVersion": 1,
            "id": "hero_sheet",
            "name": "Hero",
            "texture": "assets/h.png",
            "sheetWidth": 32,
            "sheetHeight": 16,
            "frameWidth": 16,
            "frameHeight": 16,
            "columns": 2,
            "rows": 1,
            "clips": [
                { "name": "idle", "frames": [0], "fps": 8.0, "loop": true }
            ]
        }"#,
    )
    .unwrap();

    let mut w_base = World::from_scene(make_scene(false), None, 9);
    w_base.register_spritesheet("hero_sheet".to_string(), sheet.clone());

    let mut w_script = World::from_scene(make_scene(true), None, 9);
    w_script.register_spritesheet("hero_sheet".to_string(), sheet);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    w_script.attach_script_engine(Box::new(eng)).unwrap();
    assert!(
        w_script.script_errors.is_empty(),
        "{:?}",
        w_script.script_errors
    );

    // StateDigest must be 100% bit-exact invariant.
    assert_eq!(w_script.digest(), w_base.digest());
    w_script.step_n(4);
    w_base.step_n(4);
    assert_eq!(w_script.digest(), w_base.digest());

    // Verify overrides & focus drain.
    assert_eq!(
        w_script.take_pending_ui_focus(),
        Some(Some("icon".to_string()))
    );
    let eff_ui = w_script.apply_ui_overrides(w_script.scene.ui.as_ref().unwrap());
    assert!(!eff_ui.root.children[0].visible);
    assert_eq!(eff_ui.root.children[0].text.as_deref(), Some("Paused!"));
    assert!(eff_ui.root.children[0].bindings.is_empty());
    assert_eq!(
        eff_ui.root.children[0].style.color.as_deref(),
        Some("#facc15")
    );
    assert_eq!(
        eff_ui.root.children[1].image_asset.as_deref(),
        Some("icon_alt")
    );
    assert_eq!(eff_ui.root.children[2].value, Some(0.5));

    assert_eq!(w_script.effective_sprite_visible("hero"), Some(true));
    assert_eq!(
        w_script.sprite_overrides["hero"].asset,
        Some(Some("hero_alt".to_string()))
    );
    assert_eq!(w_script.sprite_overrides["hero"].flip_x, Some(true));
    assert_eq!(w_script.sprite_overrides["hero"].flip_y, Some(false));
    assert_eq!(
        w_script.sprite_overrides["hero"].color,
        Some(Some("#38bdf8".to_string()))
    );
    assert_eq!(
        w_script.sprite_overrides["hero"].palette_lut,
        Some(Some("lut_cool".to_string()))
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v34_audio_music_bus_stem_and_modal_pause_script_api() {
    use zulvox_contract::{
        AudioBus, ColliderComponent, ColliderShape, ControllerComponent, ControllerKind,
        SpriteComponent,
    };
    use zulvox_sim::AudioDspCommand;

    let dir = temp_proj("v34-audio-pause");
    fs::write(
        dir.join("scripts/pause_mgr.ts"),
        r#"import type { ScriptContext, SimEventData } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.pausedTicks = 0;
  ctx.state.livePaused = false;
  ctx.state.maskedJump = true;
  ctx.state.maskedAxis = [1, 1];
  ctx.state.popped = null;
  ctx.audio.playMusic("bgm_boss", {
    bus: "music",
    volume: 0.85,
    loop: true,
    loopStartS: 1.5,
    loopEndS: 16.0,
    persistent: true,
  });
  ctx.audio.stopBus("sfx");
  ctx.audio.restartStem("drums");
}

export function update(ctx: ScriptContext, _dt: number): void {
  if (ctx.time.simulationPaused) {
    ctx.state.pausedTicks = (ctx.state.pausedTicks as number) + 1;
    ctx.state.maskedJump = ctx.input.held("jump");
    ctx.state.maskedAxis = ctx.input.axis("move");
  }
}

export function onEvent(ctx: ScriptContext, ev: SimEventData): void {
  if (ev.name === "enter-pause") {
    ctx.time.setSimulationPaused(true);
    ctx.state.livePaused = ctx.time.simulationPaused;
    ctx.input.pushContext("pause_menu");
  } else if (ev.name === "exit-pause") {
    ctx.time.setSimulationPaused(false);
    ctx.state.popped = ctx.input.popContext();
  }
}
"#,
    )
    .unwrap();
    fs::write(
        dir.join("scripts/gameplay_ent.ts"),
        r#"import type { ScriptContext, SimEventData } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.ticks = 0;
  ctx.state.events = 0;
}

export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.ticks = (ctx.state.ticks as number) + 1;
}

export function onEvent(ctx: ScriptContext, _ev: SimEventData): void {
  ctx.state.events = (ctx.state.events as number) + 1;
}
"#,
    )
    .unwrap();

    let tc = typecheck_project(&dir, true);
    assert_eq!(tc.engine, "tsc+oxc");
    assert!(
        tc.ok,
        "v34 audio/pause script failed typecheck: {:?}",
        tc.diagnostics
    );

    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "V34Pause", "space": "2d", "tickRate": 60 },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    scene.entities.push(
        EntityDoc::new("pause_mgr", "PauseMgr").with_component(Component::Script(
            ScriptComponent {
                module: "scripts/pause_mgr.ts".to_string(),
                props: Default::default(),
                run_while_paused: true,
            },
        )),
    );
    scene.entities.push(
        EntityDoc::new("enemy", "Enemy").with_component(Component::Script(ScriptComponent {
            module: "scripts/gameplay_ent.ts".to_string(),
            props: Default::default(),
            run_while_paused: false,
        })),
    );
    scene.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("hero".to_string()),
                ..Default::default()
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Capsule2d,
                size: None,
                radius: Some(0.3),
                height: Some(1.0),
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character2d,
                speed: 6.0,
                jump: 8.0,
                ..Default::default()
            })),
    );

    let mut world = World::from_scene(scene, None, 31);
    let eng = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();
    assert!(world.script_errors.is_empty(), "{:?}", world.script_errors);

    // Check GAP-6 audio commands queued during init.
    let cmds = world.drain_audio_dsp_commands();
    assert_eq!(
        cmds,
        vec![
            AudioDspCommand::PlayMusic {
                asset: "bgm_boss".to_string(),
                bus: AudioBus::Music,
                volume: 0.85,
                looped: true,
                loop_start_s: Some(1.5),
                loop_end_s: Some(16.0),
                persistent: true,
            },
            AudioDspCommand::StopBus { bus: AudioBus::Sfx },
            AudioDspCommand::RestartStem {
                stem: "drums".to_string(),
            },
        ]
    );

    // Run 2 unpaused ticks.
    world.step_n(2);
    assert_eq!(world.entities["enemy"].script_state["ticks"], json!(2));

    // Pause via event -> pause_mgr sets simulationPaused = true and pushes "pause_menu".
    world.emit_event("enter-pause", None, None, json!({}));
    world.step_tick();
    assert!(world.simulation_paused());
    assert_eq!(
        world.entities["pause_mgr"].script_state["livePaused"],
        json!(true)
    );
    assert_eq!(world.input.context, "pause_menu");
    // enemy's update runs on that tick BEFORE enter-pause event is handled in onEvent,
    // and onEvent for enemy runs on that tick too (it wasn't paused yet at start of tick).
    let enemy_ticks_at_pause = world.entities["enemy"].script_state["ticks"]
        .as_i64()
        .unwrap();
    let enemy_events_at_pause = world.entities["enemy"].script_state["events"]
        .as_i64()
        .unwrap();
    let hero_pos_at_pause = world.entities["hero"].transform.position;

    // Now spawn a new !run_while_paused entity while paused: its init(ctx) MUST NOT run yet!
    world
        .spawn_entity(
            EntityDoc::new("late_enemy", "LateEnemy").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/gameplay_ent.ts".to_string(),
                    props: Default::default(),
                    run_while_paused: false,
                },
            )),
        )
        .unwrap();

    // Send gameplay inputs and targeted/broadcast events while paused:
    world.apply_input(InputCommand {
        action: "jump".to_string(),
        pressed: Some(true),
        axis: None,
        frames: Some(10),
    });
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(10),
    });
    world.emit_targeted_event("ping", None, "enemy".to_string(), json!({}));
    world.step_n(5);

    // Verify enemy did NOT tick or receive targeted onEvent, late_enemy was NOT initialized,
    // hero did NOT fall/move, pause_mgr DID tick, and jump/move were masked!
    assert_eq!(
        world.entities["enemy"].script_state["ticks"]
            .as_i64()
            .unwrap(),
        enemy_ticks_at_pause
    );
    assert_eq!(
        world.entities["enemy"].script_state["events"]
            .as_i64()
            .unwrap(),
        enemy_events_at_pause
    );
    assert!(!world.script_initialized.contains("late_enemy"));
    assert_eq!(world.entities["hero"].transform.position, hero_pos_at_pause);
    assert_eq!(
        world.entities["pause_mgr"].script_state["pausedTicks"],
        json!(5)
    );
    assert_eq!(
        world.entities["pause_mgr"].script_state["maskedJump"],
        json!(false)
    );
    assert_eq!(
        world.entities["pause_mgr"].script_state["maskedAxis"],
        json!([0, 0])
    );

    // Unpause via event -> pops context back to "gameplay", enemy resumes & late_enemy initializes.
    world.emit_event("exit-pause", None, None, json!({}));
    world.step_tick();
    assert!(!world.simulation_paused());
    assert_eq!(world.input.context, "gameplay");
    assert_eq!(
        world.entities["pause_mgr"].script_state["popped"],
        json!("gameplay")
    );
    world.step_tick();
    assert!(world.script_initialized.contains("late_enemy"));
    assert!(
        world.entities["enemy"].script_state["ticks"]
            .as_i64()
            .unwrap()
            > enemy_ticks_at_pause
    );

    let _ = fs::remove_dir_all(&dir);
}
