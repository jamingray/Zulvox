use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use zulvox_contract::{
    Component, EntityDoc, SceneDocument, SceneKind, SceneMeta, SceneSpace, ScriptComponent,
};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig};
use zulvox_sim::{ScriptEngine, World};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn script_scene(name: &str, entity_id: &str, module: &str) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new(entity_id, entity_id).with_component(Component::Script(
                ScriptComponent {
                    module: module.to_string(),
                    props: BTreeMap::new(),
                    run_while_paused: false,
                },
            )),
        ],
        ui: None,
    }
}

#[test]
fn d3_module_level_counter_restores_deterministically_without_duplicate_init() {
    let tmp = TempDir::new("d3-mod-restore");
    let root = tmp.path();
    fs::create_dir_all(root.join("scripts")).unwrap();

    fs::write(
        root.join("scripts/counter.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

let moduleCounter = 0;

export function init(ctx: ScriptContext): void {
  ctx.state.initCount = ((ctx.state.initCount as number) || 0) + 1;
  ctx.state.stateCounter = 0;
  ctx.events.emit("init-once", { id: ctx.entity.id });
  ctx.world.spawn({ id: "init_marker", name: "InitMarker", position: [0, 1, 0] });
}

export function update(ctx: ScriptContext, _dt: number): void {
  moduleCounter += 1;
  ctx.state.moduleSnapshot = moduleCounter;
  ctx.state.stateCounter = ((ctx.state.stateCounter as number) || 0) + 1;
  (globalThis as Record<string, unknown>).__leakedGlobal = moduleCounter * 10;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/scene_b_only.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.inB = true;
}
"#,
    )
    .unwrap();

    let scene_a = script_scene("SceneA", "actor", "scripts/counter.ts");
    let scene_b = script_scene("SceneB", "actor_b", "scripts/scene_b_only.ts");

    let mut world = World::from_scene(scene_a, None, 123);
    world.register_scene("scenes/b.scene.json", scene_b);
    let engine =
        QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(engine)).unwrap();

    // Capture baseline tick-0 snapshot before running update ticks (init already ran once).
    let snap0 = world.snapshot().unwrap();
    assert_eq!(world.entities["actor"].script_state["initCount"], json!(1));
    assert!(world.entities.contains_key("init_marker"));
    assert_eq!(
        world.events_since(0, Some("init-once"), 16).len(),
        1,
        "init must emit exactly once"
    );

    // Step 3 ticks forward (moduleCounter becomes 3, __leakedGlobal becomes 30).
    world.step_n(3);
    assert_eq!(
        world.entities["actor"].script_state["moduleSnapshot"],
        json!(3)
    );
    assert_eq!(
        world.entities["actor"].script_state["stateCounter"],
        json!(3)
    );

    // Also transition to Scene B (which loads scripts/scene_b_only.ts) before restoring Scene A!
    assert!(world.queue_scene_transition("scenes/b.scene.json", 0.0));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "SceneB");
    assert!(
        world
            .script_stats()
            .unwrap()
            .loaded_modules
            .contains(&"scripts/scene_b_only.ts".to_string())
    );

    // Restore snap0: Context recreates, moduleCounter resets to 0, scene_b_only.ts is unloaded,
    // and init() must NOT re-run because "actor" is already in world.script_initialized!
    world.restore(&snap0).unwrap();
    assert_eq!(world.scene.meta.name, "SceneA");
    let stats_after_restore = world.script_stats().unwrap();
    assert_eq!(
        stats_after_restore.loaded_modules,
        vec!["scripts/counter.ts".to_string()],
        "restore must drop scene B modules and keep only Scene A modules"
    );
    assert_eq!(world.entities["actor"].script_state["initCount"], json!(1));
    assert_eq!(
        world.events_since(0, Some("init-once"), 16).len(),
        1,
        "restore must not re-run init() or duplicate init events"
    );

    // Step 3 ticks again from snap0 and compare against an uninterrupted fresh World!
    world.step_n(3);
    let mut fresh = World::from_scene(
        script_scene("SceneA", "actor", "scripts/counter.ts"),
        None,
        123,
    );
    let fresh_eng =
        QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
    fresh.attach_script_engine(Box::new(fresh_eng)).unwrap();
    fresh.step_n(3);

    assert_eq!(world.entities["actor"].script_state["initCount"], json!(1));
    assert_eq!(
        world.entities["actor"].script_state["moduleSnapshot"],
        json!(3)
    );
    assert_eq!(
        world.entities["actor"].script_state["stateCounter"],
        json!(3)
    );
    assert_eq!(world.digest_v2(), fresh.digest_v2());
}

#[test]
fn d3_module_level_mutation_emits_authoring_diagnostic() {
    let tmp = TempDir::new("d3-mod-diag");
    let root = tmp.path();
    fs::create_dir_all(root.join("scripts")).unwrap();

    fs::write(
        root.join("scripts/leaky.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

let badCounter = 0;
export const sharedBag = { count: 0 };

export function update(ctx: ScriptContext, _dt: number): void {
  badCounter += 1;
  sharedBag.count += 1;
  (globalThis as Record<string, unknown>).leakyGlobal = badCounter;
  ctx.state.c = badCounter;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/clean.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

const STEP = 1;

export function init(ctx: ScriptContext): void {
  ctx.state.c = 0;
}

export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.c = ((ctx.state.c as number) || 0) + STEP;
}
"#,
    )
    .unwrap();

    // Leaky module emits ZSC_MODULE_LEVEL_STATE into warnings & world.script_logs.
    let mut w_leaky = World::from_scene(script_scene("Leaky", "e1", "scripts/leaky.ts"), None, 1);
    let eng_leaky =
        QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
    w_leaky.attach_script_engine(Box::new(eng_leaky)).unwrap();
    w_leaky.step_n(2);

    let has_log_warn = w_leaky.script_logs.iter().any(|l| {
        l.level == "warn"
            && l.data
                .as_ref()
                .and_then(|d| d.get("code"))
                .and_then(|c| c.as_str())
                == Some("ZSC_MODULE_LEVEL_STATE")
    });
    assert!(
        has_log_warn,
        "expected ZSC_MODULE_LEVEL_STATE warning in script_logs, got: {:?}",
        w_leaky.script_logs
    );
    // Should detect both static `badCounter` and runtime `sharedBag` / `globalThis.leakyGlobal`.
    let warn_count = w_leaky
        .script_logs
        .iter()
        .filter(|l| {
            l.data
                .as_ref()
                .and_then(|d| d.get("code"))
                .and_then(|c| c.as_str())
                == Some("ZSC_MODULE_LEVEL_STATE")
        })
        .count();
    assert!(
        warn_count >= 2,
        "expected static + runtime warnings, got {warn_count}"
    );

    // Clean ctx.state-only script emits zero ZSC_MODULE_LEVEL_STATE warnings.
    let mut w_clean = World::from_scene(script_scene("Clean", "e1", "scripts/clean.ts"), None, 1);
    let eng_clean =
        QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
    w_clean.attach_script_engine(Box::new(eng_clean)).unwrap();
    w_clean.step_n(3);
    assert!(
        !w_clean.script_logs.iter().any(|l| l.level == "warn"),
        "unexpected warning on clean script: {:?}",
        w_clean.script_logs
    );
}

#[test]
fn d3_on_world_restored_is_atomic_when_restore_module_fails() {
    let tmp = TempDir::new("d3-atomic-restore");
    let root = tmp.path();
    fs::create_dir_all(root.join("scripts")).unwrap();

    fs::write(
        root.join("scripts/good.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.count = 0;
}

export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.count = ((ctx.state.count as number) || 0) + 1;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/broken.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

throw new Error("top-level restore failure");

export function update(_ctx: ScriptContext, _dt: number): void {}
"#,
    )
    .unwrap();

    let mut w_good = World::from_scene(script_scene("Good", "actor", "scripts/good.ts"), None, 7);
    let mut w_bad = World::from_scene(
        script_scene("Bad", "bad_actor", "scripts/broken.ts"),
        None,
        8,
    );

    let mut engine =
        QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
    engine.init_world(&mut w_good).unwrap();
    engine.step_scripts(&mut w_good, 1.0 / 60.0, &[]);
    assert_eq!(w_good.entities["actor"].script_state["count"], json!(1));

    // Restoring a world whose module throws during top-level eval must return Err
    // AND leave the prior context, loaded modules, and hooks completely intact.
    let err = engine
        .on_world_restored(&mut w_bad)
        .expect_err("broken module should fail on_world_restored");
    assert!(
        err.contains("scripts/broken.ts"),
        "expected failing module name in error: {err}"
    );
    assert_eq!(
        engine.stats().loaded_modules,
        vec!["scripts/good.ts".to_string()],
        "prior loaded_modules must remain intact on failed restore"
    );

    // Prior JS context & update hook still work normally on w_good.
    engine.step_scripts(&mut w_good, 1.0 / 60.0, &[]);
    assert_eq!(w_good.entities["actor"].script_state["count"], json!(2));
}
