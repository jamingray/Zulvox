use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use zulvox_contract::{Component, EntityDoc, ProjectTemplate, ScriptComponent, generate_template};
use zulvox_script::{QuickJsScriptEngine, QuickJsScriptEngineFactory, ScriptConfig};
use zulvox_sim::World;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()));
        fs::create_dir_all(dir.join("scripts")).expect("create scripts dir");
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

#[test]
fn s1_script_free_to_scripted_transition_and_entity2_init_failure_preserves_prior_state() {
    let tmp = TempDir::new("zulvox-s1-qjs");
    let root = tmp.path();

    fs::write(
        root.join("scripts/title_ok.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.count = 10;
}
export function update(ctx: ScriptContext, _dt: number): void {
  ctx.state.count = (ctx.state.count as number) + 1;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/e1_ok.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.e1Init = true;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/e2_throw.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(_ctx: ScriptContext): void {
  throw new Error("entity 2 init exploded");
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("scripts/e2_syntax_bad.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  const broken = ;
}
"#,
    )
    .unwrap();

    // Script-free title scene.
    let title_scene = generate_template(ProjectTemplate::ThreeDEmpty, "Title").scene;

    // Scripted gameplay scene A.
    let mut scene_a = generate_template(ProjectTemplate::ThreeDEmpty, "SceneA").scene;
    scene_a
        .entities
        .push(
            EntityDoc::new("counter_a", "Counter A").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/title_ok.ts".to_string(),
                    props: BTreeMap::new(),
                    run_while_paused: false,
                },
            )),
        );

    // Broken scene B1: entity 1 succeeds in init(), entity 2 throws in init().
    let mut scene_b_init_fail =
        generate_template(ProjectTemplate::ThreeDEmpty, "SceneBInitFail").scene;
    scene_b_init_fail
        .entities
        .push(
            EntityDoc::new("a_first", "First").with_component(Component::Script(ScriptComponent {
                module: "scripts/e1_ok.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
        );
    scene_b_init_fail
        .entities
        .push(
            EntityDoc::new("z_second", "Second").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/e2_throw.ts".to_string(),
                    props: BTreeMap::new(),
                    run_while_paused: false,
                },
            )),
        );

    // Broken scene B2: entity 1 valid TS, entity 2 syntax/transpile error.
    let mut scene_b_compile_fail =
        generate_template(ProjectTemplate::ThreeDEmpty, "SceneBCompileFail").scene;
    scene_b_compile_fail
        .entities
        .push(
            EntityDoc::new("a_first", "First").with_component(Component::Script(ScriptComponent {
                module: "scripts/e1_ok.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
        );
    scene_b_compile_fail
        .entities
        .push(
            EntityDoc::new("z_second", "Second").with_component(Component::Script(
                ScriptComponent {
                    module: "scripts/e2_syntax_bad.ts".to_string(),
                    props: BTreeMap::new(),
                    run_while_paused: false,
                },
            )),
        );

    let mut world = World::from_scene(title_scene, None, 1);
    world.project_root = Some(root.to_path_buf());
    world.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
        ScriptConfig::default(),
    )));
    world.register_scene("scenes/a.scene.json", scene_a);
    world.register_scene("scenes/b_init_fail.scene.json", scene_b_init_fail);
    world.register_scene("scenes/b_compile_fail.scene.json", scene_b_compile_fail);

    // Transition from script-free Title -> scripted SceneA.
    assert!(world.script_stats().is_none());
    assert!(world.queue_scene_transition("scenes/a.scene.json", 0.0));
    world.step_n(3);
    assert_eq!(world.scene.meta.name, "SceneA Main");
    assert_eq!(
        world.entities["counter_a"].script_state.get("count"),
        Some(&json!(13))
    );

    // Transition SceneA -> SceneBCompileFail must fail before touching World or JS modules.
    assert!(world.queue_scene_transition("scenes/b_compile_fail.scene.json", 0.2));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "SceneA Main");
    assert_eq!(
        world.entities["counter_a"].script_state.get("count"),
        Some(&json!(14))
    );
    let loaded = world.script_stats().unwrap().loaded_modules;
    assert!(
        !loaded.contains(&"scripts/e1_ok.ts".to_string()),
        "rolled back module must not remain loaded: {loaded:?}"
    );

    // Transition SceneA -> SceneBInitFail: entity 1 init succeeds, entity 2 throws -> rollback!
    let prev_cursor = world.latest_event_seq();
    assert!(world.queue_scene_transition("scenes/b_init_fail.scene.json", 0.3));
    world.step_tick();
    assert_eq!(world.scene.meta.name, "SceneA Main");
    assert_eq!(
        world.entities["counter_a"].script_state.get("count"),
        Some(&json!(15))
    );
    assert!(
        !world.entities.contains_key("a_first"),
        "target entity must not leak into prior world"
    );
    let loaded_after = world.script_stats().unwrap().loaded_modules;
    assert!(
        !loaded_after.contains(&"scripts/e1_ok.ts".to_string()),
        "staged module from failed init transition must roll back: {loaded_after:?}"
    );
    assert!(
        !loaded_after.contains(&"scripts/e2_throw.ts".to_string()),
        "failing module must roll back: {loaded_after:?}"
    );
    assert_eq!(world.script_stats().unwrap().total_errors, 0);

    let failed_events = world.events_since(prev_cursor, Some("scene-transition-failed"), 8);
    assert_eq!(failed_events.len(), 1);
    assert_eq!(
        failed_events[0].data["scene"],
        json!("scenes/b_init_fail.scene.json")
    );
    assert_eq!(failed_events[0].data["entity"], json!("z_second"));
    assert_eq!(
        failed_events[0].data["module"],
        json!("scripts/e2_throw.ts")
    );

    // Prior scene continues executing cleanly on subsequent ticks.
    world.step_n(2);
    assert_eq!(
        world.entities["counter_a"].script_state.get("count"),
        Some(&json!(17))
    );
}

#[test]
fn sim2_world_spawn_propagates_duplicate_id_error_to_js_exception() {
    let tmp = TempDir::new("zulvox-sim2-spawn-js");
    let root = tmp.path();
    fs::write(
        root.join("scripts/spawner.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  const auto1 = ctx.world.spawn({ name: "AutoOne" });
  ctx.state.autoId = auto1.id;
  try {
    ctx.world.spawn({ id: "existing_box", name: "Duplicate" });
    ctx.state.threw = false;
  } catch (err) {
    ctx.state.threw = true;
    ctx.state.errMsg = String(err);
  }
}
"#,
    )
    .unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "SpawnErr").scene;
    scene
        .entities
        .push(EntityDoc::new("existing_box", "Existing Box"));
    scene.entities.push(
        EntityDoc::new("spawner", "Spawner").with_component(Component::Script(ScriptComponent {
            module: "scripts/spawner.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );

    let mut world = World::from_scene(scene, None, 1);
    let eng = QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();

    assert!(world.script_errors.is_empty(), "{:?}", world.script_errors);
    let st = &world.entities["spawner"].script_state;
    assert_eq!(st.get("autoId"), Some(&json!("spawn_1")));
    assert_eq!(st.get("threw"), Some(&json!(true)));
    let msg = st.get("errMsg").and_then(|v| v.as_str()).unwrap_or("");
    assert!(msg.contains("existing_box"), "got: {msg}");
}
