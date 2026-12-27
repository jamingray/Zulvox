use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use zulvox_contract::{
    AssetDecl, AssetKind, Component, EntityDoc, ProjectTemplate, SceneDocument, SceneKind,
    SceneMeta, SceneSpace, ScriptComponent, generate_template,
};
use zulvox_script::{QuickJsScriptEngine, QuickJsScriptEngineFactory, ScriptConfig};
use zulvox_sim::{SessionBuildConfig, World, build_session_world};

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

fn empty_scene(name: &str) -> SceneDocument {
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
        entities: Vec::new(),
        ui: None,
    }
}

#[test]
fn r2_6_steady_200_entities_batching_and_dirty_state_transfer() {
    let tmp = TempDir::new("zulvox-r26-steady");
    let root = tmp.path();
    fs::create_dir_all(root.join("scripts")).unwrap();

    // Steady script: initializes a ~1 KB payload in ctx.state once, then reads ctx.state
    // every tick and translates the entity without mutating ctx.state, except when
    // entity id === "e_000" and tick % 5 === 0.
    fs::write(
        root.join("scripts/steady.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.speed = 1.5;
  ctx.state.payload = "x".repeat(1024);
  ctx.state.counter = 0;
}

export function update(ctx: ScriptContext, dt: number): void {
  const spd = Number(ctx.state.speed ?? 0);
  const _len = String(ctx.state.payload ?? "").length;
  ctx.entity.translate([spd * dt, 0, 0]);
  if (ctx.entity.id === "e_000" && (ctx.time.tick % 5) === 0) {
    ctx.state.counter = Number(ctx.state.counter ?? 0) + 1;
  }
}
"#,
    )
    .unwrap();

    let mut scene = empty_scene("Steady200");
    for i in 0..200 {
        scene.entities.push(
            EntityDoc::new(format!("e_{i:03}"), format!("Entity{i}"))
                .with_position([0.0, 0.0, i as f32])
                .with_component(Component::Script(ScriptComponent {
                    module: "scripts/steady.ts".to_string(),
                    props: BTreeMap::new(),
                    run_while_paused: false,
                })),
        );
    }

    let mut world = World::from_scene(scene, None, 7);
    let eng = QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(eng)).unwrap();

    // Tick 1: all 200 entities run update, 0 entities mutate ctx.state -> 0 state bytes copied!
    world.step_tick();
    assert!(world.script_errors.is_empty(), "{:?}", world.script_errors);
    let stats_t1 = world.script_stats().expect("script stats");
    assert_eq!(stats_t1.last_tick_calls, 200);
    assert_eq!(
        stats_t1.last_tick_vm_calls, 1,
        "200 update() calls should cross the VM boundary once"
    );
    assert_eq!(
        stats_t1.last_tick_dirty_state_entities, 0,
        "steady entities must not trigger state transfer"
    );
    assert_eq!(
        stats_t1.last_tick_state_bytes_copied, 0,
        "steady tick must copy 0 state bytes"
    );
    assert!(stats_t1.js_heap_bytes > 0);
    assert!(stats_t1.js_memory_limit_bytes > 0);
    assert!(world.entities["e_050"].transform.position[0] > 0.0);

    // Step to tick 5: only e_000 mutates 1 key (`counter`), leaving the 1 KB payload and
    // the other 199 entities untouched.
    world.step_n(4);
    assert_eq!(world.clock.tick, 5);
    let stats_t5 = world.script_stats().expect("script stats tick 5");
    assert_eq!(stats_t5.last_tick_calls, 200);
    assert_eq!(stats_t5.last_tick_vm_calls, 1);
    assert_eq!(stats_t5.last_tick_dirty_state_entities, 1);
    assert!(
        stats_t5.last_tick_state_bytes_copied > 0 && stats_t5.last_tick_state_bytes_copied < 128,
        "only the 1 dirty key should be transferred (not 200x1KB), got {} bytes",
        stats_t5.last_tick_state_bytes_copied
    );
    assert_eq!(world.entities["e_000"].script_state["counter"], json!(1));
    assert_eq!(world.entities["e_001"].script_state["counter"], json!(0));
}

#[test]
fn r2_6_dirty_state_parity_across_nested_delete_replace_rollback_and_reload() {
    let tmp = TempDir::new("zulvox-r26-parity");
    let root = tmp.path();
    fs::create_dir_all(root.join("scripts")).unwrap();

    fs::write(
        root.join("scripts/mutator.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.step = 0;
  ctx.state.nested = { list: [10], meta: { label: "start" } };
  ctx.state.ephemeral = "remove-me";
}

export function update(ctx: ScriptContext, _dt: number): void {
  const step = Number(ctx.state.step ?? 0) + 1;
  ctx.state.step = step;
  const nested = ctx.state.nested as { list: number[]; meta: { label: string } };
  if (step === 1) {
    nested.list.push(20);
    nested.meta.label = "tick1";
    delete ctx.state.ephemeral;
  } else if (step === 2) {
    // No-op assignment to same value must stay consistent.
    ctx.state.step = 2;
    nested.list.push(30);
  } else if (step === 3) {
    ctx.state = { replaced: true, finalStep: step };
  }
}
"#,
    )
    .unwrap();

    let build_world = || {
        let mut scene = empty_scene("Parity");
        scene.entities.push(
            EntityDoc::new("actor", "Actor").with_component(Component::Script(ScriptComponent {
                module: "scripts/mutator.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
        );
        let mut w = World::from_scene(scene, None, 99);
        let eng =
            QuickJsScriptEngine::new(Some(root.to_path_buf()), ScriptConfig::default()).unwrap();
        w.attach_script_engine(Box::new(eng)).unwrap();
        w
    };

    let mut w = build_world();
    w.step_tick();
    assert!(w.script_errors.is_empty(), "{:?}", w.script_errors);
    assert_eq!(w.entities["actor"].script_state["step"], json!(1));
    assert_eq!(
        w.entities["actor"].script_state["nested"],
        json!({ "list": [10, 20], "meta": { "label": "tick1" } })
    );
    assert!(!w.entities["actor"].script_state.contains_key("ephemeral"));

    let snap1 = w.snapshot().unwrap();
    let local_snap1 = w.capture_local_rollback_state();

    w.step_n(2);
    assert_eq!(
        w.entities["actor"].script_state,
        BTreeMap::from([
            ("replaced".to_string(), json!(true)),
            ("finalStep".to_string(), json!(3)),
        ])
    );
    let end_digest = w.digest_v2();

    // JSON snapshot restore + replay matches uninterrupted digest
    w.restore(&snap1).unwrap();
    w.step_n(2);
    assert_eq!(w.digest_v2(), end_digest);

    // Local typed rollback restore + replay matches uninterrupted digest
    w.restore_local_rollback_state(&local_snap1).unwrap();
    w.step_n(2);
    assert_eq!(w.digest_v2(), end_digest);

    // Hot reload preserves state
    let reload = w
        .reload_script_module("scripts/mutator.ts", None)
        .expect("reload ok");
    assert!(reload.ok);
    assert_eq!(reload.preserved_state_count, 1);
    assert_eq!(w.entities["actor"].script_state["replaced"], json!(true));
}

#[test]
fn r2_6_preloaded_transition_performs_zero_disk_io() {
    let tmp = TempDir::new("zulvox-r26-zero-io");
    let root = tmp.path();
    fs::create_dir_all(root.join("scenes")).unwrap();
    fs::create_dir_all(root.join("scripts")).unwrap();
    fs::create_dir_all(root.join("assets")).unwrap();

    fs::write(
        root.join("scripts/helper.ts"),
        r#"export const MAGIC_VAL = 42;
"#,
    )
    .unwrap();
    fs::write(
        root.join("scripts/scene_a.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
export function init(ctx: ScriptContext): void {
  ctx.state.inA = true;
}
"#,
    )
    .unwrap();
    fs::write(
        root.join("scripts/scene_b.ts"),
        r#"import type { ScriptContext } from "@zulvox/api";
import { MAGIC_VAL } from "./helper";

export function init(ctx: ScriptContext): void {
  ctx.state.fromHelper = MAGIC_VAL;
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("assets/b_seq.seq.json"),
        r#"{
  "schemaVersion": 1,
  "id": "b_seq",
  "durationS": 1.0,
  "tracks": []
}"#,
    )
    .unwrap();
    fs::write(
        root.join("assets/b_dlg.dialogue.json"),
        r#"{
  "schemaVersion": 1,
  "id": "b_dlg",
  "name": "B Dialogue",
  "entryNode": "start",
  "nodes": [{ "id": "start", "speakerKey": "Guide", "lineKey": "Ready", "end": true }]
}"#,
    )
    .unwrap();

    let mut scene_a = generate_template(ProjectTemplate::ThreeDEmpty, "SceneA").scene;
    scene_a.entities.push(
        EntityDoc::new("a_actor", "ActorA").with_component(Component::Script(ScriptComponent {
            module: "scripts/scene_a.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );

    let mut scene_b = generate_template(ProjectTemplate::ThreeDEmpty, "SceneB").scene;
    scene_b.assets.insert(
        "b_seq".to_string(),
        AssetDecl {
            kind: AssetKind::Sequence,
            path: "assets/b_seq.seq.json".to_string(),
        },
    );
    scene_b.assets.insert(
        "b_dlg".to_string(),
        AssetDecl {
            kind: AssetKind::Dialogue,
            path: "assets/b_dlg.dialogue.json".to_string(),
        },
    );
    scene_b.entities.push(
        EntityDoc::new("b_actor", "ActorB").with_component(Component::Script(ScriptComponent {
            module: "scripts/scene_b.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );

    fs::write(
        root.join("scenes/main.scene.json"),
        serde_json::to_string_pretty(&scene_a).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("scenes/b.scene.json"),
        serde_json::to_string_pretty(&scene_b).unwrap(),
    )
    .unwrap();

    let cfg = SessionBuildConfig {
        project_root: Some(root.to_path_buf()),
        storage_paths: None,
        save_disk_enabled: false,
        script_engine_factory: Some(Arc::new(QuickJsScriptEngineFactory::new(
            ScriptConfig::default(),
        ))),
        active_scene_path: Some("scenes/main.scene.json".to_string()),
        seed: Some(11),
    };
    let (mut world, report) = build_session_world(scene_a, None, cfg).expect("build session");
    assert_eq!(report.scenes_loaded, 2);
    let stats_pre = world.script_stats().unwrap();
    assert!(
        stats_pre.preloaded_modules_count >= 3,
        "expected scene_a, scene_b, and helper preloaded; got {}",
        stats_pre.preloaded_modules_count
    );

    // Delete all scripts, assets, and scene files from disk to prove the queued transition
    // inside step_tick performs zero synchronous disk IO.
    fs::remove_dir_all(root.join("scripts")).unwrap();
    fs::remove_dir_all(root.join("assets")).unwrap();
    fs::remove_dir_all(root.join("scenes")).unwrap();

    assert!(world.queue_scene_transition("scenes/b.scene.json", 0.0));
    world.step_tick();

    assert!(
        world.last_transition_error().is_none(),
        "unexpected transition error: {:?}",
        world.last_transition_error()
    );
    assert_eq!(world.scene.meta.name, "SceneB Main");
    assert_eq!(
        world.entities["b_actor"].script_state.get("fromHelper"),
        Some(&json!(42))
    );
    assert!(world.sequences.contains_key("b_seq"));
    assert!(world.dialogues.contains_key("b_dlg"));
}
