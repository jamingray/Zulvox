use std::fs;
use std::path::PathBuf;

use zulvox_contract::{parse_manifest_json, parse_scene_json};
use zulvox_playtest::{execute_self_test, load_scenario, seed_world_from_scenario};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig};
use zulvox_sim::World;

fn splitscreen_arena_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("splitscreen-arena-3d")
}

#[test]
fn splitscreen_arena_3d_smoke_passes_unmodified_with_single_goal_reached_event() {
    let root = splitscreen_arena_dir();
    let manifest_raw =
        fs::read_to_string(root.join("zulvox.project.json")).expect("read splitscreen manifest");
    let manifest = parse_manifest_json(&manifest_raw).expect("parse splitscreen manifest");
    let scene_rel = manifest.startup_scene.clone();
    let scene_raw = fs::read_to_string(root.join(&scene_rel)).expect("read startup scene");
    let scene = parse_scene_json(&scene_raw).expect("parse startup scene");

    let (scenario_name, scenario) =
        load_scenario("smoke", Some(&root)).expect("load smoke scenario");
    let mut world = World::from_scene(scene, Some(&manifest), 1);
    world.set_project_save_root(Some(root.clone()), false);
    seed_world_from_scenario(&mut world, &scenario).expect("seed world");
    let engine = QuickJsScriptEngine::new(Some(root), ScriptConfig::default())
        .expect("create QuickJS script engine");
    world
        .attach_script_engine(Box::new(engine))
        .expect("attach QuickJS script engine");
    world.capture_initial_snapshot().expect("capture initial");

    let report = execute_self_test(&mut world, scenario_name, &scenario);
    assert!(
        report.ok,
        "splitscreen-arena-3d/smoke must pass unmodified; failures={:?}",
        report.failures
    );
    assert_eq!(report.unexecuted_steps, 0);
    assert_eq!(report.goals_reached, vec!["arena_goal".to_string()]);
    assert_eq!(report.nonfinite_scrubbed, 0);

    let goal_events = world.events_since(0, Some("goal-reached"), 32);
    assert_eq!(
        goal_events.len(),
        1,
        "expected exactly one goal-reached event, got {goal_events:?}"
    );
    assert_eq!(goal_events[0].data["goalId"], "arena_goal");
}
