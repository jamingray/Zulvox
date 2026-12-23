use std::fs;
use std::path::PathBuf;

use zulvox_contract::{parse_manifest_json, parse_scene_json};
use zulvox_playtest::{PlaytestConfig, run_playtest};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig};
use zulvox_sim::World;

fn benchmark_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join(name)
}

fn load_benchmark_world(name: &str, seed: u64) -> World {
    let root = benchmark_dir(name);
    let manifest_raw =
        fs::read_to_string(root.join("zulvox.project.json")).expect("read benchmark manifest");
    let manifest = parse_manifest_json(&manifest_raw).expect("parse benchmark manifest");
    let scene_raw = fs::read_to_string(root.join("scenes").join("main.scene.json"))
        .expect("read benchmark scene");
    let scene = parse_scene_json(&scene_raw).expect("parse benchmark scene");
    let has_scripts = scene
        .entities
        .iter()
        .any(|e| e.components.contains_key("script"));
    let mut world = World::from_scene(scene, Some(&manifest), seed);
    if has_scripts {
        let engine = QuickJsScriptEngine::new(Some(root), ScriptConfig::default())
            .expect("create QuickJS script engine");
        world
            .attach_script_engine(Box::new(engine))
            .expect("attach QuickJS script engine");
    }
    world
}

#[test]
fn solves_all_goal_and_key_door_benchmarks() {
    let benchmarks = [
        "goal-walk-3d",
        "goal-walk-2d",
        "key-door-3d",
        "key-door-2d",
        "tilemap-2d",
    ];
    let cfg = PlaytestConfig::default();

    for name in benchmarks {
        let mut world = load_benchmark_world(name, 42);
        let report = run_playtest(&mut world, &cfg);
        assert!(
            report.ok,
            "benchmark '{name}' failed playtest: findings={:?}, trace={:?}",
            report.findings, report.trace
        );
        assert_eq!(
            report.goals_reached.len(),
            report.goals_total,
            "benchmark '{name}' did not reach all goals: {:?}",
            report.trace
        );
        assert!(
            report.findings.is_empty(),
            "benchmark '{name}' produced unexpected findings: {:?}",
            report.findings
        );
    }
}

#[test]
fn blocked_scene_without_key_reports_goal_unreachable() {
    let scene_json = r##"{
      "schemaVersion": 1,
      "meta": {
        "name": "Blocked Wall No Key",
        "space": "3d",
        "bounds": { "min": [-20.0, -10.0, -20.0], "max": [20.0, 20.0, 20.0] },
        "strings": { "goal.exit": "Exit" }
      },
      "assets": {},
      "entities": [
        {
          "id": "sun",
          "name": "Sun",
          "transform": { "position": [0.0, 10.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 2.0 } }
        },
        {
          "id": "cam",
          "name": "Camera",
          "transform": { "position": [0.0, 5.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": { "camera": { "kind": "follow", "projection": "perspective", "fov": 60.0, "primary": true, "target": "player", "distance": 10.0, "near": 0.1, "far": 100.0 } }
        },
        {
          "id": "floor",
          "name": "Floor",
          "tags": ["ground"],
          "transform": { "position": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "mesh": { "asset": "builtin:box", "color": "#2b3a4a" },
            "rigidbody": { "kind": "static" },
            "collider": { "shape": "box", "size": [30.0, 1.0, 30.0], "isTrigger": false }
          }
        },
        {
          "id": "wall",
          "name": "Solid Barrier",
          "tags": ["wall"],
          "transform": { "position": [0.0, 2.0, -3.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "mesh": { "asset": "builtin:box", "color": "#555555" },
            "rigidbody": { "kind": "static" },
            "collider": { "shape": "box", "size": [30.0, 4.0, 1.0], "isTrigger": false }
          }
        },
        {
          "id": "player",
          "name": "Player",
          "tags": ["player"],
          "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "spawn": { "for": "player" },
            "mesh": { "asset": "builtin:capsule", "color": "#4cc9f0" },
            "collider": { "shape": "capsule", "radius": 0.4, "height": 1.8 },
            "controller": { "kind": "character3d", "speed": 6.0, "jump": 5.0, "stepHeight": 0.35, "slopeLimitDeg": 45.0 }
          }
        },
        {
          "id": "goal_exit",
          "name": "Goal",
          "tags": ["goal"],
          "transform": { "position": [0.0, 1.0, -7.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "mesh": { "asset": "builtin:cylinder", "color": "#52b788" },
            "collider": { "shape": "cylinder", "radius": 1.0, "height": 2.0, "isTrigger": true },
            "trigger": { "event": "goal-reached", "once": true },
            "goal": { "id": "exit", "labelKey": "goal.exit", "order": 1 }
          }
        }
      ]
    }"##;

    let scene = parse_scene_json(scene_json).expect("parse blocked scene");
    let mut world = World::from_scene(scene, None, 7);
    let report = run_playtest(&mut world, &PlaytestConfig::default());

    assert!(!report.ok);
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.code == "playtest-goal-unreachable"),
        "expected playtest-goal-unreachable, got {:?}",
        report.findings
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.code == "playtest-softlock-stuck"),
        "expected playtest-softlock-stuck, got {:?}",
        report.findings
    );
}

#[test]
fn key_door_3d_playtest_is_deterministic() {
    let cfg = PlaytestConfig::default();
    let mut world_a = load_benchmark_world("key-door-3d", 123);
    let mut world_b = load_benchmark_world("key-door-3d", 123);

    let report_a = run_playtest(&mut world_a, &cfg);
    let report_b = run_playtest(&mut world_b, &cfg);

    assert!(report_a.ok, "first run failed: {:?}", report_a.findings);
    assert_eq!(report_a.ticks, report_b.ticks);
    assert_eq!(report_a.digest, report_b.digest);
    assert_eq!(report_a.goals_reached, report_b.goals_reached);
    assert_eq!(report_a.pickups_visited, report_b.pickups_visited);
}

#[test]
fn selftest_relative_path_ui_click_reset_and_state_assertions() {
    let dir = std::env::temp_dir().join(format!(
        "zulvox-selftest-ui-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(dir.join("selftest")).unwrap();
    fs::write(
        dir.join("selftest/smoke.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "selfTest": 1,
            "description": "UI click, reset, and state assertions",
            "steps": [
                { "frames": 4 },
                { "uiClick": "btn_pause", "frames": 1 },
                { "reset": true },
                { "uiClick": "btn_pause", "frames": 0 },
                { "uiClick": "btn_gfx", "frames": 0 }
            ],
            "expect": {
                "overlayOpen": true,
                "paused": true,
                "uiTextContains": { "lbl_status": "Tick" },
                "maxNonfinite": 0,
                "maxScriptErrors": 0
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let (name, scenario) =
        zulvox_playtest::load_scenario("selftest/smoke.json", Some(&dir)).expect("load scenario");
    assert_eq!(name, "selftest/smoke.json");

    let mut scene = zulvox_contract::generate_template(
        zulvox_contract::ProjectTemplate::ThreeDStarter,
        "UiSelfTest",
    )
    .scene;
    scene.ui = Some(
        serde_json::from_value(serde_json::json!({
            "schemaVersion": 1,
            "id": "hud",
            "name": "HUD",
            "root": {
                "id": "root",
                "kind": "container",
                "style": { "display": "flex", "direction": "row", "gap": 8.0 },
                "children": [
                    {
                        "id": "lbl_status",
                        "kind": "text",
                        "text": "Tick {tick}",
                        "style": { "fontSize": 16.0 }
                    },
                    {
                        "id": "btn_pause",
                        "kind": "button",
                        "text": "Pause",
                        "action": "ui-toggle-pause",
                        "style": { "width": 120.0, "height": 40.0 }
                    },
                    {
                        "id": "btn_gfx",
                        "kind": "button",
                        "text": "Graphics",
                        "action": "ui-open-graphics-settings",
                        "style": { "width": 120.0, "height": 40.0 }
                    }
                ]
            }
        }))
        .unwrap(),
    );

    let mut world = World::from_scene(scene, None, 11);
    let report = zulvox_playtest::execute_self_test(&mut world, name, &scenario);
    assert!(report.ok, "selftest failed: {:?}", report.failures);
    assert!(report.overlay_open);
    assert!(report.paused);
    assert_eq!(report.frames, 0);

    let _ = fs::remove_dir_all(&dir);
}
