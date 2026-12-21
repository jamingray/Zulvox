use std::fs;
use std::path::PathBuf;

use zulvox_contract::{parse_manifest_json, parse_scene_json};
use zulvox_playtest::{PlaytestConfig, measure_character_feel, run_playtest};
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
fn feel_probe_3d_benchmarks_and_restores_world() {
    for name in ["goal-walk-3d", "key-door-3d"] {
        let mut world = load_benchmark_world(name, 42);
        let digest_before = world.digest();
        let report = measure_character_feel(&mut world);
        let digest_after = world.digest();

        assert_eq!(
            digest_before, digest_after,
            "{name} world was mutated by feel probe"
        );
        assert!(
            report.ok,
            "{name} feel report failed: {:?}",
            report.findings
        );
        assert_eq!(report.space, "3d");
        assert!(
            report.grounded_at_start,
            "{name} expected grounded_at_start"
        );
        assert!(
            report.max_speed_mps > 1.0,
            "{name} max_speed_mps={}",
            report.max_speed_mps
        );
        assert!(
            report.time_to_90pct_speed_s <= 0.25,
            "{name} time_to_90pct={}",
            report.time_to_90pct_speed_s
        );
        assert!(
            report.turn_reversal_s <= 0.25,
            "{name} turn_reversal={}",
            report.turn_reversal_s
        );
        if name == "key-door-3d" {
            assert!(
                report.jump_height_m > 0.2
                    || report
                        .findings
                        .iter()
                        .any(|f| f.code == "feel-jump-unreachable"),
                "{name} unexpected jump_height={}",
                report.jump_height_m
            );
        }
    }
}

#[test]
fn feel_probe_2d_key_door_and_restores_world() {
    let mut world = load_benchmark_world("key-door-2d", 42);
    let before = world.digest();
    let report = measure_character_feel(&mut world);
    let after = world.digest();

    assert_eq!(before, after, "2d world was mutated by feel probe");
    assert!(report.ok, "2d feel report failed: {:?}", report.findings);
    assert_eq!(report.space, "2d");
    assert!(report.grounded_at_start, "2d expected grounded_at_start");
    assert!(report.max_speed_mps > 1.0);
    assert!(report.time_to_90pct_speed_s <= 0.25);
    assert!(report.turn_reversal_s <= 0.25);
}

#[test]
fn feel_probe_warns_when_jump_is_unreachable() {
    let scene_json = r##"{
      "schemaVersion": 1,
      "meta": {
        "name": "Low Ceiling Jump",
        "space": "3d",
        "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] },
        "strings": {}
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
          "transform": { "position": [0.0, 4.0, 8.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": { "camera": { "kind": "follow", "projection": "perspective", "fov": 60.0, "primary": true, "target": "player" } }
        },
        {
          "id": "floor",
          "name": "Floor",
          "tags": ["ground"],
          "transform": { "position": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "rigidbody": { "kind": "static" },
            "collider": { "shape": "box", "size": [30.0, 1.0, 30.0] }
          }
        },
        {
          "id": "ceiling",
          "name": "Ceiling",
          "transform": { "position": [0.0, 2.32, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "rigidbody": { "kind": "static" },
            "collider": { "shape": "box", "size": [30.0, 1.0, 30.0] }
          }
        },
        {
          "id": "player",
          "name": "Player",
          "transform": { "position": [0.0, 0.9, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "spawn": { "for": "player" },
            "collider": { "shape": "capsule", "radius": 0.4, "height": 1.8 },
            "controller": { "kind": "character3d", "speed": 5.0, "jump": 7.0, "gravity": 18.0 }
          }
        }
      ]
    }"##;

    let scene = parse_scene_json(scene_json).expect("parse ceiling scene");
    let mut world = World::from_scene(scene, None, 1);
    let report = measure_character_feel(&mut world);
    assert!(report.ok, "warning should keep ok=true");
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.code == "feel-jump-unreachable"),
        "expected feel-jump-unreachable, got {:?}",
        report.findings
    );
}

#[test]
fn topdown2d_maze_solved_via_astar() {
    let scene_json = r##"{
      "schemaVersion": 1,
      "meta": {
        "name": "Topdown U-Maze",
        "space": "2d",
        "bounds": { "min": [-12.0, -8.0, -2.0], "max": [12.0, 8.0, 2.0] },
        "strings": { "goal.exit": "Exit" }
      },
      "assets": {},
      "entities": [
        {
          "id": "cam",
          "name": "Camera",
          "transform": { "position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": { "camera": { "kind": "follow", "projection": "orthographic", "orthoSize": 10.0, "primary": true, "target": "player" } }
        },
        {
          "id": "player",
          "name": "Player",
          "tags": ["player"],
          "transform": { "position": [-5.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "spawn": { "for": "player" },
            "collider": { "shape": "circle2d", "radius": 0.35 },
            "controller": { "kind": "topdown2d", "speed": 6.0, "jump": 0.0 }
          }
        },
        {
          "id": "wall_mid",
          "name": "Wall Mid",
          "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "rigidbody": { "kind": "static" },
            "collider": { "shape": "rect2d", "size": [1.0, 7.0, 1.0] }
          }
        },
        {
          "id": "wall_top",
          "name": "Wall Top",
          "transform": { "position": [-2.5, 3.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "rigidbody": { "kind": "static" },
            "collider": { "shape": "rect2d", "size": [5.0, 1.0, 1.0] }
          }
        },
        {
          "id": "wall_bot",
          "name": "Wall Bot",
          "transform": { "position": [-2.5, -3.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "rigidbody": { "kind": "static" },
            "collider": { "shape": "rect2d", "size": [5.0, 1.0, 1.0] }
          }
        },
        {
          "id": "goal",
          "name": "Goal",
          "tags": ["goal"],
          "transform": { "position": [5.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "collider": { "shape": "circle2d", "radius": 0.9, "isTrigger": true },
            "trigger": { "event": "goal-reached", "once": true },
            "goal": { "id": "exit", "labelKey": "goal.exit", "order": 1 }
          }
        }
      ]
    }"##;

    let scene = parse_scene_json(scene_json).expect("parse topdown maze");
    let mut world = World::from_scene(scene, None, 13);
    let report = run_playtest(&mut world, &PlaytestConfig::default());
    assert!(
        report.ok,
        "topdown maze failed: findings={:?}, trace={:?}",
        report.findings, report.trace
    );
    assert_eq!(report.goals_reached, vec!["exit"]);
}

#[test]
fn sculpted_terrain_3d_playtest_reaches_goal() {
    let scene_json = r##"{
      "schemaVersion": 1,
      "meta": {
        "name": "Highland Walk",
        "space": "3d",
        "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] },
        "strings": { "goal.beacon": "Beacon" }
      },
      "assets": {},
      "entities": [
        {
          "id": "sun",
          "name": "Sun",
          "transform": { "position": [0.0, 12.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 2.0 } }
        },
        {
          "id": "cam",
          "name": "Camera",
          "transform": { "position": [0.0, 6.0, 14.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": { "camera": { "kind": "follow", "projection": "perspective", "fov": 60.0, "primary": true, "target": "player" } }
        },
        {
          "id": "terrain",
          "name": "Highland",
          "tags": ["ground"],
          "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "terrain": {
              "width": 25,
              "depth": 25,
              "size": [30.0, 30.0],
              "heightScale": 1.0,
              "seed": 7,
              "ops": [
                { "op": "raise-lower", "x": 0.0, "z": 0.0, "radius": 8.0, "delta": 2.0, "falloff": 1.0 }
              ]
            }
          }
        },
        {
          "id": "player",
          "name": "Player",
          "tags": ["player"],
          "transform": { "position": [0.0, 1.2, 8.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "spawn": { "for": "player" },
            "collider": { "shape": "capsule", "radius": 0.4, "height": 1.8 },
            "controller": { "kind": "character3d", "speed": 6.0, "jump": 7.0, "gravity": 18.0, "stepHeight": 0.4, "slopeLimitDeg": 50.0 }
          }
        },
        {
          "id": "goal_beacon",
          "name": "Beacon",
          "tags": ["goal"],
          "transform": { "position": [0.0, 2.9, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "collider": { "shape": "cylinder", "radius": 1.2, "height": 2.4, "isTrigger": true },
            "trigger": { "event": "goal-reached", "once": true },
            "goal": { "id": "beacon", "labelKey": "goal.beacon", "order": 1 }
          }
        }
      ]
    }"##;

    let scene = parse_scene_json(scene_json).expect("parse highland scene");
    let mut world = World::from_scene(scene, None, 21);
    let report = run_playtest(&mut world, &PlaytestConfig::default());
    assert!(
        report.ok,
        "sculpted terrain playtest failed: findings={:?}, trace={:?}",
        report.findings, report.trace
    );
    assert_eq!(report.goals_reached, vec!["beacon"]);
}
