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

#[test]
fn cutscene_and_menu_scenes_pass_playtest_without_player() {
    for kind_str in ["cutscene", "menu"] {
        let scene_json = format!(
            r##"{{
              "schemaVersion": 1,
              "meta": {{ "name": "Scene_{kind_str}", "space": "2d", "sceneKind": "{kind_str}" }},
              "assets": {{}},
              "entities": [
                {{
                  "id": "cam",
                  "name": "MainCamera",
                  "transform": {{ "position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] }},
                  "components": {{
                    "camera": {{ "kind": "fixed", "projection": "orthographic", "orthoSize": 6.0, "primary": true, "near": 0.1, "far": 100.0 }}
                  }}
                }}
              ]
            }}"##
        );
        let scene = parse_scene_json(&scene_json).expect("parse non-gameplay scene");
        let mut world = World::from_scene(scene, None, 1);
        let report = run_playtest(&mut world, &PlaytestConfig::default());
        assert!(
            report.ok,
            "sceneKind='{kind_str}' should pass playtest without player: findings={:?}",
            report.findings
        );
        assert!(
            !report
                .findings
                .iter()
                .any(|f| f.code == "playtest-no-player"),
            "sceneKind='{kind_str}' should not emit playtest-no-player"
        );
        assert_eq!(report.ticks, 60);
    }

    // Gameplay scene without player must still emit playtest-no-player.
    let gameplay_json = r##"{
      "schemaVersion": 1,
      "meta": { "name": "GameplayNoPlayer", "space": "2d", "sceneKind": "gameplay" },
      "assets": {},
      "entities": [
        {
          "id": "cam",
          "name": "MainCamera",
          "transform": { "position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
          "components": {
            "camera": { "kind": "fixed", "projection": "orthographic", "orthoSize": 6.0, "primary": true, "near": 0.1, "far": 100.0 }
          }
        }
      ]
    }"##;
    let gameplay_scene = parse_scene_json(gameplay_json).expect("parse gameplay scene");
    let mut gameplay_world = World::from_scene(gameplay_scene, None, 1);
    let gameplay_report = run_playtest(&mut gameplay_world, &PlaytestConfig::default());
    assert!(!gameplay_report.ok);
    assert!(
        gameplay_report
            .findings
            .iter()
            .any(|f| f.code == "playtest-no-player")
    );
}

#[test]
fn selftest_scenario_seed_state_save_data_and_pixel_ui_expectations() {
    let tmp = std::env::temp_dir().join(format!(
        "zulvox-m6-selftest-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(tmp.join("scripts")).unwrap();
    fs::create_dir_all(tmp.join("assets")).unwrap();
    fs::create_dir_all(tmp.join("selftest")).unwrap();

    fs::write(
        tmp.join("assets/hero.sheet.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "schemaVersion": 1,
            "id": "hero_sheet",
            "name": "Hero Sheet",
            "texture": "hero_tex",
            "sheetWidth": 32,
            "sheetHeight": 16,
            "frameWidth": 16,
            "frameHeight": 16,
            "columns": 2,
            "rows": 1,
            "clips": [
                { "name": "idle", "frames": [0], "fps": 4.0, "loop": true },
                { "name": "run", "frames": [0, 1], "fps": 8.0, "loop": true }
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        tmp.join("scripts/probe.ts"),
        r#"
export function init(ctx: ScriptContext) {
  const slot = ctx.save.read("slot1");
  const bonus = slot && typeof slot.document.data.bonus === "number" ? slot.document.data.bonus : 0;
  const baseHp = typeof ctx.state.hp === "number" ? ctx.state.hp : 0;
  ctx.state.totalHp = baseHp + bonus;

  ctx.entity.setSpriteVisible(true);
  ctx.ui.setVisible("badge_hidden", true);
  ctx.ui.setImage("icon_slot", "icon_active");
  ctx.ui.setText("lbl_hp", `HP:${ctx.state.totalHp}`);
}
"#,
    )
    .unwrap();

    let scenario_json = serde_json::json!({
        "selfTest": 1,
        "description": "M6 seedState, saveData, scene, spriteAnimClip, entityVisible, uiVisible, uiImageAsset",
        "scene": "scenes/alt.scene.json",
        "saveData": {
            "slot1": { "bonus": 25 }
        },
        "seedState": {
            "hero": { "hp": 75 }
        },
        "steps": [
            { "uiClick": "btn_ready", "frames": 2 }
        ],
        "expect": {
            "scriptState": { "hero": { "totalHp": 100 } },
            "spriteAnimClip": { "hero": "run" },
            "entityVisible": { "hero": true, "hidden_prop": false },
            "uiVisible": { "badge_hidden": true, "btn_ready": true },
            "uiImageAsset": { "icon_slot": "icon_active" },
            "uiTextContains": { "lbl_hp": "HP:100" },
            "maxNonfinite": 0,
            "maxScriptErrors": 0
        }
    });
    fs::write(
        tmp.join("selftest/alt_check.json"),
        serde_json::to_string_pretty(&scenario_json).unwrap(),
    )
    .unwrap();

    let (sc_name, scenario) =
        zulvox_playtest::load_scenario("alt_check", Some(&tmp)).expect("load scenario");
    assert_eq!(scenario.scene.as_deref(), Some("scenes/alt.scene.json"));

    let scene = parse_scene_json(
        r##"{
          "schemaVersion": 1,
          "meta": { "name": "Alt", "space": "2d", "sceneKind": "cutscene" },
          "assets": {
            "hero_sheet": { "kind": "spritesheet", "path": "assets/hero.sheet.json" },
            "hero_tex": { "kind": "texture", "path": "assets/hero.png" },
            "icon_idle": { "kind": "texture", "path": "assets/idle.png" },
            "icon_active": { "kind": "texture", "path": "assets/active.png" }
          },
          "entities": [
            {
              "id": "cam",
              "name": "Camera",
              "transform": { "position": [0.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
              "components": {
                "camera": { "kind": "fixed", "projection": "orthographic", "orthoSize": 6.0, "primary": true, "near": 0.1, "far": 100.0 }
              }
            },
            {
              "id": "hero",
              "name": "Hero",
              "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
              "components": {
                "sprite": { "asset": "hero_tex", "visible": false },
                "spriteAnimator": { "sheet": "hero_sheet", "clip": "run", "playing": true, "loop": true },
                "script": { "module": "scripts/probe.ts" }
              }
            },
            {
              "id": "hidden_prop",
              "name": "HiddenProp",
              "transform": { "position": [2.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
              "components": {
                "sprite": { "asset": "hero_tex", "visible": false }
              }
            }
          ],
          "ui": {
            "schemaVersion": 1,
            "id": "alt_hud",
            "name": "Alt HUD",
            "root": {
              "id": "root",
              "kind": "container",
              "style": { "display": "flex", "direction": "row", "gap": 8.0 },
              "children": [
                { "id": "lbl_hp", "kind": "text", "text": "HP:0", "style": { "fontSize": 16.0 } },
                { "id": "badge_hidden", "kind": "panel", "visible": false, "style": { "width": 40.0, "height": 20.0 } },
                { "id": "icon_slot", "kind": "image", "imageAsset": "icon_idle", "style": { "width": 32.0, "height": 32.0 } },
                { "id": "btn_ready", "kind": "button", "text": "Ready", "action": "ready", "style": { "width": 100.0, "height": 36.0 } }
              ]
            }
          }
        }"##,
    )
    .expect("parse scene");

    let mut world = World::from_scene(scene, None, 3);
    world.set_project_save_root(Some(tmp.clone()), false);
    zulvox_playtest::seed_world_from_scenario(&mut world, &scenario).expect("seed scenario");
    let engine = QuickJsScriptEngine::new(Some(tmp.clone()), ScriptConfig::default())
        .expect("create script engine");
    world
        .attach_script_engine(Box::new(engine))
        .expect("attach script engine");

    let report = zulvox_playtest::execute_self_test(&mut world, sc_name, &scenario);
    assert!(report.ok, "selftest failed: {:?}", report.failures);

    // Verify failure reporting when expectations do not match.
    let mut bad_scenario = scenario.clone();
    bad_scenario.expect.sprite_anim_clip = Some([("hero".to_string(), "idle".to_string())].into());
    bad_scenario.expect.entity_visible = Some([("hidden_prop".to_string(), true)].into());
    bad_scenario.expect.ui_visible = Some([("badge_hidden".to_string(), false)].into());
    bad_scenario.expect.ui_image_asset =
        Some([("icon_slot".to_string(), Some("icon_idle".to_string()))].into());
    let bad_report =
        zulvox_playtest::execute_self_test(&mut world, "bad".to_string(), &bad_scenario);
    assert!(!bad_report.ok);
    assert_eq!(bad_report.failures.len(), 4, "{:?}", bad_report.failures);

    let _ = fs::remove_dir_all(&tmp);
}
