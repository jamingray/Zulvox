use std::fs;
use std::path::PathBuf;

use zulvox_contract::{ProjectTemplate, generate_template, parse_manifest_json, parse_scene_json};
use zulvox_playtest::selftest::{
    ActionStep, AxisStep, FramesStep, ResetStep, SelfTestExpect, SelfTestScenario, SelfTestStep,
    WaitEventStep, execute_self_test, load_scenario,
};
use zulvox_sim::World;

fn minimal_world() -> World {
    let generated = generate_template(ProjectTemplate::ThreeDEmpty, "X3 Budget Test");
    World::from_scene(generated.scene, Some(&generated.manifest), 1)
}

#[test]
fn explicit_assertions_counted_for_tilemap_and_empty_expect_rejected() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("tilemap-2d");
    let manifest =
        parse_manifest_json(&fs::read_to_string(root.join("zulvox.project.json")).unwrap())
            .unwrap();
    let scene = parse_scene_json(&fs::read_to_string(root.join("scenes/main.scene.json")).unwrap())
        .unwrap();
    let mut world = World::from_scene(scene, Some(&manifest), 1);

    let (name, scenario) = load_scenario("smoke", Some(&root)).expect("load tilemap-2d smoke");
    let rep = execute_self_test(&mut world, name, &scenario);
    assert!(rep.ok, "tilemap-2d/smoke should pass: {:?}", rep.failures);
    assert_eq!(
        rep.assertions_checked, 2,
        "tilemap-2d/smoke checks maxNonfinite + maxScriptErrors"
    );
    assert_eq!(rep.assertions_passed, 2);
    assert_eq!(rep.executed_ticks, 60);

    // Negative control: explicit empty `expect: {}` loaded from JSON must fail with 0 assertions.
    let tmp = std::env::temp_dir().join(format!("zulvox-x3-empty-expect-{}", std::process::id()));
    fs::create_dir_all(tmp.join("selftest")).unwrap();
    fs::write(
        tmp.join("selftest/empty_expect.json"),
        r#"{
          "selfTest": 1,
          "maxFrames": 60,
          "steps": [{ "frames": 5 }],
          "expect": {}
        }"#,
    )
    .unwrap();
    let (empty_name, empty_sc) =
        load_scenario("empty_expect", Some(&tmp)).expect("load empty_expect");
    let mut w2 = minimal_world();
    let bad_rep = execute_self_test(&mut w2, empty_name, &empty_sc);
    assert!(!bad_rep.ok, "empty expect: {{}} must fail");
    assert_eq!(bad_rep.assertions_checked, 0);
    assert!(
        bad_rep
            .failures
            .iter()
            .any(|f| f.contains("0 explicit assertions")),
        "expected empty expect failure, got {:?}",
        bad_rep.failures
    );
    let _ = fs::remove_dir_all(&tmp);

    // Negative control: Rust SelfTestExpect::default() must also fail with 0 assertions.
    let mut w3 = minimal_world();
    let rust_empty = SelfTestScenario {
        self_test: 1,
        description: "rust default empty expect".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 60,
        steps: vec![SelfTestStep::Frames(FramesStep { frames: 3 })],
        expect: SelfTestExpect::default(),
    };
    let bad_rep2 = execute_self_test(&mut w3, "rust-empty".to_string(), &rust_empty);
    assert!(!bad_rep2.ok);
    assert_eq!(bad_rep2.assertions_checked, 0);
}

#[test]
fn monotonic_step_budget_enforced_across_resets_and_all_multi_tick_loops() {
    // 1. Action + Reset + Axis exceeding maxFrames=5
    let mut w1 = minimal_world();
    let sc1 = SelfTestScenario {
        self_test: 1,
        description: "action + reset + axis budget".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 5,
        steps: vec![
            SelfTestStep::Action(ActionStep {
                action: "jump".to_string(),
                frames: 3,
            }),
            SelfTestStep::Reset(ResetStep { reset: true }),
            SelfTestStep::Axis(AxisStep {
                axis: "move".to_string(),
                value: [1.0, 0.0],
                frames: 4,
            }),
            SelfTestStep::Frames(FramesStep { frames: 1 }),
        ],
        expect: SelfTestExpect {
            max_nonfinite: Some(0),
            ..SelfTestExpect::default()
        },
    };
    let rep1 = execute_self_test(&mut w1, "action-reset-axis".to_string(), &sc1);
    assert!(!rep1.ok);
    assert_eq!(rep1.executed_ticks, 5);
    assert_eq!(rep1.unexecuted_steps, 2);
    assert!(rep1.failures.iter().any(|f| f.contains("maxFrames (5)")));
    assert!(rep1.failures.iter().any(|f| f.contains("unexecutedSteps")));

    // 2. WaitEvent capped by maxFrames
    let mut w2 = minimal_world();
    let sc2 = SelfTestScenario {
        self_test: 1,
        description: "wait bounded by maxFrames".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 4,
        steps: vec![SelfTestStep::WaitEvent(WaitEventStep {
            wait: "never-emitted".to_string(),
            name: None,
            timeout_frames: 100,
        })],
        expect: SelfTestExpect {
            max_nonfinite: Some(0),
            ..SelfTestExpect::default()
        },
    };
    let rep2 = execute_self_test(&mut w2, "wait-budget".to_string(), &sc2);
    assert!(!rep2.ok);
    assert_eq!(rep2.executed_ticks, 4);
    assert_eq!(rep2.unexecuted_steps, 1);

    // 3. maxFrames == 0 fails immediately
    let mut w3 = minimal_world();
    let sc3 = SelfTestScenario {
        self_test: 1,
        description: "zero maxFrames".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 0,
        steps: vec![SelfTestStep::Frames(FramesStep { frames: 1 })],
        expect: SelfTestExpect {
            max_nonfinite: Some(0),
            ..SelfTestExpect::default()
        },
    };
    let rep3 = execute_self_test(&mut w3, "zero-max-frames".to_string(), &sc3);
    assert!(!rep3.ok);
    assert_eq!(rep3.executed_ticks, 0);
    assert_eq!(rep3.unexecuted_steps, 1);
}
