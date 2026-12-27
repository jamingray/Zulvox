use zulvox_contract::{ProjectTemplate, generate_template};
use zulvox_playtest::selftest::{
    FramesStep, SelfTestExpect, SelfTestScenario, SelfTestStep, execute_self_test,
};
use zulvox_sim::World;

fn minimal_world() -> World {
    let generated = generate_template(ProjectTemplate::ThreeDStarter, "Challenger X3");
    World::from_scene(generated.scene, Some(&generated.manifest), 1)
}

#[test]
fn challenger_x3_one_frame_budget_with_seven_frame_single_step_must_fail() {
    let mut world = minimal_world();
    let scenario = SelfTestScenario {
        self_test: 1,
        description: "1-frame monotonic budget with 7-frame single step".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 1,
        steps: vec![SelfTestStep::Frames(FramesStep { frames: 7 })],
        expect: SelfTestExpect {
            max_nonfinite: Some(0),
            max_script_errors: Some(0),
            ..SelfTestExpect::default()
        },
    };
    let report = execute_self_test(&mut world, "x3-1-vs-7".to_string(), &scenario);
    assert!(!report.ok, "1-frame budget with 7-frame step MUST fail");
    assert_eq!(report.executed_ticks, 1);
    assert_eq!(report.frames, 1);
    assert_eq!(report.unexecuted_steps, 1);
    assert!(
        report.failures.iter().any(|f| f.contains("maxFrames (1)")),
        "failures={:?}",
        report.failures
    );
}

#[test]
fn challenger_x3_empty_expect_must_fail() {
    let mut world = minimal_world();
    let scenario = SelfTestScenario {
        self_test: 1,
        description: "empty expect negative control".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 60,
        steps: vec![SelfTestStep::Frames(FramesStep { frames: 5 })],
        expect: SelfTestExpect::default(),
    };
    let report = execute_self_test(&mut world, "x3-empty-expect".to_string(), &scenario);
    assert!(!report.ok, "empty expect: {{}} MUST fail");
    assert_eq!(report.assertions_checked, 0);
    assert_eq!(report.assertions_passed, 0);
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.contains("0 explicit assertions")),
        "failures={:?}",
        report.failures
    );
}
