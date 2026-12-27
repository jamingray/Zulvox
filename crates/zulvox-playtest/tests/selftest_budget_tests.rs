use zulvox_contract::{ProjectTemplate, generate_template};
use zulvox_playtest::selftest::{
    ActionStep, FramesStep, ResetStep, SelfTestExpect, SelfTestScenario, SelfTestStep,
    WaitEventStep, execute_self_test,
};
use zulvox_sim::World;

fn minimal_world() -> World {
    let generated = generate_template(ProjectTemplate::ThreeDEmpty, "Budget Test");
    World::from_scene(generated.scene, Some(&generated.manifest), 1)
}

#[test]
fn rejects_zero_frame_steps() {
    let mut world = minimal_world();
    let sc_frames = SelfTestScenario {
        self_test: 1,
        description: "zero frames".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 60,
        steps: vec![SelfTestStep::Frames(FramesStep { frames: 0 })],
        expect: SelfTestExpect::default(),
    };
    let rep = execute_self_test(&mut world, "zero-frames".to_string(), &sc_frames);
    assert!(!rep.ok);
    assert_eq!(rep.unexecuted_steps, 1);
    assert!(
        rep.failures
            .iter()
            .any(|f| f.contains("frames must be >= 1"))
    );
    assert!(rep.failures.iter().any(|f| f.contains("unexecutedSteps")));

    let mut world2 = minimal_world();
    let sc_wait = SelfTestScenario {
        self_test: 1,
        description: "zero wait".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 60,
        steps: vec![SelfTestStep::WaitEvent(WaitEventStep {
            wait: "never-happens".to_string(),
            name: None,
            timeout_frames: 0,
        })],
        expect: SelfTestExpect::default(),
    };
    let rep2 = execute_self_test(&mut world2, "zero-wait".to_string(), &sc_wait);
    assert!(!rep2.ok);
    assert_eq!(rep2.unexecuted_steps, 1);
    assert!(
        rep2.failures
            .iter()
            .any(|f| f.contains("timeoutFrames must be >= 1"))
    );
}

#[test]
fn single_frame_budget_aborts_seven_frame_step_and_reports_unexecuted_steps() {
    let mut world = minimal_world();
    let sc = SelfTestScenario {
        self_test: 1,
        description: "1-frame budget with 7-frame step + trailing step".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 1,
        steps: vec![
            SelfTestStep::Frames(FramesStep { frames: 7 }),
            SelfTestStep::Action(ActionStep {
                action: "jump".to_string(),
                frames: 2,
            }),
        ],
        expect: SelfTestExpect::default(),
    };
    let rep = execute_self_test(&mut world, "budget-1-vs-7".to_string(), &sc);
    assert!(!rep.ok);
    assert_eq!(rep.frames, 1, "must stop exactly at 1 executed tick");
    assert_eq!(rep.unexecuted_steps, 2);
    assert!(rep.failures.iter().any(|f| f.contains("maxFrames (1)")));
    assert!(rep.failures.iter().any(|f| f.contains("unexecutedSteps")));
}

#[test]
fn reset_does_not_bypass_monotonic_executed_ticks_budget() {
    let mut world = minimal_world();
    let sc = SelfTestScenario {
        self_test: 1,
        description: "reset resets world clock but not executed_ticks budget".to_string(),
        scene: None,
        seed_state: None,
        save_data: None,
        max_frames: 5,
        steps: vec![
            SelfTestStep::Frames(FramesStep { frames: 4 }),
            SelfTestStep::Reset(ResetStep { reset: true }),
            SelfTestStep::Frames(FramesStep { frames: 4 }),
        ],
        expect: SelfTestExpect::default(),
    };
    let rep = execute_self_test(&mut world, "reset-budget".to_string(), &sc);
    assert!(!rep.ok);
    assert_eq!(rep.unexecuted_steps, 1);
    assert!(rep.failures.iter().any(|f| f.contains("maxFrames (5)")));
    assert!(rep.failures.iter().any(|f| f.contains("unexecutedSteps")));
}
