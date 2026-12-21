use zulvox_contract::{ProjectTemplate, generate_template, parse_scene_json};
use zulvox_sim::{InputCommand, World, verify_replay};

fn load_bench(rel: &str) -> zulvox_contract::SceneDocument {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(rel);
    let raw = std::fs::read_to_string(&root).expect("read benchmark scene");
    parse_scene_json(&raw).expect("parse benchmark scene")
}

#[test]
fn physics_drop_3d_and_2d_are_bit_exact_and_snapshot_equivalent() {
    for rel in [
        "benchmarks/physics-drop-3d/scenes/main.scene.json",
        "benchmarks/physics-drop-2d/scenes/main.scene.json",
    ] {
        let scene = load_bench(rel);
        let mut w1 = World::from_scene(scene.clone(), None, 42);
        let mut w2 = World::from_scene(scene.clone(), None, 42);

        let mut snap_at_180 = None;
        for t in 1..=600u64 {
            w1.step_tick();
            w2.step_tick();
            if t % 60 == 0 {
                assert_eq!(w1.digest(), w2.digest(), "{rel} diverged at tick {t}");
            }
            if t == 180 {
                snap_at_180 = Some(w1.snapshot().expect("snapshot succeeds"));
            }
        }

        // Restore tick 180 snapshot and re-run 120 ticks; must match tick 300 exactly.
        let mut w_target = World::from_scene(scene.clone(), None, 42);
        w_target.step_n(300);
        let expected_300 = w_target.digest();

        let mut w_restore = World::from_scene(scene, None, 999);
        w_restore
            .restore(snap_at_180.as_ref().unwrap())
            .expect("restore succeeds");
        w_restore.step_n(120);
        assert_eq!(
            w_restore.digest(),
            expected_300,
            "{rel} snapshot restore diverged!"
        );
    }
}

#[test]
fn configurable_non_60hz_tick_rates_stay_deterministic() {
    let base_3d = generate_template(ProjectTemplate::ThreeDStarter, "Tick Test").scene;
    for rate in [30u32, 60u32, 120u32] {
        let mut scene = base_3d.clone();
        scene.meta.tick_rate = Some(rate);
        let mut w1 = World::from_scene(scene.clone(), None, 7);
        let mut w2 = World::from_scene(scene, None, 7);
        assert_eq!(w1.clock.tick_rate, rate);
        w1.step_n(rate as u64 * 2);
        w2.step_n(rate as u64 * 2);
        assert_eq!(w1.digest(), w2.digest(), "tickRate {rate} diverged");
    }
}

#[test]
fn replay_verification_passes_and_catches_tampering() {
    let scene = load_bench("benchmarks/goal-walk-3d/scenes/main.scene.json");
    let mut w = World::from_scene(scene.clone(), None, 123);
    w.enable_recording(true);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(90),
    });
    w.step_n(120);
    assert!(w.goals_reached.contains("finish"));
    let replay = w.export_replay("goal-walk-3d");

    let ok = verify_replay(scene.clone(), None, &replay);
    assert!(ok.ok, "replay failed: {ok:?}");

    let mut tampered = replay.clone();
    tampered.seed += 1;
    let bad = verify_replay(scene, None, &tampered);
    assert!(!bad.ok);
    assert!(bad.diverged_subsystem.is_some());
}
