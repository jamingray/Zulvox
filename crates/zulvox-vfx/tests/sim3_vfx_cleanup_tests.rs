use zulvox_contract::VfxEmitterComponent;
use zulvox_vfx::{VfxSystem, preset_emitter};

#[test]
fn sim3_one_shot_emitters_retire_when_particles_expire() {
    let mut sys = VfxSystem::new();
    let baseline_digest = sys.digest_hex();

    // Persistent emitter registered via register_emitter has one_shot == false.
    let mut persistent_comp = preset_emitter("burst", 11).unwrap();
    persistent_comp.lifetime_s = [0.1, 0.12];
    persistent_comp.burst = 6;
    persistent_comp.looped = false;
    persistent_comp.playing = false;
    sys.register_emitter("persistent_fx", [0.0, 0.0, 0.0], &persistent_comp);
    assert!(!sys.emitter("persistent_fx").unwrap().one_shot);

    // Trigger burst creates a one-shot emitter with one_shot == true.
    let mut short_burst = preset_emitter("burst", 22).unwrap();
    short_burst.lifetime_s = [0.1, 0.15];
    short_burst.burst = 10;
    sys.trigger_burst(
        "burst_transient",
        [1.0, 0.0, 0.0],
        Some(&short_burst),
        None,
        10,
        22,
    );
    assert!(sys.emitter("burst_transient").unwrap().one_shot);

    // Explicit register_one_shot_emitter marks one_shot == true.
    sys.register_one_shot_emitter("explicit_oneshot", [2.0, 0.0, 0.0], &short_burst);
    assert!(sys.emitter("explicit_oneshot").unwrap().one_shot);

    // Existing emitter marked one-shot via mark_one_shot also retires on expiration.
    sys.register_emitter("marked_oneshot", [3.0, 0.0, 0.0], &persistent_comp);
    assert!(!sys.emitter("marked_oneshot").unwrap().one_shot);
    assert!(sys.mark_one_shot("marked_oneshot"));
    assert!(!sys.mark_one_shot("missing_emitter"));
    assert!(sys.emitter("marked_oneshot").unwrap().one_shot);

    // Serde preserves one_shot == true and omits one_shot when false.
    let json = serde_json::to_string(&sys).unwrap();
    let roundtrip: VfxSystem = serde_json::from_str(&json).unwrap();
    assert!(!roundtrip.emitter("persistent_fx").unwrap().one_shot);
    assert!(roundtrip.emitter("burst_transient").unwrap().one_shot);
    assert!(roundtrip.emitter("explicit_oneshot").unwrap().one_shot);
    assert!(roundtrip.emitter("marked_oneshot").unwrap().one_shot);

    // Step past max lifetime; all one-shot emitters retire while persistent remains.
    for _ in 0..20 {
        sys.step(1.0 / 60.0);
    }
    assert_eq!(sys.total_particles(), 0);
    assert!(sys.emitter("persistent_fx").is_some());
    assert!(sys.emitter("burst_transient").is_none());
    assert!(sys.emitter("explicit_oneshot").is_none());
    assert!(sys.emitter("marked_oneshot").is_none());

    // A VfxSystem with only one-shot bursts returns to exact empty digest once expired.
    let mut only_oneshots = VfxSystem::new();
    only_oneshots.trigger_burst("hit_a", [0.0, 1.0, 0.0], Some(&short_burst), None, 12, 33);
    only_oneshots.register_one_shot_emitter("hit_b", [1.0, 1.0, 0.0], &short_burst);
    for _ in 0..20 {
        only_oneshots.step(1.0 / 60.0);
    }
    assert!(only_oneshots.emitters().is_empty());
    assert_eq!(only_oneshots.digest_hex(), baseline_digest);
}

#[test]
fn sim3_repeated_burst_loop_stabilizes_emitter_count_and_bytes() {
    let mut sys = VfxSystem::new();
    let mut comp: VfxEmitterComponent = preset_emitter("burst", 5).unwrap();
    comp.lifetime_s = [0.20, 0.25];
    comp.burst = 8;

    let mut max_emitters_a = 0usize;
    let mut max_bytes_a = 0usize;
    let mut max_emitters_b = 0usize;
    let mut max_bytes_b = 0usize;

    for tick in 0..600u64 {
        if tick.is_multiple_of(5) {
            sys.trigger_burst(
                &format!("burst_{tick}"),
                [(tick % 7) as f32, 1.0, 0.0],
                Some(&comp),
                None,
                8,
                tick + 1,
            );
        }
        sys.step(1.0 / 60.0);

        if tick >= 120 {
            let count = sys.emitters().len();
            let bytes = serde_json::to_vec(&sys).unwrap().len();
            if tick < 360 {
                max_emitters_a = max_emitters_a.max(count);
                max_bytes_a = max_bytes_a.max(bytes);
            } else {
                max_emitters_b = max_emitters_b.max(count);
                max_bytes_b = max_bytes_b.max(bytes);
            }
        }
    }

    // 0.25s lifetime = 15 ticks; spawning every 5 ticks yields <= 4 live one-shot emitters at any time.
    assert!(max_emitters_a <= 5, "window A emitters: {max_emitters_a}");
    assert!(max_emitters_b <= 5, "window B emitters: {max_emitters_b}");
    assert_eq!(max_emitters_a, max_emitters_b);
    assert!(
        max_bytes_b <= max_bytes_a + 128,
        "snapshot bytes grew: A={max_bytes_a}, B={max_bytes_b}"
    );
}
