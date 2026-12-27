use zulvox_profiler::{FlightRecorder, FrameSample, MeasurementState, TickSample, diff_profiles};

#[test]
fn measurement_state_distinguishes_unmeasured_from_zero() {
    let unmeasured = MeasurementState::Unmeasured;
    let zero = MeasurementState::Measured(0);
    let timed = MeasurementState::Measured(125);

    assert_ne!(unmeasured, zero);
    assert!(!unmeasured.is_measured());
    assert_eq!(unmeasured.measured_us(), None);
    assert_eq!(unmeasured.unwrap_or(99), 99);

    assert!(zero.is_measured());
    assert_eq!(zero.measured_us(), Some(0));
    assert_eq!(zero.unwrap_or(99), 0);

    assert!(timed.is_measured());
    assert_eq!(timed.measured_us(), Some(125));

    let j_unmeasured = serde_json::to_string(&unmeasured).expect("serialize unmeasured");
    let j_zero = serde_json::to_string(&zero).expect("serialize zero");
    assert_ne!(j_unmeasured, j_zero);
    assert_eq!(
        serde_json::from_str::<MeasurementState>(&j_unmeasured).unwrap(),
        MeasurementState::Unmeasured
    );
    assert_eq!(
        serde_json::from_str::<MeasurementState>(&j_zero).unwrap(),
        MeasurementState::Measured(0)
    );
}

#[test]
fn tick_sample_preserves_backwards_json_compatibility_and_new_fields() {
    let legacy_json = r#"{
        "tick": 42,
        "totalUs": 3200,
        "physicsUs": 1100,
        "navUs": 200,
        "animUs": 150,
        "vfxUs": 100,
        "eventsUs": 50,
        "scriptsUs": 800,
        "renderUs": 800,
        "entityCount": 12,
        "contactCount": 3,
        "particleCount": 16,
        "scriptCount": 2,
        "drawCount": 9
    }"#;

    let decoded: TickSample = serde_json::from_str(legacy_json).expect("decode legacy TickSample");
    assert_eq!(decoded.tick, 42);
    assert_eq!(decoded.total_us, 3200);
    assert_eq!(decoded.state_revision, 0);
    assert_eq!(decoded.content_revision, "");
    assert_eq!(decoded.combat_us, 0);
    assert_eq!(decoded.camera_us, 0);
    assert_eq!(decoded.rollback_depth, 0);
    assert_eq!(decoded.wait_us, 0);

    let full = TickSample {
        tick: 43,
        total_us: 4500,
        physics_us: 1000,
        nav_us: 200,
        anim_us: 150,
        vfx_us: 120,
        combat_us: 310,
        camera_us: 90,
        events_us: 50,
        scripts_us: 600,
        render_us: 1200,
        state_revision: 77,
        content_revision: "rev-abc".to_string(),
        rollback_depth: 2,
        wait_us: 14,
        entity_count: 15,
        contact_count: 4,
        particle_count: 32,
        script_count: 3,
        draw_count: 11,
    };
    let encoded = serde_json::to_string(&full).expect("encode full TickSample");
    let roundtrip: TickSample = serde_json::from_str(&encoded).expect("decode full TickSample");
    assert_eq!(roundtrip, full);
}

#[test]
fn flight_recorder_tracks_frame_samples_ring_and_render_stats() {
    let mut rec = FlightRecorder::new(3);
    rec.record(TickSample {
        tick: 1,
        total_us: 2000,
        combat_us: 400,
        camera_us: 150,
        vfx_us: 250,
        state_revision: 10,
        content_revision: "content-1".to_string(),
        ..TickSample::default()
    });
    rec.record_render_stats(900, 14);
    assert_eq!(rec.samples()[0].render_us, 900);
    assert_eq!(rec.samples()[0].draw_count, 14);
    assert_eq!(rec.samples()[0].total_us, 2900);

    // Calling again updates without double counting render_us.
    rec.record_render_stats(1100, 18);
    assert_eq!(rec.samples()[0].total_us, 3100);
    assert_eq!(rec.samples()[0].draw_count, 18);

    assert_eq!(rec.samples()[0].combat_us, 400);
    assert_eq!(rec.samples()[0].camera_us, 150);
    assert_eq!(rec.samples()[0].vfx_us, 250);

    let summary = rec.summary();
    assert_eq!(summary.subsystems.len(), 7);

    let diff = diff_profiles(&summary, &summary, 5.0);
    assert_eq!(diff.verdict, "unchanged");

    for fid in 1..=5u64 {
        rec.record_frame_sample(FrameSample {
            frame_id: fid,
            view_id: (fid % 2) as u32,
            captured_tick: fid * 2,
            state_revision: fid * 10,
            content_revision: "content-1".to_string(),
            cpu_extract_us: 50 + fid,
            cpu_submit_us: 200 + fid,
            gpu_pass_us: if fid % 2 == 0 {
                MeasurementState::Measured(0)
            } else {
                MeasurementState::Unmeasured
            },
            readback_us: 300,
            png_encode_us: 400,
            draw_count: 12,
            resident_cpu_bytes: 1024,
            resident_gpu_bytes: 2048,
            audio_underruns: 0,
            queue_latency_us: 15,
        });
    }

    assert_eq!(rec.frame_len(), 3);
    let frames = rec.frame_samples();
    let ids: Vec<u64> = frames.iter().map(|f| f.frame_id).collect();
    assert_eq!(ids, vec![3, 4, 5]);
    assert_eq!(frames[0].gpu_pass_us, MeasurementState::Unmeasured);
    assert_eq!(frames[1].gpu_pass_us, MeasurementState::Measured(0));
    assert_eq!(rec.latest_frame_sample().unwrap().frame_id, 5);

    rec.clear_frames();
    assert_eq!(rec.frame_len(), 0);
    assert_eq!(rec.len(), 1);
}
