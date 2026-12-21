use zulvox_contract::VfxEmitterComponent;
use zulvox_vfx::{VfxSystem, list_presets, parse_hex_rgba_linear, preset_emitter, resolve_emitter};

fn assert_finite_vec3(v: [f32; 3]) {
    assert!(
        v.iter().all(|c| c.is_finite()),
        "expected finite vec3, got {v:?}"
    );
}

fn assert_finite_rgba(c: [f32; 4]) {
    assert!(
        c.iter().all(|ch| ch.is_finite()),
        "expected finite rgba, got {c:?}"
    );
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[test]
fn presets_catalog_and_hex_color_parsing() {
    assert_eq!(
        list_presets(),
        &["sparks", "smoke", "fire", "magic", "snow", "dust", "burst"]
    );

    assert!(preset_emitter("unknown", 1).is_none());
    let fire = preset_emitter("FIRE", 42).expect("case-insensitive preset lookup");
    assert_eq!(fire.preset.as_deref(), Some("fire"));
    assert_eq!(fire.seed, 42);

    // Resolving a preset created from JSON defaults fills tuned preset values while preserving overrides.
    let json_emitter: VfxEmitterComponent =
        serde_json::from_str(r##"{"preset":"smoke","rate":22.5,"seed":99}"##).unwrap();
    let resolved = resolve_emitter(&json_emitter);
    assert_eq!(resolved.preset.as_deref(), Some("smoke"));
    assert_eq!(resolved.rate, 22.5);
    assert_eq!(resolved.seed, 99);
    assert_eq!(
        resolved.gravity,
        preset_emitter("smoke", 99).unwrap().gravity
    );

    // #RGB, #RRGGBB, and #RRGGBBAA conversion (sRGB -> linear RGB, linear alpha).
    let short = parse_hex_rgba_linear("#f00");
    assert!((short[0] - 1.0).abs() < 1e-6);
    assert!(short[1].abs() < 1e-6);
    assert!(short[2].abs() < 1e-6);
    assert!((short[3] - 1.0).abs() < 1e-6);

    let mid = parse_hex_rgba_linear("#808080");
    let expected_mid = (((128.0_f32 / 255.0) + 0.055) / 1.055).powf(2.4);
    assert!((mid[0] - expected_mid).abs() < 1e-5);
    assert!((mid[1] - expected_mid).abs() < 1e-5);
    assert!((mid[2] - expected_mid).abs() < 1e-5);
    assert!((mid[3] - 1.0).abs() < 1e-6);

    let with_alpha = parse_hex_rgba_linear("#00ff0080");
    assert!(with_alpha[0].abs() < 1e-6);
    assert!((with_alpha[1] - 1.0).abs() < 1e-6);
    assert!(with_alpha[2].abs() < 1e-6);
    assert!((with_alpha[3] - (128.0 / 255.0)).abs() < 1e-5);
}

#[test]
fn all_seven_presets_spawn_interpolate_and_expire_cleanly() {
    for (idx, name) in list_presets().iter().enumerate() {
        let mut sys = VfxSystem::new();
        let mut comp = preset_emitter(name, 100 + idx as u64).unwrap();
        let expected_start = parse_hex_rgba_linear(&comp.color_start);
        let expected_end = parse_hex_rgba_linear(&comp.color_end);
        let expected_size_start = comp.size[0];
        let expected_size_end = comp.size[1];

        sys.register_emitter(name, [1.0, 2.0, -3.0], &comp);
        if *name == "burst" {
            assert_eq!(sys.total_particles(), comp.burst as usize);
        }

        // Advance so every preset has active mid-life particles.
        for _ in 0..10 {
            sys.step(1.0 / 60.0);
        }
        assert!(
            sys.total_particles() > 0,
            "preset '{name}' should have live particles after stepping"
        );

        let emitter = sys.emitter(name).unwrap();
        for p in &emitter.particles {
            assert_finite_vec3(p.pos);
            assert_finite_vec3(p.vel);
            assert!(p.age.is_finite() && p.age >= 0.0);
            assert!(p.life.is_finite() && p.life > 0.0 && p.age < p.life);
            assert!((p.size_start - expected_size_start).abs() < 1e-6);
            assert!((p.size_end - expected_size_end).abs() < 1e-6);
            assert_finite_rgba(p.color_start);
            assert_finite_rgba(p.color_end);
            for ch in 0..4 {
                assert!((p.color_start[ch] - expected_start[ch]).abs() < 1e-6);
                assert!((p.color_end[ch] - expected_end[ch]).abs() < 1e-6);
            }
        }

        // Verify billboards interpolate size and color between start and end.
        let (verts, indices) = sys.build_billboards([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(verts.len(), emitter.particles.len() * 4);
        assert_eq!(indices.len(), emitter.particles.len() * 6);
        let p0 = &emitter.particles[0];
        let t = (p0.age / p0.life).clamp(0.0, 1.0);
        let expected_size = p0.size_start + (p0.size_end - p0.size_start) * t;
        let actual_width = verts[1].pos[0] - verts[0].pos[0];
        assert!(
            (actual_width - expected_size).abs() < 1e-4,
            "preset '{name}' expected quad width {expected_size}, got {actual_width}"
        );
        for ch in 0..4 {
            let expected_c = p0.color_start[ch] + (p0.color_end[ch] - p0.color_start[ch]) * t;
            assert!(
                (verts[0].color[ch] - expected_c).abs() < 1e-5,
                "preset '{name}' channel {ch} expected {expected_c}, got {}",
                verts[0].color[ch]
            );
        }

        // Stop continuous emission and verify all particles expire cleanly.
        comp.playing = false;
        let mut drain_sys = VfxSystem::new();
        let mut one_shot = comp;
        one_shot.burst = 8;
        one_shot.looped = false;
        drain_sys.register_emitter(name, [0.0, 0.0, 0.0], &one_shot);
        assert_eq!(drain_sys.total_particles(), 8);
        let expire_steps = ((one_shot.lifetime_s[1] + 0.5) * 60.0).ceil() as usize;
        for _ in 0..expire_steps {
            drain_sys.step(1.0 / 60.0);
        }
        assert_eq!(
            drain_sys.total_particles(),
            0,
            "preset '{name}' should expire all particles after max lifetime"
        );
    }
}

#[test]
fn deterministic_runs_match_digest_and_vertices_bit_for_bit() {
    fn run_sim() -> VfxSystem {
        let mut sys = VfxSystem::new();
        sys.register_emitter(
            "fire_a",
            [0.0, 0.5, 0.0],
            &preset_emitter("fire", 7).unwrap(),
        );
        sys.register_emitter(
            "sparks_b",
            [2.0, 1.0, -1.0],
            &preset_emitter("sparks", 13).unwrap(),
        );
        sys.trigger_burst("hit", [0.0, 1.5, 0.0], None, Some("burst"), 24, 55);
        for tick in 0..90 {
            if tick == 30 {
                sys.set_emitter_pose("fire_a", [0.5, 0.75, -0.25]);
            }
            if tick == 45 {
                sys.trigger_burst("sparks_b", [2.0, 1.0, -1.0], None, None, 12, 999);
            }
            sys.step(1.0 / 60.0);
        }
        sys
    }

    let a = run_sim();
    let b = run_sim();
    assert_eq!(a.digest_hex(), b.digest_hex());
    assert_eq!(a.summary(), b.summary());

    let (va, ia) = a.build_billboards([0.707, 0.0, -0.707], [0.0, 1.0, 0.0]);
    let (vb, ib) = b.build_billboards([0.707, 0.0, -0.707], [0.0, 1.0, 0.0]);
    assert_eq!(va.len(), vb.len());
    assert_eq!(ia, ib);
    for (x, y) in va.iter().zip(vb.iter()) {
        for i in 0..3 {
            assert_eq!(x.pos[i].to_bits(), y.pos[i].to_bits());
        }
        for i in 0..2 {
            assert_eq!(x.uv[i].to_bits(), y.uv[i].to_bits());
        }
        for i in 0..4 {
            assert_eq!(x.color[i].to_bits(), y.color[i].to_bits());
        }
    }
}

#[test]
fn snapshot_restore_produces_identical_future_digest() {
    let mut original = VfxSystem::new();
    original.register_emitter(
        "magic",
        [0.0, 1.0, 0.0],
        &preset_emitter("magic", 314).unwrap(),
    );
    original.register_emitter(
        "snow",
        [0.0, 5.0, 0.0],
        &preset_emitter("snow", 271).unwrap(),
    );
    original.trigger_burst("pop", [1.0, 1.0, 1.0], None, Some("burst"), 16, 42);

    for _ in 0..25 {
        original.step(1.0 / 60.0);
    }

    let snapshot = serde_json::to_string(&original).expect("serialize VfxSystem");
    let mut restored: VfxSystem = serde_json::from_str(&snapshot).expect("deserialize VfxSystem");
    assert_eq!(original.digest_hex(), restored.digest_hex());

    for _ in 0..60 {
        original.step(1.0 / 60.0);
        restored.step(1.0 / 60.0);
    }
    assert_eq!(original.digest_hex(), restored.digest_hex());
    assert_eq!(original.total_particles(), restored.total_particles());
}

#[test]
fn trigger_burst_spawns_exact_count_capped_by_max_particles() {
    let mut sys = VfxSystem::new();

    // New one-shot burst using default burst preset (max_particles = 256).
    sys.trigger_burst("b1", [0.0, 0.0, 0.0], None, None, 25, 1);
    assert_eq!(sys.emitter("b1").unwrap().particles.len(), 25);

    // Existing emitter with custom max_particles caps burst spawns.
    let mut capped = preset_emitter("sparks", 2).unwrap();
    capped.max_particles = 10;
    sys.register_emitter("capped", [0.0, 0.0, 0.0], &capped);
    sys.trigger_burst("capped", [0.0, 0.0, 0.0], None, None, 40, 3);
    assert_eq!(sys.emitter("capped").unwrap().particles.len(), 10);

    // Additional burst on a full emitter does not exceed max_particles.
    sys.trigger_burst("capped", [0.0, 0.0, 0.0], None, None, 5, 4);
    assert_eq!(sys.emitter("capped").unwrap().particles.len(), 10);

    // Explicit component passed to trigger_burst caps at component's max_particles.
    let mut comp = preset_emitter("fire", 5).unwrap();
    comp.max_particles = 7;
    sys.trigger_burst("b2", [1.0, 0.0, 0.0], Some(&comp), None, 20, 6);
    assert_eq!(sys.emitter("b2").unwrap().particles.len(), 7);

    // Removing emitter clears its particles.
    sys.remove_emitter("b1");
    assert_eq!(sys.total_particles(), 17);
}

#[test]
fn build_billboards_aligns_quads_to_camera_basis_and_handles_degenerate_inputs() {
    let mut sys = VfxSystem::new();
    let mut comp = preset_emitter("burst", 9).unwrap();
    comp.burst = 3;
    comp.size = [2.0, 2.0];
    sys.register_emitter("q", [1.0, 2.0, 3.0], &comp);

    // Unnormalized orthogonal basis vectors (should normalize cleanly).
    let cam_right = [0.0, 0.0, -3.0];
    let cam_up = [0.0, 5.0, 0.0];
    let expected_right = [0.0, 0.0, -1.0];
    let expected_up = [0.0, 1.0, 0.0];
    let expected_normal = cross(expected_right, expected_up);

    let (verts, indices) = sys.build_billboards(cam_right, cam_up);
    assert_eq!(verts.len(), 12);
    assert_eq!(indices.len(), 18);

    for q in 0..3 {
        let base = q * 4;
        let v0 = verts[base].pos;
        let v1 = verts[base + 1].pos;
        let v2 = verts[base + 2].pos;
        let v3 = verts[base + 3].pos;

        let edge_r = sub(v1, v0);
        let edge_u = sub(v3, v0);
        let normal = cross(edge_r, edge_u);

        // Edges parallel to camera right and up with length == particle size (2.0).
        assert!((dot(edge_r, expected_right) - 2.0).abs() < 1e-5);
        assert!(dot(edge_r, expected_up).abs() < 1e-5);
        assert!((dot(edge_u, expected_up) - 2.0).abs() < 1e-5);
        assert!(dot(edge_u, expected_right).abs() < 1e-5);
        assert!(dot(normal, expected_normal) > 0.0);

        // Diagonal matches right + up.
        let diag = sub(v2, v0);
        assert!((dot(diag, expected_right) - 2.0).abs() < 1e-5);
        assert!((dot(diag, expected_up) - 2.0).abs() < 1e-5);

        let ib = q * 6;
        let b = base as u32;
        assert_eq!(&indices[ib..ib + 6], &[b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    // Zero/NaN dt does not corrupt state; non-finite pose scrubs to finite values.
    let before = sys.digest_hex();
    sys.step(0.0);
    sys.step(-1.0);
    sys.step(f32::NAN);
    assert_eq!(before, sys.digest_hex());
    sys.set_emitter_pose("q", [f32::NAN, f32::INFINITY, -0.0]);
    assert!(
        sys.emitter("q")
            .unwrap()
            .position
            .iter()
            .all(|v| v.is_finite() && v.to_bits() == 0.0_f32.to_bits())
    );
}
