use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use glam::Vec3;
use zulvox_anim::{
    RiggedCharacterSpec, blend_poses, evaluate_animator, evaluate_clip,
    generate_rigged_character_glb, is_skinned_gltf, load_skinned_glb_bytes, load_skinned_gltf,
    rest_pose, skin_mesh_vertices, write_rigged_character_glb,
};
use zulvox_contract::AnimatorComponent;

fn assert_glb_header(bytes: &[u8]) {
    assert!(bytes.len() >= 28);
    assert_eq!(&bytes[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
        bytes.len()
    );
}

fn bounds_y(verts: &[([f32; 3], [f32; 3])]) -> (f32, f32) {
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (p, n) in verts {
        assert!(p.iter().all(|c| c.is_finite()), "non-finite position {p:?}");
        assert!(n.iter().all(|c| c.is_finite()), "non-finite normal {n:?}");
        let n_len = Vec3::from_array(*n).length();
        assert!(
            (n_len - 1.0).abs() < 1e-3,
            "normal not unit length: {n:?} (len={n_len})"
        );
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    (min_y, max_y)
}

fn max_vertex_delta(a: &[([f32; 3], [f32; 3])], b: &[([f32; 3], [f32; 3])]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|((pa, _), (pb, _))| Vec3::from_array(*pa).distance(Vec3::from_array(*pb)))
        .fold(0.0_f32, f32::max)
}

#[test]
fn hero_and_guardian_roundtrip_and_grounding() {
    for style in ["hero", "guardian"] {
        let spec = RiggedCharacterSpec::preset(style, 42);
        let bytes = generate_rigged_character_glb(&spec).expect("generate glb");
        assert_glb_header(&bytes);

        let asset = load_skinned_glb_bytes(&bytes).expect("load glb bytes");
        assert_eq!(asset.joints.len(), 7, "{style} must have 7 joints");
        assert!(
            asset.clips.contains_key("idle"),
            "{style} missing idle clip"
        );
        assert!(
            asset.clips.contains_key("walk"),
            "{style} missing walk clip"
        );
        assert!(
            asset.clips.contains_key("jump"),
            "{style} missing jump clip"
        );
        assert_eq!(asset.clips.len(), 3);

        // Weight normalization invariant.
        for v in &asset.vertices {
            let sum: f32 = v.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "weights not normalized: {sum}");
        }

        // Rest pose matches grounded bounds [0.0, spec.height].
        let rp = rest_pose(&asset);
        let skinned_rest = skin_mesh_vertices(&asset, &rp);
        let (min_y, max_y) = bounds_y(&skinned_rest);
        assert!(
            min_y.abs() < 1e-4,
            "{style} expected min_y ~= 0.0, got {min_y}"
        );
        assert!(
            (max_y - spec.height).abs() < 1e-3,
            "{style} expected max_y ~= {}, got {max_y}",
            spec.height
        );
    }
}

#[test]
fn walk_deforms_limbs_significantly_and_normals_stay_unit() {
    let spec = RiggedCharacterSpec::preset("hero", 7);
    let bytes = generate_rigged_character_glb(&spec).unwrap();
    let asset = load_skinned_glb_bytes(&bytes).unwrap();

    let p0 = evaluate_clip(&asset, "walk", 0.0, true);
    let p2 = evaluate_clip(&asset, "walk", 0.2, true);
    let p4 = evaluate_clip(&asset, "walk", 0.4, true);

    let v0 = skin_mesh_vertices(&asset, &p0);
    let v2 = skin_mesh_vertices(&asset, &p2);
    let v4 = skin_mesh_vertices(&asset, &p4);

    let (min_y0, _) = bounds_y(&v0);
    let (min_y2, _) = bounds_y(&v2);
    let (min_y4, _) = bounds_y(&v4);
    assert!(min_y0.abs() < 0.02);
    assert!(min_y2 >= -0.01, "foot dipped below floor: {min_y2}");
    assert!(min_y4.abs() < 0.02);

    let d02 = max_vertex_delta(&v0, &v2);
    let d24 = max_vertex_delta(&v2, &v4);
    assert!(
        d02 > 0.15,
        "expected > 0.15m limb motion from t=0.0 to t=0.2, got {d02}"
    );
    assert!(
        d24 > 0.15,
        "expected > 0.15m limb motion from t=0.2 to t=0.4, got {d24}"
    );

    // Loop wrap matches t=0.0 at t=0.8.
    let p8 = evaluate_clip(&asset, "walk", 0.8, true);
    let v8 = skin_mesh_vertices(&asset, &p8);
    assert!(max_vertex_delta(&v0, &v8) < 1e-4);

    // Missing clip falls back cleanly to rest pose.
    let missing = evaluate_clip(&asset, "does_not_exist", 0.3, true);
    assert_eq!(missing, rest_pose(&asset));
}

#[test]
fn blend_poses_midpoint_is_strictly_between_idle_and_jump() {
    let spec = RiggedCharacterSpec::preset("guardian", 99);
    let bytes = generate_rigged_character_glb(&spec).unwrap();
    let asset = load_skinned_glb_bytes(&bytes).unwrap();

    let idle = evaluate_clip(&asset, "idle", 0.0, true);
    let jump = evaluate_clip(&asset, "jump", 0.25, false);
    let mid = blend_poses(&idle, &jump, 0.5);

    let v_idle = skin_mesh_vertices(&asset, &idle);
    let v_jump = skin_mesh_vertices(&asset, &jump);
    let v_mid = skin_mesh_vertices(&asset, &mid);
    bounds_y(&v_mid);

    let d_idle_mid = max_vertex_delta(&v_idle, &v_mid);
    let d_mid_jump = max_vertex_delta(&v_mid, &v_jump);
    let d_idle_jump = max_vertex_delta(&v_idle, &v_jump);
    assert!(
        d_idle_jump > 0.5,
        "idle vs jump should differ widely: {d_idle_jump}"
    );
    assert!(d_idle_mid > 0.15 && d_idle_mid < d_idle_jump);
    assert!(d_mid_jump > 0.15 && d_mid_jump < d_idle_jump);

    // Check left arm joint rotation angle is strictly halfway along shortest arc.
    let arm_l_idle = idle.locals[3].r;
    let arm_l_jump = jump.locals[3].r;
    let arm_l_mid = mid.locals[3].r;
    let full_ang = arm_l_idle.angle_between(arm_l_jump);
    let a1 = arm_l_idle.angle_between(arm_l_mid);
    let a2 = arm_l_mid.angle_between(arm_l_jump);
    assert!((a1 - full_ang * 0.5).abs() < 1e-3);
    assert!((a2 - full_ang * 0.5).abs() < 1e-3);

    // Animator helper uses speed and clip cleanly.
    let anim = AnimatorComponent {
        clip: "jump".to_string(),
        playing: true,
        looped: false,
        speed: 0.5,
        blend_s: 0.15,
        auto_locomotion: true,
        run_speed_threshold: None,
        graph: None,
        ik_chains: Vec::new(),
    };
    assert_eq!(evaluate_animator(&asset, &anim, 0.5), jump);
}

#[test]
fn generation_is_deterministic_and_disk_probe_works() {
    let spec = RiggedCharacterSpec::preset("hero", 12345);
    let a = generate_rigged_character_glb(&spec).unwrap();
    let b = generate_rigged_character_glb(&spec).unwrap();
    assert_eq!(a, b, "generated GLB must be byte-identical");

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("zulvox_anim_test_{nonce}"));
    let glb_path = dir.join("hero.glb");
    let written = write_rigged_character_glb(&spec, &glb_path).unwrap();
    assert_eq!(written, a);
    assert!(is_skinned_gltf(&glb_path));

    let loaded = load_skinned_gltf(&glb_path).unwrap();
    assert_eq!(loaded.joints.len(), 7);

    // Non-skinned JSON glTF returns false for probe and Err(NoSkin) on load.
    let static_path = dir.join("static.gltf");
    fs::write(&static_path, r#"{"asset":{"version":"2.0"},"meshes":[]}"#).unwrap();
    assert!(!is_skinned_gltf(&static_path));
    assert!(load_skinned_gltf(&static_path).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rigged_characters_face_canonical_neg_z_forward() {
    for style in ["hero", "guardian"] {
        let spec = RiggedCharacterSpec::preset(style, 42);
        let bytes = generate_rigged_character_glb(&spec).unwrap();
        let asset = load_skinned_glb_bytes(&bytes).unwrap();
        let rp = rest_pose(&asset);
        let rest_verts = skin_mesh_vertices(&asset, &rp);

        // Boots (y <= 0.145) must extend forward along canonical -Z.
        let mut boot_min_z = f32::INFINITY;
        let mut boot_max_z = f32::NEG_INFINITY;
        let mut head_min_z = f32::INFINITY;
        let mut head_max_z = f32::NEG_INFINITY;
        let mut back_max_z = f32::NEG_INFINITY;
        for (v, (pos, _)) in asset.vertices.iter().zip(rest_verts.iter()) {
            let j = v.joints[0] as usize;
            if pos[1] <= 0.145 {
                boot_min_z = boot_min_z.min(pos[2]);
                boot_max_z = boot_max_z.max(pos[2]);
            }
            if (1.48..=1.58).contains(&pos[1]) {
                head_min_z = head_min_z.min(pos[2]);
                head_max_z = head_max_z.max(pos[2]);
            }
            if (0.54..=1.31).contains(&pos[1]) && j == 1 {
                back_max_z = back_max_z.max(pos[2]);
            }
            // Anatomical L (joints 3=arm_l, 5=leg_l) stays on -X; R (4=arm_r, 6=leg_r) stays on +X.
            if j == 3 || j == 5 {
                assert!(
                    pos[0] < 0.0,
                    "{style} left joint {j} had non-negative x={}",
                    pos[0]
                );
            } else if j == 4 || j == 6 {
                assert!(
                    pos[0] > 0.0,
                    "{style} right joint {j} had non-positive x={}",
                    pos[0]
                );
            }
        }
        assert!(
            boot_min_z < -0.15 && boot_max_z < 0.11,
            "{style} boots should point along -Z: min_z={boot_min_z}, max_z={boot_max_z}"
        );
        if style == "guardian" {
            // Visor protrudes forward on -Z; armored reactor pack sits on +Z back.
            assert!(
                head_min_z < -0.16 && back_max_z > 0.20,
                "guardian visor/back mismatch: head_min_z={head_min_z}, back_max_z={back_max_z}"
            );
        } else {
            // Hero eyes sit on -Z front; cape hangs on +Z back.
            assert!(
                head_min_z < -0.14 && back_max_z > 0.16,
                "hero eyes/cape mismatch: head_min_z={head_min_z}, back_max_z={back_max_z}"
            );
        }

        // In jump (t=0.25), hands swing forward overhead toward -Z and left leg swings forward (-Z).
        let jump_pose = evaluate_clip(&asset, "jump", 0.25, false);
        let jump_verts = skin_mesh_vertices(&asset, &jump_pose);
        let mut avg_hand_z = 0.0_f32;
        let mut hand_count = 0usize;
        let mut leg_l_min_z = f32::INFINITY;
        for (v, (pos, _)) in asset.vertices.iter().zip(jump_verts.iter()) {
            let j = v.joints[0] as usize;
            if (j == 3 || j == 4) && pos[1] > 1.5 {
                avg_hand_z += pos[2];
                hand_count += 1;
            }
            if j == 5 {
                leg_l_min_z = leg_l_min_z.min(pos[2]);
            }
        }
        assert!(
            hand_count > 0,
            "{style} expected raised hands above y=1.5 in jump"
        );
        avg_hand_z /= hand_count as f32;
        assert!(
            avg_hand_z < 0.0,
            "{style} expected jump hands forward (-Z), got avg_hand_z={avg_hand_z}"
        );
        assert!(
            leg_l_min_z < -0.25,
            "{style} expected jump leg_l tucked forward (-Z), got min_z={leg_l_min_z}"
        );
    }
}
