use glam::Quat;
use serde_json::json;
use zulvox_anim::{
    ChannelInterpolation, ChannelPath, evaluate_clip, load_skinned_glb_bytes_with_report,
};

fn build_cubic_and_morph_test_glb(include_morph_channel: bool) -> Vec<u8> {
    // 3 vertices, 1 triangle, 2 joints (joint 0 = root, joint 1 = child), 1 mesh node (node 2)
    let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
    let joints: [[u8; 4]; 3] = [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]];
    let weights: [[f32; 4]; 3] = [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
    ];
    let indices: [u16; 3] = [0, 1, 2];
    let ibms: [[[f32; 4]; 4]; 2] = [
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    ];

    let times: [f32; 2] = [0.0, 1.0];
    // Cubic spline translation: [in_tangent, value, out_tangent] per keyframe
    // t=0: in=[0,0,0], v=[0,0,0], out=[0,6,0]
    // t=1: in=[0,-6,0], v=[2,0,0], out=[0,0,0]
    // Midpoint t=0.5 => x=1.0, y=0.125*6 + (-0.125)*(-6) = 1.5
    let cubic_trans: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 6.0, 0.0],
        [0.0, -6.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ];

    // Cubic spline rotation on joint 1:
    // t=0: in=[0,0,0,0], v=[0,0,0,1], out=[2,0,0,0]
    // t=1: in=[-2,0,0,0], v=[0,0.70710677,0,0.70710677], out=[0,0,0,0]
    // Raw Hermite at t=0.5 has non-unit norm, testing normalization.
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    let cubic_rot: [[f32; 4]; 6] = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0, 0.0],
        [-2.0, 0.0, 0.0, 0.0],
        [0.0, s45, 0.0, s45],
        [0.0, 0.0, 0.0, 0.0],
    ];

    let morph_weights: [f32; 2] = [0.0, 1.0];

    let mut bin = Vec::<u8>::new();
    let push_pad = |buf: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
        let off = buf.len();
        buf.extend_from_slice(bytes);
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
        (off, bytes.len())
    };

    let mut pos_b = Vec::new();
    for p in positions {
        for c in p {
            pos_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    let (pos_off, pos_len) = push_pad(&mut bin, &pos_b);

    let mut nrm_b = Vec::new();
    for n in normals {
        for c in n {
            nrm_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    let (nrm_off, nrm_len) = push_pad(&mut bin, &nrm_b);

    let mut j_b = Vec::new();
    for j in joints {
        j_b.extend_from_slice(&j);
    }
    let (j_off, j_len) = push_pad(&mut bin, &j_b);

    let mut w_b = Vec::new();
    for w in weights {
        for c in w {
            w_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    let (w_off, w_len) = push_pad(&mut bin, &w_b);

    let mut idx_b = Vec::new();
    for i in indices {
        idx_b.extend_from_slice(&i.to_le_bytes());
    }
    let (idx_off, idx_len) = push_pad(&mut bin, &idx_b);

    let mut ibm_b = Vec::new();
    for m in ibms {
        for col in m {
            for v in col {
                ibm_b.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let (ibm_off, ibm_len) = push_pad(&mut bin, &ibm_b);

    let mut t_b = Vec::new();
    for t in times {
        t_b.extend_from_slice(&t.to_le_bytes());
    }
    let (t_off, t_len) = push_pad(&mut bin, &t_b);

    let mut ct_b = Vec::new();
    for v in cubic_trans {
        for c in v {
            ct_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    let (ct_off, ct_len) = push_pad(&mut bin, &ct_b);

    let mut cr_b = Vec::new();
    for v in cubic_rot {
        for c in v {
            cr_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    let (cr_off, cr_len) = push_pad(&mut bin, &cr_b);

    let mut mw_b = Vec::new();
    for v in morph_weights {
        mw_b.extend_from_slice(&v.to_le_bytes());
    }
    let (mw_off, mw_len) = push_pad(&mut bin, &mw_b);

    let mut samplers = vec![
        json!({ "input": 6, "interpolation": "CUBICSPLINE", "output": 7 }),
        json!({ "input": 6, "interpolation": "CUBICSPLINE", "output": 8 }),
    ];
    let mut channels = vec![
        json!({ "sampler": 0, "target": { "node": 0, "path": "translation" } }),
        json!({ "sampler": 1, "target": { "node": 1, "path": "rotation" } }),
    ];
    if include_morph_channel {
        samplers.push(json!({ "input": 6, "interpolation": "LINEAR", "output": 9 }));
        channels.push(json!({ "sampler": 2, "target": { "node": 2, "path": "weights" } }));
    }

    let gltf = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 2] }],
        "nodes": [
            { "name": "root", "children": [1] },
            { "name": "child" },
            { "name": "mesh_node", "mesh": 0, "skin": 0 }
        ],
        "skins": [{ "joints": [0, 1], "inverseBindMatrices": 5 }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "JOINTS_0": 2,
                    "WEIGHTS_0": 3
                },
                "indices": 4
            }]
        }],
        "animations": [{
            "name": "cubic_pose",
            "samplers": samplers,
            "channels": channels
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": j_off, "byteLength": j_len, "target": 34962 },
            { "buffer": 0, "byteOffset": w_off, "byteLength": w_len, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 },
            { "buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len },
            { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
            { "buffer": 0, "byteOffset": ct_off, "byteLength": ct_len },
            { "buffer": 0, "byteOffset": cr_off, "byteLength": cr_len },
            { "buffer": 0, "byteOffset": mw_off, "byteLength": mw_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 5, "componentType": 5126, "count": 2, "type": "MAT4" },
            { "bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
            { "bufferView": 7, "componentType": 5126, "count": 6, "type": "VEC3" },
            { "bufferView": 8, "componentType": 5126, "count": 6, "type": "VEC4" },
            { "bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR" }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&gltf).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    out
}

#[test]
fn g5_cubic_spline_preserves_tangents_evaluates_hermite_and_warns_on_morph_weights() {
    let glb = build_cubic_and_morph_test_glb(true);
    let report = load_skinned_glb_bytes_with_report(&glb).expect("load cubic+morph GLB");

    assert_eq!(report.cubic_spline_channels, 2);
    assert_eq!(report.morph_target_channels, 1);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("MorphTargetWeights")),
        "expected warning for MorphTargetWeights channel, got: {:?}",
        report.warnings
    );

    let clip = report
        .asset
        .clips
        .get("cubic_pose")
        .expect("cubic_pose clip present");
    let trans_ch = clip
        .channels
        .iter()
        .find(|c| c.path == ChannelPath::Translation)
        .expect("translation channel");
    assert_eq!(trans_ch.interpolation, ChannelInterpolation::CubicSpline);
    assert_eq!(trans_ch.in_tangents.len(), 2);
    assert_eq!(trans_ch.out_tangents.len(), 2);

    let rot_ch = clip
        .channels
        .iter()
        .find(|c| c.path == ChannelPath::Rotation)
        .expect("rotation channel");
    assert_eq!(rot_ch.interpolation, ChannelInterpolation::CubicSpline);

    // Evaluate midpoint t=0.5
    let mid_pose = evaluate_clip(&report.asset, "cubic_pose", 0.5, false);

    // Translation midpoint: X=1.0, Y=1.5 (non-zero tangent arch; linear would be Y=0.0)
    let t = mid_pose.locals[0].t;
    assert!((t.x - 1.0).abs() < 1e-4, "expected x=1.0, got {}", t.x);
    assert!(
        (t.y - 1.5).abs() < 1e-4,
        "expected cubic tangent y=1.5, got {}",
        t.y
    );
    assert!(t.z.abs() < 1e-4);

    // Rotation midpoint: exact normalized Hermite polynomial
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    let raw_expected = Quat::from_xyzw(
        0.125 * 2.0 + (-0.125) * (-2.0), // 0.5
        0.5 * s45,
        0.0,
        0.5 * 1.0 + 0.5 * s45,
    );
    let expected_q = raw_expected.normalize();
    let actual_q = mid_pose.locals[1].r;
    assert!(
        (actual_q.length() - 1.0).abs() < 1e-5,
        "rotation quaternion must be unit length, got {}",
        actual_q.length()
    );
    assert!(
        actual_q.dot(expected_q).abs() > 0.9999,
        "expected normalized cubic quaternion {expected_q:?}, got {actual_q:?}"
    );
}
