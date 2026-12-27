use glam::Quat;
use serde_json::json;
use zulvox_anim::{
    ChannelInterpolation, ChannelPath, evaluate_clip, load_skinned_glb_bytes_with_report,
};

fn build_non_unit_hermite_glb() -> Vec<u8> {
    let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
    let joints: [[u8; 4]; 3] = [[0, 0, 0, 0]; 3];
    let weights: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0]; 3];
    let indices: [u16; 3] = [0, 1, 2];
    let ibm: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    // Keyframe interval [0.25, 1.75] => dt = 1.5 (non-unit dt!)
    let times: [f32; 2] = [0.25, 1.75];
    // Strongly non-unit Hermite rotation tangents:
    // t=0.25: in=[0,0,0,0], v=[0,0,0,1], out=[5.0, -3.0, 2.0, 1.5]
    // t=1.75: in=[-4.0, 2.5, -1.5, -0.5], v=[0, 0, 0.70710677, 0.70710677], out=[0,0,0,0]
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    let cubic_rot: [[f32; 4]; 6] = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [5.0, -3.0, 2.0, 1.5],
        [-4.0, 2.5, -1.5, -0.5],
        [0.0, 0.0, s45, s45],
        [0.0, 0.0, 0.0, 0.0],
    ];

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
    for col in ibm {
        for v in col {
            ibm_b.extend_from_slice(&v.to_le_bytes());
        }
    }
    let (ibm_off, ibm_len) = push_pad(&mut bin, &ibm_b);

    let mut t_b = Vec::new();
    for t in times {
        t_b.extend_from_slice(&t.to_le_bytes());
    }
    let (t_off, t_len) = push_pad(&mut bin, &t_b);

    let mut cr_b = Vec::new();
    for v in cubic_rot {
        for c in v {
            cr_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    let (cr_off, cr_len) = push_pad(&mut bin, &cr_b);

    let gltf = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "root" },
            { "name": "mesh_node", "mesh": 0, "skin": 0 }
        ],
        "skins": [{ "joints": [0], "inverseBindMatrices": 5 }],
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
            "name": "non_unit_hermite",
            "samplers": [
                { "input": 6, "interpolation": "CUBICSPLINE", "output": 7 }
            ],
            "channels": [
                { "sampler": 0, "target": { "node": 0, "path": "rotation" } }
            ]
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
            { "buffer": 0, "byteOffset": cr_off, "byteLength": cr_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 5, "componentType": 5126, "count": 1, "type": "MAT4" },
            { "bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.25], "max": [1.75] },
            { "bufferView": 7, "componentType": 5126, "count": 6, "type": "VEC4" }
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
fn g5_challenger_hermite_cubic_non_unit_tangent_rotation_exact_match() {
    let glb = build_non_unit_hermite_glb();
    let report = load_skinned_glb_bytes_with_report(&glb).expect("load glb");
    let clip = &report.asset.clips["non_unit_hermite"];
    assert_eq!(clip.channels[0].path, ChannelPath::Rotation);
    assert_eq!(
        clip.channels[0].interpolation,
        ChannelInterpolation::CubicSpline
    );

    let dt = 1.5_f32;
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    let v0 = [0.0_f32, 0.0, 0.0, 1.0];
    let b0 = [5.0_f32, -3.0, 2.0, 1.5];
    let v1 = [0.0_f32, 0.0, s45, s45];
    let a1 = [-4.0_f32, 2.5, -1.5, -0.5];

    for &s in &[0.25_f32, 0.5, 0.75] {
        let t_sample = 0.25 + s * dt;
        let pose = evaluate_clip(&report.asset, "non_unit_hermite", t_sample, false);
        let q = pose.locals[0].r;
        assert!(
            (q.length() - 1.0).abs() < 1e-5,
            "quaternion must be normalized at s={s}, got len={}",
            q.length()
        );

        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        let raw = [
            h00 * v0[0] + dt * h10 * b0[0] + h01 * v1[0] + dt * h11 * a1[0],
            h00 * v0[1] + dt * h10 * b0[1] + h01 * v1[1] + dt * h11 * a1[1],
            h00 * v0[2] + dt * h10 * b0[2] + h01 * v1[2] + dt * h11 * a1[2],
            h00 * v0[3] + dt * h10 * b0[3] + h01 * v1[3] + dt * h11 * a1[3],
        ];
        // Confirm raw Hermite norm is strongly non-unit (> 1.5)
        let raw_len =
            (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]).sqrt();
        assert!(
            raw_len > 1.5,
            "test requires non-unit raw Hermite norm, got {raw_len}"
        );

        let expected = Quat::from_xyzw(raw[0], raw[1], raw[2], raw[3]).normalize();
        assert!(
            q.dot(expected).abs() > 0.99999,
            "s={s}: expected {expected:?}, got {q:?}"
        );
    }
}
