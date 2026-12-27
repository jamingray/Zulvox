use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use serde_json::json;
use zulvox_workspace::import::{ImportFidelityReport, ImportProvenance};
use zulvox_workspace::{ImportAssetOptions, ImportBackend, Workspace};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn make_temp_project(tag: &str) -> (PathBuf, Workspace) {
    let dir = std::env::temp_dir().join(format!("zulvox-g5-{tag}-{}", uuid::Uuid::new_v4()));
    let ws = Workspace::create(&dir, "3d-starter", Some("G5 Fidelity")).expect("init temp project");
    (dir, ws)
}

fn build_rigged_glb_bytes(include_morph_weights: bool) -> Vec<u8> {
    let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
    let tangents: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 1.0]; 3];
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
    let cubic_trans: [[f32; 3]; 6] = [
        [0.0; 3],
        [0.0; 3],
        [0.0, 2.0, 0.0],
        [0.0; 3],
        [1.0, 0.0, 0.0],
        [0.0; 3],
    ];
    let morph_w: [f32; 2] = [0.0, 1.0];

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

    let mut tan_b = Vec::new();
    for t in tangents {
        for c in t {
            tan_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    let (tan_off, tan_len) = push_pad(&mut bin, &tan_b);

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

    let mut mw_b = Vec::new();
    for v in morph_w {
        mw_b.extend_from_slice(&v.to_le_bytes());
    }
    let (mw_off, mw_len) = push_pad(&mut bin, &mw_b);

    let mut samplers = vec![json!({ "input": 7, "interpolation": "CUBICSPLINE", "output": 8 })];
    let mut channels =
        vec![json!({ "sampler": 0, "target": { "node": 0, "path": "translation" } })];
    if include_morph_weights {
        samplers.push(json!({ "input": 7, "interpolation": "LINEAR", "output": 9 }));
        channels.push(json!({ "sampler": 1, "target": { "node": 2, "path": "weights" } }));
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
        "skins": [{ "joints": [0, 1], "inverseBindMatrices": 6 }],
        "materials": [{ "name": "Mat0", "pbrMetallicRoughness": { "baseColorFactor": [1,1,1,1] } }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TANGENT": 2,
                    "JOINTS_0": 3,
                    "WEIGHTS_0": 4
                },
                "indices": 5,
                "material": 0
            }]
        }],
        "animations": [{
            "name": "idle",
            "samplers": samplers,
            "channels": channels
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": tan_off, "byteLength": tan_len, "target": 34962 },
            { "buffer": 0, "byteOffset": j_off, "byteLength": j_len, "target": 34962 },
            { "buffer": 0, "byteOffset": w_off, "byteLength": w_len, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 },
            { "buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len },
            { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
            { "buffer": 0, "byteOffset": ct_off, "byteLength": ct_len },
            { "buffer": 0, "byteOffset": mw_off, "byteLength": mw_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR" },
            { "bufferView": 6, "componentType": 5126, "count": 2, "type": "MAT4" },
            { "bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
            { "bufferView": 8, "componentType": 5126, "count": 6, "type": "VEC3" },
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

fn write_rigged_ascii_fbx(path: &Path) {
    let fbx = r#"
; FBX 7.4.0 project file
FBXHeaderExtension:  {
    FBXVersion: 7400
}
GlobalSettings:  {
    Properties70:  {
        P: "UnitScaleFactor", "double", "Number", "",100
        P: "UpAxis", "int", "Integer", "",1
        P: "FrontAxis", "int", "Integer", "",2
        P: "CoordAxis", "int", "Integer", "",0
    }
}
Objects:  {
    Geometry: 1, "Geometry::Hero", "Mesh" {
        Vertices: *9 {
            a: 0,0,0, 1,0,0, 0,1,0
        }
        PolygonVertexIndex: *3 {
            a: 0,1,-3
        }
    }
    Model: 2, "Model::Root", "LimbNode" {
    }
    Model: 3, "Model::Child", "LimbNode" {
    }
    Deformer: 4, "Deformer::Skin", "Skin" {
    }
    Deformer: 5, "Deformer::Cluster0", "Cluster" {
    }
    Deformer: 6, "Deformer::Cluster1", "Cluster" {
    }
    Deformer: 7, "Deformer::Smile", "BlendShape" {
    }
    Material: 8, "Material::Armor", "" {
        Properties70:  {
            P: "DiffuseColor", "Color", "", "A",0.7,0.7,0.75
        }
    }
    Texture: 9, "Texture::Albedo", "" {
    }
    AnimationStack: 10, "AnimStack::Walk", "" {
    }
    AnimationCurve: 11, "AnimationCurve::RootT", "" {
    }
}
"#;
    std::fs::write(path, fbx).expect("write rigged ascii fbx");
}

fn compile_mock_fbx2gltf_tool(dir: &Path, fixture_glb_path: &Path) -> PathBuf {
    let src_rs = dir.join("mock_fbx2gltf.rs");
    let exe_name = if cfg!(windows) {
        "mock_fbx2gltf.exe"
    } else {
        "mock_fbx2gltf"
    };
    let exe_path = dir.join(exe_name);
    let escaped = fixture_glb_path.display().to_string().replace('\\', "\\\\");
    let code = format!(
        r#"
use std::env;
use std::fs;
fn main() {{
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--version") {{
        println!("FBX2glTF 0.9.7-mock");
        return;
    }}
    let mut out_path = None;
    let mut i = 1;
    while i < args.len() {{
        if args[i] == "--output" && i + 1 < args.len() {{
            out_path = Some(args[i + 1].clone());
            i += 2;
        }} else {{
            i += 1;
        }}
    }}
    let out = out_path.expect("missing --output");
    let bytes = fs::read("{escaped}").expect("read fixture glb");
    fs::write(out, bytes).expect("write output glb");
}}
"#
    );
    std::fs::write(&src_rs, code).expect("write mock tool rs");
    let rustc = option_env!("RUSTC").unwrap_or("rustc");
    let st = Command::new(rustc)
        .arg(&src_rs)
        .arg("-o")
        .arg(&exe_path)
        .status()
        .expect("invoke rustc for mock fbx2gltf");
    assert!(st.success(), "rustc failed compiling mock fbx2gltf");
    exe_path
}

#[test]
fn g5_native_fbx_reports_dropped_skinning_animations_blendshapes_never_silently() {
    let _guard = ENV_LOCK.lock().unwrap();
    let (dir, mut ws) = make_temp_project("native-loss");
    let src_dir = std::env::temp_dir().join(format!("zulvox-g5-src-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&src_dir).expect("mkdir src");
    let fbx_path = src_dir.join("hero_rigged.fbx");
    write_rigged_ascii_fbx(&fbx_path);

    let res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: fbx_path,
                backend: ImportBackend::Native,
                ..Default::default()
            },
            "test",
        )
        .expect("native fbx geometry import succeeds with fidelity report");

    let report: ImportFidelityReport =
        serde_json::from_value(res.details["fidelityReport"].clone()).expect("fidelityReport");
    let prov: ImportProvenance =
        serde_json::from_value(res.details["provenance"].clone()).expect("provenance");

    assert_eq!(prov.importer_used, "native-fbx");
    assert!(!report.preserved.skinning);
    assert!(!report.preserved.morph_targets);
    assert!(!report.preserved.external_files);
    assert_eq!(report.source_counts.joints, 2);
    assert_eq!(report.output_counts.joints, 0);
    assert_eq!(report.source_counts.animations, 1);
    assert_eq!(report.output_counts.animations, 0);
    assert!(
        report
            .unsupported_features
            .contains(&"skinning".to_string())
    );
    assert!(
        report
            .unsupported_features
            .contains(&"animations".to_string())
    );
    assert!(
        report
            .unsupported_features
            .contains(&"blendshapes".to_string())
    );
    assert!(!report.warnings.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&src_dir);
}

#[test]
fn g5_auto_fbx_routes_rigged_animated_fbx_to_external_bridge_and_validates_counts() {
    let _guard = ENV_LOCK.lock().unwrap();
    let (dir, mut ws) = make_temp_project("auto-route");
    let src_dir = std::env::temp_dir().join(format!("zulvox-g5-ext-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&src_dir).expect("mkdir src");

    let fbx_path = src_dir.join("hero_rigged.fbx");
    write_rigged_ascii_fbx(&fbx_path);

    // Strip blendshape/texture from a rigged-only FBX so source-vs-output matches 1:1 on bridge
    let rigged_only_fbx = src_dir.join("hero_rigged_clean.fbx");
    std::fs::write(
        &rigged_only_fbx,
        r#"
FBXHeaderExtension: { FBXVersion: 7400 }
GlobalSettings: {
    Properties70: {
        P: "UnitScaleFactor", "double", "Number", "",100
    }
}
Objects: {
    Geometry: 1, "Geometry::Hero", "Mesh" {
        Vertices: *9 { a: 0,0,0, 1,0,0, 0,1,0 }
        PolygonVertexIndex: *3 { a: 0,1,-3 }
    }
    Model: 2, "Model::Root", "LimbNode" {}
    Model: 3, "Model::Child", "LimbNode" {}
    Deformer: 4, "Deformer::Skin", "Skin" {}
    Material: 5, "Material::Mat", "" {}
    AnimationStack: 6, "AnimStack::Idle", "" {}
}
"#,
    )
    .expect("write clean rigged fbx");

    let fixture_glb = src_dir.join("expected_rigged.glb");
    std::fs::write(&fixture_glb, build_rigged_glb_bytes(false)).expect("write fixture glb");
    let mock_bin = compile_mock_fbx2gltf_tool(&src_dir, &fixture_glb);

    let prev = std::env::var_os("ZULVOX_FBX2GLTF_BIN");
    unsafe {
        std::env::set_var("ZULVOX_FBX2GLTF_BIN", &mock_bin);
    }

    let res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: rigged_only_fbx,
                backend: ImportBackend::Auto,
                ..Default::default()
            },
            "test",
        )
        .expect("auto backend routes rigged fbx to external fbx2gltf bridge");

    unsafe {
        match prev {
            Some(v) => std::env::set_var("ZULVOX_FBX2GLTF_BIN", v),
            None => std::env::remove_var("ZULVOX_FBX2GLTF_BIN"),
        }
    }

    // Must route to external bridge rather than lossy native-fbx (unless Blender/Assimp was already installed)
    assert_ne!(
        res.backend_used, "native-fbx",
        "Auto backend must not choose lossy native-fbx when an external bridge is available"
    );
    let report: ImportFidelityReport =
        serde_json::from_value(res.details["fidelityReport"].clone()).expect("fidelityReport");
    assert!(report.preserved.skinning);
    assert_eq!(report.source_counts.joints, 2);
    assert_eq!(report.output_counts.joints, 2);
    assert_eq!(report.source_counts.animations, 1);
    assert_eq!(report.output_counts.animations, 1);
    assert!(report.unsupported_features.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&src_dir);
}

#[test]
fn g5_glb_and_gltf_fidelity_detect_cubic_morph_tangents_and_missing_sidecars() {
    let _guard = ENV_LOCK.lock().unwrap();
    let (dir, mut ws) = make_temp_project("gltf-checks");
    let src_dir = std::env::temp_dir().join(format!("zulvox-g5-gltf-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&src_dir).expect("mkdir src");

    let glb_path = src_dir.join("animated_morph.glb");
    std::fs::write(&glb_path, build_rigged_glb_bytes(true)).expect("write glb");

    let glb_res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: glb_path,
                ..Default::default()
            },
            "test",
        )
        .expect("import glb");
    let glb_rep: ImportFidelityReport =
        serde_json::from_value(glb_res.details["fidelityReport"].clone()).expect("fidelityReport");
    assert_eq!(glb_rep.source_counts.cubic_curves, 1);
    assert_eq!(glb_rep.source_counts.tangents, 1);
    assert_eq!(glb_rep.source_counts.morph_targets, 1);
    assert!(
        glb_rep
            .unsupported_features
            .contains(&"morph-target-weights".to_string())
    );

    let gltf_path = src_dir.join("missing_bin.gltf");
    std::fs::write(
        &gltf_path,
        r#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "nonexistent_mesh.bin", "byteLength": 12 }]
        }"#,
    )
    .expect("write gltf");

    let gltf_res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: gltf_path,
                ..Default::default()
            },
            "test",
        )
        .expect("import gltf with missing sidecar reports fidelity warning");
    let gltf_rep: ImportFidelityReport =
        serde_json::from_value(gltf_res.details["fidelityReport"].clone()).expect("fidelityReport");
    assert!(!gltf_rep.preserved.external_files);
    assert!(
        gltf_rep
            .unsupported_features
            .contains(&"missing-external-files".to_string())
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&src_dir);
}
