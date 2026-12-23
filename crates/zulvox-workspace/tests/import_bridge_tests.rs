use std::path::PathBuf;
use std::process::Command;

use zulvox_contract::AssetKind;
use zulvox_workspace::{
    ImportAssetOptions, ImportBackend, Workspace, WorkspaceError, probe_import_tools,
};

fn make_temp_project(tag: &str) -> (PathBuf, Workspace) {
    let dir = std::env::temp_dir().join(format!("zulvox-import-{tag}-{}", uuid::Uuid::new_v4()));
    let ws = Workspace::create(&dir, "3d-starter", Some("Import Test")).expect("init temp project");
    (dir, ws)
}

#[test]
fn imports_obj_mtl_and_registers_scene_asset() {
    let (dir, mut ws) = make_temp_project("obj");
    let src_dir = std::env::temp_dir().join(format!("zulvox-src-obj-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&src_dir).expect("mkdir src");

    let mtl = "newmtl beacon\nKd 0.2 0.7 1.0\nPm 0.2\nPr 0.3\nKe 0.6 2.4 4.8\n";
    std::fs::write(src_dir.join("beacon.mtl"), mtl).expect("write mtl");
    let obj = "mtllib beacon.mtl\nv -0.5 1.0 0\nv 0.5 1.0 0\nv 0 2.0 0\nusemtl beacon\nf 1 2 3\n";
    let obj_path = src_dir.join("beacon.obj");
    std::fs::write(&obj_path, obj).expect("write obj");

    let res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: obj_path,
                ground_y: true,
                register_asset_key: Some("beacon_mesh".into()),
                ..Default::default()
            },
            "test",
        )
        .expect("import obj");

    assert!(res.ok);
    assert_eq!(res.kind, AssetKind::Mesh);
    assert_eq!(res.backend_used, "native-obj");
    assert_eq!(res.out_path, "assets/beacon.glb");
    assert_eq!(res.registered_key.as_deref(), Some("beacon_mesh"));
    assert_eq!(res.details["hasEmissiveStrength"], true);
    assert!((res.details["maxEmissiveStrength"].as_f64().unwrap() - 4.8).abs() < 1e-4);

    let out_file = dir.join(&res.out_path);
    assert!(out_file.is_file());
    let scene = ws.read_scene(None).expect("read scene");
    let decl = scene.assets.get("beacon_mesh").expect("registered asset");
    assert_eq!(decl.kind, AssetKind::Mesh);
    assert_eq!(decl.path, "assets/beacon.glb");

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&src_dir);
}

#[test]
fn imports_ogg_and_mp3_audio_assets_with_validation() {
    let (dir, mut ws) = make_temp_project("audio");
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("zulvox-audio")
        .join("tests")
        .join("fixtures");

    let ogg_res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: fixtures.join("tone_440.ogg"),
                register_asset_key: Some("bgm_ogg".into()),
                ..Default::default()
            },
            "test",
        )
        .expect("import ogg");
    assert_eq!(ogg_res.kind, AssetKind::Audio);
    assert_eq!(ogg_res.backend_used, "native-ogg");
    assert_eq!(ogg_res.details["format"], "ogg");
    assert!(ogg_res.details["durationS"].as_f64().unwrap() > 0.1);

    let mp3_res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: fixtures.join("tone_440.mp3"),
                register_asset_key: Some("sfx_mp3".into()),
                ..Default::default()
            },
            "test",
        )
        .expect("import mp3");
    assert_eq!(mp3_res.kind, AssetKind::Audio);
    assert_eq!(mp3_res.backend_used, "native-mp3");
    assert_eq!(mp3_res.details["format"], "mp3");
    assert_eq!(mp3_res.details["channels"], 2);

    let bad_path = dir.join("bad.ogg");
    std::fs::write(&bad_path, b"OggSnotvalidvorbis").expect("write bad ogg");
    let err = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: bad_path,
                ..Default::default()
            },
            "test",
        )
        .expect_err("corrupt ogg should fail");
    assert!(matches!(err, WorkspaceError::ImportFailed(_)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rejects_unsupported_backend_for_blend_and_fbx_honestly() {
    let (dir, mut ws) = make_temp_project("backends");
    let fake_blend = dir.join("dummy.blend");
    std::fs::write(&fake_blend, b"BLENDER").expect("write dummy blend");
    let err_blend = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: fake_blend,
                backend: ImportBackend::Native,
                ..Default::default()
            },
            "test",
        )
        .expect_err("native backend rejected for .blend");
    assert!(matches!(err_blend, WorkspaceError::ImportFailed(_)));

    let fake_fbx = dir.join("dummy.fbx");
    std::fs::write(&fake_fbx, b"Kaydara FBX Binary").expect("write dummy fbx");
    let err_fbx = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: fake_fbx,
                backend: ImportBackend::Native,
                ..Default::default()
            },
            "test",
        )
        .expect_err("corrupt fbx rejected by native decoder");
    assert!(matches!(err_fbx, WorkspaceError::ImportFailed(_)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn imports_native_ascii_fbx_without_external_tools() {
    let (dir, mut ws) = make_temp_project("native-fbx");
    let src_dir = std::env::temp_dir().join(format!("zulvox-src-fbx-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&src_dir).expect("mkdir src");
    let fbx_path = src_dir.join("pedestal_native.fbx");
    std::fs::write(
        &fbx_path,
        r#"
; FBX 7.4.0 project file
FBXHeaderExtension:  {
    FBXVersion: 7400
}
Objects:  {
    Geometry: 1, "Geometry::Pedestal", "Mesh" {
        Vertices: *12 {
            a: -1,1,0, 1,1,0, 1,3,0, -1,3,0
        }
        PolygonVertexIndex: *4 {
            a: 0,1,2,-4
        }
    }
    Material: 2, "Material::Brass", "" {
        Properties70:  {
            P: "DiffuseColor", "Color", "", "A",0.85,0.68,0.28
        }
    }
}
"#,
    )
    .expect("write ascii fbx");

    let res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: fbx_path,
                backend: ImportBackend::Native,
                ground_y: true,
                register_asset_key: Some("pedestal_native".into()),
                ..Default::default()
            },
            "test",
        )
        .expect("import native ascii fbx");
    assert!(res.ok);
    assert_eq!(res.backend_used, "native-fbx");
    assert_eq!(res.details["fbxFormat"], "ascii-fbx");
    assert_eq!(res.details["triangleCount"], 2);
    assert!(dir.join(&res.out_path).is_file());

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&src_dir);
}

#[test]
fn blender_bridge_roundtrips_blend_and_fbx_when_available() {
    let tools = probe_import_tools();
    if !tools.blender.available {
        eprintln!("SKIP: Blender not installed on host");
        return;
    }
    let blender_bin = tools.blender.path.expect("blender path");
    let (dir, mut ws) = make_temp_project("blender");
    let src_dir = std::env::temp_dir().join(format!("zulvox-src-blend-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&src_dir).expect("mkdir src");

    let blend_path = src_dir.join("glow_orb.blend");
    let fbx_path = src_dir.join("plinth.fbx");
    let py = format!(
        r#"
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.5, location=(0, 0, 1.0))
obj = bpy.context.active_object
mat = bpy.data.materials.new(name="GlowMat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.1, 0.2, 0.3, 1.0)
bsdf.inputs["Emission Color"].default_value = (0.1, 0.9, 1.0, 1.0)
bsdf.inputs["Emission Strength"].default_value = 5.0
obj.data.materials.append(mat)
bpy.ops.wm.save_as_mainfile(filepath=r"{}")
bpy.ops.export_scene.fbx(filepath=r"{}")
"#,
        blend_path.display(),
        fbx_path.display()
    );
    let status = Command::new(&blender_bin)
        .args(["--background", "--factory-startup", "--python-expr", &py])
        .status()
        .expect("spawn blender");
    assert!(status.success(), "blender fixture creation failed");

    let blend_res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: blend_path,
                backend: ImportBackend::Blender,
                ground_y: true,
                register_asset_key: Some("glow_orb".into()),
                ..Default::default()
            },
            "test",
        )
        .expect("import .blend");
    assert_eq!(blend_res.backend_used, "blender");
    assert_eq!(blend_res.details["hasEmissiveStrength"], true);
    assert!((blend_res.details["maxEmissiveStrength"].as_f64().unwrap() - 5.0).abs() < 1e-3);

    let fbx_res = ws
        .import_asset(
            &ImportAssetOptions {
                source_path: fbx_path,
                backend: ImportBackend::Blender,
                ground_y: true,
                register_asset_key: Some("plinth".into()),
                ..Default::default()
            },
            "test",
        )
        .expect("import .fbx");
    assert_eq!(fbx_res.backend_used, "blender");
    assert!(dir.join(&fbx_res.out_path).is_file());

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&src_dir);
}
