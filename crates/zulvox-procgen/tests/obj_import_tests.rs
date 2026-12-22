use std::path::PathBuf;

use image::{Rgba, RgbaImage};
use zulvox_procgen::{
    ObjImportOptions, ProcgenError, convert_obj_file_to_glb, convert_obj_str_to_glb,
};

fn extract_glb_json(glb: &[u8]) -> serde_json::Value {
    assert!(glb.len() > 20);
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    serde_json::from_slice(&glb[20..20 + json_len]).expect("parse glb json")
}

#[test]
fn converts_obj_with_mtl_hdr_emissive_and_embedded_texture_deterministically() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_dir: PathBuf =
        std::env::temp_dir().join(format!("zulvox-obj-test-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");

    let mut img = RgbaImage::new(2, 2);
    img.put_pixel(0, 0, Rgba([255, 160, 40, 255]));
    img.put_pixel(1, 0, Rgba([255, 200, 80, 255]));
    img.put_pixel(0, 1, Rgba([180, 90, 20, 255]));
    img.put_pixel(1, 1, Rgba([220, 140, 50, 255]));
    img.save(tmp_dir.join("albedo.png")).expect("save png");

    let mtl = r#"
newmtl lantern_glow
Kd 0.8 0.5 0.2
Pm 0.25
Pr 0.35
Ke 0.5 3.0 6.0
map_Kd -s 1 1 1 albedo.png
"#;
    std::fs::write(tmp_dir.join("lantern.mtl"), mtl).expect("write mtl");

    // Quad + negative indices, shifted above Y=0 to test ground_y.
    let obj = r#"
mtllib lantern.mtl
v -0.5 2.0 0.0
v  0.5 2.0 0.0
v  0.5 3.0 0.0
v -0.5 3.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
vn 0.0 0.0 1.0
usemtl lantern_glow
f -4/-4/-1 -3/-3/-1 -2/-2/-1 -1/-1/-1
"#;
    let obj_path = tmp_dir.join("lantern.obj");
    std::fs::write(&obj_path, obj).expect("write obj");

    let opts = ObjImportOptions {
        scale: 2.0,
        ground_y: true,
        center_xz: true,
        flip_uv_v: true,
    };
    let r1 = convert_obj_file_to_glb(&obj_path, &opts).expect("convert 1");
    let r2 = convert_obj_file_to_glb(&obj_path, &opts).expect("convert 2");

    assert_eq!(r1.glb_bytes, r2.glb_bytes, "OBJ->GLB must be deterministic");
    assert_eq!(r1.triangle_count, 2);
    assert_eq!(r1.material_count, 1);
    assert_eq!(r1.embedded_textures, 1);
    assert!(r1.has_emissive_strength);
    assert!((r1.max_emissive_strength - 6.0).abs() < 1e-5);
    assert!(
        r1.bounds_min[1].abs() < 1e-5,
        "ground_y min Y = {}",
        r1.bounds_min[1]
    );
    assert!((r1.bounds_max[1] - 2.0).abs() < 1e-5);

    let json = extract_glb_json(&r1.glb_bytes);
    assert_eq!(
        json["extensionsUsed"],
        serde_json::json!(["KHR_materials_emissive_strength"])
    );
    let mat = &json["materials"][0];
    let em = mat["emissiveFactor"].as_array().expect("emissiveFactor");
    assert!((em[0].as_f64().unwrap() - (0.5 / 6.0)).abs() < 1e-5);
    assert!((em[1].as_f64().unwrap() - 0.5).abs() < 1e-5);
    assert!((em[2].as_f64().unwrap() - 1.0).abs() < 1e-5);
    assert!(
        (mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
            .as_f64()
            .unwrap()
            - 6.0)
            .abs()
            < 1e-5
    );
    assert_eq!(json["images"].as_array().unwrap().len(), 1);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn synthesizes_flat_normals_and_rejects_empty_obj() {
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    let rep = convert_obj_str_to_glb(obj, None, "tri", &ObjImportOptions::default())
        .expect("convert simple tri");
    assert_eq!(rep.triangle_count, 1);
    assert_eq!(rep.vertex_count, 3);
    assert!(!rep.has_emissive_strength);

    let err = convert_obj_str_to_glb("# empty\n", None, "bad", &ObjImportOptions::default())
        .expect_err("empty obj should fail");
    assert!(matches!(err, ProcgenError::ObjParse(_)));
}
