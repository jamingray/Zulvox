use std::path::PathBuf;

use zulvox_contract::parse_scene_json;
use zulvox_query::{CameraOverride, RenderFrameRequest};
use zulvox_render::WgpuRenderer;
use zulvox_render::geometry::load_gltf_mesh;
use zulvox_sim::World;

fn build_emissive_cube_glb(emissive_factor: [f32; 3], emissive_strength: Option<f32>) -> Vec<u8> {
    // Unit cube centered at origin (24 verts, 36 indices).
    let positions: &[[f32; 3]] = &[
        // +Z
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
        // -Z
        [0.5, -0.5, -0.5],
        [-0.5, -0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5],
        // +X
        [0.5, -0.5, 0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [0.5, 0.5, 0.5],
        // -X
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, 0.5],
        [-0.5, 0.5, -0.5],
        // +Y
        [-0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        // -Y
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [-0.5, -0.5, 0.5],
    ];
    let normals: &[[f32; 3]] = &[
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let mut indices = Vec::with_capacity(36);
    for face in 0..6u32 {
        let b = face * 4;
        indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    let mut bin = Vec::new();
    let pos_off = bin.len();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    let norm_off = bin.len();
    for n in normals {
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_len = bin.len() - norm_off;

    let idx_off = bin.len();
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let mut mat = serde_json::json!({
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.1, 0.1, 0.12, 1.0],
            "metallicFactor": 0.1,
            "roughnessFactor": 0.5
        },
        "emissiveFactor": emissive_factor
    });
    let mut doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3",
                "min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]
            },
            { "bufferView": 1, "componentType": 5126, "count": 24, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5125, "count": 36, "type": "SCALAR" }
        ]
    });
    if let Some(strength) = emissive_strength {
        mat["extensions"] = serde_json::json!({
            "KHR_materials_emissive_strength": { "emissiveStrength": strength }
        });
        doc["extensionsUsed"] = serde_json::json!(["KHR_materials_emissive_strength"]);
    }
    doc["materials"] = serde_json::json!([mat]);

    let mut json_bytes = serde_json::to_vec(&doc).expect("serialize glb json");
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // glTF
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN\0
    glb.extend_from_slice(&bin);
    glb
}

fn avg_luma(img: &image::RgbaImage) -> f64 {
    let sum: f64 = img
        .pixels()
        .map(|p| 0.2126 * p.0[0] as f64 + 0.7152 * p.0[1] as f64 + 0.0722 * p.0[2] as f64)
        .sum();
    sum / (img.width() * img.height()).max(1) as f64
}

fn build_emissive_world(asset_key: &str, asset_file: &str) -> World {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "KhrEmissiveTest",
            "space": "3d",
            "environment": {
                "skyColor": "#02040a",
                "ambientColor": "#02040a",
                "ambientIntensity": 0.05,
                "shadows": { "enabled": false },
                "postFx": {
                    "enabled": true,
                    "exposure": 1.0,
                    "bloom": {
                        "enabled": true,
                        "threshold": 0.9,
                        "intensity": 0.65,
                        "radius": 1.5
                    }
                }
            }
        },
        "assets": {
            asset_key: { "kind": "mesh", "path": format!("assets/{asset_file}") }
        },
        "entities": [
            {
                "id": "cam",
                "name": "Camera",
                "transform": { "position": [0.0, 0.4, 3.2] },
                "components": {
                    "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "near": 0.1, "far": 100.0, "primary": true }
                }
            },
            {
                "id": "glow_cube",
                "name": "GlowCube",
                "transform": { "position": [0.0, 0.0, 0.0] },
                "components": {
                    "mesh": { "asset": asset_key }
                }
            }
        ]
    });
    let doc = parse_scene_json(&scene_json.to_string()).expect("parse scene");
    World::from_scene(doc, None, 1)
}

#[test]
fn khr_materials_emissive_strength_loads_and_drives_hdr_bloom() {
    let tmp_dir: PathBuf =
        std::env::temp_dir().join(format!("zulvox-v18-emissive-{}", uuid::Uuid::new_v4()));
    let assets_dir = tmp_dir.join("assets");
    std::fs::create_dir_all(&assets_dir).expect("create temp assets");

    let glb_plain_path = assets_dir.join("plain.glb");
    let glb_ext_path = assets_dir.join("boosted.glb");
    std::fs::write(
        &glb_plain_path,
        build_emissive_cube_glb([0.2, 0.8, 1.0], None),
    )
    .expect("write plain glb");
    std::fs::write(
        &glb_ext_path,
        build_emissive_cube_glb([0.2, 0.8, 1.0], Some(6.5)),
    )
    .expect("write boosted glb");

    let plain = load_gltf_mesh(&glb_plain_path).expect("load plain glb");
    assert_eq!(plain.emissive_factor, [0.2, 0.8, 1.0]);
    assert_eq!(plain.emissive_strength, 1.0);

    let boosted = load_gltf_mesh(&glb_ext_path).expect("load boosted glb");
    assert_eq!(boosted.emissive_factor, [0.2, 0.8, 1.0]);
    assert!((boosted.emissive_strength - 6.5).abs() < 1e-5);

    let mut renderer =
        WgpuRenderer::new_offscreen(Some(tmp_dir.clone())).expect("init offscreen renderer");
    let req = RenderFrameRequest {
        width: Some(256),
        height: Some(256),
        camera: Some(CameraOverride {
            eye: [0.0, 0.4, 3.2],
            target: [0.0, 0.0, 0.0],
            fov_deg: Some(50.0),
            ortho_size: None,
        }),
        alpha: Some(0.0),
        save_path: None,
        include_base64: None,
        split_screen: None,
    };

    let w_plain = build_emissive_world("cube_plain", "plain.glb");
    let frame_plain = renderer
        .render_png(&w_plain, &req)
        .expect("render plain glb");
    let img_plain = image::load_from_memory(&frame_plain.png_bytes)
        .expect("decode plain png")
        .to_rgba8();

    let w_boosted = build_emissive_world("cube_boosted", "boosted.glb");
    let frame_boosted = renderer
        .render_png(&w_boosted, &req)
        .expect("render boosted glb");
    let img_boosted = image::load_from_memory(&frame_boosted.png_bytes)
        .expect("decode boosted png")
        .to_rgba8();

    let luma_plain = avg_luma(&img_plain);
    let luma_boosted = avg_luma(&img_boosted);
    eprintln!("KHR_EMISSIVE_LUMA plain={luma_plain:.2} boosted={luma_boosted:.2}");
    assert!(
        luma_boosted > luma_plain * 1.35,
        "expected KHR_materials_emissive_strength=6.5 to bloom brighter than 1.0 (plain={luma_plain:.2}, boosted={luma_boosted:.2})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
