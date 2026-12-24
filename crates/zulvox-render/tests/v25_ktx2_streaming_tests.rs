use std::fs;
use std::path::PathBuf;

use zulvox_contract::{
    Component, EntityDoc, LightComponent, LightKind, MeshComponent, parse_scene_json,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::{
    AssetStreamQueue, DecodedTexturePayload, Ktx2Format, WgpuRenderer, decode_ktx2_level0_to_rgba,
    encode_ktx2_bc7_mipmapped, encode_ktx2_rgba_mipmapped, is_ktx2_bytes, parse_ktx2,
};
use zulvox_sim::World;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gradient_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let checker = ((x / 4 + y / 4) % 2) as u8;
            out[idx] = ((x * 255) / (w - 1).max(1)) as u8;
            out[idx + 1] = ((y * 255) / (h - 1).max(1)) as u8;
            out[idx + 2] = if checker == 0 { 220 } else { 40 };
            out[idx + 3] = 255;
        }
    }
    out
}

#[test]
fn ktx2_rgba8_and_bc7_mode6_roundtrip_and_quality() {
    let w = 32u32;
    let h = 32u32;
    let src = gradient_rgba(w, h);

    let rgba_ktx2 = encode_ktx2_rgba_mipmapped(w, h, &src, true);
    assert!(is_ktx2_bytes(&rgba_ktx2));
    let parsed_rgba = parse_ktx2(&rgba_ktx2).expect("parse RGBA8 KTX2");
    assert_eq!(parsed_rgba.format, Ktx2Format::Rgba8Srgb);
    assert_eq!(parsed_rgba.levels.len(), 6); // 32, 16, 8, 4, 2, 1
    let (rw, rh, dec_rgba) = decode_ktx2_level0_to_rgba(&parsed_rgba).unwrap();
    assert_eq!((rw, rh), (w, h));
    assert_eq!(dec_rgba, src);

    let bc7_ktx2 = encode_ktx2_bc7_mipmapped(w, h, &src, true);
    assert!(is_ktx2_bytes(&bc7_ktx2));
    let parsed_bc7 = parse_ktx2(&bc7_ktx2).expect("parse BC7 KTX2");
    assert_eq!(parsed_bc7.format, Ktx2Format::Bc7Srgb);
    // Stops at 4x4 so every level is strictly 4x4 block-aligned.
    assert_eq!(parsed_bc7.levels.len(), 4); // 32, 16, 8, 4
    for lvl in &parsed_bc7.levels {
        assert_eq!(lvl.width % 4, 0);
        assert_eq!(lvl.height % 4, 0);
        assert_eq!(
            lvl.data.len(),
            ((lvl.width / 4) * (lvl.height / 4) * 16) as usize
        );
    }

    let (_, _, dec_bc7) = decode_ktx2_level0_to_rgba(&parsed_bc7).unwrap();
    let mae: f64 = src
        .iter()
        .zip(dec_bc7.iter())
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs() as f64)
        .sum::<f64>()
        / (src.len() as f64);
    assert!(mae < 24.0, "BC7 Mode-6 mean abs error too high: {mae:.2}");
}

#[test]
fn ktx2_bc7_uploads_and_renders_offscreen_and_streaming_queue_completes() {
    let dir = temp_dir("v25-ktx2-stream");
    let tex_dir = dir.join("assets/textures");
    fs::create_dir_all(&tex_dir).unwrap();
    let rgba = gradient_rgba(64, 64);
    let bc7_bytes = encode_ktx2_bc7_mipmapped(64, 64, &rgba, true);
    let ktx_path = tex_dir.join("test_panel.ktx2");
    fs::write(&ktx_path, &bc7_bytes).unwrap();

    // Test AssetStreamQueue background decode directly.
    let mut queue = AssetStreamQueue::new(2);
    assert!(queue.request_texture("k:test", ktx_path.clone(), true));
    assert!(!queue.request_texture("k:test", ktx_path.clone(), true));
    let done = queue.drain_blocking();
    assert_eq!(done.len(), 1);
    assert!(matches!(
        done[0].payload,
        Ok(DecodedTexturePayload::Ktx2(_))
    ));
    let st = queue.stats();
    assert_eq!(st.pending, 0);
    assert_eq!(st.completed, 1);
    assert_eq!(st.failed, 0);

    // Test offscreen WgpuRenderer KTX2 BC7 upload + render (zero wgpu validation errors).
    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };
    let parsed = parse_ktx2(&bc7_bytes).unwrap();
    renderer
        .upload_texture_ktx2("tex:srgb:assets/textures/test_panel.ktx2", &parsed)
        .expect("upload BC7 KTX2");

    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "Ktx2Test", "space": "3d" },
            "assets": {
                "panel_tex": { "kind": "texture", "path": "assets/textures/test_panel.ktx2" }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 1.5, 4.0] },
                    "components": { "camera": { "kind": "fixed", "primary": true, "target": "box" } }
                }
            ]
        }"#,
    )
    .unwrap();
    scene.entities.push(
        EntityDoc::new("sun", "Sun").with_component(Component::Light(LightComponent {
            kind: LightKind::Directional,
            color: "#ffffff".to_string(),
            intensity: 2.5,
            range: None,
            angle_deg: None,
            cast_shadow: false,
        })),
    );
    let mesh_comp: MeshComponent = serde_json::from_value(serde_json::json!({
        "asset": "builtin:box",
        "albedoMap": "panel_tex",
        "castShadow": false,
        "receiveShadow": false
    }))
    .unwrap();
    scene
        .entities
        .push(EntityDoc::new("box", "Box").with_component(Component::Mesh(mesh_comp)));

    let world = World::from_scene(scene, None, 1);
    let frame = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(160),
                height: Some(120),
                alpha: Some(1.0),
                camera: None,
                save_path: None,
                include_base64: Some(false),
                ui_scale: None,
                render_width: None,
                render_height: None,
                split_screen: None,
            },
        )
        .expect("render frame with BC7 KTX2 albedo");
    assert!(!frame.png_bytes.is_empty());

    let _ = fs::remove_dir_all(&dir);
}
