use std::fs;
use std::path::PathBuf;

use zulvox_contract::{UiDocument, UiNode, UiNodeKind, UiStyle, parse_scene_json};
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn v25_ui_nine_slice_and_unicode_glyph_paging_render_cleanly() {
    let dir = temp_dir("v25-ui-polish");
    let tex_dir = dir.join("assets/ui");
    fs::create_dir_all(&tex_dir).unwrap();

    // Generate a 32x32 bordered PNG for 9-slice Image rendering.
    let mut img = image::RgbaImage::new(32, 32);
    for y in 0..32 {
        for x in 0..32 {
            let border = x < 6 || x >= 26 || y < 6 || y >= 26;
            let px = if border {
                image::Rgba([240, 190, 64, 255])
            } else {
                image::Rgba([24, 48, 84, 220])
            };
            img.put_pixel(x, y, px);
        }
    }
    img.save(tex_dir.join("frame9.png")).unwrap();

    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "UiPolishTest", "space": "2d" },
            "assets": {},
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 5.0] },
                    "components": { "camera": { "kind": "ortho-2d", "primary": true, "orthoSize": 6.0 } }
                }
            ]
        }"#,
    )
    .unwrap();
    scene.ui = Some(UiDocument {
        id: "hud".to_string(),
        name: "HUD".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(640.0),
                height: Some(360.0),
                ..UiStyle::default()
            },
            children: vec![
                UiNode {
                    id: "slice_panel".to_string(),
                    kind: UiNodeKind::Panel,
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(20.0),
                        width: Some(380.0),
                        height: Some(72.0),
                        background: Some("#0f172ad9".to_string()),
                        border_color: Some("#f59e0b".to_string()),
                        border_width: Some(2.0),
                        border_radius: Some(8.0),
                        slice: Some([12.0, 12.0, 12.0, 12.0]),
                        ..UiStyle::default()
                    },
                    children: vec![UiNode {
                        id: "unicode_lbl".to_string(),
                        kind: UiNodeKind::Text,
                        text: Some("¡Aether × Español — 100% ★ →".to_string()),
                        style: UiStyle {
                            position: Some("absolute".to_string()),
                            left: Some(12.0),
                            top: Some(16.0),
                            width: Some(356.0),
                            height: Some(36.0),
                            font_size: Some(20.0),
                            color: Some("#f8fafc".to_string()),
                            ..UiStyle::default()
                        },
                        ..UiNode::default()
                    }],
                    ..UiNode::default()
                },
                UiNode {
                    id: "slice_img".to_string(),
                    kind: UiNodeKind::Image,
                    image_asset: Some("assets/ui/frame9.png".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(120.0),
                        width: Some(260.0),
                        height: Some(64.0),
                        slice: Some([6.0, 6.0, 6.0, 6.0]),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
            ],
            ..UiNode::default()
        },
        schema_version: 1,
    });

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };
    let world = World::from_scene(scene, None, 1);
    let frame = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(640),
                height: Some(360),
                alpha: Some(1.0),
                camera: None,
                save_path: None,
                include_base64: Some(false),
                ui_scale: Some(1.0),
                render_width: None,
                render_height: None,
                split_screen: None,
            },
        )
        .expect("render 9-slice and Unicode UI frame");

    let decoded = image::load_from_memory(&frame.png_bytes).unwrap().to_rgba8();
    // Border pixel of 9-slice Image should be warm gold (high R/G vs B).
    let border_px = decoded.get_pixel(22, 122);
    assert!(
        border_px[0] > 180 && border_px[1] > 120 && border_px[0] > border_px[2] + 60,
        "expected golden 9-slice border pixel, got {border_px:?}"
    );
    // Count bright text pixels inside the Unicode label region.
    let mut bright = 0u32;
    for y in 28..72 {
        for x in 28..380 {
            let p = decoded.get_pixel(x, y);
            if p[0] > 180 && p[1] > 180 && p[2] > 180 {
                bright += 1;
            }
        }
    }
    assert!(
        bright > 120,
        "expected visible Unicode glyphs in label region, found {bright} bright pixels"
    );

    let _ = fs::remove_dir_all(&dir);
}
