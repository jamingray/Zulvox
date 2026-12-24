use std::fs;
use std::path::PathBuf;

use zulvox_contract::{
    AssetDecl, AssetKind, UiDocument, UiImageRendering, UiNode, UiNodeKind, UiProgressOrientation,
    UiStyle, parse_scene_json,
};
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

    let decoded = image::load_from_memory(&frame.png_bytes)
        .unwrap()
        .to_rgba8();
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

#[test]
fn v25_ui_preorder_nine_slice_button_text_bitmap_font_and_segmented_bar() {
    let dir = temp_dir("v25-ui-gap1");
    let tex_dir = dir.join("assets/ui");
    let font_dir = dir.join("assets/fonts");
    fs::create_dir_all(&tex_dir).unwrap();
    fs::create_dir_all(&font_dir).unwrap();

    // Dark 24x24 9-slice button background texture (center is dark navy).
    let mut btn_img = image::RgbaImage::new(24, 24);
    for y in 0..24 {
        for x in 0..24 {
            let border = x < 4 || x >= 20 || y < 4 || y >= 20;
            btn_img.put_pixel(
                x,
                y,
                if border {
                    image::Rgba([60, 80, 120, 255])
                } else {
                    image::Rgba([16, 24, 40, 255])
                },
            );
        }
    }
    btn_img.save(tex_dir.join("btn9.png")).unwrap();

    // Solid white 16x16 bitmap font atlas where every glyph cell is solid white so rendering
    // bitmap text visibly lights up the text box.
    let font_img = image::RgbaImage::from_pixel(16, 16, image::Rgba([255, 255, 255, 255]));
    font_img.save(font_dir.join("block.png")).unwrap();
    fs::write(
        font_dir.join("block.font.json"),
        r#"{
            "schemaVersion": 1,
            "texture": "block.png",
            "lineHeight": 16,
            "baseSize": 16,
            "antiAlias": false,
            "glyphs": {
                "A": { "x": 0, "y": 0, "width": 14, "height": 14, "xOffset": 0, "yOffset": 1, "xAdvance": 16 }
            }
        }"#,
    )
    .unwrap();

    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "UiGap1Test", "space": "2d" },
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
    scene.assets.insert(
        "btn9".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/ui/btn9.png".to_string(),
        },
    );
    scene.assets.insert(
        "block_font".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/block.font.json".to_string(),
        },
    );

    scene.ui = Some(UiDocument {
        schema_version: 1,
        id: "hud_gap1".to_string(),
        name: "HudGap1".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(320.0),
                height: Some(240.0),
                ..UiStyle::default()
            },
            children: vec![
                // 9-slice imageAsset Button with bright white text: pre-order interleaving
                // must draw text ON TOP of the 9-slice background, never behind it.
                UiNode {
                    id: "play_btn".to_string(),
                    kind: UiNodeKind::Button,
                    image_asset: Some("btn9".to_string()),
                    text: Some("PLAY".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(20.0),
                        width: Some(160.0),
                        height: Some(48.0),
                        font_size: Some(22.0),
                        color: Some("#ffffff".to_string()),
                        slice: Some([4.0, 4.0, 4.0, 4.0]),
                        image_rendering: Some(UiImageRendering::Pixelated),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                // Bitmap font Toggle & Text node
                UiNode {
                    id: "bm_text".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("AA".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(80.0),
                        width: Some(80.0),
                        height: Some(24.0),
                        font_asset: Some("block_font".to_string()),
                        font_anti_alias: Some(false),
                        font_size: Some(16.0),
                        color: Some("#ff44aa".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                // Segmented ProgressBar: 4 segments at 50% -> left 2 filled green, right 2 dark.
                UiNode {
                    id: "seg_bar".to_string(),
                    kind: UiNodeKind::ProgressBar,
                    value: Some(0.5),
                    max: Some(1.0),
                    segments: Some(4),
                    segment_gap_px: Some(4.0),
                    orientation: Some(UiProgressOrientation::Horizontal),
                    segment_color: Some("#22c55e".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(120.0),
                        width: Some(172.0), // 4 * 40 + 3 * 4 = 172
                        height: Some(24.0),
                        background: Some("#111827".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
            ],
            ..UiNode::default()
        },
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
                width: Some(320),
                height: Some(240),
                ui_scale: Some(1.0),
                ..Default::default()
            },
        )
        .expect("render gap1 UI");
    let decoded = image::load_from_memory(&frame.png_bytes)
        .unwrap()
        .to_rgba8();

    // Verify white button text rendered OVER the dark 9-slice image background.
    let mut btn_bright = 0u32;
    for y in 26..62 {
        for x in 50..150 {
            let p = decoded.get_pixel(x, y);
            if p[0] > 200 && p[1] > 200 && p[2] > 200 {
                btn_bright += 1;
            }
        }
    }
    assert!(
        btn_bright > 40,
        "9-slice button text must render on top of imageAsset background (bright={btn_bright})"
    );

    // Verify bitmap font "AA" tinted #ff44aa appears in (20..56, 80..98).
    let bm_px = decoded.get_pixel(26, 88);
    assert!(
        bm_px[0] > 200 && bm_px[2] > 120 && bm_px[0] > bm_px[1] + 80,
        "bitmap font glyph should render with tinted color #ff44aa, got {bm_px:?}"
    );

    // Verify segmented progress bar: segment 1 (x ~ 84, y ~ 132) filled green, segment 3 (x ~ 170, y ~ 132) dark track.
    let seg1_px = decoded.get_pixel(84, 132);
    let seg3_px = decoded.get_pixel(170, 132);
    assert!(
        seg1_px[1] > 150 && seg1_px[1] > seg1_px[0] + 50,
        "filled segment 1 should be green, got {seg1_px:?}"
    );
    assert!(
        seg3_px[1] < 50 && seg3_px[0] < 50,
        "unfilled segment 3 should show dark track, got {seg3_px:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gap11_panel_slice_insets_content_insets_own_text_in_ui_pass() {
    let dir = temp_dir("gap11-panel-inset-text");
    let tex_dir = dir.join("assets/ui");
    let font_dir = dir.join("assets/fonts");
    fs::create_dir_all(&tex_dir).unwrap();
    fs::create_dir_all(&font_dir).unwrap();

    // 24x24 9-slice panel: 8px solid bright red border, dark navy interior.
    let mut panel_img = image::RgbaImage::new(24, 24);
    for y in 0..24 {
        for x in 0..24 {
            let border = x < 8 || x >= 16 || y < 8 || y >= 16;
            panel_img.put_pixel(
                x,
                y,
                if border {
                    image::Rgba([220, 20, 20, 255])
                } else {
                    image::Rgba([10, 15, 30, 255])
                },
            );
        }
    }
    panel_img.save(tex_dir.join("panel9.png")).unwrap();

    // Solid white 16x16 glyph atlas so text pixels are unmistakably bright white.
    let font_img = image::RgbaImage::from_pixel(16, 16, image::Rgba([255, 255, 255, 255]));
    font_img.save(font_dir.join("block.png")).unwrap();
    fs::write(
        font_dir.join("block.font.json"),
        r#"{
            "schemaVersion": 1,
            "texture": "block.png",
            "lineHeight": 16,
            "baseSize": 16,
            "antiAlias": false,
            "glyphs": {
                "W": { "x": 0, "y": 0, "width": 14, "height": 14, "xOffset": 0, "yOffset": 0, "xAdvance": 16 }
            }
        }"#,
    )
    .unwrap();

    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "Gap11PanelInset", "space": "2d" },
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
    scene.assets.insert(
        "panel9".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/ui/panel9.png".to_string(),
        },
    );
    scene.assets.insert(
        "block_font".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/block.font.json".to_string(),
        },
    );
    scene.ui = Some(UiDocument {
        schema_version: 1,
        id: "gap11_inset".to_string(),
        name: "Gap11Inset".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(320.0),
                height: Some(240.0),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "inset_panel".to_string(),
                kind: UiNodeKind::Panel,
                image_asset: Some("panel9".to_string()),
                text: Some("WWW".to_string()),
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(10.0),
                    top: Some(10.0),
                    width: Some(140.0),
                    height: Some(48.0),
                    slice: Some([8.0, 8.0, 8.0, 8.0]),
                    slice_insets_content: Some(true),
                    font_asset: Some("block_font".to_string()),
                    font_anti_alias: Some(false),
                    font_size: Some(16.0),
                    color: Some("#ffffff".to_string()),
                    ..UiStyle::default()
                },
                ..UiNode::default()
            }],
            ..UiNode::default()
        },
    });

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };
    let world = World::from_scene(scene, None, 1);
    let png = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(320),
                height: Some(240),
                ui_scale: Some(1.0),
                ..Default::default()
            },
        )
        .unwrap()
        .png_bytes;
    let decoded = image::load_from_memory(&png).unwrap().to_rgba8();
    // (12, 12) is inside the top-left 8x8 border [10..18, 10..18] and must remain red, not white text.
    let border_px = decoded.get_pixel(12, 12);
    assert!(
        border_px[0] > 180 && border_px[1] < 80 && border_px[2] < 80,
        "sliceInsetsContent: true panel text overlapped 9-slice border at (12,12): got {border_px:?}"
    );
    // (22, 22) is inside the inset content box [18..142, 18..50] and must show the white glyph.
    let interior_px = decoded.get_pixel(22, 22);
    assert!(
        interior_px[0] > 200 && interior_px[1] > 200 && interior_px[2] > 200,
        "expected white glyph inside inset content box at (22,22), got {interior_px:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}
