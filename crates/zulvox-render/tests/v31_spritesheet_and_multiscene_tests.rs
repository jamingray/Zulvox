use image::{Rgba, RgbaImage};
use zulvox_contract::{
    AssetDecl, AssetKind, Component, EntityDoc, SpriteAnimatorComponent, SpriteComponent,
    parse_scene_json, parse_spritesheet_json,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn render_rgba(renderer: &mut WgpuRenderer, world: &World, w: u32, h: u32) -> RgbaImage {
    let req = RenderFrameRequest {
        width: Some(w),
        height: Some(h),
        alpha: Some(1.0),
        camera: None,
        save_path: None,
        include_base64: Some(false),
        ui_scale: None,
        render_width: None,
        render_height: None,
        split_screen: None,
    };
    let frame = renderer.render_png(world, &req).expect("render_png");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8()
}

fn mean_abs_diff(a: &RgbaImage, b: &RgbaImage) -> f64 {
    let (w, h) = a.dimensions();
    let mut sum = 0.0f64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            sum += (i32::from(pa[c]) - i32::from(pb[c])).abs() as f64;
        }
    }
    sum / ((w * h * 3) as f64)
}

#[test]
fn v31_spritesheet_uv_frames_and_multiscene_cache_reset() {
    let dir = std::env::temp_dir().join("zulvox_v31_render_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets")).unwrap();

    // 2-frame horizontal sprite sheet: left half pure red, right half pure cyan.
    let mut img = RgbaImage::new(32, 16);
    for y in 0..16 {
        for x in 0..16 {
            img.put_pixel(x, y, Rgba([255, 0, 0, 255]));
        }
        for x in 16..32 {
            img.put_pixel(x, y, Rgba([0, 255, 255, 255]));
        }
    }
    img.save(dir.join("assets/two_frame.png")).unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
    };

    let mut s1 = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "Sheet2D", "space": "2d" },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "components": { "camera": { "kind": "ortho-2d", "primary": true, "orthoSize": 4.0 } }
                }
            ]
        }"##,
    )
    .unwrap();
    s1.assets.insert(
        "sheet_tex".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/two_frame.png".to_string(),
        },
    );
    s1.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("sheet_tex".to_string()),
                color: None,
                size: [3.0, 3.0],
                pixels_per_unit: None,
                anchor: [0.5, 0.5],
                sort_layer: 0,
                order: 0,
                flip_x: false,
                flip_y: false,
                opacity: 1.0,
                visible: true,
                normal_map: None,
                lit: false,
                occluder: false,
            outline: None,
            }))
            .with_component(Component::SpriteAnimator(SpriteAnimatorComponent {
                sheet: "two_frame_sheet".to_string(),
                clip: "blink".to_string(),
                speed: 1.0,
                playing: true,
                looped: true,
                auto_locomotion: false,
                flip_x_from_velocity: false,
                idle_clip: None,
                walk_clip: None,
                jump_clip: None,
            })),
    );
    let sheet = parse_spritesheet_json(
        r#"{
            "schemaVersion": 1,
            "id": "two_frame_sheet",
            "name": "Two Frame",
            "texture": "sheet_tex",
            "sheetWidth": 32,
            "sheetHeight": 16,
            "frameWidth": 16,
            "frameHeight": 16,
            "columns": 2,
            "rows": 1,
            "clips": [
                { "name": "blink", "frames": [0, 1], "fps": 10.0, "loop": true }
            ]
        }"#,
    )
    .unwrap();

    let mut s2 = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "Second2D", "space": "2d" },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "components": { "camera": { "kind": "ortho-2d", "primary": true, "orthoSize": 4.0 } }
                },
                {
                    "id": "bg",
                    "name": "Bg",
                    "components": {
                        "sprite": { "color": "#00ff00", "size": [4.0, 4.0], "anchor": [0.5, 0.5] }
                    }
                }
            ]
        }"##,
    )
    .unwrap();
    s2.meta.name = "Second2D".to_string();

    let mut world = World::from_scene(s1, None, 1);
    world.register_spritesheet("two_frame_sheet".to_string(), sheet);
    world.register_scene("scenes/second.scene.json", s2);

    let img_f0 = render_rgba(&mut renderer, &world, 128, 128);
    let center0 = img_f0.get_pixel(64, 64);
    assert!(center0[0] > 180 && center0[2] < 80, "frame 0 should be red, got {center0:?}");

    world.step_n(7);
    let img_f1 = render_rgba(&mut renderer, &world, 128, 128);
    let center1 = img_f1.get_pixel(64, 64);
    assert!(center1[0] < 80 && center1[1] > 180 && center1[2] > 180, "frame 1 should be cyan, got {center1:?}");
    assert!(mean_abs_diff(&img_f0, &img_f1) > 10.0);

    // Multi-scene transition resets caches cleanly and renders green sprite from scene 2.
    assert!(world.queue_scene_transition("scenes/second.scene.json", 0.0));
    world.step_n(1);
    assert_eq!(world.scene_generation, 1);
    let img_s2 = render_rgba(&mut renderer, &world, 128, 128);
    let center2 = img_s2.get_pixel(64, 64);
    assert!(center2[1] > 180 && center2[0] < 80 && center2[2] < 80, "scene 2 should be green, got {center2:?}");

    let _ = std::fs::remove_dir_all(&dir);
}
