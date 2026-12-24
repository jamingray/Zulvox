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
                ..Default::default()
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
    assert!(
        center0[0] > 180 && center0[2] < 80,
        "frame 0 should be red, got {center0:?}"
    );

    world.step_n(7);
    let img_f1 = render_rgba(&mut renderer, &world, 128, 128);
    let center1 = img_f1.get_pixel(64, 64);
    assert!(
        center1[0] < 80 && center1[1] > 180 && center1[2] > 180,
        "frame 1 should be cyan, got {center1:?}"
    );
    assert!(mean_abs_diff(&img_f0, &img_f1) > 10.0);

    // Multi-scene transition resets caches cleanly and renders green sprite from scene 2.
    assert!(world.queue_scene_transition("scenes/second.scene.json", 0.0));
    world.step_n(1);
    assert_eq!(world.scene_generation, 1);
    let img_s2 = render_rgba(&mut renderer, &world, 128, 128);
    let center2 = img_s2.get_pixel(64, 64);
    assert!(
        center2[1] > 180 && center2[0] < 80 && center2[2] < 80,
        "scene 2 should be green, got {center2:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v31_custom_2d_sprite_shader_and_sprite_overrides_and_visibility() {
    let dir = std::env::temp_dir().join("zulvox_v31_sprite_shader_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/shaders")).unwrap();

    // Custom 2D sprite shader ignoring white base color and outputting p0 RGB.
    std::fs::write(
        dir.join("assets/shaders/tint_2d.shader.wgsl"),
        r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
            return vec4<f32>(in.p0.rgb, in.base_color.a * in.albedo_tex.a);
        }"#,
    )
    .unwrap();

    let mut img = RgbaImage::new(8, 8);
    for px in img.pixels_mut() {
        *px = Rgba([128, 128, 128, 255]);
    }
    img.save(dir.join("assets/gray.png")).unwrap();

    let mut lut = RgbaImage::new(4, 1);
    lut.put_pixel(0, 0, Rgba([0, 0, 0, 255]));
    lut.put_pixel(1, 0, Rgba([20, 230, 80, 255]));
    lut.put_pixel(2, 0, Rgba([20, 230, 80, 255]));
    lut.put_pixel(3, 0, Rgba([255, 255, 255, 255]));
    lut.save(dir.join("assets/pal.png")).unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
    };

    let mut scene = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "SpriteShaderTest", "space": "2d" },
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
    scene.assets.insert(
        "tint_2d".to_string(),
        AssetDecl {
            kind: AssetKind::Shader,
            path: "assets/shaders/tint_2d.shader.wgsl".to_string(),
        },
    );
    scene.assets.insert(
        "gray".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/gray.png".to_string(),
        },
    );
    scene.assets.insert(
        "pal".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/pal.png".to_string(),
        },
    );

    let mut params = std::collections::BTreeMap::new();
    params.insert("p0".to_string(), [0.95, 0.10, 0.85, 1.0]);
    scene.entities.push(
        EntityDoc::new("shader_spr", "ShaderSpr")
            .with_position([-1.2, 0.0, 0.0])
            .with_component(Component::Sprite(SpriteComponent {
                size: [1.5, 1.5],
                shader: Some("tint_2d".to_string()),
                shader_params: params,
                ..Default::default()
            })),
    );
    // Sprite starts hidden via sprite.visible=false (GAP-10).
    scene.entities.push(
        EntityDoc::new("toggle_spr", "ToggleSpr")
            .with_position([1.2, 0.0, 0.0])
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("gray".to_string()),
                size: [1.5, 1.5],
                visible: false,
                ..Default::default()
            })),
    );

    let mut world = World::from_scene(scene, None, 1);
    let base_digest = world.digest();

    let img_hidden = render_rgba(&mut renderer, &world, 160, 120);
    // Left sprite uses custom 2D WGSL shader -> magenta (high R and B, low G).
    let left_px = img_hidden.get_pixel(44, 60);
    assert!(
        left_px[0] > 180 && left_px[2] > 160 && left_px[1] < 100,
        "custom 2D sprite shader should render magenta, got {left_px:?}"
    );
    // Right sprite has sprite.visible=false -> matches empty sky background pixel exactly.
    let bg_px = *img_hidden.get_pixel(80, 10);
    let right_hidden_px = *img_hidden.get_pixel(116, 60);
    assert_eq!(
        right_hidden_px, bg_px,
        "hidden sprite should not render (got {right_hidden_px:?}, sky {bg_px:?})"
    );

    // Runtime overrides (GAP-4 / GAP-10): show sprite + apply palette LUT without altering StateDigest.
    assert!(world.set_sprite_visible("toggle_spr", true));
    assert!(world.set_sprite_palette("toggle_spr", Some("pal".to_string())));
    assert_eq!(world.digest(), base_digest);

    let img_shown = render_rgba(&mut renderer, &world, 160, 120);
    let right_shown_px = img_shown.get_pixel(116, 60);
    assert!(
        right_shown_px[1] > 160 && right_shown_px[1] > right_shown_px[0] + 60,
        "setSpriteVisible(true) + setSpritePalette should render bright green, got {right_shown_px:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
