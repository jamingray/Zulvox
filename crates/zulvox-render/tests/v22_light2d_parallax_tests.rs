use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zulvox_contract::{
    AssetDecl, AssetKind, ColliderComponent, ColliderShape, Component, EntityDoc, Light2dComponent,
    Light2dKind, Parallax2dComponent, ProjectTemplate, SpriteComponent, TilemapComponent,
    TilemapLayer, generate_template,
};
use zulvox_render::{WgpuRenderer, light2d::LIGHT2D_SHADER_WGSL};
use zulvox_sim::World;

fn mean_luma_in_rect(rgba: &[u8], w: u32, h: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0u64;
    for y in y0..y1.min(h) {
        for x in x0..x1.min(w) {
            let i = ((y * w + x) * 4) as usize;
            let l = 0.2126 * rgba[i] as f64 + 0.7152 * rgba[i + 1] as f64 + 0.0722 * rgba[i + 2] as f64;
            sum += l;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

fn temp_asset_dir(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "zulvox-v22-{prefix}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_png(path: &std::path::Path, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) {
    let mut buf = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            buf.extend_from_slice(&f(x, y));
        }
    }
    image::save_buffer(path, &buf, w, h, image::ColorType::Rgba8).unwrap();
}

#[test]
fn light2d_wgsl_validates_with_naga_wgpu() {
    let instance = zulvox_render::create_wgpu_instance();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })) else {
        return;
    };
    let Ok((device, _queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("zulvox-light2d-validate"),
        ..Default::default()
    })) else {
        return;
    };
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("LIGHT2D_SHADER_WGSL"),
        source: wgpu::ShaderSource::Wgsl(LIGHT2D_SHADER_WGSL.into()),
    });
    if let Some(err) = pollster::block_on(scope.pop()) {
        panic!("LIGHT2D_SHADER_WGSL validation failed: {err}");
    }
}

#[test]
fn light2d_illumination_shadows_normal_maps_parallax_and_resample() {
    let dir = temp_asset_dir("light2d");
    // 16x16 white albedo + 16x16 normal map tilted toward -X (left faces light, right tilts away).
    write_png(&dir.join("white.png"), 16, 16, |_, _| [255, 255, 255, 255]);
    write_png(&dir.join("tilt_left.png"), 16, 16, |_, _| [38, 128, 220, 255]);
    write_png(&dir.join("tilt_right.png"), 16, 16, |_, _| [218, 128, 220, 255]);

    let mut scene = generate_template(ProjectTemplate::TwoDEmpty, "Light2DTest").scene;
    scene.assets.insert(
        "white".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "white.png".to_string(),
        },
    );
    scene.assets.insert(
        "n_left".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "tilt_left.png".to_string(),
        },
    );
    scene.assets.insert(
        "n_right".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "tilt_right.png".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("cam", "Cam")
            .with_position([0.0, 0.0, 10.0])
            .with_component(Component::Camera(zulvox_contract::CameraComponent {
                kind: zulvox_contract::CameraKind::Ortho2d,
                projection: zulvox_contract::CameraProjection::Orthographic,
                ortho_size: Some(8.0),
                primary: true,
                ..Default::default()
            })),
    );
    // Point light on the LEFT (-3, 0) casting shadows.
    scene.entities.push(
        EntityDoc::new("torch", "Torch")
            .with_position([-3.0, 0.0, 0.0])
            .with_component(Component::Light2d(Light2dComponent {
                kind: Light2dKind::Point,
                color: "#ffd9a0".to_string(),
                intensity: 3.0,
                radius: 14.0,
                cone_angle_deg: None,
                direction: None,
                cast_shadows: true,
                shadow_softness: Some(0.02),
                height: Some(0.6),
            })),
    );
    // Lit wall occluder at x = 0 blocking right side of the frame.
    scene.entities.push(
        EntityDoc::new("blocker", "Blocker")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("white".to_string()),
                color: Some("#202020".to_string()),
                size: [0.8, 3.0],
                pixels_per_unit: None,
                anchor: [0.5, 0.5],
                sort_layer: 1,
                order: 0,
                flip_x: false,
                flip_y: false,
                opacity: 1.0,
                visible: true,
                normal_map: None,
                lit: true,
                occluder: true,
            outline: None,
            })),
    );
    // Lit floor-plane panel spanning left (lit) and right (shadowed behind blocker).
    scene.entities.push(
        EntityDoc::new("lit_left", "LitLeft")
            .with_position([-2.0, 0.0, -0.2])
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("white".to_string()),
                color: Some("#cccccc".to_string()),
                size: [2.2, 2.2],
                pixels_per_unit: None,
                anchor: [0.5, 0.5],
                sort_layer: 0,
                order: 0,
                flip_x: false,
                flip_y: false,
                opacity: 1.0,
                visible: true,
                normal_map: None,
                lit: true,
                occluder: false,
            outline: None,
            })),
    );
    scene.entities.push(
        EntityDoc::new("shadow_right", "ShadowRight")
            .with_position([2.0, 0.0, -0.2])
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("white".to_string()),
                color: Some("#cccccc".to_string()),
                size: [2.2, 2.2],
                pixels_per_unit: None,
                anchor: [0.5, 0.5],
                sort_layer: 0,
                order: 0,
                flip_x: false,
                flip_y: false,
                opacity: 1.0,
                visible: true,
                normal_map: None,
                lit: true,
                occluder: false,
            outline: None,
            })),
    );

    // Normal-mapped pair above the blocker: left-tilted normal faces torch (-3, 0), right-tilted turns away.
    scene.entities.push(
        EntityDoc::new("norm_facing", "NormFacing")
            .with_position([-1.5, 2.6, 0.0])
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("white".to_string()),
                color: Some("#ffffff".to_string()),
                size: [1.4, 1.4],
                pixels_per_unit: None,
                anchor: [0.5, 0.5],
                sort_layer: 1,
                order: 1,
                flip_x: false,
                flip_y: false,
                opacity: 1.0,
                visible: true,
                normal_map: Some("n_left".to_string()),
                lit: true,
                occluder: false,
            outline: None,
            })),
    );
    scene.entities.push(
        EntityDoc::new("norm_away", "NormAway")
            .with_position([-1.5, -2.6, 0.0])
            .with_component(Component::Sprite(SpriteComponent {
                asset: Some("white".to_string()),
                color: Some("#ffffff".to_string()),
                size: [1.4, 1.4],
                pixels_per_unit: None,
                anchor: [0.5, 0.5],
                sort_layer: 1,
                order: 1,
                flip_x: false,
                flip_y: false,
                opacity: 1.0,
                visible: true,
                normal_map: Some("n_right".to_string()),
                lit: true,
                occluder: false,
            outline: None,
            })),
    );

    let world = World::from_scene(scene, None, 1);
    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => return,
    };
    let (w, h) = (320u32, 180u32);
    let req_full = zulvox_query::RenderFrameRequest {
        width: Some(w),
        height: Some(h),
        ..Default::default()
    };
    let png = renderer.render_png(&world, &req_full).unwrap().png_bytes;
    let img = image::load_from_memory(&png).unwrap().to_rgba8();
    let raw = img.as_raw();

    // Left sprite is lit directly; right sprite is occluded behind `blocker` -> strictly dimmer!
    let l_lit = mean_luma_in_rect(raw, w, h, 96, 75, 130, 105);
    let l_shadow = mean_luma_in_rect(raw, w, h, 190, 75, 224, 105);
    assert!(
        l_lit > l_shadow * 1.4,
        "expected shadow occluder to darken right sprite (lit={l_lit:.1}, shadow={l_shadow:.1})"
    );

    // Normal-map test: facing torch (-X) must be noticeably brighter than tilted away (+X) at identical X=-1.5!
    let n_facing = mean_luma_in_rect(raw, w, h, 118, 22, 134, 38);
    let n_away = mean_luma_in_rect(raw, w, h, 118, 142, 134, 158);
    assert!(
        n_facing > n_away * 1.35,
        "expected normal map facing light to be brighter (facing={n_facing:.1}, away={n_away:.1})"
    );

    // Verify decoupled renderWidth/renderHeight resampling (160x90 -> 320x180) works cleanly with Light2dPass.
    let mut req = zulvox_query::RenderFrameRequest {
        width: Some(320),
        height: Some(180),
        render_width: Some(160),
        render_height: Some(90),
        ..Default::default()
    };
    let resampled_png = renderer
        .render_png(&world, &req)
        .expect("resampled light2d render")
        .png_bytes;
    let resampled = image::load_from_memory(&resampled_png).unwrap().to_rgba8();
    assert_eq!(resampled.dimensions(), (320, 180));
    req.render_width = None;
    req.render_height = None;

    // Also test tilemap occluder merging helper.
    let mut legend = BTreeMap::new();
    legend.insert("#".to_string(), 0);
    let tm = TilemapComponent {
        tileset: "tiles".to_string(),
        cell_size: [1.0, 1.0],
        legend,
        layers: vec![TilemapLayer {
            name: "walls".to_string(),
            sort_layer: 0,
            rows: vec!["###  ##".to_string()],
            solid: true,
        }],
        normal_tileset: None,
        lit: true,
        occluders: true,
    };
    let occs = zulvox_render::light2d::extract_tilemap_occluders(
        &tm,
        glam::Vec3::ZERO,
        glam::Vec3::ONE,
    );
    assert_eq!(occs.len(), 2, "contiguous solid tiles should merge into 2 AABBs");

    // Verify Parallax2d renders cleanly with repeating tiles and moves slower than camera.
    let mut p_scene = generate_template(ProjectTemplate::TwoDEmpty, "Parallax").scene;
    p_scene.entities.push(
        EntityDoc::new("cam", "Cam")
            .with_position([0.0, 0.0, 10.0])
            .with_component(Component::Camera(zulvox_contract::CameraComponent {
                kind: zulvox_contract::CameraKind::Ortho2d,
                projection: zulvox_contract::CameraProjection::Orthographic,
                ortho_size: Some(6.0),
                primary: true,
                ..Default::default()
            })),
    );
    p_scene.entities.push(
        EntityDoc::new("px_bg", "Bg")
            .with_position([0.0, 0.0, -1.0])
            .with_component(Component::Parallax2d(Parallax2dComponent {
                scroll_scale: [0.0, 0.0], // pinned to camera -> identical image even when camera shifts
                repeat_size: Some([6.0, 0.0]),
                autoscroll: None,
                offset: None,
            }))
            .with_component(Component::Sprite(SpriteComponent {
                asset: None,
                color: Some("#22cc88".to_string()),
                size: [4.0, 4.0],
                pixels_per_unit: None,
                anchor: [0.5, 0.5],
                sort_layer: -2,
                order: 0,
                flip_x: false,
                flip_y: false,
                opacity: 1.0,
                visible: true,
                normal_map: None,
                lit: false,
                occluder: false,
            outline: None,
            })),
    );
    // Keep a dummy collider entity so scene isn't degenerate.
    p_scene.entities.push(
        EntityDoc::new("floor", "Floor").with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Rect2d,
            size: Some([4.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0; 3],
            is_trigger: false,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        })),
    );
    let mut pw1 = World::from_scene(p_scene.clone(), None, 1);
    let p_req = zulvox_query::RenderFrameRequest {
        width: Some(160),
        height: Some(90),
        ..Default::default()
    };
    let img_a = image::load_from_memory(&renderer.render_png(&pw1, &p_req).unwrap().png_bytes)
        .unwrap()
        .to_rgba8();
    pw1.set_entity_position("cam", [12.0, 0.0, 10.0]).unwrap();
    let img_b = image::load_from_memory(&renderer.render_png(&pw1, &p_req).unwrap().png_bytes)
        .unwrap()
        .to_rgba8();
    let la = mean_luma_in_rect(img_a.as_raw(), 160, 90, 40, 20, 120, 70);
    let lb = mean_luma_in_rect(img_b.as_raw(), 160, 90, 40, 20, 120, 70);
    assert!(
        la > 40.0 && (la - lb).abs() < 2.0,
        "scrollScale=[0,0] repeat parallax should stay pinned to camera (la={la:.1}, lb={lb:.1})"
    );

    let _ = fs::remove_dir_all(&dir);
}
