use std::fs;
use std::path::PathBuf;

use image::{ImageBuffer, Rgba};
use zulvox_contract::{SceneDocument, parse_scene_json};
use zulvox_query::{CameraOverride, InspectRequest, RenderFrameRequest};
use zulvox_render::{WgpuRenderer, project_point, resolve_camera};
use zulvox_sim::World;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-v12-{tag}-{}", uuid::Uuid::new_v4()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("textures")).expect("create textures dir");
    dir
}

fn write_solid_png(path: &std::path::Path, rgba: [u8; 4]) {
    let img = ImageBuffer::from_fn(16, 16, |_, _| Rgba(rgba));
    img.save(path).expect("save png");
}

fn pixel_luma(px: [u8; 4]) -> f32 {
    0.2126 * (px[0] as f32) + 0.7152 * (px[1] as f32) + 0.0722 * (px[2] as f32)
}

fn sample_avg_rgb(img: &image::RgbaImage, cx: u32, cy: u32, radius: u32) -> [f32; 3] {
    let w = img.width();
    let h = img.height();
    let x0 = cx.saturating_sub(radius);
    let y0 = cy.saturating_sub(radius);
    let x1 = (cx + radius).min(w - 1);
    let y1 = (cy + radius).min(h - 1);
    let mut r = 0.0_f32;
    let mut g = 0.0_f32;
    let mut b = 0.0_f32;
    let mut count = 0u32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = img.get_pixel(x, y).0;
            r += p[0] as f32;
            g += p[1] as f32;
            b += p[2] as f32;
            count += 1;
        }
    }
    let inv = 1.0 / count.max(1) as f32;
    [r * inv, g * inv, b * inv]
}

fn sample_avg_luma(img: &image::RgbaImage, cx: u32, cy: u32, radius: u32) -> f32 {
    let rgb = sample_avg_rgb(img, cx, cy, radius);
    pixel_luma([rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, 255])
}

fn render_checked(
    renderer: &mut WgpuRenderer,
    world: &World,
    w: u32,
    h: u32,
    cam: CameraOverride,
) -> image::RgbaImage {
    let scope = renderer
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let frame = renderer
        .render_png(
            world,
            &RenderFrameRequest {
                width: Some(w),
                height: Some(h),
                camera: Some(cam),
                ..Default::default()
            },
        )
        .expect("render png");
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8()
}

fn assert_pick_entity(
    renderer: &mut WgpuRenderer,
    world: &World,
    w: u32,
    h: u32,
    cam: &CameraOverride,
    pick: [u32; 2],
    expected: &str,
) {
    let report = renderer
        .inspect(
            world,
            &InspectRequest {
                width: Some(w),
                height: Some(h),
                camera: Some(cam.clone()),
                pick: Some(pick),
                ..Default::default()
            },
        )
        .expect("inspect pick");
    assert_eq!(
        report
            .pixel_pick
            .as_ref()
            .and_then(|p| p.entity_id.as_deref()),
        Some(expected),
        "expected pick at {pick:?} to hit '{expected}', got {report:?}"
    );
}

#[test]
fn csm_three_cascade_near_and_far_shadows() {
    let make_scene = |shadows_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "CsmTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#0f172a",
                    "ambientColor": "#94a3b8",
                    "ambientIntensity": 0.22,
                    "shadows": {
                        "enabled": shadows_on,
                        "resolution": 1024,
                        "orthoExtent": 28.0,
                        "bias": 0.0018,
                        "normalBias": 0.035,
                        "softness": 1.25,
                        "strength": 0.92,
                        "cascades": 3,
                        "cascadeLambda": 0.65,
                        "maxDistance": 70.0
                    },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": false }
                    }
                }
            },
            "entities": [
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [0.0, 20.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "light": { "kind": "directional", "color": "#ffffff", "intensity": 3.2, "castShadow": true }
                    }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 6.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "camera": { "kind": "fixed", "projection": "perspective", "fov": 55.0, "primary": true, "near": 0.2, "far": 120.0 }
                    }
                },
                {
                    "id": "floor",
                    "name": "Floor",
                    "transform": { "position": [0.0, -0.1, -25.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [120.0, 0.2, 120.0] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#f8fafc", "castShadow": false, "receiveShadow": true }
                    }
                },
                {
                    "id": "near_blocker",
                    "name": "NearBlocker",
                    "transform": { "position": [0.0, 2.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.0, 2.0, 2.0] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#475569", "castShadow": true, "receiveShadow": true }
                    }
                },
                {
                    "id": "far_blocker",
                    "name": "FarBlocker",
                    "transform": { "position": [0.0, 3.0, -30.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [3.5, 3.5, 3.5] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#475569", "castShadow": true, "receiveShadow": true }
                    }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse csm scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let w = 480;
    let h = 270;
    let cam = CameraOverride {
        eye: [-7.5, 8.0, 9.5],
        target: [-1.0, 0.0, -18.0],
        fov_deg: Some(55.0),
        ortho_size: None,
    };

    let world_on = World::from_scene(make_scene(true), None, 1);
    let world_off = World::from_scene(make_scene(false), None, 1);
    let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam));

    // Default sun dir is normalize(-0.35, -0.85, -0.45).
    let sun_dir = glam::Vec3::new(-0.35, -0.85, -0.45).normalize();
    let near_t = 2.2 / -sun_dir.y;
    let near_shadow = [sun_dir.x * near_t, 0.02, sun_dir.z * near_t];
    let far_t = 3.0 / -sun_dir.y;
    let far_shadow = [sun_dir.x * far_t, 0.02, -30.0 + sun_dir.z * far_t];

    let (nx, ny, _, _, _) = project_point(&resolved, near_shadow, w, h);
    let (fx, fy, _, _, _) = project_point(&resolved, far_shadow, w, h);
    assert_pick_entity(
        &mut renderer,
        &world_on,
        w,
        h,
        &cam,
        [nx as u32, ny as u32],
        "floor",
    );
    assert_pick_entity(
        &mut renderer,
        &world_on,
        w,
        h,
        &cam,
        [fx as u32, fy as u32],
        "floor",
    );

    let img_on = render_checked(&mut renderer, &world_on, w, h, cam.clone());
    let img_off = render_checked(&mut renderer, &world_off, w, h, cam);

    let near_on = sample_avg_luma(&img_on, nx as u32, ny as u32, 2);
    let near_off = sample_avg_luma(&img_off, nx as u32, ny as u32, 2);
    let far_on = sample_avg_luma(&img_on, fx as u32, fy as u32, 2);
    let far_off = sample_avg_luma(&img_off, fx as u32, fy as u32, 2);

    assert!(
        near_on + 25.0 < near_off,
        "expected CSM near shadow ({near_on}) darker than unshadowed ({near_off})"
    );
    assert!(
        far_on + 25.0 < far_off,
        "expected CSM far shadow ({far_on}) darker than unshadowed ({far_off})"
    );
}

#[test]
fn spot_light_perspective_shadow_darkens_occluded_receiver() {
    let make_scene = |shadows_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "SpotShadowTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#05070c",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 0.06,
                    "shadows": {
                        "enabled": shadows_on,
                        "resolution": 1024,
                        "strength": 0.95
                    },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": false }
                    }
                }
            },
            "entities": [
                {
                    "id": "spot",
                    "name": "Spot",
                    "transform": { "position": [0.0, 8.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "light": { "kind": "spot", "color": "#ffffff", "intensity": 36.0, "range": 25.0, "angleDeg": 45.0, "castShadow": true }
                    }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 5.5, 9.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.2, "far": 80.0 }
                    }
                },
                {
                    "id": "floor",
                    "name": "Floor",
                    "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [24.0, 0.2, 24.0] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#f8fafc", "castShadow": false, "receiveShadow": true }
                    }
                },
                {
                    "id": "blocker",
                    "name": "Blocker",
                    "transform": { "position": [0.0, 3.8, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.8, 1.2, 1.8] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#334155", "castShadow": true, "receiveShadow": true }
                    }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse spot scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let w = 320;
    let h = 180;
    let cam = CameraOverride {
        eye: [0.0, 5.5, 9.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let world_on = World::from_scene(make_scene(true), None, 1);
    let world_off = World::from_scene(make_scene(false), None, 1);
    let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam));

    let (sx, sy, _, _, _) = project_point(&resolved, [0.0, 0.02, 0.0], w, h);
    let (lx, ly, _, _, _) = project_point(&resolved, [3.2, 0.02, 0.0], w, h);
    assert_pick_entity(
        &mut renderer,
        &world_on,
        w,
        h,
        &cam,
        [sx as u32, sy as u32],
        "floor",
    );

    let img_on = render_checked(&mut renderer, &world_on, w, h, cam.clone());
    let img_off = render_checked(&mut renderer, &world_off, w, h, cam);

    let l_shadow = sample_avg_luma(&img_on, sx as u32, sy as u32, 3);
    let l_lit = sample_avg_luma(&img_on, lx as u32, ly as u32, 3);
    let l_off = sample_avg_luma(&img_off, sx as u32, sy as u32, 3);

    assert!(
        l_shadow + 30.0 < l_lit,
        "expected spot shadow ({l_shadow}) darker than lit cone ({l_lit})"
    );
    assert!(
        l_shadow + 30.0 < l_off,
        "expected spot shadow ({l_shadow}) darker than unshadowed ({l_off})"
    );
}

#[test]
fn point_light_cubemap_360_shadows() {
    let make_scene = |shadows_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "PointCubeShadowTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#05070c",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 0.06,
                    "shadows": {
                        "enabled": shadows_on,
                        "resolution": 512,
                        "strength": 0.95
                    },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": false }
                    }
                }
            },
            "entities": [
                {
                    "id": "bulb",
                    "name": "Bulb",
                    "transform": { "position": [0.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "light": { "kind": "point", "color": "#ffffff", "intensity": 32.0, "range": 20.0, "castShadow": true }
                    }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 4.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "camera": { "kind": "fixed", "projection": "perspective", "fov": 60.0, "primary": true, "near": 0.2, "far": 80.0 }
                    }
                },
                { "id": "wall_px", "name": "WallPX", "transform": { "position": [6.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.3, 6.0, 8.0] }, "components": { "mesh": { "asset": "builtin:box", "color": "#f8fafc", "castShadow": false, "receiveShadow": true } } },
                { "id": "wall_nx", "name": "WallNX", "transform": { "position": [-6.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.3, 6.0, 8.0] }, "components": { "mesh": { "asset": "builtin:box", "color": "#f8fafc", "castShadow": false, "receiveShadow": true } } },
                { "id": "wall_pz", "name": "WallPZ", "transform": { "position": [0.0, 2.0, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [8.0, 6.0, 0.3] }, "components": { "mesh": { "asset": "builtin:box", "color": "#f8fafc", "castShadow": false, "receiveShadow": true } } },
                { "id": "wall_nz", "name": "WallNZ", "transform": { "position": [0.0, 2.0, -6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [8.0, 6.0, 0.3] }, "components": { "mesh": { "asset": "builtin:box", "color": "#f8fafc", "castShadow": false, "receiveShadow": true } } },
                { "id": "blk_px", "name": "BlkPX", "transform": { "position": [2.5, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.6, 1.4, 1.4] }, "components": { "mesh": { "asset": "builtin:box", "color": "#334155", "castShadow": true, "receiveShadow": false } } },
                { "id": "blk_nx", "name": "BlkNX", "transform": { "position": [-2.5, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.6, 1.4, 1.4] }, "components": { "mesh": { "asset": "builtin:box", "color": "#334155", "castShadow": true, "receiveShadow": false } } },
                { "id": "blk_pz", "name": "BlkPZ", "transform": { "position": [0.0, 2.0, 2.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.4, 1.4, 0.6] }, "components": { "mesh": { "asset": "builtin:box", "color": "#334155", "castShadow": true, "receiveShadow": false } } },
                { "id": "blk_nz", "name": "BlkNZ", "transform": { "position": [0.0, 2.0, -2.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.4, 1.4, 0.6] }, "components": { "mesh": { "asset": "builtin:box", "color": "#334155", "castShadow": true, "receiveShadow": false } } }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse point cube scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let world_on = World::from_scene(make_scene(true), None, 1);
    let world_off = World::from_scene(make_scene(false), None, 1);
    let w = 256;
    let h = 144;

    let views = [
        ("wall_px", [3.6, 3.6, 1.6], [5.85, 2.0, 0.0]),
        ("wall_nx", [-3.6, 3.6, -1.6], [-5.85, 2.0, 0.0]),
        ("wall_pz", [-1.6, 3.6, 3.6], [0.0, 2.0, 5.85]),
        ("wall_nz", [1.6, 3.6, -3.6], [0.0, 2.0, -5.85]),
    ];

    for (wall_id, eye, target) in views {
        let cam = CameraOverride {
            eye,
            target,
            fov_deg: Some(60.0),
            ortho_size: None,
        };
        let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam));
        let (sx, sy, _, _, _) = project_point(&resolved, target, w, h);
        assert_pick_entity(
            &mut renderer,
            &world_on,
            w,
            h,
            &cam,
            [sx as u32, sy as u32],
            wall_id,
        );
        let img_on = render_checked(&mut renderer, &world_on, w, h, cam.clone());
        let img_off = render_checked(&mut renderer, &world_off, w, h, cam);
        let l_on = sample_avg_luma(&img_on, sx as u32, sy as u32, 3);
        let l_off = sample_avg_luma(&img_off, sx as u32, sy as u32, 3);
        assert!(
            l_on + 25.0 < l_off,
            "expected point cubemap shadow on {wall_id} ({l_on}) darker than unshadowed ({l_off})"
        );
    }
}

#[test]
fn standalone_external_pbr_maps_affect_rendered_output() {
    let dir = temp_dir("pbr-maps");
    write_solid_png(&dir.join("textures/albedo.png"), [20, 220, 210, 255]);
    write_solid_png(&dir.join("textures/normal.png"), [235, 30, 145, 255]);
    write_solid_png(&dir.join("textures/mr.png"), [0, 30, 255, 255]);
    write_solid_png(&dir.join("textures/emissive.png"), [255, 120, 10, 255]);
    write_solid_png(&dir.join("textures/ao.png"), [35, 35, 35, 255]);

    let make_scene = |mesh_extra: serde_json::Value, ambient_i: f32| -> SceneDocument {
        let mut mesh = serde_json::json!({
            "asset": "builtin:box",
            "color": "#cbd5e1",
            "castShadow": false,
            "receiveShadow": false
        });
        for (k, v) in mesh_extra.as_object().expect("object").iter() {
            mesh[k] = v.clone();
        }
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "PbrMapsTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#0b1120",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": ambient_i,
                    "shadows": { "enabled": false },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": false }
                    }
                }
            },
            "entities": [
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [0.0, 10.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 2.4, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 45.0, "primary": true, "near": 0.1, "far": 50.0 } }
                },
                {
                    "id": "box",
                    "name": "Box",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.2, 2.2, 2.2] },
                    "components": { "mesh": mesh }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse pbr map scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init renderer");
    let cam = CameraOverride {
        eye: [1.5, 1.8, 4.2],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(45.0),
        ortho_size: None,
    };
    let w = 160;
    let h = 120;

    let base_img = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(serde_json::json!({}), 0.7), None, 1),
        w,
        h,
        cam.clone(),
    );
    let albedo_img = render_checked(
        &mut renderer,
        &World::from_scene(
            make_scene(
                serde_json::json!({ "albedoMap": "textures/albedo.png" }),
                0.7,
            ),
            None,
            1,
        ),
        w,
        h,
        cam.clone(),
    );
    let normal_img = render_checked(
        &mut renderer,
        &World::from_scene(
            make_scene(
                serde_json::json!({ "normalMap": "textures/normal.png", "normalScale": 2.0 }),
                0.7,
            ),
            None,
            1,
        ),
        w,
        h,
        cam.clone(),
    );
    let mr_img = render_checked(
        &mut renderer,
        &World::from_scene(
            make_scene(
                serde_json::json!({ "metallicRoughnessMap": "textures/mr.png" }),
                0.7,
            ),
            None,
            1,
        ),
        w,
        h,
        cam.clone(),
    );
    let ao_img = render_checked(
        &mut renderer,
        &World::from_scene(
            make_scene(serde_json::json!({ "aoMap": "textures/ao.png" }), 0.7),
            None,
            1,
        ),
        w,
        h,
        cam.clone(),
    );
    let em_img = render_checked(
        &mut renderer,
        &World::from_scene(
            make_scene(
                serde_json::json!({ "emissiveMap": "textures/emissive.png", "emissiveStrength": 2.5 }),
                0.05,
            ),
            None,
            1,
        ),
        w,
        h,
        cam.clone(),
    );
    let em_base = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(serde_json::json!({}), 0.05), None, 1),
        w,
        h,
        cam,
    );

    let cx = w / 2;
    let cy = h / 2;
    let base_rgb = sample_avg_rgb(&base_img, cx, cy, 4);
    let albedo_rgb = sample_avg_rgb(&albedo_img, cx, cy, 4);
    let normal_rgb = sample_avg_rgb(&normal_img, cx, cy, 4);
    let mr_rgb = sample_avg_rgb(&mr_img, cx, cy, 4);
    let ao_rgb = sample_avg_rgb(&ao_img, cx, cy, 4);
    let em_rgb = sample_avg_rgb(&em_img, cx, cy, 4);
    let em_base_rgb = sample_avg_rgb(&em_base, cx, cy, 4);

    let _ = fs::remove_dir_all(&dir);

    assert!(
        albedo_rgb[0] + 35.0 < albedo_rgb[1] && albedo_rgb[0] + 35.0 < albedo_rgb[2],
        "expected cyan albedo map shift, got {albedo_rgb:?} (base {base_rgb:?})"
    );
    let norm_diff = (normal_rgb[0] - base_rgb[0]).abs()
        + (normal_rgb[1] - base_rgb[1]).abs()
        + (normal_rgb[2] - base_rgb[2]).abs();
    assert!(
        norm_diff > 15.0,
        "expected normal map to alter shading, got {normal_rgb:?} vs {base_rgb:?}"
    );
    let mr_diff = (mr_rgb[0] - base_rgb[0]).abs()
        + (mr_rgb[1] - base_rgb[1]).abs()
        + (mr_rgb[2] - base_rgb[2]).abs();
    assert!(
        mr_diff > 15.0,
        "expected metallic-roughness map to alter shading, got {mr_rgb:?} vs {base_rgb:?}"
    );
    let ao_luma = pixel_luma([ao_rgb[0] as u8, ao_rgb[1] as u8, ao_rgb[2] as u8, 255]);
    let base_luma = pixel_luma([base_rgb[0] as u8, base_rgb[1] as u8, base_rgb[2] as u8, 255]);
    assert!(
        ao_luma + 15.0 < base_luma,
        "expected AO map ({ao_luma}) darker than baseline ({base_luma})"
    );
    assert!(
        em_rgb[0] > em_base_rgb[0] + 60.0 && em_rgb[0] > em_rgb[2] + 60.0,
        "expected warm orange emissive map glow ({em_rgb:?}) over dark base ({em_base_rgb:?})"
    );
}

#[test]
fn ssao_darkens_concave_interior_corner() {
    let make_scene = |ssao_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "SsaoCornerTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#1e293b",
                    "ambientColor": "#f8fafc",
                    "ambientIntensity": 0.9,
                    "shadows": { "enabled": false },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": {
                            "enabled": ssao_on,
                            "radius": 1.25,
                            "bias": 0.03,
                            "intensity": 1.4,
                            "samples": 24
                        },
                        "ssr": { "enabled": false }
                    }
                }
            },
            "entities": [
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [4.0, 10.0, 8.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 0.4, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [4.0, 3.5, 5.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.2, "far": 60.0 } }
                },
                {
                    "id": "floor",
                    "name": "Floor",
                    "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [12.0, 0.2, 12.0] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#e2e8f0", "castShadow": false, "receiveShadow": false } }
                },
                {
                    "id": "back_wall",
                    "name": "BackWall",
                    "transform": { "position": [0.0, 2.5, -2.1], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [12.0, 5.0, 0.2] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#e2e8f0", "castShadow": false, "receiveShadow": false } }
                },
                {
                    "id": "left_wall",
                    "name": "LeftWall",
                    "transform": { "position": [-2.1, 2.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.2, 5.0, 12.0] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#e2e8f0", "castShadow": false, "receiveShadow": false } }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse ssao scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let w = 320;
    let h = 180;
    let cam = CameraOverride {
        eye: [3.2, 2.8, 3.8],
        target: [-0.8, 0.4, -0.8],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let world_on = World::from_scene(make_scene(true), None, 1);
    let world_off = World::from_scene(make_scene(false), None, 1);
    let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam));

    let (cx, cy, _, _, _) = project_point(&resolved, [-1.85, 0.02, -1.85], w, h);
    assert_pick_entity(
        &mut renderer,
        &world_on,
        w,
        h,
        &cam,
        [cx as u32, cy as u32],
        "floor",
    );

    let img_on = render_checked(&mut renderer, &world_on, w, h, cam.clone());
    let img_off = render_checked(&mut renderer, &world_off, w, h, cam);

    let corner_on = sample_avg_luma(&img_on, cx as u32, cy as u32, 3);
    let corner_off = sample_avg_luma(&img_off, cx as u32, cy as u32, 3);

    assert!(
        corner_on + 20.0 < corner_off,
        "expected concave corner with SSAO ({corner_on}) darker than without SSAO ({corner_off})"
    );
}

#[test]
fn ssr_reflects_emissive_monolith_on_glossy_floor() {
    let make_scene = |ssr_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "SsrReflectionTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#02040a",
                    "ambientColor": "#94a3b8",
                    "ambientIntensity": 0.08,
                    "shadows": { "enabled": false },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": {
                            "enabled": ssr_on,
                            "maxSteps": 48,
                            "maxDistance": 24.0,
                            "thickness": 0.45,
                            "maxRoughness": 0.55,
                            "intensity": 1.0
                        }
                    }
                }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 2.0, 5.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.2, "far": 80.0 } }
                },
                {
                    "id": "floor",
                    "name": "Floor",
                    "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [20.0, 0.2, 20.0] },
                    "components": {
                        "mesh": {
                            "asset": "builtin:box",
                            "color": "#0f172a",
                            "metallic": 1.0,
                            "roughness": 0.08,
                            "castShadow": false,
                            "receiveShadow": false
                        }
                    }
                },
                {
                    "id": "monolith",
                    "name": "Monolith",
                    "transform": { "position": [0.0, 2.5, -3.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.2, 5.0, 0.8] },
                    "components": {
                        "mesh": {
                            "asset": "builtin:box",
                            "color": "#22d3ee",
                            "emissive": "#22d3ee",
                            "emissiveStrength": 4.5,
                            "castShadow": false,
                            "receiveShadow": false
                        }
                    }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse ssr scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let w = 320;
    let h = 180;
    let cam = CameraOverride {
        eye: [0.0, 2.0, 5.5],
        target: [0.0, 0.8, -2.5],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let world_on = World::from_scene(make_scene(true), None, 1);
    let world_off = World::from_scene(make_scene(false), None, 1);
    let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam));

    // Ray from eye [0, 2, 5.5] reflecting off floor y=0 at z=-0.1 hits monolith front face z=-3.1 at y~1.07.
    let (rx, ry, _, _, _) = project_point(&resolved, [0.0, 0.02, -0.1], w, h);
    assert_pick_entity(
        &mut renderer,
        &world_on,
        w,
        h,
        &cam,
        [rx as u32, ry as u32],
        "floor",
    );

    let img_on = render_checked(&mut renderer, &world_on, w, h, cam.clone());
    let img_off = render_checked(&mut renderer, &world_off, w, h, cam);

    let refl_on = sample_avg_rgb(&img_on, rx as u32, ry as u32, 3);
    let refl_off = sample_avg_rgb(&img_off, rx as u32, ry as u32, 3);

    assert!(
        refl_on[2] > refl_off[2] + 45.0 && refl_on[1] > refl_off[1] + 40.0,
        "expected bright cyan SSR reflection ({refl_on:?}) over non-SSR floor ({refl_off:?})"
    );
}

#[test]
fn ssr_foreground_capsule_occludes_background_reflection_near_base() {
    let json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "SsrNearContactTest",
            "space": "3d",
            "environment": {
                "skyColor": "#0a1020",
                "ambientColor": "#dbeafe",
                "ambientIntensity": 0.45,
                "shadows": { "enabled": false },
                "postFx": {
                    "enabled": true,
                    "exposure": 1.0,
                    "vignette": 0.0,
                    "saturation": 1.0,
                    "contrast": 1.0,
                    "bloom": { "enabled": false },
                    "ssao": { "enabled": false },
                    "ssr": {
                        "enabled": true,
                        "maxSteps": 40,
                        "maxDistance": 24.0,
                        "thickness": 0.35,
                        "maxRoughness": 0.55,
                        "intensity": 0.85
                    }
                }
            }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 10.0, 8.0], "rotation": [-0.25, 0.0, 0.0, 0.968], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 1.8, "castShadow": false } }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 2.4, 7.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.1, "far": 80.0 } }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [24.0, 0.2, 24.0] },
                "components": {
                    "mesh": {
                        "asset": "builtin:box",
                        "color": "#505a68",
                        "metallic": 0.3,
                        "roughness": 0.15,
                        "castShadow": false,
                        "receiveShadow": false
                    }
                }
            },
            {
                "id": "bg_column",
                "name": "Orange Background Column",
                "transform": { "position": [0.0, 2.0, -4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.4, 4.0, 1.4] },
                "components": {
                    "mesh": {
                        "asset": "builtin:box",
                        "color": "#ff5a00",
                        "emissive": "#ff5a00",
                        "emissiveStrength": 4.5,
                        "castShadow": false,
                        "receiveShadow": false
                    }
                }
            },
            {
                "id": "player",
                "name": "Blue Capsule",
                "transform": { "position": [0.0, 0.9, 2.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.8, 1.8, 0.8] },
                "components": {
                    "mesh": {
                        "asset": "builtin:capsule",
                        "color": "#00a8ff",
                        "metallic": 0.1,
                        "roughness": 0.25,
                        "castShadow": false,
                        "receiveShadow": false
                    },
                    "collider": {
                        "shape": "capsule",
                        "center": [0.0, 0.0, 0.0],
                        "radius": 0.4,
                        "height": 1.8,
                        "isTrigger": false
                    }
                }
            }
        ]
    });
    let scene = parse_scene_json(&json.to_string()).expect("parse near-contact ssr scene");
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let w = 640;
    let h = 360;
    let cam = CameraOverride {
        eye: [0.0, 2.4, 7.0],
        target: [0.0, 0.6, 1.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let world = World::from_scene(scene, None, 1);
    let resolved = resolve_camera(&world, w, h, 1.0, Some(&cam));

    // Floor band 25 cm in front of the capsule base: old uniform 0.60 m step tunneled through the capsule here.
    let (rx, ry, _, _, _) = project_point(&resolved, [0.0, 0.0, 2.25], w, h);
    assert_pick_entity(
        &mut renderer,
        &world,
        w,
        h,
        &cam,
        [rx as u32, ry as u32],
        "floor",
    );

    let img = render_checked(&mut renderer, &world, w, h, cam);
    let refl = sample_avg_rgb(&img, rx as u32, ry as u32, 2);

    assert!(
        refl[2] > refl[0] + 20.0,
        "expected foreground blue capsule reflection near base (0,0,2.25), got RGB {refl:?} (background orange leaked through?)"
    );
}
