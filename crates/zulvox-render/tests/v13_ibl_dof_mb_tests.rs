use std::fs;
use std::path::PathBuf;

use image::{ImageBuffer, Rgba};
use zulvox_contract::{SceneDocument, parse_scene_json};
use zulvox_query::{CameraOverride, RenderFrameRequest};
use zulvox_render::{WgpuRenderer, project_point, resolve_camera};
use zulvox_sim::World;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-v13-{tag}-{}", uuid::Uuid::new_v4()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("textures")).expect("create textures dir");
    dir
}

fn pixel_luma(px: [u8; 4]) -> f32 {
    0.2126 * (px[0] as f32) + 0.7152 * (px[1] as f32) + 0.0722 * (px[2] as f32)
}

fn avg_rgb_rect(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut r = 0.0_f64;
    let mut g = 0.0_f64;
    let mut b = 0.0_f64;
    let mut count = 0u64;
    for y in y0.min(img.height() - 1)..=y1.min(img.height() - 1) {
        for x in x0.min(img.width() - 1)..=x1.min(img.width() - 1) {
            let p = img.get_pixel(x, y).0;
            r += p[0] as f64;
            g += p[1] as f64;
            b += p[2] as f64;
            count += 1;
        }
    }
    let inv = 1.0 / count.max(1) as f64;
    [(r * inv) as f32, (g * inv) as f32, (b * inv) as f32]
}

fn luma_stddev_rect(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let mut vals = Vec::new();
    for y in y0.min(img.height() - 1)..=y1.min(img.height() - 1) {
        for x in x0.min(img.width() - 1)..=x1.min(img.width() - 1) {
            vals.push(pixel_luma(img.get_pixel(x, y).0));
        }
    }
    let n = vals.len().max(1) as f32;
    let mean = vals.iter().sum::<f32>() / n;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    var.sqrt()
}

fn horiz_edge_sharpness(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut count = 0u32;
    let max_x = x1.min(img.width().saturating_sub(2));
    let max_y = y1.min(img.height().saturating_sub(1));
    for y in y0..=max_y {
        for x in x0..=max_x {
            let l0 = pixel_luma(img.get_pixel(x, y).0);
            let l1 = pixel_luma(img.get_pixel(x + 1, y).0);
            sum += (l1 - l0).abs();
            count += 1;
        }
    }
    sum / count.max(1) as f32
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

fn encode_rgbe(rgb: [f32; 3]) -> [u8; 4] {
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    if max_c < 1e-32 {
        return [0, 0, 0, 0];
    }
    let exp = max_c.log2().floor() as i32 + 1;
    let scale = 2.0_f32.powi(8 - exp);
    let r = (rgb[0] * scale).clamp(0.0, 255.0) as u8;
    let g = (rgb[1] * scale).clamp(0.0, 255.0) as u8;
    let b = (rgb[2] * scale).clamp(0.0, 255.0) as u8;
    let e = (exp + 128).clamp(0, 255) as u8;
    [r, g, b, e]
}

fn write_rle_hdr(path: &std::path::Path, w: usize, h: usize, rgb: [f32; 3]) {
    let rgbe = encode_rgbe(rgb);
    let mut bytes = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
    for _ in 0..h {
        bytes.extend_from_slice(&[2, 2, ((w >> 8) & 0xff) as u8, (w & 0xff) as u8]);
        for &val in &rgbe {
            bytes.extend_from_slice(&[128 + w as u8, val]);
        }
    }
    fs::write(path, bytes).expect("write rle hdr");
}

#[test]
fn ibl_procedural_sky_and_studio_illuminate_metallic_sphere() {
    let make_scene = |ibl: serde_json::Value| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "IblMetalTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#38bdf8",
                    "ambientColor": "#94a3b8",
                    "ambientIntensity": 0.04,
                    "shadows": { "enabled": false },
                    "ibl": ibl,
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
                    "id": "sun_off",
                    "name": "SunOff",
                    "transform": { "position": [0.0, 10.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 0.0, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 45.0, "primary": true, "near": 0.1, "far": 50.0 } }
                },
                {
                    "id": "sphere",
                    "name": "MetalSphere",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.2, 2.2, 2.2] },
                    "components": {
                        "mesh": { "asset": "builtin:sphere", "color": "#f8fafc", "metallic": 1.0, "roughness": 0.1, "castShadow": false, "receiveShadow": false }
                    }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse ibl sphere scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 0.2, 3.6],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(45.0),
        ortho_size: None,
    };
    let w = 240;
    let h = 180;

    let img_off = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(serde_json::json!({ "enabled": false })), None, 1),
        w,
        h,
        cam.clone(),
    );
    let img_sky = render_checked(
        &mut renderer,
        &World::from_scene(
            make_scene(serde_json::json!({
                "enabled": true,
                "preset": "procedural_sky",
                "intensity": 1.2,
                "skybox": false,
                "resolution": 64
            })),
            None,
            1,
        ),
        w,
        h,
        cam.clone(),
    );
    let img_studio = render_checked(
        &mut renderer,
        &World::from_scene(
            make_scene(serde_json::json!({
                "enabled": true,
                "preset": "studio",
                "intensity": 1.2,
                "skybox": false,
                "resolution": 64
            })),
            None,
            1,
        ),
        w,
        h,
        cam,
    );

    let cx = w / 2;
    let cy = h / 2;
    let rgb_off = avg_rgb_rect(&img_off, cx - 22, cy - 22, cx + 22, cy + 22);
    let rgb_sky = avg_rgb_rect(&img_sky, cx - 22, cy - 22, cx + 22, cy + 22);
    let rgb_studio = avg_rgb_rect(&img_studio, cx - 22, cy - 22, cx + 22, cy + 22);

    let l_off = pixel_luma([rgb_off[0] as u8, rgb_off[1] as u8, rgb_off[2] as u8, 255]);
    let l_sky = pixel_luma([rgb_sky[0] as u8, rgb_sky[1] as u8, rgb_sky[2] as u8, 255]);
    let l_studio = pixel_luma([
        rgb_studio[0] as u8,
        rgb_studio[1] as u8,
        rgb_studio[2] as u8,
        255,
    ]);

    assert!(
        l_sky > l_off + 50.0,
        "expected procedural_sky IBL ({l_sky}) to illuminate metallic sphere over disabled ({l_off})"
    );
    assert!(
        l_studio > l_off + 30.0,
        "expected studio IBL ({l_studio}) to illuminate metallic sphere over disabled ({l_off})"
    );
    let preset_diff = (rgb_sky[0] - rgb_studio[0]).abs()
        + (rgb_sky[1] - rgb_studio[1]).abs()
        + (rgb_sky[2] - rgb_studio[2]).abs();
    assert!(
        preset_diff > 20.0,
        "expected procedural_sky ({rgb_sky:?}) and studio ({rgb_studio:?}) reflections to differ"
    );
}

#[test]
fn ibl_skybox_renders_environment_gradient_and_rotates() {
    let make_scene = |preset: &str, rot_deg: f32| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "IblSkyboxTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#05070c",
                    "shadows": { "enabled": false },
                    "ibl": {
                        "enabled": true,
                        "preset": preset,
                        "intensity": 1.0,
                        "skybox": true,
                        "rotationDeg": rot_deg,
                        "resolution": 64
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
                    "id": "sun_off",
                    "name": "SunOff",
                    "transform": { "position": [0.0, 10.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 0.0, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 65.0, "primary": true, "near": 0.1, "far": 100.0 } }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse skybox scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 1.0, 0.0],
        // Look off-azimuth from the sun disc so horizon shows golden-orange band and upper sky shows deep indigo zenith.
        target: [0.0, 1.48, 1.0],
        fov_deg: Some(72.0),
        ortho_size: None,
    };
    let cam_rot = CameraOverride {
        eye: [0.0, 1.0, 0.0],
        // Aim toward the sunset sun azimuth to verify 180° skybox rotation flips the sun glow cleanly.
        target: [0.6, 1.22, 0.8],
        fov_deg: Some(70.0),
        ortho_size: None,
    };
    let w = 240;
    let h = 160;

    let img_grad = render_checked(
        &mut renderer,
        &World::from_scene(make_scene("sunset", 0.0), None, 1),
        w,
        h,
        cam.clone(),
    );
    let img_0 = render_checked(
        &mut renderer,
        &World::from_scene(make_scene("sunset", 0.0), None, 1),
        w,
        h,
        cam_rot.clone(),
    );
    let img_180 = render_checked(
        &mut renderer,
        &World::from_scene(make_scene("sunset", 180.0), None, 1),
        w,
        h,
        cam_rot,
    );
    let img_night = render_checked(
        &mut renderer,
        &World::from_scene(make_scene("night", 0.0), None, 1),
        w,
        h,
        cam,
    );

    let zenith = avg_rgb_rect(&img_grad, 90, 4, 150, 20);
    let horizon = avg_rgb_rect(&img_grad, 90, 118, 150, 140);
    assert!(
        horizon[0] > zenith[0] + 45.0 && horizon[0] > horizon[2] + 30.0,
        "expected sunset horizon ({horizon:?}) warmer/brighter than zenith ({zenith:?})"
    );

    let rot_0 = avg_rgb_rect(&img_0, 80, 60, 160, 100);
    let rot_180 = avg_rgb_rect(&img_180, 80, 60, 160, 100);
    let rot_diff = (rot_0[0] - rot_180[0]).abs()
        + (rot_0[1] - rot_180[1]).abs()
        + (rot_0[2] - rot_180[2]).abs();
    assert!(
        rot_diff > 40.0,
        "expected 180° skybox rotation to shift sky radiance, got {rot_0:?} vs {rot_180:?}"
    );

    let night_mid = avg_rgb_rect(&img_night, 80, 110, 160, 140);
    let l_sunset = pixel_luma([horizon[0] as u8, horizon[1] as u8, horizon[2] as u8, 255]);
    let l_night = pixel_luma([
        night_mid[0] as u8,
        night_mid[1] as u8,
        night_mid[2] as u8,
        255,
    ]);
    assert!(
        l_night + 40.0 < l_sunset,
        "expected night skybox ({l_night}) much darker than sunset ({l_sunset})"
    );
}

#[test]
fn ibl_equirectangular_hdr_and_png_load_into_cubemap() {
    let dir = temp_dir("equirect");
    write_rle_hdr(&dir.join("textures/env_red.hdr"), 16, 8, [3.2, 0.15, 0.05]);
    let png = ImageBuffer::from_fn(16, 8, |_, _| Rgba([10u8, 240u8, 35u8, 255u8]));
    png.save(dir.join("textures/env_green.png"))
        .expect("save green env png");

    let make_scene = |env_path: &str| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "IblEquirectTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#000000",
                    "shadows": { "enabled": false },
                    "ibl": {
                        "enabled": true,
                        "preset": "equirect",
                        "environmentMap": env_path,
                        "intensity": 1.0,
                        "skybox": true,
                        "resolution": 32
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
                    "id": "sun_off",
                    "name": "SunOff",
                    "transform": { "position": [0.0, 10.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 0.0, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 60.0, "primary": true, "near": 0.1, "far": 100.0 } }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse equirect scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 1.0, 0.0],
        target: [0.0, 1.0, -5.0],
        fov_deg: Some(60.0),
        ortho_size: None,
    };

    let img_hdr = render_checked(
        &mut renderer,
        &World::from_scene(make_scene("textures/env_red.hdr"), None, 1),
        160,
        120,
        cam.clone(),
    );
    let img_png = render_checked(
        &mut renderer,
        &World::from_scene(make_scene("textures/env_green.png"), None, 1),
        160,
        120,
        cam,
    );
    let _ = fs::remove_dir_all(&dir);

    let hdr_rgb = avg_rgb_rect(&img_hdr, 40, 30, 120, 90);
    let png_rgb = avg_rgb_rect(&img_png, 40, 30, 120, 90);
    assert!(
        hdr_rgb[0] > 170.0 && hdr_rgb[0] > hdr_rgb[1] + 90.0 && hdr_rgb[0] > hdr_rgb[2] + 90.0,
        "expected red-dominant HDR equirect skybox, got {hdr_rgb:?}"
    );
    assert!(
        png_rgb[1] > 140.0 && png_rgb[1] > png_rgb[0] + 70.0 && png_rgb[1] > png_rgb[2] + 70.0,
        "expected green-dominant PNG equirect skybox, got {png_rgb:?}"
    );
}

#[test]
fn ibl_roughness_progression_blurs_specular_prefilter_mips() {
    let make_scene = |roughness: f32| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "IblRoughnessTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#000000",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 0.02,
                    "shadows": { "enabled": false },
                    "ibl": {
                        "enabled": true,
                        "preset": "studio",
                        "intensity": 1.35,
                        "skybox": false,
                        "resolution": 64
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
                    "id": "sun_off",
                    "name": "SunOff",
                    "transform": { "position": [0.0, 10.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 0.0, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.2, 3.2], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 45.0, "primary": true, "near": 0.1, "far": 50.0 } }
                },
                {
                    "id": "sphere",
                    "name": "Sphere",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.2, 2.2, 2.2] },
                    "components": {
                        "mesh": { "asset": "builtin:sphere", "color": "#ffffff", "metallic": 1.0, "roughness": roughness, "castShadow": false, "receiveShadow": false }
                    }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse roughness test scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 0.35, 3.1],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(45.0),
        ortho_size: None,
    };
    let w = 240;
    let h = 180;

    let img_smooth = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(0.06), None, 1),
        w,
        h,
        cam.clone(),
    );
    let img_mid = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(0.32), None, 1),
        w,
        h,
        cam.clone(),
    );
    let img_rough = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(0.95), None, 1),
        w,
        h,
        cam,
    );

    let cx = w / 2;
    let cy = h / 2;
    let std_smooth = luma_stddev_rect(&img_smooth, cx - 35, cy - 35, cx + 35, cy + 35);
    let std_mid = luma_stddev_rect(&img_mid, cx - 35, cy - 35, cx + 35, cy + 35);
    let std_rough = luma_stddev_rect(&img_rough, cx - 35, cy - 35, cx + 35, cy + 35);
    let grad_smooth = horiz_edge_sharpness(&img_smooth, cx - 35, cy - 35, cx + 35, cy + 35);
    let grad_mid = horiz_edge_sharpness(&img_mid, cx - 35, cy - 35, cx + 35, cy + 35);
    let grad_rough = horiz_edge_sharpness(&img_rough, cx - 35, cy - 35, cx + 35, cy + 35);

    assert!(
        std_smooth > std_mid + 3.0 && std_mid > std_rough + 2.0,
        "expected monotonic specular blur (std_dev): smooth={std_smooth:.2} > mid={std_mid:.2} > rough={std_rough:.2}"
    );
    assert!(
        grad_smooth > grad_mid && grad_mid > grad_rough,
        "expected monotonic specular blur (edge_grad): smooth={grad_smooth:.2} > mid={grad_mid:.2} > rough={grad_rough:.2}"
    );
}

#[test]
fn dof_blurs_out_of_focus_background_while_keeping_subject_sharp() {
    let dir = temp_dir("dof");
    let stripes = ImageBuffer::from_fn(32, 32, |x, _| {
        if (x / 2) % 2 == 0 {
            Rgba([250u8, 250u8, 250u8, 255u8])
        } else {
            Rgba([12u8, 12u8, 12u8, 255u8])
        }
    });
    stripes
        .save(dir.join("textures/stripes.png"))
        .expect("save stripes png");

    let make_scene = |dof_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "DofTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#0f172a",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 0.9,
                    "shadows": { "enabled": false },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": false },
                        "dof": {
                            "enabled": dof_on,
                            "focusDistance": 6.0,
                            "focusRange": 2.0,
                            "maxBlur": 10.0,
                            "bokehSamples": 32
                        }
                    }
                }
            },
            "entities": [
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [0.0, 5.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 1.2, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.2, "far": 100.0 } }
                },
                {
                    "id": "subject",
                    "name": "Subject",
                    "transform": { "position": [-1.8, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.2, 2.2, 0.4] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#ffffff", "albedoMap": "textures/stripes.png", "castShadow": false, "receiveShadow": false } }
                },
                {
                    "id": "background",
                    "name": "Background",
                    "transform": { "position": [6.0, 0.0, -18.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [10.0, 10.0, 0.4] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#ffffff", "albedoMap": "textures/stripes.png", "castShadow": false, "receiveShadow": false } }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse dof scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 0.0, 6.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let w = 320;
    let h = 180;

    let world_off = World::from_scene(make_scene(false), None, 1);
    let world_on = World::from_scene(make_scene(true), None, 1);
    let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam));

    let (sx, sy, _, _, _) = project_point(&resolved, [-1.8, 0.0, 0.2], w, h);
    let (bx, by, _, _, _) = project_point(&resolved, [6.0, 0.0, -17.8], w, h);

    let img_off = render_checked(&mut renderer, &world_off, w, h, cam.clone());
    let img_on = render_checked(&mut renderer, &world_on, w, h, cam);
    let _ = fs::remove_dir_all(&dir);

    let sub_sharp_off = horiz_edge_sharpness(
        &img_off,
        (sx as u32).saturating_sub(24),
        (sy as u32).saturating_sub(20),
        sx as u32 + 24,
        sy as u32 + 20,
    );
    let sub_sharp_on = horiz_edge_sharpness(
        &img_on,
        (sx as u32).saturating_sub(24),
        (sy as u32).saturating_sub(20),
        sx as u32 + 24,
        sy as u32 + 20,
    );
    let bg_sharp_off = horiz_edge_sharpness(
        &img_off,
        (bx as u32).saturating_sub(28),
        (by as u32).saturating_sub(20),
        bx as u32 + 28,
        by as u32 + 20,
    );
    let bg_sharp_on = horiz_edge_sharpness(
        &img_on,
        (bx as u32).saturating_sub(28),
        (by as u32).saturating_sub(20),
        bx as u32 + 28,
        by as u32 + 20,
    );

    assert!(
        sub_sharp_off > 15.0 && bg_sharp_off > 15.0,
        "test setup stripes must be sharp without DoF (sub={sub_sharp_off:.2}, bg={bg_sharp_off:.2})"
    );
    assert!(
        sub_sharp_on >= sub_sharp_off * 0.85,
        "in-focus subject must stay sharp: on={sub_sharp_on:.2} vs off={sub_sharp_off:.2}"
    );
    assert!(
        bg_sharp_on < bg_sharp_off * 0.55,
        "out-of-focus background must blur strongly: on={bg_sharp_on:.2} vs off={bg_sharp_off:.2}"
    );
}

#[test]
fn motion_blur_smears_moving_camera_and_preserves_static_hud() {
    let make_scene = |mb_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "MotionBlurTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#04060b",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 1.0,
                    "shadows": { "enabled": false },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": false },
                        "motionBlur": {
                            "enabled": mb_on,
                            "intensity": 1.0,
                            "samples": 16,
                            "maxVelocity": 0.12
                        }
                    }
                }
            },
            "entities": [
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [0.0, 2.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 1.6, "castShadow": false } }
                },
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.2, "far": 100.0 } }
                },
                {
                    "id": "back_wall",
                    "name": "BackWall",
                    "transform": { "position": [0.0, 0.0, -4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [30.0, 16.0, 0.4] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#05070c", "castShadow": false, "receiveShadow": false } }
                },
                {
                    "id": "pillar",
                    "name": "Pillar",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.2, 5.0, 0.5] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#ffffff", "castShadow": false, "receiveShadow": false } }
                }
            ],
            "ui": {
                "schemaVersion": 1,
                "id": "hud",
                "name": "Hud",
                "root": {
                    "id": "root",
                    "kind": "container",
                    "style": { "widthPct": 100.0, "heightPct": 100.0 },
                    "children": [
                        {
                            "id": "badge",
                            "kind": "panel",
                            "style": {
                                "position": "absolute",
                                "left": 10.0,
                                "top": 10.0,
                                "width": 96.0,
                                "height": 34.0,
                                "background": "#00ff88"
                            }
                        }
                    ]
                }
            }
        });
        parse_scene_json(&json.to_string()).expect("parse motion blur scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam_a = CameraOverride {
        eye: [-1.2, 0.0, 6.0],
        target: [-1.2, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let cam_b = CameraOverride {
        eye: [0.0, 0.0, 6.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let w = 320;
    let h = 180;

    let world_on = World::from_scene(make_scene(true), None, 1);
    let world_off = World::from_scene(make_scene(false), None, 1);

    // Baseline static render at cam_b with motion blur disabled.
    let img_sharp = render_checked(&mut renderer, &world_off, w, h, cam_b.clone());

    // Prime prev_view_proj at cam_a, then pan horizontally to cam_b with motion blur enabled.
    let _ = render_checked(&mut renderer, &world_on, w, h, cam_a);
    let img_blur = render_checked(&mut renderer, &world_on, w, h, cam_b.clone());

    // Locate the right edge of the bright white pillar.
    let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam_b));
    let (px, py, _, _, _) = project_point(&resolved, [0.6, 0.0, 0.25], w, h);
    let edge_x = px as u32;
    let edge_y = py as u32;

    // Right of the pillar edge, sharp frame is near-black while blurred frame smears bright pixels rightward.
    let smear_sharp = avg_rgb_rect(
        &img_sharp,
        edge_x + 4,
        edge_y - 12,
        edge_x + 14,
        edge_y + 12,
    );
    let smear_blur = avg_rgb_rect(&img_blur, edge_x + 4, edge_y - 12, edge_x + 14, edge_y + 12);
    let l_sharp = pixel_luma([
        smear_sharp[0] as u8,
        smear_sharp[1] as u8,
        smear_sharp[2] as u8,
        255,
    ]);
    let l_blur = pixel_luma([
        smear_blur[0] as u8,
        smear_blur[1] as u8,
        smear_blur[2] as u8,
        255,
    ]);
    assert!(
        l_blur > l_sharp + 25.0,
        "expected camera pan motion blur to smear pillar edge (blur={l_blur:.2} vs sharp={l_sharp:.2})"
    );

    // Static HUD panel rendered by UiPass after PostFxPass must stay crisp and identical.
    let hud_sharp = avg_rgb_rect(&img_sharp, 14, 14, 100, 38);
    let hud_blur = avg_rgb_rect(&img_blur, 14, 14, 100, 38);
    let hud_diff = (hud_sharp[0] - hud_blur[0]).abs()
        + (hud_sharp[1] - hud_blur[1]).abs()
        + (hud_sharp[2] - hud_blur[2]).abs();
    assert!(
        hud_diff < 2.0,
        "expected static HUD pixels untouched by motion blur: sharp={hud_sharp:?} vs blur={hud_blur:?}"
    );
    // Also verify the interior edge pixel (right edge of HUD box at x=105) wasn't blurred sideways.
    let hud_edge_sharp = img_sharp.get_pixel(105, 25).0;
    let hud_edge_blur = img_blur.get_pixel(105, 25).0;
    let edge_diff = (hud_edge_sharp[0] as i32 - hud_edge_blur[0] as i32).abs()
        + (hud_edge_sharp[1] as i32 - hud_edge_blur[1] as i32).abs()
        + (hud_edge_sharp[2] as i32 - hud_edge_blur[2] as i32).abs();
    assert!(
        edge_diff <= 2,
        "expected HUD right edge sharp and untouched: {hud_edge_sharp:?} vs {hud_edge_blur:?}"
    );
}
