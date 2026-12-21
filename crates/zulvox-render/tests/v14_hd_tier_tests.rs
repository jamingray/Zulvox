use zulvox_contract::{SceneDocument, parse_scene_json};
use zulvox_query::{CameraOverride, RenderFrameRequest};
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn pixel_luma(px: [u8; 4]) -> f32 {
    0.2126 * (px[0] as f32) + 0.7152 * (px[1] as f32) + 0.0722 * (px[2] as f32)
}

fn avg_rgb_rect(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut r = 0.0_f64;
    let mut g = 0.0_f64;
    let mut b = 0.0_f64;
    let mut count = 0u64;
    let max_x = x1.min(img.width().saturating_sub(1));
    let max_y = y1.min(img.height().saturating_sub(1));
    for y in y0.min(max_y)..=max_y {
        for x in x0.min(max_x)..=max_x {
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
    let max_x = x1.min(img.width().saturating_sub(1));
    let max_y = y1.min(img.height().saturating_sub(1));
    for y in y0.min(max_y)..=max_y {
        for x in x0.min(max_x)..=max_x {
            vals.push(pixel_luma(img.get_pixel(x, y).0));
        }
    }
    let n = vals.len().max(1) as f32;
    let mean = vals.iter().sum::<f32>() / n;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    var.sqrt()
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

#[test]
fn deferred_renders_more_than_eight_lights_in_single_pass() {
    let make_scene = |deferred_on: bool| -> SceneDocument {
        let mut entities = vec![
            serde_json::json!({
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 9.0, 22.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 55.0, "primary": true, "near": 0.1, "far": 120.0 } }
            }),
            serde_json::json!({
                "id": "floor",
                "name": "CorridorFloor",
                "transform": { "position": [0.0, -0.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [36.0, 0.4, 8.0] },
                "components": {
                    "mesh": { "asset": "builtin:box", "color": "#d4d4d8", "metallic": 0.0, "roughness": 0.72, "castShadow": false, "receiveShadow": false }
                }
            }),
        ];
        // 16 point lights in sorted entity ID order: 00..07 green on left, 08..15 red on right.
        for i in 0..16u32 {
            let x = -15.0 + (i as f32) * 2.0;
            let color = if i < 8 { "#22c55e" } else { "#ef4444" };
            entities.push(serde_json::json!({
                "id": format!("light_{i:02}"),
                "name": format!("Light{i:02}"),
                "transform": { "position": [x, 1.6, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "light": { "kind": "point", "color": color, "intensity": 10.0, "range": 5.5, "castShadow": false }
                }
            }));
        }

        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "Deferred16LightsTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#05070c",
                    "ambientColor": "#1e293b",
                    "ambientIntensity": 0.02,
                    "shadows": { "enabled": false },
                    "deferred": { "enabled": deferred_on, "maxLights": 64 },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.1,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": false }
                    }
                }
            },
            "entities": entities
        });
        parse_scene_json(&json.to_string()).expect("parse 16-light scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 8.5, 22.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(55.0),
        ortho_size: None,
    };

    let img_fwd = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(false), None, 1),
        320,
        160,
        cam.clone(),
    );
    let img_def = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(true), None, 1),
        320,
        160,
        cam,
    );

    let left_fwd = avg_rgb_rect(&img_fwd, 40, 72, 130, 88);
    let right_fwd = avg_rgb_rect(&img_fwd, 190, 72, 285, 88);
    let left_def = avg_rgb_rect(&img_def, 40, 72, 130, 88);
    let right_def = avg_rgb_rect(&img_def, 190, 72, 285, 88);

    assert!(
        left_fwd[1] > 50.0 && left_def[1] > 50.0,
        "left green lights 0..7 should illuminate floor: fwd={left_fwd:?}, def={left_def:?}"
    );
    assert!(
        right_fwd[0] < 25.0,
        "forward path should cap at 8 lights (leaving right side dark): right_fwd={right_fwd:?}"
    );
    assert!(
        right_def[0] > 80.0 && right_def[0] > right_fwd[0] + 60.0,
        "deferred path should illuminate right side with lights 8..15: right_fwd={right_fwd:?}, right_def={right_def:?}"
    );
}

#[test]
fn virtual_geometry_clusters_cull_frustum_and_switch_lods() {
    let json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "VirtualGeoTest",
            "space": "3d",
            "environment": {
                "skyColor": "#1e293b",
                "ambientColor": "#cbd5e1",
                "ambientIntensity": 0.4,
                "shadows": { "enabled": false },
                "virtualGeometry": {
                    "enabled": true,
                    "clusterSize": 64,
                    "lodBias": 0.0,
                    "errorThresholdPx": 1.5,
                    "frustumCull": true
                },
                "postFx": {
                    "enabled": true,
                    "exposure": 1.0,
                    "vignette": 0.0,
                    "saturation": 1.0,
                    "contrast": 1.0
                }
            }
        },
        "entities": [
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 4.0, 12.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 45.0, "primary": true, "near": 0.1, "far": 400.0 } }
            },
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 10.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#fff7ed", "intensity": 2.2, "castShadow": false } }
            },
            {
                "id": "terrain_main",
                "name": "TerrainMain",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "terrain": { "size": [18.0, 18.0], "width": 48, "depth": 48, "heightScale": 2.4, "seed": 7 }
                }
            },
            {
                "id": "terrain_offscreen",
                "name": "TerrainOffscreen",
                "transform": { "position": [160.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "terrain": { "size": [18.0, 18.0], "width": 48, "depth": 48, "heightScale": 2.4, "seed": 11 }
                }
            }
        ]
    });
    let world = World::from_scene(
        parse_scene_json(&json.to_string()).expect("parse vg scene"),
        None,
        1,
    );
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");

    let img_close = render_checked(
        &mut renderer,
        &world,
        240,
        160,
        CameraOverride {
            eye: [0.0, 4.0, 14.0],
            target: [0.0, 0.5, 0.0],
            fov_deg: Some(45.0),
            ortho_size: None,
        },
    );
    let stats_close = renderer.last_virtual_geo_stats;
    assert!(
        stats_close.total_clusters >= 40,
        "stats_close={stats_close:?}"
    );
    assert!(
        stats_close.visible_clusters > 0,
        "stats_close={stats_close:?}"
    );
    assert!(
        stats_close.culled_clusters >= 20,
        "offscreen terrain should cull: {stats_close:?}"
    );
    assert!(
        luma_stddev_rect(&img_close, 20, 40, 220, 140) > 4.0,
        "clustered terrain should render visibly"
    );

    let _img_far = render_checked(
        &mut renderer,
        &world,
        240,
        160,
        CameraOverride {
            eye: [0.0, 50.0, 180.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: Some(45.0),
            ortho_size: None,
        },
    );
    let stats_far = renderer.last_virtual_geo_stats;
    assert!(
        stats_far.lod1_clusters + stats_far.lod2_clusters > 0,
        "far view should promote clusters to LOD1/LOD2: {stats_far:?}"
    );
    assert!(
        stats_far.triangles_submitted < stats_close.triangles_submitted,
        "far clustered view should submit fewer triangles than close view: close={stats_close:?}, far={stats_far:?}"
    );
}

#[test]
fn rtgi_bounces_colored_light_into_shadowed_cornell_corner() {
    let make_scene = |gi_on: bool| -> SceneDocument {
        // Point spot shines strongly onto the bright red -X wall at x = -3.6; the white receiver
        // wall at x = -0.3 faces -X directly toward the red wall and sits behind the spot light so
        // it receives ZERO direct illumination — any warm red glow must arrive via RT GI bounce.
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "CornellRtGiTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#05070a",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 0.02,
                    "shadows": { "enabled": false },
                    "deferred": { "enabled": true, "maxLights": 16 },
                    "gi": {
                        "enabled": gi_on,
                        "intensity": 2.2,
                        "maxDistance": 12.0,
                        "raysPerPixel": 8,
                        "bounces": 2,
                        "voxelResolution": 32
                    },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.15,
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
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [-2.8, 2.0, 4.6], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.1, "far": 60.0 } }
                },
                {
                    "id": "key_red_wall",
                    "name": "KeySpot",
                    // Rotate -Z forward vector by +90 deg around Y -> points along -X toward red wall.
                    "transform": { "position": [-1.2, 2.0, 0.0], "rotation": [0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "light": { "kind": "spot", "color": "#fff8ee", "intensity": 24.0, "range": 10.0, "angleDeg": 45.0, "castShadow": false }
                    }
                },
                {
                    "id": "red_wall",
                    "name": "RedWall",
                    "transform": { "position": [-3.6, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.5, 4.2, 6.0] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#ff1e1e", "metallic": 0.0, "roughness": 0.85, "castShadow": false, "receiveShadow": false }
                    }
                },
                {
                    "id": "white_receiver",
                    "name": "WhiteReceiver",
                    "transform": { "position": [-0.3, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.6, 3.6, 4.4] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#f8fafc", "metallic": 0.0, "roughness": 0.85, "castShadow": false, "receiveShadow": false }
                    }
                },
                {
                    "id": "floor",
                    "name": "Floor",
                    "transform": { "position": [-2.0, -0.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [4.6, 0.4, 6.0] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#e2e8f0", "metallic": 0.0, "roughness": 0.9, "castShadow": false, "receiveShadow": false }
                    }
                },
                {
                    "id": "ceiling",
                    "name": "Ceiling",
                    "transform": { "position": [-2.0, 4.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [4.6, 0.4, 6.0] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#e2e8f0", "metallic": 0.0, "roughness": 0.9, "castShadow": false, "receiveShadow": false }
                    }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse cornell rtgi scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam = CameraOverride {
        eye: [-2.8, 2.0, 4.8],
        target: [-0.4, 2.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let img_off = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(false), None, 1),
        240,
        160,
        cam.clone(),
    );
    let img_gi = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(true), None, 1),
        240,
        160,
        cam,
    );

    let recv_off = avg_rgb_rect(&img_off, 100, 60, 150, 100);
    let recv_gi = avg_rgb_rect(&img_gi, 100, 60, 150, 100);
    let warmth_off = recv_off[0] - recv_off[2];
    let warmth_gi = recv_gi[0] - recv_gi[2];

    assert!(
        recv_gi[0] > recv_off[0] + 15.0 && warmth_gi > warmth_off + 12.0,
        "RT GI should bounce red light onto shadowed white receiver: off={recv_off:?}, gi={recv_gi:?}"
    );
}

#[test]
fn volumetric_clouds_render_lit_sky_layer_without_corrupting_normal_buffer() {
    let make_scene = |clouds_on: bool, ssao_on: bool| -> SceneDocument {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "VolumetricCloudsTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#3b82f6",
                    "ambientColor": "#93c5fd",
                    "ambientIntensity": 0.4,
                    "shadows": { "enabled": false },
                    "ibl": {
                        "enabled": true,
                        "preset": "procedural_sky",
                        "intensity": 1.0,
                        "skybox": true,
                        "resolution": 64
                    },
                    "clouds": {
                        "enabled": clouds_on,
                        "coverage": 0.65,
                        "density": 1.15,
                        "altitude": 120.0,
                        "thickness": 65.0,
                        "windSpeed": 4.0,
                        "windDir": [1.0, 0.3],
                        "steps": 32,
                        "sunScattering": 0.85
                    },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": ssao_on, "intensity": 1.5, "radius": 1.0, "samples": 16 },
                        "ssr": { "enabled": false }
                    }
                }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 60.0, "primary": true, "near": 0.1, "far": 500.0 } }
                },
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [0.0, 10.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#fff7ed", "intensity": 2.6, "castShadow": false } }
                },
                {
                    "id": "ground",
                    "name": "Ground",
                    "transform": { "position": [0.0, -3.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [40.0, 0.4, 40.0] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#475569", "castShadow": false, "receiveShadow": false } }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse clouds scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 2.0, 0.0],
        target: [0.0, 10.0, -20.0],
        fov_deg: Some(60.0),
        ortho_size: None,
    };

    let img_sky = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(false, false), None, 1),
        256,
        160,
        cam.clone(),
    );
    let img_clouds = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(true, false), None, 1),
        256,
        160,
        cam.clone(),
    );
    let img_clouds_ssao = render_checked(
        &mut renderer,
        &World::from_scene(make_scene(true, true), None, 1),
        256,
        160,
        cam,
    );

    let mut diff_sum = 0.0_f64;
    let mut ssao_diff = 0.0_f64;
    let mut px_count = 0u64;
    for y in 0..100 {
        for x in 0..256 {
            let a = img_sky.get_pixel(x, y).0;
            let b = img_clouds.get_pixel(x, y).0;
            let c = img_clouds_ssao.get_pixel(x, y).0;
            diff_sum += (pixel_luma(a) - pixel_luma(b)).abs() as f64;
            ssao_diff += (pixel_luma(b) - pixel_luma(c)).abs() as f64;
            px_count += 1;
        }
    }
    let mean_diff = (diff_sum / px_count as f64) as f32;
    let mean_ssao_diff = (ssao_diff / px_count as f64) as f32;
    let cloud_var = luma_stddev_rect(&img_clouds, 0, 0, 255, 100);

    assert!(
        mean_diff > 4.0 && cloud_var > 4.0,
        "volumetric clouds should visibly paint lit silhouettes over sky: mean_diff={mean_diff}, cloud_var={cloud_var}"
    );
    assert!(
        mean_ssao_diff < 1.0,
        "clouds must leave sky normal buffer clear so SSAO skips sky/clouds: mean_ssao_diff={mean_ssao_diff}"
    );
}

#[test]
fn ocean_gerstner_waves_show_depth_absorption_and_shoreline_foam() {
    let json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "OceanCoastalTest",
            "space": "3d",
            "environment": {
                "skyColor": "#38bdf8",
                "ambientColor": "#bae6fd",
                "ambientIntensity": 0.45,
                "shadows": { "enabled": true, "resolution": 512, "cascades": 2 },
                "ibl": {
                    "enabled": true,
                    "preset": "procedural_sky",
                    "intensity": 1.0,
                    "skybox": true,
                    "resolution": 64
                },
                "ocean": {
                    "enabled": true,
                    "waterLevel": 0.0,
                    "extent": 120.0,
                    "waveAmplitude": 0.45,
                    "waveFrequency": 0.25,
                    "choppiness": 0.65,
                    "windSpeed": 1.2,
                    "deepColor": "#062844",
                    "shallowColor": "#188996",
                    "foamStrength": 0.9,
                    "absorption": 0.45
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
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 12.0, 22.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.2, "far": 300.0 } }
            },
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 20.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#fff7ed", "intensity": 2.8, "castShadow": true } }
            },
            {
                "id": "island",
                "name": "IslandRock",
                // Wide gentle dome rising through y = 0 produces a broad turquoise shallows + foam ring.
                "transform": { "position": [0.0, -1.6, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [13.0, 5.2, 13.0] },
                "components": {
                    "mesh": { "asset": "builtin:sphere", "color": "#d6b88a", "metallic": 0.0, "roughness": 0.9, "castShadow": true, "receiveShadow": true }
                }
            }
        ]
    });
    let world = World::from_scene(
        parse_scene_json(&json.to_string()).expect("parse ocean scene"),
        None,
        1,
    );
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");

    let img = render_checked(
        &mut renderer,
        &world,
        320,
        200,
        CameraOverride {
            eye: [0.0, 12.0, 22.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: Some(50.0),
            ortho_size: None,
        },
    );

    let deep_rgb = avg_rgb_rect(&img, 10, 120, 48, 175);
    let shore_ring = avg_rgb_rect(&img, 88, 118, 116, 148);
    let deep_luma = 0.2126 * deep_rgb[0] + 0.7152 * deep_rgb[1] + 0.0722 * deep_rgb[2];
    let shore_luma = 0.2126 * shore_ring[0] + 0.7152 * shore_ring[1] + 0.0722 * shore_ring[2];
    let water_var = luma_stddev_rect(&img, 0, 90, 75, 190);

    assert!(
        deep_rgb[2] > deep_rgb[0],
        "deep open ocean should stay blue-dominant: deep={deep_rgb:?}"
    );
    assert!(
        shore_luma > deep_luma + 8.0,
        "shallows/shoreline foam around island should read brighter than deep open water: deep={deep_rgb:?} ({deep_luma}), shore={shore_ring:?} ({shore_luma})"
    );
    assert!(
        water_var > 2.0,
        "ocean waves should show specular/ripple variation: var={water_var}"
    );
}

#[test]
fn hd_tier_all_five_pillars_render_together_without_dx12_hazards() {
    let mut entities = vec![
        serde_json::json!({
            "id": "cam",
            "name": "Cam",
            "transform": { "position": [0.0, 10.0, 24.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
            "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 52.0, "primary": true, "near": 0.2, "far": 400.0 } }
        }),
        serde_json::json!({
            "id": "sun",
            "name": "Sun",
            "transform": { "position": [0.0, 24.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
            "components": { "light": { "kind": "directional", "color": "#fff7ed", "intensity": 2.4, "castShadow": true } }
        }),
        serde_json::json!({
            "id": "island_terrain",
            "name": "IslandTerrain",
            "transform": { "position": [0.0, -0.8, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
            "components": {
                "terrain": { "size": [22.0, 22.0], "width": 40, "depth": 40, "heightScale": 4.2, "seed": 42 }
            }
        }),
        serde_json::json!({
            "id": "beacon",
            "name": "Beacon",
            "transform": { "position": [0.0, 4.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.6, 3.6, 1.6] },
            "components": {
                "mesh": { "asset": "builtin:box", "color": "#f8fafc", "metallic": 0.25, "roughness": 0.2, "emissive": "#fbbf24", "emissiveStrength": 1.6, "castShadow": true, "receiveShadow": true }
            }
        }),
        serde_json::json!({
            "id": "red_shrine",
            "name": "RedShrine",
            "transform": { "position": [-3.0, 2.2, 1.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.8, 2.4, 1.8] },
            "components": {
                "mesh": { "asset": "builtin:box", "color": "#dc2626", "metallic": 0.0, "roughness": 0.7, "castShadow": true, "receiveShadow": true }
            }
        }),
        serde_json::json!({
            "id": "marker_sprite",
            "name": "MarkerSprite",
            "transform": { "position": [2.2, 4.6, 1.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
            "components": {
                "sprite": { "size": [1.4, 1.4], "color": "#38bdf8", "opacity": 0.75, "visible": true, "anchor": [0.5, 0.5], "sortLayer": 1, "order": 0 }
            }
        }),
    ];
    for i in 0..10u32 {
        let ang = (i as f32) * std::f32::consts::TAU / 10.0;
        let color = if i % 2 == 0 { "#fb923c" } else { "#38bdf8" };
        entities.push(serde_json::json!({
            "id": format!("torch_{i:02}"),
            "name": format!("Torch{i:02}"),
            "transform": { "position": [ang.cos() * 5.0, 2.6, ang.sin() * 5.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
            "components": {
                "light": { "kind": "point", "color": color, "intensity": 6.0, "range": 10.0, "castShadow": false }
            }
        }));
    }

    let json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "HdShowcaseAllFive",
            "space": "3d",
            "environment": {
                "skyColor": "#38bdf8",
                "ambientColor": "#94a3b8",
                "ambientIntensity": 0.25,
                "fog": { "color": "#7dd3fc", "density": 0.008 },
                "shadows": { "enabled": true, "resolution": 512, "cascades": 3 },
                "ibl": { "enabled": true, "preset": "procedural_sky", "intensity": 0.9, "skybox": true, "resolution": 64 },
                "deferred": { "enabled": true, "maxLights": 64 },
                "virtualGeometry": { "enabled": true, "clusterSize": 64, "lodBias": 0.0, "errorThresholdPx": 1.5, "frustumCull": true },
                "gi": { "enabled": true, "intensity": 1.1, "maxDistance": 18.0, "raysPerPixel": 4, "bounces": 2, "voxelResolution": 32 },
                "clouds": { "enabled": true, "coverage": 0.55, "density": 0.9, "altitude": 120.0, "thickness": 60.0, "steps": 24, "sunScattering": 0.75 },
                "ocean": { "enabled": true, "waterLevel": 0.0, "extent": 140.0, "waveAmplitude": 0.4, "foamStrength": 0.85, "absorption": 0.4 },
                "postFx": {
                    "enabled": true,
                    "exposure": 1.05,
                    "vignette": 0.12,
                    "saturation": 1.05,
                    "contrast": 1.02,
                    "bloom": { "enabled": true, "threshold": 1.0, "intensity": 0.35 },
                    "ssao": { "enabled": true, "intensity": 0.9, "radius": 0.8, "samples": 12 },
                    "ssr": { "enabled": true, "intensity": 0.55, "maxSteps": 24 }
                }
            }
        },
        "entities": entities
    });

    let mut world = World::from_scene(
        parse_scene_json(&json.to_string()).expect("parse all-5 scene"),
        None,
        1,
    );
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 9.0, 22.0],
        target: [0.0, 1.8, 0.0],
        fov_deg: Some(52.0),
        ortho_size: None,
    };

    let img1 = render_checked(&mut renderer, &world, 320, 180, cam.clone());
    assert!(renderer.last_virtual_geo_stats.visible_clusters > 0);
    world.clock.sim_time += 0.5;
    let img2 = render_checked(&mut renderer, &world, 320, 180, cam);

    assert!(
        luma_stddev_rect(&img1, 0, 0, 319, 179) > 12.0,
        "combined showcase frame should have rich tonal contrast"
    );
    assert!(
        luma_stddev_rect(&img2, 0, 0, 319, 179) > 12.0,
        "second frame with advancing ocean/cloud time should remain valid"
    );
}
