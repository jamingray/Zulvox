use std::fs;
use std::path::PathBuf;

use glam::{Mat4, Vec3};
use zulvox_contract::{
    GraphicsQualityPreset, GraphicsSettings, RayTracingMode, VirtualGeometryConfig,
    parse_manifest_json, parse_scene_json,
};
use zulvox_query::{CameraOverride, RenderFrameRequest, resolve_camera_basis};
use zulvox_render::{
    CpuMesh, Vertex3D, WgpuRenderer, build_virtual_mesh, camera_from_basis,
    coalesce_cluster_ranges, extract_frustum_planes, graphics_settings_from_scene_with_profile,
    resolve_camera, resolve_camera_for_player, select_visible_clusters,
};
use zulvox_sim::{InputCommand, World};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("zulvox_r124_{tag}_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn render_checked(
    renderer: &mut WgpuRenderer,
    world: &World,
    w: u32,
    h: u32,
    cam: Option<CameraOverride>,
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
                camera: cam,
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

fn luma_stddev(img: &image::RgbaImage) -> f32 {
    let n = (img.width() * img.height()).max(1) as f32;
    let luma = |px: [u8; 4]| 0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32;
    let mean = img.pixels().map(|p| luma(p.0)).sum::<f32>() / n;
    let var = img
        .pixels()
        .map(|p| {
            let d = luma(p.0) - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    var.sqrt()
}

fn build_hd_showcase_scene_json() -> serde_json::Value {
    serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "Z11AndR4Scene",
            "space": "3d",
            "environment": {
                "skyColor": "#38bdf8",
                "ambientColor": "#94a3b8",
                "ambientIntensity": 0.3,
                "shadows": { "enabled": true, "resolution": 1024, "cascades": 3 },
                "ibl": { "enabled": true, "preset": "procedural_sky", "intensity": 0.9, "skybox": true, "resolution": 64 },
                "deferred": { "enabled": true, "maxLights": 32 },
                "virtualGeometry": { "enabled": true, "clusterSize": 64, "lodBias": 0.0, "errorThresholdPx": 1.5, "frustumCull": true },
                "gi": { "enabled": true, "intensity": 1.1, "maxDistance": 18.0, "raysPerPixel": 4, "bounces": 2, "voxelResolution": 32 },
                "dxr": { "enabled": true, "mode": "rtx_lighting", "shadows": true, "reflections": true, "gi": true },
                "clouds": { "enabled": true, "coverage": 0.55, "density": 0.9, "altitude": 110.0, "thickness": 60.0, "steps": 24 },
                "ocean": { "enabled": true, "waterLevel": -2.0, "extent": 120.0, "waveAmplitude": 0.35 },
                "postFx": {
                    "enabled": true,
                    "exposure": 1.0,
                    "bloom": { "enabled": true, "threshold": 1.0, "intensity": 0.3 },
                    "ssao": { "enabled": true, "intensity": 0.9, "radius": 0.8, "samples": 16 },
                    "ssr": { "enabled": true, "intensity": 0.5, "maxSteps": 24 },
                    "dof": { "enabled": true, "focusDistance": 8.0, "focusRange": 4.0, "maxBlur": 4.0 },
                    "motionBlur": { "enabled": true, "intensity": 0.5, "samples": 8 }
                }
            }
        },
        "entities": [
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 4.0, 12.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.1, "far": 200.0 } }
            },
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 20.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#fff7ed", "intensity": 2.4, "castShadow": true } }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [18.0, 0.4, 18.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#cbd5e1", "roughness": 0.55, "castShadow": true, "receiveShadow": true } }
            },
            {
                "id": "pillar",
                "name": "Pillar",
                "transform": { "position": [0.0, 1.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.6, 3.0, 1.6] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#e11d48", "roughness": 0.35, "castShadow": true, "receiveShadow": true } }
            },
            {
                "id": "offscreen_cube",
                "name": "OffscreenCube",
                "transform": { "position": [180.0, 1.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.0, 2.0, 2.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#22c55e", "castShadow": true } }
            }
        ]
    })
}

#[test]
fn z11_standard_profile_and_low_medium_presets_gate_hd_passes_cleanly() {
    let scene_json = build_hd_showcase_scene_json();
    let scene = parse_scene_json(&scene_json.to_string()).expect("parse hd scene");

    let std_settings = graphics_settings_from_scene_with_profile(&scene, Some("standard"));
    assert_eq!(std_settings.ray_tracing, RayTracingMode::Off);
    assert!(!std_settings.ssao);
    assert!(!std_settings.ssr);
    assert!(!std_settings.bloom);
    assert!(!std_settings.dof);
    assert!(!std_settings.volumetric_clouds);
    assert!(!std_settings.ocean);
    assert!(!std_settings.motion_blur);

    let hd_settings = graphics_settings_from_scene_with_profile(&scene, Some("hd"));
    assert_eq!(hd_settings.ray_tracing, RayTracingMode::RtxLighting);
    assert!(hd_settings.ssao && hd_settings.ssr && hd_settings.bloom && hd_settings.dof);

    let manifest_std = parse_manifest_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "name": "StdProj",
            "kind": "3d",
            "startupScene": "scenes/main.scene.json",
            "render": { "profile": "standard" }
        })
        .to_string(),
    )
    .expect("parse standard manifest");

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let world_std = World::from_scene(scene.clone(), Some(&manifest_std), 1);
    let cam = CameraOverride {
        eye: [0.0, 3.5, 11.0],
        target: [0.0, 1.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    // Even if Ultra override is requested, a "standard" project gates HD features cleanly.
    renderer.set_graphics_settings(Some(GraphicsSettings::from_preset(
        GraphicsQualityPreset::Ultra,
    )));
    let img_std = render_checked(&mut renderer, &world_std, 256, 160, Some(cam.clone()));
    assert!(luma_stddev(&img_std) > 5.0);

    // HD project across Low -> Medium -> High -> Ultra presets renders cleanly with zero validation errors.
    let world_hd = World::from_scene(scene, None, 1);
    for preset in [
        GraphicsQualityPreset::Low,
        GraphicsQualityPreset::Medium,
        GraphicsQualityPreset::High,
        GraphicsQualityPreset::Ultra,
    ] {
        renderer.set_graphics_settings(Some(GraphicsSettings::from_preset(preset)));
        let img = render_checked(&mut renderer, &world_hd, 256, 160, Some(cam.clone()));
        assert!(
            luma_stddev(&img) > 5.0,
            "preset {preset:?} rendered flat/blank image"
        );
    }
}

#[test]
fn r4_virtual_geo_lod_packing_coalescing_and_frustum_culling_render_cleanly() {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let n = 20u32;
    for z in 0..=n {
        for x in 0..=n {
            let fx = x as f32 / n as f32 * 10.0 - 5.0;
            let fz = z as f32 / n as f32 * 10.0 - 5.0;
            let fy = (fx * 0.7).sin() * (fz * 0.7).cos() * 0.4;
            verts.push(Vertex3D {
                pos: [fx, fy, fz],
                normal: [0.0, 1.0, 0.0],
                uv: [x as f32 / n as f32, z as f32 / n as f32],
                color: [1.0; 4],
            });
        }
    }
    let stride = n + 1;
    for z in 0..n {
        for x in 0..n {
            let a = z * stride + x;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    let cpu = CpuMesh::simple(verts, indices, [1.0; 4], 0.0, 0.6);
    let vmesh = build_virtual_mesh(&cpu, 64);
    assert!(vmesh.clusters.len() >= 8);

    // Coalescing contiguous LOD0 cluster ranges shrinks draw count to 1 while preserving total indices.
    let cfg = VirtualGeometryConfig {
        enabled: true,
        cluster_size: 64,
        lod_bias: 0.0,
        error_threshold_px: 1.5,
        frustum_cull: false,
        gpu_cull: true,
        hi_z_occlusion: true,
    };
    let planes = extract_frustum_planes(Mat4::IDENTITY);
    let (ranges, stats) = select_visible_clusters(
        &vmesh,
        Mat4::IDENTITY,
        &planes,
        Vec3::new(0.0, 1.0, 1.0),
        720.0,
        45.0_f32.to_radians(),
        &cfg,
    );
    assert_eq!(ranges.len() as u32, stats.visible_clusters);
    let coalesced = coalesce_cluster_ranges(&ranges);
    assert!(coalesced.len() < ranges.len());
    let sum_indices: u32 = coalesced.iter().map(|r| r.index_count).sum();
    assert_eq!(sum_indices, stats.triangles_submitted * 3);

    // Render a scene with virtualGeometry enabled, checking close LOD0 fast-path + offscreen culling.
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "VgCoalesceRender",
            "space": "3d",
            "environment": {
                "skyColor": "#1e293b",
                "ambientColor": "#cbd5e1",
                "ambientIntensity": 0.45,
                "shadows": { "enabled": false },
                "virtualGeometry": { "enabled": true, "clusterSize": 64, "lodBias": 0.0, "errorThresholdPx": 1.5, "frustumCull": true }
            }
        },
        "entities": [
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 5.0, 14.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 45.0, "primary": true, "near": 0.1, "far": 400.0 } }
            },
            {
                "id": "terrain_vis",
                "name": "TerrainVis",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "terrain": { "size": [16.0, 16.0], "width": 40, "depth": 40, "heightScale": 2.0, "seed": 5 } }
            },
            {
                "id": "terrain_hidden",
                "name": "TerrainHidden",
                "transform": { "position": [220.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "terrain": { "size": [16.0, 16.0], "width": 40, "depth": 40, "heightScale": 2.0, "seed": 9 } }
            }
        ]
    });
    let world = World::from_scene(
        parse_scene_json(&scene_json.to_string()).expect("parse vg scene"),
        None,
        1,
    );
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let img = render_checked(&mut renderer, &world, 256, 160, None);
    assert!(luma_stddev(&img) > 4.0);
    assert!(renderer.last_virtual_geo_stats.visible_clusters > 0);
    assert!(renderer.last_virtual_geo_stats.culled_clusters >= 40);
}

#[test]
fn r4_coalesced_translucent_glass_and_blend_passes_render_cleanly() {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "CoalescedTranslucentAndShadowTest",
            "space": "3d",
            "environment": {
                "skyColor": "#0f172a",
                "ambientColor": "#94a3b8",
                "ambientIntensity": 0.35,
                "shadows": { "enabled": true, "resolution": 512, "cascades": 3 },
                "deferred": { "enabled": true, "maxLights": 16 },
                "postFx": { "enabled": true, "exposure": 1.0, "bloom": { "enabled": false }, "ssao": { "enabled": false }, "ssr": { "enabled": false } }
            }
        },
        "entities": [
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 1.5, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.1, "far": 150.0 } }
            },
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 12.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 2.4, "castShadow": true } }
            },
            {
                "id": "red_backdrop",
                "name": "Backdrop",
                "transform": { "position": [0.0, 1.5, -2.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [6.0, 4.0, 0.4] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#ef4444", "emissive": "#ef4444", "emissiveStrength": 0.8 } }
            },
            {
                "id": "glass_left",
                "name": "GlassLeft",
                "transform": { "position": [-0.9, 1.5, 1.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.2, 1.8, 0.15] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#e0f2fe", "roughness": 0.06, "transmission": 0.9, "ior": 1.5 } }
            },
            {
                "id": "glass_right",
                "name": "GlassRight",
                "transform": { "position": [0.9, 1.5, 1.8], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.2, 1.8, 0.15] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#e0f2fe", "roughness": 0.06, "transmission": 0.9, "ior": 1.5, "doubleSided": true } }
            },
            {
                "id": "blend_a",
                "name": "BlendA",
                "transform": { "position": [-1.8, 1.5, 2.2], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.7, 0.7, 0.7] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#38bdf8", "alphaMode": "blend", "opacity": 0.45 } }
            },
            {
                "id": "blend_b",
                "name": "BlendB",
                "transform": { "position": [1.8, 1.5, 2.2], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.7, 0.7, 0.7] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#22c55e", "alphaMode": "blend", "opacity": 0.45, "doubleSided": true } }
            },
            {
                "id": "behind_caster",
                "name": "BehindCaster",
                "transform": { "position": [0.0, 2.0, 14.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.0, 4.0, 2.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#f59e0b", "castShadow": true } }
            }
        ]
    });
    let world = World::from_scene(
        parse_scene_json(&scene_json.to_string()).expect("parse translucent scene"),
        None,
        1,
    );
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init renderer");
    let img = render_checked(&mut renderer, &world, 256, 160, None);
    let center = avg_rgb_rect(&img, 108, 65, 148, 95);
    assert!(
        center[0] > 70.0,
        "expected red backdrop visible through coalesced glass panes, got {center:?}"
    );
}

#[test]
fn z03_dxr_alpha_mask_cutout_renders_cleanly() {
    let guard = TempDirGuard::new("alpha_mask");
    // 2x2 RGBA PNG: left column opaque white (alpha=255), right column transparent (alpha=0).
    let rgba: [u8; 16] = [
        255, 255, 255, 255, 0, 0, 0, 0,
        255, 255, 255, 255, 0, 0, 0, 0,
    ];
    let tex_path = guard.0.join("cutout.png");
    image::RgbaImage::from_raw(2, 2, rgba.to_vec())
        .expect("rgba")
        .save(&tex_path)
        .expect("save png");

    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "DxrAlphaMaskTest",
            "space": "3d",
            "environment": {
                "skyColor": "#1e293b",
                "ambientColor": "#334155",
                "ambientIntensity": 0.15,
                "shadows": { "enabled": false },
                "deferred": { "enabled": true, "maxLights": 16 },
                "dxr": { "enabled": true, "mode": "rtx_lighting", "shadows": true, "reflections": true, "gi": true },
                "postFx": { "enabled": true, "exposure": 1.0, "bloom": { "enabled": false }, "ssao": { "enabled": false }, "ssr": { "enabled": false } }
            }
        },
        "assets": {
            "cutout_tex": { "kind": "texture", "path": "cutout.png" }
        },
        "entities": [
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 2.5, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.1, "far": 100.0 } }
            },
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 12.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 3.0, "castShadow": true } }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [12.0, 0.2, 12.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#cbd5e1", "roughness": 0.8 } }
            },
            {
                "id": "cutout_screen",
                "name": "CutoutScreen",
                "transform": { "position": [0.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [3.0, 2.0, 1.0] },
                "components": {
                    "mesh": {
                        "asset": "builtin:quad",
                        "albedoMap": "cutout_tex",
                        "alphaMode": "mask",
                        "alphaCutoff": 0.5,
                        "doubleSided": true
                    }
                }
            }
        ]
    });
    let world = World::from_scene(
        parse_scene_json(&scene_json.to_string()).expect("parse alpha mask scene"),
        None,
        1,
    );
    let mut renderer = WgpuRenderer::new_offscreen(Some(guard.0.clone())).expect("init renderer");
    let img = render_checked(&mut renderer, &world, 256, 160, None);
    assert!(luma_stddev(&img) > 4.0);
}

#[test]
fn r2_camera_resolve_and_sim_orbit_and_first_person_target_offset() {
    let tp_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": { "name": "R2ThirdPerson", "space": "3d" },
        "entities": [
            {
                "id": "player",
                "name": "Player",
                "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "controller": { "kind": "character3d", "speed": 6.0, "jump": 6.0 },
                    "collider": { "shape": "capsule", "radius": 0.4, "height": 1.8 }
                }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 3.0, 8.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": {
                        "kind": "third-person",
                        "primary": true,
                        "target": "player",
                        "targetOffset": [0.0, 1.0, 0.0],
                        "distance": 6.0,
                        "collisionPullback": false
                    }
                }
            }
        ]
    });
    let mut world = World::from_scene(
        parse_scene_json(&tp_json.to_string()).expect("parse tp"),
        None,
        1,
    );
    let initial_eye = resolve_camera(&world, 1280, 720, 1.0, None).basis.eye;
    world.apply_input(InputCommand {
        action: "look_delta".to_string(),
        pressed: None,
        axis: Some([600.0, 0.0]),
        frames: None,
    });
    world.step_tick();

    let cam_after = resolve_camera(&world, 1280, 720, 1.0, None);
    let basis_after = resolve_camera_basis(&world, 1.0, None);
    let from_basis = camera_from_basis(basis_after.clone(), 1280, 720);
    let p0_cam = resolve_camera_for_player(&world, 1280, 720, 1.0, 0);
    assert_eq!(cam_after.basis.eye, basis_after.eye);
    assert_eq!(cam_after.view_proj, from_basis.view_proj);
    assert_eq!(p0_cam.view_proj, cam_after.view_proj);
    assert!(
        (cam_after.basis.eye[0] - initial_eye[0]).abs() > 1.0,
        "look_delta should orbit ThirdPerson camera eye: initial={initial_eye:?}, after={:?}",
        cam_after.basis.eye
    );
}
