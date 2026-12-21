use std::collections::BTreeMap;

use zulvox_contract::{
    GraphicsQualityPreset, GraphicsSettings, LowLatencyMode, PresentMode, RayTracingMode,
    SettingsDocument, UpscalerMode, UpscalerQuality, parse_scene_json,
};
use zulvox_query::{CameraOverride, RenderFrameRequest};
use zulvox_render::{
    GraphicsOverlayState, NvidiaProbeReport, OverlayKey, OverlayOutcome, WgpuRenderer,
    apply_graphics_overlay_action, apply_graphics_overlay_key, build_settings_overlay_doc,
    halton_jitter_ndc, load_project_settings, resolve_capabilities, save_project_settings,
};
use zulvox_sim::World;
use zulvox_ui::layout_ui;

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

fn mean_abs_rgb_diff(a: &image::RgbaImage, b: &image::RgbaImage) -> f32 {
    assert_eq!(a.dimensions(), b.dimensions());
    let mut sum = 0.0_f64;
    let n = (a.width() * a.height() * 3) as f64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            sum += (pa.0[c] as f64 - pb.0[c] as f64).abs();
        }
    }
    (sum / n.max(1.0)) as f32
}

fn luma_stddev(img: &image::RgbaImage) -> f32 {
    let n = (img.width() * img.height()).max(1) as f32;
    let mean = img.pixels().map(|p| pixel_luma(p.0)).sum::<f32>() / n;
    let var = img
        .pixels()
        .map(|p| {
            let d = pixel_luma(p.0) - mean;
            d * d
        })
        .sum::<f32>()
        / n;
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
fn dxr_capabilities_and_nvidia_probe_report_valid_hardware() {
    let renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let probe = renderer.nvidia_probe();
    let caps = renderer.graphics_capabilities();
    println!(
        "ADAPTER='{}' BACKEND='{}' VENDOR='{}' (0x{:04X}) IS_NVIDIA={} DXR={} SL={} DLSS_SR={} DLSS_RR={} DLSS_FG={} REFLEX={}",
        probe.adapter_name,
        probe.backend_name,
        probe.vendor_name,
        probe.vendor_id,
        probe.is_nvidia,
        renderer.dxr_supported(),
        probe.streamline_interposer,
        probe.dlss_sr,
        probe.dlss_rr,
        probe.dlss_fg,
        probe.reflex_sdk,
    );
    assert!(!caps.adapter.is_empty());
    assert!(!caps.backend.is_empty());
    assert!(!caps.vendor_name.is_empty());

    // Verify honest fallback strings when DLLs and DXR are unavailable.
    let fake_probe = NvidiaProbeReport {
        adapter_name: "Test GPU".to_string(),
        backend_name: "Dx12".to_string(),
        vendor_id: 0x10DE,
        vendor_name: "NVIDIA".to_string(),
        is_nvidia: true,
        streamline_interposer: false,
        dlss_sr: false,
        dlss_rr: false,
        dlss_fg: false,
        reflex_sdk: false,
    };
    let s = GraphicsSettings {
        upscaler: UpscalerMode::Dlss,
        ray_tracing: RayTracingMode::RtxLighting,
        low_latency: LowLatencyMode::Boost,
        frame_gen: true,
        ..GraphicsSettings::default()
    };
    let fallback_caps = resolve_capabilities(&fake_probe, false, Some(&s), None);
    assert_eq!(fallback_caps.active_upscaler, "TSR (DLSS fallback)");
    assert_eq!(
        fallback_caps.active_ray_tracing,
        "Software Fallback (no DXR 1.1)"
    );
    assert_eq!(
        fallback_caps.active_low_latency,
        "Engine Wait-Idle Pacer (Boost)"
    );
    assert_eq!(
        fallback_caps.active_frame_gen,
        "Off (requires Streamline sl.dlss_g.dll + v1.6 hook)"
    );
    assert!(fallback_caps.notes.len() >= 4);
}

#[test]
fn dxr_offscreen_reflection_shows_behind_camera_emitter() {
    let make_world = |dxr_on: bool| {
        let env_dxr = if dxr_on {
            serde_json::json!({
                "enabled": true,
                "mode": "reflections",
                "shadows": false,
                "reflections": true,
                "gi": false,
                "reflectionMaxRoughness": 0.45,
                "reflectionIntensity": 1.0,
                "maxDistance": 60.0,
                "denoise": true
            })
        } else {
            serde_json::json!({
                "enabled": false,
                "mode": "off"
            })
        };
        let scene_json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "DxrOffscreenReflectionTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#05070c",
                    "ambientColor": "#10141e",
                    "ambientIntensity": 0.08,
                    "shadows": { "enabled": false },
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "bloom": { "enabled": false },
                        "ssao": { "enabled": false },
                        "ssr": { "enabled": true, "intensity": 1.0, "maxRoughness": 0.5 }
                    },
                    "dxr": env_dxr
                }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 2.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 55.0, "primary": true, "near": 0.1, "far": 120.0 } }
                },
                {
                    "id": "mirror_wall",
                    "name": "MirrorWall",
                    "transform": { "position": [0.0, 2.0, -3.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [10.0, 6.0, 0.4] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#c8ccd4", "metallic": 0.94, "roughness": 0.05, "castShadow": false, "receiveShadow": false }
                    }
                },
                {
                    "id": "behind_emitter",
                    "name": "BehindMagentaMonolith",
                    "transform": { "position": [0.0, 2.0, 10.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [14.0, 9.0, 0.8] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#ff00dd", "emissive": "#ff00dd", "emissiveStrength": 4.5, "metallic": 0.0, "roughness": 0.5, "castShadow": false, "receiveShadow": false }
                    }
                }
            ]
        });
        let doc = parse_scene_json(&scene_json.to_string()).expect("parse reflection scene");
        World::from_scene(doc, None, 1)
    };

    let cam = CameraOverride {
        eye: [0.0, 2.0, 4.0],
        target: [0.0, 2.0, -3.0],
        fov_deg: Some(55.0),
        ortho_size: None,
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let img_ssr = render_checked(&mut renderer, &make_world(false), 320, 180, cam.clone());
    let img_dxr = render_checked(&mut renderer, &make_world(true), 320, 180, cam);

    if !renderer.dxr_supported() {
        println!("Skipping magenta reflection assertion: adapter lacks EXPERIMENTAL_RAY_QUERY");
        return;
    }

    let c_ssr = avg_rgb_rect(&img_ssr, 120, 60, 200, 120);
    let c_dxr = avg_rgb_rect(&img_dxr, 120, 60, 200, 120);
    println!("OFFSCREEN_REFL SSR={c_ssr:?} DXR={c_dxr:?}");
    assert!(
        c_dxr[0] > c_dxr[1] + 40.0 && c_dxr[2] > c_dxr[1] + 40.0,
        "expected vivid magenta off-screen reflection on mirror wall via DXR, got DXR={c_dxr:?} vs SSR={c_ssr:?}"
    );
    assert!(
        c_dxr[0] > c_ssr[0] + 40.0 && c_dxr[2] > c_ssr[2] + 40.0,
        "expected DXR reflection to dramatically exceed SSR (monolith is behind camera): DXR={c_dxr:?} SSR={c_ssr:?}"
    );
}

#[test]
fn dxr_rtx_lighting_and_shadows_render_cleanly() {
    let make_world = |mode: Option<&str>| {
        let env_dxr = mode.map(|m| {
            serde_json::json!({
                "enabled": true,
                "mode": m,
                "shadows": true,
                "reflections": m == "rtx_lighting",
                "gi": m == "rtx_lighting",
                "giRaysPerPixel": 4,
                "giIntensity": 1.2,
                "reflectionMaxRoughness": 0.55,
                "reflectionIntensity": 1.0,
                "maxDistance": 50.0,
                "denoise": true
            })
        });
        let mut env = serde_json::json!({
            "skyColor": "#1e293b",
            "ambientColor": "#334155",
            "ambientIntensity": 0.25,
            "shadows": { "enabled": false },
            "postFx": {
                "enabled": true,
                "exposure": 1.1,
                "vignette": 0.0,
                "bloom": { "enabled": false },
                "ssao": { "enabled": false },
                "ssr": { "enabled": false }
            }
        });
        if let Some(d) = env_dxr {
            env["dxr"] = d;
        }
        let scene_json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "DxrRtxLightingTest",
                "space": "3d",
                "environment": env
            },
            "entities": [
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [-8.0, 6.0, 2.0], "rotation": [-0.28, -0.58, -0.22, 0.73], "scale": [1.0, 1.0, 1.0] },
                    "components": { "light": { "kind": "directional", "color": "#fff5e4", "intensity": 2.4, "castShadow": true } }
                },
                {
                    "id": "floor",
                    "name": "Floor",
                    "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [20.0, 0.2, 20.0] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#d4d4d8", "metallic": 0.05, "roughness": 0.55, "castShadow": false, "receiveShadow": false } }
                },
                {
                    "id": "pillar",
                    "name": "Pillar",
                    "transform": { "position": [0.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.2, 4.0, 1.2] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#cbd5e1", "metallic": 0.2, "roughness": 0.4, "castShadow": true, "receiveShadow": false } }
                },
                {
                    "id": "warm_emitter",
                    "name": "WarmWall",
                    "transform": { "position": [-3.0, 1.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.5, 3.0, 4.0] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#ff4411", "emissive": "#ff4411", "emissiveStrength": 3.0, "metallic": 0.0, "roughness": 0.7 } }
                }
            ]
        });
        let doc = parse_scene_json(&scene_json.to_string()).expect("parse rtx scene");
        World::from_scene(doc, None, 1)
    };

    let cam = CameraOverride {
        eye: [5.5, 4.0, 7.0],
        target: [0.0, 1.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let img_off = render_checked(&mut renderer, &make_world(None), 320, 180, cam.clone());
    let img_shad = render_checked(
        &mut renderer,
        &make_world(Some("shadows")),
        320,
        180,
        cam.clone(),
    );
    let img_rtx = render_checked(
        &mut renderer,
        &make_world(Some("rtx_lighting")),
        320,
        180,
        cam,
    );

    if renderer.dxr_supported() {
        let diff_shad = mean_abs_rgb_diff(&img_off, &img_shad);
        let diff_rtx = mean_abs_rgb_diff(&img_off, &img_rtx);
        let mut max_diff = 0i32;
        let mut diff_px = 0usize;
        let mut min_shad_luma = 255.0_f32;
        for (pa, pb) in img_off.pixels().zip(img_shad.pixels()) {
            let d = (0..3)
                .map(|c| (pa.0[c] as i32 - pb.0[c] as i32).abs())
                .max()
                .unwrap();
            if d > 0 {
                diff_px += 1;
                max_diff = max_diff.max(d);
                min_shad_luma = min_shad_luma.min(pixel_luma(pb.0));
            }
        }
        println!(
            "DXR_RTX_DIFF shad={diff_shad:.4} (diff_px={diff_px} max_diff={max_diff} min_shad_luma={min_shad_luma:.1}) rtx={diff_rtx:.2}"
        );
        assert!(
            diff_shad > 1.0,
            "DXR shadows should noticeably alter shadowed scene: diff={diff_shad:.2}"
        );
        assert!(
            diff_rtx > 3.0,
            "DXR RTX lighting should visibly enrich scene: diff={diff_rtx:.2}"
        );
    }
    assert!(luma_stddev(&img_rtx) > 5.0);
}

#[test]
fn dxr_path_tracing_preview_renders_non_black_finite() {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "DxrPathTracingTest",
            "space": "3d",
            "environment": {
                "skyColor": "#3b82f6",
                "ambientColor": "#1e293b",
                "ambientIntensity": 0.35,
                "shadows": { "enabled": false },
                "dxr": {
                    "enabled": true,
                    "mode": "path_tracing",
                    "shadows": true,
                    "reflections": true,
                    "gi": true,
                    "pathTraceBounces": 2,
                    "maxDistance": 50.0,
                    "denoise": true
                },
                "postFx": {
                    "enabled": true,
                    "exposure": 1.15,
                    "vignette": 0.0,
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
                "transform": { "position": [4.0, 10.0, 5.0], "rotation": [-0.4, 0.2, 0.0, 0.89], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#fffbeb", "intensity": 3.0, "castShadow": true } }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [20.0, 0.2, 20.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#94a3b8", "metallic": 0.1, "roughness": 0.5 } }
            },
            {
                "id": "sphere",
                "name": "GoldSphere",
                "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.6, 1.6, 1.6] },
                "components": { "mesh": { "asset": "builtin:sphere", "color": "#f59e0b", "metallic": 0.85, "roughness": 0.15 } }
            },
            {
                "id": "lamp",
                "name": "CyanLamp",
                "transform": { "position": [2.2, 1.0, -1.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.7, 2.0, 0.7] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#22d3ee", "emissive": "#22d3ee", "emissiveStrength": 3.5, "metallic": 0.0, "roughness": 0.4 } }
            }
        ]
    });
    let doc = parse_scene_json(&scene_json.to_string()).expect("parse pt scene");
    let world = World::from_scene(doc, None, 1);
    let cam = CameraOverride {
        eye: [0.0, 3.0, 6.5],
        target: [0.0, 1.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let img1 = render_checked(&mut renderer, &world, 320, 180, cam.clone());
    let img2 = render_checked(&mut renderer, &world, 320, 180, cam);

    let mean_luma = img2.pixels().map(|p| pixel_luma(p.0)).sum::<f32>() / (320.0 * 180.0);
    let std_luma = luma_stddev(&img2);
    println!(
        "PATH_TRACE dxr={} mean_luma={mean_luma:.2} std_luma={std_luma:.2} f1_f2_diff={:.2}",
        renderer.dxr_supported(),
        mean_abs_rgb_diff(&img1, &img2)
    );
    assert!(
        mean_luma > 15.0,
        "expected bright non-black path trace frame, mean_luma={mean_luma:.2}"
    );
    assert!(
        std_luma > 10.0,
        "expected rich shaded path trace image, std_luma={std_luma:.2}"
    );
}

#[test]
fn tsr_upscaler_renders_scaled_and_sharpens_to_native_resolution() {
    let mut distinct = std::collections::HashSet::new();
    for i in 0..16u64 {
        let j = halton_jitter_ndc(i, 640, 360);
        assert!(j[0].abs() <= 1.0 / 640.0 + 1e-6);
        assert!(j[1].abs() <= 1.0 / 360.0 + 1e-6);
        distinct.insert((j[0].to_bits(), j[1].to_bits()));
    }
    assert_eq!(distinct.len(), 16, "expected 16 distinct Halton phases");

    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "TsrTest",
            "space": "3d",
            "environment": {
                "skyColor": "#1e3a8a",
                "ambientColor": "#94a3b8",
                "ambientIntensity": 0.45
            }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [4.0, 8.0, 5.0], "rotation": [-0.35, 0.2, 0.0, 0.9], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#fffbeb", "intensity": 2.2, "castShadow": true } }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [16.0, 0.2, 16.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#e2e8f0", "metallic": 0.0, "roughness": 0.6 } }
            },
            {
                "id": "cube",
                "name": "Cube",
                "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.35, 0.0, 0.93], "scale": [1.6, 1.6, 1.6] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#ef4444", "metallic": 0.3, "roughness": 0.3 } }
            }
        ]
    });
    let doc = parse_scene_json(&scene_json.to_string()).expect("parse tsr scene");
    let world = World::from_scene(doc, None, 1);
    let cam = CameraOverride {
        eye: [0.0, 3.2, 6.5],
        target: [0.0, 0.9, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let mut gfx = GraphicsSettings::from_preset(GraphicsQualityPreset::High);
    gfx.upscaler = UpscalerMode::Tsr;
    gfx.upscaler_quality = UpscalerQuality::Quality;
    let caps = renderer.set_graphics_settings(Some(gfx));
    assert_eq!(caps.active_upscaler, "TSR (Built-in Temporal + RCAS)");

    let mut last = None;
    for _ in 0..3 {
        last = Some(render_checked(&mut renderer, &world, 640, 360, cam.clone()));
    }
    let img = last.expect("tsr image");
    assert_eq!(img.dimensions(), (640, 360));
    assert!(luma_stddev(&img) > 10.0);
}

#[test]
fn graphics_presets_low_vs_ultra_produce_distinct_renders() {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "PresetDiffTest",
            "space": "3d",
            "environment": {
                "skyColor": "#1e3a5f",
                "ambientColor": "#334155",
                "ambientIntensity": 0.35
            }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [5.0, 9.0, 5.0], "rotation": [-0.35, 0.25, 0.0, 0.9], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "directional", "color": "#fff5e0", "intensity": 2.4, "castShadow": true } }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [24.0, 0.2, 24.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#cbd5e1", "metallic": 0.3, "roughness": 0.22 } }
            },
            {
                "id": "sphere",
                "name": "ChromeSphere",
                "transform": { "position": [-1.2, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.8, 1.8, 1.8] },
                "components": { "mesh": { "asset": "builtin:sphere", "color": "#e2e8f0", "metallic": 0.92, "roughness": 0.1 } }
            },
            {
                "id": "beacon",
                "name": "Beacon",
                "transform": { "position": [2.0, 1.2, -0.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.8, 2.4, 0.8] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#f97316", "emissive": "#f97316", "emissiveStrength": 3.5 } }
            }
        ]
    });
    let doc = parse_scene_json(&scene_json.to_string()).expect("parse preset scene");
    let world = World::from_scene(doc, None, 1);
    let cam = CameraOverride {
        eye: [0.0, 3.0, 7.0],
        target: [0.0, 0.8, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    renderer.set_graphics_settings(Some(GraphicsSettings::from_preset(
        GraphicsQualityPreset::Low,
    )));
    let img_low = render_checked(&mut renderer, &world, 640, 360, cam.clone());

    renderer.set_graphics_settings(Some(GraphicsSettings::from_preset(
        GraphicsQualityPreset::Ultra,
    )));
    let img_ultra = render_checked(&mut renderer, &world, 640, 360, cam);

    let diff = mean_abs_rgb_diff(&img_low, &img_ultra);
    println!("PRESET_DIFF low_vs_ultra={diff:.2}");
    assert!(luma_stddev(&img_low) > 8.0);
    assert!(luma_stddev(&img_ultra) > 8.0);
    assert!(
        diff > 4.0,
        "expected Low vs Ultra presets to produce distinct renders, diff={diff:.2}"
    );
}

#[test]
fn graphics_settings_overlay_renders_over_scene_cleanly() {
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let caps = renderer.graphics_capabilities();
    let mut state = GraphicsOverlayState::default();
    let empty = BTreeMap::new();

    // Collapsed button layout check.
    let collapsed = build_settings_overlay_doc(&state, &caps);
    let c_layout = layout_ui(&collapsed, 1280.0, 720.0, &empty, &empty).expect("collapsed layout");
    assert!(c_layout.nodes.iter().any(|n| n.id == "gfx_open_btn"));

    // Keyboard & action transitions.
    assert_eq!(
        apply_graphics_overlay_key(&mut state, &caps, OverlayKey::F10),
        OverlayOutcome::None
    );
    assert!(state.open);
    assert_eq!(
        apply_graphics_overlay_key(&mut state, &caps, OverlayKey::Down),
        OverlayOutcome::None
    );
    assert_eq!(state.selected_row, 1);
    assert_eq!(
        apply_graphics_overlay_key(&mut state, &caps, OverlayKey::Right),
        OverlayOutcome::Changed
    );
    assert!(state.dirty);
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-reset"),
        OverlayOutcome::Changed
    );
    assert_eq!(state.settings.quality_preset, GraphicsQualityPreset::High);
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-quit"),
        OverlayOutcome::Quit
    );

    // Expanded modal layout check: bounds inside 1280x720 and zero overlap between rows.
    let modal_doc = build_settings_overlay_doc(&state, &caps);
    let m_layout = layout_ui(&modal_doc, 1280.0, 720.0, &empty, &empty).expect("modal layout");
    let mut row_rects = Vec::new();
    for row in 0..14 {
        let id = format!("gfx_row_{row}");
        let node = m_layout
            .nodes
            .iter()
            .find(|n| n.id == id)
            .unwrap_or_else(|| panic!("missing row node {id}"));
        assert!(node.x >= 0.0 && node.y >= 0.0);
        assert!(node.x + node.width <= 1280.0 + 0.5);
        assert!(node.y + node.height <= 720.0 + 0.5);
        row_rects.push((node.y, node.y + node.height));
    }
    for pair in row_rects.windows(2) {
        assert!(
            pair[0].1 <= pair[1].0 + 0.5,
            "overlapping overlay rows: {:?} vs {:?}",
            pair[0],
            pair[1]
        );
    }

    // Persistence roundtrip preserving audio/locale/custom fields.
    let tmp_dir =
        std::env::temp_dir().join(format!("zulvox-v15-settings-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");
    let mut doc = SettingsDocument {
        audio_master: 0.42,
        locale: "es".to_string(),
        present_mode: PresentMode::Vsync,
        graphics: Some(GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra)),
        ..SettingsDocument::default()
    };
    doc.custom
        .insert("invertY".to_string(), serde_json::json!(true));
    let saved_path = save_project_settings(Some(&tmp_dir), &doc).expect("save settings");
    assert!(saved_path.is_file());
    let loaded = load_project_settings(Some(&tmp_dir));
    assert!((loaded.audio_master - 0.42).abs() < 1e-6);
    assert_eq!(loaded.locale, "es");
    assert_eq!(loaded.custom.get("invertY"), Some(&serde_json::json!(true)));
    assert_eq!(
        loaded.graphics.as_ref().map(|g| g.quality_preset),
        Some(GraphicsQualityPreset::Ultra)
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // Render modal over a 3D scene at 1280x720.
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": { "name": "OverlayRenderTest", "space": "3d", "environment": { "skyColor": "#0f766e" } },
        "entities": [
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [12.0, 0.2, 12.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#f8fafc" } }
            }
        ]
    });
    let world = World::from_scene(parse_scene_json(&scene_json.to_string()).unwrap(), None, 1);
    let cam = CameraOverride {
        eye: [0.0, 3.0, 6.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    renderer.overlay_doc = None;
    let img_plain = render_checked(&mut renderer, &world, 1280, 720, cam.clone());
    renderer.overlay_doc = Some(modal_doc);
    let img_modal = render_checked(&mut renderer, &world, 1280, 720, cam);

    let diff = mean_abs_rgb_diff(&img_plain, &img_modal);
    println!("OVERLAY_MODAL_DIFF={diff:.2}");
    assert!(
        diff > 15.0,
        "expected visible modal overlay over 3D scene, diff={diff:.2}"
    );
}
