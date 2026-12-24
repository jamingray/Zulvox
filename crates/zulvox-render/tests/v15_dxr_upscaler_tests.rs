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
    for row in 0..16 {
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
    // Also fits inside 800x600 logical baseline.
    let m_layout_800 =
        layout_ui(&modal_doc, 800.0, 600.0, &empty, &empty).expect("800x600 modal layout");
    let modal_box = m_layout_800
        .nodes
        .iter()
        .find(|n| n.id == "gfx_modal")
        .expect("gfx_modal node");
    assert!(modal_box.x >= 0.0 && modal_box.y >= 0.0);
    assert!(modal_box.x + modal_box.width <= 800.0 + 0.5);
    assert!(modal_box.y + modal_box.height <= 600.0 + 0.5);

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

#[test]
fn phase4_dxr_emissive_trim_sheet_and_pt_far_geometry_custom_shader_ocean() {
    let tmp_dir = std::env::temp_dir().join(format!("zulvox-phase4-dxr-{}", uuid::Uuid::new_v4()));
    let assets_dir = tmp_dir.join("assets");
    std::fs::create_dir_all(&assets_dir).expect("create assets dir");

    // Emissive trim texture: 90% black, 10% bright cyan strip.
    let mut trim_img = image::RgbaImage::from_pixel(64, 64, image::Rgba([0, 0, 0, 255]));
    for y in 0..6u32 {
        for x in 0..64u32 {
            trim_img.put_pixel(x, y, image::Rgba([0, 255, 255, 255]));
        }
    }
    let trim_path = assets_dir.join("trim_em.png");
    trim_img.save(&trim_path).expect("save trim png");

    // Custom magenta WGSL shader.
    let shader_path = assets_dir.join("magenta.wgsl");
    std::fs::write(
        &shader_path,
        r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    return vec4<f32>(0.95, 0.05, 0.95, 1.0);
}
"#,
    )
    .expect("save shader");

    let mut renderer =
        WgpuRenderer::new_offscreen(Some(tmp_dir.clone())).expect("init offscreen renderer");
    if !renderer.graphics_capabilities().dxr_inline_rt {
        eprintln!("SKIP phase4 DXR GPU assertions: adapter lacks hardware DXR 1.1 inline RT");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return;
    }

    // 1. Emissive trim sheet with <25% active area must not whiteout Mode D or Mode A.
    let trim_scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "TrimEmissive",
                "space": "3d",
                "environment": {
                    "skyColor": "#101828",
                    "ambientColor": "#1e293b",
                    "ambientIntensity": 0.25,
                    "ibl": { "enabled": true, "preset": "night", "intensity": 0.5 },
                    "dxr": { "enabled": true, "mode": "rtx_lighting", "maxDistance": 48.0, "gi": true, "reflections": true, "shadows": true },
                    "postFx": { "enabled": true, "exposure": 1.0 }
                }
            },
            "assets": { "trim": { "kind": "texture", "path": "assets/trim_em.png" } },
            "entities": [
                { "id": "cam", "name": "Cam", "transform": { "position": [0.0, 1.2, 4.0] }, "components": { "camera": { "kind": "fixed", "primary": true, "fov": 50.0, "near": 0.1, "far": 200.0 } } },
                { "id": "floor", "name": "Floor", "transform": { "position": [0.0, -0.1, 0.0], "scale": [12.0, 0.2, 12.0] }, "components": { "mesh": { "asset": "builtin:box", "color": "#334155", "roughness": 0.65 } } },
                { "id": "wall", "name": "Wall", "transform": { "position": [0.0, 2.0, -2.5], "scale": [8.0, 4.0, 0.4] }, "components": { "mesh": { "asset": "builtin:box", "color": "#475569", "emissive": "#ffffff", "emissiveStrength": 8.0, "emissiveMap": "trim", "roughness": 0.5 } } }
            ]
        })
        .to_string(),
    )
    .expect("parse trim scene");
    let trim_world = World::from_scene(trim_scene, None, 1);
    let trim_cam = CameraOverride {
        eye: [0.0, 1.2, 4.0],
        target: [0.0, 1.5, -2.5],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let trim_img_out = render_checked(&mut renderer, &trim_world, 128, 128, trim_cam);
    let mean_luma = trim_img_out
        .pixels()
        .map(|p| (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0)
        .sum::<f32>()
        / (trim_img_out.width() * trim_img_out.height()) as f32;
    println!("PHASE4_TRIM_MEAN_LUMA={mean_luma:.3}");
    assert!(
        mean_luma < 0.6,
        "expected trim-sheet emissive wall not to whiteout (mean_luma={mean_luma:.3})"
    );

    // 2. Mode D path tracing sees 60 m geometry despite maxDistance: 48, preserves custom WGSL shader & ocean.
    let pt_scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "PtFarCustomOcean",
                "space": "3d",
                "environment": {
                    "skyColor": "#38bdf8",
                    "ambientColor": "#94a3b8",
                    "ambientIntensity": 0.6,
                    "ibl": { "enabled": true, "preset": "procedural_sky", "intensity": 1.0 },
                    "ocean": { "enabled": true, "waterLevel": -1.5, "extent": 200.0 },
                    "dxr": { "enabled": true, "mode": "path_tracing", "maxDistance": 48.0, "pathTraceBounces": 2, "pathTraceSpp": 2, "svgfEnabled": true },
                    "postFx": { "enabled": true, "exposure": 1.0 }
                }
            },
            "assets": { "mag": { "kind": "shader", "path": "assets/magenta.wgsl" } },
            "entities": [
                { "id": "cam", "name": "Cam", "transform": { "position": [0.0, 2.0, 0.0] }, "components": { "camera": { "kind": "fixed", "primary": true, "fov": 50.0, "near": 0.1, "far": 200.0 } } },
                { "id": "far_red", "name": "FarRed", "transform": { "position": [-6.0, 2.0, -60.0], "scale": [12.0, 12.0, 2.0] }, "components": { "mesh": { "asset": "builtin:box", "color": "#ff1111", "emissive": "#ff2222", "emissiveStrength": 2.0, "roughness": 0.7 } } },
                { "id": "custom_mag", "name": "CustomMag", "transform": { "position": [3.0, 2.0, -10.0], "scale": [4.0, 4.0, 1.0] }, "components": { "mesh": { "asset": "builtin:box", "shader": "mag", "roughness": 0.5 } } }
            ]
        })
        .to_string(),
    )
    .expect("parse pt far scene");
    let pt_world = World::from_scene(pt_scene, None, 1);
    let pt_cam = CameraOverride {
        eye: [0.0, 2.0, 0.0],
        target: [0.0, 2.0, -20.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let pt_img = render_checked(&mut renderer, &pt_world, 128, 128, pt_cam);
    // Check far red block (left of center) and custom magenta block (right of center).
    let sample_mag = pt_img.get_pixel(96, 64).0;
    let sample_red = pt_img.get_pixel(48, 64).0;
    let mut red_hits = 0usize;
    let mut mag_hits = 0usize;
    for p in pt_img.pixels() {
        if p[0] > p[1].saturating_add(45) && p[0] > p[2].saturating_add(45) && p[0] > 100 {
            red_hits += 1;
        }
        if p[0] > p[1].saturating_add(30) && p[2] > p[1].saturating_add(30) && p[0] > 80 {
            mag_hits += 1;
        }
    }
    println!(
        "PHASE4_PT_FAR_RED_HITS={red_hits} sample_red={sample_red:?} CUSTOM_MAG_HITS={mag_hits} sample_mag={sample_mag:?}"
    );
    assert!(
        red_hits >= 10,
        "expected 60 m red block visible in Mode D despite maxDistance=48 (red_hits={red_hits}, sample_red={sample_red:?})"
    );
    assert!(
        mag_hits >= 10,
        "expected custom WGSL magenta block preserved in Mode D (mag_hits={mag_hits}, sample_mag={sample_mag:?})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase5_ibl_continuity_ocean_horizon_fxaa_and_modal_hud_suppression() {
    use glam::Vec3;
    use zulvox_contract::{AntiAliasingMode, IblPreset};
    use zulvox_render::graphics_ui::{
        GraphicsOverlayState, build_settings_overlay_doc, graphics_settings_from_scene,
    };
    use zulvox_render::ibl::eval_procedural_env;

    // 1. Sunset, ProceduralSky & Night IBL are continuous across d.y = 0.0.
    for preset in [
        IblPreset::Sunset,
        IblPreset::ProceduralSky,
        IblPreset::Night,
    ] {
        let up = eval_procedural_env(
            preset,
            Vec3::new(0.6, 0.0001, -0.8),
            [0.4, 0.55, 0.85],
            Vec3::new(0.6, 0.2, -0.8),
        );
        let dn = eval_procedural_env(
            preset,
            Vec3::new(0.6, -0.0001, -0.8),
            [0.4, 0.55, 0.85],
            Vec3::new(0.6, 0.2, -0.8),
        );
        let diff = (up[0] - dn[0])
            .abs()
            .max((up[1] - dn[1]).abs())
            .max((up[2] - dn[2]).abs());
        assert!(
            diff < 0.03,
            "IBL horizon discontinuity for {preset:?}: up={up:?} dn={dn:?} diff={diff:.4}"
        );
    }

    // 2. FXAA smooths a high-contrast diagonal edge compared to AntiAliasingMode::Off.
    let diag_scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "FxaaTest",
                "space": "3d",
                "environment": { "skyColor": "#0b1120", "ambientColor": "#ffffff", "ambientIntensity": 1.0, "postFx": { "enabled": true, "exposure": 1.0 } }
            },
            "entities": [
                { "id": "cam", "name": "Cam", "transform": { "position": [0.0, 0.0, 4.0] }, "components": { "camera": { "kind": "fixed", "primary": true, "fov": 50.0, "near": 0.1, "far": 50.0 } } },
                { "id": "bar", "name": "Bar", "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.3007, 0.9537], "scale": [3.5, 0.7, 0.3] }, "components": { "mesh": { "asset": "builtin:box", "color": "#f8fafc", "roughness": 0.9 } } }
            ]
        })
        .to_string(),
    )
    .expect("parse fxaa scene");
    let diag_world = World::from_scene(diag_scene, None, 1);
    let cam = CameraOverride {
        eye: [0.0, 0.0, 4.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init offscreen renderer");
    let mut off_cfg = GraphicsSettings::from_preset(GraphicsQualityPreset::Medium);
    off_cfg.upscaler = UpscalerMode::Off;
    off_cfg.anti_aliasing = AntiAliasingMode::Off;
    off_cfg.ssao = false;
    off_cfg.bloom = false;
    off_cfg.ocean = false;
    let mut fxaa_cfg = off_cfg.clone();
    fxaa_cfg.anti_aliasing = AntiAliasingMode::Fxaa;

    renderer.graphics_override = Some(off_cfg);
    let img_off = render_checked(&mut renderer, &diag_world, 160, 120, cam.clone());
    renderer.graphics_override = Some(fxaa_cfg);
    let img_fxaa = render_checked(&mut renderer, &diag_world, 160, 120, cam);
    let aa_diff = mean_abs_rgb_diff(&img_off, &img_fxaa);
    println!("PHASE5_FXAA_MEAN_DIFF={aa_diff:.3}");
    assert!(
        aa_diff > 0.25,
        "expected FXAA to visibly smooth diagonal edge (diff={aa_diff:.3})"
    );

    // 3. F10 modal suppresses underlying world.scene.ui HUD and syncs quality_preset accurately.
    let hud_scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "ModalHudTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#0f172a",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 0.5,
                    "shadows": { "enabled": true, "resolution": 2048 },
                    "postFx": { "enabled": true, "bloom": { "enabled": true }, "ssao": { "enabled": true }, "ssr": { "enabled": true }, "dof": { "enabled": true } },
                    "clouds": { "enabled": true },
                    "ocean": { "enabled": true }
                }
            },
            "entities": [
                { "id": "cam", "name": "Cam", "transform": { "position": [0.0, 1.0, 5.0] }, "components": { "camera": { "kind": "fixed", "primary": true, "fov": 50.0, "near": 0.1, "far": 100.0 } } },
                { "id": "floor", "name": "Floor", "transform": { "position": [0.0, -0.5, 0.0], "scale": [10.0, 0.2, 10.0] }, "components": { "mesh": { "asset": "builtin:box", "color": "#475569" } } }
            ],
            "ui": {
                "schemaVersion": 1,
                "id": "hud",
                "name": "HUD",
                "root": {
                    "id": "hud_root",
                    "kind": "container",
                    "style": { "display": "flex", "widthPct": 100.0, "heightPct": 100.0 },
                    "children": [
                        { "id": "bright_badge", "kind": "panel", "style": { "position": "absolute", "top": 0.0, "left": 0.0, "width": 120.0, "height": 80.0, "background": "#ff0000" } }
                    ]
                }
            }
        })
        .to_string(),
    )
    .expect("parse hud scene");
    let mut synced = graphics_settings_from_scene(&hud_scene);
    assert_eq!(synced.quality_preset, GraphicsQualityPreset::High);
    synced.dof = false;
    synced.sync_quality_preset();
    assert_eq!(synced.quality_preset, GraphicsQualityPreset::Custom);
    let hud_world = World::from_scene(hud_scene, None, 1);
    let caps = renderer.graphics_capabilities();
    let hud_cam = CameraOverride {
        eye: [0.0, 1.0, 5.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    renderer.graphics_override = None;
    renderer.overlay_doc = None;
    renderer.overlay_is_modal = false;
    let img_hud = render_checked(&mut renderer, &hud_world, 1280, 720, hud_cam.clone());
    assert!(
        img_hud.get_pixel(20, 20).0[0] > 200,
        "expected red scene HUD corner"
    );

    let modal_doc = build_settings_overlay_doc(
        &GraphicsOverlayState {
            open: true,
            settings: GraphicsSettings::from_preset(GraphicsQualityPreset::High),
            ..GraphicsOverlayState::default()
        },
        &caps,
    );
    renderer.overlay_doc = Some(modal_doc);
    renderer.overlay_is_modal = true;
    let img_modal = render_checked(&mut renderer, &hud_world, 1280, 720, hud_cam);
    let corner = img_modal.get_pixel(20, 20).0;
    assert!(
        corner[0] < 80,
        "expected F10 modal to suppress underlying red scene HUD, got {corner:?}"
    );
}

#[test]
fn hidpi_ui_scale_modes_overlay_scale_action_and_scaled_render() {
    use zulvox_contract::{ProjectUiConfig, UiScaleMode};
    use zulvox_render::compute_effective_ui_scale;

    // 1. compute_effective_ui_scale across Dpi, ReferenceHeight, Physical, and explicit override.
    let dpi_cfg = ProjectUiConfig {
        scale_mode: UiScaleMode::Dpi,
        ..ProjectUiConfig::default()
    };
    assert!((compute_effective_ui_scale(2160, 2.0, &dpi_cfg, None) - 2.0).abs() < 1e-4);
    assert!((compute_effective_ui_scale(2160, 2.0, &dpi_cfg, Some(1.5)) - 1.5).abs() < 1e-4);

    let ref_cfg = ProjectUiConfig {
        scale_mode: UiScaleMode::ReferenceHeight,
        reference_height: Some(720),
        ..ProjectUiConfig::default()
    };
    assert!((compute_effective_ui_scale(1440, 1.0, &ref_cfg, None) - 2.0).abs() < 1e-4);
    assert!((compute_effective_ui_scale(2160, 1.0, &ref_cfg, None) - 3.0).abs() < 1e-4);

    let phys_cfg = ProjectUiConfig {
        scale_mode: UiScaleMode::Physical,
        ..ProjectUiConfig::default()
    };
    assert!((compute_effective_ui_scale(2160, 2.0, &phys_cfg, None) - 1.0).abs() < 1e-4);
    assert!((compute_effective_ui_scale(2160, 2.0, &phys_cfg, Some(2.5)) - 2.5).abs() < 1e-4);

    // 2. SettingsDocument.ui_scale save/load roundtrip.
    let tmp_dir =
        std::env::temp_dir().join(format!("zulvox-uiscale-settings-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");
    let doc = SettingsDocument {
        ui_scale: Some(1.75),
        ..SettingsDocument::default()
    };
    save_project_settings(Some(&tmp_dir), &doc).expect("save settings");
    let loaded = load_project_settings(Some(&tmp_dir));
    assert_eq!(loaded.ui_scale, Some(1.75));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 3. Overlay row 15 ("UI Scale") cycles and resets to None on gfx-reset.
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let caps = renderer.graphics_capabilities();
    let mut state = GraphicsOverlayState {
        open: true,
        selected_row: 15,
        ..GraphicsOverlayState::default()
    };
    assert_eq!(
        apply_graphics_overlay_key(&mut state, &caps, OverlayKey::Right),
        OverlayOutcome::Changed
    );
    assert_eq!(state.ui_scale, Some(0.75));
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-row-15-next"),
        OverlayOutcome::Changed
    );
    assert_eq!(state.ui_scale, Some(1.0));
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-reset"),
        OverlayOutcome::Changed
    );
    assert_eq!(state.ui_scale, None);

    // 4. Rendering scene.ui with ui_scale = 2.0 draws a larger HUD than ui_scale = 1.0.
    let hud_scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "UiScaleRenderTest",
                "space": "3d",
                "environment": { "skyColor": "#0f172a" }
            },
            "entities": [
                { "id": "cam", "name": "Cam", "transform": { "position": [0.0, 1.0, 5.0] }, "components": { "camera": { "kind": "fixed", "primary": true, "fov": 50.0, "near": 0.1, "far": 100.0 } } }
            ],
            "ui": {
                "schemaVersion": 1,
                "id": "hud",
                "name": "HUD",
                "root": {
                    "id": "hud_root",
                    "kind": "container",
                    "style": { "display": "flex", "widthPct": 100.0, "heightPct": 100.0 },
                    "children": [
                        { "id": "swatch", "kind": "panel", "style": { "position": "absolute", "top": 0.0, "left": 0.0, "width": 100.0, "height": 60.0, "background": "#ff0000" } }
                    ]
                }
            }
        })
        .to_string(),
    )
    .expect("parse hud scene");
    let world = World::from_scene(hud_scene, None, 1);
    let cam = CameraOverride {
        eye: [0.0, 1.0, 5.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let render_scaled = |renderer: &mut WgpuRenderer, scale: f32| {
        let scope = renderer
            .device()
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let frame = renderer
            .render_png(
                &world,
                &RenderFrameRequest {
                    width: Some(640),
                    height: Some(360),
                    camera: Some(cam.clone()),
                    ui_scale: Some(scale),
                    ..Default::default()
                },
            )
            .expect("render scaled png");
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "unexpected wgpu validation error at scale {scale}: {err:?}"
        );
        image::load_from_memory(&frame.png_bytes)
            .expect("decode png")
            .to_rgba8()
    };

    let img_1x = render_scaled(&mut renderer, 1.0);
    let img_2x = render_scaled(&mut renderer, 2.0);
    // At (150, 90): outside 100x60 panel at 1x, inside 200x120 panel at 2x.
    let px_1x = img_1x.get_pixel(150, 90).0;
    let px_2x = img_2x.get_pixel(150, 90).0;
    assert!(
        px_1x[0] < 100,
        "expected background at (150,90) for 1x UI, got {px_1x:?}"
    );
    assert!(
        px_2x[0] > 200,
        "expected scaled red panel at (150,90) for 2x UI, got {px_2x:?}"
    );
}
