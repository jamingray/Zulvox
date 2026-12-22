use zulvox_contract::{
    BuiltinGraphicsOverlayMode, GraphicsQualityPreset, GraphicsSettings, RayTracingMode,
    UpscalerMode, parse_scene_json,
};
use zulvox_query::{CameraOverride, RenderFrameRequest};
use zulvox_render::streamline::{
    SL_REFLEX_MARKER_SIMULATION_START, SlConstants, SlDlssOptions, SlDlssdOptions, SlDlssgOptions,
    SlPreferences, SlReflexOptions, SlResource, SlResourceTag, SlVersion, StreamlineBridge,
};
use zulvox_render::window::apply_custom_ui_graphics_action;
use zulvox_render::{GraphicsOverlayState, OverlayOutcome, SharedWgpuRenderer, WgpuRenderer};
use zulvox_sim::{GraphicsCommand, World};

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

/// Computes mean local 3x3 luminance variance inside a rectangular region (high for grainy MC noise,
/// low for smooth denoised lighting).
fn local_luma_variance_rect(img: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let lx0 = x0.max(1);
    let ly0 = y0.max(1);
    let lx1 = x1.min(img.width().saturating_sub(2));
    let ly1 = y1.min(img.height().saturating_sub(2));
    let mut sum_var = 0.0_f64;
    let mut count = 0u64;
    for y in ly0..=ly1 {
        for x in lx0..=lx1 {
            let mut m1 = 0.0_f64;
            let mut m2 = 0.0_f64;
            for oy in -1i32..=1 {
                for ox in -1i32..=1 {
                    let p = img
                        .get_pixel((x as i32 + ox) as u32, (y as i32 + oy) as u32)
                        .0;
                    let l = pixel_luma(p) as f64;
                    m1 += l;
                    m2 += l * l;
                }
            }
            m1 /= 9.0;
            m2 /= 9.0;
            sum_var += (m2 - m1 * m1).max(0.0);
            count += 1;
        }
    }
    (sum_var / count.max(1) as f64) as f32
}

fn build_svgf_showcase_world(svgf_enabled: bool, svgf_passes: u32, spp: u32) -> World {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "SvgfShowcaseTest",
            "space": "3d",
            "environment": {
                "skyColor": "#05070e",
                "ambientColor": "#0e1320",
                "ambientIntensity": 0.14,
                "shadows": { "enabled": false },
                "dxr": {
                    "enabled": true,
                    "mode": "path_tracing",
                    "shadows": true,
                    "reflections": true,
                    "gi": true,
                    "pathTraceBounces": 3,
                    "pathTraceSpp": spp,
                    "svgfEnabled": svgf_enabled,
                    "svgfPasses": svgf_passes,
                    "misEmissiveSampling": true,
                    "maxDistance": 60.0,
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
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 2.0, 5.2], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "projection": "perspective", "fov": 52.0, "primary": true, "near": 0.1, "far": 120.0 } }
            },
            {
                "id": "key_light",
                "name": "KeyLight",
                "transform": { "position": [3.5, 5.0, 3.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "light": { "kind": "point", "color": "#dbeafe", "intensity": 5.5, "range": 22.0, "castShadow": false } }
            },
            {
                "id": "obsidian_floor",
                "name": "ObsidianFloor",
                "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [24.0, 0.2, 24.0] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#202430", "metallic": 0.72, "roughness": 0.06 } }
            },
            {
                "id": "mirror_wall",
                "name": "MirrorWall",
                "transform": { "position": [-2.6, 2.1, -3.4], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [4.8, 4.4, 0.35] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#d0d4dc", "metallic": 0.95, "roughness": 0.04 } }
            },
            {
                "id": "pedestal",
                "name": "MattePedestal",
                "transform": { "position": [1.6, 0.45, -1.6], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [3.2, 0.9, 3.2] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#cbd5e1", "metallic": 0.0, "roughness": 0.85 } }
            },
            {
                "id": "glossy_capsule",
                "name": "GlossyCapsule",
                "transform": { "position": [1.6, 1.8, -1.6], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.15, 1.15, 1.15] },
                "components": { "mesh": { "asset": "builtin:capsule", "color": "#e2e8f0", "metallic": 0.35, "roughness": 0.22 } }
            },
            {
                "id": "cyan_neon",
                "name": "CyanNeon",
                "transform": { "position": [4.4, 2.1, -1.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [0.6, 3.6, 2.6] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#06b6d4", "emissive": "#06b6d4", "emissiveStrength": 5.5, "metallic": 0.0, "roughness": 0.5 } }
            },
            {
                "id": "behind_magenta",
                "name": "BehindMagentaMonolith",
                "transform": { "position": [-2.6, 2.2, 10.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [10.0, 8.0, 0.8] },
                "components": { "mesh": { "asset": "builtin:box", "color": "#ff00dd", "emissive": "#ff00dd", "emissiveStrength": 5.5, "metallic": 0.0, "roughness": 0.5 } }
            }
        ]
    });
    let doc = parse_scene_json(&scene_json.to_string()).expect("parse svgf showcase scene");
    World::from_scene(doc, None, 1)
}

fn render_acc_checked(
    renderer: &mut WgpuRenderer,
    world: &World,
    w: u32,
    h: u32,
    cam: CameraOverride,
    frames: u32,
) -> image::RgbaImage {
    let scope = renderer
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let frame = renderer
        .render_png_accumulated(
            world,
            &RenderFrameRequest {
                width: Some(w),
                height: Some(h),
                camera: Some(cam),
                ..Default::default()
            },
            frames,
        )
        .expect("render accumulated png");
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8()
}

#[test]
fn svgf_path_tracing_frame1_and_accumulated_smooth_and_convergent() {
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let cam = CameraOverride {
        eye: [0.0, 2.0, 5.2],
        target: [0.0, 1.5, -2.0],
        fov_deg: Some(52.0),
        ortho_size: None,
    };

    let world_raw = build_svgf_showcase_world(false, 0, 2);
    let world_svgf = build_svgf_showcase_world(true, 4, 2);

    let img_raw_f1 = render_acc_checked(&mut renderer, &world_raw, 320, 180, cam.clone(), 1);
    let img_svgf_f1 = render_acc_checked(&mut renderer, &world_svgf, 320, 180, cam.clone(), 1);
    let img_svgf_f16 = render_acc_checked(&mut renderer, &world_svgf, 320, 180, cam, 16);

    if !renderer.dxr_supported() {
        println!("Skipping SVGF variance assertions: adapter lacks EXPERIMENTAL_RAY_QUERY");
        return;
    }

    // Regions:
    //   pedestal & glossy capsule on right-center (x: 185..255, y: 78..140)
    //   mirror wall reflecting behind-camera magenta monolith on left (x: 45..115, y: 45..110)
    let raw_var = local_luma_variance_rect(&img_raw_f1, 185, 78, 255, 140);
    let f1_var = local_luma_variance_rect(&img_svgf_f1, 185, 78, 255, 140);
    let f16_var = local_luma_variance_rect(&img_svgf_f16, 185, 78, 255, 140);
    let mir_f1 = avg_rgb_rect(&img_svgf_f1, 45, 45, 115, 110);
    let mir_f16 = avg_rgb_rect(&img_svgf_f16, 45, 45, 115, 110);
    let diff_f1_f16 = mean_abs_rgb_diff(&img_svgf_f1, &img_svgf_f16);
    let mean_luma_f16 =
        img_svgf_f16.pixels().map(|p| pixel_luma(p.0)).sum::<f32>() / (320.0 * 180.0);

    println!(
        "SVGF_METRICS raw_f1_var={raw_var:.2} svgf_f1_var={f1_var:.2} svgf_f16_var={f16_var:.2} \
         mir_f1={mir_f1:?} mir_f16={mir_f16:?} f1_f16_diff={diff_f1_f16:.2} mean_luma_f16={mean_luma_f16:.2}"
    );

    assert!(
        mean_luma_f16 > 15.0 && luma_stddev(&img_svgf_f16) > 12.0,
        "expected rich non-black path-traced output, mean={mean_luma_f16:.2}"
    );
    assert!(
        f1_var < raw_var * 0.90,
        "expected SVGF frame 1 to reduce local luminance variance vs raw: raw={raw_var:.2} svgf_f1={f1_var:.2}"
    );
    assert!(
        f16_var <= raw_var * 0.90,
        "expected 16-frame SVGF accumulation to remain markedly smoother than raw: raw={raw_var:.2} svgf_f16={f16_var:.2}"
    );
    assert!(
        mir_f1[0] > mir_f1[1] + 40.0 && mir_f1[2] > mir_f1[1] + 40.0,
        "expected vivid behind-camera magenta reflection on mirror wall (frame 1): {mir_f1:?}"
    );
    assert!(
        mir_f16[0] > mir_f16[1] + 40.0 && mir_f16[2] > mir_f16[1] + 40.0,
        "expected vivid behind-camera magenta reflection on mirror wall (frame 16): {mir_f16:?}"
    );
}

#[test]
fn svgf_path_tracing_handles_camera_motion_cleanly() {
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let world = build_svgf_showcase_world(true, 4, 2);
    let mut imgs = Vec::new();
    for step in 0..4 {
        let x = -0.6 + (step as f32) * 0.4;
        let cam = CameraOverride {
            eye: [x, 2.0 + (step as f32) * 0.08, 5.2 - (step as f32) * 0.15],
            target: [0.0, 1.5, -2.0],
            fov_deg: Some(52.0),
            ortho_size: None,
        };
        let img = render_acc_checked(&mut renderer, &world, 320, 180, cam, 1);
        let mean_l = img.pixels().map(|p| pixel_luma(p.0)).sum::<f32>() / (320.0 * 180.0);
        let std_l = luma_stddev(&img);
        println!("SVGF_MOTION step={step} mean_luma={mean_l:.2} std_luma={std_l:.2}");
        assert!(
            mean_l > 12.0,
            "motion frame {step} unexpectedly dark: {mean_l:.2}"
        );
        assert!(
            std_l > 10.0,
            "motion frame {step} unexpectedly flat: {std_l:.2}"
        );
        imgs.push(img);
    }
    let delta = mean_abs_rgb_diff(&imgs[0], &imgs[3]);
    assert!(
        delta > 2.0,
        "expected moving camera frames to differ, delta={delta:.2}"
    );
}

#[test]
fn streamline_abi_and_graceful_absence_never_panic() {
    assert_eq!(std::mem::size_of::<SlVersion>(), 12);
    assert_eq!(std::mem::align_of::<SlVersion>(), 4);
    assert_eq!(std::mem::size_of::<SlConstants>(), 376);
    assert_eq!(std::mem::size_of::<SlDlssOptions>(), 48);
    assert_eq!(std::mem::size_of::<SlDlssdOptions>(), 176);
    assert_eq!(std::mem::size_of::<SlReflexOptions>(), 20);
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(std::mem::size_of::<SlPreferences>(), 56);
        assert_eq!(std::mem::size_of::<SlResource>(), 72);
        assert_eq!(std::mem::size_of::<SlResourceTag>(), 32);
        assert_eq!(std::mem::size_of::<SlDlssgOptions>(), 72);
    }

    let renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let st = renderer.streamline_status().clone();
    println!("STREAMLINE_STATUS={st:?}");
    let caps = renderer.graphics_capabilities();
    assert_eq!(
        caps.streamline_bridge_compiled,
        cfg!(feature = "nvidia-streamline")
    );
    if !st.interposer_loaded {
        assert!(!st.initialized);
        assert!(!st.dlss_sr_supported);
        assert!(!st.dlss_rr_supported);
        assert!(!st.dlss_fg_supported);
        assert!(!st.reflex_supported);
        assert!(!renderer.reflex_sleep());
        assert!(!renderer.set_reflex_marker(SL_REFLEX_MARKER_SIMULATION_START, 0));
    }

    let mut bridge = StreamlineBridge::try_init(renderer.device(), renderer.nvidia_probe());
    assert!(!bridge.configure_dlss(&SlDlssOptions::default()) || bridge.status().dlss_sr_supported);
    assert!(
        !bridge.configure_dlss_rr(&SlDlssdOptions::default()) || bridge.status().dlss_rr_supported
    );
    assert!(
        !bridge.configure_reflex(&SlReflexOptions::default()) || bridge.status().reflex_supported
    );
    assert!(
        !bridge.configure_dlssg(&SlDlssgOptions {
            mode: 0,
            num_frames_to_generate: 1,
            flags: 0,
            dynamic_res_width: 0,
            dynamic_res_height: 0,
            num_back_buffers: 2,
            mvec_depth_width: 0,
            mvec_depth_height: 0,
            color_width: 0,
            color_height: 0,
            color_buffer_format: 0,
            mvec_buffer_format: 0,
            depth_buffer_format: 0,
            hud_less_buffer_format: 0,
            ui_buffer_format: 0,
            _pad: 0,
            on_error_callback: core::ptr::null_mut(),
        }) || bridge.status().dlss_fg_supported
    );
    bridge.shutdown();
    assert!(!bridge.status().initialized);
}

#[test]
fn custom_ui_graphics_commands_and_overlay_modes_work() {
    let mut world = build_svgf_showcase_world(true, 4, 2);
    let mut state = GraphicsOverlayState::default();

    // Custom UI declarative action strings.
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-open-graphics-settings"),
        Some(OverlayOutcome::None)
    );
    assert!(state.open);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-preset:ultra"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(state.settings.quality_preset, GraphicsQualityPreset::Ultra);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-rt:path_tracing"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(state.settings.ray_tracing, RayTracingMode::PathTracing);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-upscaler:tsr"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(state.settings.upscaler, UpscalerMode::Tsr);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-save"),
        Some(OverlayOutcome::Save)
    );
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-reset"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(state.settings.quality_preset, GraphicsQualityPreset::High);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-close-graphics-settings"),
        Some(OverlayOutcome::Close)
    );
    assert!(!state.open);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-not-a-graphics-action"),
        None
    );

    // Enqueue / drain graphics commands + sync presentation + {graphics.*} bindings.
    let mut custom_settings = GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra);
    custom_settings.ray_tracing = RayTracingMode::PathTracing;
    world.enqueue_graphics_command(GraphicsCommand::Apply(custom_settings.clone()));
    world.enqueue_graphics_command(GraphicsCommand::OpenOverlay);
    world.enqueue_graphics_command(GraphicsCommand::Save);
    let drained = world.drain_graphics_commands();
    assert_eq!(drained.len(), 3);
    assert!(world.drain_graphics_commands().is_empty());

    let shared = SharedWgpuRenderer::new_offscreen(None).expect("create shared renderer");
    let caps = shared
        .0
        .lock()
        .expect("lock renderer")
        .set_graphics_settings(Some(custom_settings.clone()));
    world.sync_graphics_presentation(custom_settings, Some(caps.clone()));

    let bindings = world.ui_bindings();
    assert_eq!(
        bindings.get("graphics.preset").map(String::as_str),
        Some("ultra")
    );
    assert_eq!(
        bindings.get("graphics.rayTracing").map(String::as_str),
        Some("path_tracing")
    );
    assert_eq!(
        bindings.get("graphics.adapter").map(String::as_str),
        Some(caps.adapter.as_str())
    );
    assert_ne!(
        BuiltinGraphicsOverlayMode::Button,
        BuiltinGraphicsOverlayMode::HotkeyOnly
    );
    assert_ne!(
        BuiltinGraphicsOverlayMode::HotkeyOnly,
        BuiltinGraphicsOverlayMode::Disabled
    );

    let frame = shared
        .render_png_accumulated(
            &world,
            &RenderFrameRequest {
                width: Some(160),
                height: Some(90),
                ..Default::default()
            },
            2,
        )
        .expect("shared accumulated png");
    assert_eq!((frame.width, frame.height), (160, 90));
    assert!(!frame.png_bytes.is_empty());
}
