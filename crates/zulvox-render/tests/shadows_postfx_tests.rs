use std::fs;
use std::path::{Path, PathBuf};

use zulvox_contract::{
    BloomConfig, Component, EnvironmentConfig, PostFxConfig, ShadowConfig, parse_manifest_json,
    parse_scene_json,
};
use zulvox_query::{CameraOverride, InspectRequest, RenderFrameRequest};
use zulvox_render::{WgpuRenderer, project_point, resolve_camera};
use zulvox_sim::World;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-v11-{tag}-{}", uuid::Uuid::new_v4()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("shaders")).expect("create shaders dir");
    dir
}

fn pixel_luma(px: [u8; 4]) -> f32 {
    0.2126 * (px[0] as f32) + 0.7152 * (px[1] as f32) + 0.0722 * (px[2] as f32)
}

fn sample_avg_luma(img: &image::RgbaImage, cx: u32, cy: u32, radius: u32) -> f32 {
    let w = img.width();
    let h = img.height();
    let x0 = cx.saturating_sub(radius);
    let y0 = cy.saturating_sub(radius);
    let x1 = (cx + radius).min(w - 1);
    let y1 = (cy + radius).min(h - 1);
    let mut sum = 0.0_f32;
    let mut count = 0u32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            sum += pixel_luma(img.get_pixel(x, y).0);
            count += 1;
        }
    }
    sum / count.max(1) as f32
}

fn render_rgba(
    renderer: &mut WgpuRenderer,
    world: &World,
    w: u32,
    h: u32,
    cam: CameraOverride,
) -> image::RgbaImage {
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
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8()
}

fn build_shadow_scene(
    shadows_enabled: bool,
    floor_shader: Option<&str>,
    floor_receive_shadow: bool,
) -> zulvox_contract::SceneDocument {
    let mut floor_mesh = serde_json::json!({
        "asset": "builtin:box",
        "color": "#f8fafc",
        "castShadow": false,
        "receiveShadow": floor_receive_shadow
    });
    if let Some(sk) = floor_shader {
        floor_mesh["shader"] = serde_json::json!(sk);
    }

    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "ShadowTest",
            "space": "3d",
            "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] },
            "environment": {
                "skyColor": "#0f172a",
                "ambientColor": "#94a3b8",
                "ambientIntensity": 0.25,
                "shadows": {
                    "enabled": shadows_enabled,
                    "resolution": 1024,
                    "orthoExtent": 20.0,
                    "bias": 0.0018,
                    "normalBias": 0.03,
                    "softness": 1.25,
                    "strength": 0.9
                },
                "postFx": {
                    "enabled": true,
                    "exposure": 1.0,
                    "vignette": 0.0,
                    "saturation": 1.0,
                    "contrast": 1.0,
                    "bloom": { "enabled": false }
                }
            }
        },
        "assets": {
            "flat_white": { "kind": "shader", "path": "shaders/flat_white.shader.wgsl" }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 12.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "light": { "kind": "directional", "color": "#ffffff", "intensity": 3.2, "castShadow": true }
                }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 8.0, 8.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": {
                        "kind": "fixed",
                        "projection": "perspective",
                        "fov": 50.0,
                        "primary": true,
                        "near": 0.1,
                        "far": 100.0
                    }
                }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.1, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [24.0, 0.2, 24.0] },
                "components": { "mesh": floor_mesh }
            },
            {
                "id": "blocker",
                "name": "Blocker",
                "transform": { "position": [0.0, 2.6, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.8, 1.8, 1.8] },
                "components": {
                    "mesh": { "asset": "builtin:box", "color": "#475569", "castShadow": true, "receiveShadow": true }
                }
            }
        ]
    });
    parse_scene_json(&scene_json.to_string()).expect("parse shadow scene")
}

#[test]
fn directional_shadow_darkens_occluded_floor() {
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init offscreen renderer");
    let w = 320;
    let h = 180;
    let cam = CameraOverride {
        eye: [-5.5, 4.2, 2.2],
        target: [-1.0, 0.2, -1.2],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    // Default sun dir is (-0.35, -0.85, -0.45); blocker center is at (0, 2.6, 0).
    let t = 2.6_f32 / 0.85_f32;
    let shadow_pt = [-0.35 * t, 0.02, -0.45 * t];
    let lit_pt = [0.2, 0.02, 1.8];

    let world_on = World::from_scene(build_shadow_scene(true, None, true), None, 1);
    let world_off = World::from_scene(build_shadow_scene(false, None, true), None, 1);
    let resolved = resolve_camera(&world_on, w, h, 1.0, Some(&cam));
    let (sx, sy, _, _, _) = project_point(&resolved, shadow_pt, w, h);
    let (lx, ly, _, _, _) = project_point(&resolved, lit_pt, w, h);

    let pick_shadow = renderer
        .inspect(
            &world_on,
            &InspectRequest {
                width: Some(w),
                height: Some(h),
                camera: Some(cam.clone()),
                pick: Some([sx as u32, sy as u32]),
                ..Default::default()
            },
        )
        .expect("inspect shadow floor pick");
    assert_eq!(
        pick_shadow
            .pixel_pick
            .as_ref()
            .and_then(|p| p.entity_id.as_deref()),
        Some("floor"),
        "expected shadow sample point to hit floor: {pick_shadow:?}"
    );

    let img_on = render_rgba(&mut renderer, &world_on, w, h, cam.clone());
    let img_off = render_rgba(&mut renderer, &world_off, w, h, cam);

    let luma_shadow = sample_avg_luma(&img_on, sx as u32, sy as u32, 2);
    let luma_lit = sample_avg_luma(&img_on, lx as u32, ly as u32, 2);
    let luma_unshadowed = sample_avg_luma(&img_off, sx as u32, sy as u32, 2);

    assert!(
        luma_shadow + 25.0 < luma_lit,
        "expected occluded floor ({luma_shadow}) darker than lit floor ({luma_lit})"
    );
    assert!(
        luma_shadow + 25.0 < luma_unshadowed,
        "expected disabling shadows ({luma_unshadowed}) to remove darkening ({luma_shadow})"
    );
}

#[test]
fn skinned_mesh_casts_shadow_without_hazard() {
    let project_dir: PathBuf = repo_root().join("benchmarks").join("highland-quest-3d");
    let manifest_raw = fs::read_to_string(Path::new(&project_dir).join("zulvox.project.json"))
        .expect("read manifest");
    let manifest = parse_manifest_json(&manifest_raw).expect("parse manifest");
    let scene_raw =
        fs::read_to_string(project_dir.join(&manifest.startup_scene)).expect("read highland scene");
    let mut scene = parse_scene_json(&scene_raw).expect("parse highland scene");

    // Ensure at least one directional light casts shadows and shadows are enabled.
    for ent in &mut scene.entities {
        if let Some(Component::Light(light)) = ent.components.0.get_mut("light")
            && light.kind == zulvox_contract::LightKind::Directional
        {
            light.cast_shadow = true;
        }
    }
    let env = scene
        .meta
        .environment
        .get_or_insert_with(EnvironmentConfig::default);
    env.shadows = Some(ShadowConfig {
        enabled: true,
        resolution: 1024,
        ..Default::default()
    });

    let world = World::from_scene(scene, Some(&manifest), 7);
    let mut renderer =
        WgpuRenderer::new_offscreen(Some(project_dir)).expect("init offscreen renderer");

    let scope = renderer
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let frame = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(320),
                height: Some(180),
                ..Default::default()
            },
        )
        .expect("render highland-quest-3d with shadows");
    let report = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                ..Default::default()
            },
        )
        .expect("inspect highland-quest-3d with shadows");
    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "expected zero wgpu validation errors rendering skinned shadow caster: {val_err:?}"
    );
    assert!(frame.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(!report.tone.is_flat_black, "{report:?}");
}

#[test]
fn hdr_selective_bloom_creates_halo() {
    let dir = temp_dir("bloom");
    fs::write(
        dir.join("shaders/emissive.shader.wgsl"),
        r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    return vec4<f32>(4.0, 2.0, 0.5, 1.0);
}
"#,
    )
    .expect("write emissive shader");

    let make_scene = |bloom_on: bool| {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "BloomTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#020308",
                    "ambientColor": "#020308",
                    "ambientIntensity": 0.05,
                    "postFx": {
                        "enabled": true,
                        "exposure": 1.0,
                        "vignette": 0.0,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": {
                            "enabled": bloom_on,
                            "threshold": 1.0,
                            "knee": 0.5,
                            "intensity": 0.9,
                            "radius": 1.8
                        }
                    }
                }
            },
            "assets": {
                "sh_emissive": { "kind": "shader", "path": "shaders/emissive.shader.wgsl" }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 8.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "camera": { "kind": "fixed", "projection": "perspective", "fov": 45.0, "primary": true, "near": 0.1, "far": 100.0 }
                    }
                },
                {
                    "id": "orb",
                    "name": "Orb",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.6, 1.6, 1.6] },
                    "components": {
                        "mesh": { "asset": "builtin:sphere", "shader": "sh_emissive", "castShadow": false, "receiveShadow": false }
                    }
                }
            ]
        });
        parse_scene_json(&json.to_string()).expect("parse bloom scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 0.0, 8.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(45.0),
        ortho_size: None,
    };
    let w = 320;
    let h = 180;
    let world_on = World::from_scene(make_scene(true), None, 1);
    let world_off = World::from_scene(make_scene(false), None, 1);

    let report = renderer
        .inspect(
            &world_on,
            &InspectRequest {
                width: Some(w),
                height: Some(h),
                camera: Some(cam.clone()),
                focus: vec!["orb".to_string()],
                ..Default::default()
            },
        )
        .expect("inspect orb");
    let orb = report
        .top_visible
        .iter()
        .find(|v| v.id == "orb")
        .expect("orb visible");

    let img_on = render_rgba(&mut renderer, &world_on, w, h, cam.clone());
    let img_off = render_rgba(&mut renderer, &world_off, w, h, cam);

    // Sample sky pixels right outside the sphere's horizontal bounding box.
    let sky_left_x = orb.bbox_px[0].saturating_sub(10);
    let sky_right_x = (orb.bbox_px[2] + 10).min(w - 1);
    let mid_y = orb.center_px[1];
    let halo_on = 0.5
        * (sample_avg_luma(&img_on, sky_left_x, mid_y, 2)
            + sample_avg_luma(&img_on, sky_right_x, mid_y, 2));
    let halo_off = 0.5
        * (sample_avg_luma(&img_off, sky_left_x, mid_y, 2)
            + sample_avg_luma(&img_off, sky_right_x, mid_y, 2));

    let _ = fs::remove_dir_all(&dir);
    assert!(
        halo_on > halo_off + 15.0,
        "expected bloom halo ({halo_on}) brighter than un-bloomed sky ({halo_off})"
    );
}

#[test]
fn custom_shader_floor_receives_directional_shadow() {
    let dir = temp_dir("custom-floor-shadow");
    fs::write(
        dir.join("shaders/flat_white.shader.wgsl"),
        r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    return vec4<f32>(0.55, 0.55, 0.55, 1.0);
}
"#,
    )
    .expect("write flat_white shader");

    let mut renderer = WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init renderer");
    let w = 320;
    let h = 180;
    let cam = CameraOverride {
        eye: [-5.5, 4.2, 2.2],
        target: [-1.0, 0.2, -1.2],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let t = 2.6_f32 / 0.85_f32;
    let shadow_pt = [-0.35 * t, 0.02, -0.45 * t];

    let world_recv = World::from_scene(build_shadow_scene(true, Some("flat_white"), true), None, 1);
    let world_norecv =
        World::from_scene(build_shadow_scene(true, Some("flat_white"), false), None, 1);
    let resolved = resolve_camera(&world_recv, w, h, 1.0, Some(&cam));
    let (sx, sy, _, _, _) = project_point(&resolved, shadow_pt, w, h);

    let pick_shadow = renderer
        .inspect(
            &world_recv,
            &InspectRequest {
                width: Some(w),
                height: Some(h),
                camera: Some(cam.clone()),
                pick: Some([sx as u32, sy as u32]),
                ..Default::default()
            },
        )
        .expect("inspect custom floor shadow pick");
    assert_eq!(
        pick_shadow
            .pixel_pick
            .as_ref()
            .and_then(|p| p.entity_id.as_deref()),
        Some("floor"),
        "expected custom floor shadow sample point to hit floor: {pick_shadow:?}"
    );

    let img_recv = render_rgba(&mut renderer, &world_recv, w, h, cam.clone());
    let img_norecv = render_rgba(&mut renderer, &world_norecv, w, h, cam);

    let luma_recv = sample_avg_luma(&img_recv, sx as u32, sy as u32, 2);
    let luma_norecv = sample_avg_luma(&img_norecv, sx as u32, sy as u32, 2);

    let _ = fs::remove_dir_all(&dir);
    assert!(
        luma_recv + 20.0 < luma_norecv,
        "expected custom shader floor with receiveShadow=true ({luma_recv}) darker than receiveShadow=false ({luma_norecv})"
    );
}

#[test]
fn postfx_exposure_vignette_and_crisp_hud() {
    let dir = temp_dir("postfx-grade-hud");
    fs::write(
        dir.join("shaders/midgray.shader.wgsl"),
        r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    return vec4<f32>(0.5, 0.5, 0.5, 1.0);
}
"#,
    )
    .expect("write midgray shader");

    let build_scene = |exposure: f32, vignette: f32, bloom_on: bool| {
        let json = serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "PostFxGradeTest",
                "space": "3d",
                "environment": {
                    "skyColor": "#334155",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 0.4,
                    "postFx": {
                        "enabled": true,
                        "exposure": exposure,
                        "vignette": vignette,
                        "saturation": 1.0,
                        "contrast": 1.0,
                        "bloom": {
                            "enabled": bloom_on,
                            "threshold": 0.8,
                            "knee": 0.3,
                            "intensity": 1.2,
                            "radius": 1.5
                        }
                    }
                }
            },
            "assets": {
                "sh_gray": { "kind": "shader", "path": "shaders/midgray.shader.wgsl" }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 5.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                    "components": {
                        "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.1, "far": 100.0 }
                    }
                },
                {
                    "id": "wall",
                    "name": "Wall",
                    "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [30.0, 30.0, 0.5] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "shader": "sh_gray", "castShadow": false, "receiveShadow": false }
                    }
                }
            ],
            "ui": {
                "schemaVersion": 1,
                "id": "hud",
                "name": "HUD",
                "root": {
                    "id": "root",
                    "kind": "container",
                    "style": { "direction": "row", "justifyContent": "flex-start", "alignItems": "flex-start" },
                    "children": [
                        {
                            "id": "white_chip",
                            "kind": "panel",
                            "style": {
                                "width": 44.0,
                                "height": 44.0,
                                "background": "#ffffff",
                                "borderColor": "#ffffff",
                                "borderWidth": 2.0,
                                "borderRadius": 0.0
                            }
                        }
                    ]
                }
            }
        });
        parse_scene_json(&json.to_string()).expect("parse postfx test scene")
    };

    let mut renderer = WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init renderer");
    let cam = CameraOverride {
        eye: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let w = 320;
    let h = 180;

    let world_hi = World::from_scene(build_scene(2.0, 0.0, false), None, 1);
    let world_lo = World::from_scene(build_scene(0.5, 0.0, false), None, 1);
    let img_hi = render_rgba(&mut renderer, &world_hi, w, h, cam.clone());
    let img_lo = render_rgba(&mut renderer, &world_lo, w, h, cam.clone());
    let mid_hi = sample_avg_luma(&img_hi, w / 2, h / 2, 4);
    let mid_lo = sample_avg_luma(&img_lo, w / 2, h / 2, 4);
    assert!(
        mid_hi > mid_lo + 40.0,
        "expected exposure 2.0 ({mid_hi}) brighter than 0.5 ({mid_lo})"
    );

    let world_vig_on = World::from_scene(build_scene(1.05, 0.9, true), None, 1);
    let mut scene_vig_off = build_scene(1.05, 0.0, false);
    if let Some(env) = scene_vig_off.meta.environment.as_mut() {
        env.post_fx = Some(PostFxConfig {
            enabled: true,
            exposure: 1.05,
            vignette: 0.0,
            bloom: Some(BloomConfig {
                enabled: false,
                ..Default::default()
            }),
            ..Default::default()
        });
    }
    let world_vig_off = World::from_scene(scene_vig_off, None, 1);

    let img_vig_on = render_rgba(&mut renderer, &world_vig_on, w, h, cam.clone());
    let img_vig_off = render_rgba(&mut renderer, &world_vig_off, w, h, cam);

    // Bottom-right corner (away from top-left HUD) must darken strongly with vignette=0.9.
    let corner_on = sample_avg_luma(&img_vig_on, w - 4, h - 4, 2);
    let corner_off = sample_avg_luma(&img_vig_off, w - 4, h - 4, 2);
    assert!(
        corner_on + 40.0 < corner_off,
        "expected vignette=0.9 corner ({corner_on}) darker than vignette=0.0 corner ({corner_off})"
    );

    // Top-left white HUD chip sits in a heavily vignetted corner but runs AFTER Post-FX,
    // so it must remain pure crisp white.
    let hud_px = img_vig_on.get_pixel(16, 16).0;
    let _ = fs::remove_dir_all(&dir);
    assert!(
        hud_px[0] > 245 && hud_px[1] > 245 && hud_px[2] > 245,
        "expected crisp un-vignetted white HUD chip, got {hud_px:?}"
    );
}
