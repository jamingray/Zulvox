use std::fs;
use std::path::PathBuf;

use zulvox_contract::parse_scene_json;
use zulvox_query::{CameraOverride, InspectRequest, RenderFrameRequest};
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "zulvox-custom-shader-{tag}-{}",
        uuid::Uuid::new_v4()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("shaders")).expect("create shaders dir");
    dir
}

fn build_scene(shader_key: Option<&str>, with_param: bool) -> zulvox_contract::SceneDocument {
    let mut mesh_a = serde_json::json!({
        "asset": "builtin:box",
        "color": "#334155"
    });
    if let Some(sk) = shader_key {
        mesh_a["shader"] = serde_json::json!(sk);
        if with_param {
            mesh_a["shaderParams"] = serde_json::json!({
                "p0": [1.0, 0.0, 1.0, 1.0]
            });
        }
    }

    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "CustomShaderTest",
            "space": "3d",
            "bounds": { "min": [-20.0, -10.0, -20.0], "max": [20.0, 20.0, 20.0] },
            "environment": {
                "skyColor": "#0b1120",
                "ambientColor": "#94a3b8",
                "ambientIntensity": 0.4
            }
        },
        "assets": {
            "sh_magenta": { "kind": "shader", "path": "shaders/magenta.shader.wgsl" },
            "sh_bad": { "kind": "shader", "path": "shaders/bad.shader.wgsl" }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [2.0, 10.0, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "light": { "kind": "directional", "color": "#ffffff", "intensity": 2.2 }
                }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 0.0, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": {
                        "kind": "fixed",
                        "projection": "perspective",
                        "fov": 45.0,
                        "primary": true,
                        "near": 0.1,
                        "far": 100.0
                    }
                }
            },
            {
                "id": "a_custom",
                "name": "CustomBox",
                "transform": { "position": [-1.5, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.6, 1.6, 1.6] },
                "components": {
                    "mesh": mesh_a
                }
            },
            {
                "id": "b_standard",
                "name": "StandardBox",
                "transform": { "position": [1.5, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.6, 1.6, 1.6] },
                "components": {
                    "mesh": { "asset": "builtin:box", "color": "#334155" }
                }
            }
        ]
    });

    parse_scene_json(&scene_json.to_string()).expect("parse custom shader test scene")
}

#[test]
fn custom_wgsl_shader_renders_and_falls_back_cleanly_without_pipeline_leak() {
    let dir = temp_dir("render");
    fs::write(
        dir.join("shaders/magenta.shader.wgsl"),
        r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    return in.p0;
}
"#,
    )
    .expect("write magenta shader");
    fs::write(
        dir.join("shaders/bad.shader.wgsl"),
        r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    loop {
        break;
    }
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
"#,
    )
    .expect("write bad shader");

    let mut renderer =
        WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init offscreen renderer");
    let cam = CameraOverride {
        eye: [0.0, 0.0, 6.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: Some(45.0),
        ortho_size: None,
    };
    let req = RenderFrameRequest {
        width: Some(320),
        height: Some(180),
        camera: Some(cam.clone()),
        ..Default::default()
    };

    // 1. Baseline standard PBR render.
    let world_base = World::from_scene(build_scene(None, false), None, 1);
    let png_base = renderer.render_png(&world_base, &req).expect("render base");
    let img_base = image::load_from_memory(&png_base.png_bytes)
        .expect("decode base png")
        .to_rgba8();

    // Locate pixel centers via /inspect to verify ID_DEPTH_SHADER_WGSL stride too.
    let world_custom = World::from_scene(build_scene(Some("sh_magenta"), true), None, 1);
    let report = renderer
        .inspect(
            &world_custom,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(cam),
                focus: vec!["a_custom".to_string(), "b_standard".to_string()],
                ..Default::default()
            },
        )
        .expect("inspect custom scene");
    let custom_metrics = report
        .top_visible
        .iter()
        .find(|v| v.id == "a_custom")
        .expect("a_custom visible in /inspect");
    let std_metrics = report
        .top_visible
        .iter()
        .find(|v| v.id == "b_standard")
        .expect("b_standard visible in /inspect");

    // 2. Custom shader render emitting bright magenta via `in.p0`.
    let png_custom = renderer
        .render_png(&world_custom, &req)
        .expect("render custom shader");
    let img_custom = image::load_from_memory(&png_custom.png_bytes)
        .expect("decode custom png")
        .to_rgba8();

    assert_ne!(
        png_base.png_bytes, png_custom.png_bytes,
        "custom shader must measurably alter rendered output"
    );

    let cx = custom_metrics.center_px[0];
    let cy = custom_metrics.center_px[1];
    let px_base_a = img_base.get_pixel(cx, cy).0;
    let px_custom_a = img_custom.get_pixel(cx, cy).0;
    assert!(
        px_custom_a[0] > 180 && px_custom_a[1] < 30 && px_custom_a[2] > 180,
        "expected bright magenta from custom shader p0, got {px_custom_a:?} (base was {px_base_a:?})"
    );

    // Adjacent standard mesh rendered right after `a_custom` must remain completely untouched.
    let sx = std_metrics.center_px[0];
    let sy = std_metrics.center_px[1];
    let px_base_b = img_base.get_pixel(sx, sy).0;
    let px_custom_b = img_custom.get_pixel(sx, sy).0;
    assert_eq!(
        px_base_b, px_custom_b,
        "custom shader pipeline leaked onto standard mesh b_standard"
    );

    // 3. Invalid / sandbox-violating shader falls back cleanly to standard PBR without panicking.
    let world_bad = World::from_scene(build_scene(Some("sh_bad"), false), None, 1);
    let png_bad = renderer
        .render_png(&world_bad, &req)
        .expect("invalid shader must fall back to standard PBR");
    assert_eq!(
        png_base.png_bytes, png_bad.png_bytes,
        "invalid custom shader must fall back identically to standard PBR"
    );

    let _ = fs::remove_dir_all(&dir);
}
