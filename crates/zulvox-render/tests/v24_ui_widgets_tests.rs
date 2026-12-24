use zulvox_contract::parse_scene_json;
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

#[test]
fn v24_all_new_ui_widgets_focus_ring_dropdown_popup_and_transitions_render() {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "UiV24WidgetsTest",
            "space": "3d",
            "tickRate": 60,
            "strings": {}
        },
        "entities": [
            {
                "id": "cam",
                "name": "Camera",
                "transform": { "position": [0.0, 2.0, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": { "kind": "fixed", "projection": "perspective", "fov": 55.0, "primary": true }
                }
            },
            {
                "id": "floor",
                "name": "Floor",
                "transform": { "position": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [10.0, 1.0, 10.0] },
                "components": {
                    "mesh": { "asset": "builtin:box", "color": "#1e293b" }
                }
            }
        ],
        "ui": {
            "schemaVersion": 1,
            "id": "ui_v24_test",
            "name": "UI v2.4 Test",
            "root": {
                "id": "root",
                "kind": "container",
                "style": { "width": 640.0, "height": 480.0, "padding": [24.0, 24.0, 24.0, 24.0], "gap": 12.0, "direction": "column" },
                "children": [
                    {
                        "id": "sld_vol",
                        "kind": "slider",
                        "text": "Master Volume",
                        "value": 0.65,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "action": "ui-audio-bus:master",
                        "focusNeighbors": { "down": "tog_fx" },
                        "style": {
                            "width": 260.0,
                            "height": 34.0,
                            "transitions": [
                                { "property": "opacity", "durationMs": 180.0, "easing": "ease-out" }
                            ]
                        }
                    },
                    {
                        "id": "tog_fx",
                        "kind": "toggle",
                        "text": "Sky-Lift Patrol",
                        "checked": true,
                        "action": "toggle-skylift",
                        "focusNeighbors": { "up": "sld_vol", "down": "dd_mode" },
                        "style": { "width": 220.0, "height": 30.0 }
                    },
                    {
                        "id": "dd_mode",
                        "kind": "dropdown",
                        "options": ["Windowed", "Borderless", "Fullscreen"],
                        "selectedIndex": 1,
                        "action": "ui-graphics-window-mode",
                        "focusNeighbors": { "up": "tog_fx", "down": "txt_name" },
                        "style": { "width": 220.0, "height": 32.0 }
                    },
                    {
                        "id": "txt_name",
                        "kind": "text-input",
                        "text": "Aether",
                        "placeholder": "Pilot name...",
                        "maxLength": 24,
                        "focusNeighbors": { "up": "dd_mode" },
                        "style": { "width": 220.0, "height": 32.0 }
                    },
                    {
                        "id": "sv_log",
                        "kind": "scroll-view",
                        "scrollY": 16.0,
                        "style": { "width": 260.0, "height": 90.0, "overflowY": "scroll", "background": "#0f172aee", "borderWidth": 1.0, "borderColor": "#334155ff", "padding": [8.0, 8.0, 8.0, 8.0], "gap": 6.0, "direction": "column" },
                        "children": [
                            { "id": "log_1", "kind": "text", "text": "Line 1: Systems online" },
                            { "id": "log_2", "kind": "text", "text": "Line 2: Sky-lift docked" },
                            { "id": "log_3", "kind": "text", "text": "Line 3: Optics calibrated" },
                            { "id": "log_4", "kind": "text", "text": "Line 4: Audio bus active" },
                            { "id": "log_5", "kind": "text", "text": "Line 5: Beacon ready" }
                        ]
                    }
                ]
            }
        }
    });

    let scene =
        parse_scene_json(&serde_json::to_string(&scene_json).unwrap()).expect("parse scene");
    let world = World::from_scene(scene, None, 1);

    let Ok(mut renderer) = WgpuRenderer::new_offscreen(None) else {
        eprintln!("no GPU adapter available; skipping v24_ui_widgets_tests");
        return;
    };
    renderer.set_ui_focus_state(
        Some("sld_vol".to_string()),
        Some("dd_mode".to_string()),
        Some("txt_name".to_string()),
        0.016,
    );

    let scope = renderer
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let frame = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(640),
                height: Some(480),
                ..Default::default()
            },
        )
        .expect("render png with v2.4 UI widgets");
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");

    let img = image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8();
    assert_eq!((img.width(), img.height()), (640, 480));

    let n = (img.width() * img.height()) as f32;
    let luma = |px: [u8; 4]| 0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32;
    let mean = img.pixels().map(|p| luma(p.0)).sum::<f32>() / n;
    let stddev = (img
        .pixels()
        .map(|p| {
            let d = luma(p.0) - mean;
            d * d
        })
        .sum::<f32>()
        / n)
        .sqrt();
    assert!(
        stddev > 12.0,
        "expected rich widget rendering variance, got stddev={stddev}"
    );
}
