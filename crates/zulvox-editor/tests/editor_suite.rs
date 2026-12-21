use std::collections::HashSet;
use std::path::PathBuf;

use egui::{Pos2, Rect, Vec2};
use zulvox_contract::TransformDoc;
use zulvox_editor::app::{EditorConfig, capture_editor_screenshot};
use zulvox_editor::gizmo::{
    GizmoAxis, GizmoMode, apply_gizmo_drag, pick_gizmo_axis, project_gizmo,
};
use zulvox_query::CameraBasisInfo;

fn test_camera() -> CameraBasisInfo {
    CameraBasisInfo {
        entity_id: None,
        projection: "perspective".to_string(),
        eye: [0.0, 2.5, 8.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 55.0,
        ortho_size: 12.0,
        near: 0.1,
        far: 200.0,
        pixels_per_unit: 16.0,
        pixel_snap: false,
    }
}

#[test]
fn gizmo_projection_and_axis_hit_test() {
    let cam = test_camera();
    let vp = Rect::from_min_size(Pos2::new(200.0, 40.0), Vec2::new(800.0, 500.0));
    let geom = project_gizmo(&cam, [0.0, 0.0, 0.0], vp);
    assert!(geom.visible, "gizmo at world origin should be visible");

    for axis in GizmoAxis::ALL {
        let ap = geom.axes.iter().find(|a| a.axis == axis).unwrap();
        if ap.valid {
            let mid = Pos2::new(
                (geom.origin.x + ap.end.x) * 0.5,
                (geom.origin.y + ap.end.y) * 0.5,
            );
            let picked = pick_gizmo_axis(&geom, GizmoMode::Translate, mid, 12.0);
            assert_eq!(picked, Some(axis), "expected to hit axis {axis:?}");
        }
    }

    // Far away pointer misses all axes.
    assert_eq!(
        pick_gizmo_axis(&geom, GizmoMode::Translate, Pos2::new(210.0, 50.0), 8.0),
        None
    );

    // Rotate ring hit test hits the X/Y/Z ring when sampling directly on a projected point.
    let (ring_axis, pts) = &geom.rings[0];
    assert!(!pts.is_empty());
    let sample = pts[pts.len() / 4];
    let picked_ring = pick_gizmo_axis(&geom, GizmoMode::Rotate, sample, 14.0);
    assert!(
        picked_ring.is_some(),
        "expected to hit a rotation ring near {ring_axis:?}"
    );
}

#[test]
fn gizmo_drag_translate_rotate_scale_with_snap() {
    let cam = test_camera();
    let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
    let geom = project_gizmo(&cam, [0.0, 0.0, 0.0], vp);
    let start = TransformDoc::default();

    let ax_x = geom.axes.iter().find(|a| a.axis == GizmoAxis::X).unwrap();
    let one_meter_px = ax_x.dir_2d * (ax_x.px_per_meter * 1.13);
    let moved_free = apply_gizmo_drag(
        &start,
        GizmoMode::Translate,
        GizmoAxis::X,
        &geom,
        one_meter_px,
        false,
    );
    assert!((moved_free.position[0] - 1.13).abs() < 0.05);
    assert!(moved_free.position[1].abs() < 0.001);

    let moved_snap = apply_gizmo_drag(
        &start,
        GizmoMode::Translate,
        GizmoAxis::X,
        &geom,
        one_meter_px,
        true,
    );
    assert!(
        (moved_snap.position[0] - 1.25).abs() < 0.001,
        "expected 0.25m snap, got {}",
        moved_snap.position[0]
    );

    // Scale with snap rounds to 0.25 steps and stays >= 0.25.
    let scaled_up = apply_gizmo_drag(
        &start,
        GizmoMode::Scale,
        GizmoAxis::X,
        &geom,
        ax_x.dir_2d * (ax_x.px_per_meter * 0.6),
        true,
    );
    assert!(
        (scaled_up.scale[0] - 1.5).abs() < 0.001,
        "expected 1.5 scale, got {}",
        scaled_up.scale[0]
    );
    let scaled_min = apply_gizmo_drag(
        &start,
        GizmoMode::Scale,
        GizmoAxis::X,
        &geom,
        ax_x.dir_2d * (-ax_x.px_per_meter * 5.0),
        true,
    );
    assert!(scaled_min.scale[0] >= 0.25);

    // Rotate with snap produces unit quaternion rotated by multiple of 15 degrees.
    let rotated = apply_gizmo_drag(
        &start,
        GizmoMode::Rotate,
        GizmoAxis::Y,
        &geom,
        Vec2::new(50.0, 0.0),
        true,
    );
    let q_len = rotated.rotation.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((q_len - 1.0).abs() < 1e-4);
    assert!(rotated.rotation != start.rotation);
}

#[test]
fn offscreen_editor_screenshot_renders_highland_quest() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let project_dir = manifest_dir
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("highland-quest-3d");
    let out_png = std::env::temp_dir().join(format!(
        "zulvox_editor_test_{}.png",
        uuid::Uuid::new_v4().simple()
    ));
    let png_bytes = capture_editor_screenshot(
        EditorConfig {
            project_dir,
            initial_selection: Some("player".to_string()),
            width: 960,
            height: 540,
        },
        &out_png,
    )
    .expect("offscreen editor screenshot should succeed");

    // Clean up temp PNG regardless of assertion outcome.
    let _ = std::fs::remove_file(&out_png);

    // Valid PNG magic header.
    assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    let img = image::load_from_memory(&png_bytes)
        .expect("decode PNG")
        .to_rgba8();
    assert_eq!(img.dimensions(), (960, 540));

    // Check distinct colors in both left panel chrome and center 3D viewport.
    let mut panel_colors = HashSet::new();
    for y in 60..280 {
        for x in 10..180 {
            let p = img.get_pixel(x, y);
            panel_colors.insert((p[0] / 4, p[1] / 4, p[2] / 4));
        }
    }
    let mut vp_colors = HashSet::new();
    for y in 80..320 {
        for x in 300..660 {
            let p = img.get_pixel(x, y);
            vp_colors.insert((p[0] / 8, p[1] / 8, p[2] / 8));
        }
    }
    assert!(
        panel_colors.len() >= 4,
        "left panel chrome looks flat ({} color buckets)",
        panel_colors.len()
    );
    assert!(
        vp_colors.len() >= 8,
        "center viewport looks flat/blank ({} color buckets)",
        vp_colors.len()
    );
}
