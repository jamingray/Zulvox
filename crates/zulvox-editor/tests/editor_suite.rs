use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use egui::{Pos2, Rect, Vec2};
use zulvox_contract::{
    Component, DxrConfig, EnvironmentConfig, LightComponent, LightKind, MeshComponent,
    RayTracingMode, TransformDoc,
};
use zulvox_editor::app::{
    EditorApp, EditorConfig, InspectorTab, SupervisorTab, capture_editor_screenshot,
};
use zulvox_editor::browser::{BrowserDragPayload, viewport_uv_to_world_pos};
use zulvox_editor::gizmo::{
    GizmoAxis, GizmoMode, apply_gizmo_drag, pick_gizmo_axis, project_gizmo,
};
use zulvox_query::CameraBasisInfo;
use zulvox_workspace::Workspace;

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
            initial_inspector_tab: None,
            initial_supervisor_tab: None,
            initial_code_file: None,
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

struct TempEditorProject {
    dir: PathBuf,
}

impl TempEditorProject {
    fn create(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_editor_v17_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        Workspace::create(&dir, "3d-starter", Some("V17EditorTest")).expect("create starter");
        Self { dir }
    }
}

impl Drop for TempEditorProject {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn default_cfg(dir: PathBuf) -> EditorConfig {
    EditorConfig {
        project_dir: dir,
        initial_selection: None,
        width: 960,
        height: 540,
        initial_inspector_tab: None,
        initial_supervisor_tab: None,
        initial_code_file: None,
    }
}

#[test]
fn component_editors_commit_mesh_light_and_environment_with_revert() {
    let proj = TempEditorProject::create("components");
    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");

    // Add a light entity and verify commit + update.
    app.add_light_entity();
    let light_id = app.selected_entity.clone().expect("light selected");
    assert!(app.scene_doc.entity(&light_id).is_some());
    let updated_light = Component::Light(LightComponent {
        kind: LightKind::Point,
        color: "#38bdf8".to_string(),
        intensity: 9.5,
        range: Some(24.0),
        angle_deg: None,
        cast_shadow: true,
    });
    let rev_l = app
        .commit_entity_component(&light_id, "light", updated_light)
        .expect("commit light");
    let saved_l = app
        .workspace
        .read_scene(None)
        .expect("read scene")
        .entity(&light_id)
        .expect("light entity")
        .components
        .get("light")
        .cloned();
    assert!(matches!(
        saved_l,
        Some(Component::Light(l)) if (l.intensity - 9.5).abs() < 1e-4 && l.cast_shadow
    ));

    // Commit a PBR mesh component and remove it.
    let mesh = Component::Mesh(MeshComponent {
        asset: "builtin:sphere".to_string(),
        material: None,
        color: Some("#f59e0b".to_string()),
        cast_shadow: true,
        receive_shadow: true,
        shader: None,
        shader_params: BTreeMap::new(),
        albedo_map: None,
        normal_map: None,
        metallic_roughness_map: None,
        emissive_map: None,
        ao_map: None,
        metallic: Some(0.9),
        roughness: Some(0.15),
        normal_scale: None,
        emissive: None,
        emissive_strength: None,
    });
    app.commit_entity_component(&light_id, "mesh", mesh)
        .expect("commit mesh");
    assert!(
        app.scene_doc
            .entity(&light_id)
            .expect("ent")
            .components
            .contains_key("mesh")
    );
    app.remove_entity_component(&light_id, "mesh")
        .expect("remove mesh");
    assert!(
        !app.scene_doc
            .entity(&light_id)
            .expect("ent")
            .components
            .contains_key("mesh")
    );

    // Commit environment config with DXR/SVGF settings and revert.
    let env = EnvironmentConfig {
        sky_color: Some("#0a1020".to_string()),
        ambient_intensity: Some(0.32),
        dxr: Some(DxrConfig {
            enabled: true,
            mode: RayTracingMode::PathTracing,
            svgf_enabled: true,
            svgf_passes: 4,
            path_trace_bounces: 4,
            ..DxrConfig::default()
        }),
        ..EnvironmentConfig::default()
    };
    let rev_env = app.commit_environment(env.clone()).expect("commit env");
    assert_eq!(app.scene_doc.meta.environment, Some(env));
    app.workspace.revert("human", &rev_env).expect("revert env");
    app.workspace.revert("human", &rev_l).expect("revert light");
}

#[test]
fn asset_browser_drop_prefab_and_mesh_spawns_entities_at_ray_hit() {
    let cam = test_camera();
    let hit = viewport_uv_to_world_pos(&cam, [0.5, 0.5], false, 0.0, true);
    assert!(hit[0].abs() < 0.01 && hit[1].abs() < 0.01);

    let proj = TempEditorProject::create("drop");
    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");
    let before = app.scene_doc.entities.len();

    // Drop a built-in mesh at viewport center.
    let spawned_mesh = app
        .drop_asset_at_viewport_uv(
            BrowserDragPayload::Mesh {
                asset_spec: "builtin:capsule".to_string(),
                rel_path: None,
                label: "capsule".to_string(),
            },
            [0.5, 0.5],
        )
        .expect("drop mesh");
    assert_eq!(app.scene_doc.entities.len(), before + 1);
    assert_eq!(app.selected_entity.as_deref(), Some(spawned_mesh.as_str()));

    // Save selected as prefab, then drop the prefab back into the scene.
    app.save_selected_as_prefab();
    let prefabs = app.workspace.list_prefabs().expect("list prefabs");
    assert_eq!(prefabs.len(), 1);
    let spawned_prefab = app
        .drop_asset_at_viewport_uv(
            BrowserDragPayload::Prefab {
                rel_path: prefabs[0].clone(),
                label: "capsule_prefab".to_string(),
            },
            [0.65, 0.55],
        )
        .expect("drop prefab");
    assert_eq!(app.scene_doc.entities.len(), before + 2);
    assert!(app.scene_doc.entity(&spawned_prefab).is_some());
}

#[test]
fn embedded_code_editor_validates_and_saves_wgsl_and_ts() {
    let proj = TempEditorProject::create("code");
    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");

    // Create WGSL shader from template, verify OK, break it, verify blocked save, fix & save.
    let sh_path = app
        .create_shader_from_template("Editor Glow", "crystal_pulse")
        .expect("create shader");
    assert!(sh_path.ends_with(".shader.wgsl"));
    assert_eq!(app.code_editor.last_check_ok, Some(true));

    let valid_src = app.code_editor.buffer.clone();
    app.code_editor.buffer = "fn broken( { not valid wgsl".to_string();
    assert!(!app.check_open_code());
    assert!(app.save_and_reload_open_code().is_err());

    app.code_editor.buffer = format!("{valid_src}\n// edited ok\n");
    assert!(app.save_and_reload_open_code().is_ok());
    assert!(
        app.workspace
            .read_text_file(&sh_path)
            .expect("read saved shader")
            .contains("// edited ok")
    );

    // Create TS script, check OK, break syntax, verify blocked save, restore & save.
    let ts_path = app.create_new_script("spin helper").expect("create script");
    assert!(ts_path.ends_with(".ts"));
    assert_eq!(app.code_editor.last_check_ok, Some(true));

    let valid_ts = app.code_editor.buffer.clone();
    app.code_editor.buffer = "export function oops( { ".to_string();
    assert!(!app.check_open_code());
    assert!(app.save_and_reload_open_code().is_err());

    app.code_editor.buffer = format!("{valid_ts}\n// ts ok\n");
    assert!(app.save_and_reload_open_code().is_ok());
}

#[test]
fn offscreen_editor_screenshots_cover_all_v17_views() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.join("..").join("..");
    let cases = [
        (
            root.join("benchmarks").join("dxr-rtx-showcase-3d"),
            None,
            Some(InspectorTab::Graphics),
            Some(SupervisorTab::AssetsPrefabs),
            None,
        ),
        (
            root.join("benchmarks").join("shader-sanctum-3d"),
            None,
            Some(InspectorTab::Environment),
            Some(SupervisorTab::CodeEditor),
            Some("assets/shaders/crystal_pulse.shader.wgsl".to_string()),
        ),
    ];
    for (idx, (dir, sel, insp, sup, code_file)) in cases.into_iter().enumerate() {
        let out_png = std::env::temp_dir().join(format!(
            "zulvox_v17_view_{idx}_{}.png",
            uuid::Uuid::new_v4().simple()
        ));
        let png = capture_editor_screenshot(
            EditorConfig {
                project_dir: dir,
                initial_selection: sel,
                width: 960,
                height: 540,
                initial_inspector_tab: insp,
                initial_supervisor_tab: sup,
                initial_code_file: code_file,
            },
            &out_png,
        )
        .expect("capture v17 editor screenshot");
        let _ = std::fs::remove_file(&out_png);
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
        assert!(png.len() > 15_000, "unexpectedly tiny png: {}", png.len());
    }
}
