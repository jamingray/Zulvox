use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use egui::{Pos2, Rect, Vec2};
use zulvox_contract::{
    CameraComponent, CameraKind, Component, ControllerComponent, ControllerKind, DxrConfig,
    EnvironmentConfig, GraphicsQualityPreset, GraphicsSettings, LightComponent, LightKind,
    MeshComponent, MovementSpace, ProjectKind, ProjectTemplate, RayTracingMode, TransformDoc,
    UpscalerMode,
};
use zulvox_editor::app::{
    EDITOR_BG_COLOR, EditorApp, EditorConfig, InspectorTab, PendingDialogKind, SupervisorTab,
    VIEWPORT_TEX_ID, apply_studio_theme, capture_app_screenshot, capture_editor_screenshot,
};
use zulvox_editor::browser::{AssetCategory, BrowserDragPayload, viewport_uv_to_world_pos};
use zulvox_editor::dialogs::{DialogCallKind, MockFileDialogProvider};
use zulvox_editor::egui_wgpu::EguiWgpuPainter;
use zulvox_editor::gizmo::{
    GizmoAxis, GizmoMode, apply_gizmo_drag, pick_gizmo_axis, project_gizmo,
};
use zulvox_editor::menus::EntityCreateKind;
use zulvox_editor::settings::{EditorPreferences, ProjectSettingsModalState, SettingsModalKind};
use zulvox_query::CameraBasisInfo;
use zulvox_render::WgpuRenderer;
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

    assert_eq!(
        pick_gizmo_axis(&geom, GizmoMode::Translate, Pos2::new(210.0, 50.0), 8.0),
        None
    );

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
    let mut app = EditorApp::open(EditorConfig {
        project_dir: Some(project_dir),
        initial_selection: Some("player".to_string()),
        width: 960,
        height: 540,
        initial_inspector_tab: None,
        initial_supervisor_tab: None,
        initial_code_file: None,
    })
    .expect("open highland-quest-3d");
    app.prefs.ui_scale = 1.0;
    let png_bytes = capture_app_screenshot(&mut app, 960, 540, &out_png)
        .expect("offscreen editor screenshot should succeed");

    let _ = std::fs::remove_file(&out_png);

    assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    let img = image::load_from_memory(&png_bytes)
        .expect("decode PNG")
        .to_rgba8();
    assert_eq!(img.dimensions(), (960, 540));

    // Verify non-overlapping panel rects & legible minimum dimensions.
    let rects = app.panel_rects();
    let menu = rects.menu_bar.expect("menu bar rect");
    let toolbar = rects.toolbar.expect("toolbar rect");
    let hier = rects.hierarchy.expect("hierarchy rect");
    let insp = rects.inspector.expect("inspector rect");
    let sup = rects.supervisor.expect("supervisor rect");
    let vp = rects.viewport.expect("viewport rect");
    assert!(menu.height() >= 20.0);
    assert!(toolbar.height() >= 28.0);
    assert!(hier.width() >= 180.0 && hier.height() >= 150.0);
    assert!(insp.width() >= 250.0 && insp.height() >= 150.0);
    assert!(sup.height() >= 120.0);
    assert!(vp.width() >= 200.0 && vp.height() >= 150.0);
    assert!(!hier.is_negative() && !vp.is_negative());
    assert!(
        hier.intersect(vp).area() <= 1.0,
        "hierarchy {hier:?} overlaps viewport {vp:?}"
    );
    assert!(
        insp.intersect(vp).area() <= 1.0,
        "inspector {insp:?} overlaps viewport {vp:?}"
    );
    assert!(
        sup.intersect(vp).area() <= 1.0,
        "supervisor {sup:?} overlaps viewport {vp:?}"
    );
    assert!(
        menu.intersect(toolbar).area() <= 1.0,
        "menu {menu:?} overlaps toolbar {toolbar:?}"
    );

    let mut panel_colors = HashSet::new();
    for y in 75..280 {
        for x in 10..180 {
            let p = img.get_pixel(x, y);
            panel_colors.insert((p[0] / 4, p[1] / 4, p[2] / 4));
        }
    }
    let mut vp_colors = HashSet::new();
    for y in 100..320 {
        for x in 300..620 {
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

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "zulvox_editor_r3_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        )))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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
        project_dir: Some(dir),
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

    // Commit CameraComponent and ControllerComponent with R2 fields.
    let cam = Component::Camera(CameraComponent {
        kind: CameraKind::ThirdPerson,
        primary: false,
        target: Some("player".to_string()),
        distance: Some(7.5),
        mouse_sensitivity: Some(0.22),
        min_pitch_deg: Some(-45.0),
        max_pitch_deg: Some(65.0),
        lock_cursor: Some(true),
        ..CameraComponent::default()
    });
    app.commit_entity_component(&light_id, "camera", cam)
        .expect("commit camera");
    let ctrl = Component::Controller(ControllerComponent {
        kind: ControllerKind::Character3d,
        speed: 8.0,
        jump: 6.5,
        turn_speed_deg: Some(540.0),
        face_movement: Some(true),
        movement_space: Some(MovementSpace::CameraRelative),
        ..ControllerComponent::default()
    });
    app.commit_entity_component(&light_id, "controller", ctrl)
        .expect("commit controller");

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
        alpha_mode: None,
        alpha_cutoff: None,
        opacity: None,
        transmission: None,
        ior: None,
        double_sided: None,
        outline: None,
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
fn welcome_mode_new_project_wizard_and_mock_dialogs() {
    let guard = TempDirGuard::new("wizard_root");
    std::fs::create_dir_all(&guard.0).expect("mkdir");

    // Launch without project_dir -> opens Welcome Overlay cleanly.
    let mut app = EditorApp::open(EditorConfig::welcome(1280, 720)).expect("open welcome");
    app.set_persist_prefs(false);
    app.prefs.ui_scale = 1.0;
    assert!(!app.workspace.is_open());
    assert!(app.show_welcome_overlay);

    // Wire MockFileDialogProvider for Browse Location.
    let mock = Arc::new(MockFileDialogProvider::new());
    mock.push_folder(Some(guard.0.clone()));
    app.set_dialog_provider(mock.clone());

    app.open_new_project_wizard();
    assert!(app.new_project_modal.open);
    app.trigger_wizard_browse_location();
    assert_eq!(app.new_project_modal.location_dir, guard.0);
    app.new_project_modal.project_name = "Orbital Test!".to_string();
    app.new_project_modal.selected_template = ProjectTemplate::all()[0].to_string(); // "3d-starter"
    assert_eq!(
        app.new_project_modal.computed_target_dir(),
        guard.0.join("orbital-test")
    );

    // Capture screenshot with New Project Wizard open over Welcome screen.
    let wizard_png = std::env::temp_dir().join(format!(
        "zulvox_wizard_{}.png",
        uuid::Uuid::new_v4().simple()
    ));
    let w_bytes = capture_app_screenshot(&mut app, 1280, 720, &wizard_png)
        .expect("capture wizard screenshot");
    let _ = std::fs::remove_file(&wizard_png);
    assert!(w_bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    let w_img = image::load_from_memory(&w_bytes).unwrap().to_rgba8();
    let mut center_buckets = HashSet::new();
    for y in 200..520 {
        for x in 380..900 {
            let p = w_img.get_pixel(x, y);
            center_buckets.insert((p[0] / 8, p[1] / 8, p[2] / 8));
        }
    }
    assert!(
        center_buckets.len() >= 5,
        "wizard modal looks blank ({} buckets)",
        center_buckets.len()
    );

    // Create & Open project from wizard.
    let created_dir = app
        .create_project_from_wizard()
        .expect("create project from wizard");
    assert!(app.workspace.is_open());
    assert!(!app.show_welcome_overlay);
    assert!(!app.new_project_modal.open);
    assert_eq!(app.workspace.manifest().name, "Orbital Test!");
    assert_eq!(app.workspace.manifest().kind, ProjectKind::ThreeD);
    assert!(created_dir.join("zulvox.project.json").is_file());

    // Create a second project ("2d-starter") and open it via MockFileDialogProvider::pick_project_file.
    let second_dir = guard.0.join("second-2d");
    Workspace::create(&second_dir, "2d-starter", Some("Second2D")).expect("create 2d");
    mock.push_project_file(Some(second_dir.join("zulvox.project.json")));
    assert!(app.trigger_native_open_project().expect("open project"));
    assert_eq!(app.workspace.manifest().name, "Second2D");
    assert_eq!(app.workspace.manifest().kind, ProjectKind::TwoD);

    // Open Scene via MockFileDialogProvider::pick_scene_file.
    mock.push_scene_file(Some(second_dir.join("scenes").join("main.scene.json")));
    assert!(app.trigger_native_open_scene().expect("open scene"));

    // Import Asset (.obj and .ts) via MockFileDialogProvider::pick_import_asset.
    let obj_src = guard.0.join("test_crate.obj");
    std::fs::write(
        &obj_src,
        "v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5\nf 1 2 3\nf 1 3 4\n",
    )
    .expect("write obj");
    mock.push_import_asset(Some(obj_src));
    let imported_mesh = app
        .trigger_native_import()
        .expect("native import")
        .expect("path returned");
    assert!(imported_mesh.ends_with(".glb"));
    assert!(
        app.asset_catalog
            .iter()
            .any(|e| e.kind == AssetCategory::Meshes && e.rel_path == imported_mesh)
    );

    let ts_src = guard.0.join("helper_mod.ts");
    std::fs::write(&ts_src, "export function ping(): number { return 1; }\n").expect("write ts");
    let imported_ts = app
        .trigger_native_import_with(&ts_src, false)
        .expect("import ts");
    assert_eq!(imported_ts, "scripts/helper_mod.ts");

    assert_eq!(
        mock.calls(),
        vec![
            DialogCallKind::Folder,
            DialogCallKind::ProjectFile,
            DialogCallKind::SceneFile,
            DialogCallKind::ImportAsset,
        ]
    );
}

#[test]
fn settings_preferences_project_manifest_and_graphics_modal() {
    let proj = TempEditorProject::create("settings");
    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.prefs.ui_scale = 1.0;

    // EditorPreferences round-trip to explicit temp file + APPDATA path check.
    let prefs_file = proj.dir.join("test_editor_prefs.json");
    let mut prefs = EditorPreferences::default();
    prefs.grid_snap = true;
    prefs.translate_snap = 0.5;
    prefs.viewport_fov_deg = 68.0;
    prefs.show_bounds = true;
    prefs.ui_scale = 1.1;
    prefs.push_recent(&proj.dir);
    prefs.save_to(&prefs_file).expect("save prefs");
    let loaded = EditorPreferences::load_from(&prefs_file);
    assert_eq!(loaded.grid_snap, true);
    assert!((loaded.translate_snap - 0.5).abs() < 1e-4);
    assert!((loaded.viewport_fov_deg - 68.0).abs() < 1e-4);
    assert_eq!(loaded.recent_projects.len(), 1);
    assert!(
        EditorPreferences::prefs_path()
            .to_string_lossy()
            .contains("Zulvox")
    );

    // Project Settings modal -> update_manifest round-trip.
    app.open_settings_modal(SettingsModalKind::ProjectSettings);
    assert_eq!(
        app.active_settings_modal,
        Some(SettingsModalKind::ProjectSettings)
    );
    let mut state = ProjectSettingsModalState::from_manifest(app.workspace.manifest());
    state.draft.name = "Updated Studio Game".to_string();
    state.draft.physics.tick_rate = 120;
    state.draft.render.profile = "hd".to_string();
    state.draft.window.width = 1920;
    state.draft.window.height = 1080;
    app.apply_project_manifest_settings(state.draft)
        .expect("apply manifest");

    let reopened = Workspace::open(&proj.dir).expect("reopen");
    assert_eq!(reopened.manifest().name, "Updated Studio Game");
    assert_eq!(reopened.manifest().physics.tick_rate, 120);
    assert_eq!(reopened.manifest().render.profile, "hd");
    assert_eq!(reopened.manifest().window.width, 1920);

    // Graphics Settings modal live update & screenshot verification.
    let mut gfx = GraphicsSettings::from_preset(GraphicsQualityPreset::Medium);
    gfx.upscaler = UpscalerMode::Tsr;
    app.apply_graphics_settings_live(gfx);
    assert!(app.graphics_dirty);

    app.open_settings_modal(SettingsModalKind::ProjectSettings);
    let modal_png = std::env::temp_dir().join(format!(
        "zulvox_settings_modal_{}.png",
        uuid::Uuid::new_v4().simple()
    ));
    let m_bytes =
        capture_app_screenshot(&mut app, 1280, 720, &modal_png).expect("capture settings modal");
    let _ = std::fs::remove_file(&modal_png);
    assert!(m_bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    assert!(m_bytes.len() > 20_000);
}

#[test]
fn hierarchy_rename_duplicate_reparent_and_create_presets() {
    let proj = TempEditorProject::create("hierarchy");
    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");

    app.create_entity_preset(EntityCreateKind::Sphere, None);
    let sphere_id = app.selected_entity.clone().expect("sphere selected");
    app.rename_entity(&sphere_id, "Hero Orb").expect("rename");
    assert_eq!(app.scene_doc.entity(&sphere_id).unwrap().name, "Hero Orb");

    app.create_entity_preset(EntityCreateKind::Empty, Some(&sphere_id));
    let child_id = app.selected_entity.clone().expect("child selected");
    assert_eq!(
        app.scene_doc.entity(&child_id).unwrap().parent.as_deref(),
        Some(sphere_id.as_str())
    );

    app.reparent_entity(&child_id, None);
    assert_eq!(app.scene_doc.entity(&child_id).unwrap().parent, None);

    let before = app.scene_doc.entities.len();
    app.duplicate_entity(&sphere_id);
    assert_eq!(app.scene_doc.entities.len(), before + 1);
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
                project_dir: Some(dir),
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

#[test]
fn r3_wizard_dialog_cancel_and_project_settings_boundaries() {
    let guard = TempDirGuard::new("r3_boundaries");
    std::fs::create_dir_all(&guard.0).expect("mkdir");

    let mut app = EditorApp::open(EditorConfig::welcome(1280, 720)).expect("open welcome");
    app.set_persist_prefs(false);

    // Mock dialog returning None (user cancelled every picker) must not panic or mutate state.
    let mock = Arc::new(MockFileDialogProvider::new());
    mock.push_folder(None);
    mock.push_project_file(None);
    app.set_dialog_provider(mock.clone());

    app.open_new_project_wizard();
    let orig_loc = app.new_project_modal.location_dir.clone();
    app.trigger_wizard_browse_location();
    assert_eq!(app.new_project_modal.location_dir, orig_loc);
    assert_eq!(
        app.trigger_native_open_project()
            .expect("cancel open project"),
        false
    );
    assert!(!app.workspace.is_open());

    // Empty / whitespace-only project name must fail validation cleanly and surface modal error.
    app.new_project_modal.project_name = "   ".to_string();
    assert!(app.create_project_from_wizard().is_err());
    assert!(app.new_project_modal.error.is_some());
    assert!(app.new_project_modal.open);

    // Invalid parent location (path points to an existing regular file) must return Err without panic.
    let blocking_file = guard.0.join("not_a_dir.txt");
    std::fs::write(&blocking_file, "blocker").expect("write blocker");
    app.new_project_modal.project_name = "Blocked Game".to_string();
    app.new_project_modal.location_dir = blocking_file;
    assert!(app.create_project_from_wizard().is_err());
    assert!(app.new_project_modal.error.is_some());

    // Create a valid project, then test cancel on scene & import dialogs and manifest boundary inputs.
    app.new_project_modal.location_dir = guard.0.clone();
    app.new_project_modal.project_name = "Boundary Check".to_string();
    let created = app
        .create_project_from_wizard()
        .expect("create valid project");
    assert!(created.join("zulvox.project.json").is_file());

    mock.push_scene_file(None);
    mock.push_import_asset(None);
    assert_eq!(
        app.trigger_native_open_scene().expect("cancel open scene"),
        false
    );
    assert_eq!(app.trigger_native_import().expect("cancel import"), None);

    // ProjectSettings: tickRate = 0 must clamp to 1 (never divide-by-zero), and empty startup_scene must error.
    let mut bad_scene = app.workspace.manifest().clone();
    bad_scene.startup_scene = "   ".to_string();
    assert!(app.apply_project_manifest_settings(bad_scene).is_err());

    let mut zero_tick = app.workspace.manifest().clone();
    zero_tick.physics.tick_rate = 0;
    app.apply_project_manifest_settings(zero_tick)
        .expect("tick_rate=0 should clamp cleanly to 1");
    assert_eq!(app.workspace.manifest().physics.tick_rate, 1);
    assert_eq!(app.world.clock.tick_rate, 1);
    assert!(app.world.clock.fixed_dt.is_finite() && (app.world.clock.fixed_dt - 1.0).abs() < 1e-6);
}

fn find_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<Pos2> {
    fn walk(shape: &egui::Shape, needle: &str) -> Option<Pos2> {
        match shape {
            egui::Shape::Text(ts) if ts.galley.job.text.contains(needle) => {
                Some(ts.visual_bounding_rect().center())
            }
            egui::Shape::Vec(children) => children.iter().find_map(|c| walk(c, needle)),
            _ => None,
        }
    }
    shapes.iter().find_map(|cs| walk(&cs.shape, needle))
}

#[test]
fn standalone_welcome_to_new_project_switch_reuses_renderer_and_painter() {
    let guard = TempDirGuard::new("standalone_switch");
    std::fs::create_dir_all(&guard.0).expect("mkdir");

    let w = 1280u32;
    let h = 720u32;
    let mut app = EditorApp::open(EditorConfig::welcome(w, h)).expect("open welcome");
    app.set_persist_prefs(false);
    app.prefs.ui_scale = 1.0;

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init offscreen renderer");
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut painter = EguiWgpuPainter::new(renderer.device(), renderer.queue(), format);
    let ctx = egui::Context::default();
    apply_studio_theme(&ctx);

    let color_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("zulvox-switch-test-color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let run_frame =
        |app: &mut EditorApp, renderer: &mut WgpuRenderer, painter: &mut EguiWgpuPainter| {
            let ppp = ctx.pixels_per_point().max(0.5);
            app.render_viewport(renderer, painter, ppp);
            let raw_input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    Vec2::new(w as f32 / ppp, h as f32 / ppp),
                )),
                ..Default::default()
            };
            let mut full_output = ctx.run_ui(raw_input, |ui| app.ui(ui));
            painter.apply_textures_delta(
                renderer.device(),
                renderer.queue(),
                &mut full_output.textures_delta,
            );
            let primitives = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
            let mut encoder =
                renderer
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("zulvox-switch-test-enc"),
                    });
            painter.paint(
                renderer.device(),
                renderer.queue(),
                &mut encoder,
                &color_view,
                w,
                h,
                full_output.pixels_per_point,
                &primitives,
                EDITOR_BG_COLOR,
            );
            renderer.queue().submit(std::iter::once(encoder.finish()));
        };

    // 2 frames in Welcome mode (uploads font atlas to painter).
    run_frame(&mut app, &mut renderer, &mut painter);
    run_frame(&mut app, &mut renderer, &mut painter);

    // Create & open a new project, switching the EXISTING renderer in place (no Device recreation!).
    app.open_new_project_wizard();
    app.new_project_modal.location_dir = guard.0.clone();
    app.new_project_modal.project_name = "Standalone Switch".to_string();
    let created_dir = app.create_project_from_wizard().expect("create project");

    renderer.set_project_root(Some(created_dir));
    painter.unregister_external_texture(VIEWPORT_TEX_ID);
    app.clear_viewport_target();

    // 2 frames in project mode reusing the same renderer & painter.
    run_frame(&mut app, &mut renderer, &mut painter);
    run_frame(&mut app, &mut renderer, &mut painter);

    let padded_bpr =
        (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback_buf = renderer.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("zulvox-switch-readback"),
        size: (padded_bpr * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue().submit(std::iter::once(enc.finish()));
    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = renderer.device().poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let unpadded = (w * 4) as usize;
    let mut rgba = Vec::with_capacity(unpadded * h as usize);
    for row in 0..h as usize {
        let start = row * padded_bpr as usize;
        rgba.extend_from_slice(&mapped[start..start + unpadded]);
    }
    drop(mapped);
    readback_buf.unmap();
    let img = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(w, h, rgba).unwrap();

    let mut ui_buckets = HashSet::new();
    for y in 80..360 {
        for x in 10..200 {
            let p = img.get_pixel(x, y);
            ui_buckets.insert((p[0] / 4, p[1] / 4, p[2] / 4));
        }
    }
    let mut vp_buckets = HashSet::new();
    for y in 140..440 {
        for x in 360..840 {
            let p = img.get_pixel(x, y);
            vp_buckets.insert((p[0] / 8, p[1] / 8, p[2] / 8));
        }
    }
    assert!(
        ui_buckets.len() >= 4,
        "editor UI chrome looks flat after in-place project switch ({} buckets)",
        ui_buckets.len()
    );
    assert!(
        vp_buckets.len() >= 6,
        "viewport looks blank after in-place project switch ({} buckets)",
        vp_buckets.len()
    );
}

#[test]
fn hidpi_4k_zoom_factor_preserves_native_dpi_scaling() {
    let mut app = EditorApp::open(EditorConfig::welcome(1440, 900)).expect("open welcome");
    app.set_persist_prefs(false);
    app.prefs.ui_scale = 1.0;

    let ctx = egui::Context::default();
    apply_studio_theme(&ctx);

    let make_input = |native_ppp: f32| {
        let mut raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))),
            ..Default::default()
        };
        raw.viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(native_ppp);
        raw
    };

    // Simulate a 4K monitor with Windows 200% display scaling.
    let mut out1 = ctx.run_ui(make_input(2.0), |ui| app.ui(ui));
    out1.textures_delta.clear();
    assert!(
        (out1.pixels_per_point - 2.0).abs() < 1e-4,
        "expected native 2.0 DPI preserved at ui_scale=1.0, got {}",
        out1.pixels_per_point
    );

    // User bumps UI Scale to 125% -> effective pixels_per_point = 2.0 * 1.25 = 2.5.
    app.prefs.ui_scale = 1.25;
    let mut out_mid = ctx.run_ui(make_input(2.0), |ui| app.ui(ui));
    out_mid.textures_delta.clear();
    let mut out2 = ctx.run_ui(make_input(2.0), |ui| app.ui(ui));
    out2.textures_delta.clear();
    assert!(
        (out2.pixels_per_point - 2.5).abs() < 1e-4,
        "expected effective 2.5 DPI at native=2.0 * ui_scale=1.25, got {}",
        out2.pixels_per_point
    );
}

#[test]
fn welcome_modals_foreground_clicks_and_async_dialog_dispatch() {
    let guard = TempDirGuard::new("clicks_and_async");
    std::fs::create_dir_all(&guard.0).expect("mkdir");

    let mut app = EditorApp::open(EditorConfig::welcome(1440, 900)).expect("open welcome");
    app.set_persist_prefs(false);
    app.prefs.ui_scale = 1.0;

    let ctx = egui::Context::default();
    apply_studio_theme(&ctx);

    let run_ui = |app: &mut EditorApp, events: Vec<egui::Event>| {
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| app.ui(ui));
        out.textures_delta.clear();
        out
    };
    let click_at = |app: &mut EditorApp, pos: Pos2| {
        let _ = run_ui(app, vec![egui::Event::PointerMoved(pos)]);
        let _ = run_ui(
            app,
            vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        run_ui(
            app,
            vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        )
    };

    // 1. Click "+ New Project..." on Welcome screen -> wizard opens.
    let frame0 = run_ui(&mut app, vec![]);
    let new_btn_pos =
        find_text_center(&frame0.shapes, "+ New Project...").expect("find + New Project...");
    let _ = click_at(&mut app, new_btn_pos);
    assert!(app.new_project_modal.open, "wizard should open after click");

    // 2. Clicking outside modal (on backdrop / Welcome area) must NOT close or bury wizard.
    let _ = click_at(&mut app, Pos2::new(40.0, 120.0));
    assert!(app.new_project_modal.open, "wizard must remain open on top");

    // 3. Duplicate directory auto-pick when re-opening wizard, and explicit duplicate error.
    let existing = guard.0.join("my-zulvox-game");
    Workspace::create(&existing, "3d-starter", Some("My Zulvox Game")).expect("seed existing");
    app.new_project_modal.open = false;
    app.new_project_modal.location_dir = guard.0.clone();
    app.new_project_modal.project_name = "My Zulvox Game".to_string();
    app.open_new_project_wizard();
    assert_eq!(app.new_project_modal.project_name, "My Zulvox Game 2");

    app.new_project_modal.project_name = "My Zulvox Game".to_string();
    assert!(app.create_project_from_wizard().is_err());
    assert!(app.new_project_modal.error.is_some());

    // 4. Async background dialog flow via MockFileDialogProvider.
    let mock = Arc::new(MockFileDialogProvider::new());
    let picked_dir = guard.0.join("picked-parent");
    std::fs::create_dir_all(&picked_dir).expect("mkdir picked");
    mock.push_folder(Some(picked_dir.clone()));
    app.set_dialog_provider(mock.clone());

    app.request_dialog(PendingDialogKind::BrowseNewProjectLocation);
    app.spawn_pending_dialog();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while app.is_dialog_in_flight() && std::time::Instant::now() < deadline {
        app.poll_dialog_result();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!app.is_dialog_in_flight());
    assert_eq!(app.new_project_modal.location_dir, picked_dir);

    // 5. Open project and click "Place" button inside Asset Browser (must NOT be swallowed by drag!).
    app.new_project_modal.project_name = "ClickVerify".to_string();
    let _ = app.create_project_from_wizard().expect("create project");
    app.supervisor_tab = SupervisorTab::AssetsPrefabs;
    app.bottom_panel_expanded = true;
    let entities_before = app.scene_doc.entities.len();

    let _ = run_ui(&mut app, vec![]);
    let browser_frame = run_ui(&mut app, vec![]);
    let place_pos = find_text_center(&browser_frame.shapes, "Place").expect("find Place button");
    let _ = click_at(&mut app, place_pos);
    let _ = run_ui(&mut app, vec![]);
    assert_eq!(
        app.scene_doc.entities.len(),
        entities_before + 1,
        "clicking Asset Browser Place button must spawn an entity"
    );
}

#[test]
fn v21_project_window_settings_audio_bus_and_native_editor_viewport() {
    use zulvox_contract::{AudioAttenuation, AudioBus, AudioComponent, WindowMode};

    let guard = TempDirGuard::new("v21_editor_settings");
    Workspace::create(&guard.0, "3d-starter", Some("V21EditorTest")).expect("create workspace");
    let mut app = EditorApp::open(EditorConfig::for_project(guard.0.clone())).expect("open editor");
    app.set_persist_prefs(false);

    // 1. Project Settings Modal draft persists window_mode, resizable, render_width, render_height.
    app.open_settings_modal(SettingsModalKind::ProjectSettings);
    let mut modal_state = app.project_settings_modal.take().expect("modal state");
    modal_state.draft.window.window_mode = WindowMode::WindowedFullscreen;
    modal_state.draft.window.resizable = false;
    modal_state.draft.window.render_width = Some(1920);
    modal_state.draft.window.render_height = Some(1080);
    app.apply_project_manifest_settings(modal_state.draft)
        .expect("apply manifest settings");

    let ws_reloaded = Workspace::open(&guard.0).expect("reopen workspace");
    assert_eq!(
        ws_reloaded.manifest().window.window_mode,
        WindowMode::WindowedFullscreen
    );
    assert!(!ws_reloaded.manifest().window.resizable);
    assert_eq!(ws_reloaded.manifest().window.render_width, Some(1920));
    assert_eq!(ws_reloaded.manifest().window.render_height, Some(1080));

    // 2. AudioComponent bus, attenuation, ref_distance, rolloff commit cleanly via inspector.
    let wav_path = guard.0.join("assets").join("wind.wav");
    std::fs::create_dir_all(wav_path.parent().unwrap()).expect("mkdir assets");
    let mut wav_bytes = Vec::new();
    wav_bytes.extend_from_slice(b"RIFF");
    wav_bytes.extend_from_slice(&38u32.to_le_bytes());
    wav_bytes.extend_from_slice(b"WAVEfmt ");
    wav_bytes.extend_from_slice(&16u32.to_le_bytes());
    wav_bytes.extend_from_slice(&1u16.to_le_bytes());
    wav_bytes.extend_from_slice(&1u16.to_le_bytes());
    wav_bytes.extend_from_slice(&48000u32.to_le_bytes());
    wav_bytes.extend_from_slice(&96000u32.to_le_bytes());
    wav_bytes.extend_from_slice(&2u16.to_le_bytes());
    wav_bytes.extend_from_slice(&16u16.to_le_bytes());
    wav_bytes.extend_from_slice(b"data");
    wav_bytes.extend_from_slice(&2u32.to_le_bytes());
    wav_bytes.extend_from_slice(&0i16.to_le_bytes());
    std::fs::write(&wav_path, &wav_bytes).expect("write dummy wav");
    drop(app);
    let mut ws_patch = Workspace::open(&guard.0).expect("reopen for patch");
    let ops = serde_json::json!([
        { "op": "add", "path": "/assets/wind_sfx", "value": { "kind": "audio", "path": "assets/wind.wav" } }
    ]);
    ws_patch
        .apply_scene_patch("human", None, &ops, "Register wind_sfx", false)
        .expect("register audio asset");
    let mut app =
        EditorApp::open(EditorConfig::for_project(guard.0.clone())).expect("reopen editor");
    app.set_persist_prefs(false);

    let audio_id = app.scene_doc.entities.first().expect("entity").id.clone();
    let audio_comp = Component::Audio(AudioComponent {
        asset: "wind_sfx".to_string(),
        spatial: true,
        looped: true,
        volume: 0.7,
        autoplay: true,
        range: Some(25.0),
        bus: AudioBus::Ambient,
        attenuation: AudioAttenuation::Inverse,
        ref_distance: Some(2.5),
        rolloff: Some(1.8),
        loop_start_s: None,
        loop_end_s: None,
        loop_start_sample: None,
        loop_end_sample: None,
        persistent: false,
    });
    app.commit_entity_component(&audio_id, "audio", audio_comp.clone())
        .expect("commit audio");
    let persisted_ent = app
        .scene_doc
        .entities
        .iter()
        .find(|e| e.id == audio_id)
        .unwrap();
    assert_eq!(persisted_ent.components.get("audio"), Some(&audio_comp));

    // 3. Editor viewport leaves render_width/render_height unset and ignores manifest render res.
    let mut gfx = GraphicsSettings::from_preset(GraphicsQualityPreset::Medium);
    gfx.render_width = Some(640);
    gfx.render_height = Some(360);
    app.apply_graphics_settings_live(gfx);

    let mut renderer = WgpuRenderer::new_offscreen(Some(guard.0.clone())).expect("offscreen");
    let mut painter = EguiWgpuPainter::new(
        renderer.device(),
        renderer.queue(),
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    app.render_viewport(&mut renderer, &mut painter, 1.0);
    assert!(renderer.ignore_manifest_render_res);
    assert_eq!(
        renderer
            .graphics_override
            .as_ref()
            .and_then(|g| g.render_width),
        None
    );
    assert_eq!(
        renderer
            .graphics_override
            .as_ref()
            .and_then(|g| g.render_height),
        None
    );
    assert_eq!(
        renderer.resolve_render_dims(Some(&app.world), None, 1000, 600),
        (1000, 600, false, false)
    );
}

#[test]
fn v24_tabs_prefab_stage_painter_undo_redo_and_thumbnails() {
    use zulvox_contract::{
        Component, EntityDoc, PrefabDocument, SCHEMA_VERSION, TerrainComponent, TilemapComponent,
        TilemapLayer,
    };
    use zulvox_editor::{
        AssetCategory, EditorTabsState, PainterState, TerrainBrushKind, ThumbnailCache,
        ViewportToolMode, apply_terrain_brush_op, apply_tilemap_brush_cell,
    };

    let guard = TempDirGuard::new("v24_editor");
    let mut ws = Workspace::create(&guard.0, "3d-starter", Some("V24EditorTest")).expect("create");

    // 1. Multi-scene tabs + isolated Prefab Stage save-back.
    let prefab = PrefabDocument {
        schema_version: SCHEMA_VERSION,
        id: "tower".to_string(),
        name: "Tower".to_string(),
        description: None,
        assets: Default::default(),
        entities: vec![EntityDoc::new("tower_root", "Tower Root")],
    };
    ws.write_prefab("prefabs/tower.prefab.json", &prefab, "human", "seed prefab")
        .expect("write prefab");

    let mut tabs = EditorTabsState::default();
    tabs.sync_initial_scene(ws.active_scene_path());
    assert_eq!(tabs.tabs.len(), 1);
    tabs.open_prefab_stage("prefabs/tower.prefab.json", prefab.clone());
    assert_eq!(tabs.tabs.len(), 2);
    assert!(tabs.active_tab().unwrap().is_prefab_stage());
    let mut preview = EditorTabsState::build_prefab_preview_scene(&prefab, false);
    assert!(preview.entity("__prefab_stage_cam").is_some());
    assert!(preview.entity("__prefab_stage_sun").is_some());
    preview
        .entities
        .push(EntityDoc::new("tower_beacon", "Beacon"));
    let (saved_rel, _rev) = tabs
        .save_active_prefab(&mut ws, &preview)
        .expect("save prefab stage");
    assert_eq!(saved_rel, "prefabs/tower.prefab.json");
    let saved_prefab = ws.read_prefab(&saved_rel).expect("read saved prefab");
    assert_eq!(saved_prefab.entities.len(), 2);
    assert!(
        !saved_prefab
            .entities
            .iter()
            .any(|e| e.id.starts_with("__prefab_stage_"))
    );

    // 2. Terrain & TileMap painter atomic helpers.
    let mut terrain = TerrainComponent {
        width: 16,
        depth: 16,
        size: [20.0, 20.0],
        height_scale: 1.0,
        seed: 7,
        ops: Vec::new(),
        low_color: None,
        mid_color: None,
        high_color: None,
        splat_layers: vec![],
        triplanar_enabled: false,
        triplanar_slope_threshold_deg: 32.0,
        splat_ops: vec![],
    };
    let mut pstate = PainterState {
        tool_mode: ViewportToolMode::TerrainBrush,
        terrain_brush: TerrainBrushKind::Raise,
        terrain_radius: 4.0,
        terrain_strength: 0.75,
        ..PainterState::default()
    };
    assert!(apply_terrain_brush_op(&mut terrain, [1.5, -2.0], &pstate));
    assert_eq!(terrain.ops.len(), 1);

    let mut tilemap = TilemapComponent {
        tileset: "builtin:box".to_string(),
        cell_size: [1.0, 1.0],
        legend: Default::default(),
        layers: vec![TilemapLayer {
            name: "main".to_string(),
            sort_layer: 0,
            rows: vec!["....".to_string(), "....".to_string(), "....".to_string()],
            solid: true,
        }],
        normal_tileset: None,
        lit: false,
        occluders: false,
    };
    pstate.tool_mode = ViewportToolMode::TilemapBrush;
    pstate.tilemap_glyph = '#';
    assert!(apply_tilemap_brush_cell(&mut tilemap, [0.0, 0.0], &pstate));
    assert!(tilemap.layers[0].rows[1].contains('#'));

    // 3. Revision-backed Undo/Redo stack + safe asset rename.
    let mut app = EditorApp::open(EditorConfig::for_project(guard.0.clone())).expect("editor app");
    let before_pos = app.scene_doc.entities[0].transform.position;
    let first_id = app.scene_doc.entities[0].id.clone();
    let mut moved_ent = app.scene_doc.entities[0].clone();
    moved_ent.transform.position[0] += 3.0;
    let moved_t = moved_ent.transform;
    app.commit_entity_component(
        &first_id,
        "mesh",
        moved_ent
            .components
            .get("mesh")
            .cloned()
            .unwrap_or_else(|| {
                Component::Mesh(zulvox_contract::MeshComponent {
                    asset: "builtin:box".to_string(),
                    material: None,
                    color: Some("#38bdf8".to_string()),
                    cast_shadow: true,
                    receive_shadow: true,
                    shader: None,
                    shader_params: Default::default(),
                    albedo_map: None,
                    normal_map: None,
                    metallic_roughness_map: None,
                    emissive_map: None,
                    ao_map: None,
                    metallic: None,
                    roughness: None,
                    normal_scale: None,
                    emissive: None,
                    emissive_strength: None,
                    alpha_mode: None,
                    alpha_cutoff: None,
                    opacity: None,
                    transmission: None,
                    ior: None,
                    double_sided: None,
                    outline: None,
                })
            }),
    )
    .expect("commit mesh");
    let _ = (before_pos, moved_t);
    assert_eq!(app.undo_stack.len(), 1);
    assert!(app.redo_stack.is_empty());
    assert!(app.perform_undo().is_some());
    assert!(app.undo_stack.is_empty());
    assert_eq!(app.redo_stack.len(), 1);
    assert!(app.perform_redo().is_some());
    assert_eq!(app.undo_stack.len(), 1);
    assert!(app.redo_stack.is_empty());

    // 4. ThumbnailCache generates 48x48 RGBA images for every category.
    for cat in [
        AssetCategory::Scenes,
        AssetCategory::Prefabs,
        AssetCategory::Meshes,
        AssetCategory::Textures,
        AssetCategory::Sequences,
        AssetCategory::Behaviors,
        AssetCategory::Dialogues,
        AssetCategory::SpriteSheets,
        AssetCategory::Shaders,
        AssetCategory::Scripts,
        AssetCategory::Audio,
    ] {
        let img = ThumbnailCache::build_thumbnail_image(cat, None);
        assert_eq!(img.resolution(), [48, 48]);
        assert_eq!(img.pixels().len(), 48 * 48);
    }

    // 5. v2.7.0 & v3.0.0 components are registered in ADDABLE_COMPONENTS.
    for key in [
        "behavior",
        "navObstacle",
        "navLink",
        "navCostZone",
        "spline",
        "foliage",
        "dialogue",
        "virtualCamera",
        "boneSocket",
        "streamVolume",
        "spriteAnimator",
    ] {
        assert!(
            zulvox_editor::inspector::ADDABLE_COMPONENTS.contains(&key),
            "missing v2.7.0/v3.0.0/v3.1.0 component '{key}' in ADDABLE_COMPONENTS"
        );
    }
}

#[test]
fn v31_stream_volume_sprite_animator_and_persistent_inspector() {
    use zulvox_contract::{SpriteAnimatorComponent, StreamVolumeComponent};
    let proj = TempEditorProject::create("v31-inspector");
    std::fs::create_dir_all(proj.dir.join("scenes")).unwrap();
    std::fs::write(
        proj.dir.join("scenes/extra.scene.json"),
        r#"{ "schemaVersion": 1, "meta": { "name": "Extra", "space": "3d" }, "entities": [] }"#,
    )
    .unwrap();
    std::fs::create_dir_all(proj.dir.join("assets/sprites")).unwrap();
    std::fs::write(proj.dir.join("assets/hero.png"), [0u8; 4]).unwrap();
    std::fs::write(
        proj.dir.join("assets/sprites/hero.spritesheet.json"),
        r#"{ "schemaVersion": 1, "id": "hero_sheet", "name": "Hero", "texture": "hero_tex", "sheetWidth": 32, "sheetHeight": 16, "frameWidth": 16, "frameHeight": 16, "columns": 2, "rows": 1, "clips": [ { "name": "idle", "frames": [0], "fps": 8.0, "loop": true } ] }"#,
    )
    .unwrap();
    let manifest_raw = std::fs::read_to_string(proj.dir.join("zulvox.project.json")).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&manifest_raw).unwrap();
    let sc_rel = manifest["startupScene"].as_str().unwrap();
    let sc_path = proj.dir.join(sc_rel);
    let mut sc_doc =
        zulvox_contract::parse_scene_json(&std::fs::read_to_string(&sc_path).unwrap()).unwrap();
    sc_doc.assets.insert(
        "hero_tex".to_string(),
        zulvox_contract::AssetDecl {
            kind: zulvox_contract::AssetKind::Texture,
            path: "assets/hero.png".to_string(),
        },
    );
    sc_doc.assets.insert(
        "hero_sheet".to_string(),
        zulvox_contract::AssetDecl {
            kind: zulvox_contract::AssetKind::SpriteSheet,
            path: "assets/sprites/hero.spritesheet.json".to_string(),
        },
    );
    std::fs::write(&sc_path, serde_json::to_string_pretty(&sc_doc).unwrap()).unwrap();
    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");
    let pid = app
        .world
        .entities
        .keys()
        .next()
        .cloned()
        .expect("has entity");
    let sv = Component::StreamVolume(StreamVolumeComponent {
        sub_scene: "scenes/extra.scene.json".to_string(),
        prefix: "extra".to_string(),
        ..StreamVolumeComponent::default()
    });
    app.commit_entity_component(&pid, "streamVolume", sv)
        .expect("commit streamVolume");
    let sa = Component::SpriteAnimator(SpriteAnimatorComponent {
        sheet: "hero_sheet".to_string(),
        clip: "idle".to_string(),
        ..SpriteAnimatorComponent::default()
    });
    app.commit_entity_component(&pid, "spriteAnimator", sa)
        .expect("commit spriteAnimator");
    let ent = &app.world.entities[&pid];
    assert!(ent.components.contains_key("streamVolume"));
    assert!(ent.components.contains_key("spriteAnimator"));
    assert_eq!(
        zulvox_editor::theme::component_badge("streamVolume").0,
        "STR"
    );
    assert_eq!(
        zulvox_editor::theme::component_badge("spriteAnimator").0,
        "SPA"
    );
}

#[test]
fn editor_viewport_renders_2d_scene_with_fog_volume() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let project_dir = manifest_dir
        .join("..")
        .join("..")
        .join("games")
        .join("verdant-spire-2d");
    let out_png = std::env::temp_dir().join(format!(
        "zulvox_editor_2d_fog_{}.png",
        uuid::Uuid::new_v4().simple()
    ));
    let mut app = EditorApp::open(EditorConfig {
        project_dir: Some(project_dir),
        initial_selection: Some("player".to_string()),
        width: 960,
        height: 540,
        initial_inspector_tab: None,
        initial_supervisor_tab: None,
        initial_code_file: None,
    })
    .expect("open verdant-spire-2d");
    app.prefs.ui_scale = 1.0;
    let png_bytes = capture_app_screenshot(&mut app, 960, 540, &out_png)
        .expect("offscreen 2D editor screenshot with fogVolume should succeed without wgpu panic");
    let _ = std::fs::remove_file(&out_png);
    assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
}

#[test]
fn v32_combat_inventory_and_physics_inspector_badges() {
    use zulvox_contract::{
        DestructibleComponent, ForceVolumeComponent, HitboxComponent, HurtboxComponent,
        InventoryComponent, StatsComponent, VehicleComponent,
    };
    let proj = TempEditorProject::create("v32-inspector");
    std::fs::create_dir_all(proj.dir.join("assets/items")).unwrap();
    std::fs::write(
        proj.dir.join("assets/items/test.items.json"),
        r#"{ "schemaVersion": 1, "id": "test_items", "name": "Test Items", "items": [{ "id": "gem", "nameKey": "item.gem" }] }"#,
    )
    .unwrap();
    let manifest_raw = std::fs::read_to_string(proj.dir.join("zulvox.project.json")).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&manifest_raw).unwrap();
    let sc_rel = manifest["startupScene"].as_str().unwrap();
    let sc_path = proj.dir.join(sc_rel);
    let mut sc_doc =
        zulvox_contract::parse_scene_json(&std::fs::read_to_string(&sc_path).unwrap()).unwrap();
    sc_doc.assets.insert(
        "test_items".to_string(),
        zulvox_contract::AssetDecl {
            kind: zulvox_contract::AssetKind::Items,
            path: "assets/items/test.items.json".to_string(),
        },
    );
    std::fs::write(&sc_path, serde_json::to_string_pretty(&sc_doc).unwrap()).unwrap();

    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");
    let pid = app
        .world
        .entities
        .keys()
        .next()
        .cloned()
        .expect("has entity");
    for (k, c, badge) in [
        ("stats", Component::Stats(StatsComponent::default()), "STA"),
        (
            "hitbox",
            Component::Hitbox(HitboxComponent::default()),
            "HIT",
        ),
        (
            "hurtbox",
            Component::Hurtbox(HurtboxComponent::default()),
            "HRT",
        ),
        (
            "inventory",
            Component::Inventory(InventoryComponent {
                database: "test_items".to_string(),
                ..InventoryComponent::default()
            }),
            "INV",
        ),
        (
            "forceVolume",
            Component::ForceVolume(ForceVolumeComponent::default()),
            "FRC",
        ),
        (
            "vehicle",
            Component::Vehicle(VehicleComponent::default()),
            "VEH",
        ),
        (
            "destructible",
            Component::Destructible(DestructibleComponent::default()),
            "DST",
        ),
    ] {
        app.commit_entity_component(&pid, k, c).expect(k);
        assert_eq!(zulvox_editor::theme::component_badge(k).0, badge);
    }
    let ent = &app.world.entities[&pid];
    for k in [
        "stats",
        "hitbox",
        "hurtbox",
        "inventory",
        "forceVolume",
        "vehicle",
        "destructible",
    ] {
        assert!(ent.components.contains_key(k), "missing {k}");
    }
}

#[test]
fn v34_node_graph_timeline_debug_wireframes_and_watch_repl() {
    use zulvox_editor::{DebugShowFlags, NodeGraphKind, draw_debug_wireframes};

    let proj = TempEditorProject::create("v34-studio");
    std::fs::create_dir_all(proj.dir.join("assets/ai")).unwrap();
    std::fs::create_dir_all(proj.dir.join("assets/dialogue")).unwrap();
    std::fs::create_dir_all(proj.dir.join("assets/anim")).unwrap();
    std::fs::create_dir_all(proj.dir.join("assets/seq")).unwrap();

    std::fs::write(
        proj.dir.join("assets/ai/patrol.bt.json"),
        r#"{ "schemaVersion": 1, "id": "patrol", "name": "Patrol", "root": { "kind": "selector", "id": "root", "children": [{ "kind": "wait", "id": "idle", "durationS": 0.5 }] } }"#,
    )
    .unwrap();
    std::fs::write(
        proj.dir.join("assets/dialogue/npc.dialogue.json"),
        r#"{ "schemaVersion": 1, "id": "npc", "name": "NPC", "entryNode": "greet", "nodes": [{ "id": "greet", "speakerKey": "s", "lineKey": "l", "end": true }, { "id": "orphan", "speakerKey": "s", "lineKey": "l2", "end": true }] }"#,
    )
    .unwrap();
    std::fs::write(
        proj.dir.join("assets/anim/hero.anim.json"),
        r#"{ "schemaVersion": 1, "id": "hero", "defaultState": "idle", "states": { "idle": { "clip": "idle", "loop": true, "speed": 1.0 }, "run": { "clip": "run", "loop": true, "speed": 1.0 } }, "transitions": [{ "from": "idle", "to": "run", "crossfadeS": 0.12 }] }"#,
    )
    .unwrap();
    std::fs::write(
        proj.dir.join("assets/seq/lift.seq.json"),
        r#"{ "schemaVersion": 1, "id": "lift", "durationS": 4.0, "loop": true, "tracks": [{ "targetEntity": "player", "property": "position", "keyframes": [{ "timeS": 0.0, "vec3": [0.0, 0.0, 0.0], "easing": "linear" }] }], "events": [] }"#,
    )
    .unwrap();

    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");
    let initial_digest = app.world.digest().overall;

    // 1. Node Graph: .bt.json, .dialogue.json BFS unreachable detection, .anim.json, save rev_*.
    app.open_node_graph_file("assets/ai/patrol.bt.json")
        .expect("load bt");
    assert_eq!(
        app.node_graph.doc.as_ref().unwrap().kind,
        NodeGraphKind::BehaviorTree
    );
    app.node_graph.add_node_stub().expect("add bt stub");
    let bt_txt = app.node_graph.serialize_pretty().expect("serialize bt");
    let bt_rev = app
        .save_json_asset_from_dock("assets/ai/patrol.bt.json", &bt_txt, "Add BT stub")
        .expect("save bt");
    assert!(bt_rev.starts_with("rev_"));
    let saved_bt = std::fs::read_to_string(proj.dir.join("assets/ai/patrol.bt.json")).unwrap();
    assert!(saved_bt.contains("node_3"));

    app.open_node_graph_file("assets/dialogue/npc.dialogue.json")
        .expect("load dialogue");
    let dlg_doc = app.node_graph.doc.as_ref().unwrap();
    assert!(dlg_doc.unreachable_nodes.contains("orphan"));
    assert!(!dlg_doc.unreachable_nodes.contains("greet"));

    app.open_node_graph_file("assets/anim/hero.anim.json")
        .expect("load anim");
    assert_eq!(
        app.node_graph.doc.as_ref().unwrap().kind,
        NodeGraphKind::AnimStateMachine
    );
    assert_eq!(app.node_graph.doc.as_ref().unwrap().nodes.len(), 2);

    // 2. Timeline: load .seq.json, scrub, add/delete key, save rev_*.
    app.open_timeline_file("assets/seq/lift.seq.json")
        .expect("load seq");
    app.timeline.playhead_s = 2.0;
    let count_after_add = app.timeline.add_keyframe_at_playhead().expect("add key");
    assert_eq!(count_after_add, 2);
    let seq_txt = app.timeline.serialize_pretty().expect("serialize seq");
    let seq_rev = app
        .save_json_asset_from_dock("assets/seq/lift.seq.json", &seq_txt, "Add seq key")
        .expect("save seq");
    assert!(seq_rev.starts_with("rev_"));
    assert!(app.timeline.delete_nearest_keyframe().expect("delete key"));

    // 3. Debug wireframe flags default all false and never touch StateDigest.
    let def_flags = DebugShowFlags::default();
    assert!(!def_flags.any_enabled());
    let enabled_flags = DebugShowFlags {
        colliders: true,
        lights: true,
        ..DebugShowFlags::default()
    };
    let cam = zulvox_query::CameraBasisInfo {
        entity_id: Some("cam".to_string()),
        projection: "perspective".to_string(),
        eye: [0.0, 4.0, 10.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        ortho_size: 10.0,
        near: 0.1,
        far: 200.0,
        pixels_per_unit: 16.0,
        pixel_snap: false,
    };
    let egui_ctx = egui::Context::default();
    let mut drawn = 0usize;
    let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(640.0, 360.0));
        drawn = draw_debug_wireframes(ui.painter(), &app.world, &cam, rect, &enabled_flags);
    });
    out.textures_delta.clear();
    assert!(
        drawn > 0,
        "expected enabled debug wireframes to draw > 0 primitives"
    );
    assert_eq!(app.world.digest().overall, initial_digest);

    // 4. QuickJS REPL evaluates cleanly without modifying StateDigest.
    let repl_out = app.eval_repl("ctx.world.entityCount").expect("REPL eval");
    let parsed_count: usize = repl_out.trim().parse().expect("numeric entityCount");
    assert_eq!(parsed_count, app.world.entities.len());
    assert_eq!(app.world.digest().overall, initial_digest);
}

#[test]
fn v33_gpu_particles_splat_postfx_and_outline_editor() {
    use zulvox_contract::{GpuParticlesComponent, PostFxVolumeComponent, TerrainComponent};
    use zulvox_editor::browser::AssetCategory;
    use zulvox_editor::painter::{PainterState, TerrainBrushKind, apply_terrain_brush_op};

    let proj = TempEditorProject::create("v33-editor");
    std::fs::create_dir_all(proj.dir.join("assets/luts")).unwrap();
    std::fs::write(
        proj.dir.join("assets/luts/grade.cube"),
        "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
    )
    .unwrap();
    let mut app = EditorApp::open(default_cfg(proj.dir.clone())).expect("open editor");
    let pid = app
        .world
        .entities
        .keys()
        .next()
        .cloned()
        .expect("has entity");
    app.commit_entity_component(
        &pid,
        "gpuParticles",
        Component::GpuParticles(GpuParticlesComponent::default()),
    )
    .expect("gpuParticles");
    app.commit_entity_component(
        &pid,
        "postFxVolume",
        Component::PostFxVolume(PostFxVolumeComponent::default()),
    )
    .expect("postFxVolume");
    assert_eq!(
        zulvox_editor::theme::component_badge("gpuParticles").0,
        "GPT"
    );
    assert_eq!(
        zulvox_editor::theme::component_badge("postFxVolume").0,
        "PFX"
    );

    let mut tc = TerrainComponent::default();
    let mut pstate = PainterState::default();
    pstate.terrain_brush = TerrainBrushKind::Splat2;
    assert!(apply_terrain_brush_op(&mut tc, [1.5, -2.0], &pstate));
    assert_eq!(tc.splat_ops.len(), 1);
    assert_eq!(tc.splat_ops[0].layer, 2);

    app.refresh_asset_browser();
    assert!(
        app.asset_catalog
            .iter()
            .any(|e| e.kind == AssetCategory::Luts && e.rel_path.ends_with("grade.cube")),
        "browser catalog should discover .cube LUT files"
    );
}
