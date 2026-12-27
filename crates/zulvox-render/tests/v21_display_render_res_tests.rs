use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zulvox_contract::{
    AntiAliasingMode, GraphicsQualityPreset, GraphicsSettings, RuleSeverity, SettingsDocument,
    WindowMode, parse_manifest_json, parse_scene_json,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::{
    GraphicsOverlayState, OverlayKey, OverlayOutcome, SETTINGS_ROW_COUNT, WgpuRenderer,
    WindowRunOptions, apply_custom_ui_graphics_action, apply_graphics_overlay_action,
    apply_graphics_overlay_key, build_settings_overlay_doc,
    graphics_settings_from_scene_with_profile, load_project_settings_with_presence,
    resolve_initial_overlay_state, save_project_settings, select_best_video_mode_index,
};
use zulvox_sim::World;
use zulvox_ui::{DEFAULT_VIEWPORTS, audit_ui_layout, layout_ui};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("zulvox_v21_{tag}_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn f10_overlay_19_rows_compact_layout_passes_audit_ui_layout_and_row2_na() {
    let renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let caps = renderer.graphics_capabilities();
    assert_eq!(SETTINGS_ROW_COUNT, 19);

    let mut state = GraphicsOverlayState {
        open: true,
        ..GraphicsOverlayState::default()
    };
    let empty = BTreeMap::new();
    let modal_doc = build_settings_overlay_doc(&state, &caps);

    let findings = audit_ui_layout(&modal_doc, &empty, &empty, DEFAULT_VIEWPORTS);
    let errors: Vec<_> = findings
        .iter()
        .filter(|f| f.severity == RuleSeverity::Error)
        .collect();
    assert!(
        errors.is_empty(),
        "expected 0 audit_ui_layout errors for F10 modal across default viewports, got: {errors:#?}"
    );

    for &(vw, vh) in DEFAULT_VIEWPORTS {
        let layout = layout_ui(&modal_doc, vw, vh, &empty, &empty).expect("layout modal");
        let modal = layout
            .nodes
            .iter()
            .find(|n| n.id == "gfx_modal")
            .expect("gfx_modal");
        assert!(
            modal.height <= 550.0,
            "gfx_modal height {} > 550 at {vw}x{vh}",
            modal.height
        );
        assert!(modal.x >= 0.0 && modal.y >= 0.0);
        assert!(modal.x + modal.width <= vw + 0.5);
        assert!(modal.y + modal.height <= vh + 0.5);

        for id in ["gfx_status", "gfx_footer"] {
            let n = layout.nodes.iter().find(|n| n.id == id).expect(id);
            assert!(
                n.y + n.height <= modal.y + modal.height + 0.5,
                "{id} clipped below gfx_modal at {vw}x{vh}"
            );
        }

        let mut row_rects = Vec::new();
        for row in 0..SETTINGS_ROW_COUNT {
            let id = format!("gfx_row_{row}");
            let r = layout.nodes.iter().find(|n| n.id == id).expect(&id);
            assert!(r.y + r.height <= modal.y + modal.height + 0.5);
            row_rects.push((r.y, r.y + r.height));
        }
        for pair in row_rects.windows(2) {
            assert!(
                pair[0].1 <= pair[1].0 + 0.5,
                "overlapping rows at {vw}x{vh}: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    // Row 16: Window Mode cycles Windowed -> WindowedFullscreen -> Fullscreen -> Windowed.
    assert_eq!(state.window_mode, WindowMode::Windowed);
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-row-16-next"),
        OverlayOutcome::Changed
    );
    assert_eq!(state.window_mode, WindowMode::WindowedFullscreen);
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-row-16-next"),
        OverlayOutcome::Changed
    );
    assert_eq!(state.window_mode, WindowMode::Fullscreen);

    // Row 17: Display Resolution cycles presets.
    assert_eq!((state.window_width, state.window_height), (1280, 720));
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-row-17-next"),
        OverlayOutcome::Changed
    );
    assert_eq!((state.window_width, state.window_height), (1600, 900));

    // Row 18: Render Resolution sets explicit render_width/height, and Row 2 shows N/A & is a no-op.
    assert_eq!(
        apply_graphics_overlay_action(&mut state, &caps, "gfx-row-18-next"),
        OverlayOutcome::Changed
    );
    assert_eq!(state.settings.render_width, Some(960));
    assert_eq!(state.settings.render_height, Some(540));

    let fixed_doc = build_settings_overlay_doc(&state, &caps);
    let fixed_json = serde_json::to_string(&fixed_doc).unwrap();
    assert!(fixed_json.contains("N/A (Fixed Render Res)"));

    let prev_uq = state.settings.upscaler_quality;
    state.selected_row = 2;
    let _ = apply_graphics_overlay_key(&mut state, &caps, OverlayKey::Right);
    assert_eq!(state.settings.upscaler_quality, prev_uq);
    let _ = apply_graphics_overlay_action(&mut state, &caps, "gfx-row-2-prev");
    assert_eq!(state.settings.upscaler_quality, prev_uq);

    // Custom UI actions.
    assert_eq!(
        apply_custom_ui_graphics_action(
            &mut state,
            "ui-graphics-window-mode:borderless_fullscreen"
        ),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(state.window_mode, WindowMode::WindowedFullscreen);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-resolution:2560x1440"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!((state.window_width, state.window_height), (2560, 1440));
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-render-res:1920x1080"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(state.settings.render_width, Some(1920));
    assert_eq!(state.settings.render_height, Some(1080));
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-render-res:auto"),
        Some(OverlayOutcome::Changed)
    );
    assert_eq!(state.settings.render_width, None);
    assert_eq!(state.settings.render_height, None);
    assert_eq!(
        apply_custom_ui_graphics_action(&mut state, "ui-graphics-resolution:1280x0"),
        None
    );
}

#[test]
fn resolve_render_dims_precedence_supersampling_and_offscreen_pair_validation() {
    let manifest = parse_manifest_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "name": "ResPrecedenceTest",
            "kind": "3d",
            "startupScene": "scenes/main.scene.json",
            "window": {
                "width": 1280,
                "height": 720,
                "renderWidth": 960,
                "renderHeight": 540
            }
        })
        .to_string(),
    )
    .expect("parse manifest");
    let scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "ResTest", "space": "2d" },
            "entities": []
        })
        .to_string(),
    )
    .expect("parse scene");
    let world = World::from_scene(scene, Some(&manifest), 1);

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");

    // 1. Manifest render_width/height used when no graphics_override or request override.
    assert_eq!(
        renderer.resolve_render_dims(Some(&world), None, 1280, 720),
        (960, 540, false, false)
    );

    // 2. Editor viewport flag ignores manifest render resolution.
    renderer.ignore_manifest_render_res = true;
    assert_eq!(
        renderer.resolve_render_dims(Some(&world), None, 1280, 720),
        (1280, 720, false, false)
    );
    renderer.ignore_manifest_render_res = false;

    // 3. graphics_override.render_width/height overrides manifest; supersampling (> out_w) preserved!
    let mut gfx = GraphicsSettings::from_preset(GraphicsQualityPreset::Low);
    gfx.render_width = Some(2560);
    gfx.render_height = Some(1440);
    renderer.set_graphics_settings(Some(gfx));
    assert_eq!(
        renderer.resolve_render_dims(Some(&world), None, 1280, 720),
        (2560, 1440, false, false)
    );

    // 4. Request render_res overrides graphics_override; UpscalerMode::Off + AA != Taa keeps upscaler_active = false.
    assert_eq!(
        renderer.resolve_render_dims(Some(&world), Some((1920, 1080)), 1280, 720),
        (1920, 1080, false, false)
    );

    // 5. Temporal AA / TSR enables use_temporal while still preserving supersampled dims.
    let mut taa_gfx = GraphicsSettings::from_preset(GraphicsQualityPreset::Medium);
    taa_gfx.anti_aliasing = AntiAliasingMode::Taa;
    taa_gfx.render_width = Some(1920);
    taa_gfx.render_height = Some(1080);
    renderer.set_graphics_settings(Some(taa_gfx));
    assert_eq!(
        renderer.resolve_render_dims(Some(&world), None, 1280, 720),
        (1920, 1080, true, true)
    );

    // 6. Low preset without explicit render_width/height scales to 0.75x with upscaler_active = false.
    renderer.set_graphics_settings(Some(GraphicsSettings::from_preset(
        GraphicsQualityPreset::Low,
    )));
    assert_eq!(
        renderer.resolve_render_dims(None, None, 1280, 720),
        (960, 540, false, false)
    );

    // 7. render_png rejects unpaired render_width / render_height.
    let err = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(640),
                height: Some(360),
                render_width: Some(320),
                render_height: None,
                ..Default::default()
            },
        )
        .expect_err("expected error when only render_width is set");
    assert!(err.to_string().contains("renderWidth"));
}

#[test]
fn blit_pass_2d_non_postfx_preserves_exact_sdr_colors_and_native_ui() {
    let scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": {
                "name": "2dBlitColorTest",
                "space": "2d",
                "environment": { "skyColor": "#000000" }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 10.0] },
                    "components": {
                        "camera": {
                            "kind": "ortho-2d",
                            "projection": "orthographic",
                            "orthoSize": 10.0,
                            "primary": true
                        }
                    }
                },
                {
                    "id": "red_bg",
                    "name": "RedSprite",
                    "transform": { "position": [0.0, 0.0, 0.0] },
                    "components": {
                        "sprite": {
                            "color": "#ff0000",
                            "size": [40.0, 40.0],
                            "visible": true
                        }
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
                    "style": { "display": "flex", "widthPct": 100.0, "heightPct": 100.0 },
                    "children": [
                        {
                            "id": "green_swatch",
                            "kind": "panel",
                            "style": {
                                "position": "absolute",
                                "top": 0.0,
                                "left": 0.0,
                                "width": 100.0,
                                "height": 60.0,
                                "background": "#00ff00"
                            }
                        }
                    ]
                }
            }
        })
        .to_string(),
    )
    .expect("parse 2d scene");
    let world = World::from_scene(scene, None, 1);
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");

    // Test both sub-native (320x180 -> 640x360) and supersampled (1280x720 -> 640x360) + Low preset.
    for (label, gfx_opt, req_rw, req_rh) in [
        ("subnative_blit", None, Some(320), Some(180)),
        ("supersampled_blit", None, Some(1280), Some(720)),
        (
            "low_preset_scaled_blit",
            Some(GraphicsSettings::from_preset(GraphicsQualityPreset::Low)),
            None,
            None,
        ),
    ] {
        renderer.set_graphics_settings(gfx_opt);
        let scope = renderer
            .device()
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let frame = renderer
            .render_png(
                &world,
                &RenderFrameRequest {
                    width: Some(640),
                    height: Some(360),
                    render_width: req_rw,
                    render_height: req_rh,
                    ..Default::default()
                },
            )
            .expect("render 2d blit frame");
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "unexpected wgpu validation error for {label}: {err:?}"
        );

        let img = image::load_from_memory(&frame.png_bytes)
            .expect("decode png")
            .to_rgba8();
        assert_eq!(img.dimensions(), (640, 360));

        // Center pixel should be exact SDR pure red (#ff0000), proving no ACES tonemap or RCAS distortion.
        let center = img.get_pixel(320, 180).0;
        assert!(
            center[0] >= 250 && center[1] <= 5 && center[2] <= 5,
            "{label}: expected exact SDR red at center, got {center:?}"
        );

        // Top-left UI swatch (100x60) renders at native 640x360 resolution.
        let inside_ui = img.get_pixel(95, 55).0;
        let outside_ui = img.get_pixel(105, 65).0;
        assert!(
            inside_ui[1] >= 250 && inside_ui[0] <= 5,
            "{label}: expected crisp native green UI at (95,55), got {inside_ui:?}"
        );
        assert!(
            outside_ui[0] >= 250 && outside_ui[1] <= 5,
            "{label}: expected red sprite just outside UI swatch at (105,65), got {outside_ui:?}"
        );
    }
}

#[test]
fn select_best_video_mode_picks_exact_highest_refresh_or_closest() {
    assert_eq!(select_best_video_mode_index(&[], 1920, 1080), None);

    let modes = [
        (1280, 720, 60_000, 32),
        (1920, 1080, 60_000, 32),
        (1920, 1080, 144_000, 24),
        (1920, 1080, 144_000, 32),
        (2560, 1440, 165_000, 32),
    ];
    // Exact 1920x1080 picks 144Hz 32-bit (index 3).
    assert_eq!(select_best_video_mode_index(&modes, 1920, 1080), Some(3));
    // Non-exact 1600x900 is closer to 1280x720 (dx=320, dy=180 => 134800) vs 1920x1080 (dx=320, dy=180 => tie, higher refresh wins? Wait: 1920x1080 is equal distance, higher refresh wins!).
    // Test 1366x768 -> clearly closest to 1280x720 (index 0).
    assert_eq!(select_best_video_mode_index(&modes, 1366, 768), Some(0));
}

#[test]
fn settings_json_presence_and_v21_fields_roundtrip() {
    let dir = TempDirGuard::new("settings_presence");
    let (missing_doc, present_before) = load_project_settings_with_presence(Some(&dir.0));
    assert!(!present_before);
    assert_eq!(missing_doc.window_mode, WindowMode::Windowed);

    let mut gfx = GraphicsSettings::from_preset(GraphicsQualityPreset::High);
    gfx.render_width = Some(1920);
    gfx.render_height = Some(1080);

    let doc = SettingsDocument {
        window_mode: WindowMode::WindowedFullscreen,
        width: 2560,
        height: 1440,
        audio_music: Some(0.65),
        audio_sfx: Some(0.85),
        audio_ambient: Some(0.45),
        audio_ui: Some(0.95),
        graphics: Some(gfx),
        ..SettingsDocument::default()
    };
    save_project_settings(Some(&dir.0), &doc).expect("save settings.json");

    let (loaded, present_after) = load_project_settings_with_presence(Some(&dir.0));
    assert!(present_after);
    assert_eq!(loaded.window_mode, WindowMode::WindowedFullscreen);
    assert_eq!(loaded.width, 2560);
    assert_eq!(loaded.height, 1440);
    assert_eq!(loaded.audio_music, Some(0.65));
    assert_eq!(loaded.audio_sfx, Some(0.85));
    assert_eq!(loaded.audio_ambient, Some(0.45));
    assert_eq!(loaded.audio_ui, Some(0.95));
    let lgfx = loaded.graphics.expect("graphics present");
    assert_eq!(lgfx.render_width, Some(1920));
    assert_eq!(lgfx.render_height, Some(1080));
}

#[test]
fn manifest_render_res_seeds_f10_overlay_and_respects_settings_and_cli_precedence() {
    let manifest = parse_manifest_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "name": "ManifestOverlaySeedTest",
            "kind": "3d",
            "startupScene": "scenes/main.scene.json",
            "window": {
                "windowMode": "windowed_fullscreen",
                "width": 1600,
                "height": 900,
                "resizable": false,
                "renderWidth": 1280,
                "renderHeight": 720
            }
        })
        .to_string(),
    )
    .expect("parse manifest");
    let scene = parse_scene_json(
        &serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "SeedTest", "space": "3d" },
            "entities": []
        })
        .to_string(),
    )
    .expect("parse scene");
    let world = World::from_scene(scene.clone(), Some(&manifest), 1);
    let scene_gfx = graphics_settings_from_scene_with_profile(&scene, Some("hd"));

    // 1. No settings.json on disk & no CLI overrides: manifest seeds F10 overlay state.
    let mut opts_default = WindowRunOptions {
        open_settings_overlay: true,
        ..WindowRunOptions::default()
    };
    let (mut state_manifest, resizable_manifest) = resolve_initial_overlay_state(
        &world,
        scene_gfx.clone(),
        &SettingsDocument::default(),
        false,
        manifest.window.resizable,
        &opts_default,
    );
    assert!(!resizable_manifest);
    assert_eq!(state_manifest.window_mode, WindowMode::WindowedFullscreen);
    assert_eq!(
        (state_manifest.window_width, state_manifest.window_height),
        (1600, 900)
    );
    assert_eq!(state_manifest.settings.render_width, Some(1280));
    assert_eq!(state_manifest.settings.render_height, Some(720));

    let renderer = WgpuRenderer::new_offscreen(None).expect("create renderer");
    let caps = renderer.graphics_capabilities();
    let doc = build_settings_overlay_doc(&state_manifest, &caps);
    let doc_json = serde_json::to_string(&doc).expect("serialize overlay");
    assert!(
        doc_json.contains("N/A (Fixed Render Res)"),
        "Row 2 should show N/A (Fixed Render Res), got: {doc_json}"
    );
    assert!(
        doc_json.contains("1280x720"),
        "Row 18 should show 1280x720, got: {doc_json}"
    );
    let _ = &mut state_manifest;

    // 2. settings.json present with explicit Auto (render_width/height = None) overrides manifest.
    let saved_auto = GraphicsSettings::from_preset(GraphicsQualityPreset::High);
    assert_eq!(saved_auto.render_width, None);
    let settings_auto = SettingsDocument {
        window_mode: WindowMode::Windowed,
        width: 1920,
        height: 1080,
        graphics: Some(saved_auto),
        ..SettingsDocument::default()
    };
    let (state_settings, _) = resolve_initial_overlay_state(
        &world,
        scene_gfx.clone(),
        &settings_auto,
        true,
        manifest.window.resizable,
        &opts_default,
    );
    assert_eq!(state_settings.window_mode, WindowMode::Windowed);
    assert_eq!(
        (state_settings.window_width, state_settings.window_height),
        (1920, 1080)
    );
    assert_eq!(state_settings.settings.render_width, None);
    assert_eq!(state_settings.settings.render_height, None);

    // 3. CLI overrides beat both settings.json and manifest.
    opts_default.window_mode = Some(WindowMode::Fullscreen);
    opts_default.width = Some(3840);
    opts_default.height = Some(2160);
    opts_default.resizable = Some(true);
    opts_default.render_width = Some(2560);
    opts_default.render_height = Some(1440);
    let (state_cli, resizable_cli) = resolve_initial_overlay_state(
        &world,
        scene_gfx,
        &settings_auto,
        true,
        manifest.window.resizable,
        &opts_default,
    );
    assert!(resizable_cli);
    assert_eq!(state_cli.window_mode, WindowMode::Fullscreen);
    assert_eq!(
        (state_cli.window_width, state_cli.window_height),
        (3840, 2160)
    );
    assert_eq!(state_cli.settings.render_width, Some(2560));
    assert_eq!(state_cli.settings.render_height, Some(1440));
}

#[test]
fn w3_settings_atomic_backup_recovery_and_storage_paths_resolution() {
    let dir = TempDirGuard::new("w3_settings_bak");

    let s1 = SettingsDocument {
        audio_master: 0.35,
        locale: "en".to_string(),
        width: 1600,
        height: 900,
        ..SettingsDocument::default()
    };
    let path = save_project_settings(Some(&dir.0), &s1).expect("save v1 settings");
    let bak = zulvox_contract::storage::StoragePaths::backup_path(&path);
    assert!(!bak.exists());

    let s2 = SettingsDocument {
        audio_master: 0.90,
        locale: "ja".to_string(),
        width: 2560,
        height: 1440,
        ..SettingsDocument::default()
    };
    save_project_settings(Some(&dir.0), &s2).expect("save v2 settings");
    assert!(bak.is_file());

    // Truncate primary settings.json -> load_project_settings_with_presence recovers v1 from .bak.
    fs::write(&path, b"{\"audioMaster\":").expect("truncate primary settings");
    let (recovered, present) = load_project_settings_with_presence(Some(&dir.0));
    assert!(present);
    assert_eq!(recovered.locale, "en");
    assert_eq!((recovered.width, recovered.height), (1600, 900));

    let (recovered_checked, present_checked) =
        zulvox_render::graphics_ui::try_load_project_settings_with_presence(Some(&dir.0))
            .expect("try_load recovers from .bak");
    assert!(present_checked);
    assert_eq!(recovered_checked.locale, "en");

    // Corrupt both primary and .bak -> try_load_project_settings_with_presence surfaces explicit error.
    fs::write(&path, b"{bad").unwrap();
    fs::write(&bak, b"{also_bad").unwrap();
    assert!(
        zulvox_render::graphics_ui::try_load_project_settings_with_presence(Some(&dir.0)).is_err()
    );

    // StoragePaths resolution for project root warns on default id and isolates custom id.
    let proj_dir = dir.0.join("proj");
    fs::create_dir_all(&proj_dir).unwrap();
    fs::write(
        proj_dir.join("zulvox.project.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "schemaVersion": 1,
            "name": "GfxStorageTest",
            "kind": "3d",
            "startupScene": "scenes/main.scene.json"
        }))
        .unwrap(),
    )
    .unwrap();
    let dev_paths =
        zulvox_render::graphics_ui::resolve_settings_storage_paths(&proj_dir, None, false)
            .expect("resolve dev paths");
    assert!(dev_paths.is_default_app_id);
    assert!(dev_paths.app_id_warning.is_some());
    assert_eq!(dev_paths.user_data_dir, proj_dir.join(".zulvox"));

    let saved_dev =
        zulvox_render::graphics_ui::save_settings_to_storage(&dev_paths, &s2).expect("save dev");
    assert_eq!(saved_dev, dev_paths.settings_path());
    let (loaded_dev, loaded_present) =
        zulvox_render::graphics_ui::load_settings_from_storage(&dev_paths).expect("load dev");
    assert!(loaded_present);
    assert_eq!(loaded_dev.locale, "ja");
}
