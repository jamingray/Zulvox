use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use zulvox_contract::{
    Component, EntityDoc, MeshComponent, ProjectManifest, parse_manifest_json, parse_scene_json,
};
use zulvox_editor::app::{EditorApp, EditorConfig, EditorMode, build_world};
use zulvox_editor::menus::EntityCreateKind;
use zulvox_editor::settings::EditorPreferences;
use zulvox_script::{QuickJsScriptEngineFactory, ScriptConfig};
use zulvox_sim::{ScriptEngineFactory, SessionBuildConfig, build_session_world};
use zulvox_workspace::Workspace;

struct TempProject {
    dir: PathBuf,
}

impl TempProject {
    fn create(tag: &str, template: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_wave1_editor_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        Workspace::create(&dir, template, Some("Wave1EditorTest")).expect("create workspace");
        Self { dir }
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn editor_cfg(dir: PathBuf) -> EditorConfig {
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
fn a2_editor_playback_accumulator_supports_1hz_3hz_and_pause_resume_reset() {
    let proj = TempProject::create("a2_accum", "3d-starter");
    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);

    // 1. 1 Hz session (fixed_dt = 1.0 s) must accrue and step instead of starving at 0.25s cap.
    let mut m1 = app.workspace.manifest().clone();
    m1.physics.tick_rate = 1;
    app.apply_project_manifest_settings(m1).expect("set 1 Hz");
    assert!((app.world.clock.fixed_dt - 1.0).abs() < 1e-6);

    app.enter_play();
    assert_eq!(app.mode, EditorMode::Play);
    assert_eq!(app.world.clock.tick, 0);

    for _ in 0..4 {
        app.tick_playback(0.25);
    }
    assert_eq!(app.world.clock.tick, 1, "4x 0.25s at 1 Hz must step 1 tick");

    app.tick_playback(1.0);
    assert_eq!(app.world.clock.tick, 2, "1.0s at 1 Hz must step 1 tick");

    // Large stall at 1 Hz is clamped to dt <= fixed_dt.max(0.1) = 1.0s (no multi-tick burst).
    app.tick_playback(5.0);
    assert_eq!(app.world.clock.tick, 3);

    // Pause/resume drops accumulated partial time so resume does not burst.
    app.tick_playback(0.9);
    assert_eq!(app.world.clock.tick, 3);
    assert!((app.sim_accum_s() - 0.9).abs() < 1e-6);

    app.pause_play();
    assert_eq!(app.mode, EditorMode::Paused);
    assert_eq!(app.sim_accum_s(), 0.0);
    app.tick_playback(0.8);
    assert_eq!(app.world.clock.tick, 3);
    assert_eq!(app.sim_accum_s(), 0.0);

    app.enter_play();
    assert_eq!(app.sim_accum_s(), 0.0);
    app.tick_playback(0.2);
    assert_eq!(
        app.world.clock.tick, 3,
        "partial 0.2s after resume must not combine with pre-pause 0.9s"
    );

    // World::clock.paused inside Play mode also drops accumulated time.
    app.world.clock.paused = true;
    app.tick_playback(0.5);
    assert_eq!(app.sim_accum_s(), 0.0);
    app.world.clock.paused = false;

    app.return_to_edit();
    assert_eq!(app.mode, EditorMode::Edit);
    assert_eq!(app.sim_accum_s(), 0.0);
    assert_eq!(app.world.clock.tick, 0);

    // 2. 3 Hz session (fixed_dt = 1/3 s) accrues cleanly across frames.
    let mut m3 = app.workspace.manifest().clone();
    m3.physics.tick_rate = 3;
    app.apply_project_manifest_settings(m3).expect("set 3 Hz");
    assert!((app.world.clock.fixed_dt - (1.0 / 3.0)).abs() < 1e-6);

    app.enter_play();
    app.tick_playback(0.20);
    assert_eq!(app.world.clock.tick, 0);
    app.tick_playback(0.20);
    assert_eq!(
        app.world.clock.tick, 1,
        "0.40s total at 3 Hz must step 1 tick"
    );

    app.tick_playback(0.35);
    assert_eq!(app.world.clock.tick, 2);
    app.return_to_edit();

    // 3. High tick-rate (240 Hz) respects MAX_TICKS_PER_FRAME = 8 bound.
    let mut m240 = app.workspace.manifest().clone();
    m240.physics.tick_rate = 240;
    app.apply_project_manifest_settings(m240)
        .expect("set 240 Hz");
    app.enter_play();
    app.tick_playback(0.10);
    assert_eq!(
        app.world.clock.tick, 8,
        "single frame at 240 Hz must cap catch-up at 8 ticks"
    );
}

#[test]
fn w1_editor_preferences_save_uses_atomic_replace_without_temp_leftovers() {
    let proj = TempProject::create("w1_prefs", "3d-starter");
    let prefs_dir = proj.dir.join("prefs_out");
    let prefs_path = prefs_dir.join("editor_prefs.json");

    let mut prefs = EditorPreferences {
        grid_snap: true,
        translate_snap: 0.5,
        ..EditorPreferences::default()
    };
    prefs.save_to(&prefs_path).expect("initial prefs save");

    prefs.translate_snap = 1.0;
    prefs.ui_scale = 1.25;
    prefs.save_to(&prefs_path).expect("overwrite prefs save");

    let loaded = EditorPreferences::load_from(&prefs_path);
    assert!(loaded.grid_snap);
    assert!((loaded.translate_snap - 1.0).abs() < 1e-5);
    assert!((loaded.ui_scale - 1.25).abs() < 1e-5);

    let leftover_temps: Vec<_> = fs::read_dir(&prefs_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains("tmp"))
        .collect();
    assert!(
        leftover_temps.is_empty(),
        "leftover temps: {leftover_temps:?}"
    );
}

#[test]
fn w1_conflict_handling_and_service_client_routing() {
    let proj = TempProject::create("w1_conflict", "3d-starter");
    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);

    // 1. Direct locked Workspace conflict: external writer advances head revision.
    let target_id = app.scene_doc.entities[0].id.clone();
    let orig_name = app.scene_doc.entities[0].name.clone();

    let mut external_ws = Workspace::open(&proj.dir).expect("open external ws");
    let ext_out = external_ws
        .write_script(
            "external-agent",
            "scripts/ext.ts",
            "export const x = 1;\n",
            Some("external commit"),
        )
        .expect("external write");

    let err = app
        .rename_entity(&target_id, "Stale Rename")
        .expect_err("stale expected_revision must trigger Conflict");
    assert!(
        err.to_lowercase().contains("conflict"),
        "expected conflict diagnostic, got: {err}"
    );
    // Non-destructive: entity name on disk must remain unchanged, and editor refreshed its head.
    let disk_scene = external_ws.read_scene(None).expect("read scene");
    assert_eq!(disk_scene.entity(&target_id).unwrap().name, orig_name);
    assert_eq!(
        app.known_head_revision(),
        Some(ext_out.revision_id.as_str())
    );

    // Retry with refreshed head succeeds and pushes to undo_stack.
    let rename_rev = app
        .rename_entity(&target_id, "Refreshed Rename")
        .expect("retry rename after refresh succeeds");
    assert_eq!(
        app.scene_doc.entity(&target_id).unwrap().name,
        "Refreshed Rename"
    );
    assert_eq!(
        app.undo_stack.last().map(String::as_str),
        Some(rename_rev.as_str())
    );

    // 2. Service-active routing via WorkspaceServiceClient + positional entity conflict detection.
    app.connect_or_start_service();
    assert!(app.has_service());

    app.create_entity_preset(EntityCreateKind::Box, None);
    let box_a = app.selected_entity.clone().expect("box_a");
    app.create_entity_preset(EntityCreateKind::Sphere, None);
    let sphere_b = app.selected_entity.clone().expect("sphere_b");

    // External handle deletes box_a, shifting sphere_b's entity index AND advancing head.
    let mut ext2 = Workspace::open(&proj.dir).expect("open ext2");
    ext2.entity_delete("external-agent", None, &box_a, Some("delete box_a"))
        .expect("delete box_a externally");

    // Editor (via service client) still believes sphere_b is at its old index & old head -> Conflict!
    let conflict_err = app
        .rename_entity(&sphere_b, "Should Conflict")
        .expect_err("service client must reject stale revision/entity index");
    assert!(
        conflict_err.to_lowercase().contains("conflict"),
        "expected conflict from service client, got: {conflict_err}"
    );
    assert_eq!(
        app.scene_doc.entity(&sphere_b).map(|e| e.name.as_str()),
        Some(
            ext2.read_scene(None)
                .unwrap()
                .entity(&sphere_b)
                .unwrap()
                .name
                .as_str()
        )
    );

    // Retry after conflict refresh succeeds through WorkspaceServiceClient.
    app.rename_entity(&sphere_b, "Sphere B Safe")
        .expect("retry rename via service succeeds");
    assert_eq!(
        app.scene_doc.entity(&sphere_b).unwrap().name,
        "Sphere B Safe"
    );

    // write_script_asset through active service succeeds and records on undo_stack.
    let script_rev = app
        .write_script_asset(
            "scripts/via_service.ts",
            "export const svc = true;\n",
            Some("write via service"),
        )
        .expect("write_script_asset via service");
    assert_eq!(
        app.undo_stack.last().map(String::as_str),
        Some(script_rev.as_str())
    );
}

#[test]
fn w2_undo_redo_preserves_stack_on_failure_and_supports_rename_asset_and_hierarchy() {
    let proj = TempProject::create("w2_undo_redo", "3d-starter");

    // Seed an asset referenced by the scene so rename_asset updates scene refs and file_ops.
    fs::create_dir_all(proj.dir.join("assets/materials")).unwrap();
    fs::write(
        proj.dir.join("assets/materials/crate.mat.json"),
        r##"{ "schemaVersion": 1, "id": "crate_mat", "name": "Crate Mat", "baseColor": "#ffaa00" }"##,
    )
    .unwrap();
    {
        let mut ws = Workspace::open(&proj.dir).unwrap();
        let decl_ops = serde_json::json!([
            { "op": "add", "path": "/assets/crate_mat", "value": { "kind": "material", "path": "assets/materials/crate.mat.json" } }
        ]);
        ws.apply_scene_patch("human", None, &decl_ops, "declare crate_mat", false)
            .unwrap();
        let mut ent = EntityDoc::new("prop_mat", "Prop Mat");
        ent.components.insert(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: Some("crate_mat".to_string()),
            color: None,
            cast_shadow: true,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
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
        }));
        ws.entity_add("human", None, ent, Some("add prop_mat"))
            .unwrap();
    }

    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);

    // 1. rename_entity + reparent_entity push to undo_stack and undo/redo cleanly.
    app.create_entity_preset(EntityCreateKind::Empty, None);
    let parent_id = app.selected_entity.clone().expect("parent_id");
    app.create_entity_preset(EntityCreateKind::Empty, None);
    let child_id = app.selected_entity.clone().expect("child_id");

    app.rename_entity(&child_id, "Renamed Child")
        .expect("rename child");
    assert_eq!(
        app.scene_doc.entity(&child_id).unwrap().name,
        "Renamed Child"
    );

    app.reparent_entity(&child_id, Some(&parent_id));
    assert_eq!(
        app.scene_doc.entity(&child_id).unwrap().parent.as_deref(),
        Some(parent_id.as_str())
    );

    assert!(app.perform_undo().is_some());
    assert_eq!(app.scene_doc.entity(&child_id).unwrap().parent, None);

    assert!(app.perform_undo().is_some());
    assert_ne!(
        app.scene_doc.entity(&child_id).unwrap().name,
        "Renamed Child"
    );

    assert!(app.perform_redo().is_some());
    assert_eq!(
        app.scene_doc.entity(&child_id).unwrap().name,
        "Renamed Child"
    );

    assert!(app.perform_redo().is_some());
    assert_eq!(
        app.scene_doc.entity(&child_id).unwrap().parent.as_deref(),
        Some(parent_id.as_str())
    );

    // 2. rename_asset undo/redo restores moved file & updated scene references symmetrically.
    let rep = app
        .rename_asset(
            "assets/materials/crate.mat.json",
            "assets/materials/crate_v2.mat.json",
        )
        .expect("rename_asset");
    assert_eq!(rep.updated_scenes.len(), 1);
    assert!(!proj.dir.join("assets/materials/crate.mat.json").exists());
    assert!(
        proj.dir
            .join("assets/materials/crate_v2.mat.json")
            .is_file()
    );
    assert_eq!(
        app.scene_doc
            .assets
            .get("crate_mat")
            .map(|d| d.path.as_str()),
        Some("assets/materials/crate_v2.mat.json")
    );

    // Simulate revert failure by temporarily hiding the revision.json of the top undo entry.
    let top_undo_rev = app.undo_stack.last().unwrap().clone();
    let rev_json_path = proj
        .dir
        .join(".zulvox/revisions")
        .join(&top_undo_rev)
        .join("revision.json");
    let rev_json_backup = proj
        .dir
        .join(".zulvox/revisions")
        .join(&top_undo_rev)
        .join("revision.json.bak_test");
    fs::rename(&rev_json_path, &rev_json_backup).expect("hide revision.json");

    let undo_len_before = app.undo_stack.len();
    assert!(
        app.perform_undo().is_none(),
        "undo must fail when revision metadata is unreadable"
    );
    assert_eq!(
        app.undo_stack.len(),
        undo_len_before,
        "failed undo must NOT pop undo_stack"
    );
    assert_eq!(app.undo_stack.last(), Some(&top_undo_rev));
    assert!(app.redo_stack.is_empty());

    // Restore revision.json -> retry perform_undo succeeds cleanly!
    fs::rename(&rev_json_backup, &rev_json_path).expect("restore revision.json");
    let undo_rev = app.perform_undo().expect("retry undo succeeds");
    assert_eq!(app.undo_stack.len(), undo_len_before - 1);
    assert_eq!(app.redo_stack.last(), Some(&undo_rev));
    assert!(proj.dir.join("assets/materials/crate.mat.json").is_file());
    assert!(!proj.dir.join("assets/materials/crate_v2.mat.json").exists());
    assert_eq!(
        app.scene_doc
            .assets
            .get("crate_mat")
            .map(|d| d.path.as_str()),
        Some("assets/materials/crate.mat.json")
    );

    // Failed perform_redo preserves redo_stack entry and succeeds on retry.
    let redo_rev_json = proj
        .dir
        .join(".zulvox/revisions")
        .join(&undo_rev)
        .join("revision.json");
    let redo_rev_backup = proj
        .dir
        .join(".zulvox/revisions")
        .join(&undo_rev)
        .join("revision.json.bak_test");
    fs::rename(&redo_rev_json, &redo_rev_backup).expect("hide redo revision.json");
    assert!(app.perform_redo().is_none());
    assert_eq!(app.redo_stack.last(), Some(&undo_rev));

    fs::rename(&redo_rev_backup, &redo_rev_json).expect("restore redo revision.json");
    app.perform_redo()
        .expect("retry redo rename_asset succeeds");
    assert!(app.redo_stack.is_empty());
    assert!(!proj.dir.join("assets/materials/crate.mat.json").exists());
    assert!(
        proj.dir
            .join("assets/materials/crate_v2.mat.json")
            .is_file()
    );
}

#[test]
fn s1_s2_verdant_spire_2d_editor_matches_runtime_content_and_tick_digests() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let verdant_dir = manifest_dir
        .join("..")
        .join("..")
        .join("games")
        .join("verdant-spire-2d");

    // 1. Open via EditorApp + build_world directly.
    let mut app = EditorApp::open(editor_cfg(verdant_dir.clone())).expect("open verdant-spire-2d");
    app.set_persist_prefs(false);

    let (mut built_world, editor_report) =
        build_world(&app.workspace, &app.scene_doc).expect("build_world succeeds");

    // 2. Build reference runtime/player world via shared SessionBuildConfig + build_session_world.
    let manifest: ProjectManifest =
        parse_manifest_json(&fs::read_to_string(verdant_dir.join("zulvox.project.json")).unwrap())
            .unwrap();
    let scene_rel = manifest.startup_scene.clone();
    let scene =
        parse_scene_json(&fs::read_to_string(verdant_dir.join(&scene_rel)).unwrap()).unwrap();
    let factory: Arc<dyn ScriptEngineFactory> =
        Arc::new(QuickJsScriptEngineFactory::new(ScriptConfig::default()));
    let (mut runtime_world, runtime_report) = build_session_world(
        scene,
        Some(&manifest),
        SessionBuildConfig {
            project_root: Some(verdant_dir.clone()),
            storage_paths: None,
            save_disk_enabled: false,
            script_engine_factory: Some(factory),
            active_scene_path: Some(scene_rel),
            seed: Some(0),
        },
    )
    .expect("build runtime reference world");

    // Verify content inventory counts match identically across EditorApp, build_world, and runtime.
    assert_eq!(editor_report, runtime_report);
    assert!(!app.world.save_disk_enabled);
    assert_eq!(app.world.sequences.len(), runtime_world.sequences.len());
    assert_eq!(
        app.world.behavior_trees.len(),
        runtime_world.behavior_trees.len()
    );
    assert_eq!(app.world.dialogues.len(), runtime_world.dialogues.len());
    assert_eq!(
        app.world.spritesheets.len(),
        runtime_world.spritesheets.len()
    );
    assert_eq!(
        app.world.item_databases.len(),
        runtime_world.item_databases.len()
    );
    assert_eq!(
        app.world.scene_catalog.len(),
        runtime_world.scene_catalog.len()
    );
    assert_eq!(app.world.anim_graphs.len(), runtime_world.anim_graphs.len());

    assert!(!app.world.sequences.is_empty());
    assert!(!app.world.behavior_trees.is_empty());
    assert!(!app.world.dialogues.is_empty());
    assert!(app.world.spritesheets.len() >= 2);
    assert!(app.world.scene_catalog.len() >= 3);

    // Verify tick digests match bit-for-bit at ticks 0, 1, 60, 600.
    assert_eq!(
        app.world.digest(),
        runtime_world.digest(),
        "tick 0 mismatch"
    );
    assert_eq!(
        built_world.digest(),
        runtime_world.digest(),
        "build_world tick 0 mismatch"
    );

    app.enter_play();
    app.tick_playback(1.0 / 60.0);
    built_world.step_tick();
    runtime_world.step_tick();
    assert_eq!(app.world.clock.tick, 1);
    assert_eq!(
        app.world.digest(),
        runtime_world.digest(),
        "tick 1 mismatch"
    );
    assert_eq!(
        built_world.digest(),
        runtime_world.digest(),
        "build_world tick 1 mismatch"
    );

    // Step to tick 60.
    for _ in 1..60 {
        app.tick_playback(1.0 / 60.0);
        built_world.step_tick();
        runtime_world.step_tick();
    }
    assert_eq!(app.world.clock.tick, 60);
    assert_eq!(
        app.world.digest(),
        runtime_world.digest(),
        "tick 60 mismatch"
    );
    assert_eq!(
        built_world.digest(),
        runtime_world.digest(),
        "build_world tick 60 mismatch"
    );

    // Step to tick 600.
    for _ in 60..600 {
        app.tick_playback(1.0 / 60.0);
        built_world.step_tick();
        runtime_world.step_tick();
    }
    assert_eq!(app.world.clock.tick, 600);
    assert_eq!(
        app.world.digest(),
        runtime_world.digest(),
        "tick 600 mismatch"
    );
    assert_eq!(
        built_world.digest(),
        runtime_world.digest(),
        "build_world tick 600 mismatch"
    );

    // 3. S1 check: build_world on script-free title.scene.json attaches QuickJsScriptEngineFactory,
    //    so transitioning into scripted spire.scene.json lazily initializes scripts.
    let title_doc =
        parse_scene_json(&fs::read_to_string(verdant_dir.join("scenes/title.scene.json")).unwrap())
            .unwrap();
    let ws_ro = Workspace::open(&verdant_dir).unwrap();
    let (mut title_world, _) = build_world(&ws_ro, &title_doc).expect("build title world");
    assert!(
        title_world.script_stats().is_none(),
        "script-free title scene starts without an active JS runtime"
    );
    assert!(title_world.queue_scene_transition("scenes/spire.scene.json", 0.0));
    title_world.step_tick();
    assert_eq!(title_world.scene.meta.name, "Verdant Spire 2D");
    assert!(
        title_world.script_stats().is_some(),
        "transition to spire.scene.json must lazily instantiate QuickJsScriptEngine via factory"
    );

    // 4. S2 item_databases check on upper_canopy.scene.json (which declares canopy_items).
    let upper_rel = "scenes/upper_canopy.scene.json";
    let upper_doc =
        parse_scene_json(&fs::read_to_string(verdant_dir.join(upper_rel)).unwrap()).unwrap();
    let (upper_editor_world, upper_editor_report) =
        build_world(&ws_ro, &upper_doc).expect("build upper_canopy editor world");
    let upper_factory: Arc<dyn ScriptEngineFactory> =
        Arc::new(QuickJsScriptEngineFactory::new(ScriptConfig::default()));
    let (upper_runtime_world, upper_runtime_report) = build_session_world(
        upper_doc,
        Some(&manifest),
        SessionBuildConfig {
            project_root: Some(verdant_dir.clone()),
            storage_paths: None,
            save_disk_enabled: false,
            script_engine_factory: Some(upper_factory),
            active_scene_path: Some(upper_rel.to_string()),
            seed: Some(0),
        },
    )
    .expect("build upper_canopy runtime world");
    assert_eq!(upper_editor_report, upper_runtime_report);
    assert!(!upper_editor_world.item_databases.is_empty());
    assert_eq!(
        upper_editor_world.item_databases.len(),
        upper_runtime_world.item_databases.len()
    );
    assert_eq!(upper_editor_world.digest(), upper_runtime_world.digest());
}

#[test]
fn w1_save_selected_as_prefab_detects_conflict_and_routes_through_service() {
    let proj = TempProject::create("w1_prefab_conflict", "3d-starter");
    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);

    let sel_id = app.selected_entity.clone().expect("selected entity");
    let expected_prefab_path = proj.dir.join(format!("prefabs/{sel_id}.prefab.json"));

    // 1. Direct locked Workspace conflict: external writer advances head revision.
    let mut ext_ws = Workspace::open(&proj.dir).expect("open external ws");
    let ext_out = ext_ws
        .write_script(
            "external-agent",
            "scripts/ext_prefab.ts",
            "export const p = 1;\n",
            Some("external commit"),
        )
        .expect("external commit");

    app.save_selected_as_prefab();
    assert!(
        !expected_prefab_path.exists(),
        "conflicted save_selected_as_prefab must not write prefab on stale head"
    );
    assert!(app.undo_stack.is_empty());
    assert_eq!(
        app.known_head_revision(),
        Some(ext_out.revision_id.as_str()),
        "conflict must refresh known_head_revision"
    );

    // Retry with refreshed head succeeds and pushes to undo_stack.
    app.save_selected_as_prefab();
    assert!(expected_prefab_path.is_file());
    assert_eq!(app.undo_stack.len(), 1);

    // 2. Service-active routing through WorkspaceServiceClient::create_prefab_from_entities.
    app.connect_or_start_service();
    assert!(app.has_service());

    app.create_entity_preset(EntityCreateKind::Box, None);
    let box_id = app.selected_entity.clone().expect("box_id");
    let box_prefab_path = proj.dir.join(format!("prefabs/{box_id}.prefab.json"));
    let undo_len_before_ext = app.undo_stack.len();

    let mut ext2 = Workspace::open(&proj.dir).expect("open ext2");
    let ext2_out = ext2
        .write_script(
            "external-agent",
            "scripts/ext_prefab_2.ts",
            "export const p2 = 2;\n",
            Some("external commit 2"),
        )
        .expect("external commit 2");

    app.save_selected_as_prefab();
    assert!(
        !box_prefab_path.exists(),
        "service client create_prefab_from_entities must reject stale head"
    );
    assert_eq!(app.undo_stack.len(), undo_len_before_ext);
    assert_eq!(
        app.known_head_revision(),
        Some(ext2_out.revision_id.as_str())
    );

    // Retry after refresh succeeds through WorkspaceServiceClient and supports undo.
    app.save_selected_as_prefab();
    assert!(box_prefab_path.is_file());
    assert_eq!(app.undo_stack.len(), undo_len_before_ext + 1);
    app.perform_undo().expect("undo saved prefab");
    assert!(!box_prefab_path.exists());
}

#[test]
fn w1_code_editor_routes_through_expected_revision_service_and_undo_stack() {
    let proj = TempProject::create("w1_code_editor", "3d-starter");
    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.connect_or_start_service();
    assert!(app.has_service());

    // 1. Create script & shader via code_editor helpers -> recorded on undo_stack & known_head_revision.
    let ts_rel = app
        .create_new_script("hud_helper")
        .expect("create_new_script");
    assert_eq!(ts_rel, "scripts/hud_helper.ts");
    assert_eq!(app.undo_stack.len(), 1);
    let rev_ts_create = app.undo_stack.last().unwrap().clone();
    assert_eq!(app.known_head_revision(), Some(rev_ts_create.as_str()));

    let wgsl_rel = app
        .create_shader_from_template("crystal_v2", "crystal_pulse")
        .expect("create_shader_from_template");
    assert_eq!(wgsl_rel, "assets/shaders/crystal_v2.shader.wgsl");
    assert_eq!(app.undo_stack.len(), 2);
    let rev_wgsl_create = app.undo_stack.last().unwrap().clone();
    assert_eq!(app.known_head_revision(), Some(rev_wgsl_create.as_str()));

    // 2. External commit advances head -> save_and_reload_open_code on script rejects with Conflict.
    app.open_code_file(&ts_rel).expect("open script");
    let orig_ts = app.code_editor.buffer.clone();
    app.code_editor.buffer = format!("{orig_ts}\n// local edit\n");

    let mut ext_ws = Workspace::open(&proj.dir).expect("open external ws");
    let ext_ts = ext_ws
        .write_script(
            "external-agent",
            "scripts/other.ts",
            "export const o = 1;\n",
            Some("external commit"),
        )
        .expect("external commit");

    let err = app
        .save_and_reload_open_code()
        .expect_err("stale script save must trigger Conflict");
    assert!(
        err.to_lowercase().contains("conflict"),
        "expected conflict error, got: {err}"
    );
    assert!(
        !fs::read_to_string(proj.dir.join(&ts_rel))
            .unwrap()
            .contains("// local edit"),
        "conflicted script save must not overwrite disk"
    );
    assert_eq!(app.known_head_revision(), Some(ext_ts.revision_id.as_str()));

    // Retry after conflict refresh succeeds via WorkspaceServiceClient and supports undo.
    let saved_ts_rev = app
        .save_and_reload_open_code()
        .expect("retry script save succeeds");
    assert_eq!(app.undo_stack.last(), Some(&saved_ts_rev));
    assert!(
        fs::read_to_string(proj.dir.join(&ts_rel))
            .unwrap()
            .contains("// local edit")
    );
    app.perform_undo().expect("undo script save");
    assert!(
        !fs::read_to_string(proj.dir.join(&ts_rel))
            .unwrap()
            .contains("// local edit")
    );

    // 3. External commit advances head -> save_and_reload_open_code on shader rejects with Conflict.
    app.open_code_file(&wgsl_rel).expect("open shader");
    let orig_wgsl = app.code_editor.buffer.clone();
    app.code_editor.buffer = format!("{orig_wgsl}\n// local shader edit\n");

    let ext_sh = ext_ws
        .write_script(
            "external-agent",
            "scripts/other2.ts",
            "export const o2 = 2;\n",
            Some("external commit 2"),
        )
        .expect("external commit 2");

    let err_sh = app
        .save_and_reload_open_code()
        .expect_err("stale shader save must trigger Conflict");
    assert!(
        err_sh.to_lowercase().contains("conflict"),
        "expected conflict error, got: {err_sh}"
    );
    assert!(
        !fs::read_to_string(proj.dir.join(&wgsl_rel))
            .unwrap()
            .contains("// local shader edit")
    );
    assert_eq!(app.known_head_revision(), Some(ext_sh.revision_id.as_str()));

    let saved_sh_rev = app
        .save_and_reload_open_code()
        .expect("retry shader save succeeds");
    assert_eq!(app.undo_stack.last(), Some(&saved_sh_rev));
    assert!(
        fs::read_to_string(proj.dir.join(&wgsl_rel))
            .unwrap()
            .contains("// local shader edit")
    );
}

#[test]
fn a2_play_mode_releases_jump_interact_and_focus_loss_clears_held_inputs() {
    let proj = TempProject::create("a2_play_input", "3d-starter");
    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.prefs.ui_scale = 1.0;

    let ctx = egui::Context::default();
    let run_ui = |app: &mut EditorApp, events: Vec<egui::Event>| {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1280.0, 720.0),
            )),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| app.ui(ui));
        out.textures_delta.clear();
    };

    // Initialize UI layout once, then enter Play mode.
    run_ui(&mut app, vec![]);
    app.enter_play();
    app.play_cursor_captured = true;

    let key_ev = |key: egui::Key, pressed: bool| egui::Event::Key {
        key,
        physical_key: None,
        pressed,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };

    // 1. Press Space (jump), E (interact), and W (move) in Play mode.
    run_ui(
        &mut app,
        vec![
            key_ev(egui::Key::Space, true),
            key_ev(egui::Key::E, true),
            key_ev(egui::Key::W, true),
        ],
    );
    assert!(app.world.input.held("jump"), "jump should be held on press");
    assert!(
        app.world.input.held("interact"),
        "interact should be held on press"
    );
    assert!(app.world.input.axis("move")[1] > 0.5);

    // 2. Release Space, E, and W -> must emit pressed: Some(false) and clear held inputs.
    run_ui(
        &mut app,
        vec![
            key_ev(egui::Key::Space, false),
            key_ev(egui::Key::E, false),
            key_ev(egui::Key::W, false),
        ],
    );
    assert!(
        !app.world.input.held("jump"),
        "jump must be released when Space is released"
    );
    assert!(
        !app.world.input.held("interact"),
        "interact must be released when E is released"
    );
    assert_eq!(app.world.input.axis("move"), [0.0, 0.0]);

    // 3. Re-hold inputs + accumulate mouse look delta, then trigger focus loss (`clear_play_inputs`).
    run_ui(
        &mut app,
        vec![
            key_ev(egui::Key::Space, true),
            key_ev(egui::Key::E, true),
            key_ev(egui::Key::D, true),
        ],
    );
    app.handle_play_device_mouse_motion(12.0, -5.0);
    assert!(app.world.input.held("jump"));
    assert!(app.world.input.held("interact"));
    assert!(app.world.input.axis("move")[0] > 0.5);
    assert_eq!(app.world.player_look_delta(0), [12.0, -5.0]);

    app.clear_play_inputs();
    assert!(!app.play_cursor_captured);
    assert!(!app.world.input.held("jump"));
    assert!(!app.world.input.held("interact"));
    assert_eq!(app.world.input.axis("move"), [0.0, 0.0]);
    assert_eq!(app.world.input.axis("look"), [0.0, 0.0]);
    assert_eq!(app.world.player_look_delta(0), [0.0, 0.0]);
}
