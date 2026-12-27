use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;
use zulvox_contract::storage::StoragePaths;
use zulvox_contract::{
    ProjectTemplate, SettingsDocument, generate_template, parse_manifest_json, parse_scene_json,
};
use zulvox_export::pak::{
    embed_pak_into_executable, extract_embedded_to_cache_with_base, pack_project_to_bytes,
};
use zulvox_render::graphics_ui::{
    load_settings_from_storage, save_settings_to_storage, try_load_project_settings_with_presence,
};
use zulvox_sim::World;

use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zulvox_challenger_w3_player_{tag}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn w3_build_a_saves_and_settings_survive_build_b_and_pak_cache_wipe() {
    let tmp = TempDir::new("build_ab");
    let proj_dir = tmp.path().join("project");
    fs::create_dir_all(proj_dir.join("scenes")).unwrap();
    fs::create_dir_all(proj_dir.join("assets")).unwrap();

    let mut generated = generate_template(ProjectTemplate::ThreeDEmpty, "Survive Game");
    generated.manifest.application.id = "com.zulvox.survive.test".to_string();
    generated.manifest.application.display_name = "Survive Game".to_string();

    fs::write(
        proj_dir.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        proj_dir.join(&generated.scene_path),
        generated.scene.to_canonical_json().unwrap(),
    )
    .unwrap();
    fs::write(proj_dir.join("assets/lore.txt"), b"BUILD_A_LORE").unwrap();

    let stub_exe = tmp.path().join("player_stub.exe");
    fs::write(&stub_exe, b"MZ_STUB_PLAYER").unwrap();

    // Build A
    let (pak_a, man_a) = pack_project_to_bytes(&proj_dir).unwrap();
    let exe_a = tmp.path().join("build_a.exe");
    embed_pak_into_executable(&stub_exe, &pak_a, &exe_a).unwrap();

    let cache_base = tmp.path().join("cache");
    let user_base = tmp.path().join("userdata");

    let (cache_a, _) = extract_embedded_to_cache_with_base(&exe_a, Some(&cache_base))
        .unwrap()
        .unwrap();
    let manifest_a =
        parse_manifest_json(&fs::read_to_string(cache_a.join("zulvox.project.json")).unwrap())
            .unwrap();
    let scene_a =
        parse_scene_json(&fs::read_to_string(cache_a.join(&manifest_a.startup_scene)).unwrap())
            .unwrap();
    let paths_a = StoragePaths::resolve_with_user_data_base(
        &manifest_a.application.id,
        None,
        &cache_a,
        Some(&cache_a),
        &user_base,
    )
    .unwrap();

    // Build A saves slot + graphics settings
    let mut world_a = World::from_scene(scene_a, Some(&manifest_a), 42);
    world_a.set_storage_paths(paths_a.clone(), true);
    world_a.step_n(15);
    world_a
        .save_write("slot1", BTreeMap::from([("hp".to_string(), json!(88))]))
        .unwrap();

    let mut settings_a = SettingsDocument::default();
    settings_a.width = 2560;
    settings_a.height = 1440;
    settings_a.audio_master = 0.42;
    save_settings_to_storage(&paths_a, &settings_a).unwrap();

    // Modify asset and build B
    fs::write(proj_dir.join("assets/lore.txt"), b"BUILD_B_LORE_UPDATED").unwrap();
    let (pak_b, man_b) = pack_project_to_bytes(&proj_dir).unwrap();
    assert_ne!(man_a.archive_sha256, man_b.archive_sha256);
    let exe_b = tmp.path().join("build_b.exe");
    embed_pak_into_executable(&stub_exe, &pak_b, &exe_b).unwrap();

    let (cache_b, _) = extract_embedded_to_cache_with_base(&exe_b, Some(&cache_base))
        .unwrap()
        .unwrap();
    assert_ne!(cache_a, cache_b);

    // Delete entire pak extraction cache
    fs::remove_dir_all(&cache_base).unwrap();
    assert!(!cache_a.exists() && !cache_b.exists());

    // Build B runs again after cache wipe -> re-extracts Build B content, reads Build A's save & settings!
    let (cache_b2, _) = extract_embedded_to_cache_with_base(&exe_b, Some(&cache_base))
        .unwrap()
        .unwrap();
    assert_eq!(
        fs::read_to_string(cache_b2.join("assets/lore.txt")).unwrap(),
        "BUILD_B_LORE_UPDATED"
    );
    let manifest_b =
        parse_manifest_json(&fs::read_to_string(cache_b2.join("zulvox.project.json")).unwrap())
            .unwrap();
    let scene_b =
        parse_scene_json(&fs::read_to_string(cache_b2.join(&manifest_b.startup_scene)).unwrap())
            .unwrap();
    let paths_b = StoragePaths::resolve_with_user_data_base(
        &manifest_b.application.id,
        None,
        &cache_b2,
        Some(&cache_b2),
        &user_base,
    )
    .unwrap();

    let mut world_b = World::from_scene(scene_b, Some(&manifest_b), 42);
    world_b.set_storage_paths(paths_b.clone(), true);
    let (loaded_save, valid) = world_b.save_read("slot1").unwrap().unwrap();
    assert!(valid);
    assert_eq!(loaded_save.tick, 15);
    assert_eq!(loaded_save.data.get("hp"), Some(&json!(88)));

    let (loaded_settings, present) = load_settings_from_storage(&paths_b).unwrap();
    assert!(present);
    assert_eq!(loaded_settings.width, 2560);
    assert_eq!(loaded_settings.height, 1440);
    assert!((loaded_settings.audio_master - 0.42).abs() < 1e-6);
}

#[test]
fn w3_world_save_read_and_settings_corrupt_primary_vs_schema_corrupt_and_both_corrupt() {
    let tmp = TempDir::new("corrupt_save_settings");
    let generated = generate_template(ProjectTemplate::ThreeDEmpty, "CorruptTest");
    let paths = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.corrupttest",
        None,
        tmp.path(),
        None,
        tmp.path(),
    )
    .unwrap();

    // Save v1 then v2 so .bak has v1
    let mut world_writer = World::from_scene(generated.scene.clone(), Some(&generated.manifest), 1);
    world_writer.set_storage_paths(paths.clone(), true);
    world_writer.step_n(5);
    world_writer
        .save_write("slot1", BTreeMap::from([("v".to_string(), json!(1))]))
        .unwrap();
    world_writer.step_n(5);
    world_writer
        .save_write("slot1", BTreeMap::from([("v".to_string(), json!(2))]))
        .unwrap();

    let save_path = paths.save_slot_path("slot1").unwrap();
    let save_bak = StoragePaths::backup_path(&save_path);

    // Fresh World (no in-memory save cache) reading from disk
    let mut world_reader = World::from_scene(generated.scene.clone(), Some(&generated.manifest), 1);
    world_reader.set_storage_paths(paths.clone(), true);

    // 1. Truncated primary JSON -> recovers v1 from .bak
    fs::write(&save_path, b"{\"slot\":").unwrap();
    let (rec_trunc, valid_trunc) = world_reader.save_read("slot1").unwrap().unwrap();
    assert!(valid_trunc);
    assert_eq!(rec_trunc.data.get("v"), Some(&json!(1)));

    // 2. Schema-corrupt primary JSON (`{}`) with valid .bak -> MUST recover from .bak (not fail!)
    fs::write(&save_path, b"{}").unwrap();
    let rec_schema = world_reader.save_read("slot1");
    assert!(
        rec_schema.is_ok(),
        "BUG: World::save_read failed to recover from .bak when primary was schema-corrupt `{{}}`: {:?}",
        rec_schema
    );

    // 3. Corrupt BOTH primary and .bak -> must return Err!
    fs::write(&save_path, b"{bad").unwrap();
    fs::write(&save_bak, b"{bad_bak").unwrap();
    assert!(world_reader.save_read("slot1").is_err());

    // 4. Settings: corrupt primary with valid .bak recovers; corrupt BOTH returns Err
    let mut s1 = SettingsDocument::default();
    s1.width = 1600;
    let mut s2 = SettingsDocument::default();
    s2.width = 1920;
    save_settings_to_storage(&paths, &s1).unwrap();
    save_settings_to_storage(&paths, &s2).unwrap();

    let set_path = paths.settings_path();
    let set_bak = StoragePaths::backup_path(&set_path);

    fs::write(&set_path, b"{}").unwrap();
    let (rec_set, present) =
        try_load_project_settings_with_presence(Some(&paths.user_data_dir)).unwrap();
    assert!(present);
    assert_eq!(rec_set.width, 1600);

    fs::write(&set_path, b"{bad").unwrap();
    fs::write(&set_bak, b"{bad_bak").unwrap();
    assert!(try_load_project_settings_with_presence(Some(&paths.user_data_dir)).is_err());
}
