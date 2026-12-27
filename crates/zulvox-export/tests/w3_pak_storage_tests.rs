use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use zulvox_contract::storage::{
    StoragePaths, read_with_backup_fallback, write_durable_with_backup,
};
use zulvox_contract::{SCHEMA_VERSION, SaveSlotDocument, SettingsDocument};
use zulvox_export::pak::{
    embed_pak_into_executable, extract_embedded_to_cache_with_base,
    extract_pak_file_to_cache_with_base, pack_project_to_bytes, pack_project_to_file,
    pak_cache_dir_for_sha,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_w3_pak_{tag}_{}",
            uuid::Uuid::new_v4().simple()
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

fn create_sample_project(root: &Path, app_id: &str, marker_text: &str) {
    fs::create_dir_all(root.join("scenes")).unwrap();
    fs::create_dir_all(root.join("assets")).unwrap();
    fs::write(
        root.join("zulvox.project.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "schemaVersion": 1,
            "name": "W3PakTest",
            "kind": "3d",
            "startupScene": "scenes/main.scene.json",
            "application": {
                "id": app_id,
                "displayName": "W3 Pak Test",
                "executableName": "w3-pak-test"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("scenes/main.scene.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "schemaVersion": 1,
            "meta": { "name": "Main", "space": "3d" },
            "entities": []
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(root.join("assets/lore.txt"), marker_text.as_bytes()).unwrap();
}

#[test]
fn w3_pak_cache_is_separate_from_durable_user_data_and_survives_cache_wipe() {
    let tmp = TempDir::new("split");
    let proj_dir = tmp.path().join("project_v1");
    create_sample_project(&proj_dir, "com.zulvox.w3paktest", "version-one-content");

    let pak_path = tmp.path().join("dist/game.zpak");
    let manifest = pack_project_to_file(&proj_dir, &pak_path).unwrap();

    let cache_base = tmp.path().join("local_cache");
    let user_base = tmp.path().join("user_data");

    let (cache_dir, extracted_manifest) =
        extract_pak_file_to_cache_with_base(&pak_path, Some(&cache_base)).unwrap();
    assert_eq!(extracted_manifest.archive_sha256, manifest.archive_sha256);

    let expected_cache =
        pak_cache_dir_for_sha(Some(&cache_base), &manifest.archive_sha256).unwrap();
    assert_eq!(cache_dir, expected_cache);
    assert_eq!(
        cache_dir,
        cache_base.join("pak").join(&manifest.archive_sha256[..16])
    );
    assert!(cache_dir.join("assets/lore.txt").is_file());
    assert!(cache_dir.join(".ready").is_file());

    // Resolve durable user storage completely separate from the read-only pak cache.
    let paths = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.w3paktest",
        None,
        &cache_dir,
        Some(&cache_dir),
        &user_base,
    )
    .unwrap();
    assert_ne!(paths.user_data_dir, paths.read_only_content_dir);
    assert!(!paths.user_data_dir.starts_with(&cache_base));
    assert!(!cache_dir.join("saves").exists());
    assert!(!cache_dir.join("settings.json").exists());

    // Write durable save slot and settings into user_data_dir.
    let mut save = SaveSlotDocument {
        schema_version: SCHEMA_VERSION,
        slot: "slot1".to_string(),
        scene: "scenes/main.scene.json".to_string(),
        tick: 420,
        seed: 7,
        timestamp_unix_s: 1_700_000_000,
        goals_reached: vec!["beacon_1".to_string()],
        player_position: Some([1.0, 2.0, 3.0]),
        data: BTreeMap::new(),
        state_digest: Some("digest-420".to_string()),
        checksum: String::new(),
    };
    save.checksum = save.compute_checksum();
    let save_path = paths.save_slot_path("slot1").unwrap();
    write_durable_with_backup(
        &save_path,
        serde_json::to_vec_pretty(&save).unwrap().as_slice(),
    )
    .unwrap();

    let settings = SettingsDocument {
        audio_master: 0.45,
        locale: "fr".to_string(),
        ..SettingsDocument::default()
    };
    write_durable_with_backup(
        &paths.settings_path(),
        serde_json::to_vec_pretty(&settings).unwrap().as_slice(),
    )
    .unwrap();

    // Wipe the entire pak cache directory -> durable saves and settings remain intact.
    fs::remove_dir_all(&cache_base).unwrap();
    assert!(!cache_dir.exists());

    let (save_bytes, used_bak) = read_with_backup_fallback(&save_path).unwrap();
    assert!(!used_bak);
    let reloaded_save: SaveSlotDocument = serde_json::from_slice(&save_bytes).unwrap();
    assert_eq!(reloaded_save, save);
    assert!(reloaded_save.verify_checksum());

    let (settings_bytes, _) = read_with_backup_fallback(&paths.settings_path()).unwrap();
    let reloaded_settings: SettingsDocument = serde_json::from_slice(&settings_bytes).unwrap();
    assert_eq!(reloaded_settings, settings);

    // Re-extracting from .zpak rebuilds cache cleanly without touching durable saves/settings.
    let (rebuilt_dir, _) =
        extract_pak_file_to_cache_with_base(&pak_path, Some(&cache_base)).unwrap();
    assert_eq!(rebuilt_dir, cache_dir);
    assert_eq!(
        fs::read_to_string(rebuilt_dir.join("assets/lore.txt")).unwrap(),
        "version-one-content"
    );
}

#[test]
fn w3_pak_cache_rebuilds_cleanly_after_partial_corruption_and_embedded_update() {
    let tmp = TempDir::new("rebuild");
    let proj_v1 = tmp.path().join("proj_v1");
    let proj_v2 = tmp.path().join("proj_v2");
    create_sample_project(&proj_v1, "com.zulvox.rebuild", "build-one");
    create_sample_project(&proj_v2, "com.zulvox.rebuild", "build-two");

    let stub_exe = tmp.path().join("player.exe");
    fs::write(&stub_exe, b"MZ_STUB_HEADER").unwrap();

    let (pak1, m1) = pack_project_to_bytes(&proj_v1).unwrap();
    let (pak2, m2) = pack_project_to_bytes(&proj_v2).unwrap();
    assert_ne!(m1.archive_sha256, m2.archive_sha256);

    let exe1 = tmp.path().join("game_v1.exe");
    let exe2 = tmp.path().join("game_v2.exe");
    embed_pak_into_executable(&stub_exe, &pak1, &exe1).unwrap();
    embed_pak_into_executable(&stub_exe, &pak2, &exe2).unwrap();

    let cache_base = tmp.path().join("cache");
    let (dir1, _) = extract_embedded_to_cache_with_base(&exe1, Some(&cache_base))
        .unwrap()
        .expect("embedded pak v1");

    // Simulate partial cache loss: delete extracted asset while keeping .ready, plus leave stale file.
    fs::remove_file(dir1.join("assets/lore.txt")).unwrap();
    fs::write(dir1.join("stale.tmp"), b"stale").unwrap();

    let (dir1_rebuilt, _) = extract_embedded_to_cache_with_base(&exe1, Some(&cache_base))
        .unwrap()
        .expect("rebuilt pak v1");
    assert_eq!(dir1_rebuilt, dir1);
    assert_eq!(
        fs::read_to_string(dir1_rebuilt.join("assets/lore.txt")).unwrap(),
        "build-one"
    );
    assert!(
        !dir1_rebuilt.join("stale.tmp").exists(),
        "rebuilding cache should wipe stale files"
    );

    // Updating to build v2 uses a distinct content-addressed cache directory.
    let (dir2, _) = extract_embedded_to_cache_with_base(&exe2, Some(&cache_base))
        .unwrap()
        .expect("embedded pak v2");
    assert_ne!(dir1_rebuilt, dir2);
    assert_eq!(
        fs::read_to_string(dir2.join("assets/lore.txt")).unwrap(),
        "build-two"
    );
}
