use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use zulvox_contract::storage::{
    StoragePaths, pak_cache_dir, read_with_backup_fallback, write_durable_with_backup,
};
use zulvox_contract::{
    ProjectTemplate, SettingsDocument, generate_template, parse_manifest_json, parse_scene_json,
};
use zulvox_export::{embed_pak_into_executable, pack_project_to_bytes};
use zulvox_sim::World;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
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

struct IsolatedEnv {
    local_appdata: PathBuf,
    xdg_data_home: PathBuf,
    xdg_cache_home: PathBuf,
    home_dir: PathBuf,
}

impl IsolatedEnv {
    fn under(root: &Path) -> Self {
        let local_appdata = root.join("localappdata");
        let xdg_data_home = root.join("xdg_data");
        let xdg_cache_home = root.join("xdg_cache");
        let home_dir = root.join("home");
        fs::create_dir_all(&local_appdata).unwrap();
        fs::create_dir_all(&xdg_data_home).unwrap();
        fs::create_dir_all(&xdg_cache_home).unwrap();
        fs::create_dir_all(&home_dir).unwrap();
        Self {
            local_appdata,
            xdg_data_home,
            xdg_cache_home,
            home_dir,
        }
    }

    fn apply(&self, cmd: &mut Command) {
        #[cfg(windows)]
        {
            cmd.env("LOCALAPPDATA", &self.local_appdata)
                .env("APPDATA", &self.local_appdata);
        }
        #[cfg(target_os = "macos")]
        {
            cmd.env("HOME", &self.home_dir);
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            cmd.env("XDG_DATA_HOME", &self.xdg_data_home)
                .env("XDG_CACHE_HOME", &self.xdg_cache_home)
                .env("HOME", &self.home_dir);
        }
        let _ = (
            &self.local_appdata,
            &self.xdg_data_home,
            &self.xdg_cache_home,
            &self.home_dir,
        );
    }

    fn user_data_base(&self) -> PathBuf {
        #[cfg(windows)]
        {
            self.local_appdata.join("Zulvox").join("UserData")
        }
        #[cfg(target_os = "macos")]
        {
            self.home_dir
                .join("Library")
                .join("Application Support")
                .join("Zulvox")
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            self.xdg_data_home.join("zulvox")
        }
    }

    fn cache_base(&self) -> PathBuf {
        #[cfg(windows)]
        {
            self.local_appdata.join("Zulvox").join("Cache")
        }
        #[cfg(target_os = "macos")]
        {
            self.home_dir.join("Library").join("Caches").join("Zulvox")
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            self.xdg_cache_home.join("zulvox")
        }
    }
}

fn player_exe_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zulvox-player"))
}

fn exe_filename(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    }
}

fn write_test_project(dir: &Path, app_id: &str, display_name: &str, extra_scene_tag: &str) {
    fs::create_dir_all(dir.join("scenes")).unwrap();
    fs::create_dir_all(dir.join("selftest")).unwrap();
    let mut generated = generate_template(ProjectTemplate::TwoDEmpty, display_name);
    generated.manifest.application.id = app_id.to_string();
    generated.manifest.application.display_name = display_name.to_string();
    generated.scene.meta.name = format!("{display_name}-{extra_scene_tag}");
    fs::write(
        dir.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join(&generated.scene_path),
        generated.scene.to_canonical_json().unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("selftest/seed_save.json"),
        serde_json::json!({
            "selfTest": 1,
            "saveData": {
                "selftest_only": { "progress": 99 }
            },
            "steps": [{ "frames": 2 }]
        })
        .to_string(),
    )
    .unwrap();
}

#[test]
fn packaged_player_storage_separation_and_update_survival() {
    let tmp = TempDir::new("zulvox-player-w3-update");
    let env = IsolatedEnv::under(tmp.path());

    let proj_a_v1 = tmp.path().join("proj_a_v1");
    let proj_a_v2 = tmp.path().join("proj_a_v2");
    let proj_b = tmp.path().join("proj_b");

    // Two distinct applications sharing an identical displayName.
    write_test_project(&proj_a_v1, "com.zulvox.test.alpha", "Twin Chronicles", "v1");
    write_test_project(&proj_a_v2, "com.zulvox.test.alpha", "Twin Chronicles", "v2");
    write_test_project(&proj_b, "com.zulvox.test.beta", "Twin Chronicles", "v1");

    let (pak_a1, man_a1) = pack_project_to_bytes(&proj_a_v1).expect("pack alpha v1");
    let (pak_a2, man_a2) = pack_project_to_bytes(&proj_a_v2).expect("pack alpha v2");
    let (pak_b, man_b) = pack_project_to_bytes(&proj_b).expect("pack beta");
    assert_ne!(man_a1.archive_sha256, man_a2.archive_sha256);

    let exe_a1 = tmp.path().join(exe_filename("alpha_v1"));
    let exe_a2 = tmp.path().join(exe_filename("alpha_v2"));
    let exe_b = tmp.path().join(exe_filename("beta"));
    embed_pak_into_executable(&player_exe_path(), &pak_a1, &exe_a1).expect("embed alpha v1");
    embed_pak_into_executable(&player_exe_path(), &pak_a2, &exe_a2).expect("embed alpha v2");
    embed_pak_into_executable(&player_exe_path(), &pak_b, &exe_b).expect("embed beta");

    // Run build A v1 and beta once to populate their read-only pak caches.
    for exe in [&exe_a1, &exe_b] {
        let mut cmd = Command::new(exe);
        env.apply(&mut cmd);
        cmd.args(["--frames", "1"]);
        let out = cmd.output().expect("run packaged player");
        assert!(
            out.status.success(),
            "{} failed: {}",
            exe.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let cache_base = env.cache_base();
    let user_base = env.user_data_base();
    let pak_cache_a1 = pak_cache_dir(Some(&cache_base), &man_a1.archive_sha256).unwrap();
    let pak_cache_a2 = pak_cache_dir(Some(&cache_base), &man_a2.archive_sha256).unwrap();
    let pak_cache_b = pak_cache_dir(Some(&cache_base), &man_b.archive_sha256).unwrap();
    assert!(pak_cache_a1.join("zulvox.project.json").is_file());
    assert!(pak_cache_b.join("zulvox.project.json").is_file());

    let paths_a = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.test.alpha",
        None,
        &pak_cache_a1,
        Some(&pak_cache_a1),
        &user_base,
    )
    .unwrap();
    let paths_b = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.test.beta",
        None,
        &pak_cache_b,
        Some(&pak_cache_b),
        &user_base,
    )
    .unwrap();

    assert_ne!(paths_a.user_data_dir, pak_cache_a1);
    assert_ne!(paths_b.user_data_dir, pak_cache_b);
    assert_ne!(paths_a.user_data_dir, paths_b.user_data_dir);

    // Save slot + graphics settings for both projects into their durable StoragePaths.
    let parsed_a =
        parse_scene_json(&fs::read_to_string(pak_cache_a1.join("scenes/main.scene.json")).unwrap())
            .unwrap();
    let mut world_a = World::from_scene(parsed_a, None, 1);
    world_a.set_storage_paths(paths_a.clone(), true);
    let mut data_a = BTreeMap::new();
    data_a.insert("chapter".to_string(), serde_json::json!("observatory"));
    world_a
        .save_write("slot_1", data_a)
        .expect("write alpha slot");

    let parsed_b =
        parse_scene_json(&fs::read_to_string(pak_cache_b.join("scenes/main.scene.json")).unwrap())
            .unwrap();
    let mut world_b = World::from_scene(parsed_b, None, 1);
    world_b.set_storage_paths(paths_b.clone(), true);
    let mut data_b = BTreeMap::new();
    data_b.insert("chapter".to_string(), serde_json::json!("canopy"));
    world_b
        .save_write("slot_1", data_b)
        .expect("write beta slot");

    let settings_a = SettingsDocument {
        width: 1920,
        height: 1080,
        ..SettingsDocument::default()
    };
    write_durable_with_backup(
        &paths_a.settings_path(),
        serde_json::to_string_pretty(&settings_a)
            .unwrap()
            .as_bytes(),
    )
    .unwrap();
    let settings_b = SettingsDocument {
        width: 1600,
        height: 900,
        ..SettingsDocument::default()
    };
    write_durable_with_backup(
        &paths_b.settings_path(),
        serde_json::to_string_pretty(&settings_b)
            .unwrap()
            .as_bytes(),
    )
    .unwrap();

    // Pak extraction cache must remain purely read-only content (no saves/ or settings.json).
    assert!(!pak_cache_a1.join("saves").exists());
    assert!(!pak_cache_a1.join("settings.json").exists());
    assert!(!pak_cache_b.join("saves").exists());
    assert!(!pak_cache_b.join("settings.json").exists());

    // Simulate clearing the entire rebuildable pak cache and updating alpha v1 -> alpha v2.
    fs::remove_dir_all(&cache_base).expect("clear rebuildable pak cache");
    assert!(!pak_cache_a1.exists());

    let mut cmd_v2 = Command::new(&exe_a2);
    env.apply(&mut cmd_v2);
    cmd_v2.args(["--frames", "2"]);
    let out_v2 = cmd_v2.output().expect("run build B v2");
    assert!(
        out_v2.status.success(),
        "alpha v2 failed: {}",
        String::from_utf8_lossy(&out_v2.stderr)
    );
    assert!(pak_cache_a2.join("zulvox.project.json").is_file());
    assert!(!pak_cache_a2.join("saves").exists());
    assert!(!pak_cache_a2.join("settings.json").exists());

    // Durable saves & settings for both alpha and beta survive pak cache deletion + update.
    let (loaded_slot_a, valid_a) = world_a
        .save_read("slot_1")
        .expect("read alpha slot")
        .expect("alpha slot exists");
    assert!(valid_a);
    assert_eq!(
        loaded_slot_a.data.get("chapter"),
        Some(&serde_json::json!("observatory"))
    );
    let (loaded_slot_b, valid_b) = world_b
        .save_read("slot_1")
        .expect("read beta slot")
        .expect("beta slot exists");
    assert!(valid_b);
    assert_eq!(
        loaded_slot_b.data.get("chapter"),
        Some(&serde_json::json!("canopy"))
    );

    let (raw_sa, _) = read_with_backup_fallback(&paths_a.settings_path()).unwrap();
    let decoded_sa: SettingsDocument = serde_json::from_slice(&raw_sa).unwrap();
    assert_eq!(decoded_sa.width, 1920);
    let (raw_sb, _) = read_with_backup_fallback(&paths_b.settings_path()).unwrap();
    let decoded_sb: SettingsDocument = serde_json::from_slice(&raw_sb).unwrap();
    assert_eq!(decoded_sb.width, 1600);

    // `--self-test` must keep disk_enabled = false (saveData must not be written to durable storage).
    let mut cmd_st = Command::new(&exe_a2);
    env.apply(&mut cmd_st);
    cmd_st.args(["--self-test", "seed_save"]);
    let out_st = cmd_st.output().expect("run self-test seed_save");
    assert!(out_st.status.success());
    assert!(!paths_a.save_slot_path("selftest_only").unwrap().exists());
}

#[test]
fn packaged_player_legacy_migration_preserves_originals_and_refuses_conflicts() {
    let tmp = TempDir::new("zulvox-player-legacy-mig");
    let env = IsolatedEnv::under(tmp.path());
    let proj = tmp.path().join("legacy_proj");
    write_test_project(&proj, "com.zulvox.test.legacy", "Legacy Title", "v1");

    // Seed legacy settings.json at project root and legacy save inside .zulvox/saves/.
    fs::create_dir_all(proj.join(".zulvox").join("saves")).unwrap();
    let legacy_settings = serde_json::to_string_pretty(&SettingsDocument {
        width: 1600,
        height: 900,
        ..SettingsDocument::default()
    })
    .unwrap();
    let legacy_save = r#"{"schemaVersion":1,"slot":"slot_1","scene":"main","tick":12,"seed":1,"timestampUnixS":1,"goalsReached":[],"data":{"gold":77},"checksum":""}"#;
    fs::write(proj.join("settings.json"), &legacy_settings).unwrap();
    fs::write(
        proj.join(".zulvox").join("saves").join("slot_1.save.json"),
        legacy_save,
    )
    .unwrap();

    let mut cmd = Command::new(player_exe_path());
    env.apply(&mut cmd);
    cmd.arg("--project").arg(&proj).args(["--frames", "1"]);
    let out = cmd
        .output()
        .expect("run zulvox-player for legacy migration");
    assert!(
        out.status.success(),
        "migration run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let paths = StoragePaths::resolve_with_user_data_base(
        "com.zulvox.test.legacy",
        None,
        &proj,
        None,
        &env.user_data_base(),
    )
    .unwrap();
    assert!(paths.settings_path().is_file());
    assert!(paths.save_slot_path("slot_1").unwrap().is_file());
    let (migrated_bytes, _) = read_with_backup_fallback(&paths.settings_path()).unwrap();
    let migrated_doc: SettingsDocument = serde_json::from_slice(&migrated_bytes).unwrap();
    assert_eq!(migrated_doc.width, 1600);
    assert_eq!(migrated_doc.height, 900);
    // Originals remain untouched.
    assert_eq!(
        fs::read_to_string(proj.join("settings.json")).unwrap(),
        legacy_settings
    );
    assert_eq!(
        fs::read_to_string(proj.join(".zulvox").join("saves").join("slot_1.save.json")).unwrap(),
        legacy_save
    );

    // User customizes durable settings.json; even if marker is removed, conflict is refused.
    let customized = serde_json::to_string_pretty(&SettingsDocument {
        width: 2560,
        height: 1440,
        ..SettingsDocument::default()
    })
    .unwrap();
    write_durable_with_backup(&paths.settings_path(), customized.as_bytes()).unwrap();
    let _ = fs::remove_file(paths.user_data_dir.join(".migrated.legacy-root"));

    let mut cmd2 = Command::new(player_exe_path());
    env.apply(&mut cmd2);
    cmd2.arg("--project").arg(&proj).args(["--frames", "1"]);
    let out2 = cmd2.output().expect("run zulvox-player with conflict");
    assert!(out2.status.success());
    let (after_bytes, _) = read_with_backup_fallback(&paths.settings_path()).unwrap();
    let after_doc: SettingsDocument = serde_json::from_slice(&after_bytes).unwrap();
    assert_eq!(after_doc.width, 2560);
    assert_eq!(after_doc.height, 1440);
}

fn run_packaged_title_to_solve_e2e(game_rel_dir: &str, play_btn_id: &str) {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let game_dir = workspace_root.join(game_rel_dir);
    let manifest =
        parse_manifest_json(&fs::read_to_string(game_dir.join("zulvox.project.json")).unwrap())
            .unwrap();

    let tmp = TempDir::new(&format!("zulvox-player-e2e-{}", manifest.application.id));
    let env = IsolatedEnv::under(tmp.path());

    let (pak_bytes, _) = pack_project_to_bytes(&game_dir).expect("pack game project");
    let exe_path = tmp
        .path()
        .join(exe_filename(&manifest.application.executable_name));
    embed_pak_into_executable(&player_exe_path(), &pak_bytes, &exe_path)
        .expect("embed game pak into player");

    // 1. Verify embedded pak integrity.
    let mut vcmd = Command::new(&exe_path);
    env.apply(&mut vcmd);
    vcmd.arg("--verify-pak");
    let vout = vcmd.output().expect("run --verify-pak");
    assert!(
        vout.status.success(),
        "--verify-pak failed: {}",
        String::from_utf8_lossy(&vout.stderr)
    );
    let vjson: Value = serde_json::from_slice(&vout.stdout).expect("parse PakVerifyReport");
    assert_eq!(vjson.get("ok").and_then(|v| v.as_bool()), Some(true));

    // 2. Build a title -> Play -> solve self-test scenario starting on scriptless title.scene.json.
    let mut solve_json: Value =
        serde_json::from_str(&fs::read_to_string(game_dir.join("selftest/solve.json")).unwrap())
            .unwrap();
    let orig_steps = solve_json["steps"].as_array().unwrap().clone();
    let mut new_steps = vec![serde_json::json!({
        "uiClick": play_btn_id,
        "frames": 2
    })];
    new_steps.extend(orig_steps);
    solve_json["scene"] = serde_json::json!("scenes/title.scene.json");
    solve_json["maxFrames"] =
        serde_json::json!(solve_json["maxFrames"].as_u64().unwrap_or(600) + 10);
    solve_json["steps"] = Value::Array(new_steps);

    let scenario_path = tmp.path().join("title_to_solve.json");
    fs::write(
        &scenario_path,
        serde_json::to_string_pretty(&solve_json).unwrap(),
    )
    .unwrap();

    // 3. Execute the packaged player binary on the title -> Play -> solve scenario.
    let mut cmd = Command::new(&exe_path);
    env.apply(&mut cmd);
    cmd.arg("--self-test").arg(&scenario_path);
    let out = cmd.output().expect("run packaged player --self-test");
    assert!(
        out.status.success(),
        "packaged {} title->play->solve failed:\nstdout: {}\nstderr: {}",
        game_rel_dir,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value = serde_json::from_slice(&out.stdout).expect("parse SelfTestReport JSON");
    assert_eq!(report.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(report.get("scriptErrors").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(
        report.get("unexecutedSteps").and_then(|v| v.as_u64()),
        Some(0)
    );
    assert!(
        !report["goalsReached"].as_array().unwrap().is_empty(),
        "expected goal reached for {game_rel_dir}"
    );

    // 4. Verify --self-test kept storage strictly in-memory (no durable files written).
    let user_dir = StoragePaths::resolve_with_user_data_base(
        &manifest.application.id,
        None,
        tmp.path(),
        None,
        &env.user_data_base(),
    )
    .unwrap()
    .user_data_dir;
    assert!(!user_dir.exists());
}

#[test]
fn packaged_player_aether_observatory_title_play_to_solve() {
    run_packaged_title_to_solve_e2e("games/aether-observatory-3d", "btn_play");
}

#[test]
fn packaged_player_verdant_spire_title_play2_to_solve() {
    run_packaged_title_to_solve_e2e("games/verdant-spire-2d", "btn_play2");
}
