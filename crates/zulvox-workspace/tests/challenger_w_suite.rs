use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::thread;

use serde_json::json;
use sha2::{Digest, Sha256};
use zulvox_contract::{
    AssetDecl, AssetKind, Component, EntityDoc, FontDocument, MaterialDocument, MeshComponent,
    PrefabDocument, ProjectUiConfig, SCHEMA_VERSION, SaveSlotDocument, SettingsDocument,
    UiDocument, UiNode, UiNodeKind, UiStyle,
};
use zulvox_workspace::persistence::{
    read_save_in, read_settings_in, write_save_in, write_settings_in,
};
use zulvox_workspace::{
    HeadState, JournalEntry, RevisionRecord, Workspace, WorkspaceError, WriteOptions,
};

struct TempProject {
    dir: PathBuf,
    ws: Workspace,
}

impl TempProject {
    fn create(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_challenger_w_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let ws =
            Workspace::create(&dir, "3d-starter", Some("ChallengerW")).expect("create project");
        Self { dir, ws }
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[test]
fn w1_two_independent_handles_barrier_race_at_same_head() {
    let proj = TempProject::create("barrier_race");
    let ws0 = Workspace::open(&proj.dir).expect("open initial");
    let head0 = ws0.head_revision().unwrap().to_string();

    // Two handles race with expected_revision = Some(head0): exactly 1 must win, 1 must get Conflict.
    let barrier = Arc::new(Barrier::new(2));
    let dir_a = proj.dir.clone();
    let dir_b = proj.dir.clone();
    let h_a = head0.clone();
    let h_b = head0.clone();
    let b_a = Arc::clone(&barrier);
    let b_b = Arc::clone(&barrier);

    let t1 = thread::spawn(move || {
        let mut ws = Workspace::open(&dir_a).unwrap();
        b_a.wait();
        ws.write_script_with_expected(
            "racer-a",
            "scripts/race_a.ts",
            "export const r = 'A';\n",
            Some("race A"),
            Some(&h_a),
        )
    });
    let t2 = thread::spawn(move || {
        let mut ws = Workspace::open(&dir_b).unwrap();
        b_b.wait();
        ws.write_script_with_expected(
            "racer-b",
            "scripts/race_b.ts",
            "export const r = 'B';\n",
            Some("race B"),
            Some(&h_b),
        )
    });

    let r1 = t1.join().unwrap();
    let r2 = t2.join().unwrap();
    assert!(
        (r1.is_ok() && matches!(r2, Err(WorkspaceError::Conflict { .. })))
            || (r2.is_ok() && matches!(r1, Err(WorkspaceError::Conflict { .. }))),
        "expected exactly one winner and one Conflict: r1={r1:?}, r2={r2:?}"
    );
    if r1.is_ok() {
        assert!(proj.dir.join("scripts/race_a.ts").is_file());
        assert!(!proj.dir.join("scripts/race_b.ts").exists());
    } else {
        assert!(proj.dir.join("scripts/race_b.ts").is_file());
        assert!(!proj.dir.join("scripts/race_a.ts").exists());
    }

    // Two handles racing concurrently on write_strings (no expected_revision).
    let barrier2 = Arc::new(Barrier::new(2));
    let dir_s1 = proj.dir.clone();
    let dir_s2 = proj.dir.clone();
    let b_s1 = Arc::clone(&barrier2);
    let b_s2 = Arc::clone(&barrier2);
    let s1 = thread::spawn(move || {
        let mut ws = Workspace::open(&dir_s1).unwrap();
        b_s1.wait();
        ws.set_string("en", "k1", "v1", "s1", "set k1")
    });
    let s2 = thread::spawn(move || {
        let mut ws = Workspace::open(&dir_s2).unwrap();
        b_s2.wait();
        ws.set_string("en", "k2", "v2", "s2", "set k2")
    });
    let sr1 = s1.join().unwrap();
    let sr2 = s2.join().unwrap();
    assert!(sr1.is_ok() && sr2.is_ok(), "sr1={sr1:?}, sr2={sr2:?}");

    let ws_check = Workspace::open(&proj.dir).unwrap();
    let cat = ws_check.read_strings("en").unwrap();
    // Check if both keys survived! (Note: write_strings reads/writes before acquiring lock!)
    assert!(
        cat.entries.contains_key("k1") && cat.entries.contains_key("k2"),
        "concurrent set_string lost a key! entries={:?}",
        cat.entries
    );
}

#[test]
fn w1_crash_pending_incomplete_and_complete_before_head_and_journal() {
    let mut proj = TempProject::create("crash_pending");
    let r1 = proj
        .ws
        .write_script("u", "scripts/state.ts", "export const S = 1;\n", None)
        .unwrap()
        .revision_id;
    let r2 = proj
        .ws
        .write_script("u", "scripts/state.ts", "export const S = 2;\n", None)
        .unwrap()
        .revision_id;

    let rec2 = proj.ws.read_revision(&r2).unwrap();
    let s1_blob = sha256_hex(b"export const S = 1;\n");
    let s2_blob = sha256_hex(b"export const S = 2;\n");

    let head1 = HeadState {
        revision_id: Some(r1.clone()),
        active_scene: proj.ws.active_scene_path().to_string(),
        next_seq: 3,
    };
    let head2 = HeadState {
        revision_id: Some(r2.clone()),
        active_scene: proj.ws.active_scene_path().to_string(),
        next_seq: 4,
    };
    let je2 = JournalEntry {
        seq: 3,
        revision_id: r2.clone(),
        actor: "u".to_string(),
        action: "script.write".to_string(),
        summary: rec2.summary.clone(),
        changed_files: vec!["scripts/state.ts".to_string()],
        reverted_revision: None,
        timestamp_unix_s: rec2.timestamp_unix_s,
    };

    // Case A: Complete staged commit BEFORE live file, head.json, AND journal.jsonl update.
    // Remove r2 from journal.jsonl, reset head.json to head1, reset file to S=1, write commit.pending.
    let journal_path = proj.dir.join(".zulvox/journal.jsonl");
    let orig_journal = fs::read_to_string(&journal_path).unwrap();
    let trimmed_journal: String = orig_journal
        .lines()
        .filter(|l| !l.contains(&r2))
        .map(|l| format!("{l}\n"))
        .collect();
    fs::write(&journal_path, trimmed_journal).unwrap();
    fs::write(proj.dir.join("scripts/state.ts"), b"export const S = 1;\n").unwrap();
    fs::write(
        proj.dir.join(".zulvox/head.json"),
        serde_json::to_vec_pretty(&head1).unwrap(),
    )
    .unwrap();
    let pending_complete = json!({
        "revision": rec2,
        "previousHead": head1,
        "head": head2,
        "journalEntry": je2,
        "writes": [{ "path": "scripts/state.ts", "blobId": s2_blob }],
        "deletes": [],
        "rollbackFiles": { "scripts/state.ts": s1_blob }
    });
    fs::write(
        proj.dir.join(".zulvox/commit.pending"),
        serde_json::to_vec_pretty(&pending_complete).unwrap(),
    )
    .unwrap();

    let reopened = Workspace::open(&proj.dir).expect("reopen recovers complete pending commit");
    assert_eq!(reopened.head_revision(), Some(r2.as_str()));
    assert_eq!(
        fs::read_to_string(proj.dir.join("scripts/state.ts")).unwrap(),
        "export const S = 2;\n"
    );
    assert!(!proj.dir.join(".zulvox/commit.pending").exists());
    let acts = reopened.activity(50, None).unwrap();
    assert_eq!(
        acts.iter().filter(|e| e.revision_id == r2).count(),
        1,
        "journal must contain r2 exactly once"
    );

    // Case B: Incomplete staged commit (new file partially written, blob missing, head prematurely mutated).
    let fake_rev = "rev_incomplete_new";
    let missing_blob = "a".repeat(64);
    let partial_rec = RevisionRecord {
        revision_id: fake_rev.to_string(),
        parent_revision: Some(r2.clone()),
        actor: "u".to_string(),
        action: "script.write".to_string(),
        summary: "Incomplete".to_string(),
        timestamp_unix_s: 999,
        changed_files: vec!["scripts/new_uncommitted.ts".to_string()],
        inverse_patches: BTreeMap::new(),
        previous_text_files: BTreeMap::new(),
        manifest_files: BTreeMap::new(),
        file_ops: Vec::new(),
        reverted_revision: None,
    };
    fs::create_dir_all(proj.dir.join(".zulvox/revisions").join(fake_rev)).unwrap();
    fs::write(proj.dir.join("scripts/new_uncommitted.ts"), b"TRUNCATED").unwrap();
    fs::write(
        proj.dir.join(".zulvox/head.json"),
        serde_json::to_vec_pretty(&HeadState {
            revision_id: Some(fake_rev.to_string()),
            active_scene: reopened.active_scene_path().to_string(),
            next_seq: 5,
        })
        .unwrap(),
    )
    .unwrap();
    let pending_incomplete = json!({
        "revision": partial_rec,
        "previousHead": head2,
        "head": {
            "revisionId": fake_rev,
            "activeScene": reopened.active_scene_path(),
            "nextSeq": 5
        },
        "journalEntry": {
            "seq": 4,
            "revisionId": fake_rev,
            "actor": "u",
            "action": "script.write",
            "summary": "Incomplete",
            "changedFiles": ["scripts/new_uncommitted.ts"],
            "timestampUnixS": 999
        },
        "writes": [{ "path": "scripts/new_uncommitted.ts", "blobId": missing_blob }],
        "deletes": [],
        "rollbackFiles": { "scripts/new_uncommitted.ts": null }
    });
    fs::write(
        proj.dir.join(".zulvox/commit.pending"),
        serde_json::to_vec_pretty(&pending_incomplete).unwrap(),
    )
    .unwrap();

    let rolled = Workspace::open(&proj.dir).expect("reopen rolls back incomplete pending commit");
    assert_eq!(rolled.head_revision(), Some(r2.as_str()));
    assert!(!proj.dir.join("scripts/new_uncommitted.ts").exists());
    assert!(!proj.dir.join(".zulvox/commit.pending").exists());
    assert!(
        !proj.dir.join(".zulvox/revisions").join(fake_rev).exists(),
        "incomplete revision dir should be cleaned up"
    );
}

#[test]
fn w1_positional_patch_conflict_when_entity_inserted_ahead_of_target_index() {
    let mut proj = TempProject::create("insert_ahead");
    proj.ws
        .entity_add("u", None, EntityDoc::new("e_first", "First"), None)
        .unwrap();
    proj.ws
        .entity_add("u", None, EntityDoc::new("e_target", "Target"), None)
        .unwrap();

    let scene = proj.ws.read_scene(None).unwrap();
    let target_idx = scene
        .entities
        .iter()
        .position(|e| e.id == "e_target")
        .unwrap();

    // Concurrent handle inserts an entity AHEAD of target_idx (at /entities/0).
    let mut other = Workspace::open(&proj.dir).unwrap();
    other
        .apply_scene_patch(
            "other",
            None,
            &json!([
                { "op": "add", "path": "/entities/0", "value": EntityDoc::new("e_inserted", "Inserted Ahead") }
            ]),
            "insert ahead",
            false,
        )
        .unwrap();

    // Stale positional patch targeting old index `target_idx` (now pointing to `e_first`) must fail with Conflict!
    let ops = json!([
        { "op": "replace", "path": format!("/entities/{target_idx}/name"), "value": "Corrupted" }
    ]);
    let err = proj
        .ws
        .apply_scene_patch_with_options(
            "stale",
            None,
            &ops,
            "stale rename",
            false,
            &WriteOptions {
                expected_revision: None,
                expected_entity_id: Some("e_target".to_string()),
            },
        )
        .expect_err("insertion ahead of target index must trigger Conflict");
    assert!(
        matches!(err, WorkspaceError::Conflict { .. }),
        "got {err:?}"
    );
    assert_eq!(
        proj.ws
            .read_scene(None)
            .unwrap()
            .entity("e_first")
            .unwrap()
            .name,
        "First"
    );
}

#[test]
fn w1_materialize_revision_root_isolates_when_scripts_and_assets_edited_later() {
    let mut proj = TempProject::create("mat_isolation");
    proj.ws
        .write_script("u", "scripts/ai.ts", "export const VER = 1;\n", None)
        .unwrap();
    let rev_a = proj
        .ws
        .write_binary_asset("assets/data.bin", b"PAYLOAD_V1", "u", "v1 asset")
        .unwrap();

    // Later revision edits both script and asset, and deletes nothing or adds another file.
    proj.ws
        .write_script("u", "scripts/ai.ts", "export const VER = 2;\n", None)
        .unwrap();
    let rev_b = proj
        .ws
        .write_binary_asset("assets/data.bin", b"PAYLOAD_V2", "u", "v2 asset")
        .unwrap();

    let root_a = proj.ws.materialize_revision_root(Some(&rev_a)).unwrap();
    let root_b = proj.ws.materialize_revision_root(Some(&rev_b)).unwrap();
    assert_ne!(root_a, root_b);
    assert_eq!(
        fs::read_to_string(root_a.join("scripts/ai.ts")).unwrap(),
        "export const VER = 1;\n"
    );
    assert_eq!(
        fs::read(root_a.join("assets/data.bin")).unwrap(),
        b"PAYLOAD_V1"
    );
    assert_eq!(
        fs::read_to_string(root_b.join("scripts/ai.ts")).unwrap(),
        "export const VER = 2;\n"
    );
    assert_eq!(
        fs::read(root_b.join("assets/data.bin")).unwrap(),
        b"PAYLOAD_V2"
    );

    // Corrupt materialized cache without .ready -> materialize_revision_root rebuilds cleanly.
    fs::remove_file(root_a.join(".ready")).unwrap();
    fs::write(root_a.join("scripts/ai.ts"), "TAMPERED").unwrap();
    let rebuilt_a = proj.ws.materialize_revision_root(Some(&rev_a)).unwrap();
    assert_eq!(
        fs::read_to_string(rebuilt_a.join("scripts/ai.ts")).unwrap(),
        "export const VER = 1;\n"
    );
}

#[test]
fn w2_rename_glb_png_font_abort_on_broken_dep_stale_reject_and_undo_redo_reopen() {
    let mut proj = TempProject::create("w2_glb_png_font");
    let glb_old = "assets/meshes/crate_old.glb";
    let glb_new = "assets/meshes/crate_new.glb";
    let png_old = "assets/tex/atlas_old.png";
    let png_new = "assets/tex/atlas_new.png";
    let font_old = "assets/fonts/ui_old.font.json";
    let font_new = "assets/fonts/ui_new.font.json";

    proj.ws
        .write_binary_asset(glb_old, b"glTF_BINARY_V1", "u", "seed glb")
        .unwrap();
    proj.ws
        .write_binary_asset(png_old, b"\x89PNG\r\n\x1a\nATLAS", "u", "seed png")
        .unwrap();
    proj.ws
        .write_json_asset(
            font_old,
            &serde_json::to_string_pretty(&FontDocument {
                schema_version: SCHEMA_VERSION,
                texture: png_old.to_string(),
                line_height: 16.0,
                base_size: Some(16.0),
                anti_alias: false,
                grid: None,
                glyphs: BTreeMap::new(),
            })
            .unwrap(),
            "u",
            "seed font",
        )
        .unwrap();
    proj.ws
        .write_json_asset(
            "assets/mats/crate.mat.json",
            &serde_json::to_string_pretty(&MaterialDocument {
                albedo_map: Some(png_old.to_string()),
                ..MaterialDocument::default()
            })
            .unwrap(),
            "u",
            "seed mat",
        )
        .unwrap();

    // Reference GLB, PNG, and Font in scene + prefab + manifest
    let mut mf = proj.ws.manifest().clone();
    mf.ui = Some(ProjectUiConfig {
        default_font_asset: Some(font_old.to_string()),
        ..ProjectUiConfig::default()
    });
    proj.ws.update_manifest("u", mf, None).unwrap();

    proj.ws
        .apply_scene_patch(
            "u",
            None,
            &json!([
                { "op": "add", "path": "/assets/crate_glb", "value": { "kind": "mesh", "path": glb_old } },
                { "op": "add", "path": "/assets/atlas_tex", "value": { "kind": "texture", "path": png_old } }
            ]),
            "add assets",
            false,
        )
        .unwrap();
    let mut ent = EntityDoc::new("box1", "Box1");
    ent.components.insert(Component::Mesh(MeshComponent {
        asset: "crate_glb".to_string(),
        albedo_map: Some("atlas_tex".to_string()),
        ..MeshComponent::default()
    }));
    proj.ws.entity_add("u", None, ent, None).unwrap();
    proj.ws
        .write_ui(
            None,
            UiDocument {
                schema_version: SCHEMA_VERSION,
                id: "hud".to_string(),
                name: "HUD".to_string(),
                root: UiNode {
                    id: "lbl".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("Hi".to_string()),
                    style: UiStyle {
                        font_asset: Some(font_old.to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
            },
            "u",
            "add ui",
        )
        .unwrap();
    proj.ws
        .write_prefab(
            "prefabs/box.prefab.json",
            &PrefabDocument {
                schema_version: SCHEMA_VERSION,
                id: "box".to_string(),
                name: "Box".to_string(),
                description: None,
                assets: BTreeMap::from([(
                    "m".to_string(),
                    AssetDecl {
                        kind: AssetKind::Mesh,
                        path: glb_old.to_string(),
                    },
                )]),
                entities: vec![EntityDoc::new("p_box", "PBox")],
            },
            "u",
            "add prefab",
        )
        .unwrap();

    // 1) Broken dependent scene / material / font -> zero files moved!
    // Broken secondary scene
    fs::write(proj.dir.join("scenes/broken.scene.json"), b"{ not json").unwrap();
    assert!(proj.ws.rename_asset("u", glb_old, glb_new).is_err());
    assert!(proj.dir.join(glb_old).is_file() && !proj.dir.join(glb_new).exists());
    fs::remove_file(proj.dir.join("scenes/broken.scene.json")).unwrap();

    // Broken font JSON when renaming PNG
    let orig_font_raw = fs::read_to_string(proj.dir.join(font_old)).unwrap();
    fs::write(proj.dir.join(font_old), b"{ \"schemaVersion\": 1 }").unwrap();
    assert!(proj.ws.rename_asset("u", png_old, png_new).is_err());
    assert!(proj.dir.join(png_old).is_file() && !proj.dir.join(png_new).exists());
    fs::write(proj.dir.join(font_old), orig_font_raw).unwrap();

    // Broken material JSON when renaming font
    let orig_mat_raw = fs::read_to_string(proj.dir.join("assets/mats/crate.mat.json")).unwrap();
    fs::write(proj.dir.join("assets/mats/crate.mat.json"), b"INVALID").unwrap();
    assert!(proj.ws.rename_asset("u", font_old, font_new).is_err());
    assert!(proj.dir.join(font_old).is_file() && !proj.dir.join(font_new).exists());
    fs::write(proj.dir.join("assets/mats/crate.mat.json"), orig_mat_raw).unwrap();

    // 2) Rename GLB, PNG, and Font, then undo + reopen + redo + reopen round-trip!
    let r_glb = proj.ws.rename_asset("u", glb_old, glb_new).unwrap();
    assert!(!proj.dir.join(glb_old).exists() && proj.dir.join(glb_new).is_file());
    assert_eq!(
        proj.ws
            .read_prefab("prefabs/box.prefab.json")
            .unwrap()
            .assets["m"]
            .path,
        glb_new
    );
    let r_png = proj.ws.rename_asset("u", png_old, png_new).unwrap();
    let r_font = proj.ws.rename_asset("u", font_old, font_new).unwrap();

    // Undo font, png, glb in reverse order
    let u_font = proj.ws.revert("u", &r_font.revision_id).unwrap();
    let u_png = proj.ws.revert("u", &r_png.revision_id).unwrap();
    let u_glb = proj.ws.revert("u", &r_glb.revision_id).unwrap();

    // Reopen and verify all restored
    let mut reopened = Workspace::open(&proj.dir).unwrap();
    assert!(proj.dir.join(glb_old).is_file() && !proj.dir.join(glb_new).exists());
    assert!(proj.dir.join(png_old).is_file() && !proj.dir.join(png_new).exists());
    assert!(proj.dir.join(font_old).is_file() && !proj.dir.join(font_new).exists());
    assert_eq!(
        reopened
            .manifest()
            .ui
            .as_ref()
            .unwrap()
            .default_font_asset
            .as_deref(),
        Some(font_old)
    );

    // Redo glb, png, font in order
    let redo_glb = reopened.revert("u", &u_glb).unwrap();
    let redo_png = reopened.revert("u", &u_png).unwrap();
    let redo_font = reopened.revert("u", &u_font).unwrap();

    // Reopen again and verify all renamed
    let mut reopened2 = Workspace::open(&proj.dir).unwrap();
    assert!(proj.dir.join(glb_new).is_file() && !proj.dir.join(glb_old).exists());
    assert!(proj.dir.join(png_new).is_file() && !proj.dir.join(png_old).exists());
    assert!(proj.dir.join(font_new).is_file() && !proj.dir.join(font_old).exists());
    assert_eq!(
        reopened2
            .manifest()
            .ui
            .as_ref()
            .unwrap()
            .default_font_asset
            .as_deref(),
        Some(font_new)
    );

    // Stale inverse rejection: modify dependent material externally after rename, then try to revert redo_png
    fs::write(proj.dir.join("assets/mats/crate.mat.json"), b"{}\n").unwrap();
    let err_stale_dep = reopened2
        .revert("u", &redo_png)
        .expect_err("externally modified dependent mat must reject stale revert");
    assert!(
        matches!(err_stale_dep, WorkspaceError::Conflict { .. }),
        "got {err_stale_dep:?}"
    );
    // Neither png_new nor font_new should have been touched!
    assert!(proj.dir.join(png_new).is_file());
    assert!(proj.dir.join(font_new).is_file());
    let _ = (redo_glb, redo_font);
}

#[test]
fn w3_persistence_corrupt_primary_and_backup_explicit_error_and_isolation() {
    let base = std::env::temp_dir().join(format!(
        "zulvox_challenger_w3_{}",
        uuid::Uuid::new_v4().simple()
    ));
    let proj_a = base.join("proj_a");
    let proj_b = base.join("proj_b");
    let user_base = base.join("userdata");

    let mut ws_a = Workspace::create(&proj_a, "3d-starter", Some("Twin Title")).unwrap();
    let mut ws_b = Workspace::create(&proj_b, "3d-starter", Some("Twin Title")).unwrap();

    let mut mf_default = ws_a.manifest().clone();
    mf_default.application.id = "dev.zulvox.game".to_string();
    ws_a.update_manifest("u", mf_default, None).unwrap();
    // Default ID warns
    let def_check = ws_a.validate_application_id().unwrap();
    assert!(def_check.is_default_id);
    assert!(
        def_check
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("dev.zulvox.game"))
    );

    let mut mf_a = ws_a.manifest().clone();
    mf_a.application.id = "com.twin.alpha".to_string();
    mf_a.application.display_name = "Twin Title".to_string();
    ws_a.update_manifest("u", mf_a, None).unwrap();

    let mut mf_b = ws_b.manifest().clone();
    mf_b.application.id = "com.twin.beta".to_string();
    mf_b.application.display_name = "Twin Title".to_string();
    ws_b.update_manifest("u", mf_b, None).unwrap();

    let paths_a = ws_a
        .user_storage_paths_with_base(None, None, None, &user_base)
        .unwrap();
    let paths_b = ws_b
        .user_storage_paths_with_base(None, None, None, &user_base)
        .unwrap();
    assert_ne!(paths_a.user_data_dir, paths_b.user_data_dir);

    let save_a1 = SaveSlotDocument {
        schema_version: SCHEMA_VERSION,
        slot: "main".to_string(),
        scene: "scenes/main.scene.json".to_string(),
        tick: 10,
        seed: 1,
        timestamp_unix_s: 100,
        goals_reached: vec![],
        player_position: None,
        data: BTreeMap::new(),
        state_digest: None,
        checksum: String::new(),
    };
    let (save_a_path, _) = write_save_in(&paths_a, &save_a1).unwrap();
    let mut save_a2 = save_a1.clone();
    save_a2.tick = 20;
    write_save_in(&paths_a, &save_a2).unwrap();

    // Corrupt primary with schema-invalid JSON `{}` -> recovers tick=10 from .bak
    fs::write(&save_a_path, b"{}").unwrap();
    let (rec_a, valid) = read_save_in(&paths_a, "main").unwrap();
    assert!(valid);
    assert_eq!(rec_a.tick, 10);

    // Corrupt BOTH primary and .bak -> explicit error!
    let bak_a_path = zulvox_contract::storage::StoragePaths::backup_path(&save_a_path);
    fs::write(&save_a_path, b"{corrupt").unwrap();
    fs::write(&bak_a_path, b"{also_corrupt").unwrap();
    assert!(read_save_in(&paths_a, "main").is_err());

    // Settings corrupt both primary and .bak -> explicit error (no silent default!)
    let (set_b_path, _) = write_settings_in(&paths_b, &SettingsDocument::default()).unwrap();
    write_settings_in(
        &paths_b,
        &SettingsDocument {
            audio_master: 0.5,
            ..SettingsDocument::default()
        },
    )
    .unwrap();
    let bak_b_path = zulvox_contract::storage::StoragePaths::backup_path(&set_b_path);
    fs::write(&set_b_path, b"{}").unwrap();
    let rec_b_set = read_settings_in(&paths_b).unwrap();
    assert_eq!(rec_b_set.audio_master, 1.0); // recovered v1 from .bak

    fs::write(&set_b_path, b"{}").unwrap();
    fs::write(&bak_b_path, b"{bad").unwrap();
    assert!(
        read_settings_in(&paths_b).is_err(),
        "corrupt primary and .bak settings must return explicit error"
    );

    let _ = fs::remove_dir_all(&base);
}
