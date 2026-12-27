use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde_json::json;
use sha2::{Digest, Sha256};
use zulvox_contract::{
    AssetDecl, AssetGenKind, AssetGenRequest, AssetKind, Component, EntityDoc, FontDocument,
    ItemDatabaseDocument, ItemDef, MaterialDocument, MeshComponent, PrefabDocument,
    ProjectUiConfig, SCHEMA_VERSION, SpriteSheetDocument, UiDocument, UiNode, UiNodeKind, UiStyle,
    parse_font_json, parse_items_json, parse_material_json, parse_spritesheet_json,
};
use zulvox_workspace::{
    FileOpRecord, HeadState, ImportAssetOptions, JournalEntry, RevisionRecord, Workspace,
    WorkspaceError, WorkspaceServiceClient, WriteOptions, start_workspace_service,
};

struct TempProject {
    dir: PathBuf,
    ws: Workspace,
}

impl TempProject {
    fn create(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_w1_w2_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let ws = Workspace::create(&dir, "3d-starter", Some("W1W2Test")).expect("create project");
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
fn w1_optimistic_conflict_and_cross_handle_writer_lock_serialize_journal() {
    let proj = TempProject::create("conflict_and_lock");
    let mut ws_a = Workspace::open(&proj.dir).expect("open A");
    let mut ws_b = Workspace::open(&proj.dir).expect("open B");

    let head_0 = ws_a.head_revision().unwrap().to_string();
    assert_eq!(ws_b.head_revision(), Some(head_0.as_str()));

    let out_a = ws_a
        .write_script_with_expected(
            "agent-a",
            "scripts/a.ts",
            "export const a = 1;\n",
            Some("commit A"),
            Some(&head_0),
        )
        .expect("A commits at head_0");

    // B still holds stale head_0 -> must fail with Conflict without mutating disk or journal.
    let err = ws_b
        .write_script_with_expected(
            "agent-b",
            "scripts/b.ts",
            "export const b = 2;\n",
            Some("stale B"),
            Some(&head_0),
        )
        .expect_err("stale expected_revision must conflict");
    assert!(
        matches!(
            err,
            WorkspaceError::Conflict {
                expected: Some(ref exp),
                actual: Some(ref act),
                ..
            } if exp == &head_0 && act == &out_a.revision_id
        ),
        "unexpected error: {err:?}"
    );
    assert!(!proj.dir.join("scripts/b.ts").exists());

    // Holding writer.lock blocks another handle until released.
    let guard = ws_a.acquire_writer_lock().expect("acquire writer lock");
    let dir_for_thread = Arc::new(proj.dir.clone());
    let dir_clone = Arc::clone(&dir_for_thread);
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = thread::spawn(move || {
        let mut ws_t = Workspace::open(&*dir_clone).expect("open thread ws");
        let res = ws_t
            .write_script("thread-1", "scripts/t1.ts", "export const t = 1;\n", None)
            .expect("thread write after lock release");
        let _ = tx.send(res.revision_id);
    });
    assert!(
        rx.recv_timeout(Duration::from_millis(120)).is_err(),
        "writer lock should block competing writer"
    );
    drop(guard);
    let rev_t1 = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("writer completes after lock release");
    handle.join().expect("join writer thread");
    assert!(proj.dir.join("scripts/t1.ts").is_file());

    // Concurrent multi-handle writes without expected_revision must produce contiguous monotonic seqs.
    let mut workers = Vec::new();
    for i in 0..4 {
        let d = proj.dir.clone();
        workers.push(thread::spawn(move || {
            let mut w = Workspace::open(&d).expect("open concurrent handle");
            w.write_script(
                &format!("worker-{i}"),
                &format!("scripts/w_{i}.ts"),
                &format!("export const w = {i};\n"),
                None,
            )
            .expect("concurrent write")
        }));
    }
    for w in workers {
        w.join().expect("join worker");
    }

    let ws_final = Workspace::open(&proj.dir).expect("reopen final");
    let activity = ws_final.activity(50, None).expect("read activity");
    let seqs: Vec<u64> = activity.iter().rev().map(|e| e.seq).collect();
    let expected_seqs: Vec<u64> = (1..=seqs.len() as u64).collect();
    assert_eq!(
        seqs, expected_seqs,
        "journal seqs must be strictly monotonic"
    );
    assert!(activity.iter().any(|e| e.revision_id == rev_t1));
}

#[test]
fn w1_positional_patch_detects_shifted_entity_id_conflict() {
    let mut proj = TempProject::create("positional_entity_id");
    proj.ws
        .entity_add(
            "tester",
            None,
            EntityDoc::new("crate_a", "Crate A"),
            Some("add crate_a"),
        )
        .unwrap();
    proj.ws
        .entity_add(
            "tester",
            None,
            EntityDoc::new("crate_b", "Crate B"),
            Some("add crate_b"),
        )
        .unwrap();

    let scene = proj.ws.read_scene(None).unwrap();
    let idx_b = scene
        .entities
        .iter()
        .position(|e| e.id == "crate_b")
        .unwrap();

    // Another writer deletes crate_a, shifting crate_b down by 1.
    let mut other = Workspace::open(&proj.dir).unwrap();
    other
        .entity_delete("other", None, "crate_a", Some("delete crate_a"))
        .unwrap();

    // Stale positional patch targeting old index of crate_b must fail with Conflict!
    let ops = json!([
        { "op": "replace", "path": format!("/entities/{idx_b}/name"), "value": "Wrong Target" }
    ]);
    let err = proj
        .ws
        .apply_scene_patch_with_options(
            "stale",
            None,
            &ops,
            "rename stale index",
            false,
            &WriteOptions {
                expected_revision: None,
                expected_entity_id: Some("crate_b".to_string()),
            },
        )
        .expect_err("shifted index must be rejected when expected_entity_id mismatches");
    assert!(matches!(err, WorkspaceError::Conflict { .. }));

    // ID-resolved helper (`entity_rename`) resolves inside lock and renames the right entity.
    let out = proj
        .ws
        .entity_rename("safe", None, "crate_b", "Crate B Renamed", None)
        .expect("entity_rename resolves inside lock");
    let after = proj.ws.read_scene(None).unwrap();
    assert_eq!(after.entity("crate_b").unwrap().name, "Crate B Renamed");
    assert!(!out.revision_id.is_empty());
}

#[test]
fn w1_commit_pending_recovers_complete_and_rolls_back_partial() {
    let mut proj = TempProject::create("crash_recovery");
    let r1 = proj
        .ws
        .write_script("human", "scripts/game.ts", "export const v = 1;\n", None)
        .unwrap()
        .revision_id;
    let r2 = proj
        .ws
        .write_script("human", "scripts/game.ts", "export const v = 2;\n", None)
        .unwrap()
        .revision_id;

    let rec2 = proj.ws.read_revision(&r2).unwrap();
    let v1_bytes = b"export const v = 1;\n";
    let v1_blob = sha256_hex(v1_bytes);
    let v2_bytes = b"export const v = 2;\n";
    let v2_blob = sha256_hex(v2_bytes);

    // 1) Simulate crash AFTER commit.pending & revision.json were staged, AND journal already got the line,
    //    while live file & head.json were not yet updated.
    fs::write(proj.dir.join("scripts/game.ts"), v1_bytes).unwrap();
    let prev_head = HeadState {
        revision_id: Some(r1.clone()),
        active_scene: proj.ws.active_scene_path().to_string(),
        next_seq: 3,
    };
    let next_head = HeadState {
        revision_id: Some(r2.clone()),
        active_scene: proj.ws.active_scene_path().to_string(),
        next_seq: 4,
    };
    let journal_entry = JournalEntry {
        seq: 3,
        revision_id: r2.clone(),
        actor: "human".to_string(),
        action: "script.write".to_string(),
        summary: rec2.summary.clone(),
        changed_files: vec!["scripts/game.ts".to_string()],
        reverted_revision: None,
        timestamp_unix_s: rec2.timestamp_unix_s,
    };
    let pending_ok = json!({
        "revision": rec2,
        "previousHead": prev_head,
        "head": next_head,
        "journalEntry": journal_entry,
        "writes": [{ "path": "scripts/game.ts", "blobId": v2_blob }],
        "deletes": [],
        "rollbackFiles": { "scripts/game.ts": v1_blob }
    });
    fs::write(
        proj.dir.join(".zulvox/head.json"),
        serde_json::to_vec_pretty(&prev_head).unwrap(),
    )
    .unwrap();
    fs::write(
        proj.dir.join(".zulvox/commit.pending"),
        serde_json::to_vec_pretty(&pending_ok).unwrap(),
    )
    .unwrap();

    let recovered = Workspace::open(&proj.dir).expect("open recovers complete pending commit");
    assert_eq!(recovered.head_revision(), Some(r2.as_str()));
    assert_eq!(
        fs::read_to_string(proj.dir.join("scripts/game.ts")).unwrap(),
        "export const v = 2;\n"
    );
    assert!(!proj.dir.join(".zulvox/commit.pending").exists());
    // Idempotent journal: r2 must appear exactly once.
    let count_r2 = recovered
        .activity(20, None)
        .unwrap()
        .iter()
        .filter(|e| e.revision_id == r2)
        .count();
    assert_eq!(count_r2, 1);

    // 2) Simulate partial/incomplete crash: staged blob missing + live file partially overwritten.
    let fake_rev_id = "rev_partial_crash";
    let missing_blob = "0".repeat(64);
    let partial_rev = RevisionRecord {
        revision_id: fake_rev_id.to_string(),
        parent_revision: Some(r2.clone()),
        actor: "human".to_string(),
        action: "script.write".to_string(),
        summary: "Partial crash".to_string(),
        timestamp_unix_s: 123,
        changed_files: vec!["scripts/game.ts".to_string()],
        inverse_patches: BTreeMap::new(),
        previous_text_files: BTreeMap::new(),
        manifest_files: BTreeMap::new(),
        file_ops: Vec::new(),
        reverted_revision: None,
    };
    let head_at_r2 = HeadState {
        revision_id: Some(r2.clone()),
        active_scene: recovered.active_scene_path().to_string(),
        next_seq: 4,
    };
    let head_bad = HeadState {
        revision_id: Some(fake_rev_id.to_string()),
        active_scene: recovered.active_scene_path().to_string(),
        next_seq: 5,
    };
    let pending_partial = json!({
        "revision": partial_rev,
        "previousHead": head_at_r2,
        "head": head_bad,
        "journalEntry": {
            "seq": 4,
            "revisionId": fake_rev_id,
            "actor": "human",
            "action": "script.write",
            "summary": "Partial crash",
            "changedFiles": ["scripts/game.ts"],
            "timestampUnixS": 123
        },
        "writes": [{ "path": "scripts/game.ts", "blobId": missing_blob }],
        "deletes": [],
        "rollbackFiles": { "scripts/game.ts": v2_blob }
    });
    fs::write(proj.dir.join("scripts/game.ts"), b"CORRUPT_PARTIAL").unwrap();
    fs::write(
        proj.dir.join(".zulvox/commit.pending"),
        serde_json::to_vec_pretty(&pending_partial).unwrap(),
    )
    .unwrap();

    let rolled_back = Workspace::open(&proj.dir).expect("open rolls back partial pending commit");
    assert_eq!(rolled_back.head_revision(), Some(r2.as_str()));
    assert_eq!(
        fs::read_to_string(proj.dir.join("scripts/game.ts")).unwrap(),
        "export const v = 2;\n"
    );
    assert!(!proj.dir.join(".zulvox/commit.pending").exists());
    assert!(
        !rolled_back
            .activity(20, None)
            .unwrap()
            .iter()
            .any(|e| e.revision_id == fake_rev_id)
    );
}

#[test]
fn w1_manifest_files_and_materialize_revision_root_isolate_snapshots() {
    let mut proj = TempProject::create("materialize_rev");
    proj.ws
        .write_binary_asset(
            "assets/unchanged.bin",
            b"STATIC_BYTES",
            "tester",
            "seed bin",
        )
        .unwrap();
    let rev_a = proj
        .ws
        .write_script(
            "tester",
            "scripts/logic.ts",
            "export const STEP = 100;\n",
            Some("rev A"),
        )
        .unwrap()
        .revision_id;

    let rec_a = proj.ws.read_revision(&rev_a).unwrap();
    assert!(rec_a.manifest_files.contains_key("zulvox.project.json"));
    assert!(rec_a.manifest_files.contains_key("scenes/main.scene.json"));
    assert!(rec_a.manifest_files.contains_key("scripts/logic.ts"));
    assert!(rec_a.manifest_files.contains_key("assets/unchanged.bin"));
    let blob_unchanged_a = rec_a.manifest_files["assets/unchanged.bin"].clone();
    assert!(
        proj.dir
            .join(".zulvox/blobs")
            .join(&blob_unchanged_a)
            .is_file()
    );

    // Mutate script in rev B; unchanged asset shares the same blob.
    let rev_b = proj
        .ws
        .write_script(
            "tester",
            "scripts/logic.ts",
            "export const STEP = 999;\n",
            Some("rev B"),
        )
        .unwrap()
        .revision_id;
    let rec_b = proj.ws.read_revision(&rev_b).unwrap();
    assert_eq!(
        rec_b.manifest_files["assets/unchanged.bin"],
        blob_unchanged_a
    );

    // Materialize rev A while working tree is at rev B.
    let mat_a = proj
        .ws
        .materialize_revision_root(Some(&rev_a))
        .expect("materialize rev A");
    assert!(mat_a.join(".ready").is_file());
    assert_eq!(
        fs::read_to_string(mat_a.join("scripts/logic.ts")).unwrap(),
        "export const STEP = 100;\n"
    );
    assert_eq!(
        fs::read_to_string(proj.dir.join("scripts/logic.ts")).unwrap(),
        "export const STEP = 999;\n"
    );

    // Reusing materialized root returns the same cached directory.
    let mat_a_2 = proj.ws.materialize_revision_root(Some(&rev_a)).unwrap();
    assert_eq!(mat_a, mat_a_2);

    // snapshot_scene_path resolves inside the materialized revision root for head (rev_b).
    let snap_scene = proj.ws.snapshot_scene_path(None).unwrap();
    assert!(snap_scene.starts_with(proj.dir.join(".zulvox/cache/revisions").join(&rev_b)));
}

#[tokio::test]
async fn w1_service_and_client_routes_and_conflict_refresh() {
    let proj = TempProject::create("service_routes");
    let handle = start_workspace_service(proj.dir.clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start service");
    let client = WorkspaceServiceClient::from_url(handle.discovery.http_url.clone());

    let health0 = client.health().await.expect("health");
    let rev0 = health0.head_revision.expect("initial head");

    // write_binary_asset via HTTP
    let bin_out = client
        .write_binary_asset(
            "assets/tex/old.png",
            b"\x89PNG\r\n\x1a\n",
            "agent",
            "write png",
            Some(&rev0),
        )
        .await
        .expect("write_binary_asset");
    assert_eq!(bin_out.path, "assets/tex/old.png");

    // write_json_asset via HTTP
    let mat_json = serde_json::to_string_pretty(&MaterialDocument {
        albedo_map: Some("assets/tex/old.png".to_string()),
        ..MaterialDocument::default()
    })
    .unwrap();
    let json_out = client
        .write_json_asset(
            "assets/mats/wall.mat.json",
            &mat_json,
            "agent",
            "write mat",
            Some(&bin_out.revision_id),
        )
        .await
        .expect("write_json_asset");

    // write_script via HTTP
    let script_out = client
        .write_script(
            "agent",
            "scripts/door.ts",
            "export function onInit() {}\n",
            Some("write door script"),
            Some(&json_out.revision_id),
        )
        .await
        .expect("write_script");

    // rename_asset via HTTP updates wall.mat.json cleanly
    let ren_out = client
        .rename_asset(
            "agent",
            "assets/tex/old.png",
            "assets/tex/new.png",
            Some(&script_out.revision_id),
        )
        .await
        .expect("rename_asset");
    assert_eq!(
        ren_out.updated_documents,
        vec!["assets/mats/wall.mat.json".to_string()]
    );

    // External commit on disk while service is alive -> service observes new head and rejects stale rev!
    let mut ext_ws = Workspace::open(&proj.dir).expect("external open");
    let ext_out = ext_ws
        .write_script("cli", "scripts/ext.ts", "export const x = 1;\n", None)
        .expect("external commit");

    let health_after = client.health().await.expect("health after external");
    assert_eq!(
        health_after.head_revision.as_deref(),
        Some(ext_out.revision_id.as_str())
    );

    let conflict_err = client
        .write_script(
            "agent",
            "scripts/conflict.ts",
            "export const c = 1;\n",
            None,
            Some(&ren_out.revision_id),
        )
        .await
        .expect_err("stale expected_revision over HTTP must return 409 Conflict");
    assert!(
        matches!(
            conflict_err,
            WorkspaceError::Conflict {
                expected: Some(ref exp),
                actual: Some(ref act),
                ..
            } if exp == &ren_out.revision_id && act == &ext_out.revision_id
        ),
        "expected WorkspaceError::Conflict, got {conflict_err:?}"
    );

    handle.shutdown();
    handle.wait().await;
}

#[test]
fn w2_rename_asset_typed_discovery_unreadable_refusal_undo_redo_and_stale_reject() {
    let mut proj = TempProject::create("w2_rename_undo_redo");
    let old_tex = "assets/tex/albedo_old.png";
    let new_tex = "assets/tex/albedo_new.png";
    let tex_bytes = b"\x89PNG\r\n\x1a\nTESTBYTES";
    let rev_bin = proj
        .ws
        .write_binary_asset(old_tex, tex_bytes, "human", "seed tex")
        .unwrap();

    // Also test revert + redo of write_binary_asset itself!
    let rev_bin_undo = proj
        .ws
        .revert("human", &rev_bin)
        .expect("revert binary create");
    assert!(!proj.dir.join(old_tex).exists());
    let _rev_bin_redo = proj
        .ws
        .revert("human", &rev_bin_undo)
        .expect("redo binary create");
    assert_eq!(fs::read(proj.dir.join(old_tex)).unwrap(), tex_bytes);

    // 6. FontDocument (*.font.json) + manifest.ui.defaultFontAsset (create before write_ui so UI validation passes)
    let old_font = "assets/fonts/pixel.font.json";
    let new_font = "assets/fonts/pixel_hd.font.json";
    proj.ws
        .write_json_asset(
            old_font,
            &serde_json::to_string_pretty(&FontDocument {
                schema_version: SCHEMA_VERSION,
                texture: old_tex.to_string(),
                line_height: 16.0,
                base_size: Some(16.0),
                anti_alias: false,
                grid: None,
                glyphs: BTreeMap::new(),
            })
            .unwrap(),
            "human",
            "write font",
        )
        .unwrap();
    let mut mf = proj.ws.manifest().clone();
    mf.ui = Some(ProjectUiConfig {
        default_font_asset: Some(old_font.to_string()),
        ..ProjectUiConfig::default()
    });
    proj.ws.update_manifest("human", mf, None).unwrap();

    // Seed typed references in:
    // 1. Scene (assets, ScriptComponent.module, UI imageAsset, UI fontAsset)
    let old_script = "scripts/statue_old.ts";
    let new_script = "scripts/statue_new.ts";
    proj.ws
        .write_script("human", old_script, "export function onInit() {}\n", None)
        .unwrap();

    proj.ws
        .apply_scene_patch(
            "human",
            None,
            &json!([
                { "op": "add", "path": "/assets/statue_tex", "value": { "kind": "texture", "path": old_tex } }
            ]),
            "add scene asset",
            false,
        )
        .unwrap();
    let mut ent = EntityDoc::new("statue", "Statue");
    ent.components.insert(Component::Mesh(MeshComponent {
        asset: "builtin:box".to_string(),
        albedo_map: Some("statue_tex".to_string()),
        ..MeshComponent::default()
    }));
    ent.components
        .insert(Component::Script(zulvox_contract::ScriptComponent {
            module: old_script.to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        }));
    proj.ws.entity_add("human", None, ent, None).unwrap();
    proj.ws
        .write_ui(
            None,
            UiDocument {
                schema_version: SCHEMA_VERSION,
                id: "hud".to_string(),
                name: "HUD".to_string(),
                root: UiNode {
                    id: "root".to_string(),
                    kind: UiNodeKind::Image,
                    image_asset: Some(old_tex.to_string()),
                    style: UiStyle {
                        font_asset: Some(old_font.to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
            },
            "human",
            "write ui",
        )
        .unwrap();

    // 2. Prefab (assets + entity MeshComponent)
    let mut prefab_assets = BTreeMap::new();
    prefab_assets.insert(
        "p_tex".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: old_tex.to_string(),
        },
    );
    let mut p_ent = EntityDoc::new("prop", "Prop");
    p_ent.components.insert(Component::Mesh(MeshComponent {
        asset: "builtin:box".to_string(),
        albedo_map: Some(old_tex.to_string()),
        ..MeshComponent::default()
    }));
    proj.ws
        .write_prefab(
            "prefabs/prop.prefab.json",
            &PrefabDocument {
                schema_version: SCHEMA_VERSION,
                id: "prop".to_string(),
                name: "Prop".to_string(),
                description: None,
                assets: prefab_assets,
                entities: vec![p_ent],
            },
            "human",
            "write prefab",
        )
        .unwrap();

    // 3. MaterialDocument (*.mat.json)
    proj.ws
        .write_json_asset(
            "assets/mats/stone.mat.json",
            &serde_json::to_string_pretty(&MaterialDocument {
                albedo_map: Some(old_tex.to_string()),
                ..MaterialDocument::default()
            })
            .unwrap(),
            "human",
            "write mat",
        )
        .unwrap();

    // 4. SpriteSheetDocument (*.spritesheet.json)
    proj.ws
        .write_json_asset(
            "assets/sheets/hero.spritesheet.json",
            &serde_json::to_string_pretty(&SpriteSheetDocument {
                schema_version: SCHEMA_VERSION,
                id: "hero".to_string(),
                name: "Hero".to_string(),
                texture: old_tex.to_string(),
                sheet_width: 32,
                sheet_height: 32,
                frame_width: 16,
                frame_height: 16,
                columns: 2,
                rows: 2,
                frame_rects: Vec::new(),
                clips: Vec::new(),
            })
            .unwrap(),
            "human",
            "write spritesheet",
        )
        .unwrap();

    // 5. ItemDatabaseDocument (*.items.json)
    proj.ws
        .write_json_asset(
            "assets/items/loot.items.json",
            &serde_json::to_string_pretty(&ItemDatabaseDocument {
                schema_version: SCHEMA_VERSION,
                id: "loot".to_string(),
                name: "Loot".to_string(),
                items: vec![ItemDef {
                    id: "coin".to_string(),
                    name_key: "item.coin".to_string(),
                    description_key: None,
                    stackable: true,
                    max_stack: 99,
                    equip_slot: None,
                    mesh_asset: None,
                    sprite_asset: Some(old_tex.to_string()),
                    stat_modifiers: BTreeMap::new(),
                    tags: Vec::new(),
                }],
                loot_tables: Vec::new(),
            })
            .unwrap(),
            "human",
            "write items",
        )
        .unwrap();

    // Place a corrupt material document -> rename_asset MUST fail BEFORE moving old_tex!
    fs::write(proj.dir.join("assets/mats/corrupt.mat.json"), b"{bad json").unwrap();
    assert!(
        proj.ws.rename_asset("human", old_tex, new_tex).is_err(),
        "corrupt dependent document must abort rename before moving any file"
    );
    assert!(proj.dir.join(old_tex).is_file());
    assert!(!proj.dir.join(new_tex).exists());
    fs::remove_file(proj.dir.join("assets/mats/corrupt.mat.json")).unwrap();

    // Perform rename of texture across all 6 document types!
    let report = proj
        .ws
        .rename_asset("human", old_tex, new_tex)
        .expect("rename texture");
    assert_eq!(report.updated_scenes, vec!["scenes/main.scene.json"]);
    assert_eq!(report.updated_prefabs, vec!["prefabs/prop.prefab.json"]);
    let docs_set: BTreeSet<String> = report.updated_documents.iter().cloned().collect();
    assert!(docs_set.contains("assets/mats/stone.mat.json"));
    assert!(docs_set.contains("assets/sheets/hero.spritesheet.json"));
    assert!(docs_set.contains("assets/items/loot.items.json"));
    assert!(docs_set.contains(old_font));

    // Also test renaming a ScriptComponent.module path updates the scene and reverts cleanly!
    let script_ren = proj
        .ws
        .rename_asset("human", old_script, new_script)
        .expect("rename script");
    assert_eq!(script_ren.updated_scenes, vec!["scenes/main.scene.json"]);
    if let Some(Component::Script(sc)) = proj
        .ws
        .read_scene(None)
        .unwrap()
        .entity("statue")
        .unwrap()
        .components
        .get("script")
    {
        assert_eq!(sc.module, new_script);
    } else {
        panic!("missing statue script");
    }
    proj.ws
        .revert("human", &script_ren.revision_id)
        .expect("undo script rename");

    // Verify FileOpRecord::Move + FileOpRecord::Overwrite were recorded.
    let ren_rec = proj.ws.read_revision(&report.revision_id).unwrap();
    assert!(ren_rec.file_ops.iter().any(|op| matches!(
        op,
        FileOpRecord::Move { from, to, .. } if from == old_tex && to == new_tex
    )));

    // Verify all typed fields updated.
    let scene_after = proj.ws.read_scene(None).unwrap();
    assert_eq!(scene_after.assets["statue_tex"].path, new_tex);
    assert_eq!(
        scene_after.ui.as_ref().unwrap().root.image_asset.as_deref(),
        Some(new_tex)
    );
    let mat_after = parse_material_json(
        &fs::read_to_string(proj.dir.join("assets/mats/stone.mat.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(mat_after.albedo_map.as_deref(), Some(new_tex));
    let sheet_after = parse_spritesheet_json(
        &fs::read_to_string(proj.dir.join("assets/sheets/hero.spritesheet.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(sheet_after.texture, new_tex);
    let items_after = parse_items_json(
        &fs::read_to_string(proj.dir.join("assets/items/loot.items.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(items_after.items[0].sprite_asset.as_deref(), Some(new_tex));
    let font_after =
        parse_font_json(&fs::read_to_string(proj.dir.join(old_font)).unwrap()).unwrap();
    assert_eq!(font_after.texture, new_tex);

    // Undo rename -> restores old_tex bytes & all dependent docs!
    let undo_rev = proj
        .ws
        .revert("human", &report.revision_id)
        .expect("undo rename");
    assert!(proj.dir.join(old_tex).is_file());
    assert!(!proj.dir.join(new_tex).exists());
    assert_eq!(fs::read(proj.dir.join(old_tex)).unwrap(), tex_bytes);
    let scene_undo = proj.ws.read_scene(None).unwrap();
    assert_eq!(scene_undo.assets["statue_tex"].path, old_tex);
    let mat_undo = parse_material_json(
        &fs::read_to_string(proj.dir.join("assets/mats/stone.mat.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(mat_undo.albedo_map.as_deref(), Some(old_tex));

    // Redo rename (revert the undo revision) -> moves back to new_tex & updates all docs!
    let redo_rev = proj.ws.revert("human", &undo_rev).expect("redo rename");
    assert!(!proj.dir.join(old_tex).exists());
    assert_eq!(fs::read(proj.dir.join(new_tex)).unwrap(), tex_bytes);
    let font_redo = parse_font_json(&fs::read_to_string(proj.dir.join(old_font)).unwrap()).unwrap();
    assert_eq!(font_redo.texture, new_tex);

    // Also test renaming FontDocument itself updates manifest.ui.defaultFontAsset & scene.ui fontAsset!
    let font_ren = proj
        .ws
        .rename_asset("human", old_font, new_font)
        .expect("rename font doc");
    assert_eq!(
        proj.ws
            .manifest()
            .ui
            .as_ref()
            .and_then(|u| u.default_font_asset.as_deref()),
        Some(new_font)
    );
    assert_eq!(
        proj.ws
            .read_scene(None)
            .unwrap()
            .ui
            .unwrap()
            .root
            .style
            .font_asset
            .as_deref(),
        Some(new_font)
    );
    let font_undo = proj
        .ws
        .revert("human", &font_ren.revision_id)
        .expect("undo font rename");
    assert_eq!(
        proj.ws
            .manifest()
            .ui
            .as_ref()
            .and_then(|u| u.default_font_asset.as_deref()),
        Some(old_font)
    );
    let _ = proj
        .ws
        .revert("human", &font_undo)
        .expect("redo font rename");

    // Stale inverse rejection: overwrite new_tex directly, then trying to revert redo_rev must Conflict!
    fs::write(proj.dir.join(new_tex), b"NEWER_EDITED_BYTES").unwrap();
    let stale_err = proj
        .ws
        .revert("human", &redo_rev)
        .expect_err("stale inverse after file modification must return Conflict");
    assert!(matches!(stale_err, WorkspaceError::Conflict { .. }));
    assert_eq!(
        fs::read(proj.dir.join(new_tex)).unwrap(),
        b"NEWER_EDITED_BYTES"
    );
}

#[test]
fn w2_asset_gen_and_import_are_revertible_and_redoable() {
    let mut proj = TempProject::create("w2_gen_import_revert");

    // 1. Procgen asset + undo + redo
    let gen_req = AssetGenRequest {
        kind: AssetGenKind::Texture,
        prompt: "stone brick".to_string(),
        out_path: "assets/gen/stone.png".to_string(),
        seed: 7,
        style: None,
        params: BTreeMap::new(),
    };
    let gen_res = proj
        .ws
        .run_asset_gen_hook(&gen_req, None, "agent")
        .expect("generate texture");
    assert!(proj.dir.join(&gen_res.out_path).is_file());
    let gen_rev = proj.ws.head_revision().unwrap().to_string();
    let gen_bytes = fs::read(proj.dir.join(&gen_res.out_path)).unwrap();

    let gen_undo = proj.ws.revert("agent", &gen_rev).expect("undo asset_gen");
    assert!(!proj.dir.join(&gen_res.out_path).exists());
    proj.ws.revert("agent", &gen_undo).expect("redo asset_gen");
    assert_eq!(
        fs::read(proj.dir.join(&gen_res.out_path)).unwrap(),
        gen_bytes
    );

    // 2. Import asset + undo + redo
    let src_dir = std::env::temp_dir().join(format!(
        "zulvox_w2_import_src_{}",
        uuid::Uuid::new_v4().simple()
    ));
    fs::create_dir_all(&src_dir).unwrap();
    let obj_path = src_dir.join("tri.obj");
    fs::write(&obj_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();

    let imp_res = proj
        .ws
        .import_asset(
            &ImportAssetOptions {
                source_path: obj_path,
                ..Default::default()
            },
            "agent",
        )
        .expect("import obj");
    assert!(proj.dir.join(&imp_res.out_path).is_file());
    let imp_bytes = fs::read(proj.dir.join(&imp_res.out_path)).unwrap();

    let imp_undo = proj
        .ws
        .revert("agent", &imp_res.revision)
        .expect("undo import");
    assert!(!proj.dir.join(&imp_res.out_path).exists());
    proj.ws.revert("agent", &imp_undo).expect("redo import");
    assert_eq!(
        fs::read(proj.dir.join(&imp_res.out_path)).unwrap(),
        imp_bytes
    );

    let _ = fs::remove_dir_all(&src_dir);
}

#[test]
fn w1_w2_strings_and_create_prefab_locked_file_ops_and_expected_revision() {
    let mut proj = TempProject::create("strings_prefab_expected");
    let head0 = proj.ws.head_revision().unwrap().to_string();

    // set_string_with_expected succeeds at head0 and records Create file_op
    let rev1 = proj
        .ws
        .set_string_with_expected("en", "hello", "Hello", "human", "set hello", Some(&head0))
        .expect("set_string_with_expected succeeds");
    let rec1 = proj.ws.read_revision(&rev1).unwrap();
    assert!(matches!(
        rec1.file_ops.as_slice(),
        [FileOpRecord::Create { path, .. }] if path == "strings/en.strings.json"
    ));

    // Stale expected_revision on set_string_with_expected and write_strings_with_expected fails with Conflict
    assert!(matches!(
        proj.ws
            .set_string_with_expected("en", "x", "y", "human", "stale", Some(&head0)),
        Err(WorkspaceError::Conflict { .. })
    ));
    let mut cat = proj.ws.read_strings("en").unwrap();
    cat.entries.insert("bye".to_string(), "Bye".to_string());
    assert!(matches!(
        proj.ws
            .write_strings_with_expected("en", &cat, "human", "stale write", Some(&head0)),
        Err(WorkspaceError::Conflict { .. })
    ));

    let rev2 = proj
        .ws
        .write_strings_with_expected("en", &cat, "human", "add bye", Some(&rev1))
        .expect("write_strings_with_expected succeeds at rev1");
    let rec2 = proj.ws.read_revision(&rev2).unwrap();
    assert!(matches!(
        rec2.file_ops.as_slice(),
        [FileOpRecord::Overwrite { path, .. }] if path == "strings/en.strings.json"
    ));

    // Out-of-order revert of rev1 while rev2 is live must fail with Conflict!
    assert!(matches!(
        proj.ws.revert("human", &rev1),
        Err(WorkspaceError::Conflict { .. })
    ));

    // create_prefab_from_entities_with_expected rejects stale expected_revision
    assert!(matches!(
        proj.ws.create_prefab_from_entities_with_expected(
            "player_prefab",
            "Player",
            "prefabs/player.prefab.json",
            &["player".to_string()],
            None,
            "human",
            "stale create prefab",
            Some(&rev1),
        ),
        Err(WorkspaceError::Conflict { .. })
    ));
    let prefab_out = proj
        .ws
        .create_prefab_from_entities_with_expected(
            "player_prefab",
            "Player",
            "prefabs/player.prefab.json",
            &["player".to_string()],
            None,
            "human",
            "create player prefab",
            Some(&rev2),
        )
        .expect("create_prefab_from_entities_with_expected succeeds");
    assert_eq!(prefab_out.path, "prefabs/player.prefab.json");
}

#[tokio::test]
async fn w1_service_and_client_prefab_strings_asset_gen_import_routes() {
    let proj = TempProject::create("service_5_routes");
    let handle = start_workspace_service(proj.dir.clone(), IpAddr::from([127, 0, 0, 1]), 0)
        .await
        .expect("start service");
    let client = WorkspaceServiceClient::from_url(handle.discovery.http_url.clone());

    let rev0 = client.health().await.unwrap().head_revision.unwrap();

    // 1. set_string via HTTP
    let str_out = client
        .set_string("en", "title", "Orb", "agent", "set title", Some(&rev0))
        .await
        .expect("set_string via HTTP");
    assert!(str_out.ok);
    assert_eq!(str_out.path, "strings/en.strings.json");

    // 2. create_prefab_from_entities via HTTP
    let create_out = client
        .create_prefab_from_entities(
            "player_p",
            "Player",
            "prefabs/player.prefab.json",
            &["player".to_string()],
            None,
            "agent",
            "extract player prefab",
            Some(&str_out.revision_id),
        )
        .await
        .expect("create_prefab_from_entities via HTTP");
    assert_eq!(create_out.id, "player_p");

    // 3. instantiate_prefab via HTTP
    let inst_out = client
        .instantiate_prefab(
            "prefabs/player.prefab.json",
            "player_clone",
            [4.0, 1.0, 0.0],
            None,
            None,
            None,
            None,
            "agent",
            "instantiate clone",
            Some(&create_out.revision_id),
        )
        .await
        .expect("instantiate_prefab via HTTP");
    assert_eq!(inst_out.entity_ids, vec!["player_clone".to_string()]);

    // 4. run_asset_gen_hook via HTTP
    let gen_req = AssetGenRequest {
        kind: AssetGenKind::Texture,
        prompt: "stone".to_string(),
        out_path: "assets/gen/stone.png".to_string(),
        seed: 9,
        style: None,
        params: BTreeMap::new(),
    };
    let gen_out = client
        .run_asset_gen_hook(&gen_req, None, "agent", Some(&inst_out.revision_id))
        .await
        .expect("run_asset_gen_hook via HTTP");
    assert!(gen_out.ok);
    assert!(proj.dir.join("assets/gen/stone.png").is_file());

    let head_after_gen = client.health().await.unwrap().head_revision.unwrap();

    // 5. import_asset via HTTP (plus conflict check with stale revision)
    let src_dir = std::env::temp_dir().join(format!(
        "zulvox_svc_import_src_{}",
        uuid::Uuid::new_v4().simple()
    ));
    fs::create_dir_all(&src_dir).unwrap();
    let obj_path = src_dir.join("wedge.obj");
    fs::write(&obj_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();

    let stale_err = client
        .import_asset(
            &ImportAssetOptions {
                source_path: obj_path.clone(),
                ..Default::default()
            },
            "agent",
            Some(&inst_out.revision_id),
        )
        .await
        .expect_err("stale expected_revision on import_asset must Conflict");
    assert!(matches!(stale_err, WorkspaceError::Conflict { .. }));

    let imp_out = client
        .import_asset(
            &ImportAssetOptions {
                source_path: obj_path,
                register_asset_key: Some("wedge_mesh".to_string()),
                ..Default::default()
            },
            "agent",
            Some(&head_after_gen),
        )
        .await
        .expect("import_asset via HTTP");
    assert!(imp_out.ok);
    assert_eq!(imp_out.registered_key.as_deref(), Some("wedge_mesh"));
    assert!(proj.dir.join(&imp_out.out_path).is_file());

    let _ = fs::remove_dir_all(&src_dir);
    handle.shutdown();
    handle.wait().await;
}
