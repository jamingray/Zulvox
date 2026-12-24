use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use serde_json::json;
use zulvox_contract::{
    AssetDecl, AssetKind, Component, EntityDoc, MeshComponent, PrefabDocument, PresentMode,
    SCHEMA_VERSION, SaveSlotDocument, SettingsDocument, resolve_string,
};
use zulvox_workspace::{Workspace, WorkspaceError};

struct TempProject {
    dir: PathBuf,
    ws: Workspace,
}

impl TempProject {
    fn create(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_ws_m7_test_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let ws = Workspace::create(&dir, "3d-starter", Some("M7Test")).expect("create project");
        Self { dir, ws }
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn prefab_create_list_read_instantiate_and_revert() {
    let mut proj = TempProject::create("prefab");
    let asset_rel = "assets/meshes/crate.glb";
    proj.ws
        .write_binary_asset(asset_rel, b"glb-bytes", "tester", "add dummy mesh asset")
        .expect("write dummy asset");

    // Register a custom asset and two related entities (root + child) in the active scene.
    let asset_decl = AssetDecl {
        kind: AssetKind::Mesh,
        path: asset_rel.to_string(),
    };
    let patch = json!([
        { "op": "add", "path": "/assets/crate_mesh", "value": asset_decl },
        { "op": "add", "path": "/assets/unused_mesh", "value": { "kind": "mesh", "path": asset_rel } }
    ]);
    proj.ws
        .apply_scene_patch("tester", None, &patch, "declare crate asset", false)
        .expect("declare asset");

    let mut root = EntityDoc::new("src_crate", "Crate Root").with_position([10.0, 2.0, -4.0]);
    root.components.insert(Component::Mesh(MeshComponent {
        asset: "crate_mesh".to_string(),
        material: None,
        color: Some("#aa6633".to_string()),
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
    proj.ws
        .entity_add("tester", None, root, Some("add crate root"))
        .expect("add root");

    let mut child = EntityDoc::new("src_lid", "Crate Lid").with_position([10.0, 3.5, -4.0]);
    child.parent = Some("src_crate".to_string());
    child.components.insert(Component::Mesh(MeshComponent {
        asset: "builtin:box".to_string(),
        material: None,
        color: Some("#884422".to_string()),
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
    proj.ws
        .entity_add("tester", None, child, Some("add crate lid"))
        .expect("add child");

    // Extract prefab from the two entities.
    let prefab_path = "prefabs/props/crate.prefab.json";
    let write_out = proj
        .ws
        .create_prefab_from_entities(
            "crate_bundle",
            "Crate Bundle",
            prefab_path,
            &["src_crate".to_string(), "src_lid".to_string()],
            None,
            "tester",
            "create crate prefab",
        )
        .expect("create prefab");
    assert_eq!(write_out.path, prefab_path);
    assert_eq!(write_out.id, "crate_bundle");

    // List and read back.
    let listed = proj.ws.list_prefabs().expect("list prefabs");
    assert_eq!(listed, vec![prefab_path.to_string()]);
    let doc = proj.ws.read_prefab(prefab_path).expect("read prefab");
    assert_eq!(doc.schema_version, SCHEMA_VERSION);
    assert_eq!(doc.entities.len(), 2);
    assert_eq!(doc.entities[0].transform.position, [0.0, 0.0, 0.0]);
    assert_eq!(doc.entities[0].parent, None);
    assert_eq!(doc.entities[1].transform.position, [0.0, 1.5, 0.0]);
    assert_eq!(doc.entities[1].parent.as_deref(), Some("src_crate"));
    // Only referenced non-builtin asset should be captured.
    assert!(doc.assets.contains_key("crate_mesh"));
    assert!(!doc.assets.contains_key("unused_mesh"));
    assert!(!doc.assets.contains_key("builtin:box"));

    // Remove original crate entities and `crate_mesh` so instantiation must merge the asset back in.
    let before_clear = proj.ws.read_scene(None).expect("read before clear");
    let mut remove_indices: Vec<usize> = before_clear
        .entities
        .iter()
        .enumerate()
        .filter(|(_, e)| e.id == "src_crate" || e.id == "src_lid")
        .map(|(i, _)| i)
        .collect();
    remove_indices.sort_unstable_by(|a, b| b.cmp(a));
    let mut clear_ops: Vec<_> = remove_indices
        .into_iter()
        .map(|idx| json!({ "op": "remove", "path": format!("/entities/{idx}") }))
        .collect();
    clear_ops.push(json!({ "op": "remove", "path": "/assets/crate_mesh" }));
    proj.ws
        .apply_scene_patch(
            "tester",
            None,
            &serde_json::Value::Array(clear_ops),
            "remove original crate entities and asset",
            false,
        )
        .expect("clear original crate");

    let mut overrides = BTreeMap::new();
    overrides.insert("color".to_string(), json!("#2288ff"));

    let inst_out = proj
        .ws
        .instantiate_prefab_into_scene(
            prefab_path,
            "crate_inst",
            [5.0, 1.0, 8.0],
            None,
            Some([2.0, 2.0, 2.0]),
            Some(&overrides),
            None,
            "tester",
            "instantiate crate",
        )
        .expect("instantiate prefab");
    assert!(inst_out.validation.ok);
    assert_eq!(inst_out.prefab_path, prefab_path);
    assert_eq!(
        inst_out.entity_ids,
        vec!["crate_inst".to_string(), "crate_inst__src_lid".to_string()]
    );

    let after = proj.ws.read_scene(None).expect("read scene after inst");
    assert!(after.assets.contains_key("crate_mesh"));
    let inst_root = after.entity("crate_inst").expect("root entity present");
    assert_eq!(inst_root.prefab.as_deref(), Some(prefab_path));
    assert_eq!(inst_root.transform.position, [5.0, 1.0, 8.0]);
    if let Some(Component::Mesh(mesh)) = inst_root.components.get("mesh") {
        assert_eq!(mesh.color.as_deref(), Some("#2288ff"));
    } else {
        panic!("expected mesh component on instantiated root");
    }
    let inst_child = after
        .entity("crate_inst__src_lid")
        .expect("child entity present");
    assert_eq!(inst_child.parent.as_deref(), Some("crate_inst"));
    assert_eq!(inst_child.transform.position, [5.0, 4.0, 8.0]);
    assert_eq!(inst_child.transform.scale, [2.0, 2.0, 2.0]);

    // Revert instantiation: removes both entities AND the merged asset.
    proj.ws
        .revert("tester", &inst_out.revision_id)
        .expect("revert instantiation");
    let reverted = proj.ws.read_scene(None).expect("read reverted scene");
    assert!(reverted.entity("crate_inst").is_none());
    assert!(reverted.entity("crate_inst__src_lid").is_none());
    assert!(!reverted.assets.contains_key("crate_mesh"));

    // Revert prefab write: removes the newly created prefab file cleanly.
    proj.ws
        .revert("tester", &write_out.revision_id)
        .expect("revert prefab write");
    assert!(proj.ws.list_prefabs().expect("list empty").is_empty());
    assert!(matches!(
        proj.ws.read_prefab(prefab_path),
        Err(WorkspaceError::PrefabMissing(_))
    ));
}

#[test]
fn prefab_rejects_traversal_and_invalid_paths() {
    let mut proj = TempProject::create("prefab_bad_path");
    assert!(matches!(
        proj.ws.read_prefab("../escape.prefab.json"),
        Err(WorkspaceError::InvalidPath(_))
    ));
    assert!(matches!(
        proj.ws.read_prefab(".zulvox/head.json"),
        Err(WorkspaceError::InvalidPath(_))
    ));
    assert!(matches!(
        proj.ws.read_prefab("/abs/path.prefab.json"),
        Err(WorkspaceError::InvalidPath(_))
    ));

    let empty_prefab = PrefabDocument {
        schema_version: SCHEMA_VERSION,
        id: "ok".to_string(),
        name: "Ok".to_string(),
        description: None,
        assets: BTreeMap::new(),
        entities: Vec::new(),
    };
    assert!(matches!(
        proj.ws
            .write_prefab("prefabs/../bad.prefab.json", &empty_prefab, "t", "bad"),
        Err(WorkspaceError::InvalidPath(_))
    ));
    assert!(matches!(
        proj.ws
            .write_prefab(".zulvox/sneaky.prefab.json", &empty_prefab, "t", "bad"),
        Err(WorkspaceError::InvalidPath(_))
    ));
    assert!(matches!(
        proj.ws.create_prefab_from_entities(
            "empty",
            "Empty",
            "prefabs/empty.prefab.json",
            &[],
            None,
            "t",
            "bad"
        ),
        Err(WorkspaceError::InvalidPrefab(_))
    ));
}

#[test]
fn save_slots_checksum_tamper_delete_and_validation() {
    let proj = TempProject::create("saves");
    assert!(proj.ws.list_saves().expect("empty saves").is_empty());

    let mut data = BTreeMap::new();
    data.insert("score".to_string(), json!(420));
    let slot_doc = SaveSlotDocument {
        schema_version: 0,
        slot: "slot_1-auto".to_string(),
        scene: proj.ws.active_scene_path().to_string(),
        tick: 120,
        seed: 77,
        timestamp_unix_s: 0,
        goals_reached: vec!["goal_a".to_string()],
        player_position: Some([1.0, 2.0, 3.0]),
        data,
        state_digest: Some("abc123".to_string()),
        checksum: String::new(),
    };

    let (path, saved) = proj.ws.write_save(&slot_doc).expect("write save");
    assert!(path.is_file());
    assert_eq!(saved.schema_version, SCHEMA_VERSION);
    assert!(saved.timestamp_unix_s > 0);
    assert!(!saved.checksum.is_empty());

    let list = proj.ws.list_saves().expect("list saves");
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].slot, "slot_1-auto");

    let (loaded, valid) = proj.ws.read_save("slot_1-auto").expect("read save");
    assert!(valid);
    assert_eq!(loaded, saved);

    // Tamper file directly on disk and confirm read_save reports checksum_valid == false.
    let mut tampered = loaded.clone();
    tampered.tick = 9999;
    fs::write(&path, serde_json::to_string_pretty(&tampered).unwrap()).expect("tamper save");
    let (loaded_tampered, valid_after_tamper) =
        proj.ws.read_save("slot_1-auto").expect("read tampered");
    assert!(!valid_after_tamper);
    assert_eq!(loaded_tampered.tick, 9999);

    assert!(proj.ws.delete_save("slot_1-auto").expect("delete save"));
    assert!(!proj.ws.delete_save("slot_1-auto").expect("delete again"));
    assert!(matches!(
        proj.ws.read_save("slot_1-auto"),
        Err(WorkspaceError::SaveMissing(_))
    ));

    // Invalid slot names.
    for bad in ["", "../x", "a/b", "bad slot", &"a".repeat(65)] {
        assert!(matches!(
            proj.ws.read_save(bad),
            Err(WorkspaceError::InvalidSlot(_))
        ));
        let mut d = slot_doc.clone();
        d.slot = bad.to_string();
        assert!(matches!(
            proj.ws.write_save(&d),
            Err(WorkspaceError::InvalidSlot(_))
        ));
        assert!(matches!(
            proj.ws.delete_save(bad),
            Err(WorkspaceError::InvalidSlot(_))
        ));
    }
}

#[test]
fn settings_default_clamp_and_reload() {
    let proj = TempProject::create("settings");
    let defaults = proj.ws.read_settings().expect("default settings");
    assert_eq!(defaults, SettingsDocument::default());

    let mut custom = BTreeMap::new();
    custom.insert("difficulty".to_string(), json!("hard"));
    let to_write = SettingsDocument {
        schema_version: 0,
        audio_master: 2.5,
        audio_muted: true,
        present_mode: PresentMode::Vsync,
        fps_cap: Some(60),
        width: 1920,
        height: 1080,
        locale: "es".to_string(),
        graphics: None,
        ui_scale: None,
        custom,
        ..SettingsDocument::default()
    };

    let (path, written) = proj.ws.write_settings(&to_write).expect("write settings");
    assert!(path.is_file());
    assert_eq!(written.schema_version, SCHEMA_VERSION);
    assert_eq!(written.audio_master, 1.0);

    let reloaded = proj.ws.read_settings().expect("reload settings");
    assert_eq!(reloaded, written);

    let mut low = written;
    low.audio_master = -0.4;
    let (_, clamped_low) = proj.ws.write_settings(&low).expect("write low audio");
    assert_eq!(clamped_low.audio_master, 0.0);

    let mut nan = clamped_low;
    nan.audio_master = f32::NAN;
    let (_, clamped_nan) = proj.ws.write_settings(&nan).expect("write nan audio");
    assert_eq!(clamped_nan.audio_master, 0.0);
}

#[test]
fn strings_set_audit_fix_and_revert() {
    let mut proj = TempProject::create("strings");
    // Seed an active scene string key so audit unions base locale + scene.meta.strings.
    proj.ws
        .apply_scene_patch(
            "tester",
            None,
            &json!([
                { "op": "add", "path": "/meta/strings/scene_hint", "value": "Reach the beacon" }
            ]),
            "add scene string key",
            false,
        )
        .expect("patch scene strings");

    proj.ws
        .set_string("en", "title", "Sky Island", "tester", "set en title")
        .expect("set en title");
    proj.ws
        .set_string("en", "scene_hint", "Reach the beacon", "tester", "set hint")
        .expect("set en hint");
    let rev_es_1 = proj
        .ws
        .set_string("es", "title", "Isla del Cielo", "tester", "set es title")
        .expect("set es title");

    assert_eq!(
        proj.ws.list_locales().expect("list locales"),
        vec!["en".to_string(), "es".to_string()]
    );

    // Note: `3d-starter` already declares `goal.finish` in `meta.strings`, so expected keys are
    // `{"goal.finish", "scene_hint", "title"}`.
    let audit_missing = proj.ws.audit_strings(None, None).expect("audit missing");
    assert!(!audit_missing.ok);
    assert_eq!(audit_missing.base_locale, "en");
    assert_eq!(audit_missing.total_keys, 3);
    assert_eq!(
        audit_missing.missing_by_locale.get("en"),
        Some(&vec!["goal.finish".to_string()])
    );
    assert_eq!(
        audit_missing.missing_by_locale.get("es"),
        Some(&vec!["goal.finish".to_string(), "scene_hint".to_string()])
    );
    assert!(audit_missing.extra_by_locale.is_empty());

    // Add missing keys to both `en` and `es` so audit passes cleanly.
    proj.ws
        .set_string("en", "goal.finish", "Reach the Goal", "tester", "set goal")
        .expect("set en goal");
    proj.ws
        .set_string(
            "es",
            "goal.finish",
            "Llega a la meta",
            "tester",
            "set es goal",
        )
        .expect("set es goal");
    let rev_es_fix = proj
        .ws
        .set_string(
            "es",
            "scene_hint",
            "Alcanza la baliza",
            "tester",
            "translate hint",
        )
        .expect("fix es hint");
    let audit_ok = proj.ws.audit_strings(None, Some("en")).expect("audit ok");
    assert!(audit_ok.ok);
    assert!(audit_ok.missing_by_locale.is_empty());

    // Verify fallback resolution helper works with loaded catalogs.
    let en_cat = proj.ws.read_strings("en").expect("read en");
    let es_cat = proj.ws.read_strings("es").expect("read es");
    let empty_scene_strings = BTreeMap::new();
    assert_eq!(
        resolve_string(
            "scene_hint",
            Some(&es_cat),
            Some(&en_cat),
            &empty_scene_strings
        ),
        "Alcanza la baliza"
    );

    // Extra key detection.
    let mut with_extra = es_cat.clone();
    with_extra
        .entries
        .insert("unused_key".to_string(), "Sobras".to_string());
    let rev_extra = proj
        .ws
        .write_strings("es", &with_extra, "tester", "add extra key")
        .expect("write extra");
    let audit_extra = proj.ws.audit_strings(None, None).expect("audit extra");
    assert!(audit_extra.ok);
    assert_eq!(
        audit_extra.extra_by_locale.get("es"),
        Some(&vec!["unused_key".to_string()])
    );

    // Revert extra and fix revisions to verify previous catalog restoration.
    proj.ws
        .revert("tester", &rev_extra)
        .expect("revert extra key");
    let reverted_es = proj.ws.read_strings("es").expect("read es after revert");
    assert!(!reverted_es.entries.contains_key("unused_key"));

    proj.ws
        .revert("tester", &rev_es_fix)
        .expect("revert es fix");
    let reverted_es_2 = proj.ws.read_strings("es").expect("read es before fix");
    assert!(!reverted_es_2.entries.contains_key("scene_hint"));
    assert_eq!(
        reverted_es_2.entries.get("title").map(String::as_str),
        Some("Isla del Cielo")
    );

    // Reverting creation removes catalog file completely.
    proj.ws
        .revert("tester", &rev_es_1)
        .expect("revert es create");
    assert_eq!(
        proj.ws.list_locales().expect("locales after es delete"),
        vec!["en".to_string()]
    );

    // Invalid locale rejection.
    for bad in ["", "../en", "en/US", "bad locale", &"e".repeat(17)] {
        assert!(matches!(
            proj.ws.read_strings(bad),
            Err(WorkspaceError::InvalidLocale(_))
        ));
        assert!(matches!(
            proj.ws.set_string(bad, "k", "v", "tester", "bad locale"),
            Err(WorkspaceError::InvalidLocale(_))
        ));
    }
}

#[test]
fn v17_shader_environment_and_remove_component_revisions_revert_cleanly() {
    let mut proj = TempProject::create("v17_editor_hooks");
    assert!(proj.ws.list_shaders().expect("empty shaders").is_empty());

    // Shader write / read / list / revert.
    let shader_path = "assets/shaders/test_glow.shader.wgsl";
    let src_v1 = "// v1 shader\n";
    let src_v2 = "// v2 shader\n";
    let r1 = proj
        .ws
        .write_shader("human", shader_path, src_v1, Some("create shader"))
        .expect("write shader v1");
    assert_eq!(
        proj.ws.list_shaders().expect("list shaders"),
        vec![shader_path.to_string()]
    );
    assert_eq!(
        proj.ws.read_text_file(shader_path).expect("read shader v1"),
        src_v1
    );
    let r2 = proj
        .ws
        .write_shader("human", shader_path, src_v2, Some("update shader"))
        .expect("write shader v2");
    assert_eq!(
        proj.ws.read_text_file(shader_path).expect("read shader v2"),
        src_v2
    );
    assert!(matches!(
        proj.ws.read_text_file(".zulvox/head.json"),
        Err(WorkspaceError::InvalidPath(_))
    ));
    assert!(matches!(
        proj.ws.write_shader("human", ".zulvox/bad.wgsl", "x", None),
        Err(WorkspaceError::InvalidPath(_))
    ));
    proj.ws.revert("human", &r2.revision_id).expect("revert v2");
    assert_eq!(
        proj.ws
            .read_text_file(shader_path)
            .expect("read reverted v1"),
        src_v1
    );
    proj.ws.revert("human", &r1.revision_id).expect("revert v1");
    assert!(
        proj.ws
            .list_shaders()
            .expect("list shaders after revert")
            .is_empty()
    );

    // Environment update + revert.
    let env = zulvox_contract::EnvironmentConfig {
        sky_color: Some("#112233".to_string()),
        ambient_intensity: Some(0.45),
        ..Default::default()
    };
    let prev_env = proj.ws.read_scene(None).expect("scene").meta.environment;
    let env_out = proj
        .ws
        .set_scene_environment("human", None, env.clone(), Some("set env"))
        .expect("set environment");
    assert_eq!(
        proj.ws
            .read_scene(None)
            .expect("scene after env")
            .meta
            .environment,
        Some(env)
    );
    proj.ws
        .revert("human", &env_out.revision_id)
        .expect("revert env");
    assert_eq!(
        proj.ws
            .read_scene(None)
            .expect("scene after env revert")
            .meta
            .environment,
        prev_env
    );

    // Add and remove component + revert.
    let ent = EntityDoc::new("temp_prop", "Temp Prop");
    proj.ws
        .entity_add("human", None, ent, Some("add temp prop"))
        .expect("add temp prop");
    let mesh_val = json!({ "asset": "builtin:box", "color": "#38bdf8" });
    proj.ws
        .entity_set_component("human", None, "temp_prop", "mesh", mesh_val, None)
        .expect("add mesh component");
    assert!(
        proj.ws
            .read_scene(None)
            .expect("scene with mesh")
            .entity("temp_prop")
            .expect("temp_prop")
            .components
            .contains_key("mesh")
    );
    let rem_out = proj
        .ws
        .entity_remove_component("human", None, "temp_prop", "mesh", Some("remove mesh"))
        .expect("remove mesh component");
    assert!(
        !proj
            .ws
            .read_scene(None)
            .expect("scene without mesh")
            .entity("temp_prop")
            .expect("temp_prop")
            .components
            .contains_key("mesh")
    );
    proj.ws
        .revert("human", &rem_out.revision_id)
        .expect("revert remove mesh");
    assert!(
        proj.ws
            .read_scene(None)
            .expect("scene mesh restored")
            .entity("temp_prop")
            .expect("temp_prop")
            .components
            .contains_key("mesh")
    );
}

#[test]
fn rename_asset_updates_scenes_prefabs_and_commits_revision() {
    let mut proj = TempProject::create("rename_asset");
    let old_rel = "assets/textures/panel_old.png";
    let new_rel = "assets/textures/panel_new.png";
    proj.ws
        .write_binary_asset(old_rel, b"\x89PNG\r\n\x1a\n", "human", "seed texture")
        .expect("write old asset");

    // Reference in active scene and in a prefab.
    let patch = json!([
        { "op": "add", "path": "/assets/panel_tex", "value": { "kind": "texture", "path": old_rel } }
    ]);
    proj.ws
        .apply_scene_patch("human", None, &patch, "declare panel texture", false)
        .expect("patch scene asset");

    let prefab_rel = "prefabs/panel.prefab.json";
    let mut prefab_assets = BTreeMap::new();
    prefab_assets.insert(
        "panel_tex".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: old_rel.to_string(),
        },
    );
    let prefab = PrefabDocument {
        schema_version: SCHEMA_VERSION,
        id: "panel".to_string(),
        name: "Panel".to_string(),
        description: None,
        assets: prefab_assets,
        entities: vec![EntityDoc::new("panel_root", "Panel")],
    };
    proj.ws
        .write_prefab(prefab_rel, &prefab, "human", "write panel prefab")
        .expect("write prefab");

    let report = proj
        .ws
        .rename_asset("human", old_rel, new_rel)
        .expect("rename asset");
    assert_eq!(report.old_path, old_rel);
    assert_eq!(report.new_path, new_rel);
    assert!(!proj.dir.join(old_rel).exists());
    assert!(proj.dir.join(new_rel).is_file());
    assert_eq!(report.updated_scenes.len(), 1);
    assert_eq!(report.updated_prefabs, vec![prefab_rel.to_string()]);

    let scene = proj.ws.read_scene(None).expect("read renamed scene");
    assert_eq!(scene.assets["panel_tex"].path, new_rel);
    let prefab_after = proj
        .ws
        .read_prefab(prefab_rel)
        .expect("read renamed prefab");
    assert_eq!(prefab_after.assets["panel_tex"].path, new_rel);

    let activity = proj.ws.activity(5, None).expect("activity");
    assert_eq!(activity[0].action, "asset_rename");
    assert_eq!(activity[0].revision_id, report.revision_id);
}
