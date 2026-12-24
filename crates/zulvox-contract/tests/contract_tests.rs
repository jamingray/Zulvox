use serde_json::json;
use zulvox_contract::{
    ProjectTemplate, apply_scene_patch, generate_template, parse_manifest_json, parse_scene_json,
    render_for_ai_markdown, search_explain,
};

#[test]
fn all_templates_roundtrip_strict_json() {
    for tpl_name in ProjectTemplate::all() {
        let tpl = ProjectTemplate::parse(tpl_name).expect("valid template");
        let generated = generate_template(tpl, "Roundtrip Test");
        let manifest_json =
            serde_json::to_string_pretty(&generated.manifest).expect("serialize manifest");
        let parsed_manifest = parse_manifest_json(&manifest_json).expect("parse manifest");
        assert_eq!(parsed_manifest, generated.manifest);

        let scene_json = generated
            .scene
            .to_canonical_json()
            .expect("serialize scene");
        let parsed_scene = parse_scene_json(&scene_json).expect("parse scene");
        assert_eq!(parsed_scene, generated.scene);
    }
}

#[test]
fn unknown_fields_and_components_are_rejected() {
    let bad_manifest =
        r#"{"schemaVersion":1,"name":"x","kind":"3d","startupScene":"s.json","bogus":123}"#;
    assert!(parse_manifest_json(bad_manifest).is_err());

    let bad_component = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d" },
        "entities": [{ "id": "e1", "name": "E1", "components": { "notARealComponent": {} } }]
    }"#;
    assert!(parse_scene_json(bad_component).is_err());

    let bad_field = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d" },
        "entities": [{
            "id": "e1", "name": "E1",
            "components": { "spawn": { "for": "player", "extra": true } }
        }]
    }"#;
    assert!(parse_scene_json(bad_field).is_err());
}

#[test]
fn patch_and_inverse_patch_are_reversible() {
    let generated = generate_template(ProjectTemplate::ThreeDStarter, "Patch Test");
    let ops = json!([
        { "op": "replace", "path": "/meta/name", "value": "Renamed Scene" },
        { "op": "replace", "path": "/entities/3/transform/position/1", "value": 4.5 }
    ]);

    let outcome = apply_scene_patch(&generated.scene, &ops).expect("patch applies");
    assert_eq!(outcome.scene.meta.name, "Renamed Scene");
    assert_eq!(outcome.scene.entities[3].transform.position[1], 4.5);

    let reverted =
        apply_scene_patch(&outcome.scene, &outcome.inverse_patch).expect("inverse applies");
    assert_eq!(reverted.scene, generated.scene);
}

#[test]
fn invalid_patch_fails_atomically() {
    let generated = generate_template(ProjectTemplate::TwoDStarter, "Bad Patch");
    let ops = json!([
        { "op": "add", "path": "/meta/unknownField", "value": 42 }
    ]);
    assert!(apply_scene_patch(&generated.scene, &ops).is_err());
}

#[test]
fn explain_and_docgen_are_deterministic() {
    assert!(!search_explain("collider").is_empty());
    assert!(!search_explain("primary-camera").is_empty());
    let a = render_for_ai_markdown();
    let b = render_for_ai_markdown();
    assert_eq!(a, b);
    assert!(a.contains("## Scene Components"));
    assert!(a.contains("## Validation Rule Codes"));
}

#[test]
fn m5_components_roundtrip_and_rules_registered() {
    use zulvox_contract::{Component, TerrainOp, find_rule, list_components};

    let scene_json = r##"{
        "schemaVersion": 1,
        "meta": { "name": "M5 Schema", "space": "3d" },
        "entities": [
            {
                "id": "hero",
                "name": "Hero",
                "components": {
                    "animator": {},
                    "navAgent": { "mode": "patrol", "waypoints": [[0,0,0],[2,0,2]] },
                    "vfx": { "preset": "sparks" }
                }
            },
            {
                "id": "ground",
                "name": "Ground",
                "components": {
                    "terrain": {
                        "width": 17,
                        "depth": 17,
                        "size": [16, 16],
                        "ops": [
                            { "op": "fbm", "octaves": 4, "frequency": 0.1, "amplitude": 1.0, "lacunarity": 2.0, "gain": 0.5 },
                            { "op": "raise-lower", "x": 0, "z": 0, "radius": 3, "delta": 1.5, "falloff": 2.0 },
                            { "op": "flatten", "x": 1, "z": 2, "radius": 4, "targetHeight": 0.5, "blend": 0.8 },
                            { "op": "smooth", "iterations": 2, "x": 0, "z": 0, "radius": 6 },
                            { "op": "path-carve", "points": [[0,0],[4,4]], "width": 2.0, "targetHeight": 0.25, "blend": 0.5 },
                            { "op": "terrace", "steps": 4, "blend": 0.3 },
                            { "op": "clamp", "min": -2.0, "max": 5.0 }
                        ]
                    }
                }
            }
        ]
    }"##;

    let doc = parse_scene_json(scene_json).expect("valid M5 scene");
    let hero = &doc.entities[0];
    match hero.components.0.get("animator").unwrap() {
        Component::Animator(a) => {
            assert_eq!(a.clip, "idle");
            assert!(a.playing && a.looped && a.auto_locomotion);
            assert_eq!(a.speed, 1.0);
            assert_eq!(a.blend_s, 0.15);
        }
        other => panic!("unexpected component: {other:?}"),
    }
    match hero.components.0.get("navAgent").unwrap() {
        Component::NavAgent(n) => {
            assert_eq!(n.speed, 3.5);
            assert_eq!(n.radius, 0.45);
            assert_eq!(n.stop_distance, 0.6);
            assert!(n.loop_patrol);
        }
        other => panic!("unexpected component: {other:?}"),
    }
    match hero.components.0.get("vfx").unwrap() {
        Component::Vfx(v) => {
            assert_eq!(v.rate, 12.0);
            assert_eq!(v.lifetime_s, [0.5, 1.2]);
            assert_eq!(v.speed, [0.8, 2.2]);
            assert_eq!(v.size, [0.18, 0.04]);
            assert_eq!(v.gravity, -2.0);
            assert_eq!(v.spread_deg, 35.0);
            assert_eq!(v.color_start, "#fde047");
            assert_eq!(v.color_end, "#f9731600");
            assert_eq!(v.max_particles, 128);
            assert!(v.looped && v.playing);
        }
        other => panic!("unexpected component: {other:?}"),
    }
    match doc.entities[1].components.0.get("terrain").unwrap() {
        Component::Terrain(t) => {
            assert_eq!(t.height_scale, 1.0);
            assert!(
                matches!(t.ops[2], TerrainOp::Flatten { target_height, .. } if target_height == 0.5)
            );
            assert!(matches!(
                t.ops[4],
                TerrainOp::PathCarve {
                    target_height: Some(0.25),
                    ..
                }
            ));
        }
        other => panic!("unexpected component: {other:?}"),
    }

    let roundtrip = parse_scene_json(&doc.to_canonical_json().unwrap()).unwrap();
    assert_eq!(roundtrip, doc);

    // Unknown / snake_case field rejection
    let bad_flatten = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d" },
        "entities": [{ "id": "t", "name": "T", "components": { "terrain": {
            "width": 5, "depth": 5, "size": [4,4],
            "ops": [{ "op": "flatten", "x": 0, "z": 0, "radius": 1, "target_height": 0.5, "blend": 1.0 }]
        }}}]
    }"#;
    assert!(parse_scene_json(bad_flatten).is_err());

    for code in [
        "terrain-invalid",
        "nav-agent-invalid",
        "animator-invalid",
        "vfx-invalid",
        "feel-jump-unreachable",
    ] {
        assert_eq!(find_rule(code).expect(code).since, "0.5.0");
    }
    for name in ["animator", "navAgent", "terrain", "vfx"] {
        assert!(list_components().iter().any(|c| c.name == name));
    }
}

#[test]
fn m7_mesh_shader_and_entity_prefab_backwards_compat_roundtrip() {
    use zulvox_contract::Component;

    // Legacy scene JSON without shader / shaderParams / prefab must deserialize cleanly.
    let legacy = r##"{
        "schemaVersion": 1,
        "meta": { "name": "Legacy", "space": "3d" },
        "entities": [{
            "id": "cube",
            "name": "Cube",
            "components": {
                "mesh": { "asset": "builtin:box", "color": "#ffffff" }
            }
        }]
    }"##;
    let doc = parse_scene_json(legacy).expect("legacy scene parses");
    assert_eq!(doc.entities[0].prefab, None);
    let serialized = doc.to_canonical_json().expect("serialize legacy");
    assert!(!serialized.contains("\"shader\""));
    assert!(!serialized.contains("\"shaderParams\""));
    assert!(!serialized.contains("\"prefab\""));

    // New fields roundtrip accurately.
    let modern = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Modern", "space": "3d" },
        "entities": [{
            "id": "orb",
            "name": "Orb",
            "prefab": "prefabs/orb.prefab.json",
            "components": {
                "mesh": {
                    "asset": "builtin:sphere",
                    "shader": "shaders/crystal.wgsl",
                    "shaderParams": {
                        "p0": [0.2, 0.8, 1.0, 1.0],
                        "glow": [2.0, 0.0, 0.0, 0.0]
                    }
                }
            }
        }]
    }"#;
    let doc = parse_scene_json(modern).expect("modern scene parses");
    assert_eq!(
        doc.entities[0].prefab.as_deref(),
        Some("prefabs/orb.prefab.json")
    );
    match doc.entities[0].components.get("mesh").unwrap() {
        Component::Mesh(m) => {
            assert_eq!(m.shader.as_deref(), Some("shaders/crystal.wgsl"));
            assert_eq!(m.shader_params.len(), 2);
            assert_eq!(m.shader_params["p0"], [0.2, 0.8, 1.0, 1.0]);
        }
        other => panic!("unexpected component: {other:?}"),
    }
    let rt = parse_scene_json(&doc.to_canonical_json().unwrap()).unwrap();
    assert_eq!(rt, doc);
}

#[test]
fn m7_shader_packing_composition_and_templates() {
    use std::collections::BTreeMap;
    use zulvox_contract::{
        compose_custom_pbr_wgsl, list_shader_templates, pack_shader_params,
        render_shader_wgsl_docs, shader_template_source,
    };

    let mut params = BTreeMap::new();
    params.insert("p2".to_string(), [2.0, 2.0, 2.0, 2.0]);
    params.insert("p0".to_string(), [0.0, 0.0, 0.0, 1.0]);
    params.insert("zeta".to_string(), [9.0, 9.0, 9.0, 9.0]);
    params.insert("alpha".to_string(), [1.0, 1.0, 1.0, 1.0]);
    params.insert("mid".to_string(), [5.0, 5.0, 5.0, 5.0]);
    let packed = pack_shader_params(&params);
    assert_eq!(packed[0], [0.0, 0.0, 0.0, 1.0]); // explicit p0
    assert_eq!(packed[1], [1.0, 1.0, 1.0, 1.0]); // sorted extra "alpha"
    assert_eq!(packed[2], [2.0, 2.0, 2.0, 2.0]); // explicit p2
    assert_eq!(packed[3], [5.0, 5.0, 5.0, 5.0]); // sorted extra "mid" ("zeta" overflows)

    let forbidden = [
        "@compute",
        "@vertex",
        "@fragment",
        "@group",
        "@binding",
        "var<storage",
        "var<uniform",
        "var<workgroup",
        "texture_storage_",
        "atomic<",
        "loop {",
    ];
    let templates = list_shader_templates();
    assert_eq!(templates.len(), 4);
    for meta in templates {
        let src = shader_template_source(meta.name).expect("template source exists");
        assert!(src.contains("fn shade_surface(in: SurfaceInput) -> vec4<f32>"));
        for bad in forbidden {
            assert!(
                !src.contains(bad),
                "template '{}' contains forbidden token '{bad}'",
                meta.name
            );
        }
        let composed = compose_custom_pbr_wgsl(src);
        assert!(composed.contains("time_params: vec4<f32>"));
        assert!(composed.contains("custom_params: array<vec4<f32>, 4>"));
        assert!(composed.contains("emissive_factor: vec4<f32>"));
        assert!(composed.contains("map_flags: vec4<f32>"));
        assert!(composed.contains("struct ShadowUniforms"));
        assert!(composed.contains("aces_tonemap"));
        assert!(composed.contains("light_view_proj: mat4x4<f32>"));
        assert!(composed.contains("shadow_params: vec4<f32>"));
        assert!(composed.contains("shadow_extra: vec4<f32>"));
        assert!(composed.contains("@group(2) @binding(6)"));
        assert!(composed.contains("@group(3) @binding(0)"));
        assert!(composed.contains("var t_shadow_array: texture_depth_2d_array;"));
        assert!(composed.contains("var s_shadow: sampler_comparison;"));
        assert!(composed.contains("@group(3) @binding(2)"));
        assert!(composed.contains("var<uniform> shadow_u: ShadowUniforms;"));
        assert!(composed.contains("ibl_params: vec4<f32>"));
        assert!(composed.contains("@group(3) @binding(3)"));
        assert!(composed.contains("var t_ibl_irradiance: texture_cube<f32>;"));
        assert!(composed.contains("@group(3) @binding(4)"));
        assert!(composed.contains("var t_ibl_prefilter: texture_cube<f32>;"));
        assert!(composed.contains("@group(3) @binding(5)"));
        assert!(composed.contains("var t_brdf_lut: texture_2d<f32>;"));
        assert!(composed.contains("@group(3) @binding(6)"));
        assert!(composed.contains("var s_ibl: sampler;"));
        assert!(composed.contains("fn rotate_ibl_dir("));
        assert!(composed.contains("fn fresnel_schlick_roughness("));
        assert!(composed.contains("textureSampleCompareLevel("));
        assert!(composed.contains("fn sample_shadow_layer_pcf("));
        assert!(composed.contains("fn sample_csm_shadow("));
        assert!(composed.contains("fn oct_encode("));
        assert!(composed.contains("fn shade_custom_internal("));
        assert!(composed.contains("fn fs_main_hdr("));
        assert!(composed.contains("frame.shadow_extra.z <= 0.5"));
    }

    let docs = render_shader_wgsl_docs();
    assert!(docs.contains("SurfaceInput"));
    assert!(docs.contains("crystal_pulse"));
    assert!(docs.contains("832 bytes"));
    assert!(docs.contains("ibl_params"));
    assert!(docs.contains("t_ibl_irradiance"));
}

#[test]
fn m7_prefab_instantiation_transforms_remaps_and_overrides() {
    use std::collections::BTreeMap;
    use zulvox_contract::{Component, instantiate_prefab, parse_prefab_json};

    let raw = r##"{
        "schemaVersion": 1,
        "id": "turret",
        "name": "Turret Prefab",
        "entities": [
            {
                "id": "base",
                "name": "Base",
                "transform": { "position": [0, 0, 0] },
                "components": {
                    "mesh": { "asset": "builtin:cylinder", "color": "#444444" }
                }
            },
            {
                "id": "sensor",
                "name": "Sensor",
                "parent": "base",
                "transform": { "position": [2, 1, 0] },
                "components": {
                    "mesh": { "asset": "builtin:box", "color": "#00ff00" },
                    "navAgent": { "mode": "chase", "target": "base" },
                    "camera": { "kind": "follow", "target": "base" }
                }
            }
        ]
    }"##;
    let prefab = parse_prefab_json(raw).expect("valid prefab");

    // 90 deg rotation around +Y maps +X to -Z.
    let half = std::f32::consts::FRAC_PI_4;
    let rot_y_90 = [0.0, half.sin(), 0.0, half.cos()];
    let mut overrides = BTreeMap::new();
    overrides.insert("name".to_string(), json!("Custom Turret"));
    overrides.insert("color".to_string(), json!("#ff0000"));
    overrides.insert(
        "sensor.mesh".to_string(),
        json!({ "color": "#0088ff", "castShadow": false }),
    );
    overrides.insert(
        "sensor.navAgent".to_string(),
        json!({ "speed": 99.0, "unknownField": true }),
    );

    let inst = instantiate_prefab(
        &prefab,
        "turret_01",
        [10.0, 2.0, 5.0],
        Some(rot_y_90),
        Some([2.0, 3.0, 1.0]),
        Some(&overrides),
        Some("prefabs/turret.prefab.json"),
    );

    assert_eq!(inst.entities.len(), 2);
    let root = &inst.entities[0];
    let child = &inst.entities[1];

    assert_eq!(root.id, "turret_01");
    assert_eq!(root.name, "Custom Turret");
    assert_eq!(root.prefab.as_deref(), Some("prefabs/turret.prefab.json"));
    assert_eq!(root.transform.position, [10.0, 2.0, 5.0]);
    assert_eq!(root.transform.scale, [2.0, 3.0, 1.0]);
    match root.components.get("mesh").unwrap() {
        Component::Mesh(m) => assert_eq!(m.color.as_deref(), Some("#ff0000")),
        other => panic!("unexpected component: {other:?}"),
    }

    assert_eq!(child.id, "turret_01__sensor");
    assert_eq!(child.parent.as_deref(), Some("turret_01"));
    assert_eq!(child.prefab.as_deref(), Some("prefabs/turret.prefab.json"));
    // Local offset [2, 1, 0] scaled by [2, 3, 1] -> [4, 3, 0], rotated +90 deg Y -> [0, 3, -4], translated -> [10, 5, 1].
    assert!((child.transform.position[0] - 10.0).abs() < 1e-4);
    assert!((child.transform.position[1] - 5.0).abs() < 1e-4);
    assert!((child.transform.position[2] - 1.0).abs() < 1e-4);
    match child.components.get("mesh").unwrap() {
        Component::Mesh(m) => {
            assert_eq!(m.color.as_deref(), Some("#0088ff"));
            assert!(!m.cast_shadow);
        }
        other => panic!("unexpected component: {other:?}"),
    }
    match child.components.get("navAgent").unwrap() {
        Component::NavAgent(n) => {
            assert_eq!(n.target.as_deref(), Some("turret_01"));
            // Invalid override with unknown field fell back safely.
            assert_eq!(n.speed, 3.5);
        }
        other => panic!("unexpected component: {other:?}"),
    }
    match child.components.get("camera").unwrap() {
        Component::Camera(c) => assert_eq!(c.target.as_deref(), Some("turret_01")),
        other => panic!("unexpected component: {other:?}"),
    }
}

#[test]
fn m7_persistence_checksum_settings_strings_and_rules() {
    use std::collections::BTreeMap;
    use zulvox_contract::{
        PresentMode, RuleSeverity, SCHEMA_VERSION, SaveSlotDocument, SettingsDocument,
        StringsCatalog, find_rule, resolve_string,
    };

    let mut data = BTreeMap::new();
    data.insert("score".to_string(), json!(42));
    let mut save = SaveSlotDocument {
        schema_version: SCHEMA_VERSION,
        slot: "slot_1".to_string(),
        scene: "scenes/main.scene.json".to_string(),
        tick: 120,
        seed: 7,
        timestamp_unix_s: 1_700_000_000,
        goals_reached: vec!["finish".to_string()],
        player_position: Some([1.0, 2.0, 3.0]),
        data,
        state_digest: Some("abc123".to_string()),
        checksum: String::new(),
    };
    assert!(!save.verify_checksum());
    save.checksum = save.compute_checksum();
    assert_eq!(save.checksum.len(), 64);
    assert!(save.verify_checksum());

    save.tick += 1;
    assert!(!save.verify_checksum());

    let settings = SettingsDocument::default();
    assert_eq!(settings.audio_master, 1.0);
    assert!(!settings.audio_muted);
    assert_eq!(settings.present_mode, PresentMode::Mailbox);
    assert_eq!(settings.fps_cap, None);
    assert_eq!(settings.width, 1280);
    assert_eq!(settings.height, 720);
    assert_eq!(settings.locale, "en");

    let mut fr_entries = BTreeMap::new();
    fr_entries.insert("hud.play".to_string(), "Jouer".to_string());
    let fr = StringsCatalog {
        schema_version: SCHEMA_VERSION,
        locale: "fr".to_string(),
        entries: fr_entries,
    };
    let mut en_entries = BTreeMap::new();
    en_entries.insert("hud.play".to_string(), "Play".to_string());
    en_entries.insert("hud.quit".to_string(), "Quit".to_string());
    let en = StringsCatalog {
        schema_version: SCHEMA_VERSION,
        locale: "en".to_string(),
        entries: en_entries,
    };
    let mut scene_strings = BTreeMap::new();
    scene_strings.insert("hud.quit".to_string(), "Scene Quit".to_string());
    scene_strings.insert("hud.scene".to_string(), "Scene Only".to_string());

    assert_eq!(
        resolve_string("hud.play", Some(&fr), Some(&en), &scene_strings),
        "Jouer"
    );
    assert_eq!(
        resolve_string("hud.quit", Some(&fr), Some(&en), &scene_strings),
        "Quit"
    );
    assert_eq!(
        resolve_string("hud.scene", Some(&fr), Some(&en), &scene_strings),
        "Scene Only"
    );
    assert_eq!(
        resolve_string("hud.missing", Some(&fr), Some(&en), &scene_strings),
        "hud.missing"
    );

    let expected_rules = [
        ("shader-invalid", RuleSeverity::Error),
        ("shader-sandbox-violation", RuleSeverity::Error),
        ("prefab-missing", RuleSeverity::Error),
        ("prefab-cycle", RuleSeverity::Error),
        ("strings-missing-locale-key", RuleSeverity::Warning),
    ];
    for (code, sev) in expected_rules {
        let meta = find_rule(code).expect(code);
        assert_eq!(meta.since, "0.7.0");
        assert_eq!(meta.severity, sev);
    }
}

#[test]
fn m9_contract_freeze_snapshot_is_deterministic_and_complete() {
    use zulvox_contract::{
        CONTRACT_FROZEN_VERSION, MCP_PROTOCOL_VERSION, build_contract_freeze_snapshot,
        contract_freeze_sha256,
    };

    let snap_a = build_contract_freeze_snapshot();
    let snap_b = build_contract_freeze_snapshot();
    assert_eq!(snap_a, snap_b);
    assert_eq!(snap_a.contract_version, CONTRACT_FROZEN_VERSION);
    assert_eq!(snap_a.contract_version, "3.4.0");
    assert_eq!(snap_a.mcp_protocol_version, MCP_PROTOCOL_VERSION);
    assert_eq!(snap_a.mcp_protocol_version, "2025-03-26");
    assert_eq!(snap_a.contract_sha256.len(), 64);
    assert!(
        snap_a
            .contract_sha256
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    );
    assert_eq!(snap_a.contract_sha256, contract_freeze_sha256());

    let expected_schemas = [
        "AssetGenHooksConfig",
        "BehaviorTreeDocument",
        "DialogueDocument",
        "FontDocument",
        "ItemDatabaseDocument",
        "MaterialDocument",
        "PrefabDocument",
        "ProjectManifest",
        "SaveSlotDocument",
        "SceneDocument",
        "SettingsDocument",
        "SpriteSheetDocument",
        "StringsCatalog",
        "UiDocument",
    ];
    assert_eq!(snap_a.schemas.len(), expected_schemas.len());
    for name in expected_schemas {
        assert!(
            snap_a.schemas.contains_key(name),
            "missing frozen schema '{name}'"
        );
    }
}

#[test]
fn m9_asset_gen_hooks_defaults_and_rule() {
    use zulvox_contract::{
        AssetGenHooksConfig, DEFAULT_PROCGEN_PROVIDER_ID, RuleSeverity, SCHEMA_VERSION, find_rule,
    };

    assert_eq!(DEFAULT_PROCGEN_PROVIDER_ID, "procgen-local");

    let cfg = AssetGenHooksConfig::default();
    assert_eq!(cfg.schema_version, SCHEMA_VERSION);
    assert!(!cfg.enabled);
    assert!(!cfg.allow_external_commands);
    assert!(cfg.providers.is_empty());

    let encoded = serde_json::to_string_pretty(&cfg).expect("serialize asset-gen config");
    let decoded: AssetGenHooksConfig =
        serde_json::from_str(&encoded).expect("deserialize asset-gen config");
    assert_eq!(decoded, cfg);

    let rule = find_rule("asset-gen-disabled").expect("asset-gen-disabled rule exists");
    assert_eq!(rule.severity, RuleSeverity::Error);
    assert_eq!(rule.since, "1.0.0");
}

#[test]
fn v11_shadow_and_postfx_config_defaults_roundtrip_and_backwards_compat() {
    use zulvox_contract::{BloomConfig, PostFxConfig, ShadowConfig};

    // Legacy v1.0.0 scene omitting shadows and postFx parses cleanly and omits them when serialized.
    let legacy = r##"{
        "schemaVersion": 1,
        "meta": {
            "name": "Legacy Env",
            "space": "3d",
            "environment": { "skyColor": "#101820" }
        },
        "entities": []
    }"##;
    let doc = parse_scene_json(legacy).expect("legacy scene parses");
    let env = doc.meta.environment.as_ref().expect("env present");
    assert_eq!(env.shadows, None);
    assert_eq!(env.post_fx, None);
    let encoded_legacy = doc.to_canonical_json().expect("serialize legacy");
    assert!(!encoded_legacy.contains("\"shadows\""));
    assert!(!encoded_legacy.contains("\"postFx\""));

    // Defaults match contract specification.
    let shadows = ShadowConfig::default();
    assert!(shadows.enabled);
    assert_eq!(shadows.resolution, 2048);
    assert_eq!(shadows.ortho_extent, 28.0);
    assert_eq!(shadows.bias, 0.0018);
    assert_eq!(shadows.normal_bias, 0.035);
    assert_eq!(shadows.softness, 1.25);
    assert_eq!(shadows.strength, 0.85);

    let bloom = BloomConfig::default();
    assert!(bloom.enabled);
    assert_eq!(bloom.threshold, 1.0);
    assert_eq!(bloom.knee, 0.5);
    assert_eq!(bloom.intensity, 0.38);
    assert_eq!(bloom.radius, 1.5);

    let post_fx = PostFxConfig::default();
    assert!(post_fx.enabled);
    assert_eq!(post_fx.exposure, 1.05);
    assert_eq!(post_fx.bloom, None);
    assert_eq!(post_fx.vignette, 0.18);
    assert_eq!(post_fx.saturation, 1.04);
    assert_eq!(post_fx.contrast, 1.0);
    assert_eq!(post_fx.chromatic_aberration, 0.0);

    // Partial JSON objects fill defaults cleanly and reject unknown fields.
    let partial = r#"{
        "schemaVersion": 1,
        "meta": {
            "name": "Partial V11",
            "space": "3d",
            "environment": {
                "shadows": { "resolution": 1024 },
                "postFx": { "bloom": { "intensity": 0.5 } }
            }
        },
        "entities": []
    }"#;
    let parsed = parse_scene_json(partial).expect("partial v1.1 scene parses");
    let env = parsed.meta.environment.as_ref().unwrap();
    let sh = env.shadows.as_ref().unwrap();
    assert!(sh.enabled);
    assert_eq!(sh.resolution, 1024);
    assert_eq!(sh.ortho_extent, 28.0);
    let pf = env.post_fx.as_ref().unwrap();
    assert!(pf.enabled);
    assert_eq!(pf.exposure, 1.05);
    let bl = pf.bloom.as_ref().unwrap();
    assert!(bl.enabled);
    assert_eq!(bl.intensity, 0.5);
    assert_eq!(bl.threshold, 1.0);

    let rt = parse_scene_json(&parsed.to_canonical_json().unwrap()).unwrap();
    assert_eq!(rt, parsed);

    let unknown_shadow_field = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d", "environment": { "shadows": { "extra": 1 } } },
        "entities": []
    }"#;
    assert!(parse_scene_json(unknown_shadow_field).is_err());

    let unknown_postfx_field = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d", "environment": { "postFx": { "bloom": { "bad": true } } } },
        "entities": []
    }"#;
    assert!(parse_scene_json(unknown_postfx_field).is_err());
}

#[test]
fn v11_shadow_and_postfx_rules_registered() {
    use zulvox_contract::{RuleSeverity, find_rule};

    for code in ["shadow-config-invalid", "postfx-config-invalid"] {
        let meta = find_rule(code).expect(code);
        assert_eq!(meta.severity, RuleSeverity::Error);
        assert_eq!(meta.since, "1.1.0");
    }

    let docs = render_for_ai_markdown();
    assert!(docs.contains("environment.shadows"));
    assert!(docs.contains("environment.postFx"));
    assert!(docs.contains("shadow-config-invalid"));
    assert!(docs.contains("postfx-config-invalid"));
}

#[test]
fn v12_csm_ssao_ssr_pbr_defaults_roundtrip_and_backwards_compat() {
    use zulvox_contract::{
        Component, PostFxConfig, RuleSeverity, ShadowConfig, SsaoConfig, SsrConfig, all_rules,
        find_rule,
    };

    // Legacy v1.1.0 scene omitting CSM fields, ssao, ssr, and mesh PBR fields parses with defaults
    // and omits optional None fields on re-serialization.
    let v11_scene = r##"{
        "schemaVersion": 1,
        "meta": {
            "name": "Legacy V11",
            "space": "3d",
            "environment": {
                "shadows": { "resolution": 1024 },
                "postFx": { "exposure": 1.2 }
            }
        },
        "entities": [{
            "id": "cube",
            "name": "Cube",
            "components": {
                "mesh": { "asset": "builtin:box", "color": "#cccccc" }
            }
        }]
    }"##;
    let doc = parse_scene_json(v11_scene).expect("v1.1 scene parses under v1.2");
    let env = doc.meta.environment.as_ref().unwrap();
    let sh = env.shadows.as_ref().unwrap();
    assert_eq!(sh.cascades, 3);
    assert_eq!(sh.cascade_lambda, 0.65);
    assert_eq!(sh.max_distance, 70.0);
    let pf = env.post_fx.as_ref().unwrap();
    assert_eq!(pf.ssao, None);
    assert_eq!(pf.ssr, None);
    let encoded_v11 = doc.to_canonical_json().unwrap();
    assert!(!encoded_v11.contains("\"ssao\""));
    assert!(!encoded_v11.contains("\"ssr\""));
    assert!(!encoded_v11.contains("\"albedoMap\""));
    assert!(!encoded_v11.contains("\"emissiveStrength\""));

    let shadows = ShadowConfig::default();
    assert_eq!(shadows.cascades, 3);
    assert_eq!(shadows.cascade_lambda, 0.65);
    assert_eq!(shadows.max_distance, 70.0);

    let ssao = SsaoConfig::default();
    assert!(ssao.enabled);
    assert_eq!(ssao.radius, 0.75);
    assert_eq!(ssao.bias, 0.03);
    assert_eq!(ssao.intensity, 1.0);
    assert_eq!(ssao.samples, 16);

    let ssr = SsrConfig::default();
    assert!(ssr.enabled);
    assert_eq!(ssr.max_steps, 32);
    assert_eq!(ssr.max_distance, 24.0);
    assert_eq!(ssr.thickness, 0.35);
    assert_eq!(ssr.max_roughness, 0.55);
    assert_eq!(ssr.intensity, 0.65);

    let post_fx = PostFxConfig::default();
    assert_eq!(post_fx.ssao, None);
    assert_eq!(post_fx.ssr, None);

    // Full v1.2.0 roundtrip with CSM, SSAO, SSR, and PBR mesh maps/scalars/emissive.
    let modern_v12 = r##"{
        "schemaVersion": 1,
        "meta": {
            "name": "Modern V12",
            "space": "3d",
            "environment": {
                "shadows": { "cascades": 2, "cascadeLambda": 0.5, "maxDistance": 90.0 },
                "postFx": {
                    "ssao": { "samples": 24 },
                    "ssr": { "maxSteps": 48, "maxRoughness": 0.4 }
                }
            }
        },
        "assets": {
            "tex_a": { "kind": "texture", "path": "assets/albedo.png" },
            "tex_n": { "kind": "texture", "path": "assets/normal.png" },
            "tex_mr": { "kind": "texture", "path": "assets/mr.png" },
            "tex_e": { "kind": "texture", "path": "assets/emissive.png" },
            "tex_ao": { "kind": "texture", "path": "assets/ao.png" }
        },
        "entities": [{
            "id": "statue",
            "name": "Statue",
            "components": {
                "mesh": {
                    "asset": "builtin:sphere",
                    "albedoMap": "tex_a",
                    "normalMap": "tex_n",
                    "metallicRoughnessMap": "tex_mr",
                    "emissiveMap": "tex_e",
                    "aoMap": "tex_ao",
                    "metallic": 0.8,
                    "roughness": 0.25,
                    "normalScale": 1.2,
                    "emissive": "#ff8822",
                    "emissiveStrength": 2.5
                }
            }
        }]
    }"##;
    let parsed = parse_scene_json(modern_v12).expect("v1.2 scene parses");
    let env = parsed.meta.environment.as_ref().unwrap();
    let sh = env.shadows.as_ref().unwrap();
    assert_eq!(sh.cascades, 2);
    assert_eq!(sh.cascade_lambda, 0.5);
    assert_eq!(sh.max_distance, 90.0);
    let ssao = env.post_fx.as_ref().unwrap().ssao.as_ref().unwrap();
    assert!(ssao.enabled);
    assert_eq!(ssao.samples, 24);
    assert_eq!(ssao.radius, 0.75);
    let ssr = env.post_fx.as_ref().unwrap().ssr.as_ref().unwrap();
    assert!(ssr.enabled);
    assert_eq!(ssr.max_steps, 48);
    assert_eq!(ssr.max_roughness, 0.4);
    assert_eq!(ssr.max_distance, 24.0);
    match parsed.entities[0].components.get("mesh").unwrap() {
        Component::Mesh(m) => {
            assert_eq!(m.albedo_map.as_deref(), Some("tex_a"));
            assert_eq!(m.normal_map.as_deref(), Some("tex_n"));
            assert_eq!(m.metallic_roughness_map.as_deref(), Some("tex_mr"));
            assert_eq!(m.emissive_map.as_deref(), Some("tex_e"));
            assert_eq!(m.ao_map.as_deref(), Some("tex_ao"));
            assert_eq!(m.metallic, Some(0.8));
            assert_eq!(m.roughness, Some(0.25));
            assert_eq!(m.normal_scale, Some(1.2));
            assert_eq!(m.emissive.as_deref(), Some("#ff8822"));
            assert_eq!(m.emissive_strength, Some(2.5));
        }
        other => panic!("unexpected component: {other:?}"),
    }
    let rt = parse_scene_json(&parsed.to_canonical_json().unwrap()).unwrap();
    assert_eq!(rt, parsed);

    let rule = find_rule("pbr-material-invalid").expect("pbr-material-invalid registered");
    assert_eq!(rule.severity, RuleSeverity::Error);
    assert_eq!(rule.since, "1.2.0");
    assert_eq!(all_rules().len(), 108);

    let docs = render_for_ai_markdown();
    assert!(docs.contains("v1.2.0"));
    assert!(docs.contains("pbr-material-invalid"));
    assert!(docs.contains("albedoMap"));
    assert!(docs.contains("environment.postFx.ssao"));
    assert!(docs.contains("environment.postFx.ssr"));
}

#[test]
fn v13_ibl_dof_motion_blur_defaults_roundtrip_and_backwards_compat() {
    use zulvox_contract::{
        DofConfig, IblConfig, IblPreset, MotionBlurConfig, PostFxConfig, RuleSeverity, all_rules,
        find_rule,
    };

    // Legacy v1.2.0 scene omitting ibl, dof, and motionBlur parses cleanly and omits None fields.
    let v12_scene = r##"{
        "schemaVersion": 1,
        "meta": {
            "name": "Legacy V12",
            "space": "3d",
            "environment": {
                "shadows": { "cascades": 3 },
                "postFx": {
                    "exposure": 1.1,
                    "ssao": { "samples": 16 },
                    "ssr": { "maxSteps": 32 }
                }
            }
        },
        "entities": []
    }"##;
    let doc = parse_scene_json(v12_scene).expect("v1.2 scene parses under v1.3");
    let env = doc.meta.environment.as_ref().unwrap();
    assert_eq!(env.ibl, None);
    let pf = env.post_fx.as_ref().unwrap();
    assert_eq!(pf.dof, None);
    assert_eq!(pf.motion_blur, None);
    let encoded_v12 = doc.to_canonical_json().unwrap();
    assert!(!encoded_v12.contains("\"ibl\""));
    assert!(!encoded_v12.contains("\"dof\""));
    assert!(!encoded_v12.contains("\"motionBlur\""));

    // Defaults match v1.3.0 specification.
    let ibl = IblConfig::default();
    assert!(ibl.enabled);
    assert_eq!(ibl.preset, IblPreset::ProceduralSky);
    assert_eq!(ibl.environment_map, None);
    assert_eq!(ibl.intensity, 1.0);
    assert!(ibl.skybox);
    assert_eq!(ibl.rotation_deg, 0.0);
    assert_eq!(ibl.resolution, 128);

    let dof = DofConfig::default();
    assert!(dof.enabled);
    assert_eq!(dof.focus_distance, 10.0);
    assert_eq!(dof.focus_range, 4.0);
    assert_eq!(dof.max_blur, 4.5);
    assert_eq!(dof.bokeh_samples, 16);

    let mb = MotionBlurConfig::default();
    assert!(mb.enabled);
    assert_eq!(mb.intensity, 0.5);
    assert_eq!(mb.samples, 8);
    assert_eq!(mb.max_velocity, 0.06);

    let post_fx = PostFxConfig::default();
    assert_eq!(post_fx.dof, None);
    assert_eq!(post_fx.motion_blur, None);

    // Partial JSON fills defaults and full roundtrip preserves all presets/fields.
    let modern_v13 = r#"{
        "schemaVersion": 1,
        "meta": {
            "name": "Modern V13",
            "space": "3d",
            "environment": {
                "ibl": {
                    "preset": "sunset",
                    "rotationDeg": 45.0,
                    "resolution": 256
                },
                "postFx": {
                    "dof": { "focusDistance": 14.0 },
                    "motionBlur": { "samples": 12 }
                }
            }
        },
        "entities": []
    }"#;
    let parsed = parse_scene_json(modern_v13).expect("v1.3 scene parses");
    let env = parsed.meta.environment.as_ref().unwrap();
    let parsed_ibl = env.ibl.as_ref().unwrap();
    assert!(parsed_ibl.enabled);
    assert_eq!(parsed_ibl.preset, IblPreset::Sunset);
    assert_eq!(parsed_ibl.environment_map, None);
    assert_eq!(parsed_ibl.intensity, 1.0);
    assert!(parsed_ibl.skybox);
    assert_eq!(parsed_ibl.rotation_deg, 45.0);
    assert_eq!(parsed_ibl.resolution, 256);
    let parsed_dof = env.post_fx.as_ref().unwrap().dof.as_ref().unwrap();
    assert!(parsed_dof.enabled);
    assert_eq!(parsed_dof.focus_distance, 14.0);
    assert_eq!(parsed_dof.focus_range, 4.0);
    assert_eq!(parsed_dof.max_blur, 4.5);
    assert_eq!(parsed_dof.bokeh_samples, 16);
    let parsed_mb = env.post_fx.as_ref().unwrap().motion_blur.as_ref().unwrap();
    assert!(parsed_mb.enabled);
    assert_eq!(parsed_mb.intensity, 0.5);
    assert_eq!(parsed_mb.samples, 12);
    assert_eq!(parsed_mb.max_velocity, 0.06);

    let rt = parse_scene_json(&parsed.to_canonical_json().unwrap()).unwrap();
    assert_eq!(rt, parsed);

    for (preset, expected) in [
        (IblPreset::ProceduralSky, "\"procedural_sky\""),
        (IblPreset::Studio, "\"studio\""),
        (IblPreset::Sunset, "\"sunset\""),
        (IblPreset::Night, "\"night\""),
        (IblPreset::Equirect, "\"equirect\""),
    ] {
        assert_eq!(serde_json::to_string(&preset).unwrap(), expected);
        assert_eq!(serde_json::from_str::<IblPreset>(expected).unwrap(), preset);
    }

    // Unknown fields are rejected.
    let bad_ibl = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d", "environment": { "ibl": { "extra": true } } },
        "entities": []
    }"#;
    assert!(parse_scene_json(bad_ibl).is_err());
    let bad_dof = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d", "environment": { "postFx": { "dof": { "bad": 1 } } } },
        "entities": []
    }"#;
    assert!(parse_scene_json(bad_dof).is_err());
    let bad_mb = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad", "space": "3d", "environment": { "postFx": { "motionBlur": { "bad": 1 } } } },
        "entities": []
    }"#;
    assert!(parse_scene_json(bad_mb).is_err());

    let rule = find_rule("ibl-config-invalid").expect("ibl-config-invalid registered");
    assert_eq!(rule.severity, RuleSeverity::Error);
    assert_eq!(rule.since, "1.3.0");
    assert_eq!(all_rules().len(), 108);

    let docs = render_for_ai_markdown();
    assert!(docs.contains("v1.3.0"));
    assert!(docs.contains("ibl-config-invalid"));
    assert!(docs.contains("environment.ibl"));
    assert!(docs.contains("environment.postFx.dof"));
    assert!(docs.contains("environment.postFx.motionBlur"));
}

#[test]
fn v14_hd_renderer_configs_defaults_roundtrip_and_backwards_compat() {
    use zulvox_contract::{
        DeferredConfig, OceanConfig, RtGiConfig, RuleSeverity, VirtualGeometryConfig,
        VolumetricCloudsConfig, all_rules, find_rule,
    };

    // Legacy v1.3.0 scene omitting HD renderer configs parses cleanly and omits None fields.
    let v13_scene = r#"{
        "schemaVersion": 1,
        "meta": {
            "name": "Legacy V13",
            "space": "3d",
            "environment": {
                "ibl": { "preset": "studio" }
            }
        },
        "entities": []
    }"#;
    let doc = parse_scene_json(v13_scene).expect("v1.3 scene parses under v1.4");
    let env = doc.meta.environment.as_ref().unwrap();
    assert_eq!(env.deferred, None);
    assert_eq!(env.virtual_geometry, None);
    assert_eq!(env.gi, None);
    assert_eq!(env.clouds, None);
    assert_eq!(env.ocean, None);
    let encoded_v13 = doc.to_canonical_json().unwrap();
    for key in [
        "\"deferred\"",
        "\"virtualGeometry\"",
        "\"gi\"",
        "\"clouds\"",
        "\"ocean\"",
    ] {
        assert!(!encoded_v13.contains(key), "legacy output leaked {key}");
    }

    // Defaults match v1.4.0 specification.
    let deferred = DeferredConfig::default();
    assert!(deferred.enabled);
    assert_eq!(deferred.max_lights, 64);

    let vg = VirtualGeometryConfig::default();
    assert!(vg.enabled);
    assert_eq!(vg.cluster_size, 64);
    assert_eq!(vg.lod_bias, 0.0);
    assert_eq!(vg.error_threshold_px, 1.5);
    assert!(vg.frustum_cull);

    let gi = RtGiConfig::default();
    assert!(gi.enabled);
    assert_eq!(gi.intensity, 1.0);
    assert_eq!(gi.max_distance, 20.0);
    assert_eq!(gi.rays_per_pixel, 4);
    assert_eq!(gi.bounces, 2);
    assert_eq!(gi.voxel_resolution, 32);

    let clouds = VolumetricCloudsConfig::default();
    assert!(clouds.enabled);
    assert_eq!(clouds.coverage, 0.52);
    assert_eq!(clouds.density, 0.85);
    assert_eq!(clouds.altitude, 120.0);
    assert_eq!(clouds.thickness, 65.0);
    assert_eq!(clouds.wind_speed, 4.0);
    assert_eq!(clouds.wind_dir, [1.0, 0.35]);
    assert_eq!(clouds.steps, 32);
    assert_eq!(clouds.sun_scattering, 0.75);

    let ocean = OceanConfig::default();
    assert!(ocean.enabled);
    assert_eq!(ocean.water_level, 0.0);
    assert_eq!(ocean.extent, 240.0);
    assert_eq!(ocean.wave_amplitude, 0.42);
    assert_eq!(ocean.wave_frequency, 0.22);
    assert_eq!(ocean.choppiness, 0.65);
    assert_eq!(ocean.wind_speed, 1.2);
    assert_eq!(ocean.deep_color, "#062844");
    assert_eq!(ocean.shallow_color, "#188996");
    assert_eq!(ocean.foam_strength, 0.75);
    assert_eq!(ocean.absorption, 0.38);

    // Partial JSON fills defaults cleanly and full roundtrip is lossless.
    let modern_v14 = r##"{
        "schemaVersion": 1,
        "meta": {
            "name": "Modern V14",
            "space": "3d",
            "environment": {
                "deferred": { "maxLights": 32 },
                "virtualGeometry": { "clusterSize": 128, "frustumCull": false },
                "gi": { "raysPerPixel": 8, "voxelResolution": 64 },
                "clouds": { "coverage": 0.6, "windDir": [0.0, 1.0] },
                "ocean": { "waterLevel": -2.5, "deepColor": "#041a30" }
            }
        },
        "entities": []
    }"##;
    let parsed = parse_scene_json(modern_v14).expect("v1.4 scene parses");
    let env = parsed.meta.environment.as_ref().unwrap();
    let d = env.deferred.as_ref().unwrap();
    assert!(d.enabled);
    assert_eq!(d.max_lights, 32);
    let v = env.virtual_geometry.as_ref().unwrap();
    assert!(v.enabled);
    assert_eq!(v.cluster_size, 128);
    assert_eq!(v.lod_bias, 0.0);
    assert_eq!(v.error_threshold_px, 1.5);
    assert!(!v.frustum_cull);
    let g = env.gi.as_ref().unwrap();
    assert!(g.enabled);
    assert_eq!(g.intensity, 1.0);
    assert_eq!(g.max_distance, 20.0);
    assert_eq!(g.rays_per_pixel, 8);
    assert_eq!(g.bounces, 2);
    assert_eq!(g.voxel_resolution, 64);
    let c = env.clouds.as_ref().unwrap();
    assert!(c.enabled);
    assert_eq!(c.coverage, 0.6);
    assert_eq!(c.density, 0.85);
    assert_eq!(c.wind_dir, [0.0, 1.0]);
    assert_eq!(c.steps, 32);
    let o = env.ocean.as_ref().unwrap();
    assert!(o.enabled);
    assert_eq!(o.water_level, -2.5);
    assert_eq!(o.extent, 240.0);
    assert_eq!(o.deep_color, "#041a30");
    assert_eq!(o.shallow_color, "#188996");

    let rt = parse_scene_json(&parsed.to_canonical_json().unwrap()).unwrap();
    assert_eq!(rt, parsed);

    // Unknown fields are rejected on all 5 structs.
    for snippet in [
        r#""deferred": { "extra": 1 }"#,
        r#""virtualGeometry": { "extra": 1 }"#,
        r#""gi": { "extra": 1 }"#,
        r#""clouds": { "extra": 1 }"#,
        r#""ocean": { "extra": 1 }"#,
    ] {
        let bad = format!(
            r#"{{"schemaVersion":1,"meta":{{"name":"Bad","space":"3d","environment":{{{snippet}}}}},"entities":[]}}"#
        );
        assert!(
            parse_scene_json(&bad).is_err(),
            "expected err for {snippet}"
        );
    }

    let rule = find_rule("hd-render-config-invalid").expect("hd-render-config-invalid registered");
    assert_eq!(rule.severity, RuleSeverity::Error);
    assert_eq!(rule.since, "1.4.0");
    assert_eq!(all_rules().len(), 108);

    let docs = render_for_ai_markdown();
    for needle in [
        "v1.4.0",
        "\"hd\"",
        "hd-render-config-invalid",
        "environment.deferred",
        "environment.virtualGeometry",
        "environment.gi",
        "environment.clouds",
        "environment.ocean",
    ] {
        assert!(docs.contains(needle), "missing '{needle}' in explain docs");
    }
}

#[test]
fn v15_graphics_settings_dxr_config_and_rules() {
    use zulvox_contract::{
        DxrConfig, GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings, LowLatencyMode,
        PresentMode, RayTracingMode, RuleSeverity, SettingsDocument, ShadowQuality, UpscalerMode,
        UpscalerQuality, all_rules, find_rule,
    };

    // Enum defaults and upscaler quality scale factors.
    assert_eq!(
        GraphicsQualityPreset::default(),
        GraphicsQualityPreset::High
    );
    assert_eq!(UpscalerMode::default(), UpscalerMode::Off);
    assert_eq!(UpscalerQuality::default(), UpscalerQuality::Quality);
    assert_eq!(LowLatencyMode::default(), LowLatencyMode::Off);
    assert_eq!(RayTracingMode::default(), RayTracingMode::Off);
    assert_eq!(ShadowQuality::default(), ShadowQuality::High);
    assert_eq!(UpscalerQuality::Performance.scale(), 0.50);
    assert_eq!(UpscalerQuality::Balanced.scale(), 0.58);
    assert_eq!(UpscalerQuality::Quality.scale(), 0.67);
    assert_eq!(UpscalerQuality::UltraQuality.scale(), 0.77);
    assert_eq!(UpscalerQuality::Native.scale(), 1.00);

    // Preset definitions and effective_render_scale.
    let low = GraphicsSettings::from_preset(GraphicsQualityPreset::Low);
    assert_eq!(low.upscaler, UpscalerMode::Off);
    assert_eq!(low.render_scale, 0.75);
    assert_eq!(low.effective_render_scale(), 0.75);
    assert_eq!(low.ray_tracing, RayTracingMode::Off);
    assert_eq!(low.shadow_quality, ShadowQuality::Low);
    assert!(!low.ssao && !low.ssr && !low.bloom && !low.volumetric_clouds && !low.ocean);
    assert!(!low.dof && !low.motion_blur && !low.frame_gen);
    assert_eq!(low.low_latency, LowLatencyMode::Off);
    assert_eq!(low.present_mode, PresentMode::Mailbox);

    let med = GraphicsSettings::from_preset(GraphicsQualityPreset::Medium);
    assert_eq!(med.upscaler, UpscalerMode::Off);
    assert_eq!(med.render_scale, 1.0);
    assert_eq!(med.shadow_quality, ShadowQuality::Medium);
    assert!(med.ssao && !med.ssr && med.bloom && !med.volumetric_clouds && med.ocean);
    assert!(!med.dof && !med.motion_blur && !med.frame_gen);
    assert_eq!(med.low_latency, LowLatencyMode::On);

    let high = GraphicsSettings::from_preset(GraphicsQualityPreset::High);
    assert_eq!(GraphicsSettings::default(), high);
    assert_eq!(high.upscaler, UpscalerMode::Tsr);
    assert_eq!(high.upscaler_quality, UpscalerQuality::Quality);
    assert_eq!(high.effective_render_scale(), 0.67);
    assert_eq!(high.ray_tracing, RayTracingMode::Off);
    assert_eq!(high.shadow_quality, ShadowQuality::High);
    assert!(high.ssao && high.ssr && high.bloom && high.volumetric_clouds && high.ocean);
    assert!(high.dof && !high.motion_blur && !high.frame_gen);
    assert_eq!(high.low_latency, LowLatencyMode::On);

    let ultra = GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra);
    assert_eq!(ultra.upscaler, UpscalerMode::Off);
    assert_eq!(ultra.upscaler_quality, UpscalerQuality::Native);
    assert_eq!(ultra.effective_render_scale(), 1.0);
    assert_eq!(ultra.ray_tracing, RayTracingMode::RtxLighting);
    assert_eq!(ultra.shadow_quality, ShadowQuality::Ultra);
    assert!(ultra.ssao && ultra.ssr && ultra.bloom && ultra.volumetric_clouds && ultra.ocean);
    assert!(ultra.dof && ultra.motion_blur && !ultra.frame_gen);
    assert_eq!(ultra.low_latency, LowLatencyMode::Boost);

    let custom = GraphicsSettings::from_preset(GraphicsQualityPreset::Custom);
    assert_eq!(custom.quality_preset, GraphicsQualityPreset::Custom);
    assert_eq!(custom.upscaler, high.upscaler);
    assert_eq!(custom.upscaler_quality, high.upscaler_quality);
    assert_eq!(custom.shadow_quality, high.shadow_quality);

    // Clamping when upscaler is Off, and upscaler_quality scale when enabled.
    let mut scale_test = GraphicsSettings::from_preset(GraphicsQualityPreset::Custom);
    scale_test.upscaler = UpscalerMode::Off;
    scale_test.render_scale = 0.2;
    assert_eq!(scale_test.effective_render_scale(), 0.5);
    scale_test.render_scale = 1.5;
    assert_eq!(scale_test.effective_render_scale(), 1.0);
    scale_test.upscaler = UpscalerMode::Dlss;
    scale_test.upscaler_quality = UpscalerQuality::Performance;
    assert_eq!(scale_test.effective_render_scale(), 0.50);

    // SettingsDocument round-trip without graphics (legacy compat) and with graphics.
    let legacy_settings_json = r#"{
        "schemaVersion": 1,
        "audioMaster": 0.8,
        "audioMuted": false,
        "presentMode": "mailbox",
        "width": 1280,
        "height": 720,
        "locale": "en"
    }"#;
    let parsed_legacy: SettingsDocument =
        serde_json::from_str(legacy_settings_json).expect("legacy settings parse");
    assert_eq!(parsed_legacy.graphics, None);
    let encoded_legacy = serde_json::to_string(&parsed_legacy).expect("serialize legacy");
    assert!(!encoded_legacy.contains("\"graphics\""));

    let mut with_gfx = SettingsDocument::default();
    assert_eq!(with_gfx.graphics, None);
    with_gfx.graphics = Some(ultra.clone());
    let encoded_gfx = serde_json::to_string_pretty(&with_gfx).expect("serialize with graphics");
    let decoded_gfx: SettingsDocument =
        serde_json::from_str(&encoded_gfx).expect("deserialize with graphics");
    assert_eq!(decoded_gfx, with_gfx);

    // GraphicsCapabilities camelCase round-trip.
    let caps = GraphicsCapabilities {
        adapter: "Test GPU".to_string(),
        backend: "dx12".to_string(),
        vendor_id: 0x10de,
        vendor_name: "NVIDIA".to_string(),
        is_nvidia: true,
        dxr_inline_rt: true,
        streamline_interposer: false,
        streamline_bridge_compiled: false,
        dlss_sr_available: false,
        dlss_rr_available: false,
        dlss_fg_available: false,
        reflex_sdk_available: false,
        active_upscaler: "tsr".to_string(),
        active_ray_tracing: "rtx_lighting".to_string(),
        active_low_latency: "on".to_string(),
        active_frame_gen: "off".to_string(),
        notes: vec!["DXR 1.1 ready".to_string()],
    };
    let caps_json = serde_json::to_string(&caps).expect("serialize caps");
    assert!(caps_json.contains("\"dxrInlineRt\":true"));
    assert_eq!(
        serde_json::from_str::<GraphicsCapabilities>(&caps_json).expect("deserialize caps"),
        caps
    );

    // DxrConfig defaults, partial JSON, legacy scene compat, and unknown field rejection.
    let dxr = DxrConfig::default();
    assert!(dxr.enabled);
    assert_eq!(dxr.mode, RayTracingMode::RtxLighting);
    assert!(dxr.shadows && dxr.reflections && dxr.gi && dxr.denoise);
    assert_eq!(dxr.gi_rays_per_pixel, 2);
    assert_eq!(dxr.gi_intensity, 1.0);
    assert_eq!(dxr.reflection_max_roughness, 0.55);
    assert_eq!(dxr.reflection_intensity, 1.0);
    assert_eq!(dxr.max_distance, 60.0);
    assert_eq!(dxr.path_trace_bounces, 2);

    let v14_scene = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Legacy V14", "space": "3d", "environment": {} },
        "entities": []
    }"#;
    let parsed_v14 = parse_scene_json(v14_scene).expect("v1.4 scene parses");
    assert_eq!(parsed_v14.meta.environment.as_ref().unwrap().dxr, None);
    assert!(!parsed_v14.to_canonical_json().unwrap().contains("\"dxr\""));

    let partial_dxr = r#"{
        "schemaVersion": 1,
        "meta": {
            "name": "DXR Partial",
            "space": "3d",
            "environment": { "dxr": { "mode": "path_tracing", "pathTraceBounces": 4 } }
        },
        "entities": []
    }"#;
    let parsed_dxr = parse_scene_json(partial_dxr).expect("partial dxr parses");
    let d = parsed_dxr
        .meta
        .environment
        .as_ref()
        .unwrap()
        .dxr
        .as_ref()
        .unwrap();
    assert!(d.enabled);
    assert_eq!(d.mode, RayTracingMode::PathTracing);
    assert_eq!(d.path_trace_bounces, 4);
    assert_eq!(d.gi_rays_per_pixel, 2);
    assert_eq!(d.max_distance, 60.0);
    assert_eq!(
        parse_scene_json(&parsed_dxr.to_canonical_json().unwrap()).unwrap(),
        parsed_dxr
    );

    let bad_dxr = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Bad DXR", "space": "3d", "environment": { "dxr": { "extra": 1 } } },
        "entities": []
    }"#;
    assert!(parse_scene_json(bad_dxr).is_err());

    // 71-rule freeze check with v2.2.0 rules.
    assert_eq!(all_rules().len(), 108);
    for code in ["dxr-config-invalid", "graphics-settings-invalid"] {
        let meta = find_rule(code).expect(code);
        assert_eq!(meta.severity, RuleSeverity::Error);
        assert_eq!(meta.since, "1.5.0");
    }
}

#[test]
fn v16_svgf_streamline_and_custom_ui_contract() {
    use zulvox_contract::{
        BuiltinGraphicsOverlayMode, CONTRACT_FROZEN_VERSION, DxrConfig, GraphicsCapabilities,
        ProjectWindowConfig, RayTracingMode, SCHEMA_VERSION, all_rules, parse_manifest_json,
    };

    // BuiltinGraphicsOverlayMode defaults and snake_case serde round-trip.
    assert_eq!(
        BuiltinGraphicsOverlayMode::default(),
        BuiltinGraphicsOverlayMode::Button
    );
    for (mode, expected) in [
        (BuiltinGraphicsOverlayMode::Button, "\"button\""),
        (BuiltinGraphicsOverlayMode::HotkeyOnly, "\"hotkey_only\""),
        (BuiltinGraphicsOverlayMode::Disabled, "\"disabled\""),
    ] {
        assert_eq!(serde_json::to_string(&mode).unwrap(), expected);
        assert_eq!(
            serde_json::from_str::<BuiltinGraphicsOverlayMode>(expected).unwrap(),
            mode
        );
    }

    // Legacy v1.5.0 manifest omitting builtinGraphicsOverlay parses to None and omits on serialize.
    let legacy_manifest = r#"{
        "schemaVersion": 1,
        "name": "Legacy",
        "kind": "3d",
        "startupScene": "scenes/main.scene.json",
        "window": { "width": 1280, "height": 720, "title": "Legacy", "presentMode": "mailbox" }
    }"#;
    let parsed_legacy = parse_manifest_json(legacy_manifest).expect("legacy manifest parses");
    assert_eq!(parsed_legacy.window.builtin_graphics_overlay, None);
    let legacy_out = serde_json::to_string(&parsed_legacy).expect("serialize legacy manifest");
    assert!(!legacy_out.contains("\"builtinGraphicsOverlay\""));
    assert_eq!(
        ProjectWindowConfig::default().builtin_graphics_overlay,
        None
    );

    // Explicit builtinGraphicsOverlay round-trip and invalid value rejection.
    let modern_manifest = r#"{
        "schemaVersion": 1,
        "name": "Custom UI",
        "kind": "3d",
        "startupScene": "scenes/main.scene.json",
        "window": { "builtinGraphicsOverlay": "hotkey_only" }
    }"#;
    let parsed_modern = parse_manifest_json(modern_manifest).expect("modern manifest parses");
    assert_eq!(
        parsed_modern.window.builtin_graphics_overlay,
        Some(BuiltinGraphicsOverlayMode::HotkeyOnly)
    );
    assert_eq!(
        parse_manifest_json(&serde_json::to_string(&parsed_modern).unwrap()).unwrap(),
        parsed_modern
    );
    let bad_manifest = r#"{
        "schemaVersion": 1,
        "name": "Bad UI",
        "kind": "3d",
        "startupScene": "scenes/main.scene.json",
        "window": { "builtinGraphicsOverlay": "hidden" }
    }"#;
    assert!(parse_manifest_json(bad_manifest).is_err());

    // Additive DxrConfig defaults and v1.5.0 scene backwards compatibility.
    let dxr = DxrConfig::default();
    assert!(dxr.svgf_enabled);
    assert_eq!(dxr.svgf_passes, 4);
    assert!(dxr.mis_emissive_sampling);
    assert_eq!(dxr.path_trace_spp, 2);
    assert_eq!(dxr.path_trace_bounces, 2);

    let v15_scene = r#"{
        "schemaVersion": 1,
        "meta": {
            "name": "V15 Scene",
            "space": "3d",
            "environment": {
                "dxr": {
                    "enabled": true,
                    "mode": "path_tracing",
                    "pathTraceBounces": 3
                }
            }
        },
        "entities": []
    }"#;
    let parsed_v15 = parse_scene_json(v15_scene).expect("v1.5 scene parses under v1.6");
    let v15_dxr = parsed_v15
        .meta
        .environment
        .as_ref()
        .unwrap()
        .dxr
        .as_ref()
        .unwrap();
    assert_eq!(v15_dxr.mode, RayTracingMode::PathTracing);
    assert_eq!(v15_dxr.path_trace_bounces, 3);
    assert!(v15_dxr.svgf_enabled);
    assert_eq!(v15_dxr.svgf_passes, 4);
    assert!(v15_dxr.mis_emissive_sampling);
    assert_eq!(v15_dxr.path_trace_spp, 2);

    let v16_scene = r#"{
        "schemaVersion": 1,
        "meta": {
            "name": "V16 Scene",
            "space": "3d",
            "environment": {
                "dxr": {
                    "mode": "path_tracing",
                    "pathTraceBounces": 8,
                    "svgfEnabled": false,
                    "svgfPasses": 5,
                    "misEmissiveSampling": false,
                    "pathTraceSpp": 16
                }
            }
        },
        "entities": []
    }"#;
    let parsed_v16 = parse_scene_json(v16_scene).expect("v1.6 scene parses");
    let v16_dxr = parsed_v16
        .meta
        .environment
        .as_ref()
        .unwrap()
        .dxr
        .as_ref()
        .unwrap();
    assert_eq!(v16_dxr.path_trace_bounces, 8);
    assert!(!v16_dxr.svgf_enabled);
    assert_eq!(v16_dxr.svgf_passes, 5);
    assert!(!v16_dxr.mis_emissive_sampling);
    assert_eq!(v16_dxr.path_trace_spp, 16);
    assert_eq!(
        parse_scene_json(&parsed_v16.to_canonical_json().unwrap()).unwrap(),
        parsed_v16
    );

    // GraphicsCapabilities::streamline_bridge_compiled defaults to false on legacy JSON.
    let v15_caps_json = r#"{
        "adapter": "Legacy GPU",
        "backend": "dx12",
        "vendorId": 4318,
        "vendorName": "NVIDIA",
        "isNvidia": true,
        "dxrInlineRt": true,
        "streamlineInterposer": false,
        "dlssSrAvailable": false,
        "dlssRrAvailable": false,
        "dlssFgAvailable": false,
        "reflexSdkAvailable": false,
        "activeUpscaler": "tsr",
        "activeRayTracing": "rtx_lighting",
        "activeLowLatency": "on",
        "activeFrameGen": "off",
        "notes": []
    }"#;
    let mut caps: GraphicsCapabilities =
        serde_json::from_str(v15_caps_json).expect("v1.5 caps JSON parses");
    assert!(!caps.streamline_bridge_compiled);
    caps.streamline_bridge_compiled = true;
    let caps_rt_json = serde_json::to_string(&caps).expect("serialize v1.6 caps");
    assert!(caps_rt_json.contains("\"streamlineBridgeCompiled\":true"));
    let caps_rt: GraphicsCapabilities =
        serde_json::from_str(&caps_rt_json).expect("deserialize v1.6 caps");
    assert!(caps_rt.streamline_bridge_compiled);

    // Freeze metadata invariants: version bumped to 2.2.0, schemaVersion stays 1, 71 rules.
    assert_eq!(CONTRACT_FROZEN_VERSION, "3.4.0");
    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(all_rules().len(), 108);
}

#[test]
fn v19_multiplayer_contract_and_freeze() {
    use zulvox_contract::{
        MultiplayerConfig, SplitScreenConfig, SplitScreenLayout, parse_manifest_json,
        parse_scene_json,
    };

    let mp = MultiplayerConfig {
        max_players: 4,
        max_rollback_frames: 12,
        input_delay_frames: 2,
        desync_check_interval: 30,
        input_redundancy: 6,
        split_screen: Some(SplitScreenConfig {
            enabled: true,
            players: 4,
            layout: SplitScreenLayout::Grid,
            divider_width_px: 4,
            divider_color: "#0f172a".to_string(),
            show_player_badges: true,
        }),
        lobby: None,
    };
    let json = serde_json::to_string(&mp).expect("serialize multiplayer config");
    let rt: MultiplayerConfig =
        serde_json::from_str(&json).expect("deserialize multiplayer config");
    assert_eq!(rt, mp);

    // Backwards compatibility: existing v1.0-v1.8 manifests & scenes omit multiplayer & playerIndex.
    let generated = zulvox_contract::generate_template(
        zulvox_contract::ProjectTemplate::ThreeDStarter,
        "MP Compat",
    );
    let m_json = serde_json::to_string(&generated.manifest).unwrap();
    assert!(!m_json.contains("multiplayer"));
    let m_rt = parse_manifest_json(&m_json).unwrap();
    assert!(m_rt.multiplayer.is_none());
    let s_json = serde_json::to_string(&generated.scene).unwrap();
    assert!(!s_json.contains("playerIndex"));
    assert!(!s_json.contains("multiplayer"));
    let s_rt = parse_scene_json(&s_json).unwrap();
    assert!(s_rt.meta.multiplayer.is_none());

    let snap = zulvox_contract::build_contract_freeze_snapshot();
    assert_eq!(snap.contract_version, "3.4.0");
    assert_eq!(snap.schema_version, 1);
    assert!(
        snap.rule_codes
            .contains(&"multiplayer-config-invalid".to_string())
    );
}

#[test]
fn v20_distribution_contract_and_freeze() {
    use zulvox_contract::{
        DistributionConfig, MobileOrientation, RuleSeverity, WebBackendPreference, find_rule,
        parse_manifest_json,
    };

    let dist = DistributionConfig::default();
    assert_eq!(dist.version, "1.0.0");
    assert_eq!(dist.android_min_sdk, Some(26));
    assert_eq!(dist.orientation, Some(MobileOrientation::Landscape));
    assert_eq!(dist.web_backend, Some(WebBackendPreference::Auto));
    assert_eq!(dist.web_sri, Some(true));

    let json = serde_json::to_string(&dist).expect("serialize distribution config");
    let rt: DistributionConfig =
        serde_json::from_str(&json).expect("deserialize distribution config");
    assert_eq!(rt, dist);

    // Backwards compatibility: manifests omitting distribution still parse cleanly and omit it on serialize.
    let generated = zulvox_contract::generate_template(
        zulvox_contract::ProjectTemplate::ThreeDStarter,
        "Dist Compat",
    );
    let m_json = serde_json::to_string(&generated.manifest).unwrap();
    assert!(!m_json.contains("distribution"));
    let m_rt = parse_manifest_json(&m_json).unwrap();
    assert!(m_rt.distribution.is_none());

    let rule = find_rule("distribution-config-invalid").expect("rule #64 exists");
    assert_eq!(rule.severity, RuleSeverity::Error);
    assert_eq!(rule.since, "2.0.0");

    let snap = zulvox_contract::build_contract_freeze_snapshot();
    assert_eq!(snap.contract_version, "3.4.0");
    assert!(
        snap.rule_codes
            .contains(&"distribution-config-invalid".to_string())
    );
}

#[test]
fn ui_config_settings_scale_explain_search_and_docs() {
    use zulvox_contract::{
        BUILTIN_RUNTIME_EVENTS, BUILTIN_UI_ACTIONS, ProjectUiConfig, RuleSeverity,
        SettingsDocument, UiScaleMode, find_rule, is_builtin_ui_action,
    };

    // ProjectUiConfig defaults & round-trip.
    let manifest_json = r#"{
        "schemaVersion": 1,
        "name": "HiDPI Game",
        "kind": "3d",
        "startupScene": "scenes/main.scene.json",
        "ui": {
            "scaleMode": "reference_height",
            "referenceHeight": 720,
            "validationViewports": [[1280, 720], [1920, 1080]],
            "sampleBindings": { "state.race.banner": "GO!" }
        }
    }"#;
    let manifest = parse_manifest_json(manifest_json).expect("manifest parses");
    let ui_cfg = manifest.ui.clone().expect("ui config present");
    assert_eq!(ui_cfg.scale_mode, UiScaleMode::ReferenceHeight);
    assert_eq!(ui_cfg.reference_height, Some(720));
    assert_eq!(
        ui_cfg.validation_viewports,
        Some(vec![[1280, 720], [1920, 1080]])
    );
    assert_eq!(
        ui_cfg
            .sample_bindings
            .get("state.race.banner")
            .map(String::as_str),
        Some("GO!")
    );
    assert_eq!(ProjectUiConfig::default().scale_mode, UiScaleMode::Dpi);
    assert_eq!(
        parse_manifest_json(&serde_json::to_string(&manifest).unwrap()).unwrap(),
        manifest
    );

    // SettingsDocument.uiScale backwards-compatible default & round-trip.
    let legacy_settings = r#"{
        "schemaVersion": 1,
        "audioMaster": 1.0,
        "audioMuted": false,
        "presentMode": "mailbox",
        "width": 1280,
        "height": 720,
        "locale": "en"
    }"#;
    let mut settings: SettingsDocument =
        serde_json::from_str(legacy_settings).expect("legacy settings parse");
    assert_eq!(settings.ui_scale, None);
    settings.ui_scale = Some(2.0);
    let rt_settings: SettingsDocument =
        serde_json::from_str(&serde_json::to_string(&settings).unwrap()).unwrap();
    assert_eq!(rt_settings.ui_scale, Some(2.0));

    // Built-in UI actions & runtime events metadata.
    assert!(BUILTIN_UI_ACTIONS.len() >= 10);
    assert!(BUILTIN_RUNTIME_EVENTS.iter().any(|e| e.name == "ui-click"));
    assert!(is_builtin_ui_action("ui-toggle-pause"));
    assert!(is_builtin_ui_action("ui-reset"));
    assert!(is_builtin_ui_action("ui-open-graphics-settings"));
    assert!(is_builtin_ui_action("ui-close-graphics-settings"));
    assert!(is_builtin_ui_action("ui-graphics-save"));
    assert!(is_builtin_ui_action("ui-graphics-reset"));
    assert!(is_builtin_ui_action("ui-graphics-preset:ultra"));
    assert!(is_builtin_ui_action("ui-graphics-upscaler:dlss"));
    assert!(is_builtin_ui_action("ui-graphics-rt:path_tracing"));
    assert!(is_builtin_ui_action("ui-graphics-ui-scale:auto"));
    assert!(is_builtin_ui_action("ui-graphics-ui-scale:1.5"));
    assert!(!is_builtin_ui_action("ui-graphics-ui-scale:9.0"));
    assert!(!is_builtin_ui_action("custom-restart"));

    // Warning rule registered.
    let rule = find_rule("ui-unhandled-action").expect("ui-unhandled-action registered");
    assert_eq!(rule.severity, RuleSeverity::Warning);
    assert_eq!(rule.since, "2.0.0");

    // Tokenized explain_search recall for multi-word queries.
    let hits = search_explain("button action ui-click graphics overlay");
    assert!(!hits.is_empty(), "expected multi-word search hits");
    let ids: Vec<&str> = hits.iter().map(|h| h.id).collect();
    assert!(
        ids.contains(&"ui-click"),
        "expected ui-click in hits: {ids:?}"
    );
    assert!(
        ids.contains(&"ui-open-graphics-settings")
            || ids.contains(&"window.builtinGraphicsOverlay"),
        "expected graphics overlay hit in: {ids:?}"
    );

    // Generated for-ai markdown includes actions, events, manifest fields, onReset, and export parity.
    let md = render_for_ai_markdown();
    for needle in [
        "ui-open-graphics-settings",
        "ui-reset",
        "ui-graphics-ui-scale",
        "window.builtinGraphicsOverlay",
        "onReset",
        "mouse-look-state",
        "ui-unhandled-action",
        "Export Target Feature Parity",
        "SettingsDocument.uiScale",
    ] {
        assert!(md.contains(needle), "for-ai markdown missing '{needle}'");
    }
}

#[test]
fn v21_window_modes_render_resolution_and_audio_contract() {
    use zulvox_contract::{
        AudioAttenuation, AudioBus, BUILTIN_UI_ACTIONS, Component, GraphicsQualityPreset,
        GraphicsSettings, ProjectWindowConfig, RuleSeverity, SCHEMA_VERSION, SettingsDocument,
        WindowMode, all_rules, build_contract_freeze_snapshot, find_rule, is_builtin_ui_action,
    };

    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(all_rules().len(), 108);

    // 1. WindowMode serde + aliases.
    assert_eq!(WindowMode::default(), WindowMode::Windowed);
    assert_eq!(
        serde_json::to_string(&WindowMode::Windowed).unwrap(),
        "\"windowed\""
    );
    assert_eq!(
        serde_json::to_string(&WindowMode::WindowedFullscreen).unwrap(),
        "\"windowed_fullscreen\""
    );
    assert_eq!(
        serde_json::to_string(&WindowMode::Fullscreen).unwrap(),
        "\"fullscreen\""
    );
    assert_eq!(
        serde_json::from_str::<WindowMode>("\"borderless_fullscreen\"").unwrap(),
        WindowMode::WindowedFullscreen
    );
    assert_eq!(
        serde_json::from_str::<WindowMode>("\"borderless\"").unwrap(),
        WindowMode::WindowedFullscreen
    );

    // 2. ProjectWindowConfig v2.0.0 backward-compat & v2.1.0 roundtrip.
    let v20_manifest = r#"{
        "schemaVersion": 1,
        "name": "Compat V20",
        "kind": "3d",
        "startupScene": "scenes/main.scene.json",
        "window": { "width": 1280, "height": 720, "title": "V20", "presentMode": "mailbox" }
    }"#;
    let parsed_v20 = parse_manifest_json(v20_manifest).expect("v2.0 manifest parses");
    assert_eq!(parsed_v20.window.window_mode, WindowMode::Windowed);
    assert!(parsed_v20.window.resizable);
    assert_eq!(parsed_v20.window.render_width, None);
    assert_eq!(parsed_v20.window.render_height, None);

    let def_win = ProjectWindowConfig::default();
    assert_eq!(def_win.window_mode, WindowMode::Windowed);
    assert!(def_win.resizable);
    assert_eq!(def_win.render_width, None);
    assert_eq!(def_win.render_height, None);

    let v21_manifest = r#"{
        "schemaVersion": 1,
        "name": "Modern V21",
        "kind": "3d",
        "startupScene": "scenes/main.scene.json",
        "window": {
            "width": 1920,
            "height": 1080,
            "windowMode": "borderless_fullscreen",
            "resizable": false,
            "renderWidth": 1280,
            "renderHeight": 720
        }
    }"#;
    let parsed_v21 = parse_manifest_json(v21_manifest).expect("v2.1 manifest parses");
    assert_eq!(
        parsed_v21.window.window_mode,
        WindowMode::WindowedFullscreen
    );
    assert!(!parsed_v21.window.resizable);
    assert_eq!(parsed_v21.window.render_width, Some(1280));
    assert_eq!(parsed_v21.window.render_height, Some(720));
    assert_eq!(
        parse_manifest_json(&serde_json::to_string(&parsed_v21).unwrap()).unwrap(),
        parsed_v21
    );

    // 3. GraphicsSettings & SettingsDocument v2.0.0 backward-compat & v2.1.0 roundtrip.
    for preset in [
        GraphicsQualityPreset::Low,
        GraphicsQualityPreset::Medium,
        GraphicsQualityPreset::High,
        GraphicsQualityPreset::Ultra,
        GraphicsQualityPreset::Custom,
    ] {
        let g = GraphicsSettings::from_preset(preset);
        assert_eq!(g.render_width, None);
        assert_eq!(g.render_height, None);
    }

    let v20_settings_json = r#"{
        "schemaVersion": 1,
        "audioMaster": 0.9,
        "audioMuted": false,
        "presentMode": "mailbox",
        "width": 1280,
        "height": 720,
        "locale": "en",
        "graphics": {
            "qualityPreset": "high",
            "upscaler": "tsr",
            "upscalerQuality": "quality",
            "renderScale": 1.0,
            "antiAliasing": "fxaa",
            "rayTracing": "off",
            "shadowQuality": "high",
            "ssao": true,
            "ssr": true,
            "bloom": true,
            "volumetricClouds": true,
            "ocean": true,
            "dof": true,
            "motionBlur": false,
            "lowLatency": "on",
            "frameGen": false,
            "presentMode": "mailbox"
        }
    }"#;
    let parsed_settings_v20: SettingsDocument =
        serde_json::from_str(v20_settings_json).expect("v2.0 settings parse");
    assert_eq!(parsed_settings_v20.window_mode, WindowMode::Windowed);
    assert_eq!(parsed_settings_v20.audio_music, None);
    assert_eq!(parsed_settings_v20.audio_sfx, None);
    assert_eq!(parsed_settings_v20.audio_ambient, None);
    assert_eq!(parsed_settings_v20.audio_ui, None);
    let gfx_v20 = parsed_settings_v20.graphics.as_ref().unwrap();
    assert_eq!(gfx_v20.render_width, None);
    assert_eq!(gfx_v20.render_height, None);

    let mut v21_settings = SettingsDocument {
        window_mode: WindowMode::Fullscreen,
        audio_music: Some(0.5),
        audio_sfx: Some(0.8),
        audio_ambient: Some(0.6),
        audio_ui: Some(1.0),
        ..SettingsDocument::default()
    };
    let mut g = GraphicsSettings::from_preset(GraphicsQualityPreset::High);
    g.render_width = Some(2560);
    g.render_height = Some(1440);
    g.sync_quality_preset();
    assert_eq!(g.quality_preset, GraphicsQualityPreset::Custom);
    v21_settings.graphics = Some(g);
    let rt_settings: SettingsDocument =
        serde_json::from_str(&serde_json::to_string(&v21_settings).unwrap()).unwrap();
    assert_eq!(rt_settings, v21_settings);

    // 4. Built-in UI actions strict bounds.
    assert!(
        BUILTIN_UI_ACTIONS
            .iter()
            .any(|a| a.action == "ui-graphics-window-mode:*")
    );
    assert!(
        BUILTIN_UI_ACTIONS
            .iter()
            .any(|a| a.action == "ui-graphics-resolution:*")
    );
    assert!(
        BUILTIN_UI_ACTIONS
            .iter()
            .any(|a| a.action == "ui-graphics-render-res:*")
    );
    assert!(is_builtin_ui_action("ui-graphics-window-mode:windowed"));
    assert!(is_builtin_ui_action(
        "ui-graphics-window-mode:windowed_fullscreen"
    ));
    assert!(is_builtin_ui_action(
        "ui-graphics-window-mode:borderless_fullscreen"
    ));
    assert!(is_builtin_ui_action("ui-graphics-window-mode:fullscreen"));
    assert!(!is_builtin_ui_action("ui-graphics-window-mode:borderless"));
    assert!(!is_builtin_ui_action("ui-graphics-window-mode:maximized"));

    assert!(is_builtin_ui_action("ui-graphics-resolution:64x64"));
    assert!(is_builtin_ui_action("ui-graphics-resolution:1280x720"));
    assert!(is_builtin_ui_action("ui-graphics-resolution:7680x4320"));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:63x720"));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:1280x0"));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:7681x4320"));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:7680x4321"));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:1280 x 720"));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:1280x720 "));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:+1280x720"));
    assert!(!is_builtin_ui_action("ui-graphics-resolution:abc"));

    assert!(is_builtin_ui_action("ui-graphics-render-res:auto"));
    assert!(is_builtin_ui_action("ui-graphics-render-res:1920x1080"));
    assert!(!is_builtin_ui_action("ui-graphics-render-res:auto "));
    assert!(!is_builtin_ui_action("ui-graphics-render-res:63x64"));
    assert!(!is_builtin_ui_action("ui-graphics-render-res:1280x+720"));

    // 5. AudioComponent bus / attenuation / refDistance / rolloff + v2.0.0 backward-compat.
    assert_eq!(AudioBus::default(), AudioBus::Sfx);
    assert_eq!(AudioAttenuation::default(), AudioAttenuation::Linear);
    let legacy_audio_scene = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Audio V20", "space": "3d" },
        "assets": { "hum": { "kind": "audio", "path": "assets/hum.wav" } },
        "entities": [{
            "id": "emitter",
            "name": "Emitter",
            "components": {
                "audio": { "asset": "hum", "spatial": true, "loop": true, "volume": 0.5, "autoplay": true, "range": 15.0 }
            }
        }]
    }"#;
    let parsed_audio_v20 = parse_scene_json(legacy_audio_scene).expect("v2.0 audio scene parses");
    match parsed_audio_v20.entities[0]
        .components
        .get("audio")
        .unwrap()
    {
        Component::Audio(a) => {
            assert_eq!(a.bus, AudioBus::Sfx);
            assert_eq!(a.attenuation, AudioAttenuation::Linear);
            assert_eq!(a.ref_distance, None);
            assert_eq!(a.rolloff, None);
        }
        other => panic!("unexpected component: {other:?}"),
    }
    let ser_v20 = parsed_audio_v20.to_canonical_json().unwrap();
    assert!(!ser_v20.contains("\"refDistance\""));
    assert!(!ser_v20.contains("\"rolloff\""));

    let modern_audio_scene = r#"{
        "schemaVersion": 1,
        "meta": { "name": "Audio V21", "space": "3d" },
        "assets": { "hum": { "kind": "audio", "path": "assets/hum.wav" } },
        "entities": [{
            "id": "emitter",
            "name": "Emitter",
            "components": {
                "audio": {
                    "asset": "hum",
                    "spatial": true,
                    "loop": true,
                    "volume": 0.7,
                    "autoplay": true,
                    "range": 24.0,
                    "bus": "ambient",
                    "attenuation": "inverse",
                    "refDistance": 2.5,
                    "rolloff": 1.4
                }
            }
        }]
    }"#;
    let parsed_audio_v21 = parse_scene_json(modern_audio_scene).expect("v2.1 audio scene parses");
    match parsed_audio_v21.entities[0]
        .components
        .get("audio")
        .unwrap()
    {
        Component::Audio(a) => {
            assert_eq!(a.bus, AudioBus::Ambient);
            assert_eq!(a.attenuation, AudioAttenuation::Inverse);
            assert_eq!(a.ref_distance, Some(2.5));
            assert_eq!(a.rolloff, Some(1.4));
        }
        other => panic!("unexpected component: {other:?}"),
    }
    assert_eq!(
        parse_scene_json(&parsed_audio_v21.to_canonical_json().unwrap()).unwrap(),
        parsed_audio_v21
    );

    // 6. Rules #66 & #67 + freeze + explain docs.
    for code in ["window-config-invalid", "audio-config-invalid"] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "2.1.0");
    }
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.contract_version, "3.4.0");
    assert!(
        snap.rule_codes
            .contains(&"window-config-invalid".to_string())
    );
    assert!(
        snap.rule_codes
            .contains(&"audio-config-invalid".to_string())
    );

    let md_docs = render_for_ai_markdown();
    for needle in [
        "v2.1.0",
        "WindowMode",
        "renderWidth",
        "AudioBus",
        "AudioAttenuation",
        "window-config-invalid",
        "audio-config-invalid",
    ] {
        assert!(md_docs.contains(needle), "for-ai docs missing '{needle}'");
    }
}

#[test]
fn v22_light2d_parallax2d_joint_and_collision_layer_contract_roundtrip() {
    use zulvox_contract::{
        Component, JointKind, Light2dKind, RuleSeverity, build_contract_freeze_snapshot, find_rule,
        list_components, parse_scene_json, render_for_ai_markdown,
    };

    // 1. Legacy v2.1.0 scene without new fields parses and omits default fields on serialize.
    let legacy = r##"{
        "schemaVersion": 1,
        "meta": { "name": "Legacy 2D", "space": "2d" },
        "entities": [
            {
                "id": "s",
                "name": "Sprite",
                "components": {
                    "sprite": { "color": "#ffffff", "size": [1, 1] },
                    "collider": { "shape": "rect2d", "size": [1, 1, 1] }
                }
            }
        ]
    }"##;
    let doc = parse_scene_json(legacy).expect("legacy 2d scene parses");
    match doc.entities[0].components.get("sprite").unwrap() {
        Component::Sprite(sp) => {
            assert_eq!(sp.normal_map, None);
            assert!(!sp.lit);
            assert!(!sp.occluder);
        }
        other => panic!("unexpected: {other:?}"),
    }
    match doc.entities[0].components.get("collider").unwrap() {
        Component::Collider(c) => {
            assert_eq!(c.collision_layer, 1);
            assert_eq!(c.collision_mask, u32::MAX);
        }
        other => panic!("unexpected: {other:?}"),
    }
    let ser_legacy = doc.to_canonical_json().unwrap();
    for absent in [
        "normalMap",
        "lit",
        "occluder",
        "collisionLayer",
        "collisionMask",
    ] {
        assert!(
            !ser_legacy.contains(absent),
            "unexpected {absent} in legacy JSON"
        );
    }

    // 2. Full v2.2.0 scene with light2d, parallax2d, normal maps, collision layer/mask, and joint aliases.
    let v22 = r##"{
        "schemaVersion": 1,
        "meta": { "name": "V22 Demo", "space": "2d" },
        "entities": [
            {
                "id": "torch",
                "name": "Torch",
                "components": {
                    "light2d": {
                        "kind": "spot",
                        "color": "#ffb347",
                        "intensity": 2.5,
                        "radius": 9.0,
                        "coneAngleDeg": 60.0,
                        "direction": [1.0, -0.5],
                        "castShadows": true,
                        "shadowSoftness": 0.2,
                        "height": 1.5
                    }
                }
            },
            {
                "id": "bg",
                "name": "BG",
                "components": {
                    "sprite": { "color": "#112233", "size": [10, 5], "normalMap": "n_tex", "lit": true, "occluder": true },
                    "parallax2d": { "scrollScale": [0.25, 0.1], "repeatSize": [16.0, 0.0], "autoscroll": [0.1, 0.0], "offset": [0.0, 1.0] }
                }
            },
            {
                "id": "tm",
                "name": "TM",
                "components": {
                    "tilemap": { "tileset": "t", "normalTileset": "nt", "lit": true, "occluders": true, "legend": {"#": 0}, "layers": [] }
                }
            },
            {
                "id": "a",
                "name": "A",
                "components": { "rigidbody": { "kind": "static" } }
            },
            {
                "id": "b",
                "name": "B",
                "components": {
                    "rigidbody": { "kind": "dynamic" },
                    "collider": { "shape": "circle2d", "radius": 0.5, "collisionLayer": 4, "collisionMask": 0 },
                    "joint": { "kind": "revolute", "targetEntity": "a", "localAnchorA": [0, 0.5, 0], "limits": [-1.0, 1.0], "motorTargetVelocity": 2.0, "motorMaxForce": 30.0 }
                }
            }
        ]
    }"##;
    let parsed = parse_scene_json(v22).expect("v2.2 scene parses");
    let rt = parse_scene_json(&parsed.to_canonical_json().unwrap()).unwrap();
    assert_eq!(rt, parsed);
    match parsed.entities[0].components.get("light2d").unwrap() {
        Component::Light2d(l) => assert_eq!(l.kind, Light2dKind::Spot),
        other => panic!("unexpected: {other:?}"),
    }
    match parsed.entities[4].components.get("joint").unwrap() {
        Component::Joint(j) => assert_eq!(j.kind, JointKind::Hinge),
        other => panic!("unexpected: {other:?}"),
    }

    // 3. Components, rules #68..#71, freeze, docs.
    assert_eq!(list_components().len(), 48);
    for code in [
        "light2d-config-invalid",
        "parallax2d-config-invalid",
        "joint-config-invalid",
        "collision-layer-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "2.2.0");
    }
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.contract_version, "3.4.0");
    assert_eq!(snap.component_kinds.len(), 48);
    assert_eq!(snap.rule_codes.len(), 108);
    let md = render_for_ai_markdown();
    for needle in ["v2.2.0", "light2d", "parallax2d", "joint", "collisionLayer"] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v23_anim_graph_ik_decal_and_reflection_probe_contract_roundtrip() {
    use zulvox_contract::{
        AnimBlendTree, AnimConditionOp, AnimParamDef, AssetKind, Component, DecalComponent,
        ReflectionProbeShape, RuleSeverity, build_contract_freeze_snapshot, find_rule,
        list_components, parse_anim_graph_json,
    };

    // 1. Legacy v2.2.0 animator without graph/ikChains parses cleanly and omits new defaults.
    let legacy_scene_json = r##"{
        "schemaVersion": 1,
        "meta": { "name": "Legacy 3D", "space": "3d", "tickRate": 60 },
        "assets": {},
        "entities": [
            {
                "id": "hero",
                "name": "Hero",
                "transform": { "position": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] },
                "components": {
                    "animator": { "clip": "idle", "playing": true, "loop": true, "speed": 1.0, "blendS": 0.15, "autoLocomotion": true }
                }
            }
        ]
    }"##;
    let legacy = parse_scene_json(legacy_scene_json).expect("legacy v2.2.0 scene parses");
    let legacy_ser = serde_json::to_value(&legacy).unwrap();
    let anim_json = &legacy_ser["entities"][0]["components"]["animator"];
    assert!(anim_json.get("graph").is_none());
    assert!(anim_json.get("ikChains").is_none());

    // 2. AnimGraphDocument with 1D & 2D blend trees, transitions, and event markers roundtrips.
    let graph_json = r##"{
        "schemaVersion": 1,
        "id": "hero_locomotion",
        "defaultState": "locomotion",
        "parameters": {
            "speed": { "type": "float", "default": 0.0 },
            "grounded": { "type": "bool", "default": true }
        },
        "states": {
            "locomotion": {
                "blendTree": {
                    "kind": "1d",
                    "param": "speed",
                    "children": [
                        { "clip": "idle", "threshold": 0.0 },
                        { "clip": "walk", "threshold": 2.5 }
                    ]
                },
                "loop": true,
                "events": [
                    { "name": "footstep", "timeNorm": 0.25, "data": { "foot": "left" } }
                ]
            },
            "strafe": {
                "blendTree": {
                    "kind": "2d",
                    "paramX": "speed",
                    "paramY": "speed",
                    "children": [
                        { "clip": "idle", "position": [0.0, 0.0] },
                        { "clip": "walk", "position": [1.0, 0.0] }
                    ]
                }
            },
            "jump": { "clip": "jump", "loop": false }
        },
        "transitions": [
            {
                "from": "locomotion",
                "to": "jump",
                "crossfadeS": 0.1,
                "priority": 10,
                "conditions": [
                    { "param": "grounded", "op": "eq", "boolValue": false }
                ]
            },
            {
                "from": "jump",
                "to": "locomotion",
                "exitTime": 0.9,
                "conditions": [
                    { "param": "grounded", "op": "eq", "boolValue": true }
                ]
            }
        ]
    }"##;
    let graph = parse_anim_graph_json(graph_json).expect("anim graph parses");
    assert_eq!(graph.default_state, "locomotion");
    assert!(matches!(
        graph.parameters.get("speed"),
        Some(AnimParamDef::Float { .. })
    ));
    assert!(matches!(
        graph.states["locomotion"].blend_tree,
        Some(AnimBlendTree::OneD { .. })
    ));
    assert!(matches!(
        graph.states["strafe"].blend_tree,
        Some(AnimBlendTree::TwoD { .. })
    ));
    assert_eq!(graph.transitions[0].conditions[0].op, AnimConditionOp::Eq);
    let rt_graph = parse_anim_graph_json(&serde_json::to_string(&graph).unwrap()).unwrap();
    assert_eq!(rt_graph, graph);

    // 3. Full v2.3.0 scene with animgraph asset, IK chains, decal, reflectionProbe, and VG flags.
    let v23_json = r##"{
        "schemaVersion": 1,
        "meta": {
            "name": "M3 Scene",
            "space": "3d",
            "tickRate": 60,
            "environment": {
                "virtualGeometry": {
                    "enabled": true,
                    "clusterSize": 64,
                    "gpuCull": true,
                    "hiZOcclusion": false
                }
            }
        },
        "assets": {
            "hero_graph": { "kind": "animgraph", "path": "assets/hero.anim.json" },
            "decal_tex": { "kind": "texture", "path": "assets/medallion.png" }
        },
        "entities": [
            {
                "id": "hero",
                "name": "Hero",
                "transform": { "position": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] },
                "components": {
                    "animator": {
                        "graph": "hero_graph",
                        "ikChains": [
                            { "name": "foot_l", "rootJoint": "leg_l", "tipJoint": "leg_l", "tipOffset": [0, -0.8, 0], "weight": 0.75 }
                        ]
                    }
                }
            },
            {
                "id": "floor_decal",
                "name": "Medallion Decal",
                "transform": { "position": [0, 0.1, 0], "rotation": [0, 0, 0, 1], "scale": [2, 1, 2] },
                "components": {
                    "decal": { "texture": "decal_tex", "opacity": 0.9, "sortOrder": 1 }
                }
            },
            {
                "id": "courtyard_probe",
                "name": "Courtyard Probe",
                "transform": { "position": [0, 2, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] },
                "components": {
                    "reflectionProbe": { "shape": "box", "extents": [8, 4, 8], "preset": "studio", "tint": "#ffe4b5", "resolution": 64 }
                }
            }
        ]
    }"##;
    let parsed = parse_scene_json(v23_json).expect("v2.3.0 scene parses");
    assert_eq!(parsed.assets["hero_graph"].kind, AssetKind::AnimGraph);
    let vg = parsed
        .meta
        .environment
        .as_ref()
        .unwrap()
        .virtual_geometry
        .as_ref()
        .unwrap();
    assert!(vg.gpu_cull);
    assert!(!vg.hi_z_occlusion);
    match parsed.entities[1].components.get("decal").unwrap() {
        Component::Decal(d) => assert_eq!(
            d,
            &DecalComponent {
                texture: Some("decal_tex".to_string()),
                color: "#ffffff".to_string(),
                opacity: 0.9,
                metallic: None,
                roughness: None,
                normal_angle_fade_deg: 75.0,
                sort_order: 1,
            }
        ),
        other => panic!("unexpected: {other:?}"),
    }
    match parsed.entities[2]
        .components
        .get("reflectionProbe")
        .unwrap()
    {
        Component::ReflectionProbe(p) => {
            assert_eq!(p.shape, ReflectionProbeShape::Box);
            assert_eq!(p.resolution, 64);
        }
        other => panic!("unexpected: {other:?}"),
    }

    // 4. Components, rules #72..#75, freeze, docs.
    assert_eq!(list_components().len(), 48);
    for code in [
        "anim-graph-invalid",
        "ik-chain-invalid",
        "decal-config-invalid",
        "reflection-probe-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "2.3.0");
    }
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.contract_version, "3.4.0");
    assert_eq!(snap.component_kinds.len(), 48);
    assert_eq!(snap.rule_codes.len(), 108);
    let md = render_for_ai_markdown();
    for needle in ["v2.3.0", "decal", "reflectionProbe", "ikChains", "gpuCull"] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v24_ui_widgets_focus_moving_platforms_and_sequencer_roundtrip() {
    use zulvox_contract::{
        AssetKind, Component, RuleSeverity, SequenceEasing, UiDocument, UiNodeKind, find_rule,
        list_components, parse_scene_json, parse_sequence_json,
    };

    let seq_json = r#"{
        "schemaVersion": 1,
        "id": "lift_seq",
        "durationS": 4.0,
        "loop": true,
        "tracks": [{
            "targetEntity": "lift",
            "property": "position",
            "keyframes": [
                { "timeS": 0.0, "vec3": [0.0, 0.0, 0.0], "easing": "ease-in-out" },
                { "timeS": 2.0, "vec3": [0.0, 3.0, 0.0], "easing": "linear" }
            ]
        }],
        "events": [{ "timeS": 2.0, "name": "docked" }]
    }"#;
    let seq = parse_sequence_json(seq_json).expect("sequence parses");
    assert_eq!(seq.id, "lift_seq");
    assert!(seq.looped);
    assert_eq!(seq.tracks[0].keyframes[0].easing, SequenceEasing::EaseInOut);

    let ui_json = r#"{
        "schemaVersion": 1,
        "id": "hud_v24",
        "name": "HUD",
        "root": {
            "id": "root",
            "kind": "scroll-view",
            "scrollY": 0.0,
            "style": {
                "overflowY": "scroll",
                "transitions": [{ "property": "opacity", "durationMs": 180.0 }]
            },
            "children": [
                {
                    "id": "vol",
                    "kind": "slider",
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "value": 0.8,
                    "action": "ui-audio-bus:master",
                    "focusable": true,
                    "focusNeighbors": { "down": "mute" }
                },
                { "id": "mute", "kind": "toggle", "checked": false, "text": "Mute" },
                { "id": "mode", "kind": "dropdown", "options": ["Windowed", "Borderless"], "selectedIndex": 0 },
                { "id": "name", "kind": "text-input", "placeholder": "Hero", "maxLength": 24 }
            ]
        }
    }"#;
    let ui: UiDocument = serde_json::from_str(ui_json).expect("ui v24 parses");
    assert_eq!(ui.root.kind, UiNodeKind::ScrollView);
    assert_eq!(ui.root.children.len(), 4);
    assert!(zulvox_contract::is_builtin_ui_action("ui-audio-bus:master"));
    assert!(zulvox_contract::is_builtin_ui_action(
        "ui-audio-bus:sfx:0.5"
    ));
    assert!(!zulvox_contract::is_builtin_ui_action(
        "ui-audio-bus:invalid"
    ));
    assert!(!zulvox_contract::is_builtin_ui_action(
        "ui-audio-bus:master:2.0"
    ));

    let scene_json = r#"{
        "schemaVersion": 1,
        "meta": { "name": "v24", "space": "3d" },
        "assets": {
            "lift_seq": { "kind": "sequence", "path": "assets/lift.seq.json" }
        },
        "entities": [{
            "id": "lift",
            "name": "Lift",
            "transform": { "position": [0,0,0], "rotation": [0,0,0,1], "scale": [1,1,1] },
            "components": {
                "sequencer": { "sequence": "lift_seq", "playing": true, "loop": true, "speed": 1.0 }
            }
        }, {
            "id": "hero",
            "name": "Hero",
            "transform": { "position": [0,1,0], "rotation": [0,0,0,1], "scale": [1,1,1] },
            "components": {
                "controller": { "kind": "character3d", "speed": 5.0 }
            }
        }]
    }"#;
    let scene = parse_scene_json(scene_json).expect("v24 scene parses");
    assert_eq!(scene.assets["lift_seq"].kind, AssetKind::Sequence);
    assert!(matches!(
        scene.entities[0].components.get("sequencer"),
        Some(Component::Sequencer(_))
    ));
    match scene.entities[1].components.get("controller").unwrap() {
        Component::Controller(c) => assert!(c.carry_on_moving_platforms),
        other => panic!("unexpected: {other:?}"),
    }

    assert_eq!(list_components().len(), 48);
    for code in [
        "ui-widget-invalid",
        "ui-focus-neighbor-invalid",
        "sequence-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "2.4.0");
    }
    let md = render_for_ai_markdown();
    for needle in [
        "v2.4.0",
        "sequencer",
        "carryOnMovingPlatforms",
        "scroll-view",
        "ui-audio-bus",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v25_audio_zones_adaptive_music_slice_ui_and_ktx2_rules() {
    use zulvox_contract::{Component, RuleSeverity, UiDocument, find_rule};
    let scene_json = r#"{
        "schemaVersion": 1,
        "meta": { "name": "v25", "space": "3d" },
        "assets": {
            "mus_explore": { "kind": "audio", "path": "assets/sfx/explore.wav" }
        },
        "entities": [{
            "id": "sanctum_zone",
            "name": "Sanctum Zone",
            "components": {
                "audioZone": {
                    "shape": "sphere",
                    "radius": 8.0,
                    "reverbPreset": "sanctum",
                    "reverbWet": 0.4,
                    "lowPassHz": 4200.0
                },
                "adaptiveMusic": {
                    "bpm": 100.0,
                    "beatsPerBar": 4,
                    "crossfadeBeats": 2.0,
                    "activeState": "explore",
                    "stems": [{
                        "name": "explore",
                        "asset": "mus_explore",
                        "states": { "explore": 1.0, "sanctum": 0.25 }
                    }]
                }
            }
        }]
    }"#;
    let scene = parse_scene_json(scene_json).expect("v25 scene parses");
    assert!(matches!(
        scene.entities[0].components.get("audioZone"),
        Some(Component::AudioZone(_))
    ));
    assert!(matches!(
        scene.entities[0].components.get("adaptiveMusic"),
        Some(Component::AdaptiveMusic(_))
    ));
    let ui: UiDocument = serde_json::from_str(
        r#"{
            "schemaVersion": 1,
            "id": "hud_v25",
            "name": "HUD v25",
            "root": {
                "id": "panel",
                "kind": "panel",
                "imageAsset": "frame_tex",
                "style": { "width": 200.0, "height": 80.0, "slice": [8.0, 8.0, 8.0, 8.0] }
            }
        }"#,
    )
    .expect("v25 ui parses");
    assert_eq!(ui.root.style.slice, Some([8.0, 8.0, 8.0, 8.0]));
    assert_eq!(ui.root.image_asset.as_deref(), Some("frame_tex"));
    for code in [
        "audio-zone-invalid",
        "adaptive-music-invalid",
        "texture-ktx2-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "2.5.0");
    }
    let md = render_for_ai_markdown();
    for needle in [
        "v2.5.0",
        "audioZone",
        "adaptiveMusic",
        "texture-ktx2-invalid",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v26_material_trail_and_fog_volume_contracts() {
    use zulvox_contract::{
        Component, FogVolumeComponent, FogVolumeShape, RuleSeverity, TrailComponent, find_rule,
        parse_material_json,
    };

    let mat = parse_material_json(
        r##"{
            "schemaVersion": 1,
            "id": "brass",
            "name": "Observatory Brass",
            "color": "#d4a64a",
            "metallic": 0.9,
            "roughness": 0.25,
            "shaderParams": { "p0": [1.0, 2.0, 3.0, 4.0] }
        }"##,
    )
    .expect("material doc parses");
    assert_eq!(mat.base_color.as_deref(), Some("#d4a64a"));
    assert_eq!(mat.metallic, Some(0.9));

    let trail = Component::Trail(TrailComponent::default());
    assert_eq!(trail.kind_name(), "trail");
    let fog = Component::FogVolume(FogVolumeComponent {
        shape: FogVolumeShape::Sphere,
        ..FogVolumeComponent::default()
    });
    assert_eq!(fog.kind_name(), "fogVolume");

    for code in ["material-invalid", "trail-invalid", "fog-volume-invalid"] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "2.6.0");
    }
    let md = render_for_ai_markdown();
    for needle in [
        "v2.6.0",
        "MaterialDocument",
        "trail",
        "fogVolume",
        "material-invalid",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v27_behavior_nav_spline_foliage_contracts() {
    use zulvox_contract::{
        BehaviorComponent, CONTRACT_FROZEN_VERSION, Component, FoliageScatterComponent,
        NavCostZoneComponent, NavLinkComponent, NavObstacleComponent, RuleSeverity,
        SplineComponent, SplineKind, all_rules, build_contract_freeze_snapshot,
        evaluate_spline_local, find_rule, list_components, parse_behavior_tree_json,
        sample_spline_world,
    };

    assert_eq!(CONTRACT_FROZEN_VERSION, "3.4.0");
    assert_eq!(list_components().len(), 48);
    assert_eq!(all_rules().len(), 108);
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.schemas.len(), 14);
    assert!(snap.schemas.contains_key("BehaviorTreeDocument"));

    let bt = parse_behavior_tree_json(
        r##"{
            "schemaVersion": 1,
            "id": "patrol_bt",
            "name": "Patrol BT",
            "initialBlackboard": { "alert": false, "patrolIdx": 0.0, "home": [0.0, 0.0, 0.0] },
            "root": {
                "kind": "selector",
                "id": "root",
                "children": [
                    {
                        "kind": "sequence",
                        "id": "seq",
                        "children": [
                            { "kind": "wait", "id": "w1", "durationS": 0.5 },
                            { "kind": "emit-event", "id": "ev", "event": "patrol-ping" }
                        ]
                    }
                ]
            }
        }"##,
    )
    .expect("behavior tree parses");
    assert_eq!(bt.root.id(), "root");

    let sp = SplineComponent {
        kind: SplineKind::CatmullRom,
        points: vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 4.0]],
        closed: false,
        world_space: false,
        samples_per_segment: 12,
    };
    let s0 = evaluate_spline_local(sp.kind, &sp.points, false, 12, 0.0).unwrap();
    let s1 = sample_spline_world(
        &sp,
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        0.5,
    )
    .unwrap();
    assert!(s0.length > 5.0);
    assert!(s1.position[0] > 1.0);

    assert_eq!(
        Component::Behavior(BehaviorComponent::default()).kind_name(),
        "behavior"
    );
    assert_eq!(
        Component::NavObstacle(NavObstacleComponent::default()).kind_name(),
        "navObstacle"
    );
    assert_eq!(
        Component::NavLink(NavLinkComponent::default()).kind_name(),
        "navLink"
    );
    assert_eq!(
        Component::NavCostZone(NavCostZoneComponent::default()).kind_name(),
        "navCostZone"
    );
    assert_eq!(Component::Spline(sp).kind_name(), "spline");
    assert_eq!(
        Component::Foliage(FoliageScatterComponent::default()).kind_name(),
        "foliage"
    );

    for code in [
        "behavior-invalid",
        "nav-obstacle-invalid",
        "nav-link-invalid",
        "spline-invalid",
        "foliage-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "2.7.0");
    }
    let md = render_for_ai_markdown();
    for needle in [
        "v2.7.0",
        "BehaviorTreeDocument",
        "navObstacle",
        "navLink",
        "spline",
        "foliage",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v30_dialogue_vcam_bone_socket_contracts() {
    use zulvox_contract::{
        BoneSocketComponent, CONTRACT_FROZEN_VERSION, CameraBlendCurve, Component,
        DialogueComponent, RuleSeverity, VirtualCameraComponent, VirtualCameraMode, all_rules,
        build_contract_freeze_snapshot, find_rule, is_builtin_ui_action, list_components,
        parse_dialogue_json, render_for_ai_markdown,
    };

    assert_eq!(CONTRACT_FROZEN_VERSION, "3.4.0");
    assert_eq!(list_components().len(), 48);
    assert_eq!(all_rules().len(), 108);
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.schemas.len(), 14);
    assert!(snap.schemas.contains_key("DialogueDocument"));

    let dlg = parse_dialogue_json(
        r##"{
            "schemaVersion": 1,
            "id": "briefing",
            "name": "Sentinel Briefing",
            "entryNode": "greet",
            "nodes": [
                {
                    "id": "greet",
                    "speakerKey": "@dlg.speaker",
                    "lineKey": "@dlg.greet",
                    "choices": [
                        {
                            "id": "ok",
                            "textKey": "@dlg.ok",
                            "next": "done",
                            "effects": [{ "op": "set-flag", "key": "briefed", "value": true }]
                        }
                    ]
                },
                {
                    "id": "done",
                    "speakerKey": "@dlg.speaker",
                    "lineKey": "@dlg.done",
                    "end": true
                }
            ]
        }"##,
    )
    .expect("dialogue parses");
    assert_eq!(dlg.nodes.len(), 2);

    assert_eq!(
        Component::Dialogue(DialogueComponent::default()).kind_name(),
        "dialogue"
    );
    let vc = VirtualCameraComponent {
        mode: VirtualCameraMode::Follow,
        blend_curve: CameraBlendCurve::Cubic,
        ..Default::default()
    };
    assert_eq!(Component::VirtualCamera(vc).kind_name(), "virtualCamera");
    assert_eq!(
        Component::BoneSocket(BoneSocketComponent::default()).kind_name(),
        "boneSocket"
    );

    assert!(is_builtin_ui_action("ui-dialogue-advance"));
    assert!(is_builtin_ui_action("ui-dialogue-choose:0"));
    assert!(is_builtin_ui_action("ui-dialogue-close"));
    assert!(!is_builtin_ui_action("ui-dialogue-choose:99"));

    for code in [
        "dialogue-invalid",
        "virtual-camera-invalid",
        "bone-socket-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "3.0.0");
    }

    let md = render_for_ai_markdown();
    for needle in [
        "v3.0.0",
        "DialogueDocument",
        "virtualCamera",
        "boneSocket",
        "ui-dialogue-advance",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v31_stream_spritesheet_input_contracts() {
    use zulvox_contract::{
        CONTRACT_FROZEN_VERSION, Component, ControllerComponent, InputActionTrigger,
        InputTriggerKind, RuleSeverity, SpriteAnimatorComponent, StreamVolumeComponent,
        StreamVolumeShape, all_rules, build_contract_freeze_snapshot, find_rule,
        is_builtin_ui_action, list_components, parse_spritesheet_json, render_for_ai_markdown,
    };

    assert_eq!(CONTRACT_FROZEN_VERSION, "3.4.0");
    assert_eq!(list_components().len(), 48);
    assert_eq!(all_rules().len(), 108);
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.schemas.len(), 14);
    assert!(snap.schemas.contains_key("SpriteSheetDocument"));

    let sheet = parse_spritesheet_json(
        r#"{
            "schemaVersion": 1,
            "id": "explorer_sheet",
            "name": "Explorer Sheet",
            "texture": "explorer_sheet_tex",
            "sheetWidth": 64,
            "sheetHeight": 16,
            "frameWidth": 16,
            "frameHeight": 16,
            "columns": 4,
            "rows": 1,
            "clips": [
                { "name": "idle", "frames": [0], "fps": 4, "loop": true },
                { "name": "walk", "frames": [1, 2], "fps": 8, "loop": true, "events": [{ "frame": 1, "event": "step" }] }
            ]
        }"#,
    )
    .expect("spritesheet parses");
    assert_eq!(sheet.frame_count(), 4);
    assert_eq!(sheet.frame_uv_rect(1), Some([0.25, 0.0, 0.5, 1.0]));

    assert_eq!(
        Component::StreamVolume(StreamVolumeComponent {
            shape: StreamVolumeShape::Box,
            sub_scene: "scenes/vault.scene.json".to_string(),
            prefix: "vault".to_string(),
            ..Default::default()
        })
        .kind_name(),
        "streamVolume"
    );
    assert_eq!(
        Component::SpriteAnimator(SpriteAnimatorComponent {
            sheet: "explorer_sheet".to_string(),
            ..Default::default()
        })
        .kind_name(),
        "spriteAnimator"
    );

    let ctrl = ControllerComponent::default();
    assert_eq!(ctrl.coyote_time_s, 0.0);
    assert_eq!(ctrl.jump_buffer_s, 0.0);
    let trig = InputActionTrigger {
        kind: InputTriggerKind::DoubleTap,
        hold_s: None,
        window_s: Some(0.28),
        chord_with: None,
    };
    assert_eq!(trig.kind, InputTriggerKind::DoubleTap);

    assert!(is_builtin_ui_action(
        "ui-scene-load:scenes/title.scene.json"
    ));
    assert!(!is_builtin_ui_action("ui-scene-load:../secret.scene.json"));
    assert!(!is_builtin_ui_action("ui-scene-load:scenes/bad.json"));
    assert!(is_builtin_ui_action("ui-input-rebind:jump"));
    assert!(!is_builtin_ui_action("ui-input-rebind:bad key"));
    assert!(is_builtin_ui_action("ui-input-rebind-reset"));

    for code in [
        "scene-ref-invalid",
        "stream-volume-invalid",
        "spritesheet-invalid",
        "input-binding-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "3.1.0");
    }

    let md = render_for_ai_markdown();
    for needle in [
        "v3.1.0",
        "SpriteSheetDocument",
        "streamVolume",
        "spriteAnimator",
        "ui-scene-load:",
        "ui-input-rebind:",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v32_combat_inventory_and_physics_contracts() {
    use zulvox_contract::{
        CONTRACT_FROZEN_VERSION, Component, DestructibleComponent, ForceVolumeComponent,
        HitboxComponent, HurtboxComponent, InventoryComponent, RuleSeverity, StatsComponent,
        VehicleComponent, all_rules, build_contract_freeze_snapshot, find_rule, list_components,
        parse_dialogue_json, parse_items_json, render_for_ai_markdown,
    };

    assert_eq!(CONTRACT_FROZEN_VERSION, "3.4.0");
    assert_eq!(list_components().len(), 48);
    assert_eq!(all_rules().len(), 108);
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.schemas.len(), 14);
    assert!(snap.schemas.contains_key("ItemDatabaseDocument"));

    let db = parse_items_json(
        r##"{
            "schemaVersion": 1,
            "id": "test_items",
            "name": "Test Items",
            "items": [
                { "id": "relic_lantern", "nameKey": "@item.lantern", "equipSlot": "hand_r", "meshAsset": "builtin:sphere", "statModifiers": { "defense": 3 } },
                { "id": "aether_shard", "nameKey": "@item.shard", "stackable": true, "maxStack": 25 }
            ],
            "lootTables": [
                { "id": "urn_loot", "rolls": 2, "entries": [{ "item": "aether_shard", "weight": 1.0, "minCount": 1, "maxCount": 3 }] }
            ]
        }"##,
    )
    .expect("items db parses");
    assert_eq!(db.items.len(), 2);
    assert_eq!(db.loot_tables.len(), 1);

    let dlg = parse_dialogue_json(
        r##"{
            "schemaVersion": 1,
            "id": "shop",
            "name": "Shop",
            "entryNode": "ask",
            "nodes": [
                {
                    "id": "ask",
                    "speakerKey": "@s",
                    "lineKey": "@l",
                    "choices": [{
                        "id": "trade",
                        "textKey": "@t",
                        "condition": { "item": "aether_shard", "minCount": 1 },
                        "effects": [
                            { "op": "take-item", "item": "aether_shard", "count": 1 },
                            { "op": "give-item", "item": "relic_lantern", "count": 1 }
                        ]
                    }]
                }
            ]
        }"##,
    )
    .expect("dialogue item ops parse");
    assert_eq!(dlg.nodes[0].choices.len(), 1);

    assert_eq!(
        Component::Stats(StatsComponent::default()).kind_name(),
        "stats"
    );
    assert_eq!(
        Component::Hitbox(HitboxComponent::default()).kind_name(),
        "hitbox"
    );
    assert_eq!(
        Component::Hurtbox(HurtboxComponent::default()).kind_name(),
        "hurtbox"
    );
    assert_eq!(
        Component::Inventory(InventoryComponent {
            database: "test_items".to_string(),
            ..Default::default()
        })
        .kind_name(),
        "inventory"
    );
    assert_eq!(
        Component::ForceVolume(ForceVolumeComponent::default()).kind_name(),
        "forceVolume"
    );
    assert_eq!(
        Component::Vehicle(VehicleComponent::default()).kind_name(),
        "vehicle"
    );
    assert_eq!(
        Component::Destructible(DestructibleComponent::default()).kind_name(),
        "destructible"
    );

    for code in [
        "stats-invalid",
        "combat-box-invalid",
        "items-inventory-invalid",
        "force-volume-invalid",
        "vehicle-destructible-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "3.2.0");
    }

    let md = render_for_ai_markdown();
    for needle in [
        "v3.2.0",
        "ItemDatabaseDocument",
        "stats",
        "hitbox",
        "hurtbox",
        "inventory",
        "forceVolume",
        "vehicle",
        "destructible",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v33_gpu_particles_splat_postfx_outline_contracts() {
    use zulvox_contract::{
        AssetKind, CONTRACT_FROZEN_VERSION, Component, GpuParticlePreset, GpuParticlesComponent,
        MeshComponent, OutlineConfig, PostFxVolumeComponent, RuleSeverity, SpriteComponent,
        TerrainComponent, TerrainSplatBrushOp, TerrainSplatLayer, all_rules,
        build_contract_freeze_snapshot, find_rule, list_components, render_for_ai_markdown,
    };

    assert_eq!(CONTRACT_FROZEN_VERSION, "3.4.0");
    assert_eq!(list_components().len(), 48);
    assert_eq!(all_rules().len(), 108);
    assert_eq!(build_contract_freeze_snapshot().schemas.len(), 14);

    let gp = GpuParticlesComponent {
        preset: GpuParticlePreset::Spores,
        count: 8192,
        ..Default::default()
    };
    assert_eq!(Component::GpuParticles(gp).kind_name(), "gpuParticles");
    assert_eq!(
        Component::PostFxVolume(PostFxVolumeComponent::default()).kind_name(),
        "postFxVolume"
    );

    let mut mesh = MeshComponent::default();
    mesh.outline = Some(OutlineConfig::default());
    assert_eq!(mesh.outline.as_ref().unwrap().width_px, 2.5);
    let mut spr = SpriteComponent::default();
    spr.outline = Some(OutlineConfig::default());
    assert!(spr.outline.unwrap().enabled);

    let tc = TerrainComponent {
        splat_layers: vec![TerrainSplatLayer {
            name: "grass".to_string(),
            albedo_map: None,
            normal_map: None,
            color: "#3f6212".to_string(),
            roughness: 0.85,
            metallic: 0.02,
            uv_scale: 8.0,
            min_height: None,
            max_height: None,
            min_slope_deg: None,
            max_slope_deg: Some(28.0),
        }],
        triplanar_enabled: true,
        triplanar_slope_threshold_deg: 30.0,
        splat_ops: vec![TerrainSplatBrushOp {
            x: 0.0,
            z: 0.0,
            radius: 3.0,
            layer: 0,
            strength: 0.8,
            falloff: 1.5,
        }],
        ..Default::default()
    };
    assert!(tc.triplanar_enabled);
    assert_eq!(serde_json::to_string(&AssetKind::Lut).unwrap(), "\"lut\"");

    for code in [
        "gpu-particles-invalid",
        "terrain-splat-invalid",
        "postfx-volume-invalid",
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, RuleSeverity::Error);
        assert_eq!(r.since, "3.3.0");
    }

    let md = render_for_ai_markdown();
    for needle in [
        "v3.3.0",
        "gpuParticles",
        "postFxVolume",
        "splatLayers",
        "outline",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v34_net_lobby_and_ui_actions_contract() {
    use zulvox_contract::{
        CONTRACT_FROZEN_VERSION, MultiplayerConfig, NetLobbyConfig, RuleSeverity, all_rules,
        build_contract_freeze_snapshot, find_rule, is_builtin_ui_action, list_components,
        render_for_ai_markdown,
    };

    assert_eq!(CONTRACT_FROZEN_VERSION, "3.4.0");
    assert_eq!(list_components().len(), 48);
    assert_eq!(all_rules().len(), 108);
    assert_eq!(build_contract_freeze_snapshot().schemas.len(), 14);

    let mp = MultiplayerConfig {
        lobby: Some(NetLobbyConfig {
            room_code: Some("OBSERVATORY".to_string()),
            relay_url: Some("ws://127.0.0.1:7802".to_string()),
            ..NetLobbyConfig::default()
        }),
        ..MultiplayerConfig::default()
    };
    let rt: MultiplayerConfig = serde_json::from_str(&serde_json::to_string(&mp).unwrap()).unwrap();
    assert_eq!(rt, mp);

    for act in [
        "ui-net-host",
        "ui-net-ready",
        "ui-net-leave",
        "ui-net-join:127.0.0.1:7800",
        "ui-net-join:spectator:127.0.0.1:7800",
        "ui-net-join:ws://127.0.0.1:7802/ws/relay/room1",
    ] {
        assert!(is_builtin_ui_action(act), "expected builtin action: {act}");
    }
    assert!(!is_builtin_ui_action("ui-net-join:"));
    assert!(!is_builtin_ui_action("ui-net-join:bad addr"));

    let r = find_rule("net-lobby-config-invalid").expect("rule #105");
    assert_eq!(r.severity, RuleSeverity::Error);
    assert_eq!(r.since, "3.4.0");

    let md = render_for_ai_markdown();
    for needle in [
        "v3.4.0",
        "net-lobby-config-invalid",
        "ui-net-host",
        "write_json_asset",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
}

#[test]
fn v34_gap1_to_gap11_contracts_and_backwards_compat() {
    use std::collections::BTreeMap;
    use zulvox_contract::{
        AdaptiveStemSyncMode, Component, FontDocument, ProjectManifest, RuleSeverity, SceneKind,
        UiDocument, UiImageRendering, UiProgressOrientation, all_rules,
        build_contract_freeze_snapshot, component_meta, compose_custom_pbr_wgsl, find_rule,
        parse_font_json, parse_manifest_json, parse_scene_json, render_for_ai_markdown,
        shader_template_source,
    };

    assert_eq!(all_rules().len(), 108);
    let snap = build_contract_freeze_snapshot();
    assert_eq!(snap.schemas.len(), 14);
    assert!(snap.schemas.contains_key("FontDocument"));

    // 1. FontDocument parsing (grid + explicit glyphs) and strict unknown-field rejection.
    let grid_font: FontDocument = parse_font_json(
        r#"{
            "schemaVersion": 1,
            "texture": "pixel_font_tex",
            "lineHeight": 10.0,
            "baseSize": 8.0,
            "antiAlias": false,
            "grid": {
                "cellWidth": 8,
                "cellHeight": 10,
                "cols": 16,
                "firstChar": 32,
                "charCount": 95,
                "advancePx": 8.0
            }
        }"#,
    )
    .expect("grid FontDocument parses");
    assert_eq!(grid_font.texture, "pixel_font_tex");
    assert!(!grid_font.anti_alias);
    assert_eq!(grid_font.grid.as_ref().unwrap().cols, 16);

    let glyph_font = parse_font_json(
        r#"{
            "schemaVersion": 1,
            "texture": "fonts/hud.png",
            "lineHeight": 16.0,
            "glyphs": {
                "65": { "x": 0, "y": 0, "width": 10, "height": 14, "xOffset": 1.0, "yOffset": 1.0, "xAdvance": 11.0 }
            }
        }"#,
    )
    .expect("glyph FontDocument parses");
    assert_eq!(glyph_font.glyphs["65"].x_advance, 11.0);
    assert!(
        parse_font_json(r#"{"schemaVersion":1,"texture":"t","lineHeight":8,"bogus":1}"#).is_err()
    );

    // 2. ProjectManifest ui.defaultFontAsset backward compatibility and roundtrip.
    let manifest: ProjectManifest = parse_manifest_json(
        r#"{
            "schemaVersion": 1,
            "name": "FontTest",
            "kind": "2d",
            "startupScene": "scenes/main.scene.json",
            "ui": { "defaultFontAsset": "hud_font" }
        }"#,
    )
    .expect("manifest with defaultFontAsset parses");
    assert_eq!(
        manifest.ui.as_ref().unwrap().default_font_asset.as_deref(),
        Some("hud_font")
    );

    // 3. Legacy scene deserializes with defaults and omits all new GAP-1..11 keys on serialization.
    let legacy_scene = r##"{
        "schemaVersion": 1,
        "meta": { "name": "Legacy", "space": "2d" },
        "entities": [
            {
                "id": "hero",
                "name": "Hero",
                "components": {
                    "sprite": { "color": "#ffffff", "size": [1, 1] },
                    "parallax2d": { "scrollScale": [0.5, 0.5] },
                    "audio": { "asset": "bgm", "loop": true },
                    "adaptiveMusic": {
                        "stems": [{ "name": "main", "asset": "bgm" }]
                    },
                    "script": { "module": "scripts/hero.ts" }
                }
            }
        ],
        "ui": {
            "schemaVersion": 1,
            "id": "hud",
            "name": "HUD",
            "root": {
                "id": "root",
                "kind": "panel",
                "style": { "width": 100, "height": 40 }
            }
        }
    }"##;
    let parsed_legacy = parse_scene_json(legacy_scene).expect("legacy scene parses");
    assert_eq!(parsed_legacy.meta.scene_kind, SceneKind::Gameplay);
    let serialized_legacy = parsed_legacy.to_canonical_json().unwrap();
    for absent in [
        "sceneKind",
        "paletteLut",
        "screenAnchor",
        "screenOffsetPx",
        "loopStartS",
        "loopEndS",
        "loopStartSample",
        "loopEndSample",
        "persistent",
        "syncMode",
        "runWhilePaused",
        "fontAsset",
        "fontAntiAlias",
        "imageRendering",
        "sliceInsetsContent",
        "segments",
        "segmentGapPx",
        "orientation",
        "segmentColor",
        "bindings",
    ] {
        assert!(
            !serialized_legacy.contains(&format!("\"{absent}\"")),
            "legacy canonical JSON unexpectedly emitted '{absent}'"
        );
    }

    // 4. Full GAP-1..11 scene + UI roundtrip.
    let modern_scene = r##"{
        "schemaVersion": 1,
        "meta": { "name": "Cutscene", "space": "2d", "sceneKind": "cutscene" },
        "assets": {
            "hud_font": { "kind": "font", "path": "fonts/hud.font.json" },
            "palette": { "kind": "texture", "path": "assets/palette.png" },
            "sprite_fx": { "kind": "shader", "path": "shaders/fx.shader.wgsl" },
            "bgm": { "kind": "audio", "path": "assets/bgm.wav" }
        },
        "entities": [{
            "id": "actor",
            "name": "Actor",
            "components": {
                "sprite": {
                    "color": "#ffffff",
                    "shader": "sprite_fx",
                    "shaderParams": { "p0": [1, 0, 0, 1] },
                    "paletteLut": "palette"
                },
                "parallax2d": {
                    "scrollScale": [0, 0],
                    "screenAnchor": [0, 1],
                    "screenOffsetPx": [16, -16]
                },
                "audio": {
                    "asset": "bgm",
                    "loop": true,
                    "loopStartS": 1.5,
                    "loopEndS": 12.0,
                    "loopStartSample": 72000,
                    "loopEndSample": 576000,
                    "persistent": true
                },
                "adaptiveMusic": {
                    "persistent": true,
                    "stems": [{
                        "name": "combat",
                        "asset": "bgm",
                        "syncMode": "restart_on_active",
                        "loopStartS": 0.5,
                        "loopEndS": 8.0,
                        "loopStartSample": 24000,
                        "loopEndSample": 384000,
                        "states": { "combat": 1.0 }
                    }]
                },
                "script": {
                    "module": "scripts/pause.ts",
                    "runWhilePaused": true
                }
            }
        }],
        "ui": {
            "schemaVersion": 1,
            "id": "hud",
            "name": "HUD",
            "root": {
                "id": "root",
                "kind": "panel",
                "style": {
                    "width": 200,
                    "height": 80,
                    "slice": [8, 8, 8, 8],
                    "fontAsset": "hud_font",
                    "fontAntiAlias": false,
                    "imageRendering": "pixelated",
                    "sliceInsetsContent": true
                },
                "bindings": { "visible": "{state.pause.open}" },
                "children": [{
                    "id": "hp",
                    "kind": "progress-bar",
                    "value": 10,
                    "max": 28,
                    "segments": 28,
                    "segmentGapPx": 2.0,
                    "orientation": "vertical",
                    "segmentColor": "#38bdf8"
                }]
            }
        }
    }"##;
    let modern = parse_scene_json(modern_scene).expect("modern GAP-1..11 scene parses");
    assert_eq!(modern.meta.scene_kind, SceneKind::Cutscene);
    let ent = &modern.entities[0];
    match ent.components.get("sprite").unwrap() {
        Component::Sprite(s) => {
            assert_eq!(s.shader.as_deref(), Some("sprite_fx"));
            assert_eq!(s.palette_lut.as_deref(), Some("palette"));
            assert_eq!(s.shader_params["p0"], [1.0, 0.0, 0.0, 1.0]);
        }
        other => panic!("unexpected sprite: {other:?}"),
    }
    match ent.components.get("parallax2d").unwrap() {
        Component::Parallax2d(p) => {
            assert_eq!(p.screen_anchor, Some([0.0, 1.0]));
            assert_eq!(p.screen_offset_px, Some([16.0, -16.0]));
        }
        other => panic!("unexpected parallax2d: {other:?}"),
    }
    match ent.components.get("audio").unwrap() {
        Component::Audio(a) => {
            assert!(a.persistent);
            assert_eq!(a.loop_start_s, Some(1.5));
            assert_eq!(a.loop_end_sample, Some(576000));
        }
        other => panic!("unexpected audio: {other:?}"),
    }
    match ent.components.get("adaptiveMusic").unwrap() {
        Component::AdaptiveMusic(am) => {
            assert!(am.persistent);
            assert_eq!(am.stems[0].sync_mode, AdaptiveStemSyncMode::RestartOnActive);
            assert_eq!(am.stems[0].loop_start_sample, Some(24000));
        }
        other => panic!("unexpected adaptiveMusic: {other:?}"),
    }
    match ent.components.get("script").unwrap() {
        Component::Script(sc) => assert!(sc.run_while_paused),
        other => panic!("unexpected script: {other:?}"),
    }
    let ui: &UiDocument = modern.ui.as_ref().unwrap();
    assert_eq!(
        ui.root.style.image_rendering,
        Some(UiImageRendering::Pixelated)
    );
    assert_eq!(ui.root.style.font_anti_alias, Some(false));
    assert_eq!(ui.root.style.slice_insets_content, Some(true));
    assert_eq!(
        ui.root.bindings.get("visible").map(String::as_str),
        Some("{state.pause.open}")
    );
    let bar = &ui.root.children[0];
    assert_eq!(bar.segments, Some(28));
    assert_eq!(bar.segment_gap_px, Some(2.0));
    assert_eq!(bar.orientation, Some(UiProgressOrientation::Vertical));
    assert_eq!(bar.segment_color.as_deref(), Some("#38bdf8"));

    let rt = parse_scene_json(&modern.to_canonical_json().unwrap()).unwrap();
    assert_eq!(rt, modern);

    // 5. Custom 2D sprite shader branch in compose_custom_pbr_wgsl.
    let composed = compose_custom_pbr_wgsl(shader_template_source("crystal_pulse").unwrap());
    assert!(composed.contains("if (d.pbr_flags.z >= 0.5)"));
    assert!(composed.contains("if (shaded.a < 0.01)"));
    assert!(composed.contains("discard;"));
    assert!(composed.contains("vec4<f32>(0.0, 0.0, -1.0, 0.0)"));

    // 6. New rules & explain docs.
    for (code, sev) in [
        ("font-invalid", RuleSeverity::Error),
        ("sprite-hidden-with-script", RuleSeverity::Warning),
        ("ui-slice-overlap", RuleSeverity::Warning),
    ] {
        let r = find_rule(code).expect(code);
        assert_eq!(r.severity, sev);
        assert_eq!(r.since, "3.4.0");
    }
    assert!(
        component_meta("sprite")
            .unwrap()
            .fields
            .iter()
            .any(|f| f.name == "paletteLut")
    );
    assert!(
        component_meta("parallax2d")
            .unwrap()
            .fields
            .iter()
            .any(|f| f.name == "screenAnchor")
    );
    assert!(
        component_meta("audio")
            .unwrap()
            .fields
            .iter()
            .any(|f| f.name == "loopStartSample")
    );
    assert!(
        component_meta("adaptiveMusic")
            .unwrap()
            .fields
            .iter()
            .any(|f| f.name == "persistent")
    );
    assert!(
        component_meta("script")
            .unwrap()
            .fields
            .iter()
            .any(|f| f.name == "runWhilePaused")
    );
    let md = render_for_ai_markdown();
    for needle in [
        "FontDocument",
        "font-invalid",
        "sprite-hidden-with-script",
        "ui-slice-overlap",
        "paletteLut",
        "screenAnchor",
        "runWhilePaused",
    ] {
        assert!(md.contains(needle), "missing '{needle}' in for-ai docs");
    }
    let _ = BTreeMap::<String, String>::new();
}
