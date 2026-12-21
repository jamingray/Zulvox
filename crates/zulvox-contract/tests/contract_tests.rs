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
