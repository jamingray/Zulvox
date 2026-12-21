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
