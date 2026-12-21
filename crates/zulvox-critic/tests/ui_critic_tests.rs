use std::collections::BTreeMap;

use zulvox_contract::{
    ProjectTemplate, UiDocument, UiNode, UiNodeKind, UiStyle, generate_template,
};
use zulvox_critic::{validate_scene_ui, validate_ui};

#[test]
fn validate_scene_ui_passes_when_absent_or_clean() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "UI Test").scene;
    let empty_bindings = BTreeMap::new();

    let absent = validate_scene_ui(&scene, &empty_bindings, None);
    assert!(absent.ok);
    assert_eq!(absent.findings.len(), 0);

    scene
        .meta
        .strings
        .insert("hud.banner".to_string(), "Tick {tick}".to_string());
    scene.ui = Some(UiDocument {
        schema_version: 1,
        id: "hud".to_string(),
        name: "HUD".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            visible: true,
            text: None,
            text_key: None,
            action: None,
            value: None,
            max: None,
            style: UiStyle {
                padding: Some([16.0, 16.0, 16.0, 16.0]),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "banner".to_string(),
                kind: UiNodeKind::Text,
                visible: true,
                text: None,
                text_key: Some("hud.banner".to_string()),
                action: None,
                value: None,
                max: None,
                style: UiStyle {
                    color: Some("#f8fafc".to_string()),
                    font_size: Some(18.0),
                    ..UiStyle::default()
                },
                children: vec![],
            }],
        },
    });

    let mut bindings = BTreeMap::new();
    bindings.insert("tick".to_string(), "12".to_string());
    let clean = validate_scene_ui(&scene, &bindings, None);
    assert!(clean.ok, "expected ok, got {:?}", clean.findings);
    assert_eq!(clean.warnings, 0);
}

#[test]
fn validate_scene_ui_and_validate_ui_report_errors_and_warnings() {
    let mut scene = generate_template(ProjectTemplate::TwoDStarter, "UI Bad").scene;
    let bad_ui = UiDocument {
        schema_version: 1,
        id: "bad_hud".to_string(),
        name: "Bad HUD".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            visible: true,
            text: None,
            text_key: None,
            action: None,
            value: None,
            max: None,
            style: UiStyle::default(),
            children: vec![
                UiNode {
                    id: "missing_lbl".to_string(),
                    kind: UiNodeKind::Text,
                    visible: true,
                    text: None,
                    text_key: Some("no.such.key".to_string()),
                    action: None,
                    value: None,
                    max: None,
                    style: UiStyle::default(),
                    children: vec![],
                },
                UiNode {
                    id: "tiny_btn".to_string(),
                    kind: UiNodeKind::Button,
                    visible: true,
                    text: Some("x".to_string()),
                    text_key: None,
                    action: Some("go".to_string()),
                    value: None,
                    max: None,
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(2000.0),
                        top: Some(20.0),
                        width: Some(16.0),
                        height: Some(16.0),
                        color: Some("#20242c".to_string()),
                        background: Some("#181c24".to_string()),
                        ..UiStyle::default()
                    },
                    children: vec![],
                },
            ],
        },
    };

    let standalone = validate_ui(
        &bad_ui,
        &scene.meta.strings,
        &BTreeMap::new(),
        &[(1280.0, 720.0)],
    );
    assert!(!standalone.ok);
    assert!(standalone.has_code("ui-missing-text-key"));
    assert!(standalone.has_code("ui-offscreen"));
    assert!(standalone.has_code("ui-tiny-hit-target"));
    assert!(standalone.has_code("ui-low-contrast"));
    assert!(standalone.errors >= 2);
    assert!(standalone.warnings >= 2);

    scene.ui = Some(bad_ui);
    let from_scene = validate_scene_ui(&scene, &BTreeMap::new(), Some(&[(800.0, 600.0)]));
    assert!(!from_scene.ok);
    assert!(from_scene.has_code("ui-missing-text-key"));
    assert!(from_scene.has_code("ui-offscreen"));
    assert!(
        from_scene
            .findings
            .iter()
            .all(|f| !f.remediation.is_empty() && f.entity_id.is_some())
    );
}
