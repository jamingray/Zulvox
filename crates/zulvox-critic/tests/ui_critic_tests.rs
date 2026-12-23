use std::collections::BTreeMap;

use zulvox_contract::{
    Component, ProjectTemplate, ProjectUiConfig, ScriptComponent, UiDocument, UiNode, UiNodeKind,
    UiStyle, generate_template,
};
use zulvox_critic::{
    resolve_ui_validation_config, validate_scene_ui, validate_scene_ui_with_project, validate_ui,
};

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

#[test]
fn validate_scene_ui_with_project_uses_manifest_ui_config_and_warns_unhandled_actions() {
    let mut generated = generate_template(ProjectTemplate::ThreeDStarter, "UiProjCfg");
    let mut sample_bindings = BTreeMap::new();
    sample_bindings.insert("state.mgr.label".to_string(), "Ready".to_string());
    generated.manifest.ui = Some(ProjectUiConfig {
        validation_viewports: Some(vec![[1600, 900], [1024, 768]]),
        sample_bindings,
        ..ProjectUiConfig::default()
    });

    let (vps, bindings) = resolve_ui_validation_config(Some(&generated.manifest));
    assert_eq!(vps, vec![(1600.0, 900.0), (1024.0, 768.0)]);
    assert_eq!(bindings.get("state.mgr.label").map(String::as_str), Some("Ready"));

    let tmp_dir = std::env::temp_dir().join(format!(
        "zulvox-ui-critic-unhandled-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();
    std::fs::write(
        tmp_dir.join("scripts/handled.ts"),
        "export function onEvent(_ctx: unknown, ev: { name: string; data: { action?: string } }): void { if (ev.data.action === \"handled-action\") {} }\n",
    )
    .unwrap();

    let mut scene = generated.scene;
    scene.entities.push(
        zulvox_contract::EntityDoc::new("mgr", "Manager").with_component(Component::Script(
            ScriptComponent {
                module: "scripts/handled.ts".to_string(),
                props: Default::default(),
            },
        )),
    );
    let make_btn = |id: &str, text: &str, action: &str| UiNode {
        id: id.to_string(),
        kind: UiNodeKind::Button,
        visible: true,
        text: Some(text.to_string()),
        text_key: None,
        action: Some(action.to_string()),
        value: None,
        max: None,
        style: UiStyle {
            width: Some(140.0),
            height: Some(40.0),
            background: Some("#1e293b".to_string()),
            color: Some("#f8fafc".to_string()),
            ..UiStyle::default()
        },
        children: vec![],
    };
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
                direction: Some("row".to_string()),
                gap: Some(12.0),
                padding: Some([16.0, 16.0, 16.0, 16.0]),
                ..UiStyle::default()
            },
            children: vec![
                make_btn("btn_builtin_gfx", "Graphics", "ui-open-graphics-settings"),
                make_btn("btn_builtin_reset", "Reset", "ui-reset"),
                make_btn("btn_handled", "Handled", "handled-action"),
                make_btn("btn_dead", "Dead", "do-nothing"),
            ],
        },
    });

    let report = validate_scene_ui_with_project(
        &scene,
        Some(&generated.manifest),
        Some(&tmp_dir),
        &BTreeMap::new(),
        None,
    );
    let unhandled: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.code == "ui-unhandled-action")
        .collect();
    assert_eq!(
        unhandled.len(),
        1,
        "expected exactly one ui-unhandled-action warning for 'do-nothing', got: {unhandled:?}"
    );
    assert_eq!(unhandled[0].entity_id.as_deref(), Some("btn_dead"));
    assert!(unhandled[0].message.contains("do-nothing"));

    // A script that mentions "ui-click" suppresses unhandled-action warnings for custom actions.
    std::fs::write(
        tmp_dir.join("scripts/handled.ts"),
        "export function onEvent(_ctx: unknown, ev: { name: string }): void { if (ev.name === \"ui-click\") {} }\n",
    )
    .unwrap();
    let report_generic = validate_scene_ui_with_project(
        &scene,
        Some(&generated.manifest),
        Some(&tmp_dir),
        &BTreeMap::new(),
        None,
    );
    assert!(
        !report_generic.has_code("ui-unhandled-action"),
        "did not expect ui-unhandled-action when script handles 'ui-click': {:?}",
        report_generic.findings
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
