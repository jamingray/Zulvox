use std::collections::BTreeMap;

use zulvox_contract::{UiDocument, UiNode, UiNodeKind, UiStyle};
use zulvox_ui::{
    DEFAULT_VIEWPORTS, audit_ui_layout, contrast_ratio, hit_test_ui, layout_ui, parse_hex_rgba,
};

fn node(id: &str, kind: UiNodeKind, style: UiStyle, children: Vec<UiNode>) -> UiNode {
    UiNode {
        id: id.to_string(),
        kind,
        style,
        children,
        ..UiNode::default()
    }
}

fn text_node(id: &str, text: &str, style: UiStyle) -> UiNode {
    let mut n = node(id, UiNodeKind::Text, style, Vec::new());
    n.text = Some(text.to_string());
    n
}

fn doc(root: UiNode) -> UiDocument {
    UiDocument {
        schema_version: 1,
        id: "hud_test".to_string(),
        name: "HUD Test".to_string(),
        root,
    }
}

fn find<'a>(layout: &'a zulvox_ui::UiLayoutResult, id: &str) -> &'a zulvox_ui::ComputedUiNode {
    layout
        .nodes
        .iter()
        .find(|n| n.id == id)
        .unwrap_or_else(|| panic!("node '{id}' missing from layout"))
}

fn has_code(findings: &[zulvox_ui::UiAuditFinding], code: &str) -> bool {
    findings.iter().any(|f| f.code == code)
}

#[test]
fn flexbox_layout_and_preorder_depth() {
    let root = node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            direction: Some("row".to_string()),
            padding: Some([10.0, 20.0, 30.0, 40.0]),
            gap: Some(12.0),
            align_items: Some("center".to_string()),
            ..UiStyle::default()
        },
        vec![
            node(
                "left",
                UiNodeKind::Panel,
                UiStyle {
                    width: Some(100.0),
                    height: Some(50.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            node(
                "grow",
                UiNodeKind::Panel,
                UiStyle {
                    flex_grow: Some(1.0),
                    height_pct: Some(50.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            node(
                "abs",
                UiNodeKind::Badge,
                UiStyle {
                    position: Some("absolute".to_string()),
                    right: Some(16.0),
                    bottom: Some(24.0),
                    width: Some(80.0),
                    height: Some(32.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
        ],
    );

    let strings = BTreeMap::new();
    let bindings = BTreeMap::new();
    let layout = layout_ui(&doc(root), 800.0, 600.0, &strings, &bindings).unwrap();

    // Pre-order: root (depth 0), left (1), grow (1), abs (1)
    let ids: Vec<_> = layout
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), n.depth))
        .collect();
    assert_eq!(ids, vec![("root", 0), ("left", 1), ("grow", 1), ("abs", 1)]);

    let left = find(&layout, "left");
    // Padding left = 40, vertical inner = 600 - 10 - 30 = 560, centered height 50 -> y = 10 + (560-50)/2 = 265
    assert!((left.x - 40.0).abs() < 0.5);
    assert!((left.y - 265.0).abs() < 0.5);
    assert!((left.width - 100.0).abs() < 0.5);
    assert!((left.height - 50.0).abs() < 0.5);

    let grow = find(&layout, "grow");
    // Inner width = 800 - 40 - 20 = 740; minus left(100) and gap(12) = 628
    assert!((grow.x - 152.0).abs() < 0.5);
    assert!((grow.width - 628.0).abs() < 0.5);
    assert!((grow.height - 280.0).abs() < 0.5);

    let abs = find(&layout, "abs");
    assert!((abs.x - (800.0 - 16.0 - 80.0)).abs() < 0.5);
    assert!((abs.y - (600.0 - 24.0 - 32.0)).abs() < 0.5);

    assert!(
        layout_ui(
            &doc(node("r", UiNodeKind::Container, UiStyle::default(), vec![])),
            0.0,
            600.0,
            &strings,
            &bindings
        )
        .is_err()
    );
}

#[test]
fn text_key_and_binding_resolution_plus_deterministic_measure() {
    let mut lbl = node(
        "score",
        UiNodeKind::Text,
        UiStyle {
            font_size: Some(20.0),
            ..UiStyle::default()
        },
        vec![],
    );
    lbl.text_key = Some("hud.score".to_string());

    let mut fallback = text_node("fb", "Tick {tick} / {missing}", UiStyle::default());
    fallback.visible = true;

    let root = node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            direction: Some("column".to_string()),
            align_items: Some("start".to_string()),
            ..UiStyle::default()
        },
        vec![lbl, fallback],
    );

    let mut strings = BTreeMap::new();
    strings.insert("hud.score".to_string(), "HP {state.player.hp}".to_string());
    let mut bindings = BTreeMap::new();
    bindings.insert("state.player.hp".to_string(), "100".to_string());
    bindings.insert("tick".to_string(), "42".to_string());

    let layout = layout_ui(&doc(root), 1280.0, 720.0, &strings, &bindings).unwrap();
    let score = find(&layout, "score");
    assert_eq!(score.text.as_deref(), Some("HP 100"));
    // Proportional UBUNTU_LIGHT glyph metrics via measure_text_lines / glyph_advance_em
    // ("HP 100" at 20px ~= 57.16px wide; 1 line * 20 * 1.25 = 25px tall)
    let expected_w: f32 = "HP 100"
        .chars()
        .map(|ch| zulvox_ui::layout::glyph_advance_em(ch) * 20.0)
        .sum();
    let (measured_w, measured_h) = zulvox_ui::layout::measure_text_lines("HP 100", 20.0);
    assert!((expected_w - measured_w).abs() < 0.01);
    assert!((score.width - measured_w).abs() < 0.5);
    assert!((score.height - measured_h).abs() < 0.5);

    let fb = find(&layout, "fb");
    assert_eq!(fb.text.as_deref(), Some("Tick 42 / {missing}"));
}

#[test]
fn hit_test_prefers_deepest_visible_interactive_node() {
    let mut outer_btn = node(
        "outer_btn",
        UiNodeKind::Button,
        UiStyle {
            position: Some("absolute".to_string()),
            left: Some(20.0),
            top: Some(20.0),
            width: Some(200.0),
            height: Some(100.0),
            ..UiStyle::default()
        },
        vec![
            {
                let mut inner = node(
                    "inner_action",
                    UiNodeKind::Badge,
                    UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(20.0),
                        width: Some(60.0),
                        height: Some(40.0),
                        ..UiStyle::default()
                    },
                    vec![],
                );
                inner.action = Some("badge_click".to_string());
                inner
            },
            {
                let mut hidden_btn = node(
                    "hidden_btn",
                    UiNodeKind::Button,
                    UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(100.0),
                        top: Some(20.0),
                        width: Some(60.0),
                        height: Some(40.0),
                        ..UiStyle::default()
                    },
                    vec![],
                );
                hidden_btn.visible = false;
                hidden_btn
            },
            node(
                "panel_over",
                UiNodeKind::Panel,
                UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(0.0),
                    top: Some(0.0),
                    width: Some(200.0),
                    height: Some(100.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
        ],
    );
    outer_btn.action = Some("outer_click".to_string());

    let layout = layout_ui(
        &doc(node(
            "root",
            UiNodeKind::Container,
            UiStyle::default(),
            vec![outer_btn],
        )),
        800.0,
        600.0,
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .unwrap();

    assert_eq!(
        hit_test_ui(&layout, 50.0, 50.0).map(|n| n.id.as_str()),
        Some("inner_action")
    );
    assert_eq!(
        hit_test_ui(&layout, 130.0, 50.0).map(|n| n.id.as_str()),
        Some("outer_btn")
    );
    assert_eq!(hit_test_ui(&layout, 500.0, 500.0), None);
    assert_eq!(hit_test_ui(&layout, f32::NAN, 50.0), None);
}

#[test]
fn hex_parsing_and_wcag_contrast() {
    assert_eq!(parse_hex_rgba("#fff"), Some([1.0, 1.0, 1.0, 1.0]));
    assert_eq!(parse_hex_rgba("#000F"), Some([0.0, 0.0, 0.0, 1.0]));
    assert_eq!(
        parse_hex_rgba(" #ff0080 "),
        Some([1.0, 0.0, 128.0 / 255.0, 1.0])
    );
    assert_eq!(
        parse_hex_rgba("#336699cc"),
        Some([
            0x33 as f32 / 255.0,
            0x66 as f32 / 255.0,
            0x99 as f32 / 255.0,
            0xcc as f32 / 255.0
        ])
    );
    assert_eq!(parse_hex_rgba("ffffff"), None);
    assert_eq!(parse_hex_rgba("#12345"), None);
    assert_eq!(parse_hex_rgba("#gggggg"), None);

    let black = [0.0, 0.0, 0.0, 1.0];
    let white = [1.0, 1.0, 1.0, 1.0];
    let ratio = contrast_ratio(white, black);
    assert!((ratio - 21.0).abs() < 0.05, "expected ~21:1, got {ratio}");
    assert!((contrast_ratio(black, white) - ratio).abs() < 1e-4);
    assert!((contrast_ratio(white, white) - 1.0).abs() < 1e-4);
    // Semi-transparent white over black yields lower contrast than opaque white.
    assert!(contrast_ratio([1.0, 1.0, 1.0, 0.5], black) < ratio);
}

#[test]
fn clean_hud_passes_all_default_viewports() {
    let mut title = node(
        "title",
        UiNodeKind::Text,
        UiStyle {
            font_size: Some(20.0),
            color: Some("#f8fafc".to_string()),
            ..UiStyle::default()
        },
        vec![],
    );
    title.text_key = Some("hud.title".to_string());

    let mut start_btn = node(
        "start_btn",
        UiNodeKind::Button,
        UiStyle {
            width: Some(140.0),
            height: Some(40.0),
            padding: Some([8.0, 12.0, 8.0, 12.0]),
            background: Some("#1e293b".to_string()),
            color: Some("#f8fafc".to_string()),
            ..UiStyle::default()
        },
        vec![],
    );
    start_btn.text = Some("Play".to_string());
    start_btn.action = Some("start".to_string());

    let root = node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            direction: Some("column".to_string()),
            padding: Some([20.0, 20.0, 20.0, 20.0]),
            gap: Some(16.0),
            ..UiStyle::default()
        },
        vec![
            title,
            node(
                "spacer",
                UiNodeKind::Spacer,
                UiStyle {
                    flex_grow: Some(1.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            start_btn,
        ],
    );

    let mut strings = BTreeMap::new();
    strings.insert(
        "hud.title".to_string(),
        "Goals {goalsReached}/{goalsTotal}".to_string(),
    );
    let mut bindings = BTreeMap::new();
    bindings.insert("goalsReached".to_string(), "1".to_string());
    bindings.insert("goalsTotal".to_string(), "2".to_string());

    let findings = audit_ui_layout(&doc(root), &strings, &bindings, DEFAULT_VIEWPORTS);
    assert!(
        findings.is_empty(),
        "expected clean audit, got {findings:?}"
    );
}

#[test]
fn all_eight_ui_rules_positive_and_negative() {
    let vp = &[(800.0, 600.0)];

    // 1. ui-duplicate-id
    let dup = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            direction: Some("column".to_string()),
            gap: Some(8.0),
            ..UiStyle::default()
        },
        vec![
            node(
                "same",
                UiNodeKind::Panel,
                UiStyle {
                    width: Some(40.0),
                    height: Some(40.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            node(
                "same",
                UiNodeKind::Panel,
                UiStyle {
                    width: Some(40.0),
                    height: Some(40.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
        ],
    ));
    assert!(has_code(
        &audit_ui_layout(&dup, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-duplicate-id"
    ));

    // 2. ui-missing-text-key
    let mut missing = node("m", UiNodeKind::Text, UiStyle::default(), vec![]);
    missing.text_key = Some("missing.key".to_string());
    let miss_doc = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![missing],
    ));
    assert!(has_code(
        &audit_ui_layout(&miss_doc, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-missing-text-key"
    ));

    // 3. ui-offscreen (positive + Spacer & display:none negative)
    let off = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![node(
            "off",
            UiNodeKind::Panel,
            UiStyle {
                position: Some("absolute".to_string()),
                left: Some(790.0),
                top: Some(10.0),
                width: Some(40.0),
                height: Some(40.0),
                ..UiStyle::default()
            },
            vec![],
        )],
    ));
    assert!(has_code(
        &audit_ui_layout(&off, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-offscreen"
    ));
    let off_hidden = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![
            node(
                "sp",
                UiNodeKind::Spacer,
                UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(900.0),
                    top: Some(10.0),
                    width: Some(40.0),
                    height: Some(40.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            node(
                "gone",
                UiNodeKind::Panel,
                UiStyle {
                    display: Some("none".to_string()),
                    position: Some("absolute".to_string()),
                    left: Some(900.0),
                    top: Some(10.0),
                    width: Some(40.0),
                    height: Some(40.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
        ],
    ));
    assert!(!has_code(
        &audit_ui_layout(&off_hidden, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-offscreen"
    ));

    // 4. ui-overlap (positive + ancestor/descendant negative + <=2px edge negative)
    let ov = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![
            node(
                "b1",
                UiNodeKind::Badge,
                UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(10.0),
                    top: Some(10.0),
                    width: Some(60.0),
                    height: Some(30.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            node(
                "b2",
                UiNodeKind::Badge,
                UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(50.0),
                    top: Some(20.0),
                    width: Some(60.0),
                    height: Some(30.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
        ],
    ));
    assert!(has_code(
        &audit_ui_layout(&ov, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-overlap"
    ));
    let ov_nested = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![node(
            "btn",
            UiNodeKind::Button,
            UiStyle {
                width: Some(120.0),
                height: Some(40.0),
                align_items: Some("center".to_string()),
                justify_content: Some("center".to_string()),
                ..UiStyle::default()
            },
            vec![text_node("lbl", "Go", UiStyle::default())],
        )],
    ));
    assert!(!has_code(
        &audit_ui_layout(&ov_nested, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-overlap"
    ));
    let ov_touch = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![
            node(
                "t1",
                UiNodeKind::Badge,
                UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(10.0),
                    top: Some(10.0),
                    width: Some(50.0),
                    height: Some(30.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            node(
                "t2",
                UiNodeKind::Badge,
                UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(58.0),
                    top: Some(10.0),
                    width: Some(50.0),
                    height: Some(30.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
        ],
    ));
    assert!(!has_code(
        &audit_ui_layout(&ov_touch, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-overlap"
    ));

    // 5. ui-tiny-hit-target (button and action node)
    let mut act = node(
        "act",
        UiNodeKind::Badge,
        UiStyle {
            width: Some(40.0),
            height: Some(16.0),
            ..UiStyle::default()
        },
        vec![],
    );
    act.action = Some("ping".to_string());
    let tiny = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            gap: Some(10.0),
            ..UiStyle::default()
        },
        vec![
            node(
                "btn_small",
                UiNodeKind::Button,
                UiStyle {
                    width: Some(20.0),
                    height: Some(24.0),
                    ..UiStyle::default()
                },
                vec![],
            ),
            act,
        ],
    ));
    let tiny_findings = audit_ui_layout(&tiny, &BTreeMap::new(), &BTreeMap::new(), vp);
    assert_eq!(
        tiny_findings
            .iter()
            .filter(|f| f.code == "ui-tiny-hit-target")
            .count(),
        2
    );

    // 6. ui-text-overflow (accounting for padding & border)
    let overflow = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![text_node(
            "ovt",
            "Hello World",
            UiStyle {
                width: Some(90.0),
                height: Some(30.0),
                padding: Some([4.0, 10.0, 4.0, 10.0]),
                border_width: Some(2.0),
                font_size: Some(16.0),
                ..UiStyle::default()
            },
        )],
    ));
    // Proportional UBUNTU_LIGHT width (~75.29px) > inner_w (90 - 20 - 4 = 66px)
    let (ov_tw, _) = zulvox_ui::layout::measure_text_lines("Hello World", 16.0);
    assert!(ov_tw > 90.0 - 20.0 - 4.0 + 2.0);
    assert!(has_code(
        &audit_ui_layout(&overflow, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-text-overflow"
    ));
    let fits = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![text_node(
            "okt",
            "Hello World",
            UiStyle {
                width: Some(140.0),
                height: Some(36.0),
                padding: Some([4.0, 10.0, 4.0, 10.0]),
                border_width: Some(2.0),
                font_size: Some(16.0),
                ..UiStyle::default()
            },
        )],
    ));
    assert!(!has_code(
        &audit_ui_layout(&fits, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-text-overflow"
    ));

    // 7. ui-low-contrast (inherited background, normal < 4.5, large text >= 24 uses 3.0)
    let low_c = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            background: Some("#10141f".to_string()),
            ..UiStyle::default()
        },
        vec![text_node(
            "dim",
            "Subtle",
            UiStyle {
                color: Some("#252d3d".to_string()),
                ..UiStyle::default()
            },
        )],
    ));
    assert!(has_code(
        &audit_ui_layout(&low_c, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-low-contrast"
    ));
    // #767676 on #ffffff is ~4.54:1; #888888 on #ffffff is ~3.54:1 (warns at 16px, passes at 24px!)
    let gray_small = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            background: Some("#ffffff".to_string()),
            ..UiStyle::default()
        },
        vec![text_node(
            "gs",
            "Text",
            UiStyle {
                color: Some("#888888".to_string()),
                font_size: Some(16.0),
                ..UiStyle::default()
            },
        )],
    ));
    assert!(has_code(
        &audit_ui_layout(&gray_small, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-low-contrast"
    ));
    let gray_large = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            background: Some("#ffffff".to_string()),
            ..UiStyle::default()
        },
        vec![text_node(
            "gl",
            "Text",
            UiStyle {
                color: Some("#888888".to_string()),
                font_size: Some(24.0),
                ..UiStyle::default()
            },
        )],
    ));
    assert!(!has_code(
        &audit_ui_layout(&gray_large, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-low-contrast"
    ));

    // 8. ui-zero-size (positive + Spacer & display:none negative)
    let zs = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            gap: Some(8.0),
            ..UiStyle::default()
        },
        vec![node(
            "empty_panel",
            UiNodeKind::Panel,
            UiStyle::default(),
            vec![],
        )],
    ));
    assert!(has_code(
        &audit_ui_layout(&zs, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-zero-size"
    ));
    let zs_ok = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![
            node("sp", UiNodeKind::Spacer, UiStyle::default(), vec![]),
            node(
                "hidden",
                UiNodeKind::Panel,
                UiStyle {
                    display: Some("none".to_string()),
                    ..UiStyle::default()
                },
                vec![],
            ),
        ],
    ));
    assert!(!has_code(
        &audit_ui_layout(&zs_ok, &BTreeMap::new(), &BTreeMap::new(), vp),
        "ui-zero-size"
    ));
}

#[test]
fn auto_sized_status_banner_binding_avoids_false_overflow_and_offscreen() {
    let mut badge = node(
        "status_badge",
        UiNodeKind::Badge,
        UiStyle {
            position: Some("absolute".to_string()),
            top: Some(16.0),
            right: Some(16.0),
            padding: Some([6.0, 12.0, 6.0, 12.0]),
            background: Some("#0f172a".to_string()),
            color: Some("#f8fafc".to_string()),
            font_size: Some(16.0),
            ..UiStyle::default()
        },
        vec![],
    );
    badge.text = Some("{state.race_manager.statusBanner}".to_string());

    let hud = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            width_pct: Some(100.0),
            height_pct: Some(100.0),
            ..UiStyle::default()
        },
        vec![badge],
    ));

    let findings = audit_ui_layout(&hud, &BTreeMap::new(), &BTreeMap::new(), DEFAULT_VIEWPORTS);
    assert!(
        !has_code(&findings, "ui-offscreen"),
        "unexpected ui-offscreen for auto-sized template binding: {findings:?}"
    );
    assert!(
        !has_code(&findings, "ui-text-overflow"),
        "unexpected ui-text-overflow for auto-sized template binding: {findings:?}"
    );
}

#[test]
fn gap1_computed_node_fields_default_font_fallback_and_custom_metrics() {
    use zulvox_contract::{UiImageRendering, UiProgressOrientation};
    use zulvox_ui::{
        UiFontMetrics, UiLayoutOptions, audit_ui_layout_with_options, layout_ui_with_options,
    };

    struct FixedAdvanceMetrics;
    impl UiFontMetrics for FixedAdvanceMetrics {
        fn measure_text(
            &self,
            text: &str,
            font_size: f32,
            font_asset: Option<&str>,
        ) -> Option<(f32, f32)> {
            if font_asset == Some("pixel_font") {
                // Wide 1:1 monospace pixel glyphs
                Some((text.chars().count() as f32 * font_size, font_size))
            } else {
                None
            }
        }
    }

    let mut bar = node(
        "hp_bar",
        UiNodeKind::ProgressBar,
        UiStyle {
            width: Some(120.0),
            height: Some(20.0),
            image_rendering: Some(UiImageRendering::Pixelated),
            ..UiStyle::default()
        },
        vec![],
    );
    bar.segments = Some(10);
    bar.segment_gap_px = Some(2.0);
    bar.orientation = Some(UiProgressOrientation::Vertical);
    bar.segment_color = Some("#38bdf8".to_string());

    let mut lbl_default = text_node(
        "lbl_default",
        "ABCD",
        UiStyle {
            font_size: Some(20.0),
            font_anti_alias: Some(false),
            ..UiStyle::default()
        },
    );
    lbl_default.visible = true;

    let lbl_override = text_node(
        "lbl_override",
        "iiii",
        UiStyle {
            font_size: Some(20.0),
            font_asset: Some("builtin_like".to_string()),
            ..UiStyle::default()
        },
    );

    let ui = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            direction: Some("column".to_string()),
            align_items: Some("start".to_string()),
            ..UiStyle::default()
        },
        vec![bar, lbl_default, lbl_override],
    ));

    let opts = UiLayoutOptions {
        default_font_asset: Some("pixel_font"),
        font_metrics: Some(&FixedAdvanceMetrics),
    };
    let layout =
        layout_ui_with_options(&ui, 800.0, 600.0, &BTreeMap::new(), &BTreeMap::new(), &opts)
            .unwrap();

    let bar_c = find(&layout, "hp_bar");
    assert_eq!(bar_c.font_asset.as_deref(), Some("pixel_font"));
    assert_eq!(bar_c.image_rendering, Some(UiImageRendering::Pixelated));
    assert_eq!(bar_c.segments, Some(10));
    assert_eq!(bar_c.segment_gap_px, Some(2.0));
    assert_eq!(bar_c.orientation, Some(UiProgressOrientation::Vertical));
    assert_eq!(bar_c.segment_color.as_deref(), Some("#38bdf8"));

    let def_c = find(&layout, "lbl_default");
    assert_eq!(def_c.font_asset.as_deref(), Some("pixel_font"));
    assert_eq!(def_c.font_anti_alias, Some(false));
    assert!((def_c.width - 80.0).abs() < 0.1, "got {}", def_c.width);
    assert!((def_c.height - 20.0).abs() < 0.1, "got {}", def_c.height);

    let ov_c = find(&layout, "lbl_override");
    assert_eq!(ov_c.font_asset.as_deref(), Some("builtin_like"));
    assert!(
        ov_c.width < 25.0,
        "fallback UBUNTU_LIGHT expected < 25px, got {}",
        ov_c.width
    );

    // Constrained box fits default metrics for "iiii", overflows pixel_font 1:1 metrics (80px > 50px).
    let narrow_box = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![text_node(
            "tight",
            "iiii",
            UiStyle {
                width: Some(50.0),
                height: Some(30.0),
                font_size: Some(20.0),
                ..UiStyle::default()
            },
        )],
    ));
    let no_custom = audit_ui_layout(
        &narrow_box,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &[(800.0, 600.0)],
    );
    assert!(!has_code(&no_custom, "ui-text-overflow"));
    let with_custom = audit_ui_layout_with_options(
        &narrow_box,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &[(800.0, 600.0)],
        &opts,
    );
    assert!(has_code(&with_custom, "ui-text-overflow"));
}

#[test]
fn gap2_node_bindings_and_image_asset_interpolation() {
    let mut modal = node(
        "pause_modal",
        UiNodeKind::Panel,
        UiStyle {
            width: Some(200.0),
            height: Some(120.0),
            ..UiStyle::default()
        },
        vec![text_node("pause_child", "Paused", UiStyle::default())],
    );
    modal
        .bindings
        .insert("visible".to_string(), "{state.pause.open}".to_string());

    let mut hp = node(
        "hp_bar",
        UiNodeKind::ProgressBar,
        UiStyle {
            width: Some(160.0),
            height: Some(16.0),
            ..UiStyle::default()
        },
        vec![],
    );
    hp.value = Some(0.0);
    hp.max = Some(100.0);
    hp.min = Some(0.0);
    hp.bindings
        .insert("value".to_string(), "{state.hero.hp}".to_string());
    hp.bindings
        .insert("max".to_string(), "{state.hero.maxHp}".to_string());
    hp.bindings
        .insert("min".to_string(), "{state.hero.minHp}".to_string());

    let mut portrait = node(
        "portrait",
        UiNodeKind::Image,
        UiStyle {
            width: Some(48.0),
            height: Some(48.0),
            ..UiStyle::default()
        },
        vec![],
    );
    portrait.image_asset = Some("icons/{state.hero.rank}.png".to_string());

    let mut status_icon = node(
        "status_icon",
        UiNodeKind::Image,
        UiStyle {
            width: Some(24.0),
            height: Some(24.0),
            ..UiStyle::default()
        },
        vec![],
    );
    status_icon.bindings.insert(
        "imageAsset".to_string(),
        "{state.hero.buffIcon}".to_string(),
    );

    let mut badge = node(
        "status_badge",
        UiNodeKind::Badge,
        UiStyle {
            width: Some(120.0),
            height: Some(32.0),
            ..UiStyle::default()
        },
        vec![],
    );
    badge
        .bindings
        .insert("text".to_string(), "Rank: {state.hero.rank}".to_string());
    badge
        .bindings
        .insert("color".to_string(), "{state.hero.fg}".to_string());
    badge
        .bindings
        .insert("background".to_string(), "{state.hero.bg}".to_string());

    let ui = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle {
            direction: Some("column".to_string()),
            ..UiStyle::default()
        },
        vec![modal, hp, portrait, status_icon, badge],
    ));

    let mut bindings = BTreeMap::new();
    bindings.insert("state.pause.open".to_string(), "0".to_string());
    bindings.insert("state.hero.hp".to_string(), "75".to_string());
    bindings.insert("state.hero.maxHp".to_string(), "150".to_string());
    bindings.insert("state.hero.minHp".to_string(), "5".to_string());
    bindings.insert("state.hero.rank".to_string(), "gold".to_string());
    bindings.insert("state.hero.buffIcon".to_string(), "".to_string());
    bindings.insert("state.hero.fg".to_string(), "#ffffff".to_string());
    bindings.insert("state.hero.bg".to_string(), "#0f172a".to_string());

    let layout = layout_ui(&ui, 800.0, 600.0, &BTreeMap::new(), &bindings).unwrap();
    assert!(!find(&layout, "pause_modal").visible);
    assert!(!find(&layout, "pause_child").visible);
    assert_eq!(find(&layout, "hp_bar").value, Some(75.0));
    assert_eq!(find(&layout, "hp_bar").max, Some(150.0));
    assert_eq!(find(&layout, "hp_bar").min, Some(5.0));
    assert_eq!(
        find(&layout, "portrait").image_asset.as_deref(),
        Some("icons/gold.png")
    );
    assert_eq!(find(&layout, "status_icon").image_asset, None);
    assert_eq!(
        find(&layout, "status_badge").text.as_deref(),
        Some("Rank: gold")
    );
    assert_eq!(
        find(&layout, "status_badge").color.as_deref(),
        Some("#ffffff")
    );
    assert_eq!(
        find(&layout, "status_badge").background.as_deref(),
        Some("#0f172a")
    );

    bindings.insert("state.pause.open".to_string(), "1".to_string());
    bindings.insert("state.hero.buffIcon".to_string(), "shield_icon".to_string());
    let layout2 = layout_ui(&ui, 800.0, 600.0, &BTreeMap::new(), &bindings).unwrap();
    assert!(find(&layout2, "pause_modal").visible);
    assert!(find(&layout2, "pause_child").visible);
    assert_eq!(
        find(&layout2, "status_icon").image_asset.as_deref(),
        Some("shield_icon")
    );
}

#[test]
fn gap11_slice_insets_content_and_ui_slice_overlap_diagnostic() {
    // 1. sliceInsetsContent: true enforces max(padding[i], slice[i]) in layout.
    let inset_doc = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![node(
            "sliced_panel",
            UiNodeKind::Panel,
            UiStyle {
                width: Some(120.0),
                height: Some(80.0),
                padding: Some([4.0, 20.0, 4.0, 6.0]),
                slice: Some([12.0, 12.0, 12.0, 12.0]),
                slice_insets_content: Some(true),
                ..UiStyle::default()
            },
            vec![text_node(
                "inner_txt",
                "Ok",
                UiStyle {
                    color: Some("#f8fafc".to_string()),
                    ..UiStyle::default()
                },
            )],
        )],
    ));
    let layout = layout_ui(&inset_doc, 800.0, 600.0, &BTreeMap::new(), &BTreeMap::new()).unwrap();
    let inner = find(&layout, "inner_txt");
    // Left padding max(6, 12) = 12, Top padding max(4, 12) = 12
    assert!(
        (inner.x - 12.0).abs() < 0.5,
        "expected x=12, got {}",
        inner.x
    );
    assert!(
        (inner.y - 12.0).abs() < 0.5,
        "expected y=12, got {}",
        inner.y
    );

    // No ui-slice-overlap when sliceInsetsContent: true
    let findings_ok = audit_ui_layout(
        &inset_doc,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &[(800.0, 600.0)],
    );
    assert!(
        !has_code(&findings_ok, "ui-slice-overlap"),
        "unexpected ui-slice-overlap: {findings_ok:?}"
    );

    // 2. Without sliceInsetsContent: true, insufficient padding triggers ui-slice-overlap Warning.
    let overlap_pad_doc = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![node(
            "bad_pad",
            UiNodeKind::Button,
            UiStyle {
                width: Some(120.0),
                height: Some(60.0),
                padding: Some([4.0, 4.0, 4.0, 4.0]),
                slice: Some([12.0, 12.0, 12.0, 12.0]),
                background: Some("#1e293b".to_string()),
                color: Some("#f8fafc".to_string()),
                ..UiStyle::default()
            },
            vec![text_node("lbl", "Play", UiStyle::default())],
        )],
    ));
    let f_pad = audit_ui_layout(
        &overlap_pad_doc,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &[(800.0, 600.0)],
    );
    let slice_finding = f_pad
        .iter()
        .find(|f| f.code == "ui-slice-overlap")
        .expect("expected ui-slice-overlap warning for insufficient padding");
    assert_eq!(
        slice_finding.severity,
        zulvox_contract::RuleSeverity::Warning
    );

    // 3. Dimensions smaller than slice borders (20x20 < 24x24) also trigger ui-slice-overlap.
    let mut small_box = text_node(
        "bad_dim",
        "X",
        UiStyle {
            width: Some(20.0),
            height: Some(20.0),
            slice: Some([12.0, 12.0, 12.0, 12.0]),
            color: Some("#f8fafc".to_string()),
            ..UiStyle::default()
        },
    );
    small_box.visible = true;
    let overlap_dim_doc = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![small_box],
    ));
    let f_dim = audit_ui_layout(
        &overlap_dim_doc,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &[(800.0, 600.0)],
    );
    assert!(has_code(&f_dim, "ui-slice-overlap"));

    // 4. Even with sliceInsetsContent: true, explicit dimensions smaller than slice borders emit ui-slice-overlap.
    let mut small_inset_box = text_node(
        "bad_inset_dim",
        "X",
        UiStyle {
            width: Some(20.0),
            height: Some(40.0),
            slice: Some([12.0, 12.0, 12.0, 12.0]),
            slice_insets_content: Some(true),
            color: Some("#f8fafc".to_string()),
            ..UiStyle::default()
        },
    );
    small_inset_box.visible = true;
    let overlap_inset_dim_doc = doc(node(
        "root",
        UiNodeKind::Container,
        UiStyle::default(),
        vec![small_inset_box],
    ));
    let f_inset_dim = audit_ui_layout(
        &overlap_inset_dim_doc,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &[(800.0, 600.0)],
    );
    assert!(has_code(&f_inset_dim, "ui-slice-overlap"));
}
