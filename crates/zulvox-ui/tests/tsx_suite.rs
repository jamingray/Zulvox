use std::collections::BTreeMap;

use zulvox_contract::{UiNodeKind, UiStyle};
use zulvox_ui::{
    DEFAULT_VIEWPORTS, TsxUiError, ZULVOX_UI_DTS, audit_ui_layout, compile_tsx_ui, layout_ui,
    parse_stylesheet, render_ui_dts, resolve_node_style,
};

fn find_node<'a>(
    node: &'a zulvox_contract::UiNode,
    id: &str,
) -> Option<&'a zulvox_contract::UiNode> {
    if node.id == id {
        return Some(node);
    }
    for child in &node.children {
        if let Some(found) = find_node(child, id) {
            return Some(found);
        }
    }
    None
}

#[test]
fn realistic_tsx_and_css_hud_passes_audit_across_default_viewports() {
    let css = r#"
        /* Design tokens */
        :root {
            --bg-panel: #0f172ae6;
            --border-accent: #38bdf866;
            --border-full: 1px solid var(--border-accent);
            --text-primary: #f8fafc;
            --text-muted: #cbd5e1;
            --btn-bg: #1e293b;
            --pad-panel: 12px 16px;
            --radius-md: 8px;
        }

        container, div {
            display: flex;
        }

        .hud-root {
            flex-direction: column;
            justify-content: space-between;
            padding: 20px;
            gap: 16px;
            width: 100%;
            height: 100%;
        }

        .top-bar {
            flex-direction: row;
            justify-content: space-between;
            align-items: center;
            width: 100%;
            gap: 16px;
        }

        .panel {
            flex-direction: column;
            gap: 8px;
            padding: var(--pad-panel);
            background: var(--bg-panel);
            border: var(--border-full);
            border-radius: var(--radius-md);
        }

        .row {
            flex-direction: row;
            align-items: center;
            gap: 10px;
        }

        .title {
            color: var(--text-primary);
            font-size: 20px;
        }

        .stat {
            color: var(--text-muted);
            font-size: 16px;
        }

        .badge {
            padding: 4px 10px;
            background: #0369a1;
            color: var(--text-primary);
            border-radius: 6px;
            font-size: 14px;
        }

        .progress-track {
            width: 220px;
            height: 12px;
            background: #1e293b;
            border: 1px solid #38bdf866;
            border-radius: 6px;
        }

        .btn {
            padding: 8px 16px;
            min-width: 96px;
            min-height: 36px;
            background: var(--btn-bg);
            color: var(--text-primary);
            border: 1px solid var(--border-accent);
            border-radius: 6px;
            font-size: 16px;
            align-items: center;
            justify-content: center;
        }

        #pause-btn {
            background: #0f766e;
            border-color: #2dd4bf;
        }
    "#;

    let tsx = r#"
        import {
            Container, Panel, Text, Button, Badge, ProgressBar, Spacer
        } from "@zulvox/ui";

        export default function ArenaHud() {
            return (
                <Container id="hud-root" className="hud-root">
                    <div id="top-bar" className="top-bar">
                        <Panel id="objective-panel" className="panel">
                            <div className="row">
                                <Text id="title" className="title">Arena Alpha</Text>
                                <Badge id="phase-badge" className="badge">LIVE</Badge>
                            </div>
                            <Text id="goals-text" className="stat">
                                Goals: {goalsReached}/{goalsTotal}
                            </Text>
                            <ProgressBar
                                id="goal-progress"
                                className="progress-track"
                                value={2}
                                max={5}
                            />
                        </Panel>
                        <Spacer style={{ flexGrow: 1 }} />
                        <Panel id="controls-panel" className="panel row">
                            <Button
                                id="pause-btn"
                                className="btn"
                                action="pause"
                                style={{ width: 108, height: 38 }}
                            >
                                Pause
                            </Button>
                            <Button
                                id="reset-btn"
                                className="btn"
                                action="reset"
                                style={{ width: 108, height: 38 }}
                            >
                                Reset
                            </Button>
                        </Panel>
                    </div>
                    <Spacer style={{ flexGrow: 1 }} />
                </Container>
            );
        }
    "#;

    let doc = compile_tsx_ui(tsx, Some(css), "arena_hud", "Arena HUD").unwrap();
    assert_eq!(doc.schema_version, 1);
    assert_eq!(doc.id, "arena_hud");
    assert_eq!(doc.name, "Arena HUD");
    assert_eq!(doc.root.id, "hud-root");
    assert_eq!(doc.root.kind, UiNodeKind::Container);
    assert_eq!(doc.root.style.width_pct, Some(100.0));
    assert_eq!(doc.root.style.height_pct, Some(100.0));

    let goals = find_node(&doc.root, "goals-text").expect("goals-text node");
    assert_eq!(
        goals.text.as_deref(),
        Some("Goals: {goalsReached}/{goalsTotal}")
    );

    let panel = find_node(&doc.root, "objective-panel").expect("objective-panel node");
    assert_eq!(panel.kind, UiNodeKind::Panel);
    assert_eq!(panel.style.padding, Some([12.0, 16.0, 12.0, 16.0]));
    assert_eq!(panel.style.background.as_deref(), Some("#0f172ae6"));
    assert_eq!(panel.style.border_width, Some(1.0));
    assert_eq!(panel.style.border_color.as_deref(), Some("#38bdf866"));
    assert_eq!(panel.style.border_radius, Some(8.0));

    let progress = find_node(&doc.root, "goal-progress").expect("goal-progress node");
    assert_eq!(progress.kind, UiNodeKind::ProgressBar);
    assert_eq!(progress.value, Some(2.0));
    assert_eq!(progress.max, Some(5.0));

    let pause_btn = find_node(&doc.root, "pause-btn").expect("pause-btn node");
    assert_eq!(pause_btn.kind, UiNodeKind::Button);
    assert_eq!(pause_btn.text.as_deref(), Some("Pause"));
    assert_eq!(pause_btn.action.as_deref(), Some("pause"));
    assert_eq!(pause_btn.style.background.as_deref(), Some("#0f766e"));
    assert_eq!(pause_btn.style.border_color.as_deref(), Some("#2dd4bf"));
    assert_eq!(pause_btn.style.width, Some(108.0));
    assert_eq!(pause_btn.style.height, Some(38.0));

    let reset_btn = find_node(&doc.root, "reset-btn").expect("reset-btn node");
    assert_eq!(reset_btn.style.background.as_deref(), Some("#1e293b"));

    let mut bindings = BTreeMap::new();
    bindings.insert("goalsReached".to_string(), "2".to_string());
    bindings.insert("goalsTotal".to_string(), "5".to_string());
    let strings = BTreeMap::new();

    for &(vw, vh) in DEFAULT_VIEWPORTS {
        let layout = layout_ui(&doc, vw, vh, &strings, &bindings).unwrap();
        let goals_layout = layout
            .nodes
            .iter()
            .find(|n| n.id == "goals-text")
            .expect("goals-text layout");
        assert_eq!(goals_layout.text.as_deref(), Some("Goals: 2/5"));
    }

    let findings = audit_ui_layout(&doc, &strings, &bindings, DEFAULT_VIEWPORTS);
    assert!(
        findings.is_empty(),
        "expected 0 errors and 0 warnings across DEFAULT_VIEWPORTS, got: {findings:?}"
    );
}

#[test]
fn css_specificity_and_source_order_and_var_fallbacks() {
    let css = r#"
        :root {
            --base-color: #111111;
            --alias-color: var(--base-color);
            --pad-val: 4px 8px;
        }

        button {
            background: var(--alias-color);
            color: #eeeeee;
            padding: var(--pad-val);
            font-size: 14px;
            opacity: 0.7;
        }

        button, .secondary {
            gap: 6px;
        }

        .primary {
            background: #222222;
            padding: 8px;
            font-size: 16px;
        }

        .primary-later {
            background: #333333;
        }

        #hero-btn {
            background: var(--missing, #444444);
            border: 2px solid var(--also-missing, #555555);
            padding: 10px 12px 14px 16px;
        }
    "#;

    let sheet = parse_stylesheet(css).unwrap();
    assert_eq!(sheet.rules.len(), 6);

    // Tag only
    let tag_style = resolve_node_style(&sheet, "Button", None, &[], &UiStyle::default());
    assert_eq!(tag_style.background.as_deref(), Some("#111111"));
    assert_eq!(tag_style.padding, Some([4.0, 8.0, 4.0, 8.0]));
    assert_eq!(tag_style.gap, Some(6.0));
    assert_eq!(tag_style.font_size, Some(14.0));

    // Class beats tag; later class beats earlier class on source order tie
    let class_style = resolve_node_style(
        &sheet,
        "button",
        None,
        &["primary-later", "primary"],
        &UiStyle::default(),
    );
    assert_eq!(class_style.background.as_deref(), Some("#333333"));
    assert_eq!(class_style.padding, Some([8.0, 8.0, 8.0, 8.0]));
    assert_eq!(class_style.font_size, Some(16.0));

    // ID beats class and tag; var() fallback resolves cleanly
    let id_style = resolve_node_style(
        &sheet,
        "button",
        Some("hero-btn"),
        &["primary", "primary-later"],
        &UiStyle::default(),
    );
    assert_eq!(id_style.background.as_deref(), Some("#444444"));
    assert_eq!(id_style.border_width, Some(2.0));
    assert_eq!(id_style.border_color.as_deref(), Some("#555555"));
    assert_eq!(id_style.padding, Some([10.0, 12.0, 14.0, 16.0]));

    // Inline beats ID, class, and tag
    let inline = UiStyle {
        background: Some("#999999".to_string()),
        width: Some(150.0),
        opacity: Some(0.95),
        ..UiStyle::default()
    };
    let inline_style =
        resolve_node_style(&sheet, "button", Some("hero-btn"), &["primary"], &inline);
    assert_eq!(inline_style.background.as_deref(), Some("#999999"));
    assert_eq!(inline_style.width, Some(150.0));
    assert_eq!(inline_style.opacity, Some(0.95));
    assert_eq!(inline_style.border_width, Some(2.0));
}

#[test]
fn inline_negative_numbers_auto_ids_and_dts_contents() {
    let tsx = r#"
        function MiniHud() {
            return (
                <>
                    <div style={{ top: -12, left: -4, width: "50%", height: "25%" }}>
                        <p>Hello {"World"}</p>
                        <ProgressBar value={-5} max={100} visible={false} />
                    </div>
                </>
            );
        }
        export default MiniHud;
    "#;

    let doc = compile_tsx_ui(tsx, None, "mini", "Mini HUD").unwrap();
    assert_eq!(doc.root.id, "node_0");
    assert_eq!(doc.root.kind, UiNodeKind::Container);
    assert_eq!(doc.root.children.len(), 1);

    let div = &doc.root.children[0];
    assert_eq!(div.id, "node_1");
    assert_eq!(div.style.top, Some(-12.0));
    assert_eq!(div.style.left, Some(-4.0));
    assert_eq!(div.style.width_pct, Some(50.0));
    assert_eq!(div.style.height_pct, Some(25.0));

    let p = &div.children[0];
    assert_eq!(p.id, "node_2");
    assert_eq!(p.kind, UiNodeKind::Text);
    assert_eq!(p.text.as_deref(), Some("Hello World"));

    let pb = &div.children[1];
    assert_eq!(pb.id, "node_3");
    assert_eq!(pb.value, Some(-5.0));
    assert_eq!(pb.max, Some(100.0));
    assert!(!pb.visible);

    let dts = render_ui_dts();
    assert_eq!(dts, ZULVOX_UI_DTS);
    for symbol in [
        "declare module \"@zulvox/ui\"",
        "UiStyle",
        "UiProps",
        "Container",
        "Panel",
        "Text",
        "Button",
        "Badge",
        "ProgressBar",
        "Image",
        "Spacer",
        "BuiltinUiAction",
        "ui-open-graphics-settings",
        "ui-toggle-pause",
        "ui-reset",
        "ui-graphics-ui-scale:",
        "ui-graphics-window-mode:",
        "ui-graphics-resolution:",
        "ui-graphics-render-res:",
        "\"auto\"",
    ] {
        assert!(dts.contains(symbol), "missing '{symbol}' in ZULVOX_UI_DTS");
    }
}

#[test]
fn error_handling_invalid_tsx_css_and_unknown_tags() {
    // Invalid TSX syntax
    let err = compile_tsx_ui(
        "export default function Broken() { return <div><span></div>; }",
        None,
        "b",
        "B",
    );
    assert!(matches!(err, Err(TsxUiError::TsxSyntax(_))), "got {err:?}");

    // Unknown JSX tag
    let err = compile_tsx_ui(
        "export default function Bad() { return <FancyWidget />; }",
        None,
        "u",
        "U",
    );
    assert!(
        matches!(err, Err(TsxUiError::UnknownTag { ref tag }) if tag == "FancyWidget"),
        "got {err:?}"
    );

    // Invalid CSS braces: unclosed '{', stray '}', nested '{'
    for bad_css in [
        ".panel { background: #000;",
        ".panel { background: #000; } }",
        ".panel { .inner { color: #fff; } }",
        "/* unterminated comment",
    ] {
        let err = parse_stylesheet(bad_css);
        assert!(
            matches!(err, Err(TsxUiError::CssSyntax(_))),
            "expected CssSyntax error for `{bad_css}`, got {err:?}"
        );
    }

    // Missing JSX root
    let err = compile_tsx_ui("export const answer: number = 42;", None, "n", "N");
    assert!(matches!(err, Err(TsxUiError::NoJsxRoot)), "got {err:?}");
}

#[test]
fn gap3_tsx_css_dts_parity_segmented_progressbar_bindings_and_9slice_button() {
    use zulvox_contract::{UiImageRendering, UiProgressOrientation};

    let dts = render_ui_dts();
    for symbol in [
        "slice?: number | [number, number, number, number];",
        "fontAsset?: string;",
        "fontAntiAlias?: boolean;",
        "imageRendering?: \"auto\" | \"pixelated\";",
        "sliceInsetsContent?: boolean;",
        "imageAsset?: string;",
        "src?: string;",
        "segments?: number;",
        "segmentGapPx?: number;",
        "orientation?: \"horizontal\" | \"vertical\";",
        "segmentColor?: string;",
        "bindings?: Record<string, string>;",
        "visible?: boolean | string;",
        "value?: number | string;",
    ] {
        assert!(dts.contains(symbol), "missing '{symbol}' in ZULVOX_UI_DTS");
    }

    let css = r##"
        .pixel-btn {
            font-asset: "pixel_font";
            font-anti-alias: false;
            image-rendering: pixelated;
            slice: 12px;
            slice-insets-content: true;
            background: #1e293b;
            color: #f8fafc;
            width: 140px;
            height: 44px;
        }
    "##;
    let tsx = r##"
        import { Container, Panel, Button, ProgressBar } from "@zulvox/ui";
        export default function Hud() {
            return (
                <Container id="root" style={{ direction: "column", gap: 12, padding: 16 }}>
                    <Panel
                        id="pause_panel"
                        bindings={{ visible: "{state.pause.open}" }}
                        style={{
                            width: 240,
                            height: 120,
                            fontAsset: "hud_font",
                            fontAntiAlias: false,
                            imageRendering: "pixelated",
                            sliceInsetsContent: true,
                        }}
                    />
                    <ProgressBar
                        id="mana_bar"
                        segments={28}
                        segmentGapPx={2}
                        orientation="vertical"
                        segmentColor="#38bdf8"
                        value="{state.hero.mana}"
                        max={100}
                        visible="{state.hud.showMana}"
                        style={{ width: 24, height: 140, background: "#0f172a" }}
                    />
                    <Button
                        id="play_btn"
                        className="pixel-btn"
                        imageAsset="btn_bg"
                        slice={[12, 12, 12, 12]}
                        action="ui-reset"
                    >
                        Play
                    </Button>
                </Container>
            );
        }
    "##;

    let doc = compile_tsx_ui(tsx, Some(css), "gap3", "GAP-3 HUD").unwrap();

    let pause = find_node(&doc.root, "pause_panel").unwrap();
    assert_eq!(
        pause.bindings.get("visible").map(String::as_str),
        Some("{state.pause.open}")
    );
    assert_eq!(pause.style.font_asset.as_deref(), Some("hud_font"));
    assert_eq!(pause.style.font_anti_alias, Some(false));
    assert_eq!(
        pause.style.image_rendering,
        Some(UiImageRendering::Pixelated)
    );
    assert_eq!(pause.style.slice_insets_content, Some(true));

    let mana = find_node(&doc.root, "mana_bar").unwrap();
    assert_eq!(mana.kind, UiNodeKind::ProgressBar);
    assert_eq!(mana.segments, Some(28));
    assert_eq!(mana.segment_gap_px, Some(2.0));
    assert_eq!(mana.orientation, Some(UiProgressOrientation::Vertical));
    assert_eq!(mana.segment_color.as_deref(), Some("#38bdf8"));
    assert_eq!(
        mana.bindings.get("value").map(String::as_str),
        Some("{state.hero.mana}")
    );
    assert_eq!(
        mana.bindings.get("visible").map(String::as_str),
        Some("{state.hud.showMana}")
    );

    let btn = find_node(&doc.root, "play_btn").unwrap();
    assert_eq!(btn.kind, UiNodeKind::Button);
    assert_eq!(btn.image_asset.as_deref(), Some("btn_bg"));
    assert_eq!(btn.style.slice, Some([12.0, 12.0, 12.0, 12.0]));
    assert_eq!(btn.style.font_asset.as_deref(), Some("pixel_font"));
    assert_eq!(btn.style.font_anti_alias, Some(false));
    assert_eq!(btn.style.image_rendering, Some(UiImageRendering::Pixelated));
    assert_eq!(btn.style.slice_insets_content, Some(true));
    assert_eq!(btn.text.as_deref(), Some("Play"));

    // Verify CSS merge_inline_style overrides CSS rule properties.
    let sheet = parse_stylesheet(css).unwrap();
    let overridden = resolve_node_style(
        &sheet,
        "Button",
        None,
        &["pixel-btn"],
        &UiStyle {
            font_asset: Some("override_font".to_string()),
            font_anti_alias: Some(true),
            image_rendering: Some(UiImageRendering::Auto),
            slice_insets_content: Some(false),
            ..UiStyle::default()
        },
    );
    assert_eq!(overridden.font_asset.as_deref(), Some("override_font"));
    assert_eq!(overridden.font_anti_alias, Some(true));
    assert_eq!(overridden.image_rendering, Some(UiImageRendering::Auto));
    assert_eq!(overridden.slice_insets_content, Some(false));

    // Natively compiled <Button imageAsset="btn_bg" slice={[12,12,12,12]}> passes audit cleanly.
    let mut bindings = BTreeMap::new();
    bindings.insert("state.pause.open".to_string(), "true".to_string());
    bindings.insert("state.hero.mana".to_string(), "65".to_string());
    bindings.insert("state.hud.showMana".to_string(), "true".to_string());
    let findings = audit_ui_layout(&doc, &BTreeMap::new(), &bindings, DEFAULT_VIEWPORTS);
    assert!(
        findings.is_empty(),
        "expected clean GAP-3 audit without ui-zero-size or ui-slice-overlap, got {findings:?}"
    );
}

#[test]
fn gap3_slice_prop_before_style_prop_is_preserved() {
    let tsx = r##"
        import { Panel } from "@zulvox/ui";
        export default function Hud() {
            return (
                <Panel
                    id="pause_panel"
                    slice={[12, 12, 12, 12]}
                    style={{ width: 200, height: 100, sliceInsetsContent: true }}
                />
            );
        }
    "##;
    let doc = compile_tsx_ui(tsx, None, "slice_order", "SliceOrder").unwrap();
    assert_eq!(doc.root.style.slice, Some([12.0, 12.0, 12.0, 12.0]));
    assert_eq!(doc.root.style.slice_insets_content, Some(true));
    assert_eq!(doc.root.style.width, Some(200.0));
}
