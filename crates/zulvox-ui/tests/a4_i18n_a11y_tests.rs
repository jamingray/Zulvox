use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zulvox_contract::{SCHEMA_VERSION, SettingsDocument, UiDocument, UiNode, UiNodeKind, UiStyle};
use zulvox_ui::{
    AccessibilitySettings, ImeEvent, SETTINGS_ACCESSIBILITY_KEY, TextDirection, TextEditState,
    UiLayoutOptions, audit_ui_localized_catalogs, audit_ui_stress_locales,
    audit_ui_translations_from_dir, grapheme_boundaries, grapheme_clusters, grapheme_count,
    layout_ui_with_options, next_grapheme, prev_grapheme, shape_and_measure_text,
    shape_arabic_logical,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn uax29_grapheme_clusters_combining_zwj_flags_and_crlf() {
    let acute = "e\u{0301}";
    assert_eq!(grapheme_count(acute), 1);
    assert_eq!(grapheme_clusters(acute), vec![acute]);
    assert_eq!(next_grapheme(acute, 0), acute.len());
    assert_eq!(prev_grapheme(acute, acute.len()), 0);

    let family = "👨‍👩‍👧‍👦";
    assert_eq!(grapheme_count(family), 1);
    assert_eq!(grapheme_clusters(family), vec![family]);
    assert_eq!(next_grapheme(family, 0), family.len());
    assert_eq!(prev_grapheme(family, family.len()), 0);

    let flags = "🇺🇸🇫🇷";
    assert_eq!(grapheme_count(flags), 2);
    assert_eq!(grapheme_clusters(flags), vec!["🇺🇸", "🇫🇷"]);

    let crlf = "a\r\nb";
    assert_eq!(grapheme_count(crlf), 3);
    assert_eq!(grapheme_clusters(crlf), vec!["a", "\r\n", "b"]);

    let mixed = format!("a{acute}{family}z");
    assert_eq!(grapheme_count(&mixed), 4);
    let bounds = grapheme_boundaries(&mixed);
    assert_eq!(bounds.len(), 5);
    assert_eq!(&mixed[bounds[1]..bounds[2]], acute);
    assert_eq!(&mixed[bounds[2]..bounds[3]], family);
}

#[test]
fn text_edit_state_grapheme_editing_selection_max_length_and_ime() {
    let mut st = TextEditState::new("");
    assert!(st.insert_text("e\u{0301}", Some(2)));
    assert!(st.insert_text("👨‍👩‍👧‍👦", Some(2)));
    // max_length=2 in grapheme clusters rejects a 3rd cluster
    assert!(!st.insert_text("x", Some(2)));
    assert_eq!(grapheme_count(&st.text), 2);

    // Backspace deletes the entire ZWJ family cluster in one step
    assert!(st.backspace());
    assert_eq!(st.text, "e\u{0301}");
    assert_eq!(st.cursor_byte, st.text.len());

    // Shift+Left selects the entire combining sequence 'e\u{0301}'
    st.move_left(true);
    assert_eq!(st.selected_text(), "e\u{0301}");
    // Typing replaces the selection cleanly
    assert!(st.insert_text("ab", None));
    assert_eq!(st.text, "ab");

    // Delete forward at Home deletes 'a', leaving "b"
    st.move_home(false);
    assert!(st.delete_forward());
    assert_eq!(st.text, "b");

    // IME composition: Enabled -> Preedit -> Commit -> Disabled
    let en = st.apply_ime_event(ImeEvent::Enabled, None);
    assert!(!en.text_changed);

    let pre = st.apply_ime_event(ImeEvent::Preedit("にほん".to_string(), Some((0, 9))), None);
    assert!(!pre.text_changed);
    assert!(pre.preedit_changed);
    assert_eq!(st.text, "b");
    let (disp, span, caret) = st.composed_display();
    assert_eq!(disp, "にほんb");
    assert_eq!(span, Some((0, 9)));
    assert_eq!(caret, 9);

    let com = st.apply_ime_event(ImeEvent::Commit("日本".to_string()), None);
    assert!(com.text_changed);
    assert!(com.preedit_changed);
    assert_eq!(st.text, "日本b");
    assert_eq!(st.preedit, None);
    let (disp2, span2, _) = st.composed_display();
    assert_eq!(disp2, "日本b");
    assert_eq!(span2, None);

    st.apply_ime_event(ImeEvent::Preedit("x".to_string(), None), None);
    let dis = st.apply_ime_event(ImeEvent::Disabled, None);
    assert!(dis.preedit_changed);
    assert_eq!(st.preedit, None);
}

#[test]
fn arabic_shaping_bidi_cjk_and_layout_bounds_parity() {
    let arabic = "مرحبا بالعالم";
    let shaped_logical = shape_arabic_logical(arabic);
    // All Arabic letters must shape into Presentation Forms-B (U+FE80..=U+FEFC)
    for ch in shaped_logical.chars().filter(|c| *c != ' ') {
        assert!(
            ('\u{FE80}'..='\u{FEFC}').contains(&ch),
            "expected shaped Arabic presentation form for {ch:?} (U+{:04X})",
            ch as u32
        );
    }

    // Lam-Alef ligature check ("لا" -> U+FEFB)
    assert_eq!(shape_arabic_logical("لا"), "\u{FEFB}");

    let shaped_rtl = shape_and_measure_text(arabic, 20.0);
    assert_eq!(shaped_rtl.base_direction, TextDirection::Rtl);
    assert_eq!(shaped_rtl.lines.len(), 1);
    let glyphs = &shaped_rtl.lines[0].glyphs;
    // Visual left-to-right order in an RTL line places the last logical word on the left
    assert!(
        glyphs.first().unwrap().byte_start > glyphs.last().unwrap().byte_start,
        "expected RTL visual reversal: first={:?}, last={:?}",
        glyphs.first(),
        glyphs.last()
    );

    // Mixed RTL + LTR digits/words keep embedded LTR sequences left-to-right
    let mixed = "مرحبا 123 hello";
    let shaped_mixed = shape_and_measure_text(mixed, 18.0);
    assert_eq!(shaped_mixed.base_direction, TextDirection::Rtl);
    let visual_chars: String = shaped_mixed.lines[0]
        .glyphs
        .iter()
        .map(|g| g.glyph_char)
        .collect();
    assert!(
        visual_chars.contains("hello") && visual_chars.contains("123"),
        "embedded LTR 'hello' and '123' must remain readable LTR in visual order: {visual_chars:?}"
    );

    // Combining mark width equals base character width (zero extra advance)
    let base_w = shape_and_measure_text("e", 20.0).width_px;
    let comb_w = shape_and_measure_text("e\u{0301}", 20.0).width_px;
    assert!(
        (base_w - comb_w).abs() < 1e-4,
        "combining mark must add 0 advance: base={base_w} comb={comb_w}"
    );
    assert_eq!(
        shape_and_measure_text("e\u{0301}", 20.0).lines[0].glyphs[0].combining_marks,
        vec!['\u{0301}']
    );

    // CJK shaping & layout-vs-shaper bounds parity
    let cjk = "你好世界 / テスト";
    let cjk_shaped = shape_and_measure_text(cjk, 18.0);
    assert!(cjk_shaped.width_px > 120.0);

    for (idx, sample) in [arabic, cjk, "e\u{0301} 👨‍👩‍👧‍👦"].iter().enumerate() {
        let doc = UiDocument {
            schema_version: SCHEMA_VERSION,
            id: format!("parity_{idx}"),
            name: "Parity".to_string(),
            root: UiNode {
                id: "root".to_string(),
                kind: UiNodeKind::Container,
                style: UiStyle {
                    align_items: Some("start".to_string()),
                    width: Some(800.0),
                    height: Some(200.0),
                    ..UiStyle::default()
                },
                children: vec![UiNode {
                    id: "lbl".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some((*sample).to_string()),
                    style: UiStyle {
                        font_size: Some(18.0),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                }],
                ..UiNode::default()
            },
        };
        let empty = BTreeMap::new();
        let layout = layout_ui_with_options(
            &doc,
            800.0,
            200.0,
            &empty,
            &empty,
            &UiLayoutOptions::default(),
        )
        .unwrap();
        let lbl = layout.nodes.iter().find(|n| n.id == "lbl").unwrap();
        let expected = shape_and_measure_text(sample, 18.0);
        let (measured_w, measured_h) = zulvox_ui::measure_text_lines(sample, 18.0);
        assert!(
            (measured_w - expected.width_px).abs() < 1e-5
                && (measured_h - expected.height_px).abs() < 1e-5,
            "measure_text_lines vs shaper mismatch for {sample:?}: measured=({measured_w}, {measured_h}) shaper=({}, {})",
            expected.width_px,
            expected.height_px
        );
        // taffy rounds computed layout sizes to nearest integer logical pixel
        assert!(
            (lbl.width - expected.width_px.round()).abs() <= 1.0
                && (lbl.height - expected.height_px.round()).abs() <= 1.0,
            "layout vs shaper mismatch for {sample:?}: layout=({}, {}) shaper=({}, {})",
            lbl.width,
            lbl.height,
            expected.width_px,
            expected.height_px
        );
    }
}

#[test]
fn accessibility_settings_roundtrip_via_settings_document_custom() {
    let mut doc = SettingsDocument::default();
    let acc = AccessibilitySettings {
        ui_scale_override: Some(1.75),
        high_contrast: true,
        reduced_motion: true,
        focus_ring_visible: false,
    };
    acc.apply_to_settings_doc(&mut doc);
    assert!(doc.custom.contains_key(SETTINGS_ACCESSIBILITY_KEY));
    assert_eq!(doc.ui_scale, Some(1.75));
    let custom_val = &doc.custom[SETTINGS_ACCESSIBILITY_KEY];
    assert_eq!(
        custom_val.get("highContrast").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        custom_val.get("reducedMotion").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        custom_val.get("focusRingVisible").and_then(|v| v.as_bool()),
        Some(false)
    );

    let loaded = AccessibilitySettings::from_settings_doc(&doc);
    assert_eq!(loaded, acc);
}

#[test]
fn ui_critic_detects_overflowing_translated_labels_across_locales_and_dir() {
    let dir = temp_dir("a4-i18n-critic");
    let strings_dir = dir.join("strings");
    fs::create_dir_all(&strings_dir).unwrap();

    // Button fits "Play" (4 chars) in 72x36px with 8px horizontal padding (inner_w = 56px),
    // but overflows longer translations in es, ar (RTL), and ja (CJK).
    let en_entries = BTreeMap::from([("menu.play".to_string(), "Play".to_string())]);
    let es_entries = BTreeMap::from([("menu.play".to_string(), "¡Comenzar Aventura!".to_string())]);
    let locales = [
        ("en", "Play"),
        ("es", "¡Comenzar Aventura!"),
        ("ar", "مرحبا بالعالم ابدأ"),
        ("ja", "你好世界テスト開始"),
    ];

    for (loc, val) in locales {
        let json =
            format!(r#"{{"schemaVersion":1,"locale":"{loc}","entries":{{"menu.play":"{val}"}}}}"#);
        fs::write(strings_dir.join(format!("{loc}.strings.json")), json).unwrap();
    }

    let doc = UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "i18n_overflow_doc".to_string(),
        name: "I18n Overflow".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(640.0),
                height: Some(360.0),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "btn_play".to_string(),
                kind: UiNodeKind::Button,
                text_key: Some("menu.play".to_string()),
                action: Some("play".to_string()),
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(20.0),
                    top: Some(20.0),
                    width: Some(72.0),
                    height: Some(36.0),
                    padding: Some([4.0, 8.0, 4.0, 8.0]),
                    font_size: Some(16.0),
                    ..UiStyle::default()
                },
                ..UiNode::default()
            }],
            ..UiNode::default()
        },
    };

    let empty = BTreeMap::new();
    let findings = audit_ui_translations_from_dir(
        &doc,
        &strings_dir,
        &en_entries,
        &empty,
        &[(1280.0, 720.0)],
        &UiLayoutOptions::default(),
    );

    assert!(
        !findings
            .iter()
            .any(|f| f.code == "ui-text-overflow" && f.message.contains("[locale=en]")),
        "English 'Play' should fit in 72px button: {findings:?}"
    );
    for loc in ["es", "ar", "ja"] {
        assert!(
            findings.iter().any(|f| f.code == "ui-text-overflow"
                && f.message.contains(&format!("[locale={loc}]"))
                && f.node_id.as_deref() == Some("btn_play")),
            "expected ui-text-overflow for locale '{loc}': {findings:?}"
        );
    }

    // Stress-locale helper also flags overflow across es/ar/cjk without external files.
    let stress = audit_ui_stress_locales(
        &doc,
        &en_entries,
        &empty,
        &[(1280.0, 720.0)],
        &UiLayoutOptions::default(),
    );
    assert!(
        stress
            .iter()
            .any(|f| f.code == "ui-text-overflow" && f.message.contains("[locale=es]"))
    );
    assert!(
        stress
            .iter()
            .any(|f| f.code == "ui-text-overflow" && f.message.contains("[locale=ar]"))
    );
    assert!(
        stress
            .iter()
            .any(|f| f.code == "ui-text-overflow" && f.message.contains("[locale=cjk]"))
    );

    // Explicit catalog API sanity check
    let cat_map = BTreeMap::from([("es".to_string(), es_entries)]);
    let cat_findings = audit_ui_localized_catalogs(
        &doc,
        &cat_map,
        &empty,
        &[(1280.0, 720.0)],
        &UiLayoutOptions::default(),
    );
    assert_eq!(cat_findings.len(), 1);
    assert_eq!(cat_findings[0].code, "ui-text-overflow");

    let _ = fs::remove_dir_all(&dir);
}
