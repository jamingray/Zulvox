use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zulvox_contract::{SCHEMA_VERSION, UiDocument, UiNode, UiNodeKind, UiStyle};
use zulvox_ui::{
    ImeEvent, TextDirection, TextEditState, UiLayoutOptions, audit_ui_stress_locales,
    audit_ui_translations_from_dir, grapheme_clusters, grapheme_count, shape_and_measure_text,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox_ch_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn challenger_a4_text_edit_state_stress_combining_zwj_mixed_rtl_cjk_and_ime() {
    let acute = "e\u{0301}";
    let zwj = "👨‍👩‍👧‍👦";
    let rtl_mixed = "مرحبا 123 عالم";
    let cjk = "你好世界";

    let mut st = TextEditState::new("");
    assert!(st.insert_text(acute, None));
    assert!(st.insert_text(zwj, None));
    assert!(st.insert_text(cjk, None));
    assert_eq!(grapheme_count(&st.text), 6); // é + 👨‍👩‍👧‍👦 + 你 + 好 + 世 + 界

    // Move left 4 (past CJK) -> cursor sits immediately after ZWJ emoji; Backspace deletes entire ZWJ cluster.
    for _ in 0..4 {
        st.move_left(false);
    }
    assert!(st.backspace());
    assert_eq!(st.text, format!("{acute}{cjk}"));
    assert_eq!(grapheme_count(&st.text), 5);

    // Move Home, Delete forward removes entire combining cluster `e\u{0301}` atomically.
    st.move_home(false);
    assert!(st.delete_forward());
    assert_eq!(st.text, cjk);

    // Replace all with mixed Arabic RTL + digits, verify max_length in grapheme clusters.
    st.select_all();
    assert!(st.insert_text(rtl_mixed, Some(20)));
    assert_eq!(st.text, rtl_mixed);
    assert_eq!(grapheme_count(&st.text), 14);
    assert!(
        !st.insert_text("X", Some(14)),
        "max_length=14 in graphemes must reject extra char"
    );

    // IME Preedit -> Commit mid-string inside mixed RTL/CJK text, then backspace committed cluster.
    st.move_home(false);
    st.move_right(false);
    let pre = st.apply_ime_event(
        ImeEvent::Preedit("にほ".to_string(), Some((0, 6))),
        Some(20),
    );
    assert!(!pre.text_changed);
    assert!(pre.preedit_changed);
    let (composed, span, caret) = st.composed_display();
    assert!(composed.contains("にほ"));
    assert!(span.is_some());
    assert_eq!(caret, span.unwrap().1);

    let com = st.apply_ime_event(ImeEvent::Commit("日本".to_string()), Some(20));
    assert!(com.text_changed);
    assert!(com.preedit_changed);
    assert_eq!(st.preedit, None);
    assert!(st.text.contains("日本"));

    // Grapheme clusters never split any UTF-8 scalar or ZWJ/combining sequence.
    let combined = format!("{acute} {zwj} {rtl_mixed} {cjk}");
    let clusters = grapheme_clusters(&combined);
    assert_eq!(clusters[0], acute);
    assert_eq!(clusters[2], zwj);
}

#[test]
fn challenger_a4_shaping_bidi_mixed_rtl_digits_english_and_cjk() {
    let mixed = "مرحبا 123 عالم";
    let shaped = shape_and_measure_text(mixed, 20.0);
    assert_eq!(shaped.base_direction, TextDirection::Rtl);
    assert_eq!(shaped.lines.len(), 1);
    let glyphs = &shaped.lines[0].glyphs;

    // Digits `123` must appear visually left-to-right ('1', '2', '3') even inside an RTL paragraph.
    let visual: String = glyphs.iter().map(|g| g.glyph_char).collect();
    assert!(
        visual.contains("123"),
        "expected '123' in visual LTR order inside RTL line, got {visual:?}"
    );
    // In RTL visual order, the second Arabic word (`عالم`) appears to the LEFT of `123`,
    // and the first Arabic word (`مرحبا`) appears to the RIGHT of `123`.
    let idx_123 = visual.find("123").unwrap();
    let left_part = &glyphs[..glyphs.iter().position(|g| g.glyph_char == '1').unwrap()];
    let right_part = &glyphs[glyphs.iter().position(|g| g.glyph_char == '3').unwrap() + 1..];
    assert!(
        left_part.iter().all(|g| g.byte_start > 10),
        "left of 123 must be second Arabic word 'عالم': {left_part:?} (idx_123={idx_123})"
    );
    assert!(
        right_part.iter().all(|g| g.byte_end <= 12),
        "right of 123 must be first Arabic word 'مرحبا': {right_part:?}"
    );

    // Mixed Arabic + English + digits
    let mixed_en = "مرحبا 123 English عالم";
    let shaped_en = shape_and_measure_text(mixed_en, 20.0);
    assert_eq!(shaped_en.base_direction, TextDirection::Rtl);
    let vis_en: String = shaped_en.lines[0]
        .glyphs
        .iter()
        .map(|g| g.glyph_char)
        .collect();
    assert!(
        vis_en.contains("English"),
        "embedded English run must stay LTR in visual output: {vis_en:?}"
    );
}

#[test]
fn challenger_a4_ui_critic_overflow_locale_catalogs_with_escapes_and_stress() {
    let dir = temp_dir("a4-critic-escaped");
    let strings_dir = dir.join("strings");
    fs::create_dir_all(&strings_dir).unwrap();

    // Test JSON \u escapes + surrogate pair emoji in MiniJsonDe via audit_ui_translations_from_dir.
    fs::write(
        strings_dir.join("en.strings.json"),
        r#"{"schemaVersion":1,"locale":"en","entries":{"btn.go":"Go"}}"#,
    )
    .unwrap();
    fs::write(
        strings_dir.join("ar.strings.json"),
        r#"{"schemaVersion":1,"locale":"ar","entries":{"btn.go":"\u0645\u0631\u062D\u0628\u0627 123 \u0639\u0627\u0644\u0645"}}"#,
    )
    .unwrap();
    fs::write(
        strings_dir.join("zh.strings.json"),
        r#"{"schemaVersion":1,"locale":"zh","entries":{"btn.go":"\u4F60\u597D\u4E16\u754C\uD83D\uDE80"}}"#,
    )
    .unwrap();

    let doc = UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "critic_loc".to_string(),
        name: "CriticLoc".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(640.0),
                height: Some(360.0),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "btn_go".to_string(),
                kind: UiNodeKind::Button,
                text_key: Some("btn.go".to_string()),
                action: Some("go".to_string()),
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(20.0),
                    top: Some(20.0),
                    width: Some(54.0),
                    height: Some(32.0),
                    padding: Some([4.0, 8.0, 4.0, 8.0]),
                    font_size: Some(16.0),
                    ..UiStyle::default()
                },
                ..UiNode::default()
            }],
            ..UiNode::default()
        },
    };

    let base = BTreeMap::from([("btn.go".to_string(), "Go".to_string())]);
    let empty = BTreeMap::new();
    let findings = audit_ui_translations_from_dir(
        &doc,
        &strings_dir,
        &base,
        &empty,
        &[(1280.0, 720.0)],
        &UiLayoutOptions::default(),
    );

    assert!(
        !findings
            .iter()
            .any(|f| f.code == "ui-text-overflow" && f.message.contains("[locale=en]")),
        "en 'Go' fits inside 54px button: {findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.code == "ui-text-overflow" && f.message.contains("[locale=ar]")),
        "ar escaped RTL+digits string must trigger ui-text-overflow: {findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.code == "ui-text-overflow" && f.message.contains("[locale=zh]")),
        "zh escaped CJK+emoji string must trigger ui-text-overflow: {findings:?}"
    );

    let stress = audit_ui_stress_locales(
        &doc,
        &base,
        &empty,
        &[(1280.0, 720.0)],
        &UiLayoutOptions::default(),
    );
    for loc in ["es", "ar", "cjk"] {
        assert!(
            stress
                .iter()
                .any(|f| f.code == "ui-text-overflow"
                    && f.message.contains(&format!("[locale={loc}]"))),
            "stress locale {loc} must flag overflow"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
