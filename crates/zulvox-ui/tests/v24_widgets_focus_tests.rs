use std::collections::BTreeMap;

use zulvox_contract::UiNodeKind;
use zulvox_ui::{
    DEFAULT_VIEWPORTS, UiFocusNavDir, audit_ui_layout, compile_tsx_ui, hit_test_ui, layout_ui,
    move_focus,
};

#[test]
fn v24_tsx_widgets_compile_layout_audit_and_focus_navigate() {
    let tsx = r#"
import { Dropdown, ScrollView, Slider, TextInput, Toggle } from "@zulvox/ui";
export default function Menu() {
  return (
    <ScrollView id="menu_scroll" className="scroll-root" scrollY={0}>
      <Slider id="vol" min={0} max={1} step={0.1} value={0.5} action="ui-audio-bus:master" focusDown="mute" />
      <Toggle id="mute" checked={false} text="Mute Audio" focusUp="vol" focusDown="mode" />
      <Dropdown id="mode" options={["Windowed", "Borderless", "Fullscreen"]} selectedIndex={0} />
      <TextInput id="hero_name" placeholder="Name" maxLength={20} />
    </ScrollView>
  );
}
"#;
    let css = r#"
.scroll-root {
  display: flex;
  flex-direction: column;
  width: 280px;
  height: 220px;
  padding: 12px;
  gap: 8px;
  background: #0f172a;
  overflow-y: scroll;
  transition: opacity 180ms ease-out;
}
"#;
    let doc = compile_tsx_ui(tsx, Some(css), "menu", "Menu").expect("compile v24 tsx");
    assert_eq!(doc.root.kind, UiNodeKind::ScrollView);
    assert_eq!(doc.root.children.len(), 4);
    assert_eq!(doc.root.style.transitions.len(), 1);
    assert_eq!(doc.root.style.transitions[0].duration_ms, 180.0);

    let findings = audit_ui_layout(&doc, &BTreeMap::new(), &BTreeMap::new(), DEFAULT_VIEWPORTS);
    assert!(
        findings.is_empty(),
        "expected zero UI audit findings for v24 widgets: {findings:#?}"
    );

    let layout = layout_ui(&doc, 1280.0, 720.0, &BTreeMap::new(), &BTreeMap::new()).unwrap();
    // Explicit focus neighbor & document cycling.
    let f0 = move_focus(&layout, None, UiFocusNavDir::Next).unwrap();
    assert_eq!(f0, "vol");
    assert_eq!(
        move_focus(&layout, Some("vol"), UiFocusNavDir::Down).as_deref(),
        Some("mute")
    );
    assert_eq!(
        move_focus(&layout, Some("mute"), UiFocusNavDir::Up).as_deref(),
        Some("vol")
    );
    assert_eq!(
        move_focus(&layout, Some("mute"), UiFocusNavDir::Next).as_deref(),
        Some("mode")
    );
    assert_eq!(
        move_focus(&layout, Some("mode"), UiFocusNavDir::Next).as_deref(),
        Some("hero_name")
    );
    assert_eq!(
        move_focus(&layout, Some("hero_name"), UiFocusNavDir::Next).as_deref(),
        Some("vol")
    );
    assert_eq!(
        move_focus(&layout, Some("vol"), UiFocusNavDir::Prev).as_deref(),
        Some("hero_name")
    );

    // Hit testing finds Slider & Dropdown nodes.
    let vol_node = layout.nodes.iter().find(|n| n.id == "vol").unwrap();
    let hit = hit_test_ui(&layout, vol_node.x + 10.0, vol_node.y + 8.0).expect("hit slider");
    assert_eq!(hit.id, "vol");
}
