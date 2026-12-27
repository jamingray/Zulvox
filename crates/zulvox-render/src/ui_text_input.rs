//! Grapheme-aware `TextInput` editing state manager and `winit` IME event adapter (`A4`).
//!
//! Bridges `zulvox_ui::text::{TextEditState, ImeEvent}` with `UiPass` rendering (preedit underline,
//! selection highlight, shaped caret positioning) and `window.rs` (`M10.4`).

use std::collections::BTreeMap;

use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::Ime;
use winit::keyboard::KeyCode;
use zulvox_ui::ComputedUiNode;
use zulvox_ui::text::{
    ImeApplyOutcome, ImeEvent, TextEditState, caret_x_in_shaped_line, shape_and_measure_text,
};

/// Logical editing command for an active `UiNodeKind::TextInput`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextInputKeyAction {
    Backspace,
    Delete,
    Left { extend_selection: bool },
    Right { extend_selection: bool },
    Home { extend_selection: bool },
    End { extend_selection: bool },
    SelectAll,
    InsertText(String),
}

/// Converts a `winit::event::Ime` into the platform-independent [`ImeEvent`].
pub fn ime_event_from_winit(ime: &Ime) -> ImeEvent {
    match ime {
        Ime::Enabled => ImeEvent::Enabled,
        Ime::Preedit(text, cursor) => ImeEvent::Preedit(text.clone(), *cursor),
        Ime::Commit(text) => ImeEvent::Commit(text.clone()),
        Ime::Disabled => ImeEvent::Disabled,
    }
}

/// Maps a `winit` key press (`code`, modifiers, `event.text`) into a [`TextInputKeyAction`].
///
/// Returns `None` for non-editing keys (`Escape`, `Enter`, `Tab`, etc.).
pub fn text_input_key_action_from_winit(
    code: KeyCode,
    shift: bool,
    ctrl: bool,
    text: Option<&str>,
) -> Option<TextInputKeyAction> {
    if ctrl && code == KeyCode::KeyA {
        return Some(TextInputKeyAction::SelectAll);
    }
    match code {
        KeyCode::Backspace => Some(TextInputKeyAction::Backspace),
        KeyCode::Delete => Some(TextInputKeyAction::Delete),
        KeyCode::ArrowLeft => Some(TextInputKeyAction::Left {
            extend_selection: shift,
        }),
        KeyCode::ArrowRight => Some(TextInputKeyAction::Right {
            extend_selection: shift,
        }),
        KeyCode::Home => Some(TextInputKeyAction::Home {
            extend_selection: shift,
        }),
        KeyCode::End => Some(TextInputKeyAction::End {
            extend_selection: shift,
        }),
        KeyCode::Escape | KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Tab => None,
        _ => {
            if ctrl {
                return None;
            }
            let raw = text?;
            let clean: String = raw.chars().filter(|c| !c.is_control()).collect();
            if clean.is_empty() {
                None
            } else {
                Some(TextInputKeyAction::InsertText(clean))
            }
        }
    }
}

/// Manages per-node [`TextEditState`] instances across frames and IME sessions.
#[derive(Debug, Clone, Default)]
pub struct UiTextInputManager {
    states: BTreeMap<String, TextEditState>,
}

impl UiTextInputManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the stored [`TextEditState`] for `node_id`, if any.
    pub fn get(&self, node_id: &str) -> Option<&TextEditState> {
        self.states.get(node_id)
    }

    /// Ensures a [`TextEditState`] exists for `node_id`, syncing `current_text` if changed externally
    /// (while preserving active preedit composition).
    pub fn ensure_state(&mut self, node_id: &str, current_text: &str) -> &mut TextEditState {
        let entry = self
            .states
            .entry(node_id.to_string())
            .or_insert_with(|| TextEditState::new(current_text));
        if entry.preedit.is_none() {
            entry.sync_external_text(current_text);
        }
        entry
    }

    /// Replaces the stored [`TextEditState`] for `node_id`.
    pub fn set_state(&mut self, node_id: impl Into<String>, state: TextEditState) {
        self.states.insert(node_id.into(), state);
    }

    /// Clears any active IME preedit composition on `node_id`.
    pub fn clear_preedit(&mut self, node_id: &str) {
        if let Some(st) = self.states.get_mut(node_id) {
            st.preedit = None;
            st.preedit_cursor = None;
        }
    }

    /// Applies a [`TextInputKeyAction`] to `node_id`, returning `true` if `state.text` changed.
    pub fn handle_key_action(
        &mut self,
        node_id: &str,
        initial_text: &str,
        action: TextInputKeyAction,
        max_length: Option<usize>,
    ) -> bool {
        let st = self.ensure_state(node_id, initial_text);
        match action {
            TextInputKeyAction::Backspace => st.backspace(),
            TextInputKeyAction::Delete => st.delete_forward(),
            TextInputKeyAction::Left { extend_selection } => {
                st.move_left(extend_selection);
                false
            }
            TextInputKeyAction::Right { extend_selection } => {
                st.move_right(extend_selection);
                false
            }
            TextInputKeyAction::Home { extend_selection } => {
                st.move_home(extend_selection);
                false
            }
            TextInputKeyAction::End { extend_selection } => {
                st.move_end(extend_selection);
                false
            }
            TextInputKeyAction::SelectAll => {
                st.select_all();
                false
            }
            TextInputKeyAction::InsertText(s) => st.insert_text(&s, max_length),
        }
    }

    /// Applies an [`ImeEvent`] to `node_id`, returning whether committed text or preedit changed.
    pub fn handle_ime_event(
        &mut self,
        node_id: &str,
        initial_text: &str,
        event: ImeEvent,
        max_length: Option<usize>,
    ) -> ImeApplyOutcome {
        let st = self.ensure_state(node_id, initial_text);
        st.apply_ime_event(event, max_length)
    }

    /// Returns `true` when OS IME input should be enabled for the window.
    pub fn should_allow_ime(
        active_text_input_id: Option<&str>,
        overlay_open: bool,
        mouse_look_captured: bool,
    ) -> bool {
        active_text_input_id.is_some() && !overlay_open && !mouse_look_captured
    }

    /// Computes physical pixel `(position, size)` for `window.set_ime_cursor_area(...)`
    /// based on the shaped caret X offset inside `node`.
    pub fn compute_ime_cursor_area(
        node: &ComputedUiNode,
        state: Option<&TextEditState>,
        ui_scale: f32,
    ) -> (PhysicalPosition<i32>, PhysicalSize<u32>) {
        let scale = if ui_scale.is_finite() && ui_scale > 0.0 {
            ui_scale.clamp(0.5, 4.0)
        } else {
            1.0
        };
        let (composed, _, caret_byte) = match state {
            Some(st) => st.composed_display(),
            None => {
                let raw = node.text.as_deref().unwrap_or("");
                (raw.to_string(), None, raw.len())
            }
        };
        let shaped = shape_and_measure_text(&composed, node.font_size);
        let caret_rel_x = shaped
            .lines
            .first()
            .map(|line| caret_x_in_shaped_line(line, 0, caret_byte))
            .unwrap_or(0.0);
        let pad_l = 8.0;
        let logical_x = (node.x + pad_l + caret_rel_x).clamp(node.x, node.x + node.width);
        let logical_y = node.y;
        let phys_x = (logical_x * scale).round() as i32;
        let phys_y = (logical_y * scale).round() as i32;
        let phys_w = (4.0 * scale).ceil().max(2.0) as u32;
        let phys_h = (node.height * scale).ceil().max(16.0) as u32;
        (
            PhysicalPosition::new(phys_x, phys_y),
            PhysicalSize::new(phys_w, phys_h),
        )
    }

    /// Snapshot map of node ID -> [`TextEditState`] for passing to [`crate::ui_pass::UiPass`].
    pub fn states(&self) -> &BTreeMap<String, TextEditState> {
        &self.states
    }
}
