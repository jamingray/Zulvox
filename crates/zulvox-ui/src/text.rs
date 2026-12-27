//! Grapheme-cluster segmentation (UAX #29), bidirectional text ordering (UAX #9),
//! Arabic contextual shaping (`U+FE80..=U+FEFC` + Lam-Alef ligatures),
//! unified text shaping/measurement, and IME-aware `TextEditState`.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::layout::{DEFAULT_FONT_SIZE, LINE_HEIGHT_FACTOR, UBUNTU_LIGHT_ADVANCE_EM};

/// Visual writing direction for a shaped text run or line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextDirection {
    Ltr,
    Rtl,
}

// ---------------------------------------------------------------------------
// UAX #29 Extended Grapheme Cluster Segmentation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphemeProp {
    Cr,
    Lf,
    Control,
    Extend,
    Zwj,
    RegionalIndicator,
    Prepend,
    SpacingMark,
    L,
    V,
    T,
    Lv,
    Lvt,
    ExtendedPictographic,
    Other,
}

fn is_extended_pictographic(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x00A9
            | 0x00AE
            | 0x203C
            | 0x2049
            | 0x2122
            | 0x2139
            | 0x2194..=0x2199
            | 0x21A9..=0x21AA
            | 0x231A..=0x231B
            | 0x2328
            | 0x23CF
            | 0x23E9..=0x23F3
            | 0x23F8..=0x23FA
            | 0x24C2
            | 0x25AA..=0x25AB
            | 0x25B6
            | 0x25C0
            | 0x25FB..=0x25FE
            | 0x2600..=0x27BF
            | 0x2934..=0x2935
            | 0x2B05..=0x2B07
            | 0x2B1B..=0x2B1C
            | 0x2B50
            | 0x2B55
            | 0x3030
            | 0x303D
            | 0x3297
            | 0x3299
            | 0x1F000..=0x1F02F
            | 0x1F0A0..=0x1F0FF
            | 0x1F100..=0x1F1DF
            | 0x1F200..=0x1FAFF
    )
}

fn is_combining_extend(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0711
            | 0x0730..=0x074A
            | 0x07A6..=0x07B0
            | 0x07EB..=0x07F3
            | 0x07FD
            | 0x0816..=0x0819
            | 0x081B..=0x0823
            | 0x0825..=0x0827
            | 0x0829..=0x082D
            | 0x0859..=0x085B
            | 0x0898..=0x089F
            | 0x08CA..=0x08E1
            | 0x08E3..=0x0902
            | 0x093A
            | 0x093C
            | 0x0941..=0x0948
            | 0x094D
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981
            | 0x09BC
            | 0x09BE
            | 0x09C1..=0x09C4
            | 0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x0EB1
            | 0x0EB4..=0x0EBC
            | 0x0EC8..=0x0ECE
            | 0x102D..=0x1030
            | 0x1032..=0x1037
            | 0x1039..=0x103A
            | 0x103D..=0x103E
            | 0x1160..=0x11A7
            | 0x1712..=0x1714
            | 0x17B4..=0x17B5
            | 0x17B7..=0x17BD
            | 0x17C6
            | 0x17C9..=0x17D3
            | 0x17DD
            | 0x180B..=0x180D
            | 0x180F
            | 0x1885..=0x1886
            | 0x18A9
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200C
            | 0x20D0..=0x20FF
            | 0x302A..=0x302F
            | 0x3099..=0x309A
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xFF9E..=0xFF9F
            | 0x1F3FB..=0x1F3FF
            | 0xE0020..=0xE007F
            | 0xE0100..=0xE01EF
    )
}

fn is_spacing_mark(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x0903
            | 0x093B
            | 0x093E..=0x0940
            | 0x0949..=0x094C
            | 0x094E..=0x094F
            | 0x0982..=0x0983
            | 0x09BF..=0x09C0
            | 0x09C7..=0x09C8
            | 0x09CB..=0x09CC
            | 0x0BBE..=0x0BBF
            | 0x0BC1..=0x0BC2
            | 0x0BC6..=0x0BC8
            | 0x0BCA..=0x0BCC
            | 0x0E33
            | 0x0EB3
    )
}

fn grapheme_prop(ch: char) -> GraphemeProp {
    let c = ch as u32;
    if c == 0x0D {
        return GraphemeProp::Cr;
    }
    if c == 0x0A {
        return GraphemeProp::Lf;
    }
    if c == 0x200D {
        return GraphemeProp::Zwj;
    }
    if (0x1F1E6..=0x1F1FF).contains(&c) {
        return GraphemeProp::RegionalIndicator;
    }
    if is_combining_extend(ch) {
        return GraphemeProp::Extend;
    }
    if is_spacing_mark(ch) {
        return GraphemeProp::SpacingMark;
    }
    if matches!(
        c,
        0x0600..=0x0605 | 0x06DD | 0x070F | 0x0890..=0x0891 | 0x08E2 | 0x0D4E | 0x110BD | 0x110CD
    ) {
        return GraphemeProp::Prepend;
    }
    if matches!(c, 0x1100..=0x115F | 0xA960..=0xA97C) {
        return GraphemeProp::L;
    }
    if matches!(c, 0x1160..=0x11A7 | 0xD7B0..=0xD7C6) {
        return GraphemeProp::V;
    }
    if matches!(c, 0x11A8..=0x11FF | 0xD7CB..=0xD7FB) {
        return GraphemeProp::T;
    }
    if (0xAC00..=0xD7A3).contains(&c) {
        return if (c - 0xAC00).is_multiple_of(28) {
            GraphemeProp::Lv
        } else {
            GraphemeProp::Lvt
        };
    }
    if matches!(
        c,
        0x0000..=0x001F
            | 0x007F..=0x009F
            | 0x00AD
            | 0x061C
            | 0x180E
            | 0x200B
            | 0x200E..=0x200F
            | 0x2028..=0x202E
            | 0x2060..=0x206F
            | 0xFEFF
            | 0xFFF0..=0xFFFB
            | 0xE0000..=0xE001F
            | 0xE0080..=0xE00FF
            | 0xE01F0..=0xE0FFF
    ) {
        return GraphemeProp::Control;
    }
    if is_extended_pictographic(ch) {
        return GraphemeProp::ExtendedPictographic;
    }
    GraphemeProp::Other
}

/// Returns the sorted byte offsets of all UAX #29 Extended Grapheme Cluster boundaries in `s`,
/// always starting at `0` and ending at `s.len()`.
pub fn grapheme_boundaries(s: &str) -> Vec<usize> {
    if s.is_empty() {
        return vec![0];
    }
    let mut bounds = Vec::with_capacity(s.len().min(64) + 1);
    bounds.push(0);

    let mut iter = s.char_indices();
    let Some((_, first_ch)) = iter.next() else {
        return bounds;
    };
    let mut prev = grapheme_prop(first_ch);
    let mut ri_run = usize::from(prev == GraphemeProp::RegionalIndicator);
    let mut extpict_zwj_ready = false;
    let mut saw_extpict = prev == GraphemeProp::ExtendedPictographic;

    for (idx, ch) in iter {
        let cur = grapheme_prop(ch);

        let should_break = match (prev, cur) {
            // GB3: CR x LF
            (GraphemeProp::Cr, GraphemeProp::Lf) => false,
            // GB4: (Control | CR | LF) ÷
            (GraphemeProp::Cr | GraphemeProp::Lf | GraphemeProp::Control, _) => true,
            // GB5: ÷ (Control | CR | LF)
            (_, GraphemeProp::Cr | GraphemeProp::Lf | GraphemeProp::Control) => true,
            // GB6: L x (L | V | LV | LVT)
            (
                GraphemeProp::L,
                GraphemeProp::L | GraphemeProp::V | GraphemeProp::Lv | GraphemeProp::Lvt,
            ) => false,
            // GB7: (LV | V) x (V | T)
            (GraphemeProp::Lv | GraphemeProp::V, GraphemeProp::V | GraphemeProp::T) => false,
            // GB8: (LVT | T) x T
            (GraphemeProp::Lvt | GraphemeProp::T, GraphemeProp::T) => false,
            // GB9: x (Extend | ZWJ)
            (_, GraphemeProp::Extend | GraphemeProp::Zwj) => false,
            // GB9a: x SpacingMark
            (_, GraphemeProp::SpacingMark) => false,
            // GB9b: Prepend x
            (GraphemeProp::Prepend, _) => false,
            // GB11: ExtPict Extend* ZWJ x ExtPict
            (GraphemeProp::Zwj, GraphemeProp::ExtendedPictographic) if extpict_zwj_ready => false,
            // GB12 / GB13: Pair RI characters
            (GraphemeProp::RegionalIndicator, GraphemeProp::RegionalIndicator)
                if ri_run % 2 == 1 =>
            {
                false
            }
            // GB999: Any ÷ Any
            _ => true,
        };

        if should_break {
            bounds.push(idx);
            ri_run = usize::from(cur == GraphemeProp::RegionalIndicator);
            saw_extpict = cur == GraphemeProp::ExtendedPictographic;
            extpict_zwj_ready = false;
        } else {
            if cur == GraphemeProp::RegionalIndicator {
                ri_run += 1;
            } else {
                ri_run = 0;
            }
            match cur {
                GraphemeProp::ExtendedPictographic => {
                    saw_extpict = true;
                    extpict_zwj_ready = false;
                }
                GraphemeProp::Extend => {
                    // Keep saw_extpict across Extend*
                }
                GraphemeProp::Zwj => {
                    extpict_zwj_ready = saw_extpict;
                }
                _ => {
                    saw_extpict = false;
                    extpict_zwj_ready = false;
                }
            }
        }

        prev = cur;
    }

    bounds.push(s.len());
    bounds
}

/// Returns slices for each Extended Grapheme Cluster in `s`.
pub fn grapheme_clusters(s: &str) -> Vec<&str> {
    let bounds = grapheme_boundaries(s);
    bounds.windows(2).map(|w| &s[w[0]..w[1]]).collect()
}

/// Returns the number of Extended Grapheme Clusters in `s`.
pub fn grapheme_count(s: &str) -> usize {
    if s.is_empty() {
        0
    } else {
        grapheme_boundaries(s).len().saturating_sub(1)
    }
}

/// Clamps `byte_idx` to a valid Extended Grapheme Cluster boundary in `s` (`<= s.len()`).
pub fn clamp_to_grapheme_boundary(s: &str, byte_idx: usize) -> usize {
    let target = byte_idx.min(s.len());
    let bounds = grapheme_boundaries(s);
    let mut best = 0usize;
    for b in bounds {
        if b <= target {
            best = b;
        } else {
            break;
        }
    }
    best
}

/// Returns the next Extended Grapheme Cluster boundary strictly after `byte_idx` (or `s.len()`).
pub fn next_grapheme(s: &str, byte_idx: usize) -> usize {
    let cur = clamp_to_grapheme_boundary(s, byte_idx);
    let bounds = grapheme_boundaries(s);
    bounds.into_iter().find(|&b| b > cur).unwrap_or(s.len())
}

/// Returns the previous Extended Grapheme Cluster boundary strictly before `byte_idx` (or `0`).
pub fn prev_grapheme(s: &str, byte_idx: usize) -> usize {
    let cur = clamp_to_grapheme_boundary(s, byte_idx);
    if cur == 0 {
        return 0;
    }
    let bounds = grapheme_boundaries(s);
    bounds.into_iter().rev().find(|&b| b < cur).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// IME Events & Grapheme-Aware TextEditState
// ---------------------------------------------------------------------------

/// Input Method Editor (IME) composition event mapped from platform window events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ImeEvent {
    Enabled,
    /// Preedit composition text and optional UTF-8 byte cursor span `(start, end)` within `text`.
    Preedit(String, Option<(usize, usize)>),
    Commit(String),
    Disabled,
}

/// Outcome returned by [`TextEditState::apply_ime_event`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImeApplyOutcome {
    pub text_changed: bool,
    pub preedit_changed: bool,
}

/// Grapheme-aware text editing and IME composition state for `TextInput` widgets.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextEditState {
    pub text: String,
    pub cursor_byte: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_anchor_byte: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preedit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preedit_cursor: Option<(usize, usize)>,
}

impl TextEditState {
    /// Creates a new `TextEditState` with cursor placed at the end of `text`.
    pub fn new(text: impl Into<String>) -> Self {
        let text = text.into();
        let cursor_byte = text.len();
        Self {
            text,
            cursor_byte,
            selection_anchor_byte: None,
            preedit: None,
            preedit_cursor: None,
        }
    }

    /// Synchronizes external `text` (e.g. from world UI node state) while clamping cursor and
    /// selection to valid grapheme boundaries.
    pub fn sync_external_text(&mut self, text: &str) {
        if self.text != text {
            self.text = text.to_string();
            self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
            self.selection_anchor_byte = self
                .selection_anchor_byte
                .map(|a| clamp_to_grapheme_boundary(&self.text, a))
                .filter(|&a| a != self.cursor_byte);
        }
    }

    /// Returns sorted `(start, end)` UTF-8 byte offsets of the active selection, if non-empty.
    pub fn selection_range(&self) -> Option<(usize, usize)> {
        let anchor = clamp_to_grapheme_boundary(&self.text, self.selection_anchor_byte?);
        let cursor = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        if anchor == cursor {
            None
        } else if anchor < cursor {
            Some((anchor, cursor))
        } else {
            Some((cursor, anchor))
        }
    }

    /// Returns the currently selected substring (or `""` if no selection).
    pub fn selected_text(&self) -> &str {
        match self.selection_range() {
            Some((start, end)) => &self.text[start..end],
            None => "",
        }
    }

    /// Deletes the active selection if non-empty.
    pub fn delete_selection(&mut self) -> bool {
        let Some((start, end)) = self.selection_range() else {
            self.selection_anchor_byte = None;
            return false;
        };
        self.text.replace_range(start..end, "");
        self.cursor_byte = start;
        self.selection_anchor_byte = None;
        true
    }

    fn update_selection_anchor(&mut self, extend_selection: bool) {
        if extend_selection {
            if self.selection_anchor_byte.is_none() {
                self.selection_anchor_byte =
                    Some(clamp_to_grapheme_boundary(&self.text, self.cursor_byte));
            }
        } else {
            self.selection_anchor_byte = None;
        }
    }

    /// Moves the cursor left by one Extended Grapheme Cluster (or collapses selection).
    pub fn move_left(&mut self, extend_selection: bool) {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        if !extend_selection && let Some((start, _)) = self.selection_range() {
            self.cursor_byte = start;
            self.selection_anchor_byte = None;
            return;
        }
        self.update_selection_anchor(extend_selection);
        self.cursor_byte = prev_grapheme(&self.text, self.cursor_byte);
        if self.selection_anchor_byte == Some(self.cursor_byte) {
            self.selection_anchor_byte = None;
        }
    }

    /// Moves the cursor right by one Extended Grapheme Cluster (or collapses selection).
    pub fn move_right(&mut self, extend_selection: bool) {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        if !extend_selection && let Some((_, end)) = self.selection_range() {
            self.cursor_byte = end;
            self.selection_anchor_byte = None;
            return;
        }
        self.update_selection_anchor(extend_selection);
        self.cursor_byte = next_grapheme(&self.text, self.cursor_byte);
        if self.selection_anchor_byte == Some(self.cursor_byte) {
            self.selection_anchor_byte = None;
        }
    }

    /// Moves the cursor to the start of the text.
    pub fn move_home(&mut self, extend_selection: bool) {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        self.update_selection_anchor(extend_selection);
        self.cursor_byte = 0;
        if self.selection_anchor_byte == Some(self.cursor_byte) {
            self.selection_anchor_byte = None;
        }
    }

    /// Moves the cursor to the end of the text.
    pub fn move_end(&mut self, extend_selection: bool) {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        self.update_selection_anchor(extend_selection);
        self.cursor_byte = self.text.len();
        if self.selection_anchor_byte == Some(self.cursor_byte) {
            self.selection_anchor_byte = None;
        }
    }

    /// Selects the entire text string.
    pub fn select_all(&mut self) {
        if self.text.is_empty() {
            self.cursor_byte = 0;
            self.selection_anchor_byte = None;
        } else {
            self.selection_anchor_byte = Some(0);
            self.cursor_byte = self.text.len();
        }
    }

    /// Inserts `input` at the cursor (replacing any active selection), enforcing `max_length`
    /// in **Extended Grapheme Clusters** and filtering control characters.
    pub fn insert_text(&mut self, input: &str, max_length: Option<usize>) -> bool {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        let mut sanitized = String::with_capacity(input.len());
        for ch in input.chars() {
            if !ch.is_control() {
                sanitized.push(ch);
            }
        }
        if sanitized.is_empty() {
            return false;
        }
        let had_selection = self.delete_selection();
        let cur_graphemes = grapheme_count(&self.text);
        let remaining = max_length.map(|m| m.saturating_sub(cur_graphemes));
        let to_insert = if let Some(rem) = remaining {
            if rem == 0 {
                return had_selection;
            }
            let bounds = grapheme_boundaries(&sanitized);
            let end_idx = bounds.get(rem).copied().unwrap_or(sanitized.len());
            &sanitized[..end_idx]
        } else {
            sanitized.as_str()
        };
        if to_insert.is_empty() {
            return had_selection;
        }
        self.text.insert_str(self.cursor_byte, to_insert);
        self.cursor_byte += to_insert.len();
        self.selection_anchor_byte = None;
        true
    }

    /// Deletes the active selection or the single Extended Grapheme Cluster immediately before the cursor.
    pub fn backspace(&mut self) -> bool {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        if self.delete_selection() {
            return true;
        }
        if self.cursor_byte == 0 {
            return false;
        }
        let prev = prev_grapheme(&self.text, self.cursor_byte);
        self.text.replace_range(prev..self.cursor_byte, "");
        self.cursor_byte = prev;
        true
    }

    /// Deletes the active selection or the single Extended Grapheme Cluster immediately after the cursor.
    pub fn delete_forward(&mut self) -> bool {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        if self.delete_selection() {
            return true;
        }
        if self.cursor_byte >= self.text.len() {
            return false;
        }
        let next = next_grapheme(&self.text, self.cursor_byte);
        self.text.replace_range(self.cursor_byte..next, "");
        true
    }

    /// Applies an [`ImeEvent`] to this edit state.
    pub fn apply_ime_event(
        &mut self,
        event: ImeEvent,
        max_length: Option<usize>,
    ) -> ImeApplyOutcome {
        self.cursor_byte = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        match event {
            ImeEvent::Enabled => ImeApplyOutcome::default(),
            ImeEvent::Preedit(text, cursor) => {
                let next_preedit = if text.is_empty() { None } else { Some(text) };
                let next_cursor = next_preedit.as_ref().and_then(|p| {
                    cursor.map(|(a, b)| {
                        let ca = clamp_to_grapheme_boundary(p, a);
                        let cb = clamp_to_grapheme_boundary(p, b);
                        if ca <= cb { (ca, cb) } else { (cb, ca) }
                    })
                });
                let changed = self.preedit != next_preedit || self.preedit_cursor != next_cursor;
                self.preedit = next_preedit;
                self.preedit_cursor = next_cursor;
                ImeApplyOutcome {
                    text_changed: false,
                    preedit_changed: changed,
                }
            }
            ImeEvent::Commit(commit_text) => {
                let preedit_changed = self.preedit.take().is_some();
                self.preedit_cursor = None;
                let text_changed = self.insert_text(&commit_text, max_length);
                ImeApplyOutcome {
                    text_changed,
                    preedit_changed,
                }
            }
            ImeEvent::Disabled => {
                let preedit_changed = self.preedit.take().is_some();
                self.preedit_cursor = None;
                ImeApplyOutcome {
                    text_changed: false,
                    preedit_changed,
                }
            }
        }
    }

    /// Returns `(composed_text, preedit_byte_span, caret_byte_offset)` for rendering.
    pub fn composed_display(&self) -> (String, Option<(usize, usize)>, usize) {
        let cursor = clamp_to_grapheme_boundary(&self.text, self.cursor_byte);
        if let Some(ref pre) = self.preedit
            && !pre.is_empty()
        {
            let mut out = String::with_capacity(self.text.len() + pre.len());
            out.push_str(&self.text[..cursor]);
            let pre_start = out.len();
            out.push_str(pre);
            let pre_end = out.len();
            out.push_str(&self.text[cursor..]);
            let caret_in_pre = self
                .preedit_cursor
                .map(|(_, b)| clamp_to_grapheme_boundary(pre, b))
                .unwrap_or(pre.len());
            (out, Some((pre_start, pre_end)), pre_start + caret_in_pre)
        } else {
            (self.text.clone(), None, cursor)
        }
    }
}

// ---------------------------------------------------------------------------
// Arabic Contextual Shaping (U+0600..U+06FF -> U+FE80..U+FEFC)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArabicJoinType {
    NonJoining,
    RightJoining,
    DualJoining,
    JoinCausing,
    Transparent,
}

#[derive(Debug, Clone, Copy)]
struct ArabicForms {
    isolated: char,
    final_form: char,
    initial: Option<char>,
    medial: Option<char>,
}

fn arabic_join_type(ch: char) -> ArabicJoinType {
    if ch == '\u{0640}' {
        return ArabicJoinType::JoinCausing;
    }
    if matches!(
        ch as u32,
        0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
    ) {
        return ArabicJoinType::Transparent;
    }
    if let Some(forms) = arabic_forms(ch) {
        if forms.initial.is_some() && forms.medial.is_some() {
            ArabicJoinType::DualJoining
        } else {
            ArabicJoinType::RightJoining
        }
    } else {
        ArabicJoinType::NonJoining
    }
}

const fn forms_r(iso: char, fin: char) -> ArabicForms {
    ArabicForms {
        isolated: iso,
        final_form: fin,
        initial: None,
        medial: None,
    }
}

const fn forms_d(iso: char, fin: char, ini: char, med: char) -> ArabicForms {
    ArabicForms {
        isolated: iso,
        final_form: fin,
        initial: Some(ini),
        medial: Some(med),
    }
}

fn arabic_forms(ch: char) -> Option<ArabicForms> {
    Some(match ch {
        '\u{0621}' => return None, // Hamza (non-joining)
        '\u{0622}' => forms_r('\u{FE81}', '\u{FE82}'),
        '\u{0623}' => forms_r('\u{FE83}', '\u{FE84}'),
        '\u{0624}' => forms_r('\u{FE85}', '\u{FE86}'),
        '\u{0625}' => forms_r('\u{FE87}', '\u{FE88}'),
        '\u{0626}' => forms_d('\u{FE89}', '\u{FE8A}', '\u{FE8B}', '\u{FE8C}'),
        '\u{0627}' => forms_r('\u{FE8D}', '\u{FE8E}'),
        '\u{0628}' => forms_d('\u{FE8F}', '\u{FE90}', '\u{FE91}', '\u{FE92}'),
        '\u{0629}' => forms_r('\u{FE93}', '\u{FE94}'),
        '\u{062A}' => forms_d('\u{FE95}', '\u{FE96}', '\u{FE97}', '\u{FE98}'),
        '\u{062B}' => forms_d('\u{FE99}', '\u{FE9A}', '\u{FE9B}', '\u{FE9C}'),
        '\u{062C}' => forms_d('\u{FE9D}', '\u{FE9E}', '\u{FE9F}', '\u{FEA0}'),
        '\u{062D}' => forms_d('\u{FEA1}', '\u{FEA2}', '\u{FEA3}', '\u{FEA4}'),
        '\u{062E}' => forms_d('\u{FEA5}', '\u{FEA6}', '\u{FEA7}', '\u{FEA8}'),
        '\u{062F}' => forms_r('\u{FEA9}', '\u{FEAA}'),
        '\u{0630}' => forms_r('\u{FEAB}', '\u{FEAC}'),
        '\u{0631}' => forms_r('\u{FEAD}', '\u{FEAE}'),
        '\u{0632}' => forms_r('\u{FEAF}', '\u{FEB0}'),
        '\u{0633}' => forms_d('\u{FEB1}', '\u{FEB2}', '\u{FEB3}', '\u{FEB4}'),
        '\u{0634}' => forms_d('\u{FEB5}', '\u{FEB6}', '\u{FEB7}', '\u{FEB8}'),
        '\u{0635}' => forms_d('\u{FEB9}', '\u{FEBA}', '\u{FEBB}', '\u{FEBC}'),
        '\u{0636}' => forms_d('\u{FEBD}', '\u{FEBE}', '\u{FEBF}', '\u{FEC0}'),
        '\u{0637}' => forms_d('\u{FEC1}', '\u{FEC2}', '\u{FEC3}', '\u{FEC4}'),
        '\u{0638}' => forms_d('\u{FEC5}', '\u{FEC6}', '\u{FEC7}', '\u{FEC8}'),
        '\u{0639}' => forms_d('\u{FEC9}', '\u{FECA}', '\u{FECB}', '\u{FECC}'),
        '\u{063A}' => forms_d('\u{FECD}', '\u{FECE}', '\u{FECF}', '\u{FED0}'),
        '\u{0641}' => forms_d('\u{FED1}', '\u{FED2}', '\u{FED3}', '\u{FED4}'),
        '\u{0642}' => forms_d('\u{FED5}', '\u{FED6}', '\u{FED7}', '\u{FED8}'),
        '\u{0643}' => forms_d('\u{FED9}', '\u{FEDA}', '\u{FEDB}', '\u{FEDC}'),
        '\u{0644}' => forms_d('\u{FEDD}', '\u{FEDE}', '\u{FEDF}', '\u{FEE0}'),
        '\u{0645}' => forms_d('\u{FEE1}', '\u{FEE2}', '\u{FEE3}', '\u{FEE4}'),
        '\u{0646}' => forms_d('\u{FEE5}', '\u{FEE6}', '\u{FEE7}', '\u{FEE8}'),
        '\u{0647}' => forms_d('\u{FEE9}', '\u{FEEA}', '\u{FEEB}', '\u{FEEC}'),
        '\u{0648}' => forms_r('\u{FEED}', '\u{FEEE}'),
        '\u{0649}' => forms_r('\u{FEEF}', '\u{FEF0}'),
        '\u{064A}' => forms_d('\u{FEF1}', '\u{FEF2}', '\u{FEF3}', '\u{FEF4}'),
        // Common Persian / Urdu extended letters (Presentation Forms-A)
        '\u{067E}' => forms_d('\u{FB56}', '\u{FB57}', '\u{FB58}', '\u{FB59}'),
        '\u{0686}' => forms_d('\u{FB7A}', '\u{FB7B}', '\u{FB7C}', '\u{FB7D}'),
        '\u{0698}' => forms_r('\u{FB8A}', '\u{FB8B}'),
        '\u{06A9}' => forms_d('\u{FB8E}', '\u{FB8F}', '\u{FB90}', '\u{FB91}'),
        '\u{06AF}' => forms_d('\u{FB92}', '\u{FB93}', '\u{FB94}', '\u{FB95}'),
        '\u{06CC}' => forms_d('\u{FBFC}', '\u{FBFD}', '\u{FBFE}', '\u{FBFF}'),
        _ => return None,
    })
}

fn lam_alef_ligature(alef: char, joins_prev: bool) -> Option<char> {
    match (alef, joins_prev) {
        ('\u{0622}', false) => Some('\u{FEF5}'),
        ('\u{0622}', true) => Some('\u{FEF6}'),
        ('\u{0623}', false) => Some('\u{FEF7}'),
        ('\u{0623}', true) => Some('\u{FEF8}'),
        ('\u{0625}', false) => Some('\u{FEF9}'),
        ('\u{0625}', true) => Some('\u{FEFA}'),
        ('\u{0627}', false) => Some('\u{FEFB}'),
        ('\u{0627}', true) => Some('\u{FEFC}'),
        _ => None,
    }
}

/// Applies Arabic contextual joining and Lam-Alef ligatures in logical character order,
/// returning `(shaped_char, combining_marks, byte_start, byte_end)` tokens for a line.
#[derive(Debug, Clone)]
struct LogicalCluster {
    glyph_char: char,
    cluster: String,
    combining_marks: Vec<char>,
    byte_start: usize,
    byte_end: usize,
    orig_first_char: char,
}

fn build_logical_clusters(line: &str) -> Vec<LogicalCluster> {
    let bounds = grapheme_boundaries(line);
    let mut raw: Vec<(char, String, Vec<char>, usize, usize)> =
        Vec::with_capacity(bounds.len().saturating_sub(1));

    for w in bounds.windows(2) {
        let s_idx = w[0];
        let e_idx = w[1];
        let slice = &line[s_idx..e_idx];
        let mut chars = slice.chars();
        let Some(first) = chars.next() else {
            continue;
        };
        if (first as u32) < 0x20 {
            continue;
        }
        let mut marks = Vec::new();
        for ch in chars {
            if is_combining_extend(ch) && !matches!(ch as u32, 0xFE00..=0xFE0F | 0x1F3FB..=0x1F3FF)
            {
                marks.push(ch);
            }
        }
        raw.push((first, slice.to_string(), marks, s_idx, e_idx));
    }

    // Determine joining context across non-transparent Arabic clusters.
    let join_types: Vec<ArabicJoinType> =
        raw.iter().map(|(ch, ..)| arabic_join_type(*ch)).collect();

    let prev_joins_left = |idx: usize| -> bool {
        let mut i = idx;
        while i > 0 {
            i -= 1;
            match join_types[i] {
                ArabicJoinType::Transparent => continue,
                ArabicJoinType::DualJoining | ArabicJoinType::JoinCausing => return true,
                ArabicJoinType::RightJoining | ArabicJoinType::NonJoining => return false,
            }
        }
        false
    };

    let next_joins_right = |idx: usize| -> bool {
        let mut i = idx + 1;
        while i < join_types.len() {
            match join_types[i] {
                ArabicJoinType::Transparent => {
                    i += 1;
                    continue;
                }
                ArabicJoinType::DualJoining
                | ArabicJoinType::RightJoining
                | ArabicJoinType::JoinCausing => return true,
                ArabicJoinType::NonJoining => return false,
            }
        }
        false
    };

    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let (ch, ref slice, ref marks, bs, be) = raw[i];
        // Check Lam-Alef ligature across optional transparent combining marks between Lam and Alef.
        if ch == '\u{0644}' {
            let mut j = i + 1;
            let mut combined_marks = marks.clone();
            while j < raw.len() && join_types[j] == ArabicJoinType::Transparent {
                combined_marks.push(raw[j].0);
                combined_marks.extend_from_slice(&raw[j].2);
                j += 1;
            }
            if j < raw.len()
                && let Some(lig) = lam_alef_ligature(raw[j].0, prev_joins_left(i))
            {
                combined_marks.extend_from_slice(&raw[j].2);
                out.push(LogicalCluster {
                    glyph_char: lig,
                    cluster: line[bs..raw[j].4].to_string(),
                    combining_marks: combined_marks,
                    byte_start: bs,
                    byte_end: raw[j].4,
                    orig_first_char: ch,
                });
                i = j + 1;
                continue;
            }
        }

        let shaped = if let Some(f) = arabic_forms(ch) {
            let jp = prev_joins_left(i);
            let jn = next_joins_right(i);
            match (jp, jn) {
                (true, true) => f.medial.unwrap_or(f.final_form),
                (true, false) => f.final_form,
                (false, true) => f.initial.unwrap_or(f.isolated),
                (false, false) => f.isolated,
            }
        } else {
            ch
        };

        out.push(LogicalCluster {
            glyph_char: shaped,
            cluster: slice.clone(),
            combining_marks: marks.clone(),
            byte_start: bs,
            byte_end: be,
            orig_first_char: ch,
        });
        i += 1;
    }

    out
}

/// Convenience helper returning the Arabic-shaped string (in logical order) for `input`.
pub fn shape_arabic_logical(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for (li, line) in input.split('\n').enumerate() {
        if li > 0 {
            out.push('\n');
        }
        for c in build_logical_clusters(line) {
            out.push(c.glyph_char);
            for m in c.combining_marks {
                out.push(m);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// UAX #9-Compatible BiDi Paragraph / Run Ordering
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BidiClass {
    L,
    R,
    Al,
    En,
    An,
    Es,
    Et,
    Cs,
    Nsm,
    Ws,
    On,
}

fn bidi_class(ch: char) -> BidiClass {
    let c = ch as u32;
    if c == 0x200E {
        return BidiClass::L;
    }
    if c == 0x200F {
        return BidiClass::R;
    }
    if matches!(
        c,
        0x0600..=0x06FF
            | 0x0750..=0x077F
            | 0x08A0..=0x08FF
            | 0xFB50..=0xFDFF
            | 0xFE70..=0xFEFF
    ) {
        if matches!(c, 0x0660..=0x0669 | 0x06F0..=0x06F9) {
            return BidiClass::An;
        }
        if matches!(c, 0x060C | 0x061B | 0x061F | 0x066A..=0x066D | 0x06D4) {
            return BidiClass::On;
        }
        if is_combining_extend(ch) {
            return BidiClass::Nsm;
        }
        return BidiClass::Al;
    }
    if matches!(c, 0x0590..=0x05FF | 0x07C0..=0x085F | 0xFB1D..=0xFB4F) {
        return BidiClass::R;
    }
    if ch.is_ascii_digit() {
        return BidiClass::En;
    }
    if matches!(ch, '+' | '-') {
        return BidiClass::Es;
    }
    if matches!(ch, '$' | '%' | '#' | '€' | '£' | '¥') {
        return BidiClass::Et;
    }
    if matches!(ch, ',' | '.' | ':' | '/') {
        return BidiClass::Cs;
    }
    if ch.is_whitespace() {
        return BidiClass::Ws;
    }
    if is_combining_extend(ch) {
        return BidiClass::Nsm;
    }
    if ch.is_alphabetic()
        || (0x2E80..=0x9FFF).contains(&c)
        || (0xAC00..=0xD7AF).contains(&c)
        || (0x3040..=0x30FF).contains(&c)
        || (0xFF00..=0xFFEF).contains(&c)
    {
        return BidiClass::L;
    }
    BidiClass::On
}

fn mirror_char_if_rtl(ch: char) -> char {
    match ch {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        '«' => '»',
        '»' => '«',
        _ => ch,
    }
}

fn detect_paragraph_direction(clusters: &[LogicalCluster]) -> TextDirection {
    for c in clusters {
        match bidi_class(c.orig_first_char) {
            BidiClass::L => return TextDirection::Ltr,
            BidiClass::R | BidiClass::Al => return TextDirection::Rtl,
            _ => {}
        }
    }
    TextDirection::Ltr
}

fn resolve_bidi_levels(
    clusters: &[LogicalCluster],
    base_dir: TextDirection,
) -> (Vec<u8>, Vec<TextDirection>) {
    let n = clusters.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let base_level = if base_dir == TextDirection::Rtl {
        1u8
    } else {
        0u8
    };
    let sos_class = if base_dir == TextDirection::Rtl {
        BidiClass::R
    } else {
        BidiClass::L
    };

    let mut types: Vec<BidiClass> = clusters
        .iter()
        .map(|c| bidi_class(c.orig_first_char))
        .collect();

    // W1: NSM takes type of previous character (or sos).
    for i in 0..n {
        if types[i] == BidiClass::Nsm {
            types[i] = if i == 0 { sos_class } else { types[i - 1] };
        }
    }
    // W2: EN following AL becomes AN.
    let mut last_strong = sos_class;
    for t in &mut types {
        match *t {
            BidiClass::L | BidiClass::R | BidiClass::Al => last_strong = *t,
            BidiClass::En if last_strong == BidiClass::Al => *t = BidiClass::An,
            _ => {}
        }
    }
    // W3: AL -> R
    for t in &mut types {
        if *t == BidiClass::Al {
            *t = BidiClass::R;
        }
    }
    // W4: Single separator between numbers
    for i in 1..n.saturating_sub(1) {
        if types[i] == BidiClass::Es
            && types[i - 1] == BidiClass::En
            && types[i + 1] == BidiClass::En
        {
            types[i] = BidiClass::En;
        } else if types[i] == BidiClass::Cs {
            if types[i - 1] == BidiClass::En && types[i + 1] == BidiClass::En {
                types[i] = BidiClass::En;
            } else if types[i - 1] == BidiClass::An && types[i + 1] == BidiClass::An {
                types[i] = BidiClass::An;
            }
        }
    }
    // W5: ET adjacent to EN -> EN
    for i in 0..n {
        if types[i] == BidiClass::Et {
            let left_en = i > 0 && types[i - 1] == BidiClass::En;
            let right_en = i + 1 < n && types[i + 1] == BidiClass::En;
            if left_en || right_en {
                types[i] = BidiClass::En;
            }
        }
    }
    // W6: Remaining separators/terminators -> ON
    for t in &mut types {
        if matches!(*t, BidiClass::Es | BidiClass::Et | BidiClass::Cs) {
            *t = BidiClass::On;
        }
    }
    // W7: EN after L (with base L) -> L
    let mut last_strong = sos_class;
    for t in &mut types {
        match *t {
            BidiClass::L | BidiClass::R => last_strong = *t,
            BidiClass::En if last_strong == BidiClass::L => *t = BidiClass::L,
            _ => {}
        }
    }

    // N1 / N2: Resolve neutrals (`Ws`, `On`) between surrounding strong types.
    let effective_strong = |t: BidiClass| -> Option<BidiClass> {
        match t {
            BidiClass::L => Some(BidiClass::L),
            BidiClass::R | BidiClass::En | BidiClass::An => Some(BidiClass::R),
            _ => None,
        }
    };
    let mut i = 0usize;
    while i < n {
        if effective_strong(types[i]).is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && effective_strong(types[i]).is_none() {
            i += 1;
        }
        let prev_s = if start == 0 {
            sos_class
        } else {
            effective_strong(types[start - 1]).unwrap_or(sos_class)
        };
        let next_s = if i >= n {
            sos_class
        } else {
            effective_strong(types[i]).unwrap_or(sos_class)
        };
        let resolved = if prev_s == next_s {
            prev_s
        } else if base_dir == TextDirection::Rtl {
            BidiClass::R
        } else {
            BidiClass::L
        };
        for item in &mut types[start..i] {
            *item = resolved;
        }
    }

    // I1 / I2: Assign resolved embedding levels.
    let mut levels = Vec::with_capacity(n);
    let mut dirs = Vec::with_capacity(n);
    for t in types {
        let lvl = if base_level % 2 == 0 {
            match t {
                BidiClass::R => base_level + 1,
                BidiClass::An | BidiClass::En => base_level + 2,
                _ => base_level,
            }
        } else {
            match t {
                BidiClass::L | BidiClass::En | BidiClass::An => base_level + 1,
                _ => base_level,
            }
        };
        dirs.push(if lvl % 2 == 1 {
            TextDirection::Rtl
        } else {
            TextDirection::Ltr
        });
        levels.push(lvl);
    }

    (levels, dirs)
}

fn reorder_visual_indices(levels: &[u8]) -> Vec<usize> {
    let n = levels.len();
    let mut order: Vec<usize> = (0..n).collect();
    if n <= 1 {
        return order;
    }
    let max_lvl = *levels.iter().max().unwrap_or(&0);
    let min_odd = levels
        .iter()
        .copied()
        .filter(|l| l % 2 == 1)
        .min()
        .unwrap_or(max_lvl.saturating_add(1));
    if min_odd > max_lvl {
        return order;
    }
    for lvl in (min_odd..=max_lvl).rev() {
        let mut i = 0usize;
        while i < n {
            if levels[order[i]] >= lvl {
                let start = i;
                while i < n && levels[order[i]] >= lvl {
                    i += 1;
                }
                order[start..i].reverse();
            } else {
                i += 1;
            }
        }
    }
    order
}

// ---------------------------------------------------------------------------
// Single Shared Shaping & Metrics Pipeline
// ---------------------------------------------------------------------------

/// A single shaped visual glyph cluster positioned relative to its line origin.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedGlyph {
    pub glyph_char: char,
    pub cluster: String,
    pub combining_marks: Vec<char>,
    pub x_px: f32,
    pub advance_px: f32,
    pub byte_start: usize,
    pub byte_end: usize,
    pub direction: TextDirection,
}

/// One visually ordered line of shaped glyphs.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedLine {
    pub glyphs: Vec<ShapedGlyph>,
    pub width_px: f32,
    pub height_px: f32,
    pub base_direction: TextDirection,
}

/// Complete shaped and measured text output shared between layout (`zulvox-ui`) and GPU rendering (`zulvox-render`).
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedText {
    pub lines: Vec<ShapedLine>,
    pub width_px: f32,
    pub height_px: f32,
    pub base_direction: TextDirection,
}

/// Returns `true` when `ch` is an Arabic character or Arabic presentation form (`U+0600..=0x06FF`, `U+FB50..=0xFEFF`).
pub fn is_arabic_char(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF
    )
}

/// Returns `true` when `ch` is a CJK ideograph, Hiragana, Katakana, Hangul, or fullwidth glyph.
pub fn is_cjk_or_wide_char(ch: char) -> bool {
    let c = ch as u32;
    (0x2E80..=0x9FFF).contains(&c)
        || (0xAC00..=0xD7AF).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0xFF00..=0xFFEF).contains(&c)
}

/// Deterministic `em` advance width shared identically by `zulvox-ui::layout`, `zulvox-ui::critic`,
/// and `zulvox-render` (`UiPass` + `fallback_glyphs`).
pub fn builtin_glyph_advance_em(glyph_char: char, cluster: &str) -> f32 {
    let code = glyph_char as u32;
    if code < 0x20 {
        return 0.0;
    }
    // Multi-codepoint emoji clusters (ZWJ sequences like 👨‍👩‍👧‍👦 or RI flags 🇺🇸) shape into one wide cell.
    if cluster.chars().count() > 1 && is_extended_pictographic(glyph_char)
        || (0x1F1E6..=0x1F1FF).contains(&code)
    {
        return 0.95;
    }
    if (0x20..=0x7E).contains(&code) {
        return UBUNTU_LIGHT_ADVANCE_EM[(code - 0x20) as usize];
    }
    if is_extended_pictographic(glyph_char) {
        return 0.95;
    }
    if is_cjk_or_wide_char(glyph_char) {
        return 0.95;
    }
    if is_arabic_char(glyph_char) {
        return match glyph_char {
            // Narrow vertical Arabic forms (Alef, Dal, Reh, Zain, Waw, etc.)
            '\u{0627}'
            | '\u{0622}'
            | '\u{0623}'
            | '\u{0625}'
            | '\u{FE8D}'
            | '\u{FE8E}'
            | '\u{FE81}'
            | '\u{FE82}'
            | '\u{FE83}'
            | '\u{FE84}'
            | '\u{FE87}'
            | '\u{FE88}'
            | '\u{062F}'
            | '\u{0630}'
            | '\u{0631}'
            | '\u{0632}'
            | '\u{FEA9}'..='\u{FEB0}' => 0.38,
            // Lam-Alef ligatures
            '\u{FEF5}'..='\u{FEFC}' => 0.68,
            // Wide Arabic letters (Seen, Sheen, Sad, Dad, etc.)
            '\u{0633}'..='\u{0636}' | '\u{FEB1}'..='\u{FEC0}' => 0.74,
            // Arabic-Indic digits
            '\u{0660}'..='\u{0669}' | '\u{06F0}'..='\u{06F9}' => 0.52,
            // Transparent diacritics if standalone
            ch if is_combining_extend(ch) => 0.0,
            _ => 0.56,
        };
    }
    if is_combining_extend(glyph_char) || code == 0x200D {
        return 0.0;
    }
    if matches!(glyph_char, '¡' | '¿') {
        0.28
    } else if matches!(glyph_char, '—' | '–' | '…') {
        0.82
    } else if matches!(
        glyph_char,
        '★' | '☆' | '→' | '←' | '↑' | '↓' | '×' | '·' | '•'
    ) {
        0.62
    } else if (0x00C0..=0x024F).contains(&code) {
        0.52
    } else {
        UBUNTU_LIGHT_ADVANCE_EM[(b'?' - 0x20) as usize]
    }
}

/// Shapes and measures `text` at `font_size` using the built-in deterministic metrics.
pub fn shape_and_measure_text(text: &str, font_size: f32) -> ShapedText {
    shape_and_measure_text_with_provider(text, font_size, None, &mut |ch, cluster| {
        builtin_glyph_advance_em(ch, cluster)
    })
}

/// Shapes and measures `text` using a custom `em` advance callback (`advance_em(glyph_char, cluster)`)
/// and optional line height override (`line_height_px`), guaranteeing identical layout and rendering.
pub fn shape_and_measure_text_with_provider(
    text: &str,
    font_size: f32,
    line_height_px: Option<f32>,
    advance_em_fn: &mut dyn FnMut(char, &str) -> f32,
) -> ShapedText {
    let fs = if font_size.is_finite() && font_size > 0.0 {
        font_size
    } else {
        DEFAULT_FONT_SIZE
    };
    let line_h = line_height_px
        .filter(|h| h.is_finite() && *h > 0.0)
        .unwrap_or(fs * LINE_HEIGHT_FACTOR);

    if text.is_empty() {
        return ShapedText {
            lines: Vec::new(),
            width_px: 0.0,
            height_px: 0.0,
            base_direction: TextDirection::Ltr,
        };
    }

    let mut shaped_lines = Vec::new();
    let mut max_w = 0.0f32;
    let mut para_dir = TextDirection::Ltr;
    let mut line_byte_offset = 0usize;

    for (li, raw_line) in text.split('\n').enumerate() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let logical = build_logical_clusters(line);
        let base_dir = detect_paragraph_direction(&logical);
        if li == 0 {
            para_dir = base_dir;
        }
        let (levels, dirs) = resolve_bidi_levels(&logical, base_dir);
        let visual_order = reorder_visual_indices(&levels);

        let mut glyphs = Vec::with_capacity(visual_order.len());
        let mut cursor_x = 0.0f32;
        for &idx in &visual_order {
            let lc = &logical[idx];
            let dir = dirs[idx];
            let ch = if dir == TextDirection::Rtl {
                mirror_char_if_rtl(lc.glyph_char)
            } else {
                lc.glyph_char
            };
            let adv_em = advance_em_fn(ch, &lc.cluster);
            let adv_px = (if adv_em.is_finite() && adv_em >= 0.0 {
                adv_em
            } else {
                0.0
            }) * fs;
            glyphs.push(ShapedGlyph {
                glyph_char: ch,
                cluster: lc.cluster.clone(),
                combining_marks: lc.combining_marks.clone(),
                x_px: cursor_x,
                advance_px: adv_px,
                byte_start: line_byte_offset + lc.byte_start,
                byte_end: line_byte_offset + lc.byte_end,
                direction: dir,
            });
            cursor_x += adv_px;
        }
        if cursor_x > max_w {
            max_w = cursor_x;
        }
        shaped_lines.push(ShapedLine {
            glyphs,
            width_px: cursor_x,
            height_px: line_h,
            base_direction: base_dir,
        });
        line_byte_offset += raw_line.len() + 1;
    }

    let total_h = shaped_lines.iter().map(|l| l.height_px).sum();
    ShapedText {
        lines: shaped_lines,
        width_px: max_w,
        height_px: total_h,
        base_direction: para_dir,
    }
}

/// Computes the visual X offset (relative to line start) for a logical UTF-8 `byte_offset`
/// within a [`ShapedLine`], supporting both LTR and RTL runs cleanly.
pub fn caret_x_in_shaped_line(
    line: &ShapedLine,
    line_start_byte: usize,
    byte_offset: usize,
) -> f32 {
    if line.glyphs.is_empty() {
        return 0.0;
    }
    let target = byte_offset.max(line_start_byte);
    // Find the glyph whose source byte range contains or immediately follows `target`.
    let mut best_after_x = if line.base_direction == TextDirection::Rtl {
        0.0
    } else {
        line.width_px
    };
    let mut found = false;
    for g in &line.glyphs {
        match target.cmp(&g.byte_start) {
            Ordering::Equal => {
                best_after_x = if g.direction == TextDirection::Rtl {
                    g.x_px + g.advance_px
                } else {
                    g.x_px
                };
                found = true;
                break;
            }
            Ordering::Greater if target < g.byte_end => {
                best_after_x = if g.direction == TextDirection::Rtl {
                    g.x_px
                } else {
                    g.x_px + g.advance_px
                };
                found = true;
                break;
            }
            _ => {}
        }
    }
    if !found {
        // Placed at end of logical line: left edge in RTL, right edge in LTR.
        if let Some(last_logical) = line.glyphs.iter().max_by_key(|g| g.byte_end) {
            best_after_x = if last_logical.direction == TextDirection::Rtl {
                last_logical.x_px
            } else {
                last_logical.x_px + last_logical.advance_px
            };
        }
    }
    best_after_x
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust JSON Serde Deserializer (avoids extra Cargo dependency)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub(crate) struct JsonParseError(String);

impl std::fmt::Display for JsonParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JsonParseError {}

impl serde::de::Error for JsonParseError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct MiniJsonDe<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MiniJsonDe<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Result<u8, JsonParseError> {
        self.skip_ws();
        self.bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| JsonParseError("unexpected EOF".to_string()))
    }

    fn parse_str(&mut self) -> Result<String, JsonParseError> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(JsonParseError("expected string".to_string()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| JsonParseError("unterminated escape".to_string()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                        {
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| JsonParseError("invalid surrogate".to_string()))?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| JsonParseError("invalid unicode".to_string()))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(JsonParseError("invalid escape".to_string())),
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| JsonParseError("invalid utf-8".to_string()))?;
                let ch = s
                    .chars()
                    .next()
                    .ok_or_else(|| JsonParseError("unexpected EOF".to_string()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(JsonParseError("unterminated string".to_string()))
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonParseError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| JsonParseError("short \\u escape".to_string()))?;
        let s =
            std::str::from_utf8(slice).map_err(|_| JsonParseError("bad \\u escape".to_string()))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| JsonParseError("bad hex in \\u escape".to_string()))?;
        self.pos += 4;
        Ok(val)
    }
}

impl<'de, 'a> serde::Deserializer<'de> for &mut MiniJsonDe<'a> {
    type Error = JsonParseError;

    fn deserialize_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.peek()? {
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    visitor.visit_unit()
                } else {
                    Err(JsonParseError("expected null".to_string()))
                }
            }
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    visitor.visit_bool(true)
                } else {
                    Err(JsonParseError("expected true".to_string()))
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    visitor.visit_bool(false)
                } else {
                    Err(JsonParseError("expected false".to_string()))
                }
            }
            b'"' => visitor.visit_string(self.parse_str()?),
            b'[' => {
                self.pos += 1;
                visitor.visit_seq(MiniSeqAccess {
                    de: self,
                    first: true,
                })
            }
            b'{' => {
                self.pos += 1;
                visitor.visit_map(MiniMapAccess {
                    de: self,
                    first: true,
                })
            }
            b'-' | b'0'..=b'9' => {
                let start = self.pos;
                if self.bytes[self.pos] == b'-' {
                    self.pos += 1;
                }
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                let mut is_float = false;
                if self.bytes.get(self.pos) == Some(&b'.') {
                    is_float = true;
                    self.pos += 1;
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                }
                if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                    is_float = true;
                    self.pos += 1;
                    if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                }
                let num_str = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| JsonParseError("bad number".to_string()))?;
                if is_float {
                    let f = num_str
                        .parse::<f64>()
                        .map_err(|_| JsonParseError("bad float".to_string()))?;
                    visitor.visit_f64(f)
                } else if num_str.starts_with('-') {
                    let i = num_str
                        .parse::<i64>()
                        .map_err(|_| JsonParseError("bad i64".to_string()))?;
                    visitor.visit_i64(i)
                } else {
                    let u = num_str
                        .parse::<u64>()
                        .map_err(|_| JsonParseError("bad u64".to_string()))?;
                    visitor.visit_u64(u)
                }
            }
            c => Err(JsonParseError(format!("unexpected byte 0x{c:02x}"))),
        }
    }

    fn deserialize_option<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if self.peek()? == b'n' && self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
            self.pos += 4;
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    fn deserialize_newtype_struct<V: serde::de::Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}

struct MiniSeqAccess<'a, 'b> {
    de: &'b mut MiniJsonDe<'a>,
    first: bool,
}

impl<'de, 'a, 'b> serde::de::SeqAccess<'de> for MiniSeqAccess<'a, 'b> {
    type Error = JsonParseError;

    fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        if self.de.peek()? == b']' {
            self.de.pos += 1;
            return Ok(None);
        }
        if !self.first {
            if self.de.peek()? != b',' {
                return Err(JsonParseError("expected ',' in array".to_string()));
            }
            self.de.pos += 1;
        }
        self.first = false;
        seed.deserialize(&mut *self.de).map(Some)
    }
}

struct MiniMapAccess<'a, 'b> {
    de: &'b mut MiniJsonDe<'a>,
    first: bool,
}

impl<'de, 'a, 'b> serde::de::MapAccess<'de> for MiniMapAccess<'a, 'b> {
    type Error = JsonParseError;

    fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        if self.de.peek()? == b'}' {
            self.de.pos += 1;
            return Ok(None);
        }
        if !self.first {
            if self.de.peek()? != b',' {
                return Err(JsonParseError("expected ',' in object".to_string()));
            }
            self.de.pos += 1;
        }
        self.first = false;
        seed.deserialize(&mut *self.de).map(Some)
    }

    fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        if self.de.peek()? != b':' {
            return Err(JsonParseError("expected ':' in object".to_string()));
        }
        self.de.pos += 1;
        seed.deserialize(&mut *self.de)
    }
}

pub(crate) fn parse_json_via_serde<T: serde::de::DeserializeOwned>(
    input: &str,
) -> Result<T, JsonParseError> {
    let mut de = MiniJsonDe::new(input);
    let val = T::deserialize(&mut de)?;
    de.skip_ws();
    if de.pos != de.bytes.len() {
        return Err(JsonParseError("trailing characters after JSON".to_string()));
    }
    Ok(val)
}
