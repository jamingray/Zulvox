//! Deterministic CSS stylesheet parser and specificity-ordered style resolver.

use std::collections::BTreeMap;

use zulvox_contract::{UiImageRendering, UiStyle};

use crate::TsxUiError;

/// Supported CSS selector forms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CssSelector {
    /// Element/tag selector (matched case-insensitively), specificity `1`.
    Tag(String),
    /// Class selector (`.name`), specificity `10`.
    Class(String),
    /// ID selector (`#name`), specificity `100`.
    Id(String),
}

impl CssSelector {
    /// Specificity weight (`tag = 1`, `class = 10`, `id = 100`).
    pub fn specificity(&self) -> u32 {
        match self {
            Self::Tag(_) => 1,
            Self::Class(_) => 10,
            Self::Id(_) => 100,
        }
    }

    fn matches(&self, tag: &str, id: Option<&str>, classes: &[&str]) -> bool {
        match self {
            Self::Tag(t) => t.eq_ignore_ascii_case(tag),
            Self::Class(c) => classes.contains(&c.as_str()),
            Self::Id(i) => id == Some(i.as_str()),
        }
    }
}

/// Single parsed CSS rule entry (one selector per entry, preserving source order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CssRule {
    pub selector: CssSelector,
    pub declarations: Vec<(String, String)>,
    pub specificity: u32,
    pub order: usize,
}

/// Parsed CSS stylesheet with `:root` custom properties and flat rules.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stylesheet {
    pub rules: Vec<CssRule>,
    pub vars: BTreeMap<String, String>,
}

const MAX_VAR_DEPTH: usize = 32;

/// Strips `/* ... */` comments while rejecting unterminated block comments.
fn strip_comments(css: &str) -> Result<String, TsxUiError> {
    let mut out = String::with_capacity(css.len());
    let bytes = css.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(TsxUiError::CssSyntax(format!(
                    "unterminated block comment at byte {start}"
                )));
            }
            // Replace comment with a space so adjacent tokens remain separated.
            out.push(' ');
            continue;
        }
        let ch = css[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    Ok(out)
}

/// Splits `input` by `delim` at parenthesis/quote nesting depth 0.
fn split_top_level(input: &str, delim: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut paren_depth = 0usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut start = 0usize;

    for (idx, ch) in input.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '(' => paren_depth += 1,
            ')' => paren_depth = paren_depth.saturating_sub(1),
            c if c == delim && paren_depth == 0 => {
                parts.push(&input[start..idx]);
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&input[start..]);
    parts
}

/// Splits `input` on ASCII whitespace at parenthesis/quote nesting depth 0.
fn split_whitespace_top_level(input: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut paren_depth = 0usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut start: Option<usize> = None;

    for (idx, ch) in input.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
            if start.is_none() {
                start = Some(idx);
            }
            continue;
        }
        if ch == '(' {
            paren_depth += 1;
            if start.is_none() {
                start = Some(idx);
            }
            continue;
        }
        if ch == ')' {
            paren_depth = paren_depth.saturating_sub(1);
            continue;
        }
        if ch.is_ascii_whitespace() && paren_depth == 0 {
            if let Some(s) = start.take() {
                tokens.push(&input[s..idx]);
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        tokens.push(&input[s..]);
    }
    tokens
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_' || first == '-') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

enum ParsedSelector {
    Root,
    Rule(CssSelector),
}

fn parse_selector(raw: &str) -> Result<ParsedSelector, TsxUiError> {
    let sel = raw.trim();
    if sel.is_empty() {
        return Err(TsxUiError::CssSyntax("empty selector".to_string()));
    }
    if sel == ":root" {
        return Ok(ParsedSelector::Root);
    }
    if let Some(id) = sel.strip_prefix('#') {
        if !is_valid_ident(id) {
            return Err(TsxUiError::CssSyntax(format!(
                "invalid id selector '{sel}'"
            )));
        }
        return Ok(ParsedSelector::Rule(CssSelector::Id(id.to_string())));
    }
    if let Some(class) = sel.strip_prefix('.') {
        if !is_valid_ident(class) {
            return Err(TsxUiError::CssSyntax(format!(
                "invalid class selector '{sel}'"
            )));
        }
        return Ok(ParsedSelector::Rule(CssSelector::Class(class.to_string())));
    }
    if is_valid_ident(sel) {
        return Ok(ParsedSelector::Rule(CssSelector::Tag(
            sel.to_ascii_lowercase(),
        )));
    }
    Err(TsxUiError::CssSyntax(format!(
        "unsupported or invalid selector '{sel}'"
    )))
}

fn parse_declarations(block: &str) -> Result<Vec<(String, String)>, TsxUiError> {
    let mut decls = Vec::new();
    for part in split_top_level(block, ';') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((raw_prop, raw_val)) = trimmed.split_once(':') else {
            return Err(TsxUiError::CssSyntax(format!(
                "declaration missing ':' in '{trimmed}'"
            )));
        };
        let prop = raw_prop.trim().to_ascii_lowercase();
        let val = raw_val.trim();
        if prop.is_empty() {
            return Err(TsxUiError::CssSyntax(format!(
                "empty property name in '{trimmed}'"
            )));
        }
        if val.is_empty() {
            return Err(TsxUiError::CssSyntax(format!(
                "empty value for property '{prop}'"
            )));
        }
        decls.push((prop, val.to_string()));
    }
    Ok(decls)
}

/// Parses a deterministic subset of CSS into a [`Stylesheet`].
///
/// Supports `:root` custom properties, `tag`, `.class`, `#id`, and comma-separated selector lists.
pub fn parse_stylesheet(css: &str) -> Result<Stylesheet, TsxUiError> {
    let cleaned = strip_comments(css)?;
    let mut sheet = Stylesheet::default();
    let mut rule_order = 0usize;
    let mut pos = 0usize;

    let bytes = cleaned.as_bytes();
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }

        // Read selector list until '{' while rejecting stray '}' first.
        let sel_start = pos;
        let mut open_brace = None;
        while pos < bytes.len() {
            match bytes[pos] {
                b'{' => {
                    open_brace = Some(pos);
                    pos += 1;
                    break;
                }
                b'}' => {
                    return Err(TsxUiError::CssSyntax(format!(
                        "unexpected '}}' at byte {pos}"
                    )));
                }
                _ => pos += 1,
            }
        }
        let Some(open_idx) = open_brace else {
            return Err(TsxUiError::CssSyntax(
                "unexpected trailing tokens without '{' block".to_string(),
            ));
        };
        let selector_list = cleaned[sel_start..open_idx].trim();
        if selector_list.is_empty() {
            return Err(TsxUiError::CssSyntax(
                "missing selector before '{'".to_string(),
            ));
        }

        // Read declaration block until matching '}', rejecting nested '{'.
        let block_start = pos;
        let mut close_brace = None;
        let mut quote: Option<u8> = None;
        while pos < bytes.len() {
            let b = bytes[pos];
            if let Some(q) = quote {
                if b == b'\\' && pos + 1 < bytes.len() {
                    pos += 2;
                    continue;
                }
                if b == q {
                    quote = None;
                }
                pos += 1;
                continue;
            }
            match b {
                b'"' | b'\'' => quote = Some(b),
                b'{' => {
                    return Err(TsxUiError::CssSyntax(format!(
                        "unexpected nested '{{' at byte {pos}"
                    )));
                }
                b'}' => {
                    close_brace = Some(pos);
                    pos += 1;
                    break;
                }
                _ => {}
            }
            pos += 1;
        }
        let Some(close_idx) = close_brace else {
            return Err(TsxUiError::CssSyntax(
                "unclosed '{' block before end of stylesheet".to_string(),
            ));
        };
        if quote.is_some() {
            return Err(TsxUiError::CssSyntax(
                "unterminated string literal in stylesheet".to_string(),
            ));
        }

        let block = &cleaned[block_start..close_idx];
        let declarations = parse_declarations(block)?;

        let mut has_rule = false;
        let order = rule_order;
        for raw_sel in split_top_level(selector_list, ',') {
            match parse_selector(raw_sel)? {
                ParsedSelector::Root => {
                    for (prop, val) in &declarations {
                        if prop.starts_with("--") {
                            sheet.vars.insert(prop.clone(), val.clone());
                        }
                    }
                }
                ParsedSelector::Rule(selector) => {
                    has_rule = true;
                    let specificity = selector.specificity();
                    sheet.rules.push(CssRule {
                        selector,
                        declarations: declarations.clone(),
                        specificity,
                        order,
                    });
                }
            }
        }
        if has_rule {
            rule_order += 1;
        }
    }

    Ok(sheet)
}

/// Recursively resolves `var(--name)` and `var(--name, fallback)` references against `vars`.
pub(crate) fn resolve_vars(value: &str, vars: &BTreeMap<String, String>) -> String {
    let mut stack = Vec::new();
    resolve_vars_inner(value, vars, &mut stack, 0)
}

fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (rel, ch) in s[open_idx..].char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open_idx + rel);
                }
            }
            _ => {}
        }
    }
    None
}

fn resolve_vars_inner(
    value: &str,
    vars: &BTreeMap<String, String>,
    stack: &mut Vec<String>,
    depth: usize,
) -> String {
    if depth > MAX_VAR_DEPTH || !value.contains("var(") {
        return value.to_string();
    }
    let mut out = String::with_capacity(value.len());
    let mut rest = value;

    while let Some(pos) = rest.find("var(") {
        // Ensure `var(` is not a suffix of another identifier (e.g. `myvar(`).
        if pos > 0 {
            let prev = rest[..pos].chars().next_back().unwrap_or(' ');
            if prev.is_ascii_alphanumeric() || prev == '_' || prev == '-' {
                out.push_str(&rest[..pos + 4]);
                rest = &rest[pos + 4..];
                continue;
            }
        }
        out.push_str(&rest[..pos]);
        let open_idx = pos + 3;
        let Some(close_idx) = find_matching_paren(rest, open_idx) else {
            out.push_str(&rest[pos..]);
            return out;
        };
        let inner = &rest[open_idx + 1..close_idx];
        let (raw_name, fallback) = match split_top_level(inner, ',').as_slice() {
            [name] => (name.trim(), None),
            [name, ..] => {
                let first_comma =
                    inner.len() - inner.strip_prefix(name).map_or(0, |tail| tail.len());
                let after_name = &inner[first_comma..];
                let fb = after_name.strip_prefix(',').map(str::trim);
                (name.trim(), fb)
            }
            [] => ("", None),
        };
        let var_name = raw_name.to_ascii_lowercase();
        if var_name.starts_with("--")
            && !stack.iter().any(|s| s == &var_name)
            && let Some(mapped) = vars.get(&var_name)
        {
            stack.push(var_name);
            let expanded = resolve_vars_inner(mapped, vars, stack, depth + 1);
            stack.pop();
            out.push_str(&expanded);
        } else if let Some(fb) = fallback {
            let expanded = resolve_vars_inner(fb, vars, stack, depth + 1);
            out.push_str(&expanded);
        } else {
            out.push_str(&rest[pos..=close_idx]);
        }
        rest = &rest[close_idx + 1..];
    }

    out.push_str(rest);
    out
}

pub(crate) fn parse_px_value(raw: &str) -> Option<f32> {
    let s = raw.trim();
    if let Some(num) = s.strip_suffix("px") {
        num.trim().parse::<f32>().ok().filter(|v| v.is_finite())
    } else {
        let v = s.parse::<f32>().ok().filter(|v| v.is_finite())?;
        // Per CSS rules, unitless lengths are allowed here for 0 and numeric inputs.
        Some(v)
    }
}

pub(crate) fn parse_pct_value(raw: &str) -> Option<f32> {
    let s = raw.trim();
    let num = s.strip_suffix('%')?;
    num.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

pub(crate) fn parse_padding_shorthand(raw: &str) -> Option<[f32; 4]> {
    let tokens = split_whitespace_top_level(raw);
    let vals: Option<Vec<f32>> = tokens.into_iter().map(parse_px_value).collect();
    let vals = vals?;
    match vals.as_slice() {
        [a] => Some([*a, *a, *a, *a]),
        [v, h] => Some([*v, *h, *v, *h]),
        [t, h, b] => Some([*t, *h, *b, *h]),
        [t, r, b, l] => Some([*t, *r, *b, *l]),
        _ => None,
    }
}

fn parse_rgb_channel(raw: &str) -> Option<u8> {
    let s = raw.trim();
    if let Some(pct) = s.strip_suffix('%') {
        let p = pct.trim().parse::<f32>().ok()?;
        Some(((p.clamp(0.0, 100.0) / 100.0) * 255.0).round() as u8)
    } else {
        let v = s.parse::<f32>().ok()?;
        Some(v.clamp(0.0, 255.0).round() as u8)
    }
}

fn parse_alpha_channel(raw: &str) -> Option<u8> {
    let s = raw.trim();
    let a = if let Some(pct) = s.strip_suffix('%') {
        pct.trim().parse::<f32>().ok()? / 100.0
    } else {
        s.parse::<f32>().ok()?
    };
    Some((a.clamp(0.0, 1.0) * 255.0).round() as u8)
}

/// Normalizes `rgb(...)`, `rgba(...)`, and `transparent` into `#rrggbb` / `#rrggbbaa`
/// so downstream `parse_hex_rgba` contrast checks work uniformly; leaves hex values intact.
pub(crate) fn normalize_color(raw: &str) -> String {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("transparent") {
        return "#00000000".to_string();
    }
    let lower = s.to_ascii_lowercase();
    if let Some(inner) = lower
        .strip_prefix("rgba(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let parts: Vec<&str> = split_top_level(inner, ',');
        if parts.len() == 4
            && let (Some(r), Some(g), Some(b), Some(a)) = (
                parse_rgb_channel(parts[0]),
                parse_rgb_channel(parts[1]),
                parse_rgb_channel(parts[2]),
                parse_alpha_channel(parts[3]),
            )
        {
            return format!("#{r:02x}{g:02x}{b:02x}{a:02x}");
        }
    } else if let Some(inner) = lower
        .strip_prefix("rgb(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let parts: Vec<&str> = split_top_level(inner, ',');
        if parts.len() == 3
            && let (Some(r), Some(g), Some(b)) = (
                parse_rgb_channel(parts[0]),
                parse_rgb_channel(parts[1]),
                parse_rgb_channel(parts[2]),
            )
        {
            return format!("#{r:02x}{g:02x}{b:02x}");
        }
    }
    s.to_string()
}

pub(crate) fn apply_border_shorthand(style: &mut UiStyle, raw: &str) {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("none") || s == "0" || s == "0px" {
        style.border_width = Some(0.0);
        return;
    }
    for tok in split_whitespace_top_level(s) {
        let lower = tok.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "solid" | "dashed" | "dotted" | "double" | "groove" | "ridge" | "inset" | "outset"
        ) {
            continue;
        }
        if lower == "none" {
            style.border_width = Some(0.0);
        } else if let Some(w) = parse_px_value(tok) {
            style.border_width = Some(w);
        } else if tok.starts_with('#')
            || lower.starts_with("rgb(")
            || lower.starts_with("rgba(")
            || lower == "transparent"
        {
            style.border_color = Some(normalize_color(tok));
        }
    }
}

fn apply_declaration(
    style: &mut UiStyle,
    prop: &str,
    raw_value: &str,
    vars: &BTreeMap<String, String>,
) {
    if prop.starts_with("--") {
        return;
    }
    let val = resolve_vars(raw_value, vars);
    let val = val.trim();
    if val.is_empty() {
        return;
    }

    match prop {
        "display" => style.display = Some(val.to_ascii_lowercase()),
        "flex-direction" | "direction" => style.direction = Some(val.to_ascii_lowercase()),
        "align-items" => style.align_items = Some(val.to_ascii_lowercase()),
        "justify-content" => style.justify_content = Some(val.to_ascii_lowercase()),
        "position" => style.position = Some(val.to_ascii_lowercase()),
        "top" => {
            if let Some(v) = parse_px_value(val) {
                style.top = Some(v);
            }
        }
        "right" => {
            if let Some(v) = parse_px_value(val) {
                style.right = Some(v);
            }
        }
        "bottom" => {
            if let Some(v) = parse_px_value(val) {
                style.bottom = Some(v);
            }
        }
        "left" => {
            if let Some(v) = parse_px_value(val) {
                style.left = Some(v);
            }
        }
        "width" => {
            if let Some(p) = parse_pct_value(val) {
                style.width_pct = Some(p);
                style.width = None;
            } else if let Some(px) = parse_px_value(val) {
                style.width = Some(px);
                style.width_pct = None;
            }
        }
        "height" => {
            if let Some(p) = parse_pct_value(val) {
                style.height_pct = Some(p);
                style.height = None;
            } else if let Some(px) = parse_px_value(val) {
                style.height = Some(px);
                style.height_pct = None;
            }
        }
        "min-width" => {
            if let Some(v) = parse_px_value(val) {
                style.min_width = Some(v);
            }
        }
        "min-height" => {
            if let Some(v) = parse_px_value(val) {
                style.min_height = Some(v);
            }
        }
        "flex-grow" => {
            if let Ok(v) = val.parse::<f32>()
                && v.is_finite()
            {
                style.flex_grow = Some(v);
            }
        }
        "padding" => {
            if let Some(pad) = parse_padding_shorthand(val) {
                style.padding = Some(pad);
            }
        }
        "gap" => {
            if let Some(v) = parse_px_value(val) {
                style.gap = Some(v);
            }
        }
        "background" | "background-color" => style.background = Some(normalize_color(val)),
        "border" => apply_border_shorthand(style, val),
        "border-color" => style.border_color = Some(normalize_color(val)),
        "border-width" => {
            if let Some(v) = parse_px_value(val) {
                style.border_width = Some(v);
            }
        }
        "border-radius" => {
            if let Some(v) = parse_px_value(val) {
                style.border_radius = Some(v);
            }
        }
        "color" => style.color = Some(normalize_color(val)),
        "font-size" => {
            if let Some(v) = parse_px_value(val) {
                style.font_size = Some(v);
            }
        }
        "opacity" => {
            if let Ok(v) = val.parse::<f32>()
                && v.is_finite()
            {
                style.opacity = Some(v);
            }
        }
        "overflow-y" | "overflow" => {
            style.overflow_y = Some(val.to_ascii_lowercase());
        }
        "transition" => {
            parse_css_transitions(val, &mut style.transitions);
        }
        "transform" => {
            if let Some((ox, oy)) = parse_css_translate(val) {
                style.offset_x = Some(ox);
                style.offset_y = Some(oy);
            }
        }
        "slice" | "border-image-slice" => {
            let nums: Vec<f32> = val
                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                .filter(|t| !t.is_empty())
                .filter_map(|t| t.trim_end_matches("px").parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .collect();
            style.slice = match nums.as_slice() {
                [a] => Some([*a, *a, *a, *a]),
                [v, h] => Some([*v, *h, *v, *h]),
                [t, h, b] => Some([*t, *h, *b, *h]),
                [t, r, b, l, ..] => Some([*t, *r, *b, *l]),
                _ => None,
            };
        }
        "font-asset" | "font_asset" => {
            let cleaned = strip_css_quotes(val).trim();
            if !cleaned.is_empty() {
                style.font_asset = Some(cleaned.to_string());
            }
        }
        "font-anti-alias" | "font_anti_alias" => {
            if let Some(b) = parse_css_bool(val) {
                style.font_anti_alias = Some(b);
            }
        }
        "image-rendering" | "image_rendering" => match val.trim().to_ascii_lowercase().as_str() {
            "auto" => style.image_rendering = Some(UiImageRendering::Auto),
            "pixelated" | "crisp-edges" => {
                style.image_rendering = Some(UiImageRendering::Pixelated);
            }
            _ => {}
        },
        "slice-insets-content" | "slice_insets_content" => {
            if let Some(b) = parse_css_bool(val) {
                style.slice_insets_content = Some(b);
            }
        }
        _ => {}
    }
}

pub(crate) fn strip_css_quotes(raw: &str) -> &str {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

pub(crate) fn parse_css_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

pub(crate) fn parse_css_transitions(val: &str, out: &mut Vec<zulvox_contract::UiTransitionSpec>) {
    for part in val.split(',') {
        let toks: Vec<&str> = part.split_ascii_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let prop = toks[0].to_ascii_lowercase();
        let dur_ms = toks
            .get(1)
            .and_then(|s| parse_duration_ms(s))
            .unwrap_or(180.0);
        let easing = toks
            .get(2)
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "ease-out".to_string());
        if dur_ms.is_finite() && dur_ms >= 0.0 && !prop.is_empty() {
            out.push(zulvox_contract::UiTransitionSpec {
                property: prop,
                duration_ms: dur_ms,
                easing,
            });
        }
    }
}

fn parse_duration_ms(s: &str) -> Option<f32> {
    let lower = s.trim().to_ascii_lowercase();
    if let Some(ms) = lower.strip_suffix("ms") {
        ms.trim().parse::<f32>().ok().filter(|v| v.is_finite())
    } else if let Some(sec) = lower.strip_suffix('s') {
        sec.trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| v * 1000.0)
    } else {
        None
    }
}

pub(crate) fn parse_css_translate(val: &str) -> Option<(f32, f32)> {
    let lower = val.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("translate(")
        && let Some(inner) = rest.strip_suffix(')')
    {
        let mut parts = inner.split(',').map(str::trim);
        let x = parts.next().and_then(parse_px_value).unwrap_or(0.0);
        let y = parts.next().and_then(parse_px_value).unwrap_or(0.0);
        return Some((x, y));
    }
    if let Some(rest) = lower.strip_prefix("translatex(")
        && let Some(inner) = rest.strip_suffix(')')
    {
        return Some((parse_px_value(inner.trim()).unwrap_or(0.0), 0.0));
    }
    if let Some(rest) = lower.strip_prefix("translatey(")
        && let Some(inner) = rest.strip_suffix(')')
    {
        return Some((0.0, parse_px_value(inner.trim()).unwrap_or(0.0)));
    }
    None
}

fn merge_inline_style(target: &mut UiStyle, inline: &UiStyle) {
    if inline.display.is_some() {
        target.display.clone_from(&inline.display);
    }
    if inline.direction.is_some() {
        target.direction.clone_from(&inline.direction);
    }
    if inline.align_items.is_some() {
        target.align_items.clone_from(&inline.align_items);
    }
    if inline.justify_content.is_some() {
        target.justify_content.clone_from(&inline.justify_content);
    }
    if inline.position.is_some() {
        target.position.clone_from(&inline.position);
    }
    if inline.top.is_some() {
        target.top = inline.top;
    }
    if inline.right.is_some() {
        target.right = inline.right;
    }
    if inline.bottom.is_some() {
        target.bottom = inline.bottom;
    }
    if inline.left.is_some() {
        target.left = inline.left;
    }
    if inline.width.is_some() {
        target.width = inline.width;
        target.width_pct = None;
    }
    if inline.width_pct.is_some() {
        target.width_pct = inline.width_pct;
        target.width = None;
    }
    if inline.height.is_some() {
        target.height = inline.height;
        target.height_pct = None;
    }
    if inline.height_pct.is_some() {
        target.height_pct = inline.height_pct;
        target.height = None;
    }
    if inline.min_width.is_some() {
        target.min_width = inline.min_width;
    }
    if inline.min_height.is_some() {
        target.min_height = inline.min_height;
    }
    if inline.flex_grow.is_some() {
        target.flex_grow = inline.flex_grow;
    }
    if inline.padding.is_some() {
        target.padding = inline.padding;
    }
    if inline.gap.is_some() {
        target.gap = inline.gap;
    }
    if inline.background.is_some() {
        target.background.clone_from(&inline.background);
    }
    if inline.border_color.is_some() {
        target.border_color.clone_from(&inline.border_color);
    }
    if inline.color.is_some() {
        target.color.clone_from(&inline.color);
    }
    if inline.border_width.is_some() {
        target.border_width = inline.border_width;
    }
    if inline.border_radius.is_some() {
        target.border_radius = inline.border_radius;
    }
    if inline.font_size.is_some() {
        target.font_size = inline.font_size;
    }
    if inline.opacity.is_some() {
        target.opacity = inline.opacity;
    }
    if inline.overflow_y.is_some() {
        target.overflow_y.clone_from(&inline.overflow_y);
    }
    if !inline.transitions.is_empty() {
        target.transitions.clone_from(&inline.transitions);
    }
    if inline.offset_x.is_some() {
        target.offset_x = inline.offset_x;
    }
    if inline.offset_y.is_some() {
        target.offset_y = inline.offset_y;
    }
    if inline.slice.is_some() {
        target.slice = inline.slice;
    }
    if inline.font_asset.is_some() {
        target.font_asset.clone_from(&inline.font_asset);
    }
    if inline.font_anti_alias.is_some() {
        target.font_anti_alias = inline.font_anti_alias;
    }
    if inline.image_rendering.is_some() {
        target.image_rendering = inline.image_rendering;
    }
    if inline.slice_insets_content.is_some() {
        target.slice_insets_content = inline.slice_insets_content;
    }
}

/// Resolves effective [`UiStyle`] for a node by applying matching CSS rules ordered by
/// specificity (`tag < .class < #id < inline`), breaking ties by source order.
pub fn resolve_node_style(
    sheet: &Stylesheet,
    tag: &str,
    id: Option<&str>,
    classes: &[&str],
    inline: &UiStyle,
) -> UiStyle {
    let mut matched: Vec<&CssRule> = sheet
        .rules
        .iter()
        .filter(|r| r.selector.matches(tag, id, classes))
        .collect();
    matched.sort_by_key(|r| (r.specificity, r.order));

    let mut resolved = UiStyle::default();
    for rule in matched {
        for (prop, val) in &rule.declarations {
            apply_declaration(&mut resolved, prop, val, &sheet.vars);
        }
    }
    merge_inline_style(&mut resolved, inline);
    resolved
}
