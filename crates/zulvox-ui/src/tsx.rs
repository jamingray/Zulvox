//! TSX + optional CSS compiler producing canonical [`UiDocument`] trees.

use std::collections::BTreeMap;

use oxc_allocator::Allocator;
use oxc_ast::ast::{
    ArrayExpressionElement, ArrowFunctionBody, BindingPattern, Declaration,
    ExportDefaultDeclarationKind, Expression, Function, JSXAttributeItem, JSXAttributeName,
    JSXAttributeValue, JSXChild, JSXElement, JSXElementName, JSXExpression, JSXFragment,
    MemberExpression, ObjectPropertyKind, PropertyKey, Statement, UnaryOperator,
};
use oxc_parser::Parser;
use oxc_span::SourceType;
use zulvox_contract::{
    UiDocument, UiImageRendering, UiNode, UiNodeKind, UiProgressOrientation, UiStyle,
};

use crate::TsxUiError;
use crate::css::{
    Stylesheet, apply_border_shorthand, normalize_color, parse_padding_shorthand, parse_pct_value,
    parse_px_value, parse_stylesheet, resolve_node_style, resolve_vars,
};

/// Canonical TypeScript declarations for `@zulvox/ui` HUD/menu components.
pub const ZULVOX_UI_DTS: &str = r#"// Auto-generated Zulvox @zulvox/ui declarations.
// Do not edit manually; synced by `zulvox build` and `zulvox-mcp`.

declare module "@zulvox/ui" {
  export interface UiStyle {
    display?: "flex" | "none";
    direction?: "row" | "column";
    flexDirection?: "row" | "column";
    alignItems?: "start" | "flex-start" | "center" | "end" | "flex-end" | "stretch";
    justifyContent?:
      | "start"
      | "flex-start"
      | "center"
      | "end"
      | "flex-end"
      | "space-between"
      | "space-around"
      | "space-evenly"
      | "stretch";
    position?: "relative" | "absolute";
    top?: number | string;
    right?: number | string;
    bottom?: number | string;
    left?: number | string;
    width?: number | string;
    height?: number | string;
    widthPct?: number;
    heightPct?: number;
    minWidth?: number | string;
    minHeight?: number | string;
    flexGrow?: number;
    padding?: number | string | [number, number] | [number, number, number, number];
    gap?: number | string;
    background?: string;
    backgroundColor?: string;
    border?: string;
    borderColor?: string;
    borderWidth?: number | string;
    borderRadius?: number | string;
    color?: string;
    fontSize?: number | string;
    opacity?: number;
    overflowY?: "visible" | "scroll" | "auto";
    transition?: string;
    offsetX?: number;
    offsetY?: number;
    slice?: number | [number, number, number, number];
    fontAsset?: string;
    fontAntiAlias?: boolean;
    imageRendering?: "auto" | "pixelated";
    sliceInsetsContent?: boolean;
  }

  export type BuiltinUiAction =
    | "ui-toggle-pause"
    | "ui-reset"
    | "ui-open-graphics-settings"
    | "ui-close-graphics-settings"
    | "ui-graphics-save"
    | "ui-graphics-reset"
    | `ui-graphics-preset:${"low" | "medium" | "high" | "ultra"}`
    | `ui-graphics-upscaler:${"off" | "tsr" | "dlss"}`
    | `ui-graphics-rt:${"off" | "shadows" | "reflections" | "rtx_lighting" | "path_tracing"}`
    | `ui-graphics-ui-scale:${"auto" | "0.75" | "1.0" | "1.25" | "1.5" | "1.75" | "2.0" | "2.5" | "3.0"}`
    | `ui-graphics-window-mode:${"windowed" | "windowed_fullscreen" | "fullscreen"}`
    | `ui-graphics-resolution:${string}`
    | `ui-graphics-render-res:${string}`
    | `ui-audio-bus:${"master" | "music" | "sfx" | "ambient" | "ui"}`
    | `ui-audio-bus:${"master" | "music" | "sfx" | "ambient" | "ui"}:${number}`;

  /** Built-in engine UI action or custom action name delivered to script `onEvent(ctx, event)`. */
  export type UiAction = BuiltinUiAction | (string & {});

  export interface UiProps {
    id?: string;
    className?: string;
    style?: UiStyle;
    text?: string;
    textKey?: string;
    action?: UiAction;
    value?: number | string;
    min?: number;
    max?: number;
    step?: number;
    checked?: boolean;
    options?: string[];
    selectedIndex?: number;
    placeholder?: string;
    maxLength?: number;
    scrollY?: number;
    imageAsset?: string;
    src?: string;
    slice?: number | [number, number, number, number];
    segments?: number;
    segmentGapPx?: number;
    orientation?: "horizontal" | "vertical";
    segmentColor?: string;
    bindings?: Record<string, string>;
    focusable?: boolean;
    focusUp?: string;
    focusDown?: string;
    focusLeft?: string;
    focusRight?: string;
    focusNext?: string;
    focusPrev?: string;
    visible?: boolean | string;
    children?: unknown;
  }

  export function Container(props: UiProps): unknown;
  export function Panel(props: UiProps): unknown;
  export function Text(props: UiProps): unknown;
  export function Button(props: UiProps): unknown;
  export function Badge(props: UiProps): unknown;
  export function ProgressBar(props: UiProps): unknown;
  export function Image(props: UiProps): unknown;
  export function Spacer(props: UiProps): unknown;
  export function Slider(props: UiProps): unknown;
  export function Toggle(props: UiProps): unknown;
  export function ScrollView(props: UiProps): unknown;
  export function Dropdown(props: UiProps): unknown;
  export function TextInput(props: UiProps): unknown;
}
"#;

/// Returns the canonical TypeScript declaration contents for `@zulvox/ui`.
pub fn render_ui_dts() -> &'static str {
    ZULVOX_UI_DTS
}

enum RootJsx<'a> {
    Element(&'a JSXElement<'a>),
    Fragment(&'a JSXFragment<'a>),
}

/// Compiles TSX UI markup and an optional CSS stylesheet into a canonical [`UiDocument`].
pub fn compile_tsx_ui(
    tsx_src: &str,
    css_src: Option<&str>,
    doc_id: &str,
    doc_name: &str,
) -> Result<UiDocument, TsxUiError> {
    let sheet = match css_src {
        Some(css) if !css.trim().is_empty() => parse_stylesheet(css)?,
        _ => Stylesheet::default(),
    };

    let allocator = Allocator::default();
    let ret = Parser::new(&allocator, tsx_src, SourceType::tsx()).parse();
    if ret.fatal_error || !ret.diagnostics.is_empty() {
        let message = ret
            .diagnostics
            .first()
            .map(|diag| {
                let rendered = diag.clone().render_with_source_code(tsx_src);
                rendered
                    .lines()
                    .next()
                    .unwrap_or("syntax error")
                    .to_string()
            })
            .unwrap_or_else(|| "fatal TSX parse error".to_string());
        return Err(TsxUiError::TsxSyntax(message));
    }

    let root_jsx = find_root_jsx(&ret.program.body).ok_or(TsxUiError::NoJsxRoot)?;
    let mut next_id = 0usize;
    let root = match root_jsx {
        RootJsx::Element(elem) => convert_element(elem, &sheet, &mut next_id)?,
        RootJsx::Fragment(frag) => {
            let id = take_auto_id(&mut next_id);
            let style =
                resolve_node_style(&sheet, "Container", Some(&id), &[], &UiStyle::default());
            let mut children = Vec::new();
            let mut pending_text = String::new();
            collect_children(
                &frag.children,
                &sheet,
                &mut next_id,
                &mut children,
                &mut pending_text,
            )?;
            flush_text_child(&mut pending_text, &sheet, &mut next_id, &mut children);
            UiNode {
                id,
                kind: UiNodeKind::Container,
                style,
                children,
                ..UiNode::default()
            }
        }
    };

    Ok(UiDocument {
        schema_version: 1,
        id: doc_id.to_string(),
        name: doc_name.to_string(),
        root,
    })
}

fn take_auto_id(next_id: &mut usize) -> String {
    let id = format!("node_{}", *next_id);
    *next_id += 1;
    id
}

fn unwrap_expr<'a>(mut expr: &'a Expression<'a>) -> &'a Expression<'a> {
    loop {
        match expr {
            Expression::ParenthesizedExpression(p) => expr = &p.expression,
            Expression::TSAsExpression(a) => expr = &a.expression,
            Expression::TSSatisfiesExpression(s) => expr = &s.expression,
            Expression::TSNonNullExpression(n) => expr = &n.expression,
            _ => return expr,
        }
    }
}

fn expr_to_root_jsx<'a>(expr: &'a Expression<'a>) -> Option<RootJsx<'a>> {
    match unwrap_expr(expr) {
        Expression::JSXElement(el) => Some(RootJsx::Element(el)),
        Expression::JSXFragment(fr) => Some(RootJsx::Fragment(fr)),
        _ => None,
    }
}

fn function_return_jsx<'a>(func: &'a Function<'a>) -> Option<RootJsx<'a>> {
    let body = func.body.as_ref()?;
    for stmt in &body.statements {
        if let Statement::ReturnStatement(ret) = stmt
            && let Some(ref arg) = ret.argument
            && let Some(jsx) = expr_to_root_jsx(arg)
        {
            return Some(jsx);
        }
    }
    None
}

fn callable_expr_jsx<'a>(expr: &'a Expression<'a>) -> Option<RootJsx<'a>> {
    match unwrap_expr(expr) {
        Expression::ArrowFunctionExpression(arrow) => {
            if let ArrowFunctionBody::FunctionBody(body) = &arrow.body {
                for stmt in &body.statements {
                    if let Statement::ReturnStatement(ret) = stmt
                        && let Some(ref arg) = ret.argument
                        && let Some(jsx) = expr_to_root_jsx(arg)
                    {
                        return Some(jsx);
                    }
                }
                None
            } else {
                arrow.body.as_expression().and_then(expr_to_root_jsx)
            }
        }
        Expression::FunctionExpression(func) => function_return_jsx(func),
        other => expr_to_root_jsx(other),
    }
}

fn find_root_jsx<'a>(stmts: &'a [Statement<'a>]) -> Option<RootJsx<'a>> {
    let mut named_funcs: Vec<(&'a str, RootJsx<'a>)> = Vec::new();
    let mut default_ident: Option<&'a str> = None;

    for stmt in stmts {
        match stmt {
            Statement::ExportDefaultDeclaration(exp) => match &exp.declaration {
                ExportDefaultDeclarationKind::FunctionDeclaration(func) => {
                    if let Some(jsx) = function_return_jsx(func) {
                        return Some(jsx);
                    }
                }
                ExportDefaultDeclarationKind::ClassDeclaration(_)
                | ExportDefaultDeclarationKind::TSInterfaceDeclaration(_) => {}
                other => {
                    if let Some(expr) = other.as_expression() {
                        if let Some(jsx) = callable_expr_jsx(expr) {
                            return Some(jsx);
                        }
                        if let Expression::Identifier(ident) = unwrap_expr(expr) {
                            default_ident = Some(ident.name.as_str());
                        }
                    }
                }
            },
            Statement::FunctionDeclaration(func) => {
                if let Some(jsx) = function_return_jsx(func) {
                    let name = func.id.as_ref().map(|i| i.name.as_str()).unwrap_or("");
                    named_funcs.push((name, jsx));
                }
            }
            Statement::ExportDeclaration(exp) => match &exp.declaration {
                Declaration::FunctionDeclaration(func) => {
                    if let Some(jsx) = function_return_jsx(func) {
                        let name = func.id.as_ref().map(|i| i.name.as_str()).unwrap_or("");
                        named_funcs.push((name, jsx));
                    }
                }
                Declaration::VariableDeclaration(var_decl) => {
                    for decl in &var_decl.declarations {
                        if let Some(ref init) = decl.init
                            && let Some(jsx) = callable_expr_jsx(init)
                        {
                            let name = match &decl.id {
                                BindingPattern::BindingIdentifier(id) => id.name.as_str(),
                                _ => "",
                            };
                            named_funcs.push((name, jsx));
                        }
                    }
                }
                _ => {}
            },
            Statement::VariableDeclaration(var_decl) => {
                for decl in &var_decl.declarations {
                    if let Some(ref init) = decl.init
                        && let Some(jsx) = callable_expr_jsx(init)
                    {
                        let name = match &decl.id {
                            BindingPattern::BindingIdentifier(id) => id.name.as_str(),
                            _ => "",
                        };
                        named_funcs.push((name, jsx));
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(target) = default_ident
        && let Some((_, jsx)) = named_funcs.into_iter().find(|(n, _)| *n == target)
    {
        return Some(jsx);
    }
    if let Some((_, jsx)) = find_first_named_jsx(stmts) {
        return Some(jsx);
    }
    for stmt in stmts {
        if let Statement::ExpressionStatement(es) = stmt
            && let Some(jsx) = expr_to_root_jsx(&es.expression)
        {
            return Some(jsx);
        }
    }
    None
}

fn find_first_named_jsx<'a>(stmts: &'a [Statement<'a>]) -> Option<(&'a str, RootJsx<'a>)> {
    for stmt in stmts {
        match stmt {
            Statement::FunctionDeclaration(func) => {
                if let Some(jsx) = function_return_jsx(func) {
                    let name = func.id.as_ref().map(|i| i.name.as_str()).unwrap_or("");
                    return Some((name, jsx));
                }
            }
            Statement::ExportDeclaration(exp) => match &exp.declaration {
                Declaration::FunctionDeclaration(func) => {
                    if let Some(jsx) = function_return_jsx(func) {
                        let name = func.id.as_ref().map(|i| i.name.as_str()).unwrap_or("");
                        return Some((name, jsx));
                    }
                }
                Declaration::VariableDeclaration(var_decl) => {
                    for decl in &var_decl.declarations {
                        if let Some(ref init) = decl.init
                            && let Some(jsx) = callable_expr_jsx(init)
                        {
                            let name = match &decl.id {
                                BindingPattern::BindingIdentifier(id) => id.name.as_str(),
                                _ => "",
                            };
                            return Some((name, jsx));
                        }
                    }
                }
                _ => {}
            },
            Statement::VariableDeclaration(var_decl) => {
                for decl in &var_decl.declarations {
                    if let Some(ref init) = decl.init
                        && let Some(jsx) = callable_expr_jsx(init)
                    {
                        let name = match &decl.id {
                            BindingPattern::BindingIdentifier(id) => id.name.as_str(),
                            _ => "",
                        };
                        return Some((name, jsx));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn jsx_tag_name(name: &JSXElementName<'_>) -> String {
    match name {
        JSXElementName::Identifier(id) => id.name.as_str().to_string(),
        JSXElementName::IdentifierReference(id) => id.name.as_str().to_string(),
        JSXElementName::NamespacedName(ns) => {
            format!("{}:{}", ns.namespace.name.as_str(), ns.name.name.as_str())
        }
        JSXElementName::MemberExpression(member) => format_jsx_member(member),
        JSXElementName::ThisExpression(_) => "this".to_string(),
    }
}

fn format_jsx_member(member: &oxc_ast::ast::JSXMemberExpression<'_>) -> String {
    use oxc_ast::ast::JSXMemberExpressionObject;
    let obj = match &member.object {
        JSXMemberExpressionObject::IdentifierReference(id) => id.name.as_str().to_string(),
        JSXMemberExpressionObject::MemberExpression(m) => format_jsx_member(m),
        JSXMemberExpressionObject::ThisExpression(_) => "this".to_string(),
    };
    format!("{obj}.{}", member.property.name.as_str())
}

fn map_tag_kind(tag: &str) -> Result<UiNodeKind, TsxUiError> {
    match tag {
        "Container" | "div" | "section" | "main" | "header" | "footer" => Ok(UiNodeKind::Container),
        "Panel" | "aside" | "article" => Ok(UiNodeKind::Panel),
        "Text" | "p" | "span" | "h1" | "h2" | "h3" | "label" => Ok(UiNodeKind::Text),
        "Button" | "button" => Ok(UiNodeKind::Button),
        "Badge" => Ok(UiNodeKind::Badge),
        "ProgressBar" | "progress" => Ok(UiNodeKind::ProgressBar),
        "Image" | "img" => Ok(UiNodeKind::Image),
        "Spacer" => Ok(UiNodeKind::Spacer),
        "Slider" => Ok(UiNodeKind::Slider),
        "Toggle" => Ok(UiNodeKind::Toggle),
        "ScrollView" => Ok(UiNodeKind::ScrollView),
        "Dropdown" => Ok(UiNodeKind::Dropdown),
        "TextInput" => Ok(UiNodeKind::TextInput),
        _ => Err(TsxUiError::UnknownTag {
            tag: tag.to_string(),
        }),
    }
}

fn extract_string_expr(expr: &Expression<'_>) -> Option<String> {
    match unwrap_expr(expr) {
        Expression::StringLiteral(s) => s.value.as_str().map(ToOwned::to_owned),
        Expression::TemplateLiteral(t) if t.expressions.is_empty() => {
            t.quasis.first().and_then(|q| {
                q.value
                    .cooked
                    .as_ref()
                    .and_then(|s| s.as_str())
                    .map(ToOwned::to_owned)
            })
        }
        _ => None,
    }
}

fn extract_number_expr(expr: &Expression<'_>) -> Option<f32> {
    match unwrap_expr(expr) {
        Expression::NumericLiteral(n) if n.value.is_finite() => Some(n.value as f32),
        Expression::UnaryExpression(u) => match u.operator {
            UnaryOperator::UnaryNegation => extract_number_expr(&u.argument).map(|v| -v),
            UnaryOperator::UnaryPlus => extract_number_expr(&u.argument),
            _ => None,
        },
        _ => None,
    }
}

fn extract_bool_expr(expr: &Expression<'_>) -> Option<bool> {
    match unwrap_expr(expr) {
        Expression::BooleanLiteral(b) => Some(b.value),
        _ => None,
    }
}

fn attr_string(
    tag: &str,
    name: &str,
    value: Option<&JSXAttributeValue<'_>>,
) -> Result<String, TsxUiError> {
    match value {
        Some(JSXAttributeValue::StringLiteral(s)) => s
            .value
            .as_str()
            .map(ToOwned::to_owned)
            .ok_or_else(|| TsxUiError::InvalidAttribute {
                tag: tag.to_string(),
                name: name.to_string(),
                reason: "string contains unpaired UTF-16 surrogate".to_string(),
            }),
        Some(JSXAttributeValue::ExpressionContainer(ec)) => ec
            .expression
            .as_expression()
            .and_then(extract_string_expr)
            .ok_or_else(|| TsxUiError::InvalidAttribute {
                tag: tag.to_string(),
                name: name.to_string(),
                reason: "expected string literal".to_string(),
            }),
        _ => Err(TsxUiError::InvalidAttribute {
            tag: tag.to_string(),
            name: name.to_string(),
            reason: "expected string value".to_string(),
        }),
    }
}

fn attr_number(
    tag: &str,
    name: &str,
    value: Option<&JSXAttributeValue<'_>>,
) -> Result<f32, TsxUiError> {
    match value {
        Some(JSXAttributeValue::ExpressionContainer(ec)) => ec
            .expression
            .as_expression()
            .and_then(extract_number_expr)
            .ok_or_else(|| TsxUiError::InvalidAttribute {
                tag: tag.to_string(),
                name: name.to_string(),
                reason: "expected numeric literal".to_string(),
            }),
        Some(JSXAttributeValue::StringLiteral(s)) => s
            .value
            .as_str()
            .and_then(|txt| txt.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(|| TsxUiError::InvalidAttribute {
                tag: tag.to_string(),
                name: name.to_string(),
                reason: "expected numeric value".to_string(),
            }),
        _ => Err(TsxUiError::InvalidAttribute {
            tag: tag.to_string(),
            name: name.to_string(),
            reason: "expected numeric value".to_string(),
        }),
    }
}

fn attr_bool(
    tag: &str,
    name: &str,
    value: Option<&JSXAttributeValue<'_>>,
) -> Result<bool, TsxUiError> {
    match value {
        None => Ok(true),
        Some(JSXAttributeValue::ExpressionContainer(ec)) => ec
            .expression
            .as_expression()
            .and_then(extract_bool_expr)
            .ok_or_else(|| TsxUiError::InvalidAttribute {
                tag: tag.to_string(),
                name: name.to_string(),
                reason: "expected boolean literal".to_string(),
            }),
        _ => Err(TsxUiError::InvalidAttribute {
            tag: tag.to_string(),
            name: name.to_string(),
            reason: "expected boolean attribute".to_string(),
        }),
    }
}

fn parse_inline_style_into(
    tag: &str,
    value: Option<&JSXAttributeValue<'_>>,
    vars: &BTreeMap<String, String>,
    style: &mut UiStyle,
) -> Result<(), TsxUiError> {
    let Some(JSXAttributeValue::ExpressionContainer(ec)) = value else {
        return Err(TsxUiError::InvalidAttribute {
            tag: tag.to_string(),
            name: "style".to_string(),
            reason: "expected style object expression `style={{ ... }}`".to_string(),
        });
    };
    let Some(Expression::ObjectExpression(obj)) = ec.expression.as_expression().map(unwrap_expr)
    else {
        return Err(TsxUiError::InvalidAttribute {
            tag: tag.to_string(),
            name: "style".to_string(),
            reason: "expected object literal inside `style={{ ... }}`".to_string(),
        });
    };

    for prop in &obj.properties {
        let ObjectPropertyKind::ObjectProperty(op) = prop else {
            continue;
        };
        let key = match &op.key {
            PropertyKey::StaticIdentifier(id) => id.name.as_str().to_string(),
            PropertyKey::StaticStringLiteral(s) => match s.value.as_str() {
                Some(k) => k.to_string(),
                None => continue,
            },
            _ => continue,
        };
        apply_inline_style_prop(style, &key, &op.value, vars);
    }
    Ok(())
}

fn extract_style_px(expr: &Expression<'_>, vars: &BTreeMap<String, String>) -> Option<f32> {
    if let Some(n) = extract_number_expr(expr) {
        return Some(n);
    }
    let s = extract_string_expr(expr)?;
    let resolved = resolve_vars(&s, vars);
    parse_px_value(&resolved)
}

fn extract_style_padding(
    expr: &Expression<'_>,
    vars: &BTreeMap<String, String>,
) -> Option<[f32; 4]> {
    if let Some(n) = extract_number_expr(expr) {
        return Some([n, n, n, n]);
    }
    if let Some(s) = extract_string_expr(expr) {
        let resolved = resolve_vars(&s, vars);
        return parse_padding_shorthand(&resolved);
    }
    if let Expression::ArrayExpression(arr) = unwrap_expr(expr) {
        let mut vals = Vec::with_capacity(arr.elements.len());
        for el in &arr.elements {
            let ArrayExpressionElement::SpreadElement(_) = el else {
                let expr = el.as_expression()?;
                vals.push(extract_number_expr(expr)?);
                continue;
            };
            return None;
        }
        return match vals.as_slice() {
            [a] => Some([*a, *a, *a, *a]),
            [v, h] => Some([*v, *h, *v, *h]),
            [t, h, b] => Some([*t, *h, *b, *h]),
            [t, r, b, l] => Some([*t, *r, *b, *l]),
            _ => None,
        };
    }
    None
}

fn apply_inline_style_prop(
    style: &mut UiStyle,
    key: &str,
    expr: &Expression<'_>,
    vars: &BTreeMap<String, String>,
) {
    let str_val = || extract_string_expr(expr).map(|s| resolve_vars(&s, vars));

    match key {
        "display" => {
            if let Some(s) = str_val() {
                style.display = Some(s.trim().to_ascii_lowercase());
            }
        }
        "direction" | "flexDirection" => {
            if let Some(s) = str_val() {
                style.direction = Some(s.trim().to_ascii_lowercase());
            }
        }
        "alignItems" => {
            if let Some(s) = str_val() {
                style.align_items = Some(s.trim().to_ascii_lowercase());
            }
        }
        "justifyContent" => {
            if let Some(s) = str_val() {
                style.justify_content = Some(s.trim().to_ascii_lowercase());
            }
        }
        "position" => {
            if let Some(s) = str_val() {
                style.position = Some(s.trim().to_ascii_lowercase());
            }
        }
        "top" => style.top = extract_style_px(expr, vars).or(style.top),
        "right" => style.right = extract_style_px(expr, vars).or(style.right),
        "bottom" => style.bottom = extract_style_px(expr, vars).or(style.bottom),
        "left" => style.left = extract_style_px(expr, vars).or(style.left),
        "width" => {
            if let Some(n) = extract_number_expr(expr) {
                style.width = Some(n);
                style.width_pct = None;
            } else if let Some(s) = str_val() {
                if let Some(p) = parse_pct_value(&s) {
                    style.width_pct = Some(p);
                    style.width = None;
                } else if let Some(px) = parse_px_value(&s) {
                    style.width = Some(px);
                    style.width_pct = None;
                }
            }
        }
        "height" => {
            if let Some(n) = extract_number_expr(expr) {
                style.height = Some(n);
                style.height_pct = None;
            } else if let Some(s) = str_val() {
                if let Some(p) = parse_pct_value(&s) {
                    style.height_pct = Some(p);
                    style.height = None;
                } else if let Some(px) = parse_px_value(&s) {
                    style.height = Some(px);
                    style.height_pct = None;
                }
            }
        }
        "widthPct" => {
            if let Some(n) = extract_number_expr(expr) {
                style.width_pct = Some(n);
                style.width = None;
            } else if let Some(s) = str_val()
                && let Some(p) = parse_pct_value(&s)
            {
                style.width_pct = Some(p);
                style.width = None;
            }
        }
        "heightPct" => {
            if let Some(n) = extract_number_expr(expr) {
                style.height_pct = Some(n);
                style.height = None;
            } else if let Some(s) = str_val()
                && let Some(p) = parse_pct_value(&s)
            {
                style.height_pct = Some(p);
                style.height = None;
            }
        }
        "minWidth" => style.min_width = extract_style_px(expr, vars).or(style.min_width),
        "minHeight" => style.min_height = extract_style_px(expr, vars).or(style.min_height),
        "flexGrow" => {
            if let Some(n) = extract_number_expr(expr) {
                style.flex_grow = Some(n);
            } else if let Some(s) = str_val()
                && let Ok(n) = s.trim().parse::<f32>()
                && n.is_finite()
            {
                style.flex_grow = Some(n);
            }
        }
        "padding" => {
            if let Some(pad) = extract_style_padding(expr, vars) {
                style.padding = Some(pad);
            }
        }
        "gap" => style.gap = extract_style_px(expr, vars).or(style.gap),
        "background" | "backgroundColor" => {
            if let Some(s) = str_val() {
                style.background = Some(normalize_color(&s));
            }
        }
        "border" => {
            if let Some(s) = str_val() {
                apply_border_shorthand(style, &s);
            }
        }
        "borderColor" => {
            if let Some(s) = str_val() {
                style.border_color = Some(normalize_color(&s));
            }
        }
        "borderWidth" => style.border_width = extract_style_px(expr, vars).or(style.border_width),
        "borderRadius" => {
            style.border_radius = extract_style_px(expr, vars).or(style.border_radius)
        }
        "color" => {
            if let Some(s) = str_val() {
                style.color = Some(normalize_color(&s));
            }
        }
        "fontSize" => style.font_size = extract_style_px(expr, vars).or(style.font_size),
        "opacity" => {
            if let Some(n) = extract_number_expr(expr) {
                style.opacity = Some(n);
            } else if let Some(s) = str_val()
                && let Ok(n) = s.trim().parse::<f32>()
                && n.is_finite()
            {
                style.opacity = Some(n);
            }
        }
        "overflowY" => {
            if let Some(s) = str_val() {
                style.overflow_y = Some(s.to_ascii_lowercase());
            }
        }
        "transition" => {
            if let Some(s) = str_val() {
                crate::css::parse_css_transitions(&s, &mut style.transitions);
            }
        }
        "transform" => {
            if let Some(s) = str_val()
                && let Some((ox, oy)) = crate::css::parse_css_translate(&s)
            {
                style.offset_x = Some(ox);
                style.offset_y = Some(oy);
            }
        }
        "offsetX" => style.offset_x = extract_style_px(expr, vars).or(style.offset_x),
        "offsetY" => style.offset_y = extract_style_px(expr, vars).or(style.offset_y),
        "slice" | "borderImageSlice" => {
            if let Some(sl) = extract_style_padding(expr, vars)
                && sl.iter().all(|v| v.is_finite() && *v >= 0.0)
            {
                style.slice = Some(sl);
            }
        }
        "fontAsset" | "font-asset" | "font_asset" => {
            if let Some(s) = str_val() {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    style.font_asset = Some(trimmed.to_string());
                }
            }
        }
        "fontAntiAlias" | "font-anti-alias" | "font_anti_alias" => {
            if let Some(b) = extract_bool_expr(expr) {
                style.font_anti_alias = Some(b);
            } else if let Some(s) = str_val()
                && let Some(b) = crate::css::parse_css_bool(&s)
            {
                style.font_anti_alias = Some(b);
            }
        }
        "imageRendering" | "image-rendering" | "image_rendering" => {
            if let Some(s) = str_val() {
                match s.trim().to_ascii_lowercase().as_str() {
                    "auto" => style.image_rendering = Some(UiImageRendering::Auto),
                    "pixelated" | "crisp-edges" => {
                        style.image_rendering = Some(UiImageRendering::Pixelated);
                    }
                    _ => {}
                }
            }
        }
        "sliceInsetsContent" | "slice-insets-content" | "slice_insets_content" => {
            if let Some(b) = extract_bool_expr(expr) {
                style.slice_insets_content = Some(b);
            } else if let Some(s) = str_val()
                && let Some(b) = crate::css::parse_css_bool(&s)
            {
                style.slice_insets_content = Some(b);
            }
        }
        _ => {}
    }
}

/// Collapses JSX multiline indentation whitespace while preserving single-line inline spaces.
fn collapse_jsx_text(raw: &str) -> String {
    if !raw.contains('\n') && !raw.contains('\r') {
        return raw.to_string();
    }
    let lines: Vec<&str> = raw.split('\n').collect();
    let last = lines.len().saturating_sub(1);
    let mut out = String::new();
    for (idx, line) in lines.iter().enumerate() {
        let mut s = line.trim_end_matches('\r');
        if idx > 0 {
            s = s.trim_start_matches([' ', '\t']);
        }
        if idx < last {
            s = s.trim_end_matches([' ', '\t']);
        }
        if s.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(s);
    }
    out
}

fn format_member_chain(expr: &Expression<'_>) -> Option<String> {
    match unwrap_expr(expr) {
        Expression::Identifier(id) => Some(id.name.as_str().to_string()),
        Expression::StaticMemberExpression(member) => {
            let base = format_member_chain(&member.object)?;
            Some(format!("{base}.{}", member.property.name.as_str()))
        }
        Expression::ChainExpression(chain) => match &chain.expression {
            oxc_ast::ast::ChainElement::StaticMemberExpression(member) => {
                let base = format_member_chain(&member.object)?;
                Some(format!("{base}.{}", member.property.name.as_str()))
            }
            _ => None,
        },
        _ => None,
    }
}

fn member_expr_as_placeholder(member: &MemberExpression<'_>) -> Option<String> {
    match member {
        MemberExpression::StaticMemberExpression(m) => {
            let base = format_member_chain(&m.object)?;
            Some(format!("{base}.{}", m.property.name.as_str()))
        }
        _ => None,
    }
}

fn flush_text_child(
    pending_text: &mut String,
    sheet: &Stylesheet,
    next_id: &mut usize,
    children: &mut Vec<UiNode>,
) {
    let trimmed = pending_text.trim();
    if !trimmed.is_empty() {
        let id = take_auto_id(next_id);
        let style = resolve_node_style(sheet, "Text", Some(&id), &[], &UiStyle::default());
        children.push(UiNode {
            id,
            kind: UiNodeKind::Text,
            text: Some(trimmed.to_string()),
            style,
            ..UiNode::default()
        });
    }
    pending_text.clear();
}

fn collect_children(
    jsx_children: &[JSXChild<'_>],
    sheet: &Stylesheet,
    next_id: &mut usize,
    children: &mut Vec<UiNode>,
    pending_text: &mut String,
) -> Result<(), TsxUiError> {
    for child in jsx_children {
        match child {
            JSXChild::Text(t) => {
                let collapsed = collapse_jsx_text(t.value.as_str());
                pending_text.push_str(&collapsed);
            }
            JSXChild::ExpressionContainer(ec) => match &ec.expression {
                JSXExpression::EmptyExpression(_) => {}
                JSXExpression::JSXElement(el) => {
                    flush_text_child(pending_text, sheet, next_id, children);
                    children.push(convert_element(el, sheet, next_id)?);
                }
                JSXExpression::JSXFragment(fr) => {
                    flush_text_child(pending_text, sheet, next_id, children);
                    collect_children(&fr.children, sheet, next_id, children, pending_text)?;
                }
                other => {
                    if let Some(expr) = other.as_expression() {
                        match unwrap_expr(expr) {
                            Expression::StringLiteral(s) => {
                                if let Some(val) = s.value.as_str() {
                                    pending_text.push_str(val);
                                }
                            }
                            Expression::TemplateLiteral(t) if t.expressions.is_empty() => {
                                if let Some(q) = t.quasis.first()
                                    && let Some(ref cooked) = q.value.cooked
                                    && let Some(val) = cooked.as_str()
                                {
                                    pending_text.push_str(val);
                                }
                            }
                            Expression::NumericLiteral(n) => {
                                pending_text.push_str(&format!("{}", n.value));
                            }
                            Expression::Identifier(id) => {
                                pending_text.push('{');
                                pending_text.push_str(id.name.as_str());
                                pending_text.push('}');
                            }
                            Expression::StaticMemberExpression(m) => {
                                if let Some(base) = format_member_chain(&m.object) {
                                    pending_text.push('{');
                                    pending_text.push_str(&base);
                                    pending_text.push('.');
                                    pending_text.push_str(m.property.name.as_str());
                                    pending_text.push('}');
                                }
                            }
                            Expression::ChainExpression(chain) => {
                                if let Some(member) = chain.expression.as_member_expression()
                                    && let Some(path) = member_expr_as_placeholder(member)
                                {
                                    pending_text.push('{');
                                    pending_text.push_str(&path);
                                    pending_text.push('}');
                                }
                            }
                            _ => {}
                        }
                    }
                }
            },
            JSXChild::Element(el) => {
                flush_text_child(pending_text, sheet, next_id, children);
                children.push(convert_element(el, sheet, next_id)?);
            }
            JSXChild::Fragment(fr) => {
                flush_text_child(pending_text, sheet, next_id, children);
                collect_children(&fr.children, sheet, next_id, children, pending_text)?;
            }
            JSXChild::Spread(_) => {}
        }
    }
    Ok(())
}

fn extract_binding_expr(expr: &Expression<'_>) -> Option<String> {
    if let Some(s) = extract_string_expr(expr) {
        return Some(s);
    }
    match unwrap_expr(expr) {
        Expression::Identifier(id) => Some(format!("{{{}}}", id.name.as_str())),
        Expression::StaticMemberExpression(_) | Expression::ChainExpression(_) => {
            format_member_chain(expr).map(|path| format!("{{{path}}}"))
        }
        _ => None,
    }
}

fn convert_element(
    elem: &JSXElement<'_>,
    sheet: &Stylesheet,
    next_id: &mut usize,
) -> Result<UiNode, TsxUiError> {
    let tag = jsx_tag_name(&elem.opening_element.name);
    let kind = map_tag_kind(&tag)?;

    let mut explicit_id: Option<String> = None;
    let mut class_name: Option<String> = None;
    let mut inline_style = UiStyle::default();
    let mut text_prop: Option<String> = None;
    let mut text_key: Option<String> = None;
    let mut action: Option<String> = None;
    let mut value: Option<f32> = None;
    let mut min: Option<f32> = None;
    let mut max: Option<f32> = None;
    let mut step: Option<f32> = None;
    let mut checked: Option<bool> = None;
    let mut options: Vec<String> = Vec::new();
    let mut selected_index: Option<usize> = None;
    let mut placeholder: Option<String> = None;
    let mut max_length: Option<usize> = None;
    let mut scroll_y: Option<f32> = None;
    let mut focusable: Option<bool> = None;
    let mut focus_neighbors = zulvox_contract::UiFocusNeighbors::default();
    let mut has_focus_neighbors = false;
    let mut image_asset: Option<String> = None;
    let mut segments: Option<u32> = None;
    let mut segment_gap_px: Option<f32> = None;
    let mut orientation: Option<UiProgressOrientation> = None;
    let mut segment_color: Option<String> = None;
    let mut node_bindings: BTreeMap<String, String> = BTreeMap::new();
    let mut visible = true;

    for attr_item in &elem.opening_element.attributes {
        let JSXAttributeItem::Attribute(attr) = attr_item else {
            continue;
        };
        let JSXAttributeName::Identifier(name_ident) = &attr.name else {
            continue;
        };
        let prop_name = name_ident.name.as_str();
        let prop_val = attr.value.as_ref();

        match prop_name {
            "id" => explicit_id = Some(attr_string(&tag, prop_name, prop_val)?),
            "className" => class_name = Some(attr_string(&tag, prop_name, prop_val)?),
            "style" => parse_inline_style_into(&tag, prop_val, &sheet.vars, &mut inline_style)?,
            "textKey" => text_key = Some(attr_string(&tag, prop_name, prop_val)?),
            "action" => action = Some(attr_string(&tag, prop_name, prop_val)?),
            "text" => text_prop = Some(attr_string(&tag, prop_name, prop_val)?),
            "value" | "min" | "max" => {
                let mut parsed_num = None;
                let mut parsed_bind = None;
                match prop_val {
                    Some(JSXAttributeValue::StringLiteral(s)) => {
                        let txt = s.value.as_str().unwrap_or("");
                        if let Ok(n) = txt.trim().parse::<f32>()
                            && n.is_finite()
                        {
                            parsed_num = Some(n);
                        } else if txt.contains('{') && txt.contains('}') {
                            parsed_bind = Some(txt.to_string());
                        } else {
                            return Err(TsxUiError::InvalidAttribute {
                                tag: tag.to_string(),
                                name: prop_name.to_string(),
                                reason: "expected numeric value or '{binding}' template"
                                    .to_string(),
                            });
                        }
                    }
                    Some(JSXAttributeValue::ExpressionContainer(ec)) => {
                        if let Some(ex) = ec.expression.as_expression() {
                            if let Some(n) = extract_number_expr(ex) {
                                parsed_num = Some(n);
                            } else if let Some(b) = extract_binding_expr(ex) {
                                if let Ok(n) = b.trim().parse::<f32>()
                                    && n.is_finite()
                                {
                                    parsed_num = Some(n);
                                } else if b.contains('{') && b.contains('}') {
                                    parsed_bind = Some(b);
                                } else {
                                    return Err(TsxUiError::InvalidAttribute {
                                        tag: tag.to_string(),
                                        name: prop_name.to_string(),
                                        reason: "expected numeric value or '{binding}' template"
                                            .to_string(),
                                    });
                                }
                            } else {
                                return Err(TsxUiError::InvalidAttribute {
                                    tag: tag.to_string(),
                                    name: prop_name.to_string(),
                                    reason: "expected numeric literal or binding expression"
                                        .to_string(),
                                });
                            }
                        }
                    }
                    _ => {
                        return Err(TsxUiError::InvalidAttribute {
                            tag: tag.to_string(),
                            name: prop_name.to_string(),
                            reason: "expected numeric value".to_string(),
                        });
                    }
                }
                if let Some(n) = parsed_num {
                    match prop_name {
                        "value" => value = Some(n),
                        "min" => min = Some(n),
                        "max" => max = Some(n),
                        _ => {}
                    }
                }
                if let Some(b) = parsed_bind {
                    node_bindings.insert(prop_name.to_string(), b);
                }
            }
            "step" => step = Some(attr_number(&tag, prop_name, prop_val)?),
            "checked" => checked = Some(attr_bool(&tag, prop_name, prop_val)?),
            "options" => {
                if let Some(JSXAttributeValue::ExpressionContainer(ec)) = prop_val
                    && let Some(Expression::ArrayExpression(arr)) =
                        ec.expression.as_expression().map(unwrap_expr)
                {
                    options.clear();
                    for el in &arr.elements {
                        if let Some(ex) = el.as_expression()
                            && let Some(s) = extract_string_expr(ex)
                        {
                            options.push(s);
                        }
                    }
                }
            }
            "selectedIndex" => {
                let n = attr_number(&tag, prop_name, prop_val)?;
                if n >= 0.0 {
                    selected_index = Some(n.round() as usize);
                }
            }
            "placeholder" => placeholder = Some(attr_string(&tag, prop_name, prop_val)?),
            "maxLength" => {
                let n = attr_number(&tag, prop_name, prop_val)?;
                if n >= 0.0 {
                    max_length = Some(n.round() as usize);
                }
            }
            "scrollY" => scroll_y = Some(attr_number(&tag, prop_name, prop_val)?),
            "focusable" => focusable = Some(attr_bool(&tag, prop_name, prop_val)?),
            "focusUp" => {
                focus_neighbors.up = Some(attr_string(&tag, prop_name, prop_val)?);
                has_focus_neighbors = true;
            }
            "focusDown" => {
                focus_neighbors.down = Some(attr_string(&tag, prop_name, prop_val)?);
                has_focus_neighbors = true;
            }
            "focusLeft" => {
                focus_neighbors.left = Some(attr_string(&tag, prop_name, prop_val)?);
                has_focus_neighbors = true;
            }
            "focusRight" => {
                focus_neighbors.right = Some(attr_string(&tag, prop_name, prop_val)?);
                has_focus_neighbors = true;
            }
            "focusNext" => {
                focus_neighbors.next = Some(attr_string(&tag, prop_name, prop_val)?);
                has_focus_neighbors = true;
            }
            "focusPrev" => {
                focus_neighbors.prev = Some(attr_string(&tag, prop_name, prop_val)?);
                has_focus_neighbors = true;
            }
            "imageAsset" | "src" => {
                if let Some(JSXAttributeValue::ExpressionContainer(ec)) = prop_val
                    && let Some(ex) = ec.expression.as_expression()
                    && let Some(b) = extract_binding_expr(ex)
                {
                    image_asset = Some(b);
                } else {
                    image_asset = Some(attr_string(&tag, prop_name, prop_val)?);
                }
            }
            "slice" => {
                if let Some(JSXAttributeValue::ExpressionContainer(ec)) = prop_val
                    && let Some(expr) = ec.expression.as_expression()
                    && let Some(sl) = extract_style_padding(expr, &sheet.vars)
                    && sl.iter().all(|v| v.is_finite() && *v >= 0.0)
                {
                    inline_style.slice = Some(sl);
                } else if let Some(JSXAttributeValue::StringLiteral(s)) = prop_val
                    && let Some(txt) = s.value.as_str()
                    && let Some(sl) = parse_padding_shorthand(txt)
                    && sl.iter().all(|v| v.is_finite() && *v >= 0.0)
                {
                    inline_style.slice = Some(sl);
                }
            }
            "segments" => {
                let n = attr_number(&tag, prop_name, prop_val)?;
                if n.is_finite() && n >= 0.0 {
                    segments = Some(n.round() as u32);
                }
            }
            "segmentGapPx" => {
                let n = attr_number(&tag, prop_name, prop_val)?;
                if n.is_finite() && n >= 0.0 {
                    segment_gap_px = Some(n);
                }
            }
            "orientation" => {
                let s = attr_string(&tag, prop_name, prop_val)?;
                orientation = match s.trim().to_ascii_lowercase().as_str() {
                    "horizontal" => Some(UiProgressOrientation::Horizontal),
                    "vertical" => Some(UiProgressOrientation::Vertical),
                    _ => {
                        return Err(TsxUiError::InvalidAttribute {
                            tag: tag.to_string(),
                            name: prop_name.to_string(),
                            reason: format!("expected \"horizontal\" or \"vertical\", got '{s}'"),
                        });
                    }
                };
            }
            "segmentColor" => {
                let s = attr_string(&tag, prop_name, prop_val)?;
                segment_color = Some(normalize_color(&s));
            }
            "bindings" => {
                let Some(JSXAttributeValue::ExpressionContainer(ec)) = prop_val else {
                    return Err(TsxUiError::InvalidAttribute {
                        tag: tag.to_string(),
                        name: prop_name.to_string(),
                        reason: "expected object expression `bindings={{ ... }}`".to_string(),
                    });
                };
                let Some(Expression::ObjectExpression(obj)) =
                    ec.expression.as_expression().map(unwrap_expr)
                else {
                    return Err(TsxUiError::InvalidAttribute {
                        tag: tag.to_string(),
                        name: prop_name.to_string(),
                        reason: "expected object literal inside `bindings={{ ... }}`".to_string(),
                    });
                };
                for prop in &obj.properties {
                    let ObjectPropertyKind::ObjectProperty(op) = prop else {
                        continue;
                    };
                    let key = match &op.key {
                        PropertyKey::StaticIdentifier(id) => id.name.as_str().to_string(),
                        PropertyKey::StaticStringLiteral(s) => match s.value.as_str() {
                            Some(k) => k.to_string(),
                            None => continue,
                        },
                        _ => continue,
                    };
                    if let Some(val) = extract_binding_expr(&op.value) {
                        node_bindings.insert(key, val);
                    }
                }
            }
            "visible" => match prop_val {
                None => visible = true,
                Some(JSXAttributeValue::StringLiteral(s)) => {
                    let txt = s.value.as_str().unwrap_or("");
                    if txt.contains('{') && txt.contains('}') {
                        node_bindings.insert("visible".to_string(), txt.to_string());
                    } else if let Some(b) = crate::css::parse_css_bool(txt) {
                        visible = b;
                    } else {
                        return Err(TsxUiError::InvalidAttribute {
                            tag: tag.to_string(),
                            name: prop_name.to_string(),
                            reason: "expected boolean or '{binding}' string".to_string(),
                        });
                    }
                }
                Some(JSXAttributeValue::ExpressionContainer(ec)) => {
                    if let Some(ex) = ec.expression.as_expression() {
                        if let Some(b) = extract_bool_expr(ex) {
                            visible = b;
                        } else if let Some(b) = extract_binding_expr(ex) {
                            if b.contains('{') && b.contains('}') {
                                node_bindings.insert("visible".to_string(), b);
                            } else if let Some(bool_val) = crate::css::parse_css_bool(&b) {
                                visible = bool_val;
                            } else {
                                return Err(TsxUiError::InvalidAttribute {
                                    tag: tag.to_string(),
                                    name: prop_name.to_string(),
                                    reason: "expected boolean literal or '{binding}' expression"
                                        .to_string(),
                                });
                            }
                        } else {
                            return Err(TsxUiError::InvalidAttribute {
                                tag: tag.to_string(),
                                name: prop_name.to_string(),
                                reason: "expected boolean literal or binding expression"
                                    .to_string(),
                            });
                        }
                    }
                }
                _ => {
                    return Err(TsxUiError::InvalidAttribute {
                        tag: tag.to_string(),
                        name: prop_name.to_string(),
                        reason: "expected boolean attribute".to_string(),
                    });
                }
            },
            _ => {}
        }
    }

    let classes: Vec<&str> = class_name
        .as_deref()
        .map(|s| s.split_ascii_whitespace().collect())
        .unwrap_or_default();
    let style = resolve_node_style(sheet, &tag, explicit_id.as_deref(), &classes, &inline_style);
    let id = explicit_id.unwrap_or_else(|| take_auto_id(next_id));

    let mut children = Vec::new();
    let mut pending_text = String::new();
    collect_children(
        &elem.children,
        sheet,
        next_id,
        &mut children,
        &mut pending_text,
    )?;

    let text = if children.is_empty() {
        let child_text = pending_text.trim();
        if let Some(prop) = text_prop {
            Some(prop)
        } else if !child_text.is_empty() {
            Some(child_text.to_string())
        } else {
            None
        }
    } else {
        flush_text_child(&mut pending_text, sheet, next_id, &mut children);
        text_prop
    };

    Ok(UiNode {
        id,
        kind,
        visible,
        text,
        text_key,
        action,
        value,
        max,
        min,
        step,
        checked,
        options,
        selected_index,
        placeholder,
        max_length,
        scroll_y,
        focusable,
        focus_neighbors: has_focus_neighbors.then_some(focus_neighbors),
        image_asset,
        segments,
        segment_gap_px,
        orientation,
        segment_color,
        bindings: node_bindings,
        style,
        children,
    })
}
