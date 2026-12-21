use std::collections::BTreeSet;
use std::path::Path;

use oxc_allocator::Allocator;
use oxc_ast::ast::{Declaration, Statement};
use oxc_codegen::Codegen;
use oxc_parser::Source;
use oxc_semantic::SemanticBuilder;
use oxc_span::SourceType;
use oxc_transformer::{TransformOptions, Transformer};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptDiagnostic {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub code: String,
    pub severity: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranspileOutput {
    pub js_code: String,
    pub exports: Vec<String>,
    pub imports: Vec<String>,
    pub diagnostics: Vec<ScriptDiagnostic>,
}

const FORBIDDEN_GLOBALS: &[&str] = &[
    "window",
    "document",
    "self",
    "global",
    "process",
    "require",
    "module",
    "exports",
    "Buffer",
    "fetch",
    "XMLHttpRequest",
    "WebSocket",
    "setTimeout",
    "setInterval",
    "setImmediate",
    "clearTimeout",
    "clearInterval",
    "queueMicrotask",
    "eval",
    "Function",
    "Deno",
    "Bun",
    "fs",
    "localStorage",
    "sessionStorage",
    "navigator",
    "location",
    "alert",
    "confirm",
    "prompt",
];

const ALLOWED_GLOBALS: &[&str] = &[
    "Math",
    "Date",
    "performance",
    "Number",
    "String",
    "Boolean",
    "Object",
    "Array",
    "Map",
    "Set",
    "WeakMap",
    "WeakSet",
    "JSON",
    "Symbol",
    "BigInt",
    "RegExp",
    "Error",
    "TypeError",
    "RangeError",
    "SyntaxError",
    "ReferenceError",
    "URIError",
    "EvalError",
    "Float32Array",
    "Float64Array",
    "Int8Array",
    "Uint8Array",
    "Int16Array",
    "Uint16Array",
    "Int32Array",
    "Uint32Array",
    "Uint8ClampedArray",
    "BigInt64Array",
    "BigUint64Array",
    "ArrayBuffer",
    "DataView",
    "Promise",
    "Reflect",
    "Proxy",
    "Intl",
    "Infinity",
    "NaN",
    "undefined",
    "isNaN",
    "isFinite",
    "parseInt",
    "parseFloat",
    "encodeURI",
    "decodeURI",
    "encodeURIComponent",
    "decodeURIComponent",
    "console",
    "globalThis",
];

fn offset_to_line_col(src: &str, byte_offset: usize) -> (usize, usize) {
    let clamped = byte_offset.min(src.len());
    let mut line = 1usize;
    let mut col = 1usize;
    for b in src.as_bytes()[..clamped].iter().copied() {
        if b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

fn is_allowed_import(specifier: &str) -> bool {
    specifier == "@zulvox/api" || specifier.starts_with("./") || specifier.starts_with("../")
}

/// Parses, sandbox-validates, strips TypeScript types, and emits ES2020 ESM JS using Oxc.
pub fn transpile_ts(
    filename: &str,
    source_text: &str,
) -> Result<TranspileOutput, Vec<ScriptDiagnostic>> {
    let allocator = Allocator::default();
    let source_type = SourceType::from_path(filename).unwrap_or_else(|_| SourceType::ts());
    let parsed = Source::from_str(source_text, source_type, &allocator).parse();

    let mut errors = Vec::new();
    if !parsed.diagnostics.is_empty() {
        for diag in &parsed.diagnostics {
            let rendered = diag.clone().render_with_source_code(source_text);
            errors.push(ScriptDiagnostic {
                file: filename.to_string(),
                line: 1,
                col: 1,
                code: "ZSC_SYNTAX".to_string(),
                severity: "error".to_string(),
                message: rendered
                    .lines()
                    .next()
                    .unwrap_or("syntax error")
                    .to_string(),
            });
        }
        return Err(errors);
    }

    let mut program = parsed.program;
    let mut exports = BTreeSet::new();
    let mut imports = BTreeSet::new();

    for stmt in &program.body {
        match stmt {
            Statement::ImportDeclaration(imp) => {
                let spec = imp.source.value.as_str().unwrap_or("");
                imports.insert(spec.to_string());
                if !is_allowed_import(spec) {
                    let (line, col) = offset_to_line_col(source_text, imp.span.start as usize);
                    errors.push(ScriptDiagnostic {
                        file: filename.to_string(),
                        line,
                        col,
                        code: "ZSC_FORBIDDEN_IMPORT".to_string(),
                        severity: "error".to_string(),
                        message: format!(
                            "import '{spec}' is not allowed in Zulvox sandbox; only '@zulvox/api' and relative './' or '../' imports are permitted"
                        ),
                    });
                }
            }
            Statement::ExportDeclaration(exp) => match &exp.declaration {
                Declaration::FunctionDeclaration(f) => {
                    if let Some(ref id) = f.id {
                        exports.insert(id.name.to_string());
                    }
                }
                Declaration::ClassDeclaration(c) => {
                    if let Some(ref id) = c.id {
                        exports.insert(id.name.to_string());
                    }
                }
                Declaration::VariableDeclaration(v) => {
                    for d in &v.declarations {
                        if let Some(ident) = d.id.get_binding_identifier() {
                            exports.insert(ident.name.to_string());
                        }
                    }
                }
                Declaration::TSEnumDeclaration(e) => {
                    exports.insert(e.id.name.to_string());
                }
                _ => {}
            },
            Statement::ExportNamedDeclaration(exp) => {
                for sp in &exp.specifiers {
                    exports.insert(sp.exported.name().to_string());
                }
            }
            Statement::ExportFromDeclaration(exp) => {
                let spec = exp.source.value.as_str().unwrap_or("");
                imports.insert(spec.to_string());
                if !is_allowed_import(spec) {
                    let (line, col) = offset_to_line_col(source_text, exp.span.start as usize);
                    errors.push(ScriptDiagnostic {
                        file: filename.to_string(),
                        line,
                        col,
                        code: "ZSC_FORBIDDEN_IMPORT".to_string(),
                        severity: "error".to_string(),
                        message: format!(
                            "re-export from '{spec}' is not allowed in Zulvox sandbox"
                        ),
                    });
                }
                for sp in &exp.specifiers {
                    exports.insert(sp.exported.name().to_string());
                }
            }
            Statement::ExportDefaultDeclaration(_) => {
                exports.insert("default".to_string());
            }
            Statement::ExportAllDeclaration(exp) => {
                let spec = exp.source.value.as_str().unwrap_or("");
                imports.insert(spec.to_string());
                if !is_allowed_import(spec) {
                    let (line, col) = offset_to_line_col(source_text, exp.span.start as usize);
                    errors.push(ScriptDiagnostic {
                        file: filename.to_string(),
                        line,
                        col,
                        code: "ZSC_FORBIDDEN_IMPORT".to_string(),
                        severity: "error".to_string(),
                        message: format!("export * from '{spec}' is not allowed in Zulvox sandbox"),
                    });
                }
            }
            _ => {}
        }
    }

    let sem = SemanticBuilder::new()
        .with_excess_capacity(2.0)
        .with_enum_eval(true)
        .build(&program);
    let scoping = sem.semantic.into_scoping();

    let transform_opts = TransformOptions::default();
    let tr_ret = Transformer::new(&allocator, Path::new(filename), &transform_opts)
        .build_with_scoping(scoping, &mut program);
    if !tr_ret.diagnostics.is_empty() {
        for diag in &tr_ret.diagnostics {
            let rendered = diag.clone().render_with_source_code(source_text);
            errors.push(ScriptDiagnostic {
                file: filename.to_string(),
                line: 1,
                col: 1,
                code: "ZSC_TRANSFORM".to_string(),
                severity: "error".to_string(),
                message: rendered
                    .lines()
                    .next()
                    .unwrap_or("transform error")
                    .to_string(),
            });
        }
        return Err(errors);
    }

    // Run static sandbox global checks AFTER TypeScript stripping so type-only globals
    // (such as `Record<K, V>`, `Partial<T>`, `Readonly<T>`) never trigger false positives.
    let js_sem = SemanticBuilder::new().build(&program);
    let js_scoping = js_sem.semantic.into_scoping();
    for (ident_name, ref_ids) in js_scoping.root_unresolved_references() {
        let name = ident_name.as_str();
        if FORBIDDEN_GLOBALS.contains(&name) {
            let (line, col) = ref_ids
                .first()
                .map(|_| (1usize, 1usize))
                .unwrap_or((1usize, 1usize));
            errors.push(ScriptDiagnostic {
                file: filename.to_string(),
                line,
                col,
                code: "ZSC_FORBIDDEN_GLOBAL".to_string(),
                severity: "error".to_string(),
                message: format!("global '{name}' is forbidden in Zulvox deterministic sandbox"),
            });
        } else if !ALLOWED_GLOBALS.contains(&name) {
            errors.push(ScriptDiagnostic {
                file: filename.to_string(),
                line: 1,
                col: 1,
                code: "ZSC_UNKNOWN_GLOBAL".to_string(),
                severity: "error".to_string(),
                message: format!(
                    "unresolved global '{name}' is not in the ES2020 Zulvox sandbox allowlist"
                ),
            });
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let js_code = Codegen::new().build(&program).code;
    Ok(TranspileOutput {
        js_code,
        exports: exports.into_iter().collect(),
        imports: imports.into_iter().collect(),
        diagnostics: Vec::new(),
    })
}
