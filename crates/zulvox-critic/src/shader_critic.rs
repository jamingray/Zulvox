//! Sandboxed offline WGSL surface shader validation backed by `naga` (`wgsl-in`).

use std::collections::{BTreeMap, BTreeSet};

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, Expression, Function, Handle, ImageClass, Scalar, ShaderStage, Statement,
    TypeInner, VectorSize,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use zulvox_contract::{RuleSeverity, compose_custom_pbr_wgsl, find_rule};

use crate::Finding;

/// Maximum permitted raw WGSL user snippet size (32 KiB).
pub const MAX_SHADER_BYTES: usize = 32 * 1024;

/// Maximum permitted expression count across all user-defined functions.
pub const MAX_USER_EXPRESSIONS: usize = 2048;

const WRAPPER_FUNCTIONS: &[&str] = &[
    "vs_main",
    "fs_main",
    "fs_main_hdr",
    "aces_tonemap",
    "oct_encode",
    "perturb_normal",
    "sample_shadow_layer_pcf",
    "sample_csm_shadow",
    "rotate_ibl_dir",
    "fresnel_schlick_roughness",
    "shade_custom_internal",
];

const FORBIDDEN_SUBSTRINGS: &[&str] = &[
    "@compute",
    "@vertex",
    "@fragment",
    "@group",
    "@binding",
    "var<storage",
    "var<uniform",
    "var<workgroup",
    "texture_storage_",
    "atomic<",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ShaderCheckReport {
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub errors: usize,
    pub warnings: usize,
    pub findings: Vec<Finding>,
    pub expression_count: usize,
    pub has_shade_surface: bool,
}

impl ShaderCheckReport {
    fn from_findings(
        path: Option<String>,
        findings: Vec<Finding>,
        expression_count: usize,
        has_shade_surface: bool,
    ) -> Self {
        let mut errors = 0usize;
        let mut warnings = 0usize;
        for f in &findings {
            match f.severity {
                RuleSeverity::Error => errors += 1,
                RuleSeverity::Warning => warnings += 1,
                RuleSeverity::Info => {}
            }
        }
        Self {
            ok: errors == 0,
            path,
            errors,
            warnings,
            findings,
            expression_count,
            has_shade_surface,
        }
    }

    pub fn has_code(&self, code: &str) -> bool {
        self.findings.iter().any(|f| f.code == code)
    }
}

fn push_shader_finding(
    out: &mut Vec<Finding>,
    code: &str,
    message: impl Into<String>,
    path_hint: Option<&str>,
) {
    let meta = find_rule(code);
    let severity = meta.map(|m| m.severity).unwrap_or(RuleSeverity::Error);
    let remediation = meta.map(|m| m.remediation).unwrap_or("").to_string();
    let msg = message.into();
    out.push(Finding {
        code: code.to_string(),
        severity,
        message: format!("{code}: {msg}"),
        entity_id: None,
        path: path_hint.map(ToOwned::to_owned),
        remediation,
    });
}

/// Strips `// ...` line comments and nested `/* ... */` WGSL block comments,
/// replacing comment spans with spaces so adjacent tokens never merge.
fn strip_wgsl_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    let mut in_line_comment = false;

    while i < bytes.len() {
        if in_line_comment {
            if bytes[i] == b'\n' {
                in_line_comment = false;
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                if block_depth == 0 {
                    out.push(' ');
                }
                i += 2;
                continue;
            }
            if bytes[i] == b'\n' {
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            in_line_comment = true;
            out.push(' ');
            i += 2;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        let ch = source[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_raw_loop(stripped: &str) -> bool {
    let bytes = stripped.as_bytes();
    let needle = b"loop";
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let left_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let after = i + needle.len();
            let right_boundary = after < bytes.len() && !is_ident_char(bytes[after]);
            if left_ok && right_boundary {
                let mut j = after;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'{' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn has_spaced_forbidden_attr(stripped: &str, kw: &str) -> bool {
    let bytes = stripped.as_bytes();
    let kw_bytes = kw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j + kw_bytes.len() <= bytes.len() && &bytes[j..j + kw_bytes.len()] == kw_bytes {
                let end = j + kw_bytes.len();
                if end == bytes.len() || !is_ident_char(bytes[end]) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn has_spaced_var_addr_space(stripped: &str, space: &str) -> bool {
    let bytes = stripped.as_bytes();
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        if &bytes[i..i + 3] == b"var" {
            let left_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let after = i + 3;
            let right_ok = after < bytes.len() && !is_ident_char(bytes[after]);
            if left_ok && right_ok {
                let mut j = after;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'<' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    let sb = space.as_bytes();
                    if j + sb.len() <= bytes.len() && &bytes[j..j + sb.len()] == sb {
                        let end = j + sb.len();
                        if end == bytes.len() || !is_ident_char(bytes[end]) {
                            return true;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    false
}

fn has_spaced_atomic(stripped: &str) -> bool {
    let bytes = stripped.as_bytes();
    let kw = b"atomic";
    let mut i = 0usize;
    while i + kw.len() <= bytes.len() {
        if &bytes[i..i + kw.len()] == kw {
            let left_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let after = i + kw.len();
            let right_ok = after < bytes.len() && !is_ident_char(bytes[after]);
            if left_ok && right_ok {
                let mut j = after;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'<' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn collect_callees_in_block(block: &naga::Block, out: &mut BTreeSet<Handle<Function>>) {
    for stmt in block.iter() {
        match stmt {
            Statement::Call { function, .. } => {
                out.insert(*function);
            }
            Statement::Block(inner) => collect_callees_in_block(inner, out),
            Statement::If { accept, reject, .. } => {
                collect_callees_in_block(accept, out);
                collect_callees_in_block(reject, out);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_callees_in_block(&case.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_callees_in_block(body, out);
                collect_callees_in_block(continuing, out);
            }
            _ => {}
        }
    }
}

fn has_call_cycle(module: &naga::Module) -> Option<String> {
    let mut edges: BTreeMap<Handle<Function>, BTreeSet<Handle<Function>>> = BTreeMap::new();
    for (fh, func) in module.functions.iter() {
        let mut callees = BTreeSet::new();
        collect_callees_in_block(&func.body, &mut callees);
        for (_, expr) in func.expressions.iter() {
            if let Expression::CallResult(callee) = expr {
                callees.insert(*callee);
            }
        }
        edges.insert(fh, callees);
    }

    fn dfs(
        node: Handle<Function>,
        edges: &BTreeMap<Handle<Function>, BTreeSet<Handle<Function>>>,
        state: &mut BTreeMap<Handle<Function>, u8>,
        module: &naga::Module,
    ) -> Option<String> {
        state.insert(node, 1);
        if let Some(callees) = edges.get(&node) {
            for &callee in callees {
                match state.get(&callee).copied().unwrap_or(0) {
                    1 => {
                        let name = module.functions[callee]
                            .name
                            .clone()
                            .unwrap_or_else(|| "<unnamed>".to_string());
                        return Some(name);
                    }
                    0 => {
                        if let Some(cyc) = dfs(callee, edges, state, module) {
                            return Some(cyc);
                        }
                    }
                    _ => {}
                }
            }
        }
        state.insert(node, 2);
        None
    }

    let mut state: BTreeMap<Handle<Function>, u8> = BTreeMap::new();
    let handles: Vec<Handle<Function>> = edges.keys().copied().collect();
    for h in handles {
        if state.get(&h).copied().unwrap_or(0) == 0
            && let Some(cyc) = dfs(h, &edges, &mut state, module)
        {
            return Some(cyc);
        }
    }
    None
}

/// Validates a user custom WGSL surface shader snippet offline using `naga` (`wgsl-in`)
/// and Zulvox's deterministic sandbox rules.
pub fn validate_wgsl_source(source: &str, path_hint: Option<&str>) -> ShaderCheckReport {
    let mut findings = Vec::new();
    let path_owned = path_hint.map(ToOwned::to_owned);

    // 1. Byte-size cap (32 KiB).
    if source.len() > MAX_SHADER_BYTES {
        push_shader_finding(
            &mut findings,
            "shader-sandbox-violation",
            format!(
                "shader source is {} bytes (exceeds {MAX_SHADER_BYTES} byte limit)",
                source.len()
            ),
            path_hint,
        );
        return ShaderCheckReport::from_findings(path_owned, findings, 0, false);
    }

    // 2. Comment-stripped forbidden token scan.
    let stripped = strip_wgsl_comments(source);
    let mut flagged = BTreeSet::new();
    for token in FORBIDDEN_SUBSTRINGS {
        if stripped.contains(token) {
            flagged.insert((*token).to_string());
        }
    }
    for kw in ["compute", "vertex", "fragment", "group", "binding"] {
        let label = format!("@{kw}");
        if !flagged.contains(&label) && has_spaced_forbidden_attr(&stripped, kw) {
            flagged.insert(label);
        }
    }
    for space in ["storage", "uniform", "workgroup"] {
        let label = format!("var<{space}");
        if !flagged.contains(&label) && has_spaced_var_addr_space(&stripped, space) {
            flagged.insert(label);
        }
    }
    if !flagged.contains("atomic<") && has_spaced_atomic(&stripped) {
        flagged.insert("atomic<".to_string());
    }
    if has_raw_loop(&stripped) {
        flagged.insert("loop {".to_string());
    }
    if !flagged.is_empty() {
        for tok in flagged {
            push_shader_finding(
                &mut findings,
                "shader-sandbox-violation",
                format!("forbidden WGSL construct '{tok}'"),
                path_hint,
            );
        }
        return ShaderCheckReport::from_findings(path_owned, findings, 0, false);
    }

    // 3. Compose with canonical wrapper and parse via Naga.
    let composed = compose_custom_pbr_wgsl(source);
    let module = match naga::front::wgsl::parse_str(&composed) {
        Ok(m) => m,
        Err(err) => {
            let rendered = err.emit_to_string(&composed);
            let msg = rendered.trim();
            // Naga's WGSL frontend rejects direct/mutual recursion during parsing.
            let is_recursive = err.message().contains("is recursive")
                || err.message().contains("is cyclic")
                || err.message().contains("cyclically")
                || rendered.contains("uses itself here")
                || rendered.contains("ending the cycle");
            let code = if is_recursive {
                "shader-sandbox-violation"
            } else {
                "shader-invalid"
            };
            let label = if is_recursive {
                "recursive function call cycle detected"
            } else {
                "WGSL parse error"
            };
            push_shader_finding(&mut findings, code, format!("{label}: {msg}"), path_hint);
            return ShaderCheckReport::from_findings(path_owned, findings, 0, false);
        }
    };

    // 4. Inspect Naga module AST for sandbox violations before Validator so
    // recursion, atomics, workgroup memory, storage images, and compute stages
    // always classify as `shader-sandbox-violation`.
    for ep in &module.entry_points {
        if ep.stage == ShaderStage::Compute {
            push_shader_finding(
                &mut findings,
                "shader-sandbox-violation",
                format!("compute entry point '{}' is forbidden", ep.name),
                path_hint,
            );
        }
    }
    for (_, gv) in module.global_variables.iter() {
        if gv.space == AddressSpace::WorkGroup {
            let name = gv.name.as_deref().unwrap_or("<unnamed>");
            push_shader_finding(
                &mut findings,
                "shader-sandbox-violation",
                format!("workgroup global '{name}' is forbidden"),
                path_hint,
            );
        }
    }
    for (_, ty) in module.types.iter() {
        match &ty.inner {
            TypeInner::Atomic { .. } => {
                push_shader_finding(
                    &mut findings,
                    "shader-sandbox-violation",
                    "atomic types are forbidden in custom surface shaders",
                    path_hint,
                );
            }
            TypeInner::Image {
                class: ImageClass::Storage { .. },
                ..
            } => {
                push_shader_finding(
                    &mut findings,
                    "shader-sandbox-violation",
                    "storage image types are forbidden in custom surface shaders",
                    path_hint,
                );
            }
            _ => {}
        }
    }
    if let Some(cyc_fn) = has_call_cycle(&module) {
        push_shader_finding(
            &mut findings,
            "shader-sandbox-violation",
            format!("recursive function call cycle involving '{cyc_fn}' is forbidden"),
            path_hint,
        );
    }
    if !findings.is_empty() {
        return ShaderCheckReport::from_findings(path_owned, findings, 0, false);
    }

    // 5. Naga validation with default (empty) capabilities.
    if let Err(err) =
        Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&module)
    {
        push_shader_finding(
            &mut findings,
            "shader-invalid",
            format!(
                "WGSL validation error: {}",
                err.emit_to_string(&composed).trim()
            ),
            path_hint,
        );
        return ShaderCheckReport::from_findings(path_owned, findings, 0, false);
    }

    // 6. Verify `shade_surface(in: SurfaceInput) -> vec4<f32>` contract and expression budget.
    let mut has_shade_surface = false;
    let mut expression_count = 0usize;
    for (_, func) in module.functions.iter() {
        let name = func.name.as_deref().unwrap_or("");
        if !WRAPPER_FUNCTIONS.contains(&name) {
            expression_count += func.expressions.len();
        }
        if name == "shade_surface" {
            let arg_ok = func.arguments.len() == 1 && {
                let ty = &module.types[func.arguments[0].ty];
                ty.name.as_deref() == Some("SurfaceInput")
                    && matches!(ty.inner, TypeInner::Struct { .. })
            };
            let ret_ok = func.result.as_ref().is_some_and(|res| {
                matches!(
                    module.types[res.ty].inner,
                    TypeInner::Vector {
                        size: VectorSize::Quad,
                        scalar: Scalar::F32,
                    }
                )
            });
            if arg_ok && ret_ok {
                has_shade_surface = true;
            } else {
                push_shader_finding(
                    &mut findings,
                    "shader-invalid",
                    "function 'shade_surface' must have signature `fn shade_surface(in: SurfaceInput) -> vec4<f32>`",
                    path_hint,
                );
            }
        }
    }
    if !has_shade_surface && !findings.iter().any(|f| f.code == "shader-invalid") {
        push_shader_finding(
            &mut findings,
            "shader-invalid",
            "missing required function `fn shade_surface(in: SurfaceInput) -> vec4<f32>`",
            path_hint,
        );
    }

    if expression_count > MAX_USER_EXPRESSIONS {
        push_shader_finding(
            &mut findings,
            "shader-sandbox-violation",
            format!(
                "user functions contain {expression_count} expressions (exceeds {MAX_USER_EXPRESSIONS} limit)"
            ),
            path_hint,
        );
    }

    ShaderCheckReport::from_findings(path_owned, findings, expression_count, has_shade_surface)
}
