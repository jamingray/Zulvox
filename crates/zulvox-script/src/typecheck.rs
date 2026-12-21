use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::api_dts::sync_project_ts_declarations;
use crate::transpile::{ScriptDiagnostic, transpile_ts};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TypecheckReport {
    pub ok: bool,
    pub engine: String,
    pub files_checked: Vec<String>,
    pub diagnostics: Vec<ScriptDiagnostic>,
}

#[derive(Debug, Clone)]
pub enum TscCommand {
    NodeScript(PathBuf),
    Binary(PathBuf),
}

fn check_tsc_candidate(dir: &Path) -> Option<TscCommand> {
    let p1 = dir
        .join("tools")
        .join("ts")
        .join("node_modules")
        .join("typescript")
        .join("bin")
        .join("tsc");
    if p1.is_file() {
        return Some(TscCommand::NodeScript(p1));
    }
    let p2 = dir
        .join("node_modules")
        .join("typescript")
        .join("bin")
        .join("tsc");
    if p2.is_file() {
        return Some(TscCommand::NodeScript(p2));
    }
    None
}

/// Discovers a `tsc` compiler binary or Node script without requiring global npm installs.
pub fn find_tsc(project_root: &Path) -> Option<TscCommand> {
    if let Ok(env_tsc) = std::env::var("ZULVOX_TSC") {
        let p = PathBuf::from(env_tsc);
        if p.is_file() {
            let is_js = p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("js")
                    || e.eq_ignore_ascii_case("cjs")
                    || e.eq_ignore_ascii_case("mjs")
            });
            let has_shebang = fs::read_to_string(&p)
                .ok()
                .is_some_and(|s| s.starts_with("#!"));
            return Some(if is_js || has_shebang {
                TscCommand::NodeScript(p)
            } else {
                TscCommand::Binary(p)
            });
        }
    }

    // Check project root and its ancestors.
    for anc in project_root.ancestors() {
        if let Some(cmd) = check_tsc_candidate(anc) {
            return Some(cmd);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if let Some(cmd) = check_tsc_candidate(anc) {
                return Some(cmd);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if let Some(cmd) = check_tsc_candidate(anc) {
                return Some(cmd);
            }
        }
    }

    // Check PATH fallback.
    let names: &[&str] = if cfg!(windows) {
        &["tsc.cmd", "tsc.exe", "tsc"]
    } else {
        &["tsc"]
    };
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(TscCommand::Binary(candidate));
                }
            }
        }
    }
    None
}

fn collect_ts_files(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if name == ".zulvox" || name == ".git" || name == "target" || name == "node_modules" {
            continue;
        }
        if path.is_dir() {
            collect_ts_files(root, &path, out);
        } else if let Some(fname) = name.to_str()
            && fname.ends_with(".ts")
            && !fname.ends_with(".d.ts")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn parse_tsc_output(stdout: &str, stderr: &str, project_root: &Path) -> Vec<ScriptDiagnostic> {
    let mut diags = Vec::new();
    let root_norm = project_root.to_string_lossy().replace('\\', "/");

    for line in stdout.lines().chain(stderr.lines()) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Format 1: path(line,col): error TSxxxx: message
        if let Some((loc, rest)) = trimmed.split_once("): ")
            && let Some((file_part, coords)) = loc.rsplit_once('(')
            && let Some((ln_s, col_s)) = coords.split_once(',')
            && let (Ok(ln), Ok(col)) = (ln_s.parse::<usize>(), col_s.parse::<usize>())
        {
            let (severity, code, msg) = split_tsc_message(rest);
            diags.push(ScriptDiagnostic {
                file: normalize_diag_file(file_part, &root_norm),
                line: ln,
                col,
                code,
                severity,
                message: msg,
            });
            continue;
        }
        // Format 2: path:line:col - error TSxxxx: message
        if let Some((loc, rest)) = trimmed.split_once(" - ") {
            let mut parts = loc.rsplitn(3, ':');
            if let (Some(col_s), Some(ln_s), Some(file_part)) =
                (parts.next(), parts.next(), parts.next())
                && let (Ok(ln), Ok(col)) = (ln_s.parse::<usize>(), col_s.parse::<usize>())
            {
                let (severity, code, msg) = split_tsc_message(rest);
                diags.push(ScriptDiagnostic {
                    file: normalize_diag_file(file_part, &root_norm),
                    line: ln,
                    col,
                    code,
                    severity,
                    message: msg,
                });
            }
        }
    }
    diags
}

fn split_tsc_message(rest: &str) -> (String, String, String) {
    let rest = rest.trim();
    if let Some(after) = rest.strip_prefix("error ")
        && let Some((code, msg)) = after.split_once(':')
    {
        return (
            "error".to_string(),
            code.trim().to_string(),
            msg.trim().to_string(),
        );
    }
    if let Some(after) = rest.strip_prefix("warning ")
        && let Some((code, msg)) = after.split_once(':')
    {
        return (
            "warning".to_string(),
            code.trim().to_string(),
            msg.trim().to_string(),
        );
    }
    ("error".to_string(), "TS".to_string(), rest.to_string())
}

fn normalize_diag_file(raw: &str, root_norm: &str) -> String {
    let clean = raw.replace('\\', "/");
    let stripped = clean
        .strip_prefix(root_norm)
        .map(|s| s.trim_start_matches('/'))
        .unwrap_or(&clean);
    stripped.to_string()
}

/// Typechecks all `.ts` files in `project_root` against `@zulvox/api` (ES2020 lib only)
/// using `tsc --noEmit` plus Oxc transpilation and sandbox static checks.
pub fn typecheck_project(project_root: &Path, require_tsc: bool) -> TypecheckReport {
    let mut files_checked = Vec::new();
    collect_ts_files(project_root, project_root, &mut files_checked);
    files_checked.sort();

    let mut diagnostics = Vec::new();
    if let Err(e) = sync_project_ts_declarations(project_root) {
        diagnostics.push(ScriptDiagnostic {
            file: ".zulvox/types/zulvox-api.d.ts".to_string(),
            line: 1,
            col: 1,
            code: "ZSC_DTS_IO".to_string(),
            severity: "error".to_string(),
            message: format!("failed to write @zulvox/api declarations: {e}"),
        });
        return TypecheckReport {
            ok: false,
            engine: "oxc-only".to_string(),
            files_checked,
            diagnostics,
        };
    }

    for rel in &files_checked {
        let full = project_root.join(rel);
        match fs::read_to_string(&full) {
            Ok(src) => {
                if let Err(oxc_diags) = transpile_ts(rel, &src) {
                    diagnostics.extend(oxc_diags);
                }
            }
            Err(e) => {
                diagnostics.push(ScriptDiagnostic {
                    file: rel.clone(),
                    line: 1,
                    col: 1,
                    code: "ZSC_IO".to_string(),
                    severity: "error".to_string(),
                    message: format!("failed to read script: {e}"),
                });
            }
        }
    }

    if files_checked.is_empty() {
        return TypecheckReport {
            ok: diagnostics.iter().all(|d| d.severity != "error"),
            engine: if find_tsc(project_root).is_some() {
                "tsc+oxc".to_string()
            } else {
                "oxc-only".to_string()
            },
            files_checked,
            diagnostics,
        };
    }

    let mut ts_files = vec!["./types/zulvox-api.d.ts".to_string()];
    for rel in &files_checked {
        ts_files.push(format!("../{rel}"));
    }
    let tsconfig = json!({
        "compilerOptions": {
            "strict": true,
            "noEmit": true,
            "target": "ES2020",
            "module": "ESNext",
            "moduleResolution": "bundler",
            "lib": ["ES2020"],
            "types": [],
            "skipLibCheck": true,
            "paths": {
                "@zulvox/api": ["./types/zulvox-api.d.ts"]
            }
        },
        "files": ts_files
    });
    let tsconfig_path = project_root.join(".zulvox").join("tsconfig.check.json");
    if let Err(e) = fs::write(
        &tsconfig_path,
        serde_json::to_string_pretty(&tsconfig).unwrap_or_default(),
    ) {
        diagnostics.push(ScriptDiagnostic {
            file: ".zulvox/tsconfig.check.json".to_string(),
            line: 1,
            col: 1,
            code: "ZSC_TSCONFIG_IO".to_string(),
            severity: "error".to_string(),
            message: format!("failed to write tsconfig.check.json: {e}"),
        });
        return TypecheckReport {
            ok: false,
            engine: "oxc-only".to_string(),
            files_checked,
            diagnostics,
        };
    }

    let Some(tsc_cmd) = find_tsc(project_root) else {
        if require_tsc {
            diagnostics.push(ScriptDiagnostic {
                file: "tsconfig.check.json".to_string(),
                line: 1,
                col: 1,
                code: "ZSC_NO_TSC".to_string(),
                severity: "error".to_string(),
                message: "tsc not found; install tools/ts or set ZULVOX_TSC".to_string(),
            });
        }
        return TypecheckReport {
            ok: diagnostics.iter().all(|d| d.severity != "error"),
            engine: "oxc-only".to_string(),
            files_checked,
            diagnostics,
        };
    };

    let mut cmd = match tsc_cmd {
        TscCommand::NodeScript(script) => {
            let mut c = Command::new("node");
            c.arg(script);
            c
        }
        TscCommand::Binary(bin) => Command::new(bin),
    };
    cmd.arg("--noEmit")
        .arg("--pretty")
        .arg("false")
        .arg("-p")
        .arg(&tsconfig_path);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    match cmd.output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let parsed = parse_tsc_output(&stdout, &stderr, project_root);
            if !out.status.success() && parsed.is_empty() {
                let raw = format!("{}\n{}", stdout.trim(), stderr.trim());
                diagnostics.push(ScriptDiagnostic {
                    file: "tsconfig.check.json".to_string(),
                    line: 1,
                    col: 1,
                    code: "ZSC_TSC_FAILED".to_string(),
                    severity: "error".to_string(),
                    message: raw.trim().to_string(),
                });
            } else {
                diagnostics.extend(parsed);
            }
        }
        Err(e) => {
            diagnostics.push(ScriptDiagnostic {
                file: "tsconfig.check.json".to_string(),
                line: 1,
                col: 1,
                code: "ZSC_TSC_SPAWN".to_string(),
                severity: "error".to_string(),
                message: format!("failed to execute tsc: {e}"),
            });
        }
    }

    TypecheckReport {
        ok: diagnostics.iter().all(|d| d.severity != "error"),
        engine: "tsc+oxc".to_string(),
        files_checked,
        diagnostics,
    }
}
