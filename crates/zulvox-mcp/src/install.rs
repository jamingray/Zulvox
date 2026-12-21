//! Non-destructive atomic MCP client installer and embedded Antigravity skill writer.

use std::fs;
use std::path::{Path, PathBuf};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

/// Canonical Antigravity `SKILL.md` embedded directly in the `zulvox-mcp` binary.
pub const EMBEDDED_ZULVOX_SKILL: &str = include_str!("../../../docs/skills/zulvox/SKILL.md");

/// Default Streamable HTTP MCP endpoint URL used when `--transport http` is selected.
pub const DEFAULT_HTTP_URL: &str = "http://127.0.0.1:7777/mcp";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InstallClient {
    Antigravity,
    Claude,
    Cursor,
    Codex,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InstallTransport {
    Stdio,
    Http,
}

#[derive(Debug, Clone)]
pub struct InstallOptions {
    pub client: InstallClient,
    pub transport: InstallTransport,
    pub http_url: Option<String>,
    pub bin_path: Option<PathBuf>,
    pub config_dir: Option<PathBuf>,
    pub with_skill: bool,
    pub no_skill: bool,
    pub dry_run: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlannedFileWrite {
    pub path: String,
    pub kind: String,
    pub unchanged: bool,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallReport {
    pub ok: bool,
    pub dry_run: bool,
    pub client: InstallClient,
    pub transport: InstallTransport,
    pub entry: Value,
    pub files: Vec<PlannedFileWrite>,
}

#[derive(Debug, Error)]
pub enum InstallError {
    #[error("unable to locate user home directory (USERPROFILE/HOME not set)")]
    MissingHomeDir,
    #[error("failed to determine current executable path: {0}")]
    ResolveExe(std::io::Error),
    #[error("invalid JSON in existing MCP config '{path}': {message}")]
    InvalidConfig { path: String, message: String },
    #[error("filesystem error at '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

fn home_dir() -> Result<PathBuf, InstallError> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or(InstallError::MissingHomeDir)
}

fn resolve_server_entry(opts: &InstallOptions) -> Result<Value, InstallError> {
    match opts.transport {
        InstallTransport::Stdio => {
            let exe = match &opts.bin_path {
                Some(p) => p.clone(),
                None => std::env::current_exe().map_err(InstallError::ResolveExe)?,
            };
            Ok(json!({
                "command": exe.to_string_lossy().into_owned(),
                "args": [],
            }))
        }
        InstallTransport::Http => {
            let url = opts
                .http_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_HTTP_URL);
            Ok(json!({ "url": url }))
        }
    }
}

fn should_install_skill(opts: &InstallOptions) -> bool {
    !opts.no_skill
        && (opts.with_skill
            || matches!(opts.client, InstallClient::Antigravity | InstallClient::All))
}

fn target_config_paths(opts: &InstallOptions) -> Result<Vec<PathBuf>, InstallError> {
    if let Some(dir) = &opts.config_dir {
        let paths = match opts.client {
            InstallClient::Antigravity => vec![dir.join("mcp_config.json")],
            InstallClient::Claude => vec![dir.join("claude.json")],
            InstallClient::Cursor => vec![dir.join("cursor.json")],
            InstallClient::Codex => vec![dir.join("codex.json")],
            InstallClient::All => vec![
                dir.join("mcp_config.json"),
                dir.join("claude.json"),
                dir.join("cursor.json"),
                dir.join("codex.json"),
            ],
        };
        return Ok(paths);
    }

    let home = home_dir()?;
    let paths = match opts.client {
        InstallClient::Antigravity => {
            vec![home.join(".gemini").join("config").join("mcp_config.json")]
        }
        InstallClient::Claude => vec![home.join(".claude.json")],
        InstallClient::Cursor => vec![home.join(".cursor").join("mcp.json")],
        InstallClient::Codex => vec![home.join(".codex").join("mcp.json")],
        InstallClient::All => vec![
            home.join(".gemini").join("config").join("mcp_config.json"),
            home.join(".claude.json"),
            home.join(".cursor").join("mcp.json"),
            home.join(".codex").join("mcp.json"),
        ],
    };
    Ok(paths)
}

fn target_skill_path(opts: &InstallOptions) -> Result<PathBuf, InstallError> {
    if let Some(dir) = &opts.config_dir {
        return Ok(dir.join("skills").join("zulvox").join("SKILL.md"));
    }
    let home = home_dir()?;
    Ok(home
        .join(".gemini")
        .join("config")
        .join("skills")
        .join("zulvox")
        .join("SKILL.md"))
}

fn merge_mcp_config(path: &Path, entry: &Value) -> Result<(String, bool), InstallError> {
    let existing = match fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(source) => {
            return Err(InstallError::Io {
                path: path.display().to_string(),
                source,
            });
        }
    };

    let mut root = match &existing {
        Some(text) if !text.trim().is_empty() => {
            let parsed: Value =
                serde_json::from_str(text).map_err(|e| InstallError::InvalidConfig {
                    path: path.display().to_string(),
                    message: e.to_string(),
                })?;
            parsed
        }
        _ => json!({}),
    };

    let Some(root_obj) = root.as_object_mut() else {
        return Err(InstallError::InvalidConfig {
            path: path.display().to_string(),
            message: "expected top-level JSON object".to_string(),
        });
    };

    let servers_val = root_obj
        .entry("mcpServers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let Some(servers_obj) = servers_val.as_object_mut() else {
        return Err(InstallError::InvalidConfig {
            path: path.display().to_string(),
            message: "'mcpServers' must be a JSON object".to_string(),
        });
    };
    servers_obj.insert("zulvox".to_string(), entry.clone());

    let mut merged =
        serde_json::to_string_pretty(&root).map_err(|e| InstallError::InvalidConfig {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
    merged.push('\n');

    let unchanged = existing.as_deref() == Some(merged.as_str());
    Ok((merged, unchanged))
}

fn write_atomic_file(path: &Path, contents: &str) -> Result<(), InstallError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| InstallError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, contents.as_bytes()).map_err(|source| InstallError::Io {
        path: tmp_path.display().to_string(),
        source,
    })?;
    if let Err(source) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(InstallError::Io {
            path: path.display().to_string(),
            source,
        });
    }
    Ok(())
}

/// Plans and (unless `opts.dry_run`) atomically writes MCP client configs and optional skill file.
pub fn run_install(opts: &InstallOptions) -> Result<InstallReport, InstallError> {
    let entry = resolve_server_entry(opts)?;
    let config_paths = target_config_paths(opts)?;
    let mut files = Vec::new();

    for path in config_paths {
        let (content, unchanged) = merge_mcp_config(&path, &entry)?;
        if !opts.dry_run && !unchanged {
            write_atomic_file(&path, &content)?;
        }
        files.push(PlannedFileWrite {
            path: path.display().to_string(),
            kind: "mcp-config".to_string(),
            unchanged,
            content,
        });
    }

    if should_install_skill(opts) {
        let skill_path = target_skill_path(opts)?;
        let existing = match fs::read_to_string(&skill_path) {
            Ok(text) => Some(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(source) => {
                return Err(InstallError::Io {
                    path: skill_path.display().to_string(),
                    source,
                });
            }
        };
        let unchanged = existing.as_deref() == Some(EMBEDDED_ZULVOX_SKILL);
        if !opts.dry_run && !unchanged {
            write_atomic_file(&skill_path, EMBEDDED_ZULVOX_SKILL)?;
        }
        files.push(PlannedFileWrite {
            path: skill_path.display().to_string(),
            kind: "skill".to_string(),
            unchanged,
            content: EMBEDDED_ZULVOX_SKILL.to_string(),
        });
    }

    Ok(InstallReport {
        ok: true,
        dry_run: opts.dry_run,
        client: opts.client,
        transport: opts.transport,
        entry,
        files,
    })
}
