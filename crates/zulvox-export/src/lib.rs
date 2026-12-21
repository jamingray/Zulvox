//! Deterministic standalone export, ZPAK archive format, web bundling, and matrix orchestration
//! for Zulvox (Milestone 8).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Placeholder magic header bytes for `.zpak` archives.
pub const ZPAK_MAGIC: &[u8; 8] = b"ZPAK\0\0\0\x01";

/// Placeholder magic footer bytes marking an appended `.zpak` trailer.
pub const ZPAK_FOOTER_MAGIC: &[u8; 8] = b"ZPAKEND\0";

/// Supported standalone export target platforms.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ExportTarget {
    Windows,
    Linux,
    Web,
}

/// Build profile used when packaging a standalone export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ExportProfile {
    Debug,
    Release,
}

/// Errors produced by standalone export, `.zpak` verification, or bundling.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("export preflight failed: {0}")]
    PreflightFailed(String),
    #[error("ZPAK archive corrupted: {0}")]
    PakCorrupted(String),
    #[error("unsupported export target: {0}")]
    UnsupportedTarget(String),
}
