//! TypeScript → QuickJS (`rquickjs`) deterministic gameplay scripting crate for Zulvox.
//!
//! Provides:
//! - Canonical `@zulvox/api` TypeScript declaration source (`api_dts`)
//! - Oxc TS → ES2020 ESM transpilation with static sandbox import/global checks (`transpile`)
//! - Strict `tsc --noEmit` + Oxc project typecheck gate (`typecheck`)
//! - Sandboxed embedded QuickJS runtime (`vm::QuickJsScriptEngine`) with deterministic
//!   `Math.random`, `Date.now`, `performance.now`, memory & interrupt budgets,
//!   batch `updateAll`, typed-array bulk queries, targeted `emitTo`, module error isolation,
//!   and state-preserving hot reload.

pub mod api_dts;
pub mod transpile;
pub mod typecheck;
pub mod vm;

pub use api_dts::{ZULVOX_API_DTS, render_api_dts, sync_project_ts_declarations};
pub use transpile::{ScriptDiagnostic, TranspileOutput, transpile_ts};
pub use typecheck::{TscCommand, TypecheckReport, find_tsc, typecheck_project};
pub use vm::{QuickJsScriptEngine, QuickJsScriptEngineFactory, ScriptConfig};
