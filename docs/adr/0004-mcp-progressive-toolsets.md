# ADR-0004: Decoupled Multi-Process MCP with Progressive Toolsets

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
Monolithic single-editor engines break down under parallel agents (reloads, lockouts, focus theft). Exposing 100+ MCP tools simultaneously wastes LLM context tokens and degrades tool selection accuracy.

## Decision
1. **Multi-Process Topology:** `zulvox-mcp` runs over `stdio` (Streamable HTTP added in M9), manages atomic edits via `zulvox-workspace`, and spawns isolated ephemeral headless engine workers (`zulvox run --headless --serve --port 0 --parent-pipe`) with Windows `CREATE_NO_WINDOW`.
2. **Session & Security Handshake:** Workers bind strictly to loopback (`127.0.0.1` / `::1`), print one `zulvox-ready` JSON line on stdout with ephemeral URL and cryptographic nonce, and reject stale/missing credentials.
3. **Progressive Toolset Disclosure:** Keep the default MCP tool list lean (28 core tools in M1, capped ≤40 long-term). Group specialized domains into on-demand toolsets activated via `tools.enable` (or auto-enabled on first call).
4. **Stdio Hygiene:** All tracing/logging in `zulvox-mcp` and served `zulvox` processes goes strictly to `stderr`.

## Consequences
- Multiple agents can test against isolated snapshots concurrently with zero interference, and parent exit automatically terminates child workers via `--parent-pipe` EOF.
