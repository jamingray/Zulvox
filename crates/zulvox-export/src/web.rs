//! Web / WASM exporter (`--target web`) for Zulvox.
//!
//! Emits a self-contained browser bundle containing:
//! - `game.zpak` (deterministic archive)
//! - `game.bundle.json` (parsed manifest, scenes, prefabs, strings, shaders, selftests, assets)
//! - `assets/**` (copied project assets)
//! - `zulvox_core.wasm` (hand-encoded, spec-valid WebAssembly 1.0 binary)
//! - `index.html`, `styles.css`, `zulvox-web.js` (dark-studio interactive browser player)
//! - `selftest-web.mjs` (Node.js ESM verification harness)

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use crate::ExportError;
use crate::pak::PakManifest;

const WASM_VALTYPE_I32: u8 = 0x7F;
const WASM_VALTYPE_F32: u8 = 0x7D;
const WASM_FUNC_TYPE: u8 = 0x60;

const SEC_TYPE: u8 = 1;
const SEC_FUNCTION: u8 = 3;
const SEC_EXPORT: u8 = 7;
const SEC_CODE: u8 = 10;

fn encode_uleb128(mut n: u32, out: &mut Vec<u8>) {
    loop {
        let mut byte = (n & 0x7F) as u8;
        n >>= 7;
        if n != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if n == 0 {
            break;
        }
    }
}

fn encode_sleb128(mut n: i32, out: &mut Vec<u8>) {
    loop {
        let byte = (n & 0x7F) as u8;
        n >>= 7;
        let done = (n == 0 && (byte & 0x40) == 0) || (n == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

fn encode_name(s: &str, out: &mut Vec<u8>) {
    encode_uleb128(s.len() as u32, out);
    out.extend_from_slice(s.as_bytes());
}

fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
    wasm.push(id);
    encode_uleb128(payload.len() as u32, wasm);
    wasm.extend_from_slice(payload);
}

fn push_func_body(code_vec: &mut Vec<u8>, local_groups: &[(u32, u8)], body: &[u8]) {
    let mut fn_buf = Vec::new();
    encode_uleb128(local_groups.len() as u32, &mut fn_buf);
    for &(count, valtype) in local_groups {
        encode_uleb128(count, &mut fn_buf);
        fn_buf.push(valtype);
    }
    fn_buf.extend_from_slice(body);
    fn_buf.push(0x0B); // function end
    encode_uleb128(fn_buf.len() as u32, code_vec);
    code_vec.extend_from_slice(&fn_buf);
}

/// Hand-encodes a minimal, deterministic, spec-valid WebAssembly 1.0 module exporting:
/// - `version() -> i32` (returns `800` for `0.8.0`)
/// - `step_accumulator(accum_ms: f32, dt_ms: f32, fixed_ms: f32) -> i32`
/// - `fnv1a_step(hash: i32, byte: i32) -> i32`
/// - `clamp_unit(v: f32) -> f32`
pub fn build_zulvox_core_wasm() -> Vec<u8> {
    let mut wasm = Vec::new();
    // Magic + version 1
    wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // Type section (4 function signatures)
    let mut type_sec = Vec::new();
    encode_uleb128(4, &mut type_sec);
    // type 0: () -> i32
    type_sec.extend_from_slice(&[WASM_FUNC_TYPE, 0, 1, WASM_VALTYPE_I32]);
    // type 1: (f32, f32, f32) -> i32
    type_sec.extend_from_slice(&[
        WASM_FUNC_TYPE,
        3,
        WASM_VALTYPE_F32,
        WASM_VALTYPE_F32,
        WASM_VALTYPE_F32,
        1,
        WASM_VALTYPE_I32,
    ]);
    // type 2: (i32, i32) -> i32
    type_sec.extend_from_slice(&[
        WASM_FUNC_TYPE,
        2,
        WASM_VALTYPE_I32,
        WASM_VALTYPE_I32,
        1,
        WASM_VALTYPE_I32,
    ]);
    // type 3: (f32) -> f32
    type_sec.extend_from_slice(&[WASM_FUNC_TYPE, 1, WASM_VALTYPE_F32, 1, WASM_VALTYPE_F32]);
    push_section(&mut wasm, SEC_TYPE, &type_sec);

    // Function section (map func idx -> type idx)
    let mut func_sec = Vec::new();
    encode_uleb128(4, &mut func_sec);
    func_sec.extend_from_slice(&[0, 1, 2, 3]);
    push_section(&mut wasm, SEC_FUNCTION, &func_sec);

    // Export section
    let mut export_sec = Vec::new();
    encode_uleb128(4, &mut export_sec);
    for (idx, name) in ["version", "step_accumulator", "fnv1a_step", "clamp_unit"]
        .iter()
        .enumerate()
    {
        encode_name(name, &mut export_sec);
        export_sec.push(0x00); // func export
        encode_uleb128(idx as u32, &mut export_sec);
    }
    push_section(&mut wasm, SEC_EXPORT, &export_sec);

    // Code section
    let mut code_sec = Vec::new();
    encode_uleb128(4, &mut code_sec);

    // func 0: version() -> i32 { return 800; }
    let mut body_version = Vec::new();
    body_version.push(0x41); // i32.const
    encode_sleb128(800, &mut body_version);
    push_func_body(&mut code_sec, &[], &body_version);

    // func 1: step_accumulator(accum_ms: f32, dt_ms: f32, fixed_ms: f32) -> i32
    // local 3: f32 ratio
    // if (fixed_ms > 0.0) {
    //   ratio = floor((accum_ms + dt_ms) / max(fixed_ms, 1.0));
    //   if (ratio >= 8.0) { return 8; }
    //   if (ratio >= 0.0) { return i32.trunc_f32_s(ratio); }
    //   return 0;
    // } else {
    //   return 0;
    // }
    let mut body_step = Vec::new();
    // if (fixed_ms > 0.0)
    body_step.extend_from_slice(&[0x20, 2, 0x43]); // local.get 2, f32.const
    body_step.extend_from_slice(&0.0f32.to_le_bytes());
    body_step.push(0x5E); // f32.gt (false for <= 0.0 and NaN)
    body_step.extend_from_slice(&[0x04, WASM_VALTYPE_I32]); // if (result i32)
    // ratio = floor((accum_ms + dt_ms) / max(fixed_ms, 1.0))
    body_step.extend_from_slice(&[0x20, 0, 0x20, 1, 0x92]); // local.get 0, local.get 1, f32.add
    body_step.extend_from_slice(&[0x20, 2, 0x43]); // local.get 2, f32.const
    body_step.extend_from_slice(&1.0f32.to_le_bytes());
    body_step.extend_from_slice(&[0x97, 0x95, 0x8E]); // f32.max, f32.div, f32.floor
    body_step.extend_from_slice(&[0x21, 3]); // local.set 3
    // if (ratio >= 8.0) -> 8
    body_step.extend_from_slice(&[0x20, 3, 0x43]);
    body_step.extend_from_slice(&8.0f32.to_le_bytes());
    body_step.push(0x60); // f32.ge
    body_step.extend_from_slice(&[0x04, WASM_VALTYPE_I32]);
    body_step.extend_from_slice(&[0x41, 8]); // i32.const 8
    body_step.push(0x05); // else
    // if (ratio >= 0.0) -> trunc_f32_s(ratio) else 0
    body_step.extend_from_slice(&[0x20, 3, 0x43]);
    body_step.extend_from_slice(&0.0f32.to_le_bytes());
    body_step.push(0x60); // f32.ge
    body_step.extend_from_slice(&[0x04, WASM_VALTYPE_I32]);
    body_step.extend_from_slice(&[0x20, 3, 0xA8]); // local.get 3, i32.trunc_f32_s
    body_step.push(0x05); // else
    body_step.extend_from_slice(&[0x41, 0]); // i32.const 0
    body_step.push(0x0B); // end inner if
    body_step.push(0x0B); // end middle if
    body_step.push(0x05); // else (fixed_ms <= 0.0 or NaN)
    body_step.extend_from_slice(&[0x41, 0]); // i32.const 0
    body_step.push(0x0B); // end outer if
    push_func_body(&mut code_sec, &[(1, WASM_VALTYPE_F32)], &body_step);

    // func 2: fnv1a_step(hash: i32, byte: i32) -> i32
    // return (hash ^ (byte & 0xff)) * 16777619;
    let mut body_fnv = Vec::new();
    body_fnv.extend_from_slice(&[0x20, 0, 0x20, 1]); // local.get 0, local.get 1
    body_fnv.push(0x41);
    encode_sleb128(0xFF, &mut body_fnv);
    body_fnv.extend_from_slice(&[0x71, 0x73]); // i32.and, i32.xor
    body_fnv.push(0x41);
    encode_sleb128(16_777_619, &mut body_fnv);
    body_fnv.push(0x6C); // i32.mul
    push_func_body(&mut code_sec, &[], &body_fnv);

    // func 3: clamp_unit(v: f32) -> f32
    // return min(max(v, 0.0), 1.0);
    let mut body_clamp = Vec::new();
    body_clamp.extend_from_slice(&[0x20, 0, 0x43]);
    body_clamp.extend_from_slice(&0.0f32.to_le_bytes());
    body_clamp.push(0x97); // f32.max
    body_clamp.push(0x43);
    body_clamp.extend_from_slice(&1.0f32.to_le_bytes());
    body_clamp.push(0x96); // f32.min
    push_func_body(&mut code_sec, &[], &body_clamp);

    push_section(&mut wasm, SEC_CODE, &code_sec);
    wasm
}

fn collect_rel_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), ExportError> {
    if !dir.is_dir() {
        return Ok(());
    }
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        paths.push(entry?.path());
    }
    paths.sort();

    for path in paths {
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_rel_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| ExportError::PakCorrupted(format!("strip_prefix failed: {e}")))?;
            let rel_posix = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push(rel_posix);
        }
    }
    Ok(())
}

fn load_json_map(root: &Path, subdir: &str) -> Result<BTreeMap<String, Value>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join(subdir), &mut rels)?;
    rels.sort();
    let mut map = BTreeMap::new();
    for rel in rels {
        if !rel.ends_with(".json") {
            continue;
        }
        let raw = fs::read_to_string(root.join(&rel))?;
        let parsed: Value = serde_json::from_str(&raw)?;
        map.insert(rel, parsed);
    }
    Ok(map)
}

fn load_wgsl_map(root: &Path) -> Result<BTreeMap<String, String>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.ends_with(".wgsl") {
            let src = fs::read_to_string(root.join(&rel))?;
            map.insert(rel, src);
        }
    }
    Ok(map)
}

fn write_text(
    out_dir: &Path,
    rel: &str,
    content: &str,
    artifacts: &mut Vec<String>,
) -> Result<(), ExportError> {
    let dest = out_dir.join(rel);
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(dest, content)?;
    artifacts.push(rel.to_string());
    Ok(())
}

/// Exports a self-contained Web/WASM bundle into `out_dir` and returns relative artifact paths.
pub fn export_web_bundle(
    project_root: &Path,
    out_dir: &Path,
    pak_bytes: &[u8],
    pak_manifest: &PakManifest,
) -> Result<Vec<String>, ExportError> {
    fs::create_dir_all(out_dir)?;
    let mut artifacts = Vec::new();

    // 1. game.zpak
    fs::write(out_dir.join("game.zpak"), pak_bytes)?;
    artifacts.push("game.zpak".to_string());

    // 2. Copy assets/**
    let mut asset_rels = Vec::new();
    collect_rel_files(project_root, &project_root.join("assets"), &mut asset_rels)?;
    asset_rels.sort();
    for rel in &asset_rels {
        let src = project_root.join(rel);
        let dst = out_dir.join(rel);
        if let Some(parent) = dst.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::copy(src, dst)?;
        artifacts.push(rel.clone());
    }

    // 3. game.bundle.json
    let project_json_path = project_root.join("zulvox.project.json");
    let project_json: Value = if project_json_path.is_file() {
        serde_json::from_str(&fs::read_to_string(project_json_path)?)?
    } else {
        Value::Null
    };
    let startup_scene = pak_manifest.startup_scene.replace('\\', "/");
    let startup_scene_path = project_root.join(&startup_scene);
    let startup_scene_json: Value = if startup_scene_path.is_file() {
        serde_json::from_str(&fs::read_to_string(startup_scene_path)?)?
    } else {
        Value::Null
    };

    let scenes = load_json_map(project_root, "scenes")?;
    let prefabs = load_json_map(project_root, "prefabs")?;
    let strings = load_json_map(project_root, "strings")?;
    let selftests = load_json_map(project_root, "selftest")?;
    let shaders = load_wgsl_map(project_root)?;

    let bundle = json!({
        "formatVersion": 1,
        "manifest": pak_manifest,
        "project": project_json,
        "startupScene": startup_scene,
        "startupSceneJson": startup_scene_json,
        "scenes": scenes,
        "prefabs": prefabs,
        "strings": strings,
        "shaders": shaders,
        "selftests": selftests,
        "assets": asset_rels,
    });
    let bundle_bytes = serde_json::to_vec_pretty(&bundle)?;
    fs::write(out_dir.join("game.bundle.json"), bundle_bytes)?;
    artifacts.push("game.bundle.json".to_string());

    // 4. zulvox_core.wasm
    let wasm = build_zulvox_core_wasm();
    fs::write(out_dir.join("zulvox_core.wasm"), wasm)?;
    artifacts.push("zulvox_core.wasm".to_string());

    // 5. Web player shell
    let title = html_escape(&pak_manifest.project_name);
    write_text(
        out_dir,
        "index.html",
        &render_index_html(&title),
        &mut artifacts,
    )?;
    write_text(out_dir, "styles.css", STYLES_CSS, &mut artifacts)?;
    write_text(out_dir, "zulvox-web.js", ZULVOX_WEB_JS, &mut artifacts)?;
    write_text(
        out_dir,
        "selftest-web.mjs",
        SELFTEST_WEB_MJS,
        &mut artifacts,
    )?;

    artifacts.sort();
    Ok(artifacts)
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_index_html(title: &str) -> String {
    format!(
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title} — Zulvox Web Player</title>
  <link rel="stylesheet" href="./styles.css" />
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <span class="dot"></span>
        <h1 id="project-title">{title}</h1>
        <span class="badge" id="space-badge">LOADING</span>
      </div>
      <div class="controls">
        <label class="control">
          <span>Locale</span>
          <select id="locale-select"></select>
        </label>
        <button id="audio-toggle" type="button">Audio: Off</button>
        <button id="reset-btn" type="button">Reset</button>
      </div>
    </header>
    <main class="stage">
      <canvas id="viewport" width="1280" height="720"></canvas>
      <aside class="hud">
        <div class="hud-card">
          <div class="hud-label">Integrity</div>
          <div class="status-grid">
            <span>WASM</span><strong id="status-wasm">...</strong>
            <span>ZPAK</span><strong id="status-pak">...</strong>
            <span>Entries</span><strong id="status-entries">-</strong>
            <span>SHA-256</span><strong id="status-sha" class="mono">-</strong>
          </div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Runtime</div>
          <div class="status-grid">
            <span>Tick</span><strong id="stat-tick">0</strong>
            <span>Player</span><strong id="stat-player">-</strong>
            <span>Entities</span><strong id="stat-entities">0</strong>
            <span>Controls</span><strong>WASD + Space</strong>
          </div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Localized Strings</div>
          <ul id="hud-strings" class="string-list"></ul>
        </div>
      </aside>
    </main>
    <footer class="footer">
      <span id="status-line">Initializing Zulvox Web runtime...</span>
    </footer>
  </div>
  <script type="module" src="./zulvox-web.js"></script>
</body>
</html>
"#
    )
}

const STYLES_CSS: &str = r#":root {
  color-scheme: dark;
  --bg: #0b0e14;
  --panel: #121722;
  --border: #232c3d;
  --text: #e6ecf5;
  --muted: #8b9bb4;
  --accent: #4cc9f0;
  --ok: #34d399;
  --warn: #f59e0b;
  --err: #f87171;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: radial-gradient(circle at top, #141c2c 0%, var(--bg) 60%);
  color: var(--text);
  min-height: 100vh;
}

.shell {
  max-width: 1480px;
  margin: 0 auto;
  padding: 16px 20px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 16px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.dot {
  width: 10px;
  height: 10px;
  border-radius: 999px;
  background: var(--accent);
  box-shadow: 0 0 12px var(--accent);
}

.brand h1 {
  margin: 0;
  font-size: 1.05rem;
  font-weight: 650;
}

.badge {
  font-size: 0.72rem;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--border);
  color: var(--accent);
  letter-spacing: 0.06em;
}

.controls {
  display: flex;
  align-items: center;
  gap: 10px;
}

.control {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.85rem;
  color: var(--muted);
}

select, button {
  background: #182030;
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 0.85rem;
  cursor: pointer;
}

button:hover, select:hover {
  border-color: var(--accent);
}

.stage {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 300px;
  gap: 14px;
  align-items: start;
}

canvas#viewport {
  width: 100%;
  height: auto;
  aspect-ratio: 16 / 9;
  display: block;
  background: #0d121c;
  border: 1px solid var(--border);
  border-radius: 12px;
}

.hud {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.hud-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
}

.hud-label {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin-bottom: 8px;
}

.status-grid {
  display: grid;
  grid-template-columns: 78px 1fr;
  gap: 5px 8px;
  font-size: 0.84rem;
}

.status-grid span { color: var(--muted); }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; }
.ok { color: var(--ok); }
.err { color: var(--err); }

.string-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 5px;
  font-size: 0.82rem;
  color: var(--muted);
}

.string-list strong { color: var(--text); font-weight: 550; }

.footer {
  font-size: 0.82rem;
  color: var(--muted);
  padding: 0 4px;
}

@media (max-width: 980px) {
  .stage { grid-template-columns: 1fr; }
}
"#;

const ZULVOX_WEB_JS: &str = r##"const ZPAK_MAGIC = new Uint8Array([0x5a, 0x50, 0x41, 0x4b, 0x00, 0x01, 0x00, 0x00]);
const ZPAK_FOOTER_MAGIC = new TextEncoder().encode("ZULVOXPK");
const ZPAK_FOOTER_LEN = 24;

function bytesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function toHex(buf) {
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return toHex(digest);
}

async function verifyZpak(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.length < 16 + ZPAK_FOOTER_LEN) throw new Error("ZPAK too short");
  const view = new DataView(arrayBuffer);
  const footerOffset = bytes.length - ZPAK_FOOTER_LEN;
  if (!bytesEqual(bytes.subarray(footerOffset + 16, footerOffset + 24), ZPAK_FOOTER_MAGIC)) {
    throw new Error("Invalid ZULVOXPK footer magic");
  }
  const start = Number(view.getBigUint64(footerOffset, true));
  const len = Number(view.getBigUint64(footerOffset + 8, true));
  if (start !== 0 || len !== bytes.length) {
    throw new Error(`Invalid ZPAK bounds start=${start} len=${len}`);
  }
  if (!bytesEqual(bytes.subarray(0, 8), ZPAK_MAGIC)) {
    throw new Error("Invalid ZPAK header magic");
  }
  const manifestLen = Number(view.getBigUint64(8, true));
  const payloadStart = 16 + manifestLen;
  const payloadEnd = footerOffset;
  if (payloadStart > payloadEnd) throw new Error("ZPAK manifest exceeds bounds");
  const manifest = JSON.parse(new TextDecoder().decode(bytes.subarray(16, payloadStart)));
  const payload = bytes.subarray(payloadStart, payloadEnd);
  if (manifest.totalPayloadBytes !== payload.length) {
    throw new Error("ZPAK payload length mismatch");
  }
  const archiveSha = await sha256Hex(payload);
  if (archiveSha !== manifest.archiveSha256) {
    throw new Error("ZPAK archiveSha256 mismatch");
  }
  for (const entry of manifest.entries) {
    const slice = payload.subarray(entry.offset, entry.offset + entry.size);
    const entrySha = await sha256Hex(slice);
    if (entrySha !== entry.sha256) {
      throw new Error(`ZPAK entry checksum mismatch: ${entry.path}`);
    }
  }
  return manifest;
}

function playTone(audioCtx, freq = 523.25, duration = 0.08) {
  if (!audioCtx || audioCtx.state !== "running") return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "triangle";
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + duration);
  osc.connect(gain).connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + duration);
}

function entityColor(entity) {
  const c = entity.components || {};
  if (c.goal) return "#34d399";
  if (c.controller) return "#4cc9f0";
  if (c.mesh?.color) return c.mesh.color;
  if (c.sprite?.color) return c.sprite.color;
  if (c.light) return "#fbbf24";
  if (c.trigger) return "#c084fc";
  return "#94a3b8";
}

function projectPoint(pos, camPos, width, height, is3d) {
  if (!is3d) {
    const scale = 42;
    return {
      x: width * 0.5 + (pos[0] - camPos[0]) * scale,
      y: height * 0.5 - (pos[1] - camPos[1]) * scale,
      size: scale,
    };
  }
  const dx = pos[0] - camPos[0];
  const dy = pos[1] - camPos[1];
  const dz = camPos[2] - pos[2];
  const z = Math.max(0.75, dz);
  const f = 560;
  return {
    x: width * 0.5 + (dx / z) * f,
    y: height * 0.52 - (dy / z) * f,
    size: f / z,
  };
}

function createState(bundle) {
  const scene = bundle.startupSceneJson || { meta: { space: "3d", strings: {} }, entities: [] };
  const entities = (scene.entities || []).map((e) => ({
    ...e,
    pos: [...(e.transform?.position || [0, 0, 0])],
    scale: [...(e.transform?.scale || [1, 1, 1])],
  }));
  const player = entities.find((e) => e.components?.controller) || null;
  return {
    scene,
    is3d: (scene.meta?.space || "3d") === "3d",
    entities,
    player,
    tick: 0,
    accumMs: 0,
    fixedMs: 1000 / (scene.meta?.tickRate || bundle.project?.physics?.tickRate || 60),
    velY: 0,
  };
}

function renderStrings(bundle, scene, locale) {
  const list = document.getElementById("hud-strings");
  list.innerHTML = "";
  const catalog = Object.entries(bundle.strings || {}).find(([k, v]) => v?.locale === locale || k.endsWith(`/${locale}.strings.json`))?.[1];
  const merged = { ...(scene.meta?.strings || {}), ...(catalog?.entries || {}) };
  const entries = Object.entries(merged);
  if (entries.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No localized entries.";
    list.appendChild(li);
    return;
  }
  for (const [key, val] of entries.slice(0, 8)) {
    const li = document.createElement("li");
    const strong = document.createElement("strong");
    strong.textContent = `${key}: `;
    li.appendChild(strong);
    li.appendChild(document.createTextNode(String(val)));
    list.appendChild(li);
  }
}

async function main() {
  const statusLine = document.getElementById("status-line");
  const wasmEl = document.getElementById("status-wasm");
  const pakEl = document.getElementById("status-pak");
  const entriesEl = document.getElementById("status-entries");
  const shaEl = document.getElementById("status-sha");

  const [wasmRes, pakRes, bundleRes] = await Promise.all([
    fetch("./zulvox_core.wasm"),
    fetch("./game.zpak"),
    fetch("./game.bundle.json"),
  ]);
  const [wasmBytes, pakBuf, bundle] = await Promise.all([
    wasmRes.arrayBuffer(),
    pakRes.arrayBuffer(),
    bundleRes.json(),
  ]);

  if (!WebAssembly.validate(wasmBytes)) throw new Error("zulvox_core.wasm failed validation");
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const core = instance.exports;
  wasmEl.textContent = `OK (v${core.version()})`;
  wasmEl.className = "ok";

  const pakManifest = await verifyZpak(pakBuf);
  pakEl.textContent = "VERIFIED";
  pakEl.className = "ok";
  entriesEl.textContent = String(pakManifest.entryCount);
  shaEl.textContent = pakManifest.archiveSha256.slice(0, 12);

  let state = createState(bundle);
  document.getElementById("space-badge").textContent = state.is3d ? "3D PREVIEW" : "2D PREVIEW";
  document.getElementById("stat-entities").textContent = String(state.entities.length);

  const localeSelect = document.getElementById("locale-select");
  const locales = Object.values(bundle.strings || {})
    .map((c) => c?.locale)
    .filter(Boolean);
  const uniqueLocales = locales.length ? [...new Set(locales)] : ["en"];
  for (const loc of uniqueLocales) {
    const opt = document.createElement("option");
    opt.value = loc;
    opt.textContent = loc;
    localeSelect.appendChild(opt);
  }
  renderStrings(bundle, state.scene, localeSelect.value);
  localeSelect.addEventListener("change", () => renderStrings(bundle, state.scene, localeSelect.value));

  let audioCtx = null;
  let audioEnabled = false;
  const audioBtn = document.getElementById("audio-toggle");
  audioBtn.addEventListener("click", async () => {
    audioEnabled = !audioEnabled;
    if (audioEnabled) {
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      await audioCtx.resume();
      playTone(audioCtx, 659.25, 0.08);
      audioBtn.textContent = "Audio: On";
    } else {
      audioBtn.textContent = "Audio: Off";
    }
  });

  document.getElementById("reset-btn").addEventListener("click", () => {
    state = createState(bundle);
    if (audioEnabled) playTone(audioCtx, 392.0, 0.08);
  });

  const keys = new Set();
  window.addEventListener("keydown", (e) => keys.add(e.code));
  window.addEventListener("keyup", (e) => keys.delete(e.code));

  const canvas = document.getElementById("viewport");
  const ctx = canvas.getContext("2d");
  const tickEl = document.getElementById("stat-tick");
  const playerEl = document.getElementById("stat-player");
  let lastTs = performance.now();

  function stepFixed(dtSec) {
    state.tick += 1;
    if (!state.player) return;
    const speed = 5.0 * dtSec;
    const dx = (keys.has("KeyD") || keys.has("ArrowRight") ? 1 : 0) - (keys.has("KeyA") || keys.has("ArrowLeft") ? 1 : 0);
    const dz = (keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0) - (keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0);
    state.player.pos[0] += dx * speed;
    if (state.is3d) state.player.pos[2] += dz * speed;
    else state.player.pos[1] -= dz * speed;
    if (keys.has("Space") && state.is3d && state.player.pos[1] <= 0.6) {
      state.velY = 5.5;
      if (audioEnabled) playTone(audioCtx, 523.25, 0.06);
    }
    if (state.is3d) {
      state.velY -= 12.0 * dtSec;
      state.player.pos[1] = Math.max(0.5, state.player.pos[1] + state.velY * dtSec);
      if (state.player.pos[1] <= 0.5 && state.velY < 0) state.velY = 0;
    }
  }

  function render() {
    const { width, height } = canvas;
    ctx.fillStyle = "#0d121c";
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = "rgba(76, 201, 240, 0.08)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= width; x += 64) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
    }
    for (let y = 0; y <= height; y += 64) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
    }

    const camEntity = state.entities.find((e) => e.components?.camera);
    const camPos = camEntity ? [...camEntity.pos] : (state.is3d ? [0, 4, 14] : [0, 0, 0]);
    const sorted = [...state.entities].sort((a, b) => a.pos[2] - b.pos[2]);

    for (const ent of sorted) {
      if (ent.components?.camera) continue;
      const p = projectPoint(ent.pos, camPos, width, height, state.is3d);
      const radius = Math.max(6, Math.min(90, p.size * 0.45 * Math.max(ent.scale[0], ent.scale[1])));
      ctx.fillStyle = entityColor(ent);
      ctx.globalAlpha = ent.components?.trigger ? 0.35 : 0.92;
      ctx.beginPath();
      if (ent.components?.goal) ctx.arc(p.x, p.y, radius * 0.9, 0, Math.PI * 2);
      else ctx.roundRect(p.x - radius, p.y - radius * 0.7, radius * 2, radius * 1.4, 6);
      ctx.fill();
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = "#e6ecf5";
      ctx.font = "12px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(ent.id, p.x, p.y - radius * 0.9 - 6);
    }

    const unit = core.clamp_unit((state.tick % 120) / 120);
    ctx.fillStyle = "#4cc9f0";
    ctx.fillRect(20, height - 14, 140 * unit, 4);
  }

  function frame(now) {
    const dtMs = Math.min(100, Math.max(0, now - lastTs));
    lastTs = now;
    const steps = core.step_accumulator(state.accumMs, dtMs, state.fixedMs);
    state.accumMs = Math.max(0, state.accumMs + dtMs - steps * state.fixedMs);
    for (let i = 0; i < steps; i++) stepFixed(state.fixedMs / 1000);
    render();
    tickEl.textContent = String(state.tick);
    if (state.player) {
      playerEl.textContent = state.player.pos.map((v) => v.toFixed(1)).join(", ");
    }
    requestAnimationFrame(frame);
  }

  statusLine.textContent = `Loaded ${pakManifest.projectName} (${pakManifest.entryCount} entries, ${bundle.startupScene}).`;
  requestAnimationFrame(frame);
}

main().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-line");
  if (el) {
    el.textContent = `Error: ${err.message}`;
    el.className = "err";
  }
});
"##;

const SELFTEST_WEB_MJS: &str = r#"import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const ZPAK_MAGIC = Buffer.from([0x5a, 0x50, 0x41, 0x4b, 0x00, 0x01, 0x00, 0x00]);
const ZPAK_FOOTER_MAGIC = Buffer.from("ZULVOXPK", "ascii");
const ZPAK_FOOTER_LEN = 24;

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

const errors = [];
let wasmValid = false;
let pakValid = false;
let bundleValid = false;
let entryCount = 0;
let archiveSha256 = "";
const wasmExports = {};

try {
  const wasmPath = path.join(here, "zulvox_core.wasm");
  const wasmBytes = fs.readFileSync(wasmPath);
  if (!WebAssembly.validate(wasmBytes)) {
    errors.push("WebAssembly.validate returned false for zulvox_core.wasm");
  } else {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const ex = instance.exports;
    wasmExports.version = ex.version();
    wasmExports.stepAccumulator = ex.step_accumulator(0, 32, 16);
    wasmExports.stepAccumulatorCap = ex.step_accumulator(0, 500, 16);
    wasmExports.stepAccumulatorZeroFixed = ex.step_accumulator(0, 16, 0);
    wasmExports.fnv1aStep = ex.fnv1a_step(0x811c9dc5 | 0, 0x41);
    wasmExports.clampLow = ex.clamp_unit(-0.5);
    wasmExports.clampMid = ex.clamp_unit(0.25);
    wasmExports.clampHigh = ex.clamp_unit(2.0);

    const expectedFnv = Math.imul((0x811c9dc5 | 0) ^ 0x41, 16777619) | 0;
    if (wasmExports.version !== 800) errors.push(`version() expected 800, got ${wasmExports.version}`);
    if (wasmExports.stepAccumulator !== 2) errors.push(`step_accumulator(0,32,16) expected 2, got ${wasmExports.stepAccumulator}`);
    if (wasmExports.stepAccumulatorCap !== 8) errors.push(`step_accumulator(0,500,16) expected 8, got ${wasmExports.stepAccumulatorCap}`);
    if (wasmExports.stepAccumulatorZeroFixed !== 0) errors.push(`step_accumulator(0,16,0) expected 0, got ${wasmExports.stepAccumulatorZeroFixed}`);
    if ((wasmExports.fnv1aStep | 0) !== expectedFnv) errors.push(`fnv1a_step mismatch: expected ${expectedFnv}, got ${wasmExports.fnv1aStep}`);
    if (wasmExports.clampLow !== 0) errors.push(`clamp_unit(-0.5) expected 0, got ${wasmExports.clampLow}`);
    if (wasmExports.clampMid !== 0.25) errors.push(`clamp_unit(0.25) expected 0.25, got ${wasmExports.clampMid}`);
    if (wasmExports.clampHigh !== 1) errors.push(`clamp_unit(2.0) expected 1, got ${wasmExports.clampHigh}`);

    wasmValid = errors.length === 0;
  }
} catch (err) {
  errors.push(`wasm error: ${err.message}`);
}

try {
  const pakPath = path.join(here, "game.zpak");
  const buf = fs.readFileSync(pakPath);
  const pakErrorsStart = errors.length;
  if (buf.length < 16 + ZPAK_FOOTER_LEN) {
    errors.push("game.zpak too small");
  } else {
    const footerOffset = buf.length - ZPAK_FOOTER_LEN;
    const footerMagic = buf.subarray(footerOffset + 16, footerOffset + 24);
    if (!footerMagic.equals(ZPAK_FOOTER_MAGIC)) {
      errors.push("invalid ZULVOXPK footer magic");
    }
    const startOffset = Number(buf.readBigUInt64LE(footerOffset));
    const pakLen = Number(buf.readBigUInt64LE(footerOffset + 8));
    if (startOffset !== 0) errors.push(`expected standalone start offset 0, got ${startOffset}`);
    if (pakLen !== buf.length) errors.push(`expected pakByteLen ${buf.length}, got ${pakLen}`);
    if (!buf.subarray(0, 8).equals(ZPAK_MAGIC)) errors.push("invalid ZPAK header magic");

    const manifestLen = Number(buf.readBigUInt64LE(8));
    const payloadStart = 16 + manifestLen;
    const payloadEnd = footerOffset;
    if (payloadStart > payloadEnd) {
      errors.push("manifest exceeds game.zpak bounds");
    } else {
      const manifest = JSON.parse(buf.subarray(16, payloadStart).toString("utf8"));
      const payload = buf.subarray(payloadStart, payloadEnd);
      entryCount = manifest.entryCount ?? 0;
      archiveSha256 = manifest.archiveSha256 ?? "";
      if (manifest.formatVersion !== 1) errors.push(`unexpected formatVersion ${manifest.formatVersion}`);
      if (manifest.entryCount !== manifest.entries.length) errors.push("entryCount mismatch");
      if (manifest.totalPayloadBytes !== payload.length) errors.push("totalPayloadBytes mismatch");

      let cursor = 0;
      for (const entry of manifest.entries) {
        if (entry.offset !== cursor) errors.push(`entry ${entry.path} offset mismatch`);
        const end = entry.offset + entry.size;
        if (end > payload.length) {
          errors.push(`entry ${entry.path} out of bounds`);
          continue;
        }
        const entrySha = sha256Hex(payload.subarray(entry.offset, end));
        if (entrySha !== entry.sha256) errors.push(`entry ${entry.path} sha256 mismatch`);
        cursor = end;
      }
      if (cursor !== payload.length) errors.push("unindexed trailing payload bytes");
      const actualArchiveSha = sha256Hex(payload);
      if (actualArchiveSha !== manifest.archiveSha256) errors.push("archiveSha256 mismatch");
    }
  }
  pakValid = errors.length === pakErrorsStart;
} catch (err) {
  errors.push(`pak error: ${err.message}`);
}

try {
  const bundlePath = path.join(here, "game.bundle.json");
  const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));
  const bundleErrorsStart = errors.length;
  if (!bundle.manifest || !bundle.startupScene || !bundle.startupSceneJson) {
    errors.push("game.bundle.json missing manifest, startupScene, or startupSceneJson");
  }
  if (!Array.isArray(bundle.startupSceneJson?.entities)) {
    errors.push("startupSceneJson missing entities array");
  }
  for (const rel of bundle.assets ?? []) {
    const assetPath = path.join(here, rel);
    if (!fs.existsSync(assetPath)) {
      errors.push(`missing bundled asset on disk: ${rel}`);
    }
  }
  bundleValid = errors.length === bundleErrorsStart;
} catch (err) {
  errors.push(`bundle error: ${err.message}`);
}

const ok = wasmValid && pakValid && bundleValid && errors.length === 0;
console.log(JSON.stringify({
  ok,
  wasmValid,
  pakValid,
  bundleValid,
  entryCount,
  archiveSha256,
  wasmExports,
  errors,
}, null, 2));
process.exit(ok ? 0 : 1);
"#;
