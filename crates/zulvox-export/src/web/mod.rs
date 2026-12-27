//! WebGPU / WebGL2 / Canvas2D Web & WASM exporter (`--target web`) for Zulvox `v2.5.0`.
//!
//! Emits a self-contained browser bundle containing:
//! - `game.zpak` (deterministic archive)
//! - `game.bundle.json` (parsed manifest, scenes, prefabs, strings, shaders, selftests, assets, distribution, SRI)
//! - `assets/**` (copied project assets including `.glb`, audio, textures, WGSL)
//! - `zulvox_core.wasm` (hand-encoded, spec-valid WebAssembly 1.0 module with 8 exports)
//! - `package.json`, `sri-manifest.json` (W3C SHA-384 Subresource Integrity hashes)
//! - `index.html`, `styles.css`, `zulvox-meshes.js`, `zulvox-shaders.js`, `zulvox-gpu.js`, `zulvox-web.js`
//! - `selftest-web.mjs` (Node.js ESM verification harness)

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use base64::Engine as _;
use serde_json::{Value, json};
use sha2::{Digest, Sha384};
use zulvox_contract::parse_manifest_json;

use crate::ExportError;
use crate::pak::PakManifest;

const WASM_VALTYPE_I32: u8 = 0x7F;
const WASM_VALTYPE_F32: u8 = 0x7D;
const WASM_FUNC_TYPE: u8 = 0x60;

const SEC_TYPE: u8 = 1;
const SEC_FUNCTION: u8 = 3;
const SEC_EXPORT: u8 = 7;
const SEC_CODE: u8 = 10;

pub const PBR_WGSL: &str = include_str!("assets/pbr.wgsl");
pub const SHADOW_WGSL: &str = include_str!("assets/shadow.wgsl");
pub const SKY_WGSL: &str = include_str!("assets/sky.wgsl");
const STYLES_CSS: &str = include_str!("assets/styles.css");
const ZULVOX_MESHES_JS: &str = include_str!("assets/zulvox-meshes.js");
const ZULVOX_GPU_JS: &str = include_str!("assets/zulvox-gpu.js");
const ZULVOX_SIM_WEB_JS: &str = include_str!("assets/zulvox-sim-web.js");
const ZULVOX_UI_WEB_JS: &str = include_str!("assets/zulvox-ui-web.js");
const ZULVOX_WEB_JS: &str = include_str!("assets/zulvox-web.js");
const SELFTEST_WEB_MJS: &str = include_str!("assets/selftest-web.mjs");

/// Returns the exact WebGPU WGSL shaders emitted into every Web export bundle.
pub fn webgpu_wgsl_shaders() -> [(&'static str, &'static str); 3] {
    [
        ("pbr.wgsl", PBR_WGSL),
        ("shadow.wgsl", SHADOW_WGSL),
        ("sky.wgsl", SKY_WGSL),
    ]
}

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
    fn_buf.push(0x0B); // end
    encode_uleb128(fn_buf.len() as u32, code_vec);
    code_vec.extend_from_slice(&fn_buf);
}

/// Hand-encodes a deterministic, spec-valid WebAssembly 1.0 module exporting:
/// - `version() -> i32` (`800` preserved for M8 backwards compatibility)
/// - `step_accumulator(accum_ms: f32, dt_ms: f32, fixed_ms: f32) -> i32`
/// - `fnv1a_step(hash: i32, byte: i32) -> i32`
/// - `clamp_unit(v: f32) -> f32`
/// - `api_version() -> i32` (`3400` for `v3.4.0`)
/// - `pbr_schlick_fresnel(cos_theta: f32, f0: f32) -> f32`
/// - `aces_tonemap_channel(x: f32) -> f32`
/// - `physics_integrate_y(y: f32, vy: f32, gravity: f32, dt: f32) -> f32`
pub fn build_zulvox_core_wasm() -> Vec<u8> {
    let mut wasm = Vec::new();
    wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // Type section (6 unique signatures shared across 8 functions).
    let mut type_sec = Vec::new();
    encode_uleb128(6, &mut type_sec);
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
    // type 4: (f32, f32) -> f32
    type_sec.extend_from_slice(&[
        WASM_FUNC_TYPE,
        2,
        WASM_VALTYPE_F32,
        WASM_VALTYPE_F32,
        1,
        WASM_VALTYPE_F32,
    ]);
    // type 5: (f32, f32, f32, f32) -> f32
    type_sec.extend_from_slice(&[
        WASM_FUNC_TYPE,
        4,
        WASM_VALTYPE_F32,
        WASM_VALTYPE_F32,
        WASM_VALTYPE_F32,
        WASM_VALTYPE_F32,
        1,
        WASM_VALTYPE_F32,
    ]);
    push_section(&mut wasm, SEC_TYPE, &type_sec);

    // Function section (8 functions).
    let mut func_sec = Vec::new();
    encode_uleb128(8, &mut func_sec);
    func_sec.extend_from_slice(&[0, 1, 2, 3, 0, 4, 3, 5]);
    push_section(&mut wasm, SEC_FUNCTION, &func_sec);

    // Export section (8 exports).
    let mut export_sec = Vec::new();
    encode_uleb128(8, &mut export_sec);
    for (idx, name) in [
        "version",
        "step_accumulator",
        "fnv1a_step",
        "clamp_unit",
        "api_version",
        "pbr_schlick_fresnel",
        "aces_tonemap_channel",
        "physics_integrate_y",
    ]
    .iter()
    .enumerate()
    {
        encode_name(name, &mut export_sec);
        export_sec.push(0x00);
        encode_uleb128(idx as u32, &mut export_sec);
    }
    push_section(&mut wasm, SEC_EXPORT, &export_sec);

    // Code section (8 bodies).
    let mut code_sec = Vec::new();
    encode_uleb128(8, &mut code_sec);

    // func 0: version() -> 800
    let mut body_version = Vec::new();
    body_version.push(0x41);
    encode_sleb128(800, &mut body_version);
    push_func_body(&mut code_sec, &[], &body_version);

    // func 1: step_accumulator(accum_ms, dt_ms, fixed_ms) -> i32
    let mut body_step = Vec::new();
    body_step.extend_from_slice(&[0x20, 2, 0x43]);
    body_step.extend_from_slice(&0.0f32.to_le_bytes());
    body_step.push(0x5E); // f32.gt
    body_step.extend_from_slice(&[0x04, WASM_VALTYPE_I32]);
    body_step.extend_from_slice(&[0x20, 0, 0x20, 1, 0x92, 0x20, 2, 0x43]);
    body_step.extend_from_slice(&1.0f32.to_le_bytes());
    body_step.extend_from_slice(&[0x97, 0x95, 0x8E, 0x21, 3]);
    body_step.extend_from_slice(&[0x20, 3, 0x43]);
    body_step.extend_from_slice(&8.0f32.to_le_bytes());
    body_step.push(0x60);
    body_step.extend_from_slice(&[0x04, WASM_VALTYPE_I32, 0x41, 8, 0x05]);
    body_step.extend_from_slice(&[0x20, 3, 0x43]);
    body_step.extend_from_slice(&0.0f32.to_le_bytes());
    body_step.push(0x60);
    body_step.extend_from_slice(&[0x04, WASM_VALTYPE_I32, 0x20, 3, 0xA8, 0x05, 0x41, 0, 0x0B]);
    body_step.extend_from_slice(&[0x0B, 0x05, 0x41, 0, 0x0B]);
    push_func_body(&mut code_sec, &[(1, WASM_VALTYPE_F32)], &body_step);

    // func 2: fnv1a_step(hash, byte) -> i32
    let mut body_fnv = Vec::new();
    body_fnv.extend_from_slice(&[0x20, 0, 0x20, 1, 0x41]);
    encode_sleb128(0xFF, &mut body_fnv);
    body_fnv.extend_from_slice(&[0x71, 0x73, 0x41]);
    encode_sleb128(16_777_619, &mut body_fnv);
    body_fnv.push(0x6C);
    push_func_body(&mut code_sec, &[], &body_fnv);

    // func 3: clamp_unit(v) -> f32
    let mut body_clamp = Vec::new();
    body_clamp.extend_from_slice(&[0x20, 0, 0x43]);
    body_clamp.extend_from_slice(&0.0f32.to_le_bytes());
    body_clamp.push(0x97);
    body_clamp.push(0x43);
    body_clamp.extend_from_slice(&1.0f32.to_le_bytes());
    body_clamp.push(0x96);
    push_func_body(&mut code_sec, &[], &body_clamp);

    // func 4: api_version() -> 3400
    let mut body_api = Vec::new();
    body_api.push(0x41);
    encode_sleb128(3400, &mut body_api);
    push_func_body(&mut code_sec, &[], &body_api);

    // func 5: pbr_schlick_fresnel(cos_theta: f32, f0: f32) -> f32
    // local 2 = t, local 3 = t2
    // t = clamp(1.0 - cos_theta, 0.0, 1.0); t2 = t * t; return f0 + (1.0 - f0) * (t2 * t2 * t)
    let mut body_fresnel = Vec::new();
    body_fresnel.push(0x43);
    body_fresnel.extend_from_slice(&1.0f32.to_le_bytes());
    body_fresnel.extend_from_slice(&[0x20, 0, 0x93, 0x43]);
    body_fresnel.extend_from_slice(&0.0f32.to_le_bytes());
    body_fresnel.extend_from_slice(&[0x97, 0x43]);
    body_fresnel.extend_from_slice(&1.0f32.to_le_bytes());
    body_fresnel.extend_from_slice(&[0x96, 0x21, 2]); // local.set 2 (t)
    body_fresnel.extend_from_slice(&[0x20, 2, 0x20, 2, 0x94, 0x21, 3]); // local.set 3 (t2)
    body_fresnel.extend_from_slice(&[0x20, 1, 0x43]);
    body_fresnel.extend_from_slice(&1.0f32.to_le_bytes());
    body_fresnel.extend_from_slice(&[0x20, 1, 0x93]); // (1.0 - f0)
    body_fresnel.extend_from_slice(&[0x20, 3, 0x20, 3, 0x94, 0x20, 2, 0x94]); // t2 * t2 * t
    body_fresnel.extend_from_slice(&[0x94, 0x92]); // * then + f0
    push_func_body(&mut code_sec, &[(2, WASM_VALTYPE_F32)], &body_fresnel);

    // func 6: aces_tonemap_channel(x: f32) -> f32
    // local 1 = c = max(x, 0.0)
    // clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0)
    let mut body_aces = Vec::new();
    body_aces.extend_from_slice(&[0x20, 0, 0x43]);
    body_aces.extend_from_slice(&0.0f32.to_le_bytes());
    body_aces.extend_from_slice(&[0x97, 0x21, 1]); // c
    // numerator
    body_aces.extend_from_slice(&[0x20, 1, 0x43]);
    body_aces.extend_from_slice(&2.51f32.to_le_bytes());
    body_aces.extend_from_slice(&[0x20, 1, 0x94, 0x43]);
    body_aces.extend_from_slice(&0.03f32.to_le_bytes());
    body_aces.extend_from_slice(&[0x92, 0x94]);
    // denominator
    body_aces.extend_from_slice(&[0x20, 1, 0x43]);
    body_aces.extend_from_slice(&2.43f32.to_le_bytes());
    body_aces.extend_from_slice(&[0x20, 1, 0x94, 0x43]);
    body_aces.extend_from_slice(&0.59f32.to_le_bytes());
    body_aces.extend_from_slice(&[0x92, 0x94, 0x43]);
    body_aces.extend_from_slice(&0.14f32.to_le_bytes());
    body_aces.push(0x92);
    // divide + clamp [0, 1]
    body_aces.extend_from_slice(&[0x95, 0x43]);
    body_aces.extend_from_slice(&0.0f32.to_le_bytes());
    body_aces.extend_from_slice(&[0x97, 0x43]);
    body_aces.extend_from_slice(&1.0f32.to_le_bytes());
    body_aces.push(0x96);
    push_func_body(&mut code_sec, &[(1, WASM_VALTYPE_F32)], &body_aces);

    // func 7: physics_integrate_y(y, vy, gravity, dt) -> f32
    // y + (vy + gravity * dt) * dt
    let mut body_phys = Vec::new();
    body_phys.extend_from_slice(&[
        0x20, 0, // y
        0x20, 1, // vy
        0x20, 2, // gravity
        0x20, 3,    // dt
        0x94, // gravity * dt
        0x92, // vy + gravity * dt
        0x20, 3,    // dt
        0x94, // (...) * dt
        0x92, // y + (...)
    ]);
    push_func_body(&mut code_sec, &[], &body_phys);

    push_section(&mut wasm, SEC_CODE, &code_sec);
    wasm
}

fn sha384_sri(bytes: &[u8]) -> String {
    let digest = Sha384::digest(bytes);
    format!(
        "sha384-{}",
        base64::engine::general_purpose::STANDARD.encode(digest)
    )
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

fn load_compiled_scripts(root: &Path) -> Result<BTreeMap<String, String>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("scripts"), &mut rels)?;
    rels.sort();
    let mut map = BTreeMap::new();
    for rel in rels {
        if !rel.ends_with(".ts") || rel.ends_with(".d.ts") {
            continue;
        }
        let src = fs::read_to_string(root.join(&rel))?;
        match zulvox_script::transpile_ts(&rel, &src) {
            Ok(out) => {
                map.insert(rel, out.js_code);
            }
            Err(err) => {
                return Err(ExportError::PreflightFailed(format!(
                    "failed to transpile script '{rel}' for web export: {err:?}"
                )));
            }
        }
    }
    Ok(map)
}

fn load_sequences_map(
    root: &Path,
    startup_scene_json: &Value,
) -> Result<BTreeMap<String, Value>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut by_path = BTreeMap::new();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.ends_with(".seq.json") {
            let raw = fs::read_to_string(root.join(&rel))?;
            let val: Value = serde_json::from_str(&raw)?;
            by_path.insert(rel.clone(), val.clone());
            map.insert(rel, val);
        }
    }
    if let Some(assets) = startup_scene_json.get("assets").and_then(Value::as_object) {
        for (key, decl) in assets {
            if let Some(p) = decl.get("path").and_then(Value::as_str)
                && let Some(seq_val) = by_path.get(&p.replace('\\', "/"))
            {
                map.insert(key.clone(), seq_val.clone());
            }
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

fn load_materials_map(
    root: &Path,
    startup_scene_json: &Value,
) -> Result<BTreeMap<String, Value>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut by_path = BTreeMap::new();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.ends_with(".mat.json") {
            let raw = fs::read_to_string(root.join(&rel))?;
            let val: Value = serde_json::from_str(&raw)?;
            by_path.insert(rel.clone(), val.clone());
            map.insert(rel, val);
        }
    }
    if let Some(assets) = startup_scene_json.get("assets").and_then(Value::as_object) {
        for (key, decl) in assets {
            if let Some(p) = decl.get("path").and_then(Value::as_str)
                && let Some(mat_val) = by_path.get(&p.replace('\\', "/"))
            {
                map.insert(key.clone(), mat_val.clone());
            }
        }
    }
    Ok(map)
}

fn load_behaviors_map(
    root: &Path,
    startup_scene_json: &Value,
) -> Result<BTreeMap<String, Value>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut by_path = BTreeMap::new();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.ends_with(".bt.json") {
            let raw = fs::read_to_string(root.join(&rel))?;
            let val: Value = serde_json::from_str(&raw)?;
            by_path.insert(rel.clone(), val.clone());
            map.insert(rel, val);
        }
    }
    if let Some(assets) = startup_scene_json.get("assets").and_then(Value::as_object) {
        for (key, decl) in assets {
            if let Some(p) = decl.get("path").and_then(Value::as_str)
                && let Some(bt_val) = by_path.get(&p.replace('\\', "/"))
            {
                map.insert(key.clone(), bt_val.clone());
            }
        }
    }
    Ok(map)
}

fn load_spritesheets_map(
    root: &Path,
    startup_scene_json: &Value,
    scenes: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, Value>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut by_path = BTreeMap::new();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.ends_with(".spritesheet.json") {
            let raw = fs::read_to_string(root.join(&rel))?;
            let val: Value = serde_json::from_str(&raw)?;
            by_path.insert(rel.clone(), val.clone());
            map.insert(rel, val);
        }
    }
    let mut bind_assets = |scene_val: &Value| {
        if let Some(assets) = scene_val.get("assets").and_then(Value::as_object) {
            for (key, decl) in assets {
                if let Some(p) = decl.get("path").and_then(Value::as_str)
                    && let Some(val) = by_path.get(&p.replace('\\', "/"))
                {
                    map.insert(key.clone(), val.clone());
                }
            }
        }
    };
    bind_assets(startup_scene_json);
    for sv in scenes.values() {
        bind_assets(sv);
    }
    Ok(map)
}

fn load_items_map(
    root: &Path,
    startup_scene_json: &Value,
    scenes: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, Value>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut by_path = BTreeMap::new();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.ends_with(".items.json") {
            let raw = fs::read_to_string(root.join(&rel))?;
            let val: Value = serde_json::from_str(&raw)?;
            by_path.insert(rel.clone(), val.clone());
            map.insert(rel, val);
        }
    }
    let mut bind_assets = |scene_val: &Value| {
        if let Some(assets) = scene_val.get("assets").and_then(Value::as_object) {
            for (key, decl) in assets {
                if let Some(p) = decl.get("path").and_then(Value::as_str)
                    && let Some(val) = by_path.get(&p.replace('\\', "/"))
                {
                    map.insert(key.clone(), val.clone());
                }
            }
        }
    };
    bind_assets(startup_scene_json);
    for sv in scenes.values() {
        bind_assets(sv);
    }
    Ok(map)
}

fn load_luts_map(
    root: &Path,
    startup_scene_json: &Value,
    scenes: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, String>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut by_path = BTreeMap::new();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.to_ascii_lowercase().ends_with(".cube") {
            let raw = fs::read_to_string(root.join(&rel))?;
            by_path.insert(rel.clone(), raw.clone());
            map.insert(rel, raw);
        }
    }
    let mut bind_assets = |scene_val: &Value| {
        if let Some(assets) = scene_val.get("assets").and_then(Value::as_object) {
            for (key, decl) in assets {
                if let Some(p) = decl.get("path").and_then(Value::as_str)
                    && let Some(raw) = by_path.get(&p.replace('\\', "/"))
                {
                    map.insert(key.clone(), raw.clone());
                }
            }
        }
    };
    bind_assets(startup_scene_json);
    for sv in scenes.values() {
        bind_assets(sv);
    }
    Ok(map)
}

fn load_dialogues_map(
    root: &Path,
    startup_scene_json: &Value,
) -> Result<BTreeMap<String, Value>, ExportError> {
    let mut rels = Vec::new();
    collect_rel_files(root, &root.join("assets"), &mut rels)?;
    rels.sort();
    let mut by_path = BTreeMap::new();
    let mut map = BTreeMap::new();
    for rel in rels {
        if rel.ends_with(".dialogue.json") {
            let raw = fs::read_to_string(root.join(&rel))?;
            let val: Value = serde_json::from_str(&raw)?;
            by_path.insert(rel.clone(), val.clone());
            map.insert(rel, val);
        }
    }
    if let Some(assets) = startup_scene_json.get("assets").and_then(Value::as_object) {
        for (key, decl) in assets {
            if let Some(p) = decl.get("path").and_then(Value::as_str)
                && let Some(dlg_val) = by_path.get(&p.replace('\\', "/"))
            {
                map.insert(key.clone(), dlg_val.clone());
            }
        }
    }
    Ok(map)
}

fn render_shaders_js() -> Result<String, ExportError> {
    let pbr = serde_json::to_string(PBR_WGSL)?;
    let shadow = serde_json::to_string(SHADOW_WGSL)?;
    let sky = serde_json::to_string(SKY_WGSL)?;
    Ok(format!(
        "// Auto-generated from Zulvox WebGPU WGSL sources (naga-validated).\n\
export const PBR_WGSL = {pbr};\n\
export const SHADOW_WGSL = {shadow};\n\
export const SKY_WGSL = {sky};\n"
    ))
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_index_html(title: &str, sri: &BTreeMap<String, String>, use_sri: bool) -> String {
    let integrity_attr = |name: &str| {
        if use_sri && let Some(hash) = sri.get(name) {
            format!(r#" integrity="{hash}""#)
        } else {
            String::new()
        }
    };
    let css_sri = integrity_attr("styles.css");
    let js_sri = integrity_attr("zulvox-web.js");
    format!(
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="dark light" />
  <link rel="icon" href="data:," />
  <title>{title} — Zulvox Web Player</title>
  <link rel="stylesheet" href="./styles.css"{css_sri} />
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <span class="dot"></span>
        <h1 id="project-title">{title}</h1>
        <span class="badge" id="space-badge">LOADING</span>
        <span class="badge" id="gpu-badge">INIT</span>
      </div>
      <div class="controls">
        <label class="control">
          <span>Backend</span>
          <select id="backend-select">
            <option value="auto">Auto</option>
            <option value="webgpu">WebGPU</option>
            <option value="webgl2">WebGL2</option>
            <option value="canvas2d">Canvas2D</option>
          </select>
        </label>
        <label class="control">
          <span>Split</span>
          <select id="split-select">
            <option value="auto">Auto</option>
            <option value="1p">1P</option>
            <option value="2h">2H</option>
            <option value="2v">2V</option>
            <option value="4g">4G</option>
          </select>
        </label>
        <button id="shadow-toggle" type="button" class="active">Shadows: On</button>
        <button id="touch-toggle" type="button">Touch</button>
        <label class="control">
          <span>Locale</span>
          <select id="locale-select"></select>
        </label>
        <button id="audio-toggle" type="button">Audio: Off</button>
        <button id="f10-drawer-toggle" type="button">Settings [F10]</button>
        <button id="reset-btn" type="button">Reset</button>
      </div>
    </header>
    <main class="stage">
      <div class="viewport-wrap" id="viewport-wrap">
        <canvas id="viewport" width="1280" height="720"></canvas>
        <div id="ui-overlay" class="ui-overlay"></div>
        <aside id="f10-drawer" class="f10-drawer" hidden aria-label="Graphics, Audio and Debug Drawer">
          <div class="f10-drawer-head">
            <strong>Settings &amp; Debug [F10]</strong>
            <button id="f10-drawer-close" type="button">Close</button>
          </div>
          <label class="f10-row">
            <span>Render Scale</span>
            <input id="f10-render-scale" type="range" min="0.5" max="1.0" step="0.05" value="1.0" />
          </label>
          <label class="f10-row">
            <span>Master Volume</span>
            <input id="f10-master-vol" type="range" min="0.0" max="1.0" step="0.05" value="0.85" />
          </label>
          <div class="f10-row">
            <button id="f10-shadows-btn" type="button">Shadows: On</button>
            <button id="f10-pause-btn" type="button">Pause</button>
          </div>
          <div class="status-grid f10-debug">
            <span>Active Cam</span><strong id="f10-active-cam" class="mono">primary</strong>
            <span>Dialogue</span><strong id="f10-dialogue" class="mono">idle</strong>
            <span>KTX2 Tex</span><strong id="f10-ktx2" class="mono">0</strong>
            <span>Draws</span><strong id="f10-draws" class="mono">0</strong>
          </div>
        </aside>
        <div id="badge-layer"></div>
        <div id="touch-controls" class="touch-controls" aria-label="Touch Controls">
          <div class="dpad">
            <span></span><button class="touch-btn" type="button" data-touch="up">▲</button><span></span>
            <button class="touch-btn" type="button" data-touch="left">◀</button><span></span><button class="touch-btn" type="button" data-touch="right">▶</button>
            <span></span><button class="touch-btn" type="button" data-touch="down">▼</button><span></span>
          </div>
          <div class="touch-actions">
            <button class="touch-btn" type="button" data-touch="jump">JUMP</button>
          </div>
        </div>
      </div>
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
          <div class="hud-label">Renderer &amp; Runtime</div>
          <div class="status-grid">
            <span>Adapter</span><strong id="status-adapter" class="mono">-</strong>
            <span>FPS</span><strong id="stat-fps">0</strong>
            <span>Tick</span><strong id="stat-tick">0</strong>
            <span>Player</span><strong id="stat-player">-</strong>
            <span>Entities</span><strong id="stat-entities">0</strong>
            <span>Controls</span><strong>WASD / Arrows</strong>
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
      <span>Zulvox v3.4.0 WebGPU / WebGL2</span>
    </footer>
  </div>
  <script type="module" src="./zulvox-web.js"{js_sri}></script>
</body>
</html>
"#
    )
}

/// Exports a self-contained WebGPU/WebGL2/WASM bundle into `out_dir` and returns relative artifact paths.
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

    // 3. Emit WASM core + JS/CSS runtime modules + compute W3C SHA-384 SRI hashes.
    let wasm = build_zulvox_core_wasm();
    fs::write(out_dir.join("zulvox_core.wasm"), &wasm)?;
    artifacts.push("zulvox_core.wasm".to_string());

    let shaders_js = render_shaders_js()?;
    write_text(out_dir, "zulvox-shaders.js", &shaders_js, &mut artifacts)?;
    write_text(out_dir, "styles.css", STYLES_CSS, &mut artifacts)?;
    write_text(
        out_dir,
        "zulvox-meshes.js",
        ZULVOX_MESHES_JS,
        &mut artifacts,
    )?;
    write_text(out_dir, "zulvox-gpu.js", ZULVOX_GPU_JS, &mut artifacts)?;
    write_text(
        out_dir,
        "zulvox-sim-web.js",
        ZULVOX_SIM_WEB_JS,
        &mut artifacts,
    )?;
    write_text(
        out_dir,
        "zulvox-ui-web.js",
        ZULVOX_UI_WEB_JS,
        &mut artifacts,
    )?;
    write_text(out_dir, "zulvox-web.js", ZULVOX_WEB_JS, &mut artifacts)?;
    write_text(
        out_dir,
        "selftest-web.mjs",
        SELFTEST_WEB_MJS,
        &mut artifacts,
    )?;
    write_text(
        out_dir,
        "package.json",
        "{\n  \"type\": \"module\"\n}\n",
        &mut artifacts,
    )?;

    let mut sri_files = BTreeMap::new();
    sri_files.insert("styles.css".to_string(), sha384_sri(STYLES_CSS.as_bytes()));
    sri_files.insert(
        "zulvox-meshes.js".to_string(),
        sha384_sri(ZULVOX_MESHES_JS.as_bytes()),
    );
    sri_files.insert(
        "zulvox-shaders.js".to_string(),
        sha384_sri(shaders_js.as_bytes()),
    );
    sri_files.insert(
        "zulvox-gpu.js".to_string(),
        sha384_sri(ZULVOX_GPU_JS.as_bytes()),
    );
    sri_files.insert(
        "zulvox-sim-web.js".to_string(),
        sha384_sri(ZULVOX_SIM_WEB_JS.as_bytes()),
    );
    sri_files.insert(
        "zulvox-ui-web.js".to_string(),
        sha384_sri(ZULVOX_UI_WEB_JS.as_bytes()),
    );
    sri_files.insert(
        "zulvox-web.js".to_string(),
        sha384_sri(ZULVOX_WEB_JS.as_bytes()),
    );
    sri_files.insert("zulvox_core.wasm".to_string(), sha384_sri(&wasm));

    let sri_doc = json!({
        "algorithm": "sha384",
        "files": sri_files,
    });
    write_text(
        out_dir,
        "sri-manifest.json",
        &serde_json::to_string_pretty(&sri_doc)?,
        &mut artifacts,
    )?;

    // 4. game.bundle.json (includes additive v2.4.0 webParityVersion, distribution, and sri).
    let project_json_path = project_root.join("zulvox.project.json");
    let project_json: Value = if project_json_path.is_file() {
        serde_json::from_str(&fs::read_to_string(&project_json_path)?)?
    } else {
        Value::Null
    };
    let (distribution_val, use_sri) = if project_json_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&project_json_path)
            && let Ok(parsed_manifest) = parse_manifest_json(&raw)
        {
            let use_sri = parsed_manifest
                .distribution
                .as_ref()
                .and_then(|d| d.web_sri)
                .unwrap_or(true);
            let dv = serde_json::to_value(parsed_manifest.distribution)?;
            (dv, use_sri)
        } else {
            (Value::Null, true)
        }
    } else {
        (Value::Null, true)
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
    let compiled_scripts = load_compiled_scripts(project_root)?;
    let sequences = load_sequences_map(project_root, &startup_scene_json)?;
    let materials = load_materials_map(project_root, &startup_scene_json)?;
    let behaviors = load_behaviors_map(project_root, &startup_scene_json)?;
    let dialogues = load_dialogues_map(project_root, &startup_scene_json)?;
    let spritesheets = load_spritesheets_map(project_root, &startup_scene_json, &scenes)?;
    let items = load_items_map(project_root, &startup_scene_json, &scenes)?;
    let luts = load_luts_map(project_root, &startup_scene_json, &scenes)?;

    let bundle = json!({
        "formatVersion": 1,
        "webParityVersion": "3.4.0",
        "manifest": pak_manifest,
        "project": project_json,
        "distribution": distribution_val,
        "sri": sri_files,
        "startupScene": startup_scene,
        "startupSceneJson": startup_scene_json,
        "scenes": scenes,
        "prefabs": prefabs,
        "strings": strings,
        "shaders": shaders,
        "compiledScripts": compiled_scripts,
        "sequences": sequences,
        "materials": materials,
        "behaviors": behaviors,
        "dialogues": dialogues,
        "spritesheets": spritesheets,
        "items": items,
        "luts": luts,
        "selftests": selftests,
        "assets": asset_rels,
    });
    let bundle_bytes = serde_json::to_vec_pretty(&bundle)?;
    fs::write(out_dir.join("game.bundle.json"), bundle_bytes)?;
    artifacts.push("game.bundle.json".to_string());

    // 5. index.html
    let title = html_escape(&pak_manifest.project_name);
    write_text(
        out_dir,
        "index.html",
        &render_index_html(&title, &sri_files, use_sri),
        &mut artifacts,
    )?;

    artifacts.sort();
    Ok(artifacts)
}
