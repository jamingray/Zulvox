//! Unified external asset import bridge for `.glb`/`.gltf`, `.obj`+`.mtl` (native),
//! `.fbx`/`.blend` (via Blender/Assimp/FBX2glTF when installed), `.wav`/`.ogg`/`.mp3`,
//! and `.png`/`.jpg`/`.jpeg`/`.hdr`.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use zulvox_audio::inspect_audio_file;
use zulvox_contract::{AssetDecl, AssetKind};
use zulvox_procgen::{
    FbxImportOptions, ObjImportOptions, convert_fbx_file_to_glb, convert_obj_file_to_glb,
    fbx::{FbxFeatureProbe, probe_fbx_features},
};

use crate::{
    StagedTransaction, StagedWrite, Workspace, WorkspaceError, WriteOptions, normalize_rel_path,
};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION_2: u32 = 2;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const MAX_SNIPPET_BYTES: usize = 512;
const MIN_IMPORT_TIMEOUT_S: u64 = 5;
const MAX_IMPORT_TIMEOUT_S: u64 = 300;
const DEFAULT_IMPORT_TIMEOUT_S: u64 = 120;

const BLENDER_IMPORT_SCRIPT: &str = r#"
import sys
import os
import bpy
from mathutils import Vector

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    opts = {
        "mode": "blend",
        "src": "",
        "out": "",
        "scale": 1.0,
        "ground": 0,
        "center": 0,
    }
    i = 0
    while i < len(argv):
        key = argv[i]
        if key == "--mode" and i + 1 < len(argv):
            opts["mode"] = argv[i + 1]
            i += 2
        elif key == "--src" and i + 1 < len(argv):
            opts["src"] = argv[i + 1]
            i += 2
        elif key == "--out" and i + 1 < len(argv):
            opts["out"] = argv[i + 1]
            i += 2
        elif key == "--scale" and i + 1 < len(argv):
            opts["scale"] = float(argv[i + 1])
            i += 2
        elif key == "--ground" and i + 1 < len(argv):
            opts["ground"] = int(argv[i + 1])
            i += 2
        elif key == "--center" and i + 1 < len(argv):
            opts["center"] = int(argv[i + 1])
            i += 2
        else:
            i += 1
    return opts

def main():
    opts = parse_args()
    mode = opts["mode"]
    src = opts["src"]
    out = opts["out"]
    if not out:
        raise RuntimeError("missing --out path")

    if mode == "fbx":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if hasattr(bpy.ops.wm, "fbx_import"):
            bpy.ops.wm.fbx_import(filepath=src)
        else:
            bpy.ops.import_scene.fbx(filepath=src)
    elif mode == "obj":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=src)
        else:
            bpy.ops.import_scene.obj(filepath=src)
    elif mode != "blend":
        raise RuntimeError(f"unsupported blender import mode: {mode}")

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("source scene contains no mesh objects to export")

    roots = [
        obj for obj in bpy.context.scene.objects
        if obj.parent is None and obj.type in ("MESH", "ARMATURE", "EMPTY")
    ]
    scale = opts["scale"]
    if abs(scale - 1.0) > 1e-6:
        for obj in roots:
            obj.scale = (obj.scale[0] * scale, obj.scale[1] * scale, obj.scale[2] * scale)
        bpy.context.view_layer.update()

    if opts["center"] == 1 or opts["ground"] == 1:
        xs, ys, zs = [], [], []
        for obj in meshes:
            for corner in obj.bound_box:
                wc = obj.matrix_world @ Vector(corner)
                xs.append(wc.x)
                ys.append(wc.y)
                zs.append(wc.z)
        if xs:
            dx = -0.5 * (min(xs) + max(xs)) if opts["center"] == 1 else 0.0
            dy = -0.5 * (min(ys) + max(ys)) if opts["center"] == 1 else 0.0
            dz = -min(zs) if opts["ground"] == 1 else 0.0
            for obj in roots:
                obj.location = (obj.location[0] + dx, obj.location[1] + dy, obj.location[2] + dz)
            bpy.context.view_layer.update()

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type in ("MESH", "ARMATURE"):
            obj.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=out,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_materials="EXPORT",
        export_animations=True,
    )

main()
"#;

/// Selects which converter backend to use when importing external mesh formats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImportBackend {
    #[default]
    Auto,
    Native,
    Blender,
    Assimp,
    Fbx2Gltf,
}

impl ImportBackend {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "native" => Some(Self::Native),
            "blender" => Some(Self::Blender),
            "assimp" => Some(Self::Assimp),
            "fbx2gltf" | "fbx2_gltf" => Some(Self::Fbx2Gltf),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Native => "native",
            Self::Blender => "blender",
            Self::Assimp => "assimp",
            Self::Fbx2Gltf => "fbx2gltf",
        }
    }
}

/// Availability details for a single optional external converter binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalToolInfo {
    pub available: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

/// Discovery report for built-in and optional external asset import tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportToolsStatus {
    pub native_mesh_formats: Vec<String>,
    pub native_audio_formats: Vec<String>,
    pub native_texture_formats: Vec<String>,
    pub bridge_mesh_formats: Vec<String>,
    pub blender: ExternalToolInfo,
    pub assimp: ExternalToolInfo,
    pub fbx2gltf: ExternalToolInfo,
}

/// Options controlling `Workspace::import_asset`.
#[derive(Debug, Clone)]
pub struct ImportAssetOptions {
    pub source_path: PathBuf,
    pub out_path: Option<String>,
    pub backend: ImportBackend,
    pub scale: f32,
    pub ground_y: bool,
    pub center_xz: bool,
    pub register_asset_key: Option<String>,
    pub scene_rel: Option<String>,
    pub timeout_s: u64,
}

impl Default for ImportAssetOptions {
    fn default() -> Self {
        Self {
            source_path: PathBuf::new(),
            out_path: None,
            backend: ImportBackend::Auto,
            scale: 1.0,
            ground_y: false,
            center_xz: false,
            register_asset_key: None,
            scene_rel: None,
            timeout_s: DEFAULT_IMPORT_TIMEOUT_S,
        }
    }
}

/// Feature preservation flags recorded by [`ImportFidelityReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreservedFeatures {
    pub skinning: bool,
    pub morph_targets: bool,
    pub cubic_curves: bool,
    pub materials: bool,
    pub tangents: bool,
    pub external_files: bool,
    pub unit_scale_m: f32,
    pub handedness: String,
}

impl Default for PreservedFeatures {
    fn default() -> Self {
        Self {
            skinning: true,
            morph_targets: true,
            cubic_curves: true,
            materials: true,
            tangents: true,
            external_files: true,
            unit_scale_m: 1.0,
            handedness: "right-handed".to_string(),
        }
    }
}

/// Source or output asset structural counts compared during import validation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssetFeatureCounts {
    pub meshes: usize,
    pub joints: usize,
    pub animations: usize,
    pub morph_targets: usize,
    pub materials: usize,
    pub external_refs: usize,
    pub cubic_curves: usize,
    pub tangents: usize,
}

/// Structured fidelity and loss-detection report produced during asset import (`G5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportFidelityReport {
    pub source_format: String,
    pub importer_used: String,
    pub warnings: Vec<String>,
    pub unsupported_features: Vec<String>,
    pub preserved: PreservedFeatures,
    pub source_counts: AssetFeatureCounts,
    pub output_counts: AssetFeatureCounts,
}

/// End-to-end import provenance linking source input, chosen backend, output artifact, and fidelity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportProvenance {
    pub source_path: String,
    pub source_format: String,
    pub source_sha256: String,
    pub importer_used: String,
    pub out_path: String,
    pub output_sha256: String,
    pub fidelity: ImportFidelityReport,
}

/// Outcome returned by `Workspace::import_asset`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportAssetResult {
    pub ok: bool,
    pub kind: AssetKind,
    pub source_format: String,
    pub backend_used: String,
    pub out_path: String,
    pub sha256: String,
    pub bytes: u64,
    pub registered_key: Option<String>,
    pub revision: String,
    pub details: serde_json::Value,
}

fn configure_no_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
}

fn truncate_snippet(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    let trimmed = text.trim();
    if trimmed.len() <= MAX_SNIPPET_BYTES {
        return trimmed.to_string();
    }
    let mut end = MAX_SNIPPET_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &trimmed[..end])
}

fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    label: &str,
) -> Result<(Vec<u8>, Vec<u8>), WorkspaceError> {
    configure_no_window(cmd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| WorkspaceError::ImportFailed(format!("failed to spawn {label}: {e}")))?;

    let stdout_handle = child.stdout.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_handle.map(|h| h.join());
                    let _ = stderr_handle.map(|h| h.join());
                    return Err(WorkspaceError::ImportFailed(format!(
                        "{label} timed out after {}s",
                        timeout.as_secs()
                    )));
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(WorkspaceError::ImportFailed(format!(
                    "failed waiting on {label}: {e}"
                )));
            }
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        let err_s = truncate_snippet(&stderr_bytes);
        let out_s = truncate_snippet(&stdout_bytes);
        let detail = if !err_s.is_empty() {
            err_s
        } else if !out_s.is_empty() {
            out_s
        } else {
            format!("exited with status {status}")
        };
        return Err(WorkspaceError::ImportFailed(format!(
            "{label} failed: {detail}"
        )));
    }
    Ok((stdout_bytes, stderr_bytes))
}

fn find_on_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
            #[cfg(target_os = "windows")]
            {
                let exe = dir.join(format!("{name}.exe"));
                if exe.is_file() {
                    return Some(exe);
                }
            }
        }
    }
    None
}

fn find_blender_candidates() -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(env_bin) = std::env::var("ZULVOX_BLENDER_BIN") {
        let p = PathBuf::from(env_bin.trim());
        if p.is_file() {
            cands.push(p);
        }
    }
    if let Some(p) = find_on_path(&["blender"]) {
        cands.push(p);
    }
    #[cfg(target_os = "windows")]
    {
        let mut discovered = Vec::new();
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let base = PathBuf::from(local).join("Programs").join("Blender");
            if let Ok(entries) = fs::read_dir(base) {
                for entry in entries.flatten() {
                    let exe = entry.path().join("blender.exe");
                    if exe.is_file() {
                        discovered.push(exe);
                    }
                }
            }
        }
        let pf = PathBuf::from(r"C:\Program Files\Blender Foundation");
        if let Ok(entries) = fs::read_dir(pf) {
            for entry in entries.flatten() {
                let exe = entry.path().join("blender.exe");
                if exe.is_file() {
                    discovered.push(exe);
                }
            }
        }
        discovered.sort();
        discovered.reverse();
        cands.extend(discovered);
    }
    cands
}

fn probe_tool(candidates: Vec<PathBuf>, version_arg: &str) -> ExternalToolInfo {
    for bin in candidates {
        let mut cmd = Command::new(&bin);
        cmd.arg(version_arg);
        if let Ok((stdout, stderr)) =
            run_command_with_timeout(&mut cmd, Duration::from_secs(5), "tool probe")
        {
            let first = String::from_utf8_lossy(&stdout)
                .lines()
                .chain(String::from_utf8_lossy(&stderr).lines())
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(ToOwned::to_owned);
            return ExternalToolInfo {
                available: true,
                path: Some(bin.display().to_string()),
                version: first,
            };
        }
    }
    ExternalToolInfo {
        available: false,
        path: None,
        version: None,
    }
}

/// Probes native formats and optional external converters (`Blender`, `Assimp`, `FBX2glTF`).
pub fn probe_import_tools() -> ImportToolsStatus {
    let blender = probe_tool(find_blender_candidates(), "--version");

    let mut assimp_cands = Vec::new();
    if let Ok(env_bin) = std::env::var("ZULVOX_ASSIMP_BIN") {
        let p = PathBuf::from(env_bin.trim());
        if p.is_file() {
            assimp_cands.push(p);
        }
    }
    if let Some(p) = find_on_path(&["assimp"]) {
        assimp_cands.push(p);
    }
    let assimp = probe_tool(assimp_cands, "version");

    let mut fbx2gltf_cands = Vec::new();
    if let Ok(env_bin) = std::env::var("ZULVOX_FBX2GLTF_BIN") {
        let p = PathBuf::from(env_bin.trim());
        if p.is_file() {
            fbx2gltf_cands.push(p);
        }
    }
    if let Some(p) = find_on_path(&["FBX2glTF", "fbx2gltf"]) {
        fbx2gltf_cands.push(p);
    }
    let fbx2gltf = probe_tool(fbx2gltf_cands, "--version");

    ImportToolsStatus {
        native_mesh_formats: vec!["glb".into(), "gltf".into(), "obj".into(), "fbx".into()],
        native_audio_formats: vec!["wav".into(), "ogg".into(), "oga".into(), "mp3".into()],
        native_texture_formats: vec![
            "png".into(),
            "jpg".into(),
            "jpeg".into(),
            "hdr".into(),
            "ktx2".into(),
        ],
        bridge_mesh_formats: vec!["blend".into()],
        blender,
        assimp,
        fbx2gltf,
    }
}

fn validate_safe_out_path(rel_path: &str) -> Result<String, WorkspaceError> {
    let clean = normalize_rel_path(rel_path)?;
    if clean == "." || clean.ends_with('/') {
        return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
    }
    let segments: Vec<&str> = clean.split('/').collect();
    if segments.iter().any(|s| s.is_empty() || *s == "..") {
        return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
    }
    let first = segments[0];
    if first.eq_ignore_ascii_case(".zulvox") || first.eq_ignore_ascii_case(".git") {
        return Err(WorkspaceError::InvalidPath(format!(
            "refusing to import into reserved directory '{first}': {rel_path}"
        )));
    }
    Ok(clean)
}

fn inspect_glb_json(bytes: &[u8]) -> Result<serde_json::Value, WorkspaceError> {
    if bytes.len() < 20 {
        return Err(WorkspaceError::ImportFailed(
            "GLB file is shorter than 20-byte header".into(),
        ));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if magic != GLB_MAGIC || version != GLB_VERSION_2 {
        return Err(WorkspaceError::ImportFailed(
            "invalid GLB v2 header magic/version".into(),
        ));
    }
    let chunk_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let chunk_type = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    if chunk_type != GLB_CHUNK_JSON || 20 + chunk_len > bytes.len() {
        return Err(WorkspaceError::ImportFailed(
            "GLB file has missing or truncated JSON chunk".into(),
        ));
    }
    serde_json::from_slice(&bytes[20..20 + chunk_len])
        .map_err(|e| WorkspaceError::ImportFailed(format!("invalid GLB JSON chunk: {e}")))
}

fn inspect_glb_bytes(bytes: &[u8]) -> Result<serde_json::Value, WorkspaceError> {
    let doc = inspect_glb_json(bytes)?;
    Ok(summarize_gltf_json(&doc))
}

fn extract_gltf_counts(doc: &serde_json::Value) -> (AssetFeatureCounts, usize) {
    let meshes = doc["meshes"].as_array().map(|a| a.len()).unwrap_or(0);
    let materials = doc["materials"].as_array().map(|a| a.len()).unwrap_or(0);
    let animations = doc["animations"].as_array().map(|a| a.len()).unwrap_or(0);
    let joints: usize = doc["skins"]
        .as_array()
        .map(|skins| {
            skins
                .iter()
                .map(|s| s["joints"].as_array().map(|j| j.len()).unwrap_or(0))
                .sum()
        })
        .unwrap_or(0);

    let mut morph_targets = 0usize;
    let mut tangents = 0usize;
    if let Some(mesh_arr) = doc["meshes"].as_array() {
        for mesh in mesh_arr {
            if let Some(prims) = mesh["primitives"].as_array() {
                for prim in prims {
                    if let Some(targets) = prim["targets"].as_array() {
                        morph_targets += targets.len();
                    }
                    if prim["attributes"]["TANGENT"].is_number() {
                        tangents += 1;
                    }
                }
            }
        }
    }

    let mut cubic_curves = 0usize;
    let mut morph_weight_channels = 0usize;
    if let Some(anim_arr) = doc["animations"].as_array() {
        for anim in anim_arr {
            if let Some(samplers) = anim["samplers"].as_array() {
                for s in samplers {
                    if s["interpolation"].as_str() == Some("CUBICSPLINE") {
                        cubic_curves += 1;
                    }
                }
            }
            if let Some(channels) = anim["channels"].as_array() {
                for ch in channels {
                    if ch["target"]["path"].as_str() == Some("weights") {
                        morph_weight_channels += 1;
                    }
                }
            }
        }
    }
    morph_targets = morph_targets.max(morph_weight_channels);

    let mut external_refs = 0usize;
    for arr_key in ["buffers", "images"] {
        if let Some(items) = doc[arr_key].as_array() {
            for item in items {
                if let Some(uri) = item["uri"].as_str()
                    && !uri.starts_with("data:")
                {
                    external_refs += 1;
                }
            }
        }
    }

    (
        AssetFeatureCounts {
            meshes,
            joints,
            animations,
            morph_targets,
            materials,
            external_refs,
            cubic_curves,
            tangents,
        },
        morph_weight_channels,
    )
}

fn summarize_gltf_json(doc: &serde_json::Value) -> serde_json::Value {
    let meshes = doc["meshes"].as_array().map(|a| a.len()).unwrap_or(0);
    let materials = doc["materials"].as_array().map(|a| a.len()).unwrap_or(0);
    let skins = doc["skins"].as_array().map(|a| a.len()).unwrap_or(0);
    let animations = doc["animations"].as_array().map(|a| a.len()).unwrap_or(0);
    let images = doc["images"].as_array().map(|a| a.len()).unwrap_or(0);
    let (counts, morph_weight_channels) = extract_gltf_counts(doc);
    let mut has_emissive_strength = false;
    let mut max_emissive_strength = 1.0_f64;
    if let Some(mats) = doc["materials"].as_array() {
        for mat in mats {
            if let Some(s) =
                mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64()
                && s.is_finite()
                && s >= 0.0
            {
                if (s - 1.0).abs() > 1e-6 {
                    has_emissive_strength = true;
                }
                max_emissive_strength = max_emissive_strength.max(s);
            }
        }
    }
    serde_json::json!({
        "meshes": meshes,
        "materials": materials,
        "skins": skins,
        "joints": counts.joints,
        "animations": animations,
        "morphTargets": counts.morph_targets,
        "morphWeightChannels": morph_weight_channels,
        "cubicCurves": counts.cubic_curves,
        "tangents": counts.tangents,
        "embeddedTextures": images,
        "externalRefs": counts.external_refs,
        "hasEmissiveStrength": has_emissive_strength,
        "maxEmissiveStrength": max_emissive_strength,
    })
}

fn run_blender_bridge(
    blender_bin: &str,
    mode: &str,
    src: &Path,
    opts: &ImportAssetOptions,
) -> Result<(Vec<u8>, serde_json::Value), WorkspaceError> {
    let uid = Uuid::new_v4().simple();
    let script_path = std::env::temp_dir().join(format!("zulvox-blender-import-{uid}.py"));
    let out_glb = std::env::temp_dir().join(format!("zulvox-blender-out-{uid}.glb"));
    fs::write(&script_path, BLENDER_IMPORT_SCRIPT)?;

    let timeout = Duration::from_secs(
        opts.timeout_s
            .clamp(MIN_IMPORT_TIMEOUT_S, MAX_IMPORT_TIMEOUT_S),
    );
    let mut cmd = Command::new(blender_bin);
    cmd.arg("--background").arg("--factory-startup");
    if mode == "blend" {
        cmd.arg(src);
    }
    cmd.arg("--python")
        .arg(&script_path)
        .arg("--")
        .arg("--mode")
        .arg(mode)
        .arg("--src")
        .arg(src)
        .arg("--out")
        .arg(&out_glb)
        .arg("--scale")
        .arg(format!("{}", opts.scale))
        .arg("--ground")
        .arg(if opts.ground_y { "1" } else { "0" })
        .arg("--center")
        .arg(if opts.center_xz { "1" } else { "0" });

    let run_res = run_command_with_timeout(&mut cmd, timeout, "Blender import bridge");
    let _ = fs::remove_file(&script_path);
    run_res?;

    let glb_bytes = fs::read(&out_glb).map_err(|e| {
        WorkspaceError::ImportFailed(format!("Blender bridge produced no GLB output: {e}"))
    });
    let _ = fs::remove_file(&out_glb);
    let glb_bytes = glb_bytes?;
    let details = inspect_glb_bytes(&glb_bytes)?;
    Ok((glb_bytes, details))
}

fn run_assimp_bridge(
    assimp_bin: &str,
    src: &Path,
    timeout_s: u64,
) -> Result<(Vec<u8>, serde_json::Value), WorkspaceError> {
    let uid = Uuid::new_v4().simple();
    let out_glb = std::env::temp_dir().join(format!("zulvox-assimp-out-{uid}.glb"));
    let timeout = Duration::from_secs(timeout_s.clamp(MIN_IMPORT_TIMEOUT_S, MAX_IMPORT_TIMEOUT_S));
    let mut cmd = Command::new(assimp_bin);
    cmd.arg("export").arg(src).arg(&out_glb).arg("-fglb2");
    let run_res = run_command_with_timeout(&mut cmd, timeout, "Assimp import bridge");
    if let Err(e) = run_res {
        let _ = fs::remove_file(&out_glb);
        return Err(e);
    }
    let glb_bytes = fs::read(&out_glb).map_err(|e| {
        WorkspaceError::ImportFailed(format!("Assimp bridge produced no GLB output: {e}"))
    });
    let _ = fs::remove_file(&out_glb);
    let glb_bytes = glb_bytes?;
    let details = inspect_glb_bytes(&glb_bytes)?;
    Ok((glb_bytes, details))
}

fn run_fbx2gltf_bridge(
    bin: &str,
    src: &Path,
    timeout_s: u64,
) -> Result<(Vec<u8>, serde_json::Value), WorkspaceError> {
    let uid = Uuid::new_v4().simple();
    let out_base = std::env::temp_dir().join(format!("zulvox-fbx2gltf-{uid}"));
    let out_glb = out_base.with_extension("glb");
    let timeout = Duration::from_secs(timeout_s.clamp(MIN_IMPORT_TIMEOUT_S, MAX_IMPORT_TIMEOUT_S));
    let mut cmd = Command::new(bin);
    cmd.arg("--binary")
        .arg("--input")
        .arg(src)
        .arg("--output")
        .arg(&out_glb);
    let run_res = run_command_with_timeout(&mut cmd, timeout, "FBX2glTF import bridge");
    if let Err(e) = run_res {
        let _ = fs::remove_file(&out_glb);
        return Err(e);
    }
    let glb_bytes = fs::read(&out_glb)
        .map_err(|e| WorkspaceError::ImportFailed(format!("FBX2glTF produced no GLB output: {e}")));
    let _ = fs::remove_file(&out_glb);
    let glb_bytes = glb_bytes?;
    let details = inspect_glb_bytes(&glb_bytes)?;
    Ok((glb_bytes, details))
}

fn validate_texture_bytes(ext: &str, bytes: &[u8]) -> Result<serde_json::Value, WorkspaceError> {
    match ext {
        "png" => {
            if bytes.len() < 24 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
                return Err(WorkspaceError::ImportFailed("invalid PNG header".into()));
            }
            let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
            let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            Ok(serde_json::json!({ "format": "png", "width": width, "height": height }))
        }
        "jpg" | "jpeg" => {
            if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 || bytes[2] != 0xFF {
                return Err(WorkspaceError::ImportFailed("invalid JPEG header".into()));
            }
            Ok(serde_json::json!({ "format": "jpeg" }))
        }
        "hdr" => {
            let head = String::from_utf8_lossy(&bytes[..bytes.len().min(64)]);
            if !head.starts_with("#?RADIANCE") && !head.starts_with("#?RGBE") {
                return Err(WorkspaceError::ImportFailed(
                    "invalid Radiance HDR header (expected #?RADIANCE or #?RGBE)".into(),
                ));
            }
            Ok(serde_json::json!({ "format": "hdr" }))
        }
        "ktx2" => {
            const KTX2_MAGIC: [u8; 12] = [
                0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
            ];
            if bytes.len() < 80 || bytes[..12] != KTX2_MAGIC {
                return Err(WorkspaceError::ImportFailed(
                    "invalid KTX2 v2 magic header".into(),
                ));
            }
            let vk_format = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
            let width = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            let height = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
            let mip_levels = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
            Ok(serde_json::json!({
                "format": "ktx2",
                "vkFormat": vk_format,
                "width": width,
                "height": height,
                "mipLevels": mip_levels.max(1)
            }))
        }
        _ => Err(WorkspaceError::ImportFailed(format!(
            "unsupported texture format '.{ext}'"
        ))),
    }
}

struct CollectedSidecars {
    writes: Vec<(String, Vec<u8>)>,
    missing: Vec<String>,
}

fn collect_gltf_sidecars(
    gltf_src_dir: &Path,
    gltf_json: &serde_json::Value,
    out_parent_rel: &Path,
) -> Result<CollectedSidecars, WorkspaceError> {
    let mut staged = Vec::new();
    let mut missing = Vec::new();
    let mut uris = Vec::new();
    for arr_key in ["buffers", "images"] {
        if let Some(items) = gltf_json[arr_key].as_array() {
            for item in items {
                if let Some(uri) = item["uri"].as_str()
                    && !uri.starts_with("data:")
                {
                    uris.push(uri.to_string());
                }
            }
        }
    }
    for uri in uris {
        let p = Path::new(&uri);
        if p.is_absolute()
            || uri.contains(':')
            || p.components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            missing.push(uri);
            continue;
        }
        let src_file = gltf_src_dir.join(p);
        if src_file.is_file() {
            let dst_rel = out_parent_rel.join(p).to_string_lossy().replace('\\', "/");
            let clean_dst = normalize_rel_path(&dst_rel)?;
            let bytes = fs::read(&src_file)?;
            staged.push((clean_dst, bytes));
        } else {
            missing.push(uri);
        }
    }
    Ok(CollectedSidecars {
        writes: staged,
        missing,
    })
}

fn counts_from_fbx_probe(probe: &FbxFeatureProbe) -> AssetFeatureCounts {
    AssetFeatureCounts {
        meshes: probe.mesh_count,
        joints: probe.joint_count,
        animations: probe.animation_stack_count,
        morph_targets: usize::from(probe.has_blendshapes),
        materials: probe.material_count,
        external_refs: probe.texture_count,
        cubic_curves: 0,
        tangents: 0,
    }
}

fn validate_source_vs_output_fidelity(
    source_format: &str,
    importer_used: &str,
    source_counts: AssetFeatureCounts,
    output_counts: AssetFeatureCounts,
    mut preserved: PreservedFeatures,
    mut warnings: Vec<String>,
    mut unsupported_features: Vec<String>,
) -> ImportFidelityReport {
    let mut push_unsupported = |feat: &str| {
        if !unsupported_features.iter().any(|f| f == feat) {
            unsupported_features.push(feat.to_string());
        }
    };

    if source_counts.joints > 0 && output_counts.joints == 0 {
        preserved.skinning = false;
        push_unsupported("skinning");
        warnings.push(format!(
            "skinning dropped by '{importer_used}': source had {} joint(s), output has 0",
            source_counts.joints
        ));
    } else if source_counts.joints > 0 && output_counts.joints < source_counts.joints {
        warnings.push(format!(
            "joint count reduced by '{importer_used}': source {} -> output {}",
            source_counts.joints, output_counts.joints
        ));
    }

    if source_counts.animations > 0 && output_counts.animations == 0 {
        push_unsupported("animations");
        warnings.push(format!(
            "animations dropped by '{importer_used}': source had {} animation(s), output has 0",
            source_counts.animations
        ));
    } else if source_counts.animations > 0 && output_counts.animations < source_counts.animations {
        warnings.push(format!(
            "animation count reduced by '{importer_used}': source {} -> output {}",
            source_counts.animations, output_counts.animations
        ));
    }

    if source_counts.morph_targets > 0 && output_counts.morph_targets == 0 {
        preserved.morph_targets = false;
        push_unsupported("blendshapes");
        warnings.push(format!(
            "morph targets/blendshapes dropped by '{importer_used}': source had {}, output has 0",
            source_counts.morph_targets
        ));
    }

    if source_counts.materials > output_counts.materials {
        if source_counts.materials > 1 && output_counts.materials <= 1 {
            preserved.materials = false;
            push_unsupported("multiple-materials");
        }
        warnings.push(format!(
            "material count reduced by '{importer_used}': source {} -> output {}",
            source_counts.materials, output_counts.materials
        ));
    }

    if source_counts.meshes > 0 && output_counts.meshes == 0 {
        warnings.push(format!(
            "mesh count dropped by '{importer_used}': source {} -> output 0",
            source_counts.meshes
        ));
    }

    if source_counts.tangents > 0 && output_counts.tangents == 0 {
        preserved.tangents = false;
        push_unsupported("tangents");
        warnings.push("vertex tangents were not preserved in output".to_string());
    }

    ImportFidelityReport {
        source_format: source_format.to_string(),
        importer_used: importer_used.to_string(),
        warnings,
        unsupported_features,
        preserved,
        source_counts,
        output_counts,
    }
}

fn try_fbx_external_bridges(
    tools: &ImportToolsStatus,
    opts: &ImportAssetOptions,
    warnings: &mut Vec<String>,
) -> Option<(String, Vec<u8>, serde_json::Value)> {
    if let Some(ref bin) = tools.blender.path {
        match run_blender_bridge(bin, "fbx", &opts.source_path, opts) {
            Ok((bytes, details)) => return Some(("blender".to_string(), bytes, details)),
            Err(e) => warnings.push(format!("Blender FBX fallback failed: {e}")),
        }
    }
    if let Some(ref bin) = tools.assimp.path {
        match run_assimp_bridge(bin, &opts.source_path, opts.timeout_s) {
            Ok((bytes, details)) => return Some(("assimp".to_string(), bytes, details)),
            Err(e) => warnings.push(format!("Assimp FBX fallback failed: {e}")),
        }
    }
    if let Some(ref bin) = tools.fbx2gltf.path {
        match run_fbx2gltf_bridge(bin, &opts.source_path, opts.timeout_s) {
            Ok((bytes, details)) => return Some(("fbx2gltf".to_string(), bytes, details)),
            Err(e) => warnings.push(format!("FBX2glTF fallback failed: {e}")),
        }
    }
    None
}

impl Workspace {
    /// Imports an external mesh (`.glb`/`.gltf`/`.obj`/`.fbx`/`.blend`), audio (`.wav`/`.ogg`/`.mp3`),
    /// or texture (`.png`/`.jpg`/`.jpeg`/`.hdr`) into the project and commits a revision.
    pub fn import_asset(
        &mut self,
        opts: &ImportAssetOptions,
        actor: &str,
    ) -> Result<ImportAssetResult, WorkspaceError> {
        self.import_asset_with_expected(opts, actor, None)
    }

    pub fn import_asset_with_expected(
        &mut self,
        opts: &ImportAssetOptions,
        actor: &str,
        expected_revision: Option<&str>,
    ) -> Result<ImportAssetResult, WorkspaceError> {
        if !opts.source_path.is_file() {
            return Err(WorkspaceError::ImportFailed(format!(
                "source file not found: {}",
                opts.source_path.display()
            )));
        }
        if !opts.scale.is_finite() || opts.scale <= 0.0 {
            return Err(WorkspaceError::ImportFailed(format!(
                "scale must be finite and > 0, got {}",
                opts.scale
            )));
        }

        let ext = opts
            .source_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .ok_or_else(|| {
                WorkspaceError::ImportFailed(format!(
                    "source file has no extension: {}",
                    opts.source_path.display()
                ))
            })?;
        let stem = opts
            .source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("imported_asset");
        let file_name = opts
            .source_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("imported_asset");

        let source_bytes_for_hash = fs::read(&opts.source_path)?;
        let source_sha256 = hex::encode(Sha256::digest(&source_bytes_for_hash));

        let (kind, default_out, backend_used, out_bytes, details, mut fidelity): (
            AssetKind,
            String,
            String,
            Vec<u8>,
            serde_json::Value,
            ImportFidelityReport,
        ) = match ext.as_str() {
            "obj" => {
                let default_out = format!("assets/{stem}.glb");
                match opts.backend {
                    ImportBackend::Auto | ImportBackend::Native => {
                        let rep = convert_obj_file_to_glb(
                            &opts.source_path,
                            &ObjImportOptions {
                                scale: opts.scale,
                                ground_y: opts.ground_y,
                                center_xz: opts.center_xz,
                                flip_uv_v: true,
                            },
                        )
                        .map_err(|e| WorkspaceError::ImportFailed(e.to_string()))?;
                        let details = serde_json::json!({
                            "vertices": rep.vertex_count,
                            "triangles": rep.triangle_count,
                            "materials": rep.material_count,
                            "embeddedTextures": rep.embedded_textures,
                            "hasEmissiveStrength": rep.has_emissive_strength,
                            "maxEmissiveStrength": rep.max_emissive_strength,
                            "boundsMin": rep.bounds_min,
                            "boundsMax": rep.bounds_max,
                        });
                        let counts = AssetFeatureCounts {
                            meshes: 1,
                            materials: rep.material_count,
                            ..Default::default()
                        };
                        let fidelity = ImportFidelityReport {
                            source_format: "obj".to_string(),
                            importer_used: "native-obj".to_string(),
                            warnings: Vec::new(),
                            unsupported_features: Vec::new(),
                            preserved: PreservedFeatures::default(),
                            source_counts: counts.clone(),
                            output_counts: counts,
                        };
                        (
                            AssetKind::Mesh,
                            default_out,
                            "native-obj".to_string(),
                            rep.glb_bytes,
                            details,
                            fidelity,
                        )
                    }
                    ImportBackend::Blender => {
                        let tools = probe_import_tools();
                        let bin = tools.blender.path.ok_or_else(|| {
                            WorkspaceError::ImportToolMissing(
                                "Blender not found (install Blender or set ZULVOX_BLENDER_BIN)"
                                    .into(),
                            )
                        })?;
                        let (bytes, details) =
                            run_blender_bridge(&bin, "obj", &opts.source_path, opts)?;
                        let (out_counts, _) = inspect_glb_json(&bytes)
                            .map(|d| extract_gltf_counts(&d))
                            .unwrap_or_default();
                        let fidelity = ImportFidelityReport {
                            source_format: "obj".to_string(),
                            importer_used: "blender".to_string(),
                            warnings: Vec::new(),
                            unsupported_features: Vec::new(),
                            preserved: PreservedFeatures::default(),
                            source_counts: out_counts.clone(),
                            output_counts: out_counts,
                        };
                        (
                            AssetKind::Mesh,
                            default_out,
                            "blender".to_string(),
                            bytes,
                            details,
                            fidelity,
                        )
                    }
                    ImportBackend::Assimp => {
                        let tools = probe_import_tools();
                        let bin = tools.assimp.path.ok_or_else(|| {
                            WorkspaceError::ImportToolMissing(
                                "Assimp not found (install assimp or set ZULVOX_ASSIMP_BIN)".into(),
                            )
                        })?;
                        let (bytes, details) =
                            run_assimp_bridge(&bin, &opts.source_path, opts.timeout_s)?;
                        let (out_counts, _) = inspect_glb_json(&bytes)
                            .map(|d| extract_gltf_counts(&d))
                            .unwrap_or_default();
                        let fidelity = ImportFidelityReport {
                            source_format: "obj".to_string(),
                            importer_used: "assimp".to_string(),
                            warnings: Vec::new(),
                            unsupported_features: Vec::new(),
                            preserved: PreservedFeatures::default(),
                            source_counts: out_counts.clone(),
                            output_counts: out_counts,
                        };
                        (
                            AssetKind::Mesh,
                            default_out,
                            "assimp".to_string(),
                            bytes,
                            details,
                            fidelity,
                        )
                    }
                    ImportBackend::Fbx2Gltf => {
                        return Err(WorkspaceError::ImportFailed(
                            "FBX2glTF only supports .fbx inputs (use auto/native/blender/assimp for .obj)"
                                .into(),
                        ));
                    }
                }
            }
            "blend" => {
                if !matches!(opts.backend, ImportBackend::Auto | ImportBackend::Blender) {
                    return Err(WorkspaceError::ImportFailed(format!(
                        ".blend import requires backend 'auto' or 'blender', got '{}'",
                        opts.backend.as_str()
                    )));
                }
                let tools = probe_import_tools();
                let bin = tools.blender.path.ok_or_else(|| {
                    WorkspaceError::ImportToolMissing(
                        "importing .blend files requires Blender (install Blender or set ZULVOX_BLENDER_BIN)"
                            .into(),
                    )
                })?;
                let (bytes, details) = run_blender_bridge(&bin, "blend", &opts.source_path, opts)?;
                let (out_counts, _) = inspect_glb_json(&bytes)
                    .map(|d| extract_gltf_counts(&d))
                    .unwrap_or_default();
                let fidelity = ImportFidelityReport {
                    source_format: "blend".to_string(),
                    importer_used: "blender".to_string(),
                    warnings: Vec::new(),
                    unsupported_features: Vec::new(),
                    preserved: PreservedFeatures::default(),
                    source_counts: out_counts.clone(),
                    output_counts: out_counts,
                };
                (
                    AssetKind::Mesh,
                    format!("assets/{stem}.glb"),
                    "blender".to_string(),
                    bytes,
                    details,
                    fidelity,
                )
            }
            "fbx" => {
                let tools = probe_import_tools();
                let default_out = format!("assets/{stem}.glb");
                let probe = probe_fbx_features(&opts.source_path).ok();
                let source_counts = probe
                    .as_ref()
                    .map(counts_from_fbx_probe)
                    .unwrap_or_default();
                let mut warnings = Vec::new();
                let mut unsupported_features = Vec::new();

                let (backend_used, bytes, details): (String, Vec<u8>, serde_json::Value) =
                    match opts.backend {
                        ImportBackend::Auto => {
                            let needs_external = probe
                                .as_ref()
                                .is_some_and(FbxFeatureProbe::needs_external_bridge);
                            if needs_external {
                                if let Some(ext_res) =
                                    try_fbx_external_bridges(&tools, opts, &mut warnings)
                                {
                                    ext_res
                                } else {
                                    if let Some(ref p) = probe {
                                        for feat in &p.unsupported_by_native {
                                            if !unsupported_features.contains(feat) {
                                                unsupported_features.push(feat.clone());
                                            }
                                        }
                                        warnings.push(format!(
                                            "FBX source uses features unsupported by native converter ({}) and no external FBX bridge (blender/assimp/fbx2gltf) succeeded; falling back to geometry-only native FBX",
                                            p.unsupported_by_native.join(", ")
                                        ));
                                    }
                                    let fbx_opts = FbxImportOptions {
                                        scale: opts.scale,
                                        ground_y: opts.ground_y,
                                        center_xz: opts.center_xz,
                                    };
                                    let rep = convert_fbx_file_to_glb(&opts.source_path, fbx_opts)
                                        .map_err(|e| WorkspaceError::ImportFailed(e.to_string()))?;
                                    let mut details = inspect_glb_bytes(&rep.glb_bytes)?;
                                    details["fbxFormat"] = serde_json::json!(rep.fbx_format);
                                    details["fbxVersion"] = serde_json::json!(rep.fbx_version);
                                    details["vertexCount"] = serde_json::json!(rep.vertex_count);
                                    details["triangleCount"] =
                                        serde_json::json!(rep.triangle_count);
                                    ("native-fbx".to_string(), rep.glb_bytes, details)
                                }
                            } else {
                                let fbx_opts = FbxImportOptions {
                                    scale: opts.scale,
                                    ground_y: opts.ground_y,
                                    center_xz: opts.center_xz,
                                };
                                match convert_fbx_file_to_glb(&opts.source_path, fbx_opts) {
                                    Ok(rep) => {
                                        let mut details = inspect_glb_bytes(&rep.glb_bytes)?;
                                        details["fbxFormat"] = serde_json::json!(rep.fbx_format);
                                        details["fbxVersion"] = serde_json::json!(rep.fbx_version);
                                        details["vertexCount"] =
                                            serde_json::json!(rep.vertex_count);
                                        details["triangleCount"] =
                                            serde_json::json!(rep.triangle_count);
                                        ("native-fbx".to_string(), rep.glb_bytes, details)
                                    }
                                    Err(native_err) => {
                                        warnings.push(format!(
                                            "native FBX failed ({native_err}); trying external bridge"
                                        ));
                                        try_fbx_external_bridges(&tools, opts, &mut warnings)
                                            .ok_or_else(|| {
                                                WorkspaceError::ImportFailed(format!(
                                                    "native FBX import failed: {native_err}"
                                                ))
                                            })?
                                    }
                                }
                            }
                        }
                        ImportBackend::Blender => {
                            let bin = tools.blender.path.ok_or_else(|| {
                                WorkspaceError::ImportToolMissing(
                                    "Blender not found (install Blender or set ZULVOX_BLENDER_BIN)"
                                        .into(),
                                )
                            })?;
                            let (bytes, details) =
                                run_blender_bridge(&bin, "fbx", &opts.source_path, opts)?;
                            ("blender".to_string(), bytes, details)
                        }
                        ImportBackend::Assimp => {
                            let bin = tools.assimp.path.ok_or_else(|| {
                                WorkspaceError::ImportToolMissing(
                                    "Assimp not found (install assimp or set ZULVOX_ASSIMP_BIN)"
                                        .into(),
                                )
                            })?;
                            let (bytes, details) =
                                run_assimp_bridge(&bin, &opts.source_path, opts.timeout_s)?;
                            ("assimp".to_string(), bytes, details)
                        }
                        ImportBackend::Fbx2Gltf => {
                            let bin = tools.fbx2gltf.path.ok_or_else(|| {
                                WorkspaceError::ImportToolMissing(
                                    "FBX2glTF not found (install FBX2glTF or set ZULVOX_FBX2GLTF_BIN)"
                                        .into(),
                                )
                            })?;
                            let (bytes, details) =
                                run_fbx2gltf_bridge(&bin, &opts.source_path, opts.timeout_s)?;
                            ("fbx2gltf".to_string(), bytes, details)
                        }
                        ImportBackend::Native => {
                            if let Some(ref p) = probe
                                && p.needs_external_bridge()
                            {
                                for feat in &p.unsupported_by_native {
                                    if !unsupported_features.contains(feat) {
                                        unsupported_features.push(feat.clone());
                                    }
                                }
                                warnings.push(format!(
                                    "explicit native FBX backend drops: {}",
                                    p.unsupported_by_native.join(", ")
                                ));
                            }
                            let fbx_opts = FbxImportOptions {
                                scale: opts.scale,
                                ground_y: opts.ground_y,
                                center_xz: opts.center_xz,
                            };
                            let rep = convert_fbx_file_to_glb(&opts.source_path, fbx_opts)
                                .map_err(|e| WorkspaceError::ImportFailed(e.to_string()))?;
                            let mut details = inspect_glb_bytes(&rep.glb_bytes)?;
                            details["fbxFormat"] = serde_json::json!(rep.fbx_format);
                            details["fbxVersion"] = serde_json::json!(rep.fbx_version);
                            details["vertexCount"] = serde_json::json!(rep.vertex_count);
                            details["triangleCount"] = serde_json::json!(rep.triangle_count);
                            ("native-fbx".to_string(), rep.glb_bytes, details)
                        }
                    };

                let (out_counts, morph_weight_channels) = inspect_glb_json(&bytes)
                    .map(|d| extract_gltf_counts(&d))
                    .unwrap_or_default();
                let mut preserved = PreservedFeatures::default();
                if let Some(ref p) = probe {
                    preserved.unit_scale_m = p.unit_scale_m;
                    preserved.handedness = p.handedness.clone();
                    if p.has_textures && backend_used == "native-fbx" {
                        preserved.external_files = false;
                    }
                    if (p.unit_scale_m - 1.0).abs() > 1e-4 && backend_used == "native-fbx" {
                        warnings.push(format!(
                            "FBX source unit scale is {} m/unit (UnitScaleFactor={}); verify scale option",
                            p.unit_scale_m, p.unit_scale_factor
                        ));
                    }
                }
                if morph_weight_channels > 0 {
                    warnings.push(format!(
                        "output GLB contains {morph_weight_channels} MorphTargetWeights channel(s) not evaluated by skeletal runtime"
                    ));
                }
                let fidelity = validate_source_vs_output_fidelity(
                    "fbx",
                    &backend_used,
                    source_counts,
                    out_counts,
                    preserved,
                    warnings,
                    unsupported_features,
                );
                (
                    AssetKind::Mesh,
                    default_out,
                    backend_used,
                    bytes,
                    details,
                    fidelity,
                )
            }
            "glb" => {
                let bytes = fs::read(&opts.source_path)?;
                let doc = inspect_glb_json(&bytes)?;
                let details = summarize_gltf_json(&doc);
                let (counts, morph_weight_channels) = extract_gltf_counts(&doc);
                let mut warnings = Vec::new();
                let mut unsupported = Vec::new();
                if morph_weight_channels > 0 {
                    unsupported.push("morph-target-weights".to_string());
                    warnings.push(format!(
                        "GLB contains {morph_weight_channels} MorphTargetWeights animation channel(s) which are not driven by skeletal runtime"
                    ));
                }
                let fidelity = ImportFidelityReport {
                    source_format: "glb".to_string(),
                    importer_used: "native-glb".to_string(),
                    warnings,
                    unsupported_features: unsupported,
                    preserved: PreservedFeatures::default(),
                    source_counts: counts.clone(),
                    output_counts: counts,
                };
                (
                    AssetKind::Mesh,
                    format!("assets/{file_name}"),
                    "native-glb".to_string(),
                    bytes,
                    details,
                    fidelity,
                )
            }
            "gltf" => {
                let bytes = fs::read(&opts.source_path)?;
                let doc: serde_json::Value = serde_json::from_slice(&bytes)
                    .map_err(|e| WorkspaceError::ImportFailed(format!("invalid glTF JSON: {e}")))?;
                let details = summarize_gltf_json(&doc);
                let (counts, morph_weight_channels) = extract_gltf_counts(&doc);
                let mut warnings = Vec::new();
                let mut unsupported = Vec::new();
                if morph_weight_channels > 0 {
                    unsupported.push("morph-target-weights".to_string());
                    warnings.push(format!(
                        "glTF contains {morph_weight_channels} MorphTargetWeights animation channel(s) which are not driven by skeletal runtime"
                    ));
                }
                let fidelity = ImportFidelityReport {
                    source_format: "gltf".to_string(),
                    importer_used: "native-gltf".to_string(),
                    warnings,
                    unsupported_features: unsupported,
                    preserved: PreservedFeatures::default(),
                    source_counts: counts.clone(),
                    output_counts: counts,
                };
                (
                    AssetKind::Mesh,
                    format!("assets/{file_name}"),
                    "native-gltf".to_string(),
                    bytes,
                    details,
                    fidelity,
                )
            }
            "wav" | "ogg" | "oga" | "mp3" => {
                let info = inspect_audio_file(&opts.source_path)
                    .map_err(|e| WorkspaceError::ImportFailed(e.to_string()))?;
                let bytes = fs::read(&opts.source_path)?;
                let details = serde_json::to_value(&info)?;
                let importer_used = format!("native-{}", info.format.as_str());
                let fidelity = ImportFidelityReport {
                    source_format: ext.clone(),
                    importer_used: importer_used.clone(),
                    warnings: Vec::new(),
                    unsupported_features: Vec::new(),
                    preserved: PreservedFeatures::default(),
                    source_counts: AssetFeatureCounts::default(),
                    output_counts: AssetFeatureCounts::default(),
                };
                (
                    AssetKind::Audio,
                    format!("assets/{file_name}"),
                    importer_used,
                    bytes,
                    details,
                    fidelity,
                )
            }
            "png" | "jpg" | "jpeg" | "hdr" | "ktx2" => {
                let bytes = fs::read(&opts.source_path)?;
                let details = validate_texture_bytes(&ext, &bytes)?;
                let fidelity = ImportFidelityReport {
                    source_format: ext.clone(),
                    importer_used: "native-texture".to_string(),
                    warnings: Vec::new(),
                    unsupported_features: Vec::new(),
                    preserved: PreservedFeatures::default(),
                    source_counts: AssetFeatureCounts::default(),
                    output_counts: AssetFeatureCounts::default(),
                };
                (
                    AssetKind::Texture,
                    format!("assets/{file_name}"),
                    "native-texture".to_string(),
                    bytes,
                    details,
                    fidelity,
                )
            }
            other => {
                return Err(WorkspaceError::ImportFailed(format!(
                    "unsupported external asset extension '.{other}'"
                )));
            }
        };

        let clean_out = validate_safe_out_path(opts.out_path.as_deref().unwrap_or(&default_out))?;
        let mut final_details = details;
        let mut staged_writes = Vec::new();
        if ext == "gltf"
            && let Some(src_dir) = opts.source_path.parent()
            && let Ok(gltf_doc) = serde_json::from_slice::<serde_json::Value>(&out_bytes)
        {
            let out_parent_rel = Path::new(&clean_out)
                .parent()
                .unwrap_or_else(|| Path::new(""));
            let sidecars = collect_gltf_sidecars(src_dir, &gltf_doc, out_parent_rel)?;
            let count = sidecars.writes.len();
            for (path, bytes) in sidecars.writes {
                staged_writes.push(StagedWrite {
                    path,
                    new_bytes: bytes,
                    pre_write_disk_bytes: None,
                });
            }
            if !sidecars.missing.is_empty() {
                fidelity.preserved.external_files = false;
                fidelity
                    .unsupported_features
                    .push("missing-external-files".to_string());
                fidelity.warnings.push(format!(
                    "missing external glTF sidecar file(s): {}",
                    sidecars.missing.join(", ")
                ));
            }
            if let Some(obj) = final_details.as_object_mut() {
                obj.insert("sidecarsCopied".into(), serde_json::json!(count));
            }
        }

        let sha256 = hex::encode(Sha256::digest(&out_bytes));
        let provenance = ImportProvenance {
            source_path: opts.source_path.display().to_string(),
            source_format: ext.clone(),
            source_sha256,
            importer_used: backend_used.clone(),
            out_path: clean_out.clone(),
            output_sha256: sha256.clone(),
            fidelity: fidelity.clone(),
        };
        if let Some(obj) = final_details.as_object_mut() {
            obj.insert("fidelityReport".into(), serde_json::to_value(&fidelity)?);
            obj.insert("provenance".into(), serde_json::to_value(&provenance)?);
        }
        let bytes_len = out_bytes.len() as u64;
        staged_writes.push(StagedWrite {
            path: clean_out.clone(),
            new_bytes: out_bytes,
            pre_write_disk_bytes: None,
        });

        let revision = {
            let _lock = self.begin_locked_transaction(expected_revision)?;
            self.commit_staged_transaction_locked(StagedTransaction {
                actor: actor.to_string(),
                action: "asset.import".to_string(),
                summary: format!(
                    "Imported .{ext} -> '{clean_out}' via '{backend_used}' ({bytes_len} bytes)"
                ),
                writes: staged_writes,
                moves: Vec::new(),
                deletes: Vec::new(),
                inverse_patches: BTreeMap::new(),
                previous_text_files: BTreeMap::new(),
                reverted_revision: None,
                next_active_scene: None,
                next_manifest: None,
            })?
        };

        let registered_key = if let Some(ref key) = opts.register_asset_key {
            let trimmed = key.trim();
            if !trimmed.is_empty() {
                let rel_scene = normalize_rel_path(
                    opts.scene_rel.as_deref().unwrap_or(&self.head.active_scene),
                )?;
                let scene_doc = self.read_scene(Some(&rel_scene))?;
                let op = if scene_doc.assets.contains_key(trimmed) {
                    "replace"
                } else {
                    "add"
                };
                let ptr = format!("/assets/{}", trimmed.replace('~', "~0").replace('/', "~1"));
                let decl = AssetDecl {
                    kind,
                    path: clean_out.clone(),
                };
                let ops = serde_json::json!([
                    { "op": op, "path": ptr, "value": decl }
                ]);
                self.apply_scene_patch_with_options(
                    actor,
                    Some(&rel_scene),
                    &ops,
                    &format!("Registered imported asset '{trimmed}' -> '{clean_out}'"),
                    false,
                    &WriteOptions {
                        expected_revision: Some(revision.clone()),
                        expected_entity_id: None,
                    },
                )?;
                Some(trimmed.to_string())
            } else {
                None
            }
        } else {
            None
        };

        Ok(ImportAssetResult {
            ok: true,
            kind,
            source_format: ext,
            backend_used,
            out_path: clean_out,
            sha256,
            bytes: bytes_len,
            registered_key,
            revision,
            details: final_details,
        })
    }
}
