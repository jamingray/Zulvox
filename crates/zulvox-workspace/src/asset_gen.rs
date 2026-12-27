//! Opt-in asset-generation hooks (`.zulvox/asset-gen.json`) and built-in local
//! deterministic procedural generation (`"procgen-local"`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use zulvox_audio::{list_presets, preset_spec, synthesize_to_wav_file};
use zulvox_contract::{
    AssetGenHooksConfig, AssetGenKind, AssetGenRequest, AssetGenResult,
    DEFAULT_PROCGEN_PROVIDER_ID, SCHEMA_VERSION, shader_template_source,
};
use zulvox_critic::validate_wgsl_source;
use zulvox_procgen::{
    MeshGenSpec, TextureGenSpec, list_mesh_kinds, list_texture_kinds, write_mesh_glb,
    write_texture_png,
};

use crate::{
    StagedTransaction, StagedWrite, Workspace, WorkspaceError, normalize_rel_path, write_atomic,
};

pub const ASSET_GEN_CONFIG_FILE: &str = "asset-gen.json";
const MIN_HOOK_TIMEOUT_S: u64 = 1;
const MAX_HOOK_TIMEOUT_S: u64 = 300;
const MAX_SNIPPET_BYTES: usize = 512;

fn validate_asset_out_path(rel_path: &str) -> Result<String, WorkspaceError> {
    let clean = normalize_rel_path(rel_path)?;
    if clean == "." || clean.ends_with('/') {
        return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
    }
    let segments: Vec<&str> = clean.split('/').collect();
    if segments.iter().any(|seg| seg.is_empty() || *seg == "..") {
        return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
    }
    let first = segments[0];
    if first.eq_ignore_ascii_case(".zulvox") || first.eq_ignore_ascii_case(".git") {
        return Err(WorkspaceError::InvalidPath(format!(
            "refusing to write generated asset inside reserved directory '{first}': {rel_path}"
        )));
    }
    Ok(clean)
}

fn ensure_within_project_root(root: &Path, target: &Path) -> Result<(), WorkspaceError> {
    let Ok(canon_root) = root.canonicalize() else {
        return Ok(());
    };
    let mut probe = Some(target);
    while let Some(path) = probe {
        if path.exists() {
            let canon_path = path.canonicalize()?;
            if !canon_path.starts_with(&canon_root) {
                return Err(WorkspaceError::InvalidPath(format!(
                    "resolved path escapes project root: {}",
                    target.display()
                )));
            }
            return Ok(());
        }
        probe = path.parent();
    }
    Ok(())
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

fn select_mesh_kind(style: Option<&str>, prompt: &str) -> &'static str {
    let kinds = list_mesh_kinds();
    if let Some(raw) = style {
        let s = raw.trim().to_ascii_lowercase();
        if let Some(&exact) = kinds.iter().find(|&&k| k == s) {
            return exact;
        }
        if let Some(matched) = match_mesh_keyword(&s) {
            return matched;
        }
    }
    let p = prompt.to_ascii_lowercase();
    match_mesh_keyword(&p).unwrap_or("crate")
}

fn match_mesh_keyword(text: &str) -> Option<&'static str> {
    for &kind in list_mesh_kinds() {
        if text.contains(kind) {
            return Some(kind);
        }
    }
    if text.contains("column") || text.contains("pillar") {
        Some("pillar")
    } else if text.contains("stair") || text.contains("step") {
        Some("stairs")
    } else if text.contains("box") || text.contains("chest") {
        Some("crate")
    } else if text.contains("gem") || text.contains("shard") {
        Some("crystal")
    } else if text.contains("doorway") || text.contains("gate") {
        Some("arch")
    } else if text.contains("plinth") || text.contains("altar") {
        Some("pedestal")
    } else if text.contains("pine") || text.contains("oak") {
        Some("tree")
    } else if text.contains("slope") || text.contains("wedge") {
        Some("ramp")
    } else {
        None
    }
}

fn select_texture_kind(style: Option<&str>, prompt: &str) -> &'static str {
    let kinds = list_texture_kinds();
    if let Some(raw) = style {
        let s = raw.trim().to_ascii_lowercase();
        if let Some(&exact) = kinds.iter().find(|&&k| k == s) {
            return exact;
        }
        if let Some(matched) = match_texture_keyword(&s) {
            return matched;
        }
    }
    let p = prompt.to_ascii_lowercase();
    match_texture_keyword(&p).unwrap_or("dungeon-tileset")
}

fn match_texture_keyword(text: &str) -> Option<&'static str> {
    for &kind in list_texture_kinds() {
        if text.contains(kind) {
            return Some(kind);
        }
    }
    if text.contains("brick") || text.contains("wall") || text.contains("masonry") {
        Some("brick-tileset")
    } else if text.contains("stone") || text.contains("dungeon") || text.contains("slate") {
        Some("dungeon-tileset")
    } else if text.contains("grass")
        || text.contains("moss")
        || text.contains("forest")
        || text.contains("turf")
    {
        Some("grass-tileset")
    } else if text.contains("tileset") || text.contains("tile") {
        Some("brick-tileset")
    } else if text.contains("hero") || text.contains("player") {
        Some("sprite-hero")
    } else if text.contains("key") {
        Some("sprite-key")
    } else if text.contains("door") {
        Some("sprite-door")
    } else if text.contains("flag") || text.contains("banner") {
        Some("sprite-flag")
    } else if text.contains("checker") || text.contains("grid") {
        Some("checker")
    } else if text.contains("noise") || text.contains("grain") {
        Some("noise")
    } else {
        None
    }
}

fn select_audio_preset(style: Option<&str>, prompt: &str) -> &'static str {
    let presets = list_presets();
    if let Some(raw) = style {
        let s = raw.trim().to_ascii_lowercase();
        if let Some(&exact) = presets.iter().find(|&&p| p == s) {
            return exact;
        }
        if let Some(matched) = match_audio_keyword(&s) {
            return matched;
        }
    }
    let p = prompt.to_ascii_lowercase();
    match_audio_keyword(&p).unwrap_or("pickup")
}

fn match_audio_keyword(text: &str) -> Option<&'static str> {
    for &preset in list_presets() {
        if text.contains(preset) {
            return Some(preset);
        }
    }
    if text.contains("ambient") || text.contains("hum") || text.contains("drone") {
        Some("ambient-hum")
    } else if text.contains("pickup") || text.contains("coin") || text.contains("chime") {
        Some("pickup")
    } else if text.contains("unlock") || text.contains("open") || text.contains("latch") {
        Some("unlock")
    } else if text.contains("goal") || text.contains("victory") || text.contains("win") {
        Some("goal")
    } else if text.contains("click") || text.contains("button") || text.contains("ui") {
        Some("click")
    } else if text.contains("jump") || text.contains("hop") || text.contains("leap") {
        Some("jump")
    } else if text.contains("hit") || text.contains("impact") || text.contains("damage") {
        Some("hit")
    } else if text.contains("laser") || text.contains("zap") || text.contains("beam") {
        Some("laser")
    } else if text.contains("footstep") || text.contains("step") || text.contains("walk") {
        Some("footstep")
    } else {
        None
    }
}

fn select_shader_template(style: Option<&str>, prompt: &str) -> (&'static str, &'static str) {
    if let Some(raw) = style {
        let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
        if let Some(src) = shader_template_source(&normalized) {
            let name = match normalized.as_str() {
                "crystal_pulse" => "crystal_pulse",
                "hologram_scan" => "hologram_scan",
                "lava_flow" => "lava_flow",
                "toon_rim" => "toon_rim",
                _ => "crystal_pulse",
            };
            return (name, src);
        }
        if let Some(matched) = match_shader_keyword(&normalized) {
            return matched;
        }
    }
    let p = prompt.to_ascii_lowercase();
    match_shader_keyword(&p).unwrap_or((
        "crystal_pulse",
        shader_template_source("crystal_pulse").expect("builtin crystal_pulse template"),
    ))
}

fn match_shader_keyword(text: &str) -> Option<(&'static str, &'static str)> {
    let name = if text.contains("hologram") || text.contains("holo") || text.contains("scan") {
        "hologram_scan"
    } else if text.contains("lava") || text.contains("magma") || text.contains("molten") {
        "lava_flow"
    } else if text.contains("toon") || text.contains("cel") || text.contains("rim") {
        "toon_rim"
    } else if text.contains("crystal") || text.contains("pulse") || text.contains("glow") {
        "crystal_pulse"
    } else {
        return None;
    };
    shader_template_source(name).map(|src| (name, src))
}

fn validate_wgsl_output(
    full_path: &Path,
    rel_path: &str,
    provider: &str,
) -> Result<(), WorkspaceError> {
    let wgsl = fs::read_to_string(full_path).map_err(|e| {
        WorkspaceError::AssetGenFailed(format!(
            "provider '{provider}' failed to read generated shader '{}': {e}",
            full_path.display()
        ))
    })?;
    let report = validate_wgsl_source(&wgsl, Some(rel_path));
    if !report.ok {
        let msgs: Vec<String> = report.findings.iter().map(|f| f.message.clone()).collect();
        return Err(WorkspaceError::AssetGenFailed(format!(
            "provider '{provider}' produced invalid WGSL shader: {}",
            msgs.join("; ")
        )));
    }
    Ok(())
}

fn kind_label(kind: AssetGenKind) -> &'static str {
    match kind {
        AssetGenKind::Mesh => "mesh",
        AssetGenKind::Texture => "texture",
        AssetGenKind::Audio => "audio",
        AssetGenKind::Shader => "shader",
    }
}

impl Workspace {
    /// Returns the path to `.zulvox/asset-gen.json` for this workspace.
    pub fn asset_gen_config_path(&self) -> PathBuf {
        self.meta_dir().join(ASSET_GEN_CONFIG_FILE)
    }

    /// Reads `.zulvox/asset-gen.json`, returning [`AssetGenHooksConfig::default()`] when absent.
    pub fn read_asset_gen_config(&self) -> Result<AssetGenHooksConfig, WorkspaceError> {
        let path = self.asset_gen_config_path();
        if !path.is_file() {
            return Ok(AssetGenHooksConfig::default());
        }
        let raw = fs::read_to_string(&path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Validates and atomically writes `.zulvox/asset-gen.json`, normalizing `schema_version`.
    pub fn write_asset_gen_config(
        &self,
        cfg: &AssetGenHooksConfig,
    ) -> Result<PathBuf, WorkspaceError> {
        let mut normalized = cfg.clone();
        normalized.schema_version = SCHEMA_VERSION;

        let mut seen_ids = BTreeSet::new();
        for provider in &normalized.providers {
            let trimmed = provider.id.trim();
            if trimmed.is_empty() {
                return Err(WorkspaceError::AssetGenFailed(
                    "asset-gen provider id must not be empty".to_string(),
                ));
            }
            if !seen_ids.insert(trimmed.to_string()) {
                return Err(WorkspaceError::AssetGenFailed(format!(
                    "duplicate asset-gen provider id '{trimmed}'"
                )));
            }
        }

        let _lock = self.acquire_writer_lock()?;
        let path = self.asset_gen_config_path();
        let json = serde_json::to_string_pretty(&normalized)?;
        write_atomic(&path, format!("{json}\n").as_bytes())?;
        Ok(path)
    }

    /// Executes either the built-in deterministic `"procgen-local"` provider or an opted-in
    /// external command configured in `.zulvox/asset-gen.json`.
    pub fn run_asset_gen_hook(
        &mut self,
        req: &AssetGenRequest,
        provider_id: Option<&str>,
        actor: &str,
    ) -> Result<AssetGenResult, WorkspaceError> {
        self.run_asset_gen_hook_with_expected(req, provider_id, actor, None)
    }

    pub fn run_asset_gen_hook_with_expected(
        &mut self,
        req: &AssetGenRequest,
        provider_id: Option<&str>,
        actor: &str,
        expected_revision: Option<&str>,
    ) -> Result<AssetGenResult, WorkspaceError> {
        let clean = validate_asset_out_path(&req.out_path)?;
        let full = self.root.join(&clean);
        ensure_within_project_root(&self.root, &full)?;

        let _lock = self.begin_locked_transaction(expected_revision)?;
        let prev_disk_bytes = if full.is_file() {
            Some(fs::read(&full)?)
        } else {
            None
        };

        let selected = provider_id.unwrap_or(DEFAULT_PROCGEN_PROVIDER_ID);
        let (notes, raw_bytes, pre_write_disk_bytes) = if selected == DEFAULT_PROCGEN_PROVIDER_ID {
            let staging_tmp = std::env::temp_dir().join(format!(
                "zulvox_procgen_{}_{}.tmp",
                std::process::id(),
                uuid::Uuid::new_v4().simple()
            ));
            let gen_res = self.run_builtin_procgen(req, &staging_tmp);
            let bytes_res = match gen_res {
                Ok(notes) => {
                    if !staging_tmp.is_file() {
                        Err(WorkspaceError::AssetGenFailed(format!(
                            "provider '{selected}' did not produce expected output file '{clean}'"
                        )))
                    } else if req.kind == AssetGenKind::Shader
                        && let Err(e) = validate_wgsl_output(&staging_tmp, &clean, selected)
                    {
                        Err(e)
                    } else {
                        fs::read(&staging_tmp)
                            .map(|b| (notes, b))
                            .map_err(Into::into)
                    }
                }
                Err(e) => Err(e),
            };
            let _ = fs::remove_file(&staging_tmp);
            let (notes, bytes) = bytes_res?;
            (notes, bytes, None)
        } else {
            let ext_res = (|| -> Result<(String, Vec<u8>), WorkspaceError> {
                let notes = self.run_external_provider(req, &clean, &full, selected)?;
                ensure_within_project_root(&self.root, &full)?;
                if !full.is_file() {
                    return Err(WorkspaceError::AssetGenFailed(format!(
                        "provider '{selected}' did not produce expected output file '{clean}'"
                    )));
                }
                if req.kind == AssetGenKind::Shader {
                    validate_wgsl_output(&full, &clean, selected)?;
                }
                let bytes = fs::read(&full)?;
                Ok((notes, bytes))
            })();
            match ext_res {
                Ok((notes, bytes)) => (notes, bytes, Some(prev_disk_bytes)),
                Err(err) => {
                    match &prev_disk_bytes {
                        Some(old) => {
                            let _ = write_atomic(&full, old);
                        }
                        None => {
                            if full.is_file() {
                                let _ = fs::remove_file(&full);
                            }
                        }
                    }
                    return Err(err);
                }
            }
        };

        let bytes = raw_bytes.len() as u64;
        let sha256 = hex::encode(Sha256::digest(&raw_bytes));

        self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "asset.generate".to_string(),
            summary: format!(
                "Generated {} '{clean}' via '{selected}' ({bytes} bytes)",
                kind_label(req.kind)
            ),
            writes: vec![StagedWrite {
                path: clean.clone(),
                new_bytes: raw_bytes,
                pre_write_disk_bytes,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: BTreeMap::new(),
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;

        Ok(AssetGenResult {
            ok: true,
            provider: selected.to_string(),
            kind: req.kind,
            out_path: clean,
            sha256: Some(sha256),
            bytes,
            notes,
        })
    }

    fn run_builtin_procgen(
        &self,
        req: &AssetGenRequest,
        full_path: &Path,
    ) -> Result<String, WorkspaceError> {
        match req.kind {
            AssetGenKind::Mesh => {
                let kind = select_mesh_kind(req.style.as_deref(), &req.prompt);
                let spec = MeshGenSpec {
                    kind: kind.to_string(),
                    seed: req.seed,
                    ..MeshGenSpec::default()
                };
                let mesh = write_mesh_glb(&spec, full_path)
                    .map_err(|e| WorkspaceError::AssetGenFailed(e.to_string()))?;
                Ok(format!(
                    "procgen-local mesh kind='{}' seed={} vertices={} tris={}",
                    mesh.kind, req.seed, mesh.vertex_count, mesh.triangle_count
                ))
            }
            AssetGenKind::Texture => {
                let kind = select_texture_kind(req.style.as_deref(), &req.prompt);
                let spec = TextureGenSpec {
                    kind: kind.to_string(),
                    seed: req.seed,
                    ..TextureGenSpec::default()
                };
                let tex = write_texture_png(&spec, full_path)
                    .map_err(|e| WorkspaceError::AssetGenFailed(e.to_string()))?;
                Ok(format!(
                    "procgen-local texture kind='{}' seed={} {}x{}",
                    tex.kind, req.seed, tex.width, tex.height
                ))
            }
            AssetGenKind::Audio => {
                let preset = select_audio_preset(req.style.as_deref(), &req.prompt);
                let spec = preset_spec(preset, req.seed).ok_or_else(|| {
                    WorkspaceError::AssetGenFailed(format!("unknown audio preset '{preset}'"))
                })?;
                let report = synthesize_to_wav_file(&spec, full_path)
                    .map_err(|e| WorkspaceError::AssetGenFailed(e.to_string()))?;
                Ok(format!(
                    "procgen-local audio preset='{preset}' seed={} frames={} durationS={:.3}",
                    req.seed, report.frames, report.duration_s
                ))
            }
            AssetGenKind::Shader => {
                let (tpl_name, wgsl) = select_shader_template(req.style.as_deref(), &req.prompt);
                let report = validate_wgsl_source(wgsl, Some(&req.out_path));
                if !report.ok {
                    let msgs: Vec<String> =
                        report.findings.iter().map(|f| f.message.clone()).collect();
                    return Err(WorkspaceError::AssetGenFailed(format!(
                        "built-in shader template '{tpl_name}' failed validation: {}",
                        msgs.join("; ")
                    )));
                }
                write_atomic(full_path, wgsl.as_bytes())?;
                Ok(format!(
                    "procgen-local shader template='{tpl_name}' expressions={}",
                    report.expression_count
                ))
            }
        }
    }

    fn run_external_provider(
        &self,
        req: &AssetGenRequest,
        clean_out_path: &str,
        _full_path: &Path,
        provider_id: &str,
    ) -> Result<String, WorkspaceError> {
        let cfg = self.read_asset_gen_config()?;
        if !cfg.enabled || !cfg.allow_external_commands {
            return Err(WorkspaceError::AssetGenDisabled(format!(
                "external asset generation provider '{provider_id}' requires enabled=true and allowExternalCommands=true in .zulvox/{ASSET_GEN_CONFIG_FILE}"
            )));
        }

        let provider = cfg
            .providers
            .iter()
            .find(|p| p.id == provider_id)
            .ok_or_else(|| WorkspaceError::AssetGenProviderMissing(provider_id.to_string()))?;

        if !provider.enabled {
            return Err(WorkspaceError::AssetGenDisabled(format!(
                "asset generation provider '{provider_id}' is disabled in .zulvox/{ASSET_GEN_CONFIG_FILE}"
            )));
        }
        if !provider.kinds.contains(&req.kind) {
            return Err(WorkspaceError::AssetGenFailed(format!(
                "provider '{provider_id}' does not support asset kind '{}'",
                kind_label(req.kind)
            )));
        }
        if provider.command.trim().is_empty() {
            return Err(WorkspaceError::AssetGenFailed(format!(
                "provider '{provider_id}' has an empty command"
            )));
        }

        let mut payload = req.clone();
        payload.out_path = clean_out_path.to_string();
        let req_bytes = serde_json::to_vec(&payload)?;

        let mut child = Command::new(&provider.command)
            .args(&provider.args)
            .current_dir(&self.root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                WorkspaceError::AssetGenFailed(format!(
                    "failed to spawn provider '{provider_id}' ('{}'): {e}",
                    provider.command
                ))
            })?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&req_bytes).map_err(|e| {
                WorkspaceError::AssetGenFailed(format!(
                    "failed writing request JSON to provider '{provider_id}' stdin: {e}"
                ))
            })?;
        }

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

        let timeout_s = provider
            .timeout_s
            .clamp(MIN_HOOK_TIMEOUT_S, MAX_HOOK_TIMEOUT_S);
        let deadline = Instant::now() + Duration::from_secs(timeout_s);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = stdout_handle.map(|h| h.join());
                        let _ = stderr_handle.map(|h| h.join());
                        return Err(WorkspaceError::AssetGenFailed(format!(
                            "provider '{provider_id}' timed out after {timeout_s}s"
                        )));
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(WorkspaceError::AssetGenFailed(format!(
                        "failed waiting on provider '{provider_id}': {e}"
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
            let err_snippet = truncate_snippet(&stderr_bytes);
            let detail = if err_snippet.is_empty() {
                format!("exited with status {status}")
            } else {
                format!("exited with status {status}: {err_snippet}")
            };
            return Err(WorkspaceError::AssetGenFailed(format!(
                "provider '{provider_id}' failed ({detail})"
            )));
        }

        let out_snippet = truncate_snippet(&stdout_bytes);
        if out_snippet.is_empty() {
            Ok(format!("generated via external provider '{provider_id}'"))
        } else {
            Ok(out_snippet)
        }
    }
}
