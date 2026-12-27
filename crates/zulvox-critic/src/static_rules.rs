use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use zulvox_contract::{
    AssetKind, BehaviorTreeDocument, BtNode, Component, DialogueDocument, FoliageAreaShape,
    FontDocument, GraphicsSettings, IblPreset, InputTriggerKind, ItemDatabaseDocument,
    MAX_TICK_RATE, MIN_TICK_RATE, OutlineConfig, PrefabDocument, ProjectManifest, RigidBodyKind,
    RuleSeverity, SceneDocument, SceneKind, SceneSpace, SplineKind, SpriteSheetDocument,
    StatusEffectSpec, StreamVolumeShape, StringsCatalog, VirtualCameraMode, find_rule,
    is_builtin_asset, parse_behavior_tree_json, parse_dialogue_json, parse_font_json,
    parse_items_json, parse_material_json, parse_prefab_json, parse_spritesheet_json,
};

use crate::shader_critic::validate_wgsl_source;
use crate::{Finding, ValidationReport};

fn push_finding(
    out: &mut Vec<Finding>,
    code: &str,
    message: impl Into<String>,
    entity_id: Option<&str>,
    path: Option<String>,
) {
    let meta = find_rule(code);
    let severity = meta.map(|m| m.severity).unwrap_or(RuleSeverity::Error);
    let remediation = meta.map(|m| m.remediation).unwrap_or("").to_string();
    let msg = message.into();
    out.push(Finding {
        code: code.to_string(),
        severity,
        message: format!("{code}: {msg}"),
        entity_id: entity_id.map(ToOwned::to_owned),
        path,
        remediation,
    });
}

fn is_valid_hex_color(s: &str) -> bool {
    let trimmed = s.trim();
    let Some(hex) = trimmed.strip_prefix('#') else {
        return false;
    };
    matches!(hex.len(), 3 | 6 | 8) && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_safe_relative_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') {
        return false;
    }
    // Reject Windows drive letters (e.g., C:\ or C:/)
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    // Reject parent traversal segments
    for seg in path.split(['/', '\\']) {
        if seg == ".." {
            return false;
        }
    }
    true
}

fn check_asset_ref(
    out: &mut Vec<Finding>,
    doc: &SceneDocument,
    key: &str,
    entity_id: Option<&str>,
    field_path: &str,
) {
    if key.starts_with("builtin:") {
        if !is_builtin_asset(key) {
            push_finding(
                out,
                "asset-builtin-unknown",
                format!("unknown built-in asset '{key}'"),
                entity_id,
                Some(field_path.to_string()),
            );
        }
    } else if !doc.assets.contains_key(key) {
        push_finding(
            out,
            "dangling-asset",
            format!("asset key '{key}' is not declared in scene.assets"),
            entity_id,
            Some(field_path.to_string()),
        );
    }
}

fn validate_outline_config(
    findings: &mut Vec<Finding>,
    outline: &OutlineConfig,
    eid: &str,
    path: &str,
) {
    if !is_valid_hex_color(&outline.color) {
        push_finding(
            findings,
            "postfx-volume-invalid",
            format!("outline.color '{}' is not a valid hex color", outline.color),
            Some(eid),
            Some(format!("{path}/color")),
        );
    }
    if !outline.width_px.is_finite() || !(0.5..=16.0).contains(&outline.width_px) {
        push_finding(
            findings,
            "postfx-volume-invalid",
            format!(
                "outline.widthPx ({}) must be finite and within 0.5..=16.0",
                outline.width_px
            ),
            Some(eid),
            Some(format!("{path}/widthPx")),
        );
    }
}

fn validate_cube_lut_text(text: &str) -> Result<usize, String> {
    let mut size: Option<usize> = None;
    let mut entries = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("LUT_3D_SIZE") {
            let n = rest
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid LUT_3D_SIZE '{rest}'"))?;
            if !(2..=65).contains(&n) {
                return Err(format!("LUT_3D_SIZE {n} out of range 2..=65"));
            }
            size = Some(n);
            continue;
        }
        if trimmed.starts_with("TITLE")
            || trimmed.starts_with("DOMAIN_MIN")
            || trimmed.starts_with("DOMAIN_MAX")
            || trimmed.starts_with("LUT_1D_SIZE")
        {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() != 3 {
            return Err(format!("expected 3 RGB floats per entry, got '{trimmed}'"));
        }
        for p in parts {
            let v = p
                .parse::<f32>()
                .map_err(|_| format!("invalid float '{p}' in LUT entry"))?;
            if !v.is_finite() {
                return Err("non-finite float in LUT entry".to_string());
            }
        }
        entries += 1;
    }
    let n = size.ok_or_else(|| "missing LUT_3D_SIZE header".to_string())?;
    let expected = n * n * n;
    if entries != expected {
        return Err(format!(
            "LUT_3D_SIZE {n} expects {expected} RGB entries, found {entries}"
        ));
    }
    Ok(n)
}

/// Runs all deterministic M0 static contract rules against a parsed `SceneDocument`.
pub fn validate_scene(
    doc: &SceneDocument,
    project_root: Option<&Path>,
    manifest: Option<&ProjectManifest>,
) -> ValidationReport {
    let mut findings = Vec::new();

    // 1. Schema version check
    if doc.schema_version != zulvox_contract::SCHEMA_VERSION {
        push_finding(
            &mut findings,
            "schema-shape",
            format!(
                "unsupported schemaVersion {} (expected {})",
                doc.schema_version,
                zulvox_contract::SCHEMA_VERSION
            ),
            None,
            Some("/schemaVersion".to_string()),
        );
    }

    // 2. Tick rate check (configurable 1..=240 Hz; decoupled from render FPS)
    let tick_rate = doc.effective_tick_rate(manifest);
    if !(MIN_TICK_RATE..=MAX_TICK_RATE).contains(&tick_rate) {
        push_finding(
            &mut findings,
            "tick-rate-invalid",
            format!("tickRate {tick_rate} is outside {MIN_TICK_RATE}..={MAX_TICK_RATE} Hz"),
            None,
            Some("/meta/tickRate".to_string()),
        );
    } else if tick_rate < 15 {
        push_finding(
            &mut findings,
            "tick-rate-low",
            format!("tickRate {tick_rate} Hz is below 15 Hz"),
            None,
            Some("/meta/tickRate".to_string()),
        );
    }

    // 3. Input conflict check (scene override if present, otherwise manifest)
    let input_map = doc
        .meta
        .input
        .as_ref()
        .or_else(|| manifest.map(|m| &m.input));
    if let Some(imap) = input_map {
        for (ctx_name, actions) in &imap.contexts {
            let mut key_owner: BTreeMap<String, &str> = BTreeMap::new();
            for (action_name, decl) in actions {
                for key in &decl.keys {
                    let norm = key.to_ascii_lowercase();
                    if let Some(prev_action) = key_owner.insert(norm, action_name.as_str()) {
                        push_finding(
                            &mut findings,
                            "input-conflict",
                            format!(
                                "context '{ctx_name}' binds key '{key}' to both '{prev_action}' and '{action_name}'"
                            ),
                            None,
                            Some(format!("/meta/input/contexts/{ctx_name}/{action_name}")),
                        );
                    }
                }
            }
        }
        for (act_name, trig) in &imap.action_triggers {
            let path = format!("/meta/input/actionTriggers/{act_name}");
            match trig.kind {
                InputTriggerKind::Press => {}
                InputTriggerKind::Hold => {
                    if trig.hold_s.is_none_or(|v| !v.is_finite() || v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "input-binding-invalid",
                            format!("actionTrigger '{act_name}' (hold) requires finite holdS > 0"),
                            None,
                            Some(path),
                        );
                    }
                }
                InputTriggerKind::DoubleTap => {
                    if trig.window_s.is_none_or(|v| !v.is_finite() || v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "input-binding-invalid",
                            format!(
                                "actionTrigger '{act_name}' (double-tap) requires finite windowS > 0"
                            ),
                            None,
                            Some(path),
                        );
                    }
                }
                InputTriggerKind::Chord => {
                    if trig
                        .chord_with
                        .as_deref()
                        .is_none_or(|s| s.trim().is_empty())
                    {
                        push_finding(
                            &mut findings,
                            "input-binding-invalid",
                            format!(
                                "actionTrigger '{act_name}' (chord) requires non-empty chordWith"
                            ),
                            None,
                            Some(path),
                        );
                    }
                }
            }
        }
    }

    // 3.25. Multiplayer & split-screen config check (v1.9.0)
    let mp_cfg = doc.effective_multiplayer(manifest);
    let max_players_limit = mp_cfg.map(|m| m.max_players).unwrap_or(4);
    if let Some(mp) = mp_cfg {
        if !(1..=4).contains(&mp.max_players) {
            push_finding(
                &mut findings,
                "multiplayer-config-invalid",
                format!("multiplayer maxPlayers {} must be in 1..=4", mp.max_players),
                None,
                Some("/meta/multiplayer/maxPlayers".to_string()),
            );
        }
        if !(1..=60).contains(&mp.max_rollback_frames) {
            push_finding(
                &mut findings,
                "multiplayer-config-invalid",
                format!(
                    "multiplayer maxRollbackFrames {} must be in 1..=60",
                    mp.max_rollback_frames
                ),
                None,
                Some("/meta/multiplayer/maxRollbackFrames".to_string()),
            );
        }
        if mp.input_delay_frames > 16 {
            push_finding(
                &mut findings,
                "multiplayer-config-invalid",
                format!(
                    "multiplayer inputDelayFrames {} must be in 0..=16",
                    mp.input_delay_frames
                ),
                None,
                Some("/meta/multiplayer/inputDelayFrames".to_string()),
            );
        }
        if mp.desync_check_interval > 600 {
            push_finding(
                &mut findings,
                "multiplayer-config-invalid",
                format!(
                    "multiplayer desyncCheckInterval {} must be in 0..=600",
                    mp.desync_check_interval
                ),
                None,
                Some("/meta/multiplayer/desyncCheckInterval".to_string()),
            );
        }
        if !(1..=16).contains(&mp.input_redundancy) {
            push_finding(
                &mut findings,
                "multiplayer-config-invalid",
                format!(
                    "multiplayer inputRedundancy {} must be in 1..=16",
                    mp.input_redundancy
                ),
                None,
                Some("/meta/multiplayer/inputRedundancy".to_string()),
            );
        }
        if let Some(ref ss) = mp.split_screen {
            if !(1..=4).contains(&ss.players) || ss.players > mp.max_players {
                push_finding(
                    &mut findings,
                    "multiplayer-config-invalid",
                    format!(
                        "splitScreen players {} must be in 1..=4 and <= maxPlayers ({})",
                        ss.players, mp.max_players
                    ),
                    None,
                    Some("/meta/multiplayer/splitScreen/players".to_string()),
                );
            }
            if ss.divider_width_px > 16 {
                push_finding(
                    &mut findings,
                    "multiplayer-config-invalid",
                    format!(
                        "splitScreen dividerWidthPx {} must be in 0..=16",
                        ss.divider_width_px
                    ),
                    None,
                    Some("/meta/multiplayer/splitScreen/dividerWidthPx".to_string()),
                );
            }
            if !is_valid_hex_color(&ss.divider_color) {
                push_finding(
                    &mut findings,
                    "multiplayer-config-invalid",
                    format!(
                        "splitScreen dividerColor '{}' is not a valid hex color",
                        ss.divider_color
                    ),
                    None,
                    Some("/meta/multiplayer/splitScreen/dividerColor".to_string()),
                );
            }
        }
        if let Some(ref lobby) = mp.lobby {
            if lobby.lan_discovery_port != 0 && lobby.lan_discovery_port < 1024 {
                push_finding(
                    &mut findings,
                    "net-lobby-config-invalid",
                    format!(
                        "multiplayer lobby lanDiscoveryPort {} must be 0 or 1024..=65535",
                        lobby.lan_discovery_port
                    ),
                    None,
                    Some("/meta/multiplayer/lobby/lanDiscoveryPort".to_string()),
                );
            }
            if lobby.max_spectators > 16 {
                push_finding(
                    &mut findings,
                    "net-lobby-config-invalid",
                    format!(
                        "multiplayer lobby maxSpectators {} must be in 0..=16",
                        lobby.max_spectators
                    ),
                    None,
                    Some("/meta/multiplayer/lobby/maxSpectators".to_string()),
                );
            }
            if let Some(ref url) = lobby.relay_url {
                let host = url
                    .strip_prefix("ws://")
                    .or_else(|| url.strip_prefix("wss://"))
                    .unwrap_or("");
                if host.is_empty() || url.chars().any(char::is_whitespace) {
                    push_finding(
                        &mut findings,
                        "net-lobby-config-invalid",
                        format!(
                            "multiplayer lobby relayUrl '{url}' must start with ws:// or wss:// and include a host"
                        ),
                        None,
                        Some("/meta/multiplayer/lobby/relayUrl".to_string()),
                    );
                }
            }
            if let Some(ref code) = lobby.room_code {
                let valid = (1..=32).contains(&code.len())
                    && code
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
                if !valid {
                    push_finding(
                        &mut findings,
                        "net-lobby-config-invalid",
                        format!(
                            "multiplayer lobby roomCode '{code}' must be 1..=32 ASCII alphanumeric/'-'/'_' characters"
                        ),
                        None,
                        Some("/meta/multiplayer/lobby/roomCode".to_string()),
                    );
                }
            }
        }
    }

    // 3.4. Distribution metadata validation (v2.0.0)
    if let Some(dist) = manifest.and_then(|m| m.distribution.as_ref()) {
        validate_distribution_config(dist, &mut findings);
    }

    // 3.45. Manifest window configuration validation (v2.1.0)
    if let Some(win) = manifest.map(|m| &m.window) {
        if !(64..=7680).contains(&win.width) {
            push_finding(
                &mut findings,
                "window-config-invalid",
                format!("window.width {} must be in 64..=7680", win.width),
                None,
                Some("/window/width".to_string()),
            );
        }
        if !(64..=4320).contains(&win.height) {
            push_finding(
                &mut findings,
                "window-config-invalid",
                format!("window.height {} must be in 64..=4320", win.height),
                None,
                Some("/window/height".to_string()),
            );
        }
        if win.render_width.is_some() != win.render_height.is_some() {
            push_finding(
                &mut findings,
                "window-config-invalid",
                "window.renderWidth and window.renderHeight must both be set or both omitted"
                    .to_string(),
                None,
                Some("/window".to_string()),
            );
        }
        if let Some(rw) = win.render_width
            && !(64..=7680).contains(&rw)
        {
            push_finding(
                &mut findings,
                "window-config-invalid",
                format!("window.renderWidth {rw} must be in 64..=7680"),
                None,
                Some("/window/renderWidth".to_string()),
            );
        }
        if let Some(rh) = win.render_height
            && !(64..=4320).contains(&rh)
        {
            push_finding(
                &mut findings,
                "window-config-invalid",
                format!("window.renderHeight {rh} must be in 64..=4320"),
                None,
                Some("/window/renderHeight".to_string()),
            );
        }
    }

    // 3.5. Environment shadow & post-FX config checks (v1.1.0)
    if let Some(ref env) = doc.meta.environment {
        if let Some(ref shadows) = env.shadows {
            if !(256..=4096).contains(&shadows.resolution) || !shadows.resolution.is_power_of_two()
            {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!(
                        "shadow resolution {} must be a power of two in 256..=4096",
                        shadows.resolution
                    ),
                    None,
                    Some("/meta/environment/shadows/resolution".to_string()),
                );
            }
            if !shadows.ortho_extent.is_finite() || shadows.ortho_extent <= 0.0 {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!(
                        "shadow orthoExtent {} must be finite and > 0",
                        shadows.ortho_extent
                    ),
                    None,
                    Some("/meta/environment/shadows/orthoExtent".to_string()),
                );
            }
            if !shadows.bias.is_finite() || shadows.bias < 0.0 {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!("shadow bias {} must be finite and >= 0", shadows.bias),
                    None,
                    Some("/meta/environment/shadows/bias".to_string()),
                );
            }
            if !shadows.normal_bias.is_finite() || shadows.normal_bias < 0.0 {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!(
                        "shadow normalBias {} must be finite and >= 0",
                        shadows.normal_bias
                    ),
                    None,
                    Some("/meta/environment/shadows/normalBias".to_string()),
                );
            }
            if !shadows.softness.is_finite() || shadows.softness < 0.0 {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!(
                        "shadow softness {} must be finite and >= 0",
                        shadows.softness
                    ),
                    None,
                    Some("/meta/environment/shadows/softness".to_string()),
                );
            }
            if !shadows.strength.is_finite() || !(0.0..=1.0).contains(&shadows.strength) {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!(
                        "shadow strength {} must be finite and in 0.0..=1.0",
                        shadows.strength
                    ),
                    None,
                    Some("/meta/environment/shadows/strength".to_string()),
                );
            }
            if !(1..=3).contains(&shadows.cascades) {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!("shadow cascades {} must be in 1..=3", shadows.cascades),
                    None,
                    Some("/meta/environment/shadows/cascades".to_string()),
                );
            }
            if !shadows.cascade_lambda.is_finite() || !(0.0..=1.0).contains(&shadows.cascade_lambda)
            {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!(
                        "shadow cascadeLambda {} must be finite and in 0.0..=1.0",
                        shadows.cascade_lambda
                    ),
                    None,
                    Some("/meta/environment/shadows/cascadeLambda".to_string()),
                );
            }
            if !shadows.max_distance.is_finite() || shadows.max_distance <= 0.0 {
                push_finding(
                    &mut findings,
                    "shadow-config-invalid",
                    format!(
                        "shadow maxDistance {} must be finite and > 0",
                        shadows.max_distance
                    ),
                    None,
                    Some("/meta/environment/shadows/maxDistance".to_string()),
                );
            }
        }
        if let Some(ref post_fx) = env.post_fx {
            if !post_fx.exposure.is_finite() || post_fx.exposure <= 0.0 {
                push_finding(
                    &mut findings,
                    "postfx-config-invalid",
                    format!(
                        "postFx exposure {} must be finite and > 0",
                        post_fx.exposure
                    ),
                    None,
                    Some("/meta/environment/postFx/exposure".to_string()),
                );
            }
            if let Some(ref bloom) = post_fx.bloom {
                for (field, value) in [
                    ("threshold", bloom.threshold),
                    ("knee", bloom.knee),
                    ("intensity", bloom.intensity),
                    ("radius", bloom.radius),
                ] {
                    if !value.is_finite() || value < 0.0 {
                        push_finding(
                            &mut findings,
                            "postfx-config-invalid",
                            format!("postFx bloom.{field} {value} must be finite and >= 0"),
                            None,
                            Some(format!("/meta/environment/postFx/bloom/{field}")),
                        );
                    }
                }
            }
            if !post_fx.vignette.is_finite() || !(0.0..=1.0).contains(&post_fx.vignette) {
                push_finding(
                    &mut findings,
                    "postfx-config-invalid",
                    format!(
                        "postFx vignette {} must be finite and in 0.0..=1.0",
                        post_fx.vignette
                    ),
                    None,
                    Some("/meta/environment/postFx/vignette".to_string()),
                );
            }
            if !post_fx.saturation.is_finite() || !(0.0..=3.0).contains(&post_fx.saturation) {
                push_finding(
                    &mut findings,
                    "postfx-config-invalid",
                    format!(
                        "postFx saturation {} must be finite and in 0.0..=3.0",
                        post_fx.saturation
                    ),
                    None,
                    Some("/meta/environment/postFx/saturation".to_string()),
                );
            }
            if !post_fx.contrast.is_finite() || !(0.2..=3.0).contains(&post_fx.contrast) {
                push_finding(
                    &mut findings,
                    "postfx-config-invalid",
                    format!(
                        "postFx contrast {} must be finite and in 0.2..=3.0",
                        post_fx.contrast
                    ),
                    None,
                    Some("/meta/environment/postFx/contrast".to_string()),
                );
            }
            if !post_fx.chromatic_aberration.is_finite()
                || !(0.0..=0.05).contains(&post_fx.chromatic_aberration)
            {
                push_finding(
                    &mut findings,
                    "postfx-config-invalid",
                    format!(
                        "postFx chromaticAberration {} must be finite and in 0.0..=0.05",
                        post_fx.chromatic_aberration
                    ),
                    None,
                    Some("/meta/environment/postFx/chromaticAberration".to_string()),
                );
            }
            if let Some(ref ssao) = post_fx.ssao {
                if !ssao.radius.is_finite() || ssao.radius <= 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!("postFx ssao.radius {} must be finite and > 0", ssao.radius),
                        None,
                        Some("/meta/environment/postFx/ssao/radius".to_string()),
                    );
                }
                if !ssao.bias.is_finite() || ssao.bias < 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!("postFx ssao.bias {} must be finite and >= 0", ssao.bias),
                        None,
                        Some("/meta/environment/postFx/ssao/bias".to_string()),
                    );
                }
                if !ssao.intensity.is_finite() || ssao.intensity < 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx ssao.intensity {} must be finite and >= 0",
                            ssao.intensity
                        ),
                        None,
                        Some("/meta/environment/postFx/ssao/intensity".to_string()),
                    );
                }
                if !(8..=32).contains(&ssao.samples) {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!("postFx ssao.samples {} must be in 8..=32", ssao.samples),
                        None,
                        Some("/meta/environment/postFx/ssao/samples".to_string()),
                    );
                }
            }
            if let Some(ref ssr) = post_fx.ssr {
                if !(4..=128).contains(&ssr.max_steps) {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!("postFx ssr.maxSteps {} must be in 4..=128", ssr.max_steps),
                        None,
                        Some("/meta/environment/postFx/ssr/maxSteps".to_string()),
                    );
                }
                if !ssr.max_distance.is_finite() || ssr.max_distance <= 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx ssr.maxDistance {} must be finite and > 0",
                            ssr.max_distance
                        ),
                        None,
                        Some("/meta/environment/postFx/ssr/maxDistance".to_string()),
                    );
                }
                if !ssr.thickness.is_finite() || ssr.thickness <= 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx ssr.thickness {} must be finite and > 0",
                            ssr.thickness
                        ),
                        None,
                        Some("/meta/environment/postFx/ssr/thickness".to_string()),
                    );
                }
                if !ssr.max_roughness.is_finite() || !(0.0..=1.0).contains(&ssr.max_roughness) {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx ssr.maxRoughness {} must be finite and in 0.0..=1.0",
                            ssr.max_roughness
                        ),
                        None,
                        Some("/meta/environment/postFx/ssr/maxRoughness".to_string()),
                    );
                }
                if !ssr.intensity.is_finite() || ssr.intensity < 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx ssr.intensity {} must be finite and >= 0",
                            ssr.intensity
                        ),
                        None,
                        Some("/meta/environment/postFx/ssr/intensity".to_string()),
                    );
                }
            }
            if let Some(ref dof) = post_fx.dof {
                if !dof.focus_distance.is_finite() || dof.focus_distance <= 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx dof.focusDistance {} must be finite and > 0",
                            dof.focus_distance
                        ),
                        None,
                        Some("/meta/environment/postFx/dof/focusDistance".to_string()),
                    );
                }
                if !dof.focus_range.is_finite() || dof.focus_range <= 0.0 {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx dof.focusRange {} must be finite and > 0",
                            dof.focus_range
                        ),
                        None,
                        Some("/meta/environment/postFx/dof/focusRange".to_string()),
                    );
                }
                if !dof.max_blur.is_finite() || !(0.0..=16.0).contains(&dof.max_blur) {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx dof.maxBlur {} must be finite and in 0.0..=16.0",
                            dof.max_blur
                        ),
                        None,
                        Some("/meta/environment/postFx/dof/maxBlur".to_string()),
                    );
                }
                if !(8..=32).contains(&dof.bokeh_samples) {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx dof.bokehSamples {} must be in 8..=32",
                            dof.bokeh_samples
                        ),
                        None,
                        Some("/meta/environment/postFx/dof/bokehSamples".to_string()),
                    );
                }
            }
            if let Some(ref mb) = post_fx.motion_blur {
                if !mb.intensity.is_finite() || !(0.0..=2.0).contains(&mb.intensity) {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx motionBlur.intensity {} must be finite and in 0.0..=2.0",
                            mb.intensity
                        ),
                        None,
                        Some("/meta/environment/postFx/motionBlur/intensity".to_string()),
                    );
                }
                if !(4..=16).contains(&mb.samples) {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!("postFx motionBlur.samples {} must be in 4..=16", mb.samples),
                        None,
                        Some("/meta/environment/postFx/motionBlur/samples".to_string()),
                    );
                }
                if !mb.max_velocity.is_finite() || mb.max_velocity <= 0.0 || mb.max_velocity > 0.25
                {
                    push_finding(
                        &mut findings,
                        "postfx-config-invalid",
                        format!(
                            "postFx motionBlur.maxVelocity {} must be finite and in (0.0, 0.25]",
                            mb.max_velocity
                        ),
                        None,
                        Some("/meta/environment/postFx/motionBlur/maxVelocity".to_string()),
                    );
                }
            }
        }
        if let Some(ref ibl) = env.ibl {
            if !ibl.intensity.is_finite() || ibl.intensity < 0.0 {
                push_finding(
                    &mut findings,
                    "ibl-config-invalid",
                    format!("ibl intensity {} must be finite and >= 0", ibl.intensity),
                    None,
                    Some("/meta/environment/ibl/intensity".to_string()),
                );
            }
            if !ibl.rotation_deg.is_finite() {
                push_finding(
                    &mut findings,
                    "ibl-config-invalid",
                    format!("ibl rotationDeg {} must be finite", ibl.rotation_deg),
                    None,
                    Some("/meta/environment/ibl/rotationDeg".to_string()),
                );
            }
            if !(32..=512).contains(&ibl.resolution) || !ibl.resolution.is_power_of_two() {
                push_finding(
                    &mut findings,
                    "ibl-config-invalid",
                    format!(
                        "ibl resolution {} must be a power of two in 32..=512",
                        ibl.resolution
                    ),
                    None,
                    Some("/meta/environment/ibl/resolution".to_string()),
                );
            }
            if ibl.preset == IblPreset::Equirect
                && ibl
                    .environment_map
                    .as_deref()
                    .is_none_or(|p| p.trim().is_empty())
            {
                push_finding(
                    &mut findings,
                    "ibl-config-invalid",
                    "ibl preset 'equirect' requires a non-empty environmentMap asset reference",
                    None,
                    Some("/meta/environment/ibl/environmentMap".to_string()),
                );
            }
            if let Some(ref p) = ibl.environment_map
                && !p.trim().is_empty()
            {
                check_asset_ref(
                    &mut findings,
                    doc,
                    p,
                    None,
                    "/meta/environment/ibl/environmentMap",
                );
            }
        }
        if let Some(ref deferred) = env.deferred
            && !(8..=64).contains(&deferred.max_lights)
        {
            push_finding(
                &mut findings,
                "hd-render-config-invalid",
                format!(
                    "deferred maxLights {} must be in 8..=64",
                    deferred.max_lights
                ),
                None,
                Some("/meta/environment/deferred/maxLights".to_string()),
            );
        }
        if let Some(ref vg) = env.virtual_geometry {
            if !(16..=256).contains(&vg.cluster_size) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "virtualGeometry clusterSize {} must be in 16..=256",
                        vg.cluster_size
                    ),
                    None,
                    Some("/meta/environment/virtualGeometry/clusterSize".to_string()),
                );
            }
            if !vg.lod_bias.is_finite() || !(-4.0..=4.0).contains(&vg.lod_bias) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "virtualGeometry lodBias {} must be finite and in -4.0..=4.0",
                        vg.lod_bias
                    ),
                    None,
                    Some("/meta/environment/virtualGeometry/lodBias".to_string()),
                );
            }
            if !vg.error_threshold_px.is_finite() || !(0.25..=16.0).contains(&vg.error_threshold_px)
            {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "virtualGeometry errorThresholdPx {} must be finite and in 0.25..=16.0",
                        vg.error_threshold_px
                    ),
                    None,
                    Some("/meta/environment/virtualGeometry/errorThresholdPx".to_string()),
                );
            }
        }
        if let Some(ref gi) = env.gi {
            if !gi.intensity.is_finite() || !(0.0..=4.0).contains(&gi.intensity) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "gi intensity {} must be finite and in 0.0..=4.0",
                        gi.intensity
                    ),
                    None,
                    Some("/meta/environment/gi/intensity".to_string()),
                );
            }
            if !gi.max_distance.is_finite() || !(1.0..=64.0).contains(&gi.max_distance) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "gi maxDistance {} must be finite and in 1.0..=64.0",
                        gi.max_distance
                    ),
                    None,
                    Some("/meta/environment/gi/maxDistance".to_string()),
                );
            }
            if !(1..=16).contains(&gi.rays_per_pixel) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!("gi raysPerPixel {} must be in 1..=16", gi.rays_per_pixel),
                    None,
                    Some("/meta/environment/gi/raysPerPixel".to_string()),
                );
            }
            if !(1..=4).contains(&gi.bounces) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!("gi bounces {} must be in 1..=4", gi.bounces),
                    None,
                    Some("/meta/environment/gi/bounces".to_string()),
                );
            }
            if !(16..=64).contains(&gi.voxel_resolution) || !gi.voxel_resolution.is_power_of_two() {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "gi voxelResolution {} must be a power of two in 16..=64",
                        gi.voxel_resolution
                    ),
                    None,
                    Some("/meta/environment/gi/voxelResolution".to_string()),
                );
            }
        }
        if let Some(ref clouds) = env.clouds {
            if !clouds.coverage.is_finite() || !(0.0..=1.0).contains(&clouds.coverage) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "clouds coverage {} must be finite and in 0.0..=1.0",
                        clouds.coverage
                    ),
                    None,
                    Some("/meta/environment/clouds/coverage".to_string()),
                );
            }
            if !clouds.density.is_finite() || !(0.0..=4.0).contains(&clouds.density) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "clouds density {} must be finite and in 0.0..=4.0",
                        clouds.density
                    ),
                    None,
                    Some("/meta/environment/clouds/density".to_string()),
                );
            }
            if !clouds.altitude.is_finite() || !(10.0..=2000.0).contains(&clouds.altitude) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "clouds altitude {} must be finite and in 10.0..=2000.0",
                        clouds.altitude
                    ),
                    None,
                    Some("/meta/environment/clouds/altitude".to_string()),
                );
            }
            if !clouds.thickness.is_finite() || !(5.0..=1000.0).contains(&clouds.thickness) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "clouds thickness {} must be finite and in 5.0..=1000.0",
                        clouds.thickness
                    ),
                    None,
                    Some("/meta/environment/clouds/thickness".to_string()),
                );
            }
            if !clouds.wind_speed.is_finite() || !(-100.0..=100.0).contains(&clouds.wind_speed) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "clouds windSpeed {} must be finite and in -100.0..=100.0",
                        clouds.wind_speed
                    ),
                    None,
                    Some("/meta/environment/clouds/windSpeed".to_string()),
                );
            }
            let [wx, wz] = clouds.wind_dir;
            let len_sq = wx * wx + wz * wz;
            if !wx.is_finite() || !wz.is_finite() || !len_sq.is_finite() || len_sq <= 1e-12 {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "clouds windDir {:?} must be finite with non-zero length",
                        clouds.wind_dir
                    ),
                    None,
                    Some("/meta/environment/clouds/windDir".to_string()),
                );
            }
            if !(8..=64).contains(&clouds.steps) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!("clouds steps {} must be in 8..=64", clouds.steps),
                    None,
                    Some("/meta/environment/clouds/steps".to_string()),
                );
            }
            if !clouds.sun_scattering.is_finite() || !(0.0..=2.0).contains(&clouds.sun_scattering) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "clouds sunScattering {} must be finite and in 0.0..=2.0",
                        clouds.sun_scattering
                    ),
                    None,
                    Some("/meta/environment/clouds/sunScattering".to_string()),
                );
            }
        }
        if let Some(ref ocean) = env.ocean {
            if !ocean.water_level.is_finite() {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!("ocean waterLevel {} must be finite", ocean.water_level),
                    None,
                    Some("/meta/environment/ocean/waterLevel".to_string()),
                );
            }
            if !ocean.extent.is_finite() || !(10.0..=2000.0).contains(&ocean.extent) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean extent {} must be finite and in 10.0..=2000.0",
                        ocean.extent
                    ),
                    None,
                    Some("/meta/environment/ocean/extent".to_string()),
                );
            }
            if !ocean.wave_amplitude.is_finite() || !(0.0..=8.0).contains(&ocean.wave_amplitude) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean waveAmplitude {} must be finite and in 0.0..=8.0",
                        ocean.wave_amplitude
                    ),
                    None,
                    Some("/meta/environment/ocean/waveAmplitude".to_string()),
                );
            }
            if !ocean.wave_frequency.is_finite() || !(0.02..=4.0).contains(&ocean.wave_frequency) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean waveFrequency {} must be finite and in 0.02..=4.0",
                        ocean.wave_frequency
                    ),
                    None,
                    Some("/meta/environment/ocean/waveFrequency".to_string()),
                );
            }
            if !ocean.choppiness.is_finite() || !(0.0..=1.5).contains(&ocean.choppiness) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean choppiness {} must be finite and in 0.0..=1.5",
                        ocean.choppiness
                    ),
                    None,
                    Some("/meta/environment/ocean/choppiness".to_string()),
                );
            }
            if !ocean.wind_speed.is_finite() || !(0.0..=20.0).contains(&ocean.wind_speed) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean windSpeed {} must be finite and in 0.0..=20.0",
                        ocean.wind_speed
                    ),
                    None,
                    Some("/meta/environment/ocean/windSpeed".to_string()),
                );
            }
            if !is_valid_hex_color(&ocean.deep_color) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean deepColor '{}' is not a valid hex color",
                        ocean.deep_color
                    ),
                    None,
                    Some("/meta/environment/ocean/deepColor".to_string()),
                );
            }
            if !is_valid_hex_color(&ocean.shallow_color) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean shallowColor '{}' is not a valid hex color",
                        ocean.shallow_color
                    ),
                    None,
                    Some("/meta/environment/ocean/shallowColor".to_string()),
                );
            }
            if !ocean.foam_strength.is_finite() || !(0.0..=2.0).contains(&ocean.foam_strength) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean foamStrength {} must be finite and in 0.0..=2.0",
                        ocean.foam_strength
                    ),
                    None,
                    Some("/meta/environment/ocean/foamStrength".to_string()),
                );
            }
            if !ocean.absorption.is_finite() || !(0.01..=4.0).contains(&ocean.absorption) {
                push_finding(
                    &mut findings,
                    "hd-render-config-invalid",
                    format!(
                        "ocean absorption {} must be finite and in 0.01..=4.0",
                        ocean.absorption
                    ),
                    None,
                    Some("/meta/environment/ocean/absorption".to_string()),
                );
            }
        }
        if let Some(m) = manifest
            && m.render.profile == "standard"
        {
            let mut hd_blocks = Vec::new();
            if env.deferred.as_ref().is_some_and(|c| c.enabled) {
                hd_blocks.push("deferred");
            }
            if env.virtual_geometry.as_ref().is_some_and(|c| c.enabled) {
                hd_blocks.push("virtualGeometry");
            }
            if env.gi.as_ref().is_some_and(|c| c.enabled) {
                hd_blocks.push("gi");
            }
            if env.clouds.as_ref().is_some_and(|c| c.enabled) {
                hd_blocks.push("clouds");
            }
            if env.ocean.as_ref().is_some_and(|c| c.enabled) {
                hd_blocks.push("ocean");
            }
            if env
                .dxr
                .as_ref()
                .is_some_and(|c| c.enabled && c.mode != zulvox_contract::RayTracingMode::Off)
            {
                hd_blocks.push("dxr");
            }
            if !hd_blocks.is_empty() {
                let meta = zulvox_contract::find_rule("hd-render-config-invalid");
                findings.push(Finding {
                    code: "hd-render-config-invalid".to_string(),
                    severity: RuleSeverity::Warning,
                    message: format!(
                        "hd-render-config-invalid: manifest.render.profile is 'standard', so HD environment passes [{}] will be suppressed (set render.profile to 'hd' to enable them)",
                        hd_blocks.join(", ")
                    ),
                    entity_id: None,
                    path: Some("/meta/environment".to_string()),
                    remediation: meta.map(|r| r.remediation.to_string()).unwrap_or_default(),
                });
            }
        }
        if let Some(ref dxr) = env.dxr {
            if !(1..=8).contains(&dxr.gi_rays_per_pixel) {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!(
                        "dxr giRaysPerPixel {} must be in 1..=8",
                        dxr.gi_rays_per_pixel
                    ),
                    None,
                    Some("/meta/environment/dxr/giRaysPerPixel".to_string()),
                );
            }
            if !dxr.gi_intensity.is_finite() || !(0.0..=4.0).contains(&dxr.gi_intensity) {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!(
                        "dxr giIntensity {} must be finite and in 0.0..=4.0",
                        dxr.gi_intensity
                    ),
                    None,
                    Some("/meta/environment/dxr/giIntensity".to_string()),
                );
            }
            if !dxr.reflection_max_roughness.is_finite()
                || !(0.0..=1.0).contains(&dxr.reflection_max_roughness)
            {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!(
                        "dxr reflectionMaxRoughness {} must be finite and in 0.0..=1.0",
                        dxr.reflection_max_roughness
                    ),
                    None,
                    Some("/meta/environment/dxr/reflectionMaxRoughness".to_string()),
                );
            }
            if !dxr.reflection_intensity.is_finite()
                || !(0.0..=2.0).contains(&dxr.reflection_intensity)
            {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!(
                        "dxr reflectionIntensity {} must be finite and in 0.0..=2.0",
                        dxr.reflection_intensity
                    ),
                    None,
                    Some("/meta/environment/dxr/reflectionIntensity".to_string()),
                );
            }
            if !dxr.max_distance.is_finite() || !(1.0..=500.0).contains(&dxr.max_distance) {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!(
                        "dxr maxDistance {} must be finite and in 1.0..=500.0",
                        dxr.max_distance
                    ),
                    None,
                    Some("/meta/environment/dxr/maxDistance".to_string()),
                );
            }
            if !(1..=8).contains(&dxr.path_trace_bounces) {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!(
                        "dxr pathTraceBounces {} must be in 1..=8",
                        dxr.path_trace_bounces
                    ),
                    None,
                    Some("/meta/environment/dxr/pathTraceBounces".to_string()),
                );
            }
            if dxr.svgf_passes > 5 {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!("dxr svgfPasses {} must be in 0..=5", dxr.svgf_passes),
                    None,
                    Some("/meta/environment/dxr/svgfPasses".to_string()),
                );
            }
            if !(1..=16).contains(&dxr.path_trace_spp) {
                push_finding(
                    &mut findings,
                    "dxr-config-invalid",
                    format!("dxr pathTraceSpp {} must be in 1..=16", dxr.path_trace_spp),
                    None,
                    Some("/meta/environment/dxr/pathTraceSpp".to_string()),
                );
            }
        }
    }

    // 4. Asset declaration checks
    let mut validated_shaders = BTreeSet::new();
    for (key, decl) in &doc.assets {
        if decl.path.starts_with("builtin:") {
            if !is_builtin_asset(&decl.path) {
                push_finding(
                    &mut findings,
                    "asset-builtin-unknown",
                    format!("asset '{key}' uses unknown built-in path '{}'", decl.path),
                    None,
                    Some(format!("/assets/{key}/path")),
                );
            }
        } else if !is_safe_relative_path(&decl.path) {
            push_finding(
                &mut findings,
                "asset-path-not-relative",
                format!(
                    "asset '{key}' path '{}' must be project-relative",
                    decl.path
                ),
                None,
                Some(format!("/assets/{key}/path")),
            );
        } else if let Some(root) = project_root {
            let full = root.join(&decl.path);
            if !full.is_file() {
                push_finding(
                    &mut findings,
                    "asset-file-missing",
                    format!("asset '{key}' file '{}' not found", decl.path),
                    None,
                    Some(format!("/assets/{key}/path")),
                );
            } else if decl.kind == AssetKind::Texture
                && decl.path.to_ascii_lowercase().ends_with(".ktx2")
            {
                match std::fs::read(&full) {
                    Ok(bytes) => {
                        validate_ktx2_bytes(&mut findings, key, &decl.path, &bytes);
                    }
                    Err(err) => {
                        push_finding(
                            &mut findings,
                            "texture-ktx2-invalid",
                            format!("failed to read KTX2 texture '{}': {err}", decl.path),
                            None,
                            Some(format!("/assets/{key}/path")),
                        );
                    }
                }
            } else if decl.kind == AssetKind::Shader {
                validated_shaders.insert(key.clone());
                match std::fs::read_to_string(&full) {
                    Ok(source) => {
                        let rep = validate_wgsl_source(&source, Some(&decl.path));
                        findings.extend(rep.findings);
                    }
                    Err(err) => {
                        push_finding(
                            &mut findings,
                            "shader-invalid",
                            format!("failed to read shader '{}': {err}", decl.path),
                            None,
                            Some(format!("/assets/{key}/path")),
                        );
                    }
                }
            } else if decl.kind == AssetKind::Behavior {
                match std::fs::read_to_string(&full) {
                    Ok(raw) => match parse_behavior_tree_json(&raw) {
                        Ok(bt) => {
                            validate_behavior_tree_doc(&mut findings, key, &bt, None);
                        }
                        Err(err) => push_finding(
                            &mut findings,
                            "behavior-invalid",
                            format!("invalid behavior tree '{}': {err}", decl.path),
                            None,
                            Some(format!("/assets/{key}/path")),
                        ),
                    },
                    Err(err) => push_finding(
                        &mut findings,
                        "behavior-invalid",
                        format!("failed to read behavior tree '{}': {err}", decl.path),
                        None,
                        Some(format!("/assets/{key}/path")),
                    ),
                }
            } else if decl.kind == AssetKind::Dialogue {
                match std::fs::read_to_string(&full) {
                    Ok(raw) => match parse_dialogue_json(&raw) {
                        Ok(dlg) => {
                            validate_dialogue_doc(&mut findings, key, &dlg, doc, None);
                        }
                        Err(err) => push_finding(
                            &mut findings,
                            "dialogue-invalid",
                            format!("invalid dialogue graph '{}': {err}", decl.path),
                            None,
                            Some(format!("/assets/{key}/path")),
                        ),
                    },
                    Err(err) => push_finding(
                        &mut findings,
                        "dialogue-invalid",
                        format!("failed to read dialogue graph '{}': {err}", decl.path),
                        None,
                        Some(format!("/assets/{key}/path")),
                    ),
                }
            } else if decl.kind == AssetKind::Lut {
                match std::fs::read_to_string(&full) {
                    Ok(raw) => {
                        if let Err(err) = validate_cube_lut_text(&raw) {
                            push_finding(
                                &mut findings,
                                "postfx-volume-invalid",
                                format!("invalid .cube 3D LUT '{}': {err}", decl.path),
                                None,
                                Some(format!("/assets/{key}/path")),
                            );
                        }
                    }
                    Err(err) => push_finding(
                        &mut findings,
                        "postfx-volume-invalid",
                        format!("failed to read .cube LUT '{}': {err}", decl.path),
                        None,
                        Some(format!("/assets/{key}/path")),
                    ),
                }
            } else if decl.kind == AssetKind::Items {
                match std::fs::read_to_string(&full) {
                    Ok(raw) => match parse_items_json(&raw) {
                        Ok(db) => {
                            validate_item_database_doc(&mut findings, key, &db, None);
                        }
                        Err(err) => push_finding(
                            &mut findings,
                            "items-inventory-invalid",
                            format!("invalid items database '{}': {err}", decl.path),
                            None,
                            Some(format!("/assets/{key}/path")),
                        ),
                    },
                    Err(err) => push_finding(
                        &mut findings,
                        "items-inventory-invalid",
                        format!("failed to read items database '{}': {err}", decl.path),
                        None,
                        Some(format!("/assets/{key}/path")),
                    ),
                }
            } else if decl.kind == AssetKind::SpriteSheet {
                match std::fs::read_to_string(&full) {
                    Ok(raw) => match parse_spritesheet_json(&raw) {
                        Ok(sheet) => {
                            validate_spritesheet_doc(&mut findings, key, &sheet, doc, None);
                        }
                        Err(err) => push_finding(
                            &mut findings,
                            "spritesheet-invalid",
                            format!("invalid spritesheet '{}': {err}", decl.path),
                            None,
                            Some(format!("/assets/{key}/path")),
                        ),
                    },
                    Err(err) => push_finding(
                        &mut findings,
                        "spritesheet-invalid",
                        format!("failed to read spritesheet '{}': {err}", decl.path),
                        None,
                        Some(format!("/assets/{key}/path")),
                    ),
                }
            } else if decl.kind == AssetKind::Font {
                validate_font_file_on_disk(
                    &mut findings,
                    doc,
                    root,
                    &full,
                    &decl.path,
                    None,
                    &format!("/assets/{key}/path"),
                );
            } else if decl.kind == AssetKind::Material {
                match std::fs::read_to_string(&full) {
                    Ok(raw) => match parse_material_json(&raw) {
                        Ok(mat) => {
                            validate_material_doc(&mut findings, key, &mat, doc);
                        }
                        Err(err) => push_finding(
                            &mut findings,
                            "material-invalid",
                            format!("invalid material '{}': {err}", decl.path),
                            None,
                            Some(format!("/assets/{key}/path")),
                        ),
                    },
                    Err(err) => push_finding(
                        &mut findings,
                        "material-invalid",
                        format!("failed to read material '{}': {err}", decl.path),
                        None,
                        Some(format!("/assets/{key}/path")),
                    ),
                }
            }
        }
    }

    // 5. Index entity IDs & check empty/duplicates
    let mut id_set = BTreeSet::new();
    let mut parent_map: BTreeMap<&str, &str> = BTreeMap::new();
    for (idx, ent) in doc.entities.iter().enumerate() {
        if ent.id.trim().is_empty() {
            push_finding(
                &mut findings,
                "empty-entity-id",
                format!("entity at index {idx} has an empty id"),
                None,
                Some(format!("/entities/{idx}/id")),
            );
            continue;
        }
        if !id_set.insert(ent.id.as_str()) {
            push_finding(
                &mut findings,
                "duplicate-entity-id",
                format!("duplicate entity id '{}'", ent.id),
                Some(&ent.id),
                Some(format!("/entities/{idx}/id")),
            );
        }
        if let Some(ref p) = ent.parent {
            parent_map.insert(ent.id.as_str(), p.as_str());
        }
    }

    // 6. Parent references & cycle detection
    for (idx, ent) in doc.entities.iter().enumerate() {
        if let Some(ref p) = ent.parent
            && !id_set.contains(p.as_str())
        {
            push_finding(
                &mut findings,
                "dangling-parent",
                format!("entity '{}' references missing parent '{p}'", ent.id),
                Some(&ent.id),
                Some(format!("/entities/{idx}/parent")),
            );
        }
    }
    for ent in &doc.entities {
        let mut visited = BTreeSet::new();
        let mut cur = ent.id.as_str();
        visited.insert(cur);
        while let Some(&next) = parent_map.get(cur) {
            if !visited.insert(next) {
                push_finding(
                    &mut findings,
                    "parent-cycle",
                    format!("parent chain for entity '{}' cycles at '{next}'", ent.id),
                    Some(&ent.id),
                    None,
                );
                break;
            }
            cur = next;
        }
    }

    // 7. Per-entity checks
    let mut primary_cameras = 0usize;
    let mut player_spawns = 0usize;
    let mut light_count = 0usize;
    let mut mesh_count = 0usize;
    let mut ordered_goals: Vec<u32> = Vec::new();
    let mut checked_prefabs = BTreeSet::new();
    let mut camera_player_indices: BTreeMap<u8, String> = BTreeMap::new();

    for (idx, ent) in doc.entities.iter().enumerate() {
        let eid = ent.id.as_str();
        let t = &ent.transform;

        if let Some(ref rel_path) = ent.prefab {
            if !is_safe_relative_path(rel_path) {
                push_finding(
                    &mut findings,
                    "asset-path-not-relative",
                    format!("entity '{eid}' prefab path '{rel_path}' must be project-relative"),
                    Some(eid),
                    Some(format!("/entities/{idx}/prefab")),
                );
            } else if let Some(root) = project_root {
                let mut visiting = Vec::new();
                validate_prefab_file(
                    rel_path,
                    root,
                    Some(eid),
                    &format!("/entities/{idx}/prefab"),
                    &mut visiting,
                    &mut checked_prefabs,
                    &mut findings,
                );
            }
        }

        // Transform finiteness
        let all_finite = t.position.iter().all(|v| v.is_finite())
            && t.rotation.iter().all(|v| v.is_finite())
            && t.scale.iter().all(|v| v.is_finite());
        if !all_finite {
            push_finding(
                &mut findings,
                "transform-not-finite",
                format!("entity '{eid}' has non-finite transform values"),
                Some(eid),
                Some(format!("/entities/{idx}/transform")),
            );
        } else {
            // Scale zero check
            if t.scale.contains(&0.0) {
                push_finding(
                    &mut findings,
                    "scale-zero",
                    format!("entity '{eid}' has a zero scale axis"),
                    Some(eid),
                    Some(format!("/entities/{idx}/transform/scale")),
                );
            }
            // Unit quaternion check
            let qlen = (t.rotation[0] * t.rotation[0]
                + t.rotation[1] * t.rotation[1]
                + t.rotation[2] * t.rotation[2]
                + t.rotation[3] * t.rotation[3])
                .sqrt();
            if (qlen - 1.0).abs() > 1e-3 {
                push_finding(
                    &mut findings,
                    "rotation-not-unit",
                    format!(
                        "entity '{eid}' rotation quaternion length is {qlen:.6} (expected 1.0)"
                    ),
                    Some(eid),
                    Some(format!("/entities/{idx}/transform/rotation")),
                );
            }
            // Bounds check
            if let Some(ref b) = doc.meta.bounds
                && (t.position[0] < b.min[0]
                    || t.position[0] > b.max[0]
                    || t.position[1] < b.min[1]
                    || t.position[1] > b.max[1]
                    || t.position[2] < b.min[2]
                    || t.position[2] > b.max[2])
            {
                push_finding(
                    &mut findings,
                    "out-of-bounds",
                    format!(
                        "entity '{eid}' position {:?} is outside meta.bounds",
                        t.position
                    ),
                    Some(eid),
                    Some(format!("/entities/{idx}/transform/position")),
                );
            }
        }

        // Cross-component flags
        let mut collider_ref = None;
        let mut has_dynamic_body = false;
        let mut has_trigger = false;

        for comp in ent.components.0.values() {
            match comp {
                Component::Camera(cam) => {
                    if cam.primary {
                        primary_cameras += 1;
                    }
                    if let Some(ref target) = cam.target
                        && !id_set.contains(target.as_str())
                    {
                        push_finding(
                            &mut findings,
                            "dangling-target",
                            format!("camera on '{eid}' targets missing entity '{target}'"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/camera/target")),
                        );
                    }
                    if let Some(fov) = cam.fov
                        && (!fov.is_finite() || fov <= 0.0 || fov >= 180.0)
                    {
                        push_finding(
                            &mut findings,
                            "camera-projection-invalid",
                            format!("camera fov {fov} must be in (0, 180)"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/camera/fov")),
                        );
                    }
                    if let Some(os) = cam.ortho_size
                        && (!os.is_finite() || os <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "camera-projection-invalid",
                            format!("camera orthoSize {os} must be > 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/camera/orthoSize")),
                        );
                    }
                    if let Some(ppu) = cam.pixels_per_unit
                        && (!ppu.is_finite() || ppu <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "camera-projection-invalid",
                            format!("camera pixelsPerUnit {ppu} must be > 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/camera/pixelsPerUnit")),
                        );
                    }
                    let near = cam.near.unwrap_or(0.1);
                    let far = cam.far.unwrap_or(1000.0);
                    if !near.is_finite() || !far.is_finite() || near <= 0.0 || far <= near {
                        push_finding(
                            &mut findings,
                            "camera-projection-invalid",
                            format!("camera near={near}, far={far} must satisfy 0 < near < far"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/camera")),
                        );
                    }
                    if let Some(pidx) = cam.player_index {
                        if pidx > 3 || (mp_cfg.is_some() && pidx >= max_players_limit) {
                            push_finding(
                                &mut findings,
                                "multiplayer-config-invalid",
                                format!(
                                    "camera playerIndex {pidx} must be in 0..=3 and < maxPlayers ({max_players_limit})"
                                ),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/camera/playerIndex")),
                            );
                        } else if let Some(prev) =
                            camera_player_indices.insert(pidx, eid.to_string())
                        {
                            push_finding(
                                &mut findings,
                                "multiplayer-config-invalid",
                                format!(
                                    "duplicate camera playerIndex {pidx} on '{prev}' and '{eid}'"
                                ),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/camera/playerIndex")),
                            );
                        }
                    }
                }
                Component::Mesh(mesh) => {
                    mesh_count += 1;
                    check_asset_ref(
                        &mut findings,
                        doc,
                        &mesh.asset,
                        Some(eid),
                        &format!("/entities/{idx}/components/mesh/asset"),
                    );
                    if let Some(ref outline) = mesh.outline {
                        validate_outline_config(
                            &mut findings,
                            outline,
                            eid,
                            &format!("/entities/{idx}/components/mesh/outline"),
                        );
                    }
                    if let Some(ref mat) = mesh.material {
                        match doc.assets.get(mat) {
                            Some(decl) if decl.kind != AssetKind::Material => push_finding(
                                &mut findings,
                                "material-invalid",
                                format!(
                                    "mesh.material '{mat}' must reference an asset with kind 'material' (got {:?})",
                                    decl.kind
                                ),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/mesh/material")),
                            ),
                            _ => check_asset_ref(
                                &mut findings,
                                doc,
                                mat,
                                Some(eid),
                                &format!("/entities/{idx}/components/mesh/material"),
                            ),
                        }
                    }
                    for (field, map_opt) in [
                        ("albedoMap", &mesh.albedo_map),
                        ("normalMap", &mesh.normal_map),
                        ("metallicRoughnessMap", &mesh.metallic_roughness_map),
                        ("emissiveMap", &mesh.emissive_map),
                        ("aoMap", &mesh.ao_map),
                    ] {
                        if let Some(key) = map_opt {
                            check_asset_ref(
                                &mut findings,
                                doc,
                                key,
                                Some(eid),
                                &format!("/entities/{idx}/components/mesh/{field}"),
                            );
                        }
                    }
                    if let Some(metallic) = mesh.metallic
                        && (!metallic.is_finite() || !(0.0..=1.0).contains(&metallic))
                    {
                        push_finding(
                            &mut findings,
                            "pbr-material-invalid",
                            format!("mesh metallic {metallic} must be finite and in 0.0..=1.0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/mesh/metallic")),
                        );
                    }
                    if let Some(roughness) = mesh.roughness
                        && (!roughness.is_finite() || !(0.0..=1.0).contains(&roughness))
                    {
                        push_finding(
                            &mut findings,
                            "pbr-material-invalid",
                            format!("mesh roughness {roughness} must be finite and in 0.0..=1.0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/mesh/roughness")),
                        );
                    }
                    if let Some(normal_scale) = mesh.normal_scale
                        && (!normal_scale.is_finite() || normal_scale < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "pbr-material-invalid",
                            format!("mesh normalScale {normal_scale} must be finite and >= 0.0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/mesh/normalScale")),
                        );
                    }
                    if let Some(ref emissive) = mesh.emissive
                        && !is_valid_hex_color(emissive)
                    {
                        push_finding(
                            &mut findings,
                            "pbr-material-invalid",
                            format!("mesh emissive '{emissive}' is not a valid hex color"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/mesh/emissive")),
                        );
                    }
                    if let Some(emissive_strength) = mesh.emissive_strength
                        && (!emissive_strength.is_finite() || emissive_strength < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "pbr-material-invalid",
                            format!(
                                "mesh emissiveStrength {emissive_strength} must be finite and >= 0.0"
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/mesh/emissiveStrength")),
                        );
                    }
                    if let Some(ref shader_key) = mesh.shader {
                        let field_path = format!("/entities/{idx}/components/mesh/shader");
                        match doc.assets.get(shader_key) {
                            None => {
                                let hint = if shader_key.ends_with(".wgsl")
                                    || shader_key.contains('/')
                                    || shader_key.contains('\\')
                                {
                                    " (hint: mesh.shader requires a scene.assets key with kind: 'shader', not a raw file path)"
                                } else {
                                    ""
                                };
                                push_finding(
                                    &mut findings,
                                    "dangling-asset",
                                    format!(
                                        "shader key '{shader_key}' is not declared in scene.assets{hint}"
                                    ),
                                    Some(eid),
                                    Some(field_path),
                                );
                            }
                            Some(decl) if decl.kind != AssetKind::Shader => {
                                push_finding(
                                    &mut findings,
                                    "shader-invalid",
                                    format!(
                                        "asset '{shader_key}' has kind '{:?}', expected 'Shader'",
                                        decl.kind
                                    ),
                                    Some(eid),
                                    Some(field_path),
                                );
                            }
                            Some(decl) => {
                                if !validated_shaders.contains(shader_key)
                                    && let Some(root) = project_root
                                    && is_safe_relative_path(&decl.path)
                                {
                                    let full = root.join(&decl.path);
                                    if full.is_file() {
                                        validated_shaders.insert(shader_key.clone());
                                        match std::fs::read_to_string(&full) {
                                            Ok(source) => {
                                                let rep =
                                                    validate_wgsl_source(&source, Some(&decl.path));
                                                findings.extend(rep.findings);
                                            }
                                            Err(err) => {
                                                push_finding(
                                                    &mut findings,
                                                    "shader-invalid",
                                                    format!(
                                                        "failed to read shader '{}': {err}",
                                                        decl.path
                                                    ),
                                                    Some(eid),
                                                    Some(field_path),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Component::Sprite(sprite) => {
                    if let Some(ref asset) = sprite.asset {
                        check_asset_ref(
                            &mut findings,
                            doc,
                            asset,
                            Some(eid),
                            &format!("/entities/{idx}/components/sprite/asset"),
                        );
                    }
                    if let Some(ref nm) = sprite.normal_map {
                        check_asset_ref(
                            &mut findings,
                            doc,
                            nm,
                            Some(eid),
                            &format!("/entities/{idx}/components/sprite/normalMap"),
                        );
                    }
                    if let Some(ref outline) = sprite.outline {
                        validate_outline_config(
                            &mut findings,
                            outline,
                            eid,
                            &format!("/entities/{idx}/components/sprite/outline"),
                        );
                    }
                    if let Some(ref shader_key) = sprite.shader {
                        let field_path = format!("/entities/{idx}/components/sprite/shader");
                        match doc.assets.get(shader_key) {
                            None => {
                                let hint = if shader_key.ends_with(".wgsl")
                                    || shader_key.contains('/')
                                    || shader_key.contains('\\')
                                {
                                    " (hint: sprite.shader requires a scene.assets key with kind: 'shader', not a raw file path)"
                                } else {
                                    ""
                                };
                                push_finding(
                                    &mut findings,
                                    "dangling-asset",
                                    format!(
                                        "shader key '{shader_key}' is not declared in scene.assets{hint}"
                                    ),
                                    Some(eid),
                                    Some(field_path),
                                );
                            }
                            Some(decl) if decl.kind != AssetKind::Shader => {
                                push_finding(
                                    &mut findings,
                                    "shader-invalid",
                                    format!(
                                        "asset '{shader_key}' has kind '{:?}', expected 'Shader'",
                                        decl.kind
                                    ),
                                    Some(eid),
                                    Some(field_path),
                                );
                            }
                            Some(decl) => {
                                if !validated_shaders.contains(shader_key)
                                    && let Some(root) = project_root
                                    && is_safe_relative_path(&decl.path)
                                {
                                    let full = root.join(&decl.path);
                                    if full.is_file() {
                                        validated_shaders.insert(shader_key.clone());
                                        match std::fs::read_to_string(&full) {
                                            Ok(source) => {
                                                let rep =
                                                    validate_wgsl_source(&source, Some(&decl.path));
                                                findings.extend(rep.findings);
                                            }
                                            Err(err) => {
                                                push_finding(
                                                    &mut findings,
                                                    "shader-invalid",
                                                    format!(
                                                        "failed to read shader '{}': {err}",
                                                        decl.path
                                                    ),
                                                    Some(eid),
                                                    Some(field_path),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (param_name, vec4) in &sprite.shader_params {
                        if !vec4.iter().all(|v| v.is_finite()) {
                            push_finding(
                                &mut findings,
                                "shader-invalid",
                                format!(
                                    "sprite shaderParams['{param_name}'] contains non-finite values"
                                ),
                                Some(eid),
                                Some(format!(
                                    "/entities/{idx}/components/sprite/shaderParams/{param_name}"
                                )),
                            );
                        }
                    }
                    if let Some(ref lut_key) = sprite.palette_lut {
                        let lut_path = format!("/entities/{idx}/components/sprite/paletteLut");
                        if lut_key.starts_with("builtin:") {
                            check_asset_ref(&mut findings, doc, lut_key, Some(eid), &lut_path);
                        } else {
                            match doc.assets.get(lut_key) {
                                None => {
                                    check_asset_ref(
                                        &mut findings,
                                        doc,
                                        lut_key,
                                        Some(eid),
                                        &lut_path,
                                    );
                                }
                                Some(decl) if decl.kind != AssetKind::Texture => {
                                    push_finding(
                                        &mut findings,
                                        "dangling-asset",
                                        format!(
                                            "sprite paletteLut '{lut_key}' has kind '{:?}', expected 'Texture'",
                                            decl.kind
                                        ),
                                        Some(eid),
                                        Some(lut_path),
                                    );
                                }
                                Some(_) => {}
                            }
                        }
                    }
                }
                Component::Tilemap(tm) => {
                    check_asset_ref(
                        &mut findings,
                        doc,
                        &tm.tileset,
                        Some(eid),
                        &format!("/entities/{idx}/components/tilemap/tileset"),
                    );
                    if let Some(ref nt) = tm.normal_tileset {
                        check_asset_ref(
                            &mut findings,
                            doc,
                            nt,
                            Some(eid),
                            &format!("/entities/{idx}/components/tilemap/normalTileset"),
                        );
                    }
                }
                Component::Collider(col) => {
                    collider_ref = Some(col);
                    // Space mismatch
                    match doc.meta.space {
                        SceneSpace::ThreeD if col.shape.is_2d() => {
                            push_finding(
                                &mut findings,
                                "collider-dimension-mismatch",
                                format!("2D collider '{:?}' used in 3D scene", col.shape),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/collider/shape")),
                            );
                        }
                        SceneSpace::TwoD if col.shape.is_3d_only() => {
                            push_finding(
                                &mut findings,
                                "collider-dimension-mismatch",
                                format!("3D collider '{:?}' used in 2D scene", col.shape),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/collider/shape")),
                            );
                        }
                        _ => {}
                    }
                    // Shape dimension validity
                    use zulvox_contract::ColliderShape;
                    match col.shape {
                        ColliderShape::Box | ColliderShape::Rect2d => {
                            let ok = col.size.is_some_and(|s| {
                                let dims = if col.shape == ColliderShape::Rect2d {
                                    &s[..2]
                                } else {
                                    &s[..]
                                };
                                dims.iter().all(|&v| v.is_finite() && v > 0.0)
                            });
                            if !ok {
                                push_finding(
                                    &mut findings,
                                    "collider-shape-invalid",
                                    format!(
                                        "{:?} collider requires positive finite `size`",
                                        col.shape
                                    ),
                                    Some(eid),
                                    Some(format!("/entities/{idx}/components/collider/size")),
                                );
                            }
                        }
                        ColliderShape::Sphere | ColliderShape::Circle2d => {
                            let ok = col.radius.is_some_and(|r| r.is_finite() && r > 0.0);
                            if !ok {
                                push_finding(
                                    &mut findings,
                                    "collider-shape-invalid",
                                    format!(
                                        "{:?} collider requires positive finite `radius`",
                                        col.shape
                                    ),
                                    Some(eid),
                                    Some(format!("/entities/{idx}/components/collider/radius")),
                                );
                            }
                        }
                        ColliderShape::Capsule
                        | ColliderShape::Capsule2d
                        | ColliderShape::Cylinder => {
                            let r_ok = col.radius.is_some_and(|r| r.is_finite() && r > 0.0);
                            let h_ok = col.height.is_some_and(|h| h.is_finite() && h > 0.0);
                            if !r_ok || !h_ok {
                                push_finding(
                                    &mut findings,
                                    "collider-shape-invalid",
                                    format!(
                                        "{:?} collider requires positive finite `radius` and `height`",
                                        col.shape
                                    ),
                                    Some(eid),
                                    Some(format!("/entities/{idx}/components/collider")),
                                );
                            }
                        }
                        ColliderShape::Trimesh | ColliderShape::Heightfield => {}
                    }
                    if let Some(f) = col.friction
                        && (!f.is_finite() || f < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "collider-shape-invalid",
                            format!("collider friction {f} must be >= 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/collider/friction")),
                        );
                    }
                    if let Some(r) = col.restitution
                        && (!r.is_finite() || !(0.0..=1.0).contains(&r))
                    {
                        push_finding(
                            &mut findings,
                            "collider-shape-invalid",
                            format!("collider restitution {r} must be in 0..=1"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/collider/restitution")),
                        );
                    }
                    if col.collision_layer == 0 {
                        push_finding(
                            &mut findings,
                            "collision-layer-invalid",
                            format!(
                                "entity '{eid}' collider collisionLayer must be non-zero (collisionMask: 0 is allowed)"
                            ),
                            Some(eid),
                            Some(format!(
                                "/entities/{idx}/components/collider/collisionLayer"
                            )),
                        );
                    }
                }
                Component::RigidBody(rb) => {
                    if rb.kind == RigidBodyKind::Dynamic {
                        has_dynamic_body = true;
                    }
                }
                Component::Controller(ctrl) => {
                    match doc.meta.space {
                        SceneSpace::ThreeD if ctrl.kind.is_2d() => {
                            push_finding(
                                &mut findings,
                                "controller-invalid",
                                format!(
                                    "2D controller '{:?}' cannot be used in a 3D scene",
                                    ctrl.kind
                                ),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/controller/kind")),
                            );
                        }
                        SceneSpace::TwoD if !ctrl.kind.is_2d() => {
                            push_finding(
                                &mut findings,
                                "controller-invalid",
                                format!(
                                    "3D controller '{:?}' cannot be used in a 2D scene",
                                    ctrl.kind
                                ),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/controller/kind")),
                            );
                        }
                        _ => {}
                    }
                    if !ctrl.speed.is_finite() || ctrl.speed < 0.0 {
                        push_finding(
                            &mut findings,
                            "controller-invalid",
                            format!("controller speed {} must be finite and >= 0", ctrl.speed),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/controller/speed")),
                        );
                    }
                    if !ctrl.jump.is_finite() || ctrl.jump < 0.0 {
                        push_finding(
                            &mut findings,
                            "controller-invalid",
                            format!("controller jump {} must be finite and >= 0", ctrl.jump),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/controller/jump")),
                        );
                    }
                    if let Some(g) = ctrl.gravity
                        && (!g.is_finite() || g < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "controller-invalid",
                            format!("controller gravity {g} must be finite and >= 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/controller/gravity")),
                        );
                    }
                    if !ctrl.coyote_time_s.is_finite() || !(0.0..=2.0).contains(&ctrl.coyote_time_s)
                    {
                        push_finding(
                            &mut findings,
                            "input-binding-invalid",
                            format!(
                                "controller coyoteTimeS {} must be finite in 0.0..=2.0",
                                ctrl.coyote_time_s
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/controller/coyoteTimeS")),
                        );
                    }
                    if !ctrl.jump_buffer_s.is_finite() || !(0.0..=2.0).contains(&ctrl.jump_buffer_s)
                    {
                        push_finding(
                            &mut findings,
                            "input-binding-invalid",
                            format!(
                                "controller jumpBufferS {} must be finite in 0.0..=2.0",
                                ctrl.jump_buffer_s
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/controller/jumpBufferS")),
                        );
                    }
                    if let Some(pidx) = ctrl.player_index
                        && (pidx > 3 || (mp_cfg.is_some() && pidx >= max_players_limit))
                    {
                        push_finding(
                            &mut findings,
                            "multiplayer-config-invalid",
                            format!(
                                "controller playerIndex {pidx} must be in 0..=3 and < maxPlayers ({max_players_limit})"
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/controller/playerIndex")),
                        );
                    }
                }
                Component::Light(_) => {
                    light_count += 1;
                }
                Component::Spawn(sp) => {
                    if sp.for_kind == "player" {
                        player_spawns += 1;
                    }
                    if let Some(pidx) = sp.player_index
                        && (pidx > 3 || (mp_cfg.is_some() && pidx >= max_players_limit))
                    {
                        push_finding(
                            &mut findings,
                            "multiplayer-config-invalid",
                            format!(
                                "spawn playerIndex {pidx} must be in 0..=3 and < maxPlayers ({max_players_limit})"
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/spawn/playerIndex")),
                        );
                    }
                }
                Component::Goal(goal) => {
                    if let Some(order) = goal.order {
                        ordered_goals.push(order);
                    }
                    if !doc.meta.strings.contains_key(&goal.label_key) {
                        push_finding(
                            &mut findings,
                            "missing-string",
                            format!(
                                "goal labelKey '{}' missing from meta.strings",
                                goal.label_key
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/goal/labelKey")),
                        );
                    }
                }
                Component::Trigger(_) => {
                    has_trigger = true;
                }
                Component::Script(sc) => {
                    if !is_safe_relative_path(&sc.module) {
                        push_finding(
                            &mut findings,
                            "asset-path-not-relative",
                            format!("script module '{}' must be project-relative", sc.module),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/script/module")),
                        );
                    } else if let Some(root) = project_root
                        && !root.join(&sc.module).is_file()
                    {
                        push_finding(
                            &mut findings,
                            "script-module-missing",
                            format!("script module '{}' not found in project", sc.module),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/script/module")),
                        );
                    }
                }
                Component::Audio(au) => {
                    check_asset_ref(
                        &mut findings,
                        doc,
                        &au.asset,
                        Some(eid),
                        &format!("/entities/{idx}/components/audio/asset"),
                    );
                    if !au.volume.is_finite() || au.volume < 0.0 {
                        push_finding(
                            &mut findings,
                            "audio-config-invalid",
                            format!("audio volume {} must be finite and >= 0", au.volume),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/audio/volume")),
                        );
                    }
                    if let Some(r) = au.range
                        && (!r.is_finite() || r <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "audio-config-invalid",
                            format!("audio range {r} must be finite and > 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/audio/range")),
                        );
                    }
                    if let Some(rd) = au.ref_distance
                        && (!rd.is_finite() || rd <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "audio-config-invalid",
                            format!("audio refDistance {rd} must be finite and > 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/audio/refDistance")),
                        );
                    }
                    if let Some(ro) = au.rolloff
                        && (!ro.is_finite() || ro < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "audio-config-invalid",
                            format!("audio rolloff {ro} must be finite and >= 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/audio/rolloff")),
                        );
                    }
                }
                Component::Hud(hud) => {
                    if let Some(ref key) = hud.text_key
                        && !doc.meta.strings.contains_key(key)
                    {
                        push_finding(
                            &mut findings,
                            "missing-string",
                            format!("hud textKey '{key}' missing from meta.strings"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/hud/textKey")),
                        );
                    }
                }
                Component::Animator(anim) => {
                    if anim.clip.trim().is_empty() {
                        push_finding(
                            &mut findings,
                            "animator-invalid",
                            "animator clip name must be non-empty".to_string(),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/animator/clip")),
                        );
                    }
                    if !anim.speed.is_finite() || anim.speed <= 0.0 {
                        push_finding(
                            &mut findings,
                            "animator-invalid",
                            format!("animator speed {} must be finite and > 0", anim.speed),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/animator/speed")),
                        );
                    }
                    if !anim.blend_s.is_finite() || anim.blend_s < 0.0 {
                        push_finding(
                            &mut findings,
                            "animator-invalid",
                            format!("animator blendS {} must be finite and >= 0", anim.blend_s),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/animator/blendS")),
                        );
                    }
                    if let Some(ref graph_ref) = anim.graph {
                        let gpath = format!("/entities/{idx}/components/animator/graph");
                        if graph_ref.trim().is_empty() {
                            push_finding(
                                &mut findings,
                                "anim-graph-invalid",
                                "animator.graph must not be empty".to_string(),
                                Some(eid),
                                Some(gpath),
                            );
                        } else {
                            let asset_decl = doc.assets.get(graph_ref);
                            let rel_path = match asset_decl {
                                Some(decl) if decl.kind != AssetKind::AnimGraph => {
                                    push_finding(
                                        &mut findings,
                                        "anim-graph-invalid",
                                        format!(
                                            "animator.graph asset '{graph_ref}' must have kind 'animgraph', got '{:?}'",
                                            decl.kind
                                        ),
                                        Some(eid),
                                        Some(gpath.clone()),
                                    );
                                    None
                                }
                                Some(decl) => Some(decl.path.clone()),
                                None if graph_ref.ends_with(".anim.json") => {
                                    Some(graph_ref.clone())
                                }
                                None => {
                                    push_finding(
                                        &mut findings,
                                        "anim-graph-invalid",
                                        format!(
                                            "animator.graph asset '{graph_ref}' is not declared in scene.assets"
                                        ),
                                        Some(eid),
                                        Some(gpath.clone()),
                                    );
                                    None
                                }
                            };
                            if let (Some(rel), Some(root)) = (rel_path, project_root) {
                                let full = root.join(&rel);
                                match std::fs::read_to_string(&full) {
                                    Err(err) => push_finding(
                                        &mut findings,
                                        "anim-graph-invalid",
                                        format!("failed to read anim graph '{rel}': {err}"),
                                        Some(eid),
                                        Some(gpath),
                                    ),
                                    Ok(text) => match zulvox_contract::parse_anim_graph_json(&text)
                                    {
                                        Err(err) => push_finding(
                                            &mut findings,
                                            "anim-graph-invalid",
                                            format!("failed to parse anim graph '{rel}': {err}"),
                                            Some(eid),
                                            Some(gpath),
                                        ),
                                        Ok(graph) => validate_anim_graph_doc(
                                            &mut findings,
                                            eid,
                                            &gpath,
                                            &graph,
                                        ),
                                    },
                                }
                            }
                        }
                    }
                    let mut seen_ik = BTreeSet::new();
                    for (ci, chain) in anim.ik_chains.iter().enumerate() {
                        let cpath = format!("/entities/{idx}/components/animator/ikChains/{ci}");
                        if chain.name.trim().is_empty() || !seen_ik.insert(chain.name.as_str()) {
                            push_finding(
                                &mut findings,
                                "ik-chain-invalid",
                                format!(
                                    "ikChains[{ci}] name '{}' must be unique and non-empty",
                                    chain.name
                                ),
                                Some(eid),
                                Some(format!("{cpath}/name")),
                            );
                        }
                        if chain.root_joint.trim().is_empty() {
                            push_finding(
                                &mut findings,
                                "ik-chain-invalid",
                                format!("ikChains[{ci}] rootJoint must be non-empty"),
                                Some(eid),
                                Some(format!("{cpath}/rootJoint")),
                            );
                        }
                        if chain.tip_joint.trim().is_empty() {
                            push_finding(
                                &mut findings,
                                "ik-chain-invalid",
                                format!("ikChains[{ci}] tipJoint must be non-empty"),
                                Some(eid),
                                Some(format!("{cpath}/tipJoint")),
                            );
                        }
                        if !chain.weight.is_finite() || !(0.0..=1.0).contains(&chain.weight) {
                            push_finding(
                                &mut findings,
                                "ik-chain-invalid",
                                format!(
                                    "ikChains[{ci}] weight {} must be finite in [0, 1]",
                                    chain.weight
                                ),
                                Some(eid),
                                Some(format!("{cpath}/weight")),
                            );
                        }
                        for (fname, vec_opt) in [
                            ("tipOffset", chain.tip_offset),
                            ("poleVector", chain.pole_vector),
                            ("target", chain.target),
                        ] {
                            if let Some(v) = vec_opt
                                && !v.iter().all(|c| c.is_finite())
                            {
                                push_finding(
                                    &mut findings,
                                    "ik-chain-invalid",
                                    format!("ikChains[{ci}] {fname} contains non-finite values"),
                                    Some(eid),
                                    Some(format!("{cpath}/{fname}")),
                                );
                            }
                        }
                    }
                }
                Component::NavAgent(nav) => {
                    if !nav.speed.is_finite() || nav.speed < 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-agent-invalid",
                            format!("navAgent speed {} must be finite and >= 0", nav.speed),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/navAgent/speed")),
                        );
                    }
                    if !nav.radius.is_finite() || nav.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-agent-invalid",
                            format!("navAgent radius {} must be finite and > 0", nav.radius),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/navAgent/radius")),
                        );
                    }
                    if !nav.stop_distance.is_finite() || nav.stop_distance < 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-agent-invalid",
                            format!(
                                "navAgent stopDistance {} must be finite and >= 0",
                                nav.stop_distance
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/navAgent/stopDistance")),
                        );
                    }
                    if let Some(ref target) = nav.target
                        && !id_set.contains(target.as_str())
                    {
                        push_finding(
                            &mut findings,
                            "nav-agent-invalid",
                            format!("navAgent target '{target}' does not exist in scene"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/navAgent/target")),
                        );
                    }
                    if let Some(aggro) = nav.aggro_range
                        && (!aggro.is_finite() || aggro <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "nav-agent-invalid",
                            format!("navAgent aggroRange {aggro} must be finite and > 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/navAgent/aggroRange")),
                        );
                    }
                    for (wp_idx, wp) in nav.waypoints.iter().enumerate() {
                        if !wp.iter().all(|v| v.is_finite()) {
                            push_finding(
                                &mut findings,
                                "nav-agent-invalid",
                                format!("navAgent waypoint {wp_idx} contains non-finite values"),
                                Some(eid),
                                Some(format!(
                                    "/entities/{idx}/components/navAgent/waypoints/{wp_idx}"
                                )),
                            );
                        }
                    }
                    if nav.mode == zulvox_contract::NavAgentMode::Patrol && nav.waypoints.is_empty()
                    {
                        push_finding(
                            &mut findings,
                            "nav-agent-invalid",
                            "navAgent in 'patrol' mode requires at least one waypoint".to_string(),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/navAgent/waypoints")),
                        );
                    }
                }
                Component::Terrain(terrain) => {
                    if doc.meta.space != SceneSpace::ThreeD {
                        push_finding(
                            &mut findings,
                            "terrain-invalid",
                            "terrain component is only supported in 3d scenes".to_string(),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/terrain")),
                        );
                    }
                    // Check terrain transform & parent chain for non-Y rotation > 1e-3,
                    // negative/zero scale, or sheared parent-child scale+rotation.
                    {
                        let mut chain: Vec<&zulvox_contract::EntityDoc> = vec![ent];
                        let mut visited = BTreeSet::new();
                        visited.insert(ent.id.as_str());
                        let mut cur_parent = ent.parent.as_deref();
                        while let Some(pid) = cur_parent {
                            if !visited.insert(pid) {
                                break;
                            }
                            if let Some(p_ent) = doc.entity(pid) {
                                chain.push(p_ent);
                                cur_parent = p_ent.parent.as_deref();
                            } else {
                                break;
                            }
                        }
                        // Check from root ancestor down to terrain entity.
                        let mut descendant_has_rotation = false;
                        for (ci, node) in chain.iter().enumerate() {
                            let s = node.transform.scale;
                            if s.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                                push_finding(
                                    &mut findings,
                                    "terrain-invalid",
                                    format!(
                                        "terrain entity '{eid}' (via '{}') has non-positive or non-finite scale {:?}",
                                        node.id, s
                                    ),
                                    Some(eid),
                                    Some(format!("/entities/{idx}/transform/scale")),
                                );
                            }
                            let q = node.transform.rotation;
                            let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                            if !q.iter().all(|v| v.is_finite()) || len_sq <= 1e-12 {
                                push_finding(
                                    &mut findings,
                                    "terrain-invalid",
                                    format!(
                                        "terrain entity '{eid}' (via '{}') has invalid rotation quaternion {:?}",
                                        node.id, q
                                    ),
                                    Some(eid),
                                    Some(format!("/entities/{idx}/transform/rotation")),
                                );
                            } else {
                                let inv = len_sq.sqrt().recip();
                                let qx = q[0] * inv;
                                let qy = q[1] * inv;
                                let qz = q[2] * inv;
                                if qx.abs() > 1e-3 || qz.abs() > 1e-3 {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!(
                                            "terrain entity '{eid}' (via '{}') has non-Y rotation (|qx|={}, |qz|={})",
                                            node.id,
                                            qx.abs(),
                                            qz.abs()
                                        ),
                                        Some(eid),
                                        Some(format!("/entities/{idx}/transform/rotation")),
                                    );
                                }
                                if ci > 0 {
                                    let non_uniform = (s[0] - s[1]).abs() > 1e-3
                                        || (s[0] - s[2]).abs() > 1e-3
                                        || (s[1] - s[2]).abs() > 1e-3;
                                    if non_uniform && descendant_has_rotation {
                                        push_finding(
                                            &mut findings,
                                            "terrain-invalid",
                                            format!(
                                                "terrain entity '{eid}' has sheared scale from non-uniform parent '{}' above a rotated descendant",
                                                node.id
                                            ),
                                            Some(eid),
                                            Some(format!("/entities/{idx}/transform/scale")),
                                        );
                                    }
                                }
                                if qx.abs() > 1e-3 || qy.abs() > 1e-3 || qz.abs() > 1e-3 {
                                    descendant_has_rotation = true;
                                }
                            }
                        }
                    }
                    if terrain.width < 2 || terrain.depth < 2 {
                        push_finding(
                            &mut findings,
                            "terrain-invalid",
                            format!(
                                "terrain dimensions {}x{} must be at least 2x2",
                                terrain.width, terrain.depth
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/terrain")),
                        );
                    }
                    if !terrain.size[0].is_finite()
                        || terrain.size[0] <= 0.0
                        || !terrain.size[1].is_finite()
                        || terrain.size[1] <= 0.0
                    {
                        push_finding(
                            &mut findings,
                            "terrain-invalid",
                            format!("terrain size {:?} must be finite and > 0", terrain.size),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/terrain/size")),
                        );
                    }
                    if !terrain.height_scale.is_finite() {
                        push_finding(
                            &mut findings,
                            "terrain-invalid",
                            format!(
                                "terrain heightScale {} must be finite",
                                terrain.height_scale
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/terrain/heightScale")),
                        );
                    }
                    for (color_field, color_opt) in [
                        ("lowColor", &terrain.low_color),
                        ("midColor", &terrain.mid_color),
                        ("highColor", &terrain.high_color),
                    ] {
                        if let Some(c) = color_opt
                            && !is_valid_hex_color(c)
                        {
                            push_finding(
                                &mut findings,
                                "terrain-invalid",
                                format!("terrain {color_field} '{c}' is not a valid hex color"),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/terrain/{color_field}")),
                            );
                        }
                    }
                    if !terrain.triplanar_slope_threshold_deg.is_finite()
                        || !(0.0..=90.0).contains(&terrain.triplanar_slope_threshold_deg)
                    {
                        push_finding(
                            &mut findings,
                            "terrain-splat-invalid",
                            format!(
                                "terrain.triplanarSlopeThresholdDeg ({}) must be finite and within 0..=90",
                                terrain.triplanar_slope_threshold_deg
                            ),
                            Some(eid),
                            Some(format!(
                                "/entities/{idx}/components/terrain/triplanarSlopeThresholdDeg"
                            )),
                        );
                    }
                    if terrain.splat_layers.len() > 4 {
                        push_finding(
                            &mut findings,
                            "terrain-splat-invalid",
                            format!(
                                "terrain.splatLayers has {} layers (maximum is 4)",
                                terrain.splat_layers.len()
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/terrain/splatLayers")),
                        );
                    }
                    for (li, layer) in terrain.splat_layers.iter().enumerate() {
                        let lp = format!("/entities/{idx}/components/terrain/splatLayers/{li}");
                        if layer.name.trim().is_empty() {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!("terrain.splatLayers[{li}].name must be non-empty"),
                                Some(eid),
                                Some(format!("{lp}/name")),
                            );
                        }
                        if !is_valid_hex_color(&layer.color) {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!(
                                    "terrain.splatLayers[{li}].color '{}' invalid",
                                    layer.color
                                ),
                                Some(eid),
                                Some(format!("{lp}/color")),
                            );
                        }
                        if !layer.roughness.is_finite()
                            || !(0.0..=1.0).contains(&layer.roughness)
                            || !layer.metallic.is_finite()
                            || !(0.0..=1.0).contains(&layer.metallic)
                            || !layer.uv_scale.is_finite()
                            || layer.uv_scale <= 0.0
                        {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!(
                                    "terrain.splatLayers[{li}] requires roughness/metallic in 0..=1 and uvScale > 0"
                                ),
                                Some(eid),
                                Some(lp.clone()),
                            );
                        }
                        if let Some(ref am) = layer.albedo_map
                            && !doc.assets.contains_key(am)
                        {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!(
                                    "terrain.splatLayers[{li}].albedoMap '{am}' not found in scene.assets"
                                ),
                                Some(eid),
                                Some(format!("{lp}/albedoMap")),
                            );
                        }
                        if let Some(ref nm) = layer.normal_map
                            && !doc.assets.contains_key(nm)
                        {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!(
                                    "terrain.splatLayers[{li}].normalMap '{nm}' not found in scene.assets"
                                ),
                                Some(eid),
                                Some(format!("{lp}/normalMap")),
                            );
                        }
                        if let (Some(mn), Some(mx)) = (layer.min_slope_deg, layer.max_slope_deg)
                            && (!mn.is_finite() || !mx.is_finite() || mn > mx)
                        {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!("terrain.splatLayers[{li}] slope range invalid"),
                                Some(eid),
                                Some(lp.clone()),
                            );
                        }
                        if let (Some(mn), Some(mx)) = (layer.min_height, layer.max_height)
                            && (!mn.is_finite() || !mx.is_finite() || mn > mx)
                        {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!("terrain.splatLayers[{li}] height range invalid"),
                                Some(eid),
                                Some(lp.clone()),
                            );
                        }
                    }
                    for (oi, op) in terrain.splat_ops.iter().enumerate() {
                        let op_p = format!("/entities/{idx}/components/terrain/splatOps/{oi}");
                        if op.layer > 3
                            || !op.x.is_finite()
                            || !op.z.is_finite()
                            || !op.radius.is_finite()
                            || op.radius <= 0.0
                            || !op.strength.is_finite()
                            || !(0.0..=1.0).contains(&op.strength)
                            || !op.falloff.is_finite()
                            || op.falloff <= 0.0
                        {
                            push_finding(
                                &mut findings,
                                "terrain-splat-invalid",
                                format!(
                                    "terrain.splatOps[{oi}] has invalid layer/radius/strength/falloff"
                                ),
                                Some(eid),
                                Some(op_p),
                            );
                        }
                    }
                    use zulvox_contract::TerrainOp;
                    for (op_idx, op) in terrain.ops.iter().enumerate() {
                        let op_path = format!("/entities/{idx}/components/terrain/ops/{op_idx}");
                        match op {
                            TerrainOp::Fbm {
                                octaves,
                                frequency,
                                amplitude,
                                lacunarity,
                                gain,
                            } => {
                                if *octaves < 1
                                    || !frequency.is_finite()
                                    || *frequency <= 0.0
                                    || !amplitude.is_finite()
                                    || !lacunarity.is_finite()
                                    || *lacunarity <= 0.0
                                    || !gain.is_finite()
                                    || *gain < 0.0
                                {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!("terrain fbm op {op_idx} has invalid parameters"),
                                        Some(eid),
                                        Some(op_path),
                                    );
                                }
                            }
                            TerrainOp::RaiseLower {
                                x,
                                z,
                                radius,
                                delta,
                                falloff,
                            } => {
                                if !x.is_finite()
                                    || !z.is_finite()
                                    || !radius.is_finite()
                                    || *radius <= 0.0
                                    || !delta.is_finite()
                                    || !falloff.is_finite()
                                    || *falloff < 0.0
                                {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!(
                                            "terrain raise-lower op {op_idx} has invalid parameters"
                                        ),
                                        Some(eid),
                                        Some(op_path),
                                    );
                                }
                            }
                            TerrainOp::Flatten {
                                x,
                                z,
                                radius,
                                target_height,
                                blend,
                            } => {
                                if !x.is_finite()
                                    || !z.is_finite()
                                    || !radius.is_finite()
                                    || *radius <= 0.0
                                    || !target_height.is_finite()
                                    || !blend.is_finite()
                                    || !(0.0..=1.0).contains(blend)
                                {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!(
                                            "terrain flatten op {op_idx} has invalid parameters"
                                        ),
                                        Some(eid),
                                        Some(op_path),
                                    );
                                }
                            }
                            TerrainOp::Smooth { x, z, radius, .. } => {
                                if !x.is_finite()
                                    || !z.is_finite()
                                    || !radius.is_finite()
                                    || *radius <= 0.0
                                {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!(
                                            "terrain smooth op {op_idx} has invalid parameters"
                                        ),
                                        Some(eid),
                                        Some(op_path),
                                    );
                                }
                            }
                            TerrainOp::PathCarve {
                                points,
                                width,
                                target_height,
                                blend,
                            } => {
                                let pts_ok =
                                    points.iter().all(|p| p[0].is_finite() && p[1].is_finite());
                                let th_ok = target_height.is_none_or(|h| h.is_finite());
                                if !pts_ok
                                    || !width.is_finite()
                                    || *width <= 0.0
                                    || !th_ok
                                    || !blend.is_finite()
                                    || !(0.0..=1.0).contains(blend)
                                {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!(
                                            "terrain path-carve op {op_idx} has invalid parameters"
                                        ),
                                        Some(eid),
                                        Some(op_path),
                                    );
                                }
                            }
                            TerrainOp::Terrace { steps, blend } => {
                                if *steps < 1 || !blend.is_finite() || !(0.0..=1.0).contains(blend)
                                {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!(
                                            "terrain terrace op {op_idx} has invalid parameters"
                                        ),
                                        Some(eid),
                                        Some(op_path),
                                    );
                                }
                            }
                            TerrainOp::Clamp { min, max } => {
                                if !min.is_finite() || !max.is_finite() || min > max {
                                    push_finding(
                                        &mut findings,
                                        "terrain-invalid",
                                        format!(
                                            "terrain clamp op {op_idx} requires finite min <= max (got {min}, {max})"
                                        ),
                                        Some(eid),
                                        Some(op_path),
                                    );
                                }
                            }
                        }
                    }
                }
                Component::Vfx(vfx) => {
                    if !vfx.rate.is_finite() || vfx.rate < 0.0 {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!("vfx rate {} must be finite and >= 0", vfx.rate),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/rate")),
                        );
                    }
                    if !vfx.lifetime_s[0].is_finite()
                        || !vfx.lifetime_s[1].is_finite()
                        || vfx.lifetime_s[0] <= 0.0
                        || vfx.lifetime_s[1] < vfx.lifetime_s[0]
                    {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!(
                                "vfx lifetimeS {:?} must satisfy 0 < min <= max",
                                vfx.lifetime_s
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/lifetimeS")),
                        );
                    }
                    if !vfx.speed[0].is_finite()
                        || !vfx.speed[1].is_finite()
                        || vfx.speed[0] < 0.0
                        || vfx.speed[1] < vfx.speed[0]
                    {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!("vfx speed {:?} must satisfy 0 <= min <= max", vfx.speed),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/speed")),
                        );
                    }
                    if !vfx.size[0].is_finite()
                        || !vfx.size[1].is_finite()
                        || vfx.size[0] < 0.0
                        || vfx.size[1] < 0.0
                    {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!("vfx size {:?} must be finite and >= 0", vfx.size),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/size")),
                        );
                    }
                    if !vfx.gravity.is_finite() {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!("vfx gravity {} must be finite", vfx.gravity),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/gravity")),
                        );
                    }
                    if !(1..=4096).contains(&vfx.max_particles) {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!("vfx maxParticles {} must be in 1..=4096", vfx.max_particles),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/maxParticles")),
                        );
                    }
                    if !vfx.spread_deg.is_finite() || !(0.0..=180.0).contains(&vfx.spread_deg) {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!("vfx spreadDeg {} must be in 0..=180", vfx.spread_deg),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/spreadDeg")),
                        );
                    }
                    if !is_valid_hex_color(&vfx.color_start) {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!(
                                "vfx colorStart '{}' is not a valid hex color",
                                vfx.color_start
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/colorStart")),
                        );
                    }
                    if !is_valid_hex_color(&vfx.color_end) {
                        push_finding(
                            &mut findings,
                            "vfx-invalid",
                            format!("vfx colorEnd '{}' is not a valid hex color", vfx.color_end),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/vfx/colorEnd")),
                        );
                    }
                }
                Component::Light2d(l) => {
                    if doc.meta.space != SceneSpace::TwoD {
                        push_finding(
                            &mut findings,
                            "light2d-config-invalid",
                            format!(
                                "light2d on entity '{eid}' is only supported in 2d scenes (space is '{}')",
                                doc.meta.space.as_str()
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/light2d")),
                        );
                    }
                    if !is_valid_hex_color(&l.color) {
                        push_finding(
                            &mut findings,
                            "light2d-config-invalid",
                            format!("light2d color '{}' is not a valid hex color", l.color),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/light2d/color")),
                        );
                    }
                    if !l.intensity.is_finite() || l.intensity < 0.0 {
                        push_finding(
                            &mut findings,
                            "light2d-config-invalid",
                            format!("light2d intensity {} must be finite and >= 0", l.intensity),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/light2d/intensity")),
                        );
                    }
                    if matches!(
                        l.kind,
                        zulvox_contract::Light2dKind::Point | zulvox_contract::Light2dKind::Spot
                    ) && (!l.radius.is_finite() || l.radius <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "light2d-config-invalid",
                            format!("light2d radius {} must be finite and > 0", l.radius),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/light2d/radius")),
                        );
                    }
                    if let Some(cone) = l.cone_angle_deg
                        && (!cone.is_finite() || cone <= 0.0 || cone > 360.0)
                    {
                        push_finding(
                            &mut findings,
                            "light2d-config-invalid",
                            format!("light2d coneAngleDeg {cone} must be finite in (0, 360]"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/light2d/coneAngleDeg")),
                        );
                    }
                    if let Some(dir) = l.direction {
                        let len_sq = dir[0] * dir[0] + dir[1] * dir[1];
                        if !dir[0].is_finite() || !dir[1].is_finite() || len_sq <= 1e-12 {
                            push_finding(
                                &mut findings,
                                "light2d-config-invalid",
                                format!("light2d direction {dir:?} must be finite and non-zero"),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/light2d/direction")),
                            );
                        }
                    }
                    if let Some(soft) = l.shadow_softness
                        && (!soft.is_finite() || soft < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "light2d-config-invalid",
                            format!("light2d shadowSoftness {soft} must be finite and >= 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/light2d/shadowSoftness")),
                        );
                    }
                    if let Some(h) = l.height
                        && (!h.is_finite() || h < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "light2d-config-invalid",
                            format!("light2d height {h} must be finite and >= 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/light2d/height")),
                        );
                    }
                }
                Component::Parallax2d(p) => {
                    if doc.meta.space != SceneSpace::TwoD {
                        push_finding(
                            &mut findings,
                            "parallax2d-config-invalid",
                            format!(
                                "parallax2d on entity '{eid}' is only supported in 2d scenes (space is '{}')",
                                doc.meta.space.as_str()
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/parallax2d")),
                        );
                    }
                    if !p.scroll_scale[0].is_finite() || !p.scroll_scale[1].is_finite() {
                        push_finding(
                            &mut findings,
                            "parallax2d-config-invalid",
                            format!("parallax2d scrollScale {:?} must be finite", p.scroll_scale),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/parallax2d/scrollScale")),
                        );
                    }
                    if let Some(rep) = p.repeat_size
                        && (!rep[0].is_finite()
                            || !rep[1].is_finite()
                            || rep[0] < 0.0
                            || rep[1] < 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "parallax2d-config-invalid",
                            format!("parallax2d repeatSize {rep:?} must be finite and >= 0"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/parallax2d/repeatSize")),
                        );
                    }
                    if let Some(auto) = p.autoscroll
                        && (!auto[0].is_finite() || !auto[1].is_finite())
                    {
                        push_finding(
                            &mut findings,
                            "parallax2d-config-invalid",
                            format!("parallax2d autoscroll {auto:?} must be finite"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/parallax2d/autoscroll")),
                        );
                    }
                    if let Some(off) = p.offset
                        && (!off[0].is_finite() || !off[1].is_finite())
                    {
                        push_finding(
                            &mut findings,
                            "parallax2d-config-invalid",
                            format!("parallax2d offset {off:?} must be finite"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/parallax2d/offset")),
                        );
                    }
                    if let Some(anchor) = p.screen_anchor
                        && (!anchor[0].is_finite() || !anchor[1].is_finite())
                    {
                        push_finding(
                            &mut findings,
                            "parallax2d-config-invalid",
                            format!("parallax2d screenAnchor {anchor:?} must be finite"),
                            Some(eid),
                            Some(format!(
                                "/entities/{idx}/components/parallax2d/screenAnchor"
                            )),
                        );
                    }
                    if let Some(off_px) = p.screen_offset_px
                        && (!off_px[0].is_finite() || !off_px[1].is_finite())
                    {
                        push_finding(
                            &mut findings,
                            "parallax2d-config-invalid",
                            format!("parallax2d screenOffsetPx {off_px:?} must be finite"),
                            Some(eid),
                            Some(format!(
                                "/entities/{idx}/components/parallax2d/screenOffsetPx"
                            )),
                        );
                    }
                }
                Component::Joint(j) => {
                    let target_trimmed = j.target_entity.trim();
                    if target_trimmed.is_empty() {
                        push_finding(
                            &mut findings,
                            "joint-config-invalid",
                            format!("joint on entity '{eid}' requires a non-empty targetEntity"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/joint/targetEntity")),
                        );
                    } else if target_trimmed == eid {
                        push_finding(
                            &mut findings,
                            "joint-config-invalid",
                            format!("joint on entity '{eid}' cannot target itself"),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/joint/targetEntity")),
                        );
                    } else if let Some(target_ent) = doc.entity(target_trimmed) {
                        let self_has_body = ent.components.0.contains_key("rigidbody")
                            || ent.components.0.contains_key("controller");
                        let target_has_body = target_ent.components.0.contains_key("rigidbody")
                            || target_ent.components.0.contains_key("controller");
                        if !self_has_body || !target_has_body {
                            push_finding(
                                &mut findings,
                                "joint-config-invalid",
                                format!(
                                    "joint on '{eid}' -> '{target_trimmed}' requires both entities to have a rigidbody or controller"
                                ),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/joint")),
                            );
                        }
                    } else {
                        push_finding(
                            &mut findings,
                            "joint-config-invalid",
                            format!(
                                "joint on entity '{eid}' references missing targetEntity '{target_trimmed}'"
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/joint/targetEntity")),
                        );
                    }
                    if !j.local_anchor_a.iter().all(|v| v.is_finite())
                        || !j.local_anchor_b.iter().all(|v| v.is_finite())
                    {
                        push_finding(
                            &mut findings,
                            "joint-config-invalid",
                            "joint localAnchorA/localAnchorB must be finite".to_string(),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/joint")),
                        );
                    }
                    if let Some(axis) = j.axis {
                        let len_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
                        if !axis.iter().all(|v| v.is_finite()) || len_sq <= 1e-12 {
                            push_finding(
                                &mut findings,
                                "joint-config-invalid",
                                format!("joint axis {axis:?} must be finite and non-zero"),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/joint/axis")),
                            );
                        }
                    }
                    if let Some(lim) = j.limits
                        && (!lim[0].is_finite() || !lim[1].is_finite() || lim[0] > lim[1])
                    {
                        push_finding(
                            &mut findings,
                            "joint-config-invalid",
                            format!(
                                "joint limits {lim:?} must be finite with limits[0] <= limits[1]"
                            ),
                            Some(eid),
                            Some(format!("/entities/{idx}/components/joint/limits")),
                        );
                    }
                    for (name, val, allow_neg) in [
                        ("motorTargetVelocity", j.motor_target_velocity, true),
                        ("motorTargetPosition", j.motor_target_position, true),
                        ("motorStiffness", j.motor_stiffness, false),
                        ("motorDamping", j.motor_damping, false),
                        ("motorMaxForce", j.motor_max_force, false),
                        ("restLength", j.rest_length, false),
                        ("stiffness", j.stiffness, false),
                        ("damping", j.damping, false),
                    ] {
                        if let Some(v) = val
                            && (!v.is_finite() || (!allow_neg && v < 0.0))
                        {
                            let req = if allow_neg {
                                "finite"
                            } else {
                                "finite and >= 0"
                            };
                            push_finding(
                                &mut findings,
                                "joint-config-invalid",
                                format!("joint {name} ({v}) must be {req}"),
                                Some(eid),
                                Some(format!("/entities/{idx}/components/joint/{name}")),
                            );
                        }
                    }
                }
                Component::Decal(d) => {
                    let base = format!("/entities/{idx}/components/decal");
                    if doc.meta.space != SceneSpace::ThreeD {
                        push_finding(
                            &mut findings,
                            "decal-config-invalid",
                            "decal component is only supported in 3d scenes".to_string(),
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if !is_valid_hex_color(&d.color) {
                        push_finding(
                            &mut findings,
                            "decal-config-invalid",
                            format!("decal color '{}' must be a valid hex color", d.color),
                            Some(eid),
                            Some(format!("{base}/color")),
                        );
                    }
                    if !d.opacity.is_finite() || !(0.0..=1.0).contains(&d.opacity) {
                        push_finding(
                            &mut findings,
                            "decal-config-invalid",
                            format!("decal opacity {} must be finite in [0, 1]", d.opacity),
                            Some(eid),
                            Some(format!("{base}/opacity")),
                        );
                    }
                    if !d.normal_angle_fade_deg.is_finite()
                        || d.normal_angle_fade_deg <= 0.0
                        || d.normal_angle_fade_deg > 180.0
                    {
                        push_finding(
                            &mut findings,
                            "decal-config-invalid",
                            format!(
                                "decal normalAngleFadeDeg {} must be in (0, 180]",
                                d.normal_angle_fade_deg
                            ),
                            Some(eid),
                            Some(format!("{base}/normalAngleFadeDeg")),
                        );
                    }
                    if let Some(m) = d.metallic
                        && (!m.is_finite() || !(0.0..=1.0).contains(&m))
                    {
                        push_finding(
                            &mut findings,
                            "decal-config-invalid",
                            format!("decal metallic {m} must be finite in [0, 1]"),
                            Some(eid),
                            Some(format!("{base}/metallic")),
                        );
                    }
                    if let Some(r) = d.roughness
                        && (!r.is_finite() || !(0.0..=1.0).contains(&r))
                    {
                        push_finding(
                            &mut findings,
                            "decal-config-invalid",
                            format!("decal roughness {r} must be finite in [0, 1]"),
                            Some(eid),
                            Some(format!("{base}/roughness")),
                        );
                    }
                    if let Some(ref tex) = d.texture
                        && !doc.assets.contains_key(tex)
                    {
                        push_finding(
                            &mut findings,
                            "decal-config-invalid",
                            format!("decal texture asset '{tex}' is not declared in scene.assets"),
                            Some(eid),
                            Some(format!("{base}/texture")),
                        );
                    }
                }
                Component::ReflectionProbe(p) => {
                    let base = format!("/entities/{idx}/components/reflectionProbe");
                    if doc.meta.space != SceneSpace::ThreeD {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            "reflectionProbe component is only supported in 3d scenes".to_string(),
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if !p.extents.iter().all(|v| v.is_finite() && *v > 0.0) {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            format!(
                                "reflectionProbe extents {:?} must be finite and > 0",
                                p.extents
                            ),
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !p.radius.is_finite() || p.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            format!("reflectionProbe radius {} must be finite and > 0", p.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if !p.blend_distance.is_finite() || p.blend_distance < 0.0 {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            format!(
                                "reflectionProbe blendDistance {} must be finite and >= 0",
                                p.blend_distance
                            ),
                            Some(eid),
                            Some(format!("{base}/blendDistance")),
                        );
                    }
                    if !p.intensity.is_finite() || p.intensity < 0.0 {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            format!(
                                "reflectionProbe intensity {} must be finite and >= 0",
                                p.intensity
                            ),
                            Some(eid),
                            Some(format!("{base}/intensity")),
                        );
                    }
                    if let Some(ref tint) = p.tint
                        && !is_valid_hex_color(tint)
                    {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            format!("reflectionProbe tint '{tint}' must be a valid hex color"),
                            Some(eid),
                            Some(format!("{base}/tint")),
                        );
                    }
                    if !p.rotation_deg.is_finite() {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            "reflectionProbe rotationDeg must be finite".to_string(),
                            Some(eid),
                            Some(format!("{base}/rotationDeg")),
                        );
                    }
                    if !(16..=256).contains(&p.resolution) {
                        push_finding(
                            &mut findings,
                            "reflection-probe-invalid",
                            format!(
                                "reflectionProbe resolution {} must be in 16..=256",
                                p.resolution
                            ),
                            Some(eid),
                            Some(format!("{base}/resolution")),
                        );
                    }
                }
                Component::Sequencer(seq) => {
                    let base = format!("/entities/{idx}/components/sequencer");
                    if !seq.speed.is_finite() || seq.speed < 0.0 {
                        push_finding(
                            &mut findings,
                            "sequence-invalid",
                            format!("sequencer speed {} must be finite and >= 0", seq.speed),
                            Some(eid),
                            Some(format!("{base}/speed")),
                        );
                    }
                    if !seq.start_time_s.is_finite() || seq.start_time_s < 0.0 {
                        push_finding(
                            &mut findings,
                            "sequence-invalid",
                            format!(
                                "sequencer startTimeS {} must be finite and >= 0",
                                seq.start_time_s
                            ),
                            Some(eid),
                            Some(format!("{base}/startTimeS")),
                        );
                    }
                    match doc.assets.get(&seq.sequence) {
                        None => push_finding(
                            &mut findings,
                            "sequence-invalid",
                            format!(
                                "sequencer asset '{}' is not declared in scene.assets",
                                seq.sequence
                            ),
                            Some(eid),
                            Some(format!("{base}/sequence")),
                        ),
                        Some(decl) if decl.kind != zulvox_contract::AssetKind::Sequence => {
                            push_finding(
                                &mut findings,
                                "sequence-invalid",
                                format!(
                                    "sequencer asset '{}' must have kind 'sequence' (got {:?})",
                                    seq.sequence, decl.kind
                                ),
                                Some(eid),
                                Some(format!("{base}/sequence")),
                            );
                        }
                        Some(decl) => {
                            if let Some(root) = project_root {
                                let seq_path = root.join(&decl.path);
                                match std::fs::read_to_string(&seq_path) {
                                    Err(err) => push_finding(
                                        &mut findings,
                                        "sequence-invalid",
                                        format!(
                                            "failed to read sequence file '{}': {err}",
                                            decl.path
                                        ),
                                        Some(eid),
                                        Some(format!("{base}/sequence")),
                                    ),
                                    Ok(raw) => match zulvox_contract::parse_sequence_json(&raw) {
                                        Err(err) => push_finding(
                                            &mut findings,
                                            "sequence-invalid",
                                            format!(
                                                "malformed sequence JSON '{}': {err}",
                                                decl.path
                                            ),
                                            Some(eid),
                                            Some(format!("{base}/sequence")),
                                        ),
                                        Ok(sdoc) => {
                                            validate_sequence_doc(
                                                &mut findings,
                                                eid,
                                                &base,
                                                &sdoc,
                                                doc,
                                            );
                                        }
                                    },
                                }
                            }
                        }
                    }
                }
                Component::AudioZone(az) => {
                    let base = format!("/entities/{idx}/components/audioZone");
                    if !az.radius.is_finite() || az.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "audio-zone-invalid",
                            format!("audioZone radius {} must be finite and > 0", az.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    for (ci, ext) in az.extents.iter().enumerate() {
                        if !ext.is_finite() || *ext <= 0.0 {
                            push_finding(
                                &mut findings,
                                "audio-zone-invalid",
                                format!("audioZone extents[{ci}]={ext} must be finite and > 0"),
                                Some(eid),
                                Some(format!("{base}/extents/{ci}")),
                            );
                        }
                    }
                    if !az.blend_distance.is_finite() || az.blend_distance < 0.0 {
                        push_finding(
                            &mut findings,
                            "audio-zone-invalid",
                            format!(
                                "audioZone blendDistance {} must be finite and >= 0",
                                az.blend_distance
                            ),
                            Some(eid),
                            Some(format!("{base}/blendDistance")),
                        );
                    }
                    if !az.reverb_wet.is_finite() || !(0.0..=1.0).contains(&az.reverb_wet) {
                        push_finding(
                            &mut findings,
                            "audio-zone-invalid",
                            format!("audioZone reverbWet {} must be in [0, 1]", az.reverb_wet),
                            Some(eid),
                            Some(format!("{base}/reverbWet")),
                        );
                    }
                    if let Some(lp) = az.low_pass_hz
                        && (!lp.is_finite() || !(20.0..=22_000.0).contains(&lp))
                    {
                        push_finding(
                            &mut findings,
                            "audio-zone-invalid",
                            format!("audioZone lowPassHz {lp} must be in [20, 22000]"),
                            Some(eid),
                            Some(format!("{base}/lowPassHz")),
                        );
                    }
                    if let Some(hp) = az.high_pass_hz
                        && (!hp.is_finite() || !(20.0..=22_000.0).contains(&hp))
                    {
                        push_finding(
                            &mut findings,
                            "audio-zone-invalid",
                            format!("audioZone highPassHz {hp} must be in [20, 22000]"),
                            Some(eid),
                            Some(format!("{base}/highPassHz")),
                        );
                    }
                    if let (Some(hp), Some(lp)) = (az.high_pass_hz, az.low_pass_hz)
                        && hp >= lp
                    {
                        push_finding(
                            &mut findings,
                            "audio-zone-invalid",
                            format!("audioZone highPassHz {hp} must be < lowPassHz {lp}"),
                            Some(eid),
                            Some(format!("{base}/highPassHz")),
                        );
                    }
                }
                Component::AdaptiveMusic(am) => {
                    let base = format!("/entities/{idx}/components/adaptiveMusic");
                    if !am.bpm.is_finite() || !(20.0..=300.0).contains(&am.bpm) {
                        push_finding(
                            &mut findings,
                            "adaptive-music-invalid",
                            format!("adaptiveMusic bpm {} must be in [20, 300]", am.bpm),
                            Some(eid),
                            Some(format!("{base}/bpm")),
                        );
                    }
                    if !(1..=16).contains(&am.beats_per_bar) {
                        push_finding(
                            &mut findings,
                            "adaptive-music-invalid",
                            format!(
                                "adaptiveMusic beatsPerBar {} must be in 1..=16",
                                am.beats_per_bar
                            ),
                            Some(eid),
                            Some(format!("{base}/beatsPerBar")),
                        );
                    }
                    if !am.crossfade_beats.is_finite() || am.crossfade_beats < 0.0 {
                        push_finding(
                            &mut findings,
                            "adaptive-music-invalid",
                            format!(
                                "adaptiveMusic crossfadeBeats {} must be finite and >= 0",
                                am.crossfade_beats
                            ),
                            Some(eid),
                            Some(format!("{base}/crossfadeBeats")),
                        );
                    }
                    if !am.volume.is_finite() || !(0.0..=1.0).contains(&am.volume) {
                        push_finding(
                            &mut findings,
                            "adaptive-music-invalid",
                            format!("adaptiveMusic volume {} must be in [0, 1]", am.volume),
                            Some(eid),
                            Some(format!("{base}/volume")),
                        );
                    }
                    if am.stems.is_empty() {
                        push_finding(
                            &mut findings,
                            "adaptive-music-invalid",
                            "adaptiveMusic must declare at least one stem".to_string(),
                            Some(eid),
                            Some(format!("{base}/stems")),
                        );
                    }
                    for (si, stem) in am.stems.iter().enumerate() {
                        match doc.assets.get(&stem.asset) {
                            None => push_finding(
                                &mut findings,
                                "adaptive-music-invalid",
                                format!(
                                    "adaptiveMusic stem[{si}] asset '{}' is not declared in scene.assets",
                                    stem.asset
                                ),
                                Some(eid),
                                Some(format!("{base}/stems/{si}/asset")),
                            ),
                            Some(decl) if decl.kind != AssetKind::Audio => push_finding(
                                &mut findings,
                                "adaptive-music-invalid",
                                format!(
                                    "adaptiveMusic stem[{si}] asset '{}' must have kind 'audio' (got {:?})",
                                    stem.asset, decl.kind
                                ),
                                Some(eid),
                                Some(format!("{base}/stems/{si}/asset")),
                            ),
                            _ => {}
                        }
                        for (st_name, gain) in &stem.states {
                            if !gain.is_finite() || !(0.0..=1.0).contains(gain) {
                                push_finding(
                                    &mut findings,
                                    "adaptive-music-invalid",
                                    format!(
                                        "adaptiveMusic stem[{si}] state '{st_name}' gain {gain} must be in [0, 1]"
                                    ),
                                    Some(eid),
                                    Some(format!("{base}/stems/{si}/states/{st_name}")),
                                );
                            }
                        }
                    }
                }
                Component::Trail(t) => {
                    let base = format!("/entities/{idx}/components/trail");
                    if !t.width_start.is_finite() || t.width_start < 0.0 {
                        push_finding(
                            &mut findings,
                            "trail-invalid",
                            format!("trail widthStart {} must be finite and >= 0", t.width_start),
                            Some(eid),
                            Some(format!("{base}/widthStart")),
                        );
                    }
                    if !t.width_end.is_finite() || t.width_end < 0.0 {
                        push_finding(
                            &mut findings,
                            "trail-invalid",
                            format!("trail widthEnd {} must be finite and >= 0", t.width_end),
                            Some(eid),
                            Some(format!("{base}/widthEnd")),
                        );
                    }
                    if !t.lifetime_s.is_finite() || t.lifetime_s <= 0.0 {
                        push_finding(
                            &mut findings,
                            "trail-invalid",
                            format!("trail lifetimeS {} must be finite and > 0", t.lifetime_s),
                            Some(eid),
                            Some(format!("{base}/lifetimeS")),
                        );
                    }
                    if !t.min_vertex_distance.is_finite() || t.min_vertex_distance <= 0.0 {
                        push_finding(
                            &mut findings,
                            "trail-invalid",
                            format!(
                                "trail minVertexDistance {} must be finite and > 0",
                                t.min_vertex_distance
                            ),
                            Some(eid),
                            Some(format!("{base}/minVertexDistance")),
                        );
                    }
                    if !(2..=512).contains(&t.max_points) {
                        push_finding(
                            &mut findings,
                            "trail-invalid",
                            format!("trail maxPoints {} must be in 2..=512", t.max_points),
                            Some(eid),
                            Some(format!("{base}/maxPoints")),
                        );
                    }
                    if !is_valid_hex_color(&t.color_start) {
                        push_finding(
                            &mut findings,
                            "trail-invalid",
                            format!(
                                "trail colorStart '{}' is not a valid hex color",
                                t.color_start
                            ),
                            Some(eid),
                            Some(format!("{base}/colorStart")),
                        );
                    }
                    if !is_valid_hex_color(&t.color_end) {
                        push_finding(
                            &mut findings,
                            "trail-invalid",
                            format!("trail colorEnd '{}' is not a valid hex color", t.color_end),
                            Some(eid),
                            Some(format!("{base}/colorEnd")),
                        );
                    }
                }
                Component::FogVolume(fv) => {
                    let base = format!("/entities/{idx}/components/fogVolume");
                    if !fv.radius.is_finite() || fv.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "fog-volume-invalid",
                            format!("fogVolume radius {} must be finite and > 0", fv.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if fv.extents.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "fog-volume-invalid",
                            format!("fogVolume extents {:?} must be finite and > 0", fv.extents),
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !fv.density.is_finite() || fv.density < 0.0 {
                        push_finding(
                            &mut findings,
                            "fog-volume-invalid",
                            format!("fogVolume density {} must be finite and >= 0", fv.density),
                            Some(eid),
                            Some(format!("{base}/density")),
                        );
                    }
                    if !fv.falloff.is_finite() || !(0.0..=1.0).contains(&fv.falloff) {
                        push_finding(
                            &mut findings,
                            "fog-volume-invalid",
                            format!("fogVolume falloff {} must be in [0, 1]", fv.falloff),
                            Some(eid),
                            Some(format!("{base}/falloff")),
                        );
                    }
                    if !fv.height_fade.is_finite() || fv.height_fade < 0.0 {
                        push_finding(
                            &mut findings,
                            "fog-volume-invalid",
                            format!(
                                "fogVolume heightFade {} must be finite and >= 0",
                                fv.height_fade
                            ),
                            Some(eid),
                            Some(format!("{base}/heightFade")),
                        );
                    }
                    if !is_valid_hex_color(&fv.color) {
                        push_finding(
                            &mut findings,
                            "fog-volume-invalid",
                            format!("fogVolume color '{}' is not a valid hex color", fv.color),
                            Some(eid),
                            Some(format!("{base}/color")),
                        );
                    }
                    if let Some(ref em) = fv.emission
                        && !is_valid_hex_color(em)
                    {
                        push_finding(
                            &mut findings,
                            "fog-volume-invalid",
                            format!("fogVolume emission '{em}' is not a valid hex color"),
                            Some(eid),
                            Some(format!("{base}/emission")),
                        );
                    }
                }
                Component::Behavior(bh) => {
                    let base = format!("/entities/{idx}/components/behavior");
                    if bh.tick_interval_ticks == 0 {
                        push_finding(
                            &mut findings,
                            "behavior-invalid",
                            "behavior tickIntervalTicks must be >= 1",
                            Some(eid),
                            Some(format!("{base}/tickIntervalTicks")),
                        );
                    }
                    match doc.assets.get(&bh.tree) {
                        None => push_finding(
                            &mut findings,
                            "behavior-invalid",
                            format!(
                                "behavior tree '{}' is not declared in scene.assets",
                                bh.tree
                            ),
                            Some(eid),
                            Some(format!("{base}/tree")),
                        ),
                        Some(decl) if decl.kind != AssetKind::Behavior => push_finding(
                            &mut findings,
                            "behavior-invalid",
                            format!(
                                "behavior asset '{}' must have kind 'behavior' (got {:?})",
                                bh.tree, decl.kind
                            ),
                            Some(eid),
                            Some(format!("{base}/tree")),
                        ),
                        Some(_) => {}
                    }
                }
                Component::NavObstacle(no) => {
                    let base = format!("/entities/{idx}/components/navObstacle");
                    if no.extents.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "nav-obstacle-invalid",
                            format!(
                                "navObstacle extents {:?} must be finite and > 0",
                                no.extents
                            ),
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !no.radius.is_finite() || no.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-obstacle-invalid",
                            format!("navObstacle radius {} must be finite and > 0", no.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if !no.height.is_finite() || no.height <= 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-obstacle-invalid",
                            format!("navObstacle height {} must be finite and > 0", no.height),
                            Some(eid),
                            Some(format!("{base}/height")),
                        );
                    }
                }
                Component::NavLink(nl) => {
                    let base = format!("/entities/{idx}/components/navLink");
                    if nl.start.iter().any(|v| !v.is_finite())
                        || nl.end.iter().any(|v| !v.is_finite())
                    {
                        push_finding(
                            &mut findings,
                            "nav-link-invalid",
                            "navLink start/end coordinates must be finite",
                            Some(eid),
                            Some(base.clone()),
                        );
                    } else {
                        let dx = nl.end[0] - nl.start[0];
                        let dy = nl.end[1] - nl.start[1];
                        let dz = nl.end[2] - nl.start[2];
                        if dx * dx + dy * dy + dz * dz < 1e-6 {
                            push_finding(
                                &mut findings,
                                "nav-link-invalid",
                                "navLink start and end must be distinct points",
                                Some(eid),
                                Some(base.clone()),
                            );
                        }
                    }
                    if !nl.cost.is_finite() || nl.cost <= 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-link-invalid",
                            format!("navLink cost {} must be finite and > 0", nl.cost),
                            Some(eid),
                            Some(format!("{base}/cost")),
                        );
                    }
                }
                Component::NavCostZone(nc) => {
                    let base = format!("/entities/{idx}/components/navCostZone");
                    if nc.extents.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "nav-link-invalid",
                            format!(
                                "navCostZone extents {:?} must be finite and > 0",
                                nc.extents
                            ),
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !nc.radius.is_finite() || nc.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-link-invalid",
                            format!("navCostZone radius {} must be finite and > 0", nc.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if !nc.cost_multiplier.is_finite() || nc.cost_multiplier <= 0.0 {
                        push_finding(
                            &mut findings,
                            "nav-link-invalid",
                            format!(
                                "navCostZone costMultiplier {} must be finite and > 0",
                                nc.cost_multiplier
                            ),
                            Some(eid),
                            Some(format!("{base}/costMultiplier")),
                        );
                    }
                }
                Component::Spline(sp) => {
                    let base = format!("/entities/{idx}/components/spline");
                    let min_pts = if sp.kind == SplineKind::Bezier { 4 } else { 2 };
                    if sp.points.len() < min_pts {
                        push_finding(
                            &mut findings,
                            "spline-invalid",
                            format!(
                                "spline ({:?}) requires at least {min_pts} control points (got {})",
                                sp.kind,
                                sp.points.len()
                            ),
                            Some(eid),
                            Some(format!("{base}/points")),
                        );
                    }
                    if sp.points.iter().any(|p| p.iter().any(|v| !v.is_finite())) {
                        push_finding(
                            &mut findings,
                            "spline-invalid",
                            "spline control points must be finite",
                            Some(eid),
                            Some(format!("{base}/points")),
                        );
                    }
                    if !(2..=64).contains(&sp.samples_per_segment) {
                        push_finding(
                            &mut findings,
                            "spline-invalid",
                            format!(
                                "spline samplesPerSegment {} must be in 2..=64",
                                sp.samples_per_segment
                            ),
                            Some(eid),
                            Some(format!("{base}/samplesPerSegment")),
                        );
                    }
                }
                Component::Foliage(fol) => {
                    let base = format!("/entities/{idx}/components/foliage");
                    if !is_builtin_asset(&fol.asset) {
                        match doc.assets.get(&fol.asset) {
                            None => push_finding(
                                &mut findings,
                                "foliage-invalid",
                                format!(
                                    "foliage asset '{}' is not declared in scene.assets",
                                    fol.asset
                                ),
                                Some(eid),
                                Some(format!("{base}/asset")),
                            ),
                            Some(decl)
                                if !matches!(decl.kind, AssetKind::Mesh | AssetKind::Texture) =>
                            {
                                push_finding(
                                    &mut findings,
                                    "foliage-invalid",
                                    format!(
                                        "foliage asset '{}' must have kind 'mesh' or 'texture' (got {:?})",
                                        fol.asset, decl.kind
                                    ),
                                    Some(eid),
                                    Some(format!("{base}/asset")),
                                );
                            }
                            Some(_) => {}
                        }
                    }
                    if let Some(ref mat) = fol.material {
                        match doc.assets.get(mat) {
                            None => push_finding(
                                &mut findings,
                                "foliage-invalid",
                                format!("foliage material '{mat}' is not declared in scene.assets"),
                                Some(eid),
                                Some(format!("{base}/material")),
                            ),
                            Some(decl) if decl.kind != AssetKind::Material => push_finding(
                                &mut findings,
                                "foliage-invalid",
                                format!(
                                    "foliage material '{mat}' must have kind 'material' (got {:?})",
                                    decl.kind
                                ),
                                Some(eid),
                                Some(format!("{base}/material")),
                            ),
                            Some(_) => {}
                        }
                    }
                    if let Some(ref c) = fol.color
                        && !is_valid_hex_color(c)
                    {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!("foliage color '{c}' is not a valid hex color"),
                            Some(eid),
                            Some(format!("{base}/color")),
                        );
                    }
                    if fol.count > 4096 {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!("foliage count {} exceeds maximum 4096", fol.count),
                            Some(eid),
                            Some(format!("{base}/count")),
                        );
                    }
                    if !fol.min_spacing.is_finite() || fol.min_spacing < 0.0 {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!(
                                "foliage minSpacing {} must be finite and >= 0",
                                fol.min_spacing
                            ),
                            Some(eid),
                            Some(format!("{base}/minSpacing")),
                        );
                    }
                    if fol.extents.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!("foliage extents {:?} must be finite and > 0", fol.extents),
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !fol.radius.is_finite() || fol.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!("foliage radius {} must be finite and > 0", fol.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if !fol.scale_range[0].is_finite()
                        || !fol.scale_range[1].is_finite()
                        || fol.scale_range[0] <= 0.0
                        || fol.scale_range[1] < fol.scale_range[0]
                    {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!(
                                "foliage scaleRange {:?} must be positive and ordered",
                                fol.scale_range
                            ),
                            Some(eid),
                            Some(format!("{base}/scaleRange")),
                        );
                    }
                    if !fol.slope_range_deg[0].is_finite()
                        || !fol.slope_range_deg[1].is_finite()
                        || fol.slope_range_deg[0] < 0.0
                        || fol.slope_range_deg[1] > 90.0
                        || fol.slope_range_deg[1] < fol.slope_range_deg[0]
                    {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!(
                                "foliage slopeRangeDeg {:?} must be ordered inside [0, 90]",
                                fol.slope_range_deg
                            ),
                            Some(eid),
                            Some(format!("{base}/slopeRangeDeg")),
                        );
                    }
                    if let Some(hr) = fol.height_range
                        && (!hr[0].is_finite() || !hr[1].is_finite() || hr[1] < hr[0])
                    {
                        push_finding(
                            &mut findings,
                            "foliage-invalid",
                            format!("foliage heightRange {hr:?} must be finite and ordered"),
                            Some(eid),
                            Some(format!("{base}/heightRange")),
                        );
                    }
                    if fol.area_shape == FoliageAreaShape::Spline {
                        match fol.spline_entity.as_deref() {
                            None => push_finding(
                                &mut findings,
                                "foliage-invalid",
                                "foliage areaShape 'spline' requires splineEntity",
                                Some(eid),
                                Some(format!("{base}/splineEntity")),
                            ),
                            Some(se) => match doc.entity(se) {
                                Some(ent) if ent.components.0.contains_key("spline") => {}
                                _ => push_finding(
                                    &mut findings,
                                    "foliage-invalid",
                                    format!(
                                        "foliage splineEntity '{se}' must exist and have a 'spline' component"
                                    ),
                                    Some(eid),
                                    Some(format!("{base}/splineEntity")),
                                ),
                            },
                        }
                    }
                    if fol.area_shape == FoliageAreaShape::Terrain {
                        match fol.terrain_entity.as_deref() {
                            None => push_finding(
                                &mut findings,
                                "foliage-invalid",
                                "foliage areaShape 'terrain' requires terrainEntity",
                                Some(eid),
                                Some(format!("{base}/terrainEntity")),
                            ),
                            Some(te) => match doc.entity(te) {
                                Some(ent) if ent.components.0.contains_key("terrain") => {}
                                _ => push_finding(
                                    &mut findings,
                                    "foliage-invalid",
                                    format!(
                                        "foliage terrainEntity '{te}' must exist and have a 'terrain' component"
                                    ),
                                    Some(eid),
                                    Some(format!("{base}/terrainEntity")),
                                ),
                            },
                        }
                    }
                }
                Component::Dialogue(dlg) => {
                    let base = format!("/entities/{idx}/components/dialogue");
                    if dlg.graph.trim().is_empty() {
                        push_finding(
                            &mut findings,
                            "dialogue-invalid",
                            "dialogue graph asset key must be non-empty",
                            Some(eid),
                            Some(format!("{base}/graph")),
                        );
                    } else {
                        match doc.assets.get(&dlg.graph) {
                            None => push_finding(
                                &mut findings,
                                "dialogue-invalid",
                                format!(
                                    "dialogue graph '{}' is not declared in scene.assets",
                                    dlg.graph
                                ),
                                Some(eid),
                                Some(format!("{base}/graph")),
                            ),
                            Some(decl) if decl.kind != AssetKind::Dialogue => push_finding(
                                &mut findings,
                                "dialogue-invalid",
                                format!(
                                    "dialogue asset '{}' must have kind 'dialogue' (got {:?})",
                                    dlg.graph, decl.kind
                                ),
                                Some(eid),
                                Some(format!("{base}/graph")),
                            ),
                            Some(_) => {}
                        }
                    }
                }
                Component::VirtualCamera(vc) => {
                    let base = format!("/entities/{idx}/components/virtualCamera");
                    if !vc.distance.is_finite() || vc.distance <= 0.0 {
                        push_finding(
                            &mut findings,
                            "virtual-camera-invalid",
                            format!(
                                "virtualCamera distance {} must be finite and > 0",
                                vc.distance
                            ),
                            Some(eid),
                            Some(format!("{base}/distance")),
                        );
                    }
                    if let Some(fov) = vc.fov
                        && (!fov.is_finite() || fov <= 1.0 || fov >= 179.0)
                    {
                        push_finding(
                            &mut findings,
                            "virtual-camera-invalid",
                            format!("virtualCamera fov {fov} must be finite inside (1, 179)"),
                            Some(eid),
                            Some(format!("{base}/fov")),
                        );
                    }
                    if let Some(os) = vc.ortho_size
                        && (!os.is_finite() || os <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "virtual-camera-invalid",
                            format!("virtualCamera orthoSize {os} must be finite and > 0"),
                            Some(eid),
                            Some(format!("{base}/orthoSize")),
                        );
                    }
                    if !vc.blend_duration_s.is_finite() || vc.blend_duration_s < 0.0 {
                        push_finding(
                            &mut findings,
                            "virtual-camera-invalid",
                            format!(
                                "virtualCamera blendDurationS {} must be finite and >= 0",
                                vc.blend_duration_s
                            ),
                            Some(eid),
                            Some(format!("{base}/blendDurationS")),
                        );
                    }
                    if !vc.offset.iter().all(|v| v.is_finite())
                        || !vc.target_offset.iter().all(|v| v.is_finite())
                        || !vc.deadzone.iter().all(|v| v.is_finite() && *v >= 0.0)
                        || !vc.look_ahead.is_finite()
                        || !vc.rail_progress.is_finite()
                    {
                        push_finding(
                            &mut findings,
                            "virtual-camera-invalid",
                            "virtualCamera vectors/deadzone/lookAhead/railProgress must be finite (deadzone >= 0)",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if let Some(ref tgt) = vc.target
                        && !id_set.contains(tgt.as_str())
                    {
                        push_finding(
                            &mut findings,
                            "virtual-camera-invalid",
                            format!("virtualCamera target '{tgt}' does not exist in scene"),
                            Some(eid),
                            Some(format!("{base}/target")),
                        );
                    }
                    if vc.mode == VirtualCameraMode::Rail {
                        match vc.rail_spline.as_deref() {
                            None => push_finding(
                                &mut findings,
                                "virtual-camera-invalid",
                                "virtualCamera mode 'rail' requires railSpline",
                                Some(eid),
                                Some(format!("{base}/railSpline")),
                            ),
                            Some(se) => match doc.entity(se) {
                                Some(ent) if ent.components.0.contains_key("spline") => {}
                                _ => push_finding(
                                    &mut findings,
                                    "virtual-camera-invalid",
                                    format!(
                                        "virtualCamera railSpline '{se}' must exist and have a 'spline' component"
                                    ),
                                    Some(eid),
                                    Some(format!("{base}/railSpline")),
                                ),
                            },
                        }
                    }
                }
                Component::BoneSocket(sock) => {
                    let base = format!("/entities/{idx}/components/boneSocket");
                    if sock.target_entity.trim().is_empty() {
                        push_finding(
                            &mut findings,
                            "bone-socket-invalid",
                            "boneSocket targetEntity must be non-empty",
                            Some(eid),
                            Some(format!("{base}/targetEntity")),
                        );
                    } else if sock.target_entity == *eid {
                        push_finding(
                            &mut findings,
                            "bone-socket-invalid",
                            format!("boneSocket targetEntity '{eid}' cannot reference itself"),
                            Some(eid),
                            Some(format!("{base}/targetEntity")),
                        );
                    } else if !id_set.contains(sock.target_entity.as_str()) {
                        push_finding(
                            &mut findings,
                            "bone-socket-invalid",
                            format!(
                                "boneSocket targetEntity '{}' does not exist in scene",
                                sock.target_entity
                            ),
                            Some(eid),
                            Some(format!("{base}/targetEntity")),
                        );
                    }
                    if sock.bone.trim().is_empty() {
                        push_finding(
                            &mut findings,
                            "bone-socket-invalid",
                            "boneSocket bone name must be non-empty",
                            Some(eid),
                            Some(format!("{base}/bone")),
                        );
                    }
                    if !sock.offset.iter().all(|v| v.is_finite())
                        || !sock.rotation_euler_deg.iter().all(|v| v.is_finite())
                        || !sock.scale.iter().all(|v| v.is_finite() && *v > 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "bone-socket-invalid",
                            "boneSocket requires finite offset/rotationEulerDeg and finite positive scale",
                            Some(eid),
                            Some(base),
                        );
                    }
                }
                Component::StreamVolume(sv) => {
                    let base = format!("/entities/{idx}/components/streamVolume");
                    match sv.shape {
                        StreamVolumeShape::Box => {
                            if !sv.extents.iter().all(|v| v.is_finite() && *v > 0.0) {
                                push_finding(
                                    &mut findings,
                                    "stream-volume-invalid",
                                    "streamVolume box extents must be finite and > 0",
                                    Some(eid),
                                    Some(format!("{base}/extents")),
                                );
                            }
                        }
                        StreamVolumeShape::Sphere => {
                            if !sv.radius.is_finite() || sv.radius <= 0.0 {
                                push_finding(
                                    &mut findings,
                                    "stream-volume-invalid",
                                    "streamVolume sphere radius must be finite and > 0",
                                    Some(eid),
                                    Some(format!("{base}/radius")),
                                );
                            }
                        }
                    }
                    if !sv.load_radius.is_finite()
                        || sv.load_radius <= 0.0
                        || !sv.unload_radius.is_finite()
                        || sv.unload_radius < sv.load_radius
                    {
                        push_finding(
                            &mut findings,
                            "stream-volume-invalid",
                            format!(
                                "streamVolume requires finite loadRadius > 0 and unloadRadius >= loadRadius (got {}, {})",
                                sv.load_radius, sv.unload_radius
                            ),
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if sv.prefix.trim().is_empty()
                        || !sv
                            .prefix
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                    {
                        push_finding(
                            &mut findings,
                            "stream-volume-invalid",
                            format!(
                                "streamVolume prefix '{}' must be non-empty ASCII alphanumeric/'_'/'-'",
                                sv.prefix
                            ),
                            Some(eid),
                            Some(format!("{base}/prefix")),
                        );
                    }
                    validate_scene_ref_path(
                        &mut findings,
                        &sv.sub_scene,
                        project_root,
                        Some(eid),
                        format!("{base}/subScene"),
                        "streamVolume.subScene",
                    );
                }
                Component::SpriteAnimator(sa) => {
                    let base = format!("/entities/{idx}/components/spriteAnimator");
                    if !sa.speed.is_finite() || sa.speed < 0.0 {
                        push_finding(
                            &mut findings,
                            "spritesheet-invalid",
                            format!("spriteAnimator speed {} must be finite and >= 0", sa.speed),
                            Some(eid),
                            Some(format!("{base}/speed")),
                        );
                    }
                    match doc.assets.get(&sa.sheet) {
                        Some(decl) if decl.kind == AssetKind::SpriteSheet => {
                            if let Some(root) = project_root {
                                let full = root.join(&decl.path);
                                if full.is_file()
                                    && let Ok(raw) = std::fs::read_to_string(&full)
                                    && let Ok(sheet) = parse_spritesheet_json(&raw)
                                {
                                    let clip_names: BTreeSet<&str> =
                                        sheet.clips.iter().map(|c| c.name.as_str()).collect();
                                    if !clip_names.contains(sa.clip.as_str()) {
                                        push_finding(
                                            &mut findings,
                                            "spritesheet-invalid",
                                            format!(
                                                "spriteAnimator clip '{}' not found in sheet '{}'",
                                                sa.clip, sa.sheet
                                            ),
                                            Some(eid),
                                            Some(format!("{base}/clip")),
                                        );
                                    }
                                    for ov in [
                                        sa.idle_clip.as_deref(),
                                        sa.walk_clip.as_deref(),
                                        sa.jump_clip.as_deref(),
                                    ]
                                    .into_iter()
                                    .flatten()
                                    {
                                        if !clip_names.contains(ov) {
                                            push_finding(
                                                &mut findings,
                                                "spritesheet-invalid",
                                                format!(
                                                    "spriteAnimator override clip '{ov}' not found in sheet '{}'",
                                                    sa.sheet
                                                ),
                                                Some(eid),
                                                Some(base.clone()),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        _ => {
                            push_finding(
                                &mut findings,
                                "spritesheet-invalid",
                                format!(
                                    "spriteAnimator references missing or non-spritesheet asset '{}'",
                                    sa.sheet
                                ),
                                Some(eid),
                                Some(format!("{base}/sheet")),
                            );
                        }
                    }
                }
                Component::Stats(st) => {
                    let base = format!("/entities/{idx}/components/stats");
                    for (field, val) in [
                        ("hp", st.hp),
                        ("maxHp", st.max_hp),
                        ("stamina", st.stamina),
                        ("maxStamina", st.max_stamina),
                        ("mana", st.mana),
                        ("maxMana", st.max_mana),
                        ("hitReactionStrength", st.hit_reaction_strength),
                        ("cameraShakeOnHit", st.camera_shake_on_hit),
                    ] {
                        if !val.is_finite() || val < 0.0 {
                            push_finding(
                                &mut findings,
                                "stats-invalid",
                                format!("stats.{field} ({val}) must be finite and >= 0"),
                                Some(eid),
                                Some(format!("{base}/{field}")),
                            );
                        }
                    }
                    for (k, v) in &st.attributes {
                        if k.trim().is_empty() || !v.is_finite() {
                            push_finding(
                                &mut findings,
                                "stats-invalid",
                                format!(
                                    "stats.attributes['{k}'] ({v}) must have non-empty key and finite value"
                                ),
                                Some(eid),
                                Some(format!("{base}/attributes")),
                            );
                        }
                    }
                    for eff in &st.active_effects {
                        validate_status_effect_spec(
                            &mut findings,
                            "stats-invalid",
                            eff,
                            Some(eid),
                            &format!("{base}/activeEffects"),
                        );
                    }
                }
                Component::Hitbox(hb) => {
                    let base = format!("/entities/{idx}/components/hitbox");
                    if hb.extents.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            "hitbox.extents values must be finite and > 0",
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !hb.radius.is_finite() || hb.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            format!("hitbox.radius ({}) must be finite and > 0", hb.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if hb.offset.iter().any(|v| !v.is_finite())
                        || hb.knockback.iter().any(|v| !v.is_finite())
                    {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            "hitbox.offset and knockback must be finite",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if !hb.damage.is_finite() || hb.damage < 0.0 {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            format!("hitbox.damage ({}) must be finite and >= 0", hb.damage),
                            Some(eid),
                            Some(format!("{base}/damage")),
                        );
                    }
                    if let Some(ref eff) = hb.status_effect {
                        validate_status_effect_spec(
                            &mut findings,
                            "combat-box-invalid",
                            eff,
                            Some(eid),
                            &format!("{base}/statusEffect"),
                        );
                    }
                }
                Component::Hurtbox(hb) => {
                    let base = format!("/entities/{idx}/components/hurtbox");
                    if hb.extents.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            "hurtbox.extents values must be finite and > 0",
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !hb.radius.is_finite() || hb.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            format!("hurtbox.radius ({}) must be finite and > 0", hb.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if hb.offset.iter().any(|v| !v.is_finite()) {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            "hurtbox.offset must be finite",
                            Some(eid),
                            Some(format!("{base}/offset")),
                        );
                    }
                    if !hb.i_frames_s.is_finite() || hb.i_frames_s < 0.0 {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            format!(
                                "hurtbox.iFramesS ({}) must be finite and >= 0",
                                hb.i_frames_s
                            ),
                            Some(eid),
                            Some(format!("{base}/iFramesS")),
                        );
                    }
                    if !hb.damage_multiplier.is_finite() || hb.damage_multiplier < 0.0 {
                        push_finding(
                            &mut findings,
                            "combat-box-invalid",
                            format!(
                                "hurtbox.damageMultiplier ({}) must be finite and >= 0",
                                hb.damage_multiplier
                            ),
                            Some(eid),
                            Some(format!("{base}/damageMultiplier")),
                        );
                    }
                }
                Component::Inventory(inv) => {
                    let base = format!("/entities/{idx}/components/inventory");
                    if inv.capacity == 0 {
                        push_finding(
                            &mut findings,
                            "items-inventory-invalid",
                            "inventory.capacity must be >= 1",
                            Some(eid),
                            Some(format!("{base}/capacity")),
                        );
                    }
                    let db_loaded = match doc.assets.get(&inv.database) {
                        Some(decl) if decl.kind == AssetKind::Items => project_root
                            .and_then(|root| std::fs::read_to_string(root.join(&decl.path)).ok())
                            .and_then(|raw| parse_items_json(&raw).ok()),
                        _ => {
                            push_finding(
                                &mut findings,
                                "items-inventory-invalid",
                                format!(
                                    "inventory references missing or non-items asset '{}'",
                                    inv.database
                                ),
                                Some(eid),
                                Some(format!("{base}/database")),
                            );
                            None
                        }
                    };
                    for stack in &inv.items {
                        if stack.item.trim().is_empty() || stack.count == 0 {
                            push_finding(
                                &mut findings,
                                "items-inventory-invalid",
                                format!(
                                    "inventory stack '{}' must have non-empty item id and count >= 1",
                                    stack.item
                                ),
                                Some(eid),
                                Some(format!("{base}/items")),
                            );
                        } else if let Some(ref db) = db_loaded
                            && !db.items.iter().any(|i| i.id == stack.item)
                        {
                            push_finding(
                                &mut findings,
                                "items-inventory-invalid",
                                format!(
                                    "inventory item '{}' not found in items database '{}'",
                                    stack.item, inv.database
                                ),
                                Some(eid),
                                Some(format!("{base}/items")),
                            );
                        }
                    }
                    for (slot, item_id) in &inv.equipped {
                        if slot.trim().is_empty() || item_id.trim().is_empty() {
                            push_finding(
                                &mut findings,
                                "items-inventory-invalid",
                                "inventory.equipped slots and item IDs must be non-empty",
                                Some(eid),
                                Some(format!("{base}/equipped")),
                            );
                        } else if let Some(ref db) = db_loaded
                            && !db.items.iter().any(|i| i.id == *item_id)
                        {
                            push_finding(
                                &mut findings,
                                "items-inventory-invalid",
                                format!(
                                    "equipped item '{item_id}' for slot '{slot}' not found in '{}'",
                                    inv.database
                                ),
                                Some(eid),
                                Some(format!("{base}/equipped")),
                            );
                        }
                    }
                    if let Some(ref table_id) = inv.loot_table {
                        if table_id.trim().is_empty() {
                            push_finding(
                                &mut findings,
                                "items-inventory-invalid",
                                "inventory.lootTable must be non-empty when provided",
                                Some(eid),
                                Some(format!("{base}/lootTable")),
                            );
                        } else if let Some(ref db) = db_loaded
                            && !db.loot_tables.iter().any(|t| t.id == *table_id)
                        {
                            push_finding(
                                &mut findings,
                                "items-inventory-invalid",
                                format!(
                                    "inventory.lootTable '{table_id}' not found in '{}'",
                                    inv.database
                                ),
                                Some(eid),
                                Some(format!("{base}/lootTable")),
                            );
                        }
                    }
                }
                Component::ForceVolume(fv) => {
                    let base = format!("/entities/{idx}/components/forceVolume");
                    if fv.extents.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                        push_finding(
                            &mut findings,
                            "force-volume-invalid",
                            "forceVolume.extents values must be finite and > 0",
                            Some(eid),
                            Some(format!("{base}/extents")),
                        );
                    }
                    if !fv.radius.is_finite() || fv.radius <= 0.0 {
                        push_finding(
                            &mut findings,
                            "force-volume-invalid",
                            format!("forceVolume.radius ({}) must be finite and > 0", fv.radius),
                            Some(eid),
                            Some(format!("{base}/radius")),
                        );
                    }
                    if fv.force.iter().any(|v| !v.is_finite()) {
                        push_finding(
                            &mut findings,
                            "force-volume-invalid",
                            "forceVolume.force must be finite",
                            Some(eid),
                            Some(format!("{base}/force")),
                        );
                    }
                    if !fv.fluid_density.is_finite() || fv.fluid_density < 0.0 {
                        push_finding(
                            &mut findings,
                            "force-volume-invalid",
                            format!(
                                "forceVolume.fluidDensity ({}) must be finite and >= 0",
                                fv.fluid_density
                            ),
                            Some(eid),
                            Some(format!("{base}/fluidDensity")),
                        );
                    }
                    if !fv.drag.is_finite() || fv.drag < 0.0 {
                        push_finding(
                            &mut findings,
                            "force-volume-invalid",
                            format!("forceVolume.drag ({}) must be finite and >= 0", fv.drag),
                            Some(eid),
                            Some(format!("{base}/drag")),
                        );
                    }
                    if let Some(sy) = fv.surface_y
                        && !sy.is_finite()
                    {
                        push_finding(
                            &mut findings,
                            "force-volume-invalid",
                            "forceVolume.surfaceY must be finite",
                            Some(eid),
                            Some(format!("{base}/surfaceY")),
                        );
                    }
                }
                Component::Vehicle(veh) => {
                    let base = format!("/entities/{idx}/components/vehicle");
                    if veh.wheels.is_empty() {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            "vehicle.wheels must contain at least one wheel",
                            Some(eid),
                            Some(format!("{base}/wheels")),
                        );
                    }
                    for (wi, w) in veh.wheels.iter().enumerate() {
                        if w.offset.iter().any(|v| !v.is_finite())
                            || !w.rest_length.is_finite()
                            || w.rest_length <= 0.0
                            || !w.radius.is_finite()
                            || w.radius <= 0.0
                        {
                            push_finding(
                                &mut findings,
                                "vehicle-destructible-invalid",
                                format!(
                                    "vehicle.wheels[{wi}] has invalid offset, restLength, or radius"
                                ),
                                Some(eid),
                                Some(format!("{base}/wheels/{wi}")),
                            );
                        }
                    }
                    if !veh.suspension_stiffness.is_finite()
                        || veh.suspension_stiffness <= 0.0
                        || !veh.suspension_damping.is_finite()
                        || veh.suspension_damping < 0.0
                        || !veh.max_speed.is_finite()
                        || veh.max_speed <= 0.0
                        || !veh.engine_force.is_finite()
                        || veh.engine_force < 0.0
                        || !veh.brake_force.is_finite()
                        || veh.brake_force < 0.0
                        || !veh.max_steer_deg.is_finite()
                        || !(0.0..=85.0).contains(&veh.max_steer_deg)
                    {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            "vehicle suspension/drive parameters are invalid or out of range",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                }
                Component::Destructible(dest) => {
                    let base = format!("/entities/{idx}/components/destructible");
                    if !dest.hp.is_finite()
                        || dest.hp < 0.0
                        || !dest.max_hp.is_finite()
                        || dest.max_hp <= 0.0
                    {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            "destructible.hp must be >= 0 and maxHp > 0",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if dest.shard_count > 64 {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            format!(
                                "destructible.shardCount ({}) must be <= 64",
                                dest.shard_count
                            ),
                            Some(eid),
                            Some(format!("{base}/shardCount")),
                        );
                    }
                    if !dest.shard_impulse.is_finite()
                        || dest.shard_impulse < 0.0
                        || !dest.shard_lifetime_s.is_finite()
                        || dest.shard_lifetime_s <= 0.0
                    {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            "destructible shardImpulse must be >= 0 and shardLifetimeS > 0",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if let Some(ref mesh) = dest.shard_mesh
                        && !mesh.starts_with("builtin:")
                        && !doc.assets.contains_key(mesh)
                    {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            format!("destructible.shardMesh '{mesh}' not found in scene.assets"),
                            Some(eid),
                            Some(format!("{base}/shardMesh")),
                        );
                    }
                    if let Some(ref col) = dest.shard_color
                        && !is_valid_hex_color(col)
                    {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            format!("destructible.shardColor '{col}' is not a valid hex color"),
                            Some(eid),
                            Some(format!("{base}/shardColor")),
                        );
                    }
                    if let Some(ref db_key) = dest.loot_database {
                        let db_loaded = match doc.assets.get(db_key) {
                            Some(decl) if decl.kind == AssetKind::Items => project_root
                                .and_then(|root| {
                                    std::fs::read_to_string(root.join(&decl.path)).ok()
                                })
                                .and_then(|raw| parse_items_json(&raw).ok()),
                            _ => {
                                push_finding(
                                    &mut findings,
                                    "vehicle-destructible-invalid",
                                    format!(
                                        "destructible.lootDatabase '{db_key}' is missing or not kind 'items'"
                                    ),
                                    Some(eid),
                                    Some(format!("{base}/lootDatabase")),
                                );
                                None
                            }
                        };
                        if let Some(ref table_id) = dest.loot_table
                            && let Some(ref db) = db_loaded
                            && !db.loot_tables.iter().any(|t| t.id == *table_id)
                        {
                            push_finding(
                                &mut findings,
                                "vehicle-destructible-invalid",
                                format!(
                                    "destructible.lootTable '{table_id}' not found in '{db_key}'"
                                ),
                                Some(eid),
                                Some(format!("{base}/lootTable")),
                            );
                        }
                    } else if dest.loot_table.is_some() {
                        push_finding(
                            &mut findings,
                            "vehicle-destructible-invalid",
                            "destructible.lootTable requires destructible.lootDatabase",
                            Some(eid),
                            Some(format!("{base}/lootTable")),
                        );
                    }
                }
                Component::GpuParticles(gp) => {
                    let base = format!("/entities/{idx}/components/gpuParticles");
                    if !(1..=65_536).contains(&gp.count) {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            format!("gpuParticles.count ({}) must be within 1..=65536", gp.count),
                            Some(eid),
                            Some(format!("{base}/count")),
                        );
                    }
                    if gp
                        .bounds_extents
                        .iter()
                        .any(|v| !v.is_finite() || *v <= 0.0)
                    {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            "gpuParticles.boundsExtents must be finite and > 0",
                            Some(eid),
                            Some(format!("{base}/boundsExtents")),
                        );
                    }
                    if gp.velocity.iter().any(|v| !v.is_finite())
                        || !gp.gravity.is_finite()
                        || !gp.turbulence_strength.is_finite()
                        || gp.turbulence_strength < 0.0
                        || !gp.turbulence_frequency.is_finite()
                        || gp.turbulence_frequency <= 0.0
                    {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            "gpuParticles velocity/gravity/turbulence parameters invalid",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if gp.size_range.iter().any(|v| !v.is_finite() || *v <= 0.0)
                        || gp.size_range[0] > gp.size_range[1]
                        || gp
                            .lifetime_range
                            .iter()
                            .any(|v| !v.is_finite() || *v <= 0.0)
                        || gp.lifetime_range[0] > gp.lifetime_range[1]
                    {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            "gpuParticles sizeRange/lifetimeRange must be positive and ordered",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if !is_valid_hex_color(&gp.color_start) || !is_valid_hex_color(&gp.color_end) {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            "gpuParticles colorStart/colorEnd must be valid hex colors",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if let Some(ref tex) = gp.texture
                        && !doc.assets.contains_key(tex)
                    {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            format!("gpuParticles.texture '{tex}' not found in scene.assets"),
                            Some(eid),
                            Some(format!("{base}/texture")),
                        );
                    }
                    if let Some([cols, rows]) = gp.flipbook_grid
                        && (cols == 0 || rows == 0)
                    {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            "gpuParticles.flipbookGrid entries must be >= 1",
                            Some(eid),
                            Some(format!("{base}/flipbookGrid")),
                        );
                    }
                    if !gp.soft_depth_fade.is_finite()
                        || gp.soft_depth_fade < 0.0
                        || !gp.collision_bounce.is_finite()
                        || !(0.0..=1.0).contains(&gp.collision_bounce)
                    {
                        push_finding(
                            &mut findings,
                            "gpu-particles-invalid",
                            "gpuParticles softDepthFade must be >= 0 and collisionBounce in 0..=1",
                            Some(eid),
                            Some(base),
                        );
                    }
                }
                Component::PostFxVolume(pv) => {
                    let base = format!("/entities/{idx}/components/postFxVolume");
                    if pv.extents.iter().any(|v| !v.is_finite() || *v <= 0.0)
                        || !pv.radius.is_finite()
                        || pv.radius <= 0.0
                        || !pv.blend_distance.is_finite()
                        || pv.blend_distance < 0.0
                    {
                        push_finding(
                            &mut findings,
                            "postfx-volume-invalid",
                            "postFxVolume extents/radius must be > 0 and blendDistance >= 0",
                            Some(eid),
                            Some(base.clone()),
                        );
                    }
                    if !pv.lut_intensity.is_finite() || !(0.0..=1.0).contains(&pv.lut_intensity) {
                        push_finding(
                            &mut findings,
                            "postfx-volume-invalid",
                            format!(
                                "postFxVolume.lutIntensity ({}) must be finite and within 0..=1",
                                pv.lut_intensity
                            ),
                            Some(eid),
                            Some(format!("{base}/lutIntensity")),
                        );
                    }
                    for (name, opt) in [
                        ("exposure", pv.exposure),
                        ("bloomIntensity", pv.bloom_intensity),
                        ("vignette", pv.vignette),
                        ("saturation", pv.saturation),
                        ("contrast", pv.contrast),
                        ("temperature", pv.temperature),
                        ("tint", pv.tint),
                    ] {
                        if let Some(v) = opt
                            && !v.is_finite()
                        {
                            push_finding(
                                &mut findings,
                                "postfx-volume-invalid",
                                format!("postFxVolume.{name} must be finite"),
                                Some(eid),
                                Some(format!("{base}/{name}")),
                            );
                        }
                    }
                    if let Some(ref lut) = pv.lut_asset {
                        match doc.assets.get(lut) {
                            Some(decl) if decl.kind == AssetKind::Lut => {}
                            _ => push_finding(
                                &mut findings,
                                "postfx-volume-invalid",
                                format!("postFxVolume.lutAsset '{lut}' missing or not kind 'lut'"),
                                Some(eid),
                                Some(format!("{base}/lutAsset")),
                            ),
                        }
                    }
                }
            }
        }

        if (has_dynamic_body || has_trigger) && collider_ref.is_none() {
            push_finding(
                &mut findings,
                "missing-collider",
                format!("entity '{eid}' requires a collider component"),
                Some(eid),
                Some(format!("/entities/{idx}/components/collider")),
            );
        }
        if has_trigger
            && let Some(col) = collider_ref
            && !col.is_trigger
        {
            push_finding(
                &mut findings,
                "trigger-needs-trigger-collider",
                format!("trigger entity '{eid}' collider must set isTrigger: true"),
                Some(eid),
                Some(format!("/entities/{idx}/components/collider/isTrigger")),
            );
        }

        if let (Some(Component::Sprite(sp)), Some(Component::Script(sc))) =
            (ent.components.get("sprite"), ent.components.get("script"))
            && !sp.visible
        {
            let calls_set_sprite_visible = project_root
                .filter(|_| is_safe_relative_path(&sc.module))
                .and_then(|root| std::fs::read_to_string(root.join(&sc.module)).ok())
                .is_some_and(|src| src.contains("setSpriteVisible"));
            if !calls_set_sprite_visible {
                push_finding(
                    &mut findings,
                    "sprite-hidden-with-script",
                    format!(
                        "entity '{eid}' has sprite.visible: false paired with script '{}' that never calls setSpriteVisible",
                        sc.module
                    ),
                    Some(eid),
                    Some(format!("/entities/{idx}/components/sprite/visible")),
                );
            }
        }
    }

    // 8. Scene-level checks
    if primary_cameras != 1 {
        push_finding(
            &mut findings,
            "primary-camera",
            format!("found {primary_cameras} primary cameras (expected exactly 1)"),
            None,
            Some("/entities".to_string()),
        );
    }

    if doc.meta.scene_kind == SceneKind::Gameplay && player_spawns == 0 {
        push_finding(
            &mut findings,
            "player-spawn",
            "no entity carries a spawn component with for: \"player\"",
            None,
            Some("/entities".to_string()),
        );
    }

    if !ordered_goals.is_empty() {
        ordered_goals.sort_unstable();
        let expected: Vec<u32> = (1..=ordered_goals.len() as u32).collect();
        if ordered_goals != expected {
            push_finding(
                &mut findings,
                "goal-order",
                format!(
                    "ordered goals {ordered_goals:?} must form strict sequence 1..={}",
                    expected.len()
                ),
                None,
                Some("/entities".to_string()),
            );
        }
    }

    if doc.meta.space == SceneSpace::ThreeD && mesh_count > 0 && light_count == 0 {
        push_finding(
            &mut findings,
            "unlit",
            "3D scene contains meshes but zero lights",
            None,
            Some("/entities".to_string()),
        );
    }

    if let Some(root) = project_root {
        check_localized_strings(&mut findings, doc, root);
    }

    if let Some(ref default_font) = manifest
        .and_then(|m| m.ui.as_ref())
        .and_then(|u| u.default_font_asset.as_deref())
    {
        validate_font_ref(
            &mut findings,
            doc,
            project_root,
            default_font,
            None,
            "/ui/defaultFontAsset",
        );
    }

    if let Some(ref ui) = doc.ui {
        check_ui_scene_load_refs(&mut findings, &ui.root, project_root);
        check_ui_font_refs(&mut findings, doc, &ui.root, project_root);
    }

    ValidationReport::from_findings(findings)
}

fn prefab_stem_from_path(rel_path: &str) -> &str {
    let base = rel_path.rsplit(['/', '\\']).next().unwrap_or(rel_path);
    base.strip_suffix(".prefab.json")
        .or_else(|| base.strip_suffix(".json"))
        .unwrap_or(base)
}

/// Validates a parsed [`PrefabDocument`] for schema version, duplicate IDs,
/// dangling parents, and direct/indirect cycles (`prefab-cycle`).
pub fn validate_prefab(prefab: &PrefabDocument) -> ValidationReport {
    let mut findings = Vec::new();
    if prefab.schema_version != zulvox_contract::SCHEMA_VERSION {
        push_finding(
            &mut findings,
            "schema-shape",
            format!(
                "unsupported prefab schemaVersion {} (expected {})",
                prefab.schema_version,
                zulvox_contract::SCHEMA_VERSION
            ),
            None,
            Some("/schemaVersion".to_string()),
        );
    }

    let mut id_set = BTreeSet::new();
    let mut parent_map: BTreeMap<&str, &str> = BTreeMap::new();
    for (idx, ent) in prefab.entities.iter().enumerate() {
        if ent.id.trim().is_empty() {
            push_finding(
                &mut findings,
                "empty-entity-id",
                format!("prefab entity at index {idx} has an empty id"),
                None,
                Some(format!("/entities/{idx}/id")),
            );
            continue;
        }
        if !id_set.insert(ent.id.as_str()) {
            push_finding(
                &mut findings,
                "duplicate-entity-id",
                format!("duplicate prefab entity id '{}'", ent.id),
                Some(&ent.id),
                Some(format!("/entities/{idx}/id")),
            );
        }
        if let Some(ref p) = ent.parent {
            parent_map.insert(ent.id.as_str(), p.as_str());
        }
        if let Some(ref child_prefab) = ent.prefab
            && !prefab.id.is_empty()
            && prefab_stem_from_path(child_prefab) == prefab.id
        {
            push_finding(
                &mut findings,
                "prefab-cycle",
                format!(
                    "prefab '{}' entity '{}' references itself ('{child_prefab}')",
                    prefab.id, ent.id
                ),
                Some(&ent.id),
                Some(format!("/entities/{idx}/prefab")),
            );
        }
    }

    for (idx, ent) in prefab.entities.iter().enumerate() {
        if let Some(ref p) = ent.parent
            && !id_set.contains(p.as_str())
        {
            push_finding(
                &mut findings,
                "dangling-parent",
                format!("prefab entity '{}' references missing parent '{p}'", ent.id),
                Some(&ent.id),
                Some(format!("/entities/{idx}/parent")),
            );
        }
    }

    for ent in &prefab.entities {
        let mut visited = BTreeSet::new();
        let mut cur = ent.id.as_str();
        visited.insert(cur);
        while let Some(&next) = parent_map.get(cur) {
            if !visited.insert(next) {
                push_finding(
                    &mut findings,
                    "prefab-cycle",
                    format!(
                        "parent chain for prefab entity '{}' cycles at '{next}'",
                        ent.id
                    ),
                    Some(&ent.id),
                    None,
                );
                break;
            }
            cur = next;
        }
    }

    ValidationReport::from_findings(findings)
}

fn validate_prefab_file(
    rel_path: &str,
    project_root: &Path,
    outer_entity_id: Option<&str>,
    field_path: &str,
    visiting: &mut Vec<String>,
    checked: &mut BTreeSet<String>,
    out: &mut Vec<Finding>,
) {
    let norm = rel_path.replace('\\', "/");
    if visiting.contains(&norm) {
        push_finding(
            out,
            "prefab-cycle",
            format!("prefab '{rel_path}' participates in a recursive reference cycle"),
            outer_entity_id,
            Some(field_path.to_string()),
        );
        return;
    }
    if checked.contains(&norm) {
        return;
    }
    let full = project_root.join(rel_path);
    if !full.is_file() {
        push_finding(
            out,
            "prefab-missing",
            format!("prefab file '{rel_path}' not found in project"),
            outer_entity_id,
            Some(field_path.to_string()),
        );
        return;
    }
    let raw = match std::fs::read_to_string(&full) {
        Ok(s) => s,
        Err(err) => {
            push_finding(
                out,
                "prefab-missing",
                format!("failed to read prefab '{rel_path}': {err}"),
                outer_entity_id,
                Some(field_path.to_string()),
            );
            return;
        }
    };
    let prefab = match parse_prefab_json(&raw) {
        Ok(p) => p,
        Err(err) => {
            push_finding(
                out,
                "schema-shape",
                format!("invalid prefab JSON '{rel_path}': {err}"),
                outer_entity_id,
                Some(field_path.to_string()),
            );
            checked.insert(norm);
            return;
        }
    };

    let rep = validate_prefab(&prefab);
    for mut f in rep.findings {
        if f.entity_id.is_none() {
            f.entity_id = outer_entity_id.map(ToOwned::to_owned);
        }
        if f.path.is_none() {
            f.path = Some(field_path.to_string());
        }
        out.push(f);
    }

    visiting.push(norm.clone());
    for (idx, ent) in prefab.entities.iter().enumerate() {
        if let Some(ref nested) = ent.prefab {
            if !is_safe_relative_path(nested) {
                push_finding(
                    out,
                    "asset-path-not-relative",
                    format!(
                        "prefab '{}' entity '{}' references unsafe prefab path '{nested}'",
                        prefab.id, ent.id
                    ),
                    outer_entity_id.or(Some(ent.id.as_str())),
                    Some(format!("{rel_path}#/entities/{idx}/prefab")),
                );
            } else {
                validate_prefab_file(
                    nested,
                    project_root,
                    outer_entity_id.or(Some(ent.id.as_str())),
                    &format!("{rel_path}#/entities/{idx}/prefab"),
                    visiting,
                    checked,
                    out,
                );
            }
        }
    }
    visiting.pop();
    checked.insert(norm);
}

/// Validates optional `distribution` manifest metadata against v2.0.0 constraints.
fn validate_distribution_config(
    dist: &zulvox_contract::DistributionConfig,
    out: &mut Vec<Finding>,
) {
    let is_semver_like = |v: &str| {
        let base = v.split('-').next().unwrap_or("");
        let parts: Vec<&str> = base.split('.').collect();
        (2..=3).contains(&parts.len())
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
            && v.is_ascii()
            && !v.chars().any(char::is_whitespace)
    };
    let is_reverse_dns = |id: &str| {
        let segs: Vec<&str> = id.split('.').collect();
        segs.len() >= 2
            && segs.iter().all(|s| {
                !s.is_empty()
                    && s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                    && s.chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            })
    };

    if dist.version.trim().is_empty() || !is_semver_like(&dist.version) {
        push_finding(
            out,
            "distribution-config-invalid",
            format!(
                "distribution.version '{}' must be a non-empty semver-like string (e.g. '1.0.0')",
                dist.version
            ),
            None,
            Some("/distribution/version".to_string()),
        );
    }
    if let Some(ref bid) = dist.bundle_id
        && !is_reverse_dns(bid)
    {
        push_finding(
            out,
            "distribution-config-invalid",
            format!("distribution.bundleId '{bid}' must be a valid reverse-DNS identifier"),
            None,
            Some("/distribution/bundleId".to_string()),
        );
    }
    if let Some(ref pkg) = dist.android_package
        && (!is_reverse_dns(pkg) || pkg.contains('-'))
    {
        push_finding(
            out,
            "distribution-config-invalid",
            format!(
                "distribution.androidPackage '{pkg}' must be a valid reverse-DNS Java/Kotlin package (no hyphens)"
            ),
            None,
            Some("/distribution/androidPackage".to_string()),
        );
    }
    if let Some(min_sdk) = dist.android_min_sdk
        && !(21..=36).contains(&min_sdk)
    {
        push_finding(
            out,
            "distribution-config-invalid",
            format!("distribution.androidMinSdk {min_sdk} must be in 21..=36"),
            None,
            Some("/distribution/androidMinSdk".to_string()),
        );
    }
    if let Some(ref team) = dist.apple_team_id
        && (team.is_empty() || team.len() > 16 || !team.chars().all(|c| c.is_ascii_alphanumeric()))
    {
        push_finding(
            out,
            "distribution-config-invalid",
            format!("distribution.appleTeamId '{team}' must be 1..=16 ASCII alphanumeric chars"),
            None,
            Some("/distribution/appleTeamId".to_string()),
        );
    }
    if let Some(ref ts_url) = dist.timestamp_url
        && (!ts_url.starts_with("https://")
            || ts_url.len() <= "https://".len()
            || ts_url.chars().any(char::is_whitespace))
    {
        push_finding(
            out,
            "distribution-config-invalid",
            format!(
                "distribution.timestampUrl '{ts_url}' must be an https:// URL with no whitespace"
            ),
            None,
            Some("/distribution/timestampUrl".to_string()),
        );
    }
    if let Some(ref id) = dist.signing_identity {
        let upper = id.to_ascii_uppercase();
        if id.trim().is_empty() || upper.contains("-----BEGIN") || upper.contains("PRIVATE KEY") {
            push_finding(
                out,
                "distribution-config-invalid",
                "distribution.signingIdentity must be a non-empty public certificate identity without private key material".to_string(),
                None,
                Some("/distribution/signingIdentity".to_string()),
            );
        }
    }
}

/// Validates live/persistent [`GraphicsSettings`] against v1.5.0+ bounds.
pub fn validate_graphics_settings(settings: &GraphicsSettings) -> ValidationReport {
    let mut findings = Vec::new();
    if !settings.render_scale.is_finite() || !(0.5..=1.0).contains(&settings.render_scale) {
        push_finding(
            &mut findings,
            "graphics-settings-invalid",
            format!(
                "renderScale {} must be finite and in 0.5..=1.0",
                settings.render_scale
            ),
            None,
            Some("/renderScale".to_string()),
        );
    }
    if settings.render_width.is_some() != settings.render_height.is_some() {
        push_finding(
            &mut findings,
            "graphics-settings-invalid",
            "renderWidth and renderHeight must both be set or both omitted".to_string(),
            None,
            Some("/renderWidth".to_string()),
        );
    }
    if let Some(rw) = settings.render_width
        && !(64..=7680).contains(&rw)
    {
        push_finding(
            &mut findings,
            "graphics-settings-invalid",
            format!("renderWidth {rw} must be in 64..=7680"),
            None,
            Some("/renderWidth".to_string()),
        );
    }
    if let Some(rh) = settings.render_height
        && !(64..=4320).contains(&rh)
    {
        push_finding(
            &mut findings,
            "graphics-settings-invalid",
            format!("renderHeight {rh} must be in 64..=4320"),
            None,
            Some("/renderHeight".to_string()),
        );
    }
    ValidationReport::from_findings(findings)
}

fn validate_material_doc(
    findings: &mut Vec<Finding>,
    key: &str,
    mat: &zulvox_contract::MaterialDocument,
    doc: &SceneDocument,
) {
    let base = format!("/assets/{key}");
    if mat.id.trim().is_empty() || mat.name.trim().is_empty() {
        push_finding(
            findings,
            "material-invalid",
            format!("material '{key}' requires non-empty id and name"),
            None,
            Some(base.clone()),
        );
    }
    if let Some(ref col) = mat.base_color
        && !is_valid_hex_color(col)
    {
        push_finding(
            findings,
            "material-invalid",
            format!("material '{key}' baseColor '{col}' is not a valid hex color"),
            None,
            Some(format!("{base}/baseColor")),
        );
    }
    if let Some(ref em) = mat.emissive
        && !is_valid_hex_color(em)
    {
        push_finding(
            findings,
            "material-invalid",
            format!("material '{key}' emissive '{em}' is not a valid hex color"),
            None,
            Some(format!("{base}/emissive")),
        );
    }
    if let Some(m) = mat.metallic
        && (!m.is_finite() || !(0.0..=1.0).contains(&m))
    {
        push_finding(
            findings,
            "material-invalid",
            format!("material '{key}' metallic {m} must be in [0, 1]"),
            None,
            Some(format!("{base}/metallic")),
        );
    }
    if let Some(r) = mat.roughness
        && (!r.is_finite() || !(0.0..=1.0).contains(&r))
    {
        push_finding(
            findings,
            "material-invalid",
            format!("material '{key}' roughness {r} must be in [0, 1]"),
            None,
            Some(format!("{base}/roughness")),
        );
    }
    if let Some(s) = mat.emissive_strength
        && (!s.is_finite() || s < 0.0)
    {
        push_finding(
            findings,
            "material-invalid",
            format!("material '{key}' emissiveStrength {s} must be finite and >= 0"),
            None,
            Some(format!("{base}/emissiveStrength")),
        );
    }
    if let Some(op) = mat.opacity
        && (!op.is_finite() || !(0.0..=1.0).contains(&op))
    {
        push_finding(
            findings,
            "material-invalid",
            format!("material '{key}' opacity {op} must be in [0, 1]"),
            None,
            Some(format!("{base}/opacity")),
        );
    }
    for (field, opt) in [
        ("albedoMap", &mat.albedo_map),
        ("normalMap", &mat.normal_map),
        ("metallicRoughnessMap", &mat.metallic_roughness_map),
        ("emissiveMap", &mat.emissive_map),
        ("aoMap", &mat.ao_map),
    ] {
        if let Some(tex_key) = opt
            && !doc.assets.contains_key(tex_key)
        {
            push_finding(
                findings,
                "material-invalid",
                format!("material '{key}' {field} references undeclared asset '{tex_key}'"),
                None,
                Some(format!("{base}/{field}")),
            );
        }
    }
    if let Some(ref sh_key) = mat.shader {
        match doc.assets.get(sh_key) {
            Some(decl) if decl.kind == AssetKind::Shader => {}
            _ => push_finding(
                findings,
                "material-invalid",
                format!(
                    "material '{key}' shader references invalid or undeclared shader asset '{sh_key}'"
                ),
                None,
                Some(format!("{base}/shader")),
            ),
        }
    }
}

fn validate_ktx2_bytes(findings: &mut Vec<Finding>, key: &str, path: &str, bytes: &[u8]) {
    const KTX2_MAGIC: [u8; 12] = [
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
    ];
    let fpath = Some(format!("/assets/{key}/path"));
    if bytes.len() < 80 || bytes[..12] != KTX2_MAGIC {
        push_finding(
            findings,
            "texture-ktx2-invalid",
            format!("asset '{key}' ({path}) is missing the 12-byte KTX2 header magic"),
            None,
            fpath,
        );
        return;
    }
    let vk_format = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let width = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let height = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    if width == 0 || height == 0 {
        push_finding(
            findings,
            "texture-ktx2-invalid",
            format!("asset '{key}' ({path}) has invalid KTX2 dimensions {width}x{height}"),
            None,
            fpath,
        );
        return;
    }
    if !matches!(vk_format, 37 | 43 | 145 | 146 | 157 | 158) {
        push_finding(
            findings,
            "texture-ktx2-invalid",
            format!(
                "asset '{key}' ({path}) uses unsupported KTX2 vkFormat {vk_format} (expected RGBA8 37/43, BC7 145/146, or ASTC 4x4 157/158)"
            ),
            None,
            fpath,
        );
    }
}

fn validate_behavior_tree_doc(
    findings: &mut Vec<Finding>,
    asset_key: &str,
    bt: &BehaviorTreeDocument,
    eid: Option<&str>,
) {
    let base = format!("/assets/{asset_key}");
    if bt.schema_version != zulvox_contract::SCHEMA_VERSION {
        push_finding(
            findings,
            "behavior-invalid",
            format!(
                "behavior tree '{}' schemaVersion {} must equal {}",
                asset_key,
                bt.schema_version,
                zulvox_contract::SCHEMA_VERSION
            ),
            eid,
            Some(base.clone()),
        );
    }
    if bt.id.trim().is_empty() || bt.name.trim().is_empty() {
        push_finding(
            findings,
            "behavior-invalid",
            format!("behavior tree '{asset_key}' requires non-empty id and name"),
            eid,
            Some(base.clone()),
        );
    }
    let mut seen = BTreeSet::new();
    fn visit_bt(
        findings: &mut Vec<Finding>,
        asset_key: &str,
        base: &str,
        eid: Option<&str>,
        node: &BtNode,
        seen: &mut BTreeSet<String>,
    ) {
        let nid = node.id();
        if nid.trim().is_empty() {
            push_finding(
                findings,
                "behavior-invalid",
                format!("behavior tree '{asset_key}' contains a node with an empty id"),
                eid,
                Some(base.to_string()),
            );
        } else if !seen.insert(nid.to_string()) {
            push_finding(
                findings,
                "behavior-invalid",
                format!("behavior tree '{asset_key}' contains duplicate node id '{nid}'"),
                eid,
                Some(base.to_string()),
            );
        }
        match node {
            BtNode::Selector { children, .. } | BtNode::Sequence { children, .. } => {
                if children.is_empty() {
                    push_finding(
                        findings,
                        "behavior-invalid",
                        format!(
                            "behavior tree '{asset_key}' composite node '{nid}' must have >= 1 child"
                        ),
                        eid,
                        Some(base.to_string()),
                    );
                }
                for ch in children {
                    visit_bt(findings, asset_key, base, eid, ch, seen);
                }
            }
            BtNode::Parallel {
                success_threshold,
                children,
                ..
            } => {
                if children.is_empty()
                    || *success_threshold == 0
                    || *success_threshold as usize > children.len()
                {
                    push_finding(
                        findings,
                        "behavior-invalid",
                        format!(
                            "behavior tree '{asset_key}' parallel node '{nid}' needs children and successThreshold in 1..={}",
                            children.len()
                        ),
                        eid,
                        Some(base.to_string()),
                    );
                }
                for ch in children {
                    visit_bt(findings, asset_key, base, eid, ch, seen);
                }
            }
            BtNode::Inverter { child, .. } | BtNode::Repeat { child, .. } => {
                visit_bt(findings, asset_key, base, eid, child, seen);
            }
            BtNode::Cooldown {
                duration_s, child, ..
            } => {
                if !duration_s.is_finite() || *duration_s <= 0.0 {
                    push_finding(
                        findings,
                        "behavior-invalid",
                        format!(
                            "behavior tree '{asset_key}' cooldown '{nid}' durationS must be > 0"
                        ),
                        eid,
                        Some(base.to_string()),
                    );
                }
                visit_bt(findings, asset_key, base, eid, child, seen);
            }
            BtNode::Wait { duration_s, .. } => {
                if !duration_s.is_finite() || *duration_s <= 0.0 {
                    push_finding(
                        findings,
                        "behavior-invalid",
                        format!("behavior tree '{asset_key}' wait '{nid}' durationS must be > 0"),
                        eid,
                        Some(base.to_string()),
                    );
                }
            }
            BtNode::MoveTo {
                stop_distance,
                speed,
                ..
            } => {
                if !stop_distance.is_finite() || *stop_distance < 0.0 {
                    push_finding(
                        findings,
                        "behavior-invalid",
                        format!(
                            "behavior tree '{asset_key}' move-to '{nid}' stopDistance must be >= 0"
                        ),
                        eid,
                        Some(base.to_string()),
                    );
                }
                if let Some(sp) = speed
                    && (!sp.is_finite() || *sp <= 0.0)
                {
                    push_finding(
                        findings,
                        "behavior-invalid",
                        format!("behavior tree '{asset_key}' move-to '{nid}' speed must be > 0"),
                        eid,
                        Some(base.to_string()),
                    );
                }
            }
            BtNode::CheckBlackboard { .. }
            | BtNode::SetBlackboard { .. }
            | BtNode::EmitEvent { .. }
            | BtNode::ScriptLeaf { .. } => {}
        }
    }
    visit_bt(findings, asset_key, &base, eid, &bt.root, &mut seen);
}

fn validate_dialogue_doc(
    findings: &mut Vec<Finding>,
    asset_key: &str,
    dlg: &DialogueDocument,
    scene: &SceneDocument,
    eid: Option<&str>,
) {
    let base = format!("/assets/{asset_key}/path");
    if dlg.schema_version != 1 {
        push_finding(
            findings,
            "dialogue-invalid",
            format!(
                "dialogue '{asset_key}' schemaVersion {} must equal 1",
                dlg.schema_version
            ),
            eid,
            Some(base.clone()),
        );
    }
    if dlg.id.trim().is_empty() || dlg.name.trim().is_empty() || dlg.entry_node.trim().is_empty() {
        push_finding(
            findings,
            "dialogue-invalid",
            format!("dialogue '{asset_key}' requires non-empty id, name, and entryNode"),
            eid,
            Some(base.clone()),
        );
    }
    if dlg.nodes.is_empty() {
        push_finding(
            findings,
            "dialogue-invalid",
            format!("dialogue '{asset_key}' must define at least one node"),
            eid,
            Some(base),
        );
        return;
    }

    let mut node_map = BTreeMap::new();
    for node in &dlg.nodes {
        let nid = node.id.trim();
        if nid.is_empty() {
            push_finding(
                findings,
                "dialogue-invalid",
                format!("dialogue '{asset_key}' contains a node with an empty id"),
                eid,
                Some(base.clone()),
            );
            continue;
        }
        if node_map.insert(nid.to_string(), node).is_some() {
            push_finding(
                findings,
                "dialogue-invalid",
                format!("dialogue '{asset_key}' contains duplicate node id '{nid}'"),
                eid,
                Some(base.clone()),
            );
        }
    }

    if !node_map.contains_key(dlg.entry_node.trim()) {
        push_finding(
            findings,
            "dialogue-invalid",
            format!(
                "dialogue '{asset_key}' entryNode '{}' does not exist",
                dlg.entry_node
            ),
            eid,
            Some(base.clone()),
        );
    }

    let check_str_key = |findings: &mut Vec<Finding>, raw: &str, ctx: &str| {
        let k = raw.strip_prefix('@').unwrap_or(raw);
        if k.trim().is_empty() || !scene.meta.strings.contains_key(k) {
            push_finding(
                findings,
                "dialogue-invalid",
                format!(
                    "dialogue '{asset_key}' {ctx} string key '{raw}' missing from meta.strings"
                ),
                eid,
                Some(base.clone()),
            );
        }
    };

    for node in &dlg.nodes {
        let nid = node.id.as_str();
        check_str_key(
            findings,
            &node.speaker_key,
            &format!("node '{nid}' speakerKey"),
        );
        check_str_key(findings, &node.line_key, &format!("node '{nid}' lineKey"));

        if let Some(ref next) = node.next
            && !node_map.contains_key(next.as_str())
        {
            push_finding(
                findings,
                "dialogue-invalid",
                format!("dialogue '{asset_key}' node '{nid}' next '{next}' does not exist"),
                eid,
                Some(base.clone()),
            );
        }
        if !node.end && node.next.is_none() && node.choices.is_empty() {
            push_finding(
                findings,
                "dialogue-invalid",
                format!(
                    "dialogue '{asset_key}' node '{nid}' is a dead end (set end=true, next, or choices)"
                ),
                eid,
                Some(base.clone()),
            );
        }

        let mut seen_choices = BTreeSet::new();
        for ch in &node.choices {
            if ch.id.trim().is_empty() || !seen_choices.insert(ch.id.as_str()) {
                push_finding(
                    findings,
                    "dialogue-invalid",
                    format!(
                        "dialogue '{asset_key}' node '{nid}' has empty or duplicate choice id '{}'",
                        ch.id
                    ),
                    eid,
                    Some(base.clone()),
                );
            }
            check_str_key(
                findings,
                &ch.text_key,
                &format!("node '{nid}' choice '{}' textKey", ch.id),
            );
            if let Some(ref next) = ch.next
                && !node_map.contains_key(next.as_str())
            {
                push_finding(
                    findings,
                    "dialogue-invalid",
                    format!(
                        "dialogue '{asset_key}' node '{nid}' choice '{}' next '{next}' does not exist",
                        ch.id
                    ),
                    eid,
                    Some(base.clone()),
                );
            }
            if let Some(ref cond) = ch.condition {
                let has_flag = cond.flag.as_deref().is_some_and(|s| !s.trim().is_empty());
                let has_counter = cond
                    .counter
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty());
                let has_item = cond.item.as_deref().is_some_and(|s| !s.trim().is_empty());
                if !has_flag && !has_counter && !has_item {
                    push_finding(
                        findings,
                        "dialogue-invalid",
                        format!(
                            "dialogue '{asset_key}' node '{nid}' choice '{}' condition requires flag, counter, or item",
                            ch.id
                        ),
                        eid,
                        Some(base.clone()),
                    );
                }
                if has_item && cond.min_count == Some(0) {
                    push_finding(
                        findings,
                        "items-inventory-invalid",
                        format!(
                            "dialogue '{asset_key}' node '{nid}' choice '{}' item condition minCount must be >= 1",
                            ch.id
                        ),
                        eid,
                        Some(base.clone()),
                    );
                }
            }
            for eff in &ch.effects {
                match eff {
                    zulvox_contract::DialogueEffect::SetFlag { key, .. }
                    | zulvox_contract::DialogueEffect::SetCounter { key, .. }
                    | zulvox_contract::DialogueEffect::AddCounter { key, .. }
                        if key.trim().is_empty() =>
                    {
                        push_finding(
                            findings,
                            "dialogue-invalid",
                            format!(
                                "dialogue '{asset_key}' choice '{}' effect has empty key",
                                ch.id
                            ),
                            eid,
                            Some(base.clone()),
                        );
                    }
                    zulvox_contract::DialogueEffect::GiveItem { item, count }
                    | zulvox_contract::DialogueEffect::TakeItem { item, count }
                        if item.trim().is_empty() || *count == 0 =>
                    {
                        push_finding(
                            findings,
                            "items-inventory-invalid",
                            format!(
                                "dialogue '{asset_key}' choice '{}' item effect requires non-empty item and count >= 1",
                                ch.id
                            ),
                            eid,
                            Some(base.clone()),
                        );
                    }
                    zulvox_contract::DialogueEffect::EmitEvent { event, .. }
                        if event.trim().is_empty() =>
                    {
                        push_finding(
                            findings,
                            "dialogue-invalid",
                            format!(
                                "dialogue '{asset_key}' choice '{}' emit-event has empty event name",
                                ch.id
                            ),
                            eid,
                            Some(base.clone()),
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    // BFS reachability from entryNode.
    if node_map.contains_key(dlg.entry_node.trim()) {
        let mut reachable = BTreeSet::new();
        let mut queue = vec![dlg.entry_node.trim().to_string()];
        while let Some(cur) = queue.pop() {
            if !reachable.insert(cur.clone()) {
                continue;
            }
            if let Some(n) = node_map.get(&cur) {
                if let Some(ref next) = n.next
                    && node_map.contains_key(next.as_str())
                {
                    queue.push(next.clone());
                }
                for ch in &n.choices {
                    if let Some(ref next) = ch.next
                        && node_map.contains_key(next.as_str())
                    {
                        queue.push(next.clone());
                    }
                }
            }
        }
        for nid in node_map.keys() {
            if !reachable.contains(nid) {
                push_finding(
                    findings,
                    "dialogue-invalid",
                    format!(
                        "dialogue '{asset_key}' node '{nid}' is unreachable from entryNode '{}'",
                        dlg.entry_node
                    ),
                    eid,
                    Some(base.clone()),
                );
            }
        }
    }
}

fn validate_sequence_doc(
    findings: &mut Vec<Finding>,
    eid: &str,
    path: &str,
    seq: &zulvox_contract::SequenceDocument,
    scene: &SceneDocument,
) {
    if !seq.duration_s.is_finite() || seq.duration_s <= 0.0 {
        push_finding(
            findings,
            "sequence-invalid",
            format!(
                "sequence '{}' durationS {} must be finite and > 0",
                seq.id, seq.duration_s
            ),
            Some(eid),
            Some(format!("{path}/sequence")),
        );
    }
    for (ti, track) in seq.tracks.iter().enumerate() {
        if scene.entity(&track.target_entity).is_none() {
            push_finding(
                findings,
                "sequence-invalid",
                format!(
                    "sequence '{}' track[{ti}] targets missing entity '{}'",
                    seq.id, track.target_entity
                ),
                Some(eid),
                Some(format!("{path}/sequence")),
            );
        }
        if !matches!(
            track.property.as_str(),
            "position" | "rotation" | "scale" | "visible" | "fov" | "splineProgress"
        ) {
            push_finding(
                findings,
                "sequence-invalid",
                format!(
                    "sequence '{}' track[{ti}] unsupported property '{}'",
                    seq.id, track.property
                ),
                Some(eid),
                Some(format!("{path}/sequence")),
            );
        }
        if track.property == "splineProgress" {
            match track.spline_entity.as_deref() {
                None => push_finding(
                    findings,
                    "sequence-invalid",
                    format!(
                        "sequence '{}' track[{ti}] property 'splineProgress' requires splineEntity",
                        seq.id
                    ),
                    Some(eid),
                    Some(format!("{path}/sequence")),
                ),
                Some(se) => match scene.entity(se) {
                    Some(ent) if ent.components.0.contains_key("spline") => {}
                    _ => push_finding(
                        findings,
                        "sequence-invalid",
                        format!(
                            "sequence '{}' track[{ti}] splineEntity '{se}' must exist and have a 'spline' component",
                            seq.id
                        ),
                        Some(eid),
                        Some(format!("{path}/sequence")),
                    ),
                },
            }
        }
        let mut prev_t = -1.0_f32;
        for (ki, kf) in track.keyframes.iter().enumerate() {
            if !kf.time_s.is_finite() || kf.time_s < 0.0 || kf.time_s > seq.duration_s + 1e-4 {
                push_finding(
                    findings,
                    "sequence-invalid",
                    format!(
                        "sequence '{}' track[{ti}] keyframe[{ki}] timeS {} out of [0, {}]",
                        seq.id, kf.time_s, seq.duration_s
                    ),
                    Some(eid),
                    Some(format!("{path}/sequence")),
                );
            }
            if kf.time_s < prev_t - 1e-5 {
                push_finding(
                    findings,
                    "sequence-invalid",
                    format!(
                        "sequence '{}' track[{ti}] keyframe[{ki}] timeS {} decreases from {prev_t}",
                        seq.id, kf.time_s
                    ),
                    Some(eid),
                    Some(format!("{path}/sequence")),
                );
            }
            prev_t = kf.time_s;
        }
    }
    for (ei, ev) in seq.events.iter().enumerate() {
        if ev.name.trim().is_empty()
            || !ev.time_s.is_finite()
            || ev.time_s < 0.0
            || ev.time_s > seq.duration_s + 1e-4
        {
            push_finding(
                findings,
                "sequence-invalid",
                format!(
                    "sequence '{}' event[{ei}] has invalid name or timeS {}",
                    seq.id, ev.time_s
                ),
                Some(eid),
                Some(format!("{path}/sequence")),
            );
        }
    }
}

fn validate_anim_graph_doc(
    findings: &mut Vec<Finding>,
    eid: &str,
    path: &str,
    graph: &zulvox_contract::AnimGraphDocument,
) {
    use zulvox_contract::{AnimBlendTree, AnimParamDef};

    if graph.states.is_empty() || !graph.states.contains_key(&graph.default_state) {
        push_finding(
            findings,
            "anim-graph-invalid",
            format!(
                "anim graph '{}' defaultState '{}' does not exist in states",
                graph.id, graph.default_state
            ),
            Some(eid),
            Some(path.to_string()),
        );
    }
    for (sname, st) in &graph.states {
        match (&st.clip, &st.blend_tree) {
            (Some(_), Some(_)) | (None, None) => push_finding(
                findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' state '{sname}' must specify exactly one of clip or blendTree",
                    graph.id
                ),
                Some(eid),
                Some(path.to_string()),
            ),
            (None, Some(AnimBlendTree::OneD { param, children })) => {
                if children.is_empty()
                    || !matches!(
                        graph.parameters.get(param),
                        Some(AnimParamDef::Float { .. })
                    )
                {
                    push_finding(
                        findings,
                        "anim-graph-invalid",
                        format!(
                            "anim graph '{}' 1D blendTree in '{sname}' requires non-empty children and float param '{param}'",
                            graph.id
                        ),
                        Some(eid),
                        Some(path.to_string()),
                    );
                }
            }
            (
                None,
                Some(AnimBlendTree::TwoD {
                    param_x,
                    param_y,
                    children,
                }),
            ) => {
                let px_ok = matches!(
                    graph.parameters.get(param_x),
                    Some(AnimParamDef::Float { .. })
                );
                let py_ok = matches!(
                    graph.parameters.get(param_y),
                    Some(AnimParamDef::Float { .. })
                );
                if children.is_empty() || !px_ok || !py_ok {
                    push_finding(
                        findings,
                        "anim-graph-invalid",
                        format!(
                            "anim graph '{}' 2D blendTree in '{sname}' requires non-empty children and float params '{param_x}', '{param_y}'",
                            graph.id
                        ),
                        Some(eid),
                        Some(path.to_string()),
                    );
                }
            }
            _ => {}
        }
        for ev in &st.events {
            if !ev.time_norm.is_finite() || !(0.0..=1.0).contains(&ev.time_norm) {
                push_finding(
                    findings,
                    "anim-graph-invalid",
                    format!(
                        "anim graph '{}' event '{}' in '{sname}' timeNorm {} must be in [0, 1]",
                        graph.id, ev.name, ev.time_norm
                    ),
                    Some(eid),
                    Some(path.to_string()),
                );
            }
        }
    }
    for (ti, tr) in graph.transitions.iter().enumerate() {
        let from_ok = tr.from == "*" || graph.states.contains_key(&tr.from);
        let to_ok = graph.states.contains_key(&tr.to);
        if !from_ok || !to_ok {
            push_finding(
                findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' transition[{ti}] references unknown state from='{}' to='{}'",
                    graph.id, tr.from, tr.to
                ),
                Some(eid),
                Some(path.to_string()),
            );
        }
        if !tr.crossfade_s.is_finite() || tr.crossfade_s < 0.0 {
            push_finding(
                findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' transition[{ti}] crossfadeS {} must be finite and >= 0",
                    graph.id, tr.crossfade_s
                ),
                Some(eid),
                Some(path.to_string()),
            );
        }
        if let Some(et) = tr.exit_time
            && (!et.is_finite() || et <= 0.0 || et > 1.0)
        {
            push_finding(
                findings,
                "anim-graph-invalid",
                format!(
                    "anim graph '{}' transition[{ti}] exitTime {et} must be in (0, 1]",
                    graph.id
                ),
                Some(eid),
                Some(path.to_string()),
            );
        }
        for cond in &tr.conditions {
            match graph.parameters.get(&cond.param) {
                Some(AnimParamDef::Float { .. })
                    if cond.float_value.is_some_and(f32::is_finite) => {}
                Some(AnimParamDef::Bool { .. }) if cond.bool_value.is_some() => {}
                _ => push_finding(
                    findings,
                    "anim-graph-invalid",
                    format!(
                        "anim graph '{}' transition[{ti}] condition on '{}' has unknown param or mismatched value",
                        graph.id, cond.param
                    ),
                    Some(eid),
                    Some(path.to_string()),
                ),
            }
        }
    }
}

fn check_localized_strings(out: &mut Vec<Finding>, doc: &SceneDocument, project_root: &Path) {
    let strings_dir = project_root.join("strings");
    if !strings_dir.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(&strings_dir) else {
        return;
    };
    let mut files: Vec<(String, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.ends_with(".strings.json") {
            files.push((name.to_string(), path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut catalogs: Vec<(String, StringsCatalog)> = Vec::new();
    for (name, path) in files {
        match std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<StringsCatalog>(&raw).ok())
        {
            Some(cat) => catalogs.push((name, cat)),
            None => push_finding(
                out,
                "schema-shape",
                format!("strings catalog 'strings/{name}' failed to parse as StringsCatalog"),
                None,
                Some(format!("/strings/{name}")),
            ),
        }
    }
    if catalogs.is_empty() {
        return;
    }

    let mut required_keys: BTreeSet<&str> = doc.meta.strings.keys().map(String::as_str).collect();
    for (_, cat) in &catalogs {
        if cat.locale.eq_ignore_ascii_case("en") {
            for k in cat.entries.keys() {
                required_keys.insert(k.as_str());
            }
        }
    }
    for (name, cat) in &catalogs {
        for key in &required_keys {
            if !cat.entries.contains_key(*key) {
                push_finding(
                    out,
                    "strings-missing-locale-key",
                    format!(
                        "locale '{}' (strings/{name}) is missing key '{key}'",
                        cat.locale
                    ),
                    None,
                    Some(format!("/strings/{name}/{key}")),
                );
            }
        }
    }
}

fn validate_scene_ref_path(
    findings: &mut Vec<Finding>,
    raw_path: &str,
    project_root: Option<&Path>,
    eid: Option<&str>,
    json_path: String,
    label: &str,
) {
    let valid_rel = !raw_path.is_empty()
        && raw_path.ends_with(".scene.json")
        && is_safe_relative_path(raw_path)
        && !raw_path.contains('\\')
        && !raw_path.contains(':');
    if !valid_rel {
        push_finding(
            findings,
            "scene-ref-invalid",
            format!("{label} '{raw_path}' must be a safe relative .scene.json path"),
            eid,
            Some(json_path),
        );
        return;
    }
    if let Some(root) = project_root {
        let full = root.join(raw_path);
        if !full.is_file() {
            push_finding(
                findings,
                "scene-ref-invalid",
                format!("{label} '{raw_path}' does not exist on disk"),
                eid,
                Some(json_path),
            );
        }
    }
}

fn validate_spritesheet_doc(
    findings: &mut Vec<Finding>,
    asset_key: &str,
    sheet: &SpriteSheetDocument,
    scene: &SceneDocument,
    eid: Option<&str>,
) {
    let base = format!("/assets/{asset_key}");
    if sheet.id.trim().is_empty() {
        push_finding(
            findings,
            "spritesheet-invalid",
            format!("spritesheet '{asset_key}' id must be non-empty"),
            eid,
            Some(format!("{base}/id")),
        );
    }
    match scene.assets.get(&sheet.texture) {
        Some(decl) if decl.kind == AssetKind::Texture || decl.kind == AssetKind::Tileset => {}
        _ => push_finding(
            findings,
            "spritesheet-invalid",
            format!(
                "spritesheet '{asset_key}' references missing or non-texture asset '{}'",
                sheet.texture
            ),
            eid,
            Some(format!("{base}/texture")),
        ),
    }
    let frame_count = sheet.frame_count();
    if frame_count == 0 {
        push_finding(
            findings,
            "spritesheet-invalid",
            format!("spritesheet '{asset_key}' defines zero addressable frames"),
            eid,
            Some(base.clone()),
        );
    }
    if sheet.clips.is_empty() {
        push_finding(
            findings,
            "spritesheet-invalid",
            format!("spritesheet '{asset_key}' must declare at least one clip"),
            eid,
            Some(format!("{base}/clips")),
        );
    }
    let mut seen_clips = BTreeSet::new();
    for clip in &sheet.clips {
        if clip.name.trim().is_empty() || !seen_clips.insert(clip.name.as_str()) {
            push_finding(
                findings,
                "spritesheet-invalid",
                format!(
                    "spritesheet '{asset_key}' has empty or duplicate clip '{}'",
                    clip.name
                ),
                eid,
                Some(format!("{base}/clips")),
            );
        }
        if clip.frames.is_empty() {
            push_finding(
                findings,
                "spritesheet-invalid",
                format!(
                    "spritesheet '{asset_key}' clip '{}' has no frames",
                    clip.name
                ),
                eid,
                Some(format!("{base}/clips")),
            );
        }
        if !clip.fps.is_finite() || clip.fps <= 0.0 {
            push_finding(
                findings,
                "spritesheet-invalid",
                format!(
                    "spritesheet '{asset_key}' clip '{}' fps {} must be finite and > 0",
                    clip.name, clip.fps
                ),
                eid,
                Some(format!("{base}/clips")),
            );
        }
        for &fi in &clip.frames {
            if frame_count > 0 && fi >= frame_count {
                push_finding(
                    findings,
                    "spritesheet-invalid",
                    format!(
                        "spritesheet '{asset_key}' clip '{}' references frame {fi} >= {frame_count}",
                        clip.name
                    ),
                    eid,
                    Some(format!("{base}/clips")),
                );
            }
        }
        for ev in &clip.events {
            if ev.event.trim().is_empty() || (frame_count > 0 && ev.frame >= frame_count) {
                push_finding(
                    findings,
                    "spritesheet-invalid",
                    format!(
                        "spritesheet '{asset_key}' clip '{}' has invalid event '{}' at frame {}",
                        clip.name, ev.event, ev.frame
                    ),
                    eid,
                    Some(format!("{base}/clips")),
                );
            }
        }
    }
}

fn validate_status_effect_spec(
    findings: &mut Vec<Finding>,
    rule_code: &str,
    eff: &StatusEffectSpec,
    eid: Option<&str>,
    path: &str,
) {
    if eff.id.trim().is_empty() || eff.stat.trim().is_empty() {
        push_finding(
            findings,
            rule_code,
            "status effect requires non-empty id and stat",
            eid,
            Some(path.to_string()),
        );
    }
    if !eff.value.is_finite() || !eff.duration_s.is_finite() || eff.duration_s <= 0.0 {
        push_finding(
            findings,
            rule_code,
            format!(
                "status effect '{}' value must be finite and durationS > 0",
                eff.id
            ),
            eid,
            Some(path.to_string()),
        );
    }
    if let Some(ti) = eff.tick_interval_s
        && (!ti.is_finite() || ti <= 0.0)
    {
        push_finding(
            findings,
            rule_code,
            format!(
                "status effect '{}' tickIntervalS ({ti}) must be finite and > 0",
                eff.id
            ),
            eid,
            Some(path.to_string()),
        );
    }
}

fn validate_item_database_doc(
    findings: &mut Vec<Finding>,
    asset_key: &str,
    db: &ItemDatabaseDocument,
    eid: Option<&str>,
) {
    let base = format!("/assets/{asset_key}/path");
    if db.schema_version != 1 {
        push_finding(
            findings,
            "items-inventory-invalid",
            format!(
                "items database '{asset_key}' schemaVersion {} must equal 1",
                db.schema_version
            ),
            eid,
            Some(base.clone()),
        );
    }
    if db.id.trim().is_empty() || db.name.trim().is_empty() {
        push_finding(
            findings,
            "items-inventory-invalid",
            format!("items database '{asset_key}' requires non-empty id and name"),
            eid,
            Some(base.clone()),
        );
    }
    let mut item_ids = BTreeSet::new();
    for item in &db.items {
        if item.id.trim().is_empty() || !item_ids.insert(item.id.as_str()) {
            push_finding(
                findings,
                "items-inventory-invalid",
                format!(
                    "items database '{asset_key}' has empty or duplicate item id '{}'",
                    item.id
                ),
                eid,
                Some(format!("{base}/items")),
            );
        }
        if item.name_key.trim().is_empty() {
            push_finding(
                findings,
                "items-inventory-invalid",
                format!(
                    "items database '{asset_key}' item '{}' requires non-empty nameKey",
                    item.id
                ),
                eid,
                Some(format!("{base}/items")),
            );
        }
        if item.stackable && item.max_stack == 0 {
            push_finding(
                findings,
                "items-inventory-invalid",
                format!(
                    "items database '{asset_key}' item '{}' maxStack must be >= 1",
                    item.id
                ),
                eid,
                Some(format!("{base}/items")),
            );
        }
        for (k, v) in &item.stat_modifiers {
            if k.trim().is_empty() || !v.is_finite() {
                push_finding(
                    findings,
                    "items-inventory-invalid",
                    format!(
                        "items database '{asset_key}' item '{}' has invalid stat modifier '{k}'={v}",
                        item.id
                    ),
                    eid,
                    Some(format!("{base}/items")),
                );
            }
        }
    }
    let mut table_ids = BTreeSet::new();
    for table in &db.loot_tables {
        if table.id.trim().is_empty() || !table_ids.insert(table.id.as_str()) {
            push_finding(
                findings,
                "items-inventory-invalid",
                format!(
                    "items database '{asset_key}' has empty or duplicate lootTable id '{}'",
                    table.id
                ),
                eid,
                Some(format!("{base}/lootTables")),
            );
        }
        if table.rolls == 0 {
            push_finding(
                findings,
                "items-inventory-invalid",
                format!(
                    "items database '{asset_key}' lootTable '{}' rolls must be >= 1",
                    table.id
                ),
                eid,
                Some(format!("{base}/lootTables")),
            );
        }
        for entry in &table.entries {
            if !item_ids.contains(entry.item.as_str()) {
                push_finding(
                    findings,
                    "items-inventory-invalid",
                    format!(
                        "items database '{asset_key}' lootTable '{}' references unknown item '{}'",
                        table.id, entry.item
                    ),
                    eid,
                    Some(format!("{base}/lootTables")),
                );
            }
            if !entry.weight.is_finite() || entry.weight <= 0.0 {
                push_finding(
                    findings,
                    "items-inventory-invalid",
                    format!(
                        "items database '{asset_key}' lootTable '{}' entry '{}' weight must be finite and > 0",
                        table.id, entry.item
                    ),
                    eid,
                    Some(format!("{base}/lootTables")),
                );
            }
            if entry.min_count == 0 || entry.max_count < entry.min_count {
                push_finding(
                    findings,
                    "items-inventory-invalid",
                    format!(
                        "items database '{asset_key}' lootTable '{}' entry '{}' has invalid count range {}..={}",
                        table.id, entry.item, entry.min_count, entry.max_count
                    ),
                    eid,
                    Some(format!("{base}/lootTables")),
                );
            }
        }
    }
}

fn check_ui_scene_load_refs(
    findings: &mut Vec<Finding>,
    node: &zulvox_contract::UiNode,
    project_root: Option<&Path>,
) {
    if let Some(ref action) = node.action
        && let Some(target) = action.strip_prefix("ui-scene-load:")
    {
        validate_scene_ref_path(
            findings,
            target,
            project_root,
            None,
            format!("/ui/{}/action", node.id),
            "ui-scene-load",
        );
    }
    for child in &node.children {
        check_ui_scene_load_refs(findings, child, project_root);
    }
}

fn has_supported_font_extension(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".ttf")
        || lower.ends_with(".otf")
        || lower.ends_with(".ttc")
        || lower.ends_with(".font.json")
        || lower.ends_with(".fnt")
}

fn validate_sfnt_header_at(bytes: &[u8], offset: usize) -> Result<(), String> {
    if offset.checked_add(12).is_none_or(|end| end > bytes.len()) {
        return Err("file too short for SFNT offset table".to_string());
    }
    let tag = &bytes[offset..offset + 4];
    let valid_tag = matches!(tag, [0x00, 0x01, 0x00, 0x00] | b"OTTO" | b"true" | b"typ1");
    if !valid_tag {
        return Err(format!("invalid SFNT sfntVersion tag {tag:?}"));
    }
    let num_tables = u16::from_be_bytes([bytes[offset + 4], bytes[offset + 5]]) as usize;
    if num_tables == 0 {
        return Err("SFNT declares 0 tables".to_string());
    }
    let dir_end = offset + 12 + num_tables * 16;
    if dir_end > bytes.len() {
        return Err("SFNT table directory exceeds file length".to_string());
    }
    for i in 0..num_tables {
        let rec = offset + 12 + i * 16;
        let tbl_off = u32::from_be_bytes(bytes[rec + 8..rec + 12].try_into().unwrap()) as usize;
        let tbl_len = u32::from_be_bytes(bytes[rec + 12..rec + 16].try_into().unwrap()) as usize;
        if tbl_off
            .checked_add(tbl_len)
            .is_none_or(|end| end > bytes.len())
        {
            return Err(format!("SFNT table[{i}] exceeds file length"));
        }
    }
    Ok(())
}

fn validate_sfnt_bytes(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 12 {
        return Err("font file smaller than 12-byte SFNT header".to_string());
    }
    if &bytes[0..4] == b"ttcf" {
        let major = u16::from_be_bytes([bytes[4], bytes[5]]);
        let num_fonts = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if !(1..=2).contains(&major) || num_fonts == 0 {
            return Err("invalid TTC collection header".to_string());
        }
        let table_end = 12usize
            .checked_add(num_fonts.saturating_mul(4))
            .ok_or_else(|| "TTC font offset table overflow".to_string())?;
        if table_end > bytes.len() {
            return Err("TTC font offset table exceeds file length".to_string());
        }
        for i in 0..num_fonts {
            let off_pos = 12 + i * 4;
            let font_off =
                u32::from_be_bytes(bytes[off_pos..off_pos + 4].try_into().unwrap()) as usize;
            validate_sfnt_header_at(bytes, font_off)?;
        }
        Ok(())
    } else {
        validate_sfnt_header_at(bytes, 0)
    }
}

fn validate_font_json_doc(
    findings: &mut Vec<Finding>,
    font_doc: &FontDocument,
    doc: &SceneDocument,
    project_root: &Path,
    font_file: &Path,
    rel_path: &str,
    entity_id: Option<&str>,
    json_path: &str,
) {
    if font_doc.schema_version != 1 {
        push_finding(
            findings,
            "font-invalid",
            format!(
                "font '{rel_path}' schemaVersion {} must equal 1",
                font_doc.schema_version
            ),
            entity_id,
            Some(json_path.to_string()),
        );
    }
    if !font_doc.line_height.is_finite() || font_doc.line_height <= 0.0 {
        push_finding(
            findings,
            "font-invalid",
            format!(
                "font '{rel_path}' lineHeight ({}) must be finite and > 0",
                font_doc.line_height
            ),
            entity_id,
            Some(json_path.to_string()),
        );
    }
    if let Some(bs) = font_doc.base_size
        && (!bs.is_finite() || bs <= 0.0)
    {
        push_finding(
            findings,
            "font-invalid",
            format!("font '{rel_path}' baseSize ({bs}) must be finite and > 0"),
            entity_id,
            Some(json_path.to_string()),
        );
    }
    let tex = font_doc.texture.trim();
    if tex.is_empty() {
        push_finding(
            findings,
            "font-invalid",
            format!("font '{rel_path}' texture must be non-empty"),
            entity_id,
            Some(json_path.to_string()),
        );
    } else if let Some(decl) = doc.assets.get(tex) {
        if !matches!(decl.kind, AssetKind::Texture | AssetKind::Tileset) {
            push_finding(
                findings,
                "font-invalid",
                format!(
                    "font '{rel_path}' texture asset '{tex}' has kind '{:?}', expected 'Texture'",
                    decl.kind
                ),
                entity_id,
                Some(json_path.to_string()),
            );
        }
    } else if !is_safe_relative_path(tex) {
        push_finding(
            findings,
            "font-invalid",
            format!(
                "font '{rel_path}' texture path '{tex}' must be a safe relative path or declared texture asset"
            ),
            entity_id,
            Some(json_path.to_string()),
        );
    } else {
        let in_root = project_root.join(tex).is_file();
        let next_to_font = font_file.parent().is_some_and(|p| p.join(tex).is_file());
        if !in_root && !next_to_font {
            push_finding(
                findings,
                "font-invalid",
                format!("font '{rel_path}' texture image '{tex}' not found in project"),
                entity_id,
                Some(json_path.to_string()),
            );
        }
    }
    if let Some(ref grid) = font_doc.grid {
        if grid.cell_width == 0 || grid.cell_height == 0 || grid.cols == 0 || grid.char_count == 0 {
            push_finding(
                findings,
                "font-invalid",
                format!("font '{rel_path}' grid cellWidth/cellHeight/cols/charCount must be > 0"),
                entity_id,
                Some(json_path.to_string()),
            );
        }
        if let Some(adv) = grid.advance_px
            && (!adv.is_finite() || adv <= 0.0)
        {
            push_finding(
                findings,
                "font-invalid",
                format!("font '{rel_path}' grid.advancePx ({adv}) must be finite and > 0"),
                entity_id,
                Some(json_path.to_string()),
            );
        }
    }
    for (ch, g) in &font_doc.glyphs {
        if !g.x_offset.is_finite() || !g.y_offset.is_finite() || !g.x_advance.is_finite() {
            push_finding(
                findings,
                "font-invalid",
                format!("font '{rel_path}' glyph '{ch}' has non-finite metrics"),
                entity_id,
                Some(json_path.to_string()),
            );
        }
    }
}

fn parse_bmfont_kv<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if line[i..].starts_with(&prefix) {
            let val_start = i + prefix.len();
            if val_start < bytes.len() && bytes[val_start] == b'"' {
                let rest = &line[val_start + 1..];
                if let Some(end_q) = rest.find('"') {
                    return Some(&rest[..end_q]);
                }
                return None;
            }
            let mut end = val_start;
            while end < bytes.len() && !bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            return Some(&line[val_start..end]);
        }
        let mut in_quotes = false;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                in_quotes = !in_quotes;
            } else if bytes[i].is_ascii_whitespace() && !in_quotes {
                break;
            }
            i += 1;
        }
        if i == start {
            i += 1;
        }
    }
    None
}

fn validate_bmfont_text(
    findings: &mut Vec<Finding>,
    raw: &str,
    project_root: &Path,
    font_file: &Path,
    rel_path: &str,
    entity_id: Option<&str>,
    json_path: &str,
) {
    let mut has_common = false;
    let mut valid_line_height = false;
    let mut has_page_zero = false;
    let mut page_count = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("common ") || trimmed == "common" {
            has_common = true;
            if let Some(lh_str) = parse_bmfont_kv(trimmed, "lineHeight")
                && let Ok(lh) = lh_str.parse::<f32>()
                && lh.is_finite()
                && lh > 0.0
            {
                valid_line_height = true;
            }
        } else if trimmed.starts_with("page ") || trimmed == "page" {
            page_count += 1;
            let page_id = parse_bmfont_kv(trimmed, "id").and_then(|s| s.parse::<u32>().ok());
            let Some(file) = parse_bmfont_kv(trimmed, "file") else {
                push_finding(
                    findings,
                    "font-invalid",
                    format!("BMFont '{rel_path}' page line is missing file=\"...\""),
                    entity_id,
                    Some(json_path.to_string()),
                );
                continue;
            };
            if !is_safe_relative_path(file) {
                push_finding(
                    findings,
                    "font-invalid",
                    format!("BMFont '{rel_path}' page file '{file}' must be a safe relative path"),
                    entity_id,
                    Some(json_path.to_string()),
                );
                continue;
            }
            let in_parent = font_file.parent().is_some_and(|p| p.join(file).is_file());
            let in_root = project_root.join(file).is_file();
            if !in_parent && !in_root {
                push_finding(
                    findings,
                    "font-invalid",
                    format!("BMFont '{rel_path}' page file '{file}' not found in project"),
                    entity_id,
                    Some(json_path.to_string()),
                );
                continue;
            }
            if page_id == Some(0) {
                has_page_zero = true;
            }
        } else if trimmed.starts_with("char ") {
            let id_ok = parse_bmfont_kv(trimmed, "id").is_some_and(|s| s.parse::<i32>().is_ok());
            let x_ok = parse_bmfont_kv(trimmed, "x").is_some_and(|s| s.parse::<u32>().is_ok());
            let y_ok = parse_bmfont_kv(trimmed, "y").is_some_and(|s| s.parse::<u32>().is_ok());
            let w_ok = parse_bmfont_kv(trimmed, "width").is_some_and(|s| s.parse::<u32>().is_ok());
            let h_ok = parse_bmfont_kv(trimmed, "height").is_some_and(|s| s.parse::<u32>().is_ok());
            let adv_ok = parse_bmfont_kv(trimmed, "xadvance")
                .is_some_and(|s| s.parse::<f32>().is_ok_and(f32::is_finite));
            if !id_ok || !x_ok || !y_ok || !w_ok || !h_ok || !adv_ok {
                push_finding(
                    findings,
                    "font-invalid",
                    format!("BMFont '{rel_path}' contains malformed char entry '{trimmed}'"),
                    entity_id,
                    Some(json_path.to_string()),
                );
                break;
            }
        }
    }

    if !has_common || !valid_line_height {
        push_finding(
            findings,
            "font-invalid",
            format!("BMFont '{rel_path}' requires a valid `common lineHeight=...` header (> 0)"),
            entity_id,
            Some(json_path.to_string()),
        );
    }
    if page_count == 0 || !has_page_zero {
        push_finding(
            findings,
            "font-invalid",
            format!("BMFont '{rel_path}' requires a valid `page id=0 file=\"...\"` declaration"),
            entity_id,
            Some(json_path.to_string()),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_font_file_on_disk(
    findings: &mut Vec<Finding>,
    doc: &SceneDocument,
    project_root: &Path,
    full_path: &Path,
    rel_path: &str,
    entity_id: Option<&str>,
    json_path: &str,
) {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".ttf") || lower.ends_with(".otf") || lower.ends_with(".ttc") {
        match std::fs::read(full_path) {
            Ok(bytes) => {
                if let Err(err) = validate_sfnt_bytes(&bytes) {
                    push_finding(
                        findings,
                        "font-invalid",
                        format!("invalid font '{rel_path}': {err}"),
                        entity_id,
                        Some(json_path.to_string()),
                    );
                }
            }
            Err(err) => push_finding(
                findings,
                "font-invalid",
                format!("failed to read font '{rel_path}': {err}"),
                entity_id,
                Some(json_path.to_string()),
            ),
        }
    } else if lower.ends_with(".font.json") {
        match std::fs::read_to_string(full_path) {
            Ok(raw) => match parse_font_json(&raw) {
                Ok(font_doc) => validate_font_json_doc(
                    findings,
                    &font_doc,
                    doc,
                    project_root,
                    full_path,
                    rel_path,
                    entity_id,
                    json_path,
                ),
                Err(err) => push_finding(
                    findings,
                    "font-invalid",
                    format!("invalid .font.json '{rel_path}': {err}"),
                    entity_id,
                    Some(json_path.to_string()),
                ),
            },
            Err(err) => push_finding(
                findings,
                "font-invalid",
                format!("failed to read font '{rel_path}': {err}"),
                entity_id,
                Some(json_path.to_string()),
            ),
        }
    } else if lower.ends_with(".fnt") {
        match std::fs::read_to_string(full_path) {
            Ok(raw) => validate_bmfont_text(
                findings,
                &raw,
                project_root,
                full_path,
                rel_path,
                entity_id,
                json_path,
            ),
            Err(err) => push_finding(
                findings,
                "font-invalid",
                format!("failed to read BMFont '{rel_path}': {err}"),
                entity_id,
                Some(json_path.to_string()),
            ),
        }
    } else {
        push_finding(
            findings,
            "font-invalid",
            format!(
                "unsupported font extension on '{rel_path}' (expected .ttf, .otf, .ttc, .font.json, or .fnt)"
            ),
            entity_id,
            Some(json_path.to_string()),
        );
    }
}

fn validate_font_ref(
    findings: &mut Vec<Finding>,
    doc: &SceneDocument,
    project_root: Option<&Path>,
    font_ref: &str,
    entity_id: Option<&str>,
    field_path: &str,
) {
    let trimmed = font_ref.trim();
    if trimmed.is_empty() {
        push_finding(
            findings,
            "font-invalid",
            "font reference must not be empty",
            entity_id,
            Some(field_path.to_string()),
        );
        return;
    }
    if let Some(decl) = doc.assets.get(trimmed) {
        if decl.kind != AssetKind::Font {
            push_finding(
                findings,
                "font-invalid",
                format!(
                    "font reference '{trimmed}' resolves to asset with kind '{:?}', expected 'Font'",
                    decl.kind
                ),
                entity_id,
                Some(field_path.to_string()),
            );
        }
        return;
    }
    if !is_safe_relative_path(trimmed) || !has_supported_font_extension(trimmed) {
        push_finding(
            findings,
            "font-invalid",
            format!(
                "font reference '{trimmed}' is neither a declared 'font' asset key nor a safe relative .ttf/.otf/.font.json/.fnt path"
            ),
            entity_id,
            Some(field_path.to_string()),
        );
        return;
    }
    if let Some(root) = project_root {
        let full = root.join(trimmed);
        if !full.is_file() {
            push_finding(
                findings,
                "font-invalid",
                format!("font file '{trimmed}' not found in project"),
                entity_id,
                Some(field_path.to_string()),
            );
        } else {
            validate_font_file_on_disk(findings, doc, root, &full, trimmed, entity_id, field_path);
        }
    }
}

fn check_ui_font_refs(
    findings: &mut Vec<Finding>,
    doc: &SceneDocument,
    node: &zulvox_contract::UiNode,
    project_root: Option<&Path>,
) {
    if let Some(ref font_ref) = node.style.font_asset {
        validate_font_ref(
            findings,
            doc,
            project_root,
            font_ref,
            Some(&node.id),
            &format!("/ui/{}/style/fontAsset", node.id),
        );
    }
    for child in &node.children {
        check_ui_font_refs(findings, doc, child, project_root);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_shader_raw_path_emits_hint_and_standard_profile_warns_hd_blocks() {
        let raw_scene = r#"{
            "schemaVersion": 1,
            "meta": {
                "name": "T",
                "space": "3d",
                "environment": {
                    "ocean": { "enabled": true }
                }
            },
            "assets": {},
            "entities": [
                {
                    "id": "e1",
                    "name": "E1",
                    "components": {
                        "mesh": {
                            "asset": "builtin:box",
                            "shader": "shaders/water.wgsl"
                        }
                    }
                }
            ]
        }"#;
        let doc = zulvox_contract::parse_scene_json(raw_scene).unwrap();
        let manifest: ProjectManifest = serde_json::from_str(
            r#"{
                "schemaVersion": 1,
                "engineVersion": "2.0.0",
                "name": "T",
                "kind": "3d",
                "startupScene": "scenes/main.scene.json",
                "render": { "profile": "standard" }
            }"#,
        )
        .unwrap();
        let report = validate_scene(&doc, None, Some(&manifest));
        let shader_finding = report
            .findings
            .iter()
            .find(|f| f.code == "dangling-asset" && f.message.contains("shaders/water.wgsl"))
            .expect("expected dangling-asset finding for mesh.shader");
        assert!(
            shader_finding.message.contains("scene.assets"),
            "missing hint in: {}",
            shader_finding.message
        );
        let profile_warn = report
            .findings
            .iter()
            .find(|f| f.code == "hd-render-config-invalid" && f.severity == RuleSeverity::Warning)
            .expect("expected standard-profile HD warning");
        assert!(
            profile_warn.message.contains("ocean"),
            "expected ocean in warning: {}",
            profile_warn.message
        );
    }

    #[test]
    fn g5_terrain_invalid_catches_non_y_rotation_negative_scale_and_shear() {
        assert_eq!(zulvox_contract::all_rules().len(), 108);

        let valid_y_rot = r#"{
            "schemaVersion": 1,
            "meta": { "name": "T", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "t_ok",
                    "name": "Terrain",
                    "transform": {
                        "position": [5.0, 1.0, -3.0],
                        "rotation": [0.0, 0.70710677, 0.0, 0.70710677],
                        "scale": [2.0, 1.5, 2.0]
                    },
                    "components": {
                        "terrain": { "width": 8, "depth": 8, "size": [10.0, 10.0] }
                    }
                }
            ]
        }"#;
        let doc_ok = zulvox_contract::parse_scene_json(valid_y_rot).unwrap();
        let rep_ok = validate_scene(&doc_ok, None, None);
        assert!(
            !rep_ok.findings.iter().any(|f| f.code == "terrain-invalid"),
            "valid Y-rotated terrain should not trigger terrain-invalid: {:?}",
            rep_ok.findings
        );

        let bad_rot_and_scale = r#"{
            "schemaVersion": 1,
            "meta": { "name": "T", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "t_tilt",
                    "name": "TiltedTerrain",
                    "transform": {
                        "position": [0.0, 0.0, 0.0],
                        "rotation": [0.05, 0.0, 0.0, 0.9987492],
                        "scale": [1.0, -1.0, 1.0]
                    },
                    "components": {
                        "terrain": { "width": 8, "depth": 8, "size": [10.0, 10.0] }
                    }
                }
            ]
        }"#;
        let doc_bad = zulvox_contract::parse_scene_json(bad_rot_and_scale).unwrap();
        let rep_bad = validate_scene(&doc_bad, None, None);
        let invalid_count = rep_bad
            .findings
            .iter()
            .filter(|f| f.code == "terrain-invalid")
            .count();
        assert!(
            invalid_count >= 2,
            "expected terrain-invalid for both non-Y rotation and negative scale, got: {:?}",
            rep_bad.findings
        );

        let sheared_parent = r#"{
            "schemaVersion": 1,
            "meta": { "name": "T", "space": "3d" },
            "assets": {},
            "entities": [
                {
                    "id": "parent_non_uniform",
                    "name": "Parent",
                    "transform": {
                        "position": [0.0, 0.0, 0.0],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                        "scale": [2.0, 1.0, 1.0]
                    },
                    "components": {}
                },
                {
                    "id": "t_child",
                    "name": "ChildTerrain",
                    "parent": "parent_non_uniform",
                    "transform": {
                        "position": [0.0, 0.0, 0.0],
                        "rotation": [0.0, 0.38268343, 0.0, 0.9238795],
                        "scale": [1.0, 1.0, 1.0]
                    },
                    "components": {
                        "terrain": { "width": 8, "depth": 8, "size": [10.0, 10.0] }
                    }
                }
            ]
        }"#;
        let doc_shear = zulvox_contract::parse_scene_json(sheared_parent).unwrap();
        let rep_shear = validate_scene(&doc_shear, None, None);
        assert!(
            rep_shear
                .findings
                .iter()
                .any(|f| f.code == "terrain-invalid" && f.message.contains("sheared")),
            "expected terrain-invalid for sheared parent+child hierarchy, got: {:?}",
            rep_shear.findings
        );
    }
}
