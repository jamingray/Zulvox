use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use zulvox_contract::{
    Component, MAX_TICK_RATE, MIN_TICK_RATE, ProjectManifest, RigidBodyKind, RuleSeverity,
    SceneDocument, SceneSpace, find_rule, is_builtin_asset,
};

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
    entity_id: &str,
    field_path: &str,
) {
    if key.starts_with("builtin:") {
        if !is_builtin_asset(key) {
            push_finding(
                out,
                "asset-builtin-unknown",
                format!("unknown built-in asset '{key}'"),
                Some(entity_id),
                Some(field_path.to_string()),
            );
        }
    } else if !doc.assets.contains_key(key) {
        push_finding(
            out,
            "dangling-asset",
            format!("asset key '{key}' is not declared in scene.assets"),
            Some(entity_id),
            Some(field_path.to_string()),
        );
    }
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
    }

    // 4. Asset declaration checks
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

    for (idx, ent) in doc.entities.iter().enumerate() {
        let eid = ent.id.as_str();
        let t = &ent.transform;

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
                }
                Component::Mesh(mesh) => {
                    mesh_count += 1;
                    check_asset_ref(
                        &mut findings,
                        doc,
                        &mesh.asset,
                        eid,
                        &format!("/entities/{idx}/components/mesh/asset"),
                    );
                    if let Some(ref mat) = mesh.material {
                        check_asset_ref(
                            &mut findings,
                            doc,
                            mat,
                            eid,
                            &format!("/entities/{idx}/components/mesh/material"),
                        );
                    }
                }
                Component::Sprite(sprite) => {
                    if let Some(ref asset) = sprite.asset {
                        check_asset_ref(
                            &mut findings,
                            doc,
                            asset,
                            eid,
                            &format!("/entities/{idx}/components/sprite/asset"),
                        );
                    }
                }
                Component::Tilemap(tm) => {
                    check_asset_ref(
                        &mut findings,
                        doc,
                        &tm.tileset,
                        eid,
                        &format!("/entities/{idx}/components/tilemap/tileset"),
                    );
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
                }
                Component::Light(_) => {
                    light_count += 1;
                }
                Component::Spawn(sp) => {
                    if sp.for_kind == "player" {
                        player_spawns += 1;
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
                        eid,
                        &format!("/entities/{idx}/components/audio/asset"),
                    );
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
                // M5 validation rules land in Phase B.
                Component::Animator(_)
                | Component::NavAgent(_)
                | Component::Terrain(_)
                | Component::Vfx(_) => {}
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

    if player_spawns == 0 {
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

    ValidationReport::from_findings(findings)
}
