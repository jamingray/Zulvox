//! Per-target capability manifests and preflight feature-compatibility diagnostics (`X2`).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ExportProfile, ExportTarget, resolve_player_binary};

/// Diagnostic emitted during per-target capability inspection (`X2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct CapabilityDiagnostic {
    pub code: String,
    pub severity: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
}

/// Canonical `capability-manifest.json` emitted per export target (`X2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct TargetCapabilityManifest {
    pub schema_version: u32,
    pub target: ExportTarget,
    pub qualification_status: String,
    pub scaffold_only: bool,
    pub render_backends: Vec<String>,
    pub physics_tier: String,
    pub rollback_compatible_with: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollback_diagnostic: Option<String>,
    pub script_runtime: String,
    pub script_features: Vec<String>,
    pub unsupported_features: Vec<String>,
    pub input_devices: Vec<String>,
    pub audio_backend: String,
    #[serde(default)]
    pub diagnostics: Vec<CapabilityDiagnostic>,
}

fn target_is_scaffold(target: ExportTarget, native_binary_embedded: Option<bool>) -> bool {
    if let Some(embedded) = native_binary_embedded {
        return match target {
            ExportTarget::Web => false,
            ExportTarget::Android | ExportTarget::Ios => true,
            ExportTarget::Windows | ExportTarget::Linux | ExportTarget::Macos => !embedded,
        };
    }
    match target {
        ExportTarget::Windows => {
            !cfg!(windows)
                && resolve_player_binary(ExportTarget::Windows, ExportProfile::Release, None)
                    .is_none()
        }
        ExportTarget::Linux => {
            !cfg!(target_os = "linux")
                && resolve_player_binary(ExportTarget::Linux, ExportProfile::Release, None)
                    .is_none()
        }
        ExportTarget::Macos => {
            !cfg!(target_os = "macos")
                && resolve_player_binary(ExportTarget::Macos, ExportProfile::Release, None)
                    .is_none()
        }
        ExportTarget::Android | ExportTarget::Ios => true,
        ExportTarget::Web => false,
    }
}

fn collect_scene_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_scene_files(&p, out);
        } else if p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".scene.json"))
        {
            out.push(p);
        }
    }
}

/// Builds a [`TargetCapabilityManifest`] for `target`, optionally inspecting `project_root`
/// for unsupported features and emitting capability diagnostics.
pub fn build_capability_manifest(
    target: ExportTarget,
    project_root: Option<&Path>,
    native_binary_embedded: Option<bool>,
) -> TargetCapabilityManifest {
    let scaffold_only = target_is_scaffold(target, native_binary_embedded);
    let qualification_status = match target {
        ExportTarget::Windows if cfg!(windows) && !scaffold_only => "qualified".to_string(),
        ExportTarget::Web => "browser-verifiable".to_string(),
        _ if !scaffold_only => "host-buildable".to_string(),
        _ => "scaffold-only".to_string(),
    };

    let (
        render_backends,
        physics_tier,
        rollback_compatible_with,
        rollback_diagnostic,
        script_runtime,
        script_features,
        unsupported_features,
        input_devices,
        audio_backend,
    ) = match target {
        ExportTarget::Windows => (
            vec!["dx12".to_string(), "vulkan".to_string()],
            "native-rapier".to_string(),
            vec!["native-rapier".to_string()],
            None,
            "quickjs-es2020".to_string(),
            vec![
                "world".to_string(),
                "input".to_string(),
                "events".to_string(),
                "audio".to_string(),
                "anim".to_string(),
                "ai".to_string(),
                "combat".to_string(),
                "inventory".to_string(),
                "dialogue".to_string(),
                "camera".to_string(),
                "sequence".to_string(),
                "save".to_string(),
                "graphics".to_string(),
                "ui".to_string(),
            ],
            vec![],
            vec![
                "keyboard".to_string(),
                "mouse".to_string(),
                "xinput-gamepad".to_string(),
                "xinput-rumble".to_string(),
            ],
            "cpal-symphonia-spsc".to_string(),
        ),
        ExportTarget::Linux => (
            vec!["vulkan".to_string()],
            "native-rapier".to_string(),
            vec!["native-rapier".to_string()],
            None,
            "quickjs-es2020".to_string(),
            vec![
                "world".to_string(),
                "input".to_string(),
                "events".to_string(),
                "audio".to_string(),
                "anim".to_string(),
                "ai".to_string(),
                "combat".to_string(),
                "inventory".to_string(),
                "dialogue".to_string(),
                "camera".to_string(),
                "sequence".to_string(),
                "save".to_string(),
                "graphics".to_string(),
                "ui".to_string(),
            ],
            vec![
                "dx12-inline-raytracing".to_string(),
                "nvidia-streamline".to_string(),
            ],
            vec![
                "keyboard".to_string(),
                "mouse".to_string(),
                "gamepad".to_string(),
            ],
            "cpal-symphonia-spsc".to_string(),
        ),
        ExportTarget::Macos => (
            vec!["metal".to_string()],
            "native-rapier".to_string(),
            vec!["native-rapier".to_string()],
            None,
            "quickjs-es2020".to_string(),
            vec![
                "world".to_string(),
                "input".to_string(),
                "events".to_string(),
                "audio".to_string(),
                "anim".to_string(),
                "ai".to_string(),
                "combat".to_string(),
                "inventory".to_string(),
                "dialogue".to_string(),
                "camera".to_string(),
                "sequence".to_string(),
                "save".to_string(),
                "graphics".to_string(),
                "ui".to_string(),
            ],
            vec![
                "dx12-inline-raytracing".to_string(),
                "nvidia-streamline".to_string(),
            ],
            vec![
                "keyboard".to_string(),
                "mouse".to_string(),
                "gamepad".to_string(),
            ],
            "cpal-symphonia-spsc".to_string(),
        ),
        ExportTarget::Android => (
            vec!["vulkan".to_string(), "gles3".to_string()],
            "native-rapier".to_string(),
            vec!["native-rapier".to_string()],
            None,
            "quickjs-es2020".to_string(),
            vec![
                "world".to_string(),
                "input".to_string(),
                "events".to_string(),
                "audio".to_string(),
                "save".to_string(),
                "ui".to_string(),
            ],
            vec![
                "dx12-inline-raytracing".to_string(),
                "nvidia-streamline".to_string(),
                "desktop-window-modes".to_string(),
            ],
            vec!["touch".to_string(), "gamepad".to_string()],
            "cpal-symphonia-spsc".to_string(),
        ),
        ExportTarget::Ios => (
            vec!["metal".to_string()],
            "native-rapier".to_string(),
            vec!["native-rapier".to_string()],
            None,
            "quickjs-es2020".to_string(),
            vec![
                "world".to_string(),
                "input".to_string(),
                "events".to_string(),
                "audio".to_string(),
                "save".to_string(),
                "ui".to_string(),
            ],
            vec![
                "dx12-inline-raytracing".to_string(),
                "nvidia-streamline".to_string(),
                "desktop-window-modes".to_string(),
            ],
            vec!["touch".to_string(), "gamecontroller".to_string()],
            "cpal-symphonia-spsc".to_string(),
        ),
        ExportTarget::Web => (
            vec![
                "webgpu".to_string(),
                "webgl2".to_string(),
                "canvas2d".to_string(),
            ],
            "web-js-approx".to_string(),
            Vec::new(),
            Some(
                "IncompatibleRuntimeTier: web-js cannot join native Rapier rollback; WebSocket relay/spectator mode only"
                    .to_string(),
            ),
            "transpiled-js-es2020".to_string(),
            vec![
                "world".to_string(),
                "input".to_string(),
                "events".to_string(),
                "audio".to_string(),
                "anim".to_string(),
                "ai".to_string(),
                "combat".to_string(),
                "inventory".to_string(),
                "dialogue".to_string(),
                "camera".to_string(),
                "sequence".to_string(),
                "save".to_string(),
                "graphics".to_string(),
                "spriteAnim".to_string(),
                "vehicle".to_string(),
            ],
            vec![
                "rapier-physics-joints".to_string(),
                "rapier-capsule-sweep".to_string(),
                "native-deterministic-rollback".to_string(),
                "navmesh-astar".to_string(),
                "heightfield-terrain".to_string(),
                "gpu-compute-particles".to_string(),
                "decal-projection".to_string(),
                "reflection-probes".to_string(),
                "fog-volumes".to_string(),
                "postfx-volumes".to_string(),
                "dx12-inline-raytracing".to_string(),
                "nvidia-streamline".to_string(),
            ],
            vec![
                "keyboard".to_string(),
                "mouse".to_string(),
                "gamepad-web".to_string(),
                "touch".to_string(),
            ],
            "webaudio-biquad".to_string(),
        ),
    };

    let mut diagnostics = Vec::new();
    if scaffold_only {
        diagnostics.push(CapabilityDiagnostic {
            code: "target-scaffold-only".to_string(),
            severity: "warning".to_string(),
            message: format!(
                "Target '{}' is '{}' on this host; packaging validates archive structure only and cannot certify native runtime execution.",
                target.as_str(),
                qualification_status
            ),
            scene: None,
            entity_id: None,
        });
    }

    if let Some(root) = project_root {
        let mut scene_paths = Vec::new();
        collect_scene_files(&root.join("scenes"), &mut scene_paths);
        let mut emitted = BTreeSet::new();

        for sp in scene_paths {
            let rel = sp
                .strip_prefix(root)
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| sp.to_string_lossy().into_owned());
            let Ok(raw) = fs::read_to_string(&sp) else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<Value>(&raw) else {
                continue;
            };

            if target == ExportTarget::Web {
                if let Some(mp) = val.get("meta").and_then(|m| m.get("multiplayer"))
                    && !mp.is_null()
                    && emitted.insert(("web-rollback-incompatible-tier", rel.clone()))
                {
                    diagnostics.push(CapabilityDiagnostic {
                        code: "web-rollback-incompatible-tier".to_string(),
                        severity: "warning".to_string(),
                        message: "IncompatibleRuntimeTier: web-js-approx cannot join native-rapier rollback; browser clients support WebSocket relay/spectator mode only.".to_string(),
                        scene: Some(rel.clone()),
                        entity_id: None,
                    });
                }
                let dxr_obj = val.get("meta").and_then(|m| {
                    m.get("environment")
                        .and_then(|e| e.get("dxr"))
                        .or_else(|| m.get("dxr"))
                });
                if let Some(dxr) = dxr_obj {
                    let enabled = dxr.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                    let mode = dxr.get("mode").and_then(Value::as_str).unwrap_or("off");
                    if (enabled || mode != "off")
                        && emitted.insert(("web-unsupported-dxr", rel.clone()))
                    {
                        diagnostics.push(CapabilityDiagnostic {
                            code: "web-unsupported-dxr".to_string(),
                            severity: "warning".to_string(),
                            message: format!(
                                "Scene uses DXR mode '{mode}', which is unsupported on Web (falls back to WebGPU/WebGL2 raster)."
                            ),
                            scene: Some(rel.clone()),
                            entity_id: None,
                        });
                    }
                }
                if let Some(entities) = val.get("entities").and_then(|e| e.as_array()) {
                    for ent in entities {
                        let eid = ent.get("id").and_then(|v| v.as_str()).map(str::to_string);
                        let Some(comps) = ent.get("components").and_then(|c| c.as_object()) else {
                            continue;
                        };
                        let checks = [
                            (
                                "joint",
                                "web-unsupported-joint",
                                "Web target uses WebJsApprox AABB physics; Rapier joint constraints are not simulated in browser.",
                            ),
                            (
                                "navAgent",
                                "web-unsupported-nav",
                                "Web target does not run native layered-grid A* navigation.",
                            ),
                            (
                                "navObstacle",
                                "web-unsupported-nav",
                                "Web target does not run native navgrid obstacle carving.",
                            ),
                            (
                                "navLink",
                                "web-unsupported-nav",
                                "Web target does not run native off-mesh nav links.",
                            ),
                            (
                                "gpuParticles",
                                "web-unsupported-gpu-particles",
                                "Web target does not execute native compute-shader GPU particles.",
                            ),
                            (
                                "terrain",
                                "web-unsupported-terrain",
                                "Web target does not evaluate native heightfield terrain physics.",
                            ),
                            (
                                "decal",
                                "web-reduced-render-fx",
                                "Web target omits native deferred decals.",
                            ),
                            (
                                "reflectionProbe",
                                "web-reduced-render-fx",
                                "Web target omits localized reflection probes.",
                            ),
                            (
                                "fogVolume",
                                "web-reduced-render-fx",
                                "Web target omits localized fog volumes.",
                            ),
                            (
                                "postFxVolume",
                                "web-reduced-render-fx",
                                "Web target omits localized post-FX volumes.",
                            ),
                        ];
                        for (comp_key, code, msg) in checks {
                            if comps.contains_key(comp_key) && emitted.insert((code, rel.clone())) {
                                diagnostics.push(CapabilityDiagnostic {
                                    code: code.to_string(),
                                    severity: "warning".to_string(),
                                    message: msg.to_string(),
                                    scene: Some(rel.clone()),
                                    entity_id: eid.clone(),
                                });
                            }
                        }
                    }
                }
            } else if !matches!(target, ExportTarget::Windows)
                && let Some(dxr) = val.get("meta").and_then(|m| {
                    m.get("environment")
                        .and_then(|e| e.get("dxr"))
                        .or_else(|| m.get("dxr"))
                })
                && (dxr.get("enabled").and_then(Value::as_bool).unwrap_or(false)
                    || dxr
                        .get("mode")
                        .and_then(Value::as_str)
                        .is_some_and(|m| m != "off"))
                && emitted.insert(("target-unsupported-dxr", rel.clone()))
            {
                let mode = dxr.get("mode").and_then(Value::as_str).unwrap_or("enabled");
                diagnostics.push(CapabilityDiagnostic {
                    code: "target-unsupported-dxr".to_string(),
                    severity: "warning".to_string(),
                    message: format!(
                        "Target '{}' does not support Windows DXR mode '{mode}'; runtime falls back to raster/software.",
                        target.as_str()
                    ),
                    scene: Some(rel.clone()),
                    entity_id: None,
                });
            }
        }
    }

    TargetCapabilityManifest {
        schema_version: 1,
        target,
        qualification_status,
        scaffold_only,
        render_backends,
        physics_tier,
        rollback_compatible_with,
        rollback_diagnostic,
        script_runtime,
        script_features,
        unsupported_features,
        input_devices,
        audio_backend,
        diagnostics,
    }
}
