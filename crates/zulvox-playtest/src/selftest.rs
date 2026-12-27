use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use zulvox_contract::UiNodeKind;
use zulvox_sim::{InputCommand, StateDigest, World};
use zulvox_ui::{UiLayoutOptions, layout_ui_with_options};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SelfTestScenario {
    pub self_test: u32,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub scene: Option<String>,
    #[serde(default)]
    pub seed_state: Option<BTreeMap<String, BTreeMap<String, serde_json::Value>>>,
    #[serde(default)]
    pub save_data: Option<BTreeMap<String, BTreeMap<String, serde_json::Value>>>,

    #[serde(default = "default_max_frames")]
    pub max_frames: u64,
    #[serde(default)]
    pub steps: Vec<SelfTestStep>,
    #[serde(default)]
    pub expect: SelfTestExpect,
}

fn default_max_frames() -> u64 {
    3600
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AxisStep {
    pub axis: String,
    pub value: [f32; 2],
    #[serde(default = "default_action_frames")]
    pub frames: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ActionStep {
    pub action: String,
    #[serde(default = "default_action_frames")]
    pub frames: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct WaitEventStep {
    pub wait: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default = "default_wait_frames")]
    pub timeout_frames: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TeleportStep {
    pub teleport: String,
    pub position: [f32; 3],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UiClickStep {
    pub ui_click: String,
    #[serde(default)]
    pub width: Option<f32>,
    #[serde(default)]
    pub height: Option<f32>,
    #[serde(default = "default_ui_click_frames")]
    pub frames: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResetStep {
    pub reset: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FramesStep {
    pub frames: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum SelfTestStep {
    Axis(AxisStep),
    Action(ActionStep),
    WaitEvent(WaitEventStep),
    Teleport(TeleportStep),
    UiClick(UiClickStep),
    Reset(ResetStep),
    Frames(FramesStep),
}

fn default_action_frames() -> u64 {
    6
}

fn default_ui_click_frames() -> u64 {
    1
}

fn default_wait_frames() -> u64 {
    600
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SelfTestExpect {
    #[serde(default)]
    pub goals: Option<usize>,
    #[serde(default)]
    pub max_goals: Option<usize>,
    #[serde(default)]
    pub events: Option<Vec<String>>,
    #[serde(default)]
    pub max_nonfinite: Option<u64>,
    #[serde(default)]
    pub max_script_errors: Option<usize>,
    #[serde(default)]
    pub entity_moved: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    pub script_state: Option<BTreeMap<String, BTreeMap<String, serde_json::Value>>>,
    #[serde(default)]
    pub overlay_open: Option<bool>,
    #[serde(default)]
    pub paused: Option<bool>,
    #[serde(default)]
    pub ui_text_contains: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub sprite_anim_clip: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub entity_visible: Option<BTreeMap<String, bool>>,
    #[serde(default)]
    pub ui_visible: Option<BTreeMap<String, bool>>,
    #[serde(default)]
    pub ui_image_asset: Option<BTreeMap<String, Option<String>>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SelfTestReport {
    pub ok: bool,
    pub scenario: String,
    pub frames: u64,
    pub tick_rate: u32,
    pub goals_reached: Vec<String>,
    pub nonfinite_scrubbed: u64,
    pub script_errors: usize,
    pub overlay_open: bool,
    pub paused: bool,
    #[serde(default)]
    pub unexecuted_steps: usize,
    #[serde(default)]
    pub executed_ticks: u64,
    #[serde(default)]
    pub assertions_checked: usize,
    #[serde(default)]
    pub assertions_passed: usize,
    pub digest: StateDigest,
    pub failures: Vec<String>,
}

pub fn load_scenario(
    scenario_arg: &str,
    project_root: Option<&Path>,
) -> Result<(String, SelfTestScenario), String> {
    let direct = PathBuf::from(scenario_arg);
    let resolved = if direct.is_file() {
        Some(direct)
    } else if let Some(root) = project_root {
        let rel = root.join(scenario_arg);
        if rel.is_file() {
            Some(rel)
        } else if !scenario_arg.ends_with(".json")
            && root.join(format!("{scenario_arg}.json")).is_file()
        {
            Some(root.join(format!("{scenario_arg}.json")))
        } else {
            let name = scenario_arg.trim_end_matches(".json");
            let p = root.join("selftest").join(format!("{name}.json"));
            if p.is_file() { Some(p) } else { None }
        }
    } else {
        None
    };

    let Some(resolved) = resolved else {
        if scenario_arg == "smoke" {
            return Ok((
                "smoke".to_string(),
                SelfTestScenario {
                    self_test: 1,
                    description:
                        "Built-in smoke scenario: 180 fixed ticks, zero non-finite scrubs."
                            .to_string(),
                    scene: None,
                    seed_state: None,
                    save_data: None,
                    max_frames: 600,
                    steps: vec![SelfTestStep::Frames(FramesStep { frames: 180 })],
                    expect: SelfTestExpect {
                        goals: None,
                        max_goals: None,
                        events: None,
                        max_nonfinite: Some(0),
                        max_script_errors: Some(0),
                        entity_moved: None,
                        script_state: None,
                        overlay_open: None,
                        paused: None,
                        ui_text_contains: None,
                        sprite_anim_clip: None,
                        entity_visible: None,
                        ui_visible: None,
                        ui_image_asset: None,
                    },
                },
            ));
        }
        return Err(format!("scenario '{scenario_arg}' not found"));
    };

    let raw = fs::read_to_string(&resolved)
        .map_err(|e| format!("failed to read scenario {}: {e}", resolved.display()))?;
    let scenario: SelfTestScenario = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid scenario {}: {e}", resolved.display()))?;
    if scenario.self_test != 1 {
        return Err(format!(
            "unsupported selfTest version {} (expected 1)",
            scenario.self_test
        ));
    }
    Ok((scenario_arg.to_string(), scenario))
}

/// Seeds `scenario.save_data` and `scenario.seed_state` into `world`.
///
/// Call this BEFORE `attach_script_engine` and `capture_initial_snapshot` so both
/// `init(ctx)` and initial reset snapshots observe the seeded state.
pub fn seed_world_from_scenario(
    world: &mut World,
    scenario: &SelfTestScenario,
) -> Result<(), String> {
    if let Some(ref save_data) = scenario.save_data {
        for (slot, data) in save_data {
            world.save_write(slot, data.clone())?;
        }
    }
    if let Some(ref seed_state) = scenario.seed_state {
        for (eid, fields) in seed_state {
            let Some(ent) = world.entities.get_mut(eid) else {
                return Err(format!(
                    "selfTest seedState references unknown entity '{eid}'"
                ));
            };
            for (k, v) in fields {
                ent.script_state.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(())
}

fn layout_world_ui(
    world: &World,
    doc: &zulvox_contract::UiDocument,
    width: f32,
    height: f32,
) -> Result<zulvox_ui::UiLayoutResult, String> {
    let eff_doc = world.apply_ui_overrides(doc);
    let bindings = world.ui_bindings();
    let opts = UiLayoutOptions {
        default_font_asset: world.ui_config.default_font_asset.as_deref(),
        font_metrics: None,
    };
    layout_ui_with_options(
        &eff_doc,
        width,
        height,
        &world.scene.meta.strings,
        &bindings,
        &opts,
    )
    .map_err(|e| e.to_string())
}

pub fn execute_self_test(
    world: &mut World,
    scenario_name: String,
    scenario: &SelfTestScenario,
) -> SelfTestReport {
    if !world.has_initial_snapshot() {
        let _ = world.capture_initial_snapshot();
    }
    let start_positions: BTreeMap<String, [f32; 3]> = world
        .entities
        .iter()
        .map(|(id, e)| (id.clone(), e.transform.position))
        .collect();
    let mut failures = Vec::new();
    let start_tick = world.clock.tick;
    let mut executed_ticks: u64 = 0;
    let total_steps = scenario.steps.len();
    let mut completed_steps = 0usize;

    if scenario.max_frames == 0 {
        failures.push("invalid maxFrames: must be >= 1".to_string());
    }

    for step in &scenario.steps {
        if scenario.max_frames == 0 {
            break;
        }
        if executed_ticks >= scenario.max_frames {
            failures.push(format!("exceeded maxFrames ({})", scenario.max_frames));
            break;
        }
        let mut step_aborted = false;
        match step {
            SelfTestStep::Frames(s) => {
                if s.frames == 0 {
                    failures.push("invalid frames step: frames must be >= 1".to_string());
                    step_aborted = true;
                } else {
                    for _ in 0..s.frames {
                        if executed_ticks >= scenario.max_frames {
                            failures.push(format!(
                                "exceeded maxFrames ({}) during frames step",
                                scenario.max_frames
                            ));
                            step_aborted = true;
                            break;
                        }
                        world.step_tick();
                        executed_ticks += 1;
                    }
                }
            }
            SelfTestStep::Action(s) => {
                world.apply_input(InputCommand {
                    action: s.action.clone(),
                    pressed: Some(true),
                    axis: None,
                    frames: Some(s.frames),
                });
                for _ in 0..s.frames {
                    if executed_ticks >= scenario.max_frames {
                        failures.push(format!(
                            "exceeded maxFrames ({}) during action step '{}'",
                            scenario.max_frames, s.action
                        ));
                        step_aborted = true;
                        break;
                    }
                    world.step_tick();
                    executed_ticks += 1;
                }
            }
            SelfTestStep::Axis(s) => {
                world.apply_input(InputCommand {
                    action: s.axis.clone(),
                    pressed: None,
                    axis: Some(s.value),
                    frames: Some(s.frames),
                });
                for _ in 0..s.frames {
                    if executed_ticks >= scenario.max_frames {
                        failures.push(format!(
                            "exceeded maxFrames ({}) during axis step '{}'",
                            scenario.max_frames, s.axis
                        ));
                        step_aborted = true;
                        break;
                    }
                    world.step_tick();
                    executed_ticks += 1;
                }
            }
            SelfTestStep::WaitEvent(s) => {
                if s.timeout_frames == 0 {
                    failures.push(format!(
                        "invalid wait step '{}': timeoutFrames must be >= 1",
                        s.wait
                    ));
                    step_aborted = true;
                } else {
                    let target_name = s.name.as_deref().unwrap_or(s.wait.as_str());
                    let mut found = false;
                    for _ in 0..s.timeout_frames {
                        if executed_ticks >= scenario.max_frames {
                            failures.push(format!(
                                "exceeded maxFrames ({}) while waiting for '{}' ({target_name})",
                                scenario.max_frames, s.wait
                            ));
                            step_aborted = true;
                            break;
                        }
                        world.step_tick();
                        executed_ticks += 1;
                        if s.wait == "goal" && !world.goals_reached.is_empty() {
                            found = true;
                            break;
                        }
                        if !world.events_since(0, Some(target_name), 1).is_empty() {
                            found = true;
                            break;
                        }
                    }
                    if !found && !step_aborted {
                        failures.push(format!(
                            "timed out waiting for '{}' ({target_name}) after {} frames",
                            s.wait, s.timeout_frames
                        ));
                        step_aborted = true;
                    }
                }
            }
            SelfTestStep::Teleport(s) => {
                if let Err(e) = world.teleport(&s.teleport, s.position, None) {
                    failures.push(format!("teleport failed: {e}"));
                    step_aborted = true;
                }
            }
            SelfTestStep::UiClick(s) => {
                let Some(doc) = world.scene.ui.as_ref() else {
                    failures.push(format!(
                        "uiClick '{}' failed: scene has no ui document",
                        s.ui_click
                    ));
                    break;
                };
                let w = s.width.unwrap_or(1280.0);
                let h = s.height.unwrap_or(720.0);
                let layout = match layout_world_ui(world, doc, w, h) {
                    Ok(l) => l,
                    Err(e) => {
                        failures.push(format!("uiClick '{}' layout failed: {e}", s.ui_click));
                        break;
                    }
                };
                let hit = layout.nodes.iter().find(|n| {
                    n.id == s.ui_click
                        && n.visible
                        && (n.kind == UiNodeKind::Button || n.action.is_some())
                });
                let Some((node_id, action)) = hit.map(|n| (n.id.clone(), n.action.clone())) else {
                    failures.push(format!(
                        "uiClick '{}' failed: interactive visible node not found",
                        s.ui_click
                    ));
                    break;
                };
                let _ = world.dispatch_ui_click(&node_id, action.as_deref());
                if s.frames > 0 && !world.clock.paused {
                    for _ in 0..s.frames {
                        if executed_ticks >= scenario.max_frames {
                            failures.push(format!(
                                "exceeded maxFrames ({}) during uiClick '{}' step",
                                scenario.max_frames, s.ui_click
                            ));
                            step_aborted = true;
                            break;
                        }
                        world.step_tick();
                        executed_ticks += 1;
                    }
                }
            }
            SelfTestStep::Reset(s) => {
                if s.reset
                    && let Err(e) = world.reset_to_initial()
                {
                    failures.push(format!("reset failed: {e}"));
                    step_aborted = true;
                }
            }
        }
        if step_aborted {
            break;
        }
        completed_steps += 1;
    }

    let unexecuted_steps = total_steps.saturating_sub(completed_steps);
    if unexecuted_steps > 0 {
        failures.push(format!(
            "aborted with {unexecuted_steps} unexecutedSteps remaining (completed {completed_steps}/{total_steps})"
        ));
    }

    let mut assertions_checked: usize = 0;
    let mut assertions_passed: usize = 0;

    if let Some(min_goals) = scenario.expect.goals {
        assertions_checked += 1;
        if world.goals_reached.len() < min_goals {
            failures.push(format!(
                "expected at least {min_goals} goal(s) reached, got {} ({:?})",
                world.goals_reached.len(),
                world.goals_reached
            ));
        } else {
            assertions_passed += 1;
        }
    }

    if let Some(max_goals) = scenario.expect.max_goals {
        assertions_checked += 1;
        if world.goals_reached.len() > max_goals {
            failures.push(format!(
                "expected at most {max_goals} goal(s) reached, got {} ({:?})",
                world.goals_reached.len(),
                world.goals_reached
            ));
        } else {
            assertions_passed += 1;
        }
    }

    if let Some(ref req_events) = scenario.expect.events {
        for ev_name in req_events {
            assertions_checked += 1;
            if world.events_since(0, Some(ev_name), 1).is_empty() {
                failures.push(format!("expected event '{ev_name}' was not emitted"));
            } else {
                assertions_passed += 1;
            }
        }
    }

    if let Some(max_nf) = scenario.expect.max_nonfinite {
        assertions_checked += 1;
        if world.nonfinite_scrubbed > max_nf {
            failures.push(format!(
                "nonfinite_scrubbed={} exceeded max_nonfinite={max_nf}",
                world.nonfinite_scrubbed
            ));
        } else {
            assertions_passed += 1;
        }
    } else if world.nonfinite_scrubbed > 0 {
        failures.push(format!(
            "nonfinite_scrubbed={} exceeded max_nonfinite=0",
            world.nonfinite_scrubbed
        ));
    }

    if let Some(max_se) = scenario.expect.max_script_errors {
        assertions_checked += 1;
        if world.script_errors.len() > max_se {
            let msgs: Vec<String> = world
                .script_errors
                .iter()
                .map(|e| format!("{}:{}: {}", e.module, e.hook, e.message))
                .collect();
            failures.push(format!(
                "script_errors={} exceeded max_script_errors={max_se}: {}",
                world.script_errors.len(),
                msgs.join("; ")
            ));
        } else {
            assertions_passed += 1;
        }
    } else if !world.script_errors.is_empty() {
        let msgs: Vec<String> = world
            .script_errors
            .iter()
            .map(|e| format!("{}:{}: {}", e.module, e.hook, e.message))
            .collect();
        failures.push(format!(
            "script_errors={} exceeded max_script_errors=0: {}",
            world.script_errors.len(),
            msgs.join("; ")
        ));
    }

    if let Some(ref expect_states) = scenario.expect.script_state {
        for (eid, fields) in expect_states {
            let Some(ent) = world.entities.get(eid) else {
                assertions_checked += fields.len().max(1);
                failures.push(format!("script_state references unknown entity '{eid}'"));
                continue;
            };
            for (k, expected_val) in fields {
                assertions_checked += 1;
                let actual = ent.script_state.get(k);
                if actual != Some(expected_val) {
                    failures.push(format!(
                        "entity '{eid}' script_state['{k}'] expected {expected_val}, got {:?}",
                        actual
                    ));
                } else {
                    assertions_passed += 1;
                }
            }
        }
    }

    if let Some(ref moved) = scenario.expect.entity_moved {
        for (eid, min_dist) in moved {
            assertions_checked += 1;
            match (start_positions.get(eid), world.entities.get(eid)) {
                (Some(s), Some(e)) => {
                    let dx = e.transform.position[0] - s[0];
                    let dy = e.transform.position[1] - s[1];
                    let dz = e.transform.position[2] - s[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    if dist < *min_dist {
                        failures.push(format!(
                            "entity '{eid}' moved {dist:.3} m (< required {min_dist:.3} m)"
                        ));
                    } else {
                        assertions_passed += 1;
                    }
                }
                _ => failures.push(format!("entity_moved references unknown entity '{eid}'")),
            }
        }
    }

    if let Some(expected_overlay) = scenario.expect.overlay_open {
        assertions_checked += 1;
        if world.builtin_overlay_open != expected_overlay {
            failures.push(format!(
                "expected overlayOpen={expected_overlay}, got {}",
                world.builtin_overlay_open
            ));
        } else {
            assertions_passed += 1;
        }
    }

    if let Some(expected_paused) = scenario.expect.paused {
        assertions_checked += 1;
        if world.clock.paused != expected_paused {
            failures.push(format!(
                "expected paused={expected_paused}, got {}",
                world.clock.paused
            ));
        } else {
            assertions_passed += 1;
        }
    }

    if let Some(ref clip_checks) = scenario.expect.sprite_anim_clip {
        for (eid, expected_clip) in clip_checks {
            assertions_checked += 1;
            let Some(ent) = world.entities.get(eid) else {
                failures.push(format!("spriteAnimClip references unknown entity '{eid}'"));
                continue;
            };
            let actual = ent.sprite_anim_state.as_ref().map(|s| s.clip.as_str());
            if actual != Some(expected_clip.as_str()) {
                failures.push(format!(
                    "spriteAnimClip['{eid}'] expected '{expected_clip}', got {:?}",
                    actual
                ));
            } else {
                assertions_passed += 1;
            }
        }
    }

    if let Some(ref vis_checks) = scenario.expect.entity_visible {
        for (eid, expected_vis) in vis_checks {
            assertions_checked += 1;
            match world.effective_entity_visible(eid) {
                Some(actual) => {
                    if actual != *expected_vis {
                        failures.push(format!(
                            "entityVisible['{eid}'] expected {expected_vis}, got {actual}"
                        ));
                    } else {
                        assertions_passed += 1;
                    }
                }
                None => failures.push(format!("entityVisible references unknown entity '{eid}'")),
            }
        }
    }

    let need_ui_layout = scenario.expect.ui_text_contains.is_some()
        || scenario.expect.ui_visible.is_some()
        || scenario.expect.ui_image_asset.is_some();

    if need_ui_layout {
        let ui_check_count = scenario
            .expect
            .ui_text_contains
            .as_ref()
            .map_or(0, BTreeMap::len)
            + scenario.expect.ui_visible.as_ref().map_or(0, BTreeMap::len)
            + scenario
                .expect
                .ui_image_asset
                .as_ref()
                .map_or(0, BTreeMap::len);
        assertions_checked += ui_check_count;
        if let Some(doc) = world.scene.ui.as_ref() {
            match layout_world_ui(world, doc, 1280.0, 720.0) {
                Ok(layout) => {
                    if let Some(ref text_checks) = scenario.expect.ui_text_contains {
                        for (node_id, needle) in text_checks {
                            match layout.nodes.iter().find(|n| n.id == *node_id) {
                                Some(n) => {
                                    let actual = n.text.as_deref().unwrap_or("");
                                    if !actual.contains(needle.as_str()) {
                                        failures.push(format!(
                                            "uiTextContains['{node_id}'] expected '{needle}', got '{actual}'"
                                        ));
                                    } else {
                                        assertions_passed += 1;
                                    }
                                }
                                None => failures.push(format!(
                                    "uiTextContains references unknown UI node '{node_id}'"
                                )),
                            }
                        }
                    }
                    if let Some(ref vis_checks) = scenario.expect.ui_visible {
                        for (node_id, expected_vis) in vis_checks {
                            match layout.nodes.iter().find(|n| n.id == *node_id) {
                                Some(n) => {
                                    if n.visible != *expected_vis {
                                        failures.push(format!(
                                            "uiVisible['{node_id}'] expected {expected_vis}, got {}",
                                            n.visible
                                        ));
                                    } else {
                                        assertions_passed += 1;
                                    }
                                }
                                None => failures.push(format!(
                                    "uiVisible references unknown UI node '{node_id}'"
                                )),
                            }
                        }
                    }
                    if let Some(ref img_checks) = scenario.expect.ui_image_asset {
                        for (node_id, expected_img) in img_checks {
                            match layout.nodes.iter().find(|n| n.id == *node_id) {
                                Some(n) => {
                                    if n.image_asset != *expected_img {
                                        failures.push(format!(
                                            "uiImageAsset['{node_id}'] expected {:?}, got {:?}",
                                            expected_img, n.image_asset
                                        ));
                                    } else {
                                        assertions_passed += 1;
                                    }
                                }
                                None => failures.push(format!(
                                    "uiImageAsset references unknown UI node '{node_id}'"
                                )),
                            }
                        }
                    }
                }
                Err(e) => failures.push(format!("ui expect layout failed: {e}")),
            }
        } else {
            failures.push("ui expect check failed: scene has no ui document".to_string());
        }
    }

    if assertions_checked == 0 && scenario.save_data.is_none() {
        failures
            .push("scenario checked 0 explicit assertions (empty expect is rejected)".to_string());
    }

    SelfTestReport {
        ok: failures.is_empty(),
        scenario: scenario_name,
        frames: world.clock.tick.saturating_sub(start_tick),
        tick_rate: world.clock.tick_rate,
        goals_reached: world.goals_reached.iter().cloned().collect(),
        nonfinite_scrubbed: world.nonfinite_scrubbed,
        script_errors: world.script_errors.len(),
        overlay_open: world.builtin_overlay_open,
        paused: world.clock.paused,
        unexecuted_steps,
        executed_ticks,
        assertions_checked,
        assertions_passed,
        digest: world.digest(),
        failures,
    }
}
