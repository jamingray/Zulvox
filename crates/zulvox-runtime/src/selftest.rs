use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use zulvox_sim::{InputCommand, StateDigest, World};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SelfTestScenario {
    pub self_test: u32,
    #[allow(dead_code)]
    #[serde(default)]
    pub description: String,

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
    Frames(FramesStep),
}

fn default_action_frames() -> u64 {
    6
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
        let name = scenario_arg.trim_end_matches(".json");
        let p = root.join("selftest").join(format!("{name}.json"));
        if p.is_file() { Some(p) } else { None }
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

pub fn execute_self_test(
    world: &mut World,
    scenario_name: String,
    scenario: &SelfTestScenario,
) -> SelfTestReport {
    let start_positions: BTreeMap<String, [f32; 3]> = world
        .entities
        .iter()
        .map(|(id, e)| (id.clone(), e.transform.position))
        .collect();
    let mut failures = Vec::new();
    let start_tick = world.clock.tick;

    for step in &scenario.steps {
        if world.clock.tick - start_tick >= scenario.max_frames {
            failures.push(format!("exceeded maxFrames ({})", scenario.max_frames));
            break;
        }
        match step {
            SelfTestStep::Frames(s) => {
                world.step_n(s.frames);
            }
            SelfTestStep::Action(s) => {
                world.apply_input(InputCommand {
                    action: s.action.clone(),
                    pressed: Some(true),
                    axis: None,
                    frames: Some(s.frames),
                });
                world.step_n(s.frames);
            }
            SelfTestStep::Axis(s) => {
                world.apply_input(InputCommand {
                    action: s.axis.clone(),
                    pressed: None,
                    axis: Some(s.value),
                    frames: Some(s.frames),
                });
                world.step_n(s.frames);
            }
            SelfTestStep::WaitEvent(s) => {
                let target_name = s.name.as_deref().unwrap_or(s.wait.as_str());
                let mut found = false;
                for _ in 0..s.timeout_frames {
                    world.step_tick();
                    if s.wait == "goal" && !world.goals_reached.is_empty() {
                        found = true;
                        break;
                    }
                    if !world.events_since(0, Some(target_name), 1).is_empty() {
                        found = true;
                        break;
                    }
                }
                if !found {
                    failures.push(format!(
                        "timed out waiting for '{}' ({target_name}) after {} frames",
                        s.wait, s.timeout_frames
                    ));
                    break;
                }
            }
            SelfTestStep::Teleport(s) => {
                if let Err(e) = world.teleport(&s.teleport, s.position, None) {
                    failures.push(format!("teleport failed: {e}"));
                    break;
                }
            }
        }
    }

    if let Some(min_goals) = scenario.expect.goals
        && world.goals_reached.len() < min_goals
    {
        failures.push(format!(
            "expected at least {min_goals} goal(s) reached, got {} ({:?})",
            world.goals_reached.len(),
            world.goals_reached
        ));
    }

    if let Some(max_goals) = scenario.expect.max_goals
        && world.goals_reached.len() > max_goals
    {
        failures.push(format!(
            "expected at most {max_goals} goal(s) reached, got {} ({:?})",
            world.goals_reached.len(),
            world.goals_reached
        ));
    }

    if let Some(ref req_events) = scenario.expect.events {
        for ev_name in req_events {
            if world.events_since(0, Some(ev_name), 1).is_empty() {
                failures.push(format!("expected event '{ev_name}' was not emitted"));
            }
        }
    }

    let max_nf = scenario.expect.max_nonfinite.unwrap_or(0);
    if world.nonfinite_scrubbed > max_nf {
        failures.push(format!(
            "nonfinite_scrubbed={} exceeded max_nonfinite={max_nf}",
            world.nonfinite_scrubbed
        ));
    }

    let max_se = scenario.expect.max_script_errors.unwrap_or(0);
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
    }

    if let Some(ref expect_states) = scenario.expect.script_state {
        for (eid, fields) in expect_states {
            let Some(ent) = world.entities.get(eid) else {
                failures.push(format!("script_state references unknown entity '{eid}'"));
                continue;
            };
            for (k, expected_val) in fields {
                let actual = ent.script_state.get(k);
                if actual != Some(expected_val) {
                    failures.push(format!(
                        "entity '{eid}' script_state['{k}'] expected {expected_val}, got {:?}",
                        actual
                    ));
                }
            }
        }
    }

    if let Some(ref moved) = scenario.expect.entity_moved {
        for (eid, min_dist) in moved {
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
                    }
                }
                _ => failures.push(format!("entity_moved references unknown entity '{eid}'")),
            }
        }
    }

    SelfTestReport {
        ok: failures.is_empty(),
        scenario: scenario_name,
        frames: world.clock.tick - start_tick,
        tick_rate: world.clock.tick_rate,
        goals_reached: world.goals_reached.iter().cloned().collect(),
        nonfinite_scrubbed: world.nonfinite_scrubbed,
        script_errors: world.script_errors.len(),
        digest: world.digest(),
        failures,
    }
}
