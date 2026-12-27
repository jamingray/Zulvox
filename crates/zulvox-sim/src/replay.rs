use serde::{Deserialize, Serialize};
use zulvox_contract::{ProjectManifest, SceneDocument};

use crate::digest::StateDigest;
use crate::world::{InputCommand, World};

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplayInputEvent {
    pub tick: u64,
    pub command: InputCommand,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_index: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ReplayCommandEvent {
    UiClick {
        tick: u64,
        node_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action: Option<String>,
    },
    Reset {
        tick: u64,
    },
    SceneTransition {
        tick: u64,
        scene_path: String,
    },
    LivePatchRevision {
        tick: u64,
        state_revision: u64,
        patch_ops: serde_json::Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        classification: Option<crate::lifecycle::LiveEditClassification>,
    },
}

impl ReplayCommandEvent {
    pub fn tick(&self) -> u64 {
        match self {
            Self::UiClick { tick, .. }
            | Self::Reset { tick }
            | Self::SceneTransition { tick, .. }
            | Self::LivePatchRevision { tick, .. } => *tick,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DigestCheckpoint {
    pub tick: u64,
    pub digest: StateDigest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplayFile {
    pub format: String,
    pub version: u32,
    pub scene_name: String,
    pub seed: u64,
    pub tick_rate: u32,
    pub total_ticks: u64,
    pub inputs: Vec<ReplayInputEvent>,
    pub checkpoints: Vec<DigestCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_digest: Option<StateDigest>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<ReplayCommandEvent>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub unrecorded_net_inputs: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ReplayVerifyStatus {
    Valid,
    Diverged,
    Invalid,
    PartiallyVerifiedLegacy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplayVerifyResult {
    pub ok: bool,
    pub status: ReplayVerifyStatus,
    pub ticks_verified: u64,
    pub checkpoints_checked: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverged_tick: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverged_subsystem: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverged_entity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverged_field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_digest: Option<StateDigest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_digest: Option<StateDigest>,
}

fn invalid_result(
    ticks_verified: u64,
    checked: usize,
    diagnostic: impl Into<String>,
) -> ReplayVerifyResult {
    ReplayVerifyResult {
        ok: false,
        status: ReplayVerifyStatus::Invalid,
        ticks_verified,
        checkpoints_checked: checked,
        diverged_tick: None,
        diverged_subsystem: None,
        diverged_entity: None,
        diverged_field: None,
        diagnostic: Some(diagnostic.into()),
        expected_digest: None,
        actual_digest: None,
    }
}

fn validate_replay_pre_step(world: &World, replay: &ReplayFile) -> Result<(), String> {
    if replay.format != "zulvox-replay" {
        return Err(format!(
            "invalid replay format '{}'; expected 'zulvox-replay'",
            replay.format
        ));
    }
    if !(1..=2).contains(&replay.version) {
        return Err(format!(
            "unsupported replay version {}; expected 1..=2",
            replay.version
        ));
    }
    if !(1..=240).contains(&replay.tick_rate) {
        return Err(format!(
            "invalid replay tick_rate {}; expected 1..=240",
            replay.tick_rate
        ));
    }
    if replay.scene_name.trim().is_empty() {
        return Err("replay scene_name must not be empty".to_string());
    }
    if replay.unrecorded_net_inputs {
        return Err(
            "replay contains unrecorded network rollback inputs and cannot be verified".to_string(),
        );
    }
    if replay.version >= 2 {
        if let Some(ref sp) = replay.scene_path {
            let norm_sp = sp.replace('\\', "/");
            if norm_sp.trim().is_empty() || norm_sp.contains("..") {
                return Err(format!("invalid replay scene_path '{sp}'"));
            }
            if let Some(ref active) = world.active_scene_path {
                let norm_active = active.replace('\\', "/");
                if norm_sp != norm_active {
                    return Err(format!(
                        "replay scene_path '{norm_sp}' does not match world active_scene_path '{norm_active}'"
                    ));
                }
            }
        }
        if let Some(ref expected_hash) = replay.content_hash {
            let actual_hash = world.replay_content_hash();
            if *expected_hash != actual_hash {
                return Err(format!(
                    "replay content_hash '{expected_hash}' does not match loaded scene content_hash '{actual_hash}'"
                ));
            }
        }
        let has_closing = replay
            .checkpoints
            .iter()
            .any(|cp| cp.tick == replay.total_ticks);
        if !has_closing {
            return Err(format!(
                "v2 replay is missing required closing checkpoint at total_ticks {}",
                replay.total_ticks
            ));
        }
        if let Some(ref fd) = replay.final_digest
            && let Some(last_cp) = replay.checkpoints.last()
            && last_cp.tick == replay.total_ticks
            && last_cp.digest.overall != fd.overall
        {
            return Err(format!(
                "v2 replay final_digest does not match closing checkpoint at tick {}",
                replay.total_ticks
            ));
        }
    }

    let mut prev_input_tick = 0u64;
    for (idx, ev) in replay.inputs.iter().enumerate() {
        if ev.tick == 0 || ev.tick > replay.total_ticks {
            return Err(format!(
                "replay input[{idx}] tick {} is out of bounds 1..={}",
                ev.tick, replay.total_ticks
            ));
        }
        if ev.tick < prev_input_tick {
            return Err(format!(
                "replay inputs are not sorted: input[{idx}] tick {} < previous {prev_input_tick}",
                ev.tick
            ));
        }
        prev_input_tick = ev.tick;
        if let Some(pidx) = ev.player_index
            && pidx >= 4
        {
            return Err(format!(
                "replay input[{idx}] player_index {pidx} out of range 0..4"
            ));
        }
    }

    let mut prev_cmd_tick = 0u64;
    for (idx, cmd) in replay.commands.iter().enumerate() {
        let t = cmd.tick();
        if t > replay.total_ticks {
            return Err(format!(
                "replay command[{idx}] tick {t} exceeds total_ticks {}",
                replay.total_ticks
            ));
        }
        if t < prev_cmd_tick {
            return Err(format!(
                "replay commands are not sorted: command[{idx}] tick {t} < previous {prev_cmd_tick}"
            ));
        }
        prev_cmd_tick = t;
    }

    let mut prev_cp_tick = 0u64;
    for (idx, cp) in replay.checkpoints.iter().enumerate() {
        if cp.tick > replay.total_ticks {
            return Err(format!(
                "replay checkpoint[{idx}] tick {} exceeds total_ticks {}",
                cp.tick, replay.total_ticks
            ));
        }
        if cp.tick < prev_cp_tick {
            return Err(format!(
                "replay checkpoints are not sorted: checkpoint[{idx}] tick {} < previous {prev_cp_tick}",
                cp.tick
            ));
        }
        prev_cp_tick = cp.tick;
    }

    Ok(())
}

fn execute_replay_command(world: &mut World, cmd: &ReplayCommandEvent) -> Result<(), String> {
    match cmd {
        ReplayCommandEvent::UiClick {
            node_id, action, ..
        } => {
            let _ = world.dispatch_ui_click(node_id, action.as_deref());
            Ok(())
        }
        ReplayCommandEvent::Reset { .. } => {
            world.reset_to_initial().map_err(|e| e.to_string())?;
            Ok(())
        }
        ReplayCommandEvent::SceneTransition { scene_path, .. } => {
            if !world.queue_scene_transition(scene_path, 0.0) {
                return Err(format!(
                    "failed to queue replay scene transition to '{scene_path}'"
                ));
            }
            Ok(())
        }
        ReplayCommandEvent::LivePatchRevision { patch_ops, .. } => {
            world
                .apply_live_patch_detailed(patch_ops)
                .map_err(|e| e.to_string())?;
            Ok(())
        }
    }
}

/// Replays a `ReplayFile` against a fresh `World` and verifies every recorded `DigestCheckpoint`.
pub fn verify_replay(
    scene: SceneDocument,
    manifest: Option<&ProjectManifest>,
    replay: &ReplayFile,
) -> ReplayVerifyResult {
    if !(1..=240).contains(&replay.tick_rate) {
        return invalid_result(
            0,
            0,
            format!(
                "invalid replay tick_rate {}; expected 1..=240",
                replay.tick_rate
            ),
        );
    }
    let mut scene = scene;
    scene.meta.tick_rate = Some(replay.tick_rate);
    let mut world = World::from_scene(scene, manifest, replay.seed);
    verify_replay_world(&mut world, replay)
}

/// Replays a `ReplayFile` against an already-constructed `World` (for example with scripts attached).
pub fn verify_replay_world(world: &mut World, replay: &ReplayFile) -> ReplayVerifyResult {
    if let Err(msg) = validate_replay_pre_step(world, replay) {
        return invalid_result(0, 0, msg);
    }

    let needs_initial_snapshot = replay.commands.iter().any(|c| {
        matches!(
            c,
            ReplayCommandEvent::Reset { .. }
                | ReplayCommandEvent::UiClick {
                    action: Some(_),
                    ..
                }
        )
    });
    if needs_initial_snapshot && !world.has_initial_snapshot() {
        let _ = world.capture_initial_snapshot();
    }

    let mut input_idx = 0usize;
    let mut cmd_idx = 0usize;
    let mut cp_idx = 0usize;
    let mut has_final_checkpoint = false;

    while cmd_idx < replay.commands.len() && replay.commands[cmd_idx].tick() == 0 {
        if let Err(msg) = execute_replay_command(world, &replay.commands[cmd_idx]) {
            return invalid_result(0, cp_idx, msg);
        }
        cmd_idx += 1;
    }

    // Check tick 0 checkpoint if recorded.
    while cp_idx < replay.checkpoints.len() && replay.checkpoints[cp_idx].tick == 0 {
        let expected = &replay.checkpoints[cp_idx].digest;
        let actual = world.digest_with_version(expected.version);
        if actual.overall != expected.overall {
            return mismatch(world, 0, expected, actual, cp_idx);
        }
        if replay.total_ticks == 0 {
            has_final_checkpoint = true;
        }
        cp_idx += 1;
    }

    for next_tick in 1..=replay.total_ticks {
        while input_idx < replay.inputs.len() && replay.inputs[input_idx].tick == next_tick {
            let ev = &replay.inputs[input_idx];
            world.apply_player_input(ev.player_index.unwrap_or(0), ev.command.clone());
            input_idx += 1;
        }
        world.step_tick();

        while cmd_idx < replay.commands.len() && replay.commands[cmd_idx].tick() == next_tick {
            if let Err(msg) = execute_replay_command(world, &replay.commands[cmd_idx]) {
                return invalid_result(next_tick, cp_idx, msg);
            }
            cmd_idx += 1;
        }

        while cp_idx < replay.checkpoints.len() && replay.checkpoints[cp_idx].tick == next_tick {
            let expected = &replay.checkpoints[cp_idx].digest;
            let actual = world.digest_with_version(expected.version);
            if actual.overall != expected.overall {
                return mismatch(world, next_tick, expected, actual, cp_idx);
            }
            if next_tick == replay.total_ticks {
                has_final_checkpoint = true;
            }
            cp_idx += 1;
        }
    }

    if input_idx != replay.inputs.len()
        || cmd_idx != replay.commands.len()
        || cp_idx != replay.checkpoints.len()
    {
        return invalid_result(
            replay.total_ticks,
            cp_idx,
            format!(
                "unconsumed replay entries after total_ticks {}: inputs {}/{}, commands {}/{}, checkpoints {}/{}",
                replay.total_ticks,
                input_idx,
                replay.inputs.len(),
                cmd_idx,
                replay.commands.len(),
                cp_idx,
                replay.checkpoints.len()
            ),
        );
    }

    if replay.version >= 2 {
        if let Some(ref fd) = replay.final_digest {
            let actual = world.digest_with_version(fd.version);
            if actual.overall != fd.overall {
                return mismatch(world, replay.total_ticks, fd, actual, cp_idx);
            }
        }
        if !has_final_checkpoint {
            return invalid_result(
                replay.total_ticks,
                cp_idx,
                format!(
                    "v2 replay did not check a closing checkpoint at total_ticks {}",
                    replay.total_ticks
                ),
            );
        }
        ReplayVerifyResult {
            ok: true,
            status: ReplayVerifyStatus::Valid,
            ticks_verified: replay.total_ticks,
            checkpoints_checked: cp_idx,
            diverged_tick: None,
            diverged_subsystem: None,
            diverged_entity: None,
            diverged_field: None,
            diagnostic: None,
            expected_digest: None,
            actual_digest: None,
        }
    } else if has_final_checkpoint {
        ReplayVerifyResult {
            ok: true,
            status: ReplayVerifyStatus::Valid,
            ticks_verified: replay.total_ticks,
            checkpoints_checked: cp_idx,
            diverged_tick: None,
            diverged_subsystem: None,
            diverged_entity: None,
            diverged_field: None,
            diagnostic: None,
            expected_digest: None,
            actual_digest: None,
        }
    } else {
        ReplayVerifyResult {
            ok: false,
            status: ReplayVerifyStatus::PartiallyVerifiedLegacy,
            ticks_verified: replay.total_ticks,
            checkpoints_checked: cp_idx,
            diverged_tick: None,
            diverged_subsystem: None,
            diverged_entity: None,
            diverged_field: None,
            diagnostic: Some(format!(
                "legacy v1 replay has {} checkpoints without closing coverage at total_ticks {}",
                cp_idx, replay.total_ticks
            )),
            expected_digest: None,
            actual_digest: None,
        }
    }
}

fn infer_diverged_entity(world: &World, subsystem: &str) -> Option<String> {
    if world.entities.len() == 1 {
        return world.entities.keys().next().cloned();
    }
    match subsystem {
        "transforms" | "physics" => {
            let mut candidates: Vec<&String> = world
                .entities
                .iter()
                .filter(|(_, e)| {
                    e.alive
                        && (e.components.contains_key("controller")
                            || matches!(
                                e.components.get("rigidbody"),
                                Some(zulvox_contract::Component::RigidBody(rb))
                                    if rb.kind != zulvox_contract::RigidBodyKind::Static
                            ))
                })
                .map(|(id, _)| id)
                .collect();
            if candidates.len() == 1 {
                return candidates.pop().cloned();
            }
            None
        }
        "scripts" => {
            let mut candidates: Vec<&String> = world
                .entities
                .iter()
                .filter(|(_, e)| e.alive && e.components.contains_key("script"))
                .map(|(id, _)| id)
                .collect();
            if candidates.len() == 1 {
                return candidates.pop().cloned();
            }
            None
        }
        _ => None,
    }
}

fn mismatch(
    world: &World,
    tick: u64,
    expected: &StateDigest,
    actual: StateDigest,
    checked: usize,
) -> ReplayVerifyResult {
    let (subsystem, field) = if actual.transforms != expected.transforms {
        ("transforms", "transform")
    } else if actual.physics != expected.physics {
        ("physics", "velocityOrGrounded")
    } else if actual.goals != expected.goals {
        ("goals", "goalsReached")
    } else if actual.scripts != expected.scripts {
        ("scripts", "scriptState")
    } else if actual.tick != expected.tick {
        ("tick", "clock.tick")
    } else if let (Some(a_sub), Some(e_sub)) = (&actual.subsystems, &expected.subsystems) {
        if a_sub.clock != e_sub.clock {
            ("clock", "clock")
        } else if a_sub.input != e_sub.input {
            ("input", "input")
        } else if a_sub.scene != e_sub.scene {
            ("scene", "scene")
        } else if a_sub.gameplay != e_sub.gameplay {
            ("gameplay", "gameplay")
        } else if a_sub.ai != e_sub.ai {
            ("ai", "ai")
        } else if a_sub.rng != e_sub.rng {
            ("rng", "rng")
        } else {
            ("overall", "overall")
        }
    } else {
        ("overall", "overall")
    };
    let diverged_entity = infer_diverged_entity(world, subsystem);
    let diagnostic = format!(
        "digest mismatch at tick {tick} in subsystem '{subsystem}' (field '{field}'{}): expected {}, got {}",
        diverged_entity
            .as_ref()
            .map(|e| format!(", entity '{e}'"))
            .unwrap_or_default(),
        expected.overall,
        actual.overall
    );
    ReplayVerifyResult {
        ok: false,
        status: ReplayVerifyStatus::Diverged,
        ticks_verified: tick,
        checkpoints_checked: checked,
        diverged_tick: Some(tick),
        diverged_subsystem: Some(subsystem.to_string()),
        diverged_entity,
        diverged_field: Some(field.to_string()),
        diagnostic: Some(diagnostic),
        expected_digest: Some(expected.clone()),
        actual_digest: Some(actual),
    }
}
