use serde::{Deserialize, Serialize};
use zulvox_contract::{ProjectManifest, SceneDocument};

use crate::digest::StateDigest;
use crate::world::{InputCommand, World};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplayInputEvent {
    pub tick: u64,
    pub command: InputCommand,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_index: Option<u8>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplayVerifyResult {
    pub ok: bool,
    pub ticks_verified: u64,
    pub checkpoints_checked: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverged_tick: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverged_subsystem: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_digest: Option<StateDigest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_digest: Option<StateDigest>,
}

/// Replays a `ReplayFile` against a fresh `World` and verifies every recorded `DigestCheckpoint`.
pub fn verify_replay(
    scene: SceneDocument,
    manifest: Option<&ProjectManifest>,
    replay: &ReplayFile,
) -> ReplayVerifyResult {
    let mut scene = scene;
    scene.meta.tick_rate = Some(replay.tick_rate);
    let mut world = World::from_scene(scene, manifest, replay.seed);
    verify_replay_world(&mut world, replay)
}

/// Replays a `ReplayFile` against an already-constructed `World` (for example with scripts attached).
pub fn verify_replay_world(world: &mut World, replay: &ReplayFile) -> ReplayVerifyResult {
    let mut input_idx = 0usize;
    let mut cp_idx = 0usize;

    // Check tick 0 checkpoint if recorded.
    while cp_idx < replay.checkpoints.len() && replay.checkpoints[cp_idx].tick == 0 {
        let expected = &replay.checkpoints[cp_idx].digest;
        let actual = world.digest();
        if actual.overall != expected.overall {
            return mismatch(0, expected, actual, cp_idx);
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

        while cp_idx < replay.checkpoints.len() && replay.checkpoints[cp_idx].tick == next_tick {
            let expected = &replay.checkpoints[cp_idx].digest;
            let actual = world.digest();
            if actual.overall != expected.overall {
                return mismatch(next_tick, expected, actual, cp_idx);
            }
            cp_idx += 1;
        }
    }

    ReplayVerifyResult {
        ok: true,
        ticks_verified: replay.total_ticks,
        checkpoints_checked: cp_idx,
        diverged_tick: None,
        diverged_subsystem: None,
        expected_digest: None,
        actual_digest: None,
    }
}

fn mismatch(
    tick: u64,
    expected: &StateDigest,
    actual: StateDigest,
    checked: usize,
) -> ReplayVerifyResult {
    let subsystem = if actual.transforms != expected.transforms {
        "transforms"
    } else if actual.physics != expected.physics {
        "physics"
    } else if actual.goals != expected.goals {
        "goals"
    } else if actual.scripts != expected.scripts {
        "scripts"
    } else {
        "overall"
    };
    ReplayVerifyResult {
        ok: false,
        ticks_verified: tick,
        checkpoints_checked: checked,
        diverged_tick: Some(tick),
        diverged_subsystem: Some(subsystem.to_string()),
        expected_digest: Some(expected.clone()),
        actual_digest: Some(actual),
    }
}
