//! Isolated character-feel probes (`jump_height`, `airtime`, `accel`, `stop`, `reversal`).
//!
//! Snapshots the caller's [`World`], runs deterministic micro-probes against the live physics
//! and controller configuration, emits `feel-*` warnings where appropriate, and restores the
//! original snapshot before returning so the caller's world is unchanged.

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    Component, ControllerComponent, ControllerKind, RuleSeverity, canonical_zero_f32,
};
use zulvox_critic::Finding;
use zulvox_sim::{InputCommand, World};

/// Deterministic character-feel metrics measured by [`measure_character_feel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeelReport {
    pub ok: bool,
    pub space: String,
    pub tick_rate: u32,
    pub jump_height_m: f32,
    pub jump_airtime_s: f32,
    pub time_to_90pct_speed_s: f32,
    pub max_speed_mps: f32,
    pub stopping_distance_m: f32,
    pub turn_reversal_s: f32,
    pub grounded_at_start: bool,
    pub findings: Vec<Finding>,
}

fn make_finding(code: &str, message: String, entity_id: Option<String>) -> Finding {
    let rule = zulvox_contract::find_rule(code);
    Finding {
        code: code.to_string(),
        severity: rule.map(|r| r.severity).unwrap_or(RuleSeverity::Warning),
        message,
        entity_id,
        path: Some("components.controller".to_string()),
        remediation: rule.map(|r| r.remediation.to_string()).unwrap_or_default(),
    }
}

fn find_player_controller(world: &World) -> Option<(String, ControllerComponent)> {
    world
        .entities
        .iter()
        .find_map(|(id, ent)| {
            if !ent.alive || ent.components.contains_key("navAgent") {
                return None;
            }
            let is_spawn = matches!(
                ent.components.get("spawn"),
                Some(Component::Spawn(sp)) if sp.for_kind == "player"
            );
            if !is_spawn {
                return None;
            }
            match ent.components.get("controller") {
                Some(Component::Controller(c)) => Some((id.clone(), c.clone())),
                _ => None,
            }
        })
        .or_else(|| {
            world.entities.iter().find_map(|(id, ent)| {
                if !ent.alive || ent.components.contains_key("navAgent") {
                    return None;
                }
                match ent.components.get("controller") {
                    Some(Component::Controller(c)) => Some((id.clone(), c.clone())),
                    _ => None,
                }
            })
        })
}

fn horiz_speed(vel: [f32; 3], kind: ControllerKind) -> f32 {
    match kind {
        ControllerKind::Character3d => vel[0].hypot(vel[2]),
        ControllerKind::Topdown2d => vel[0].hypot(vel[1]),
        ControllerKind::Character2d => vel[0].abs(),
    }
}

fn horiz_dist(from: [f32; 3], to: [f32; 3], kind: ControllerKind) -> f32 {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    match kind {
        ControllerKind::Character3d => dx.hypot(dz),
        ControllerKind::Topdown2d => dx.hypot(dy),
        ControllerKind::Character2d => dx.abs(),
    }
}

fn axis_to_world_dir(axis: [f32; 2], kind: ControllerKind) -> [f32; 3] {
    match kind {
        ControllerKind::Character3d => [axis[0], 0.0, -axis[1]],
        ControllerKind::Topdown2d => [axis[0], axis[1], 0.0],
        ControllerKind::Character2d => [axis[0], 0.0, 0.0],
    }
}

fn pick_clear_axis(
    world: &World,
    player_id: &str,
    pos: [f32; 3],
    kind: ControllerKind,
) -> [f32; 2] {
    let candidates: &[[f32; 2]] = match kind {
        ControllerKind::Character3d | ControllerKind::Topdown2d => {
            &[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        }
        ControllerKind::Character2d => &[[1.0, 0.0], [-1.0, 0.0]],
    };
    let mut best_axis = [1.0, 0.0];
    let mut best_clear = -1.0_f32;
    for &axis in candidates {
        let dir = axis_to_world_dir(axis, kind);
        let clear = match world.raycast(pos, dir, 10.0, Some(player_id)) {
            Some(hit) if !hit.is_sensor => hit.distance,
            _ => 10.0,
        };
        if clear > best_clear {
            best_clear = clear;
            best_axis = axis;
        }
    }
    best_axis
}

fn clean_f32(v: f32) -> f32 {
    canonical_zero_f32(if v.is_finite() { v } else { 0.0 })
}

/// Runs isolated character-feel probes on `world` and restores its original snapshot before
/// returning so caller state is left untouched.
pub fn measure_character_feel(world: &mut World) -> FeelReport {
    let space = world.scene.meta.space.as_str().to_string();
    let tick_rate = world.clock.tick_rate.max(1);
    let mut findings = Vec::new();

    let Some((player_id, ctrl)) = find_player_controller(world) else {
        findings.push(make_finding(
            "playtest-no-player",
            "no alive entity with a `controller` component was found".to_string(),
            None,
        ));
        return FeelReport {
            ok: false,
            space,
            tick_rate,
            jump_height_m: 0.0,
            jump_airtime_s: 0.0,
            time_to_90pct_speed_s: 0.0,
            max_speed_mps: 0.0,
            stopping_distance_m: 0.0,
            turn_reversal_s: 0.0,
            grounded_at_start: false,
            findings,
        };
    };

    let Ok(base_snap) = world.snapshot() else {
        findings.push(make_finding(
            "playtest-softlock-stuck",
            "failed to snapshot world before feel probes".to_string(),
            Some(player_id),
        ));
        return FeelReport {
            ok: false,
            space,
            tick_rate,
            jump_height_m: 0.0,
            jump_airtime_s: 0.0,
            time_to_90pct_speed_s: 0.0,
            max_speed_mps: 0.0,
            stopping_distance_m: 0.0,
            turn_reversal_s: 0.0,
            grounded_at_start: false,
            findings,
        };
    };

    // (a) Settle 10 ticks with neutral input.
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 0.0]),
        frames: None,
    });
    world.apply_input(InputCommand {
        action: "jump".to_string(),
        pressed: Some(false),
        axis: None,
        frames: None,
    });
    world.step_n(10);

    let (start_pos, grounded_at_start) = world
        .entities
        .get(&player_id)
        .map(|e| (e.transform.position, e.grounded))
        .unwrap_or(([0.0; 3], false));
    let start_y = start_pos[1];
    let settled_snap = world.snapshot().ok();

    // (b) Jump probe (height & airtime).
    let mut jump_height_m = 0.0_f32;
    let mut jump_airtime_s = 0.0_f32;
    if ctrl.kind != ControllerKind::Topdown2d && ctrl.jump > 0.0 {
        world.apply_input(InputCommand {
            action: "jump".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(2),
        });
        let max_jump_ticks = (tick_rate as u64 * 3).clamp(60, 720);
        let mut max_y = start_y;
        let mut left_ground = false;
        let mut air_ticks = 0u64;
        for t in 1..=max_jump_ticks {
            world.step_tick();
            let Some(ent) = world.entities.get(&player_id) else {
                break;
            };
            let cur_y = ent.transform.position[1];
            if cur_y > max_y {
                max_y = cur_y;
            }
            if !ent.grounded || cur_y > start_y + 0.02 {
                left_ground = true;
            }
            if left_ground {
                air_ticks += 1;
            }
            if t > 2 && left_ground && ent.grounded {
                break;
            }
        }
        jump_height_m = (max_y - start_y).max(0.0);
        jump_airtime_s = air_ticks as f32 / tick_rate as f32;
    }

    // (c) Acceleration & max speed probe.
    let mut max_speed_mps = 0.0_f32;
    let mut time_to_90pct_speed_s = 0.0_f32;
    let mut stopping_distance_m = 0.0_f32;
    let mut turn_reversal_s = 0.0_f32;

    if let Some(ref snap) = settled_snap {
        let _ = world.restore(snap);
        let move_axis = pick_clear_axis(world, &player_id, start_pos, ctrl.kind);
        world.apply_input(InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some(move_axis),
            frames: None,
        });
        let accel_ticks = (tick_rate as u64).clamp(30, 240);
        let mut speeds = Vec::with_capacity(accel_ticks as usize);
        for _ in 0..accel_ticks {
            world.step_tick();
            let spd = world
                .entities
                .get(&player_id)
                .map(|e| horiz_speed(e.linear_velocity, ctrl.kind))
                .unwrap_or(0.0);
            if spd > max_speed_mps {
                max_speed_mps = spd;
            }
            speeds.push(spd);
        }
        if max_speed_mps > 1e-4 {
            let threshold = 0.9 * max_speed_mps;
            if let Some(idx) = speeds.iter().position(|&s| s >= threshold) {
                time_to_90pct_speed_s = (idx + 1) as f32 / tick_rate as f32;
            }
        }

        let moving_snap = world.snapshot().ok();

        // (d) Stopping distance probe after releasing move axis.
        let stop_origin = world
            .entities
            .get(&player_id)
            .map(|e| e.transform.position)
            .unwrap_or(start_pos);
        world.apply_input(InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([0.0, 0.0]),
            frames: None,
        });
        let stop_ticks = (tick_rate as u64).clamp(30, 240);
        let mut stop_pos = stop_origin;
        for _ in 0..stop_ticks {
            world.step_tick();
            let Some(ent) = world.entities.get(&player_id) else {
                break;
            };
            stop_pos = ent.transform.position;
            if horiz_speed(ent.linear_velocity, ctrl.kind) < 0.05 {
                break;
            }
        }
        stopping_distance_m = horiz_dist(stop_origin, stop_pos, ctrl.kind);

        // (e) Turn reversal probe after reversing move axis from max speed.
        if let Some(ref msnap) = moving_snap {
            let _ = world.restore(msnap);
            let rev_axis = [-move_axis[0], -move_axis[1]];
            let rev_dir = axis_to_world_dir(rev_axis, ctrl.kind);
            world.apply_input(InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some(rev_axis),
                frames: None,
            });
            let rev_target = if max_speed_mps > 1e-4 {
                0.5 * max_speed_mps
            } else {
                0.0
            };
            let mut rev_ticks = stop_ticks;
            for t in 1..=stop_ticks {
                world.step_tick();
                let Some(ent) = world.entities.get(&player_id) else {
                    rev_ticks = t;
                    break;
                };
                let v = ent.linear_velocity;
                let dot = v[0] * rev_dir[0] + v[1] * rev_dir[1] + v[2] * rev_dir[2];
                if dot >= rev_target && dot > 0.0 {
                    rev_ticks = t;
                    break;
                }
            }
            turn_reversal_s = rev_ticks as f32 / tick_rate as f32;
        }
    }

    // Restore caller world cleanly before returning.
    let _ = world.restore(&base_snap);

    if ctrl.kind != ControllerKind::Topdown2d && ctrl.jump > 0.0 && jump_height_m < 0.05 {
        findings.push(make_finding(
            "feel-jump-unreachable",
            format!(
                "player '{player_id}' configured jump={:.2} achieved only {:.3}m jump height",
                ctrl.jump, jump_height_m
            ),
            Some(player_id),
        ));
    }

    let ok = !findings.iter().any(|f| f.severity == RuleSeverity::Error);
    FeelReport {
        ok,
        space,
        tick_rate,
        jump_height_m: clean_f32(jump_height_m),
        jump_airtime_s: clean_f32(jump_airtime_s),
        time_to_90pct_speed_s: clean_f32(time_to_90pct_speed_s),
        max_speed_mps: clean_f32(max_speed_mps),
        stopping_distance_m: clean_f32(stopping_distance_m),
        turn_reversal_s: clean_f32(turn_reversal_s),
        grounded_at_start,
        findings,
    }
}
