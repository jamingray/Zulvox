//! Deterministic NPC navigation steering built over `NavGrid` and `find_path`.

use serde::{Deserialize, Serialize};
use zulvox_contract::{NavAgentComponent, NavAgentMode, SceneSpace, canonical_zero_f32, scrub_f32};

use crate::astar::find_path;
use crate::grid::NavGrid;

/// Persistent per-agent navigation state across simulation ticks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavAgentState {
    pub waypoint_idx: usize,
    pub wander_angle: f32,
    pub repath_cooldown: u32,
}

/// Steering velocity and telemetry computed for one fixed simulation tick.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavSteerOutput {
    pub velocity: [f32; 3],
    pub facing_yaw: Option<f32>,
    pub waypoint_idx: usize,
    pub path_len: usize,
    pub arrived: bool,
}

impl NavSteerOutput {
    fn stopped(waypoint_idx: usize, arrived: bool) -> Self {
        Self {
            velocity: [0.0, 0.0, 0.0],
            facing_yaw: None,
            waypoint_idx,
            path_len: 0,
            arrived,
        }
    }
}

/// Computes deterministic steering velocity and facing yaw for a `NavAgentComponent`.
pub fn compute_agent_steering(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    target_pos: Option<[f32; 3]>,
    grid: &NavGrid,
    tick: u64,
) -> NavSteerOutput {
    if !agent_pos.iter().all(|v| v.is_finite()) {
        return NavSteerOutput::stopped(state.waypoint_idx, false);
    }
    let speed = scrub_f32(comp.speed).0.max(0.0);
    let stop_dist = scrub_f32(comp.stop_distance).0.max(0.05);
    if speed <= 1e-6 {
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    }

    match comp.mode {
        NavAgentMode::Idle => NavSteerOutput::stopped(state.waypoint_idx, true),
        NavAgentMode::Patrol => steer_patrol(agent_pos, comp, state, grid, speed, stop_dist),
        NavAgentMode::Chase => {
            steer_chase(agent_pos, comp, state, target_pos, grid, speed, stop_dist)
        }
        NavAgentMode::Flee => steer_flee(agent_pos, comp, state, target_pos, grid, speed, tick),
        NavAgentMode::Wander => steer_wander(agent_pos, state, grid, speed, tick),
    }
}

fn steer_patrol(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    grid: &NavGrid,
    speed: f32,
    stop_dist: f32,
) -> NavSteerOutput {
    let count = comp.waypoints.len();
    if count == 0 {
        return NavSteerOutput::stopped(0, true);
    }
    if state.waypoint_idx >= count {
        if comp.loop_patrol {
            state.waypoint_idx %= count;
        } else {
            state.waypoint_idx = count - 1;
            return NavSteerOutput::stopped(state.waypoint_idx, true);
        }
    }

    for _ in 0..count {
        let wp = comp.waypoints[state.waypoint_idx];
        if horiz_dist(grid.space, agent_pos, wp) <= stop_dist {
            if state.waypoint_idx + 1 < count {
                state.waypoint_idx += 1;
            } else if comp.loop_patrol {
                state.waypoint_idx = 0;
            } else {
                return NavSteerOutput::stopped(state.waypoint_idx, true);
            }
        } else {
            break;
        }
    }

    let goal = comp.waypoints[state.waypoint_idx];
    follow_path_to(agent_pos, goal, grid, speed, state.waypoint_idx)
}

fn steer_chase(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    target_pos: Option<[f32; 3]>,
    grid: &NavGrid,
    speed: f32,
    stop_dist: f32,
) -> NavSteerOutput {
    let Some(target) = target_pos else {
        return NavSteerOutput::stopped(state.waypoint_idx, false);
    };
    if !target.iter().all(|v| v.is_finite()) {
        return NavSteerOutput::stopped(state.waypoint_idx, false);
    }

    let dist = horiz_dist(grid.space, agent_pos, target);
    let aggro = comp
        .aggro_range
        .map(|r| scrub_f32(r).0.max(0.0))
        .unwrap_or(f32::INFINITY);
    if dist > aggro {
        return NavSteerOutput::stopped(state.waypoint_idx, false);
    }
    if dist <= stop_dist {
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    }

    follow_path_to(agent_pos, target, grid, speed, state.waypoint_idx)
}

fn steer_flee(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    target_pos: Option<[f32; 3]>,
    grid: &NavGrid,
    speed: f32,
    tick: u64,
) -> NavSteerOutput {
    let Some(target) = target_pos else {
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    };
    if !target.iter().all(|v| v.is_finite()) {
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    }

    let dist = horiz_dist(grid.space, agent_pos, target);
    let aggro = comp
        .aggro_range
        .map(|r| scrub_f32(r).0.max(0.0))
        .unwrap_or(12.0);
    if dist > aggro {
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    }

    let base_angle = if dist > 1e-4 {
        let (du, dv) = horiz_delta(grid.space, target, agent_pos);
        dv.atan2(du)
    } else {
        hash_angle(tick)
    };

    const DIST_TRIES: [f32; 3] = [6.0, 4.0, 2.5];
    const ANGLE_OFFSETS_DEG: [f32; 7] = [0.0, 35.0, -35.0, 70.0, -70.0, 105.0, -105.0];

    for &try_dist in &DIST_TRIES {
        for &deg in &ANGLE_OFFSETS_DEG {
            let ang = base_angle + deg.to_radians();
            let candidate = offset_world(grid.space, agent_pos, ang, try_dist);
            if let Some(cell) = grid.world_to_cell(candidate)
                && grid.is_walkable(cell)
            {
                let goal = grid.cell_to_world(cell);
                if horiz_dist(grid.space, target, goal) > dist + 0.25 {
                    let out = follow_path_to(agent_pos, goal, grid, speed, state.waypoint_idx);
                    if out.path_len > 0 {
                        return out;
                    }
                }
            }
        }
    }

    // Fallback: move directly away along base_angle if fleeing on an open or tiny patch.
    let step = offset_world(grid.space, agent_pos, base_angle, grid.cell_size.max(0.5));
    velocity_toward(grid.space, agent_pos, step, speed, state.waypoint_idx, 1)
}

fn steer_wander(
    agent_pos: [f32; 3],
    state: &mut NavAgentState,
    grid: &NavGrid,
    speed: f32,
    tick: u64,
) -> NavSteerOutput {
    if state.repath_cooldown == 0 {
        let u01 = hash_unit_f32(tick.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A);
        let drift = (u01 * 2.0 - 1.0) * 0.85;
        let current = scrub_f32(state.wander_angle).0;
        state.wander_angle = canonical_zero_f32(wrap_angle(current + drift));
        state.repath_cooldown = 30;
    } else {
        state.repath_cooldown = state.repath_cooldown.saturating_sub(1);
    }

    let lookahead = (grid.cell_size * 4.0).max(2.5);
    const OFFSETS: [f32; 6] = [0.0, 0.7, -0.7, 1.4, -1.4, std::f32::consts::PI];

    for &off in &OFFSETS {
        let ang = state.wander_angle + off;
        let candidate = offset_world(grid.space, agent_pos, ang, lookahead);
        if let Some(cell) = grid.world_to_cell(candidate)
            && grid.is_walkable(cell)
        {
            let goal = grid.cell_to_world(cell);
            let out = follow_path_to(agent_pos, goal, grid, speed, state.waypoint_idx);
            if out.path_len > 0 {
                if off != 0.0 {
                    state.wander_angle = canonical_zero_f32(wrap_angle(ang));
                }
                return out;
            }
        }
    }

    NavSteerOutput::stopped(state.waypoint_idx, false)
}

fn follow_path_to(
    agent_pos: [f32; 3],
    goal: [f32; 3],
    grid: &NavGrid,
    speed: f32,
    waypoint_idx: usize,
) -> NavSteerOutput {
    let path = find_path(grid, agent_pos, goal);
    if !path.found || path.waypoints.is_empty() {
        return NavSteerOutput::stopped(waypoint_idx, false);
    }

    let reach_thresh = (grid.cell_size * 0.25).max(0.05);
    let steer_target = path
        .waypoints
        .iter()
        .copied()
        .find(|&wp| horiz_dist(grid.space, agent_pos, wp) > reach_thresh)
        .unwrap_or(path.waypoints[path.waypoints.len() - 1]);

    velocity_toward(
        grid.space,
        agent_pos,
        steer_target,
        speed,
        waypoint_idx,
        path.waypoints.len(),
    )
}

fn velocity_toward(
    space: SceneSpace,
    from: [f32; 3],
    to: [f32; 3],
    speed: f32,
    waypoint_idx: usize,
    path_len: usize,
) -> NavSteerOutput {
    let (du, dv) = horiz_delta(space, from, to);
    let dist = (du * du + dv * dv).sqrt();
    if dist <= 1e-5 || !dist.is_finite() {
        return NavSteerOutput {
            velocity: [0.0, 0.0, 0.0],
            facing_yaw: None,
            waypoint_idx,
            path_len,
            arrived: true,
        };
    }

    let vu = canonical_zero_f32(scrub_f32(du / dist * speed).0);
    let vv = canonical_zero_f32(scrub_f32(dv / dist * speed).0);

    match space {
        SceneSpace::ThreeD => {
            let yaw = canonical_zero_f32((-vu).atan2(-vv));
            NavSteerOutput {
                velocity: [vu, 0.0, vv],
                facing_yaw: Some(yaw),
                waypoint_idx,
                path_len,
                arrived: false,
            }
        }
        SceneSpace::TwoD => NavSteerOutput {
            velocity: [vu, vv, 0.0],
            facing_yaw: None,
            waypoint_idx,
            path_len,
            arrived: false,
        },
    }
}

fn horiz_delta(space: SceneSpace, from: [f32; 3], to: [f32; 3]) -> (f32, f32) {
    match space {
        SceneSpace::ThreeD => (to[0] - from[0], to[2] - from[2]),
        SceneSpace::TwoD => (to[0] - from[0], to[1] - from[1]),
    }
}

fn horiz_dist(space: SceneSpace, a: [f32; 3], b: [f32; 3]) -> f32 {
    let (du, dv) = horiz_delta(space, a, b);
    (du * du + dv * dv).sqrt()
}

fn offset_world(space: SceneSpace, origin: [f32; 3], angle: f32, dist: f32) -> [f32; 3] {
    let du = angle.cos() * dist;
    let dv = angle.sin() * dist;
    match space {
        SceneSpace::ThreeD => [origin[0] + du, origin[1], origin[2] + dv],
        SceneSpace::TwoD => [origin[0] + du, origin[1] + dv, 0.0],
    }
}

fn wrap_angle(mut ang: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    while ang > std::f32::consts::PI {
        ang -= tau;
    }
    while ang < -std::f32::consts::PI {
        ang += tau;
    }
    ang
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn hash_unit_f32(seed: u64) -> f32 {
    let bits = splitmix64(seed) >> 40; // 24-bit mantissa precision
    bits as f32 / ((1u32 << 24) as f32)
}

fn hash_angle(tick: u64) -> f32 {
    hash_unit_f32(tick) * std::f32::consts::TAU - std::f32::consts::PI
}
