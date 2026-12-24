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
    #[serde(default)]
    pub cached_path: Vec<[f32; 3]>,
    #[serde(default)]
    pub waypoint_index: usize,
    #[serde(default)]
    pub cached_goal: Option<[f32; 3]>,
    #[serde(default)]
    pub repath_cooldown_ticks: u32,
    #[serde(default)]
    pub last_pos: [f32; 3],
    #[serde(default)]
    pub stuck_ticks: u32,
    #[serde(default)]
    pub cached_mode: Option<u8>,
}

const GOAL_SHIFT_THRESH_M: f32 = 0.75;
const REPATH_BASE_COOLDOWN_TICKS: u32 = 15;
const REPATH_STAGGER_RANGE: u32 = 8;
const STUCK_REPATH_TICKS: u32 = 20;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

#[cfg(test)]
thread_local! {
    static TEST_FIND_PATH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn run_find_path(grid: &NavGrid, from: [f32; 3], to: [f32; 3]) -> crate::astar::NavPathResult {
    #[cfg(test)]
    TEST_FIND_PATH_CALLS.with(|c| c.set(c.get() + 1));
    find_path(grid, from, to)
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

fn deterministic_agent_seed(comp: &NavAgentComponent, entity_id: Option<&str>) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    if let Some(id) = entity_id {
        h = fnv1a_update(h, id.as_bytes());
    }
    if let Some(ref target) = comp.target {
        h = fnv1a_update(h, target.as_bytes());
    }
    for wp in &comp.waypoints {
        for v in wp {
            h = fnv1a_update(h, &canonical_zero_f32(scrub_f32(*v).0).to_le_bytes());
        }
    }
    let mode_byte = match comp.mode {
        NavAgentMode::Idle => 0u8,
        NavAgentMode::Patrol => 1u8,
        NavAgentMode::Chase => 2u8,
        NavAgentMode::Flee => 3u8,
        NavAgentMode::Wander => 4u8,
    };
    fnv1a_update(h, &[mode_byte])
}

fn stagger_cooldown(seed: u64, tick: u64) -> u32 {
    let h = fnv1a_update(seed, &tick.to_le_bytes());
    REPATH_BASE_COOLDOWN_TICKS + (h as u32 % REPATH_STAGGER_RANGE)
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
    let seed = deterministic_agent_seed(comp, None);
    compute_agent_steering_with_seed(agent_pos, comp, state, target_pos, grid, tick, seed)
}

/// Computes deterministic steering velocity and facing yaw using an optional entity ID
/// to stagger repath cooldowns via deterministic FNV-1a hashing.
pub fn compute_agent_steering_with_id(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    target_pos: Option<[f32; 3]>,
    grid: &NavGrid,
    tick: u64,
    entity_id: Option<&str>,
) -> NavSteerOutput {
    let seed = deterministic_agent_seed(comp, entity_id);
    compute_agent_steering_with_seed(agent_pos, comp, state, target_pos, grid, tick, seed)
}

/// Computes deterministic steering velocity and facing yaw using an explicit deterministic seed
/// to stagger repath cooldowns across multiple agents.
pub fn compute_agent_steering_with_seed(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    target_pos: Option<[f32; 3]>,
    grid: &NavGrid,
    tick: u64,
    seed: u64,
) -> NavSteerOutput {
    if !agent_pos.iter().all(|v| v.is_finite()) {
        return NavSteerOutput::stopped(state.waypoint_idx, false);
    }
    let speed = scrub_f32(comp.speed).0.max(0.0);
    let stop_dist = scrub_f32(comp.stop_distance).0.max(0.05);
    if speed <= 1e-6 {
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    }

    let mode_byte = match comp.mode {
        NavAgentMode::Idle => 0u8,
        NavAgentMode::Patrol => 1u8,
        NavAgentMode::Chase => 2u8,
        NavAgentMode::Flee => 3u8,
        NavAgentMode::Wander => 4u8,
    };
    if state.cached_mode != Some(mode_byte) {
        state.cached_mode = Some(mode_byte);
        state.cached_path.clear();
        state.waypoint_index = 0;
        state.cached_goal = None;
        state.repath_cooldown_ticks = 0;
        state.stuck_ticks = 0;
    }

    match comp.mode {
        NavAgentMode::Idle => NavSteerOutput::stopped(state.waypoint_idx, true),
        NavAgentMode::Patrol => {
            steer_patrol(agent_pos, comp, state, grid, speed, stop_dist, tick, seed)
        }
        NavAgentMode::Chase => steer_chase(
            agent_pos, comp, state, target_pos, grid, speed, stop_dist, tick, seed,
        ),
        NavAgentMode::Flee => {
            steer_flee(agent_pos, comp, state, target_pos, grid, speed, tick, seed)
        }
        NavAgentMode::Wander => steer_wander(agent_pos, state, grid, speed, tick, seed),
    }
}

#[allow(clippy::too_many_arguments)]
fn steer_patrol(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    grid: &NavGrid,
    speed: f32,
    stop_dist: f32,
    tick: u64,
    seed: u64,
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

    let prev_wp_idx = state.waypoint_idx;
    for _ in 0..count {
        let wp = comp.waypoints[state.waypoint_idx];
        if horiz_dist(grid.space, agent_pos, wp) <= stop_dist {
            if state.waypoint_idx + 1 < count {
                state.waypoint_idx += 1;
            } else if comp.loop_patrol {
                state.waypoint_idx = 0;
            } else {
                state.cached_path.clear();
                state.waypoint_index = 0;
                state.cached_goal = None;
                state.stuck_ticks = 0;
                return NavSteerOutput::stopped(state.waypoint_idx, true);
            }
        } else {
            break;
        }
    }

    if state.waypoint_idx != prev_wp_idx {
        state.cached_path.clear();
        state.waypoint_index = 0;
        state.cached_goal = None;
        state.stuck_ticks = 0;
    }

    let goal = comp.waypoints[state.waypoint_idx];
    follow_path_to(agent_pos, goal, grid, speed, state, tick, seed)
}

#[allow(clippy::too_many_arguments)]
fn steer_chase(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    target_pos: Option<[f32; 3]>,
    grid: &NavGrid,
    speed: f32,
    stop_dist: f32,
    tick: u64,
    seed: u64,
) -> NavSteerOutput {
    let Some(target) = target_pos else {
        state.cached_path.clear();
        state.waypoint_index = 0;
        state.cached_goal = None;
        state.stuck_ticks = 0;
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
        state.cached_path.clear();
        state.waypoint_index = 0;
        state.cached_goal = None;
        state.stuck_ticks = 0;
        return NavSteerOutput::stopped(state.waypoint_idx, false);
    }
    if dist <= stop_dist {
        state.stuck_ticks = 0;
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    }

    follow_path_to(agent_pos, target, grid, speed, state, tick, seed)
}

#[allow(clippy::too_many_arguments)]
fn steer_flee(
    agent_pos: [f32; 3],
    comp: &NavAgentComponent,
    state: &mut NavAgentState,
    target_pos: Option<[f32; 3]>,
    grid: &NavGrid,
    speed: f32,
    tick: u64,
    seed: u64,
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
        state.cached_path.clear();
        state.waypoint_index = 0;
        state.cached_goal = None;
        state.stuck_ticks = 0;
        return NavSteerOutput::stopped(state.waypoint_idx, true);
    }

    if let Some(fg) = state.cached_goal
        && !state.cached_path.is_empty()
        && state.waypoint_index < state.cached_path.len()
        && state.repath_cooldown_ticks > 0
        && state.stuck_ticks <= STUCK_REPATH_TICKS
        && horiz_dist(grid.space, target, fg) > dist + 0.25
    {
        return follow_path_to(agent_pos, fg, grid, speed, state, tick, seed);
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
                    state.cached_path.clear();
                    state.waypoint_index = 0;
                    state.cached_goal = None;
                    let out = follow_path_to(agent_pos, goal, grid, speed, state, tick, seed);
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
    seed: u64,
) -> NavSteerOutput {
    let drifted = if state.repath_cooldown == 0 {
        let u01 = hash_unit_f32(tick.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A);
        let drift = (u01 * 2.0 - 1.0) * 0.85;
        let current = scrub_f32(state.wander_angle).0;
        state.wander_angle = canonical_zero_f32(wrap_angle(current + drift));
        state.repath_cooldown = 30;
        true
    } else {
        state.repath_cooldown = state.repath_cooldown.saturating_sub(1);
        false
    };

    if !drifted
        && !state.cached_path.is_empty()
        && state.waypoint_index < state.cached_path.len()
        && state.repath_cooldown_ticks > 0
        && state.stuck_ticks <= STUCK_REPATH_TICKS
        && let Some(wg) = state.cached_goal
        && horiz_dist(grid.space, agent_pos, wg) > (grid.cell_size * 0.25).max(0.05)
    {
        return follow_path_to(agent_pos, wg, grid, speed, state, tick, seed);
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
            state.cached_path.clear();
            state.waypoint_index = 0;
            state.cached_goal = None;
            let out = follow_path_to(agent_pos, goal, grid, speed, state, tick, seed);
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
    state: &mut NavAgentState,
    tick: u64,
    seed: u64,
) -> NavSteerOutput {
    state.repath_cooldown_ticks = state.repath_cooldown_ticks.saturating_sub(1);

    if state.cached_goal.is_some() {
        let min_move = (speed * 0.004).clamp(0.001, 0.01);
        if horiz_dist(grid.space, agent_pos, state.last_pos) < min_move {
            state.stuck_ticks = state.stuck_ticks.saturating_add(1);
        } else {
            state.stuck_ticks = 0;
        }
    } else {
        state.stuck_ticks = 0;
    }
    state.last_pos = agent_pos;

    let goal_shifted = state
        .cached_goal
        .is_none_or(|cg| horiz_dist(grid.space, cg, goal) > GOAL_SHIFT_THRESH_M);
    let stuck = state.stuck_ticks > STUCK_REPATH_TICKS;

    // Avoid re-running A* every tick when the same goal was already found unreachable.
    if state.cached_path.is_empty() && !goal_shifted && !stuck && state.repath_cooldown_ticks > 0 {
        return NavSteerOutput::stopped(state.waypoint_idx, false);
    }

    let cache_empty_or_exhausted =
        state.cached_path.is_empty() || state.waypoint_index >= state.cached_path.len();
    let needs_repath =
        cache_empty_or_exhausted || (goal_shifted && state.repath_cooldown_ticks == 0) || stuck;

    if needs_repath {
        let path = run_find_path(grid, agent_pos, goal);
        state.cached_goal = Some(goal);
        state.repath_cooldown_ticks = stagger_cooldown(seed, tick);
        state.stuck_ticks = 0;
        if !path.found || path.waypoints.is_empty() {
            state.cached_path.clear();
            state.waypoint_index = 0;
            return NavSteerOutput::stopped(state.waypoint_idx, false);
        }
        state.cached_path = path.waypoints;
        state.waypoint_index = 0;
    }

    let reach_thresh = (grid.cell_size * 0.25).max(0.05);
    while state.waypoint_index + 1 < state.cached_path.len()
        && horiz_dist(
            grid.space,
            agent_pos,
            state.cached_path[state.waypoint_index],
        ) <= reach_thresh
    {
        state.waypoint_index += 1;
    }

    let steer_target = if state.waypoint_index + 1 == state.cached_path.len()
        && horiz_dist(
            grid.space,
            agent_pos,
            state.cached_path[state.waypoint_index],
        ) <= reach_thresh
    {
        goal
    } else {
        state.cached_path[state.waypoint_index]
    };

    velocity_toward(
        grid.space,
        agent_pos,
        steer_target,
        speed,
        state.waypoint_idx,
        state.cached_path.len(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::NavObstacle;
    use zulvox_contract::Bounds3;

    #[test]
    fn cached_pathing_reaches_static_and_moving_targets_with_minimal_repaths() {
        let bounds = Bounds3 {
            min: [-12.0, -1.0, -12.0],
            max: [12.0, 4.0, 12.0],
        };
        let obstacles = [NavObstacle::new([-0.5, 0.0, -4.0], [0.5, 3.0, 4.0])];
        let grid = NavGrid::build(
            SceneSpace::ThreeD,
            &bounds,
            0.5,
            0.35,
            &obstacles,
            None,
            45.0,
        );

        // 1. Static target around a wall: should call find_path only once!
        let chase = NavAgentComponent {
            mode: NavAgentMode::Chase,
            speed: 5.0,
            radius: 0.35,
            target: Some("player".to_string()),
            waypoints: Vec::new(),
            aggro_range: Some(30.0),
            stop_distance: 0.4,
            loop_patrol: false,
        };
        let mut state = NavAgentState::default();
        let mut pos = [-5.0, 0.0, 0.0];
        let static_target = [5.0, 0.0, 0.0];
        let dt = 1.0 / 60.0;

        TEST_FIND_PATH_CALLS.with(|c| c.set(0));
        let mut arrived = false;
        for tick in 0..300 {
            let out = compute_agent_steering_with_id(
                pos,
                &chase,
                &mut state,
                Some(static_target),
                &grid,
                tick,
                Some("enemy_1"),
            );
            if out.arrived {
                arrived = true;
                break;
            }
            pos[0] += out.velocity[0] * dt;
            pos[2] += out.velocity[2] * dt;
        }
        let static_calls = TEST_FIND_PATH_CALLS.with(|c| c.get());
        assert!(
            arrived,
            "agent should reach static target around wall, pos={pos:?}"
        );
        assert!(
            static_calls <= 2,
            "expected <= 2 find_path calls for static target, got {static_calls}"
        );

        // 2. Moving target: cooldown throttles find_path calls dramatically across 120 ticks.
        let mut mstate = NavAgentState::default();
        let mut mpos = [-6.0, 0.0, -3.0];
        let mut mtarget = [4.0, 0.0, -3.0];
        TEST_FIND_PATH_CALLS.with(|c| c.set(0));
        for tick in 0..120 {
            mtarget[2] = -3.0 + (tick as f32) * 0.06; // moves > 7.2m total
            let out = compute_agent_steering_with_id(
                mpos,
                &chase,
                &mut mstate,
                Some(mtarget),
                &grid,
                tick,
                Some("enemy_2"),
            );
            mpos[0] += out.velocity[0] * dt;
            mpos[2] += out.velocity[2] * dt;
        }
        let moving_calls = TEST_FIND_PATH_CALLS.with(|c| c.get());
        assert!(
            moving_calls <= 10,
            "expected <= 10 find_path calls over 120 ticks for moving target, got {moving_calls}"
        );
        assert!(
            mpos[0] > -2.0 && mpos[2] > -2.5,
            "agent should have progressed toward moving target, got {mpos:?}"
        );
    }

    #[test]
    fn nav_agent_state_serde_roundtrip_and_legacy_compat() {
        let state = NavAgentState {
            waypoint_idx: 2,
            wander_angle: 1.25,
            repath_cooldown: 12,
            cached_path: vec![[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]],
            waypoint_index: 1,
            cached_goal: Some([3.0, 0.0, 4.0]),
            repath_cooldown_ticks: 9,
            last_pos: [1.5, 0.0, 2.5],
            stuck_ticks: 3,
            cached_mode: Some(2),
        };
        let json = serde_json::to_string(&state).unwrap();
        let decoded: NavAgentState = serde_json::from_str(&json).unwrap();
        assert_eq!(state, decoded);
        assert_eq!(json, serde_json::to_string(&decoded).unwrap());

        // Legacy snapshot JSON without cached path fields must deserialize cleanly.
        let legacy_json = r#"{"waypointIdx":1,"wanderAngle":0.5,"repathCooldown":4}"#;
        let legacy: NavAgentState = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy.waypoint_idx, 1);
        assert_eq!(legacy.wander_angle, 0.5);
        assert_eq!(legacy.repath_cooldown, 4);
        assert!(legacy.cached_path.is_empty());
        assert_eq!(legacy.waypoint_index, 0);
        assert_eq!(legacy.cached_goal, None);
        assert_eq!(legacy.repath_cooldown_ticks, 0);
        assert_eq!(legacy.last_pos, [0.0, 0.0, 0.0]);
        assert_eq!(legacy.stuck_ticks, 0);
    }
}
