//! Automated headless playtesting runner (`critic.play`) for Zulvox (Milestone 4).
//!
//! Deterministically drives a controllable player entity toward ordered scene goals,
//! detouring to collect `"key"` / `"pickup"` entities when blocked or stalled, running
//! short lateral-strafe / jump unstuck maneuvers when wedged, and emitting canonical
//! `playtest-*` critic findings when goals are unreachable or runtime errors occur.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    ColliderShape, Component, ControllerKind, RigidBodyKind, RuleSeverity, SceneKind,
};
use zulvox_critic::Finding;
use zulvox_sim::{InputCommand, StateDigest, World};

pub mod feel;
pub mod selftest;
pub use feel::{FeelReport, measure_character_feel};
pub use selftest::{
    ActionStep, AxisStep, FramesStep, SelfTestExpect, SelfTestReport, SelfTestScenario,
    SelfTestStep, TeleportStep, WaitEventStep, execute_self_test, load_scenario,
    seed_world_from_scenario,
};

const DEFAULT_MAX_TICKS: u64 = 900;
const DEFAULT_MAX_STUCK_TICKS: u64 = 45;
const DEFAULT_STEP_CHUNK: u64 = 1;
const SMOKE_TICK_CAP: u64 = 60;
const PICKUP_COLLECT_RADIUS: f32 = 1.2;
const FELL_OUT_MARGIN: f32 = 2.0;
const PROGRESS_EPS: f32 = 0.02;
const UNSTUCK_RECOVERY_EPS: f32 = 0.15;
const STRAFE_DURATION_TICKS: u64 = 20;
const JUMP_PUSH_DURATION_TICKS: u64 = 18;

/// Configuration for a headless automated playtest run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaytestConfig {
    pub max_ticks: u64,
    pub max_stuck_ticks: u64,
    pub step_chunk: u64,
    pub allow_detours: bool,
}

impl Default for PlaytestConfig {
    fn default() -> Self {
        Self {
            max_ticks: DEFAULT_MAX_TICKS,
            max_stuck_ticks: DEFAULT_MAX_STUCK_TICKS,
            step_chunk: DEFAULT_STEP_CHUNK,
            allow_detours: true,
        }
    }
}

/// Deterministic summary produced by [`run_playtest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaytestReport {
    pub ok: bool,
    pub ticks: u64,
    pub tick_rate: u32,
    pub goals_reached: Vec<String>,
    pub goals_total: usize,
    pub pickups_visited: Vec<String>,
    pub stuck_events: usize,
    pub nonfinite_scrubbed: u64,
    pub script_errors: usize,
    pub findings: Vec<Finding>,
    pub digest: StateDigest,
    pub trace: Vec<String>,
}

#[derive(Debug, Clone)]
struct GoalTarget {
    order: u32,
    goal_id: String,
    entity_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnstuckPhase {
    None,
    StrafePositive,
    StrafeNegative,
    JumpPush,
}

struct NavState {
    target_key: String,
    best_dist: f32,
    stall_ticks: u64,
    unstuck_phase: UnstuckPhase,
    unstuck_ticks: u64,
    waypoints: Vec<[f32; 3]>,
    repath_cooldown: u64,
    wp_best_dist: f32,
}

impl NavState {
    fn new() -> Self {
        Self {
            target_key: String::new(),
            best_dist: f32::INFINITY,
            stall_ticks: 0,
            unstuck_phase: UnstuckPhase::None,
            unstuck_ticks: 0,
            waypoints: Vec::new(),
            repath_cooldown: 0,
            wp_best_dist: f32::INFINITY,
        }
    }

    fn reset(&mut self) {
        self.target_key.clear();
        self.best_dist = f32::INFINITY;
        self.stall_ticks = 0;
        self.unstuck_phase = UnstuckPhase::None;
        self.unstuck_ticks = 0;
        self.waypoints.clear();
        self.repath_cooldown = 0;
        self.wp_best_dist = f32::INFINITY;
    }

    fn sync_target(&mut self, key: &str, dist: f32) {
        if self.target_key != key {
            self.target_key = key.to_string();
            self.best_dist = dist;
            self.stall_ticks = 0;
            self.unstuck_phase = UnstuckPhase::None;
            self.unstuck_ticks = 0;
            self.waypoints.clear();
            self.repath_cooldown = 0;
            self.wp_best_dist = f32::INFINITY;
        }
    }
}

fn make_finding(
    code: &str,
    message: String,
    entity_id: Option<String>,
    path: Option<String>,
) -> Finding {
    let rule = zulvox_contract::find_rule(code);
    Finding {
        code: code.to_string(),
        severity: rule.map(|r| r.severity).unwrap_or(RuleSeverity::Error),
        message,
        entity_id,
        path,
        remediation: rule.map(|r| r.remediation.to_string()).unwrap_or_default(),
    }
}

fn find_player(world: &World) -> Option<(String, ControllerKind)> {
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
                Some(Component::Controller(ctrl)) if ctrl.player_index.unwrap_or(0) == 0 => {
                    Some((id.clone(), ctrl.kind))
                }
                _ => None,
            }
        })
        .or_else(|| {
            world.entities.iter().find_map(|(id, ent)| {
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
                    Some(Component::Controller(ctrl)) => Some((id.clone(), ctrl.kind)),
                    _ => None,
                }
            })
        })
        .or_else(|| {
            world.entities.iter().find_map(|(id, ent)| {
                if !ent.alive || ent.components.contains_key("navAgent") {
                    return None;
                }
                match ent.components.get("controller") {
                    Some(Component::Controller(ctrl)) => Some((id.clone(), ctrl.kind)),
                    _ => None,
                }
            })
        })
}

fn player_nav_radius(world: &World, player_id: &str) -> f32 {
    let Some(ent) = world.entities.get(player_id) else {
        return 0.4;
    };
    let Some(Component::Collider(col)) = ent.components.get("collider") else {
        return 0.4;
    };
    let sx = ent.transform.scale[0].abs().max(0.001);
    let sy = ent.transform.scale[1].abs().max(0.001);
    let sz = ent.transform.scale[2].abs().max(0.001);
    let raw = match col.shape {
        ColliderShape::Circle2d => col.radius.unwrap_or(0.4) * sx.max(sy),
        ColliderShape::Sphere | ColliderShape::Capsule | ColliderShape::Cylinder => {
            col.radius.unwrap_or(0.4) * sx.max(sz)
        }
        ColliderShape::Rect2d => {
            let s = col.size.unwrap_or([0.8, 0.8, 0.8]);
            0.5 * (s[0] * sx).min(s[1] * sy)
        }
        ColliderShape::Box => {
            let s = col.size.unwrap_or([0.8, 0.8, 0.8]);
            0.5 * (s[0] * sx).min(s[2] * sz)
        }
        _ => 0.4,
    };
    raw.clamp(0.15, 0.5)
}

fn horiz_dist_for_nav(from: [f32; 3], to: [f32; 3], kind: ControllerKind) -> f32 {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    match kind {
        ControllerKind::Character3d => dx.hypot(dz),
        ControllerKind::Topdown2d | ControllerKind::Character2d => dx.hypot(dy),
    }
}

fn collect_goals(world: &World) -> Vec<GoalTarget> {
    let mut goals: Vec<GoalTarget> = world
        .entities
        .iter()
        .filter_map(|(id, ent)| match ent.components.get("goal") {
            Some(Component::Goal(g)) => Some(GoalTarget {
                order: g.order.unwrap_or(u32::MAX),
                goal_id: g.id.clone(),
                entity_id: id.clone(),
            }),
            _ => None,
        })
        .collect();
    goals.sort_by(|a, b| {
        a.order
            .cmp(&b.order)
            .then_with(|| a.goal_id.cmp(&b.goal_id))
            .then_with(|| a.entity_id.cmp(&b.entity_id))
    });
    goals
}

fn distance_for_kind(from: [f32; 3], to: [f32; 3], kind: ControllerKind) -> f32 {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    match kind {
        ControllerKind::Character3d => (dx * dx + dy * dy + dz * dz).sqrt(),
        ControllerKind::Character2d | ControllerKind::Topdown2d => (dx * dx + dy * dy).sqrt(),
    }
}

fn is_pickup_available(world: &World, id: &str, visited: &BTreeSet<String>) -> bool {
    if visited.contains(id) {
        return false;
    }
    let Some(ent) = world.entities.get(id) else {
        return false;
    };
    ent.alive
        && ent.visible
        && ent.collider_enabled
        && ent.tags.iter().any(|t| t == "key" || t == "pickup")
}

fn find_nearest_pickup(
    world: &World,
    player_pos: [f32; 3],
    kind: ControllerKind,
    visited: &BTreeSet<String>,
) -> Option<String> {
    let mut best: Option<(f32, &str)> = None;
    for (id, ent) in &world.entities {
        if !is_pickup_available(world, id, visited) {
            continue;
        }
        let dist = distance_for_kind(player_pos, ent.transform.position, kind);
        let replace = match best {
            None => true,
            Some((best_d, best_id)) => {
                let ord = dist.total_cmp(&best_d);
                ord.is_lt() || (ord.is_eq() && id.as_str() < best_id)
            }
        };
        if replace {
            best = Some((dist, id.as_str()));
        }
    }
    best.map(|(_, id)| id.to_string())
}

fn is_blocker_entity(world: &World, id: &str) -> bool {
    let Some(ent) = world.entities.get(id) else {
        return false;
    };
    if !ent.alive || !ent.collider_enabled {
        return false;
    }
    if ent.tags.iter().any(|t| t == "door") {
        return true;
    }
    if ent.tags.iter().any(|t| t == "ground" || t == "floor") {
        return false;
    }
    matches!(
        ent.components.get("rigidbody"),
        Some(Component::RigidBody(rb)) if rb.kind == RigidBodyKind::Static
    )
}

fn ray_hits_blocker(
    world: &World,
    player_id: &str,
    player_pos: [f32; 3],
    target_id: &str,
    target_pos: [f32; 3],
) -> Option<String> {
    let dir = [
        target_pos[0] - player_pos[0],
        target_pos[1] - player_pos[1],
        target_pos[2] - player_pos[2],
    ];
    let dist = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if dist <= 1e-4 || !dist.is_finite() {
        return None;
    }
    let hit = world.raycast(player_pos, dir, dist, Some(player_id))?;
    if hit.is_sensor
        || hit.entity_id == player_id
        || hit.entity_id == target_id
        || hit.distance + 0.25 >= dist
        || hit.normal[1].abs() > 0.85
    {
        return None;
    }
    if is_blocker_entity(world, &hit.entity_id) {
        Some(hit.entity_id)
    } else {
        None
    }
}

fn steer_input(
    kind: ControllerKind,
    player_pos: [f32; 3],
    prev_player_pos: [f32; 3],
    target_pos: [f32; 3],
    stall_ticks: u64,
    phase: UnstuckPhase,
) -> ([f32; 2], bool) {
    let dx = target_pos[0] - player_pos[0];
    let dy = target_pos[1] - player_pos[1];
    let dz = target_pos[2] - player_pos[2];

    match kind {
        ControllerKind::Character3d => {
            let len = (dx * dx + dz * dz).sqrt();
            let (nx, nz) = if len > 1e-4 {
                (dx / len, dz / len)
            } else {
                (0.0, 0.0)
            };
            match phase {
                UnstuckPhase::None => ([nx, -nz], false),
                UnstuckPhase::StrafePositive => ([-nz, -nx], true),
                UnstuckPhase::StrafeNegative => ([nz, nx], false),
                UnstuckPhase::JumpPush => ([nx, -nz], true),
            }
        }
        ControllerKind::Character2d => {
            let sx = if dx.abs() > 1e-4 { dx.signum() } else { 0.0 };
            let stalled_horiz = (player_pos[0] - prev_player_pos[0]).abs() < 1e-3;
            let periodic_jump = stalled_horiz && stall_ticks >= 10 && stall_ticks % 20 == 10;
            match phase {
                UnstuckPhase::None => ([sx, 0.0], periodic_jump),
                UnstuckPhase::StrafePositive => ([sx, 0.0], true),
                UnstuckPhase::StrafeNegative => ([-sx, 0.0], false),
                UnstuckPhase::JumpPush => ([sx, 0.0], true),
            }
        }
        ControllerKind::Topdown2d => {
            let len = (dx * dx + dy * dy).sqrt();
            let (nx, ny) = if len > 1e-4 {
                (dx / len, dy / len)
            } else {
                (0.0, 0.0)
            };
            match phase {
                UnstuckPhase::None => ([nx, ny], false),
                UnstuckPhase::StrafePositive => ([-ny, nx], false),
                UnstuckPhase::StrafeNegative => ([ny, -nx], false),
                UnstuckPhase::JumpPush => ([nx, ny], false),
            }
        }
    }
}

fn check_fell_out(world: &World, player_pos: [f32; 3]) -> bool {
    world
        .scene
        .meta
        .bounds
        .is_some_and(|bounds| player_pos[1] < bounds.min[1] - FELL_OUT_MARGIN)
}

fn finalize_report(
    world: &World,
    elapsed_ticks: u64,
    goals_total: usize,
    visited_pickups: BTreeSet<String>,
    stuck_events: usize,
    mut findings: Vec<Finding>,
    trace: Vec<String>,
) -> PlaytestReport {
    let script_errors = world.script_errors.len();
    if script_errors > 0 {
        let first_msg = world
            .script_errors
            .front()
            .map(|e| format!("{}: {}", e.module, e.message))
            .unwrap_or_else(|| "unknown script error".to_string());
        findings.push(make_finding(
            "playtest-script-error",
            format!(
                "{script_errors} script error(s) occurred during playtest (first: {first_msg})"
            ),
            world
                .script_errors
                .front()
                .and_then(|e| e.entity_id.clone()),
            world.script_errors.front().map(|e| e.module.clone()),
        ));
    }

    let nonfinite_scrubbed = world.nonfinite_scrubbed;
    let goals_reached: Vec<String> = world.goals_reached.iter().cloned().collect();
    let has_error = findings.iter().any(|f| f.severity == RuleSeverity::Error);
    let ok = !has_error
        && world.goals_reached.len() >= goals_total
        && script_errors == 0
        && nonfinite_scrubbed == 0;

    PlaytestReport {
        ok,
        ticks: elapsed_ticks,
        tick_rate: world.clock.tick_rate,
        goals_reached,
        goals_total,
        pickups_visited: visited_pickups.into_iter().collect(),
        stuck_events,
        nonfinite_scrubbed,
        script_errors,
        findings,
        digest: world.digest(),
        trace,
    }
}

/// Runs a deterministic headless playtest against `world`.
///
/// The runner steers the first alive entity carrying a `"controller"` component
/// toward all `"goal"` entities ordered by `(order.unwrap_or(u32::MAX), id)`.
/// When blocked or stalled, it detours to the nearest unvisited alive visible
/// `"key"` / `"pickup"` entity if `cfg.allow_detours` is enabled, then falls back
/// to short lateral-strafe and jump maneuvers before reporting a soft-lock.
pub fn run_playtest(world: &mut World, cfg: &PlaytestConfig) -> PlaytestReport {
    let goals = collect_goals(world);
    let goals_total = goals.len();
    let mut visited_pickups = BTreeSet::new();
    let mut findings = Vec::new();
    let mut trace = Vec::new();
    let mut stuck_events = 0usize;

    let Some((player_id, ctrl_kind)) = find_player(world) else {
        if world.scene.meta.scene_kind != SceneKind::Gameplay {
            let smoke_limit = cfg.max_ticks.min(SMOKE_TICK_CAP);
            let mut elapsed = 0u64;
            while elapsed < smoke_limit {
                world.step_tick();
                elapsed += 1;
            }
            trace.push(format!(
                "smoke: non-gameplay sceneKind ({:?}) ran {elapsed} tick(s) without player",
                world.scene.meta.scene_kind
            ));
            return finalize_report(
                world,
                elapsed,
                goals_total,
                visited_pickups,
                stuck_events,
                findings,
                trace,
            );
        }
        findings.push(make_finding(
            "playtest-no-player",
            "no alive entity with a `controller` component was found".to_string(),
            None,
            Some("entities".to_string()),
        ));
        trace.push("abort: no controllable player entity".to_string());
        return finalize_report(
            world,
            0,
            goals_total,
            visited_pickups,
            stuck_events,
            findings,
            trace,
        );
    };

    let step_chunk = cfg.step_chunk.max(1);
    let mut elapsed = 0u64;
    let mut fell_out = false;

    if goals_total == 0 {
        let smoke_limit = cfg.max_ticks.min(SMOKE_TICK_CAP);
        while elapsed < smoke_limit {
            let chunk = step_chunk.min(smoke_limit - elapsed);
            for _ in 0..chunk {
                world.step_tick();
                elapsed += 1;
                let Some(player) = world.entities.get(&player_id) else {
                    break;
                };
                if !player.alive {
                    break;
                }
                if check_fell_out(world, player.transform.position) {
                    fell_out = true;
                    trace.push(format!(
                        "tick {}: player '{player_id}' fell below bounds",
                        world.clock.tick
                    ));
                    break;
                }
            }
            if fell_out || !world.entities.get(&player_id).is_some_and(|e| e.alive) {
                break;
            }
        }
        trace.push(format!("smoke: ran {elapsed} tick(s) with 0 goals"));
        if fell_out {
            findings.push(make_finding(
                "playtest-fell-out",
                format!("player '{player_id}' fell below meta.bounds.min[1] - {FELL_OUT_MARGIN}"),
                Some(player_id),
                Some("meta.bounds".to_string()),
            ));
        }
        return finalize_report(
            world,
            elapsed,
            goals_total,
            visited_pickups,
            stuck_events,
            findings,
            trace,
        );
    }

    let mut given_up_goals = BTreeSet::new();
    let mut active_detour: Option<String> = None;
    let mut nav = NavState::new();
    let mut prev_player_pos = world
        .entities
        .get(&player_id)
        .map(|e| e.transform.position)
        .unwrap_or([0.0; 3]);

    while elapsed < cfg.max_ticks {
        let Some(player_pos) = world
            .entities
            .get(&player_id)
            .filter(|e| e.alive)
            .map(|e| e.transform.position)
        else {
            trace.push(format!(
                "tick {}: player '{player_id}' is no longer alive",
                world.clock.tick
            ));
            break;
        };

        if check_fell_out(world, player_pos) {
            fell_out = true;
            trace.push(format!(
                "tick {}: player '{player_id}' fell below bounds at y={:.2}",
                world.clock.tick, player_pos[1]
            ));
            break;
        }

        if goals
            .iter()
            .all(|g| world.goals_reached.contains(&g.goal_id))
        {
            trace.push(format!(
                "tick {}: reached all {goals_total} goal(s)",
                world.clock.tick
            ));
            break;
        }

        let Some(active_goal) = goals
            .iter()
            .find(|g| {
                !world.goals_reached.contains(&g.goal_id) && !given_up_goals.contains(&g.goal_id)
            })
            .cloned()
        else {
            trace.push(format!(
                "tick {}: no remaining reachable goals",
                world.clock.tick
            ));
            break;
        };

        // Mark any active detour pickup as visited once collected or within pickup radius.
        if let Some(pid) = active_detour.clone() {
            let collected = match world.entities.get(&pid) {
                None => true,
                Some(ent) => {
                    !ent.alive
                        || !ent.visible
                        || !ent.collider_enabled
                        || distance_for_kind(player_pos, ent.transform.position, ctrl_kind)
                            < PICKUP_COLLECT_RADIUS
                }
            };
            if collected {
                visited_pickups.insert(pid.clone());
                trace.push(format!("tick {}: visited pickup '{pid}'", world.clock.tick));
                active_detour = None;
                nav.reset();
            }
        }

        // Also record opportunistic collection of pickups the player passes directly through.
        let passed_pickups: Vec<String> = world
            .entities
            .iter()
            .filter_map(|(id, ent)| {
                if !is_pickup_available(world, id, &visited_pickups) {
                    return None;
                }
                if distance_for_kind(player_pos, ent.transform.position, ctrl_kind)
                    < PICKUP_COLLECT_RADIUS
                {
                    Some(id.clone())
                } else {
                    None
                }
            })
            .collect();
        for pid in passed_pickups {
            visited_pickups.insert(pid.clone());
            trace.push(format!(
                "tick {}: collected nearby pickup '{pid}'",
                world.clock.tick
            ));
            if active_detour.as_deref() == Some(pid.as_str()) {
                active_detour = None;
                nav.reset();
            }
        }

        // If heading straight for the goal and a blocking collider stands in the way, detour.
        let mut line_blocked = false;
        if active_detour.is_none()
            && nav.unstuck_phase == UnstuckPhase::None
            && let Some(goal_ent) = world.entities.get(&active_goal.entity_id)
            && let Some(blocker_id) = ray_hits_blocker(
                world,
                &player_id,
                player_pos,
                &active_goal.entity_id,
                goal_ent.transform.position,
            )
        {
            line_blocked = true;
            if cfg.allow_detours
                && let Some(pickup_id) =
                    find_nearest_pickup(world, player_pos, ctrl_kind, &visited_pickups)
            {
                trace.push(format!(
                    "tick {}: blocker '{blocker_id}' on path to goal '{}', detouring to '{pickup_id}'",
                    world.clock.tick, active_goal.goal_id
                ));
                active_detour = Some(pickup_id);
                nav.reset();
                line_blocked = false;
            }
        }

        let (target_key, target_pos) = if let Some(ref pid) = active_detour {
            let Some(pos) = world.entities.get(pid).map(|e| e.transform.position) else {
                visited_pickups.insert(pid.clone());
                active_detour = None;
                nav.reset();
                continue;
            };
            (format!("pickup:{pid}"), pos)
        } else {
            let Some(pos) = world
                .entities
                .get(&active_goal.entity_id)
                .filter(|e| e.alive)
                .map(|e| e.transform.position)
            else {
                given_up_goals.insert(active_goal.goal_id.clone());
                trace.push(format!(
                    "tick {}: goal '{}' entity '{}' is not alive",
                    world.clock.tick, active_goal.goal_id, active_goal.entity_id
                ));
                nav.reset();
                continue;
            };
            (format!("goal:{}", active_goal.goal_id), pos)
        };

        let dist = distance_for_kind(player_pos, target_pos, ctrl_kind);
        nav.sync_target(&target_key, dist);

        // Use A* navigation around walls/cliffs for topdown2d and 3d when blocked or stalled.
        let use_astar = matches!(
            ctrl_kind,
            ControllerKind::Topdown2d | ControllerKind::Character3d
        ) && nav.unstuck_phase == UnstuckPhase::None;
        if use_astar {
            while let Some(&wp) = nav.waypoints.first() {
                if horiz_dist_for_nav(player_pos, wp, ctrl_kind) <= 0.6 {
                    nav.waypoints.remove(0);
                    nav.wp_best_dist = f32::INFINITY;
                } else {
                    break;
                }
            }
            let pickup_blocked = active_detour.is_some()
                && ray_hits_blocker(
                    world,
                    &player_id,
                    player_pos,
                    active_detour.as_deref().unwrap_or(""),
                    target_pos,
                )
                .is_some();
            nav.repath_cooldown = nav.repath_cooldown.saturating_sub(1);
            let need_path = (line_blocked || pickup_blocked || nav.stall_ticks >= 15)
                && nav.waypoints.is_empty();
            if need_path && nav.repath_cooldown == 0 {
                let rad = player_nav_radius(world, &player_id);
                let path = world.find_nav_path(player_pos, target_pos, rad);
                nav.repath_cooldown = 20;
                if path.found && !path.waypoints.is_empty() {
                    nav.waypoints = path.waypoints;
                    nav.wp_best_dist = nav
                        .waypoints
                        .first()
                        .map(|&wp| horiz_dist_for_nav(player_pos, wp, ctrl_kind))
                        .unwrap_or(f32::INFINITY);
                    nav.stall_ticks = 0;
                    trace.push(format!(
                        "tick {}: A* planned {} waypoint(s) to '{target_key}'",
                        world.clock.tick,
                        nav.waypoints.len()
                    ));
                }
            }
        }
        let steer_target = if use_astar {
            nav.waypoints.first().copied().unwrap_or(target_pos)
        } else {
            target_pos
        };

        // Handle stalls: detour if a pickup remains, else run bounded unstuck maneuvers.
        if nav.unstuck_phase == UnstuckPhase::None && nav.stall_ticks >= cfg.max_stuck_ticks {
            if active_detour.is_none()
                && cfg.allow_detours
                && let Some(pickup_id) =
                    find_nearest_pickup(world, player_pos, ctrl_kind, &visited_pickups)
            {
                trace.push(format!(
                    "tick {}: stalled seeking goal '{}', detouring to '{pickup_id}'",
                    world.clock.tick, active_goal.goal_id
                ));
                active_detour = Some(pickup_id);
                nav.reset();
                continue;
            }
            if let Some(pid) = active_detour.take() {
                visited_pickups.insert(pid.clone());
                stuck_events += 1;
                trace.push(format!(
                    "tick {}: stalled detouring to pickup '{pid}', resuming goal '{}'",
                    world.clock.tick, active_goal.goal_id
                ));
                nav.reset();
                continue;
            }
            nav.unstuck_phase = UnstuckPhase::StrafePositive;
            nav.unstuck_ticks = STRAFE_DURATION_TICKS;
            nav.waypoints.clear();
            trace.push(format!(
                "tick {}: stalled seeking goal '{}', trying strafe+ maneuver",
                world.clock.tick, active_goal.goal_id
            ));
        }

        let (move_axis, want_jump) = steer_input(
            ctrl_kind,
            player_pos,
            prev_player_pos,
            steer_target,
            nav.stall_ticks,
            nav.unstuck_phase,
        );
        let chunk = step_chunk.min(cfg.max_ticks - elapsed);

        world.apply_input(InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some(move_axis),
            frames: Some(chunk),
        });
        world.apply_input(InputCommand {
            action: "jump".to_string(),
            pressed: Some(want_jump),
            axis: None,
            frames: if want_jump { Some(1) } else { None },
        });

        let goal_id_before = active_goal.goal_id.clone();
        let mut advance_phase = false;
        let mut break_outer = false;

        for _ in 0..chunk {
            prev_player_pos = world
                .entities
                .get(&player_id)
                .map(|e| e.transform.position)
                .unwrap_or(prev_player_pos);
            world.step_tick();
            elapsed += 1;

            let Some(new_pos) = world
                .entities
                .get(&player_id)
                .filter(|e| e.alive)
                .map(|e| e.transform.position)
            else {
                break_outer = true;
                break;
            };

            if check_fell_out(world, new_pos) {
                fell_out = true;
                trace.push(format!(
                    "tick {}: player '{player_id}' fell below bounds at y={:.2}",
                    world.clock.tick, new_pos[1]
                ));
                break_outer = true;
                break;
            }

            if active_detour.is_none() && world.goals_reached.contains(&goal_id_before) {
                trace.push(format!(
                    "tick {}: reached goal '{goal_id_before}'",
                    world.clock.tick
                ));
                nav.reset();
                break;
            }

            if let Some(ref pid) = active_detour {
                let collected = match world.entities.get(pid) {
                    None => true,
                    Some(ent) => {
                        !ent.alive
                            || !ent.visible
                            || !ent.collider_enabled
                            || distance_for_kind(new_pos, ent.transform.position, ctrl_kind)
                                < PICKUP_COLLECT_RADIUS
                    }
                };
                if collected {
                    break;
                }
            }

            let new_dist = distance_for_kind(new_pos, target_pos, ctrl_kind);
            if nav.unstuck_phase == UnstuckPhase::None {
                if use_astar && let Some(&wp) = nav.waypoints.first() {
                    let wp_dist = horiz_dist_for_nav(new_pos, wp, ctrl_kind);
                    if wp_dist + PROGRESS_EPS < nav.wp_best_dist {
                        nav.wp_best_dist = wp_dist;
                        nav.stall_ticks = 0;
                    } else {
                        nav.stall_ticks += 1;
                    }
                    if new_dist + PROGRESS_EPS < nav.best_dist {
                        nav.best_dist = new_dist;
                    }
                } else if new_dist + PROGRESS_EPS < nav.best_dist {
                    nav.best_dist = new_dist;
                    nav.stall_ticks = 0;
                } else {
                    nav.stall_ticks += 1;
                }
            } else if new_dist + UNSTUCK_RECOVERY_EPS < nav.best_dist {
                nav.best_dist = new_dist;
                nav.stall_ticks = 0;
                nav.unstuck_phase = UnstuckPhase::None;
                nav.unstuck_ticks = 0;
                break;
            } else {
                nav.unstuck_ticks = nav.unstuck_ticks.saturating_sub(1);
                if nav.unstuck_ticks == 0 {
                    advance_phase = true;
                    break;
                }
            }
        }

        if break_outer {
            break;
        }

        if advance_phase {
            match nav.unstuck_phase {
                UnstuckPhase::StrafePositive => {
                    nav.unstuck_phase = UnstuckPhase::StrafeNegative;
                    nav.unstuck_ticks = STRAFE_DURATION_TICKS;
                    trace.push(format!(
                        "tick {}: trying strafe- maneuver for goal '{}'",
                        world.clock.tick, active_goal.goal_id
                    ));
                }
                UnstuckPhase::StrafeNegative => {
                    nav.unstuck_phase = UnstuckPhase::JumpPush;
                    nav.unstuck_ticks = JUMP_PUSH_DURATION_TICKS;
                    trace.push(format!(
                        "tick {}: trying jump+push maneuver for goal '{}'",
                        world.clock.tick, active_goal.goal_id
                    ));
                }
                UnstuckPhase::JumpPush => {
                    stuck_events += 1;
                    given_up_goals.insert(active_goal.goal_id.clone());
                    trace.push(format!(
                        "tick {}: soft-locked on goal '{}', giving up",
                        world.clock.tick, active_goal.goal_id
                    ));
                    nav.reset();
                }
                UnstuckPhase::None => {}
            }
        }
    }

    if fell_out {
        findings.push(make_finding(
            "playtest-fell-out",
            format!("player '{player_id}' fell below meta.bounds.min[1] - {FELL_OUT_MARGIN}"),
            Some(player_id.clone()),
            Some("meta.bounds".to_string()),
        ));
    }

    let unreached: Vec<&GoalTarget> = goals
        .iter()
        .filter(|g| !world.goals_reached.contains(&g.goal_id))
        .collect();
    if !unreached.is_empty() {
        if stuck_events > 0 {
            findings.push(make_finding(
                "playtest-softlock-stuck",
                format!(
                    "player '{player_id}' suffered {stuck_events} soft-lock stall event(s) while seeking goals"
                ),
                Some(player_id),
                None,
            ));
        }
        for goal in unreached {
            findings.push(make_finding(
                "playtest-goal-unreachable",
                format!(
                    "goal '{}' (entity '{}') was not reached within {elapsed} tick(s)",
                    goal.goal_id, goal.entity_id
                ),
                Some(goal.entity_id.clone()),
                Some("components.goal".to_string()),
            ));
        }
    }

    finalize_report(
        world,
        elapsed,
        goals_total,
        visited_pickups,
        stuck_events,
        findings,
        trace,
    )
}
