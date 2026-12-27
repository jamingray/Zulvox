//! Clearance-class keyed navigation grid cache and per-agent revision tracking (`G1`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zulvox_nav::{NavAgentState, NavGrid};

/// Default fallback agent radius (meters) used when an input radius is non-finite.
pub const DEFAULT_NAV_AGENT_RADIUS_M: f32 = 0.45;

/// Quantizes an agent clearance radius (meters) to integer millimeters clamped to `[0.0, 50.0] m`.
#[inline]
pub fn quantize_clearance_mm(radius: f32) -> u32 {
    let clean = if radius.is_finite() {
        radius.clamp(0.0, 50.0)
    } else {
        DEFAULT_NAV_AGENT_RADIUS_M
    };
    (clean * 1000.0).round() as u32
}

/// Cached [`NavGrid`] built for a specific quantized clearance class and navigation revision.
#[derive(Debug, Clone)]
pub struct CachedNavGrid {
    pub clearance_mm: u32,
    pub radius_m: f32,
    pub built_revision: u64,
    pub grid: NavGrid,
}

/// Per-agent navigation runtime wrapper pairing [`NavAgentState`] with `planned_nav_revision`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavAgentRuntimeState {
    #[serde(flatten)]
    pub state: NavAgentState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_nav_revision: Option<u64>,
}

impl NavAgentRuntimeState {
    /// Invalidates cached path state when `nav_revision` has advanced since the last plan.
    ///
    /// Returns `true` if the agent's cached path was invalidated and `planned_nav_revision` updated.
    pub fn ensure_revision(&mut self, nav_revision: u64) -> bool {
        if self.planned_nav_revision == Some(nav_revision) {
            return false;
        }
        invalidate_agent_path(&mut self.state);
        self.planned_nav_revision = Some(nav_revision);
        true
    }
}

/// Invalidates an agent's cached path and cooldowns so it immediately replans on the next step.
#[inline]
pub fn invalidate_agent_path(state: &mut NavAgentState) {
    state.cached_path.clear();
    state.waypoint_index = 0;
    state.cached_goal = None;
    state.repath_cooldown_ticks = 0;
    state.stuck_ticks = 0;
}

/// Clearance-class keyed [`NavGrid`] cache paired with a monotonic `nav_revision` counter (`G1`).
#[derive(Debug, Clone, Default)]
pub struct NavCache {
    pub nav_grids: BTreeMap<u32, CachedNavGrid>,
    pub nav_revision: u64,
    pub planned_nav_revisions: BTreeMap<String, u64>,
}

impl NavCache {
    /// Creates an empty [`NavCache`] at revision `0`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Advances `nav_revision` and drops stale cached clearance-class grids.
    pub fn bump_revision(&mut self) -> u64 {
        self.nav_grids.clear();
        self.nav_revision = self.nav_revision.wrapping_add(1);
        self.nav_revision
    }

    /// Returns a cached [`NavGrid`] matching `radius` if it is valid at `self.nav_revision`.
    pub fn get(&self, radius: f32) -> Option<&CachedNavGrid> {
        let mm = quantize_clearance_mm(radius);
        self.nav_grids
            .get(&mm)
            .filter(|entry| entry.built_revision == self.nav_revision)
    }

    /// Returns a cached [`NavGrid`] for `radius`, building it lazily via `build_fn(quantized_r)`
    /// if missing or stale.
    pub fn get_or_build<F>(&mut self, radius: f32, build_fn: F) -> &NavGrid
    where
        F: FnOnce(f32) -> NavGrid,
    {
        let mm = quantize_clearance_mm(radius);
        let rev = self.nav_revision;
        let needs_build = self
            .nav_grids
            .get(&mm)
            .is_none_or(|entry| entry.built_revision != rev);
        if needs_build {
            let quantized_r = (mm as f32) * 0.001;
            let grid = build_fn(quantized_r);
            self.nav_grids.insert(
                mm,
                CachedNavGrid {
                    clearance_mm: mm,
                    radius_m: quantized_r,
                    built_revision: rev,
                    grid,
                },
            );
        }
        &self
            .nav_grids
            .get(&mm)
            .expect("nav_cache entry just built")
            .grid
    }

    /// Checks whether `agent_id` has planned at `self.nav_revision`. If not, clears its cached
    /// path/cooldown in `state`, records `self.nav_revision`, and returns `true`.
    pub fn sync_agent_revision(&mut self, agent_id: &str, state: &mut NavAgentState) -> bool {
        if self.planned_nav_revisions.get(agent_id).copied() == Some(self.nav_revision) {
            return false;
        }
        invalidate_agent_path(state);
        self.planned_nav_revisions
            .insert(agent_id.to_string(), self.nav_revision);
        true
    }

    /// Removes per-agent revision tracking when an entity is torn down.
    pub fn remove_agent(&mut self, agent_id: &str) {
        self.planned_nav_revisions.remove(agent_id);
    }
}
