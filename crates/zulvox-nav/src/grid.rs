//! Deterministic 2D/3D walkability grid built from obstacle AABBs and optional terrain heightfields.

use serde::{Deserialize, Serialize};
use zulvox_contract::{Bounds3, SceneSpace, canonical_zero_f32, scrub_f32};
use zulvox_terrain::HeightfieldGrid;

/// Maximum grid dimension per axis to keep memory and search times bounded on malformed scenes.
const MAX_GRID_DIM: usize = 2048;

/// Axis-aligned obstacle volume projected onto the navigation plane (`XZ` in 3D, `XY` in 2D).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavObstacle {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl NavObstacle {
    /// Creates a new obstacle AABB.
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    fn horizontal_bounds(&self, space: SceneSpace, inflate: f32) -> (f32, f32, f32, f32) {
        let (a_u, a_v, b_u, b_v) = match space {
            SceneSpace::ThreeD => (self.min[0], self.min[2], self.max[0], self.max[2]),
            SceneSpace::TwoD => (self.min[0], self.min[1], self.max[0], self.max[1]),
        };
        let min_u = scrub_f32(a_u.min(b_u)).0 - inflate;
        let max_u = scrub_f32(a_u.max(b_u)).0 + inflate;
        let min_v = scrub_f32(a_v.min(b_v)).0 - inflate;
        let max_v = scrub_f32(a_v.max(b_v)).0 + inflate;
        (min_u, max_u, min_v, max_v)
    }
}

/// Walkable vertical surface span stored at one `(col, row)` cell in a 3D layered [`NavGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavSpan {
    pub y: f32,
    pub clearance_top: f32,
}

/// Walkable horizontal deck/bridge/floor AABB contributing top surface `max[1]` to a 3D layered [`NavGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavSurface {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl NavSurface {
    /// Creates a new walkable surface AABB.
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }
}

/// Off-mesh jump, drop, or portal connection between two world-space positions (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavOffMeshLink {
    pub start: [f32; 3],
    pub end: [f32; 3],
    pub cost: f32,
    pub bidirectional: bool,
}

/// Weighted cost zone multiplying A* step costs inside a box or sphere (`v2.7.0`, `GAP-AI2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavCostZone {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub is_sphere: bool,
    pub center: [f32; 3],
    pub radius: f32,
    pub cost_multiplier: f32,
}

/// Row-major walkability grid (`idx = row * cols + col`).
///
/// `origin` stores the minimum world-space horizontal corner: `(x, z)` in 3D or `(x, y)` in 2D.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavGrid {
    pub space: SceneSpace,
    pub origin: [f32; 2],
    pub cell_size: f32,
    pub cols: usize,
    pub rows: usize,
    pub walkable: Vec<bool>,
    pub heights: Vec<f32>,
    #[serde(default)]
    pub layers: Vec<Vec<NavSpan>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cell_costs: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<NavOffMeshLink>,
}

impl NavGrid {
    /// Builds a deterministic walkability grid across `bounds`.
    ///
    /// Obstacles are inflated horizontally by `agent_radius`. In 3D mode with `terrain: Some(grid)`,
    /// each cell stores `grid.sample_height(x, z)` and cells steeper than `max_slope_deg` are
    /// marked unwalkable.
    pub fn build(
        space: SceneSpace,
        bounds: &Bounds3,
        cell_size: f32,
        agent_radius: f32,
        obstacles: &[NavObstacle],
        terrain: Option<&HeightfieldGrid>,
        max_slope_deg: f32,
    ) -> Self {
        let cell_size = canonical_zero_f32(scrub_f32(cell_size).0.max(1e-3));
        let radius = scrub_f32(agent_radius).0.max(0.0);
        let max_slope = scrub_f32(max_slope_deg).0.clamp(0.0, 90.0);

        let (a_u, a_v, b_u, b_v) = match space {
            SceneSpace::ThreeD => (bounds.min[0], bounds.min[2], bounds.max[0], bounds.max[2]),
            SceneSpace::TwoD => (bounds.min[0], bounds.min[1], bounds.max[0], bounds.max[1]),
        };
        let min_u = scrub_f32(a_u.min(b_u)).0;
        let max_u = scrub_f32(a_u.max(b_u)).0;
        let min_v = scrub_f32(a_v.min(b_v)).0;
        let max_v = scrub_f32(a_v.max(b_v)).0;

        let span_u = (max_u - min_u).max(cell_size);
        let span_v = (max_v - min_v).max(cell_size);
        let cols = ((span_u / cell_size).ceil() as usize).clamp(1, MAX_GRID_DIM);
        let rows = ((span_v / cell_size).ceil() as usize).clamp(1, MAX_GRID_DIM);
        let origin = [canonical_zero_f32(min_u), canonical_zero_f32(min_v)];

        let total = cols * rows;
        let mut walkable = vec![true; total];
        let mut heights = vec![0.0_f32; total];

        if space == SceneSpace::ThreeD
            && let Some(tf) = terrain
        {
            for row in 0..rows {
                let z = origin[1] + (row as f32 + 0.5) * cell_size;
                for col in 0..cols {
                    let x = origin[0] + (col as f32 + 0.5) * cell_size;
                    let idx = row * cols + col;
                    heights[idx] = canonical_zero_f32(scrub_f32(tf.sample_height(x, z)).0);
                    let slope = scrub_f32(tf.slope_deg(x, z)).0;
                    if slope > max_slope {
                        walkable[idx] = false;
                    }
                }
            }
        }

        for obs in obstacles {
            let (obs_min_u, obs_max_u, obs_min_v, obs_max_v) = obs.horizontal_bounds(space, radius);
            if obs_max_u < origin[0]
                || obs_max_v < origin[1]
                || obs_min_u > origin[0] + cols as f32 * cell_size
                || obs_min_v > origin[1] + rows as f32 * cell_size
            {
                continue;
            }

            let raw_c0 = ((obs_min_u - origin[0]) / cell_size - 0.5).ceil() as isize;
            let raw_c1 = ((obs_max_u - origin[0]) / cell_size - 0.5).floor() as isize;
            let raw_r0 = ((obs_min_v - origin[1]) / cell_size - 0.5).ceil() as isize;
            let raw_r1 = ((obs_max_v - origin[1]) / cell_size - 0.5).floor() as isize;

            // If an obstacle is thinner than one cell along an axis (e.g. radius = 0),
            // stamp the cell holding its midpoint so thin walls still block traversal.
            let (c0, c1) = if raw_c0 > raw_c1 {
                let mid =
                    ((0.5 * (obs_min_u + obs_max_u) - origin[0]) / cell_size).floor() as isize;
                (mid, mid)
            } else {
                (raw_c0, raw_c1)
            };
            let (r0, r1) = if raw_r0 > raw_r1 {
                let mid =
                    ((0.5 * (obs_min_v + obs_max_v) - origin[1]) / cell_size).floor() as isize;
                (mid, mid)
            } else {
                (raw_r0, raw_r1)
            };

            let start_c = c0.max(0) as usize;
            let end_c = c1.min(cols as isize - 1);
            let start_r = r0.max(0) as usize;
            let end_r = r1.min(rows as isize - 1);
            if end_c < start_c as isize || end_r < start_r as isize {
                continue;
            }

            for row in start_r..=end_r as usize {
                let row_off = row * cols;
                for col in start_c..=end_c as usize {
                    walkable[row_off + col] = false;
                }
            }
        }

        Self {
            space,
            origin,
            cell_size,
            cols,
            rows,
            walkable,
            heights,
            layers: Vec::new(),
            cell_costs: Vec::new(),
            links: Vec::new(),
        }
    }

    /// Builds a deterministic multi-layer 3D walkability grid supporting stacked decks, bridges,
    /// ramps, and underpasses.
    ///
    /// Every static walkable surface contributes its top face `max[1]`, deduplicated within `0.20 m`
    /// (keeping the higher surface). Obstacles block only spans whose agent body vertical interval
    /// `[y + 0.45, y + agent_height]` overlaps the obstacle's vertical range, preserving
    /// climbable stair risers up to `0.40 m` under horizontal obstacle inflation while blocking
    /// taller walls and barriers.
    #[allow(clippy::too_many_arguments)]
    pub fn build_3d_layered(
        bounds: &Bounds3,
        cell_size: f32,
        agent_radius: f32,
        agent_height: f32,
        surfaces: &[NavSurface],
        obstacles: &[NavObstacle],
        terrain: Option<&HeightfieldGrid>,
        max_slope_deg: f32,
    ) -> Self {
        let cell_size = canonical_zero_f32(scrub_f32(cell_size).0.max(1e-3));
        let radius = scrub_f32(agent_radius).0.max(0.0);
        let height = scrub_f32(agent_height).0.max(0.5);
        let max_slope = scrub_f32(max_slope_deg).0.clamp(0.0, 90.0);

        let min_u = scrub_f32(bounds.min[0].min(bounds.max[0])).0;
        let max_u = scrub_f32(bounds.min[0].max(bounds.max[0])).0;
        let min_v = scrub_f32(bounds.min[2].min(bounds.max[2])).0;
        let max_v = scrub_f32(bounds.min[2].max(bounds.max[2])).0;

        let span_u = (max_u - min_u).max(cell_size);
        let span_v = (max_v - min_v).max(cell_size);
        let cols = ((span_u / cell_size).ceil() as usize).clamp(1, MAX_GRID_DIM);
        let rows = ((span_v / cell_size).ceil() as usize).clamp(1, MAX_GRID_DIM);
        let origin = [canonical_zero_f32(min_u), canonical_zero_f32(min_v)];

        let total = cols * rows;
        let mut layers: Vec<Vec<NavSpan>> = vec![Vec::new(); total];

        if let Some(tf) = terrain {
            for row in 0..rows {
                let z = origin[1] + (row as f32 + 0.5) * cell_size;
                for col in 0..cols {
                    let x = origin[0] + (col as f32 + 0.5) * cell_size;
                    let slope = scrub_f32(tf.slope_deg(x, z)).0;
                    if slope <= max_slope {
                        let y = canonical_zero_f32(scrub_f32(tf.sample_height(x, z)).0);
                        layers[row * cols + col].push(NavSpan {
                            y,
                            clearance_top: canonical_zero_f32(y + 100.0),
                        });
                    }
                }
            }
        }

        for surf in surfaces {
            let sx0 = scrub_f32(surf.min[0].min(surf.max[0])).0;
            let sx1 = scrub_f32(surf.min[0].max(surf.max[0])).0;
            let sz0 = scrub_f32(surf.min[2].min(surf.max[2])).0;
            let sz1 = scrub_f32(surf.min[2].max(surf.max[2])).0;
            let sy_top = canonical_zero_f32(scrub_f32(surf.min[1].max(surf.max[1])).0);
            let width_x = sx1 - sx0;
            let width_z = sz1 - sz0;
            if width_x < 0.25 || width_z < 0.25 {
                continue;
            }
            let u0 = sx0;
            let u1 = sx1;
            let v0 = sz0;
            let v1 = sz1;
            if u1 < origin[0]
                || v1 < origin[1]
                || u0 > origin[0] + cols as f32 * cell_size
                || v0 > origin[1] + rows as f32 * cell_size
            {
                continue;
            }
            let raw_c0 = ((u0 - origin[0]) / cell_size - 0.5).ceil() as isize;
            let raw_c1 = ((u1 - origin[0]) / cell_size - 0.5).floor() as isize;
            let raw_r0 = ((v0 - origin[1]) / cell_size - 0.5).ceil() as isize;
            let raw_r1 = ((v1 - origin[1]) / cell_size - 0.5).floor() as isize;
            // Keep narrow bridges/treads centered along any sub-cell axis while preserving full span along the long axis.
            let (c0, c1) = if raw_c0 > raw_c1 {
                let mid = ((0.5 * (sx0 + sx1) - origin[0]) / cell_size).floor() as isize;
                (mid, mid)
            } else {
                (raw_c0, raw_c1)
            };
            let (r0, r1) = if raw_r0 > raw_r1 {
                let mid = ((0.5 * (sz0 + sz1) - origin[1]) / cell_size).floor() as isize;
                (mid, mid)
            } else {
                (raw_r0, raw_r1)
            };
            let start_c = c0.max(0) as usize;
            let end_c = c1.min(cols as isize - 1);
            let start_r = r0.max(0) as usize;
            let end_r = r1.min(rows as isize - 1);
            if end_c < start_c as isize || end_r < start_r as isize {
                continue;
            }
            for row in start_r..=end_r as usize {
                let row_off = row * cols;
                for col in start_c..=end_c as usize {
                    layers[row_off + col].push(NavSpan {
                        y: sy_top,
                        clearance_top: canonical_zero_f32(sy_top + 100.0),
                    });
                }
            }
        }

        // Sort & deduplicate spans within 0.20 m (keeping higher surface).
        for cell_spans in &mut layers {
            if cell_spans.is_empty() {
                continue;
            }
            cell_spans.sort_by(|a, b| a.y.total_cmp(&b.y));
            let mut dedup: Vec<NavSpan> = Vec::with_capacity(cell_spans.len());
            for sp in cell_spans.drain(..) {
                if let Some(last) = dedup.last_mut()
                    && (sp.y - last.y).abs() <= 0.20
                {
                    *last = sp;
                } else {
                    dedup.push(sp);
                }
            }
            *cell_spans = dedup;
        }

        // Filter spans using 3D vertical-overlap obstacles & record overhead clearance.
        for obs in obstacles {
            let (obs_min_u, obs_max_u, obs_min_v, obs_max_v) =
                obs.horizontal_bounds(SceneSpace::ThreeD, radius);
            if obs_max_u < origin[0]
                || obs_max_v < origin[1]
                || obs_min_u > origin[0] + cols as f32 * cell_size
                || obs_min_v > origin[1] + rows as f32 * cell_size
            {
                continue;
            }
            let obs_min_y = scrub_f32(obs.min[1].min(obs.max[1])).0;
            let obs_max_y = scrub_f32(obs.min[1].max(obs.max[1])).0;

            let raw_c0 = ((obs_min_u - origin[0]) / cell_size - 0.5).ceil() as isize;
            let raw_c1 = ((obs_max_u - origin[0]) / cell_size - 0.5).floor() as isize;
            let raw_r0 = ((obs_min_v - origin[1]) / cell_size - 0.5).ceil() as isize;
            let raw_r1 = ((obs_max_v - origin[1]) / cell_size - 0.5).floor() as isize;
            let (c0, c1) = if raw_c0 > raw_c1 {
                let mid =
                    ((0.5 * (obs_min_u + obs_max_u) - origin[0]) / cell_size).floor() as isize;
                (mid, mid)
            } else {
                (raw_c0, raw_c1)
            };
            let (r0, r1) = if raw_r0 > raw_r1 {
                let mid =
                    ((0.5 * (obs_min_v + obs_max_v) - origin[1]) / cell_size).floor() as isize;
                (mid, mid)
            } else {
                (raw_r0, raw_r1)
            };
            let start_c = c0.max(0) as usize;
            let end_c = c1.min(cols as isize - 1);
            let start_r = r0.max(0) as usize;
            let end_r = r1.min(rows as isize - 1);
            if end_c < start_c as isize || end_r < start_r as isize {
                continue;
            }
            for row in start_r..=end_r as usize {
                let row_off = row * cols;
                for col in start_c..=end_c as usize {
                    let cell_spans = &mut layers[row_off + col];
                    cell_spans.retain_mut(|sp| {
                        // Allow climbable step risers up to 0.40 m (+0.05 m margin) under obstacle inflation,
                        // while blocking genuinely taller walls/barriers.
                        const STEP_CLEARANCE_M: f32 = 0.45;
                        let body_bot = sp.y + STEP_CLEARANCE_M;
                        let body_top = sp.y + height;
                        if obs_max_y > body_bot && obs_min_y < body_top {
                            return false;
                        }
                        if obs_min_y >= body_top && obs_min_y < sp.clearance_top {
                            sp.clearance_top = canonical_zero_f32(obs_min_y);
                        }
                        true
                    });
                }
            }
        }

        let mut walkable = vec![false; total];
        let mut heights = vec![0.0_f32; total];
        for (i, spans) in layers.iter().enumerate() {
            if let Some(first) = spans.first() {
                walkable[i] = true;
                heights[i] = first.y;
            }
        }

        Self {
            space: SceneSpace::ThreeD,
            origin,
            cell_size,
            cols,
            rows,
            walkable,
            heights,
            layers,
            cell_costs: Vec::new(),
            links: Vec::new(),
        }
    }

    /// Returns the traversal cost multiplier for flat cell index `idx` (`1.0` when unset).
    #[inline]
    pub fn cell_cost(&self, idx: usize) -> f32 {
        self.cell_costs.get(idx).copied().unwrap_or(1.0).max(0.05)
    }

    /// Returns the minimum traversal cost multiplier across the grid (`1.0` when unset).
    pub fn min_cell_cost(&self) -> f32 {
        if self.cell_costs.is_empty() {
            return 1.0;
        }
        let mut min_cost = f32::INFINITY;
        for &c in &self.cell_costs {
            if c.is_finite() {
                min_cost = min_cost.min(c);
            }
        }
        if min_cost.is_finite() {
            canonical_zero_f32(min_cost.clamp(0.05, 100.0))
        } else {
            1.0
        }
    }

    /// Applies weighted navigation cost zones across the grid (`v2.7.0`, updated in `v3.4.0` for
    /// `< 1.0` discounts and deterministic multiplicative overlap stacking).
    /// Leaves `cell_costs` empty when `zones` is empty so default scenes allocate zero extra memory.
    pub fn apply_cost_zones(&mut self, zones: &[NavCostZone]) {
        if zones.is_empty() {
            self.cell_costs.clear();
            return;
        }
        let total = self.cols * self.rows;
        self.cell_costs = vec![1.0_f32; total];
        for row in 0..self.rows {
            for col in 0..self.cols {
                let idx = self.index(col, row);
                let p = self.cell_to_world((col, row));
                let mut mult = 1.0_f32;
                let mut matched = false;
                for z in zones {
                    let z_mult = scrub_f32(z.cost_multiplier).0.clamp(0.05, 100.0);
                    let inside = if z.is_sphere {
                        let dx = p[0] - z.center[0];
                        let dy = p[1] - z.center[1];
                        let dz = if self.space == SceneSpace::ThreeD {
                            p[2] - z.center[2]
                        } else {
                            0.0
                        };
                        dx * dx + dy * dy + dz * dz <= z.radius * z.radius
                    } else if self.space == SceneSpace::ThreeD {
                        p[0] >= z.min[0] && p[0] <= z.max[0] && p[2] >= z.min[2] && p[2] <= z.max[2]
                    } else {
                        p[0] >= z.min[0] && p[0] <= z.max[0] && p[1] >= z.min[1] && p[1] <= z.max[1]
                    };
                    if inside {
                        if !matched {
                            mult = z_mult;
                            matched = true;
                        } else {
                            mult = (mult * z_mult).clamp(0.05, 100.0);
                        }
                    }
                }
                self.cell_costs[idx] = canonical_zero_f32(mult);
            }
        }
    }

    /// Sets off-mesh jump/drop/portal connections for A* pathfinding (`v2.7.0`).
    pub fn set_links(&mut self, links: Vec<NavOffMeshLink>) {
        self.links = links;
    }

    /// Recomputes legacy flat `walkable` and `heights` arrays from `layers`.
    pub fn sync_summary_from_layers(&mut self) {
        if self.layers.len() != self.cols * self.rows {
            return;
        }
        for (i, spans) in self.layers.iter().enumerate() {
            if let Some(first) = spans.first() {
                self.walkable[i] = true;
                self.heights[i] = first.y;
            } else {
                self.walkable[i] = false;
                self.heights[i] = 0.0;
            }
        }
    }

    /// Returns the row-major flat storage index for `(col, row)`.
    #[inline]
    pub fn index(&self, col: usize, row: usize) -> usize {
        row * self.cols + col
    }

    /// Returns `true` if `(col, row)` is inside grid dimensions.
    #[inline]
    pub fn in_bounds(&self, col: usize, row: usize) -> bool {
        col < self.cols && row < self.rows
    }

    /// Converts a world-space position to a grid cell `(col, row)` if inside bounds.
    pub fn world_to_cell(&self, pos: [f32; 3]) -> Option<(usize, usize)> {
        let (u, v) = match self.space {
            SceneSpace::ThreeD => (pos[0], pos[2]),
            SceneSpace::TwoD => (pos[0], pos[1]),
        };
        if !u.is_finite() || !v.is_finite() || self.cols == 0 || self.rows == 0 {
            return None;
        }
        let cx = ((u - self.origin[0]) / self.cell_size).floor();
        let rz = ((v - self.origin[1]) / self.cell_size).floor();
        if cx < 0.0 || rz < 0.0 {
            return None;
        }
        let col = cx as usize;
        let row = rz as usize;
        if col < self.cols && row < self.rows {
            Some((col, row))
        } else {
            None
        }
    }

    /// Converts a world-space position to the closest in-bounds cell `(col, row)`.
    pub fn world_to_cell_clamped(&self, pos: [f32; 3]) -> Option<(usize, usize)> {
        let (u, v) = match self.space {
            SceneSpace::ThreeD => (pos[0], pos[2]),
            SceneSpace::TwoD => (pos[0], pos[1]),
        };
        if !u.is_finite() || !v.is_finite() || self.cols == 0 || self.rows == 0 {
            return None;
        }
        let cx = ((u - self.origin[0]) / self.cell_size)
            .floor()
            .clamp(0.0, (self.cols - 1) as f32) as usize;
        let rz = ((v - self.origin[1]) / self.cell_size)
            .floor()
            .clamp(0.0, (self.rows - 1) as f32) as usize;
        Some((cx, rz))
    }

    /// Returns the world-space center of `(col, row)`, including stored terrain height in 3D.
    pub fn cell_to_world(&self, cell: (usize, usize)) -> [f32; 3] {
        let u = canonical_zero_f32(self.origin[0] + (cell.0 as f32 + 0.5) * self.cell_size);
        let v = canonical_zero_f32(self.origin[1] + (cell.1 as f32 + 0.5) * self.cell_size);
        match self.space {
            SceneSpace::ThreeD => {
                let h = if self.in_bounds(cell.0, cell.1) {
                    self.heights
                        .get(self.index(cell.0, cell.1))
                        .copied()
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                [u, canonical_zero_f32(h), v]
            }
            SceneSpace::TwoD => [u, v, 0.0],
        }
    }

    /// Bilinearly samples stored grid heights at world `(x, z)` in 3D (returns `0.0` in 2D).
    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        if self.space == SceneSpace::TwoD || self.cols == 0 || self.rows == 0 {
            return 0.0;
        }
        if !x.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let fx = ((x - self.origin[0]) / self.cell_size - 0.5).clamp(0.0, (self.cols - 1) as f32);
        let fz = ((z - self.origin[1]) / self.cell_size - 0.5).clamp(0.0, (self.rows - 1) as f32);
        let c0 = fx.floor() as usize;
        let r0 = fz.floor() as usize;
        let c1 = (c0 + 1).min(self.cols - 1);
        let r1 = (r0 + 1).min(self.rows - 1);
        let tx = fx - c0 as f32;
        let tz = fz - r0 as f32;

        let h00 = self.heights[self.index(c0, r0)];
        let h10 = self.heights[self.index(c1, r0)];
        let h01 = self.heights[self.index(c0, r1)];
        let h11 = self.heights[self.index(c1, r1)];
        let top = h00 + (h10 - h00) * tx;
        let bot = h01 + (h11 - h01) * tx;
        canonical_zero_f32(scrub_f32(top + (bot - top) * tz).0)
    }

    /// Returns `true` if `(col, row)` is in bounds and marked walkable.
    #[inline]
    pub fn is_walkable(&self, cell: (usize, usize)) -> bool {
        if !self.in_bounds(cell.0, cell.1) {
            return false;
        }
        self.walkable
            .get(self.index(cell.0, cell.1))
            .copied()
            .unwrap_or(false)
    }

    /// Finds the nearest walkable cell to `cell` across the grid, breaking ties deterministically
    /// by `(dist_sq, row, col)`.
    pub fn nearest_walkable(&self, cell: (usize, usize)) -> Option<(usize, usize)> {
        self.nearest_walkable_within(cell, self.cols.max(self.rows))
    }

    /// Finds the nearest walkable cell to `cell` within Chebyshev radius `max_radius`.
    pub fn nearest_walkable_within(
        &self,
        cell: (usize, usize),
        max_radius: usize,
    ) -> Option<(usize, usize)> {
        if self.cols == 0 || self.rows == 0 {
            return None;
        }
        let base_c = cell.0.min(self.cols - 1);
        let base_r = cell.1.min(self.rows - 1);
        if self.is_walkable((base_c, base_r)) {
            return Some((base_c, base_r));
        }

        let mut best: Option<(usize, usize, usize)> = None;
        for rad in 1..=max_radius {
            if let Some((best_d2, _, _)) = best
                && rad * rad > best_d2
            {
                break;
            }
            let min_c = base_c.saturating_sub(rad);
            let max_c = (base_c + rad).min(self.cols - 1);
            let min_r = base_r.saturating_sub(rad);
            let max_r = (base_r + rad).min(self.rows - 1);

            for r in min_r..=max_r {
                let on_top_or_bot = r == min_r || r == max_r;
                for c in min_c..=max_c {
                    if !on_top_or_bot && c != min_c && c != max_c {
                        continue;
                    }
                    if !self.is_walkable((c, r)) {
                        continue;
                    }
                    let dc = c.abs_diff(base_c);
                    let dr = r.abs_diff(base_r);
                    let d2 = dc * dc + dr * dr;
                    let candidate = (d2, r, c);
                    if best.is_none_or(|b| candidate < b) {
                        best = Some(candidate);
                    }
                }
            }
        }
        best.map(|(_, r, c)| (c, r))
    }

    /// Checks unobstructed supercover line of sight between cells `a` and `b`.
    ///
    /// Rejects diagonal corner-cutting across any unwalkable adjacent cell so smoothed paths
    /// strictly honor obstacle inflation and terrain cliffs.
    pub fn line_of_sight(&self, a: (usize, usize), b: (usize, usize)) -> bool {
        if !self.is_walkable(a) || !self.is_walkable(b) {
            return false;
        }
        if a == b {
            return true;
        }

        let dx = b.0 as isize - a.0 as isize;
        let dy = b.1 as isize - a.1 as isize;
        let nx = dx.unsigned_abs();
        let ny = dy.unsigned_abs();
        let step_x: isize = if dx > 0 { 1 } else { -1 };
        let step_y: isize = if dy > 0 { 1 } else { -1 };

        let mut x = a.0 as isize;
        let mut y = a.1 as isize;
        let mut ix = 0usize;
        let mut iy = 0usize;

        // Exact integer comparison of (2*ix + 1) / (2*nx) vs (2*iy + 1) / (2*ny)
        // avoids floating-point drift across symmetric paths.
        while ix < nx || iy < ny {
            let lhs = (2 * ix + 1) * ny;
            let rhs = (2 * iy + 1) * nx;
            if lhs == rhs {
                let cx = (x + step_x) as usize;
                let cy = y as usize;
                let dx_cell = x as usize;
                let dy_cell = (y + step_y) as usize;
                if !self.is_walkable((cx, cy)) || !self.is_walkable((dx_cell, dy_cell)) {
                    return false;
                }
                x += step_x;
                y += step_y;
                ix += 1;
                iy += 1;
            } else if lhs < rhs {
                x += step_x;
                ix += 1;
            } else {
                y += step_y;
                iy += 1;
            }
            if !self.is_walkable((x as usize, y as usize)) {
                return false;
            }
        }
        true
    }
}
