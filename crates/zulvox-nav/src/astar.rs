//! Deterministic 8-neighbor A* pathfinding with supercover string-pulling smoothing.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use zulvox_contract::{SceneSpace, canonical_zero_f32, scrub_f32};

use crate::grid::NavGrid;

/// Result of a grid-based path query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavPathResult {
    pub found: bool,
    pub waypoints: Vec<[f32; 3]>,
    pub raw_cells: usize,
    pub length_m: f32,
    pub expanded: usize,
}

impl NavPathResult {
    fn not_found(expanded: usize) -> Self {
        Self {
            found: false,
            waypoints: Vec::new(),
            raw_cells: 0,
            length_m: 0.0,
            expanded,
        }
    }
}

const NEIGHBORS: [(isize, isize, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::SQRT_2),
    (1, -1, std::f32::consts::SQRT_2),
    (-1, 1, std::f32::consts::SQRT_2),
    (1, 1, std::f32::consts::SQRT_2),
];

/// Runs deterministic 8-neighbor A* between `from` and `to`, then smooths waypoints via
/// line-of-sight string-pulling while preserving accurate 3D terrain heights.
pub fn find_path(grid: &NavGrid, from: [f32; 3], to: [f32; 3]) -> NavPathResult {
    if grid.cols == 0 || grid.rows == 0 {
        return NavPathResult::not_found(0);
    }
    if !from.iter().all(|v| v.is_finite()) || !to.iter().all(|v| v.is_finite()) {
        return NavPathResult::not_found(0);
    }

    let snap_radius_m = (grid.cell_size * 4.0).max(1.5);
    let snap_cells = (snap_radius_m / grid.cell_size).ceil().clamp(2.0, 6.0) as usize;

    let Some((start_cell, start_exact)) = snap_endpoint(grid, from, snap_radius_m, snap_cells)
    else {
        return NavPathResult::not_found(0);
    };
    let Some((goal_cell, goal_exact)) = snap_endpoint(grid, to, snap_radius_m, snap_cells) else {
        return NavPathResult::not_found(0);
    };

    if start_cell == goal_cell {
        let wp = if goal_exact {
            project_to_grid(grid, to)
        } else {
            grid.cell_to_world(goal_cell)
        };
        let len = segment_length(grid.space, project_to_grid(grid, from), wp);
        return NavPathResult {
            found: true,
            waypoints: vec![wp],
            raw_cells: 1,
            length_m: canonical_zero_f32(scrub_f32(len).0),
            expanded: 1,
        };
    }

    let total = grid.cols * grid.rows;
    let mut g_score = vec![f32::INFINITY; total];
    let mut closed = vec![false; total];
    let mut came_from: Vec<Option<(usize, usize)>> = vec![None; total];
    // Key: (f_bits, g_bits, row, col). Non-negative canonical f32 bits preserve numeric order.
    let mut open: BTreeSet<(u32, u32, usize, usize)> = BTreeSet::new();

    let start_idx = grid.index(start_cell.0, start_cell.1);
    let start_h = canonical_zero_f32(octile_heuristic(start_cell, goal_cell, grid.cell_size));
    g_score[start_idx] = 0.0;
    open.insert((
        start_h.to_bits(),
        0.0_f32.to_bits(),
        start_cell.1,
        start_cell.0,
    ));

    let mut expanded = 0usize;
    let mut reached = false;

    while let Some((_, _, row, col)) = open.pop_first() {
        let idx = grid.index(col, row);
        if closed[idx] {
            continue;
        }
        closed[idx] = true;
        expanded += 1;

        if (col, row) == goal_cell {
            reached = true;
            break;
        }

        let cur_g = g_score[idx];
        let cur_h = grid.heights[idx];

        for &(dc, dr, step_scale) in &NEIGHBORS {
            let nc_i = col as isize + dc;
            let nr_i = row as isize + dr;
            if nc_i < 0 || nr_i < 0 {
                continue;
            }
            let nc = nc_i as usize;
            let nr = nr_i as usize;
            if !grid.is_walkable((nc, nr)) {
                continue;
            }
            // Strict no-corner-cutting: diagonal steps require both adjacent cardinal cells free.
            if dc != 0 && dr != 0 && (!grid.is_walkable((nc, row)) || !grid.is_walkable((col, nr)))
            {
                continue;
            }

            let n_idx = grid.index(nc, nr);
            if closed[n_idx] {
                continue;
            }

            let mut step_cost = step_scale * grid.cell_size;
            if grid.space == SceneSpace::ThreeD {
                step_cost += (grid.heights[n_idx] - cur_h).abs() * 0.25;
            }
            let tentative_g = canonical_zero_f32(cur_g + step_cost);
            if tentative_g < g_score[n_idx] {
                came_from[n_idx] = Some((col, row));
                g_score[n_idx] = tentative_g;
                let h = octile_heuristic((nc, nr), goal_cell, grid.cell_size);
                let f = canonical_zero_f32(tentative_g + h);
                open.insert((f.to_bits(), tentative_g.to_bits(), nr, nc));
            }
        }
    }

    if !reached {
        return NavPathResult::not_found(expanded);
    }

    let mut raw_cells = Vec::new();
    let mut cur = goal_cell;
    raw_cells.push(cur);
    while cur != start_cell {
        match came_from[grid.index(cur.0, cur.1)] {
            Some(prev) => {
                raw_cells.push(prev);
                cur = prev;
            }
            None => return NavPathResult::not_found(expanded),
        }
    }
    raw_cells.reverse();

    let raw_count = raw_cells.len();
    let smoothed = smooth_path(grid, &raw_cells);
    let mut waypoints: Vec<[f32; 3]> = smoothed
        .iter()
        .map(|&cell| grid.cell_to_world(cell))
        .collect();
    if start_exact && let Some(first) = waypoints.first_mut() {
        *first = project_to_grid(grid, from);
    }
    if goal_exact && let Some(last) = waypoints.last_mut() {
        *last = project_to_grid(grid, to);
    }

    let mut length_m = 0.0_f32;
    for pair in waypoints.windows(2) {
        length_m += segment_length(grid.space, pair[0], pair[1]);
    }

    NavPathResult {
        found: true,
        waypoints,
        raw_cells: raw_count,
        length_m: canonical_zero_f32(scrub_f32(length_m).0),
        expanded,
    }
}

/// Simplifies a cell path via greedy line-of-sight string-pulling.
pub fn smooth_path(grid: &NavGrid, cells: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if cells.len() <= 2 {
        return cells.to_vec();
    }
    let mut out = Vec::with_capacity(cells.len());
    let mut anchor = 0usize;
    out.push(cells[0]);
    while anchor + 1 < cells.len() {
        let mut furthest = anchor + 1;
        for candidate in (anchor + 2..cells.len()).rev() {
            if grid.line_of_sight(cells[anchor], cells[candidate]) {
                furthest = candidate;
                break;
            }
        }
        out.push(cells[furthest]);
        anchor = furthest;
    }
    out
}

fn snap_endpoint(
    grid: &NavGrid,
    pos: [f32; 3],
    snap_radius_m: f32,
    snap_cells: usize,
) -> Option<((usize, usize), bool)> {
    if let Some(cell) = grid.world_to_cell(pos) {
        if grid.is_walkable(cell) {
            return Some((cell, true));
        }
        return grid
            .nearest_walkable_within(cell, snap_cells)
            .map(|c| (c, false));
    }

    let clamped = grid.world_to_cell_clamped(pos)?;
    let clamped_world = grid.cell_to_world(clamped);
    if horiz_dist(grid.space, pos, clamped_world) > snap_radius_m {
        return None;
    }
    grid.nearest_walkable_within(clamped, snap_cells)
        .map(|c| (c, false))
}

fn project_to_grid(grid: &NavGrid, pos: [f32; 3]) -> [f32; 3] {
    match grid.space {
        SceneSpace::ThreeD => [
            canonical_zero_f32(pos[0]),
            canonical_zero_f32(grid.sample_height(pos[0], pos[2])),
            canonical_zero_f32(pos[2]),
        ],
        SceneSpace::TwoD => [canonical_zero_f32(pos[0]), canonical_zero_f32(pos[1]), 0.0],
    }
}

fn octile_heuristic(a: (usize, usize), b: (usize, usize), cell_size: f32) -> f32 {
    let dx = a.0.abs_diff(b.0) as f32;
    let dy = a.1.abs_diff(b.1) as f32;
    let (min_d, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
    (max_d + (std::f32::consts::SQRT_2 - 1.0) * min_d) * cell_size
}

fn horiz_dist(space: SceneSpace, a: [f32; 3], b: [f32; 3]) -> f32 {
    let (du, dv) = match space {
        SceneSpace::ThreeD => (b[0] - a[0], b[2] - a[2]),
        SceneSpace::TwoD => (b[0] - a[0], b[1] - a[1]),
    };
    (du * du + dv * dv).sqrt()
}

fn segment_length(space: SceneSpace, a: [f32; 3], b: [f32; 3]) -> f32 {
    match space {
        SceneSpace::ThreeD => {
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let dz = b[2] - a[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        }
        SceneSpace::TwoD => horiz_dist(space, a, b),
    }
}
