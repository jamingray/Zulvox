//! Deterministic 8-neighbor A* pathfinding with supercover string-pulling smoothing.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

use serde::{Deserialize, Serialize};
use zulvox_contract::{SceneSpace, canonical_zero_f32, scrub_f32};

use crate::grid::NavGrid;

#[derive(Copy, Clone, Eq, PartialEq)]
struct OpenNode2D {
    f_bits: u32,
    g_bits: u32,
    row: usize,
    col: usize,
}

impl Ord for OpenNode2D {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.f_bits, self.g_bits, self.row, self.col).cmp(&(
            other.f_bits,
            other.g_bits,
            other.row,
            other.col,
        ))
    }
}

impl PartialOrd for OpenNode2D {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct OpenNode3D {
    f_bits: u32,
    g_bits: u32,
    row: usize,
    col: usize,
    layer: usize,
}

impl Ord for OpenNode3D {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.f_bits, self.g_bits, self.row, self.col, self.layer).cmp(&(
            other.f_bits,
            other.g_bits,
            other.row,
            other.col,
            other.layer,
        ))
    }
}

impl PartialOrd for OpenNode3D {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Result of a grid-based path query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavPathResult {
    pub found: bool,
    pub waypoints: Vec<[f32; 3]>,
    pub raw_cells: usize,
    pub length_m: f32,
    pub expanded: usize,
    #[serde(default)]
    pub total_cost: f32,
}

impl NavPathResult {
    fn not_found(expanded: usize) -> Self {
        Self {
            found: false,
            waypoints: Vec::new(),
            raw_cells: 0,
            length_m: 0.0,
            expanded,
            total_cost: 0.0,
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

/// Runs deterministic 8-neighbor A* between `from` and `to` (automatically falling back to
/// exact Dijkstra `h = 0` when discounted off-mesh links are present, and scaling the octile
/// heuristic by `grid.min_cell_cost()` when `< 1.0` cost zones are present), then smooths
/// waypoints via cost- and link-preserving line-of-sight string-pulling.
pub fn find_path(grid: &NavGrid, from: [f32; 3], to: [f32; 3]) -> NavPathResult {
    find_path_internal(grid, from, to, false)
}

/// Exact Dijkstra reference oracle (`h = 0`) sharing the same graph construction, snapping,
/// tie-breaking `(g_bits, row, col)` / layer, and cost-/link-preserving smoothing as [`find_path`].
pub fn find_path_dijkstra(grid: &NavGrid, from: [f32; 3], to: [f32; 3]) -> NavPathResult {
    find_path_internal(grid, from, to, true)
}

fn find_path_internal(
    grid: &NavGrid,
    from: [f32; 3],
    to: [f32; 3],
    force_dijkstra: bool,
) -> NavPathResult {
    if grid.cols == 0 || grid.rows == 0 {
        return NavPathResult::not_found(0);
    }
    if !from.iter().all(|v| v.is_finite()) || !to.iter().all(|v| v.is_finite()) {
        return NavPathResult::not_found(0);
    }
    if grid.space == SceneSpace::ThreeD && !grid.layers.is_empty() {
        return find_path_3d_layered_internal(grid, from, to, force_dijkstra);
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
            total_cost: 0.0,
        };
    }

    let total = grid.cols * grid.rows;
    let mut g_score = vec![f32::INFINITY; total];
    let mut closed = vec![false; total];
    let mut came_from: Vec<Option<(usize, usize)>> = vec![None; total];
    let mut via_link: Vec<bool> = vec![false; total];
    let min_cell_cost = grid.min_cell_cost();
    let mut has_discounted_link = false;
    // Pre-snap off-mesh links into deterministic adjacency lists per cell.
    type Cell2D = (usize, usize);
    let mut link_adj: BTreeMap<Cell2D, Vec<(Cell2D, f32)>> = BTreeMap::new();
    for lnk in &grid.links {
        if let (Some((sc, _)), Some((ec, _))) = (
            snap_endpoint(grid, lnk.start, snap_radius_m, snap_cells),
            snap_endpoint(grid, lnk.end, snap_radius_m, snap_cells),
        ) && sc != ec
        {
            let cost = scrub_f32(lnk.cost).0.max(0.05);
            let lb = octile_heuristic(sc, ec, grid.cell_size) * min_cell_cost;
            if cost < lb + 1e-4 {
                has_discounted_link = true;
            }
            link_adj.entry(sc).or_default().push((ec, cost));
            if lnk.bidirectional {
                link_adj.entry(ec).or_default().push((sc, cost));
            }
        }
    }
    let use_dijkstra = force_dijkstra || has_discounted_link;
    let heuristic = |cell: (usize, usize)| -> f32 {
        if use_dijkstra {
            0.0
        } else {
            canonical_zero_f32(octile_heuristic(cell, goal_cell, grid.cell_size) * min_cell_cost)
        }
    };
    // Key: (f_bits, g_bits, row, col). Non-negative canonical f32 bits preserve numeric order.
    let mut open: BinaryHeap<Reverse<OpenNode2D>> = BinaryHeap::new();

    let start_idx = grid.index(start_cell.0, start_cell.1);
    let start_h = heuristic(start_cell);
    g_score[start_idx] = 0.0;
    open.push(Reverse(OpenNode2D {
        f_bits: start_h.to_bits(),
        g_bits: 0.0_f32.to_bits(),
        row: start_cell.1,
        col: start_cell.0,
    }));

    let mut expanded = 0usize;
    let mut reached = false;

    while let Some(Reverse(node)) = open.pop() {
        let row = node.row;
        let col = node.col;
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

            let mut step_cost = step_scale * grid.cell_size * grid.cell_cost(n_idx);
            if grid.space == SceneSpace::ThreeD {
                step_cost += (grid.heights[n_idx] - cur_h).abs() * 0.25;
            }
            let tentative_g = canonical_zero_f32(cur_g + step_cost);
            if tentative_g < g_score[n_idx] {
                came_from[n_idx] = Some((col, row));
                via_link[n_idx] = false;
                g_score[n_idx] = tentative_g;
                let h = heuristic((nc, nr));
                let f = canonical_zero_f32(tentative_g + h);
                open.push(Reverse(OpenNode2D {
                    f_bits: f.to_bits(),
                    g_bits: tentative_g.to_bits(),
                    row: nr,
                    col: nc,
                }));
            }
        }
        if let Some(edges) = link_adj.get(&(col, row)) {
            for &(ec, link_cost) in edges {
                let n_idx = grid.index(ec.0, ec.1);
                if closed[n_idx] {
                    continue;
                }
                let tentative_g = canonical_zero_f32(cur_g + link_cost);
                if tentative_g < g_score[n_idx] {
                    came_from[n_idx] = Some((col, row));
                    via_link[n_idx] = true;
                    g_score[n_idx] = tentative_g;
                    let h = heuristic(ec);
                    let f = canonical_zero_f32(tentative_g + h);
                    open.push(Reverse(OpenNode2D {
                        f_bits: f.to_bits(),
                        g_bits: tentative_g.to_bits(),
                        row: ec.1,
                        col: ec.0,
                    }));
                }
            }
        }
    }

    if !reached {
        return NavPathResult::not_found(expanded);
    }

    let goal_idx = grid.index(goal_cell.0, goal_cell.1);
    let total_cost = canonical_zero_f32(scrub_f32(g_score[goal_idx]).0);

    let mut raw_cells = Vec::new();
    let mut raw_g = Vec::new();
    let mut raw_links = Vec::new();
    let mut cur = goal_cell;
    raw_cells.push(cur);
    raw_g.push(g_score[goal_idx]);
    raw_links.push(false);
    while cur != start_cell {
        let idx = grid.index(cur.0, cur.1);
        match came_from[idx] {
            Some(prev) => {
                *raw_links.last_mut().expect("non-empty") = via_link[idx];
                let prev_idx = grid.index(prev.0, prev.1);
                raw_cells.push(prev);
                raw_g.push(g_score[prev_idx]);
                raw_links.push(false);
                cur = prev;
            }
            None => return NavPathResult::not_found(expanded),
        }
    }
    raw_cells.reverse();
    raw_g.reverse();
    raw_links.reverse();

    let raw_count = raw_cells.len();
    let smoothed = if grid.cell_costs.is_empty() && !raw_links.iter().any(|&v| v) {
        smooth_path(grid, &raw_cells)
    } else {
        smooth_path_respecting_links_and_costs(grid, &raw_cells, &raw_g, &raw_links)
    };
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
        total_cost,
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

fn line_of_sight_cost_safe(
    grid: &NavGrid,
    a: (usize, usize),
    b: (usize, usize),
    raw_cost: f32,
    max_raw_interior_cost: f32,
) -> bool {
    if !grid.line_of_sight(a, b) {
        return false;
    }
    if grid.cell_costs.is_empty() {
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
    let mut sum_cost = 0.0_f32;
    let mut count = 0usize;
    let mut max_interior = 0.0_f32;
    while ix < nx || iy < ny {
        let lhs = (2 * ix + 1) * ny;
        let rhs = (2 * iy + 1) * nx;
        if lhs == rhs {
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
        let cell = (x as usize, y as usize);
        let c = grid.cell_cost(grid.index(cell.0, cell.1));
        sum_cost += c;
        count += 1;
        if cell != b {
            max_interior = max_interior.max(c);
        }
    }
    if max_interior > max_raw_interior_cost + 1e-4 {
        return false;
    }
    let du = (b.0 as f32 - a.0 as f32) * grid.cell_size;
    let dv = (b.1 as f32 - a.1 as f32) * grid.cell_size;
    let h_dist = (du * du + dv * dv).sqrt();
    let mean_cost = if count > 0 {
        sum_cost / count as f32
    } else {
        1.0
    };
    let height_cost = if grid.space == SceneSpace::ThreeD {
        let ha = grid.heights[grid.index(a.0, a.1)];
        let hb = grid.heights[grid.index(b.0, b.1)];
        (hb - ha).abs() * 0.25
    } else {
        0.0
    };
    h_dist * mean_cost + height_cost <= raw_cost + 1e-4
}

fn smooth_path_respecting_links_and_costs(
    grid: &NavGrid,
    cells: &[(usize, usize)],
    cell_g: &[f32],
    via_link: &[bool],
) -> Vec<(usize, usize)> {
    if cells.len() <= 2 {
        return cells.to_vec();
    }
    let mut out = Vec::new();
    let mut seg_start = 0usize;
    for i in 1..cells.len() {
        if via_link[i] {
            let sub = &cells[seg_start..i];
            let sub_g = &cell_g[seg_start..i];
            let s = smooth_segment_cost_safe(grid, sub, sub_g);
            if out.is_empty() {
                out.extend(s);
            } else {
                out.extend(s.into_iter().skip(1));
            }
            out.push(cells[i]);
            seg_start = i;
        }
    }
    let tail = smooth_segment_cost_safe(grid, &cells[seg_start..], &cell_g[seg_start..]);
    if out.is_empty() {
        out.extend(tail);
    } else {
        out.extend(tail.into_iter().skip(1));
    }
    out
}

fn smooth_segment_cost_safe(
    grid: &NavGrid,
    cells: &[(usize, usize)],
    cell_g: &[f32],
) -> Vec<(usize, usize)> {
    if cells.len() <= 2 {
        return cells.to_vec();
    }
    let mut out = Vec::with_capacity(cells.len());
    let mut anchor = 0usize;
    out.push(cells[0]);
    while anchor + 1 < cells.len() {
        let mut furthest = anchor + 1;
        for candidate in (anchor + 2..cells.len()).rev() {
            let raw_cost = cell_g[candidate] - cell_g[anchor];
            let max_raw_interior = cells[anchor + 1..candidate]
                .iter()
                .map(|&c| grid.cell_cost(grid.index(c.0, c.1)))
                .fold(0.0_f32, f32::max);
            if line_of_sight_cost_safe(
                grid,
                cells[anchor],
                cells[candidate],
                raw_cost,
                max_raw_interior,
            ) {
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

type Node3D = (usize, usize, usize); // (col, row, layer_idx)

fn max_step_for_grid(grid: &NavGrid) -> f32 {
    0.75 * (grid.cell_size / 0.5).max(1.0)
}

fn find_reachable_layer(
    grid: &NavGrid,
    col: usize,
    row: usize,
    ref_y: f32,
    max_step: f32,
) -> Option<usize> {
    if !grid.in_bounds(col, row) {
        return None;
    }
    let spans = &grid.layers[grid.index(col, row)];
    let mut best: Option<(f32, usize)> = None;
    for (li, sp) in spans.iter().enumerate() {
        let dy = (sp.y - ref_y).abs();
        if dy <= max_step && best.is_none_or(|(bd, _)| dy < bd) {
            best = Some((dy, li));
        }
    }
    best.map(|(_, li)| li)
}

fn snap_endpoint_3d(
    grid: &NavGrid,
    pos: [f32; 3],
    snap_radius_m: f32,
    snap_cells: usize,
) -> Option<(Node3D, bool)> {
    let clamped = grid.world_to_cell_clamped(pos)?;
    let exact_cell = grid.world_to_cell(pos);
    if let Some((ec, er)) = exact_cell {
        let spans = &grid.layers[grid.index(ec, er)];
        if !spans.is_empty() {
            let mut best: Option<(f32, usize)> = None;
            for (li, sp) in spans.iter().enumerate() {
                let dy = (sp.y - pos[1]).abs();
                if dy <= 2.5 && best.is_none_or(|(bd, _)| dy < bd) {
                    best = Some((dy, li));
                }
            }
            if let Some((_, li)) = best {
                return Some(((ec, er, li), true));
            }
        }
    }

    let base_world = grid.cell_to_world(clamped);
    if exact_cell.is_none() && horiz_dist(grid.space, pos, base_world) > snap_radius_m {
        return None;
    }
    let min_c = clamped.0.saturating_sub(snap_cells);
    let max_c = (clamped.0 + snap_cells).min(grid.cols - 1);
    let min_r = clamped.1.saturating_sub(snap_cells);
    let max_r = (clamped.1 + snap_cells).min(grid.rows - 1);
    let mut best: Option<(u32, usize, usize, usize)> = None;
    for r in min_r..=max_r {
        for c in min_c..=max_c {
            let spans = &grid.layers[grid.index(c, r)];
            if spans.is_empty() {
                continue;
            }
            let wx = grid.origin[0] + (c as f32 + 0.5) * grid.cell_size;
            let wz = grid.origin[1] + (r as f32 + 0.5) * grid.cell_size;
            let hdist = ((wx - pos[0]).powi(2) + (wz - pos[2]).powi(2)).sqrt();
            if hdist > snap_radius_m + grid.cell_size {
                continue;
            }
            for (li, sp) in spans.iter().enumerate() {
                let cost = canonical_zero_f32(scrub_f32(hdist + (sp.y - pos[1]).abs() * 2.0).0);
                let cand = (cost.to_bits(), r, c, li);
                if best.is_none_or(|b| cand < b) {
                    best = Some(cand);
                }
            }
        }
    }
    best.map(|(_, r, c, li)| ((c, r, li), false))
}

fn node3d_to_world(grid: &NavGrid, n: Node3D) -> [f32; 3] {
    let x = canonical_zero_f32(grid.origin[0] + (n.0 as f32 + 0.5) * grid.cell_size);
    let z = canonical_zero_f32(grid.origin[1] + (n.1 as f32 + 0.5) * grid.cell_size);
    let y = grid.layers[grid.index(n.0, n.1)][n.2].y;
    [x, canonical_zero_f32(y), z]
}

fn line_of_sight_3d(grid: &NavGrid, a: Node3D, b: Node3D, max_step: f32) -> bool {
    let ya = grid.layers[grid.index(a.0, a.1)][a.2].y;
    let yb = grid.layers[grid.index(b.0, b.1)][b.2].y;
    if a.0 == b.0 && a.1 == b.1 {
        return a.2 == b.2;
    }
    let dx = b.0 as isize - a.0 as isize;
    let dy = b.1 as isize - a.1 as isize;
    let nx = dx.unsigned_abs();
    let ny = dy.unsigned_abs();
    let total_steps = (nx + ny).max(1) as f32;
    let step_x: isize = if dx > 0 { 1 } else { -1 };
    let step_y: isize = if dy > 0 { 1 } else { -1 };

    let mut x = a.0 as isize;
    let mut y = a.1 as isize;
    let mut ix = 0usize;
    let mut iy = 0usize;
    let mut prev_y = ya;

    while ix < nx || iy < ny {
        let lhs = (2 * ix + 1) * ny;
        let rhs = (2 * iy + 1) * nx;
        let t_next = ((ix + iy + 1) as f32 / total_steps).clamp(0.0, 1.0);
        let exp_y = ya + (yb - ya) * t_next;
        if lhs == rhs {
            let cx = (x + step_x) as usize;
            let cy = y as usize;
            let dx_c = x as usize;
            let dy_c = (y + step_y) as usize;
            if find_reachable_layer(grid, cx, cy, prev_y, max_step).is_none()
                || find_reachable_layer(grid, dx_c, dy_c, prev_y, max_step).is_none()
            {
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
        let Some(li) = find_reachable_layer(grid, x as usize, y as usize, exp_y, max_step) else {
            return false;
        };
        let cur_y = grid.layers[grid.index(x as usize, y as usize)][li].y;
        if (cur_y - prev_y).abs() > max_step {
            return false;
        }
        prev_y = cur_y;
    }
    (prev_y - yb).abs() <= max_step
}

fn line_of_sight_3d_cost_safe(
    grid: &NavGrid,
    a: Node3D,
    b: Node3D,
    max_step: f32,
    raw_cost: f32,
    max_raw_interior_cost: f32,
) -> bool {
    let ya = grid.layers[grid.index(a.0, a.1)][a.2].y;
    let yb = grid.layers[grid.index(b.0, b.1)][b.2].y;
    if a.0 == b.0 && a.1 == b.1 {
        return a.2 == b.2;
    }
    let dx = b.0 as isize - a.0 as isize;
    let dy = b.1 as isize - a.1 as isize;
    let nx = dx.unsigned_abs();
    let ny = dy.unsigned_abs();
    let total_steps = (nx + ny).max(1) as f32;
    let step_x: isize = if dx > 0 { 1 } else { -1 };
    let step_y: isize = if dy > 0 { 1 } else { -1 };

    let mut x = a.0 as isize;
    let mut y = a.1 as isize;
    let mut ix = 0usize;
    let mut iy = 0usize;
    let mut prev_y = ya;
    let mut sum_cost = 0.0_f32;
    let mut count = 0usize;
    let mut max_interior = 0.0_f32;
    let check_costs = !grid.cell_costs.is_empty();

    while ix < nx || iy < ny {
        let lhs = (2 * ix + 1) * ny;
        let rhs = (2 * iy + 1) * nx;
        let t_next = ((ix + iy + 1) as f32 / total_steps).clamp(0.0, 1.0);
        let exp_y = ya + (yb - ya) * t_next;
        if lhs == rhs {
            let cx = (x + step_x) as usize;
            let cy = y as usize;
            let dx_c = x as usize;
            let dy_c = (y + step_y) as usize;
            if find_reachable_layer(grid, cx, cy, prev_y, max_step).is_none()
                || find_reachable_layer(grid, dx_c, dy_c, prev_y, max_step).is_none()
            {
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
        let col_u = x as usize;
        let row_u = y as usize;
        let Some(li) = find_reachable_layer(grid, col_u, row_u, exp_y, max_step) else {
            return false;
        };
        let cell_idx = grid.index(col_u, row_u);
        let cur_y = grid.layers[cell_idx][li].y;
        if (cur_y - prev_y).abs() > max_step {
            return false;
        }
        prev_y = cur_y;
        if check_costs {
            let c = grid.cell_cost(cell_idx);
            sum_cost += c;
            count += 1;
            if (col_u, row_u) != (b.0, b.1) {
                max_interior = max_interior.max(c);
            }
        }
    }
    if (prev_y - yb).abs() > max_step {
        return false;
    }
    if !check_costs {
        return true;
    }
    if max_interior > max_raw_interior_cost + 1e-4 {
        return false;
    }
    let du = (b.0 as f32 - a.0 as f32) * grid.cell_size;
    let dv = (b.1 as f32 - a.1 as f32) * grid.cell_size;
    let h_dist = (du * du + dv * dv).sqrt();
    let mean_cost = if count > 0 {
        sum_cost / count as f32
    } else {
        1.0
    };
    h_dist * mean_cost + (yb - ya).abs() * 0.25 <= raw_cost + 1e-4
}

fn smooth_segment_3d_cost_safe(
    grid: &NavGrid,
    nodes: &[Node3D],
    node_g: &[f32],
    max_step: f32,
) -> Vec<Node3D> {
    if nodes.len() <= 2 {
        return nodes.to_vec();
    }
    let mut out = Vec::with_capacity(nodes.len());
    let mut anchor = 0usize;
    out.push(nodes[0]);
    while anchor + 1 < nodes.len() {
        let mut furthest = anchor + 1;
        for candidate in (anchor + 2..nodes.len()).rev() {
            let raw_cost = node_g[candidate] - node_g[anchor];
            let max_raw_interior = nodes[anchor + 1..candidate]
                .iter()
                .map(|&n| grid.cell_cost(grid.index(n.0, n.1)))
                .fold(0.0_f32, f32::max);
            if line_of_sight_3d_cost_safe(
                grid,
                nodes[anchor],
                nodes[candidate],
                max_step,
                raw_cost,
                max_raw_interior,
            ) {
                furthest = candidate;
                break;
            }
        }
        out.push(nodes[furthest]);
        anchor = furthest;
    }
    out
}

fn smooth_path_3d_respecting_links_and_costs(
    grid: &NavGrid,
    nodes: &[Node3D],
    node_g: &[f32],
    via_link: &[bool],
    max_step: f32,
) -> Vec<Node3D> {
    if nodes.len() <= 2 {
        return nodes.to_vec();
    }
    let mut out = Vec::new();
    let mut seg_start = 0usize;
    for i in 1..nodes.len() {
        if via_link[i] {
            let sub = &nodes[seg_start..i];
            let sub_g = &node_g[seg_start..i];
            let s = smooth_segment_3d_cost_safe(grid, sub, sub_g, max_step);
            if out.is_empty() {
                out.extend(s);
            } else {
                out.extend(s.into_iter().skip(1));
            }
            out.push(nodes[i]);
            seg_start = i;
        }
    }
    let tail =
        smooth_segment_3d_cost_safe(grid, &nodes[seg_start..], &node_g[seg_start..], max_step);
    if out.is_empty() {
        out.extend(tail);
    } else {
        out.extend(tail.into_iter().skip(1));
    }
    out
}

fn smooth_path_3d(grid: &NavGrid, nodes: &[Node3D], max_step: f32) -> Vec<Node3D> {
    if nodes.len() <= 2 {
        return nodes.to_vec();
    }
    let mut out = Vec::with_capacity(nodes.len());
    let mut anchor = 0usize;
    out.push(nodes[0]);
    while anchor + 1 < nodes.len() {
        let mut furthest = anchor + 1;
        for candidate in (anchor + 2..nodes.len()).rev() {
            if line_of_sight_3d(grid, nodes[anchor], nodes[candidate], max_step) {
                furthest = candidate;
                break;
            }
        }
        out.push(nodes[furthest]);
        anchor = furthest;
    }
    out
}

fn find_path_3d_layered_internal(
    grid: &NavGrid,
    from: [f32; 3],
    to: [f32; 3],
    force_dijkstra: bool,
) -> NavPathResult {
    let snap_radius_m = (grid.cell_size * 4.0).max(1.5);
    let snap_cells = (snap_radius_m / grid.cell_size).ceil().clamp(2.0, 6.0) as usize;
    let max_step = max_step_for_grid(grid);

    let Some((start, start_exact)) = snap_endpoint_3d(grid, from, snap_radius_m, snap_cells) else {
        return NavPathResult::not_found(0);
    };
    let Some((goal, goal_exact)) = snap_endpoint_3d(grid, to, snap_radius_m, snap_cells) else {
        return NavPathResult::not_found(0);
    };

    if start == goal {
        let start_y = grid.layers[grid.index(start.0, start.1)][start.2].y;
        let wp = if goal_exact {
            [
                canonical_zero_f32(to[0]),
                canonical_zero_f32(start_y),
                canonical_zero_f32(to[2]),
            ]
        } else {
            node3d_to_world(grid, goal)
        };
        let len = segment_length(SceneSpace::ThreeD, [from[0], start_y, from[2]], wp);
        return NavPathResult {
            found: true,
            waypoints: vec![wp],
            raw_cells: 1,
            length_m: canonical_zero_f32(scrub_f32(len).0),
            expanded: 1,
            total_cost: 0.0,
        };
    }

    let total_cells = grid.cols * grid.rows;
    let mut cell_offset = Vec::with_capacity(total_cells);
    let mut total_spans = 0usize;
    for spans in &grid.layers {
        cell_offset.push(total_spans);
        total_spans += spans.len();
    }
    if total_spans == 0 {
        return NavPathResult::not_found(0);
    }

    let min_cell_cost = grid.min_cell_cost();
    let mut has_discounted_link = false;
    let mut g_score = vec![f32::INFINITY; total_spans];
    let mut closed = vec![false; total_spans];
    let mut came_from: Vec<Option<Node3D>> = vec![None; total_spans];
    let mut via_link_3d: Vec<bool> = vec![false; total_spans];
    let mut link_adj_3d: BTreeMap<Node3D, Vec<(Node3D, f32)>> = BTreeMap::new();
    for lnk in &grid.links {
        if let (Some((sn, _)), Some((en, _))) = (
            snap_endpoint_3d(grid, lnk.start, snap_radius_m, snap_cells),
            snap_endpoint_3d(grid, lnk.end, snap_radius_m, snap_cells),
        ) && sn != en
        {
            let cost = scrub_f32(lnk.cost).0.max(0.05);
            let s_y = grid.layers[grid.index(sn.0, sn.1)][sn.2].y;
            let e_y = grid.layers[grid.index(en.0, en.1)][en.2].y;
            let lb = octile_heuristic((sn.0, sn.1), (en.0, en.1), grid.cell_size) * min_cell_cost
                + (s_y - e_y).abs() * 0.25;
            if cost < lb + 1e-4 {
                has_discounted_link = true;
            }
            link_adj_3d.entry(sn).or_default().push((en, cost));
            if lnk.bidirectional {
                link_adj_3d.entry(en).or_default().push((sn, cost));
            }
        }
    }
    let use_dijkstra = force_dijkstra || has_discounted_link;
    let goal_y = grid.layers[grid.index(goal.0, goal.1)][goal.2].y;
    let heur_y = |col: usize, row: usize, y: f32| -> f32 {
        if use_dijkstra {
            0.0
        } else {
            let h = octile_heuristic((col, row), (goal.0, goal.1), grid.cell_size) * min_cell_cost;
            canonical_zero_f32(h + (y - goal_y).abs() * 0.25)
        }
    };

    let mut open: BinaryHeap<Reverse<OpenNode3D>> = BinaryHeap::new();

    let start_span = cell_offset[grid.index(start.0, start.1)] + start.2;
    let start_y = grid.layers[grid.index(start.0, start.1)][start.2].y;
    g_score[start_span] = 0.0;
    open.push(Reverse(OpenNode3D {
        f_bits: heur_y(start.0, start.1, start_y).to_bits(),
        g_bits: 0.0_f32.to_bits(),
        row: start.1,
        col: start.0,
        layer: start.2,
    }));

    let mut expanded = 0usize;
    let mut reached = false;
    while let Some(Reverse(node)) = open.pop() {
        let col = node.col;
        let row = node.row;
        let li = node.layer;
        let cur: Node3D = (col, row, li);
        let cur_cell = grid.index(col, row);
        let cur_span = cell_offset[cur_cell] + li;
        if closed[cur_span] {
            continue;
        }
        closed[cur_span] = true;
        expanded += 1;
        if cur == goal {
            reached = true;
            break;
        }
        let cur_g = g_score[cur_span];
        let cur_y = grid.layers[cur_cell][li].y;

        for &(dc, dr, step_scale) in &NEIGHBORS {
            let nc_i = col as isize + dc;
            let nr_i = row as isize + dr;
            if nc_i < 0 || nr_i < 0 {
                continue;
            }
            let nc = nc_i as usize;
            let nr = nr_i as usize;
            if !grid.in_bounds(nc, nr) {
                continue;
            }
            // No corner-cutting across missing cardinal spans at cur_y.
            if dc != 0
                && dr != 0
                && (find_reachable_layer(grid, nc, row, cur_y, max_step).is_none()
                    || find_reachable_layer(grid, col, nr, cur_y, max_step).is_none())
            {
                continue;
            }
            let n_cell = grid.index(nc, nr);
            let n_base = cell_offset[n_cell];
            let n_spans = &grid.layers[n_cell];
            for (nli, n_sp) in n_spans.iter().enumerate() {
                let dy = (n_sp.y - cur_y).abs();
                if dy > max_step {
                    continue;
                }
                let next_span = n_base + nli;
                if closed[next_span] {
                    continue;
                }
                let step_cost = step_scale * grid.cell_size * grid.cell_cost(n_cell) + dy * 0.25;
                let tentative_g = canonical_zero_f32(cur_g + step_cost);
                if tentative_g < g_score[next_span] {
                    came_from[next_span] = Some(cur);
                    via_link_3d[next_span] = false;
                    g_score[next_span] = tentative_g;
                    let f = canonical_zero_f32(tentative_g + heur_y(nc, nr, n_sp.y));
                    open.push(Reverse(OpenNode3D {
                        f_bits: f.to_bits(),
                        g_bits: tentative_g.to_bits(),
                        row: nr,
                        col: nc,
                        layer: nli,
                    }));
                }
            }
        }
        if let Some(edges) = link_adj_3d.get(&cur) {
            for &(en, link_cost) in edges {
                let e_cell = grid.index(en.0, en.1);
                let e_span = cell_offset[e_cell] + en.2;
                if closed[e_span] {
                    continue;
                }
                let e_y = grid.layers[e_cell][en.2].y;
                let tentative_g = canonical_zero_f32(cur_g + link_cost);
                if tentative_g < g_score[e_span] {
                    came_from[e_span] = Some(cur);
                    via_link_3d[e_span] = true;
                    g_score[e_span] = tentative_g;
                    let f = canonical_zero_f32(tentative_g + heur_y(en.0, en.1, e_y));
                    open.push(Reverse(OpenNode3D {
                        f_bits: f.to_bits(),
                        g_bits: tentative_g.to_bits(),
                        row: en.1,
                        col: en.0,
                        layer: en.2,
                    }));
                }
            }
        }
    }

    if !reached {
        return NavPathResult::not_found(expanded);
    }

    let goal_span = cell_offset[grid.index(goal.0, goal.1)] + goal.2;
    let total_cost = canonical_zero_f32(scrub_f32(g_score[goal_span]).0);

    let mut raw_nodes = Vec::new();
    let mut raw_g = Vec::new();
    let mut raw_links = Vec::new();
    let mut cur = goal;
    raw_nodes.push(cur);
    raw_g.push(g_score[goal_span]);
    raw_links.push(false);
    while cur != start {
        let span_idx = cell_offset[grid.index(cur.0, cur.1)] + cur.2;
        match came_from[span_idx] {
            Some(prev) => {
                *raw_links.last_mut().expect("non-empty") = via_link_3d[span_idx];
                let prev_span = cell_offset[grid.index(prev.0, prev.1)] + prev.2;
                raw_nodes.push(prev);
                raw_g.push(g_score[prev_span]);
                raw_links.push(false);
                cur = prev;
            }
            None => return NavPathResult::not_found(expanded),
        }
    }
    raw_nodes.reverse();
    raw_g.reverse();
    raw_links.reverse();

    let raw_count = raw_nodes.len();
    let smoothed = if grid.cell_costs.is_empty() && !raw_links.iter().any(|&v| v) {
        smooth_path_3d(grid, &raw_nodes, max_step)
    } else {
        smooth_path_3d_respecting_links_and_costs(grid, &raw_nodes, &raw_g, &raw_links, max_step)
    };
    let mut waypoints: Vec<[f32; 3]> = smoothed.iter().map(|&n| node3d_to_world(grid, n)).collect();
    if start_exact && let Some(first) = waypoints.first_mut() {
        let sy = grid.layers[grid.index(start.0, start.1)][start.2].y;
        *first = [
            canonical_zero_f32(from[0]),
            canonical_zero_f32(sy),
            canonical_zero_f32(from[2]),
        ];
    }
    if goal_exact && let Some(last) = waypoints.last_mut() {
        let gy = grid.layers[grid.index(goal.0, goal.1)][goal.2].y;
        *last = [
            canonical_zero_f32(to[0]),
            canonical_zero_f32(gy),
            canonical_zero_f32(to[2]),
        ];
    }

    let mut length_m = 0.0_f32;
    for pair in waypoints.windows(2) {
        length_m += segment_length(SceneSpace::ThreeD, pair[0], pair[1]);
    }
    NavPathResult {
        found: true,
        waypoints,
        raw_cells: raw_count,
        length_m: canonical_zero_f32(scrub_f32(length_m).0),
        expanded,
        total_cost,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{NavObstacle, NavSurface};
    use zulvox_contract::Bounds3;

    #[test]
    fn stacked_bridges_ramp_and_layer_scoped_obstacle() {
        let bounds = Bounds3 {
            min: [-6.0, -1.0, -12.0],
            max: [6.0, 12.0, 12.0],
        };
        let mut surfaces = vec![
            // Ground slab at y = 0.0
            NavSurface::new([-5.0, -0.5, -10.0], [5.0, 0.0, 10.0]),
            // Lower bridge at y = 4.0
            NavSurface::new([-3.0, 3.6, -10.0], [3.0, 4.0, 10.0]),
            // Upper bridge at y = 7.5
            NavSurface::new([-3.0, 7.1, -10.0], [3.0, 7.5, 10.0]),
        ];
        // Stepped ramp from y=0.0 up to y=4.0 on the side (x = 3.0..5.0, z = -4..4).
        for step in 1..=8 {
            let y_top = step as f32 * 0.5;
            let z0 = -4.0 + (step - 1) as f32 * 1.0;
            surfaces.push(NavSurface::new(
                [3.0, y_top - 0.5, z0],
                [5.0, y_top, z0 + 1.1],
            ));
        }
        let obstacles = vec![
            // Bridge slabs themselves as 3D obstacles (must NOT block their own tops or underpasses).
            NavObstacle::new([-3.0, 3.6, -10.0], [3.0, 4.0, 10.0]),
            NavObstacle::new([-3.0, 7.1, -10.0], [3.0, 7.5, 10.0]),
            // Wall across only the lower bridge at z = 0 (y = 4.0..7.0).
            NavObstacle::new([-3.5, 4.0, -0.4], [3.5, 7.0, 0.4]),
        ];
        let grid =
            NavGrid::build_3d_layered(&bounds, 0.5, 0.3, 1.75, &surfaces, &obstacles, None, 40.0);

        // Upper bridge path stays unobstructed at y ≈ 7.5.
        let upper = find_path(&grid, [0.0, 7.6, -6.0], [0.0, 7.6, 6.0]);
        assert!(upper.found, "expected upper bridge path");
        assert!(
            upper.waypoints.iter().all(|p| (p[1] - 7.5).abs() < 0.05),
            "upper bridge waypoints should stay at y=7.5, got {:?}",
            upper.waypoints
        );

        // Lower bridge is blocked at z = 0 across [-3.5, 3.5].
        let lower_blocked = find_path(&grid, [0.0, 4.1, -6.0], [0.0, 4.1, 6.0]);
        assert!(
            !lower_blocked.found || lower_blocked.waypoints.iter().any(|p| p[0].abs() > 3.2),
            "lower bridge direct center path should be blocked by wall: {:?}",
            lower_blocked.waypoints
        );

        // Lower bridge segment south of wall remains walkable at y ≈ 4.0.
        let lower_seg = find_path(&grid, [0.0, 4.1, -8.0], [0.0, 4.1, -3.0]);
        assert!(lower_seg.found, "expected lower bridge south segment path");
        assert!(
            lower_seg
                .waypoints
                .iter()
                .all(|p| (p[1] - 4.0).abs() < 0.05),
            "lower bridge waypoints should stay at y=4.0, got {:?}",
            lower_seg.waypoints
        );

        // Ramp connects y = 0.0 to y = 4.0.
        let ramp_climb = find_path(&grid, [4.0, 0.1, -5.0], [4.0, 4.1, 5.0]);
        assert!(ramp_climb.found, "expected ramp path from y=0 to y=4");
        assert!(ramp_climb.waypoints.last().unwrap()[1] >= 3.9);
    }

    #[test]
    fn z08_stepped_staircase_030m_and_040m_risers_with_obstacles_succeeds() {
        for riser in [0.30_f32, 0.40_f32] {
            let tread = 0.80_f32;
            let steps = 12usize;
            let top_y = steps as f32 * riser;
            let stairs_end_z = steps as f32 * tread;
            let bounds = Bounds3 {
                min: [-4.0, -1.0, -4.0],
                max: [4.0, top_y + 3.0, stairs_end_z + 4.0],
            };
            let mut surfaces = vec![
                // Bottom landing
                NavSurface::new([-3.0, -0.5, -4.0], [3.0, 0.0, 0.0]),
                // Top landing
                NavSurface::new(
                    [-3.0, top_y - 0.5, stairs_end_z],
                    [3.0, top_y, stairs_end_z + 4.0],
                ),
            ];
            let mut obstacles = vec![
                NavObstacle::new([-3.0, -0.5, -4.0], [3.0, 0.0, 0.0]),
                NavObstacle::new(
                    [-3.0, top_y - 0.5, stairs_end_z],
                    [3.0, top_y, stairs_end_z + 4.0],
                ),
            ];
            for s in 1..=steps {
                let y = s as f32 * riser;
                let z0 = (s - 1) as f32 * tread;
                let z1 = s as f32 * tread;
                surfaces.push(NavSurface::new([-2.0, 0.0, z0], [2.0, y, z1]));
                obstacles.push(NavObstacle::new([-2.0, 0.0, z0], [2.0, y, z1]));
            }

            let grid = NavGrid::build_3d_layered(
                &bounds, 0.5, 0.5, 1.75, &surfaces, &obstacles, None, 40.0,
            );

            let path = find_path(&grid, [0.0, 0.0, -2.0], [0.0, top_y, stairs_end_z + 2.0]);
            assert!(
                path.found,
                "12-step staircase with {riser}m riser / {tread}m tread and agent_radius=0.5 should be traversable"
            );
            assert!(
                (path.waypoints.last().unwrap()[1] - top_y).abs() < 0.05,
                "expected top landing y={top_y}, got {:?}",
                path.waypoints
            );

            // Verify a genuinely tall barrier wall across the bottom landing still blocks traversal.
            let mut blocked_obstacles = obstacles;
            blocked_obstacles.push(NavObstacle::new([-3.5, 0.0, -1.2], [3.5, 1.0, -0.7]));
            let blocked_grid = NavGrid::build_3d_layered(
                &bounds,
                0.5,
                0.5,
                1.75,
                &surfaces,
                &blocked_obstacles,
                None,
                40.0,
            );
            let blocked_path = find_path(
                &blocked_grid,
                [0.0, 0.0, -2.5],
                [0.0, top_y, stairs_end_z + 2.0],
            );
            assert!(
                !blocked_path.found,
                "1.0m wall barrier across landing must still block path"
            );
        }
    }

    #[test]
    fn z08_narrow_05m_and_035m_bridges_are_walkable() {
        for bridge_w in [0.50_f32, 0.35_f32] {
            let half_w = bridge_w * 0.5;
            let bounds = Bounds3 {
                min: [-4.0, -1.0, -6.0],
                max: [4.0, 4.0, 6.0],
            };
            let surfaces = vec![
                NavSurface::new([-3.0, -0.5, -5.5], [3.0, 0.0, -2.0]),
                NavSurface::new([-half_w, -0.5, -2.0], [half_w, 0.0, 2.0]),
                NavSurface::new([-3.0, -0.5, 2.0], [3.0, 0.0, 5.5]),
            ];
            let obstacles = vec![
                NavObstacle::new([-3.0, -0.5, -5.5], [3.0, 0.0, -2.0]),
                NavObstacle::new([-half_w, -0.5, -2.0], [half_w, 0.0, 2.0]),
                NavObstacle::new([-3.0, -0.5, 2.0], [3.0, 0.0, 5.5]),
            ];
            let grid = NavGrid::build_3d_layered(
                &bounds, 0.5, 0.5, 1.75, &surfaces, &obstacles, None, 40.0,
            );
            let path = find_path(&grid, [0.0, 0.0, -4.0], [0.0, 0.0, 4.0]);
            assert!(
                path.found,
                "narrow {bridge_w}m bridge with agent_radius=0.5 should be traversable"
            );
            assert!(
                path.waypoints.iter().all(|p| p[0].abs() <= 0.6),
                "path should cross along bridge centerline, got {:?}",
                path.waypoints
            );
        }
    }

    #[test]
    fn v27_off_mesh_links_cost_zones_and_carving_obstacles() {
        use crate::grid::{NavCostZone, NavOffMeshLink};

        let bounds = Bounds3 {
            min: [-8.0, -1.0, -8.0],
            max: [8.0, 2.0, 8.0],
        };
        // Full wall dividing x < 0 from x > 0.
        let wall = vec![NavObstacle::new([-0.4, -1.0, -8.0], [0.4, 2.0, 8.0])];
        let mut grid = NavGrid::build(SceneSpace::ThreeD, &bounds, 0.5, 0.25, &wall, None, 40.0);
        assert!(!find_path(&grid, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]).found);

        // One-way off-mesh link crosses from -2 to +2 only in forward direction.
        grid.set_links(vec![NavOffMeshLink {
            start: [-2.0, 0.0, 0.0],
            end: [2.0, 0.0, 0.0],
            cost: 1.5,
            bidirectional: false,
        }]);
        let fwd = find_path(&grid, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);
        assert!(fwd.found, "one-way link should bridge -4 to +4");
        assert!(
            !find_path(&grid, [4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]).found,
            "one-way link must not allow reverse traversal"
        );

        // Cost zone spanning center strip forces path detour around z = 0.
        let mut cost_grid = NavGrid::build(SceneSpace::ThreeD, &bounds, 0.5, 0.0, &[], None, 40.0);
        cost_grid.apply_cost_zones(&[NavCostZone {
            min: [-1.5, -1.0, -2.5],
            max: [1.5, 2.0, 2.5],
            is_sphere: false,
            center: [0.0, 0.0, 0.0],
            radius: 2.0,
            cost_multiplier: 12.0,
        }]);
        let detoured = find_path(&cost_grid, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);
        assert!(detoured.found);
        assert!(
            detoured.waypoints.iter().any(|p| p[2].abs() >= 2.0),
            "path should detour around 12x hazard zone, got {:?}",
            detoured.waypoints
        );
    }
}
