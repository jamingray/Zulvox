use zulvox_contract::{Bounds3, SceneSpace};
use zulvox_nav::{
    NavCostZone, NavGrid, NavObstacle, NavOffMeshLink, find_path, find_path_dijkstra,
};

#[test]
fn g1_challenger_overlapping_discounts_05_025_20_and_long_portal_vs_dijkstra() {
    let bounds = Bounds3 {
        min: [0.0, 0.0, -1.0],
        max: [40.0, 12.0, 1.0],
    };
    let mut grid = NavGrid::build(SceneSpace::TwoD, &bounds, 1.0, 0.0, &[], None, 90.0);

    // Three overlapping zones covering [4..36, 4..8]:
    // 0.5 * 0.25 * 2.0 = 0.25 net multiplier!
    // Also a pure 2.0 penalty belt along [2..38, 1..3] right across the direct start-to-goal line.
    grid.apply_cost_zones(&[
        NavCostZone {
            min: [4.0, 4.0, -1.0],
            max: [36.0, 8.0, 1.0],
            is_sphere: false,
            center: [0.0; 3],
            radius: 0.0,
            cost_multiplier: 0.5,
        },
        NavCostZone {
            min: [4.0, 4.0, -1.0],
            max: [36.0, 8.0, 1.0],
            is_sphere: false,
            center: [0.0; 3],
            radius: 0.0,
            cost_multiplier: 0.25,
        },
        NavCostZone {
            min: [4.0, 4.0, -1.0],
            max: [36.0, 8.0, 1.0],
            is_sphere: false,
            center: [0.0; 3],
            radius: 0.0,
            cost_multiplier: 2.0,
        },
        NavCostZone {
            min: [3.0, 0.0, -1.0],
            max: [37.0, 3.0, 1.0],
            is_sphere: false,
            center: [0.0; 3],
            radius: 0.0,
            cost_multiplier: 2.0,
        },
    ]);

    // Verify exact stacked cost = 0.5 * 0.25 * 2.0 = 0.25 inside overlap.
    let stacked_cell = grid.cell_cost(grid.index(10, 5));
    assert!(
        (stacked_cell - 0.25).abs() < 1e-5,
        "expected 0.5 * 0.25 * 2.0 = 0.25, got {stacked_cell}"
    );
    let penalty_cell = grid.cell_cost(grid.index(10, 1));
    assert!(
        (penalty_cell - 2.0).abs() < 1e-5,
        "expected 2.0 penalty cell, got {penalty_cell}"
    );

    // Without portal: A* must detour up into the 0.25 stacked discount lane and match Dijkstra.
    let from = [1.5, 1.5, 0.0];
    let to = [38.5, 1.5, 0.0];
    let no_portal_astar = find_path(&grid, from, to);
    let no_portal_dijk = find_path_dijkstra(&grid, from, to);
    assert!(no_portal_astar.found && no_portal_dijk.found);
    assert!(
        (no_portal_astar.total_cost - no_portal_dijk.total_cost).abs() < 1e-3,
        "A* {} != Dijkstra {} on overlapping 0.5*0.25*2.0 discount map",
        no_portal_astar.total_cost,
        no_portal_dijk.total_cost
    );
    assert!(
        no_portal_astar.waypoints.iter().any(|p| p[1] >= 4.0),
        "smoothing must preserve detour into y>=4.0 discount zone: {:?}",
        no_portal_astar.waypoints
    );

    // Now add a long-distance cheap one-way portal from [2.5, 9.5] -> [37.5, 9.5] costing 0.25.
    grid.set_links(vec![NavOffMeshLink {
        start: [2.5, 9.5, 0.0],
        end: [37.5, 9.5, 0.0],
        cost: 0.25,
        bidirectional: false,
    }]);

    let portal_astar = find_path(&grid, from, to);
    let portal_dijk = find_path_dijkstra(&grid, from, to);
    assert!(portal_astar.found && portal_dijk.found);
    assert!(
        (portal_astar.total_cost - portal_dijk.total_cost).abs() < 1e-3,
        "portal A* {} != Dijkstra {}",
        portal_astar.total_cost,
        portal_dijk.total_cost
    );
    assert!(
        portal_astar.total_cost < no_portal_astar.total_cost,
        "long-distance cheap portal ({}) should beat walking ({})",
        portal_astar.total_cost,
        no_portal_astar.total_cost
    );
    assert!(
        portal_astar
            .waypoints
            .iter()
            .any(|p| (p[0] - 2.5).abs() < 1e-3 && (p[1] - 9.5).abs() < 1e-3),
        "smoothed path must preserve portal entry [2.5, 9.5]: {:?}",
        portal_astar.waypoints
    );
    assert!(
        portal_astar
            .waypoints
            .iter()
            .any(|p| (p[0] - 37.5).abs() < 1e-3 && (p[1] - 9.5).abs() < 1e-3),
        "smoothed path must preserve portal exit [37.5, 9.5]: {:?}",
        portal_astar.waypoints
    );

    // Reverse query cannot take the one-way portal, so it must still match Dijkstra via the 0.25 discount lane!
    let rev_astar = find_path(&grid, to, from);
    let rev_dijk = find_path_dijkstra(&grid, to, from);
    assert!(rev_astar.found && rev_dijk.found);
    assert!(
        (rev_astar.total_cost - rev_dijk.total_cost).abs() < 1e-3,
        "reverse A* {} != Dijkstra {}",
        rev_astar.total_cost,
        rev_dijk.total_cost
    );
    assert!((rev_astar.total_cost - no_portal_dijk.total_cost).abs() < 1e-3);
}

#[test]
fn g1_challenger_narrow_corridor_clearance_inversion_multi_radius() {
    let bounds = Bounds3 {
        min: [-8.0, -1.0, -8.0],
        max: [8.0, 3.0, 8.0],
    };
    // Gap along z in [-0.475, 0.475] = 0.95m wide.
    // r=0.20m (diameter 0.40m) -> fits.
    // r=0.45m (diameter 0.90m) -> fits at 0.25m cell grid? Let's check r=0.20m vs r=0.75m!
    let obstacles = [
        NavObstacle::new([-0.5, 0.0, -8.0], [0.5, 2.5, -0.475]),
        NavObstacle::new([-0.5, 0.0, 0.475], [0.5, 2.5, 8.0]),
    ];

    let g_small = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        0.25,
        0.20,
        &obstacles,
        None,
        45.0,
    );
    let g_large = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        0.25,
        0.75,
        &obstacles,
        None,
        45.0,
    );

    let p_small = find_path(&g_small, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);
    let p_large = find_path(&g_large, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);

    assert!(p_small.found, "0.20m agent must pass 0.95m corridor");
    assert!(
        !p_large.found,
        "0.75m agent must be blocked by 0.95m corridor"
    );
}
