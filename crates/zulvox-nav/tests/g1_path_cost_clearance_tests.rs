use zulvox_contract::{Bounds3, SceneSpace};
use zulvox_nav::{
    NavCostZone, NavGrid, NavObstacle, NavOffMeshLink, NavSurface, find_path, find_path_dijkstra,
};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
    lo + (hi - lo) * u
}

#[test]
fn g1_repro_cheap_one_way_link_yields_exact_cost_1_5() {
    let bounds = Bounds3 {
        min: [0.0, 0.0, -1.0],
        max: [12.0, 4.0, 1.0],
    };
    let mut grid = NavGrid::build(SceneSpace::TwoD, &bounds, 1.0, 0.0, &[], None, 90.0);
    grid.set_links(vec![NavOffMeshLink {
        start: [0.5, 1.5, 0.0],
        end: [10.5, 1.5, 0.0],
        cost: 0.5,
        bidirectional: false,
    }]);

    let astar = find_path(&grid, [1.5, 1.5, 0.0], [10.5, 1.5, 0.0]);
    let dijk = find_path_dijkstra(&grid, [1.5, 1.5, 0.0], [10.5, 1.5, 0.0]);

    assert!(astar.found);
    assert!(dijk.found);
    assert!(
        (astar.total_cost - 1.5).abs() < 1e-4,
        "expected total cost 1.5 via left step (1.0) + portal (0.5), got {} (waypoints={:?})",
        astar.total_cost,
        astar.waypoints
    );
    assert!(
        (astar.total_cost - dijk.total_cost).abs() < 1e-4,
        "A* cost {} must match Dijkstra cost {}",
        astar.total_cost,
        dijk.total_cost
    );
    assert!(
        astar
            .waypoints
            .iter()
            .any(|p| (p[0] - 0.5).abs() < 1e-3 && (p[1] - 1.5).abs() < 1e-3),
        "smoothed path must preserve link start [0.5, 1.5], got {:?}",
        astar.waypoints
    );

    // Reverse query cannot use the one-way link, so it takes the 9-cell walk costing 9.0.
    let rev = find_path(&grid, [10.5, 1.5, 0.0], [1.5, 1.5, 0.0]);
    let rev_dijk = find_path_dijkstra(&grid, [10.5, 1.5, 0.0], [1.5, 1.5, 0.0]);
    assert!(rev.found);
    assert!((rev.total_cost - 9.0).abs() < 1e-4);
    assert!((rev.total_cost - rev_dijk.total_cost).abs() < 1e-4);
}

#[test]
fn g1_cost_zones_discount_below_one_and_overlap_stacking() {
    let bounds = Bounds3 {
        min: [0.0, 0.0, -1.0],
        max: [12.0, 7.0, 1.0],
    };
    let mut grid = NavGrid::build(SceneSpace::TwoD, &bounds, 1.0, 0.0, &[], None, 90.0);
    assert_eq!(grid.min_cell_cost(), 1.0);

    // Fast road (< 1.0 discount) at y in [4.0, 6.0], overlapping another 0.5 discount at x in [4.0, 7.0],
    // plus a 4.0 mud zone overlapping x in [8.0, 10.0], y in [4.0, 6.0].
    grid.apply_cost_zones(&[
        NavCostZone {
            min: [1.0, 4.0, -1.0],
            max: [10.0, 6.0, 1.0],
            is_sphere: false,
            center: [0.0; 3],
            radius: 0.0,
            cost_multiplier: 0.25,
        },
        NavCostZone {
            min: [4.0, 4.0, -1.0],
            max: [7.0, 6.0, 1.0],
            is_sphere: false,
            center: [0.0; 3],
            radius: 0.0,
            cost_multiplier: 0.5,
        },
        NavCostZone {
            min: [8.0, 4.0, -1.0],
            max: [10.0, 6.0, 1.0],
            is_sphere: false,
            center: [0.0; 3],
            radius: 0.0,
            cost_multiplier: 4.0,
        },
    ]);

    assert!(
        (grid.min_cell_cost() - 0.125).abs() < 1e-5,
        "expected stacked 0.25 * 0.5 = 0.125 min_cell_cost, got {}",
        grid.min_cell_cost()
    );
    let c_single = grid.cell_cost(grid.index(2, 4));
    let c_double = grid.cell_cost(grid.index(5, 4));
    let c_mixed = grid.cell_cost(grid.index(9, 4));
    let c_default = grid.cell_cost(grid.index(2, 1));
    assert!((c_single - 0.25).abs() < 1e-5);
    assert!((c_double - 0.125).abs() < 1e-5);
    assert!((c_mixed - 1.0).abs() < 1e-5);
    assert!((c_default - 1.0).abs() < 1e-5);

    // Detour through a cheap 0.15 road at y = 4.5 instead of walking straight along y = 1.5 (cost 1.0).
    let mut road_grid = NavGrid::build(SceneSpace::TwoD, &bounds, 1.0, 0.0, &[], None, 90.0);
    road_grid.apply_cost_zones(&[NavCostZone {
        min: [1.0, 3.0, -1.0],
        max: [10.0, 4.0, 1.0],
        is_sphere: false,
        center: [0.0; 3],
        radius: 0.0,
        cost_multiplier: 0.15,
    }]);

    let astar = find_path(&road_grid, [1.5, 1.5, 0.0], [10.5, 1.5, 0.0]);
    let dijk = find_path_dijkstra(&road_grid, [1.5, 1.5, 0.0], [10.5, 1.5, 0.0]);
    assert!(astar.found && dijk.found);
    assert!(
        (astar.total_cost - dijk.total_cost).abs() < 1e-4,
        "A* cost {} != Dijkstra cost {}",
        astar.total_cost,
        dijk.total_cost
    );
    assert!(
        astar.total_cost < 9.0,
        "expected detour through 0.15 discount road to beat 9.0 straight path, got {}",
        astar.total_cost
    );
    assert!(
        astar.waypoints.iter().any(|p| p[1] >= 3.0),
        "smoothing must preserve detour into y >= 3.0 discount corridor, got {:?}",
        astar.waypoints
    );
}

#[test]
fn g1_dijkstra_parity_across_seeded_2d_and_3d_maps() {
    let mut rng = 0x5EED_6100_0000_0042_u64;

    // 2D seeded random maps with obstacles, <1.0 discounts, >1.0 hazards, and discounted links.
    for case in 0..24 {
        let bounds = Bounds3 {
            min: [0.0, 0.0, -1.0],
            max: [16.0, 12.0, 1.0],
        };
        let mut obstacles = Vec::new();
        for _ in 0..6 {
            let x = rand_f32(&mut rng, 2.0, 13.0);
            let y = rand_f32(&mut rng, 1.0, 10.0);
            obstacles.push(NavObstacle::new([x, y, -1.0], [x + 1.2, y + 1.2, 1.0]));
        }
        let mut grid = NavGrid::build(SceneSpace::TwoD, &bounds, 1.0, 0.0, &obstacles, None, 90.0);

        let mut zones = Vec::new();
        for z in 0..4 {
            let x0 = rand_f32(&mut rng, 1.0, 10.0);
            let y0 = rand_f32(&mut rng, 1.0, 7.0);
            let mult = if z % 2 == 0 {
                rand_f32(&mut rng, 0.1, 0.7)
            } else {
                rand_f32(&mut rng, 1.5, 6.0)
            };
            zones.push(NavCostZone {
                min: [x0, y0, -1.0],
                max: [x0 + 4.0, y0 + 3.0, 1.0],
                is_sphere: false,
                center: [0.0; 3],
                radius: 0.0,
                cost_multiplier: mult,
            });
        }
        grid.apply_cost_zones(&zones);

        let mut links = Vec::new();
        for l in 0..3 {
            links.push(NavOffMeshLink {
                start: [
                    rand_f32(&mut rng, 0.5, 15.5),
                    rand_f32(&mut rng, 0.5, 11.5),
                    0.0,
                ],
                end: [
                    rand_f32(&mut rng, 0.5, 15.5),
                    rand_f32(&mut rng, 0.5, 11.5),
                    0.0,
                ],
                cost: rand_f32(&mut rng, 0.2, 3.0),
                bidirectional: l % 2 == 0,
            });
        }
        grid.set_links(links);

        let from = [
            rand_f32(&mut rng, 0.5, 3.5),
            rand_f32(&mut rng, 0.5, 11.5),
            0.0,
        ];
        let to = [
            rand_f32(&mut rng, 12.5, 15.5),
            rand_f32(&mut rng, 0.5, 11.5),
            0.0,
        ];
        let astar = find_path(&grid, from, to);
        let dijk = find_path_dijkstra(&grid, from, to);
        assert_eq!(
            astar.found, dijk.found,
            "2D case {case} reachability mismatch"
        );
        if astar.found {
            assert!(
                (astar.total_cost - dijk.total_cost).abs() <= 1e-3,
                "2D case {case}: A* cost {} vs Dijkstra cost {}",
                astar.total_cost,
                dijk.total_cost
            );
        }
    }

    // 3D layered seeded maps with multi-deck surfaces, obstacles, <1.0/ >1.0 zones, and links.
    for case in 0..24 {
        let bounds = Bounds3 {
            min: [-8.0, -1.0, -8.0],
            max: [8.0, 8.0, 8.0],
        };
        let surfaces = vec![
            NavSurface::new([-8.0, -0.5, -8.0], [8.0, 0.0, 8.0]),
            NavSurface::new([-4.0, 2.5, -4.0], [4.0, 3.0, 4.0]),
        ];
        let mut obstacles = vec![NavObstacle::new([-4.0, 2.5, -4.0], [4.0, 3.0, 4.0])];
        for _ in 0..4 {
            let x = rand_f32(&mut rng, -5.0, 3.5);
            let z = rand_f32(&mut rng, -5.0, 3.5);
            obstacles.push(NavObstacle::new([x, 0.0, z], [x + 1.4, 2.0, z + 1.4]));
        }
        let mut grid =
            NavGrid::build_3d_layered(&bounds, 1.0, 0.2, 1.75, &surfaces, &obstacles, None, 45.0);
        grid.apply_cost_zones(&[
            NavCostZone {
                min: [-6.0, -1.0, -2.0],
                max: [6.0, 5.0, 2.0],
                is_sphere: false,
                center: [0.0; 3],
                radius: 0.0,
                cost_multiplier: rand_f32(&mut rng, 0.15, 0.6),
            },
            NavCostZone {
                min: [-2.0, -1.0, -6.0],
                max: [2.0, 5.0, 6.0],
                is_sphere: false,
                center: [0.0; 3],
                radius: 0.0,
                cost_multiplier: rand_f32(&mut rng, 1.5, 5.0),
            },
        ]);
        grid.set_links(vec![
            NavOffMeshLink {
                start: [-5.5, 0.0, 0.0],
                end: [0.0, 3.0, 0.0],
                cost: rand_f32(&mut rng, 0.3, 2.0),
                bidirectional: case % 2 == 0,
            },
            NavOffMeshLink {
                start: [0.0, 3.0, 0.0],
                end: [5.5, 0.0, 0.0],
                cost: rand_f32(&mut rng, 0.3, 2.0),
                bidirectional: true,
            },
        ]);

        let from = [-6.5, 0.0, rand_f32(&mut rng, -6.0, 6.0)];
        let to = [6.5, 0.0, rand_f32(&mut rng, -6.0, 6.0)];
        let astar = find_path(&grid, from, to);
        let dijk = find_path_dijkstra(&grid, from, to);
        assert_eq!(
            astar.found, dijk.found,
            "3D case {case} reachability mismatch"
        );
        if astar.found {
            assert!(
                (astar.total_cost - dijk.total_cost).abs() <= 1e-3,
                "3D case {case}: A* cost {} vs Dijkstra cost {}",
                astar.total_cost,
                dijk.total_cost
            );
        }
    }
}

#[test]
fn g1_narrow_corridor_clearance_order_independence() {
    let bounds = Bounds3 {
        min: [-6.0, -1.0, -6.0],
        max: [6.0, 3.0, 6.0],
    };
    // Wall along x = 0 with a single 1.0m gap at z in [-0.5, 0.5].
    let obstacles = [
        NavObstacle::new([-0.5, 0.0, -6.0], [0.5, 2.5, -0.5]),
        NavObstacle::new([-0.5, 0.0, 0.5], [0.5, 2.5, 6.0]),
    ];

    let build_for = |radius: f32| {
        NavGrid::build(
            SceneSpace::ThreeD,
            &bounds,
            0.25,
            radius,
            &obstacles,
            None,
            45.0,
        )
    };

    // Order A: small (0.25m) then large (1.0m)
    let small_a = build_for(0.25);
    let large_a = build_for(1.0);
    let res_small_a = find_path(&small_a, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);
    let res_large_a = find_path(&large_a, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);

    // Order B: large (1.0m) then small (0.25m)
    let large_b = build_for(1.0);
    let small_b = build_for(0.25);
    let res_large_b = find_path(&large_b, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);
    let res_small_b = find_path(&small_b, [-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);

    assert!(res_small_a.found, "0.25m agent should fit through 1.0m gap");
    assert!(
        !res_large_a.found,
        "1.0m radius (2.0m diameter) agent must not fit through 1.0m gap"
    );
    assert_eq!(res_small_a, res_small_b);
    assert_eq!(res_large_a, res_large_b);
}

#[test]
fn g1_smoothing_preserves_links_and_discounts_in_2d_and_3d_layered() {
    // 2D: wall separates x<6 from x>6 except a portal from [4.5, 1.5] -> [8.5, 4.5] (cost 0.4),
    // plus a 0.2 discount corridor on the left side.
    let bounds_2d = Bounds3 {
        min: [0.0, 0.0, -1.0],
        max: [12.0, 8.0, 1.0],
    };
    let wall_2d = [NavObstacle::new([5.5, 0.0, -1.0], [6.5, 8.0, 1.0])];
    let mut grid_2d = NavGrid::build(SceneSpace::TwoD, &bounds_2d, 1.0, 0.0, &wall_2d, None, 90.0);
    grid_2d.apply_cost_zones(&[NavCostZone {
        min: [1.0, 3.0, -1.0],
        max: [5.0, 4.0, 1.0],
        is_sphere: false,
        center: [0.0; 3],
        radius: 0.0,
        cost_multiplier: 0.2,
    }]);
    grid_2d.set_links(vec![NavOffMeshLink {
        start: [4.5, 3.5, 0.0],
        end: [8.5, 4.5, 0.0],
        cost: 0.4,
        bidirectional: false,
    }]);

    let res_2d = find_path(&grid_2d, [1.5, 1.5, 0.0], [10.5, 1.5, 0.0]);
    let dijk_2d = find_path_dijkstra(&grid_2d, [1.5, 1.5, 0.0], [10.5, 1.5, 0.0]);
    assert!(res_2d.found);
    assert!((res_2d.total_cost - dijk_2d.total_cost).abs() < 1e-4);
    assert!(
        res_2d
            .waypoints
            .iter()
            .any(|p| (p[0] - 4.5).abs() < 1e-3 && (p[1] - 3.5).abs() < 1e-3),
        "2D smoothing must keep portal start, got {:?}",
        res_2d.waypoints
    );
    assert!(
        res_2d
            .waypoints
            .iter()
            .any(|p| (p[0] - 8.5).abs() < 1e-3 && (p[1] - 4.5).abs() < 1e-3),
        "2D smoothing must keep portal end, got {:?}",
        res_2d.waypoints
    );

    // 3D layered: two disconnected platforms bridged by an off-mesh link + discounted approach.
    let bounds_3d = Bounds3 {
        min: [0.0, -1.0, 0.0],
        max: [12.0, 6.0, 8.0],
    };
    let surfaces = vec![
        NavSurface::new([0.0, -0.5, 0.0], [5.0, 0.0, 8.0]),
        NavSurface::new([7.0, 1.5, 0.0], [12.0, 2.0, 8.0]),
    ];
    let mut grid_3d =
        NavGrid::build_3d_layered(&bounds_3d, 1.0, 0.0, 1.75, &surfaces, &[], None, 45.0);
    grid_3d.apply_cost_zones(&[NavCostZone {
        min: [1.0, -1.0, 5.0],
        max: [5.0, 4.0, 6.0],
        is_sphere: false,
        center: [0.0; 3],
        radius: 0.0,
        cost_multiplier: 0.15,
    }]);
    grid_3d.set_links(vec![NavOffMeshLink {
        start: [4.5, 0.0, 5.5],
        end: [7.5, 2.0, 5.5],
        cost: 0.5,
        bidirectional: false,
    }]);

    let res_3d = find_path(&grid_3d, [1.5, 0.0, 1.5], [10.5, 2.0, 1.5]);
    let dijk_3d = find_path_dijkstra(&grid_3d, [1.5, 0.0, 1.5], [10.5, 2.0, 1.5]);
    assert!(res_3d.found);
    assert!((res_3d.total_cost - dijk_3d.total_cost).abs() < 1e-4);
    assert!(
        res_3d
            .waypoints
            .iter()
            .any(|p| (p[0] - 4.5).abs() < 1e-3 && (p[2] - 5.5).abs() < 1e-3),
        "3D layered smoothing must keep link start, got {:?}",
        res_3d.waypoints
    );
    assert!(
        res_3d.waypoints.iter().any(|p| (p[0] - 7.5).abs() < 1e-3
            && (p[2] - 5.5).abs() < 1e-3
            && (p[1] - 2.0).abs() < 1e-3),
        "3D layered smoothing must keep link end, got {:?}",
        res_3d.waypoints
    );
    assert!(
        res_3d.waypoints.len() < res_3d.raw_cells,
        "3D layered smoothing should still collapse redundant collinear steps on segments: {} vs {}",
        res_3d.waypoints.len(),
        res_3d.raw_cells
    );
}
