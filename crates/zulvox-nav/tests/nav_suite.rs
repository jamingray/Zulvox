use zulvox_contract::{Bounds3, NavAgentComponent, NavAgentMode, SceneSpace};
use zulvox_nav::{
    NavAgentState, NavGrid, NavObstacle, compute_agent_steering, find_path, smooth_path,
};
use zulvox_terrain::HeightfieldGrid;

fn bounds_3d(min_x: f32, max_x: f32, min_z: f32, max_z: f32) -> Bounds3 {
    Bounds3 {
        min: [min_x, -1.0, min_z],
        max: [max_x, 4.0, max_z],
    }
}

fn bounds_2d(min_x: f32, max_x: f32, min_y: f32, max_y: f32) -> Bounds3 {
    Bounds3 {
        min: [min_x, min_y, -1.0],
        max: [max_x, max_y, 1.0],
    }
}

#[test]
fn wall_detour_3d_astar_and_smoothing() {
    let bounds = bounds_3d(-8.0, 8.0, -8.0, 8.0);
    // Vertical wall centered at x=0 spanning z=[-4.0, 4.0].
    let obstacles = [NavObstacle::new([-0.5, 0.0, -4.0], [0.5, 3.0, 4.0])];
    let grid = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        0.5,
        0.45,
        &obstacles,
        None,
        45.0,
    );

    let from = [-5.0, 0.0, 0.0];
    let to = [5.0, 0.0, 0.0];
    let result = find_path(&grid, from, to);

    assert!(result.found, "path around finite wall should succeed");
    assert!(result.raw_cells > 20, "detour should traverse many cells");
    assert!(
        result.waypoints.len() < result.raw_cells,
        "smoothing should collapse collinear spans: {} vs {}",
        result.waypoints.len(),
        result.raw_cells
    );
    assert!(
        result.waypoints.len() <= 8,
        "smoothed wall detour should have few waypoints, got {:?}",
        result.waypoints
    );

    // Every smoothed segment must respect obstacle clearance.
    for pair in result.waypoints.windows(2) {
        let a = grid.world_to_cell(pair[0]).expect("wp inside grid");
        let b = grid.world_to_cell(pair[1]).expect("wp inside grid");
        assert!(
            grid.line_of_sight(a, b),
            "segment {:?} -> {:?} must have clear LOS",
            a,
            b
        );
    }

    // Verify smooth_path is idempotent on an already smoothed sequence.
    let cells: Vec<(usize, usize)> = result
        .waypoints
        .iter()
        .map(|&p| grid.world_to_cell(p).unwrap())
        .collect();
    assert_eq!(smooth_path(&grid, &cells), cells);
}

#[test]
fn terrain_cliff_ridge_forces_detour_through_lower_pass() {
    let width = 33u32;
    let depth = 33u32;
    let size = [16.0_f32, 16.0_f32];
    let mut heights = vec![0.0_f32; (width * depth) as usize];

    for iz in 0..depth {
        let z = -size[1] * 0.5 + (iz as f32 / (depth - 1) as f32) * size[1];
        for ix in 0..width {
            let x = -size[0] * 0.5 + (ix as f32 / (width - 1) as f32) * size[0];
            // Steep narrow ridge running along x=0, leaving a low pass for z > 3.5.
            let ridge = if z <= 3.0 {
                let d = x.abs();
                if d < 1.5 { 6.0 * (1.0 - d / 1.5) } else { 0.0 }
            } else {
                0.0
            };
            // Gentle global ramp in +Z so smoothed Y heights visibly vary on terrain.
            let ramp = (z + 8.0) * 0.05;
            heights[(iz * width + ix) as usize] = ridge + ramp;
        }
    }

    let terrain = HeightfieldGrid {
        width,
        depth,
        size,
        heights,
    };
    let bounds = bounds_3d(-8.0, 8.0, -8.0, 8.0);
    let grid = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        0.5,
        0.0,
        &[],
        Some(&terrain),
        30.0,
    );

    let center_ridge = grid.world_to_cell([0.0, 0.0, 0.0]).unwrap();
    assert!(
        !grid.is_walkable(center_ridge),
        "steep ridge spine should be marked unwalkable"
    );

    let path = find_path(&grid, [-5.0, 0.0, -2.0], [5.0, 0.0, -2.0]);
    assert!(path.found, "path should detour through the lower pass");
    assert!(
        path.waypoints.iter().any(|p| p[2] > 2.5),
        "expected detour south around cliff ridge, got {:?}",
        path.waypoints
    );

    for wp in &path.waypoints {
        let expected_y = terrain.sample_height(wp[0], wp[2]);
        assert!(
            (wp[1] - expected_y).abs() < 0.15,
            "waypoint Y {:.3} should match terrain {:.3} at ({:.2}, {:.2})",
            wp[1],
            expected_y,
            wp[0],
            wp[2]
        );
    }
}

#[test]
fn maze_2d_u_wall_detour() {
    let bounds = bounds_2d(0.0, 12.0, 0.0, 10.0);
    // U-shaped wall opening toward -X: right bar + top bar + bottom bar.
    let obstacles = [
        NavObstacle::new([7.0, 2.0, -1.0], [8.0, 8.0, 1.0]),
        NavObstacle::new([3.0, 7.0, -1.0], [8.0, 8.0, 1.0]),
        NavObstacle::new([3.0, 2.0, -1.0], [8.0, 3.0, 1.0]),
    ];
    let grid = NavGrid::build(SceneSpace::TwoD, &bounds, 0.5, 0.25, &obstacles, None, 90.0);

    // Start inside the pocket, goal behind the closed end of the U.
    let path = find_path(&grid, [5.5, 5.0, 0.0], [10.0, 5.0, 0.0]);
    assert!(path.found, "2D agent should escape U-wall opening");
    assert!(
        path.waypoints.iter().any(|p| p[0] < 3.0),
        "path must exit west around U-wall, got {:?}",
        path.waypoints
    );
    assert!(
        path.waypoints.iter().all(|p| p[2] == 0.0),
        "2D waypoints must stay on z=0"
    );
}

#[test]
fn boxed_in_target_is_unreachable() {
    let bounds = bounds_3d(-6.0, 6.0, -6.0, 6.0);
    let obstacles = [
        NavObstacle::new([-2.0, 0.0, -2.0], [2.0, 2.0, -1.5]),
        NavObstacle::new([-2.0, 0.0, 1.5], [2.0, 2.0, 2.0]),
        NavObstacle::new([-2.0, 0.0, -2.0], [-1.5, 2.0, 2.0]),
        NavObstacle::new([1.5, 0.0, -2.0], [2.0, 2.0, 2.0]),
    ];
    let grid = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        0.5,
        0.3,
        &obstacles,
        None,
        45.0,
    );

    let result = find_path(&grid, [-4.5, 0.0, -4.5], [0.0, 0.0, 0.0]);
    assert!(!result.found, "closed room must be unreachable");
    assert!(result.waypoints.is_empty());
    assert!(result.expanded > 0);
}

#[test]
fn pathfinding_and_steering_are_byte_identical_deterministic() {
    let bounds = bounds_3d(-10.0, 10.0, -10.0, 10.0);
    let obstacles = [
        NavObstacle::new([-1.0, 0.0, -4.0], [1.0, 2.0, 3.0]),
        NavObstacle::new([3.0, 0.0, -1.0], [4.5, 2.0, 6.0]),
    ];
    let grid_a = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        0.5,
        0.4,
        &obstacles,
        None,
        45.0,
    );
    let grid_b = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        0.5,
        0.4,
        &obstacles,
        None,
        45.0,
    );

    let p_a = find_path(&grid_a, [-6.0, 0.0, 0.0], [7.0, 0.0, 2.0]);
    let p_b = find_path(&grid_b, [-6.0, 0.0, 0.0], [7.0, 0.0, 2.0]);
    assert_eq!(
        serde_json::to_vec(&p_a).unwrap(),
        serde_json::to_vec(&p_b).unwrap()
    );

    let wander = NavAgentComponent {
        mode: NavAgentMode::Wander,
        speed: 3.0,
        radius: 0.4,
        target: None,
        waypoints: Vec::new(),
        aggro_range: None,
        stop_distance: 0.5,
        loop_patrol: true,
    };
    let mut s_a = NavAgentState::default();
    let mut s_b = NavAgentState::default();
    for tick in 0..120 {
        let out_a =
            compute_agent_steering([-5.0, 0.0, 0.0], &wander, &mut s_a, None, &grid_a, tick);
        let out_b =
            compute_agent_steering([-5.0, 0.0, 0.0], &wander, &mut s_b, None, &grid_b, tick);
        assert_eq!(
            serde_json::to_vec(&out_a).unwrap(),
            serde_json::to_vec(&out_b).unwrap()
        );
        assert_eq!(s_a, s_b);
    }
}

#[test]
fn patrol_wraps_and_chase_respects_aggro_and_stop_distance() {
    let bounds = bounds_3d(-8.0, 8.0, -8.0, 8.0);
    let grid = NavGrid::build(SceneSpace::ThreeD, &bounds, 0.5, 0.3, &[], None, 45.0);

    let patrol = NavAgentComponent {
        mode: NavAgentMode::Patrol,
        speed: 4.0,
        radius: 0.3,
        target: None,
        waypoints: vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        aggro_range: None,
        stop_distance: 0.5,
        loop_patrol: true,
    };
    let mut state = NavAgentState::default();

    // Already at waypoint 0 -> advances to waypoint 1 and steers +X.
    let step1 = compute_agent_steering([0.0, 0.0, 0.0], &patrol, &mut state, None, &grid, 1);
    assert_eq!(state.waypoint_idx, 1);
    assert!(!step1.arrived);
    assert!(step1.velocity[0] > 3.5, "should move +X, got {:?}", step1);
    let yaw = step1.facing_yaw.expect("3D steering computes yaw");
    assert!((yaw + std::f32::consts::FRAC_PI_2).abs() < 1e-3);

    // At waypoint 1 with loop_patrol=true -> wraps back to waypoint 0 and steers -X.
    let step2 = compute_agent_steering([4.0, 0.0, 0.0], &patrol, &mut state, None, &grid, 2);
    assert_eq!(state.waypoint_idx, 0);
    assert!(
        step2.velocity[0] < -3.5,
        "should wrap and move -X, got {:?}",
        step2
    );

    // Chase mode: outside aggro -> stopped; inside aggro -> chases; inside stop_distance -> arrived.
    let chase = NavAgentComponent {
        mode: NavAgentMode::Chase,
        speed: 3.5,
        radius: 0.3,
        target: Some("player".to_string()),
        waypoints: Vec::new(),
        aggro_range: Some(5.0),
        stop_distance: 1.0,
        loop_patrol: false,
    };
    let mut cstate = NavAgentState::default();

    let far = compute_agent_steering(
        [0.0, 0.0, 0.0],
        &chase,
        &mut cstate,
        Some([6.0, 0.0, 0.0]),
        &grid,
        3,
    );
    assert_eq!(far.velocity, [0.0, 0.0, 0.0]);
    assert!(!far.arrived);

    let mid = compute_agent_steering(
        [0.0, 0.0, 0.0],
        &chase,
        &mut cstate,
        Some([0.0, 0.0, -4.0]),
        &grid,
        4,
    );
    assert!(!mid.arrived);
    assert!(
        mid.velocity[2] < -3.0,
        "should chase toward -Z, got {:?}",
        mid
    );
    assert!(mid.facing_yaw.unwrap().abs() < 1e-3, "-Z forward has yaw 0");

    let near = compute_agent_steering(
        [0.0, 0.0, 0.0],
        &chase,
        &mut cstate,
        Some([0.5, 0.0, 0.0]),
        &grid,
        5,
    );
    assert_eq!(near.velocity, [0.0, 0.0, 0.0]);
    assert!(near.arrived);

    // Idle mode, Flee mode, and 2D facing_yaw == None.
    let idle = NavAgentComponent {
        mode: NavAgentMode::Idle,
        ..chase.clone()
    };
    let idle_out = compute_agent_steering(
        [0.0, 0.0, 0.0],
        &idle,
        &mut cstate,
        Some([3.0, 0.0, 0.0]),
        &grid,
        6,
    );
    assert_eq!(idle_out.velocity, [0.0, 0.0, 0.0]);
    assert!(idle_out.arrived);
    assert!(idle_out.facing_yaw.is_none());

    let flee = NavAgentComponent {
        mode: NavAgentMode::Flee,
        aggro_range: Some(6.0),
        ..chase.clone()
    };
    let flee_out = compute_agent_steering(
        [0.0, 0.0, 0.0],
        &flee,
        &mut cstate,
        Some([2.0, 0.0, 0.0]),
        &grid,
        7,
    );
    assert!(!flee_out.arrived);
    assert!(
        flee_out.velocity[0] < -2.0,
        "should flee -X away from threat, got {:?}",
        flee_out
    );

    let grid_2d = NavGrid::build(
        SceneSpace::TwoD,
        &bounds_2d(-8.0, 8.0, -8.0, 8.0),
        0.5,
        0.3,
        &[],
        None,
        45.0,
    );
    let mid_2d = compute_agent_steering(
        [0.0, 0.0, 0.0],
        &chase,
        &mut cstate,
        Some([3.0, 0.0, 0.0]),
        &grid_2d,
        8,
    );
    assert!(mid_2d.facing_yaw.is_none());
    assert!(mid_2d.velocity[0] > 3.0);
}

#[test]
fn diagonal_pinch_blocks_corner_cutting_and_nearest_walkable_snaps() {
    let bounds = bounds_3d(0.0, 4.0, 0.0, 4.0);
    // Checkerboard diagonal pinch blocking (1,0) and (0,1) around the seam between (0,0) and (1,1).
    let obstacles = [
        NavObstacle::new([1.1, 0.0, 0.1], [1.9, 1.0, 0.9]),
        NavObstacle::new([0.1, 0.0, 1.1], [0.9, 1.0, 1.9]),
    ];
    let grid = NavGrid::build(
        SceneSpace::ThreeD,
        &bounds,
        1.0,
        0.0,
        &obstacles,
        None,
        45.0,
    );
    assert!(grid.is_walkable((0, 0)));
    assert!(grid.is_walkable((1, 1)));
    assert!(!grid.is_walkable((1, 0)));
    assert!(!grid.is_walkable((0, 1)));
    assert!(
        !grid.line_of_sight((0, 0), (1, 1)),
        "LOS must reject diagonal corner-cutting across two blocked cells"
    );
    assert!(
        !find_path(&grid, [0.5, 0.0, 0.5], [1.5, 0.0, 1.5]).found,
        "A* must not squeeze diagonally through touching obstacle corners"
    );

    let snapped = grid
        .nearest_walkable((1, 0))
        .expect("walkable neighbor exists");
    assert!(grid.is_walkable(snapped));
    assert_eq!(
        snapped,
        (0, 0),
        "tie-break selects lowest (dist_sq, row, col)"
    );
}
