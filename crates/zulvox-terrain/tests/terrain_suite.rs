use zulvox_contract::{TerrainComponent, TerrainOp};
use zulvox_terrain::{build_terrain_mesh, evaluate_terrain, parse_hex_rgba_linear};

fn base_terrain(width: u32, depth: u32, size: [f32; 2], ops: Vec<TerrainOp>) -> TerrainComponent {
    TerrainComponent {
        width,
        depth,
        size,
        height_scale: 1.0,
        seed: 42,
        ops,
        low_color: None,
        mid_color: None,
        high_color: None,
        splat_layers: vec![],
        triplanar_enabled: false,
        triplanar_slope_threshold_deg: 32.0,
        splat_ops: vec![],
    }
}

#[test]
fn determinism_and_seed_variation() {
    let ops = vec![
        TerrainOp::Fbm {
            octaves: 4,
            frequency: 0.12,
            amplitude: 3.0,
            lacunarity: 2.0,
            gain: 0.5,
        },
        TerrainOp::RaiseLower {
            x: 3.0,
            z: -2.0,
            radius: 5.0,
            delta: 2.5,
            falloff: 2.0,
        },
    ];
    let c1 = base_terrain(33, 25, [32.0, 24.0], ops.clone());
    let g1 = evaluate_terrain(&c1);
    let g2 = evaluate_terrain(&c1);
    assert_eq!(g1.heights, g2.heights, "heights must be bit-identical");

    let m1 = build_terrain_mesh(&g1, &c1);
    let m2 = build_terrain_mesh(&g2, &c1);
    assert_eq!(m1, m2, "meshes must be bit-identical");

    let mut c_other = c1.clone();
    c_other.seed = 1337;
    let g_other = evaluate_terrain(&c_other);
    assert_ne!(
        g1.heights, g_other.heights,
        "different seeds should produce distinct heightfields"
    );
}

#[test]
fn all_seven_terrain_ops_behave_as_specified() {
    // 1. Fbm
    let fbm_comp = base_terrain(
        33,
        33,
        [20.0, 20.0],
        vec![TerrainOp::Fbm {
            octaves: 4,
            frequency: 0.18,
            amplitude: 2.5,
            lacunarity: 2.0,
            gain: 0.5,
        }],
    );
    let fbm_grid = evaluate_terrain(&fbm_comp);
    let (lo, hi) = fbm_grid.min_max();
    assert!(hi - lo > 0.5, "FBM should generate non-trivial relief");
    assert!(lo >= -2.51 && hi <= 2.51, "FBM should stay bounded");

    // 2. RaiseLower
    let rl_comp = base_terrain(
        21,
        21,
        [20.0, 20.0],
        vec![
            TerrainOp::RaiseLower {
                x: 4.0,
                z: -3.0,
                radius: 4.0,
                delta: 5.0,
                falloff: 1.5,
            },
            TerrainOp::RaiseLower {
                x: -5.0,
                z: 4.0,
                radius: 3.0,
                delta: -2.0,
                falloff: 1.0,
            },
        ],
    );
    let rl_grid = evaluate_terrain(&rl_comp);
    assert!((rl_grid.sample_height(4.0, -3.0) - 5.0).abs() < 1e-4);
    assert!((rl_grid.sample_height(-5.0, 4.0) - (-2.0)).abs() < 1e-4);
    assert!(rl_grid.sample_height(9.5, 9.5).abs() < 1e-5);

    // 3. Flatten
    let flat_comp = base_terrain(
        21,
        21,
        [20.0, 20.0],
        vec![
            TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 8.0,
                delta: 6.0,
                falloff: 1.0,
            },
            TerrainOp::Flatten {
                x: 0.0,
                z: 0.0,
                radius: 4.0,
                target_height: 1.5,
                blend: 1.0,
            },
        ],
    );
    let flat_grid = evaluate_terrain(&flat_comp);
    assert!((flat_grid.sample_height(0.0, 0.0) - 1.5).abs() < 1e-4);
    assert!(flat_grid.sample_height(9.5, 9.5).abs() < 1e-5);

    // 4. Smooth reduces sharp spike peak height
    let spike_ops = vec![TerrainOp::RaiseLower {
        x: 0.0,
        z: 0.0,
        radius: 1.5,
        delta: 10.0,
        falloff: 2.0,
    }];
    let spike = evaluate_terrain(&base_terrain(21, 21, [20.0, 20.0], spike_ops.clone()));
    let mut smooth_ops = spike_ops;
    smooth_ops.push(TerrainOp::Smooth {
        iterations: 5,
        x: 0.0,
        z: 0.0,
        radius: 8.0,
    });
    let smoothed = evaluate_terrain(&base_terrain(21, 21, [20.0, 20.0], smooth_ops));
    assert!(
        smoothed.sample_height(0.0, 0.0) < spike.sample_height(0.0, 0.0) - 1.0,
        "smoothing should significantly lower sharp peak"
    );

    // 5. PathCarve (explicit target_height and None)
    let carve_comp = base_terrain(
        41,
        41,
        [20.0, 20.0],
        vec![
            TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 10.0,
                delta: 4.0,
                falloff: 1.0,
            },
            TerrainOp::PathCarve {
                points: vec![[-8.0, 0.0], [0.0, 0.0], [8.0, 0.0]],
                width: 3.0,
                target_height: Some(0.25),
                blend: 1.0,
            },
        ],
    );
    let carve_grid = evaluate_terrain(&carve_comp);
    assert!((carve_grid.sample_height(0.0, 0.0) - 0.25).abs() < 1e-4);
    assert!((carve_grid.sample_height(2.0, 0.0) - 0.25).abs() < 1e-4);
    assert!(carve_grid.sample_height(0.0, 4.0) > 1.5);

    let carve_auto = evaluate_terrain(&base_terrain(
        21,
        21,
        [20.0, 20.0],
        vec![
            TerrainOp::RaiseLower {
                x: -6.0,
                z: 0.0,
                radius: 5.0,
                delta: 4.0,
                falloff: 1.0,
            },
            TerrainOp::PathCarve {
                points: vec![[-6.0, 0.0], [6.0, 0.0]],
                width: 2.0,
                target_height: None,
                blend: 1.0,
            },
        ],
    ));
    assert!(carve_auto.sample_height(0.0, 0.0) > 0.5);

    // 6. Terrace (4 discrete levels across [0, 6]: 0, 2, 4, 6)
    let ter_comp = base_terrain(
        41,
        41,
        [20.0, 20.0],
        vec![
            TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 10.0,
                delta: 6.0,
                falloff: 1.0,
            },
            TerrainOp::Terrace {
                steps: 4,
                blend: 1.0,
            },
        ],
    );
    let ter_grid = evaluate_terrain(&ter_comp);
    for &h in &ter_grid.heights {
        let nearest = (h / 2.0).round() * 2.0;
        assert!(
            (h - nearest).abs() < 1e-4,
            "expected terraced height near multiple of 2.0, got {h}"
        );
    }

    // 7. Clamp + height_scale
    let mut clamp_comp = base_terrain(
        21,
        21,
        [20.0, 20.0],
        vec![
            TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 10.0,
                delta: 10.0,
                falloff: 1.0,
            },
            TerrainOp::Clamp { min: 1.0, max: 3.0 },
        ],
    );
    clamp_comp.height_scale = 2.0;
    let clamp_grid = evaluate_terrain(&clamp_comp);
    let (clo, chi) = clamp_grid.min_max();
    assert!((clo - 2.0).abs() < 1e-5 && (chi - 6.0).abs() < 1e-5);
}

#[test]
fn bilinear_sampling_normals_and_slopes() {
    let mut grid = evaluate_terrain(&base_terrain(3, 3, [4.0, 4.0], Vec::new()));
    // Grid heights for x in [-2, 0, 2], z in [-2, 0, 2]
    // Construct a plane y = 0.5 * x + 2.0 so exact slope = atan(0.5) ~= 26.565 deg
    for iz in 0..3_u32 {
        for ix in 0..3_u32 {
            let [x, _z] = grid.vertex_xz(ix, iz);
            grid.heights[(iz * 3 + ix) as usize] = 0.5 * x + 2.0;
        }
    }

    // Exact corners & center
    assert!((grid.sample_height(-2.0, -2.0) - grid.height_at(0, 0)).abs() < 1e-5);
    assert!((grid.sample_height(2.0, 2.0) - grid.height_at(2, 2)).abs() < 1e-5);
    assert!((grid.sample_height(0.35, -1.25) - (0.5 * 0.35 + 2.0)).abs() < 1e-5);
    // Clamped outside bounds
    assert!((grid.sample_height(99.0, 0.0) - 3.0).abs() < 1e-5);
    assert!((grid.sample_height(-99.0, 0.0) - 1.0).abs() < 1e-5);

    let n = grid.sample_normal(0.0, 0.0);
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    assert!((len - 1.0).abs() < 1e-5);
    assert!(n[1] > 0.0, "normal must point +Y");
    assert!(n[0] < 0.0, "positive X slope must tilt normal toward -X");
    assert!(n[2].abs() < 1e-5);

    let expected_slope = 0.5_f32.atan().to_degrees();
    assert!((grid.slope_deg(0.0, 0.0) - expected_slope).abs() < 0.05);
}

#[test]
fn mesh_winding_normals_uvs_and_linear_vertex_colors() {
    let comp = base_terrain(
        25,
        19,
        [24.0, 18.0],
        vec![
            TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 3.5,
                delta: 7.0,
                falloff: 1.2,
            },
            TerrainOp::Fbm {
                octaves: 3,
                frequency: 0.15,
                amplitude: 0.8,
                lacunarity: 2.0,
                gain: 0.5,
            },
        ],
    );
    let grid = evaluate_terrain(&comp);
    let mesh = build_terrain_mesh(&grid, &comp);

    assert_eq!(mesh.positions.len(), 25 * 19);
    assert_eq!(mesh.normals.len(), mesh.positions.len());
    assert_eq!(mesh.uvs.len(), mesh.positions.len());
    assert_eq!(mesh.colors.len(), mesh.positions.len());
    assert_eq!(mesh.indices.len(), 24 * 18 * 6);

    // Check centered bounds and exact match to sample_height
    for (i, pos) in mesh.positions.iter().enumerate() {
        assert!(pos[0] >= -12.001 && pos[0] <= 12.001);
        assert!(pos[2] >= -9.001 && pos[2] <= 9.001);
        assert!((pos[1] - grid.sample_height(pos[0], pos[2])).abs() < 1e-4);
        assert!(mesh.normals[i][1] > 0.0);
        let uv = mesh.uvs[i];
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
    }

    // Check every triangle is CCW upward-facing (+Y geometric normal)
    for &tri in mesh.indices.as_chunks::<3>().0 {
        let a = mesh.positions[tri[0] as usize];
        let b = mesh.positions[tri[1] as usize];
        let c = mesh.positions[tri[2] as usize];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        assert!(ny > 0.0, "expected CCW +Y winding, got ny={ny}");
    }

    // Check linear vertex color variation across low/steep/high regions
    let low_lin = parse_hex_rgba_linear("#4d7c4f").unwrap();
    let mid_lin = parse_hex_rgba_linear("#64748b").unwrap();
    let high_lin = parse_hex_rgba_linear("#cbd5e1").unwrap();
    assert!(low_lin[0] < 0.1, "sRGB #4d should convert to linear < 0.1");

    let (min_h, max_h) = grid.min_max();
    let mut saw_low = false;
    let mut saw_steep_rock = false;
    let mut saw_high = false;
    for (i, pos) in mesh.positions.iter().enumerate() {
        let slope = grid.slope_deg(pos[0], pos[2]);
        let col = mesh.colors[i];
        if pos[1] < min_h + (max_h - min_h) * 0.1 && slope < 15.0 {
            let diff = (col[0] - low_lin[0]).abs() + (col[1] - low_lin[1]).abs();
            if diff < 0.05 {
                saw_low = true;
            }
        }
        if slope > 34.0 {
            let diff = (col[0] - mid_lin[0]).abs() + (col[1] - mid_lin[1]).abs();
            assert!(
                diff < 0.05,
                "steep slope ({slope:.1} deg) should use mid rock color"
            );
            saw_steep_rock = true;
        }
        if pos[1] > max_h - (max_h - min_h) * 0.05 && slope < 20.0 {
            let diff = (col[0] - high_lin[0]).abs() + (col[1] - high_lin[1]).abs();
            if diff < 0.08 {
                saw_high = true;
            }
        }
    }
    assert!(saw_low, "expected low grass color sample");
    assert!(saw_steep_rock, "expected steep rock color sample");
    assert!(saw_high, "expected high stone/snow color sample");
}

#[test]
fn splat_layers_and_brush_ops_produce_normalized_weights() {
    use zulvox_contract::{TerrainSplatBrushOp, TerrainSplatLayer};
    let mut comp = base_terrain(
        17,
        17,
        [16.0, 16.0],
        vec![TerrainOp::RaiseLower {
            x: 0.0,
            z: 0.0,
            radius: 6.0,
            delta: 4.0,
            falloff: 1.5,
        }],
    );
    comp.splat_layers = vec![
        TerrainSplatLayer {
            name: "grass".to_string(),
            albedo_map: None,
            normal_map: None,
            color: "#3f6212".to_string(),
            roughness: 0.85,
            metallic: 0.02,
            uv_scale: 8.0,
            min_height: None,
            max_height: None,
            min_slope_deg: None,
            max_slope_deg: Some(25.0),
        },
        TerrainSplatLayer {
            name: "rock".to_string(),
            albedo_map: None,
            normal_map: None,
            color: "#64748b".to_string(),
            roughness: 0.9,
            metallic: 0.04,
            uv_scale: 6.0,
            min_height: None,
            max_height: None,
            min_slope_deg: Some(20.0),
            max_slope_deg: None,
        },
        TerrainSplatLayer {
            name: "marble".to_string(),
            albedo_map: None,
            normal_map: None,
            color: "#e2e8f0".to_string(),
            roughness: 0.4,
            metallic: 0.1,
            uv_scale: 6.0,
            min_height: Some(3.0),
            max_height: None,
            min_slope_deg: None,
            max_slope_deg: None,
        },
    ];
    comp.triplanar_enabled = true;
    comp.splat_ops = vec![TerrainSplatBrushOp {
        x: 0.0,
        z: 0.0,
        radius: 4.0,
        layer: 2,
        strength: 0.95,
        falloff: 1.2,
    }];
    let grid = evaluate_terrain(&comp);
    let mesh = build_terrain_mesh(&grid, &comp);
    assert_eq!(mesh.splat_weights.len(), mesh.positions.len());
    for w in &mesh.splat_weights {
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "weights must sum to 1, got {sum}");
    }
    let center = (8 * 17 + 8) as usize;
    assert!(
        mesh.splat_weights[center][2] > 0.8,
        "brush stroke should dominate layer 2 at center: {:?}",
        mesh.splat_weights[center]
    );
}
