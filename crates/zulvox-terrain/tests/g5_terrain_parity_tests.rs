use std::sync::Arc;
use zulvox_contract::{TerrainComponent, TerrainOp, TransformDoc};
use zulvox_terrain::{
    PreparedTerrain, build_terrain_mesh, evaluate_terrain, prepare_terrain, transform_to_mat4,
};

fn y_rotation_quat(angle_rad: f32) -> [f32; 4] {
    let half = angle_rad * 0.5;
    [0.0, half.sin(), 0.0, half.cos()]
}

fn transform_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

/// Raycasts straight down `(wx, +1000, wz)` along `(0, -1, 0)` against a transformed `TerrainMeshData`.
fn raycast_mesh_downward(
    mesh: &zulvox_terrain::TerrainMeshData,
    world_matrix: [[f32; 4]; 4],
    wx: f32,
    wz: f32,
) -> Option<f32> {
    let mut best_y: Option<f32> = None;
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = transform_point(world_matrix, mesh.positions[tri[0] as usize]);
        let b = transform_point(world_matrix, mesh.positions[tri[1] as usize]);
        let c = transform_point(world_matrix, mesh.positions[tri[2] as usize]);

        // 2D barycentric in XZ
        let v0x = b[0] - a[0];
        let v0z = b[2] - a[2];
        let v1x = c[0] - a[0];
        let v1z = c[2] - a[2];
        let px = wx - a[0];
        let pz = wz - a[2];

        let det = v0x * v1z - v1x * v0z;
        if det.abs() < 1e-8 {
            continue;
        }
        let inv = 1.0 / det;
        let u = (px * v1z - v1x * pz) * inv;
        let v = (v0x * pz - px * v0z) * inv;
        let w = 1.0 - u - v;
        if u >= -1e-4 && v >= -1e-4 && w >= -1e-4 {
            let y = a[1] * w + b[1] * u + c[1] * v;
            best_y = Some(best_y.map_or(y, |cur| cur.max(y)));
        }
    }
    best_y
}

fn sample_terrain_component() -> TerrainComponent {
    TerrainComponent {
        width: 17,
        depth: 17,
        size: [16.0, 16.0],
        height_scale: 1.5,
        seed: 99,
        low_color: None,
        mid_color: None,
        high_color: None,
        splat_layers: Vec::new(),
        splat_ops: Vec::new(),
        triplanar_enabled: false,
        triplanar_slope_threshold_deg: 35.0,
        ops: vec![
            TerrainOp::Fbm {
                octaves: 3,
                frequency: 0.14,
                amplitude: 2.0,
                lacunarity: 2.0,
                gain: 0.5,
            },
            TerrainOp::RaiseLower {
                x: 2.5,
                z: -1.5,
                radius: 4.5,
                delta: 1.8,
                falloff: 1.5,
            },
        ],
    }
}

#[test]
fn g5_prepared_terrain_matches_transformed_mesh_across_translation_rotation_scale() {
    let comp = sample_terrain_component();
    let t = TransformDoc {
        position: [12.5, 3.25, -7.75],
        rotation: y_rotation_quat(37.0_f32.to_radians()),
        scale: [1.5, 2.0, 0.8],
    };

    let prepared = prepare_terrain(&comp, &t);
    let mesh = build_terrain_mesh(&prepared.grid, &comp);
    let world_mat = transform_to_mat4(&t);

    // Check every mesh vertex projected into world space matches sample_world_height
    for (vi, local_pos) in mesh.positions.iter().enumerate() {
        let wp = transform_point(world_mat, *local_pos);
        let sampled_y = prepared
            .sample_world_height(wp[0], wp[2])
            .unwrap_or_else(|| panic!("vertex {vi} at ({}, {}) out of bounds", wp[0], wp[2]));
        assert!(
            (sampled_y - wp[1]).abs() < 1e-3,
            "vertex {vi} parity mismatch: sampled={sampled_y}, mesh={}",
            wp[1]
        );
    }

    // Check interior points across both diagonal triangles vs mesh raycast
    for sx in [-4.2_f32, -1.3, 0.0, 2.7, 5.1] {
        for sz in [-3.8_f32, -0.7, 1.4, 4.3] {
            let wp = transform_point(world_mat, [sx, 0.0, sz]);
            let sampled = prepared
                .sample_world_height(wp[0], wp[2])
                .expect("interior point hits terrain");
            let mesh_hit = raycast_mesh_downward(&mesh, world_mat, wp[0], wp[2])
                .expect("mesh raycast hits interior point");
            assert!(
                (sampled - mesh_hit).abs() < 1e-3,
                "interior ({}, {}) mismatch: prepared={sampled}, mesh={mesh_hit}",
                wp[0],
                wp[2]
            );
        }
    }

    // Out-of-bounds world query returns None
    assert!(prepared.sample_world_height(500.0, 500.0).is_none());
}

#[test]
fn g5_parented_terrain_parity_matches_composed_world_matrix() {
    let comp = sample_terrain_component();
    let grid = Arc::new(evaluate_terrain(&comp));
    let mesh = build_terrain_mesh(&grid, &comp);

    let parent = TransformDoc {
        position: [-5.0, 2.0, 10.0],
        rotation: y_rotation_quat(90.0_f32.to_radians()),
        scale: [2.0, 2.0, 2.0],
    };
    let local = TransformDoc {
        position: [3.0, -0.5, 1.5],
        rotation: y_rotation_quat(-25.0_f32.to_radians()),
        scale: [1.0, 1.25, 1.0],
    };

    let prepared = PreparedTerrain::from_parent_and_local(grid, &parent, &local);
    let m = prepared.world_matrix;

    for sx in [-5.5_f32, -2.1, 0.5, 3.4, 6.2] {
        for sz in [-6.0_f32, -1.8, 2.3, 5.7] {
            let wp = transform_point(m, [sx, 0.0, sz]);
            let h_query = prepared
                .sample_world_height(wp[0], wp[2])
                .expect("parented sample hits");
            let h_mesh =
                raycast_mesh_downward(&mesh, m, wp[0], wp[2]).expect("parented mesh raycast hits");
            assert!(
                (h_query - h_mesh).abs() < 1e-3,
                "parented parity mismatch: prepared={h_query}, mesh={h_mesh}"
            );
        }
    }
}
